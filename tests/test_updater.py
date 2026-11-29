"""检查更新：版本比较、读清单（真的走一遍 HTTP）、核对安装包、发版脚本（真的推到一个本地仓库）。"""
from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from cvflow import updater as up

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 版本号
@pytest.mark.parametrize("new, cur, want", [
    ("1.1.2", "1.1.1", True), ("1.1.1", "1.1.1", False), ("1.1.0", "1.1.1", False),
    ("1.2", "1.1.9", True), ("1.2", "1.2.0", False), ("1.10.0", "1.9.9", True),      # 按数字比，不是按字符串
    ("v2.0.0", "1.9.9", True), ("1.1.2", "0.0.0-ci", True), ("1.1.2-rc1", "1.1.2", False),
])
def test_is_newer(new, cur, want):
    assert up.is_newer(new, cur) is want


def test_bad_version_is_rejected():
    with pytest.raises(ValueError):
        up.parse_version("latest")


# ---------------------------------------------------------------- 假的清单服务器
class _Server:
    """按路径返回预先放好的内容；``hits`` 记下被访问过的路径和请求头。"""

    def __init__(self) -> None:
        self.files: dict[str, tuple[int, bytes]] = {}
        self.hits: list[tuple[str, dict]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.hits.append((self.path, dict(self.headers)))
                code, body = outer.files.get(self.path, (404, b"not found"))
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def put(self, path: str, obj, code: int = 200) -> str:
        body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.files[path] = (code, body)
        return self.base + path

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server(monkeypatch):
    # 本机回环不该走系统代理（开发机上常开着代理）
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    s = _Server()
    yield s
    s.close()


MANIFEST = {"version": "1.2.0", "released": "2026-12-01", "notes": "修了硬触发\n加了自动更新",
            "page": "https://pan.quark.cn/s/abc123", "code": "x9k2",
            "filename": "CVFlow-Setup-1.2.0-x64.exe", "sha256": "a" * 64, "size": 123}


def _cfg(*urls):
    return up.UpdateConfig(manifest_urls=list(urls))


def test_check_finds_a_newer_version(server):
    url = server.put("/latest.json", MANIFEST)
    info = up.check("1.1.1", _cfg(url))
    assert info is not None and info.version == "1.2.0"
    assert info.page == "https://pan.quark.cn/s/abc123" and info.code == "x9k2"
    assert info.notes == "修了硬触发\n加了自动更新" and info.size == 123 and info.source == url
    assert server.hits[0][1]["User-Agent"].startswith("CVFlow/")


def test_check_returns_none_when_already_up_to_date(server):
    url = server.put("/latest.json", MANIFEST)
    assert up.check("1.2.0", _cfg(url)) is None
    assert up.check("1.3.0", _cfg(url)) is None           # 本机比线上还新（开发版）：不提示降级


def test_check_falls_back_to_the_next_url(server):
    """第一个地址连不上 / 没有文件时接着试第二个——现场网络常常只通其中一个。"""
    good = server.put("/b/latest.json", MANIFEST)
    info = up.check("1.1.1", _cfg(server.base + "/a/latest.json", good))
    assert info is not None and info.version == "1.2.0"
    assert [h[0] for h in server.hits] == ["/a/latest.json", "/b/latest.json"]


def test_check_reads_the_github_contents_api_wrapper(server):
    """GitHub 接口没按 Accept 给原文时，文件内容是包在 JSON 里的 base64。"""
    wrapped = {"name": "latest.json", "encoding": "base64",
               "content": base64.encodebytes(json.dumps(MANIFEST, ensure_ascii=False).encode()).decode()}
    url = server.put("/contents/latest.json?ref=release-info", wrapped)
    info = up.check("1.1.1", _cfg(url))
    assert info is not None and info.version == "1.2.0" and info.notes.startswith("修了硬触发")
    assert "vnd.github.raw" in server.hits[0][1]["Accept"]


def test_check_reports_every_failure_when_nothing_works(server):
    server.put("/bad.json", b"<html>not json</html>")
    with pytest.raises(up.UpdateError) as e:
        up.check("1.1.1", _cfg(server.base + "/missing.json", server.base + "/bad.json",
                               "http://127.0.0.1:9/latest.json"), timeout=2)
    msg = str(e.value)
    assert "404" in msg and "清单内容不对" in msg and msg.count("；") == 2      # 三条路各有各的原因


@pytest.mark.parametrize("patch, why", [
    ({"version": ""}, "version"), ({"version": "newest"}, "版本号"),
    ({"sha256": "123"}, "sha256"), ({"page": "file:///C:/evil.exe"}, "http"),
    ({"page": "javascript:alert(1)"}, "http"),
])
def test_bad_manifest_is_rejected(server, patch, why):
    """清单写坏了要当成"没查成"，不能弹出一个半截的更新窗口；下载页面只认 http(s)，界面要拿它开浏览器。"""
    url = server.put("/latest.json", {**MANIFEST, **patch})
    with pytest.raises(up.UpdateError) as e:
        up.check("1.1.1", _cfg(url))
    assert why in str(e.value)


def test_default_urls_point_at_the_release_info_branch():
    assert all("release-info" in u and "latest.json" in u and u.startswith("https://")
               for u in up.DEFAULT_MANIFEST_URLS)
    assert len(up.DEFAULT_MANIFEST_URLS) == 2


# ---------------------------------------------------------------- 更新源配置
def test_config_defaults_and_override(tmp_path, monkeypatch):
    monkeypatch.setenv("CVFLOW_UPDATE_CONFIG", str(tmp_path / "none.json"))
    assert up.load_config().manifest_urls == list(up.DEFAULT_MANIFEST_URLS) and up.load_config().enabled
    cfg = tmp_path / "update.json"
    cfg.write_text(json.dumps({"enabled": False, "manifest_urls": "https://example.com/latest.json"}))
    monkeypatch.setenv("CVFLOW_UPDATE_CONFIG", str(cfg))
    got = up.load_config()
    assert got.enabled is False and got.manifest_urls == ["https://example.com/latest.json"]
    cfg.write_text(json.dumps({"manifest_urls": ["ftp://example.com/latest.json"]}))
    with pytest.raises(ValueError) as e:
        up.load_config()
    assert "update.json" in str(e.value)


# ---------------------------------------------------------------- 核对安装包
def _installer(tmp_path, name="CVFlow-Setup-1.2.0-x64.exe", data=b"MZ" + b"\x01" * 5000):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _info_for(path: Path, **kw) -> up.UpdateInfo:
    return up.UpdateInfo(version="1.2.0", filename=path.name, size=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **kw)


def test_verify_accepts_the_published_installer(tmp_path):
    p = _installer(tmp_path)
    up.verify_installer(p, _info_for(p))
    renamed = p.rename(tmp_path / "CVFlow-Setup-1.2.0-x64 (1).exe")      # 浏览器重复下载会改名，内容对就行
    up.verify_installer(renamed, _info_for(renamed))


def test_verify_rejects_wrong_files(tmp_path):
    p = _installer(tmp_path)
    info = _info_for(p)
    truncated = _installer(tmp_path, "half.exe", p.read_bytes()[:100])
    with pytest.raises(up.UpdateError, match="大小对不上"):
        up.verify_installer(truncated, info)
    tampered = _installer(tmp_path, "evil.exe", b"MZ" + b"\x02" * 5000)     # 大小一样、内容不同
    with pytest.raises(up.UpdateError, match="校验没通过"):
        up.verify_installer(tampered, info)
    archive = _installer(tmp_path, "CVFlow-Setup-1.2.0-x64.zip")
    with pytest.raises(up.UpdateError, match="不是安装程序"):
        up.verify_installer(archive, info)
    with pytest.raises(up.UpdateError, match="找不到"):
        up.verify_installer(tmp_path / "nope.exe", info)
    with pytest.raises(up.UpdateError, match="没有校验值"):
        up.verify_installer(p, up.UpdateInfo(version="1.2.0"))


def test_launch_installer_refuses_off_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(up.os, "name", "posix")
    with pytest.raises(up.UpdateError, match="Windows"):
        up.launch_installer(_installer(tmp_path))


# ---------------------------------------------------------------- 发版脚本
def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """一个带远端的小仓库：work 是开发者的检出，remote.git 相当于 GitHub。"""
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "init", "-q", str(work))
    for k, v in (("user.name", "dev"), ("user.email", "dev@example.com")):
        _git(work, "config", k, v)
    (work / "code.py").write_text("print('hi')\n")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "修了一个 bug")
    _git(work, "branch", "-M", "main")
    _git(work, "remote", "add", "origin", str(remote))
    _git(work, "push", "-q", "origin", "main")
    return work, remote


def _publish(work, *args):
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import publish_update
    finally:
        sys.path.pop(0)
    return publish_update.main(list(args), cwd=work)


def _online(remote) -> dict:
    return json.loads(_git(remote, "show", "release-info:latest.json"))


def test_publish_pushes_only_the_manifest_to_release_info(repo, tmp_path, capsys):
    work, remote = repo
    inst = _installer(tmp_path)
    (work / "wip.txt").write_text("没提交的改动")                         # 工作区里有没提交的东西
    assert _publish(work, "--link", "https://pan.quark.cn/s/abc", "--code", "x9k2", "--notes", "新功能",
                    "--version", "1.2.0", "--installer", str(inst)) == 0
    m = _online(remote)
    assert m["version"] == "1.2.0" and m["page"] == "https://pan.quark.cn/s/abc" and m["code"] == "x9k2"
    assert m["notes"] == "新功能" and m["filename"] == inst.name and m["size"] == inst.stat().st_size
    assert m["sha256"] == hashlib.sha256(inst.read_bytes()).hexdigest() and m["released"]
    assert _git(remote, "ls-tree", "--name-only", "release-info") == "latest.json"   # 分支里只有这一个文件
    # 当前分支、工作区、代码分支都没被动到
    assert _git(work, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert (work / "wip.txt").read_text() == "没提交的改动" and not (work / "latest.json").exists()
    assert _git(remote, "rev-list", "--count", "main") == "1"
    # 发布出去的清单，软件那一头读得回来
    info = up.UpdateInfo.from_manifest(m)
    up.verify_installer(inst, info)


def test_publish_again_adds_a_commit_and_guards_against_going_backwards(repo, tmp_path):
    work, remote = repo
    _publish(work, "--link", "https://pan.quark.cn/s/a", "--notes", "一", "--version", "1.2.0")
    _publish(work, "--link", "https://pan.quark.cn/s/b", "--notes", "二", "--version", "1.2.1")
    assert _online(remote)["version"] == "1.2.1" and _git(remote, "rev-list", "--count", "release-info") == "2"
    _publish(work, "--link", "https://pan.quark.cn/s/c", "--notes", "换了链接", "--version", "1.2.1")
    assert _online(remote)["page"].endswith("/c")                        # 同一个版本可以重发（换链接）
    with pytest.raises(SystemExit, match="还新"):
        _publish(work, "--link", "https://pan.quark.cn/s/d", "--notes", "旧", "--version", "1.1.0")
    assert _online(remote)["version"] == "1.2.1"
    _publish(work, "--link", "https://pan.quark.cn/s/d", "--notes", "旧", "--version", "1.1.0", "--force")
    assert _online(remote)["version"] == "1.1.0"


def test_publish_file_name_is_exactly_latest_json(repo, monkeypatch):
    """1.1.3 那次在 Windows 上发版，推上去的文件名是 "latest.json\\r"：脚本用文本模式把清单名写给 git，
    Windows 把换行换成了回车加换行，回车成了文件名的一部分。软件按 latest.json 去读是 404。
    所以和 git 之间只能按字节收发——这里盯住每一次调用。"""
    work, remote = repo
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import publish_update
    finally:
        sys.path.pop(0)
    real, seen = subprocess.run, []

    def spy(cmd, **kw):
        seen.append((cmd, kw))
        return real(cmd, **kw)

    monkeypatch.setattr(publish_update.subprocess, "run", spy)
    _publish(work, "--link", "https://pan.quark.cn/s/a", "--notes", "一", "--version", "1.2.0")
    assert seen
    for cmd, kw in seen:
        assert not (kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")), cmd
        assert kw.get("input") is None or isinstance(kw["input"], bytes), cmd
        assert b"\r" not in (kw.get("input") or b""), cmd
    names = real(["git", "ls-tree", "--name-only", "-z", "release-info"], cwd=remote, capture_output=True).stdout
    assert names == b"latest.json\0"


def test_publish_repairs_a_branch_left_with_the_broken_file_name(repo):
    """线上已经是那次坏掉的样子（文件叫 "latest.json\\r"）：再发一次就好了，接在它后面，不用强推。"""
    work, remote = repo
    blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=work, input=b'{"version": "1.1.3"}\n',
                          capture_output=True, check=True).stdout.decode().strip()
    tree = subprocess.run(["git", "mktree"], cwd=work, input=f"100644 blob {blob}\tlatest.json\r\n".encode(),
                          capture_output=True, check=True).stdout.decode().strip()
    broken = _git(work, "commit-tree", tree, "-m", "发布 1.1.3")
    _git(work, "push", "-q", "origin", f"{broken}:refs/heads/release-info")
    with pytest.raises(subprocess.CalledProcessError):
        _online(remote)                                                    # 坏的时候就是读不到

    _publish(work, "--link", "https://pan.quark.cn/s/a", "--notes", "重发", "--version", "1.1.3")
    assert _online(remote)["version"] == "1.1.3" and _online(remote)["notes"] == "重发"
    names = subprocess.run(["git", "ls-tree", "--name-only", "-z", "release-info"], cwd=remote,
                           capture_output=True).stdout
    assert names == b"latest.json\0"                                       # 那个带回车的文件不在了
    assert _git(remote, "rev-parse", "release-info^") == broken            # 接在后面，没有改写历史


def test_publish_dry_run_and_sanity_checks(repo, tmp_path, capsys):
    work, remote = repo
    assert _publish(work, "--link", "https://pan.quark.cn/s/a", "--version", "1.2.0", "--dry-run") == 0
    out = capsys.readouterr().out
    assert '"version": "1.2.0"' in out and "修了一个 bug" in out          # 没给说明：用最近一次提交的
    assert _git(remote, "ls-remote", ".", "refs/heads/release-info") == ""  # 没推
    wrong = _installer(tmp_path, "CVFlow-Setup-1.1.0-x64.exe")
    with pytest.raises(SystemExit, match="没有版本号"):
        _publish(work, "--link", "https://pan.quark.cn/s/a", "--version", "1.2.0", "--installer", str(wrong))
    with pytest.raises(SystemExit, match="http"):
        _publish(work, "--link", "pan.quark.cn/s/a", "--version", "1.2.0", "--notes", "x")
