"""发版小窗口（tools/publish_gui.py）：粘链接、选安装包 → 自动算 SHA-256 → 预览清单 → 发布。"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from cvflow import updater  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
try:
    import publish_gui as pg  # noqa: E402
finally:
    sys.path.remove(str(ROOT / "tools"))

QUARK = ("我用夸克网盘给你分享了「CVFlow-Setup-1.2.0-x64.exe」，点击链接或复制整段内容，打开「夸克APP」即可获取。\n"
         "链接：https://pan.quark.cn/s/abc123def\n提取码：x9K2")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(sys.argv[:1])


def _pump(app, cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """一个带远端的小仓库：work 是开发者的检出，remote.git 相当于 GitHub。"""
    remote, work = tmp_path / "remote.git", tmp_path / "work"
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


def _installer(tmp_path, name="CVFlow-Setup-1.2.0-x64.exe", size=2 * 1024 * 1024 + 123) -> Path:
    p = tmp_path / name
    p.write_bytes(os.urandom(size))
    return p


def _online(remote) -> dict:
    return json.loads(_git(remote, "show", "release-info:latest.json"))


def _has_branch(remote) -> bool:
    return bool(_git(remote, "for-each-ref", "refs/heads/release-info"))


@pytest.fixture
def window(app, repo):
    work, _remote = repo
    w = pg.PublishWindow(cwd=work, version="1.2.0")
    yield w
    _pump(app, lambda: not w.busy)
    w.close()


@pytest.fixture
def answers(monkeypatch):
    """把确认框换成按预先排好的答案回答，问过的话记下来。"""
    asked, replies = [], []

    def question(_parent, _title, text, *a, **k):
        asked.append(text)
        return replies.pop(0) if replies else QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    return asked, replies


# ---------------------------------------------------------------- 拆分享文字
@pytest.mark.parametrize("text, link, code", [
    (QUARK, "https://pan.quark.cn/s/abc123def", "x9K2"),
    ("链接: https://pan.baidu.com/s/1AbC_d-9?pwd=q1w2 提取码: q1w2 复制这段内容后打开百度网盘手机App",
     "https://pan.baidu.com/s/1AbC_d-9?pwd=q1w2", "q1w2"),
    ("https://pan.quark.cn/s/abc?pwd=ab12", "https://pan.quark.cn/s/abc?pwd=ab12", "ab12"),
    ("  https://pan.quark.cn/s/abc  ", "https://pan.quark.cn/s/abc", ""),
    ("看这里（https://pan.quark.cn/s/abc）。", "https://pan.quark.cn/s/abc", ""),
    ("下载地址 https://example.com/dl/setup.", "https://example.com/dl/setup", ""),
    ("pan.quark.cn/s/abc", "pan.quark.cn/s/abc", ""),              # 不是 http(s)：原样留着，由校验去报
])
def test_parse_share(text, link, code):
    assert pg.parse_share(text) == (link, code)


def test_pasting_the_whole_share_text_fills_link_and_code(window):
    window.ed_code.setText("old1")
    window.ed_link.setText(QUARK)
    assert window.ed_link.text() == "https://pan.quark.cn/s/abc123def" and window.ed_code.text() == "x9K2"
    m = window.manifest()
    assert m["page"] == "https://pan.quark.cn/s/abc123def" and m["code"] == "x9K2"


def test_typing_a_link_by_hand_is_left_alone(window):
    typed = "https://pan.quark.cn/s/zz?pwd=ab12"
    for ch in typed:                                    # 一个字一个字敲：中途的 "." 不能被当成句号吃掉
        window.ed_link.insert(ch)
    assert window.ed_link.text() == typed
    assert window.ed_code.text() == "ab12"              # 链接里带的提取码跟着敲完才定
    window.ed_code.setText("mine")                      # 手填过的提取码，链接再变也不动
    window.ed_link.setText("https://pan.quark.cn/s/zz?pwd=cd34")
    assert window.ed_code.text() == "mine"


# ---------------------------------------------------------------- 选安装包 → 自动算校验值
def test_choosing_the_installer_computes_sha256(app, window, tmp_path):
    inst = _installer(tmp_path)
    assert not window.btn_publish.isEnabled() and "网盘链接" in window.status.text()
    window.ed_link.setText("https://pan.quark.cn/s/abc")
    assert window.btn_publish.isEnabled() and "没有选安装包" in window.status.text()
    assert window.manifest()["sha256"] == "" and not window.btn_copy.isEnabled()

    window.set_installer(inst)
    assert window.hashing and not window.btn_publish.isEnabled()        # 没算完不让发
    assert _pump(app, lambda: not window.hashing)
    want = hashlib.sha256(inst.read_bytes()).hexdigest()
    assert window.ed_sha.text() == want and window.btn_publish.isEnabled()
    m = window.manifest()
    assert (m["filename"], m["size"], m["sha256"]) == (inst.name, inst.stat().st_size, want)
    assert json.loads(window.preview.toPlainText()) == m
    assert m == updater.build_manifest("1.2.0", "https://pan.quark.cn/s/abc", "", "修了一个 bug",
                                       released=m["released"], installer=inst)      # 和命令行版生成的一样
    window.btn_copy.click()
    assert QGuiApplication.clipboard().text() == want


def test_installer_path_typed_with_quotes_and_missing_file(app, window, tmp_path):
    inst = _installer(tmp_path)
    window.ed_link.setText("https://pan.quark.cn/s/abc")
    window.ed_installer.setText(f'"{inst}"')            # Windows 上"复制文件地址"带一对引号；手敲的等停手再算
    assert _pump(app, lambda: bool(window.ed_sha.text()))
    assert window.ed_sha.text() == hashlib.sha256(inst.read_bytes()).hexdigest()

    window.set_installer(tmp_path / "没有这个文件.exe")
    assert not window.ed_sha.text() and not window.btn_publish.isEnabled()
    assert "找不到安装包" in window.status.text()
    window.set_installer("")                            # 清空：回到"不带校验值也能发"
    assert window.btn_publish.isEnabled() and window.manifest()["sha256"] == ""


def test_switching_installer_keeps_only_the_last_one(app, window, tmp_path):
    a, b = _installer(tmp_path, "CVFlow-Setup-1.2.0-a.exe"), _installer(tmp_path, "CVFlow-Setup-1.2.0-b.exe")
    window.set_installer(a)
    window.set_installer(b)                             # 前一个还没算完就换了
    assert _pump(app, lambda: not window.hashing)
    time.sleep(0.05)
    app.processEvents()
    assert window.ed_sha.text() == hashlib.sha256(b.read_bytes()).hexdigest()
    assert window.manifest()["filename"] == b.name


def test_dropping_a_file_on_the_window_picks_it(app, window, tmp_path):
    inst = _installer(tmp_path)
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(inst))])
    enter = QDragEnterEvent(QPoint(10, 10), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    app.sendEvent(window, enter)
    assert enter.isAccepted()
    app.sendEvent(window, QDropEvent(QPointF(10, 10), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
    assert Path(window.ed_installer.text()) == inst
    assert _pump(app, lambda: bool(window.ed_sha.text()))
    for w in (window.ed_notes, window.preview, window.ed_link):          # 拖到输入框上也落到窗口，不插进文字里
        assert not w.acceptDrops()


def test_bad_input_blocks_publishing(window):
    window.ed_link.setText("pan.quark.cn/s/abc")
    assert not window.btn_publish.isEnabled() and "http" in window.status.text()
    window.ed_link.setText("https://pan.quark.cn/s/abc")
    assert window.btn_publish.isEnabled()
    window.ed_version.setText("新版")
    assert not window.btn_publish.isEnabled() and "认不出来" in window.status.text()
    window.ed_version.setText("")
    assert not window.btn_publish.isEnabled() and "版本号" in window.status.text()


# ---------------------------------------------------------------- 发布
def test_publish_pushes_the_manifest(app, window, repo, tmp_path, answers):
    work, remote = repo
    asked, _replies = answers
    inst = _installer(tmp_path)
    (work / "wip.txt").write_text("没提交的改动")
    window.ed_link.setText(QUARK)
    window.ed_notes.setPlainText("新功能")
    window.set_installer(inst)
    assert _pump(app, lambda: not window.hashing)
    window.btn_publish.click()
    assert window.busy and not window.btn_publish.isEnabled() and not window.ed_link.isEnabled()
    assert _pump(app, lambda: not window.busy)
    assert "已发布" in window.status.text() and window.published_commit
    assert len(asked) == 1 and "注意" not in asked[0]                    # 一切正常时只问一句"确定发布吗"

    m = _online(remote)
    assert m["version"] == "1.2.0" and m["page"] == "https://pan.quark.cn/s/abc123def" and m["code"] == "x9K2"
    assert m["notes"] == "新功能" and m["filename"] == inst.name
    assert _git(remote, "ls-tree", "--name-only", "release-info") == "latest.json"
    assert _git(remote, "rev-parse", "release-info") == window.published_commit
    updater.verify_installer(inst, updater.UpdateInfo.from_manifest(m))  # 软件那一头核对得过
    # 当前分支和工作区没被动到，窗口恢复可用
    assert _git(work, "rev-parse", "--abbrev-ref", "HEAD") == "main" and not (work / "latest.json").exists()
    assert (work / "wip.txt").read_text() == "没提交的改动"
    assert window.btn_publish.isEnabled() and window.ed_link.isEnabled()

    window.ed_link.setText("https://pan.quark.cn/s/new")                 # 同一个版本再发一次：换链接
    window.btn_publish.click()
    assert _pump(app, lambda: not window.busy)
    assert "更新了它的清单" in window.status.text() and _online(remote)["page"].endswith("/new")
    assert _git(remote, "rev-list", "--count", "release-info") == "2"


def test_publish_asks_before_anything_suspicious(app, window, repo, tmp_path, answers):
    _work, remote = repo
    asked, replies = answers
    wrong = _installer(tmp_path, "CVFlow-Setup-1.1.0-x64.exe")
    window.ed_link.setText("https://pan.quark.cn/s/abc")
    window.ed_notes.setPlainText("")
    window.set_installer(wrong)
    assert _pump(app, lambda: not window.hashing)
    assert "没有版本号 1.2.0" in window.status.text()                    # 不用等到点发布就看得见

    replies.append(QMessageBox.No)
    window.publish()
    assert "没有版本号 1.2.0" in asked[-1] and "没有写更新说明" in asked[-1]
    assert not window.busy and not _has_branch(remote)                   # 答了"否"：什么都没推

    window.publish()                                                     # 答"是"：照发
    assert _pump(app, lambda: not window.busy)
    assert _online(remote)["filename"] == wrong.name


def test_publish_guards_against_going_backwards(app, window, repo, answers):
    _work, remote = repo
    asked, replies = answers
    window.ed_link.setText("https://pan.quark.cn/s/a")
    window.ed_notes.setPlainText("一")
    window.set_installer("")
    window.publish()
    assert _pump(app, lambda: not window.busy) and _online(remote)["version"] == "1.2.0"

    window.ed_version.setText("1.1.0")
    replies[:] = [QMessageBox.Yes, QMessageBox.No]      # 确定发布：是；线上更新、要退回吗：否
    window.publish()
    assert _pump(app, lambda: not window.busy)
    assert "还新" in asked[-1] and "没有发布" in window.status.text()
    assert _online(remote)["version"] == "1.2.0" and window.btn_publish.isEnabled()

    window.publish()                                    # 两句都答"是"：退回去
    assert _pump(app, lambda: not window.busy)
    assert _online(remote)["version"] == "1.1.0"


def test_publish_failure_is_reported_and_the_window_recovers(app, window, repo, answers):
    work, remote = repo
    _git(work, "remote", "set-url", "origin", str(remote.parent / "不存在.git"))
    window.ed_link.setText("https://pan.quark.cn/s/a")
    window.publish()
    assert _pump(app, lambda: not window.busy)
    assert "没有发布" in window.status.text() and "失败" in window.status.text()
    assert window.btn_publish.isEnabled() and not window.published_commit

    _git(work, "remote", "set-url", "origin", str(remote))               # 网好了再点一次就行
    window.publish()
    assert _pump(app, lambda: not window.busy)
    assert _online(remote)["version"] == "1.2.0"


def test_installer_rebuilt_after_hashing_is_rehashed_not_published(app, window, repo, tmp_path, answers):
    _work, remote = repo
    asked, _replies = answers
    inst = _installer(tmp_path)
    window.ed_link.setText("https://pan.quark.cn/s/a")
    window.set_installer(inst)
    assert _pump(app, lambda: not window.hashing)
    old = window.ed_sha.text()
    inst.write_bytes(os.urandom(1024 * 1024 + 5))       # 算完之后又打了一次包
    window.publish()
    assert not asked and not window.busy and "变了" in window.status.text()
    assert _pump(app, lambda: not window.hashing)
    assert window.ed_sha.text() == hashlib.sha256(inst.read_bytes()).hexdigest() != old
    assert not _has_branch(remote)


def test_save_manifest_to_a_file(app, window, tmp_path, monkeypatch):
    inst = _installer(tmp_path)
    out = tmp_path / "out" / "latest.json"
    out.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    window.ed_link.setText("https://pan.quark.cn/s/a")
    window.set_installer(inst)
    assert _pump(app, lambda: not window.hashing)
    window.btn_save.click()
    assert b"\r" not in out.read_bytes()
    info = updater.UpdateInfo.from_manifest(json.loads(out.read_text(encoding="utf-8")))
    updater.verify_installer(inst, info)
    assert "没有发布" in window.status.text()


def test_window_prefills_notes_and_the_built_installer(app, repo):
    work, _remote = repo
    (work / "dist").mkdir()
    built = _installer(work / "dist")
    w = pg.PublishWindow(cwd=work, version="1.2.0")
    try:
        assert w.ed_notes.toPlainText() == "修了一个 bug"                # 最近一次提交的说明
        assert Path(w.ed_installer.text()) == built                       # dist 里这个版本的安装包
        assert _pump(app, lambda: not w.hashing)
        assert w.ed_sha.text() == hashlib.sha256(built.read_bytes()).hexdigest()
    finally:
        w.close()
