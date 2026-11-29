"""发布一个新版本：生成版本清单 latest.json，推到 GitHub 的 release-info 分支。

装出去的软件启动时会去读这个分支上的 latest.json，发现版本号比自己大就弹窗提示用户更新。
所以**跑完这个脚本，新版本就算上线了**。完整的发版步骤：

    1. 在 Windows 上打包        .\\packaging\\build.ps1          → dist\\CVFlow-Setup-1.1.3-x64.exe
    2. 把安装包传到夸克网盘，生成分享链接（有效期选"永久"）
    3. 发布清单
       python tools/publish_update.py --link https://pan.quark.cn/s/xxxx --code abcd ^
              --notes "这一版改了什么" --installer dist\\CVFlow-Setup-1.1.3-x64.exe

几个参数：

    --link        下载页面，也就是网盘的分享链接（必填）
    --code        提取码，分享时没设就不用填
    --notes       更新说明，会显示在用户看到的弹窗里；也可以用 --notes-file 指向一个文本文件。
                  都不给就用最近一次提交的说明
    --installer   安装包的路径。给了它，清单里就带上文件名、大小和 SHA-256，用户下完之后软件能核对
                  下回来的是不是这个文件；不给也能发，只是软件核对不了
    --version     版本号，默认读 cvflow/__init__.py 里的
    --dry-run     只把清单打印出来看看，不推送

release-info 分支里只有 latest.json 这一个文件，和代码分支互不相干：发版不会在代码分支上多出提交，
你当前检出的分支、工作区里没提交的改动也都不会被动到。推送走的就是平时 git push 的那条路。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cvflow import __version__, updater  # noqa: E402


def git(*args: str, cwd: Path = ROOT, stdin: str | None = None, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=cwd, input=stdin, capture_output=True, text=True, encoding="utf-8")
    if check and p.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} 失败：\n{p.stderr.strip() or p.stdout.strip()}")
    return p.stdout.strip()


def published(remote: str, branch: str, cwd: Path = ROOT) -> tuple[str, dict | None]:
    """远端 release-info 分支现在的（提交号, 清单内容）；分支还不存在返回 ("", None)。"""
    line = git("ls-remote", remote, f"refs/heads/{branch}", cwd=cwd)
    if not line:
        return "", None
    commit = line.split()[0]
    git("fetch", "--quiet", remote, f"refs/heads/{branch}", cwd=cwd)
    text = subprocess.run(["git", "show", f"{commit}:{updater.MANIFEST_NAME}"], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8")
    try:
        return commit, json.loads(text.stdout) if text.returncode == 0 else None
    except ValueError:
        return commit, None


def push_manifest(manifest: dict, remote: str, branch: str, parent: str, cwd: Path = ROOT) -> str:
    """把清单做成 release-info 分支上的一个新提交并推上去，全程不碰工作区和当前分支。"""
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8", newline="\n") as f:
        f.write(text)
        tmp = f.name
    try:
        blob = git("hash-object", "-w", tmp, cwd=cwd)
    finally:
        os.unlink(tmp)
    tree = git("mktree", cwd=cwd, stdin=f"100644 blob {blob}\t{updater.MANIFEST_NAME}\n")
    args = ["commit-tree", tree, "-m", f"发布 {manifest['version']}"]
    if parent:
        args += ["-p", parent]
    commit = git(*args, cwd=cwd)
    git("push", remote, f"{commit}:refs/heads/{branch}", cwd=cwd)
    return commit


def main(argv: list[str] | None = None, cwd: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description="发布新版本的清单到 release-info 分支",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--link", required=True, help="下载页面（网盘分享链接）")
    ap.add_argument("--code", default="", help="提取码")
    ap.add_argument("--notes", default="", help="更新说明")
    ap.add_argument("--notes-file", default="", help="从文本文件读更新说明（UTF-8）")
    ap.add_argument("--installer", default="", help="安装包路径，用来算文件大小和 SHA-256")
    ap.add_argument("--version", default=__version__, help=f"版本号，默认 {__version__}")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--branch", default=updater.BRANCH)
    ap.add_argument("--dry-run", action="store_true", help="只打印清单，不推送")
    ap.add_argument("--force", action="store_true", help="允许发布比线上更旧的版本、或文件名对不上版本号的安装包")
    a = ap.parse_args(argv)

    notes = a.notes
    if a.notes_file:
        notes = Path(a.notes_file).read_text(encoding="utf-8-sig")
    if not notes.strip():
        notes = git("log", "-1", "--format=%s", cwd=cwd)
        print(f"没给更新说明，用最近一次提交的说明：{notes[:60]}…")

    installer = Path(a.installer) if a.installer else None
    if installer is not None:
        if not installer.is_file():
            raise SystemExit(f"找不到安装包 {installer}")
        if a.version not in installer.name and not a.force:
            raise SystemExit(f"安装包文件名 {installer.name} 里没有版本号 {a.version}——是不是拿错了文件，"
                             "或者忘了改版本号？确认无误就加 --force")
        print(f"正在计算 {installer.name} 的 SHA-256 …")
    else:
        print("提示：没给 --installer，清单里不会有校验值，用户下完之后软件没法核对文件。")

    try:
        manifest = updater.build_manifest(a.version, a.link, a.code, notes,
                                          released=datetime.date.today().isoformat(), installer=installer)
    except ValueError as e:
        raise SystemExit(f"清单内容不对：{e}") from e
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if a.dry_run:
        print("\n（--dry-run：没有推送）")
        return 0

    parent, old = published(a.remote, a.branch, cwd)
    if old and old.get("version"):
        if updater.is_newer(str(old["version"]), a.version) and not a.force:
            raise SystemExit(f"线上已经是 {old['version']}，比要发布的 {a.version} 还新。"
                             "确实要退回旧版本就加 --force（已经升上去的用户不会收到提示）")
        if str(old["version"]) == a.version:
            print(f"线上已经是 {a.version}，这次是更新它的清单（换链接、改说明）。")
    commit = push_manifest(manifest, a.remote, a.branch, parent, cwd)
    print(f"\n已发布 {a.version}（{a.branch} 分支 {commit[:7]}）。")
    print("装出去的软件下次启动时会读到它；GitHub 的缓存可能让它晚几分钟生效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
