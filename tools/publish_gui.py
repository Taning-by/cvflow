"""发版小窗口：粘贴网盘链接、选安装包，自动算 SHA-256、生成清单，点一下发布。

是 ``tools/publish_update.py`` 的窗口版，做的事完全一样（生成 latest.json 推到 release-info 分支），
只是不用敲那一长串命令。Windows 上双击 ``tools\\publish_gui.bat``，或者：

    .venv\\Scripts\\python tools\\publish_gui.py

用法：

    1. 网盘链接：把网盘里"复制链接"得到的整段文字直接粘进来就行，链接和提取码会自动拆开
    2. 安装包：点"浏览…"选，或者把 exe 拖进窗口。选中后在后台算 SHA-256，算完显示在下面
    3. 更新说明：默认填的是最近一次提交的说明，改成给用户看的话
    4. 看一眼最下面的清单预览，点"发布"

不想发布、只要校验值或清单文件：SHA-256 旁边有"复制"，左下角有"另存清单…"。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
import threading
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PySide6.QtCore import Qt, QTimer, QUrl, Signal  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,  # noqa: E402
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget)

import publish_update  # noqa: E402
from cvflow import __version__, updater  # noqa: E402
from cvflow.ui.theme import C, M, mono_font, ui_font  # noqa: E402
from cvflow.ui.update_dialog import _size_text as size_text  # noqa: E402

_URL = re.compile(r"https?://[^\s<>\"'\u0080-\U0010ffff]+")    # 只认 ASCII：紧跟的中文、全角标点都不算
_CODE = re.compile(r"(?:提取码|访问码|密码)\s*[:：]?\s*([0-9A-Za-z]{3,8})")
_PWD = re.compile(r"[?&](?:pwd|passcode|password)=([0-9A-Za-z]{3,8})")


def parse_share(text: str) -> tuple[str, str]:
    """从网盘"复制链接"得到的那段文字里拆出（链接, 提取码）。

    夸克、百度复制出来的都是一段话："我用夸克网盘分享了「xxx」… 链接：https://pan.quark.cn/s/abc 提取码：x9k2"。
    提取码也可能只带在链接里（``?pwd=x9k2``）。拆不出链接时原样返回，由后面的校验去报。
    """
    text = text.strip()
    m = _URL.search(text)
    if not m:
        return text, ""
    link = m.group(0)
    if link != text:                # 夹在一段话里：链接后面紧跟的句号、括号不是它的一部分
        link = link.rstrip(".,;:!?)]}")
    code = _CODE.search(text) or _PWD.search(link)
    return link, code.group(1) if code else ""


class _Cancelled(Exception):
    pass


def hash_file(path: Path, progress=None, cancelled=None) -> tuple[int, int, str]:
    """算 path 的 SHA-256，返回（大小, 修改时间, 校验值）。

    算的过程中文件变了就报错：安装包还在打包、还在复制的时候算出来的值没有用。
    """
    before = path.stat()
    h, done, last = hashlib.sha256(), 0, -1
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            if cancelled is not None and cancelled():
                raise _Cancelled
            h.update(chunk)
            done += len(chunk)
            pct = done * 100 // max(1, before.st_size)
            if progress is not None and pct != last:
                last = pct
                progress(pct)
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns) or done != after.st_size:
        raise OSError("文件在计算过程中变了——是不是还在打包或者还在复制？等它写完再选一次")
    return after.st_size, after.st_mtime_ns, h.hexdigest()


class PublishWindow(QWidget):
    """填链接、选安装包 → 自动算校验值 → 预览清单 → 发布。"""

    _hash_progress = Signal(int, int)      # (第几次计算, 百分比)
    _hash_done = Signal(int, object)       # (第几次计算, (路径, 大小, 修改时间, 校验值) 或 异常)
    _task_done = Signal(object, object, str)   # (回到界面线程后调谁, 结果, 错误说明)

    def __init__(self, parent=None, cwd: Path = ROOT, remote: str = "origin", branch: str = updater.BRANCH,
                 version: str = __version__) -> None:
        super().__init__(parent)
        self.cwd, self.remote, self.branch = Path(cwd), remote, branch
        self._job = 0                                   # 每换一次安装包加一，旧的那次算完也不认
        self._cancel = threading.Event()
        self._hash_thread: threading.Thread | None = None
        self._hashed: tuple[str, int, int, str] | None = None     # 算好的：(路径, 大小, 修改时间, 校验值)
        self._hash_error = ""
        self._task: threading.Thread | None = None
        self._publishing = False
        self._splitting = False
        self._code_from_link = ""                       # 从链接的 ?pwd= 里带出来的提取码，链接再改时跟着改
        self.published_commit = ""                      # 最近一次发布成功的提交号

        self.setWindowTitle("发布新版本 — CVFlow")
        self.setAcceptDrops(True)
        self.resize(720, 700)
        lay = QVBoxLayout(self)
        lay.setSpacing(M["gap"])
        head = QLabel("发布新版本")
        head.setFont(ui_font(M["font"] + 3, bold=True))
        lay.addWidget(head)
        sub = QLabel("先把安装包传到网盘、生成分享链接，再回来填这一页。点“发布”之后，"
                     "装出去的软件下次启动就会提示更新。")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        grid = QGridLayout()
        grid.setHorizontalSpacing(M["gap_l"])
        grid.setVerticalSpacing(M["gap"])
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid, 1)

        self.ed_link = QLineEdit()
        self.ed_link.setPlaceholderText("把网盘“复制链接”得到的整段文字粘进来，链接和提取码会自动拆开")
        self.ed_link.setClearButtonEnabled(True)
        grid.addWidget(QLabel("网盘链接"), 0, 0)
        grid.addWidget(self.ed_link, 0, 1, 1, 2)

        self.ed_code = QLineEdit()
        self.ed_code.setPlaceholderText("没设就留空")
        self.ed_code.setMaximumWidth(140)
        self.ed_version = QLineEdit(version)
        self.ed_version.setMaximumWidth(140)
        self.ed_version.setToolTip("默认读 cvflow/__init__.py 里的版本号")
        row = QHBoxLayout()
        row.addWidget(self.ed_code)
        row.addSpacing(M["gap_l"] * 2)
        row.addWidget(QLabel("版本号"))
        row.addWidget(self.ed_version)
        row.addStretch(1)
        grid.addWidget(QLabel("提取码"), 1, 0)
        grid.addLayout(row, 1, 1, 1, 2)

        self.ed_installer = QLineEdit()
        self.ed_installer.setPlaceholderText("安装包的路径，也可以把 exe 拖进窗口")
        self.ed_installer.setClearButtonEnabled(True)
        self.btn_browse = QPushButton("浏览…")
        grid.addWidget(QLabel("安装包"), 2, 0)
        grid.addWidget(self.ed_installer, 2, 1)
        grid.addWidget(self.btn_browse, 2, 2)

        self.file_note = QLabel("")
        self.file_note.setWordWrap(True)
        self.file_note.setFont(ui_font(M["font_s"]))
        self.file_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        note = QVBoxLayout()
        note.setSpacing(M["gap_s"])
        note.addWidget(self.file_note)
        note.addWidget(self.progress)
        grid.addLayout(note, 3, 1, 1, 2)

        self.ed_sha = QLineEdit()
        self.ed_sha.setReadOnly(True)
        self.ed_sha.setFocusPolicy(Qt.ClickFocus)       # 只读的：按 Tab、别的输入框被锁住时焦点都不落到它上面
        self.ed_sha.setFont(mono_font())
        self.ed_sha.setPlaceholderText("选好安装包后自动算出来")
        self.btn_copy = QPushButton("复制")
        self.btn_copy.setEnabled(False)
        grid.addWidget(QLabel("SHA-256"), 4, 0)
        grid.addWidget(self.ed_sha, 4, 1)
        grid.addWidget(self.btn_copy, 4, 2)

        self.ed_notes = QPlainTextEdit()
        self.ed_notes.setPlaceholderText("这一版改了什么——会原样显示在用户看到的更新弹窗里")
        self.ed_notes.setTabChangesFocus(True)
        grid.addWidget(QLabel("更新说明"), 5, 0, Qt.AlignTop)
        grid.addWidget(self.ed_notes, 5, 1, 1, 2)
        grid.setRowStretch(5, 3)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(mono_font())
        self.preview.setLineWrapMode(QPlainTextEdit.NoWrap)
        grid.addWidget(QLabel("清单预览"), 6, 0, Qt.AlignTop)
        grid.addWidget(self.preview, 6, 1, 1, 2)
        grid.setRowStretch(6, 4)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setFont(ui_font(M["font_s"]))
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.status)

        self.btn_save = QPushButton("另存清单…")
        self.btn_save.setToolTip(f"把清单存成 {updater.MANIFEST_NAME}，不推送——清单放在别的服务器上时用")
        self.btn_publish = QPushButton("发布")
        self.btn_publish.setObjectName("primary")
        self.btn_publish.setMinimumWidth(96)
        buttons = QHBoxLayout()
        buttons.addWidget(self.btn_save)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_publish)
        lay.addLayout(buttons)

        # 输入框自己不接拖放：exe 拖到窗口的哪儿都算选安装包，不会变成一串 file:/// 插进说明里
        for w in (self.ed_link, self.ed_code, self.ed_version, self.ed_installer, self.ed_sha):
            w.setAcceptDrops(False)
        for w in (self.ed_notes, self.preview):
            w.setAcceptDrops(False)
            w.viewport().setAcceptDrops(False)

        self._debounce = QTimer(self)                   # 路径是手敲的时候，停手了再去读文件
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(400)
        self._debounce.timeout.connect(self._installer_changed)
        self.ed_link.textChanged.connect(self._link_changed)
        self.ed_code.textChanged.connect(self._refresh)
        self.ed_version.textChanged.connect(self._refresh)
        self.ed_notes.textChanged.connect(self._refresh)
        self.ed_installer.textChanged.connect(lambda _text: self._debounce.start())
        self.btn_browse.clicked.connect(self._browse)
        self.btn_copy.clicked.connect(self._copy_sha)
        self.btn_save.clicked.connect(self._save)
        self.btn_publish.clicked.connect(self.publish)
        self._hash_progress.connect(self._on_hash_progress)
        self._hash_done.connect(self._on_hash_done)
        self._task_done.connect(self._on_task_done)

        try:    # 和命令行版一样拿最近一次提交的说明打底；这里是先填出来，发布的就是看到的这一段
            self.ed_notes.setPlainText(publish_update.git("log", "-1", "--format=%s", cwd=self.cwd, check=False))
        except OSError:     # 没装 git：说明照样能手写，到发布那一步再报
            pass
        built = sorted((self.cwd / "dist").glob(f"CVFlow-Setup-{version}*.exe"))
        if built:
            self.set_installer(built[-1])
        self._refresh()

    # ---- 取界面上填的东西 ----
    def installer_path(self) -> Path | None:
        text = self.ed_installer.text().strip().strip("\"'").strip()     # Windows"复制文件地址"带一对引号
        if text.startswith("file:"):
            text = QUrl(text).toLocalFile()
        return Path(text) if text else None

    @property
    def hashing(self) -> bool:
        """选了安装包、校验值还没算出来。"""
        return self.installer_path() is not None and self._hashed is None and not self._hash_error

    @property
    def busy(self) -> bool:
        return self._publishing

    def manifest(self) -> dict:
        """按现在填的内容生成清单；填得不对抛 ValueError。安装包的三项只在校验值算好之后才有。"""
        version, link = self.ed_version.text().strip(), self.ed_link.text().strip()
        if not version:
            raise ValueError("先填版本号。")
        if link and urlsplit(link).scheme not in ("http", "https"):
            raise ValueError("网盘链接要以 http:// 或 https:// 开头。")
        m = updater.build_manifest(version, link, self.ed_code.text(), self.ed_notes.toPlainText(),
                                   released=datetime.date.today().isoformat())
        if self._hashed is not None:
            path, size, _mtime, sha = self._hashed
            m.update(filename=Path(path).name, size=size, sha256=sha)
            m = updater.UpdateInfo.from_manifest(m).to_manifest()
        return m

    def _set_status(self, text: str, color: str = "muted") -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {C.get(color, C['muted'])};")

    # ---- 网盘链接：整段粘进来的自动拆开 ----
    def _link_changed(self, text: str) -> None:
        if self._splitting:
            return
        link, code = parse_share(text)
        if link != text.strip():                        # 粘进来的是一整段话：只留链接，提取码填到它那一栏
            self._splitting = True
            try:
                self.ed_link.setText(link)
                self.ed_code.setText(code)
            finally:
                self._splitting = False
        elif code and self.ed_code.text().strip() in ("", self._code_from_link):
            self._code_from_link = code                 # 提取码只带在链接里（?pwd=）；手填过的不动
            self.ed_code.setText(code)
        self._refresh()

    # ---- 安装包：选中就在后台算校验值 ----
    def _browse(self) -> None:
        cur = self.installer_path()
        start = str(cur.parent if cur and cur.parent.is_dir() else self.cwd / "dist")
        path, _ = QFileDialog.getOpenFileName(self, "选择安装包", start, "安装程序 (*.exe);;所有文件 (*)")
        if path:
            self.set_installer(path)

    def set_installer(self, path) -> None:
        self.ed_installer.setText(str(path))
        self._installer_changed()

    def dragEnterEvent(self, event) -> None:
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if files and not self.busy:
            self.set_installer(files[0])
            event.acceptProposedAction()

    def _installer_changed(self) -> None:
        self._debounce.stop()
        self._job += 1
        self._cancel.set()                              # 上一个文件还没算完的话让它停
        self._hashed, self._hash_error = None, ""
        self.ed_sha.clear()
        self.btn_copy.setEnabled(False)
        self.progress.hide()
        path = self.installer_path()
        if path is None:
            self.file_note.setText("")
        elif not path.is_file():
            self._hash_error = f"找不到安装包 {path}"
            self._note(self._hash_error, "ng")
        else:
            self._note(f"正在计算 {path.name} 的 SHA-256 …")
            self.progress.setValue(0)
            self.progress.show()
            job, cancel = self._job, threading.Event()
            self._cancel = cancel

            def work() -> None:
                try:
                    result = (str(path), *hash_file(path, lambda pct: self._hash_progress.emit(job, pct),
                                                    cancel.is_set))
                except _Cancelled:
                    return
                except Exception as e:  # noqa: BLE001 - 读不了、被占用、算到一半变了，都回界面上说
                    result = e
                self._hash_done.emit(job, result)

            self._hash_thread = threading.Thread(target=work, name="publish-hash", daemon=True)
            self._hash_thread.start()
        self._refresh()

    def _note(self, text: str, color: str = "muted") -> None:
        self.file_note.setText(text)
        self.file_note.setStyleSheet(f"color: {C.get(color, C['muted'])};")

    def _on_hash_progress(self, job: int, pct: int) -> None:
        if job == self._job:
            self.progress.setValue(pct)

    def _on_hash_done(self, job: int, result) -> None:
        if job != self._job:
            return
        self.progress.hide()
        if isinstance(result, Exception):
            self._hash_error = f"没能算出校验值：{result}"
            self._note(self._hash_error, "ng")
        else:
            self._hashed = result
            path, size, _mtime, sha = result
            self.ed_sha.setText(sha)
            self.ed_sha.setCursorPosition(0)
            self.btn_copy.setEnabled(True)
            self._note(f"{Path(path).name}　·　{size_text(size)}（{size:,} 字节）", "ok")
        self._refresh()

    def _copy_sha(self) -> None:
        QGuiApplication.clipboard().setText(self.ed_sha.text())
        self._set_status("SHA-256 已复制。")

    # ---- 清单预览和按钮状态 ----
    def _refresh(self, *_args) -> None:
        if self.busy:
            return
        problem, color = "", "muted"
        try:
            manifest = self.manifest()
            self.preview.setPlainText(json.dumps(manifest, ensure_ascii=False, indent=2))
        except ValueError as e:
            manifest, problem, color = None, str(e), "ng"
        if manifest is None:
            pass
        elif not manifest["page"]:
            problem = "先填网盘链接。"
        elif self._hash_error:
            problem, color = self._hash_error, "ng"
        elif self.hashing:
            problem = "等校验值算完就可以发布。"
        elif warnings := self._warnings(manifest):      # 能发，但先让人看见
            problem, color = "注意：" + "；".join(warnings), "warn"
        ready = manifest is not None and bool(manifest["page"]) and not self._hash_error and not self.hashing
        self.btn_publish.setEnabled(ready)
        self.btn_save.setEnabled(ready)
        self._set_status(problem, color)

    def _warnings(self, manifest: dict) -> list[str]:
        out = []
        path = self.installer_path()
        if path is None:
            out.append("没有选安装包，清单里不会有校验值，用户下完之后软件没法核对文件")
        elif manifest["version"] not in path.name:
            out.append(f"安装包文件名 {path.name} 里没有版本号 {manifest['version']}——"
                       "是不是拿错了文件，或者忘了改版本号？")
        if not manifest["notes"]:
            out.append("没有写更新说明")
        return out

    def _still_current(self) -> bool:
        """算好校验值之后安装包有没有被换过（重新打了一次包）；换过就重算，这一次先不往下走。"""
        if self._hashed is None:
            return True
        path, size, mtime, _sha = self._hashed
        try:
            st = Path(path).stat()
            same = (st.st_size, st.st_mtime_ns) == (size, mtime)
        except OSError:
            same = False
        if not same:
            self._installer_changed()
            self._set_status("安装包在算完校验值之后变了，正在重新计算——算完请核对一下再点一次。", "warn")
        return same

    def _save(self) -> None:
        if not self._still_current():
            return
        try:
            manifest = self.manifest()
        except ValueError as e:
            self._set_status(str(e), "ng")
            return
        path, _ = QFileDialog.getSaveFileName(self, "另存清单", str(self.cwd / "dist" / updater.MANIFEST_NAME),
                                              "JSON (*.json)")
        if not path:
            return
        try:    # newline="\n"：Windows 上也按原样写，和推到分支上的那一份逐字节相同
            Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                                  newline="\n")
        except OSError as e:
            self._set_status(f"没能写入 {path}：{e}", "ng")
            return
        self._set_status(f"清单已存到 {path}（只是存了文件，没有发布）。")

    # ---- 发布 ----
    def publish(self) -> None:
        if self.busy or self.hashing or not self._still_current():
            return
        try:
            manifest = self.manifest()
        except ValueError as e:
            self._set_status(str(e), "ng")
            return
        if not manifest["page"]:
            self._set_status("先填网盘链接。", "ng")
            return
        warnings = self._warnings(manifest)
        text = f"确定发布 {manifest['version']} 吗？\n发布之后，装出去的软件下次启动就会提示更新。"
        if warnings:
            text += "\n\n注意：\n" + "\n".join(f"· {w}" for w in warnings)
        if QMessageBox.question(self, "发布新版本", text, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No if warnings else QMessageBox.Yes) != QMessageBox.Yes:
            return
        self._set_busy(True)
        self._set_status("正在读取线上现在的清单…")
        self._run(lambda: publish_update.published(self.remote, self.branch, self.cwd),
                  partial(self._on_online, manifest))

    def _on_online(self, manifest: dict, result, error: str) -> None:
        if error:
            self._finish(f"没能读到线上的清单，没有发布。\n{error}", "ng")
            return
        parent, old = result
        online = str((old or {}).get("version") or "")
        try:
            backwards = bool(online) and updater.is_newer(online, manifest["version"])
        except ValueError:      # 线上的版本号认不出来：当它不存在，照常发
            backwards = False
        if backwards and QMessageBox.question(
                self, "线上的版本更新",
                f"线上已经是 {online}，比要发布的 {manifest['version']} 还新。\n"
                "确实要退回旧版本吗？已经升上去的用户不会收到提示。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            self._finish("没有发布。")
            return
        self._set_status("正在推送…")
        self._run(lambda: publish_update.push_manifest(manifest, self.remote, self.branch, parent, self.cwd),
                  partial(self._on_pushed, manifest, online))

    def _on_pushed(self, manifest: dict, online: str, commit, error: str) -> None:
        if error:
            self._finish(f"发布失败。\n{error}", "ng")
            return
        self.published_commit = commit
        what = "更新了它的清单" if online == manifest["version"] else "已发布"
        self._finish(f"{manifest['version']} {what}（{self.branch} 分支 {commit[:7]}）。"
                     "装出去的软件下次启动时会读到它；GitHub 的缓存可能让它晚几分钟生效。", "ok")

    def _run(self, fn, then) -> None:
        """在后台跑 fn（都是要联网的 git 命令），跑完回到界面线程调 then(结果, 错误说明)。"""
        def work() -> None:
            try:
                result, error = fn(), ""
            except (Exception, SystemExit) as e:  # noqa: BLE001 - publish_update 里 git 失败抛的是 SystemExit
                result, error = None, str(e) or type(e).__name__
            self._task_done.emit(then, result, error)

        self._task = threading.Thread(target=work, name="publish-push", daemon=True)
        self._task.start()

    def _on_task_done(self, then, result, error: str) -> None:
        then(result, error)

    def _finish(self, text: str, color: str = "muted") -> None:
        self._set_busy(False)
        self._refresh()
        self._set_status(text, color)

    def _set_busy(self, on: bool) -> None:
        self._publishing = on
        for w in (self.ed_link, self.ed_code, self.ed_version, self.ed_installer, self.ed_notes,
                  self.btn_browse, self.btn_save, self.btn_publish):
            w.setEnabled(not on)

    def closeEvent(self, event) -> None:
        if self.busy:               # 推到一半关窗口会把 git 掐在半路
            self._set_status("正在发布，等它做完再关。", "warn")
            event.ignore()
            return
        self._cancel.set()
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="发布新版本（窗口版）")
    ap.add_argument("installer", nargs="?", default="", help="安装包路径（把 exe 拖到 publish_gui.bat 上就是它）")
    ap.add_argument("--link", default="", help="网盘分享链接")
    ap.add_argument("--code", default="", help="提取码")
    a = ap.parse_args(argv)

    from cvflow.ui.theme import app_icon, apply_theme
    app = QApplication.instance() or QApplication(sys.argv[:1])
    apply_theme(app)
    app.setWindowIcon(app_icon())
    win = PublishWindow()
    if a.link:
        win.ed_link.setText(a.link)
    if a.code:
        win.ed_code.setText(a.code)
    if a.installer:
        win.set_installer(a.installer)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
