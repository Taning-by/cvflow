"""发现新版本时的弹窗，以及后台检查更新的那个小对象。

下载这一步在浏览器里完成（安装包放在网盘上，程序没法自己去下），所以弹窗做三件事：
告诉用户有新版本和改了什么 → 带他去下载页面 → 下完之后核对文件并启动安装。
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
                               QPushButton, QVBoxLayout)

from .. import __version__, updater
from ..updater import UpdateInfo
from .theme import C, M, ui_font

AUTO_CHECK_KEY = "update/auto_check"
SKIP_KEY = "update/skip_version"


def auto_check_enabled() -> bool:
    return QSettings().value(AUTO_CHECK_KEY, True, type=bool)


def set_auto_check(on: bool) -> None:
    QSettings().setValue(AUTO_CHECK_KEY, bool(on))


def skipped_version() -> str:
    return str(QSettings().value(SKIP_KEY, "") or "")


class UpdateChecker(QObject):
    """在后台线程里查一次更新，结果通过信号回到界面线程。"""

    found = Signal(object)        # UpdateInfo：有新版本
    up_to_date = Signal()         # 已经是最新
    failed = Signal(str)          # 没查成，附原因

    def __init__(self, parent=None, check: Callable[[], UpdateInfo | None] = updater.check) -> None:
        super().__init__(parent)
        self._check = check
        self._thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.busy:
            return False

        def work() -> None:
            try:
                info = self._check()
            except Exception as e:  # noqa: BLE001 - 查更新出任何岔子都不该影响软件本身
                self.failed.emit(updater.describe_error(e))
                return
            if info is None:
                self.up_to_date.emit()
            else:
                self.found.emit(info)

        self._thread = threading.Thread(target=work, name="update-check", daemon=True)
        self._thread.start()
        return True

    def wait(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


def _size_text(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.0f} MB"
    return f"{max(1, n // 1024)} KB"


class UpdateDialog(QDialog):
    """有新版本了：看说明 → 去下载 → 选中下回来的安装包，核对后安装。"""

    #: 用户选的安装包核对通过（或者清单里没有校验值、用户确认照装），主窗口接手关软件和启动安装
    install_requested = Signal(str)
    #: 后台核对完回到界面线程：(文件路径, 错误说明——空表示通过)
    _verified = Signal(str, str)

    def __init__(self, info: UpdateInfo, parent=None, current: str = __version__) -> None:
        super().__init__(parent)
        self.info = info
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self.setWindowTitle("发现新版本")
        self.resize(560, 460)

        lay = QVBoxLayout(self)
        lay.setSpacing(M["gap"])
        head = QLabel(f"CVFlow {info.version} 可以更新了")
        head.setFont(ui_font(M["font"] + 3, bold=True))
        lay.addWidget(head)
        sub = f"当前版本 {current}"
        if info.released:
            sub += f"　·　{info.released} 发布"
        if info.size:
            sub += f"　·　安装包 {_size_text(info.size)}"
        self.subtitle = QLabel(sub)
        self.subtitle.setObjectName("muted")
        lay.addWidget(self.subtitle)

        lay.addWidget(QLabel("更新内容"))
        self.notes = QPlainTextEdit(info.notes or "（这个版本没有写更新说明）")
        self.notes.setReadOnly(True)
        lay.addWidget(self.notes, 1)

        on_quark = "quark" in urlsplit(info.page).netloc.lower()
        where = "夸克网盘" if on_quark else "下载页面"
        steps = f"① 点“{'去夸克下载' if on_quark else '打开下载页面'}”，在{where}里把安装包下到本机"
        if info.filename:
            steps += f"（{info.filename}）"
        if updater.can_install():
            steps += "\n② 下完后点“选择已下载的安装包…”，核对无误后自动开始安装"
        else:
            steps += "\n② 安装包是 Windows 版；源码运行的环境请用 git pull 更新"
        self.steps = QLabel(steps)
        self.steps.setWordWrap(True)
        lay.addWidget(self.steps)

        link_row = QHBoxLayout()
        self.link = QLabel(info.page or "（清单里没有下载地址，请联系开发者）")
        self.link.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.link.setObjectName("muted")
        link_row.addWidget(self.link, 1)
        if info.code:
            self.code = QLabel(f"提取码 {info.code}")
            self.code.setTextInteractionFlags(Qt.TextSelectableByMouse)
            link_row.addWidget(self.code)
        lay.addLayout(link_row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setFont(ui_font(M["font_s"]))
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.status)

        self.btn_skip = QPushButton("跳过这个版本")
        self.btn_skip.setToolTip("这个版本不再自动提示；之后出了更新的版本仍会提示，菜单里也可以随时手动检查")
        self.btn_skip.clicked.connect(self._skip)
        self.btn_later = QPushButton("稍后提醒")
        self.btn_later.setToolTip("下次打开软件时再提示")
        self.btn_later.clicked.connect(self.reject)
        self.btn_pick = QPushButton("选择已下载的安装包…")
        self.btn_pick.clicked.connect(self._pick)
        self.btn_pick.setVisible(updater.can_install())
        self.btn_open = QPushButton("去夸克下载" if on_quark else "打开下载页面")
        self.btn_open.setObjectName("primary")
        self.btn_open.setDefault(True)
        self.btn_open.setEnabled(bool(info.page))
        self.btn_open.clicked.connect(self.open_page)
        buttons = QHBoxLayout()
        buttons.addWidget(self.btn_skip)
        buttons.addWidget(self.btn_later)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_pick)
        buttons.addWidget(self.btn_open)
        lay.addLayout(buttons)

        self._verified.connect(self._on_verified)

    # ---- 状态行 ----
    def _set_status(self, text: str, color: str = "muted") -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {C.get(color, C['muted'])};")

    # ---- 去下载 ----
    def open_page(self) -> None:
        if not self.info.page:
            return
        note = "已在浏览器里打开下载页面。"
        if self.info.code:
            QGuiApplication.clipboard().setText(self.info.code)
            note = f"已在浏览器里打开下载页面，提取码 {self.info.code} 已复制，直接粘贴即可。"
        if not QDesktopServices.openUrl(QUrl(self.info.page)):
            note = "没能打开浏览器，请把上面的地址复制到浏览器里打开。"
        if updater.can_install():
            note += "下完之后回到这里，点“选择已下载的安装包…”。"
        self._set_status(note)

    # ---- 跳过 ----
    def _skip(self) -> None:
        QSettings().setValue(SKIP_KEY, self.info.version)
        self.reject()

    # ---- 核对并安装 ----
    @property
    def verifying(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _pick(self) -> None:
        start = str(Path.home() / "Downloads")
        path, _ = QFileDialog.getOpenFileName(self, "选择下载好的安装包", start, "安装程序 (*.exe);;所有文件 (*)")
        if path:
            self.verify(path)

    def verify(self, path: str) -> None:
        """核对 path 是不是这个版本的安装包（1 GB 的文件要算几秒，放后台），通过后请求安装。"""
        if self.verifying:
            return
        if not self.info.sha256:
            r = QMessageBox.question(
                self, "无法核对安装包",
                "这个版本的清单里没有校验值，软件没法确认这个文件就是发布的安装包。\n"
                "确认它是从上面的下载页面下回来的，仍然继续安装吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r == QMessageBox.Yes:
                self.install_requested.emit(path)
            return
        for b in (self.btn_pick, self.btn_open, self.btn_skip):
            b.setEnabled(False)
        self._set_status("正在核对安装包，文件较大时要等几秒…")
        self._cancel.clear()

        def work() -> None:
            try:
                updater.verify_installer(Path(path), self.info, self._cancel.is_set)
                error = ""
            except Exception as e:  # noqa: BLE001
                error = updater.describe_error(e)
            self._verified.emit(path, error)

        self._thread = threading.Thread(target=work, name="update-verify", daemon=True)
        self._thread.start()

    def _on_verified(self, path: str, error: str) -> None:
        self.btn_pick.setEnabled(True)
        self.btn_skip.setEnabled(True)
        self.btn_open.setEnabled(bool(self.info.page))
        if self._cancel.is_set():
            return
        if error:
            self._set_status(error, "ng")
            return
        self._set_status("核对通过：这就是发布的安装包。", "ok")
        self.install_requested.emit(path)

    def reject(self) -> None:
        self._cancel.set()          # 正在核对时关窗口：让后台线程尽快停下
        super().reject()
