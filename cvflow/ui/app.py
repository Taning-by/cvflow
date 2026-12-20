"""Application entry point."""
from __future__ import annotations

import logging
import sys


def install_qt_translations(app) -> None:
    """加载 Qt 自带的中文翻译，使 OK/Cancel 等标准按钮和对话框显示中文。"""
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
    path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for name in ("qtbase", "qt"):
        tr = QTranslator(app)
        if tr.load(QLocale("zh_CN"), name, "_", path):
            app.installTranslator(tr)


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    from PySide6.QtWidgets import QApplication
    from .autostart import AutoStart, claim_first_instance
    from .main_window import MainWindow
    from .theme import apply_theme

    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("CVFlow")
    app.setOrganizationName("cvflow")
    apply_theme(app)
    install_qt_translations(app)
    path = next((a for a in argv[1:] if a.endswith(".json")), None)
    lock, first = claim_first_instance()       # lock 要留到软件退出
    auto = AutoStart.load()
    if path is None and auto.enabled and first:
        path = auto.solution                   # 固定用设置的方案，不用上次打开的
    win = MainWindow(path)
    win.show()
    if first:
        win.begin_autostart(auto)
    elif auto.enabled:
        logging.getLogger("cvflow.ui").warning("已经有一个 CVFlow 在运行，这一个不自动运行")
    win.schedule_update_check()       # 过几秒在后台看看有没有新版本，没外网就安静跳过
    code = app.exec()
    if lock is not None:
        lock.unlock()
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
