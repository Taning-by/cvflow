"""检查更新的界面：后台检查 → 弹窗 → 去下载 → 选中安装包核对 → 交给主窗口安装。"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from cvflow import updater  # noqa: E402
from cvflow.ui import update_dialog as ud  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "solutions" / "demo_holes.json"

from cvflow.core import registry as _registry  # noqa: E402
# 示例方案用着 examples/plugins 里的节点：相当于软件的插件名单里有这个文件夹，否则示例方案打不开
_registry.load_plugin_dir(ROOT / "examples" / "plugins")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(sys.argv[:1])


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    """把 QSettings 换成内存里的字典：测试不该改到开发者自己机器上的设置。"""
    store: dict = {}

    class FakeSettings:
        def value(self, key, default=None, type=None):  # noqa: A002
            v = store.get(key, default)
            return type(v) if type is not None and v is not None else v

        def setValue(self, key, value):  # noqa: N802
            store[key] = value

    monkeypatch.setattr(ud, "QSettings", FakeSettings)
    return store


def _pump(app, cond=lambda: False, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def _info(tmp_path=None, **kw) -> updater.UpdateInfo:
    base = dict(version="9.9.9", released="2026-12-01", notes="修了硬触发\n加了自动更新",
                page="https://pan.quark.cn/s/abc123", code="x9k2", filename="CVFlow-Setup-9.9.9-x64.exe")
    base.update(kw)
    return updater.UpdateInfo(**base)


def _installer(tmp_path, data=b"MZ" + b"\x01" * 4000):
    p = tmp_path / "CVFlow-Setup-9.9.9-x64.exe"
    p.write_bytes(data)
    return p


# ---------------------------------------------------------------- 后台检查
def test_checker_reports_each_outcome(app):
    got = []
    for check, want in ((lambda: _info(), "found"), (lambda: None, "none"),
                        (lambda: (_ for _ in ()).throw(updater.UpdateError("github.com：连接超时")), "failed")):
        c = ud.UpdateChecker(check=check)
        c.found.connect(lambda i: got.append(("found", i.version)))
        c.up_to_date.connect(lambda: got.append(("none", "")))
        c.failed.connect(lambda why: got.append(("failed", why)))
        n = len(got)
        assert c.start() is True
        assert _pump(app, lambda: len(got) > n)
        assert got[-1][0] == want
    assert got[0] == ("found", "9.9.9") and "连接超时" in got[2][1]


# ---------------------------------------------------------------- 弹窗
def test_dialog_shows_what_the_user_needs(app, monkeypatch):
    monkeypatch.setattr(updater, "can_install", lambda: True)
    dlg = ud.UpdateDialog(_info(size=1_100_000_000), current="1.1.1")
    assert "9.9.9" in dlg.findChildren(type(dlg.subtitle))[0].text()
    assert "1.1.1" in dlg.subtitle.text() and "2026-12-01" in dlg.subtitle.text() and "GB" in dlg.subtitle.text()
    assert dlg.notes.toPlainText() == "修了硬触发\n加了自动更新"
    assert dlg.link.text() == "https://pan.quark.cn/s/abc123" and "x9k2" in dlg.code.text()
    assert dlg.btn_open.text() == "去夸克下载" and "CVFlow-Setup-9.9.9-x64.exe" in dlg.steps.text()
    assert not dlg.btn_pick.isHidden()
    other = ud.UpdateDialog(_info(page="https://example.com/dl", code=""))
    assert other.btn_open.text() == "打开下载页面" and not hasattr(other, "code")


def test_open_page_launches_browser_and_copies_the_code(app, monkeypatch):
    opened = []
    monkeypatch.setattr(ud.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()) or True)
    dlg = ud.UpdateDialog(_info())
    dlg.open_page()
    assert opened == ["https://pan.quark.cn/s/abc123"]
    assert QGuiApplication.clipboard().text() == "x9k2"
    assert "x9k2" in dlg.status.text() and "已复制" in dlg.status.text()


def test_skip_remembers_the_version(app, settings):
    dlg = ud.UpdateDialog(_info())
    dlg.btn_skip.click()
    assert ud.skipped_version() == "9.9.9" and not dlg.isVisible()


def test_verify_passes_the_real_installer_and_requests_install(app, tmp_path):
    p = _installer(tmp_path)
    dlg = ud.UpdateDialog(_info(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), size=p.stat().st_size))
    asked = []
    dlg.install_requested.connect(asked.append)
    dlg.verify(str(p))
    assert _pump(app, lambda: bool(asked))
    assert asked == [str(p)] and "核对通过" in dlg.status.text()


def test_verify_rejects_a_wrong_file_and_does_not_install(app, tmp_path):
    p = _installer(tmp_path)
    dlg = ud.UpdateDialog(_info(sha256="b" * 64, size=p.stat().st_size))
    asked = []
    dlg.install_requested.connect(asked.append)
    dlg.verify(str(p))
    assert _pump(app, lambda: "校验没通过" in dlg.status.text())
    assert asked == [] and dlg.btn_pick.isEnabled()                    # 可以重新选


def test_verify_without_a_checksum_asks_first(app, tmp_path, monkeypatch):
    p = _installer(tmp_path)
    dlg = ud.UpdateDialog(_info())                                     # 清单里没有 sha256
    asked = []
    dlg.install_requested.connect(asked.append)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    dlg.verify(str(p))
    assert asked == []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    dlg.verify(str(p))
    assert asked == [str(p)]


# ---------------------------------------------------------------- 主窗口
@pytest.fixture
def win(app, monkeypatch):
    from cvflow.ui.main_window import MainWindow
    boxes = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: boxes.append(("info", a[2]))))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: boxes.append(("warn", a[2]))))
    w = MainWindow(str(DEMO))
    w.boxes = boxes
    yield w
    w._dirty = False
    if w._update_dialog is not None:
        w._update_dialog.close()
    w.close()


def _run_check(app, w, manual, check):
    w.check_for_updates(manual=manual, check=check)
    w._update_checker.wait()
    _pump(app, timeout=0.2)


def test_auto_check_pops_the_dialog_without_blocking(app, win):
    _run_check(app, win, False, lambda: _info())
    dlg = win._update_dialog
    assert dlg is not None and dlg.isVisible() and not dlg.isModal()
    assert dlg.info.version == "9.9.9"


def test_auto_check_stays_silent_when_offline_or_up_to_date(app, win):
    def offline():
        raise updater.UpdateError("api.github.com：查不到服务器的地址——这台电脑可能没有连外网")
    _run_check(app, win, False, offline)
    _run_check(app, win, False, lambda: None)
    assert win._update_dialog is None and win.boxes == []


def test_manual_check_always_tells_the_result(app, win):
    _run_check(app, win, True, lambda: None)
    assert win.boxes[-1][0] == "info" and "已经是最新版本" in win.boxes[-1][1]

    def offline():
        raise updater.UpdateError("api.github.com：连接超时")
    _run_check(app, win, True, offline)
    assert win.boxes[-1][0] == "warn" and "连接超时" in win.boxes[-1][1]


def test_skipped_version_is_quiet_on_auto_but_shown_on_manual(app, win, settings):
    settings[ud.SKIP_KEY] = "9.9.9"
    _run_check(app, win, False, lambda: _info())
    assert win._update_dialog is None
    _run_check(app, win, False, lambda: _info(version="10.0.0"))       # 更新的版本照常提示
    assert win._update_dialog is not None and win._update_dialog.info.version == "10.0.0"
    win._update_dialog.close()
    win._update_dialog = None
    _run_check(app, win, True, lambda: _info())                        # 手动检查不管"跳过"
    assert win._update_dialog is not None and win._update_dialog.info.version == "9.9.9"


def test_schedule_respects_the_switches(app, win, settings, monkeypatch):
    from PySide6.QtCore import QTimer
    fired = []
    monkeypatch.setattr(QTimer, "singleShot", staticmethod(lambda ms, fn: fired.append(ms)))
    monkeypatch.delenv("CVFLOW_NO_UPDATE_CHECK", raising=False)
    win.schedule_update_check(1234)
    assert fired == [1234]
    win.act_auto_update.setChecked(False)                              # 帮助菜单里关掉
    assert settings[ud.AUTO_CHECK_KEY] is False
    win.schedule_update_check()
    monkeypatch.setenv("CVFLOW_NO_UPDATE_CHECK", "1")
    win.act_auto_update.setChecked(True)
    win.schedule_update_check()
    assert fired == [1234]


def test_auto_check_honours_a_disabled_build(app, win, tmp_path, monkeypatch):
    """给内网客户打的包里放了 enabled=false：启动时不去联网。"""
    cfg = tmp_path / "update.json"
    cfg.write_text('{"enabled": false}')
    monkeypatch.setenv("CVFLOW_UPDATE_CONFIG", str(cfg))
    called = []
    win.check_for_updates(manual=False, check=lambda: called.append(1))
    assert win._update_checker is None and called == []


def test_install_launches_the_installer_then_closes(app, win, tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(updater, "launch_installer", lambda p: launched.append(str(p)))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    win.show()
    win._install_update(str(tmp_path / "setup.exe"))
    assert launched == [] and win.isVisible()                          # 用户说"先不装"
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    win._install_update(str(tmp_path / "setup.exe"))
    assert launched == [str(tmp_path / "setup.exe")] and not win.isVisible()


def test_install_keeps_the_app_open_when_the_installer_does_not_start(app, win, tmp_path, monkeypatch):
    def refuse(p):
        raise updater.UpdateError("安装程序没能启动（没有同意以管理员身份运行）")
    monkeypatch.setattr(updater, "launch_installer", refuse)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    win.show()
    win._install_update(str(tmp_path / "setup.exe"))
    assert win.isVisible() and win.boxes[-1][0] == "warn" and "管理员" in win.boxes[-1][1]
