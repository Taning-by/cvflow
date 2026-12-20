"""启动时自动运行：设置对话框、启动后自动进入运行模式、没连上的设备继续重试。"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

from cvflow.comm import CommManager
from cvflow.core.events import EventBus

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wait_until(cond, timeout=10.0, app=None) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if app is not None:
            app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


# ---------------------------------------------------------------- 没连上的设备继续重试
@pytest.fixture
def taken_port():
    """一个被别人占着的端口：在上面监听会失败，close() 之后就能用了。"""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    yield s
    s.close()


def server_manager(port: int, **config) -> CommManager:
    mgr = CommManager(EventBus())
    mgr.load_dict({"devices": [{"name": "srv", "kind": "tcp_server", "config": {
        "host": "127.0.0.1", "port": port, "reconnect_s": 0.1, **config}}]})
    return mgr


def test_server_that_failed_at_startup_is_retried(taken_port):
    mgr = server_manager(taken_port.getsockname()[1])
    try:
        assert len(mgr.connect_all()) == 1
        dev = mgr.devices["srv"]
        time.sleep(0.4)
        assert not dev.connected
        assert dev.stats["errors"] == 0                  # 原因没变，不重复报
        taken_port.close()
        assert wait_until(lambda: dev.connected)
        assert wait_until(lambda: not mgr._retry_thread.is_alive())
    finally:
        mgr.shutdown()


def test_retry_respects_auto_reconnect_off(taken_port):
    mgr = server_manager(taken_port.getsockname()[1], auto_reconnect=False)
    try:
        assert mgr.connect_all() and mgr._retry_thread is None
    finally:
        mgr.shutdown()


@pytest.mark.parametrize("how", ["disconnect", "remove", "shutdown"])
def test_retry_stops_when_the_user_gives_up(taken_port, how):
    mgr = server_manager(taken_port.getsockname()[1])
    try:
        mgr.connect_all()
        dev, thread = mgr.devices["srv"], mgr._retry_thread
        {"disconnect": lambda: mgr.disconnect("srv"), "remove": lambda: mgr.remove_device("srv"),
         "shutdown": mgr.shutdown}[how]()
        taken_port.close()
        assert wait_until(lambda: not thread.is_alive())
        assert not dev.connected
    finally:
        mgr.shutdown()


def test_retry_uses_the_edited_config(taken_port):
    mgr = server_manager(taken_port.getsockname()[1])
    try:
        mgr.connect_all()
        mgr.update_device("srv", config={**mgr.devices["srv"].config, "port": 0})
        assert wait_until(lambda: mgr.devices["srv"].connected)
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------- 界面
@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication(sys.argv[:1])
    a.setOrganizationName("cvflow-bbtest")
    a.setApplicationName("cvflow-bbtest")
    return a


@pytest.fixture(autouse=True)
def settings(tmp_path):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    QSettings().clear()


@pytest.fixture
def popups(monkeypatch):
    calls = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, _n=name, **k: calls.append((_n, a[1:]))))
    return calls


def make_solution(path: Path, devices=()) -> Path:
    from cvflow.core import Graph, Solution, registry
    registry.load_builtins()
    sol = Solution("line")
    for name in ("main", "second"):
        g = Graph(name)
        g.add_node(registry.create("source.constant"))
        sol.add_flow(g)
    sol.comm_config["devices"] = list(devices)
    sol.save(path)
    return path


@pytest.fixture
def open_window(app):
    from cvflow.ui.main_window import MainWindow
    opened = []

    def make(path):
        w = MainWindow(str(path))
        w.show()
        opened.append(w)
        return w
    yield make
    for w in opened:
        w._dirty = False
        w.close()
    app.processEvents()


def test_autostart_enters_run_mode_and_runs_continuously(app, popups, open_window, tmp_path):
    from cvflow.ui.autostart import AutoStart
    path = make_solution(tmp_path / "line.json")
    w = open_window(path)
    assert w.begin_autostart(AutoStart(True, str(path), True, "second", 0.02))
    assert wait_until(lambda: not w.mode_switching, app=app)
    assert w.run_mode and w.current_flow == "second"
    assert wait_until(lambda: w.runners["second"].stats.count >= 3, app=app)
    assert w.runners["main"].running and w.runners["main"].stats.count == 0
    assert popups == []


def test_autostart_without_continuous_only_waits_for_triggers(app, popups, open_window, tmp_path):
    from cvflow.ui.autostart import AutoStart
    path = make_solution(tmp_path / "line.json")
    w = open_window(path)
    assert w.begin_autostart(AutoStart(True, str(path)))
    assert wait_until(lambda: not w.mode_switching, app=app)
    assert w.run_mode and not w.continuous.isChecked() and not any(r.continuous for r in w.runners.values())


def test_autostart_problems_do_not_pop_up_and_do_not_block(app, popups, open_window, tmp_path, taken_port, caplog):
    """PLC 端口还用不了时：不弹窗，连续运行照常开始，端口好了自动连上。手动进入时照旧弹窗。"""
    from cvflow.ui.autostart import AutoStart
    path = make_solution(tmp_path / "line.json", [{"name": "srv", "kind": "tcp_server", "config": {
        "host": "127.0.0.1", "port": taken_port.getsockname()[1], "reconnect_s": 0.1}}])
    w = open_window(path)
    assert w.begin_autostart(AutoStart(True, str(path), True, "main", 0.02))
    assert wait_until(lambda: w.runners["main"].stats.count >= 2, app=app)
    assert popups == [] and "有 1 个问题：srv" in caplog.text
    w.toggle_run_mode(False)
    assert wait_until(lambda: not w.mode_switching, app=app)
    w.toggle_run_mode(True)
    assert wait_until(lambda: not w.mode_switching, app=app)
    assert [p[0] for p in popups] == ["warning"]
    taken_port.close()
    assert wait_until(lambda: w.comm.devices["srv"].connected, app=app)


def test_autostart_does_not_run_another_solution_or_when_disabled(app, popups, open_window, tmp_path):
    from cvflow.ui.autostart import AutoStart
    path, other = make_solution(tmp_path / "line.json"), make_solution(tmp_path / "other.json")
    w = open_window(other)
    assert not w.begin_autostart(AutoStart(True, str(path)))
    assert not w.begin_autostart(AutoStart(False, str(other)))
    assert not w.run_mode and not w.mode_switching


def test_autostart_missing_solution_reports_and_stays_in_edit_mode(app, popups, open_window, tmp_path):
    from cvflow.ui.autostart import AutoStart
    gone = tmp_path / "gone.json"
    w = open_window(gone)
    assert not w.begin_autostart(AutoStart(True, str(gone)))
    assert not w.run_mode and [p[0] for p in popups] == ["critical"]


def test_autostart_renamed_flow_still_enters_run_mode(app, popups, open_window, tmp_path, caplog):
    from cvflow.ui.autostart import AutoStart
    path = make_solution(tmp_path / "line.json")
    w = open_window(path)
    assert w.begin_autostart(AutoStart(True, str(path), True, "旧名字", 0.02))
    assert wait_until(lambda: not w.mode_switching, app=app)
    assert w.run_mode and not w.continuous.isChecked() and "没有流程「旧名字」" in caplog.text


def test_dialog_saves_and_loads_back(app, tmp_path):
    from cvflow.ui.autostart import AutoStart, AutoStartDialog
    path = make_solution(tmp_path / "line.json")
    d = AutoStartDialog(None, AutoStart.load(), str(path))
    assert not d.enabled.isChecked() and d.solution.text() == str(path) and not d.solution.isEnabled()
    d.enabled.setChecked(True)
    assert d.solution.isEnabled() and not d.flow.isEnabled()
    d.continuous.setChecked(True)
    d.flow.setCurrentText("second")
    d.interval.setValue(1.25)
    d._try_accept()
    assert d.result() == QDialog.Accepted
    assert AutoStart.load() == AutoStart(True, str(path.resolve()), True, "second", 1.25)
    again = AutoStartDialog(None, AutoStart.load())
    assert again.config() == AutoStart.load()


def test_dialog_refuses_bad_input(app, tmp_path):
    from cvflow.ui.autostart import AutoStart, AutoStartDialog
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    d = AutoStartDialog(None, AutoStart(enabled=True))
    for text, expect in (("", "请选择方案文件"), (str(tmp_path / "no.json"), "找不到"), (str(bad), "有问题")):
        d.solution.setText(text)
        d._try_accept()
        assert expect in d.err.text() and d.result() != QDialog.Accepted
    path = make_solution(tmp_path / "line.json")
    d = AutoStartDialog(None, AutoStart(True, str(path), True, "已删除"))
    d._try_accept()
    assert "流程" in d.err.text()
    assert not AutoStart.load().enabled


def test_only_the_first_instance_counts(app, tmp_path):
    from cvflow.ui.autostart import claim_first_instance
    lock, first = claim_first_instance(str(tmp_path / "lock"))
    assert first and lock is not None
    code = ("import sys; from cvflow.ui.autostart import claim_first_instance as c; "
            "print(c(sys.argv[1])[1])")

    def other() -> str:
        return subprocess.run([sys.executable, "-c", code, str(tmp_path / "lock")], cwd=ROOT, text=True,
                              capture_output=True, timeout=60, check=True).stdout.strip()
    assert other() == "False"
    lock.unlock()
    assert other() == "True"


MAIN = """
import sys, json
from PySide6.QtCore import QSettings, QTimer, QStandardPaths
from PySide6.QtWidgets import QApplication
QStandardPaths.setTestModeEnabled(True)
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, sys.argv[1])
app = QApplication(sys.argv[:1]); app.setApplicationName("CVFlow"); app.setOrganizationName("cvflow")
from cvflow.ui.autostart import AutoStart
AutoStart(True, sys.argv[2], True, "second", 0.02).save()
from cvflow.ui.main_window import MainWindow
from cvflow.ui.app import main
state = {}
def look():
    w = next(x for x in app.topLevelWidgets() if isinstance(x, MainWindow))
    state["n"] = state.get("n", 0) + 1
    done = w.run_mode and not w.mode_switching and w.runners["second"].stats.count >= 2
    if done or state["n"] > (30 if len(sys.argv) > 3 else 1000):
        t.stop()
        print(json.dumps({"run": w.run_mode, "count": w.runners[w.current_flow].stats.count,
                          "file": w.solution.path.name}))
        w._dirty = False; w.close()
t = QTimer(); t.timeout.connect(look); t.start(20)
main(["cvflow"] + sys.argv[3:])
"""


@pytest.mark.parametrize("opened, expect_run", [(None, True), ("other.json", False)])
def test_app_main_runs_the_configured_solution(tmp_path, opened, expect_run):
    """从真正的入口启动：不带方案时打开设置的那个并跑起来；双击打开别的方案时不跑。"""
    path = make_solution(tmp_path / "line.json")
    make_solution(tmp_path / "other.json")
    args = [str(tmp_path / opened)] if opened else []
    env = {**os.environ, "CVFLOW_NO_UPDATE_CHECK": "1", "HOME": str(tmp_path), "XDG_DATA_HOME": str(tmp_path / "data")}
    r = subprocess.run([sys.executable, "-c", MAIN, str(tmp_path / "s"), str(path), *args], cwd=ROOT, env=env,
                       text=True, capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr
    state = json.loads(r.stdout.strip().splitlines()[-1])
    assert state["run"] is expect_run and state["file"] == (opened or "line.json")
    assert (state["count"] >= 2) is expect_run
