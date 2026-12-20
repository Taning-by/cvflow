"""界面黑盒测试：通过用户可见的操作（菜单、工具栏、鼠标、键盘、对话框、表格编辑）驱动界面，
检查用户可见的结果。测试函数命名 test_ui_<功能区>_<场景>，报告脚本据此归类。
功能区：startup file flow palette editor params script run image results variables log comm camera plugins help
"""
from __future__ import annotations

import json
import logging
import os
import sys

import numpy as np
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QDropEvent, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QLabel,  # noqa: E402
                               QLineEdit, QMenu, QPlainTextEdit, QPushButton, QSpinBox)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "solutions" / "demo_holes.json"

from cvflow.core import registry as _registry  # noqa: E402
# 示例方案用着 examples/plugins 里的节点：相当于软件的插件名单里有这个文件夹，否则示例方案打不开
_registry.load_plugin_dir(ROOT / "examples" / "plugins")


# ---------------------------------------------------------------- 公共夹具
@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication(sys.argv[:1])
    a.setOrganizationName("cvflow-bbtest")
    a.setApplicationName("cvflow-bbtest")
    from cvflow.ui.theme import apply_theme
    apply_theme(a)
    return a


@pytest.fixture
def settings(app, tmp_path):
    """把 QSettings 隔离到临时目录，测试之间不共享“上次打开的文件”等状态。"""
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    QSettings().clear()
    yield QSettings()


class Modal:
    """记录模态对话框调用并立即返回预设值（离屏环境里真正弹窗会阻塞）。"""

    def __init__(self):
        self.calls: list[tuple] = []
        self.answers: dict = {}

    def stub(self, name, default):
        def fn(*a, **k):
            self.calls.append((name, a[1:] if a and not isinstance(a[0], str) else a))
            v = self.answers.get(name, default)
            return v() if callable(v) else v
        return staticmethod(fn)

    def texts(self, name):
        return [" ".join(str(x) for x in c[1]) for c in self.calls if c[0] == name]


@pytest.fixture
def modal(monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    from cvflow.ui import camera_dialog, comm_panel, main_window, param_panel, variables_panel
    m = Modal()
    for mod in (main_window, comm_panel, camera_dialog, variables_panel, param_panel):
        for cls_name, attrs in (("QMessageBox", {"information": QMessageBox.Ok, "warning": QMessageBox.Ok,
                                                 "critical": QMessageBox.Ok, "question": QMessageBox.Yes, "about": None}),
                                ("QFileDialog", {"getOpenFileName": ("", ""), "getSaveFileName": ("", ""), "getExistingDirectory": ""}),
                                ("QInputDialog", {"getText": ("", False)})):
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            for attr, default in attrs.items():
                monkeypatch.setattr(cls, attr, m.stub(attr, default))
    return m


def pump(app, ms=0):
    """处理事件并等待 ms 毫秒（手动循环，不依赖 QTest.qWait 在离屏平台上的行为）。"""
    app.processEvents()
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def wait_mode(win, app, timeout=10.0):
    """进出运行模式是在后台做的：等它做完、界面收好尾。"""
    end = time.monotonic() + timeout
    while win.mode_switching and time.monotonic() < end:
        pump(app, 20)
    pump(app)
    assert not win.mode_switching, "运行模式切换没有在限定时间内完成"


def plain(text: str) -> str:
    import re
    return re.sub(r"<[^>]+>|&nbsp;", " ", text)


def spin(panel, label_text):
    w = param_widget(panel, label_text)
    return w if isinstance(w, (QSpinBox, QDoubleSpinBox)) else w.findChild(QSpinBox) or w.findChild(QDoubleSpinBox)


@pytest.fixture
def win(app, settings, modal):
    from cvflow.ui.main_window import MainWindow
    w = MainWindow(str(DEMO))
    w.resize(1500, 920)
    w.show()
    w.autorun.setChecked(False)
    pump(app)
    yield w
    w._dirty = False
    w.toggle_run_mode(False)
    w.close()
    pump(app)


# ---------------------------------------------------------------- 操作工具（只用用户可见的途径）
def action(widget, text: str):
    for a in widget.findChildren(type(widget.menuBar().actions()[0])) if hasattr(widget, "menuBar") else []:
        if a.text() == text:
            return a
    raise LookupError(text)


def menu_action(win, menu_text: str, item_text: str):
    for m in win.menuBar().actions():
        if m.text() == menu_text:
            for a in m.menu().actions():
                if a.text() == item_text:
                    return a
    raise LookupError(f"{menu_text} > {item_text}")


def toolbar_action(win, text: str):
    for a in win.findChild(type(win.children()[0]), "toolbar_main").actions() if False else win.toolbar_actions():
        if a.text() == text:
            return a
    raise LookupError(text)


def button(parent, text: str) -> QPushButton:
    for b in parent.findChildren(QPushButton):
        if b.text() == text and b.isVisibleTo(parent):
            return b
    raise LookupError(text)


def param_widget(panel, label_text: str):
    """参数面板里某个标签对应的编辑控件。"""
    for form in panel.widget().findChildren(QFormLayout):
        for row in range(form.rowCount()):
            lab = form.itemAt(row, QFormLayout.LabelRole)
            fld = form.itemAt(row, QFormLayout.FieldRole)
            if lab and fld and isinstance(lab.widget(), QLabel) and lab.widget().text() == label_text:
                return fld.widget()
    raise LookupError(label_text)


def mouse(app, widget, kind, pos: QPoint, button=Qt.LeftButton, buttons=None, mods=Qt.NoModifier):
    buttons = button if buttons is None else buttons
    if kind == QEvent.MouseButtonRelease:
        buttons = Qt.NoButton
    ev = QMouseEvent(kind, QPointF(pos), widget.mapToGlobal(pos).toPointF(), button, buttons, mods)
    app.sendEvent(widget, ev)
    app.processEvents()


def drag(app, widget, p1: QPoint, p2: QPoint, button=Qt.LeftButton, steps=6):
    mouse(app, widget, QEvent.MouseButtonPress, p1, button)
    for i in range(1, steps + 1):
        p = QPoint(p1.x() + (p2.x() - p1.x()) * i // steps, p1.y() + (p2.y() - p1.y()) * i // steps)
        mouse(app, widget, QEvent.MouseMove, p, Qt.NoButton, button)
    mouse(app, widget, QEvent.MouseButtonRelease, p2, button)


def view_pos(view, scene_pt: QPointF) -> QPoint:
    return view.mapFromScene(scene_pt)


def node_by_name(win, name):
    return win.solution.flows[win.current_flow].find_by_name(name)


def node_item(win, name):
    return win.scene.node_items[node_by_name(win, name).id]


# =============================================================== 启动
def test_ui_startup_layout_and_title(win):
    assert "demo_holes.json" in win.windowTitle()
    titles = {d.windowTitle() for d in win.findChildren(__import__("PySide6.QtWidgets", fromlist=["QDockWidget"]).QDockWidget)}
    assert {"节点库", "参数", "输出"} <= titles                      # 左 / 右 / 底 三个停靠面板
    assert win.center.count() == 3                                  # 中央：图像、流程、脚本三个工作区
    assert win.center.widget(0) is win.image_pane and win.center.widget(1) is win.flow_pane
    assert win.center.widget(2) is win.code_pane and win.code_pane.isHidden()   # 脚本区按需出现
    assert win._visible_panes() == [0, 1]
    assert win.image_view.isVisible() and win.view.isVisible()
    assert [win.bottom_tabs.tabText(i) for i in range(win.bottom_tabs.count())] == ["结果", "通信", "变量", "日志"]
    assert win.flow_combo.currentText() == "main" and win.flow_combo.count() == 2
    assert len(win.scene.node_items) == 12 and len(win.scene.link_items) == 14
    assert win.status_run.text() == "编辑模式"


def test_ui_startup_panels_stay_resizable_with_long_titles(win, app):
    """面板之间的分隔条必须一直拖得动（回归）。

    曾经的问题：工作区标题栏里的普通 QLabel 最小宽度等于整行文字宽度，运行一次、
    选中一个名字长的节点之后，中央区的最小宽度被撑到和实际宽度一样，分隔条就彻底拖不动了。
    """
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    win.image_title.setText("一个名字特别长的检测节点" * 4 + "（4096×3000，第 123456 帧） · 输入 8")
    win.flow_info.setText("节点与连线统计" * 12)
    win.pixel_label.setText("x=4095 y=2999 value=(255, 255, 255)")
    pump(app)
    assert win.centralWidget().minimumSizeHint().width() <= 480      # 中央区能缩，分隔条才有行程

    before = win.dock_palette.width()
    sep_x = win.dock_palette.geometry().right() + 3                  # 节点库与中央区之间的分隔条
    y = win.dock_palette.geometry().center().y()
    drag(app, win, QPoint(sep_x, y), QPoint(sep_x + 150, y))
    pump(app)
    assert win.dock_palette.width() >= before + 100                  # 真的被拖宽了
    assert win.image_title.text().startswith("一个名字特别长的检测节点")   # 完整文字仍可读取


def test_ui_startup_without_file_reopens_last(app, settings, modal):
    from cvflow.ui.main_window import MainWindow
    w = MainWindow(str(DEMO)); w.close(); pump(app)
    w2 = MainWindow(None); pump(app)
    try:
        assert w2.solution.path is not None and w2.solution.path.name == "demo_holes.json"
    finally:
        w2.close(); pump(app)
    settings.clear()
    w3 = MainWindow(None); pump(app)
    try:
        assert w3.solution.path is None and win_title_has(w3, "untitled") and len(w3.scene.node_items) == 0
    finally:
        w3.close(); pump(app)


def win_title_has(w, text):
    return text in w.windowTitle()


# =============================================================== 文件
def test_ui_file_new_open_save_saveas_recent(win, modal, tmp_path, app):
    # 另存为 → 文件生成、标题变化、不再带 *
    out = tmp_path / "copy.json"
    modal.answers["getSaveFileName"] = (str(out), "")
    menu_action(win, "文件(&F)", "另存为(&A)…").trigger(); pump(app)
    assert out.exists() and win.windowTitle().endswith("copy.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert {f["name"] for f in data["flows"]} == {"main", "learning"}
    # 修改后标题带 *，保存后消失
    win.scene.add_node("preprocess.blur", QPointF(0, 0)); pump(app)
    assert win.windowTitle().endswith("*")
    menu_action(win, "文件(&F)", "保存").trigger(); pump(app)
    assert not win.windowTitle().endswith("*")
    assert any(n["type"] == "preprocess.blur" for n in json.loads(out.read_text(encoding="utf-8"))["flows"][0]["nodes"])
    # 最近打开列出该文件
    recent = menu_action(win, "文件(&F)", "最近打开").menu()
    recent.aboutToShow.emit(); pump(app)
    assert any(a.text() == str(out.resolve()) for a in recent.actions())
    # 新建 → 空方案
    menu_action(win, "文件(&F)", "新建").trigger(); pump(app)
    assert len(win.scene.node_items) == 0 and "untitled" in win.windowTitle()
    # 打开 → 回到示例
    modal.answers["getOpenFileName"] = (str(DEMO), "")
    menu_action(win, "文件(&F)", "打开…").trigger(); pump(app)
    assert len(win.scene.node_items) == 12 and "demo_holes" in win.windowTitle()
    # 打开失败 → 错误提示
    modal.answers["getOpenFileName"] = (str(tmp_path / "nope.json"), "")
    menu_action(win, "文件(&F)", "打开…").trigger(); pump(app)
    assert modal.texts("critical") and "打开失败" in modal.texts("critical")[-1]


def test_ui_file_close_with_unsaved_changes_asks(win, modal, app):
    from PySide6.QtWidgets import QMessageBox
    win.scene.add_node("preprocess.blur", QPointF(0, 0)); pump(app)
    modal.answers["question"] = QMessageBox.Cancel
    assert win.close() is False and win.isVisible()
    modal.answers["question"] = QMessageBox.Discard
    assert win.close() is True


def test_ui_file_create_shortcut_menu(win, modal, monkeypatch, app):
    from cvflow import launcher
    monkeypatch.setattr(launcher, "create_shortcut", lambda sol=None, name="CVFlow": Path("/tmp/CVFlow.desktop"))
    menu_action(win, "文件(&F)", "创建桌面快捷方式…").trigger(); pump(app)
    assert modal.texts("information") and "CVFlow.desktop" in modal.texts("information")[-1]


# =============================================================== 流程
def test_ui_flow_add_rename_remove_switch_validate(win, modal, app):
    modal.answers["getText"] = ("检测2", True)
    menu_action(win, "流程(&L)", "").trigger() if False else None
    win.act_add_flow.trigger(); pump(app)
    assert win.flow_combo.currentText() == "检测2" and len(win.scene.node_items) == 0 and "检测2" in win.solution.flows
    modal.answers["getText"] = ("检测3", True)
    menu_action(win, "流程(&L)", "重命名流程…").trigger(); pump(app)
    assert "检测3" in win.solution.flows and win.flow_combo.currentText() == "检测3"
    # 在空流程里放一个阈值节点（输入未连接）→ 检查流程给出提示
    win.scene.add_node("preprocess.threshold", QPointF(0, 0)); pump(app)
    menu_action(win, "流程(&L)", "检查流程").trigger(); pump(app)
    assert "未连接" in modal.texts("information")[-1]
    win.flow_combo.setCurrentText("main"); pump(app)
    assert len(win.scene.node_items) == 12
    win.flow_combo.setCurrentText("检测3"); pump(app)
    win.act_del_flow.trigger(); pump(app)
    assert "检测3" not in win.solution.flows and win.flow_combo.count() == 2


# =============================================================== 节点库
def test_ui_palette_filter_and_double_click_adds_node(win, app):
    tree = win.palette.tree
    win.palette.filter.setText("二维码"); pump(app)
    visible = [tree.topLevelItem(i).child(j).text(0) for i in range(tree.topLevelItemCount())
               for j in range(tree.topLevelItem(i).childCount()) if not tree.topLevelItem(i).child(j).isHidden() and not tree.topLevelItem(i).isHidden()]
    assert visible == ["二维码"]
    win.palette.filter.setText(""); pump(app)
    item = next(tree.topLevelItem(i).child(j) for i in range(tree.topLevelItemCount()) for j in range(tree.topLevelItem(i).childCount())
                if tree.topLevelItem(i).child(j).text(0) == "二维码")
    tree.scrollToItem(item)
    before = len(win.scene.node_items)
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, tree.visualItemRect(item).center())
    QTest.mouseDClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, tree.visualItemRect(item).center()); pump(app)
    assert len(win.scene.node_items) == before + 1
    assert node_by_name(win, "二维码") is not None and win.param_panel._node.type_id == "analysis.qrcode"


def test_ui_palette_drag_drop_into_editor(win, app):
    from cvflow.ui.node_editor.view import MIME
    mime = QMimeData(); mime.setData(MIME, b"preprocess.canny")
    before = len(win.scene.node_items)
    ev = QDropEvent(QPointF(200, 150), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    win.view.dropEvent(ev); pump(app)      # 离屏平台没有真实拖放会话，直接把放下事件交给视图
    assert len(win.scene.node_items) == before + 1
    n = node_by_name(win, "Canny 边缘")
    assert n is not None and abs(n.position[0] - win.view.mapToScene(QPoint(200, 150)).x()) < 1


# =============================================================== 节点编辑器
def test_ui_editor_select_move_delete_node(win, app):
    view = win.view
    item = node_item(win, "灰度")
    center = view_pos(view, item.mapToScene(QPointF(80, 12)))
    mouse(app, view.viewport(), QEvent.MouseButtonPress, center); mouse(app, view.viewport(), QEvent.MouseButtonRelease, center)
    assert win.param_panel._node.name == "灰度" and item.isSelected()
    start = list(item.node.position)
    drag(app, view.viewport(), center, QPoint(center.x() + 60, center.y() + 40))
    assert item.node.position[0] > start[0] + 30 and item.node.position[1] > start[1] + 20
    n_links = len(win.scene.link_items)
    QTest.keyClick(view, Qt.Key_Delete); pump(app)
    assert node_by_name(win, "灰度") is None and len(win.scene.link_items) < n_links


def test_ui_editor_connect_ports_by_drag_and_reject_type_mismatch(win, app):
    view = win.view
    win.scene.add_node("preprocess.canny", QPointF(600, 450)); pump(app)
    src = node_item(win, "取图").outputs["image"]
    dst = node_item(win, "Canny 边缘").inputs["image"]
    before = len(win.scene.link_items)
    drag(app, view.viewport(), view_pos(view, src.scene_center()), view_pos(view, dst.scene_center()))
    assert len(win.scene.link_items) == before + 1
    g = win.solution.flows["main"]
    assert any(l.dst_node == node_by_name(win, "Canny 边缘").id and l.src_node == node_by_name(win, "取图").id for l in g.links)
    # 类型不匹配：STRING(path) → IMAGE 输入
    src2 = node_item(win, "取图").outputs["path"]
    drag(app, view.viewport(), view_pos(view, src2.scene_center()), view_pos(view, dst.scene_center()))
    assert len(win.scene.link_items) == before + 1 and "类型不匹配" in win.statusBar().currentMessage()
    # 把已有的输入连线拖到空白处 → 断开
    drag(app, view.viewport(), view_pos(view, dst.scene_center()), view_pos(view, dst.scene_center() + QPointF(0, 120)))
    assert len(win.scene.link_items) == before


def test_ui_editor_context_menu_add_duplicate_disable(win, app):
    view = win.view
    empty = QPoint(40, 40)
    mouse(app, view.viewport(), QEvent.MouseButtonPress, empty, Qt.RightButton); mouse(app, view.viewport(), QEvent.MouseButtonRelease, empty, Qt.RightButton)
    menus = [m for m in view.findChildren(QMenu) if m.isVisible()]
    assert menus
    add = next(a for a in menus[0].actions() if a.text() == "添加节点").menu()
    cat = next(a for a in add.actions() if a.text() == "预处理").menu()
    before = len(win.scene.node_items)
    next(a for a in cat.actions() if a.text() == "滤波").trigger(); menus[0].close(); pump(app)
    assert len(win.scene.node_items) == before + 1 and node_by_name(win, "滤波") is not None
    # 在节点上右键 → 复制 / 禁用
    item = node_item(win, "滤波")
    p = view_pos(view, item.mapToScene(QPointF(80, 12)))
    mouse(app, view.viewport(), QEvent.MouseButtonPress, p, Qt.RightButton); mouse(app, view.viewport(), QEvent.MouseButtonRelease, p, Qt.RightButton)
    menus = [m for m in view.findChildren(QMenu) if m.isVisible()]
    next(a for a in menus[0].actions() if a.text() == "复制").trigger(); menus[0].close(); pump(app)
    assert node_by_name(win, "滤波 2") is not None
    mouse(app, view.viewport(), QEvent.MouseButtonPress, p, Qt.RightButton); mouse(app, view.viewport(), QEvent.MouseButtonRelease, p, Qt.RightButton)
    menus = [m for m in view.findChildren(QMenu) if m.isVisible()]
    next(a for a in menus[0].actions() if a.text() == "禁用").trigger(); menus[0].close(); pump(app)
    assert item.node.enabled is False


def test_ui_editor_duplicate_carries_params_code_and_ports(win, app):
    """右键「复制」出来的节点要和原来的一模一样：参数、脚本代码、端口个数都带过去（回归）。

    曾经的问题：先放一个默认节点、再把参数换掉——画布上的端口和参数面板都停在默认值上，
    面板里显示的是默认代码，看上去等于新建了一个节点。
    """
    from cvflow.ui.code_editor import CodeEditor
    view = win.view
    code = "def process(ctx, inputs, params, state):\n    return {'out1': 42}\n"
    src = win.scene.add_node("script.python", QPointF(-300, 260)); pump(app)
    for name, value in (("code", code), ("input_count", 1), ("output_count", 6)):
        win._on_param_changed(src.id, name, value)
    pump(app)
    src.state["calib"] = {"h": [1.0, 2.0]}
    cam = node_by_name(win, "取图")
    win.graph.add_link(cam.id, "image", src.id, "image")
    win.scene.set_graph(win.graph); pump(app)
    links_before = len(win.graph.links)

    item = win.scene.node_items[src.id]
    p = view_pos(view, item.mapToScene(QPointF(80, 12)))
    mouse(app, view.viewport(), QEvent.MouseButtonPress, p, Qt.RightButton); mouse(app, view.viewport(), QEvent.MouseButtonRelease, p, Qt.RightButton)
    menus = [m for m in view.findChildren(QMenu) if m.isVisible()]
    next(a for a in menus[0].actions() if a.text() == "复制").trigger(); menus[0].close(); pump(app)

    new = node_by_name(win, f"{src.name} 2")
    assert new is not None and new.id != src.id and type(new) is type(src)
    assert new.values == src.values and new.get("code") == code
    assert new.position == [src.position[0] + 30, src.position[1] + 30]
    # 端口跟着参数走：节点上、画布上都是 1 进 6 出，不是默认的 4 进 4 出
    assert [p.name for p in new.inputs] == ["image", "in1"]
    assert [p.name for p in new.outputs] == ["image"] + [f"out{i}" for i in range(1, 7)]
    new_item = win.scene.node_items[new.id]
    assert list(new_item.inputs) == ["image", "in1"] and "out6" in new_item.outputs
    # 复制出来就选中它，参数面板显示的是带过来的值
    assert win.selected_node == new.id and new_item.isSelected()
    assert spin(win.param_panel, "输入个数").value() == 1 and spin(win.param_panel, "输出个数").value() == 6
    assert win.param_panel.findChild(CodeEditor).toPlainText() == code
    # 节点状态也带过去，但两个节点各用各的；连线不带
    assert new.state == {"calib": {"h": [1.0, 2.0]}}
    new.state["calib"]["h"].append(3.0); new.set("output_count", 2)
    assert src.state["calib"]["h"] == [1.0, 2.0] and src.get("output_count") == 6
    assert len(win.graph.links) == links_before and not win.graph.input_links(new.id)
    # 运行模式下流程是锁住的：不能复制
    count = len(win.graph.nodes)
    win.scene.set_locked(True)
    assert win.scene.duplicate_node(src.id) is None and len(win.graph.nodes) == count
    win.scene.set_locked(False)


def test_ui_editor_clicking_a_partly_visible_node_does_not_move_it(win, app):
    """放大后点选一个只露出一半的节点：视图不该滚动，节点也不该被挪走（回归）。

    曾经的问题：选中时会把节点滚进可视区，滚动改变了光标与场景的对应关系，
    接着一两像素的手抖就把刚点中的节点拖出几百个单位。
    """
    view = win.view
    target = node_by_name(win, "阈值")
    item = win.scene.node_items[target.id]
    win.scene.select_node(node_by_name(win, "取图").id)         # 先选中另一个节点
    pump(app)
    view.set_zoom(1.5)                                          # 放大到局部
    view.centerOn(item)
    pump(app)
    # 把目标推到窗口右边缘：右半边伸到视野外，左半边还能点
    view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() - (view.viewport().width() // 2 - 100))
    pump(app)
    visible = view.mapToScene(view.viewport().rect()).boundingRect()
    assert not visible.contains(item.sceneBoundingRect())       # 前提：节点确实只露出一部分

    before_pos = list(target.position)
    before_scroll = (view.horizontalScrollBar().value(), view.verticalScrollBar().value())
    p = view_pos(view, item.mapToScene(QPointF(30, 12)))       # 点它露在外面的标题栏
    assert view.viewport().rect().contains(p)
    drag(app, view.viewport(), p, QPoint(p.x() + 3, p.y() + 2), steps=1)   # 带 3px 手抖的点击
    pump(app)

    assert win.param_panel._node is target                     # 确实选中了它
    assert (view.horizontalScrollBar().value(), view.verticalScrollBar().value()) == before_scroll
    assert max(abs(a - b) for a, b in zip(target.position, before_pos)) < 8   # 只跟着手抖几像素


def test_ui_editor_zoom_and_fit(win, app):
    view = win.view
    from PySide6.QtGui import QWheelEvent
    s0 = view.transform().m11()
    ev = QWheelEvent(QPointF(300, 300), view.mapToGlobal(QPoint(300, 300)).toPointF(), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
    app.sendEvent(view.viewport(), ev); pump(app)
    assert view.transform().m11() > s0
    QTest.keyClick(view, Qt.Key_F); pump(app)
    assert view.transform().m11() <= 1.0


def test_ui_editor_far_away_nodes_can_be_scrolled_into_view(win, app):
    """节点摆在画布老边界 (-2000, -2000)～(4000, 4000) 外面：滚到头要能完整看到，不被滚动条挡住。"""
    view = win.view
    left, low = node_item(win, "灰度"), node_item(win, "孔")
    left.node.position = [-4200.0, 0.0]
    low.node.position = [0.0, 5200.0]
    win._set_current_flow(win.current_flow); pump(app)          # 重新打开这个流程，和打开方案时一样
    left, low = node_item(win, "灰度"), node_item(win, "孔")
    view.set_zoom(0.5); pump(app)
    h, v = view.horizontalScrollBar(), view.verticalScrollBar()

    def visible():
        return view.mapToScene(view.viewport().rect()).boundingRect()

    v.setValue((v.minimum() + v.maximum()) // 2)
    h.setValue(h.minimum()); pump(app)
    r = left.sceneBoundingRect()
    assert visible().left() < r.left() - 200                        # 最左边的节点左边还留着空
    view.centerOn(r.center()); pump(app)
    assert visible().contains(r)
    v.setValue(v.maximum()); pump(app)
    r = low.sceneBoundingRect()
    assert visible().bottom() > r.bottom() + 200                    # 滚到最下面，节点下面还留着空
    view.centerOn(r.center()); pump(app)
    assert visible().contains(r)

    # 拖到边上去：松手后画布跟着扩，视图不跳
    view.centerOn(low.sceneBoundingRect().center()); pump(app)
    bottom0, seen = win.scene.sceneRect().bottom(), visible().center()
    center = view_pos(view, low.mapToScene(QPointF(80, 12)))
    drag(app, view.viewport(), center, QPoint(center.x(), center.y() + 300))
    assert low.node.position[1] > 5200 + 400
    assert win.scene.sceneRect().bottom() > bottom0 + 400
    moved = visible().center() - seen
    assert abs(moved.x()) < 5 and abs(moved.y()) < 5
    v.setValue(v.maximum()); pump(app)
    assert visible().bottom() > low.sceneBoundingRect().bottom()
    view.centerOn(low.sceneBoundingRect().center()); pump(app)
    assert visible().contains(low.sceneBoundingRect())
    QTest.keyClick(view, Qt.Key_F); pump(app)                       # 适配全部照样能用
    assert view.transform().m11() <= 1.0


# =============================================================== 参数面板
def test_ui_params_outputs_status_shows_when_the_node_ran(win, app):
    """「本次输出」的状态一栏：耗时后面跟着几点跑完的，每跑一次就变；别的支路在跑时不清空。"""
    import re
    from cvflow.core.engine import RunResult
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    win.param_panel.set_collapsed("本次输出", False)
    win.scene.select_node(node_by_name(win, "灰度").id); pump(app)
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)

    def status():
        text = plain(param_widget(win.param_panel, "状态").text())
        m = re.search(r"(\d\d:\d\d:\d\d\.\d{3})", text)
        assert "OK" in text and " ms" in text and m, text
        return m.group(1)

    first = status()
    assert first == time.strftime("%H:%M:%S", time.localtime(
        win.runner.last_result.node_results[node_by_name(win, "孔").id].finished_at)) + first[8:]
    assert "运行时刻" in param_widget(win.param_panel, "状态").toolTip()
    pump(app, 20)
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    second = status()
    assert second != first
    # 这一次跑的是别的支路，没有这个节点：面板上留着它上一次的结果和时刻
    win._pending_result = RunResult(run_id=99, flow=win.current_flow); win._apply_pending_result()
    assert status() == second


def test_ui_params_edit_spinbox_combo_checkbox_rename(win, app):
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    panel = win.param_panel
    sb = spin(panel, "最小面积")
    sb.setValue(777); pump(app)
    assert node_by_name(win, "孔").get("min_area") == 777
    combo = param_widget(panel, "排序")
    # 下拉框显示中文，存回节点的仍是原始取值（方案文件和节点代码比的都是它）
    assert combo.currentText() == "面积从大到小" and combo.currentData() == "area_desc"
    combo.setCurrentIndex(combo.findData("left_to_right")); pump(app)
    assert node_by_name(win, "孔").get("sort") == "left_to_right"
    name = param_widget(panel, "名称")
    name.setText("孔洞"); name.editingFinished.emit(); pump(app)
    assert node_by_name(win, "孔洞") is not None
    en = next(c for c in panel.widget().findChildren(QCheckBox) if c.text() == "启用")
    en.setChecked(False); pump(app)
    assert node_by_name(win, "孔洞").enabled is False
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    assert "已禁用" in win.results_panel.tree.findItems("孔洞", Qt.MatchExactly, 0)[0].text(1)


def test_ui_params_small_float_can_be_typed_back_after_misedit(win, app):
    """缩放系数默认 1/255：被误改成 1 之后重新选中节点，输入框也得能输回 0.0039 这类小数，
    不能只剩两位小数、一输就成 0.00。"""
    node = win.scene.add_node("dl.onnx_trajectory", QPointF(0, 0)); pump(app)
    win.scene.select_node(node.id); pump(app)
    spin(win.param_panel, "缩放系数").setValue(1.0); pump(app)
    assert node.get("scale") == 1.0
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    win.scene.select_node(node.id); pump(app)                       # 重建控件，按当前值 1.0 定小数位
    sb = spin(win.param_panel, "缩放系数")
    sb.lineEdit().selectAll()
    QTest.keyClicks(sb.lineEdit(), "0.003922")
    QTest.keyClick(sb.lineEdit(), Qt.Key_Return); pump(app)
    assert node.get("scale") == pytest.approx(0.003922)


def test_ui_params_wheel_does_not_change_unfocused_field(win, app):
    """滚动参数面板时鼠标划过数字框 / 下拉框，没点进去就不许改值；点进去之后滚轮照常可用。"""
    from PySide6.QtGui import QWheelEvent
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    panel = win.param_panel

    def wheel(w):
        pos = QPointF(w.width() / 2, w.height() / 2)
        ev = QWheelEvent(pos, QPointF(w.mapToGlobal(pos.toPoint())), QPoint(0, 0), QPoint(0, 120),
                         Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(w, ev); pump(app)

    sb, combo = spin(panel, "最小面积"), param_widget(panel, "排序")
    win.scene.setFocus(); pump(app)
    before = (sb.value(), combo.currentIndex(), node_by_name(win, "孔").get("min_area"), node_by_name(win, "孔").get("sort"))
    wheel(sb); wheel(combo)
    assert (sb.value(), combo.currentIndex(), node_by_name(win, "孔").get("min_area"),
            node_by_name(win, "孔").get("sort")) == before
    assert sb.focusPolicy() == Qt.StrongFocus and combo.focusPolicy() == Qt.StrongFocus


def test_ui_params_advanced_toggle_and_json_code_apply(win, app):
    win.scene.select_node(node_by_name(win, "阈值").id); pump(app)
    panel = win.param_panel
    assert "显示高级参数" in button(panel.widget(), "显示高级参数 (2)").text()
    button(panel.widget(), "显示高级参数 (2)").click(); pump(app)
    assert param_widget(panel, "块大小") is not None
    win.scene.add_node("script.python", QPointF(0, 0)); pump(app)
    editor = param_widget(panel, "代码").findChild(QPlainTextEdit)
    editor.setPlainText("def process(ctx, inputs, params, state):\n    return {'out1': 99}\n")
    button(panel.widget(), "应用").click(); pump(app)
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    row = win.results_panel.tree.findItems("Python 脚本", Qt.MatchExactly, 0)[0]
    assert any(row.child(i).text(0) == "out1" and row.child(i).text(1) == "99" for i in range(row.childCount()))


def test_ui_params_roi_place_show_clear(win, app):
    """ROI 只在「裁剪 ROI」节点上：尺寸来自宽/高参数，图上「放置」只拖位置，松手即生效，「完成」退出。"""
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node_by_name(win, "宽度区域").id); pump(app)
    panel = win.param_panel
    button(panel.widget(), "放置").click(); pump(app)
    assert win.image_view.roi_editing and win.image_view._roi_move == (520, 24)
    before = node_by_name(win, "宽度区域").rect("roi")
    vp = win.image_view.viewport()
    c = win.image_view.mapFromScene(QPointF(before.cx, before.cy))
    drag(app, vp, c, QPoint(c.x() + 20, c.y() + 15))
    r = node_by_name(win, "宽度区域").rect("roi")
    assert r is not None and (r.w, r.h) == (520, 24) and (r.x, r.y) != (before.x, before.y) and win.image_view.roi_editing
    button(win.image_view, "完成").click(); pump(app)
    assert not win.image_view.roi_editing
    button(panel.widget(), "显示").click(); pump(app)
    assert len(win.image_view._overlay_items) >= 1
    button(panel.widget(), "✕").click(); pump(app)
    assert node_by_name(win, "宽度区域").rect("roi") is None


def test_ui_params_crop_node_places_a_fixed_size_box(win, app):
    """「裁剪 ROI」节点：填宽/高、在图上「放置」只拖位置；
    选中它时图像面板显示的是裁剪**之前**的输入图并画出框，输出就是定尺寸的小图。"""
    g = win.solution.flows["main"]
    node = win.scene.add_node("preprocess.crop", QPointF(100, 600))
    g.add_link(node_by_name(win, "取图").id, "image", node.id, "image")
    win.scene.set_graph(g)
    node.set("roi_w", 120); node.set("roi_h", 90)
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node.id); pump(app)
    panel = win.param_panel
    assert button(panel.widget(), "放置") is not None                      # 不是随手拖尺寸的"绘制"
    with pytest.raises(LookupError):
        button(panel.widget(), "绘制")
    button(panel.widget(), "放置").click(); pump(app)
    assert win.image_view.roi_editing and win.image_view._roi_move == (120, 90)
    assert win.image_view.image.width == 640                               # 在整帧（输入图）上摆
    vp = win.image_view.viewport()
    c = QPoint(vp.width() // 2, vp.height() // 2)
    drag(app, vp, c, QPoint(c.x() + 30, c.y() + 10))
    r = node.rect("roi")
    assert r is not None and (r.w, r.h) == (120, 90)
    button(win.image_view, "完成").click(); pump(app)
    assert not win.image_view.roi_editing
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    out = win.runner.last_result.node_results[node.id].outputs
    assert out["image"].data.shape[:2] == (90, 120) and out["image"].meta["roi"][2:] == [120, 90]
    assert out["roi"].w == 120 and out["offset"].x == out["roi"].x
    win.scene.select_node(node.id); pump(app)
    assert win.image_view.image.width == 640 and len(win.image_view._overlay_items) >= 1   # 整帧 + 橙色 ROI 框


def test_ui_params_source_nodes_have_no_roi(win, app):
    """采集节点不带裁剪：参数面板上没有 ROI 那几项，选中它看到的就是整张图；要裁就接「裁剪 ROI」节点。"""
    src = node_by_name(win, "取图")
    assert not [p.name for p in src.params if p.name.startswith("roi")]
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(src.id); pump(app)
    with pytest.raises(LookupError):
        button(win.param_panel.widget(), "放置")
    assert win.image_view.image.width == 640


def test_ui_params_choosing_a_model_loads_it_right_away(win, app, tmp_path):
    """在参数面板里选好模型文件后，模型应当立刻在后台加载，而不是等到第一次运行才加载。"""
    pytest.importorskip("onnxruntime")
    from cvflow.operators.dl import active_sessions
    from nodes_helpers import make_constant_detector
    model = str(make_constant_detector(tmp_path / "det.onnx", [(320, 320, 80, 40, 0, 0.9)]))
    node = win.scene.add_node("dl.onnx_detector", QPointF(100, 620))
    win.scene.select_node(node.id)
    pump(app)
    before = active_sessions()
    win._on_param_changed(node.id, "model_path", model)      # 等同于在参数面板里选中文件
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and active_sessions() == before:
        pump(app, 50)
    assert active_sessions() == before + 1                   # 一次都没运行，权重已经就位
    node.teardown()


def test_ui_params_disabling_a_model_node_unloads_its_weights(win, app, tmp_path):
    """取消勾选"启用"之后，模型权重要从显存/内存里放掉；重新勾选再加载回来。"""
    pytest.importorskip("onnxruntime")
    from cvflow.operators.dl import active_sessions
    from nodes_helpers import make_constant_detector
    model = str(make_constant_detector(tmp_path / "det2.onnx", [(320, 320, 80, 40, 0, 0.9)]))
    node = win.scene.add_node("dl.onnx_detector", QPointF(100, 640))
    win.scene.select_node(node.id)
    pump(app)
    before = active_sessions()
    win._on_param_changed(node.id, "model_path", model)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and active_sessions() == before:
        pump(app, 50)
    assert active_sessions() == before + 1

    enabled_box = next(c for c in win.param_panel.widget().findChildren(QCheckBox) if c.text() == "启用")
    enabled_box.setChecked(False)                      # 用户在参数面板里取消启用
    pump(app)
    assert not node.enabled and active_sessions() == before          # 权重已卸载

    enabled_box.setChecked(True)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and active_sessions() == before:
        pump(app, 50)
    assert active_sessions() == before + 1                           # 重新启用后又加载回来
    node.teardown()


# =============================================================== 脚本编辑区（中央）
def add_script_node(win, app, code: str | None = None):
    node = win.scene.add_node("script.python", QPointF(0, 520))
    if code is not None:
        win._on_param_changed(node.id, "code", code)
    win.scene.select_node(node.id)
    pump(app)
    return node


def test_ui_script_opens_in_the_centre_from_the_param_panel(win, app):
    """参数面板里的"放大编辑"把代码搬到中央工作区：地方大得多，流程图还在旁边。"""
    node = add_script_node(win, app)
    assert win.code_pane.isHidden()                      # 平时不占地方
    button(win.param_panel.widget(), "放大编辑").click(); pump(app)
    assert not win.code_pane.isHidden() and win._visible_panes() == [0, 1, 2]
    assert win.code_edit.toPlainText() == node.get("code")
    assert node.name in win.code_title.text()
    sizes = win.center.sizes()
    assert sizes[2] > 200 and min(sizes) > 0             # 中央真的分到了一大块
    assert win.code_status.text() == "与节点当前代码一致"


def test_ui_script_edit_and_apply_takes_effect_on_the_next_run(win, app):
    """在中央改完按 Ctrl+S，节点立刻用新代码跑。"""
    node = add_script_node(win, app)
    assert win.open_code_editor(node.id)
    win.code_edit.setPlainText("def process(ctx, inputs, params, state):\n    return {'out1': 123}\n")
    pump(app)
    assert win.code_status.text().startswith("已修改") and win.btn_code_apply.isEnabled()
    win.code_edit.setFocus(); pump(app)
    QTest.keyClick(win.code_edit, Qt.Key_Return, Qt.ControlModifier); pump(app)
    assert win.code_status.text() == "已应用" and not win.btn_code_apply.isEnabled()
    assert "123" in node.get("code")
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    row = win.results_panel.tree.findItems("Python 脚本", Qt.MatchExactly, 0)[0]
    assert any(row.child(i).text(0) == "out1" and row.child(i).text(1) == "123" for i in range(row.childCount()))


def dblclick_node(win, app, node) -> None:
    """在画布上双击某个节点。

    先把它移到视野中间（离屏窗口的视口很小），再挑一个**只命中它**的位置——
    演示方案里的节点卡片挨得很近，正中心常常被相邻节点盖住。
    """
    item = win.scene.node_items[node.id]
    win.view.centerOn(item); pump(app)
    rect = item.sceneBoundingRect()
    for dx, dy in ((0.5, 0.5), (0.5, 0.12), (0.2, 0.12), (0.8, 0.12), (0.2, 0.88), (0.8, 0.88)):
        pos = view_pos(win.view, QPointF(rect.left() + rect.width() * dx, rect.top() + rect.height() * dy))
        if win.view.itemAt(pos) is item:
            # 真实的双击是"按下—抬起—双击—抬起"。少了抬手，场景会一直把鼠标抓在这个图元上，
            # 后面点别处也还算在它身上（这正是只发 DblClick 时测出来的假象）。
            mouse(app, win.view.viewport(), QEvent.MouseButtonPress, pos)
            mouse(app, win.view.viewport(), QEvent.MouseButtonRelease, pos)
            mouse(app, win.view.viewport(), QEvent.MouseButtonDblClick, pos)
            mouse(app, win.view.viewport(), QEvent.MouseButtonRelease, pos)
            pump(app)
            return
    raise AssertionError(f"画布上找不到只命中「{node.name}」的位置")


def test_ui_script_double_click_on_the_node_opens_the_editor(win, app):
    """双击脚本节点＝打开中央编辑区；双击别的节点不该弹出来。"""
    node = add_script_node(win, app)
    dblclick_node(win, app, node)
    assert not win.code_pane.isHidden() and win._code_target[1] == node.id
    win._close_code_pane(ask=False); pump(app)
    dblclick_node(win, app, node_by_name(win, "孔"))
    assert win.code_pane.isHidden()


def test_ui_script_rereads_files_without_editing_the_code(win, app, tmp_path):
    """标定文件更新后不用改代码：F5、试运行、触发图标、进入运行模式都读到新的；自动 / 连续运行不重读。"""
    f = tmp_path / "calib.json"
    f.write_text("0")
    node = add_script_node(win, app, f"K = int(open({str(f)!r}).read())\n"
                                     "def process(ctx, inputs, params, state):\n    return {'out1': K}\n")
    win.open_code_editor(node.id); pump(app)

    def out():
        return win.runner.last_result.node_results[node.id].outputs["out1"]

    win.act_run.trigger(); pump(app)
    assert out() == 0
    f.write_text("1")
    win.run_once(); pump(app)                                # 自动运行、连续运行走的就是它
    assert out() == 0
    win.act_run.trigger(); pump(app)
    assert out() == 1
    f.write_text("2")
    win.btn_code_trial.click(); pump(app)
    win.run_once(); pump(app)
    assert out() == 2
    f.write_text("3")
    win._on_trigger_requested(node.id); pump(app)            # 没有分路的流程：触发图标等于整条流程跑一次
    assert out() == 3
    f.write_text("4")
    win.toggle_run_mode(True); wait_mode(win, app)
    win.runner.trigger(wait=True, timeout=10)
    assert out() == 4
    f.write_text("5")
    win.act_run.trigger(); pump(app)
    win.runner.trigger(wait=True, timeout=10)
    assert out() == 4                                        # 运行模式里的触发不重新读
    win.toggle_run_mode(False); wait_mode(win, app)


def test_ui_script_maximise_and_restore(win, app):
    """脚本区可以独占中央，再点一次回到原比例（和图像/流程的最大化是同一套行为）。"""
    node = add_script_node(win, app)
    win.open_code_editor(node.id); pump(app)
    shared = win.center.sizes()
    win.btn_expand_code.click(); pump(app)
    assert win.center.sizes()[2] == sum(shared) and win.btn_expand_code.isChecked()
    win.btn_expand_code.click(); pump(app)
    assert min(win.center.sizes()) > 0 and not win.btn_expand_code.isChecked()


def test_ui_script_closing_with_unapplied_changes_asks_first(win, app, modal):
    """关掉编辑区时还有没应用的改动：要问一句，别把人写的代码悄悄丢掉。"""
    from PySide6.QtWidgets import QMessageBox
    node = add_script_node(win, app)
    win.open_code_editor(node.id); pump(app)
    win.code_edit.setPlainText("def process(ctx, inputs, params, state):\n    return {'out1': 7}\n")
    pump(app)
    modal.answers["question"] = QMessageBox.Cancel
    win._close_code_pane(); pump(app)
    assert not win.code_pane.isHidden()                  # 取消：留在编辑区继续改
    modal.answers["question"] = QMessageBox.Apply
    win._close_code_pane(); pump(app)
    assert win.code_pane.isHidden() and "out1': 7" in node.get("code")
    assert any("应用到" in t for t in modal.texts("question"))


def test_ui_script_close_button_asks_too(win, app, modal):
    """标题栏上的"关闭"按钮走的是同一条路：有未应用的改动也要先问（回归）。

    Qt 的 clicked 信号带一个 bool，直接把它接到 _close_code_pane 上会把"要不要问"
    变成 False，按一下就把人刚写的代码丢了。
    """
    from PySide6.QtWidgets import QMessageBox, QToolButton
    node = add_script_node(win, app)
    win.open_code_editor(node.id); pump(app)
    win.code_edit.setPlainText("def process(ctx, inputs, params, state):\n    return {'out1': 9}\n")
    pump(app)
    close = next(b for b in win.code_pane.findChildren(QToolButton)
                 if b.toolTip() == "关闭脚本工作区")
    modal.answers["question"] = QMessageBox.Cancel
    close.click(); pump(app)
    assert not win.code_pane.isHidden()                  # 问过了，而且用户取消了
    modal.answers["question"] = QMessageBox.Apply
    close.click(); pump(app)
    assert win.code_pane.isHidden() and "out1': 9" in node.get("code")


def test_ui_script_saving_the_solution_applies_pending_code(win, app, tmp_path):
    """按 Ctrl+S 保存方案时，脚本区里没应用的代码要先落到节点上，不能存了个旧版本。"""
    node = add_script_node(win, app)
    win.open_code_editor(node.id); pump(app)
    win.code_edit.setPlainText("def process(ctx, inputs, params, state):\n    return {'out1': 5}\n")
    pump(app)
    out = tmp_path / "saved.json"
    assert win.save_solution(str(out))
    assert "out1': 5" in node.get("code") and not win._code_dirty()
    saved = json.loads(out.read_text(encoding="utf-8"))
    codes = [n["values"].get("code", "") for f in saved["flows"] for n in f["nodes"]]
    assert any("out1': 5" in c for c in codes)         # 写进文件里的是新代码


def test_ui_script_pane_follows_the_node(win, app):
    """切流程 / 删节点之后编辑区自己收起来，不会停在一个已经不存在的节点上。"""
    node = add_script_node(win, app)
    win.open_code_editor(node.id); pump(app)
    win.flow_combo.setCurrentText("learning"); pump(app)
    assert win.code_pane.isHidden() and win._code_target is None
    win.flow_combo.setCurrentText("main"); pump(app)
    win.open_code_editor(node.id); pump(app)
    win.scene.select_node(node.id)
    win.scene.remove_selected(); pump(app)
    assert win.code_pane.isHidden() and win._code_target is None


def test_ui_script_port_counts_follow_the_param_panel(win, app):
    """脚本节点的输入/输出个数在参数面板里调：端口跟着变，去掉的端口上的连线断开。"""
    node = add_script_node(win, app)
    g = win.solution.flows["main"]
    for label, want in (("输入个数", 7), ("输出个数", 6)):
        sb = spin(win.param_panel, label)
        sb.setFocus(); sb.selectAll(); QTest.keyClicks(sb, str(want)); QTest.keyClick(sb, Qt.Key_Return)
        pump(app, 100)
    assert len(node.inputs) == 8 and len(node.outputs) == 7          # 都另带一个 image
    item = win.scene.node_items[node.id]
    assert len(item.inputs) == 8 and len(item.outputs) == 7
    src = node_by_name(win, "取图")
    g.add_link(src.id, "image", node.id, "in7")
    win.scene.set_graph(g)
    win.scene.select_node(node.id); pump(app)
    sb = spin(win.param_panel, "输入个数")
    sb.setFocus(); sb.selectAll(); QTest.keyClicks(sb, "2"); QTest.keyClick(sb, Qt.Key_Return)
    pump(app, 100)
    assert [p.name for p in node.inputs] == ["image", "in1", "in2"]
    assert not any(l.dst_node == node.id for l in g.links)
    assert "断开" in win.statusBar().currentMessage()


_BUGGY_SCRIPT = ("def helper(x):\n"
                 "    return x['a']\n"
                 "\n"
                 "def process(ctx, inputs, params, state):\n"
                 "    return {'out1': helper({})}\n")


def test_ui_script_error_marks_the_line_and_can_jump_there(win, app):
    """脚本出错：编辑区把出错行标红，底栏说出第几行，点一下跳过去；代码一改标记就撤掉。"""
    node = add_script_node(win, app, code=_BUGGY_SCRIPT)
    win.open_code_editor(node.id); pump(app)
    win.run_once(); pump(app, 120)
    assert win.code_edit.error_line == 2
    assert "第 2 行 helper()" in win.code_status.text() and "KeyError" in win.code_status.text()
    assert not win.btn_code_goto.isHidden() and "2" in win.btn_code_goto.text()
    win.code_edit.goto_line(5); pump(app)
    win.btn_code_goto.click(); pump(app)
    assert win.code_edit.cursor_position()[0] == 2
    QTest.keyClicks(win.code_edit, "# "); pump(app)                 # 改了：行号不一定还对，不再标
    assert win.code_edit.error_line is None and win.btn_code_goto.isHidden()
    win.code_edit.setPlainText("def process(ctx, inputs, params, state):\n    return {}\n")
    win._apply_code(); win.run_once(); pump(app, 120)
    assert win.code_edit.error_line is None and "第" not in win.code_status.text()


def test_ui_script_trial_run_reuses_the_last_inputs(win, app):
    """试运行：用上一次运行的上游输出只重跑这个节点，结果进日志，last_result 不被改掉。"""
    code = "def process(ctx, inputs, params, state):\n    return {'out1': inputs['image'].width}\n"
    node = add_script_node(win, app, code=code)
    g = win.solution.flows["main"]
    g.add_link(node_by_name(win, "取图").id, "image", node.id, "image")
    win.scene.set_graph(g)
    win.open_code_editor(node.id); pump(app)
    win.btn_code_trial.click(); pump(app)                         # 还没运行过：没有上游结果
    assert "F5" in win.code_status.text()
    win.run_once(); pump(app, 120)
    last = win.runner.last_result
    width = last.node_results[node.id].outputs["out1"]
    win.code_edit.setPlainText(code.replace(".width}", ".width + 1}"))
    win.code_edit.trial_requested.emit(); pump(app)               # Ctrl+Shift+Enter：先应用再试运行
    assert node.get("code").endswith(".width + 1}\n")
    assert "试运行 OK" in win.code_status.text()
    assert f"out1 = {width + 1}" in win.log_panel.text.toPlainText()
    assert win.runner.last_result is last


def test_ui_script_print_shows_in_the_log_panel(win, app):
    code = "def process(ctx, inputs, params, state):\n    print('来自脚本', 42)\n    return {}\n"
    node = add_script_node(win, app, code=code)
    win.run_once(); pump(app, 120)
    assert f"[{node.name}] 来自脚本 42" in win.log_panel.text.toPlainText()


def test_ui_script_is_read_only_in_run_mode(win, app):
    """运行模式下参数面板整体锁住，脚本也一样：产线在跑，不能边跑边改算法。"""
    node = add_script_node(win, app)
    win.open_code_editor(node.id); pump(app)
    win.toggle_run_mode(True); wait_mode(win, app)
    assert win.code_edit.isReadOnly() and not win.btn_code_apply.isEnabled()
    assert "只读" in win.code_status.text()
    win.toggle_run_mode(False); wait_mode(win, app)
    assert not win.code_edit.isReadOnly()


def test_ui_script_editor_indents_like_python(win, app):
    """编辑器按 Python 的习惯缩进：Tab 四个空格、冒号换行多缩一级、Shift+Tab 退一级。"""
    node = add_script_node(win, app, code="x = 1\n")
    win.open_code_editor(node.id); pump(app)
    ed = win.code_edit
    ed.selectAll()
    QTest.keyClicks(ed, "def f():")
    QTest.keyClick(ed, Qt.Key_Return)
    QTest.keyClicks(ed, "pass")
    assert ed.toPlainText() == "def f():\n    pass"          # 冒号之后自动缩进
    QTest.keyClick(ed, Qt.Key_Backtab)
    assert ed.toPlainText() == "def f():\npass"
    QTest.keyClick(ed, Qt.Key_Tab)
    assert ed.toPlainText() == "def f():\n    pass"


# =============================================================== 运行控制
def test_ui_run_once_autorun_continuous(win, app):
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    assert win.results_panel.banner.text().startswith("OK") and "运行  1" in plain(win.status_stats.text())
    win.autorun.setChecked(True)
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    spin(win.param_panel, "最小面积").setValue(100000)
    pump(app, 500); win._apply_pending_result()
    assert win.results_panel.banner.text().startswith("NG")
    win.autorun.setChecked(False)
    spin(win.param_panel, "最小面积").setValue(500)
    before = win.runner.stats.count
    win.interval.setValue(0.05); win.continuous.setChecked(True); pump(app, 400); win.continuous.setChecked(False)
    assert win.runner.stats.count >= before + 3


def test_ui_run_mode_locks_editing_and_triggers(win, modal, app):
    win.act_run_mode.trigger(); wait_mode(win, app)
    assert win.run_mode and win.status_run.text() == "运行模式" and win.act_run_mode.text() == "退出运行模式"
    assert not win.palette.isEnabled() and not win.param_panel.widget().isEnabled()
    assert win.scene.add_node("preprocess.blur", QPointF(0, 0)) is None and "运行模式" in win.statusBar().currentMessage()
    before = win.runner.stats.count
    win.act_run.trigger(); pump(app, 400)
    assert win.runner.stats.count == before + 1
    assert win.comm.devices["plc"].connected
    win.act_run_mode.trigger(); wait_mode(win, app)
    assert not win.run_mode and win.palette.isEnabled() and win.status_run.text() == "编辑模式"


# =============================================================== 图像窗口
def test_ui_image_shows_selected_node_overlays_and_pixel_info(win, app):
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node_by_name(win, "孔").id); pump(app)
    assert win.image_view.image is not None and "孔" in win.image_title.text()
    n_single = len(win.image_view._overlay_items)
    assert n_single >= 3
    win.all_overlays.setChecked(True); pump(app)
    assert len(win.image_view._overlay_items) > n_single
    win.all_overlays.setChecked(False); pump(app)
    vp = win.image_view.viewport()
    mouse(app, vp, QEvent.MouseMove, QPoint(vp.width() // 2, vp.height() // 2), Qt.NoButton, Qt.NoButton)
    assert win.pixel_label.text().startswith("x=")
    s0 = win.image_view.transform().m11()
    from PySide6.QtGui import QWheelEvent
    ev = QWheelEvent(QPointF(50, 50), vp.mapToGlobal(QPoint(50, 50)).toPointF(), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
    app.sendEvent(vp, ev); pump(app)
    assert win.image_view.transform().m11() > s0
    button(win.image_view.parent(), "适配").click(); pump(app)
    assert abs(win.image_view.transform().m11() - s0) < 0.05 * s0


# =============================================================== 结果面板
def test_ui_results_banner_tree_ok_and_ng(win, app):
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    tree = win.results_panel.tree
    names = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert names[0] == "发布的结果" and {"取图", "孔", "宽度", "孔数判定"} <= set(names)
    pub = tree.topLevelItem(0)
    assert {pub.child(i).text(0): pub.child(i).text(1) for i in range(pub.childCount())} == {"holes": "3", "width": "401"}
    node_by_name(win, "孔数判定").set("low", 99)
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    from cvflow.ui.theme import C
    style = win.results_panel.banner.styleSheet()
    assert win.results_panel.banner.text().startswith("NG") and C["ng"] in style and C["ng_bg"] in style


# =============================================================== 变量面板
def test_ui_variables_add_edit_remove(win, modal, app):
    win.bottom_tabs.setCurrentWidget(win.variables_panel); pump(app)
    table = win.variables_panel.table
    names = {table.item(r, 0).text() for r in range(table.rowCount())}
    assert {"product", "reward"} <= names
    modal.answers["getText"] = ("line_speed", True)
    button(win.variables_panel, "添加").click(); pump(app)
    row = next(r for r in range(table.rowCount()) if table.item(r, 0).text() == "line_speed")
    table.item(row, 1).setText("12.5"); pump(app)
    assert win.solution.variables.get("line_speed") == 12.5
    table.setCurrentCell(row, 0)
    button(win.variables_panel, "删除").click(); pump(app)
    assert not win.solution.variables.has("line_speed")


# =============================================================== 日志面板
def test_ui_log_shows_messages_level_filter_clear(win, app):
    win.bottom_tabs.setCurrentWidget(win.log_panel); pump(app)
    logging.getLogger("cvflow.test").warning("黑盒日志-警告"); logging.getLogger("cvflow.test").debug("黑盒日志-调试"); pump(app)
    text = win.log_panel.text.toPlainText()
    assert "黑盒日志-警告" in text and "黑盒日志-调试" not in text
    win.log_panel.level.setCurrentText("DEBUG")
    logging.getLogger("cvflow.test").debug("黑盒日志-调试2"); pump(app)
    assert "黑盒日志-调试2" in win.log_panel.text.toPlainText()
    button(win.log_panel, "清空").click(); pump(app)
    assert win.log_panel.text.toPlainText() == ""


# =============================================================== 通信面板
def test_ui_comm_device_add_edit_test_connect_remove(win, modal, monkeypatch, app):
    from cvflow.ui import comm_panel as cp
    win.bottom_tabs.setCurrentWidget(win.comm_panel); pump(app)
    panel = win.comm_panel
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget); dev_tab = panel.dev_table.parent(); tabs.setCurrentWidget(dev_tab); pump(app)
    assert panel.dev_table.rowCount() == 1 and panel.dev_table.item(0, 1).text() == "TCP 服务端"

    def fill_device(self):
        self.name.setText("hmi"); self.kind.setCurrentIndex(self.kind.findData("tcp_server"))
        self._fields["host"].setText("127.0.0.1"); self._fields["port"].setValue(0)
        return QDialog.Accepted
    monkeypatch.setattr(cp.DeviceDialog, "exec", fill_device)
    button(dev_tab, "添加").click(); pump(app)
    assert panel.dev_table.rowCount() == 2 and "hmi" in win.comm.devices and win.windowTitle().endswith("*")
    panel.dev_table.selectRow(1); panel.dev_table.setCurrentCell(1, 0)
    button(dev_tab, "连接").click(); pump(app)
    assert win.comm.devices["hmi"].connected and "已连接" in panel.dev_table.item(1, 2).text()
    button(dev_tab, "测试连接").click(); pump(app)
    assert "监听" in modal.texts("information")[-1]
    button(dev_tab, "断开").click(); pump(app)
    assert not win.comm.devices["hmi"].connected
    button(dev_tab, "删除").click(); pump(app)
    assert panel.dev_table.rowCount() == 1 and "hmi" not in win.comm.devices


def test_ui_comm_rules_add_edit_remove(win, modal, monkeypatch, app):
    from cvflow.ui import comm_dialogs as cd
    win.bottom_tabs.setCurrentWidget(win.comm_panel); pump(app)
    panel = win.comm_panel
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)
    rx_tab = panel.rx_table.parent(); tx_tab = panel.tx_table.parent()
    assert panel.rx_table.rowCount() == 1 and panel.tx_table.rowCount() == 1
    tabs.setCurrentWidget(rx_tab); pump(app)

    def fill_rx(self):
        self.name.setText("second")
        self.match.setCurrentIndex(self.match.findData("equals"))
        self.pattern.setText("GO")
        return QDialog.Accepted
    monkeypatch.setattr(cd.ReceiveRuleDialog, "exec", fill_rx)
    button(rx_tab, "添加").click(); pump(app)
    assert panel.rx_table.rowCount() == 2 and panel.rx_table.item(1, 0).text() == "second"
    assert win.comm.receive_rules[1].pattern == "GO" and win.comm.receive_rules[1].match == "equals"
    panel.rx_table.setCurrentCell(1, 0)
    button(rx_tab, "启用/禁用").click(); pump(app)
    assert not win.comm.receive_rules[1].enabled and "已停用" in panel.rx_table.item(1, 0).text()
    button(rx_tab, "删除").click(); pump(app)
    assert panel.rx_table.rowCount() == 1

    def fill_tx(self):
        self.name.setText("hb")
        self.when.setCurrentIndex(self.when.findData("ng"))
        self.template.setText("NG\\n")
        return QDialog.Accepted
    monkeypatch.setattr(cd.SendRuleDialog, "exec", fill_tx)
    tabs.setCurrentWidget(tx_tab); pump(app)
    button(tx_tab, "添加").click(); pump(app)
    assert panel.tx_table.rowCount() == 2 and win.comm.send_rules[1].when == "ng"
    panel.tx_table.setCurrentCell(1, 0); button(tx_tab, "删除").click(); pump(app)
    assert panel.tx_table.rowCount() == 1


def test_ui_comm_rule_action_can_trigger_a_path(win, modal, monkeypatch, app):
    """触发规则的动作多了「触发节点」：候选来自当前流程里的「触发」节点，表格显示"流程 / 节点"。"""
    from PySide6.QtWidgets import QTabWidget
    from cvflow.ui import comm_dialogs as cd
    g = win.graph
    trig = win.scene.add_node("source.trigger", QPointF(-320, 60))
    cam = node_by_name(win, "取图")
    g.add_link(trig.id, "trigger", cam.id, "trigger")       # 声明"这一路由它触发"
    win.scene.set_graph(g); pump(app)
    assert g.trigger_owner(cam.id) == trig.id
    win.bottom_tabs.setCurrentWidget(win.comm_panel); pump(app)
    panel = win.comm_panel
    rx_tab = panel.rx_table.parent()
    panel.findChild(QTabWidget).setCurrentWidget(rx_tab); pump(app)
    seen = {}

    def fill(self):
        self.name.setText("按路径触发")
        self.action.setCurrentIndex(self.action.findData("trigger_node"))
        seen["choices"] = [(self.node.itemText(i), self.node.itemData(i)) for i in range(self.node.count())]
        seen["node_row"] = not self.node.isHidden() and not self.flow.isHidden()
        seen["variable_row"] = not self.variable.isHidden()
        self.node.setCurrentIndex(self.node.findData(trig.id))
        return QDialog.Accepted
    monkeypatch.setattr(cd.ReceiveRuleDialog, "exec", fill)
    button(rx_tab, "添加").click(); pump(app)
    assert seen["node_row"] and not seen["variable_row"]     # 选了"触发节点"才显示节点那一行
    assert (trig.name, trig.id) in seen["choices"]           # 显示名字，存的是 id
    rule = win.comm.receive_rules[-1]
    assert rule.action == "trigger_node" and rule.node == trig.id and rule.flow == "main"
    row = panel.rx_table.rowCount() - 1
    assert panel.rx_table.item(row, 5).text().startswith("触发节点")
    assert panel.rx_table.item(row, 6).text() == f"main / {trig.name}"


def test_ui_comm_rule_keeps_its_data_point_when_reopened(win, modal, monkeypatch, app):
    """触发规则绑了数据点：再打开对话框要看得见它，直接点确定也不能把它清掉（回归）。

    曾经的问题：对话框打开时没把规则里的数据点填回去，那一栏是空的，一点确定就存成了空，
    规则退回按寄存器地址 0 触发，现场看到的是"数据点绑不上"。
    """
    from PySide6.QtWidgets import QTabWidget
    from cvflow.ui import comm_dialogs as cd
    win.bottom_tabs.setCurrentWidget(win.comm_panel); pump(app)
    panel = win.comm_panel
    rx_tab = panel.rx_table.parent()
    panel.findChild(QTabWidget).setCurrentWidget(rx_tab); pump(app)

    def fill(self):
        self.name.setText("按数据点触发")
        self.source.setCurrentIndex(self.source.findData("datapoint"))
        self.match.setCurrentIndex(self.match.findData("rising"))
        self.point.setEditText("triggerbd1")                 # 手填：这台设备上没有这个候选
        return QDialog.Accepted
    monkeypatch.setattr(cd.ReceiveRuleDialog, "exec", fill)
    button(rx_tab, "添加").click(); pump(app)
    row = panel.rx_table.rowCount() - 1
    assert win.comm.receive_rules[row].point == "triggerbd1"
    assert panel.rx_table.item(row, 4).text() == "triggerbd1"

    seen = {}

    def reopen(self):
        seen["point"] = self.point.currentText()
        seen["visible"] = not self.point.isHidden()
        return QDialog.Accepted                              # 什么都不改，直接确定
    monkeypatch.setattr(cd.ReceiveRuleDialog, "exec", reopen)
    panel.rx_table.setCurrentCell(row, 0)
    button(rx_tab, "编辑").click(); pump(app)
    assert seen == {"point": "triggerbd1", "visible": True}
    assert win.comm.receive_rules[row].point == "triggerbd1"
    assert panel.rx_table.item(row, 4).text() == "triggerbd1"

    # 数据点在设备的候选里时一样要选中它；换一台设备，填好的名字也留着
    rule = win.comm.receive_rules[row]
    dlg = cd.ReceiveRuleDialog(panel, rule, [("d1", "plc1"), ("d2", "plc2")], ["main"], [],
                               {"d1": ["triggerbd1", "triggerbd2"], "d2": ["other"]}, {})
    dlg.device.setCurrentIndex(dlg.device.findData("d1"))
    assert dlg.point.currentText() == "triggerbd1" and dlg.point.findText("triggerbd2") >= 0
    dlg.device.setCurrentIndex(dlg.device.findData("d2"))
    assert dlg.point.currentText() == "triggerbd1" and dlg.result().point == "triggerbd1"


def test_ui_comm_debug_manual_send_log_filter_and_export(win, modal, monkeypatch, app, tmp_path):
    """调试区：手动发文本与 HEX，日志显示方向/设备/对端/文本/十六进制，可筛选、暂停、导出。"""
    import socket
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)
    dev = win.comm.devices["plc"]; dev.config["port"] = 0; dev.connect(); pump(app, 200)
    client = socket.create_connection(("127.0.0.1", dev.bound_port), timeout=3); pump(app, 300)
    tabs.setCurrentWidget(panel.log_table.parent()); pump(app)
    idx = panel.send_dev.findData(dev.id); panel.send_dev.setCurrentIndex(idx)
    panel.send_text.setText("HELLO\\n")
    button(panel.log_table.parent(), "发送").click(); pump(app, 300)
    client.settimeout(3); assert client.recv(32) == b"HELLO\n"
    # 十六进制发送
    panel.send_mode.setCurrentIndex(panel.send_mode.findData("hex"))
    panel.send_text.setText("02 41 42 03")
    button(panel.log_table.parent(), "发送").click(); pump(app, 300)
    assert client.recv(32) == b"\x02AB\x03"
    client.sendall(b"PING\n"); pump(app, 500)
    rows = [[panel.log_table.item(r, c).text() if panel.log_table.item(r, c) else ""
             for c in range(panel.log_table.columnCount())]
            for r in range(panel.log_table.rowCount())]
    assert any(r[1] == "发" and "HELLO" in r[5] for r in rows)
    assert any(r[1] == "收" and "PING" in r[5] and r[3] for r in rows)   # 收到的带来源对端
    assert any("41 42" in r[6] for r in rows)                            # 十六进制列
    # 按方向筛选
    panel.log_filter_dir.setCurrentIndex(panel.log_filter_dir.findData("rx")); pump(app, 300)
    dirs = {panel.log_table.item(r, 1).text() for r in range(panel.log_table.rowCount())}
    assert dirs == {"收"}
    panel.log_filter_dir.setCurrentIndex(0); pump(app, 300)
    # 停止记录
    panel.log_stop.setChecked(True); pump(app)
    before = panel.log_table.rowCount()
    client.sendall(b"QUIET\n"); pump(app, 400)
    assert panel.log_table.rowCount() == before
    panel.log_stop.setChecked(False); pump(app)
    # 导出
    out = tmp_path / "log.csv"
    modal.answers["getSaveFileName"] = (str(out), "")
    button(panel.log_table.parent(), "导出 CSV").click(); pump(app)
    assert out.exists() and "HELLO" in out.read_text(encoding="utf-8-sig")
    button(panel.log_table.parent(), "清空").click(); pump(app)
    assert panel.log_table.rowCount() == 0
    client.close(); dev.disconnect()


def test_ui_comm_data_points_add_edit_and_manual_readwrite(win, modal, monkeypatch, app):
    """数据点页：新增/编辑数据点，界面显示参考地址与字节示例；调试区手动读写。"""
    from cvflow.ui import comm_dialogs as cd
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)

    def add_modbus(self):
        self.name.setText("mb"); self.kind.setCurrentIndex(self.kind.findData("modbus_tcp_server"))
        self._fields["host"].setText("127.0.0.1"); self._fields["port"].setValue(0)
        return QDialog.Accepted
    monkeypatch.setattr(cd.DeviceDialog, "exec", add_modbus)
    tabs.setCurrentWidget(panel.dev_table.parent()); pump(app)
    button(panel.dev_table.parent(), "添加").click(); pump(app)
    mb = win.comm.devices["mb"]

    tabs.setCurrentWidget(panel.point_table.parent()); pump(app)
    panel.point_device.setCurrentIndex(panel.point_device.findData(mb.id)); pump(app)

    def add_point(self):
        self.name.setText("x")
        self.address.setValue(20)
        self.dtype.setCurrentIndex(self.dtype.findData("float32"))
        self.layout_box.setCurrentIndex(self.layout_box.findData("CDAB"))
        self.direction.setCurrentIndex(self.direction.findData("read_write"))
        assert "40021" in self.ref.text()            # 参考地址换算显示给用户
        assert "56 78 12 34" in self.layout_hint.text()   # 字节序的实际字节示例
        assert "2 个寄存器" in self.span.text()
        # 「数量」就是数组长度，数值类型下可以改，占用范围跟着变
        assert self.count.isEnabled()
        self.count.setValue(40)
        assert "80 个寄存器" in self.span.text() and "40021…40100" in self.span.text()
        self.count.setValue(1)
        return QDialog.Accepted
    monkeypatch.setattr(cd.DataPointDialog, "exec", add_point)
    button(panel.point_table.parent(), "添加").click(); pump(app)
    assert panel.point_table.rowCount() == 1
    assert panel.point_table.item(0, 0).text() == "x"
    assert "40021" in panel.point_table.item(0, 3).text()
    assert panel.point_table.item(0, 7).text() == "CDAB"

    # 重名的数据点被拒绝（校验信息是中文）
    dlg = cd.DataPointDialog(panel, None, ["x"], [])
    dlg.name.setText("x")
    assert "已经有一个数据点" in dlg.validate()
    # 只读区不能设为写
    dlg2 = cd.DataPointDialog(panel, None, [], [])
    dlg2.area.setCurrentIndex(dlg2.area.findData("input"))
    dlg2.direction.setCurrentIndex(dlg2.direction.findData("write"))
    assert "不可写" in dlg2.validate()
    # 字符串的长度用字节数表示，所以「数量」对它是锁住的；位区的「数量」是连续几个位
    dlg3 = cd.DataPointDialog(panel, None, [], [])
    dlg3.dtype.setCurrentIndex(dlg3.dtype.findData("string"))
    assert not dlg3.count.isEnabled() and dlg3.length.isEnabled()
    dlg3.area.setCurrentIndex(dlg3.area.findData("coil"))
    dlg3.dtype.setCurrentIndex(dlg3.dtype.findData("bool"))
    dlg3.count.setValue(8)
    assert dlg3.count.isEnabled() and "8 个位" in dlg3.span.text()

    # 调试区手动读写这个数据点
    mb.connect(); pump(app, 200)
    tabs.setCurrentWidget(panel.log_table.parent()); pump(app)
    panel.mb_dev.setCurrentIndex(panel.mb_dev.findData(mb.id)); pump(app)
    panel.mb_point.setCurrentText("x")
    panel.mb_value.setText("12.5")
    button(panel.log_table.parent(), "写入").click(); pump(app)
    assert "已写入" in panel.mb_result.text()
    button(panel.log_table.parent(), "读取").click(); pump(app)
    assert "12.5" in panel.mb_result.text()
    panel.mb_value.setText("abc")
    button(panel.log_table.parent(), "写入").click(); pump(app)
    assert "不是数字" in panel.mb_result.text()

    # 数组数据点：调试区直接填一串数，个数不对会被挡下来
    from cvflow.comm.modbus_map import DataPoint
    mb.points.add(DataPoint(name="traj", area="holding", address=40, dtype="float32", count=4,
                            layout="CDAB", direction="read_write"))
    panel._sync_mb_points(); pump(app)
    panel.mb_point.setCurrentText("traj")
    panel.mb_value.setText("1.5, 2.5, 3.5, 4.5")
    button(panel.log_table.parent(), "写入").click(); pump(app)
    assert "4 个值" in panel.mb_result.text()
    assert mb.read_point("traj") == pytest.approx([1.5, 2.5, 3.5, 4.5])
    button(panel.log_table.parent(), "读取").click(); pump(app)
    assert "1.5" in panel.mb_result.text()
    panel.mb_value.setText("1.5, 2.5")
    button(panel.log_table.parent(), "写入").click(); pump(app)
    assert "要写 4 个" in panel.mb_result.text()
    mb.disconnect()


def test_ui_comm_handshake_and_rule_library(win, modal, monkeypatch, app):
    """解析/格式化规则与检测握手：能建、能存、状态表显示实时状态。"""
    from cvflow.ui import comm_dialogs as cd
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)
    tabs.setCurrentWidget(panel.parse_table.parent().parent()); pump(app)

    def add_parse(self):
        self.name.setText("req")
        self.kind.setCurrentIndex(self.kind.findData("delimited"))
        return QDialog.Accepted
    monkeypatch.setattr(cd.ParseRuleDialog, "exec", add_parse)
    button(panel.parse_table.parent(), "添加").click(); pump(app)
    assert panel.parse_table.rowCount() == 1 and "req" in win.comm.parse_rules

    def add_format(self):
        self.name.setText("res")
        self.kind.setCurrentIndex(self.kind.findData("text"))
        self.template.setText("{status},{request_id}\\n")
        return QDialog.Accepted
    monkeypatch.setattr(cd.FormatRuleDialog, "exec", add_format)
    button(panel.format_table.parent(), "添加").click(); pump(app)
    assert panel.format_table.rowCount() == 1 and "res" in win.comm.format_rules

    tabs.setCurrentWidget(panel.hs_table.parent()); pump(app)

    def add_hs(self):
        self.name.setText("hs")
        self.mode.setCurrentIndex(self.mode.findData("text"))
        self._formats["result_format"].setCurrentText("res")
        return QDialog.Accepted
    monkeypatch.setattr(cd.HandshakeDialog, "exec", add_hs)
    button(panel.hs_table.parent(), "添加").click(); pump(app)
    assert panel.hs_table.rowCount() == 1 and win.comm.handshakes[0].name == "hs"
    assert panel.hs_table.item(0, 4).text() in ("离线", "就绪")
    # 文本模式没选结果格式化规则时要报错
    dlg = cd.HandshakeDialog(panel, None, [(win.comm.devices["plc"].id, "plc")], ["main"], [], {}, [])
    dlg.name.setText("x"); dlg.mode.setCurrentIndex(dlg.mode.findData("text"))
    assert "结果回复" in dlg.validate()
    button(panel.hs_table.parent(), "删除").click(); pump(app)
    assert panel.hs_table.rowCount() == 0


def test_ui_comm_device_delete_warns_about_references(win, modal, monkeypatch, app):
    """删除被引用的设备时，提示里要列出**具体的引用位置**。"""
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)
    tabs.setCurrentWidget(panel.dev_table.parent()); pump(app)
    panel.dev_table.setCurrentCell(0, 0)
    modal.answers["question"] = lambda: __import__("PySide6.QtWidgets", fromlist=["QMessageBox"]).QMessageBox.No
    button(panel.dev_table.parent(), "删除").click(); pump(app)
    asked = modal.texts("question")[-1]
    assert "接收规则「trigger」" in asked and "发送规则「result」" in asked
    assert "plc" in win.comm.devices                       # 选了“否”，没有删掉


def test_ui_comm_device_copy_and_enable_toggle(win, modal, monkeypatch, app):
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)
    tabs.setCurrentWidget(panel.dev_table.parent()); pump(app)
    panel.dev_table.setCurrentCell(0, 0)
    button(panel.dev_table.parent(), "复制").click(); pump(app)
    assert panel.dev_table.rowCount() == 2 and "plc_副本" in win.comm.devices
    panel.dev_table.setCurrentCell(1, 0)
    button(panel.dev_table.parent(), "启用/禁用").click(); pump(app)
    assert not win.comm.devices["plc_副本"].enabled
    assert "已禁用" in panel.dev_table.item(1, 2).text()
    button(panel.dev_table.parent(), "删除").click(); pump(app)
    assert panel.dev_table.rowCount() == 1


def test_ui_comm_node_params_offer_live_choices(win, modal, app):
    """通信节点的设备/数据点参数在参数面板里是**下拉候选**，不用手敲名字。

    下拉框显示设备名、存的是稳定 id，所以改名不会让节点失去引用；选了设备之后，
    数据点的候选跟着那台设备变。
    """
    from PySide6.QtWidgets import QComboBox
    from cvflow.core import registry
    from cvflow.ui.param_options import options_for
    # 先建一台带数据点的设备
    mb = win.comm.add_device("mb", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0}, points=[
        {"name": "x", "area": "holding", "address": 20, "dtype": "float32", "direction": "read_write"},
        {"name": "y", "area": "holding", "address": 22, "dtype": "float32", "direction": "read_write"}])
    node = win.graph.add_node(registry.create("comm.write_point", name="写X"))
    win.param_panel.set_node(node, win.graph); pump(app)
    combos = [c for c in win.param_panel.findChildren(QComboBox) if c.isEditable()]
    assert len(combos) >= 2
    dev_combo = combos[0]
    assert [dev_combo.itemText(i) for i in range(dev_combo.count())] == ["", "mb"]
    assert dev_combo.itemData(1) == mb.id            # 显示名字、存 id
    # 选设备
    dev_combo.setCurrentIndex(1); dev_combo.activated.emit(1); pump(app)
    assert node.values["device"] == mb.id
    # 数据点候选跟着设备走
    assert options_for("comm.points", node) == ["x", "y"]
    win.param_panel.set_node(node, win.graph); pump(app)
    combos = [c for c in win.param_panel.findChildren(QComboBox) if c.isEditable()]
    point_combo = next(c for c in combos if "x" in [c.itemText(i) for i in range(c.count())])
    i = [point_combo.itemText(k) for k in range(point_combo.count())].index("y")
    point_combo.setCurrentIndex(i); point_combo.activated.emit(i); pump(app)
    assert node.values["point"] == "y"
    # 改设备名之后，节点引用照旧（存的是 id）
    win.comm.rename_device(mb.id, "mb2")
    assert win.comm.resolve(node.values["device"]) is win.comm.devices["mb2"]
    # 候选里没有的值也能手填（先写节点、后建设备的顺序）
    node.set("point", "还没建的点")
    assert node.values["point"] == "还没建的点"


def test_ui_comm_validate_button_reports_problems(win, modal, app):
    """「检查配置」把引用了不存在的设备/流程/规则一次性列出来，正常时给一句统计。"""
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    from PySide6.QtWidgets import QTabWidget
    tabs = panel.findChild(QTabWidget)
    tabs.setCurrentWidget(panel.dev_table.parent()); pump(app)
    button(panel.dev_table.parent(), "检查配置").click(); pump(app)
    assert "没有问题" in modal.texts("information")[-1]
    win.comm.receive_rules[0].device = "ghost"
    win.comm.add_send_rule(type(win.comm.send_rules[0])(name="坏的", device="ghost", format="没有这条"))
    button(panel.dev_table.parent(), "检查配置").click(); pump(app)
    warned = modal.texts("warning")[-1]
    assert "接收规则「trigger」" in warned and "不存在的设备" in warned
    assert "格式化规则" in warned


# =============================================================== 相机管理
def test_ui_camera_dialog_search_add_by_ip_test_force_add(win, modal, monkeypatch, app):
    from cvflow.camera.discovery import GigEDevice
    from cvflow.ui import camera_dialog as cd
    fake = [GigEDevice(ip="192.168.1.20", mac="C4:2F:90:11:22:33", model="MV-CA050", serial="SN1", user_name="cam1", extra={"sources": ["gvcp"]})]
    monkeypatch.setattr(cd, "enumerate_cameras", lambda **kw: fake if not kw.get("targets") else [GigEDevice(ip=kw["targets"][0], mac="", model="manual", serial="", source="gvcp")])
    monkeypatch.setattr(cd.discovery, "test_connection", lambda ip, timeout=1.0: (True, f"{ip} 在线"))
    monkeypatch.setattr(cd.discovery, "force_ip", lambda mac, ip, subnet, gw: True)
    monkeypatch.setattr(cd.ForceIpDialog, "exec", lambda self: QDialog.Accepted)
    monkeypatch.setattr(cd.CameraDialog, "exec", lambda self: (self.show(), pump(app), QDialog.Accepted)[-1])
    captured = {}
    orig_init = cd.CameraDialog.__init__

    def init(self, parent=None, enumerator=None):
        orig_init(self, parent, enumerator); captured["dlg"] = self
    monkeypatch.setattr(cd.CameraDialog, "__init__", init)
    win.toolbar_actions()
    next(a for a in win.toolbar_actions() if a.text() == "相机管理").trigger(); pump(app)
    dlg = captured["dlg"]
    button(dlg, "搜索相机").click(); pump(app)
    assert dlg.table.rowCount() == 1 and dlg.table.item(0, 3).text() == "SN1"
    modal.answers["getText"] = ("10.0.0.9", True)
    button(dlg, "按 IP 添加…").click(); pump(app)
    assert dlg.table.rowCount() == 2 and dlg.table.item(1, 4).text() == "10.0.0.9"
    dlg.table.selectRow(0); dlg.table.setCurrentCell(0, 0)
    button(dlg, "连接测试").click(); pump(app)
    assert "在线" in modal.texts("information")[-1]
    button(dlg, "强制 IP…").click(); pump(app)
    assert any("强制 IP" in t for t in modal.texts("information"))
    dlg.table.selectRow(0); dlg.table.setCurrentCell(0, 0)
    before = len(win.scene.node_items)
    button(dlg, "添加到流程").click(); pump(app)
    assert len(win.scene.node_items) == before + 1
    n = win.solution.flows["main"].nodes[win.selected_node]
    assert n.type_id == "source.camera" and n.get("source") == "SN1" and n.name.startswith("相机 cam1")


# =============================================================== 插件
def _write_plugin(folder, type_id: str, label: str, value: int = 1) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "node.py").write_text(
        "from cvflow.core import Node, Param, Port, DataType\n"
        f"class N(Node):\n    type_id={type_id!r}; category='黑盒'; label={label!r}\n"
        "    outputs=[Port('v', DataType.INT)]\n    params=[Param('k', 1, 'int')]\n"
        f"    def process(self, ctx, inputs):\n        return {{'v': {value}}}\n",
        encoding="utf-8")


def _palette_labels(win) -> list[str]:
    tree = win.palette.tree
    return [tree.topLevelItem(i).child(j).text(0)
            for i in range(tree.topLevelItemCount()) for j in range(tree.topLevelItem(i).childCount())]


def _startup_menu(win, app) -> list[tuple[str, bool]]:
    """「启动时自动加载的文件夹」里列的文件夹和勾没勾。"""
    sub = menu_action(win, "插件(&P)", "启动时自动加载的文件夹").menu()
    sub.aboutToShow.emit(); pump(app)
    return [(a.text(), a.isChecked()) for a in sub.actions() if a.isCheckable()]


def _toggle_startup_folder(win, app, text: str) -> None:
    sub = menu_action(win, "插件(&P)", "启动时自动加载的文件夹").menu()
    sub.aboutToShow.emit(); pump(app)
    next(a for a in sub.actions() if a.text() == text).trigger(); pump(app)


def test_ui_plugins_load_folder_shows_in_palette(win, modal, tmp_path, app):
    """加载插件文件夹只动软件：节点库里有了、启动名单里勾上了，方案文件不跟着变、也不算改过方案。"""
    from cvflow.core import registry
    plug = tmp_path / "plugins"
    _write_plugin(plug, "bbtest.hello", "黑盒节点")
    before = list(win.solution.plugin_dirs)
    modal.answers["getExistingDirectory"] = str(plug)
    try:
        menu_action(win, "插件(&P)", "加载插件文件夹…").trigger(); pump(app)
        assert "黑盒节点" in _palette_labels(win)
        assert win.solution.plugin_dirs == before and not win._dirty
        assert _startup_menu(win, app) == [(str(plug.resolve()), True)]
        menu_action(win, "插件(&P)", "重新加载插件").trigger(); pump(app)
        assert "插件" in win.statusBar().currentMessage() and "黑盒节点" in _palette_labels(win)
    finally:
        registry.unload_plugin_dir(plug)


def test_ui_plugins_unchecked_folder_is_dropped_by_reload(win, modal, settings, tmp_path, app):
    """加载过的文件夹软件自己记住，重开、换方案都在；取消勾选后点「重新加载插件」：节点库里没了，
    名单里也没了，以后启动也不加载——就像从来没加载过。"""
    from cvflow.core import registry
    from cvflow.ui.main_window import MainWindow
    plug = tmp_path / "remembered"
    _write_plugin(plug, "bbtest.remembered", "记住的节点")
    modal.answers["getExistingDirectory"] = str(plug)
    menu_action(win, "插件(&P)", "加载插件文件夹…").trigger(); pump(app)
    assert "记住的节点" in _palette_labels(win)
    win._dirty = False                                   # 用户没有保存方案就关了软件
    win.close(); pump(app)
    registry.unload_plugin_dir(plug)                     # 新进程的注册表里没有它
    again = MainWindow(str(DEMO))                        # 重开，而且开的是另一个方案
    folder = str(plug.resolve())
    try:
        pump(app)
        assert registry.has("bbtest.remembered") and "记住的节点" in _palette_labels(again)
        assert str(plug) not in again.solution.plugin_dirs          # 不是靠方案文件记的
        assert _startup_menu(again, app) == [(folder, True)]
        # 取消勾选：还列着（不勾），这次运行里节点还能用，启动名单里已经去掉了
        _toggle_startup_folder(again, app, folder)
        assert _startup_menu(again, app) == [(folder, False)]
        assert registry.has("bbtest.remembered")
        assert folder not in (QSettings().value("plugin_dirs") or [])
        # 重新加载：卸掉、从名单里去掉
        menu_action(again, "插件(&P)", "重新加载插件").trigger(); pump(app)
        assert not registry.has("bbtest.remembered") and "记住的节点" not in _palette_labels(again)
        assert "去掉了 1 个插件文件夹" in again.statusBar().currentMessage()
        assert _startup_menu(again, app) == []
    finally:
        again._dirty = False
        again.close(); pump(app)
        registry.unload_plugin_dir(plug)
    third = MainWindow(str(DEMO))
    try:
        assert not registry.has("bbtest.remembered")
        assert _startup_menu(third, app) == []
    finally:
        third.close(); pump(app)


def test_ui_plugins_unchecked_folder_is_not_loaded_at_next_start(win, modal, settings, tmp_path, app):
    """取消勾选后没点重新加载就关了软件：下次启动同样不加载；勾回去则照常加载。"""
    from cvflow.core import registry
    from cvflow.ui.main_window import MainWindow
    a, b = tmp_path / "a", tmp_path / "b"
    _write_plugin(a, "bbtest.a", "A 节点")
    _write_plugin(b, "bbtest.b", "B 节点")
    for d in (a, b):
        modal.answers["getExistingDirectory"] = str(d)
        menu_action(win, "插件(&P)", "加载插件文件夹…").trigger(); pump(app)
    for d in (a, b):
        _toggle_startup_folder(win, app, str(d.resolve()))           # 两个都取消……
    _toggle_startup_folder(win, app, str(b.resolve()))               # ……b 又勾回去
    assert _startup_menu(win, app) == [(str(a.resolve()), False), (str(b.resolve()), True)]
    win._dirty = False
    win.close(); pump(app)
    registry.unload_plugin_dir(a)
    registry.unload_plugin_dir(b)
    again = MainWindow(str(DEMO))
    try:
        assert not registry.has("bbtest.a") and registry.has("bbtest.b")
        assert _startup_menu(again, app) == [(str(b.resolve()), True)]
    finally:
        again.close(); pump(app)
        registry.unload_plugin_dir(b)


def test_ui_plugins_reload_puts_new_code_into_nodes_on_the_canvas(win, modal, tmp_path, app):
    """改了插件代码点「重新加载插件」：流程里已有的节点也换成新代码，参数、连线都留着。"""
    from cvflow.core import registry
    plug = tmp_path / "live"
    _write_plugin(plug, "bbtest.live", "活节点", value=1)
    modal.answers["getExistingDirectory"] = str(plug)
    menu_action(win, "插件(&P)", "加载插件文件夹…").trigger(); pump(app)
    try:
        g = win.graph
        node = win.scene.add_node("bbtest.live", QPointF(0, 0))
        node.set("k", 7)
        expr = win.scene.add_node("logic.expression", QPointF(300, 0))
        expr.set("expression", "a")
        g.add_link(node.id, "v", expr.id, "a")
        win.scene.set_graph(g)
        win.scene.select_node(node.id); pump(app)
        win._dirty = False
        _write_plugin(plug, "bbtest.live", "活节点", value=42)       # 改代码
        menu_action(win, "插件(&P)", "重新加载插件").trigger(); pump(app)
        fresh = g.nodes[node.id]
        assert fresh is not node and type(fresh) is registry.get("bbtest.live")
        assert fresh.get("k") == 7 and fresh.name == node.name and fresh.position == node.position
        assert any(l.src_node == node.id and l.dst_node == expr.id for l in g.links)
        assert win.scene.node_items[node.id].node is fresh
        assert win.selected_node == node.id and "换成新代码" in win.statusBar().currentMessage()
        assert not win._dirty                                         # 方案内容没变
        assert win.runner.run_once().node(expr.name).outputs["value"] == 42
    finally:
        registry.unload_plugin_dir(plug)


def test_ui_plugins_reload_asks_before_removing_nodes_whose_plugin_is_gone(win, modal, tmp_path, app):
    """取消勾选的文件夹里的节点正用在流程里：重新加载前先问；不同意什么都不动，同意才删节点。"""
    from cvflow.core import registry
    from PySide6.QtWidgets import QMessageBox
    plug = tmp_path / "used"
    _write_plugin(plug, "bbtest.used", "在用的节点")
    modal.answers["getExistingDirectory"] = str(plug)
    menu_action(win, "插件(&P)", "加载插件文件夹…").trigger(); pump(app)
    folder = str(plug.resolve())
    try:
        g = win.graph
        node = win.scene.add_node("bbtest.used", QPointF(0, 0))
        win._dirty = False
        _toggle_startup_folder(win, app, folder)
        modal.answers["question"] = QMessageBox.No
        menu_action(win, "插件(&P)", "重新加载插件").trigger(); pump(app)
        assert any(node.name in t for t in modal.texts("question"))
        assert registry.has("bbtest.used") and g.nodes.get(node.id) is node and node.id in win.scene.node_items
        assert not win._dirty
        assert _startup_menu(win, app) == [(folder, False)]           # 还是取消勾选的样子，等下次再重新加载
        modal.answers["question"] = QMessageBox.Yes
        menu_action(win, "插件(&P)", "重新加载插件").trigger(); pump(app)
        assert not registry.has("bbtest.used")
        assert node.id not in g.nodes and node.id not in win.scene.node_items and win._dirty
        assert _startup_menu(win, app) == []
    finally:
        registry.unload_plugin_dir(plug)


def _solution_using_plugin(tmp_path, type_id: str, label: str):
    """一个用着插件节点的方案（存盘时插件文件夹记进了方案文件），然后插件卸掉：软件里没加载它。"""
    from cvflow.core import Solution, registry
    plug = tmp_path / "theirs"
    _write_plugin(plug, type_id, label)
    registry.load_plugin_dir(plug)
    sol = Solution("uses")
    sol.add_flow(name="main").add_node(registry.create(type_id))
    path = tmp_path / "uses.json"
    sol.save(path)
    registry.unload_plugin_dir(plug)
    assert str(plug.resolve()) in json.loads(path.read_text(encoding="utf-8"))["plugin_dirs"]
    return plug, path


def test_ui_plugins_solution_needing_an_unloaded_plugin_cannot_be_opened(win, modal, tmp_path, app):
    """方案用到的插件不在软件的名单里：报打不开，不问要不要加载、也不偷偷加载方案里记的插件文件夹。"""
    from cvflow.core import registry
    plug, path = _solution_using_plugin(tmp_path, "bbtest.theirs", "方案里的节点")
    before = win.solution
    try:
        win.open_solution(str(path)); pump(app)
        (msg,) = modal.texts("critical")
        assert "无法打开" in msg and "bbtest.theirs" in msg and str(plug.resolve()) not in msg
        assert not modal.texts("question")
        assert not registry.has("bbtest.theirs") and win.solution is before
        assert _startup_menu(win, app) == []
        # 用户自己从「插件」菜单加载了它，方案就能打开
        modal.answers["getExistingDirectory"] = str(plug)
        menu_action(win, "插件(&P)", "加载插件文件夹…").trigger(); pump(app)
        win.open_solution(str(path)); pump(app)
        assert win.solution.path == path.resolve()
    finally:
        registry.unload_plugin_dir(plug)


def test_ui_startup_says_the_last_solution_cannot_open_when_its_plugin_is_not_loaded(app, settings, modal, tmp_path):
    """启动时上次的方案用着名单里没有的插件：报打不开，给一个空方案。"""
    from cvflow.core import registry
    from cvflow.ui.main_window import MainWindow
    plug, path = _solution_using_plugin(tmp_path, "bbtest.startup", "启动时的节点")
    settings.setValue("last_file", str(path))
    w = MainWindow()
    try:
        pump(app)
        assert any("无法打开" in t and "bbtest.startup" in t for t in modal.texts("critical"))
        assert not modal.texts("question") and not registry.has("bbtest.startup")
        assert w.solution is not None and w.solution.path is None
    finally:
        w.close(); pump(app)
        registry.unload_plugin_dir(plug)


def test_ui_startup_gives_an_empty_solution_when_the_last_one_cannot_open(app, settings, modal, tmp_path):
    """上次的方案打不开（比如用到的插件文件夹没了）：弹窗说明原因，然后给一个空方案。

    以前窗口里就没有方案了，「加载插件文件夹」点了也没反应，想把插件补回来都做不到。
    """
    from cvflow.ui.main_window import MainWindow
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": 1, "name": "bad", "flows": [
        {"name": "main", "nodes": [{"id": "n1", "type": "nowhere.missing", "name": "x"}], "links": []}]}),
        encoding="utf-8")
    settings.setValue("last_file", str(bad))
    w = MainWindow()
    try:
        pump(app)
        assert any("无法打开" in t and "nowhere.missing" in t for t in modal.texts("critical"))
        assert w.solution is not None and list(w.solution.flows) == ["main"] and w.solution.path is None
    finally:
        w.close(); pump(app)


# =============================================================== 帮助
def test_ui_help_about(win, modal, app):
    menu_action(win, "帮助(&H)", "关于").trigger(); pump(app)
    assert modal.calls and modal.calls[-1][0] == "about"


def _bug_dialog(win, monkeypatch, cfg=None, sender=None):
    from PySide6.QtWidgets import QMessageBox
    from cvflow.ui import bug_report_dialog as mod
    monkeypatch.setattr(mod.QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    sent = []
    dlg = mod.BugReportDialog(win, load_config=lambda: cfg,
                              sender=sender or (lambda report, c: sent.append(report)))
    return dlg, sent


def _wait(app, cond, ms=3000):
    end = time.monotonic() + ms / 1000
    while not cond() and time.monotonic() < end:
        pump(app, 10)
    return cond()


def test_ui_help_has_report_bug_which_opens_the_dialog(win, app, monkeypatch):
    from cvflow.ui import bug_report_dialog as mod
    opened = []
    monkeypatch.setattr(mod.BugReportDialog, "exec", lambda self: opened.append(self) or 0)
    menu_action(win, "帮助(&H)", "提交 Bug…").trigger(); pump(app)
    assert len(opened) == 1 and opened[0].windowTitle() == "提交 Bug"


def test_ui_bug_report_sends_in_one_click(win, app, monkeypatch):
    from cvflow.bug_report import SmtpConfig
    cfg = SmtpConfig(host="smtp.test")
    dlg, sent = _bug_dialog(win, monkeypatch, cfg)
    assert "callme@tanxinji.com" in " ".join(l.text() for l in dlg.findChildren(type(dlg.status)))
    dlg.btn_send.click(); pump(app)                                   # 没写描述：不发
    assert not sent and "问题描述" in dlg.status.text()
    dlg.description.setPlainText("点运行就卡死")
    dlg.contact.setText("me@example.com")
    dlg.cb_log.setChecked(False)
    dlg.btn_send.click()
    assert _wait(app, lambda: dlg.result() == QDialog.DialogCode.Accepted)
    (report,) = sent
    assert report.description == "点运行就卡死" and report.contact == "me@example.com"
    assert report.include_system and not report.include_log and report.attachments() == {}


def test_ui_bug_report_failure_keeps_the_text_and_says_why(win, app, monkeypatch):
    import smtplib
    from cvflow.bug_report import SmtpConfig

    def fail(report, cfg):
        raise smtplib.SMTPAuthenticationError(535, b"bad")

    dlg, _ = _bug_dialog(win, monkeypatch, SmtpConfig(host="smtp.test"), sender=fail)
    dlg.description.setPlainText("保存方案报错")
    dlg.btn_send.click()
    assert _wait(app, lambda: "发送失败" in dlg.status.text())
    assert "授权码" in dlg.status.text() and dlg.btn_send.isEnabled() and dlg.btn_save.isEnabled()
    assert dlg.description.toPlainText() == "保存方案报错" and dlg.result() != QDialog.DialogCode.Accepted


def test_ui_bug_report_without_config_can_only_save(win, app, monkeypatch, tmp_path):
    from cvflow.ui import bug_report_dialog as mod
    dlg, _ = _bug_dialog(win, monkeypatch, cfg=None)
    assert not dlg.btn_send.isEnabled() and "另存为文件" in dlg.status.text()
    target = tmp_path / "bug.zip"
    monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), "")))
    dlg.description.setPlainText("离线机器上的问题")
    dlg.btn_save.click(); pump(app)
    assert target.is_file() and str(target) in dlg.status.text()


def test_ui_bug_report_preview_shows_what_will_be_sent(win, app, monkeypatch):
    dlg, _ = _bug_dialog(win, monkeypatch)
    dlg.description.setPlainText("预览里要看得到这句")
    dlg.btn_preview.setChecked(True); pump(app)
    text = dlg.preview.toPlainText()
    assert "预览里要看得到这句" in text and "软件和系统信息" in text and "log.txt" in text
    dlg.cb_system.setChecked(False); dlg.cb_log.setChecked(False); pump(app)
    text = dlg.preview.toPlainText()
    assert "软件和系统信息" not in text and "log.txt" not in text


# =============================================================== 参数面板重建的稳定性（回归）
def _dl_node(win, app):
    """放一个深度学习节点并选中，它的"输入个数"会改变端口数量，触发面板与图元重建。"""
    node = win.scene.add_node("dl.onnx_detector", QPointF(100, 500))
    win.scene.select_node(node.id)
    pump(app)
    return node


def test_ui_params_typing_into_port_count_does_not_crash(win, app):
    """在"输入个数"里打字后回车。曾经会把正在发信号的控件同步销毁，导致进程段错误。"""
    node = _dl_node(win, app)
    sb = spin(win.param_panel, "输入个数")
    sb.setFocus()
    sb.selectAll()
    QTest.keyClicks(sb, "4")
    QTest.keyClick(sb, Qt.Key_Return)
    pump(app, 100)
    assert node.get("input_count") == 4
    assert [p.name for p in node.inputs] == ["image", "image2", "image3", "image4"]
    assert "count4" in [p.name for p in node.outputs]
    assert win.scene.node_items[node.id].inputs.keys() == {"image", "image2", "image3", "image4"}
    assert win.param_panel._node is node                      # 面板仍然显示该节点，可继续编辑
    assert spin(win.param_panel, "输入个数").value() == 4


def test_ui_params_typing_then_focus_out_applies_and_survives(win, app):
    node = _dl_node(win, app)
    sb = spin(win.param_panel, "输入个数")
    sb.setFocus()
    sb.selectAll()
    QTest.keyClicks(sb, "3")
    sb.clearFocus()                                            # 不按回车，靠失焦提交
    pump(app, 100)
    assert node.get("input_count") == 3 and len(node.inputs) == 3
    assert spin(win.param_panel, "输入个数").value() == 3


def test_ui_params_repeated_port_edits_keep_panel_usable(win, app):
    node = _dl_node(win, app)
    for want in (4, 2, 6, 1):
        sb = spin(win.param_panel, "输入个数")
        sb.setFocus()
        sb.selectAll()
        QTest.keyClicks(sb, str(want))
        QTest.keyClick(sb, Qt.Key_Return)
        pump(app, 80)
        assert node.get("input_count") == want and len(node.inputs) == want
    assert len(win.scene.node_items[node.id].inputs) == 1


def test_ui_params_reducing_ports_drops_links(win, app):
    node = _dl_node(win, app)
    node.set("input_count", 3)
    win.scene.rebuild_node(node.id)
    pump(app)
    src = node_by_name(win, "取图")
    g = win.solution.flows["main"]
    g.add_link(src.id, "image", node.id, "image3")
    win.scene.set_graph(g)
    win.scene.select_node(node.id)
    pump(app)
    assert any(l.dst_port == "image3" for l in g.links)
    sb = spin(win.param_panel, "输入个数")
    sb.setFocus(); sb.selectAll(); QTest.keyClicks(sb, "1"); QTest.keyClick(sb, Qt.Key_Return)
    pump(app, 100)
    assert not any(l.dst_node == node.id for l in g.links)     # 指向消失端口的连线被断开
    assert "断开" in win.statusBar().currentMessage()


def test_ui_params_rename_field_does_not_crash(win, app):
    """名称输入框提交后也会重建面板，属于同一类风险。"""
    win.scene.select_node(node_by_name(win, "孔").id)
    pump(app)
    name = param_widget(win.param_panel, "名称")
    name.setFocus()
    name.selectAll()
    QTest.keyClicks(name, "HoleArea")      # QTest 送不了非拉丁字符，用 ASCII 走同一条提交路径
    QTest.keyClick(name, Qt.Key_Return)
    pump(app, 100)
    assert node_by_name(win, "HoleArea") is not None
    assert win.param_panel._node.name == "HoleArea"


def test_ui_params_roi_clear_button_does_not_crash(win, app):
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node_by_name(win, "宽度区域").id)
    pump(app)
    assert node_by_name(win, "宽度区域").rect("roi") is not None
    button(win.param_panel.widget(), "✕").click()              # 清除按钮会就地重建面板
    pump(app, 100)
    assert node_by_name(win, "宽度区域").rect("roi") is None
    assert button(win.param_panel.widget(), "放置") is not None


def test_ui_params_advanced_toggle_does_not_crash(win, app):
    win.scene.select_node(node_by_name(win, "阈值").id)
    pump(app)
    button(win.param_panel.widget(), "显示高级参数 (2)").click()   # 按钮点击中重建自身所在面板
    pump(app, 100)
    assert param_widget(win.param_panel, "块大小") is not None
    button(win.param_panel.widget(), "隐藏高级参数 (2)").click()
    pump(app, 100)
    with pytest.raises(LookupError):
        param_widget(win.param_panel, "块大小")


# =============================================================== 结果面板的复制
def _error_row(win, app):
    """放一个未设置模型文件的 ONNX 节点并运行，结果面板的"值"一列就会出现报错信息。"""
    node = win.scene.add_node("dl.onnx_detector", QPointF(100, 500))
    src = node_by_name(win, "取图")
    win.solution.flows["main"].add_link(src.id, "image", node.id, "image")
    win.scene.set_graph(win.solution.flows["main"])
    win.act_run.trigger()
    pump(app)
    win._apply_pending_result()
    tree = win.results_panel.tree
    rows = tree.findItems(node.name, Qt.MatchExactly, 0)
    assert rows, "结果面板里没有该节点"
    return tree, rows[0]


def test_ui_results_error_text_is_visible_in_value_column(win, app):
    tree, row = _error_row(win, app)
    assert "模型文件" in row.text(1)                       # 报错信息显示在"值"一列
    assert row.toolTip(1) == row.text(1) or row.text(1).endswith("…")   # 悬停能看到完整内容


def test_ui_results_ctrl_c_copies_error_row(win, app):
    tree, row = _error_row(win, app)
    QApplication.clipboard().clear()
    tree.setCurrentItem(row)
    row.setSelected(True)
    QTest.keyClick(tree, Qt.Key_C, Qt.ControlModifier)
    pump(app)
    text = QApplication.clipboard().text()
    assert "模型文件" in text and row.text(0) in text      # 整行连同报错一起进了剪贴板


def test_ui_results_context_menu_copies_cell_row_and_all(win, app):
    tree, row = _error_row(win, app)
    rect = tree.visualItemRect(row)
    pos = QPoint(tree.columnWidth(0) + 20, rect.center().y())      # 落在"值"那一列
    tree.customContextMenuRequested.emit(pos)
    pump(app)
    menus = [m for m in tree.findChildren(QMenu) if m.isVisible()]
    assert menus, "右键没有弹出菜单"
    labels = [a.text() for a in menus[0].actions() if a.text()]
    assert "复制此格" in labels and "复制该行" in labels and "复制全部结果" in labels
    QApplication.clipboard().clear()
    next(a for a in menus[0].actions() if a.text() == "复制此格").trigger()
    pump(app)
    cell = QApplication.clipboard().text()
    assert "模型文件" in cell and row.text(0) not in cell          # 只复制了这一格
    QApplication.clipboard().clear()
    next(a for a in menus[0].actions() if a.text() == "复制全部结果").trigger()
    pump(app)
    everything = QApplication.clipboard().text()
    assert "模型文件" in everything and "取图" in everything and everything.count("\n") > 3
    for m in menus:
        m.close()


def test_ui_results_long_value_is_truncated_but_copied_in_full(win, app):
    node = win.scene.add_node("script.python", QPointF(100, 600))
    node.set("code", "def process(ctx, inputs, params, state):\n    return {'out1': 'X' * 500}\n")
    win.act_run.trigger()
    pump(app)
    win._apply_pending_result()
    tree = win.results_panel.tree
    row = tree.findItems(node.name, Qt.MatchExactly, 0)[0]
    child = next(row.child(i) for i in range(row.childCount()) if row.child(i).text(0) == "out1")
    assert len(child.text(1)) < 500 and child.text(1).endswith("…")   # 显示被截断
    assert len(child.toolTip(1)) == 500                                # 悬停是完整的
    QApplication.clipboard().clear()
    tree.setCurrentItem(child)
    child.setSelected(True)
    QTest.keyClick(tree, Qt.Key_C, Qt.ControlModifier)
    pump(app)
    assert QApplication.clipboard().text().count("X") == 500            # 复制到的是完整值


def test_ui_results_banner_text_is_selectable(win, app):
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    assert win.results_panel.banner.textInteractionFlags() & Qt.TextSelectableByMouse


# =============================================================== 多输入节点的图像查看
def test_ui_image_input_picker_hidden_for_single_input_node(win, app):
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.scene.select_node(node_by_name(win, "孔").id)
    pump(app)
    assert not win.input_pick.isVisible()          # 单输入节点不显示选择框


def test_ui_image_input_picker_switches_between_two_inputs(win, app):
    """位运算节点有 a、b 两路图像输入，选择框应能切换查看哪一路。"""
    g = win.solution.flows["main"]
    node = win.scene.add_node("preprocess.bitwise", QPointF(100, 520))
    g.add_link(node_by_name(win, "灰度").id, "image", node.id, "a")
    g.add_link(node_by_name(win, "阈值").id, "image", node.id, "b")
    win.scene.set_graph(g)
    win.scene.select_node(node.id)
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    assert win.input_pick.isVisible() and win.input_pick.count() == 3
    assert [win.input_pick.itemText(i) for i in range(3)] == ["输入 1", "输入 2", "输出"]
    assert "输出" in win.image_title.text()                               # 该节点有图像输出，默认看输出
    win.input_pick.setCurrentIndex(0)
    pump(app)
    first = win.image_view.image.data.copy()
    assert "输入 1" in win.image_title.text()
    win.input_pick.setCurrentIndex(1)
    pump(app)
    second = win.image_view.image.data
    assert second.shape == first.shape and not (second == first).all()   # 确实换了另一路的图
    assert "输入 2" in win.image_title.text()
    assert set(np.unique(second)) <= {0, 255}                            # 第二路是阈值后的二值图


def test_ui_image_multi_input_dl_node_shows_each_input_and_its_overlays(win, app, tmp_path):
    """两路输入的 ONNX 检测节点：每一路都能看到自己的图和自己的检测框。"""
    from nodes_helpers import make_constant_detector
    model = str(make_constant_detector(tmp_path / "det.onnx", [(320, 320, 80, 40, 0, 0.9)]))
    g = win.solution.flows["main"]
    node = win.scene.add_node("dl.onnx_detector", QPointF(100, 620))
    node.set("input_count", 2)
    node.set("model_path", model)
    win.scene.rebuild_node(node.id)
    g.add_link(node_by_name(win, "取图").id, "image", node.id, "image")
    g.add_link(node_by_name(win, "渲染").id, "image", node.id, "image2")
    win.scene.set_graph(g)
    win.scene.select_node(node.id)
    win.act_run.trigger(); pump(app, 200); win._apply_pending_result()
    nr = win.runner.last_result.node_results[node.id]
    assert nr.status.value == "ok", nr.error
    assert nr.outputs["count"] == 1 and nr.outputs["count2"] == 1        # 两路各自有结果
    assert win.input_pick.isVisible() and win.input_pick.count() == 2
    boxes_1 = len([o for o in win.image_view._overlay_items])
    assert boxes_1 > 0                                                   # 第一路看到检测框
    win.input_pick.setCurrentIndex(1)
    pump(app)
    assert "输入 2" in win.image_title.text()
    assert len(win.image_view._overlay_items) > 0                        # 第二路也看到自己的检测框
    groups = {o.group for o in nr.overlays if o.kind == "rect"}
    assert groups == {"image", "image2"}                                 # 叠加层按来源分开标记


def test_ui_image_all_overlays_ignores_input_filter(win, app):
    g = win.solution.flows["main"]
    node = win.scene.add_node("preprocess.bitwise", QPointF(100, 520))
    g.add_link(node_by_name(win, "灰度").id, "image", node.id, "a")
    g.add_link(node_by_name(win, "阈值").id, "image", node.id, "b")
    win.scene.set_graph(g)
    win.scene.select_node(node.id)
    win.act_run.trigger(); pump(app); win._apply_pending_result()
    win.all_overlays.setChecked(True)
    pump(app)
    assert len(win.image_view._overlay_items) > 0                        # 勾选后显示全流程的叠加层
    win.all_overlays.setChecked(False)


def test_ui_source_nodes_have_a_trigger_icon_on_the_node(win, app):
    """相机 / 图像文件 / 图像文件夹在画布上的卡片里带一个触发图标，点它只触发这一路。

    产线上这一步由 PLC 报文触发，这个图标是现场手工验证用的——所以它必须真的接到
    FlowRunner.trigger_source 上，而且不能顺手把节点拖走。
    """
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QGraphicsSceneMouseEvent
    from cvflow.core.registry import registry

    calls: list = []
    win.runner.trigger_source = lambda nid, *a, **k: calls.append(nid)

    folder = next(n for n in win.graph.nodes.values() if n.type_id == "source.image_folder")
    item = win.scene.node_items[folder.id]
    rect = item.trigger_rect()
    assert rect is not None                                   # 可触发的节点才有这个图标
    before = item.pos()

    def send(kind, pos):
        ev = QGraphicsSceneMouseEvent(kind)
        ev.setPos(pos)
        ev.setScenePos(item.mapToScene(pos))
        ev.setButton(Qt.LeftButton)
        ev.setButtons(Qt.LeftButton)
        ev.setButtonDownScenePos(Qt.LeftButton, item.mapToScene(pos))
        (item.mousePressEvent if kind == QEvent.GraphicsSceneMousePress else item.mouseReleaseEvent)(ev)

    send(QEvent.GraphicsSceneMousePress, rect.center())
    send(QEvent.GraphicsSceneMouseRelease, rect.center())      # 抬手也要拦，否则 Qt 会选中节点
    pump(app)
    assert calls == [folder.id]                               # 点图标＝触发这一路
    assert item.pos() == before                               # 没有被当成拖拽
    assert item.isSelected() is False                         # 也不该选中它（右边参数面板不会乱跳）

    # 点在标题别处：不触发，但照常选中节点
    send(QEvent.GraphicsSceneMousePress, rect.center() + QPointF(-60, 0))
    send(QEvent.GraphicsSceneMouseRelease, rect.center() + QPointF(-60, 0))
    pump(app)
    assert calls == [folder.id]
    assert item.isSelected() is True

    # 另外两个源节点也可触发；别的节点没有这个图标
    for type_id in ("source.image_file", "source.camera"):
        assert registry.get(type_id).triggerable is True, type_id
    thresh = next(n for n in win.graph.nodes.values() if n.type_id == "preprocess.threshold")
    assert win.scene.node_items[thresh.id].trigger_rect() is None


def test_ui_trigger_icon_shows_running_state(win, app):
    """图标有两个状态：空闲画"暂停"两道竖杠，正在触发画实心三角。"""
    folder = next(n for n in win.graph.nodes.values() if n.type_id == "source.image_folder")
    item = win.scene.node_items[folder.id]
    assert item.is_triggering() is False                      # 没触发时是空闲
    win.scene.branch_busy = lambda nid: nid == folder.id       # 装成这一路正在跑
    assert item.is_triggering() is True
    win.scene.branch_busy = lambda nid: (_ for _ in ()).throw(RuntimeError("探测失败"))
    assert item.is_triggering() is False                      # 探测出错也不能让界面崩

def test_ui_dl_node_shows_arrival_and_weight_group(win, app, tmp_path):
    """深度学习节点的参数面板上有「输入到达方式」，高级参数里有「权重共享组」、没有「超时（秒）」。"""
    from PySide6.QtCore import QPointF
    node = win.scene.add_node("dl.onnx_classifier", QPointF(50, 50))
    pump(app)
    win.scene.select_node(node.id); pump(app)
    panel = win.param_panel
    arrival = param_widget(panel, "输入到达方式")
    assert arrival.currentText() == "同步" and arrival.currentData() == "sync"
    button(panel.widget(), next(b.text() for b in panel.widget().findChildren(QPushButton)
                                if b.text().startswith("显示高级参数"))).click()
    pump(app)
    assert param_widget(panel, "权重共享组") is not None
    with pytest.raises(LookupError):
        param_widget(panel, "超时（秒）")


def test_ui_comm_ads_device_points_and_symbol_picker(win, modal, monkeypatch, app):
    """倍福 ADS：建设备、从 PLC 的符号表里挑变量建数据点（类型自动带出来）、测试连接、手动读写。"""
    from cvflow.comm.ads import AdsSimulatorServer
    from cvflow.ui import comm_dialogs as cd
    from PySide6.QtWidgets import QMessageBox, QTabWidget
    sim = AdsSimulatorServer()
    sim.add_symbol("MAIN.bTrigger", "bool", False, comment="触发")
    sim.add_symbol("GVL.aTraj", "float32", [0.0] * 4, count=4, comment="轨迹")
    sim.add_symbol("GVL.fWidth", "float64", 1.5)
    sim.start()
    panel = win.comm_panel
    win.bottom_tabs.setCurrentWidget(panel); pump(app)
    tabs = panel.findChild(QTabWidget)
    try:
        def add_ads(self):
            self.name.setText("beckhoff"); self.kind.setCurrentIndex(self.kind.findData("ads"))
            assert "未经真机验证" not in self.kind.currentText()
            self._fields["host"].setText("127.0.0.1"); self._fields["port"].setValue(sim.bound_port)
            self._fields["net_id"].setText("1.2.3")
            assert "AMS Net ID" in self.validate()          # Net ID 写得不对：当场指出来
            self._fields["net_id"].setText("")
            self._fields["auto_route"].setChecked(True)
            assert "没有填 PLC 密码" in self.validate()
            self._fields["auto_route"].setChecked(False)
            assert self.validate() == ""
            return QDialog.Accepted
        monkeypatch.setattr(cd.DeviceDialog, "exec", add_ads)
        tabs.setCurrentWidget(panel.dev_table.parent()); pump(app)
        button(panel.dev_table.parent(), "添加").click(); pump(app)
        dev = win.comm.devices["beckhoff"]
        assert dev.kind == "ads"

        tabs.setCurrentWidget(panel.point_table.parent()); pump(app)
        panel.point_device.setCurrentIndex(panel.point_device.findData(dev.id)); pump(app)

        def pick(self):
            assert self.table.rowCount() == 3 and "共 3 个变量" in self.count.text()
            self.filter.setText("traj")
            assert self.table.rowCount() == 1 and self.table.item(0, 1).text() == "ARRAY [0..3] OF REAL"
            assert "请先选中" in self.validate()
            self.table.selectRow(0)
            return QDialog.Accepted
        monkeypatch.setattr(cd.SymbolPickerDialog, "exec", pick)

        def add_point(self):
            assert isinstance(self, cd.AdsPointDialog) and self.browse.isEnabled()
            self.symbol.setText("")
            assert "没有填 PLC 变量名" in self.validate()
            self.browse.click()                             # 从 PLC 选择…
            assert self.symbol.text() == "GVL.aTraj" and self.name.text() == "aTraj"
            assert self.dtype.currentData() == "float32" and self.count.value() == 4
            assert self.description.text() == "轨迹"
            assert "ARRAY[0..3] OF REAL" in self.span.text() and "16 字节" in self.span.text()
            self.name.setText("traj")
            self.direction.setCurrentIndex(self.direction.findData("read_write"))
            self.dtype.setCurrentIndex(self.dtype.findData("string"))
            assert not self.count.isEnabled() and self.length.isEnabled()
            self.dtype.setCurrentIndex(self.dtype.findData("float32"))
            self.count.setValue(4)
            return QDialog.Accepted
        monkeypatch.setattr(cd.AdsPointDialog, "exec", add_point)
        button(panel.point_table.parent(), "添加").click(); pump(app)
        assert panel.point_table.rowCount() == 1
        assert panel.point_table.item(0, 1).text() == "PLC 变量"
        assert panel.point_table.item(0, 2).text() == "GVL.aTraj"
        assert panel.point_table.item(0, 4).text() == "float32×4"
        assert "ARRAY[0..3] OF REAL" in panel.point_table.item(0, 7).toolTip()
        assert dev.point("traj").symbol == "GVL.aTraj"

        # 重名被拒；没有设备可连时「从 PLC 选择」是灰的
        dlg = cd.AdsPointDialog(panel, None, ["traj"], [])
        dlg.name.setText("traj")
        assert "已经有一个数据点" in dlg.validate() and not dlg.browse.isEnabled()
        # PLC 连不上时给出原因，不崩
        warned = []
        monkeypatch.setattr(cd.QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a[2])))
        from cvflow.comm.ads import AdsDevice
        dead = AdsDevice("dead", {"host": "127.0.0.1", "port": 1, "connect_timeout_s": 0.3})
        cd.AdsPointDialog(panel, None, [], [], device=dead).browse.click()
        assert warned and "读不到 PLC 的符号表" in warned[0]

        # 「读取一次」与设备页的「测试连接」
        panel.point_table.selectRow(0)
        button(panel.point_table.parent(), "读取一次").click(); pump(app)
        assert any("traj = [0.0, 0.0, 0.0, 0.0]" in t for t in modal.texts("information"))
        tabs.setCurrentWidget(panel.dev_table.parent()); pump(app)
        panel.dev_table.selectRow(panel.dev_table.rowCount() - 1)
        button(panel.dev_table.parent(), "测试连接").click(); pump(app)
        assert any("CVFlow Sim 3.1.4024" in t and "traj（GVL.aTraj）" in t for t in modal.texts("information"))

        # 调试区手动读写：数组填一串数
        dev.connect(); pump(app, 300)
        assert dev.connected
        tabs.setCurrentWidget(panel.log_table.parent()); pump(app)
        panel.mb_dev.setCurrentIndex(panel.mb_dev.findData(dev.id)); pump(app)
        panel.mb_point.setCurrentText("traj")
        panel.mb_value.setText("1.5, 2.5, 3.5, 4.5")
        button(panel.log_table.parent(), "写入").click(); pump(app)
        assert "4 个值" in panel.mb_result.text()
        assert sim.get("GVL.aTraj") == [1.5, 2.5, 3.5, 4.5]
        button(panel.log_table.parent(), "读取").click(); pump(app)
        assert "1.5" in panel.mb_result.text()
        panel.mb_value.setText("1.5")
        button(panel.log_table.parent(), "写入").click(); pump(app)
        assert "要写 4 个" in panel.mb_result.text()
        # 设备表上能看到 PLC 的运行状态
        pump(app, 400)
        row = panel.dev_table.rowCount() - 1
        assert "运行" in " ".join(panel.dev_table.item(row, c).text()
                                 for c in range(panel.dev_table.columnCount()))
    finally:
        for d in list(win.comm.devices.values()):
            if d.kind == "ads":
                d.disconnect()
        sim.stop()


# =============================================================== 运行模式：后台切换、可以换着看流程
def test_ui_run_mode_starts_in_the_background(win, app, monkeypatch):
    """进入运行模式时连设备、开相机、加载模型都在后台做，界面不卡；做完再把界面切过去。"""
    from cvflow.core.runtime import FlowRunner
    real = FlowRunner.start

    def slow_start(self):
        time.sleep(0.6)
        return real(self)
    monkeypatch.setattr(FlowRunner, "start", slow_start)
    t0 = time.monotonic()
    win.act_run_mode.trigger()
    assert time.monotonic() - t0 < 0.3
    assert win.mode_switching and win.status_run.text() == "正在进入运行模式…"
    assert not win.act_run_mode.isEnabled() and not win.palette.isEnabled()
    win.act_run_mode.trigger()                       # 切换中再点一下不起作用
    assert win.act_run_mode.isChecked()
    wait_mode(win, app)
    assert win.run_mode and win.status_run.text() == "运行模式" and win.act_run_mode.isEnabled()
    assert all(r.running for r in win.runners.values())
    win.act_run_mode.trigger()
    assert win.status_run.text() == "正在退出运行模式…"
    wait_mode(win, app)
    assert not win.run_mode and win.palette.isEnabled() and not any(r.running for r in win.runners.values())


def test_ui_flows_can_be_switched_in_run_mode(win, app):
    """运行模式下可以换着看别的流程，看的那个流程照样锁着不能改。"""
    win.toggle_run_mode(True); wait_mode(win, app)
    assert win.flow_combo.isEnabled()
    win.flow_combo.setCurrentText("learning"); pump(app)
    assert win.current_flow == "learning"
    assert win.scene.add_node("preprocess.blur", QPointF(0, 0)) is None
    assert win.runners["main"].running and win.runners["learning"].running
    win.flow_combo.setCurrentText("main"); pump(app)
    assert win.current_flow == "main"
    win.toggle_run_mode(False); wait_mode(win, app)


def test_ui_closing_while_run_mode_is_starting_stops_cleanly(app, settings, modal, monkeypatch):
    from cvflow.core.runtime import FlowRunner
    from cvflow.ui.main_window import MainWindow
    real = FlowRunner.start

    def slow_start(self):
        time.sleep(0.4)
        return real(self)
    monkeypatch.setattr(FlowRunner, "start", slow_start)
    w = MainWindow(str(DEMO))
    w.show(); pump(app)
    runners = list(w.runners.values())
    w.toggle_run_mode(True)
    assert w.mode_switching
    w._dirty = False
    w.close(); pump(app, 50)
    assert not w.mode_switching and not w.run_mode
    assert not any(r.running for r in runners)
