"""Main window: wires solution, flows, runners, communication and all panels together."""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFrame, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QSplitter, QTabWidget, QToolBar, QToolButton, QVBoxLayout, QWidget)

from .. import bug_report
from ..comm import CommManager, set_manager
from ..core import FlowRunner, Graph, Solution, Trigger, TriggerSource, events, paths, registry
from ..core.graph import MIGRATIONS
from ..core.registry import UnknownNodeType, dir_key
from ..core.node import Node, NodeStatus
from ..core.engine import RunResult, align_overlays
from ..core.events import EventBus
from ..core.types import Image, Overlay, Rect
from .autostart import AutoStart, AutoStartDialog
from .bridge import EventBridge
from .camera_dialog import CameraDialog
from .code_editor import CodeEditor
from .comm_panel import CommPanel
from .i18n import tr
from .image_view import ImageView
from .log_panel import LogPanel
from .node_editor import NodeScene, NodeView
from .palette import NodePalette
from .param_panel import ParamPanel
from .results_panel import ResultsPanel
from .theme import C, ElidedLabel, M, app_icon, make_icon, soft_chip_style, tabular, ui_font
from .variables_panel import VariablesPanel

log = logging.getLogger("cvflow.ui")
OUTPUT_PICK = "__output__"      # 图像选择框里代表"节点输出"的标记


def _brief(v) -> str:
    """试运行输出在日志里的简短写法：图像只说尺寸，数组只说形状，其余截断到一行。"""
    import numpy as np
    if isinstance(v, Image):
        return f"Image {v.width}×{v.height}" + (" gray" if v.is_gray else "")
    if isinstance(v, np.ndarray):
        return f"ndarray{tuple(v.shape)} {v.dtype}"
    text = repr(v)
    return text if len(text) <= 120 else text[:117] + "…"


class MainWindow(QMainWindow):
    preload_message = Signal(str)        # 后台预加载线程 → 状态栏（跨线程只能走信号）
    mode_switched = Signal(int, bool, list)   # 后台进入 / 退出运行模式做完了：(第几次切换, 目标, 启动时的问题)

    #: 中央三个工作区（图像、流程、脚本）均分时的相对权重。脚本要写代码，给得和图像一样宽。
    CENTER_WEIGHTS = (3.0, 2.0, 3.0)

    def __init__(self, solution_path: str | None = None) -> None:
        super().__init__()
        bug_report.install_log_buffer()      # 提交 bug 时附带最近的日志
        self.setWindowTitle("CVFlow")
        self.setWindowIcon(app_icon())
        self.resize(1500, 920)
        registry.load_builtins()

        self.solution: Solution | None = None
        self.runners: dict[str, FlowRunner] = {}
        self.comm: CommManager | None = None
        self.bridge: EventBridge | None = None
        self.current_flow = ""
        self.selected_node: str | None = None
        self.run_mode = False
        self._mode_thread: threading.Thread | None = None   # 后台进出运行模式的线程（见 toggle_run_mode）
        self._mode_gen = 0
        self._quiet_gen = -1                 # 哪一次切换是启动时自动运行发起的（有问题只写日志，不弹窗）
        self._dirty = False
        self._pending_result: RunResult | None = None
        self._center_sizes: list[int] = []
        self._center_shape: tuple[int, ...] = ()   # 上面那组尺寸属于哪一种可见组合
        self._code_target: tuple[str, str, str] | None = None   # 脚本区在编辑 (流程, 节点, 参数)
        self._roi_target: tuple[str, str] = ("", "")            # 正在摆框的 (节点, 参数)
        self._code_applied = ""                    # 已应用的脚本原文，用来判断"有没有改动"
        self._default_docks = False
        self._preloading: set[int] = set()      # 正在后台加载模型的节点（按对象），避免重复开线程
        self._preload_threads: set[threading.Thread] = set()   # 收尾时要等它们做完（见 _wait_preloads）
        # 插件菜单里列的文件夹（启动时从软件设置读出来，加载新文件夹时追加），以及其中取消了勾选、
        # 等「重新加载插件」时才卸掉的那些。见下面 plugins 一节。
        self._plugin_dirs: list[str] = []
        self._plugin_dirs_off: set[str] = set()
        self._update_checker = None             # 后台查更新的对象（见 check_for_updates）
        self._update_dialog = None
        self._update_manual = False             # 这一次检查是不是用户从菜单里点的

        self._autorun_timer = QTimer(self)
        self._autorun_timer.setSingleShot(True)
        self._autorun_timer.setInterval(150)
        self._autorun_timer.timeout.connect(self.run_once)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(40)
        self._refresh_timer.timeout.connect(self._apply_pending_result)
        self._edit_loop_timer = QTimer(self)
        self._edit_loop_timer.timeout.connect(self.run_once)
        self._vars_timer = QTimer(self)
        self._vars_timer.setSingleShot(True)
        self._vars_timer.setInterval(200)

        self._build_ui()
        self._build_toolbar()
        self._build_menu()
        self.preload_message.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.mode_switched.connect(self._on_mode_switched)
        self._vars_timer.timeout.connect(self.variables_panel.refresh)

        s = QSettings()
        if s.value("geometry") is not None:
            self.restoreGeometry(s.value("geometry"))
        if s.value("state") is not None:
            self.restoreState(s.value("state"))
        else:
            self._default_docks = True          # 没有保存过布局：显示时按窗口高度给一次默认尺寸
        self._restore_center_layout(s)

        self._load_remembered_plugins()      # 先于打开方案：方案里可能用着这些插件节点
        if solution_path:
            self.open_solution(solution_path)
        else:
            last = str(s.value("last_file", "") or "")
            if last and Path(last).is_file():
                self.open_solution(last)
        if self.solution is None:
            # 没有上次的方案，或者它打不开（已经弹窗说明原因）：给一个空方案，
            # 否则窗口里没有方案，连「加载插件文件夹」都点了没反应
            self.new_solution()

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        """工作区结构：顶部项目/执行栏，左侧算法库，中央图像＋流程，右侧参数，底部结果与日志。"""
        self.scene = NodeScene(self)
        self.view = NodeView(self.scene)
        self.scene.node_selected.connect(self._on_node_selected)
        self.scene.node_double_clicked.connect(self._on_node_double_clicked)
        self.scene.node_enabled_changed.connect(self._on_node_enabled_changed)
        self.scene.node_duplicated.connect(self._on_node_duplicated)
        self.scene.graph_changed.connect(self._on_graph_changed)
        self.scene.trigger_requested.connect(self._on_trigger_requested)
        # 节点上的触发图标据此显示"正在触发"：问当前流程的 FlowRunner
        self.scene.branch_busy = lambda nid: bool(self.runner and self.runner.branch_busy(nid))
        self.scene.message.connect(lambda m: self.statusBar().showMessage(m, 4000))

        # ---- 中央：图像、流程、脚本三个主工作区（脚本按需出现）----
        self.image_pane = self._build_image_pane()
        self.flow_pane = self._build_flow_pane()
        self.code_pane = self._build_code_pane()
        self.center = QSplitter(Qt.Horizontal)
        self.center.setObjectName("center_splitter")
        self.center.setHandleWidth(6)
        self.center_panes = [self.image_pane, self.flow_pane, self.code_pane]
        self.center_buttons = [self.btn_expand_image, self.btn_expand_flow, self.btn_expand_code]
        for i, pane in enumerate(self.center_panes):
            self.center.addWidget(pane)
            self.center.setStretchFactor(i, int(self.CENTER_WEIGHTS[i]))
            self.center.setCollapsible(i, True)
        self.code_pane.hide()                   # 写脚本时才出现，平时不占地方
        self.center.splitterMoved.connect(lambda *_: self._sync_expand_buttons())
        host = QWidget()
        hl = QVBoxLayout(host)
        hl.setContentsMargins(M["gap"], M["gap"], M["gap"], M["gap"])
        hl.addWidget(self.center)
        self.setCentralWidget(host)

        # ---- 左侧：算法工具箱 ----
        self.palette = NodePalette()
        self.palette.node_activated.connect(self._add_node_at_center)
        self.dock_palette = self._dock(tr("Nodes"), self.palette, Qt.LeftDockWidgetArea, "dock_palette")
        self.dock_palette.setMinimumWidth(190)

        # ---- 右侧：当前节点的参数与输出 ----
        self.param_panel = ParamPanel()
        self.param_panel.param_changed.connect(self._on_param_changed)
        self.param_panel.node_renamed.connect(self._on_node_renamed)
        self.param_panel.node_enabled_changed.connect(self.scene.set_node_enabled)
        self.param_panel.roi_edit_requested.connect(self._begin_roi_edit)
        self.param_panel.roi_show_requested.connect(self._show_roi)
        self.image_view.roi_edit_ended.connect(lambda: self._update_image())   # 摆完框把图像面板还回去
        self.param_panel.code_edit_requested.connect(self.open_code_editor)
        self.dock_params = self._dock(tr("Parameters"), self.param_panel, Qt.RightDockWidgetArea, "dock_params")
        self.dock_params.setMinimumWidth(260)

        # ---- 底部：结果、通信、变量、日志 ----
        self.results_panel = ResultsPanel()
        self.log_panel = LogPanel()
        self.comm_panel = CommPanel(CommManager(EventBus()), lambda: list(self.solution.flows) if self.solution else [])
        self.comm_panel.config_changed.connect(self._mark_dirty)
        self.variables_panel = VariablesPanel()
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.setDocumentMode(True)
        self.bottom_tabs.addTab(self.results_panel, tr("Results"))
        self.bottom_tabs.addTab(self.comm_panel, tr("Communication"))
        self.bottom_tabs.addTab(self.variables_panel, tr("Variables"))
        self.bottom_tabs.addTab(self.log_panel, tr("Log"))
        self.dock_bottom = self._dock(tr("Output"), self.bottom_tabs, Qt.BottomDockWidgetArea, "dock_bottom")
        self.dock_bottom.setMinimumHeight(140)

        self._build_status_bar()

    def _dock(self, title: str, widget: QWidget, area, name: str) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable)
        self.addDockWidget(area, d)
        return d

    # ---- 工作区面板外壳 ----
    def _pane(self) -> tuple[QWidget, QHBoxLayout, QVBoxLayout]:
        """统一的工作区外壳：标题栏（标题 + 工具）+ 内容区，返回 (面板, 标题栏布局, 内容布局)。"""
        pane = QWidget()
        pane.setObjectName("pane")
        pane.setMinimumWidth(180)          # 工作区可以被拖得很窄（再窄就折叠），分隔条始终有行程
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        header = QFrame()
        header.setObjectName("paneHeader")
        header.setFixedHeight(36)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(M["gap_l"], 0, M["gap"], 0)
        hl.setSpacing(M["gap"])
        header.installEventFilter(self)              # 变窄时按优先级收起次要控件
        lay.addWidget(header)
        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        lay.addLayout(body, 1)
        return pane, hl, body

    def _pane_title(self, text: str) -> QLabel:
        lbl = ElidedLabel(text)
        lbl.setFont(ui_font(M["font_title"], True))
        lbl.setMinimumWidth(56)                   # 同上：流程名不至于被挤没
        return lbl

    def _tool_button(self, icon: str, tip: str, slot, checkable: bool = False) -> QToolButton:
        b = QToolButton()
        b.setIcon(make_icon(icon, C["muted"], 16))
        b.setIconSize(QSize(16, 16))
        b.setToolTip(tip)
        b.setAccessibleName(tip)                       # 图标按钮也要有可访问的名称
        b.setCheckable(checkable)
        b.setAutoRaise(True)
        b.setFixedSize(28, 28)
        b.clicked.connect(slot)
        return b

    def _build_image_pane(self) -> QWidget:
        pane, hl, body = self._pane()
        self.image_title = ElidedLabel("—", Qt.ElideMiddle)
        self.image_title.setFont(ui_font(M["font_title"], True))
        self.image_title.setMinimumWidth(56)      # 窗格被拖得很窄时标题也至少留几个字，不整条消失
        self.image_title.setToolTip(tr("Image of the selected node"))
        self.input_pick = QComboBox()
        self.input_pick.setToolTip("选择查看该节点的哪一路输入")
        self.input_pick.setMinimumWidth(84)
        self.input_pick.setFixedHeight(26)
        self.input_pick.hide()
        self.input_pick.currentIndexChanged.connect(lambda _: self._update_image())
        self.all_overlays = QCheckBox(tr("All overlays"))
        self.all_overlays.setToolTip(tr("Show the overlays of every node in this run"))
        self.all_overlays.toggled.connect(lambda _: self._update_image())
        self.image_view = ImageView()
        fit = QPushButton(tr("Fit"))
        fit.setIcon(make_icon("fit", C["muted"], 16))
        fit.setFixedHeight(26)
        fit.setToolTip(tr("Fit the image to the view"))
        fit.clicked.connect(self.image_view.fit)
        one = QPushButton("1:1")
        one.setFixedHeight(26)
        one.setToolTip(tr("Show the image at 100%"))
        one.clicked.connect(self.image_view.actual_size)
        self.btn_expand_image = self._tool_button("expand", tr("Maximise the image area"),
                                                  lambda: self._toggle_expand(0), checkable=True)
        self.btn_one_to_one = one
        self.image_header_sep = self._separator()
        hl.addWidget(self.image_title, 1)
        hl.addWidget(self.input_pick)
        hl.addWidget(self.all_overlays)
        hl.addWidget(self.image_header_sep)
        hl.addWidget(fit)
        hl.addWidget(one)
        hl.addWidget(self.btn_expand_image)
        self.image_header = hl.parentWidget()      # 标题栏，用来按宽度收起次要控件

        body.addWidget(self.image_view, 1)
        foot = QHBoxLayout()
        foot.setContentsMargins(M["gap_l"], 3, M["gap_l"], 3)
        self.pixel_label = ElidedLabel("")
        self.pixel_label.setObjectName("muted")
        self.pixel_label.setFont(tabular(ui_font(M["font_s"])))
        self.image_zoom_label = QLabel("")
        self.image_zoom_label.setObjectName("muted")
        self.image_zoom_label.setFont(tabular(ui_font(M["font_s"])))
        self.image_view.pixel_info.connect(self.pixel_label.setText)
        self.image_view.zoom_changed.connect(lambda z: self.image_zoom_label.setText(f"{tr('zoom')} {z * 100:.0f}%"))
        foot.addWidget(self.pixel_label, 1)
        foot.addWidget(self.image_zoom_label)
        foot_w = QFrame()
        foot_w.setObjectName("paneFooter")
        foot_w.setStyleSheet(f"QFrame#paneFooter {{ background: {C['panel']}; border-top: 1px solid {C['border']}; }}")
        foot_w.setLayout(foot)
        body.addWidget(foot_w)
        return pane

    def _build_flow_pane(self) -> QWidget:
        pane, hl, body = self._pane()
        self.flow_title = self._pane_title(tr("Flow"))
        self.flow_info = ElidedLabel("")
        self.flow_info.setObjectName("muted")
        self.flow_zoom_label = QLabel("")        # 短文字，不省略：放不下时整条收起（见 eventFilter）
        self.flow_zoom_label.setObjectName("muted")
        self.flow_zoom_label.setFont(tabular(ui_font(M["font_s"])))
        self.view.zoom_changed.connect(lambda z: self.flow_zoom_label.setText(f"{tr('zoom')} {z * 100:.0f}%"))
        fit = QPushButton(tr("Fit"))
        fit.setIcon(make_icon("fit", C["muted"], 16))
        fit.setFixedHeight(26)
        fit.setToolTip(tr("Fit all nodes (F)"))
        fit.clicked.connect(self.view.fit_all)
        self.btn_expand_flow = self._tool_button("expand", tr("Maximise the flow area"),
                                                 lambda: self._toggle_expand(1), checkable=True)
        self.btn_orient = self._tool_button("split_v", tr("Switch image / flow arrangement"), self._toggle_orientation)
        self.flow_header_sep = self._separator()
        hl.addWidget(self.flow_title)
        hl.addWidget(self.flow_info, 1)
        hl.addWidget(self.flow_zoom_label)
        hl.addWidget(self.flow_header_sep)
        hl.addWidget(fit)
        hl.addWidget(self.btn_orient)
        hl.addWidget(self.btn_expand_flow)
        self.flow_header = hl.parentWidget()
        body.addWidget(self.view, 1)
        return pane

    def _build_code_pane(self) -> QWidget:
        """脚本工作区：Python 脚本节点的代码在这里写。

        放在中央而不是弹窗里，是因为写脚本时要**一边看流程和图像**：节点还选着、运行结果还在，
        改完按 Ctrl+Enter 应用就能立刻看到这一帧的变化。参数面板里那个小框留着改一两行用。
        """
        pane, hl, body = self._pane()
        self.code_title = ElidedLabel(tr("Script"), Qt.ElideMiddle)
        self.code_title.setFont(ui_font(M["font_title"], True))
        self.code_title.setMinimumWidth(56)
        self.code_title.setToolTip(tr("Node and parameter being edited"))
        self.code_edit = CodeEditor(font_size=M["font"])
        self.code_edit.apply_requested.connect(self._apply_code)
        self.code_edit.trial_requested.connect(self._trial_run_code)
        self.code_edit.textChanged.connect(self._sync_code_state)
        self.code_edit.cursorPositionChanged.connect(self._sync_code_state)
        self.btn_code_apply = QPushButton(tr("Apply"))
        self.btn_code_apply.setObjectName("primary")
        self.btn_code_apply.setFixedHeight(26)
        self.btn_code_apply.setToolTip(tr("Apply the code to the node (Ctrl+Enter)"))
        self.btn_code_apply.clicked.connect(self._apply_code)
        self.btn_code_revert = QPushButton(tr("Revert"))
        self.btn_code_revert.setFixedHeight(26)
        self.btn_code_revert.setToolTip(tr("Go back to the code the node is running"))
        self.btn_code_revert.clicked.connect(self._revert_code)
        self.btn_code_trial = QPushButton(tr("Trial run"))
        self.btn_code_trial.setFixedHeight(26)
        self.btn_code_trial.setToolTip(tr("Re-run only this node on the inputs of the last run (Ctrl+Shift+Enter)"))
        self.btn_code_trial.clicked.connect(self._trial_run_code)
        self.btn_expand_code = self._tool_button("expand", tr("Maximise the script area"),
                                                 lambda: self._toggle_expand(2), checkable=True)
        # 注意包一层 lambda：clicked 会带一个 bool，直连过去会变成 ask=False，
        # 于是"关闭"按钮会把没应用的代码悄悄丢掉。
        close = self._tool_button("close", tr("Close the script area"), lambda: self._close_code_pane())
        self.code_header_sep = self._separator()
        hl.addWidget(self.code_title, 1)
        hl.addWidget(self.code_header_sep)
        hl.addWidget(self.btn_code_revert)
        hl.addWidget(self.btn_code_trial)
        hl.addWidget(self.btn_code_apply)
        hl.addWidget(self.btn_expand_code)
        hl.addWidget(close)
        self.code_header = hl.parentWidget()
        body.addWidget(self.code_edit, 1)
        foot = QHBoxLayout()
        foot.setContentsMargins(M["gap_l"], 3, M["gap_l"], 3)
        self.code_status = ElidedLabel("")
        self.code_status.setObjectName("muted")
        self.code_status.setFont(ui_font(M["font_s"]))
        self.code_status.setTextFormat(Qt.PlainText)       # 报错里常有 "<"，别被当成富文本
        self.code_pos = QLabel("")
        self.code_pos.setObjectName("muted")
        self.code_pos.setFont(tabular(ui_font(M["font_s"])))
        # 出错时出现：点一下跳到出错行
        self.btn_code_goto = QPushButton("")
        self.btn_code_goto.setFlat(True)
        self.btn_code_goto.setCursor(Qt.PointingHandCursor)
        self.btn_code_goto.setStyleSheet(f"QPushButton {{ color: {C['ng']}; border: none; padding: 0 6px; text-decoration: underline; }}")
        self.btn_code_goto.clicked.connect(lambda: self.code_edit.error_line and self.code_edit.goto_line(self.code_edit.error_line))
        self.btn_code_goto.hide()
        self._code_note: tuple[str, str] | None = None     # 试运行之类的临时提示：（文字，颜色键）
        foot.addWidget(self.code_status, 1)
        foot.addWidget(self.btn_code_goto)
        foot.addWidget(self.code_pos)
        foot_w = QFrame()
        foot_w.setObjectName("paneFooter")
        foot_w.setStyleSheet(f"QFrame#paneFooter {{ background: {C['panel']}; border-top: 1px solid {C['border']}; }}")
        foot_w.setLayout(foot)
        body.addWidget(foot_w)
        return pane

    # ---- 脚本工作区 ----
    def _code_params(self, node: Node) -> list[str]:
        """节点上可以放到中央编辑的参数（``code`` 类型，实际上就是 Python 脚本）。"""
        return [p.name for p in node.params if p.kind == "code"]

    def _code_node(self) -> Node | None:
        """脚本区正在编辑的节点；流程被切走或节点被删掉时返回 None。"""
        if self._code_target is None or self.solution is None:
            return None
        flow, node_id, _ = self._code_target
        graph = self.solution.flows.get(flow)
        return graph.nodes.get(node_id) if graph else None

    def _code_dirty(self) -> bool:
        return self._code_target is not None and self.code_edit.toPlainText() != self._code_applied

    def open_code_editor(self, node_id: str, param: str = "") -> bool:
        """在中央的脚本区打开某个节点的代码参数。"""
        g = self.graph
        node = g.nodes.get(node_id) if g else None
        if node is None:
            return False
        params = self._code_params(node)
        if not params:
            self.statusBar().showMessage(tr("{name} has no script parameter.").format(name=node.name), 4000)
            return False
        param = param if param in params else params[0]
        if self._code_target != (self.current_flow, node_id, param) and not self._flush_code_pane():
            return False                       # 上一份改动还没处理完，用户选择了取消
        self._code_target = (self.current_flow, node_id, param)
        self._code_applied = str(node.get(param) or "")
        self._code_note = None
        self.code_edit.setPlainText(self._code_applied)
        self.code_title.setText(f"{node.name} · {tr(node.param_def(param).label)}")
        self.code_title.setToolTip(f"{node.name} [{node.type_id}] · {param}")
        if self.code_pane.isHidden():
            self.code_pane.show()
            self._center_shape = ()            # 可见组合变了：按权重重新分，别沿用两栏的比例
            self._share_center()
        self.code_edit.setFocus()
        self._sync_code_state()
        return True

    def _apply_code(self) -> None:
        """把编辑区的代码写回节点（和参数面板里按"应用"是同一条路径）。"""
        node = self._code_node()
        if node is None or self._code_target is None:
            self._close_code_pane(ask=False)
            return
        flow, node_id, param = self._code_target
        self._on_param_changed(node_id, param, self.code_edit.toPlainText())
        self._code_applied = str(node.get(param) or "")
        if self.selected_node == node_id and self.graph is not None:
            self.param_panel.set_node(node, self.graph)   # 面板里那个小框也跟着更新
            self.param_panel.set_result(self._node_result(node_id))
        self._sync_code_state(applied=True)

    def _revert_code(self) -> None:
        node = self._code_node()
        if node is None or self._code_target is None:
            return
        self.code_edit.setPlainText(self._code_applied)
        self._sync_code_state()

    def _flush_code_pane(self) -> bool:
        """关闭 / 切换前处理未应用的改动。返回 False 表示用户选择了取消。"""
        node = self._code_node()
        if node is None or not self._code_dirty():
            return True
        r = QMessageBox.question(self, tr("Script not applied"),
                                 tr("Apply the script changes to '{name}'?").format(name=node.name),
                                 QMessageBox.Apply | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Apply:
            self._apply_code()
        return True

    def _close_code_pane(self, ask: bool = True) -> None:
        if ask and not self._flush_code_pane():
            return
        if self._code_dirty():
            self.statusBar().showMessage(tr("Script changes were discarded."), 4000)
        self._code_target = None
        self._code_applied = ""
        self.code_edit.setPlainText("")
        if not self.code_pane.isHidden():
            self.code_pane.hide()
            self._center_shape = ()
            self._share_center()

    def _sync_code_from_node(self) -> None:
        """同一个参数在别处被改了（参数面板里那个小框）：脚本区跟上，但不覆盖未应用的改动。"""
        node = self._code_node()
        if node is None or self._code_target is None:
            return
        text = str(node.get(self._code_target[2]) or "")
        if text == self._code_applied:
            return
        was_dirty = self._code_dirty()
        self._code_applied = text
        if not was_dirty:
            self.code_edit.set_text_keeping_view(text)
        self._sync_code_state()

    def _sync_code_state(self, applied: bool = False) -> None:
        """底栏：改了没应用 / 已应用 / 光标位置。改动没应用时"应用"按钮是主色，提醒还差一步。"""
        if self._code_target is None:
            return
        line, col = self.code_edit.cursor_position()
        self.code_pos.setText(f"{tr('line')} {line}, {tr('col')} {col}")
        dirty = self._code_dirty()
        if dirty or applied:
            self._code_note = None
        self.code_edit.setReadOnly(self.run_mode)
        self.btn_code_apply.setEnabled(dirty and not self.run_mode)
        self.btn_code_revert.setEnabled(dirty)
        self.btn_code_trial.setEnabled(not self.run_mode)
        err = self._code_error()
        self.code_edit.set_error_line(err.lineno if err else None)
        self.btn_code_goto.setVisible(bool(err and err.lineno))
        if err and err.lineno:
            self.btn_code_goto.setText(tr("go to line {n}").format(n=err.lineno))
        if dirty:
            self.code_status.setText(tr("edited – press Ctrl+Enter to apply"))
            self.code_status.setStyleSheet(f"color:{C['warn']}")
        elif err:
            prefix = tr("read-only") + " · " if self.run_mode else ""
            self.code_status.setText(prefix + err.message)
            self.code_status.setStyleSheet(f"color:{C['ng']}")
        elif self.run_mode:
            # 运行模式下参数面板整体锁住，脚本也一样：产线正在跑，不该边跑边改算法
            self.code_status.setText(tr("read-only in run mode"))
            self.code_status.setStyleSheet(f"color:{C['muted']}")
        elif self._code_note:
            text, color = self._code_note
            self.code_status.setText(text)
            self.code_status.setStyleSheet(f"color:{C[color]}")
        else:
            self.code_status.setText(tr("applied") if applied else tr("same as the node's code"))
            self.code_status.setStyleSheet(f"color:{C['ok'] if applied else C['muted']}")
        self.code_status.setToolTip(self.code_status.text())   # 长的报错会被省略，悬停看全文

    def _code_error(self):
        """脚本区正在编辑的节点最近一次出错的位置；编辑区里的代码已经不是出错的那一版时不算。"""
        node = self._code_node()
        err = getattr(node, "script_error", None) if node is not None else None
        if err is None or err.source != self.code_edit.toPlainText():
            return None
        return err

    def _trial_run_code(self) -> None:
        """试运行：用上一次运行里上游的输出，只重跑脚本区这个节点。改完代码不必再触发相机。"""
        node = self._code_node()
        r = self.runner
        if node is None or r is None:
            return
        if self.run_mode:
            self.statusBar().showMessage(tr("Trial run is not available in run mode."), 4000)
            return
        if self._code_dirty():
            self._apply_code()
        prev = r.last_result
        QApplication.setOverrideCursor(Qt.BusyCursor)
        try:
            nres = r.engine.run_node(node.id, prev, Trigger(TriggerSource.MANUAL))
        finally:
            QApplication.restoreOverrideCursor()
        if nres.status == NodeStatus.ERROR:
            self._code_note = (tr("Trial run failed: {error}").format(error=nres.error), "ng")
        elif nres.status == NodeStatus.SKIPPED:
            hint = tr(" – run the flow once (F5) first") if prev is None or "无结果" in nres.error else ""
            self._code_note = (tr("Trial run skipped: {reason}").format(reason=nres.error) + hint, "warn")
        else:
            outs = "; ".join(f"{k} = {_brief(v)}" for k, v in nres.outputs.items())
            logging.getLogger("cvflow.script").info("[%s] %s", node.name, tr("trial run outputs: {outs}").format(outs=outs or "—"))
            self._code_note = (tr("Trial run {status} in {ms:.1f} ms – outputs are in the log").format(
                status=nres.status.value.upper(), ms=nres.time_ms), "ok")
        self._sync_code_state()
        if nres.status != NodeStatus.SKIPPED:
            # 预览：上一次运行的结果里换上这个节点的新结果，图像区与参数面板显示它；下一次真正运行会盖掉
            preview = copy.copy(prev) if prev is not None else RunResult(run_id=0, flow=self.current_flow)
            preview.node_results = {**preview.node_results, node.id: nres}
            if self.selected_node == node.id:
                self.param_panel.set_result(nres)
            self._update_image(preview)

    def _edit_selected_script(self) -> None:
        """菜单项：打开（或关掉）脚本区。没选中脚本节点时，拿当前流程里第一个来编辑。"""
        if self._code_target is not None:
            self._close_code_pane()
            return
        g = self.graph
        if g is None:
            return
        node = g.nodes.get(self.selected_node) if self.selected_node else None
        if node is None or not self._code_params(node):
            node = next((n for n in g.nodes.values() if self._code_params(n)), None)
        if node is None:
            self.statusBar().showMessage(tr("This flow has no script node yet (add one from the Nodes panel)."), 5000)
            return
        self.scene.select_node(node.id)
        self.open_code_editor(node.id)

    def eventFilter(self, obj, event):
        """窗格标题栏变窄时按优先级收起次要控件：先收分隔线和 1:1，再收说明文字。

        这样用户可以把工作区拖得很窄而标题栏不会糊成一团，适配与最大化这两个
        核心操作任何宽度下都在。
        """
        if event.type() == QEvent.Resize:
            if obj is getattr(self, "image_header", None):
                w = obj.width()
                self.image_header_sep.setVisible(w >= 330)
                self.btn_one_to_one.setVisible(w >= 330)
                self.all_overlays.setText("" if w < 250 else tr("All overlays"))
            elif obj is getattr(self, "flow_header", None):
                w = obj.width()
                self.flow_header_sep.setVisible(w >= 360)
                self.flow_zoom_label.setVisible(w >= 360)
                self.flow_info.setVisible(w >= 250)
            elif obj is getattr(self, "code_header", None):
                w = obj.width()
                self.code_header_sep.setVisible(w >= 340)
                self.btn_code_revert.setVisible(w >= 300)
        return super().eventFilter(obj, event)

    @staticmethod
    def _separator() -> QFrame:
        f = QFrame()
        f.setFrameShape(QFrame.VLine)
        f.setFixedWidth(1)
        f.setStyleSheet(f"color: {C['border']}; margin: 8px 2px;")
        return f

    # ---- 中央区域的比例 / 排列 / 展开 ----
    def _visible_panes(self) -> list[int]:
        """当前露出来的工作区序号。脚本区是按需出现的，所有比例都只在可见的之间分。"""
        return [i for i, pane in enumerate(self.center_panes) if not pane.isHidden()]

    def _share_center(self, remembered: bool = False) -> None:
        """把中央区域分给可见的工作区：``remembered`` 时优先用上次手调的比例，否则按权重。"""
        vis = self._visible_panes()
        total = sum(self.center.sizes()) or max(600, self.center.width() or 1200)
        if remembered and self._center_shape == tuple(vis) and len(self._center_sizes) == len(self.center_panes):
            self.center.setSizes([self._center_sizes[i] if i in vis else 0
                                  for i in range(len(self.center_panes))])
        else:
            weight = sum(self.CENTER_WEIGHTS[i] for i in vis) or 1.0
            self.center.setSizes([int(total * self.CENTER_WEIGHTS[i] / weight) if i in vis else 0
                                  for i in range(len(self.center_panes))])
        self._sync_expand_buttons()

    def _expanded_pane(self) -> int | None:
        """某一个工作区独占时返回它的序号，否则 None。"""
        vis = self._visible_panes()
        if len(vis) < 2:
            return None
        sizes = self.center.sizes()
        big = [i for i in vis if sizes[i] > 2]
        return big[0] if len(big) == 1 else None

    def _toggle_expand(self, index: int) -> None:
        if self._expanded_pane() is not None:     # 已经有独占的 → 还原成记忆中的比例
            self._share_center(remembered=True)
            return
        total = sum(self.center.sizes()) or 1
        self.center.setSizes([total if i == index else 0 for i in range(len(self.center_panes))])
        self._sync_expand_buttons()

    def _sync_expand_buttons(self) -> None:
        expanded = self._expanded_pane()
        for i, btn in enumerate(self.center_buttons):
            btn.setChecked(expanded == i)
        vis = self._visible_panes()
        sizes = self.center.sizes()
        if len(vis) > 1 and min(sizes[i] for i in vis) > 2:
            self._center_sizes, self._center_shape = list(sizes), tuple(vis)

    def _toggle_orientation(self) -> None:
        vertical = self.center.orientation() == Qt.Horizontal
        self.set_center_orientation(Qt.Vertical if vertical else Qt.Horizontal)

    def set_center_orientation(self, orientation) -> None:
        self.center.setOrientation(orientation)
        horizontal = orientation == Qt.Horizontal
        self.btn_orient.setIcon(make_icon("split_v" if horizontal else "split_h", C["muted"], 16))
        tip = tr("Stack image above flow") if horizontal else tr("Place image left of flow")
        self.btn_orient.setToolTip(tip)
        self.btn_orient.setAccessibleName(tip)
        self._center_shape = ()                   # 换了排列方向，上次的比例不再适用
        self._share_center()

    def _restore_center_layout(self, s: QSettings) -> None:
        """恢复上次的图像/流程排列与比例；没有记录时用默认的左右 55:45。"""
        self.set_center_orientation(Qt.Vertical if str(s.value("center_orientation", "h")) == "v" else Qt.Horizontal)
        sizes = s.value("center_sizes")
        try:
            sizes = [int(x) for x in sizes] if sizes else []
        except (TypeError, ValueError):
            sizes = []
        # 老版本只存了两个值（没有脚本区）：补一个 0 当脚本区的尺寸，照样能用
        sizes = sizes + [0] * (len(self.center_panes) - len(sizes))
        if len(sizes) == len(self.center_panes) and min(sizes[:2]) > 2:
            self._center_sizes, self._center_shape = sizes, (0, 1)
        self._share_center(remembered=True)

    def _reset_layout(self) -> None:
        for d in (self.dock_palette, self.dock_params, self.dock_bottom):
            d.setFloating(False)
            d.show()
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_palette)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock_params)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_bottom)
        self._apply_default_dock_sizes()
        self.set_center_orientation(Qt.Horizontal)

    def _apply_default_dock_sizes(self) -> None:
        """按当前窗口大小分配三个面板：矮屏幕上底部不抢高度，宽屏幕上左右不过宽。"""
        self.resizeDocks([self.dock_palette, self.dock_params],
                         [max(210, int(self.width() * 0.14)), max(300, int(self.width() * 0.19))], Qt.Horizontal)
        self.resizeDocks([self.dock_bottom], [max(168, int(self.height() * 0.22))], Qt.Vertical)

    # ---- 状态栏 ----
    def _build_status_bar(self) -> None:
        self.status_source = ElidedLabel("")      # 采集状态：图像来源、尺寸、帧号
        self.status_source.setFont(tabular(ui_font(M["font_s"])))
        self.status_stats = QLabel("")            # 执行状态：次数、OK/NG/错误、耗时（富文本，不做省略）
        self.status_stats.setFont(tabular(ui_font(M["font_s"])))
        self.status_run = QLabel(tr("edit mode"))
        self.status_run.setObjectName("statusChip")
        self.status_run.setStyleSheet(soft_chip_style(C["muted"], C["panel2"], C["border"], "QLabel#statusChip"))
        bar = self.statusBar()
        bar.setSizeGripEnabled(True)
        bar.addPermanentWidget(self.status_source)
        bar.addPermanentWidget(self._separator())
        bar.addPermanentWidget(self.status_stats)
        bar.addPermanentWidget(self.status_run)

    def _build_toolbar(self) -> None:
        """一条工具栏，两组动作：左边是项目/流程，中间是执行，右边是视图与设备。"""
        tb = QToolBar("Main")
        tb.setObjectName("toolbar_main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(tb)

        # 项目操作
        self.act_new = QAction(make_icon("new"), tr("New"), self, shortcut=QKeySequence.New, triggered=self.new_solution)
        self.act_open = QAction(make_icon("open"), tr("Open…"), self, shortcut=QKeySequence.Open, triggered=self._open_dialog)
        self.act_save = QAction(make_icon("save"), tr("Save"), self, shortcut=QKeySequence.Save, triggered=lambda: self.save_solution())
        for a in (self.act_new, self.act_open, self.act_save):
            tb.addAction(a)
        tb.addSeparator()

        # 流程选择
        flow_lbl = QLabel(tr(" Flow: "))
        flow_lbl.setObjectName("muted")
        tb.addWidget(flow_lbl)
        self.flow_combo = QComboBox()
        self.flow_combo.setMinimumWidth(150)
        self.flow_combo.setFixedHeight(M["ctl_h"])
        self.flow_combo.setToolTip(tr("Flow shown in the editor"))
        self.flow_combo.currentTextChanged.connect(self._set_current_flow)
        tb.addWidget(self.flow_combo)
        self.act_add_flow = QAction(make_icon("plus"), "", self, toolTip=tr("Add flow"), triggered=self._add_flow)
        self.act_del_flow = QAction(make_icon("minus"), "", self, toolTip=tr("Remove flow"), triggered=self._remove_flow)
        tb.addAction(self.act_add_flow)
        tb.addAction(self.act_del_flow)
        tb.addSeparator()

        # 执行操作：单次 / 连续 / 运行模式，位置固定，按钮宽度固定，状态变化不会让它们移位
        self.act_run = QAction(make_icon("play", "#FFFFFF"), tr("Run once"), self, shortcut="F5", triggered=self._run_manually)
        self.act_run.setToolTip(tr("Run the current flow once (F5)"))
        tb.addAction(self.act_run)
        run_btn = tb.widgetForAction(self.act_run)
        if run_btn is not None:
            run_btn.setObjectName("primary")
            run_btn.setMinimumWidth(104)
        self.continuous = QToolButton()
        self.continuous.setText(tr("Continuous"))
        self.continuous.setIcon(make_icon("loop", C["muted"], 18))
        self.continuous.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.continuous.setCheckable(True)
        self.continuous.setMinimumWidth(104)
        self.continuous.setToolTip(tr("Run the flow repeatedly at the interval below"))
        self.continuous.toggled.connect(self._apply_continuous)
        tb.addWidget(self.continuous)
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.0, 3600)
        self.interval.setDecimals(2)
        self.interval.setValue(0.5)
        self.interval.setSuffix(" s")
        self.interval.setFixedWidth(84)
        self.interval.setFixedHeight(M["ctl_h"])
        self.interval.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.interval.setFont(tabular(ui_font()))
        self.interval.setToolTip(tr("Interval for continuous runs"))
        self.interval.valueChanged.connect(lambda _: self._apply_continuous(self.continuous.isChecked()))
        tb.addWidget(self.interval)
        self.autorun = QCheckBox(tr("Auto-run on change"))
        self.autorun.setChecked(True)
        self.autorun.setToolTip(tr("Re-run the flow after every parameter or wiring change"))
        tb.addWidget(self.autorun)
        tb.addSeparator()
        self.act_run_mode = QAction(make_icon("record", C["ok"]), tr("● Start run mode"), self, shortcut="F9", checkable=True)
        self.act_run_mode.setToolTip(tr("Connect the devices and let PLC / timer triggers drive the flows (F9)"))
        self.act_run_mode.toggled.connect(self.toggle_run_mode)
        tb.addAction(self.act_run_mode)
        mode_btn = tb.widgetForAction(self.act_run_mode)
        if mode_btn is not None:
            mode_btn.setObjectName("runmode")
            mode_btn.setMinimumWidth(132)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)

        # 视图与设备
        self.act_fit = QAction(make_icon("fit"), tr("Fit"), self, triggered=self.view.fit_all)
        self.act_fit.setToolTip(tr("Fit all nodes (F)"))
        tb.addAction(self.act_fit)
        self.act_camera = QAction(make_icon("camera"), "相机管理", self, triggered=self._camera_dialog)
        self.act_camera.setToolTip("相机管理：搜索、测试、添加相机")
        tb.addAction(self.act_camera)
        self._compact_actions = [self.act_new, self.act_open, self.act_save, self.act_camera]
        for a in self._compact_actions:
            if not a.toolTip():
                a.setToolTip(a.text())
        self._toolbar_compact: bool | None = None
        self._apply_toolbar_density()

    def _apply_toolbar_density(self) -> None:
        """窄屏时项目/设备按钮只留图标（名称仍在提示里），保证执行按钮与相机管理始终可见。"""
        tb = self.findChild(QToolBar, "toolbar_main")
        if tb is None:
            return
        compact = self.width() < 1500
        if compact == self._toolbar_compact:
            return
        self._toolbar_compact = compact
        style = Qt.ToolButtonIconOnly if compact else Qt.ToolButtonTextBesideIcon
        for a in self._compact_actions:
            w = tb.widgetForAction(a)
            if w is not None:
                w.setToolButtonStyle(style)
        self.autorun.setText(tr("Auto-run") if compact else tr("Auto-run on change"))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_toolbar_density()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._default_docks:                 # 首次启动（没有保存过布局）：按实际窗口大小分配面板
            self._default_docks = False
            self._apply_default_dock_sizes()

    def _build_menu(self) -> None:
        m = self.menuBar()
        f = m.addMenu(tr("&File"))
        f.addActions([self.act_new, self.act_open, self.act_save])
        f.addAction(QAction(tr("Save &As…"), self, shortcut=QKeySequence.SaveAs, triggered=self._save_as_dialog))
        self.recent_menu = f.addMenu("最近打开")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        f.addSeparator()
        f.addAction(QAction("创建桌面快捷方式…", self, triggered=self._create_shortcut))
        f.addSeparator()
        f.addAction(QAction(tr("E&xit"), self, shortcut=QKeySequence.Quit, triggered=self.close))
        fl = m.addMenu(tr("&Flow"))
        fl.addActions([self.act_add_flow, self.act_del_flow])
        fl.addAction(QAction(tr("Rename flow…"), self, triggered=self._rename_flow))
        fl.addSeparator()
        fl.addAction(self.act_run)
        fl.addAction(self.act_run_mode)
        fl.addAction(QAction(tr("Validate flow"), self, triggered=self._validate))
        fl.addSeparator()
        fl.addAction(QAction("启动时自动运行…", self, triggered=self._autostart_dialog))
        v = m.addMenu(tr("&View"))
        for d in (self.dock_palette, self.dock_params, self.dock_bottom):
            act = d.toggleViewAction()
            act.setText(d.windowTitle())
            v.addAction(act)
        v.addSeparator()
        self.act_script_pane = QAction(tr("Script editor in the centre"), self, shortcut="Ctrl+E",
                                       triggered=self._edit_selected_script)
        self.act_script_pane.setToolTip(tr("Edit the selected script node's code in the central area"))
        v.addAction(self.act_script_pane)
        v.addSeparator()
        v.addAction(QAction(tr("Image left of flow"), self, triggered=lambda: self.set_center_orientation(Qt.Horizontal)))
        v.addAction(QAction(tr("Image above flow"), self, triggered=lambda: self.set_center_orientation(Qt.Vertical)))
        v.addSeparator()
        v.addAction(QAction(tr("Reset layout"), self, triggered=self._reset_layout))
        cam = m.addMenu("相机(&C)")
        cam.addAction(QAction("相机管理…", self, triggered=self._camera_dialog))
        p = m.addMenu(tr("&Plugins"))
        self.act_load_plugins = QAction(tr("Load plugin folder…"), self, triggered=self._load_plugin_dir)
        self.act_reload_plugins = QAction(tr("Reload plugins"), self, triggered=self._reload_plugins)
        p.addAction(self.act_load_plugins)
        p.addAction(self.act_reload_plugins)
        self.plugin_dirs_menu = p.addMenu(tr("Folders loaded at startup"))
        self.plugin_dirs_menu.aboutToShow.connect(self._fill_plugin_dirs_menu)
        h = m.addMenu(tr("&Help"))
        h.addAction(QAction(tr("Report a bug…"), self, triggered=self._report_bug))
        h.addAction(QAction("检查更新…", self, triggered=lambda: self.check_for_updates(manual=True)))
        from . import update_dialog
        self.act_auto_update = QAction("启动时自动检查更新", self, checkable=True)
        self.act_auto_update.setChecked(update_dialog.auto_check_enabled())
        self.act_auto_update.toggled.connect(update_dialog.set_auto_check)
        h.addAction(self.act_auto_update)
        h.addSeparator()
        h.addAction(QAction(tr("About"), self, triggered=lambda: QMessageBox.about(
            self, "CVFlow", tr("CVFlow – open, flow-based industrial vision platform.\n\n"
                               "Nodes are Python plugins; flows talk to PLCs over TCP/UDP/serial/Modbus."))))


    # ------------------------------------------------------------------ 启动时自动运行
    def _autostart_dialog(self) -> None:
        current = str(self.solution.path) if self.solution and self.solution.path else ""
        AutoStartDialog(self, AutoStart.load(), current).exec()

    def begin_autostart(self, cfg: AutoStart) -> bool:
        """软件启动后按设置自动进入运行模式，返回有没有开始。由 ``app.main`` 调用。

        现场没有人点「确定」，所以进入运行模式时的问题只写日志、不弹窗。
        """
        if not cfg.enabled or self.run_mode or self.mode_switching:
            return False
        if self.solution is None or not cfg.matches(self.solution.path):
            return False                            # 打开的是别的方案，或者设置的方案没打开成功
        if cfg.continuous:
            if cfg.flow in self.solution.flows:
                self._set_current_flow(cfg.flow)    # 连续运行只对当前流程起作用
                self.interval.setValue(cfg.interval)
                self.continuous.setChecked(True)
            else:
                log.error("启动时自动运行：方案里没有流程「%s」，连续运行没有开始", cfg.flow)
        log.info("启动时自动运行：%s", self.solution.path)
        self.toggle_run_mode(True)
        self._quiet_gen = self._mode_gen
        return True

    def _report_bug(self) -> None:
        from .bug_report_dialog import BugReportDialog
        BugReportDialog(self).exec()

    # ------------------------------------------------------------------ 检查更新
    def schedule_update_check(self, delay_ms: int = 3000) -> None:
        """启动后过几秒在后台查一次更新。

        由 ``app.main`` 调用，不放在构造函数里：测试和脚本直接建窗口时不该去联网。
        环境变量 ``CVFLOW_NO_UPDATE_CHECK`` 可以把它整个关掉。
        """
        from . import update_dialog
        if os.environ.get("CVFLOW_NO_UPDATE_CHECK") or not update_dialog.auto_check_enabled():
            return
        QTimer.singleShot(delay_ms, lambda: self.check_for_updates(manual=False))

    def check_for_updates(self, manual: bool = True, check=None) -> None:
        """查一次更新。自动检查（manual=False）没查到、没查成都不出声；菜单里点的会把结果说出来。"""
        from .. import updater
        from .update_dialog import UpdateChecker
        if self._update_checker is not None and self._update_checker.busy:
            self._update_manual = self._update_manual or manual     # 正在查：等它的结果就行
            return
        if not manual:
            try:
                if not updater.load_config().enabled:
                    return
            except ValueError as e:
                log.warning("检查更新：%s", e)
                return
        self._update_manual = manual
        checker = UpdateChecker(self, check or updater.check)
        checker.found.connect(self._on_update_found)
        checker.up_to_date.connect(self._on_update_none)
        checker.failed.connect(self._on_update_failed)
        self._update_checker = checker
        if manual:
            self.statusBar().showMessage("正在检查更新…", 10000)
        checker.start()

    def _on_update_found(self, info) -> None:
        from .update_dialog import UpdateDialog, skipped_version
        if not self._update_manual and info.version == skipped_version():
            return                                  # 用户说过跳过这个版本；手动检查时照常显示
        self.statusBar().clearMessage()
        if self._update_dialog is not None and self._update_dialog.isVisible():
            self._update_dialog.raise_()
            return
        dlg = UpdateDialog(info, self)
        dlg.install_requested.connect(self._install_update)
        self._update_dialog = dlg
        dlg.show()                                  # 不用 exec：弹窗不挡住正在跑的流程

    def _on_update_none(self) -> None:
        if self._update_manual:
            from .. import __version__
            self.statusBar().clearMessage()
            QMessageBox.information(self, "检查更新", f"已经是最新版本（{__version__}）。")

    def _on_update_failed(self, why: str) -> None:
        log.info("检查更新没成功：%s", why)          # 没外网的电脑每次启动都走这里，不打扰用户
        if self._update_manual:
            self.statusBar().clearMessage()
            QMessageBox.warning(self, "检查更新", f"没能查到更新信息。\n\n{why}")

    def _install_update(self, path: str) -> None:
        """安装包核对通过了：确认 → 启动安装向导 → 关掉自己（安装程序要覆盖正在用的文件）。"""
        from .. import updater
        r = QMessageBox.question(self, "安装更新",
                                 "即将关闭 CVFlow 并打开安装向导，正在运行的流程会停止。\n现在安装吗？",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if r != QMessageBox.Yes or not self._confirm_discard():
            return
        try:
            updater.launch_installer(Path(path))
        except updater.UpdateError as e:
            QMessageBox.warning(self, "安装更新", str(e))
            return
        self._dirty = False                         # 上面已经问过要不要保存了，关窗口时不再问一遍
        if self._update_dialog is not None:
            self._update_dialog.close()
        self.close()

    def toolbar_actions(self) -> list[QAction]:
        """工具栏上的全部动作（供自动化测试/脚本按文字查找）。"""
        tb = self.findChild(QToolBar, "toolbar_main")
        return list(tb.actions()) if tb else []

    # ------------------------------------------------------------------ solution lifecycle
    def _teardown_current(self) -> None:
        # 关窗口 / 换方案：后台正在进出运行模式的话等它做完，这里同步收尾，它的结果不再处理
        thread, self._mode_thread = self._mode_thread, None
        self._mode_gen += 1
        if thread is not None:
            thread.join()
        # 后台预加载正在打开相机时，节点还没记成初始化过，下面的收尾会跳过它，
        # 等它打开完就没人关了。先等它做完
        self._wait_preloads()
        self.act_run_mode.setEnabled(True)
        if self.run_mode:
            self.run_mode = False
            self.act_run_mode.blockSignals(True)
            self.act_run_mode.setChecked(False)
            self.act_run_mode.blockSignals(False)
            self._apply_mode_ui(False)
        self._edit_loop_timer.stop()
        for r in self.runners.values():
            r.stop()
        if self.comm is not None:
            self.comm.shutdown()
        if self.bridge is not None:
            self.bridge.detach()
        set_manager(None)
        self.runners = {}

    def _bind_solution(self, sol: Solution) -> None:
        self._close_code_pane(ask=False)
        self._teardown_current()
        self.solution = sol
        self.bridge = EventBridge(sol.bus, self)
        self.bridge.event.connect(self._on_bus_event)
        self.comm = CommManager(sol.bus, sol.variables)
        for e in self.comm.load_dict(sol.comm_config):
            log.error("comm config: %s", e)
        set_manager(self.comm)
        self._sync_runners()
        self.comm_panel.set_manager(self.comm)
        self.variables_panel.set_variables(sol.variables)
        self.palette.reload()
        self.flow_combo.blockSignals(True)
        self.flow_combo.clear()
        self.flow_combo.addItems(list(sol.flows))
        self.flow_combo.blockSignals(False)
        self.current_flow = ""
        self._set_current_flow(next(iter(sol.flows), ""))
        self._dirty = False
        self._update_title()
        self._preload_all()                     # 打开方案就开始加载模型、打开相机，等用户点运行时通常已经就绪

    def _wait_preloads(self, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        for t in list(self._preload_threads):
            t.join(max(0.0, deadline - time.monotonic()))
            if t.is_alive():
                log.warning("后台预加载 %s 秒内没做完，不再等它", timeout)
                return

    def _preload_all(self) -> None:
        if self.solution is None:
            return
        for graph in self.solution.flows.values():
            for node in graph.nodes.values():
                self._preload_node(node)

    def _sync_runners(self) -> None:
        assert self.solution is not None
        for name in list(self.runners):
            if name not in self.solution.flows:
                self.runners.pop(name).stop()
        for name, g in self.solution.flows.items():
            if name not in self.runners or self.runners[name].graph is not g:
                self.runners[name] = FlowRunner(g, self.solution.variables, self.solution.bus)
        if self.comm is not None:
            self.comm.set_runners(self.runners)

    def new_solution(self) -> None:
        if not self._confirm_discard():
            return
        sol = Solution("untitled")
        sol.add_flow(Graph("main"))
        paths.set_base_dir(None)
        self._bind_solution(sol)

    def open_solution(self, path: str) -> None:
        if not self._confirm_discard():
            return
        try:
            sol = Solution.load(path, load_plugins=False)    # 插件由软件自己管，不跟着方案加载
        except UnknownNodeType as e:
            QMessageBox.critical(self, tr("Open failed"), self._missing_plugins_text(path, e))
            return
        except Exception as e:
            QMessageBox.critical(self, tr("Open failed"), f"{path}\n\n{type(e).__name__}: {e}")
            return
        self._bind_solution(sol)
        QSettings().setValue("last_file", path)
        self._remember_recent(str(Path(path).resolve()))
        self.statusBar().showMessage(tr("opened {path}").format(path=path), 4000)

    def save_solution(self, path: str | None = None) -> bool:
        assert self.solution is not None
        if self._code_dirty():
            # Ctrl+S 在主窗口里是"保存方案"，用户按下它就是想把写的东西存住，
            # 所以先把脚本区里没应用的代码应用到节点上，再写文件。
            self._apply_code()
            self.statusBar().showMessage(tr("Script changes were applied before saving."), 4000)
        path = path or (str(self.solution.path) if self.solution.path else None)
        if not path:
            return self._save_as_dialog()
        if self.comm is not None:
            self.solution.comm_config = self.comm.to_dict()
        try:
            self.solution.save(path)
        except Exception as e:
            QMessageBox.critical(self, tr("Save failed"), f"{type(e).__name__}: {e}")
            return False
        self._dirty = False
        self._update_title()
        QSettings().setValue("last_file", path)
        self._remember_recent(str(Path(path).resolve()))
        self.statusBar().showMessage(tr("saved {path}").format(path=path), 3000)
        return True

    def _open_dialog(self) -> None:
        start = QSettings().value("last_file", "") or ""
        path, _ = QFileDialog.getOpenFileName(self, tr("Open solution"), str(Path(start).parent) if start else "", tr("CVFlow solution (*.json)"))
        if path:
            self.open_solution(path)

    def _save_as_dialog(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, tr("Save solution"), "", tr("CVFlow solution (*.json)"))
        if not path:
            return False
        if not path.endswith(".json"):
            path += ".json"
        return self.save_solution(path)

    def _confirm_discard(self) -> bool:
        if not self._flush_code_pane():        # 脚本改了还没应用：先问清楚，别悄悄丢掉
            return False
        if not self._dirty:
            return True
        r = QMessageBox.question(self, tr("Unsaved changes"), tr("Save changes to the current solution?"),
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save_solution()
        return True

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._update_title()

    def _update_title(self) -> None:
        name = str(self.solution.path.name) if self.solution and self.solution.path else (self.solution.name if self.solution else "")
        self.setWindowTitle(f"CVFlow – {name}{' *' if self._dirty else ''}")

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        s = QSettings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("state", self.saveState())
        s.setValue("center_sizes", [int(x) for x in (self._center_sizes or self.center.sizes())])
        s.setValue("center_orientation", "v" if self.center.orientation() == Qt.Vertical else "h")
        self._teardown_current()
        # 兜底：不管哪条路打开的相机，退出前都关掉。厂商 SDK 的句柄带着进程退出，
        # Windows 上进程会卡在退出阶段关不掉，相机一直被占着，再开软件就报被占用
        from ..camera.manager import camera_manager
        camera_manager.close_all()
        self.log_panel.detach()
        event.accept()

    # ------------------------------------------------------------------ flows
    @property
    def graph(self) -> Graph | None:
        return self.solution.flows.get(self.current_flow) if self.solution else None

    @property
    def runner(self) -> FlowRunner | None:
        return self.runners.get(self.current_flow)

    def _set_current_flow(self, name: str) -> None:
        if not self.solution or not name or name not in self.solution.flows:
            return
        if self._code_target is not None and self._code_target[0] != name:
            self._close_code_pane()            # 脚本区只编辑当前流程里的节点
        self.current_flow = name
        self.flow_title.setText(name)
        self.image_view.cancel_roi_edit()      # 换流程了，上一个流程的框别留在这儿
        self.scene.set_graph(self.solution.flows[name])
        self.scene.set_locked(self.run_mode)
        self.view.fit_all()
        self.selected_node = None
        self.param_panel.set_node(None, None)
        r = self.runner
        self.results_panel.show_result(r.last_result if r else None, self.graph)
        self._update_flow_info()
        self._update_image()
        if self.flow_combo.currentText() != name:
            self.flow_combo.blockSignals(True)
            self.flow_combo.setCurrentText(name)
            self.flow_combo.blockSignals(False)

    def _add_flow(self) -> None:
        if self.run_mode or not self.solution:
            return
        name, ok = QInputDialog.getText(self, tr("New flow"), tr("Flow name:"), text=f"flow{len(self.solution.flows) + 1}")
        if ok and name.strip():
            g = self.solution.add_flow(Graph(name.strip()))
            self._sync_runners()
            self.flow_combo.addItem(g.name)
            self.flow_combo.setCurrentText(g.name)
            self._mark_dirty()

    def _remove_flow(self) -> None:
        if self.run_mode or not self.solution or len(self.solution.flows) <= 1:
            return
        if QMessageBox.question(self, tr("Remove flow"), tr("Remove flow '{name}'?").format(name=self.current_flow)) != QMessageBox.Yes:
            return
        self.solution.remove_flow(self.current_flow)
        self._sync_runners()
        self.flow_combo.removeItem(self.flow_combo.currentIndex())
        self._mark_dirty()

    def _rename_flow(self) -> None:
        if self.run_mode or not self.solution:
            return
        name, ok = QInputDialog.getText(self, tr("Rename flow"), tr("New name:"), text=self.current_flow)
        if ok and name.strip() and name.strip() != self.current_flow:
            try:
                self.solution.rename_flow(self.current_flow, name.strip())
            except ValueError as e:
                QMessageBox.warning(self, tr("Rename"), str(e))
                return
            self._sync_runners()
            idx = self.flow_combo.currentIndex()
            self.flow_combo.setItemText(idx, name.strip())
            self.current_flow = name.strip()
            self._mark_dirty()

    def _validate(self) -> None:
        g = self.graph
        if g is None:
            return
        w = g.validate()
        QMessageBox.information(self, tr("Validate"), "\n".join(w) if w else tr("No problems found."))

    # ------------------------------------------------------------------ editing callbacks
    def _add_node_at_center(self, type_id: str) -> None:
        pos = self.view.mapToScene(self.view.viewport().rect().center())
        self.scene.add_node(type_id, QPointF(pos.x() - 80, pos.y() - 30))

    def _on_graph_changed(self) -> None:
        if self._code_target is not None and self._code_node() is None:
            self._close_code_pane(ask=False)   # 正在编辑的节点被删了
        if self.image_view.roi_editing and not self._roi_target_alive():
            self.image_view.cancel_roi_edit()  # 正在摆框的节点被删了
        self._mark_dirty()
        self._update_flow_info()
        self._schedule_autorun()

    def _on_node_selected(self, node_id) -> None:
        if self.image_view.roi_editing and node_id != self._roi_target[0]:
            self.image_view.cancel_roi_edit()  # 选去别的节点了，这次摆框就此结束
        self.selected_node = node_id
        g = self.graph
        node = g.nodes.get(node_id) if (g and node_id) else None
        self.param_panel.set_node(node, g)
        self.param_panel.set_result(self._node_result(node_id))
        self._reveal_node(node_id)
        self._update_image()

    def _reveal_node(self, node_id) -> None:
        """选中的节点如果不在可视区内就滚动过去；已经看得见时不动，免得画面乱跳。

        用户正在视图里按着鼠标时一律不滚动：那会改变光标与场景的对应关系，
        随后哪怕一两像素的抖动也会把刚点中的节点整块拖到别处。
        """
        item = self.scene.node_items.get(node_id) if node_id else None
        if item is None or self.view.is_interacting():
            return
        visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        if not visible.contains(item.sceneBoundingRect()):
            self.view.ensureVisible(item, 60, 60)

    def _on_node_double_clicked(self, node_id: str) -> None:
        """双击节点：是脚本节点就把代码拿到中央编辑，其它节点保持原样（只选中）。"""
        g = self.graph
        node = g.nodes.get(node_id) if g else None
        if node is not None and self._code_params(node):
            self.open_code_editor(node_id)

    def _on_node_enabled_changed(self, node_id: str, enabled: bool) -> None:
        """重新启用的节点把模型再加载回来；禁用时节点自己已经把权重放掉了。"""
        g = self.graph
        node = g.nodes.get(node_id) if g else None
        if node is not None and enabled:
            self._preload_node(node)

    def _on_node_duplicated(self, node_id: str) -> None:
        """复制出来的节点带着选好的模型：和打开方案时一样先在后台加载，别留到第一次运行再等。"""
        g = self.graph
        node = g.nodes.get(node_id) if g else None
        if node is not None:
            self._preload_node(node)

    def _preload_node(self, node) -> None:
        """在后台线程把节点的重资源（模型权重）准备好。

        界面线程一步都不能卡：加载一个检测模型到显存常常要好几秒。失败不弹窗，
        只写日志与状态栏——真正运行时还会再试一次，那时才是该报错的地方。
        """
        if type(node).preload is Node.preload or id(node) in self._preloading or not node.enabled:
            return                                   # 不支持预加载 / 已经在加载 / 已禁用
        self._preloading.add(id(node))

        def work(n=node):
            t0 = time.perf_counter()
            try:
                n.preload()
            except Exception as e:                   # noqa: BLE001 - 预加载失败不该影响编辑
                log.warning("%s：预加载失败（%s），运行时会再试一次", n.name, e)
                self.preload_message.emit(tr("{name}: preload failed – {err}").format(name=n.name, err=e))
            else:
                ms = (time.perf_counter() - t0) * 1000
                if ms > 50:                          # 已经加载过时会立刻返回，没必要提示
                    self.preload_message.emit(tr("{name}: ready ({ms:.0f} ms)").format(name=n.name, ms=ms))
            finally:
                self._preloading.discard(id(n))
                self._preload_threads.discard(threading.current_thread())

        t = threading.Thread(target=work, name="cvflow-preload", daemon=True)
        self._preload_threads.add(t)
        t.start()

    def _node_result(self, node_id) -> object | None:
        """选中节点在最近一次运行里的结果，供参数面板的"本次输出"分组显示。"""
        r = self.runner
        res = r.last_result if r else None
        return res.node_results.get(node_id) if (res and node_id) else None

    def _update_flow_info(self) -> None:
        g = self.graph
        if g is None:
            self.flow_info.setText("")
            return
        disabled = sum(1 for n in g.nodes.values() if not n.enabled)
        text = tr("{n} nodes · {l} links").format(n=len(g.nodes), l=len(g.links))
        self.flow_info.setText(text + (tr(" · {d} disabled").format(d=disabled) if disabled else ""))

    def _on_param_changed(self, node_id: str, name: str, value) -> None:
        g = self.graph
        if g is None or node_id not in g.nodes:
            return
        node = g.nodes[node_id]
        if node.param_def(name).kind in ("file", "dir") and value and Path(str(value)).is_absolute():
            value = paths.make_relative(value)
        ports_before = ([p.name for p in node.inputs], [p.name for p in node.outputs])
        values_before = dict(node.values)
        try:
            node.set(name, value)
        except (KeyError, ValueError) as e:
            self.statusBar().showMessage(str(e), 4000)
            return
        if ([p.name for p in node.inputs], [p.name for p in node.outputs]) != ports_before:
            dropped = self.scene.rebuild_node(node_id)      # 端口数量变了，重建图元
            if dropped:
                self.statusBar().showMessage(f"端口减少，已断开 {dropped} 条连线", 5000)
            # 重选与面板刷新推迟一轮事件循环：此刻很可能还在参数控件自己的信号里
            QTimer.singleShot(0, lambda nid=node_id: self._reselect_node(nid))
        item = self.scene.node_items.get(node_id)
        if item is not None:
            item.update()
        # 节点可能在 on_param_changed 里顺带改掉别的参数（例如选了模型后按 sidecar 填好输入尺寸与 ROI），
        # 那些控件不刷新就会一直显示旧值，让人以为配置没生效。
        derived = [k for k, v in node.values.items() if k != name and values_before.get(k) != v]
        # 改了相机类型这种"决定别的参数露不露面"的参数，面板得整块重建
        if derived or name == "roi" or node.param_def(name).kind == "rect" or node.params_watching(name):
            self.param_panel.set_node(node, g)
            if derived:
                self.statusBar().showMessage("已按模型配置自动填入：" + "、".join(
                    node.param_def(k).label or k for k in derived), 6000)
        if self._code_target == (self.current_flow, node_id, name):
            self._sync_code_from_node()     # 同一个脚本在参数面板里被改了：中央那份跟上
        if name in getattr(node, "preload_params", ()):
            self._preload_node(node)        # 选好模型/改了后端：立刻在后台加载，别等到运行时才等
        self._mark_dirty()
        self._schedule_autorun()

    def _reselect_node(self, node_id: str) -> None:
        """端口重建后恢复选中状态并刷新参数面板。"""
        g = self.graph
        if g is None or node_id not in g.nodes:
            return
        self.scene.select_node(node_id)
        self.param_panel.set_node(g.nodes[node_id], g)

    def _on_node_renamed(self, node_id: str, name: str) -> None:
        self.scene.rename_node(node_id, name)
        g = self.graph
        if g:
            self.param_panel.set_node(g.nodes[node_id], g)

    def _schedule_autorun(self) -> None:
        if self.autorun.isChecked() and not self.run_mode:
            self._autorun_timer.start()

    # ------------------------------------------------------------------ ROI editing
    def _input_images(self, node_id: str, result: RunResult | None) -> list[tuple[str, Image]]:
        """该节点每一路已连接输入上实际流入的图像，按端口顺序返回 (端口名, 图像)。"""
        g = self.graph
        if g is None or result is None or node_id not in g.nodes:
            return []
        node = g.nodes[node_id]
        links = g.input_links(node_id)
        found: list[tuple[str, Image]] = []
        for port in node.inputs:
            link = links.get(port.name)
            if link is None:
                continue
            up = result.node_results.get(link.src_node)
            if up is not None:
                v = up.outputs.get(link.src_port)
                if isinstance(v, Image):
                    found.append((port.name, v))
        return found

    def _input_image(self, node_id: str, result: RunResult | None) -> Image | None:
        """第一路输入的图像，用于 ROI 绘制等只需要一张图的场合。"""
        pairs = self._input_images(node_id, result)
        return pairs[0][1] if pairs else None

    def _sync_image_picker(self, node_id: str, inputs: list[tuple[str, Image]],
                           has_output: bool, prefer_output: bool) -> str | None:
        """多路输入时显示"看哪一张图"的选择框，输入与输出都可选，返回当前选中项。"""
        entries = [(f"输入 {i + 1}", name) for i, (name, _) in enumerate(inputs)]
        if has_output:
            entries.append(("输出", OUTPUT_PICK))
        key = (node_id, tuple(data for _, data in entries))
        if getattr(self, "_picker_key", None) != key:
            self._picker_key = key
            self.input_pick.blockSignals(True)
            self.input_pick.clear()
            for label, data in entries:
                self.input_pick.addItem(label, data)
            if entries:      # 默认跟随原来的显示习惯：没有叠加层时看输出，有叠加层时看第一路输入
                self.input_pick.setCurrentIndex(len(entries) - 1 if (prefer_output and has_output) else 0)
            self.input_pick.blockSignals(False)
        self.input_pick.setVisible(len(inputs) > 1 and len(entries) > 1)
        return self.input_pick.currentData() if entries else None

    def _roi_target_alive(self) -> bool:
        """正在摆的那个框，它的节点和参数还在不在。不在就说明这次摆框已经没有意义了。"""
        nid, pname = self._roi_target
        g = self.graph
        if g is None or not nid or nid not in g.nodes:
            return False
        try:
            g.nodes[nid].param_def(pname)
        except (KeyError, ValueError):
            return False
        return True

    def _begin_roi_edit(self, node_id: str, param: str) -> None:
        g = self.graph
        if g is None or node_id not in g.nodes:
            return
        self._roi_target = (node_id, param)
        node = g.nodes[node_id]
        r = self.runner
        res = r.last_result if r else None
        img = self._input_image(node_id, res)       # 框摆在送进这个节点的那张图上
        if img is None and res is None:
            self.run_once()
            res = self.runner.last_result if self.runner else None
            img = self._input_image(node_id, res)
        if img is not None:
            self.image_view.set_image(img)
            self.image_view.set_overlays([])
            self.image_title.setText(tr("{name} – draw {param}").format(name=node.name, param=param))

        def apply(rect, n=node_id, p=param):
            self._on_param_changed(n, p, rect)

        pd = node.param_def(param)
        if pd.locked_size:                      # 尺寸锁死的框：只拖位置
            wn, hn = pd.locked_size.split(",")
            try:
                size = (int(node.get(wn)), int(node.get(hn)))
            except (KeyError, TypeError, ValueError):
                size = (0, 0)
            if size[0] > 0 and size[1] > 0:
                self.image_view.begin_roi_move(size, node.rect(param), apply)
                return
            self.statusBar().showMessage(tr("Set the ROI width/height first"), 4000)
            return
        self.image_view.begin_roi_edit(apply)

    def _show_roi(self, node_id: str, param: str) -> None:
        g = self.graph
        if g is None:
            return
        node = g.nodes[node_id]
        rect = node.rect(param)
        r = self.runner
        img = self._input_image(node_id, r.last_result if r else None)   # 和摆框时用的是同一张
        if img is not None:
            self.image_view.set_image(img)
        # ROI 预览用 ROI 色（与品牌色分开，便于在各种图像上看清），不是算法叠加层
        self.image_view.set_overlays([Overlay.rect(rect, C["roi"], param)] if rect else [])

    # ------------------------------------------------------------------ running
    def _on_trigger_requested(self, node_id: str) -> None:
        """画布上某个源节点的触发图标被点了：只触发这一路。

        走支路的工作线程，不能占着界面线程——汇合点是会阻塞着等别的路的。
        """
        r = self.runner
        if r is None:
            return
        if not self.run_mode:
            r.engine.reload_nodes(r.branch_only(node_id))
        r.trigger_source(node_id, Trigger(TriggerSource.MANUAL))

    def _run_manually(self) -> None:
        """手动运行一次（F5）：编辑模式下脚本从头执行，磁盘上刚更新的标定文件之类才读得到。

        自动运行和连续运行走 ``run_once``，不重新加载；运行模式下只是多一次触发，也不重新加载。
        """
        r = self.runner
        if r is not None and not self.run_mode and not self.mode_switching:
            r.engine.reload_nodes()
        self.run_once()

    def run_once(self) -> None:
        r = self.runner
        if r is None or self.mode_switching:
            return
        if self.run_mode:
            r.trigger(Trigger(TriggerSource.MANUAL))
            return
        QApplication.setOverrideCursor(Qt.BusyCursor)
        try:
            r.run_once(Trigger(TriggerSource.MANUAL))
        finally:
            QApplication.restoreOverrideCursor()

    @property
    def mode_switching(self) -> bool:
        """正在后台进入 / 退出运行模式。"""
        return self._mode_thread is not None

    def toggle_run_mode(self, on: bool) -> None:
        """进入 / 退出运行模式。

        连设备、打开相机、加载模型、停流程都可能要好几秒到几十秒（PLC 没开时连接要等到超时），
        全放在后台线程里做，界面不卡；做完由 ``_on_mode_switched`` 回到界面线程收尾。
        切换期间编辑一律锁住，运行模式按钮也先不让再点。
        """
        if self.mode_switching:
            self._sync_mode_action(self.run_mode)    # 上一次还没切完：按钮回到正在切往的那一边
            return
        if on == self.run_mode:
            return
        self.run_mode = on
        self._edit_loop_timer.stop()
        self._apply_continuous(False)
        self._set_editing_locked(True)
        self._sync_mode_action(on)
        self.act_run_mode.setEnabled(False)
        self.act_run.setEnabled(False)
        self.status_run.setText(tr("Starting run mode…") if on else tr("Stopping run mode…"))
        self._mode_gen += 1
        gen, comm, runners = self._mode_gen, self.comm, list(self.runners.items())

        def work() -> None:
            errors: list[str] = []
            try:
                if on:
                    errors += comm.connect_all() if comm else []
                    for name, r in runners:
                        errors += [f"[{name}] {e}" for e in r.start()]
                else:
                    for _name, r in runners:
                        r.stop()
            except Exception as e:                   # noqa: BLE001 - 兜底：别让按钮一直灰着
                log.exception("%s运行模式时出错", "进入" if on else "退出")
                errors.append(str(e))
            self.mode_switched.emit(gen, on, errors)

        self._mode_thread = threading.Thread(target=work, name="cvflow-run-mode", daemon=True)
        self._mode_thread.start()

    def _on_mode_switched(self, gen: int, on: bool, errors: list) -> None:
        if gen != self._mode_gen:
            return                                   # 关窗口 / 换方案时已经同步收尾过了
        self._mode_thread = None
        self.act_run_mode.setEnabled(True)
        self.act_run.setEnabled(True)
        if on and errors:
            if gen == self._quiet_gen:               # 启动时自动运行：弹窗没人点，后面的连续运行就开始不了
                log.warning("启动时自动运行：已进入运行模式，有 %d 个问题：%s", len(errors), "；".join(errors))
            else:
                QMessageBox.warning(self, tr("Run mode"), tr("Started with problems:\n") + "\n".join(errors))
        self._apply_mode_ui(on)
        if not on:
            # 退出运行模式时相机关了、模型放了：后台重新准备好，下次运行或再进运行模式不用再等
            self._preload_all()

    def _sync_mode_action(self, on: bool) -> None:
        if self.act_run_mode.isChecked() != on:
            self.act_run_mode.blockSignals(True)
            self.act_run_mode.setChecked(on)
            self.act_run_mode.blockSignals(False)

    def _set_editing_locked(self, locked: bool) -> None:
        self.scene.set_locked(locked)
        self.param_panel.set_locked(locked)
        self.palette.setEnabled(not locked)
        for a in (self.act_add_flow, self.act_del_flow, self.act_new, self.act_open,
                  self.act_load_plugins, self.act_reload_plugins):
            a.setEnabled(not locked)

    def _apply_mode_ui(self, on: bool) -> None:
        """运行模式切好以后，界面跟上：按钮、状态条、编辑锁、连续运行。"""
        self._apply_continuous(self.continuous.isChecked())
        if on:
            self.act_run_mode.setText(tr("■ Stop run mode"))
            self.act_run_mode.setIcon(make_icon("stop", C["ng"]))
            self.status_run.setText(tr("RUN MODE"))
            self.status_run.setStyleSheet(soft_chip_style("#FFFFFF", C["ok"], C["ok"], "QLabel#statusChip"))
        else:
            self.act_run_mode.setText(tr("● Start run mode"))
            self.act_run_mode.setIcon(make_icon("record", C["ok"]))
            self.status_run.setText(tr("edit mode"))
            self.status_run.setStyleSheet(soft_chip_style(C["muted"], C["panel2"], C["border"], "QLabel#statusChip"))
        self._set_editing_locked(on)
        self._sync_code_state()
        self._sync_mode_action(on)
        self.comm_panel.refresh()

    def _apply_continuous(self, on: bool) -> None:
        if self.mode_switching:
            return                                   # 切完运行模式时按勾选状态再设
        interval = max(0.0, float(self.interval.value()))
        if self.run_mode:
            self._edit_loop_timer.stop()
            for name, r in self.runners.items():
                r.set_continuous(interval if (on and name == self.current_flow) else None)
        else:
            if on:
                self._edit_loop_timer.start(max(10, int(interval * 1000)))
            else:
                self._edit_loop_timer.stop()

    # ------------------------------------------------------------------ bus events (GUI thread)
    def _on_bus_event(self, event: str, payload: dict) -> None:
        if event == events.RUN_FINISHED:
            result: RunResult = payload["result"]
            if result.flow == self.current_flow:
                self._pending_result = result
                if not self._refresh_timer.isActive():
                    self._refresh_timer.start()
        elif event == events.RUNNER_STATE:
            pass
        elif event.startswith("comm_"):
            self.comm_panel.on_event(event, payload)
        elif event == events.VAR_CHANGED:
            if not self._vars_timer.isActive():
                self._vars_timer.start()

    def _apply_pending_result(self) -> None:
        result = self._pending_result
        self._pending_result = None
        if result is None:
            return
        self.scene.refresh_status()
        self.results_panel.show_result(result, self.graph)
        self.param_panel.refresh()
        nres = self._node_result(self.selected_node)
        if nres is not None:
            # 这一次跑的是别的支路、没轮到选中的节点时不清空：面板上留着它上一次的输出和运行时刻，
            # 不会跳成"运行一次流程"，看时刻就知道它最近一次是什么时候跑的
            self.param_panel.set_result(nres)
        self._update_image(result)
        if self._code_target is not None:
            self._code_note = None
            self._sync_code_state()            # 脚本出错 / 恢复正常：编辑区的红行和底栏跟着变
        r = self.runner
        st = r.stats if r else None
        if st:
            # 状态栏的执行状态：真实的次数、判定分布与耗时
            self.status_stats.setText(
                f"<span style='color:{C['muted']}'>运行</span> {st.count} &nbsp; "
                f"<span style='color:{C['ok']}'>OK {st.ok}</span> &nbsp; <span style='color:{C['ng']}'>NG {st.ng}</span> &nbsp; "
                f"<span style='color:{C['warn']}'>错误 {st.error}</span> &nbsp; "
                f"<span style='color:{C['muted']}'>本次</span> {result.duration_ms:.1f} ms &nbsp;"
                f"<span style='color:{C['muted']}'>平均</span> {st.avg_ms:.1f} ms &nbsp;")
        self.statusBar().showMessage(tr("run {id}: {status} in {ms:.1f} ms").format(id=result.run_id, status=result.status_text, ms=result.duration_ms)
                                     + (f" – {result.error}" if result.error else ""), 5000)

    def _update_image(self, result: RunResult | None = None) -> None:
        r = self.runner
        result = result or (r.last_result if r else None)
        g = self.graph
        # 摆框时让出图像面板，否则运行结果会把正在摆框的那张图冲掉。但只在**框还有主人**时让：
        # 节点被删了还一直让位的话，图像面板就永久空白了（删光节点重建也救不回来）。
        if self.image_view.roi_editing and not self._roi_target_alive():
            self.image_view.cancel_roi_edit()
        if result is None or g is None or self.image_view.roi_editing:
            if result is None:
                self.image_view.clear()
                self.image_view.set_hint(tr("Run the flow (F5) to see the image here."))
                self.image_title.setText("—")
                self._set_source_status(None)
            return
        nid = self.selected_node
        if nid is None or nid not in g.nodes:
            # default: the last node in execution order that produced an image
            nid = None
            for cand in reversed(list(result.node_results)):
                if any(isinstance(v, Image) for v in result.node_results[cand].outputs.values()):
                    nid = cand
                    break
            if nid is None:
                self.image_view.clear()
                return
        nr = result.node_results.get(nid)
        node = g.nodes[nid]
        out_img = next((v for v in nr.outputs.values() if isinstance(v, Image)), None) if nr else None
        pairs = self._input_images(nid, result)
        overlays = list(nr.overlays) if nr else []
        picked = self._sync_image_picker(nid, pairs, out_img is not None, prefer_output=not (overlays and pairs))
        if self.all_overlays.isChecked():
            img = (pairs[0][1] if pairs else None) or out_img
            # 各节点的叠加层画在各自输入图的坐标里：裁剪小图上的轨迹搬到整帧上看，要按裁剪原点平移
            overlays = align_overlays(result.node_results.values(), img)
        elif self.input_pick.isVisible() and picked:
            if picked == OUTPUT_PICK:
                img = out_img
            else:                                   # 选中某一路输入：显示该路的图与该路的叠加层
                img = next((im for name, im in pairs if name == picked), None)
                overlays = [ov for ov in overlays if ov.group in ("", picked)]
        else:
            in_img = pairs[0][1] if pairs else None
            img = in_img if (overlays and in_img is not None) else (out_img or in_img)
        if img is None:
            self.image_view.clear()
            self.image_view.set_hint(tr("This node produces no image. Select an upstream node to see its picture."))
            self.image_title.setText(tr("{name}: no image").format(name=node.name))
            self._set_source_status(None)
            return
        self.image_view.set_image(img)
        self.image_view.set_overlays(overlays)
        title = tr("{name}  ({w}×{h}, frame {id})").format(name=node.name, w=img.width, h=img.height, id=img.frame_id)
        if self.input_pick.isVisible():
            title = f"{title}  ·  {self.input_pick.currentText()}"
        self.image_title.setText(title)
        self.image_title.setToolTip(title)
        self._set_source_status(img)

    def _set_source_status(self, img: Image | None) -> None:
        """状态栏左侧的采集状态：当前显示图像的尺寸、通道与帧号（都是真实数据）。"""
        if img is None:
            self.status_source.setText("")
            return
        ch = 1 if img.data.ndim == 2 else int(img.data.shape[2])
        kind = {1: "灰度", 3: "彩色", 4: "彩色+α"}.get(ch, f"{ch} 通道")
        self.status_source.setText(f"{tr('frame')} {img.frame_id} · {img.width}×{img.height} · {kind}")

    # ------------------------------------------------------------------ recent files / shortcut
    @staticmethod
    def _recent_files() -> list[str]:
        v = QSettings().value("recent", [])
        if isinstance(v, str):
            v = [v]
        return [p for p in (v or []) if p and Path(p).is_file()]

    def _remember_recent(self, path: str) -> None:
        files = [p for p in self._recent_files() if p != path]
        QSettings().setValue("recent", [path] + files[:7])

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        files = self._recent_files()
        if not files:
            a = self.recent_menu.addAction("（无）")
            a.setEnabled(False)
            return
        for p in files:
            self.recent_menu.addAction(QAction(p, self, triggered=lambda checked=False, x=p: self.open_solution(x)))

    def _create_shortcut(self) -> None:
        from ..launcher import create_shortcut
        try:
            path = create_shortcut(str(self.solution.path) if self.solution and self.solution.path else None)
        except Exception as e:
            QMessageBox.warning(self, "创建桌面快捷方式", f"失败：{e}")
            return
        QMessageBox.information(self, "创建桌面快捷方式", f"已创建：{path}\n双击即可打开软件。")

    # ------------------------------------------------------------------ cameras
    def _camera_dialog(self) -> None:
        dlg = CameraDialog(self)
        dlg.add_requested.connect(self._add_camera_node)
        dlg.exec()

    def _add_camera_node(self, kind: str, source: str, name: str, cti: str) -> None:
        if self.run_mode:
            self.statusBar().showMessage(tr("Stop run mode to edit the flow"), 4000)
            return
        pos = self.view.mapToScene(self.view.viewport().rect().center())
        node = self.scene.add_node("source.camera", QPointF(pos.x() - 80, pos.y() - 30))
        if node is None:
            return
        node.set("kind", kind)
        node.set("source", source)
        node.set("camera", name)
        if cti:
            node.set("cti", cti)
        node.name = self.graph.unique_name(f"相机 {name}")
        self.scene.node_items[node.id].update()
        self.scene.select_node(node.id)
        self._mark_dirty()

    # ------------------------------------------------------------------ plugins
    # 插件加载与否只由软件自己决定，和打开哪个方案、哪个流程无关：
    #   · 软件设置（QSettings 的 plugin_dirs）里是「启动时自动加载的文件夹」，启动时只加载它们；
    #     「加载插件文件夹…」加载一个文件夹的同时把它记进去（勾上）。
    #   · 方案文件里也记着用到的插件文件夹（Solution.plugin_dirs），界面里不读它，只给命令行用。
    #     方案用到的插件不在名单里就打不开。
    # 菜单里取消勾选的文件夹先留在列表里（不勾），这时节点还能用；点「重新加载插件」才真正卸掉：
    # 节点库里没了，列表里也去掉，就像从来没加载过。没点重新加载就重启，同样不再加载。
    @staticmethod
    def _remembered_plugin_dirs() -> list[str]:
        v = QSettings().value("plugin_dirs", [])
        if isinstance(v, str):
            v = [v]
        return [str(d) for d in (v or []) if d]

    def _find_plugin_dir(self, d: str) -> str | None:
        """``d`` 在不在菜单的列表里（同一个文件夹换个写法也算），在就返回列表里的写法。"""
        key = dir_key(d)
        return next((x for x in self._plugin_dirs if dir_key(x) == key), None)

    def _enabled_plugin_dirs(self) -> list[str]:
        return [d for d in self._plugin_dirs if d not in self._plugin_dirs_off]

    def _save_plugin_dirs(self) -> None:
        """勾着的文件夹就是下次启动要加载的。"""
        QSettings().setValue("plugin_dirs", self._enabled_plugin_dirs())

    def _load_remembered_plugins(self) -> int:
        """启动时把记住的插件文件夹都加载一遍。文件夹暂时不在（U 盘、网络盘）就跳过，不从名单里删。"""
        self._plugin_dirs, self._plugin_dirs_off = [], set()
        for d in self._remembered_plugin_dirs():
            if self._find_plugin_dir(d) is None:
                self._plugin_dirs.append(d)
        return sum(len(registry.load_plugin_dir(d)) for d in self._plugin_dirs)

    def _fill_plugin_dirs_menu(self) -> None:
        m = self.plugin_dirs_menu
        m.clear()
        if not self._plugin_dirs:
            m.addAction(tr("(none)")).setEnabled(False)
            return
        for d in self._plugin_dirs:
            missing = "" if Path(d).is_dir() else tr(" (folder not found)")
            # 挂在子菜单名下：下次重填时 clear() 会把它一起释放，不会越攒越多
            a = QAction(d + missing, m, checkable=True, checked=d not in self._plugin_dirs_off)
            a.triggered.connect(lambda checked, x=d: self._set_plugin_dir_enabled(x, checked))
            m.addAction(a)

    def _set_plugin_dir_enabled(self, d: str, on: bool) -> None:
        if on:
            self._plugin_dirs_off.discard(d)
        else:
            self._plugin_dirs_off.add(d)
        self._save_plugin_dirs()

    def _load_plugin_dir(self) -> None:
        if self.run_mode or self.mode_switching:
            return
        d = QFileDialog.getExistingDirectory(self, tr("Plugin folder"))
        if not d:
            return
        n = self._add_plugin_dirs([d])
        if n is not None:
            self.statusBar().showMessage(tr("loaded {n} node type(s) from {d}").format(n=n, d=d), 5000)

    def _add_plugin_dirs(self, dirs: list[str]) -> int | None:
        """加载这些文件夹并记进启动名单（勾上）；已经加载过的重新加载一遍。

        返回加载到的节点类型数；用户在确认框里取消了返回 None，什么都没变。
        """
        dirs = [self._find_plugin_dir(d) or str(Path(d).resolve()) for d in dirs]
        res = self._apply_plugins(unload=dirs, load=dirs)
        if res is None:
            return None
        for d in dirs:
            if d in self._plugin_dirs:
                self._plugin_dirs_off.discard(d)
            else:
                self._plugin_dirs.append(d)
        self._save_plugin_dirs()
        return res[0]

    def _reload_plugins(self) -> None:
        """勾着的文件夹重新加载（改了插件代码后用），取消勾选的卸掉并从列表里去掉。"""
        if self.run_mode or self.mode_switching:
            return
        keep = self._enabled_plugin_dirs()
        res = self._apply_plugins(unload=list(self._plugin_dirs), load=keep)
        if res is None:
            return
        n, replaced = res
        dropped = len(self._plugin_dirs) - len(keep)
        self._plugin_dirs, self._plugin_dirs_off = keep, set()
        self._save_plugin_dirs()
        msg = tr("reloaded {n} plugin node type(s)").format(n=n)
        if dropped:
            msg += f"，去掉了 {dropped} 个插件文件夹"
        if replaced:
            msg += f"，流程里 {replaced} 个插件节点已换成新代码"
        self.statusBar().showMessage(msg, 8000)

    def _apply_plugins(self, unload: list[str], load: list[str]) -> tuple[int, int] | None:
        """卸掉 ``unload`` 里的文件夹、再加载 ``load`` 里的，然后让当前方案里的插件节点跟上。

        节点的类型换了新代码的，照"存盘再打开"的办法重建（参数、名字、位置、连线都留着）；
        类型没了的（文件夹取消了勾选、插件文件删了或改了 type_id），先问用户，同意才从流程里删掉，
        不同意就把注册表撤回原样、返回 None。否则返回 (加载到的节点类型数, 换成新代码的节点数)。
        """
        if any(r.busy for r in self.runners.values()):
            # 支路触发在后台线程里跑，正跑着的节点不能换
            QMessageBox.information(self, tr("Reload plugins"), "流程正在运行，等这次跑完再加载插件。")
            return None
        snap = registry.snapshot()
        for d in unload:
            registry.unload_plugin_dir(d)
        n = sum(len(registry.load_plugin_dir(d)) for d in load)
        stale: list[tuple[Graph, Node]] = []
        orphans: list[tuple[Graph, Node]] = []
        for g in (self.solution.flows.values() if self.solution else ()):
            for node in g.nodes.values():
                if not registry.has(node.type_id):
                    orphans.append((g, node))
                elif type(node) is not registry.get(node.type_id):
                    stale.append((g, node))
        if orphans and not self._confirm_remove_plugin_nodes(orphans):
            registry.restore(snap)
            return None
        replaced = self._refresh_plugin_nodes(stale, orphans)
        self.palette.reload()
        return n, replaced

    def _confirm_remove_plugin_nodes(self, orphans: list[tuple[Graph, Node]]) -> bool:
        shown = [f"  · 流程「{g.name}」：{node.name}（{node.type_id}）" for g, node in orphans[:12]]
        if len(orphans) > len(shown):
            shown.append(f"  …… 一共 {len(orphans)} 个")
        text = ("下面这些节点用的插件要卸掉了，继续会把它们和连到它们的线从流程里删掉：\n"
                + "\n".join(shown) + "\n\n要继续吗？")
        return QMessageBox.question(self, tr("Reload plugins"), text, QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No) == QMessageBox.Yes

    def _refresh_plugin_nodes(self, stale: list[tuple[Graph, Node]],
                              orphans: list[tuple[Graph, Node]]) -> int:
        """流程里的旧插件节点换成新代码、删掉插件没了的节点，画布跟着重画。返回换掉的节点数。"""
        if not stale and not orphans:
            return 0
        changed = False
        for g, node in orphans:
            self._release_node(node)
            g.remove_node(node.id)
            changed = True
        fresh: list[Node] = []
        for g, node in stale:
            new = registry.node_from_dict(node.to_dict())
            self._release_node(node)
            if g.replace_node(new):
                changed = True                        # 有连线接不上、被丢掉了
            fresh.append(new)
        g = self.graph
        if g is not None:
            sel = self.selected_node
            self.scene.set_graph(g)                   # 端口、外观都照新代码重画
            self.scene.set_locked(self.run_mode)
            if sel in g.nodes:
                self.scene.select_node(sel)
        if changed:
            self._on_graph_changed()
        for node in fresh:
            self._preload_node(node)
        return len(fresh)

    @staticmethod
    def _release_node(node: Node) -> None:
        """旧节点不再用了：放掉它在 setup 里占的资源（相机、模型）。"""
        if node._is_setup:
            try:
                node.teardown()
            except Exception:                        # noqa: BLE001 - 放资源失败不影响换新
                log.exception("%s：释放资源失败", node.name)
            node._is_setup = False

    @staticmethod
    def _missing_plugins_text(path: str, err: UnknownNodeType) -> str:
        """方案用到了插件名单里没有加载的节点：说打不开，列出缺的节点类型。"""
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            types = []
            for fd in d.get("flows", []):
                for fix in MIGRATIONS:
                    fd = fix(fd)
                types += [str(n.get("type", "")) for n in fd.get("nodes", [])]
        except Exception:                            # noqa: BLE001 - 读不出来就只报第一个
            types = []
        missing = list(dict.fromkeys(t for t in types if t and not registry.has(t))) or [err.type_id]
        return f"{path}\n\n无法打开这个方案：用到的插件节点没有加载（{'、'.join(missing)}）。"
