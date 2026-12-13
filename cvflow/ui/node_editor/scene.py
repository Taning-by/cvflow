"""Graphics scene bound to a Graph: keeps items and the model in sync."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from ..theme import C
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsScene

from ...core.graph import Graph, GraphError, Link
from ...core.node import Node
from ...core.registry import registry
from ..i18n import tr
from .items import LinkItem, NodeItem, PortItem, bezier


class NodeScene(QGraphicsScene):
    node_selected = Signal(object)        # node id or None
    node_enabled_changed = Signal(str, bool)
    node_double_clicked = Signal(str)
    node_duplicated = Signal(str)         # 复制出来的新节点的 id（带着模型 / 相机设置，主窗口据此预加载）
    trigger_requested = Signal(str)       # 节点上的触发图标被点了（只触发这一路）
    graph_changed = Signal()
    message = Signal(str)

    #: 画布至少这么大；节点摆到外面去时跟着扩（见 ``fit_scene_rect``）
    BASE_RECT = QRectF(-2000, -2000, 6000, 6000)
    #: 最外面的节点再往外留这么多空白，滚到头时它能完整露出来，旁边还有地方放新节点
    MARGIN = 800

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        # 由主窗口指向 FlowRunner.branch_busy：节点上的触发图标据此显示"正在触发"
        self.branch_busy = None
        self.graph: Graph = Graph()
        self.node_items: dict[str, NodeItem] = {}
        self.link_items: dict[str, LinkItem] = {}
        self._temp: QGraphicsPathItem | None = None
        self._temp_src: PortItem | None = None
        self._locked = False
        self.setSceneRect(self.BASE_RECT)
        self.setBackgroundBrush(QColor(C["canvas"]))
        self.selectionChanged.connect(self._on_selection)

    def drawBackground(self, painter, rect) -> None:
        super().drawBackground(painter, rect)
        painter.setRenderHint(painter.RenderHint.Antialiasing, False)
        small, big = 24, 120
        left, top = int(rect.left()) - int(rect.left()) % small, int(rect.top()) - int(rect.top()) % small
        pen_s = QPen(QColor("#E9EDF1"), 1)       # 细格：提供对位参考
        pen_b = QPen(QColor("#DCE3E8"), 1)       # 粗格：每 120 单位一条
        x = left
        while x < rect.right():
            painter.setPen(pen_b if x % big == 0 else pen_s)
            painter.drawLine(x, int(rect.top()), x, int(rect.bottom()))
            x += small
        y = top
        while y < rect.bottom():
            painter.setPen(pen_b if y % big == 0 else pen_s)
            painter.drawLine(int(rect.left()), y, int(rect.right()), y)
            y += small

    # ---- model binding ----
    def set_graph(self, graph: Graph) -> None:
        self.blockSignals(True)
        self.clear()
        self.node_items.clear()
        self.link_items.clear()
        self._temp = None
        self.graph = graph
        for node in graph.nodes.values():
            self._add_item(node)
        for link in graph.links:
            self._add_link_item(link)
        self.blockSignals(False)
        self.fit_scene_rect()
        self.node_selected.emit(None)

    def fit_scene_rect(self) -> None:
        """画布范围＝固定的底子 ∪ 全部节点和连线外扩一圈空白。

        以前画布固定是 (-2000, -2000) 到 (4000, 4000)，节点一旦摆到外面（流程大了、往边上拖），
        视图滚到头也看不到它，摆在边上的节点还会被滚动条挡住一截。现在节点放进来、拖完、
        删掉、换流程时都重算一次；节点收回来以后画布也跟着缩回去，但不小于底子。
        """
        items = self.itemsBoundingRect()
        rect = QRectF(self.BASE_RECT)
        if not items.isEmpty():
            m = self.MARGIN
            rect = rect.united(items.adjusted(-m, -m, m, m))
        if rect == self.sceneRect():
            return
        # 画布往左 / 往上扩时，视图要停在原来看的地方，不能跟着跳
        keep = [(v, v.mapToScene(v.viewport().rect().center())) for v in self.views()]
        self.setSceneRect(rect)
        for v, center in keep:
            interacting = getattr(v, "is_interacting", None)
            if not (callable(interacting) and interacting()):
                v.centerOn(center)

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        for it in self.node_items.values():
            it.setFlag(NodeItem.ItemIsMovable, not locked)

    def _add_item(self, node: Node) -> NodeItem:
        it = NodeItem(node)
        it.setFlag(NodeItem.ItemIsMovable, not self._locked)
        self.addItem(it)
        self.node_items[node.id] = it
        return it

    def _add_link_item(self, link: Link) -> None:
        s = self.node_items[link.src_node].outputs[link.src_port]
        d = self.node_items[link.dst_node].inputs[link.dst_port]
        li = LinkItem(link, s, d)
        self.addItem(li)
        self.link_items[link.id] = li

    # ---- editing ----
    def add_node(self, type_id: str, pos: QPointF) -> Node | None:
        if self._locked:
            self.message.emit(tr("Stop run mode to edit the flow"))
            return None
        node = registry.create(type_id)
        node.name = self.graph.unique_name(tr(node.label))
        node.position = [pos.x(), pos.y()]
        return self._insert(node)

    def duplicate_node(self, node_id: str) -> Node | None:
        """复制一个节点：参数（包括脚本代码）、启用状态、节点状态原样带过去，连线不带。

        走的是"存成方案再读回来"的同一条路（``to_dict`` → ``from_dict``）：参数逐个经 ``set`` 写入，
        端口个数这类跟着参数变的东西才会一起重建。**副本要先做完整再放进场景**——放进去的那一刻
        它就被选中，画布上的端口和右边的参数面板都是照当时的值建的。以前是先放一个默认节点、
        再把参数换掉，端口和面板就一直停在默认值上（面板里再点一下"应用"还会把默认代码写回去），
        看上去等于新建了一个节点。
        """
        if self._locked:
            self.message.emit(tr("Stop run mode to edit the flow"))
            return None
        src = self.graph.nodes.get(node_id)
        if src is None:
            return None
        d = src.to_dict()
        d.pop("id", None)                             # 副本自己生成新 id
        d["name"] = self.graph.unique_name(src.name)
        d["position"] = [src.position[0] + 30, src.position[1] + 30]
        node = self._insert(type(src).from_dict(d))
        self.node_duplicated.emit(node.id)
        return node

    def _insert(self, node: Node) -> Node:
        """把一个已经准备好的节点放进流程和场景，并选中它。"""
        self.graph.add_node(node)
        it = self._add_item(node)
        self.fit_scene_rect()
        self.clearSelection()
        it.setSelected(True)
        self.graph_changed.emit()
        return node

    def remove_selected(self) -> None:
        if self._locked:
            self.message.emit(tr("Stop run mode to edit the flow"))
            return
        changed = False
        for it in list(self.selectedItems()):
            if isinstance(it, LinkItem):
                self.graph.remove_link(it.link)
                self._drop_link_item(it.link.id)
                changed = True
        for it in list(self.selectedItems()):
            if isinstance(it, NodeItem):
                nid = it.node.id
                for lid, li in list(self.link_items.items()):
                    if nid in (li.link.src_node, li.link.dst_node):
                        self._drop_link_item(lid)
                self.graph.remove_node(nid)
                self.removeItem(it)
                self.node_items.pop(nid, None)
                changed = True
        if changed:
            self.fit_scene_rect()
            self.graph_changed.emit()
            self.node_selected.emit(None)

    def _drop_link_item(self, lid: str) -> None:
        li = self.link_items.pop(lid, None)
        if li is not None:
            self.removeItem(li)

    def set_node_enabled(self, node_id: str, enabled: bool) -> None:
        node = self.graph.nodes[node_id]
        node.set_enabled(enabled)          # 统一入口：禁用的节点会顺带放掉模型权重等资源
        self.node_items[node_id].update()
        self.node_enabled_changed.emit(node_id, bool(enabled))
        self.graph_changed.emit()

    def rename_node(self, node_id: str, name: str) -> None:
        node = self.graph.nodes[node_id]
        if name and name != node.name:
            node.name = self.graph.unique_name(name)
            self.node_items[node_id].update()
            self.graph_changed.emit()

    def rebuild_node(self, node_id: str) -> int:
        """端口数量变化后重建节点图元，断开指向已消失端口的连线，返回断开的条数。"""
        node = self.graph.nodes[node_id]
        valid_in = {p.name for p in node.inputs}
        valid_out = {p.name for p in node.outputs}
        stale = [l for l in self.graph.links
                 if (l.dst_node == node_id and l.dst_port not in valid_in)
                 or (l.src_node == node_id and l.src_port not in valid_out)]
        for l in stale:
            self.graph.remove_link(l)
            self._drop_link_item(l.id)
        it = self.node_items.pop(node_id)
        self.removeItem(it)
        self._add_item(node)
        for lid, li in list(self.link_items.items()):
            if node_id in (li.link.src_node, li.link.dst_node):
                self._drop_link_item(lid)
                self._add_link_item(li.link)
        self.fit_scene_rect()                  # 端口变多，节点变高了
        if stale:
            self.graph_changed.emit()
        return len(stale)

    # ---- links by drag ----
    def start_link(self, port: PortItem, pos: QPointF) -> None:
        if self._locked:
            return
        self._temp_src = port
        self._temp = QGraphicsPathItem(bezier(port.scene_center(), pos))
        pen = QPen(QColor(C["accent"]), 2.0, Qt.DashLine)
        self._temp.setPen(pen)
        self._temp.setZValue(5)
        self.addItem(self._temp)

    def update_temp_link(self, pos: QPointF) -> None:
        if self._temp is not None and self._temp_src is not None:
            self._temp.setPath(bezier(self._temp_src.scene_center(), pos))

    def finish_link(self, pos: QPointF) -> None:
        src = self._temp_src
        if self._temp is not None:
            self.removeItem(self._temp)
        self._temp = None
        self._temp_src = None
        if src is None:
            return
        target = next((it for it in self.items(pos) if isinstance(it, PortItem) and it is not src), None)
        if target is None:
            # dropping an existing input link on empty space removes it
            if not src.is_output:
                existing = [l for l in self.graph.links if l.dst_node == src.node_item.node.id and l.dst_port == src.port.name]
                for l in existing:
                    self.graph.remove_link(l)
                    self._drop_link_item(l.id)
                    self.graph_changed.emit()
            return
        if src.is_output == target.is_output:
            self.message.emit(tr("Connect an output to an input"))
            return
        out, inp = (src, target) if src.is_output else (target, src)
        try:
            # replace any existing link into this input
            for l in [l for l in self.graph.links if l.dst_node == inp.node_item.node.id and l.dst_port == inp.port.name]:
                self._drop_link_item(l.id)
            link = self.graph.add_link(out.node_item.node.id, out.port.name, inp.node_item.node.id, inp.port.name)
            self._add_link_item(link)
            self.graph_changed.emit()
        except GraphError as e:
            # restore dropped item(s) if add_link failed
            for l in self.graph.links:
                if l.id not in self.link_items:
                    self._add_link_item(l)
            self.message.emit(str(e))

    def update_links_for(self, node_id: str) -> None:
        for li in self.link_items.values():
            if node_id in (li.link.src_node, li.link.dst_node):
                li.update_path()

    # ---- status ----
    def refresh_status(self) -> None:
        for it in self.node_items.values():
            it.update()

    def selected_node_ids(self) -> list[str]:
        return [it.node.id for it in self.selectedItems() if isinstance(it, NodeItem)]

    def _on_selection(self) -> None:
        ids = self.selected_node_ids()
        self.node_selected.emit(ids[0] if ids else None)

    def select_node(self, node_id: str) -> None:
        self.clearSelection()
        it = self.node_items.get(node_id)
        if it is not None:
            it.setSelected(True)
