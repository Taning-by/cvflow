"""Flow graph: nodes + typed links, with cycle detection and JSON persistence."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .node import TRIGGER_PORT, Node
from .types import types_compatible

if TYPE_CHECKING:  # pragma: no cover
    from .registry import NodeRegistry

log = logging.getLogger("cvflow.graph")

#: 读流程时先过一遍的改写函数（流程的 dict → dict）。某个功能从一个节点挪到了另一个节点时，
#: 老方案靠它改接成现在的样子、跑出来的结果不变。由节点所在的模块登记（见 operators/_roi.py）。
MIGRATIONS: list[Callable[[dict], dict]] = []


class GraphError(Exception):
    pass


@dataclass(frozen=True)
class Link:
    src_node: str
    src_port: str
    dst_node: str
    dst_port: str

    @property
    def id(self) -> str:
        return f"{self.src_node}.{self.src_port}->{self.dst_node}.{self.dst_port}"

    def to_dict(self) -> dict:
        return {"src": [self.src_node, self.src_port], "dst": [self.dst_node, self.dst_port]}

    @classmethod
    def from_dict(cls, d: dict) -> "Link":
        return cls(d["src"][0], d["src"][1], d["dst"][0], d["dst"][1])


class Graph:
    def __init__(self, name: str = "main") -> None:
        self.name = name
        self.description = ""
        self.nodes: dict[str, Node] = {}
        self.links: list[Link] = []

    # ---- nodes ----
    def add_node(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise GraphError(f"节点 id 重复：{node.id}")
        self.nodes[node.id] = node
        return node

    def remove_node(self, node_id: str) -> None:
        self.nodes.pop(node_id, None)
        self.links = [l for l in self.links if node_id not in (l.src_node, l.dst_node)]

    def replace_node(self, node: Node) -> list[Link]:
        """用一个同 id 的新节点顶替旧的（插件重新加载后换成新代码），连线尽量保留。

        新节点上接不上的线（端口没了、类型对不上）丢掉，返回丢掉的那些。
        """
        if node.id not in self.nodes:
            raise GraphError(f"流程 {self.name!r} 中没有节点 {node.id!r}")
        self.nodes[node.id] = node
        order = list(self.links)
        touching = [l for l in order if node.id in (l.src_node, l.dst_node)]
        self.links = [l for l in order if l not in touching]
        dropped: list[Link] = []
        for l in touching:
            try:
                self.add_link(l.src_node, l.src_port, l.dst_node, l.dst_port)
            except GraphError as e:
                log.warning("流程 %s：节点 %s 换成新代码后，连线 %s 接不上了，已丢弃（%s）",
                            self.name, node.name, l.id, e)
                dropped.append(l)
        self.links.sort(key=order.index)          # 连线顺序照旧
        return dropped

    def get_node(self, node_id: str) -> Node:
        try:
            return self.nodes[node_id]
        except KeyError:
            raise GraphError(f"流程 {self.name!r} 中没有节点 {node_id!r}") from None

    def find_by_name(self, name: str) -> Node | None:
        return next((n for n in self.nodes.values() if n.name == name), None)

    def unique_name(self, base: str) -> str:
        names = {n.name for n in self.nodes.values()}
        if base not in names:
            return base
        i = 2
        while f"{base} {i}" in names:
            i += 1
        return f"{base} {i}"

    # ---- links ----
    def add_link(self, src_node: str, src_port: str, dst_node: str, dst_port: str) -> Link:
        if src_node == dst_node:
            raise GraphError("节点不能连接到自身")
        src = self.get_node(src_node)
        dst = self.get_node(dst_node)
        sp = src.get_output_port(src_port)
        dp = dst.get_input_port(dst_port)
        if sp is None:
            raise GraphError(f"{src.name!r} 没有输出端口 {src_port!r}")
        if dp is None:
            raise GraphError(f"{dst.name!r} 没有输入端口 {dst_port!r}")
        if not types_compatible(sp.dtype, dp.dtype):
            raise GraphError(f"类型不匹配：{src.name}.{src_port} ({sp.dtype.value}) -> "
                             f"{dst.name}.{dst_port} ({dp.dtype.value})")
        link = Link(src_node, src_port, dst_node, dst_port)
        # an input accepts a single link: replace any existing one
        old = [l for l in self.links if l.dst_node == dst_node and l.dst_port == dst_port]
        trial = [l for l in self.links if l not in old] + [link]
        if self._has_cycle(trial):
            raise GraphError("该连线会形成环路")
        self.links = trial
        return link

    def remove_link(self, link: Link) -> None:
        self.links = [l for l in self.links if l != link]

    def remove_link_to(self, dst_node: str, dst_port: str) -> None:
        self.links = [l for l in self.links if not (l.dst_node == dst_node and l.dst_port == dst_port)]

    def input_links(self, node_id: str) -> dict[str, Link]:
        return {l.dst_port: l for l in self.links if l.dst_node == node_id}

    def output_links(self, node_id: str, port: str | None = None) -> list[Link]:
        return [l for l in self.links if l.src_node == node_id and (port is None or l.src_port == port)]

    # ---- ordering ----
    def _has_cycle(self, links: list[Link]) -> bool:
        try:
            self._topo(links)
            return False
        except GraphError:
            return True

    def _topo(self, links: list[Link]) -> list[str]:
        indeg = {nid: 0 for nid in self.nodes}
        succ: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for l in links:
            if l.src_node in indeg and l.dst_node in indeg:
                indeg[l.dst_node] += 1
                succ[l.src_node].append(l.dst_node)
        order: list[str] = []
        ready = [nid for nid in self.nodes if indeg[nid] == 0]  # insertion order = deterministic
        while ready:
            # 先跑普通节点，把"汇报结论"的那类（存图、渲染、回传结果）留到最后，
            # 它们才能看到最终判定与全部叠加层。见 Node.runs_last / Node.is_late。
            idx = next((i for i, n in enumerate(ready) if not type(self.nodes[n]).is_late()), 0)
            nid = ready.pop(idx)
            order.append(nid)
            for s in succ[nid]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    ready.append(s)
        if len(order) != len(self.nodes):
            raise GraphError("流程中存在环路")
        return order

    # ---- 事件驱动用：支路切分 ----
    def ancestors(self, node_id: str) -> set[str]:
        """node_id 的全部上游节点（不含自己）。"""
        seen: set[str] = set()
        stack = [node_id]
        while stack:
            cur = stack.pop()
            for link in self.input_links(cur).values():
                if link.src_node not in seen:
                    seen.add(link.src_node)
                    stack.append(link.src_node)
        return seen

    def descendants(self, node_id: str) -> set[str]:
        """node_id 的全部下游节点（不含自己）。"""
        seen: set[str] = set()
        stack = [node_id]
        while stack:
            cur = stack.pop()
            for link in self.output_links(cur):
                if link.dst_node not in seen:
                    seen.add(link.dst_node)
                    stack.append(link.dst_node)
        return seen

    def trigger_entries(self) -> list[str]:
        """定义了"一路"的触发节点 id。

        只算**真的往下游连了**的触发节点：``trigger`` 输出接到采集节点上，才说明这条路的
        入口在哪儿。还没接线的触发节点不切分流程（整条流程照常跑），这样"先摆节点后接线"
        的中间状态不会让别的路莫名其妙地不跑。
        """
        return [nid for nid, node in self.nodes.items()
                if getattr(node, "is_trigger_entry", False) and self.output_links(nid, TRIGGER_PORT)]

    def trigger_path(self, entry_id: str) -> set[str]:
        """触发 ``entry_id`` 这一路时该跑哪些节点。

        ＝ 全部节点 － 只属于**别的**触发节点的那些。同时属于多路的节点（汇合点及其下游）留着：
        它们的输入都是可选的，没被触发的那一路在汇合点上就是"这一轮没有图"。
        与支路无关的节点（读变量之类）也留着。
        """
        mine = self.descendants(entry_id) | {entry_id}
        others: set[str] = set()
        for other in self.trigger_entries():
            if other != entry_id:
                others |= self.descendants(other) | {other}
        return set(self.nodes) - (others - mine)

    def trigger_owner(self, node_id: str) -> str | None:
        """node_id 属于哪个触发节点那一路。不属于任何一路、或同时属于多路时返回 None。"""
        owners = [nid for nid in self.trigger_entries()
                  if nid == node_id or node_id in self.descendants(nid)]
        return owners[0] if len(owners) == 1 else None

    def input_branches(self, gate_id: str) -> dict[str, set[str]]:
        """汇合点每一路输入"独占"的上游节点集合，按输入端口名分组。

        事件驱动模式下，每一路相机各自被触发、各自跑完自己那条支路，到汇合点（深度学习节点）
        停下等别的路。要做到互不干扰，各路的上游必须是**互不相交**的：共用一个上游节点时，
        到底算哪一路触发的就没有定义了，所以这里直接报错，而不是悄悄跑出奇怪的结果。

        返回 ``{输入端口名: 该路上游节点 id 集合}``；没有连接的端口不出现在结果里。
        """
        branches: dict[str, set[str]] = {}
        for port, link in self.input_links(gate_id).items():
            branches[port] = self.ancestors(link.src_node) | {link.src_node}
        shared: dict[str, list[str]] = {}
        for port, nodes in branches.items():
            for other, others in branches.items():
                if other <= port:
                    continue
                for nid in nodes & others:
                    shared.setdefault(nid, []).append(f"{port}/{other}")
        if shared:
            names = "、".join(f"{self.nodes[nid].name}（{'，'.join(ports)}）" for nid, ports in shared.items())
            raise GraphError(f"节点 {self.nodes[gate_id].name} 的多路输入共用了上游节点：{names}。"
                             "事件驱动模式下每一路必须有各自独立的上游链，否则无法判断是哪一路被触发")
        return branches

    def branch_of(self, gate_id: str, node_id: str) -> str | None:
        """node_id 属于汇合点的哪一路输入；不属于任何一路时返回 None。"""
        for port, nodes in self.input_branches(gate_id).items():
            if node_id in nodes:
                return port
        return None

    def topological_order(self) -> list[str]:
        return self._topo(self.links)

    def validate(self) -> list[str]:
        """Return human-readable warnings (unconnected required inputs, etc.)."""
        warnings = []
        for node in self.nodes.values():
            if not node.enabled:
                continue
            linked = self.input_links(node.id)
            for p in node.inputs:
                if not p.optional and p.name not in linked:
                    warnings.append(f"{node.name}：输入 '{p.name}' 未连接")
        try:
            self.topological_order()
        except GraphError as e:
            warnings.append(str(e))
        return warnings

    def clear(self) -> None:
        self.nodes.clear()
        self.links.clear()

    # ---- persistence ----
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "links": [l.to_dict() for l in self.links],
        }

    @classmethod
    def from_dict(cls, d: dict, registry: "NodeRegistry") -> "Graph":
        """读回一条流程。端口已经不存在的连线会被丢掉，而不是让整个方案打不开。

        节点的端口会随版本变（参数改了端口数、某个输出被去掉），老方案里那根线就无处可接。
        为这个让 `Solution.load` 整个失败太重了——用户会以为方案文件坏了。丢掉那根线并写一条
        警告，其余部分照常打开；流程里缺了输入的节点在「检查流程」里本来就看得见。
        """
        for fix in MIGRATIONS:
            d = fix(d)
        g = cls(d.get("name", "main"))
        g.description = d.get("description", "")
        for nd in d.get("nodes", []):
            g.add_node(registry.node_from_dict(nd))
        for ld in d.get("links", []):
            link = Link.from_dict(ld)
            try:
                g.add_link(link.src_node, link.src_port, link.dst_node, link.dst_port)
            except GraphError as e:
                log.warning("流程 %s：连线 %s 已失效，已丢弃（%s）", g.name, link.id, e)
        return g

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, registry: "NodeRegistry") -> "Graph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), registry)
