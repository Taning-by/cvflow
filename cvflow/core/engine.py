"""Synchronous DAG executor.

One ``Engine.run`` call executes a flow once for one trigger: nodes are visited
in topological order, each node's outputs are cached in the ``RunContext`` and
handed to its successors. Failures are isolated: a node that raises is marked
ERROR, its dependants are SKIPPED, and every other branch keeps running.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import events
from .events import EventBus
from .graph import Graph, GraphError
from .node import Node, NodeStatus
from .types import Image, Overlay, to_jsonable
from .variables import GlobalVariables

log = logging.getLogger("cvflow.engine")


def _is_ours(e: BaseException) -> bool:
    """cvflow 自己抛的错误（NodeError / CameraError / CommError…）消息是写给人看的。
    其余的（TypeError、AttributeError 之类）说明代码或环境出了意外，没有栈就无从查起。"""
    return type(e).__module__.startswith("cvflow")


def _describe(e: BaseException) -> str:
    """一行错误摘要：自家错误只要消息，其余带上类型名；起因没被消息包含时再串一层。"""
    head = str(e) or type(e).__name__
    if not _is_ours(e):
        head = f"{type(e).__name__}: {head}"
    cause = e.__cause__ or (None if e.__suppress_context__ else e.__context__)   # raise … from None 表示起因不必再提
    if cause is not None:
        tail = str(cause) or type(cause).__name__
        if tail and tail not in head:
            return f"{head}　←　起因 {type(cause).__name__}: {tail}"
    return head


def _details(e: BaseException) -> str:
    """异常自带的补充说明（例如脚本节点只含脚本自身代码的堆栈），日志里接在摘要下一行。"""
    details = getattr(e, "details", "")
    return f"\n{details}" if isinstance(details, str) and details else ""


@dataclass
class NodeResult:
    node_id: str
    node_name: str
    status: NodeStatus
    outputs: dict[str, Any] = field(default_factory=dict)
    time_ms: float = 0.0
    error: str = ""
    overlays: list[Overlay] = field(default_factory=list)
    #: 叠加层所在坐标系的原点：节点是在送进它的那张图上画的，这张图若是裁剪过的小图，
    #: 它在原始帧里的位置就是这个（见 ``Image.origin``）。把几个节点的叠加层合到同一张图上
    #: 显示（「全部叠加层」、渲染节点）时按它平移，裁剪前后两张图上画的东西才对得齐。
    origin: tuple[int, int] = (0, 0)
    #: 这个节点这一次是几点跑完的（``time.time()``）。界面上和耗时写在一起，一眼看出它刚才到底跑没跑。
    #: 跑了的是跑完的时刻；禁用、跳过的节点没有执行，记的是轮到它的时刻
    finished_at: float = field(default_factory=time.time)


def frame_origin(*groups) -> tuple[int, int]:
    """几组值里第一张图像的原点：先看输入（按端口顺序），没有图像输入再看输出。"""
    for values in groups:
        for v in values:
            if isinstance(v, Image):
                return v.origin
    return (0, 0)


def align_overlays(results, img: Image | None) -> list[Overlay]:
    """把这次运行里所有节点的叠加层搬到 ``img`` 的坐标系里（它们各自画在自己输入图的坐标里）。"""
    bx, by = img.origin if img is not None else (0, 0)
    return [ov.translated(r.origin[0] - bx, r.origin[1] - by) for r in results for ov in r.overlays]


@dataclass
class RunResult:
    run_id: int
    flow: str
    trigger: Any = None
    started: float = 0.0
    duration_ms: float = 0.0
    ok: bool = True                     # False if any node raised
    judgement: bool | None = None       # AND of all ctx.judge() calls; None if none made
    node_results: dict[str, NodeResult] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)   # values published via ctx.publish
    variables: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    @property
    def status_text(self) -> str:
        if not self.ok:
            return "ERROR"
        if self.judgement is False:
            return "NG"
        return "OK"

    @property
    def passed(self) -> bool:
        return self.ok and self.judgement is not False

    def node(self, name_or_id: str) -> NodeResult | None:
        r = self.node_results.get(name_or_id)
        if r is not None:
            return r
        return next((r for r in self.node_results.values() if r.node_name == name_or_id), None)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id, "flow": self.flow, "status": self.status_text,
            "ok": self.ok, "judgement": self.judgement, "duration_ms": round(self.duration_ms, 3),
            "error": self.error, "outputs": to_jsonable(self.outputs),
            "nodes": {r.node_name: {"status": r.status.value, "time_ms": round(r.time_ms, 3),
                                    "error": r.error, "outputs": to_jsonable(r.outputs)}
                      for r in self.node_results.values()},
        }


class Capture:
    """一个节点在运行开始时提前取的数据（相机的一帧），或者取的时候出的错。"""

    def __init__(self) -> None:
        self._done = threading.Event()
        self._value: Any = None
        self._error: BaseException | None = None

    def set(self, value: Any = None, error: BaseException | None = None) -> None:
        self._value, self._error = value, error
        self._done.set()

    def result(self) -> Any:
        """等它取完，返回取到的数据；取的时候出了错就在这里原样抛出，和节点自己去取时一样。"""
        self._done.wait()
        if self._error is not None:
            raise self._error
        return self._value


class RunContext:
    """Per-run scratch space handed to every node's ``process``."""

    def __init__(self, run_id: int, graph: Graph, variables: GlobalVariables,
                 trigger: Any, bus: EventBus | None) -> None:
        self.run_id = run_id
        self.graph = graph
        self.variables = variables
        self.trigger = trigger
        self.bus = bus
        #: 节点 id → 运行开始时就同时去取的数据（见 ``Engine._start_captures``）
        self.captures: dict[str, Capture] = {}
        self.results: dict[str, NodeResult] = {}
        self.outputs: dict[str, Any] = {}
        self.judgement: bool | None = None
        self.judge_reasons: list[str] = []
        self._current: Node | None = None
        self._overlays: list[Overlay] = []
        self._overlay_group = ""
        self._cancel = threading.Event()

    # ---- used by nodes ----
    @property
    def node(self) -> Node | None:
        return self._current

    @property
    def payload(self) -> dict:
        return getattr(self.trigger, "payload", None) or {}

    def judge(self, ok: bool, reason: str = "") -> None:
        """Combine a pass/fail decision into the run's judgement (AND)."""
        self.judgement = bool(ok) if self.judgement is None else (self.judgement and bool(ok))
        if not ok and reason:
            self.judge_reasons.append(reason)

    def publish(self, name: str, value: Any) -> None:
        """Expose a named result for communication templates and the result panel."""
        self.outputs[name] = value

    def add_overlay(self, overlay: Overlay) -> None:
        if self._overlay_group and not overlay.group:
            overlay.group = self._overlay_group
        self._overlays.append(overlay)

    @contextlib.contextmanager
    def overlay_group(self, name: str):
        """在这个作用域里产生的叠加层都会标记为属于 ``name`` 这一路输入。"""
        prev = self._overlay_group
        self._overlay_group = name
        try:
            yield
        finally:
            self._overlay_group = prev

    def get_output(self, node_id_or_name: str, port: str) -> Any:
        r = self.results.get(node_id_or_name)
        if r is None:
            r = next((x for x in self.results.values() if x.node_name == node_id_or_name), None)
        return None if r is None else r.outputs.get(port)

    def log(self, message: str, level: str = "info") -> None:
        name = self._current.name if self._current else "flow"
        getattr(log, level, log.info)("[%s] %s", name, message)
        if self.bus is not None:
            self.bus.emit(events.LOG, level=level, message=f"[{name}] {message}")

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ---- used by the engine ----
    def _begin(self, node: Node) -> None:
        self._current = node
        self._overlays = []
        self._overlay_group = ""

    def _end(self) -> list[Overlay]:
        ov, self._overlays, self._current = self._overlays, [], None
        return ov


class Engine:
    def __init__(self, graph: Graph, variables: GlobalVariables | None = None,
                 bus: EventBus | None = None) -> None:
        self.graph = graph
        self.variables = variables if variables is not None else GlobalVariables(bus)
        self.bus = bus
        self.last_result: RunResult | None = None
        # called with the finished RunResult before RUN_FINISHED is emitted, so that
        # bookkeeping (run statistics) is consistent by the time subscribers react
        self.on_result: Callable[[RunResult], None] | None = None
        self._run_counter = 0
        self._lock = threading.Lock()
        self._counter_lock = threading.Lock()    # 支路运行不拿 _lock，但 run_id 还得各不相同

    # ---- lifecycle ----
    def setup_nodes(self) -> list[str]:
        """Call ``setup`` on nodes not yet set up. Returns error messages (never raises)."""
        errors = []
        for node in self.graph.nodes.values():
            if node._is_setup:
                continue
            try:
                node.setup()
                node._is_setup = True
            except Exception as e:
                msg = f"[{node.name}] 初始化失败：{_describe(e)}"
                node.last_error = msg
                node.status = NodeStatus.ERROR
                errors.append(msg)
                log.error("%s%s", msg, _details(e), exc_info=not _is_ours(e))
        return errors

    def reload_nodes(self, only: set[str] | None = None) -> list[Node]:
        """让节点把一次性加载的东西（脚本里读的标定文件之类）重新加载一遍，返回涉及到的节点。

        只是作废旧的，真正加载在随后的 ``setup`` / ``process`` 里。``only`` 给定时只管这些节点。
        连续触发不该调它：每来一个触发都重新读一遍文件会拖慢节拍。
        """
        nodes = [n for nid, n in self.graph.nodes.items()
                 if (only is None or nid in only) and n.enabled and type(n).reload is not Node.reload]
        for node in nodes:
            node.reload()
        return nodes

    def teardown_nodes(self) -> None:
        for node in self.graph.nodes.values():
            if node._is_setup:
                try:
                    node.teardown()
                except Exception:
                    log.exception("%s: teardown failed", node.name)
                node._is_setup = False

    # ---- execution ----
    def run(self, trigger: Any = None, run_id: int | None = None,
            only: set[str] | None = None) -> RunResult:
        """执行一次。``only`` 给定时只跑这些节点（事件驱动的支路运行）。

        整条流程的运行互斥（节点带实例状态，两次完整运行同时跑会互相踩）。支路运行**不互斥**：
        事件驱动的多条支路本来就要并发，否则先到的那条在汇合点等待时，后到的那条根本进不来，
        等待窗口永远凑不满。各支路的节点集合由 ``Graph.input_branches`` 保证互不相交，
        共享的只有汇合点本身（它内部用批处理队列同步）和汇合点的下游（只由领队那一条支路执行）。
        """
        if only is not None:
            return self._run(trigger, run_id, only)
        with self._lock:  # one run at a time per flow; nodes keep per-instance state
            return self._run(trigger, run_id, None)

    def _run(self, trigger: Any, run_id: int | None, only: set[str] | None = None) -> RunResult:
        with self._counter_lock:
            self._run_counter += 1
            rid = run_id if run_id is not None else self._run_counter
        started = time.time()
        t_run = time.perf_counter()
        result = RunResult(run_id=rid, flow=self.graph.name, trigger=trigger, started=started)
        ctx = RunContext(rid, self.graph, self.variables, trigger, self.bus)
        self._emit(events.RUN_STARTED, run_id=rid, flow=self.graph.name)

        try:
            order = self.graph.topological_order()
        except GraphError as e:
            result.ok = False
            result.error = str(e)
            result.duration_ms = (time.perf_counter() - t_run) * 1000
            self._finish(result)
            return result

        self.setup_nodes()

        if only is not None:
            order = [nid for nid in order if nid in only]

        capture_threads = self._start_captures(order, ctx, only)
        try:
            self._run_nodes(order, ctx, result, only)
        finally:
            # 运行中途取消了，提前去取的那几台也要等它们取完，免得和下一次运行抢相机
            for t in capture_threads:
                t.join()

        result.node_results = ctx.results
        result.outputs = ctx.outputs
        result.judgement = ctx.judgement
        if ctx.judge_reasons and not result.error:
            result.error = "; ".join(ctx.judge_reasons)
        result.variables = self.variables.snapshot()
        result.duration_ms = (time.perf_counter() - t_run) * 1000
        self._finish(result)
        return result

    # ---- 多台相机同时取图 ----
    def _start_captures(self, order: list[str], ctx: RunContext,
                        only: set[str] | None) -> list[threading.Thread]:
        """这一次要跑的相机节点，在运行一开始就各开一个线程同时去取图。

        节点按拓扑顺序一个一个跑，以前一条流程里有几台相机，就是一台取完才轮到下一台，
        取图时间是几台加起来的，软触发的几台拍下来的时刻也不一样。现在先让它们同时去取，
        跑到相机节点时直接拿取好的那一帧，后面的节点照旧按顺序跑。

        只有不依赖流程里任何结果的相机才提前取：触发输入不接，或者接的是「触发」节点。
        接了别的节点（比如条件判断）的，要等上游跑完才知道该不该取，仍在原来的位置自己取。
        同一台相机（同一个相机名，或者同一个类型和来源）的几个节点放在一个线程里按原来的顺序取，
        谁先拿到哪一帧和以前一样。能同时取的不到两组时什么都不做，单相机流程完全照旧。
        """
        ahead = [nid for nid in order if self._can_capture_ahead(self.graph.nodes[nid], ctx, only)]
        if len(ahead) < 2:
            return []
        groups = self._capture_groups(ahead)
        if len(groups) < 2:
            return []
        threads = []
        for group in groups:
            caps = [(self.graph.nodes[nid], Capture()) for nid in group]
            for node, cap in caps:
                ctx.captures[node.id] = cap
            t = threading.Thread(target=self._capture_group, args=(caps, ctx), daemon=True,
                                 name=f"capture-{self.graph.name}-{caps[0][0].name}")
            threads.append(t)
        for t in threads:
            t.start()
        return threads

    def _can_capture_ahead(self, node: Node, ctx: RunContext, only: set[str] | None) -> bool:
        wants = getattr(node, "capture_ahead", None)
        if not node.enabled or not callable(wants) or not wants(ctx):
            return False
        for link in self.graph.input_links(node.id).values():
            if only is not None and link.src_node not in only:
                continue                     # 支路运行：没跑的那一路当作没接
            up = self.graph.nodes.get(link.src_node)
            if up is None or not up.enabled or not up.is_trigger_entry or self.graph.input_links(up.id):
                return False
        return True

    def _capture_groups(self, ahead: list[str]) -> list[list[str]]:
        """按 ``capture_keys`` 把指着同一台相机的节点归成一组，组内保持拓扑顺序。"""
        group_of: dict[Any, int] = {}
        groups: list[list[str]] = []
        for nid in ahead:
            keys = list(self.graph.nodes[nid].capture_keys())
            hit = sorted({group_of[k] for k in keys if k in group_of})
            if not hit:
                gi = len(groups)
                groups.append([])
            else:
                gi = hit[0]
                for other in hit[1:]:        # 这个节点把两组连到了一起：并成一组
                    groups[gi] += groups[other]
                    for k, v in list(group_of.items()):
                        if v == other:
                            group_of[k] = gi
                    groups[other] = []
            groups[gi].append(nid)
            for k in keys:
                group_of[k] = gi
        pos = {nid: i for i, nid in enumerate(ahead)}
        return [sorted(g, key=pos.__getitem__) for g in groups if g]

    @staticmethod
    def _capture_group(caps: list[tuple[Node, Capture]], ctx: RunContext) -> None:
        for node, cap in caps:
            try:
                cap.set(node.capture(ctx))
            except Exception as e:           # 留给节点自己的 process 抛出，报错和以前一样
                cap.set(error=e)

    def _run_nodes(self, order: list[str], ctx: RunContext, result: RunResult,
                   only: set[str] | None) -> None:
        rid = ctx.run_id
        for nid in order:
            node = self.graph.nodes[nid]
            nres = NodeResult(node_id=nid, node_name=node.name, status=NodeStatus.SKIPPED)

            if not node.enabled:
                nres.error = "已禁用"
            else:
                inputs, skip_reason = self._gather_inputs(node, ctx, only)
                if skip_reason:
                    nres.error = skip_reason
                else:
                    node.status = NodeStatus.RUNNING
                    self._exec_node(node, ctx, inputs, nres)
                    if nres.status == NodeStatus.ERROR:
                        result.ok = False

            node.status = nres.status
            node.last_error = nres.error if nres.status in (NodeStatus.ERROR, NodeStatus.SKIPPED) else ""
            node.last_time_ms = nres.time_ms
            ctx.results[nid] = nres
            self._emit(events.NODE_FINISHED, run_id=rid, flow=self.graph.name, node_id=nid,
                       status=nres.status, time_ms=nres.time_ms, error=nres.error)
            if ctx.cancelled:
                result.error = "已取消"
                break

    def _exec_node(self, node: Node, ctx: RunContext, inputs: dict[str, Any], nres: NodeResult) -> None:
        """执行一个节点的 ``process``，把状态、输出、耗时、叠加层填进 ``nres``（异常不外抛）。"""
        ctx._begin(node)
        nres.origin = frame_origin(inputs.values())
        t0 = time.perf_counter()
        try:
            out = node.process(ctx, inputs)
            if out is None:
                out = {}
            if not isinstance(out, dict):
                raise TypeError(f"process() 必须返回 dict，实际返回 {type(out).__name__}")
            if "__skip__" in out:          # node asked to skip its dependants (e.g. Gate)
                nres.status = NodeStatus.SKIPPED
                nres.error = str(out.get("__skip__") or "已跳过")
                out = {}
            else:
                nres.status = NodeStatus.OK
                for port in node.outputs:          # 未返回的声明输出补 None，保证下游语义稳定
                    out.setdefault(port.name, None)
            nres.outputs = out
            nres.origin = frame_origin(inputs.values(), out.values())
            if nres.status == NodeStatus.OK and node.is_judge and "ok" in out:
                ok = bool(out["ok"])
                ctx.judge(ok, out.get("reason", "") or f"{node.name} NG")
                if not ok:
                    nres.status = NodeStatus.NG
        except Exception as e:
            nres.status = NodeStatus.ERROR
            nres.error = _describe(e)
            log.error("[%s] %s%s", node.name, nres.error, _details(e), exc_info=not _is_ours(e))
        nres.time_ms = (time.perf_counter() - t0) * 1000
        nres.finished_at = time.time()
        nres.overlays = ctx._end()

    def run_node(self, node_id: str, previous: RunResult | None, trigger: Any = None) -> NodeResult:
        """只跑一个节点，输入取自 ``previous``（上一次运行）里上游节点的输出。

        脚本"试运行"用：改完代码不必重新触发相机、跑整条流程，拿上一帧的输入单独重跑这一个节点。
        不发事件、不改 ``last_result``、不碰下游，节点的界面状态也不动——只是看看它这次会算出什么。
        脚本会从头执行一遍（重新读文件），不沿用上一次加载的结果。
        节点自己的副作用（``state``、写全局变量）照常发生。
        """
        node = self.graph.nodes[node_id]
        nres = NodeResult(node_id=node_id, node_name=node.name, status=NodeStatus.SKIPPED)
        with self._lock:
            ctx = RunContext(0, self.graph, self.variables, trigger, None)
            if previous is not None:
                ctx.results = dict(previous.node_results)
            self.reload_nodes({node_id})
            if not node._is_setup:
                try:
                    node.setup()
                    node._is_setup = True
                except Exception as e:
                    nres.status = NodeStatus.ERROR
                    nres.error = f"初始化失败：{_describe(e)}"
                    log.error("[%s] %s%s", node.name, nres.error, _details(e), exc_info=not _is_ours(e))
                    return nres
            inputs, skip_reason = self._gather_inputs(node, ctx)
            if skip_reason:
                nres.error = skip_reason
                return nres
            self._exec_node(node, ctx, inputs, nres)
        return nres

    def _gather_inputs(self, node: Node, ctx: RunContext,
                       only: set[str] | None = None) -> tuple[dict[str, Any], str]:
        inputs: dict[str, Any] = {}
        links = self.graph.input_links(node.id)
        for port in node.inputs:
            link = links.get(port.name)
            if link is not None and only is not None and link.src_node not in only:
                # 支路运行：别的支路这次没跑，这一路就当没有图像（汇合点的输入都是可选的）
                link = None
            if link is None:
                if not port.optional:
                    return {}, f"输入 '{port.name}' 未连接"
                inputs[port.name] = None
                continue
            up = ctx.results.get(link.src_node)
            if up is None or up.status in (NodeStatus.ERROR, NodeStatus.SKIPPED):
                # a *linked* upstream that did not produce outputs always skips this node,
                # whether or not the port is optional (optional only means "may stay unlinked")
                up_name = self.graph.nodes[link.src_node].name if link.src_node in self.graph.nodes else link.src_node
                state = {"error": "出错", "skipped": "已跳过"}.get(up.status.value, up.status.value) if up else "无结果"
                return {}, f"上游 '{up_name}' {state}"
            inputs[port.name] = up.outputs.get(link.src_port)
        return inputs, ""

    def _finish(self, result: RunResult) -> None:
        self.last_result = result
        if self.on_result is not None:
            try:
                self.on_result(result)
            except Exception:
                log.exception("on_result 回调失败")
        self._emit(events.RUN_FINISHED, result=result)

    def _emit(self, event: str, **payload: Any) -> None:
        if self.bus is not None:
            self.bus.emit(event, **payload)
