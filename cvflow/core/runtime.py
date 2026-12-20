"""Runtime: triggers, the per-flow worker (FlowRunner) and the Solution container.

Edit mode   -> ``FlowRunner.run_once`` executes synchronously in the caller's thread.
Run mode    -> ``FlowRunner.start`` launches a worker; ``trigger`` enqueues work coming
               from the UI, a PLC message, a timer or a camera callback.
"""
from __future__ import annotations

import enum
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import events, paths
from .engine import Engine, RunResult
from .events import EventBus
from .graph import Graph, GraphError
from .registry import NodeRegistry, registry as default_registry
from .variables import GlobalVariables

log = logging.getLogger("cvflow.runtime")


class TriggerSource(str, enum.Enum):
    MANUAL = "manual"
    COMM = "comm"
    TIMER = "timer"
    CAMERA = "camera"
    CLI = "cli"
    API = "api"


@dataclass
class Trigger:
    source: TriggerSource = TriggerSource.MANUAL
    payload: dict[str, Any] = field(default_factory=dict)
    device: str = ""
    message: str = ""
    timestamp: float = field(default_factory=time.time)
    #: 随触发一起送来的图像：采集节点 id → Image。相机硬触发时，帧是相机自己来的而不是流程去要的，
    #: 守帧线程取到后连同触发一起交给流程，采集节点直接用这一帧。不进 to_dict（图像不该进日志）。
    frames: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {"source": self.source.value, "device": self.device, "message": self.message,
                "payload": self.payload, "timestamp": self.timestamp}


@dataclass
class RunStats:
    count: int = 0
    ok: int = 0
    ng: int = 0
    error: int = 0
    total_ms: float = 0.0
    last_ms: float = 0.0
    dropped: int = 0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.count if self.count else 0.0

    def add(self, r: RunResult) -> None:
        self.count += 1
        self.total_ms += r.duration_ms
        self.last_ms = r.duration_ms
        if not r.ok:
            self.error += 1
        elif r.judgement is False:
            self.ng += 1
        else:
            self.ok += 1

    def reset(self) -> None:
        self.__init__()

    def to_dict(self) -> dict:
        return {"count": self.count, "ok": self.ok, "ng": self.ng, "error": self.error,
                "avg_ms": round(self.avg_ms, 2), "last_ms": round(self.last_ms, 2), "dropped": self.dropped}


class _Job:
    __slots__ = ("trigger", "done", "result")

    def __init__(self, trigger: Trigger) -> None:
        self.trigger = trigger
        self.done = threading.Event()
        self.result: RunResult | None = None


class FlowRunner:
    """Owns one flow and executes it, either inline or on its worker thread."""

    #: 硬触发的相机取图出错（没接上 / 掉线）后，隔多久再试
    FRAME_RETRY_S = 2.0
    #: 硬触发来的帧最多排几张队。帧很大（一张 2000 万像素彩色图约 60 MB），而且排得越长，
    #: 出结果时工件早就过去了——流程跑不过来时宁可丢帧并报出来，不让内存和延迟一起涨
    FRAME_QUEUE_MAX = 8

    def __init__(self, graph: Graph, variables: GlobalVariables | None = None,
                 bus: EventBus | None = None, max_queue: int = 64) -> None:
        self.graph = graph
        self.bus = bus if bus is not None else EventBus()
        self.variables = variables if variables is not None else GlobalVariables(self.bus)
        self.engine = Engine(graph, self.variables, self.bus)
        self.stats = RunStats()
        self.engine.on_result = self.stats.add   # counted before RUN_FINISHED reaches comm/UI
        self.max_queue = max_queue
        self._queue: queue.Queue[_Job] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._timer_thread: threading.Thread | None = None
        self._timer_interval: float | None = None
        self._timer_stop = threading.Event()
        # 事件驱动：每一路一个队列 + 一个线程（见 trigger_source 的说明）
        self._branches: dict[str, queue.Queue[_Job]] = {}
        self._branch_threads: dict[str, threading.Thread] = {}
        self._branch_lock = threading.Lock()
        self._branch_stop = threading.Event()
        self._branch_busy: dict[str, int] = {}     # 每一路还有几次触发没跑完（界面上的触发图标据此显示）
        self._active = 0                           # 正在执行的运行次数（通信层的"忙"判断用）
        self._active_lock = threading.Lock()
        # 相机硬触发：每个"来图自动运行"的采集节点一个守帧线程（见 _frame_loop）
        self._frame_threads: dict[str, threading.Thread] = {}
        self._frame_stop = threading.Event()

    @property
    def name(self) -> str:
        return self.graph.name

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_result(self) -> RunResult | None:
        return self.engine.last_result

    @property
    def busy(self) -> bool:
        """现在是不是正在执行一次运行。通信层据此判断"忙"，决定拒绝 / 丢弃 / 排队。"""
        with self._active_lock:
            return self._active > 0

    # ---- edit-mode execution ----
    def run_once(self, trigger: Trigger | None = None) -> RunResult:
        """Execute synchronously (edit mode, CLI, tests)."""
        trig = trigger or Trigger(TriggerSource.MANUAL)
        return self.engine.run(trig)

    # ---- run mode ----
    def start(self) -> list[str]:
        if self.running:
            return []
        # 编辑模式下跑过的节点已经 setup 过了：要重新加载的那些再 setup 一次，
        # 现在就加载好，出错也现在就报，不留到第一个触发
        for node in self.engine.reload_nodes():
            node._is_setup = False
        errors = self.engine.setup_nodes()
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name=f"flow-{self.name}", daemon=True)
        self._thread.start()
        self.bus.emit(events.RUNNER_STATE, flow=self.name, running=True)
        self._start_frame_listeners()          # 先于定时器：有硬触发相机时定时器要让路
        if self._timer_interval:
            self._start_timer()
        return errors

    def stop(self, timeout: float = 5.0, teardown: bool = True) -> None:
        self._stop_timer()
        self._stop_frame_listeners(timeout)    # 必须先于 teardown：相机关了之后不能还有线程在取图
        if self._thread is not None:
            self._stop.set()
        if self._branch_threads:
            self._branch_stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        with self._branch_lock:
            threads, self._branch_threads, self._branches = self._branch_threads, {}, {}
        for t in threads.values():
            t.join(timeout)
        # fail any jobs still queued
        while True:
            try:
                job = self._queue.get_nowait()
            except queue.Empty:
                break
            job.done.set()
        if teardown:
            self.engine.teardown_nodes()
        self.bus.emit(events.RUNNER_STATE, flow=self.name, running=False)

    def trigger(self, trigger: Trigger | None = None, wait: bool = False,
                timeout: float | None = None) -> RunResult | None:
        """Enqueue a run (run mode). Returns the result only when ``wait`` is True."""
        trig = trigger or Trigger(TriggerSource.MANUAL)
        if not self.running:
            log.warning("流程 %s：未启动，忽略触发", self.name)
            return None
        if self._queue.qsize() >= self.max_queue:
            self.stats.dropped += 1
            log.warning("流程 %s：队列已满 (%d)，丢弃触发", self.name, self.max_queue)
            return None
        job = _Job(trig)
        self._queue.put(job)
        if wait:
            job.done.wait(timeout)
            return job.result
        return None

    # ---- 事件驱动：单路触发 ----
    def async_gates(self) -> list[str]:
        """流程里所有"异步汇合"的节点 id（深度学习节点把 arrival 设成 async 时）。"""
        return [nid for nid, n in self.graph.nodes.items() if getattr(n, "is_async", False)]

    def branch_only(self, node_id: str) -> set[str] | None:
        """node_id 被单独触发时，这一次应该跑哪些节点。

        跑的是：本路的上游链 + 汇合点 + 汇合点的下游 + 其它与支路无关的节点（变量之类）；
        不跑的是**别的路**的节点——那些路这一轮没被触发，不该去抓图。

        "一路"有两种定义，可以同时存在，取交集：

        * **触发节点**（显式）：``触发`` 节点的 trigger 输出接到采集节点上，于是"它和它的下游"
          就是一路。这是用户在流程图上画出来的声明，所以优先。
        * **异步汇合点**（推断）：深度学习节点的到达方式设为 async 时，它每一路输入各自是一路。

        两种都不适用时返回 None，表示整条流程照常跑。
        """
        only = None
        owner = self.graph.trigger_owner(node_id)
        if owner is not None:
            only = self.graph.trigger_path(owner)
        gate_only = self._gate_branch_only(node_id, strict=only is None)
        if gate_only is not None:
            only = gate_only if only is None else (only & gate_only)
        return only

    def _gate_branch_only(self, node_id: str, strict: bool = True) -> set[str] | None:
        """按异步汇合点切分出 node_id 所在的那一路；它不属于任何汇合点时返回 None。

        ``strict=False`` 表示已经有触发节点给出答案了，这时多路共用上游（``input_branches``
        要报错的情形）只记一条警告：触发节点已经把"哪一路"说清楚了，不必再拦住这次运行。
        """
        for gate in self.async_gates():
            try:
                branches = self.graph.input_branches(gate)
            except GraphError as e:
                if strict:
                    raise
                log.warning("流程 %s：%s（已按触发节点确定这一路，继续运行）", self.name, e)
                return None
            mine = next((p for p, nodes in branches.items() if node_id in nodes), None)
            if mine is None:
                continue
            others: set[str] = set()
            for port, nodes in branches.items():
                if port != mine:
                    others |= nodes
            return set(self.graph.nodes) - others
        return None

    def trigger_source(self, node_id: str, trigger: Trigger | None = None,
                       wait: bool = False, timeout: float | None = None) -> RunResult | None:
        """只触发某一路：从 node_id 这一路跑到汇合点，在那里等别的路凑批。

        每一路有自己的工作线程，原因有两个：
          * 汇合点会**阻塞**等待其它路，如果所有路挤在一个队列里，先到的那条占着唯一的线程、
            后到的那条永远进不来，窗口必然空等到期——死锁；
          * 一路相机的两次触发天然应该排队（不会出现同一路的两帧挤进同一批）。
        """
        trig = trigger or Trigger(TriggerSource.MANUAL)
        only = self.branch_only(node_id)
        if only is None:
            # 没有异步汇合点：退回"整条流程跑一次"。运行模式进队列，编辑模式直接同步跑
            if self.running:
                return self.trigger(trig, wait=wait, timeout=timeout)
            return self.run_once(trig)
        job = _Job(trig)
        q = self._branch_queue(node_id)
        with self._branch_lock:
            self._branch_busy[node_id] = self._branch_busy.get(node_id, 0) + 1
        q.put(job)
        if wait:
            job.done.wait(timeout)
            return job.result
        return None

    def branch_busy(self, node_id: str) -> bool:
        """这一路是不是正有一次触发没跑完。界面上的触发图标用它决定画"正在触发"。"""
        with self._branch_lock:
            return self._branch_busy.get(node_id, 0) > 0

    def branch_pending(self, node_id: str) -> int:
        """这一路还有几次触发在排队（已经入队、还没开始跑）。

        忙时策略按**这一路**判断：别的路正忙不该让这一路的触发被拒——各路本来就是独立的。
        """
        with self._branch_lock:
            q = self._branches.get(node_id)
            return q.qsize() if q is not None else 0

    def _branch_queue(self, node_id: str) -> "queue.Queue[_Job]":
        """取（或建）某一路的工作队列与线程。"""
        with self._branch_lock:
            q = self._branches.get(node_id)
            if q is None:
                self._branch_stop.clear()      # 之前 stop() 过也能再用（编辑模式下反复点触发）
                q = self._branches[node_id] = queue.Queue()
                name = self.graph.nodes[node_id].name if node_id in self.graph.nodes else node_id
                t = threading.Thread(target=self._branch_worker, args=(node_id, q),
                                     name=f"branch-{self.name}-{name}", daemon=True)
                self._branch_threads[node_id] = t
                t.start()
            return q

    def _branch_worker(self, node_id: str, q: "queue.Queue[_Job]") -> None:
        while not self._branch_stop.is_set():
            try:
                job = q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                only = self.branch_only(node_id)
                job.result = self.engine.run(job.trigger, only=only)
            except Exception:                  # 引擎本身已经隔离了节点异常，这里是兜底
                log.exception("流程 %s：支路 %s 运行异常", self.name, node_id)
            finally:
                with self._branch_lock:
                    self._branch_busy[node_id] = max(0, self._branch_busy.get(node_id, 1) - 1)
                job.done.set()

    # ---- 相机硬触发：来一帧跑一次 ----
    def frame_listeners(self) -> list[str]:
        """正在守帧的采集节点 id。"""
        return [nid for nid, t in self._frame_threads.items() if t.is_alive()]

    def _start_frame_listeners(self) -> None:
        self._frame_stop.clear()
        for nid, node in self.graph.nodes.items():
            driven = getattr(node, "frame_driven", None)
            if not callable(driven) or not driven():
                continue
            t = threading.Thread(target=self._frame_loop, args=(nid,),
                                 name=f"frames-{self.name}-{node.name}", daemon=True)
            self._frame_threads[nid] = t
            self._notify_frame_listening(node, True)
            t.start()
            log.info("流程 %s：%s 是硬触发，开始等相机来图，来一帧跑一次", self.name, node.name)

    def _stop_frame_listeners(self, timeout: float = 5.0) -> None:
        self._frame_stop.set()
        threads, self._frame_threads = self._frame_threads, {}
        for nid, t in threads.items():
            t.join(timeout)
            if nid in self.graph.nodes:
                self._notify_frame_listening(self.graph.nodes[nid], False)

    @staticmethod
    def _notify_frame_listening(node, on: bool) -> None:
        """告诉采集节点守帧线程开没开着：开着的时候相机只由守帧线程取图。"""
        notify = getattr(node, "set_frame_listening", None)
        if callable(notify):
            notify(on)

    def _frame_loop(self, node_id: str) -> None:
        """守着一台硬触发的相机：外部信号一来、相机出一帧，就带着这一帧触发它所在的那一路。

        硬触发的节拍在相机那一头（传感器 / PLC 的脉冲），流程这边没有任何事件可等——以前只能
        开"连续运行"去撞：每次运行在采集节点上干等一个超时，信号没来就报"没有取到图像"，
        现场看上去就是"硬触发连不上"。这里把方向反过来：相机来图 → 触发流程。
        """
        node = self.graph.nodes[node_id]
        last_error = ""
        dropped, warned_at = 0, 0.0
        while not self._frame_stop.is_set():
            try:
                img = node.wait_frame(0.2)
            except Exception as e:             # 相机没开起来 / 掉线：隔一会儿再试，接回来能自己恢复
                msg = str(e)
                if msg != last_error:          # 同一个原因只报一次，不刷屏
                    last_error = msg
                    log.warning("流程 %s：%s 等硬触发图像时出错，稍后重试：%s", self.name, node.name, msg)
                self._frame_stop.wait(self.FRAME_RETRY_S)
                continue
            if last_error:
                log.info("流程 %s：%s 恢复取图", self.name, node.name)
                last_error = ""
            if img is None:
                continue
            if max(self.branch_pending(node_id), self._queue.qsize()) >= self.FRAME_QUEUE_MAX:
                self.stats.dropped += 1
                dropped += 1
                if time.monotonic() - warned_at >= 5.0:      # 高帧率下每帧报一条会刷屏
                    log.warning("流程 %s：%s 来图比流程跑得快，已有 %d 帧在排队，丢弃了 %d 帧",
                                self.name, node.name, self.FRAME_QUEUE_MAX, dropped)
                    dropped, warned_at = 0, time.monotonic()
                continue
            try:
                self.trigger_source(node_id, Trigger(TriggerSource.CAMERA, device=node.name,
                                                     frames={node_id: img}))
            except Exception:
                log.exception("流程 %s：%s 来图后触发流程失败", self.name, node.name)

    def set_continuous(self, interval_s: float | None) -> None:
        """Fire TIMER triggers every ``interval_s`` seconds while running (None/0 disables)."""
        self._timer_interval = interval_s if interval_s and interval_s > 0 else None
        self._stop_timer()
        if self._timer_interval and self.running:
            self._start_timer()

    @property
    def continuous(self) -> bool:
        return self._timer_thread is not None and self._timer_thread.is_alive()

    def pending(self) -> int:
        return self._queue.qsize()

    # ---- internals ----
    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            with self._active_lock:
                self._active += 1
            try:
                job.result = self.engine.run(job.trigger)
            except Exception:  # the engine already isolates node errors; this is a safety net
                log.exception("流程 %s：引擎异常", self.name)
            finally:
                with self._active_lock:
                    self._active -= 1
                job.done.set()

    def _start_timer(self) -> None:
        self._timer_stop.clear()
        self._timer_thread = threading.Thread(target=self._timer_loop, name=f"timer-{self.name}", daemon=True)
        self._timer_thread.start()

    def _stop_timer(self) -> None:
        if self._timer_thread is not None:
            self._timer_stop.set()
            self._timer_thread.join(2.0)
            self._timer_thread = None

    def _timer_loop(self) -> None:
        interval = self._timer_interval or 1.0
        told = False
        while not self._timer_stop.is_set() and not self._stop.is_set():
            if self._frame_threads:
                # 流程里有硬触发相机在守帧：节拍由相机来图决定。定时再去跑只会在相机节点上
                # 干等到超时、报"没有取到图像"，所以这里让路
                if not told:
                    told = True
                    log.info("流程 %s：有硬触发相机在等来图，“连续运行”不再定时触发", self.name)
            elif self._queue.empty():  # never let timer triggers pile up
                self.trigger(Trigger(TriggerSource.TIMER))
            self._timer_stop.wait(interval)


class Solution:
    """Everything a deployment needs: flows, variables, communication config, plugins."""

    FORMAT_VERSION = 1

    def __init__(self, name: str = "solution", bus: EventBus | None = None) -> None:
        self.name = name
        self.bus = bus if bus is not None else EventBus()
        self.variables = GlobalVariables(self.bus)
        self.flows: dict[str, Graph] = {}
        self.comm_config: dict[str, Any] = {"devices": [], "receive_rules": [], "send_rules": []}
        self.plugin_dirs: list[str] = []
        self.path: Path | None = None

    def add_flow(self, graph: Graph | None = None, name: str | None = None) -> Graph:
        g = graph or Graph(name or "main")
        if name:
            g.name = name
        base, i = g.name, 2
        while g.name in self.flows:
            g.name = f"{base}_{i}"
            i += 1
        self.flows[g.name] = g
        return g

    def remove_flow(self, name: str) -> None:
        self.flows.pop(name, None)

    def rename_flow(self, old: str, new: str) -> None:
        if new in self.flows or old not in self.flows:
            raise ValueError(f"无法把流程 {old!r} 重命名为 {new!r}")
        g = self.flows.pop(old)
        g.name = new
        self.flows[new] = g

    def to_dict(self) -> dict:
        return {
            "format": self.FORMAT_VERSION,
            "name": self.name,
            "plugin_dirs": list(self.plugin_dirs),
            "variables": self.variables.to_dict(),
            "comm": self.comm_config,
            "flows": [g.to_dict() for g in self.flows.values()],
        }

    @classmethod
    def from_dict(cls, d: dict, reg: NodeRegistry | None = None, bus: EventBus | None = None,
                  base_dir: Path | None = None, load_plugins: bool = True) -> "Solution":
        """``load_plugins=False``：不加载方案里记的插件文件夹（界面里插件由软件自己管，见主窗口）。"""
        reg = reg or default_registry
        reg.load_builtins()
        sol = cls(d.get("name", "solution"), bus)
        sol.plugin_dirs = list(d.get("plugin_dirs", []))
        if load_plugins:
            for p in sol.plugin_dir_paths(base_dir):
                reg.load_plugin_dir(p)
        sol.variables.from_dict(d.get("variables", {}))
        sol.comm_config = d.get("comm") or {"devices": [], "receive_rules": [], "send_rules": []}
        for gd in d.get("flows", []):
            sol.add_flow(Graph.from_dict(gd, reg))
        return sol

    def plugin_dir_paths(self, base_dir: Path | None = None) -> list[Path]:
        """``plugin_dirs`` 换成路径，相对路径按 ``base_dir``（方案所在的文件夹）展开。"""
        out = []
        for pdir in self.plugin_dirs:
            p = Path(pdir)
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            out.append(p)
        return out

    def rebase(self, new_dir: Path) -> None:
        """Rewrite relative file/dir parameters so they stay valid when the solution moves to ``new_dir``."""
        old = paths.base_dir()
        new_dir = Path(new_dir).resolve()
        if old == new_dir:
            return
        for g in self.flows.values():
            for node in g.nodes.values():
                for p in node.params:
                    v = node.values.get(p.name)
                    if p.kind in ("file", "dir") and v and not Path(str(v)).is_absolute():
                        node.values[p.name] = paths.make_relative((old / str(v)).resolve(), new_dir)
        self.plugin_dirs = [paths.make_relative((old / d).resolve(), new_dir) if not Path(d).is_absolute() else d
                            for d in self.plugin_dirs]

    def note_plugin_dirs(self, reg: NodeRegistry | None = None) -> None:
        """方案里用到的插件节点，它们所在的文件夹都记进 ``plugin_dirs``。

        插件一旦加载就对整个软件生效（节点注册表是全局的），方案自己并没有加载过哪个文件夹。
        存盘前把用到的补上，命令行跑方案时靠它找到插件。界面里不读它：插件加载与否只由软件自己的名单决定。
        """
        reg = reg or default_registry
        base = paths.base_dir()
        known = {(Path(d) if Path(d).is_absolute() else base / d).resolve() for d in self.plugin_dirs}
        for g in self.flows.values():
            for node in g.nodes.values():
                src = reg.source_of(node.type_id)
                if not src or src == "builtin":
                    continue
                folder = Path(src).resolve().parent
                if folder not in known:
                    known.add(folder)
                    self.plugin_dirs.append(str(folder))

    def save(self, path: str | Path) -> None:
        path = Path(path).resolve()
        self.note_plugin_dirs()
        self.rebase(path.parent)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        self.path = path
        paths.set_base_dir(path.parent)

    @classmethod
    def load(cls, path: str | Path, reg: NodeRegistry | None = None, bus: EventBus | None = None,
             load_plugins: bool = True) -> "Solution":
        path = Path(path).resolve()
        paths.set_base_dir(path.parent)
        sol = cls.from_dict(json.loads(path.read_text(encoding="utf-8")), reg, bus, base_dir=path.parent,
                            load_plugins=load_plugins)
        sol.path = path
        return sol
