"""Camera abstraction. Nodes never talk to a vendor SDK directly; they ask a
``Camera`` for frames so the same flow runs against a folder of test images, a
USB webcam or a GigE Vision camera."""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..core.types import Image


log = logging.getLogger("cvflow.camera")


class CameraError(Exception):
    pass


class CameraBusy(CameraError):
    """这台实体相机正被本软件里的另一个相机名开着，而这次打开说好了不去抢。"""


class ListenerConflict(CameraError):
    """两个硬触发节点守着同一台相机：一帧只能进一条流程，后来的那个不让守。"""


#: 实体相机（类型, 序列号）→ 最近打开它的 Camera。厂商 SDK 是独占打开的，同一台相机在方案里可以有
#: 几个相机名（生产流程一个、标定流程一个，曝光触发各不相同），谁要用就由谁接手（见 _own_device）
_holders: dict[tuple[str, str], "Camera"] = {}
_device_locks: dict[tuple[str, str], threading.RLock] = {}
_table_lock = threading.Lock()
#: 相机类型 → 打开相机用的锁。几台相机同时取图时（Engine._start_captures），没开着的会在各自的
#: 线程里同时去打开；厂商 SDK 的枚举 / 初始化不一定经得起几个线程同时调，所以同一类型的相机
#: 一台一台地开。只在打开时排队，开好以后取图互不影响
_open_locks: dict[str, threading.Lock] = {}


class Camera(ABC):
    kind: str = ""
    #: 厂商 SDK 独占打开：设置完全一样的几个相机名共用一个句柄（见 CameraManager.get_or_create）
    exclusive: bool = False

    def __init__(self, name: str, config: dict[str, Any] | None = None) -> None:
        self.name = name
        self.config: dict[str, Any] = dict(config or {})
        self.is_open = False
        self._frame_id = 0
        self._lock = threading.RLock()
        self.only_if_free = False            # 打开时发现别的相机名正开着这台，就报 CameraBusy，不去抢
        # 守着这台相机等硬触发的节点。记节点本身而不是 id：复制出来的流程，节点 id 可能相同
        self.listener: Any = None
        self._borrowed = False               # 是从守帧的相机手里借来的，取完这一帧要还
        self._taken_from = ""                # 最近一次打开时，同一台实体相机是从哪个相机名手里接过来的
        #: 最近一次取图是不是顺带把相机打开了：(打开用了多少毫秒, 从哪个相机名手里接过来)，没有就是 None。
        #: 硬触发时这段时间里来的信号相机收不到，取不到图时报错要说清楚是这个原因
        self.opened_in_grab: tuple[float, str] | None = None
        self._wanted = 0
        self._wanted_lock = threading.Lock()

    # ---- 同一台实体相机的交接 ----
    @contextmanager
    def _own_device(self, ident: str):
        """各后端把"打开设备"放在这里面做：先让开着同一台实体相机的那个关掉，再打开。"""
        if not ident:                        # 认不出是哪一台，没法判断是不是同一台
            yield
            return
        key = (self.kind, ident)
        with _table_lock:
            lock = _device_locks.setdefault(key, threading.RLock())
        with lock:
            self._taken_from = ""
            holder = _holders.get(key)
            if holder is not None and holder is not self and holder.is_open:
                if self.only_if_free:
                    raise CameraBusy(f"相机 {ident} 正由本软件里的相机名 {holder.name!r} 使用")
                if self.listener is not None and holder.listener is not None:
                    raise ListenerConflict(
                        f"相机 {ident} 已经由相机名 {holder.name!r} 守着等硬触发，{self.name!r} 不能同时守。"
                        f"请把其中一个节点的“来图自动运行”关掉，改由通信触发")
                borrowed = holder.listener is not None
                holder._hand_over(self.name)
                self._borrowed = borrowed
                self._taken_from = holder.name
            yield
            _holders[key] = self

    def _hand_over(self, to: str) -> None:
        """等手上这一帧取完就关掉，把实体相机让给 ``to``。"""
        with self.wanting():
            # 不能一直死等 _lock：对方可能自己关了、正拿着 _lock 排队等重新打开，那样会互相等
            while self.is_open:
                if not self._lock.acquire(timeout=0.1):
                    continue
                try:
                    if self.is_open:
                        self.close()
                        log.info("同一台相机换人用：%s 关闭，交给 %s", self.name, to)
                finally:
                    self._lock.release()

    @contextmanager
    def wanting(self):
        """声明有人等着用。守帧线程一直在取图，看到 ``wanted`` 就先让开，否则别人抢不到锁。"""
        with self._wanted_lock:
            self._wanted += 1
        try:
            yield
        finally:
            with self._wanted_lock:
                self._wanted -= 1

    @property
    def wanted(self) -> bool:
        return self._wanted > 0

    def shutdown(self, wait_s: float = 5.0) -> None:
        """别的线程正拿着这台相机（打开到一半、正在取图）时，等它做完再关。

        直接 close 会在 SDK 打开 / 取图的半路把句柄销毁：要么 SDK 卡死，要么打开的那边
        做完以后又把相机开起来、再也没人关，进程退出时句柄还开着。等不到就照样关，免得退出卡住。
        """
        with self.wanting():
            got = self._lock.acquire(timeout=wait_s)
            try:
                if not got:
                    log.warning("相机 %s：%.0f 秒内没等到正在用它的线程放手，直接关闭", self.name, wait_s)
                self.close()
            finally:
                if got:
                    self._lock.release()

    @contextmanager
    def session(self):
        """流程主动取一帧的全过程（软触发 + 取图），中途不会被别人接手；借来的用完就还。"""
        with self.wanting(), self._lock:
            try:
                yield self
            finally:
                if self._borrowed:
                    self._borrowed = False
                    self.close()

    def open_if_free(self) -> bool:
        """没人在用才打开。别的相机名正开着同一台时返回 False，等真正取图时再接手。"""
        if self.is_open:
            return True
        with self._lock:
            if self.is_open:
                return True
            self.only_if_free = True
            try:
                self.ensure_open()
                return True
            except CameraBusy as e:
                log.info("相机 %s 先不打开：%s。运行到取图时再接手", self.name, e)
                return False
            finally:
                self.only_if_free = False

    # ---- lifecycle ----
    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def _grab_raw(self, timeout_s: float) -> np.ndarray | None:
        """Return one frame (HxW or HxWx3 uint8, BGR) or None on timeout."""

    def ensure_open(self) -> None:
        """没开着就打开（同一类型的相机一台一台地开，见 ``_open_locks``）。"""
        if self.is_open:
            return
        with _table_lock:
            lock = _open_locks.setdefault(self.kind, threading.Lock())
        with lock:
            if not self.is_open:
                self.open()

    def grab(self, timeout_s: float = 2.0) -> Image | None:
        with self._lock:
            self.opened_in_grab = None
            if not self.is_open:
                # 开相机的时间算在这一次取图里（厂商 SDK 要一秒左右）。正常只有头一帧会碰上；
                # 每一帧都碰上就是相机在被反复关开，要让人看得见
                t0 = time.perf_counter()
                self.ensure_open()
                ms = (time.perf_counter() - t0) * 1000
                self.opened_in_grab = (ms, self._taken_from)
                log.info("相机 %s：这次取图时相机还没打开，先打开用了 %.0f 毫秒%s", self.name, ms,
                         f"（同一台相机，从相机名 {self._taken_from!r} 手里接过来）" if self._taken_from else "")
            data = self._grab_raw(timeout_s)
            if data is None:
                return None
            self._frame_id += 1
            if self.config.get("grayscale") and data.ndim == 3:
                import cv2
                data = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)
            return Image(data=data, frame_id=self._frame_id, timestamp=time.time(), source=self.name)

    # ---- optional feature access (exposure, gain, trigger mode ...) ----
    def set_feature(self, name: str, value: Any) -> None:  # noqa: B027
        pass

    def get_feature(self, name: str) -> Any:
        return None

    def execute_command(self, name: str) -> None:
        """执行命令型特性（UserSetLoad、TriggerSoftware 这类）；约定 value=None 即命令。"""
        self.set_feature(name, None)

    def load_user_set(self, name: str) -> None:
        """把相机 Flash 里的一组参数恢复到工作寄存器。name 形如 UserSet1 / Default。"""
        try:
            self.set_feature("UserSetSelector", name)
            self.execute_command("UserSetLoad")
        except Exception as e:
            raise CameraError(f"相机 {self.name!r}：加载用户集 {name} 失败"
                              f"（这台相机可能没有这一组，或当前正在采集）：{e}") from e

    def save_user_set(self, name: str) -> None:
        """把当前参数写进相机 Flash。Flash 擦写有寿命，只在调试确认后手动调用，别放进流程。"""
        self.set_feature("UserSetSelector", name)
        self.execute_command("UserSetSave")

    def apply_settings(self, cfg: dict[str, Any]) -> None:
        """把通用设置映射到 GenICam SFNC 特性：用户集、曝光（微秒）、增益、触发模式/源。"""
        user_set = str(cfg.get("user_set") or "keep")
        if user_set != "keep":
            # 先恢复整套，后面的曝光/增益/触发才是在它之上的覆盖
            self.load_user_set(user_set)
        exp = cfg.get("exposure_us")
        if exp not in (None, "", 0, 0.0):
            self.set_feature("ExposureAuto", "Off")
            self.set_feature("ExposureTime", float(exp))
        gain = cfg.get("gain")
        if gain not in (None, "") and float(gain) >= 0:
            self.set_feature("GainAuto", "Off")
            self.set_feature("Gain", float(gain))
        mode = cfg.get("trigger_mode", "keep")
        if mode in ("off", "software", "hardware"):
            # 触发模式 / 触发源是按 TriggerSelector 分组的，先选到「一帧」这一组再设
            self._select_frame_trigger()
        if mode == "off":
            self.set_feature("TriggerMode", "Off")
        elif mode == "software":
            self.set_feature("TriggerMode", "On")
            self.set_feature("TriggerSource", "Software")
        elif mode == "hardware":
            self.set_feature("TriggerMode", "On")
            self.set_feature("TriggerSource", str(cfg.get("trigger_source") or "Line0"))

    def _select_frame_trigger(self) -> None:  # noqa: B027
        """把 TriggerSelector 选到帧触发（FrameBurstStart / FrameStart）。

        GenICam 相机的 TriggerMode、TriggerSource 各自属于 TriggerSelector 当前选中的那一组；
        相机上次停在别的组（行触发、采集开始……）时，设的就不是出图的那个触发，那一组里也
        可能根本没有 Line0。能读出可选项的后端各自实现，读不出就保持原样。
        """

    def software_trigger(self) -> None:  # noqa: B027
        """软触发一帧（触发模式为 software 时由相机节点在取图前调用）。"""

    def test_connection(self) -> tuple[bool, str]:
        """连接测试：默认尝试打开再关闭。"""
        try:
            was_open = self.is_open
            if not was_open:
                self.open()
            if not was_open:
                self.close()
            return True, f"相机 {self.name!r}（{self.kind}）可以打开"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "open": self.is_open, "frames": self._frame_id}

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
