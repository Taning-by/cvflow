"""Named camera instances shared between nodes and flows."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from .base import Camera, CameraError
from .folder import FolderCamera
from .genicam_cam import GenICamCamera
from .hik_cam import HikCamera
from .mindvision_cam import MindVisionCamera
from .opencv_cam import OpenCVCamera

log = logging.getLogger("cvflow.camera")

CAMERA_KINDS: dict[str, type[Camera]] = {
    FolderCamera.kind: FolderCamera,
    OpenCVCamera.kind: OpenCVCamera,
    GenICamCamera.kind: GenICamCamera,
    HikCamera.kind: HikCamera,
    MindVisionCamera.kind: MindVisionCamera,
}


def enumerate_cameras(timeout: float = 1.0, cti: str | None = None, targets: list[str] | None = None) -> list:
    """像 VisionMaster 一样搜索相机：GVCP 广播发现 + 海康 MVS / 迈德威视枚举 + GenICam 枚举，
    按序列号/MAC 合并。"""
    from . import discovery
    found: dict[str, Any] = {}

    def add(dev, prefer: bool) -> None:
        key = dev.serial or dev.mac or dev.ip or f"{dev.source}:{dev.extra.get('index')}"
        if key in found and not prefer:
            old = found[key]
            for f in ("ip", "mac", "subnet", "gateway", "manufacturer", "model", "version", "user_name"):
                if not getattr(old, f) and getattr(dev, f):
                    setattr(old, f, getattr(dev, f))
            old.extra.setdefault("sources", []).append(dev.source)
            return
        dev.extra.setdefault("sources", [dev.source])
        found[key] = dev

    try:
        for d in discovery.discover(timeout, targets=targets):
            add(d, prefer=False)
    except Exception as e:
        log.warning("GVCP 搜索失败：%s", e)
    try:
        from .hik_cam import enumerate_hik, sdk_available
        if sdk_available():
            for d in enumerate_hik():
                add(d, prefer=True)
    except Exception as e:
        log.warning("MVS 枚举失败：%s", e)
    try:
        from .mindvision_cam import enumerate_mindvision, sdk_available as mv_available
        if mv_available():
            for d in enumerate_mindvision():
                add(d, prefer=True)
    except Exception as e:
        log.warning("迈德威视枚举失败：%s", e)
    if cti:
        try:
            from .genicam_cam import enumerate_genicam
            for d in enumerate_genicam(cti):
                add(d, prefer=False)
        except Exception as e:
            log.warning("GenICam 枚举失败：%s", e)
    return sorted(found.values(), key=lambda d: (d.ip or "~", d.serial))


def test_camera(kind: str, source: str, config: dict[str, Any] | None = None) -> tuple[bool, str]:
    """连接测试。GigE 相机先走 GVCP 读寄存器，再按 kind 尝试用 SDK 打开。"""
    from . import discovery
    msgs = []
    if kind in ("hik", "genicam") and source and source.count(".") == 3:
        ok, msg = discovery.test_connection(source)
        msgs.append(msg)
        if not ok:
            return False, msg
    try:
        cam = create_camera(kind, "_test", {"source": source, **(config or {})})
    except CameraError as e:
        return False, str(e)
    cam.only_if_free = True                 # 只是测一下，不能把运行中的流程正用着的相机抢过来
    ok, msg = cam.test_connection()
    msgs.append(msg)
    return ok, "；".join(msgs)


def create_camera(kind: str, name: str, config: dict[str, Any] | None = None) -> Camera:
    try:
        cls = CAMERA_KINDS[kind]
    except KeyError:
        raise CameraError(f"未知的相机类型 {kind!r}，可用：{sorted(CAMERA_KINDS)}") from None
    return cls(name, config)


#: 设置项的中文名，报"两个节点差在哪"时用
_CONFIG_LABELS = {"source": "来源", "grayscale": "转灰度", "backend": "采集后端", "user_set": "相机用户集",
                  "trigger_mode": "触发方式", "trigger_source": "触发信号线", "exposure_us": "曝光时间",
                  "gain": "增益", "param_file": "相机配置文件", "cti": "GenTL 驱动",
                  "sdk_path": "厂商 SDK 目录", "features": "相机特性"}


class CameraManager:
    #: 同一个相机名被抢来抢去时，隔多久提醒一次（每次取图都报会刷屏）
    CLASH_WARN_EVERY_S = 30.0

    def __init__(self) -> None:
        self._cams: dict[str, Camera] = {}
        self._lock = threading.RLock()
        self._owners: dict[str, tuple[str, str]] = {}    # 相机名 → 当前这台是哪个节点要的（id, 名字）
        self._clash_told: dict[str, float] = {}

    def get_or_create(self, name: str, kind: str, config: dict[str, Any] | None = None,
                      owner: tuple[str, str] | None = None) -> Camera:
        """取名为 name 的相机；类型或设置变了就关掉旧的、按新的重建（下次取图时重新打开）。

        ``owner`` 是来要相机的节点（id, 名字）。改了节点参数后重建是正常的；但**两个设置不同的
        节点共用一个相机名**时，它们会轮流把对方的相机关掉重开——每次取图多花一次开相机的时间
        （厂商 SDK 要一秒左右），拿到的还总是相机刚打开的第一帧。这种情况流程照样能跑，
        所以必须说出来。

        反过来，**相机名不同但类型和设置完全一样**（标定流程复制了生产流程的相机节点、改了个名）
        指的就是同一台相机，直接共用已有的那个，不再打开第二次。设置不同的几个相机名指着
        同一台实体相机时，由 ``Camera._own_device`` 在打开时交接。
        """
        with self._lock:
            cam = self._cams.get(name)
            if cam is not None and (cam.kind != kind or cam.config != dict(config or {})):
                self._note_clash(name, cam, kind, dict(config or {}), owner)
                del self._cams[name]
                self._close_unshared(cam)
                cam = None
            if cam is None:
                cam = self._same_device(kind, dict(config or {})) or create_camera(kind, name, config)
                self._cams[name] = cam
                if owner is not None:
                    self._owners[name] = owner
            return cam

    def _same_device(self, kind: str, config: dict[str, Any]) -> Camera | None:
        return next((c for c in self._cams.values()
                     if c.exclusive and c.kind == kind and c.config == config), None)

    def _close_unshared(self, cam: Camera) -> None:
        """没有别的相机名还在共用它时才真的关。"""
        if not any(c is cam for c in self._cams.values()):
            cam.shutdown()

    def _note_clash(self, name: str, cam: Camera, kind: str, config: dict[str, Any],
                    owner: tuple[str, str] | None) -> None:
        prev = self._owners.get(name)
        if owner is None or prev is None or prev[0] == owner[0]:
            return                                       # 同一个节点改了参数：正常的重建
        now = time.monotonic()
        told = self._clash_told.get(name)
        if told is not None and now - told < self.CLASH_WARN_EVERY_S:
            return
        self._clash_told[name] = now
        diff = [_CONFIG_LABELS.get(k, k) for k in sorted(set(cam.config) | set(config))
                if cam.config.get(k) != config.get(k)]
        if cam.kind != kind:
            diff.insert(0, "相机类型")
        log.warning("相机名 %r 被两个设置不同的节点共用（%s 和 %s，差在：%s）。它们会轮流把相机关掉重开，"
                    "每次取图都要多花一次开相机的时间，拿到的还总是相机刚打开的第一帧。"
                    "是两台相机，或者同一台相机但两边设置本来就该不同，就各起各的相机名；"
                    "否则把两个节点的这几项设成一样",
                    name, prev[1], owner[1], "、".join(diff) or "设置")

    def get(self, name: str) -> Camera | None:
        return self._cams.get(name)

    def names(self) -> list[str]:
        return list(self._cams)

    def close(self, name: str) -> None:
        with self._lock:
            cam = self._cams.pop(name, None)
            self._owners.pop(name, None)
            if cam is not None:
                self._close_unshared(cam)

    def close_all(self) -> None:
        with self._lock:
            for cam in {id(c): c for c in self._cams.values()}.values():   # 几个相机名共用一台时只关一次
                try:
                    cam.shutdown()
                except Exception:
                    log.exception("关闭相机 %s 失败", cam.name)
            self._cams.clear()
            self._owners.clear()


camera_manager = CameraManager()
