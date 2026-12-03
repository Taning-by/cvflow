"""GenICam / GigE Vision / USB3 Vision camera via the `harvesters` package.

Requires a GenTL producer (.cti) from any vendor (MVTec, Matrix Vision, Basler,
Hikrobot MVS ships one too). Install with ``pip install harvesters``.
"""
from __future__ import annotations

import os
from contextlib import suppress

import numpy as np

from .base import Camera, CameraError

# OpenCV 的 Bayer 命名和 GenICam 错开一个像素：GenICam 的 BayerRG（左上角 RGGB）
# 在 OpenCV 里叫 BayerBG，直接同名套用会红蓝反色。
_BAYER = {
    "BayerRG8": "COLOR_BayerBG2BGR", "BayerGR8": "COLOR_BayerGB2BGR",
    "BayerGB8": "COLOR_BayerGR2BGR", "BayerBG8": "COLOR_BayerRG2BGR",
}


_dll_dirs: set[str] = set()


def _ensure_dll_dir(cti: str) -> None:
    """把 cti 所在目录加进 DLL 搜索路径。

    Windows 上 Python 3.8 起加载 DLL 不再搜索 PATH。cti 本身能加载，但它依赖的同目录运行库
    找不到，于是落到系统里同名的其它版本上——那比直接加载失败更难查：函数调得通，结构体布局
    却对不上，读出来是随机内存（表现为 BufferTooSmall、UnicodeDecodeError、字符串尾部带垃圾）。
    同一个 cti 在 VisionMaster（C++，自己设过搜索目录）里正常、在这里读出垃圾，就是这个原因。
    """
    if os.name != "nt":
        return
    d = os.path.dirname(os.path.abspath(str(cti)))
    if d and d not in _dll_dirs and os.path.isdir(d):
        _dll_dirs.add(d)
        with suppress(OSError, AttributeError):
            os.add_dll_directory(d)      # 句柄故意不释放：整个进程期间都要有效


def _attr(obj, name: str) -> str:
    """读一个 GenTL INFO 属性。

    标准允许 producer 不实现某一项，这时属性访问抛的是 NotImplementedException 而不是
    AttributeError——``getattr`` 的默认值挡不住它，所以这里统一兜底。
    """
    try:
        return str(getattr(obj, name, "") or "")
    except Exception:
        return ""


def _patch_family_tree() -> None:
    """harvesters 用 ``_family_tree`` 拼日志消息，而它只捕获 AttributeError。

    碰上不实现 DEVICE_INFO_ID 的 producer，相机明明已经打开，却会崩在 ``create()`` 里
    一句 debug 日志的字符串拼接上（崩溃点还在 ImageAcquirer 构造之前，设备就此没人接管）。
    这个函数只服务于日志，拿不到名字时返回占位符是安全的。取图路径上也有二十多处用它，
    所以必须从这里修，光躲开 create 没用。
    """
    from harvesters import core
    if getattr(core._family_tree, "_cvflow_safe", False):
        return
    orig = core._family_tree

    def safe(node, tree=""):
        try:
            return orig(node, tree)
        except Exception:
            return tree or "<id 不可用>"

    safe._cvflow_safe = True
    core._family_tree = safe


def _pick(infos, source) -> int:
    """按序列号 / 用户自定义名 / GenTL id 选一台，都不匹配时才当枚举索引用。

    序列号可能全是数字（迈德威视就是这样），所以不能按长相猜是序列号还是索引，
    必须先在枚举结果里查一遍。harvesters>=1.4 的 create 收的是单个 search_key。
    """
    sel = str(source or "").strip()
    if not sel:
        return 0
    for i, d in enumerate(infos):
        if sel in (_attr(d, "serial_number"), _attr(d, "user_defined_name"), _attr(d, "id_")):
            return i
    if sel.isdigit() and int(sel) < len(infos):
        return int(sel)
    known = "、".join(_attr(d, "serial_number") or _attr(d, "id_") or "?" for d in infos)
    raise CameraError(f"GenICam：没有序列号/名字为 {sel!r} 的设备。已枚举到 {len(infos)} 台：{known}")


class GenICamCamera(Camera):
    kind = "genicam"
    exclusive = True

    def __init__(self, name: str, config=None) -> None:
        super().__init__(name, config)
        self._h = None
        self._ia = None

    def open(self) -> None:
        try:
            from harvesters.core import Harvester
        except ImportError as e:  # pragma: no cover - optional dependency
            raise CameraError("GenICam 支持需要 `pip install harvesters` 以及厂商的 GenTL .cti 驱动") from e
        _patch_family_tree()
        cti = self.config.get("cti")
        if not cti:
            raise CameraError("GenICam 相机：必须配置 'cti'（GenTL 驱动路径）")
        _ensure_dll_dir(cti)
        with self._own_device(f"{cti}|{self.config.get('source', '')}"):
            self._open_device(Harvester, cti)

    def _open_device(self, Harvester, cti) -> None:
        self._h = h = Harvester()
        try:
            h.add_file(str(cti))
            h.update()
            if not h.device_info_list:
                raise CameraError(f"GenICam：{cti} 没有枚举到任何设备")
            self._ia = ia = h.create(_pick(h.device_info_list, self.config.get("source", "")))
            self.apply_settings(self.config)      # 先用户集打底，再曝光/增益/触发
            for feat, val in (self.config.get("features") or {}).items():   # 手动特性最后覆盖
                try:
                    self.set_feature(feat, val)
                except Exception as e:
                    raise CameraError(f"GenICam：无法设置 {feat}={val!r}：{e}") from e
            ia.start()
        except Exception:
            with suppress(Exception):
                self.close()      # 不放掉 producer 的话，下一次连枚举都枚举不到
            raise
        self.is_open = True

    def close(self) -> None:
        ia, h = self._ia, self._h
        self._ia = self._h = None
        self.is_open = False
        try:
            if ia is not None:
                ia.stop()
                ia.destroy()
        finally:
            if h is not None:
                h.reset()       # 必须执行：没放掉的 producer 会让下一次枚举为空

    def _grab_raw(self, timeout_s: float) -> np.ndarray | None:
        assert self._ia is not None
        try:
            with self._ia.fetch(timeout=timeout_s) as buffer:
                comp = buffer.payload.components[0]
                w, h = comp.width, comp.height
                fmt = str(comp.data_format)
                data = np.asarray(comp.data)
                if fmt in ("Mono8",):
                    return data.reshape(h, w).copy()
                if fmt in ("RGB8", "RGB8Packed"):
                    import cv2
                    return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
                if fmt in ("BGR8", "BGR8Packed"):
                    return data.reshape(h, w, 3).copy()
                if fmt in _BAYER:
                    import cv2
                    return cv2.cvtColor(data.reshape(h, w), getattr(cv2, _BAYER[fmt]))
                if fmt.startswith("Mono1") and data.dtype != np.uint8:  # Mono10/12/16 -> 8 bit
                    bits = int("".join(c for c in fmt[4:] if c.isdigit()) or 16)
                    return (data.reshape(h, w) >> (bits - 8)).astype(np.uint8)
                raise CameraError(f"GenICam：不支持的像素格式 {fmt}")
        except Exception as e:
            # 超时是常态（等硬触发），按"这一轮没图"处理。harvesters 抛的是 TimeoutException，
            # 消息可能为空、也可能写成 "timed out"，所以类型名和消息都看
            text = f"{type(e).__name__} {e}".lower()
            if "timeout" in text or "timed out" in text:
                return None
            raise

    def set_feature(self, name: str, value) -> None:
        if self._ia is None:
            return
        node_map = self._ia.remote_device.node_map
        if value is None:                         # 命令型特性：UserSetLoad、TriggerSoftware 这类
            getattr(node_map, name).execute()
        else:
            setattr(node_map, name, value)

    def get_feature(self, name: str):
        if self._ia is None:
            return None
        return getattr(self._ia.remote_device.node_map, name).value

    def software_trigger(self) -> None:
        self.execute_command("TriggerSoftware")


def enumerate_genicam(cti: str) -> list:
    """通过 GenTL 驱动枚举相机（需要 harvesters）。"""
    from .discovery import GigEDevice
    try:
        from harvesters.core import Harvester
    except ImportError as e:
        raise CameraError("GenICam 支持需要 `pip install harvesters`") from e
    _patch_family_tree()
    _ensure_dll_dir(cti)
    h = Harvester()
    out = []
    try:
        h.add_file(str(cti))
        h.update()
        for i, d in enumerate(h.device_info_list):
            out.append(GigEDevice(ip=_attr(d, "ip_address"), mac="", manufacturer=_attr(d, "vendor"),
                                  model=_attr(d, "model"), version=_attr(d, "version"),
                                  serial=_attr(d, "serial_number"), user_name=_attr(d, "user_defined_name"),
                                  source="genicam", extra={"index": i, "cti": str(cti)}))
    finally:
        h.reset()
    return out
