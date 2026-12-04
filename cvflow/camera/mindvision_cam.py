"""迈德威视（MindVision）工业相机，基于厂商自带的 Python 接口 ``mvsdk``。

这类相机（USB3.0 / GigE）走的是厂商自己的协议，不是 USB3 Vision / GigE Vision 标准，
所以用 OpenCV 或 GenICam 那两条路都接不上，必须用它的 SDK。

需要先装 MindVision 的相机驱动与 SDK（装完 ``MVCAMSDK_X64.dll`` 会进系统目录），
SDK 里的 Python 封装是一个 ``mvsdk.py`` 文件，一般在 Demo\\Python 之类的目录下。
找不到时可以用环境变量 ``MVSDK_PATH`` 指向它所在的目录，或在相机参数里填 ``sdk_path``。

和海康那个后端一样，这里只做四件事：按序列号/名字/索引选中相机、加载厂商软件存下来的
配置文件、把曝光增益触发映射过去、把一帧转成 BGR 或灰度的 numpy 数组。

颜色（白平衡、颜色矩阵、Gamma、饱和度…）不在这里调：在厂商软件里调好，存成 .config
配置文件，打开相机时整套加载（相机参数 ``param_file``）。
"""
from __future__ import annotations

import logging
import os
import platform
import sys
import time
from typing import Any

import numpy as np

from .base import Camera, CameraError
from .discovery import GigEDevice

log = logging.getLogger("cvflow.camera")

#: mvsdk.py 可能在的地方。装驱动时路径可选，各版本 Demo 的层级也不一致
#: （实测有装在 Demo\Python\Advanced 下的），所以按「根目录 × 子路径」组合着找。
_SDK_ROOTS = [
    os.environ.get("MVSDK_PATH", ""),
    r"C:\Program Files (x86)\MindVision",
    r"C:\Program Files\MindVision",
    r"C:\MindVision",
    "/opt/MVSDK",
    "/usr/local/MVSDK",
]
_SDK_SUBDIRS = ["", "Demo/Python/Advanced", "Demo/Python/Basic", "Demo/Python", "Python"]

#: 读回来的触发方式怎么念（见 MindVisionCamera.describe_state）
_TRIGGER_MODES = {0: "连续采集", 1: "软触发", 2: "硬触发"}
#: 等一帧等了这么久就在日志里说一声（见 _note_slow_grab）
_SLOW_GRAB_S = 0.5
_SLOW_GRAB_EVERY_S = 30.0


def _error_text(mvsdk, code: int) -> str:
    """把 SDK 的错误码说成人话；这个版本的 SDK 给不出说明时只报错误码。"""
    fn = getattr(mvsdk, "CameraGetErrorString", None)
    if callable(fn):
        try:
            text = fn(code)
            if isinstance(text, bytes):
                try:
                    text = text.decode("utf-8")
                except UnicodeDecodeError:
                    text = text.decode("gbk", "replace")
            text = str(text or "").strip()
            if text:
                return f"{text}，错误码 {code}"
        except Exception:                                  # pragma: no cover - 取决于 SDK 版本
            pass
    return f"错误码 {code}"


def _failure(mvsdk, name: str, *args) -> str:
    """调一个"设置类"的 SDK 函数：成功返回空串，失败返回原因。

    两种失败方式都认：抛异常，或者把非 0 的错误码当返回值交回来。后一种不看返回值的话，
    相机拒绝了这项设置我们也不知道——现象就是"设置了没反应，也不报错"。
    """
    fn = getattr(mvsdk, name, None)
    if not callable(fn):
        return f"当前 SDK 版本没有 {name}"
    try:
        rc = fn(*args)
    except Exception as e:
        return str(e) or type(e).__name__
    if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
        return _error_text(mvsdk, rc)
    return ""


def _read(mvsdk, name: str, *args):
    """读一个状态量；这个版本的 SDK 没有这个函数、或者相机不支持，就返回 None。"""
    fn = getattr(mvsdk, name, None)
    if not callable(fn):
        return None
    try:
        return fn(*args)
    except Exception:
        return None


def _as_float(v) -> float | None:
    try:
        return float(getattr(v, "value", v))
    except (TypeError, ValueError):
        return None


def _as_int(v) -> int | None:
    f = _as_float(v)
    return None if f is None else int(f)


def _sdk_dirs(extra: str = "") -> list[str]:
    """存在的候选目录，按优先级排好；extra 来自相机参数 sdk_path。"""
    out: list[str] = []
    for root in ([extra] if extra else []) + _SDK_ROOTS:
        if not root:
            continue
        for sub in _SDK_SUBDIRS:
            d = os.path.join(root, *sub.split("/")) if sub else root
            if os.path.isdir(d) and d not in out:
                out.append(d)
    return out


_sdk = None


def load_sdk(extra_dir: str = ""):
    """导入 mvsdk；找不到时抛出带安装提示的 CameraError。"""
    global _sdk
    if _sdk is not None:
        return _sdk
    try:
        import mvsdk  # type: ignore
    except ImportError:
        mvsdk, tried = None, _sdk_dirs(extra_dir)
        for d in tried:
            if d not in sys.path:
                sys.path.append(d)
            try:
                import mvsdk  # type: ignore
                break
            except ImportError:
                continue
        if mvsdk is None:
            looked = "\n  ".join(tried) if tried else "（没有一个候选目录存在）"
            raise CameraError(
                "未找到迈德威视 SDK 的 Python 模块 mvsdk。请先安装 MindVision 的相机驱动/SDK，"
                "再把 mvsdk.py 所在的目录填进相机参数的 sdk_path，或设成环境变量 MVSDK_PATH；"
                "典型位置是 <MindVision>\\Demo\\Python\\Advanced。"
                f"\n找过这些目录：\n  {looked}")
    _sdk = mvsdk
    return mvsdk


def sdk_available() -> bool:
    try:
        load_sdk()
        return True
    except CameraError:
        return False


def _text(dev, getter: str, attr: str) -> str:
    """mvsdk 的设备信息里字符串是字节数组，新旧版本取法不一样，两种都试。"""
    fn = getattr(dev, getter, None)
    if callable(fn):
        try:
            v = fn()
            return v.decode("utf-8", "replace").strip() if isinstance(v, bytes) else str(v).strip()
        except Exception:                                  # pragma: no cover - 取决于 SDK 版本
            pass
    raw = getattr(dev, attr, b"")
    try:
        return bytes(raw).split(b"\x00", 1)[0].decode("utf-8", "replace").strip()
    except Exception:                                      # pragma: no cover
        return ""


def enumerate_mindvision() -> list[GigEDevice]:
    """枚举迈德威视相机，结果并进"搜索相机"的列表里。"""
    try:
        mvsdk = load_sdk()
    except CameraError:
        return []
    try:
        devs = mvsdk.CameraEnumerateDevice()
    except Exception:                                      # pragma: no cover - 取决于本机安装
        return []
    out = []
    for i, d in enumerate(devs or []):
        serial = _text(d, "GetSn", "acSn")
        out.append(GigEDevice(
            ip="", mac="", manufacturer="MindVision",
            model=_text(d, "GetProductModel", "acProductName"),
            serial=serial,
            user_name=_text(d, "GetFriendlyName", "acFriendlyName"),
            source="mindvision",
            extra={"index": i, "port": _text(d, "GetPortType", "acPortType")},
        ))
    return out


class MindVisionCamera(Camera):
    """``source`` 可以是序列号、友好名、型号或枚举索引；留空取第一台。

    额外参数：``sdk_path`` —— mvsdk.py 所在目录（环境变量 MVSDK_PATH 之外的另一条路）。
    """

    kind = "mindvision"
    exclusive = True

    def __init__(self, name: str, config=None) -> None:
        super().__init__(name, config)
        self._sdk = None
        self._h = None                    # 相机句柄
        self._buf = None                  # 对齐分配的输出缓冲，open 时一次分配
        self._mono = False
        self._slow_told = 0.0             # 上一次提示"等图等得久"是什么时候

    # ---- 选相机 ----
    def _select(self, mvsdk, devs):
        want = str(self.config.get("source", "")).strip()
        for i, d in enumerate(devs):
            keys = {_text(d, "GetSn", "acSn"), _text(d, "GetFriendlyName", "acFriendlyName"),
                    _text(d, "GetProductModel", "acProductName")}
            if not want or want in keys or want == str(i):
                return d
        names = "、".join(f"{i}:{_text(d, 'GetFriendlyName', 'acFriendlyName')}" for i, d in enumerate(devs))
        raise CameraError(f"迈德威视：未找到相机 {want!r}（可用：{names}；也可以填序列号或索引）")

    # ---- 生命周期 ----
    def open(self) -> None:
        mvsdk = load_sdk(str(self.config.get("sdk_path", "")))
        devs = mvsdk.CameraEnumerateDevice()
        if not devs:
            raise CameraError("迈德威视：未发现任何相机（驱动装了吗？相机是否被其它软件占用？）")
        info = self._select(mvsdk, devs)
        with self._own_device(_text(info, "GetSn", "acSn")):
            self._open_device(mvsdk, info)

    def _open_device(self, mvsdk, info) -> None:
        try:
            h = mvsdk.CameraInit(info, -1, -1)
        except Exception as e:
            raise CameraError(f"迈德威视：打开相机失败（{e}）。相机可能正被厂商的演示软件"
                              f"或另一个 CVFlow 占用") from e
        self._sdk, self._h = mvsdk, h
        try:
            cap = mvsdk.CameraGetCapability(h)
            self._mono = bool(cap.sIspCapacity.bMonoSensor)
            loaded = self._load_param_file()
            # 配置文件里也带输出格式，所以要放在加载之后设，免得被改回去
            self._set("设置输出格式", "CameraSetIspOutFormat", h,
                      mvsdk.CAMERA_MEDIA_TYPE_MONO8 if self._mono else mvsdk.CAMERA_MEDIA_TYPE_BGR8)
            # 输出缓冲按最大分辨率一次分配，之后每帧复用
            size = cap.sResolutionRange.iWidthMax * cap.sResolutionRange.iHeightMax * (1 if self._mono else 3)
            self._buf = mvsdk.CameraAlignMalloc(size, 16)
            self.apply_settings(self.config)
            self._set("开始采集", "CameraPlay", h)
            # 把相机实际用的那一套读回来写进日志：和厂商软件里的数一对，就知道配置文件加载上没有
            log.info("迈德威视相机 %s 已打开（%s）。相机当前：%s", self.name,
                     f"配置文件 {loaded}" if loaded else "没有指定配置文件，用的是相机上次的参数",
                     self.describe_state())
        except Exception:
            self.close()
            raise
        self.is_open = True

    def _set(self, what: str, name: str, *args) -> None:
        """调一个设置类的 SDK 函数，相机不接受就报错，不让它悄悄过去。"""
        why = _failure(self._sdk, name, *args)
        if why:
            raise CameraError(f"迈德威视：{what}失败（{why}）")

    def _load_param_file(self) -> str:
        """加载厂商软件存下来的配置文件（.config），返回加载的路径；没指定就返回空串。

        白平衡、颜色矩阵、Gamma、饱和度、曝光、增益…都在这个文件里，整套交给 SDK 自己读，
        这里不解析也不改。厂商软件自己的存档就是这种文件，在它安装目录的 Camera\\Configs 下。
        不指定时相机用的是 ``CameraInit(info, -1, -1)`` 带出来的"上次退出时的参数"。
        """
        path = str(self.config.get("param_file", "") or "").strip()
        if not path:
            return ""
        if not os.path.isfile(path):
            raise CameraError(f"迈德威视：找不到配置文件 {path}")
        why = _failure(self._sdk, "CameraReadParameterFromFile", self._h, path)
        if why:
            raise CameraError(f"迈德威视：加载配置文件 {path} 失败（{why}）。"
                              f"文件要是厂商软件给这个型号的相机存的")
        return path

    def close(self) -> None:
        mvsdk, h, buf = self._sdk, self._h, self._buf
        try:
            if h is not None:
                mvsdk.CameraUnInit(h)
        except Exception:                                  # pragma: no cover - 关相机失败不该再抛
            pass
        finally:
            if buf is not None and mvsdk is not None:
                try:
                    mvsdk.CameraAlignFree(buf)
                except Exception:                          # pragma: no cover
                    pass
            self._h = self._buf = None
            self.is_open = False

    # ---- 取图 ----
    def _grab_raw(self, timeout_s: float) -> np.ndarray | None:
        mvsdk, h = self._sdk, self._h
        if h is None:
            return None
        t0 = time.perf_counter()
        try:
            raw, head = mvsdk.CameraGetImageBuffer(h, int(timeout_s * 1000))
        except Exception as e:
            code = getattr(e, "error_code", None)
            if code is not None and code == getattr(mvsdk, "CAMERA_STATUS_TIME_OUT", -12):
                return None                                # 超时按"这一轮没图"处理，交给上层
            raise CameraError(f"迈德威视：取图失败（{e}）") from e
        t1 = time.perf_counter()
        try:
            why = _failure(mvsdk, "CameraImageProcess", h, raw, self._buf, head)
        finally:
            mvsdk.CameraReleaseImageBuffer(h, raw)
        if why:                                            # 颜色处理没做成，缓冲里不是这一帧，不能当图用
            raise CameraError(f"迈德威视：图像处理失败（{why}）")
        self._note_slow_grab(t1 - t0, time.perf_counter() - t1)
        # Windows 下 SDK 输出的是自下而上的位图，不翻转的话整幅图是倒的
        if platform.system() == "Windows":
            mvsdk.CameraFlipFrameBuffer(self._buf, head, 1)
        n = int(head.uBytes)
        data = np.frombuffer((mvsdk.c_ubyte * n).from_address(self._buf), dtype=np.uint8)
        h_, w_ = int(head.iHeight), int(head.iWidth)
        ch = 1 if self._mono else 3
        if n < h_ * w_ * ch:                               # pragma: no cover - SDK 不该给出这种帧
            raise CameraError(f"迈德威视：帧长度不对（{n} < {h_}×{w_}×{ch}）")
        img = data[: h_ * w_ * ch].reshape(h_, w_, ch)
        return img[:, :, 0].copy() if ch == 1 else img.copy()

    # ---- 参数 ----
    def apply_settings(self, cfg: dict[str, Any]) -> None:
        """把通用设置映射到 mvsdk 的接口。

        基类那套是 GenICam 的特性名（ExposureTime / TriggerMode…），迈德威视不吃那一套，
        它有自己的函数，所以这里整个覆盖掉。
        """
        mvsdk, h = self._sdk, self._h
        if h is None:
            return
        mode = cfg.get("trigger_mode", "keep")
        if mode != "keep":
            # 0=连续采集 1=软触发 2=硬触发
            self._set("设置触发方式", "CameraSetTriggerMode", h, {"off": 0, "software": 1, "hardware": 2}[mode])
        exp = cfg.get("exposure_us")
        if exp not in (None, "", 0, 0.0):
            self._set("关闭自动曝光", "CameraSetAeState", h, 0)   # 先关自动曝光，否则设了也会被改回去
            self._set("设置曝光时间", "CameraSetExposureTime", h, float(exp))
        gain = cfg.get("gain")
        if gain not in (None, "") and float(gain) >= 0:
            self._set("关闭自动曝光", "CameraSetAeState", h, 0)
            if callable(getattr(mvsdk, "CameraSetAnalogGainX", None)):
                self._set("设置增益", "CameraSetAnalogGainX", h, float(gain))     # 新版本按倍数
            else:                                          # pragma: no cover - 老版本按档位
                self._set("设置增益", "CameraSetAnalogGain", h, int(gain))

    def describe_state(self) -> str:
        """相机此刻实际用的设置，从相机读回来拼成一句话；读不出来的项略过。"""
        mvsdk, h = self._sdk, self._h
        if h is None:
            return "相机没有打开"
        parts = []
        trig = _as_int(_read(mvsdk, "CameraGetTriggerMode", h))
        if trig is not None:
            parts.append("触发=" + _TRIGGER_MODES.get(trig, str(trig)))
        exp = _as_float(_read(mvsdk, "CameraGetExposureTime", h))
        if exp is not None:
            auto = _as_int(_read(mvsdk, "CameraGetAeState", h))
            parts.append(f"曝光={exp / 1000:g} 毫秒" + ("（自动曝光）" if auto else ""))
        gain = _as_float(_read(mvsdk, "CameraGetAnalogGainX", h))
        if gain is not None:
            parts.append(f"增益={gain:g} 倍")
        if not self._mono:
            # 原样报 SDK 给的数，不换算，方便和厂商软件里的数直接对
            try:
                rgb = [_as_int(v) for v in _read(mvsdk, "CameraGetGain", h)]
            except TypeError:
                rgb = []
            if len(rgb) == 3 and None not in rgb:
                parts.append("R/G/B 增益=" + "/".join(str(v) for v in rgb))
        # 软件镜像是电脑上的 SDK 在 CameraImageProcess 里做的，不在相机里，厂商软件里勾了不会带过来，
        # 只能靠配置文件；读回来写上，才知道加载完配置文件镜像到底开没开。0=水平（左右）1=垂直（上下）
        mirror = [_as_int(_read(mvsdk, "CameraGetMirror", h, d)) for d in (0, 1)]
        if None not in mirror:
            on = [label for label, flag in zip(("左右", "上下"), mirror) if flag]
            parts.append("软件镜像=" + ("+".join(on) or "关"))
        return "；".join(parts) or "这个版本的 SDK 读不出相机状态"

    def _note_slow_grab(self, wait_s: float, process_s: float) -> None:
        """等一帧等得久就在日志里说清耗在哪。等硬触发信号本来就要等，不算。"""
        if wait_s + process_s < _SLOW_GRAB_S:
            return
        now = time.monotonic()
        if self._slow_told and now - self._slow_told < _SLOW_GRAB_EVERY_S:
            return                                         # 每帧都慢的话每帧报一条会刷屏
        mvsdk, h = self._sdk, self._h
        if _as_int(_read(mvsdk, "CameraGetTriggerMode", h)) == 2:
            return
        self._slow_told = now
        exp = _as_float(_read(mvsdk, "CameraGetExposureTime", h))
        ae = _read(mvsdk, "CameraGetAeState", h)
        exp_text = "" if exp is None else (f"，当前曝光 {exp / 1000:g} 毫秒"
                                           + ("（自动曝光开着）" if ae is not None and _as_int(ae) else ""))
        log.info("迈德威视相机 %s：这一帧等相机出图用了 %.0f 毫秒，电脑端颜色处理用了 %.0f 毫秒%s。"
                 "等出图久是相机那一头慢：曝光太长，或者相机在等触发信号",
                 self.name, wait_s * 1000, process_s * 1000, exp_text)

    def software_trigger(self) -> None:
        if self._h is not None:
            self._set("软触发", "CameraSoftTrigger", self._h)

    def test_connection(self) -> tuple[bool, str]:
        try:
            was_open = self.is_open
            if not was_open:
                self.open()
            kind = "黑白" if self._mono else "彩色"
            if not was_open:
                self.close()
            return True, f"迈德威视：相机 {self.config.get('source') or ''} 可以打开（{kind}）"
        except CameraError as e:
            return False, str(e)
        except Exception as e:                             # pragma: no cover - SDK 可能抛自己的异常
            return False, f"{type(e).__name__}: {e}"
