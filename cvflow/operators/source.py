"""采集类节点：图像文件、文件夹、相机、常量，以及路径入口「触发」节点。

「触发」节点（``source.trigger``）是**一条路的入口**，只管触发：它的 ``trigger`` 输出接到
采集节点上，这一路就可以被单独触发（通信面板的触发规则指定节点，或者在画布上点它的触发图标），
别的路不动。本次请求的参数去「解析报文」节点取（来源选「触发」）。详见 ``TriggerNode``。
"""
from __future__ import annotations

import os
import queue
import threading
from pathlib import Path

import cv2

from ..camera import camera_manager, CAMERA_KINDS
from ..core import paths
from ..core.node import TRIGGER_PORT, Node, NodeError, Param, Port
from ..core.registry import register
from ..core.types import DataType, Image
from ._roi import apply_roi, roi_auto_enable, roi_params
from ._util import odd  # noqa: F401  (re-export convenience)

_IMG_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def trigger_input() -> Port:
    """采集节点的"触发"输入：接「触发」节点，声明这一路由它触发。

    端口是**可选**的：不接就跟着整条流程跑（手动运行、定时运行、整流程触发都照旧）。
    接上之后这一路就有了明确的入口，PLC 的一条报文只会跑这一路。
    """
    return Port(TRIGGER_PORT, DataType.ANY, optional=True,
                description="接「触发」节点：这一路由它触发；不接则跟着整条流程跑")


@register
class ImageFile(Node):
    type_id = "source.image_file"
    category = "Source"
    label = "Image File"
    triggerable = True        # 画布上带触发图标：可以只触发这一路
    color = "#2e7d32"
    inputs = [trigger_input()]
    outputs = [Port("image", DataType.IMAGE), Port("path", DataType.STRING),
               Port("roi", DataType.RECT, description="输出的图对应原图的哪一块；没开裁剪时就是整幅")]
    params = [Param("path", "", "file", label="Path", filter=_IMG_FILTER),
              Param("grayscale", False, "bool")] + roi_params()

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._cache: tuple[str, float, bool, Image] | None = None
        self._full: Image | None = None          # 裁剪前的整帧，界面上拖 ROI 框时用

    def roi_reference_image(self):
        return self._full

    def on_param_changed(self, name, value):
        roi_auto_enable(self, name, value)

    def process(self, ctx, inputs):
        path = paths.resolve(self.get("path"))
        if not path:
            raise NodeError("未设置图像路径")
        if not os.path.isfile(path):
            raise NodeError(f"文件不存在：{path}")
        mtime = os.path.getmtime(path)
        gray = bool(self.get("grayscale"))
        if self._cache and self._cache[:3] == (path, mtime, gray):
            img = self._cache[3]
        else:
            data = cv2.imread(path, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
            if data is None:
                raise NodeError(f"无法解码 {path}")
            img = Image(data=data, source=path)
            self._cache = (path, mtime, gray, img)
        self._full = Image(img.data, frame_id=ctx.run_id, source=path)
        out, rect = apply_roi(self, self._full, ctx)
        return {"image": out, "path": path, "roi": rect}


@register
class ImageFolder(Node):
    type_id = "source.image_folder"
    category = "Source"
    label = "Image Folder"
    triggerable = True        # 画布上带触发图标：可以只触发这一路
    description = "按顺序读文件夹里的图像，每次运行读一张。"
    color = "#2e7d32"
    inputs = [trigger_input()]
    outputs = [Port("image", DataType.IMAGE), Port("path", DataType.STRING), Port("index", DataType.INT),
               Port("roi", DataType.RECT, description="输出的图对应原图的哪一块；没开裁剪时就是整幅")]
    params = [Param("directory", "", "dir"),
              Param("mode", "next", "enum", choices=["next", "fixed", "random"]),
              Param("index", 0, "int", min=0, description="Image index for 'fixed' mode"),
              Param("loop", True, "bool"),
              Param("grayscale", False, "bool")] + roi_params()

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._files: list[str] = []
        self._dir_key = None
        self._full: Image | None = None          # 裁剪前的整帧，界面上拖 ROI 框时用

    def roi_reference_image(self):
        return self._full

    def on_param_changed(self, name, value):
        roi_auto_enable(self, name, value)

    def _scan(self):
        d = paths.resolve(self.get("directory"))
        if not d or not os.path.isdir(d):
            raise NodeError(f"目录不存在：{d!r}")
        key = (d, os.path.getmtime(d))
        if key != self._dir_key:
            self._files = sorted(str(p) for p in Path(d).iterdir() if p.suffix.lower() in _EXTS)
            self._dir_key = key
        if not self._files:
            raise NodeError(f"{d} 中没有图像")

    def process(self, ctx, inputs):
        self._scan()
        n = len(self._files)
        mode = self.get("mode")
        if mode == "fixed":
            i = min(int(self.get("index")), n - 1)
        elif mode == "random":
            import random
            i = random.randrange(n)
        else:
            i = int(self.state.get("next", 0))
            if i >= n:
                if not self.get("loop"):
                    raise NodeError("已到文件夹末尾")
                i = 0
            self.state["next"] = i + 1
        path = self._files[i]
        data = cv2.imread(path, cv2.IMREAD_GRAYSCALE if self.get("grayscale") else cv2.IMREAD_COLOR)
        if data is None:
            raise NodeError(f"无法解码 {path}")
        ctx.log(f"{os.path.basename(path)} ({i + 1}/{n})", "debug")
        self._full = Image(data, frame_id=ctx.run_id, source=path)
        out, rect = apply_roi(self, self._full, ctx)
        return {"image": out, "path": path, "index": i, "roi": rect}


@register
class CameraSource(Node):
    type_id = "source.camera"
    category = "Source"
    label = "Camera"
    triggerable = True        # 画布上带触发图标：可以只触发这一路
    color = "#2e7d32"
    inputs = [trigger_input()]
    outputs = [Port("image", DataType.IMAGE), Port("frame_id", DataType.INT),
               Port("roi", DataType.RECT, description="输出的图对应原图的哪一块；没开裁剪时就是整幅")]
    #: 不是文件夹模拟的那几种，就是真相机——曝光/增益/白平衡/触发这些才有意义
    _REAL = "kind=opencv|hik|mindvision|genicam"
    _VENDOR_SDK = "kind=hik|mindvision|genicam"

    params = [Param("camera", "cam0", "string", label="相机名", description="多个节点用同一个名字就是同一台相机"),
              Param("kind", "folder", "enum", choices=sorted(CAMERA_KINDS), label="相机类型",
                    description="folder=文件夹模拟 opencv=USB/视频流 hik=海康 MVS mindvision=迈德威视 genicam=GenTL 驱动"),
              Param("source", "", "string", label="来源",
                    description="文件夹路径 | 设备号/视频流地址 | 序列号/友好名/索引"),
              Param("backend", "auto", "enum", choices=["auto", "dshow", "msmf", "v4l2", "gstreamer", "ffmpeg"],
                    label="采集后端", visible_if="kind=opencv",
                    description="Windows 默认 MSMF，只支持 UVC 设备。厂商 DirectShow 驱动（如迈德威视的 MindVision.ax）要选 dshow"),
              Param("user_set", "keep", "enum",
                    choices=["keep", "Default", "UserSet1", "UserSet2", "UserSet3"],
                    label="相机用户集", visible_if="kind=hik|genicam",
                    description="打开相机时从相机 Flash 恢复一组参数，keep=不加载。之后仍按下面的曝光、增益、触发设置"),
              Param("param_group", "keep", "enum", choices=["keep", "A", "B", "C", "D"],
                    label="参数组", visible_if="kind=mindvision",
                    description="打开相机时加载迈德威视参数存档里的某一组（厂商软件设置页底部的 A/B/C/D）。keep=不加载，彩色相机可能偏色"),
              Param("param_file", "", "file", label="参数文件", visible_if="kind=mindvision",
                    filter="相机参数 (*.config *.ini);;所有文件 (*)",
                    description="加载迈德威视厂商软件导出的参数文件，含白平衡、颜色矩阵、Gamma 等。和参数组都填时以文件为准"),
              Param("trigger_mode", "keep", "enum", choices=["keep", "off", "software", "hardware"],
                    label="触发方式", visible_if=_REAL,
                    description="keep=沿用相机当前设置 off=自由采集 software=软触发 hardware=外部触发"),
              Param("run_on_frame", True, "bool", label="来图自动运行", visible_if="trigger_mode=hardware",
                    description="运行模式下守着相机：外部信号每触发一次、相机出一帧，流程就自动跑一次，"
                                "不用开“连续运行”。PLC 另外还通过通信触发这条流程时关掉它"
                                "（那种用法是通信先触发流程、流程再等这一帧）"),
              Param("trigger_source", "Line0", "string", label="触发信号线", advanced=True,
                    visible_if=_REAL, description="硬件触发用哪根线（迈德威视用相机自己存的外触发设置，不看这一项）"),
              Param("exposure_us", 0.0, "float", min=0, max=10_000_000, label="曝光时间（微秒）",
                    visible_if=_REAL, description="0 表示沿用相机当前曝光"),
              Param("gain", -1.0, "float", min=-1, max=100, label="增益", visible_if=_REAL,
                    description="-1 表示沿用相机当前增益"),
              Param("wb_mode", "keep", "enum", choices=["keep", "auto", "once", "manual"],
                    label="白平衡", visible_if=_REAL,
                    description="keep=沿用相机当前值 auto=连续自动 once=打开时做一次（画面里要有白色或灰色区域） manual=用下面的增益。黑白相机忽略"),
              Param("wb_gain", "", "string", label="白平衡增益 R,G,B", advanced=True, visible_if=_REAL,
                    description="手动白平衡的 R,G,B 倍数，如 1.0,1.0,1.6。厂商软件里显示的是 ×100 的值（160 → 1.6）"),
              Param("timeout_s", 2.0, "float", min=0.01, max=60, label="取图超时（秒）"),
              Param("grayscale", False, "bool", label="转灰度")] + roi_params() + [
              Param("cti", "", "file", label="GenTL 驱动 (.cti)", advanced=True, visible_if="kind=genicam"),
              Param("sdk_path", "", "dir", label="厂商 SDK 目录", advanced=True, visible_if=_VENDOR_SDK,
                    description="厂商 SDK 装在非默认位置时才填。迈德威视填 mvsdk.py 所在目录；"
                                "海康填 MvImport 目录或 MvCameraControl.dll 所在目录。留空自动查找"),
              Param("features", {}, "json", label="相机特性 (JSON)", advanced=True,
                    visible_if="kind=genicam",
                    description="直接写 GenICam 特性名和值，在上面几项之后生效")]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._full: Image | None = None          # 裁剪前的整帧，界面上拖 ROI 框时用
        # 硬触发守帧（见 wait_frame / _grab）：守帧线程在跑时，相机只由它一个人取图
        self._listening = False
        self._waiter: queue.Queue | None = None  # 有一次运行正等着要帧时，守帧线程把帧交到这里
        self._waiter_lock = threading.Lock()

    def roi_reference_image(self):
        return self._full

    def on_param_changed(self, name, value):
        roi_auto_enable(self, name, value)

    def _config(self):
        src = self.get("source")
        if self.get("kind") == "folder":
            src = paths.resolve(src)
        cfg = {"source": src, "grayscale": self.get("grayscale"), "loop": True, "backend": self.get("backend"),
               "user_set": self.get("user_set"),
               "trigger_mode": self.get("trigger_mode"), "trigger_source": self.get("trigger_source"),
               "exposure_us": self.get("exposure_us"), "gain": self.get("gain"),
               "param_group": self.get("param_group"),
               "wb_mode": self.get("wb_mode"), "wb_gain": self.get("wb_gain")}
        if self.get("param_file"):
            cfg["param_file"] = paths.resolve(self.get("param_file"))
        if self.get("cti"):
            cfg["cti"] = paths.resolve(self.get("cti"))
        if self.get("sdk_path"):
            cfg["sdk_path"] = paths.resolve(self.get("sdk_path"))
        if self.get("features"):
            cfg["features"] = self.get("features")
        return cfg

    def setup(self, ctx=None):
        cam = camera_manager.get_or_create(self.get("camera"), self.get("kind"), self._config())
        if not cam.is_open:                      # 已经开着就别再开一次：厂商 SDK 是独占的，重复打开会报"被占用"
            cam.open()

    # ---- 硬触发：来图自动运行（由 FlowRunner 的守帧线程调用）----
    def frame_driven(self) -> bool:
        """这个节点是不是该由相机来图驱动：硬触发 + 勾了“来图自动运行” + 真有硬触发的相机类型。"""
        return (self.get("kind") in ("hik", "mindvision", "genicam")
                and self.get("trigger_mode") == "hardware" and bool(self.get("run_on_frame")))

    def set_frame_listening(self, on: bool) -> None:
        """守帧线程开始 / 结束时由 FlowRunner 通知。开着的时候，流程不再自己去相机取图。"""
        self._listening = bool(on)

    def wait_frame(self, timeout_s: float):
        """等相机来一帧，返回它；这段时间里没有触发信号就返回 None。

        相机没开会顺带打开（掉线后重连靠它）。来图时如果正好有一次运行停在本节点上等帧
        （运行模式下的手动运行、通信触发），这一帧就交给那次运行、这里返回 None——
        一帧只进一次流程，不会既交给它又另起一次运行。
        """
        cam = camera_manager.get_or_create(self.get("camera"), self.get("kind"), self._config())
        img = cam.grab(timeout_s)
        if img is None:
            return None
        with self._waiter_lock:
            waiter, self._waiter = self._waiter, None
            if waiter is not None:
                waiter.put(img)
                return None
        return img

    def _await_listener(self, timeout_s: float):
        """守帧线程在跑时，流程要帧不自己去取，而是排在这里等它交过来；超时返回 None。

        两个线程同时去取同一台相机的图，谁拿到全凭抢锁，所以只留守帧线程一个取图的。
        """
        waiter: queue.Queue = queue.Queue(1)
        with self._waiter_lock:
            self._waiter = waiter
        try:
            return waiter.get(timeout=timeout_s)
        except queue.Empty:
            with self._waiter_lock:
                if self._waiter is waiter:
                    self._waiter = None
            try:
                return waiter.get_nowait()       # 刚好压着超时交过来的那一帧不能丢
            except queue.Empty:
                return None

    def teardown(self):
        camera_manager.close(self.get("camera"))

    def _grab(self, ctx):
        """流程主动去要一帧（手动运行、定时、通信触发）。"""
        cam = camera_manager.get_or_create(self.get("camera"), self.get("kind"), self._config())
        mode = str(self.get("trigger_mode"))
        if self._listening:
            img = self._await_listener(float(self.get("timeout_s")))
        else:
            if mode == "software":
                if not cam.is_open:
                    cam.open()
                cam.software_trigger()
            img = cam.grab(float(self.get("timeout_s")))
        if img is not None:
            return img
        if mode == "keep":
            why = "相机多半停在触发模式等信号——先把触发模式改成 off 自由采集试一次"
        elif mode == "hardware" and self._listening:
            why = ("触发模式是硬触发：这段时间里相机没有收到外部触发信号。运行模式下来一帧会自动跑一次，"
                   "不需要手动运行；一直不来图就核对触发接线、触发信号线和 PLC 是否真的发了脉冲")
        elif mode == "hardware":
            why = ("触发模式是硬触发：这段时间里相机没有收到外部触发信号。硬触发的节拍在相机那一头，"
                   "不用手动点运行——切到运行模式后来一帧自动跑一次（“来图自动运行”）；"
                   "一直不来图就核对触发接线、触发信号线和 PLC 是否真的发了脉冲")
        else:
            why = f"触发模式是 {mode}，确认触发信号真的到了相机"
        raise NodeError(f"相机 {cam.name!r}：{self.get('timeout_s')} 秒内没有取到图像。{why}；"
                        f"也可能是防火墙拦了图像流（GigE 的 GVSP 走入站 UDP）、"
                        f"曝光时间超过了超时、或多台相机挤在同一条链路上带宽不够")

    def process(self, ctx, inputs):
        # 硬触发来图驱动的这一次运行：帧已经由守帧线程取到、随触发一起送来了，不要再去抓
        img = (getattr(getattr(ctx, "trigger", None), "frames", None) or {}).get(self.id)
        if img is None:
            img = self._grab(ctx)
        self._full = img
        out, rect = apply_roi(self, img, ctx)
        return {"image": out, "frame_id": img.frame_id, "roi": rect}


@register
class Constant(Node):
    type_id = "source.constant"
    category = "Source"
    label = "Constant"
    color = "#2e7d32"
    outputs = [Port("value", DataType.ANY)]
    params = [Param("kind", "float", "enum", choices=["float", "int", "string", "bool"]),
              Param("value", "0", "string")]

    def process(self, ctx, inputs):
        k, v = self.get("kind"), self.get("value")
        if k == "float":
            return {"value": float(v)}
        if k == "int":
            return {"value": int(float(v))}
        if k == "bool":
            return {"value": str(v).strip().lower() in ("1", "true", "yes", "on")}
        return {"value": str(v)}


@register
class TriggerNode(Node):
    """路径入口：一条"路"从哪里开始、由谁触发。**只管触发，不带数据。**

    把 ``trigger`` 输出接到采集节点（相机 / 图像文件 / 图像文件夹）的 ``trigger`` 输入上，
    这条路就被声明出来了：

    * 通信面板「触发」页里把动作选成「触发节点」、再指到这个节点，PLC 的一条报文
      （或一个寄存器位）就**只跑这一路**——它下游的采集、算法、输出都跑，别的路一动不动
      （那些相机不会被白取一帧）。
    * 画布上它自带触发图标，点一下就在编辑模式下手动跑一次这一路，接线对不对当场看得出来。

    本次请求的参数（请求编号、解析出的字段、来源对端）**不在这里取**：
    用通信分类的「解析报文」节点，来源选「触发」——那里拿到的是接受请求时冻结的那一份，
    同一条流程并发排队也不会串；回传报文直接在模板里写 ``{request_id}`` / ``{field.名字}``。
    """

    type_id = "source.trigger"
    category = "Source"
    label = "Trigger"
    triggerable = True        # 画布上带触发图标：点一下只跑这一路
    is_trigger_entry = True   # trigger 输出接了下游时，"它和它的下游"就是一路
    description = "一条支路的入口。接到采集节点的 trigger 输入上，PLC 规则（动作：触发节点）就只跑这一路。"
    color = "#2e7d32"
    outputs = [Port(TRIGGER_PORT, DataType.ANY,
                    description="接到采集节点的 trigger 输入，表示那一路由本节点触发")]

    def process(self, ctx, inputs):
        return {TRIGGER_PORT: True}
