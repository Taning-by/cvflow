"""迈德威视（MindVision）相机后端的黑盒测试。

手上没有这台相机，但它的 SDK 接口是固定的，所以这里**造一个假的 mvsdk 模块**顶上去，
把整条路跑一遍：选相机、设曝光/增益/触发、取图、翻转、转成 BGR/灰度、关相机。
真机上还可能有别的意外，但"代码这边对不对"能在这里验完。
"""
from __future__ import annotations

import ctypes
import sys
import types

import numpy as np
import pytest

from cvflow.camera.base import CameraError


class FakeDev:
    def __init__(self, sn, name, model):
        self._sn, self._name, self._model = sn, name, model

    def GetSn(self):
        return self._sn.encode()

    def GetFriendlyName(self):
        return self._name.encode()

    def GetProductModel(self):
        return self._model.encode()

    def GetPortType(self):
        return b"USB3.0"


class FakeHead:
    def __init__(self, w, h, ch):
        self.iWidth, self.iHeight = w, h
        self.uBytes = w * h * ch


def make_fake_sdk(mono=False, w=8, h=4, fail_timeout=False):
    """造一个最小可用的 mvsdk 替身，记录调用供断言。"""
    sdk = types.ModuleType("mvsdk")
    calls: list = []
    ch = 1 if mono else 3
    # 每个像素写上行号，翻转与否一眼能看出来
    frame = np.zeros((h, w, ch), dtype=np.uint8)
    for y in range(h):
        frame[y, :, :] = y + 1
    store = {"buf": None, "data": frame.tobytes()}

    class CameraException(Exception):
        def __init__(self, code, msg="fake"):
            super().__init__(msg)
            self.error_code = code

    sdk.CameraException = CameraException
    sdk.CAMERA_STATUS_TIME_OUT = -12
    sdk.CAMERA_MEDIA_TYPE_MONO8 = 0x01080001
    sdk.CAMERA_MEDIA_TYPE_BGR8 = 0x02180015
    sdk.c_ubyte = ctypes.c_ubyte

    sdk.CameraEnumerateDevice = lambda: [FakeDev("SN001", "相机甲", "MV-A"), FakeDev("SN002", "相机乙", "MV-B")]

    def CameraInit(dev, a, b):
        calls.append(("init", dev.GetSn().decode()))
        return 42

    sdk.CameraInit = CameraInit
    cap = types.SimpleNamespace(
        sIspCapacity=types.SimpleNamespace(bMonoSensor=1 if mono else 0),
        sResolutionRange=types.SimpleNamespace(iWidthMax=w, iHeightMax=h))
    sdk.CameraGetCapability = lambda hc: cap
    sdk.CameraSetIspOutFormat = lambda hc, fmt: calls.append(("fmt", fmt))

    def CameraAlignMalloc(size, align):
        store["buf"] = ctypes.create_string_buffer(store["data"], size)
        return ctypes.addressof(store["buf"])

    sdk.CameraAlignMalloc = CameraAlignMalloc
    sdk.CameraAlignFree = lambda p: calls.append(("free", p))
    sdk.CameraPlay = lambda hc: calls.append(("play",))
    sdk.CameraUnInit = lambda hc: calls.append(("uninit",))
    sdk.CameraSetTriggerMode = lambda hc, m: calls.append(("trigger_mode", m))
    sdk.CameraSetAeState = lambda hc, v: calls.append(("ae", v))
    sdk.CameraSetExposureTime = lambda hc, v: calls.append(("exposure", v))
    sdk.CameraSetAnalogGainX = lambda hc, v: calls.append(("gain", v))
    sdk.CameraSoftTrigger = lambda hc: calls.append(("soft_trigger",))
    sdk.CameraLoadParameter = lambda hc, team: calls.append(("load_team", team))
    sdk.CameraReadParameterFromFile = lambda hc, path: calls.append(("load_file", path))
    sdk.CameraSetWbMode = lambda hc, auto: calls.append(("wb_mode", bool(auto)))
    sdk.CameraSetOnceWB = lambda hc: calls.append(("wb_once",))
    sdk.CameraSetGain = lambda hc, r, g, b: calls.append(("wb_gain", (r, g, b)))

    def CameraGetImageBuffer(hc, ms):
        if fail_timeout:
            raise CameraException(sdk.CAMERA_STATUS_TIME_OUT, "timeout")
        calls.append(("get", ms))
        return 1234, FakeHead(w, h, ch)

    sdk.CameraGetImageBuffer = CameraGetImageBuffer
    sdk.CameraImageProcess = lambda hc, raw, buf, head: calls.append(("process",))
    sdk.CameraReleaseImageBuffer = lambda hc, raw: calls.append(("release",))
    sdk.CameraFlipFrameBuffer = lambda buf, head, mode: calls.append(("flip", mode))
    sdk.calls = calls
    return sdk


@pytest.fixture
def fake_sdk(monkeypatch):
    """把假 mvsdk 塞进 sys.modules，并清掉模块里缓存的句柄。"""
    def install(**kw):
        sdk = make_fake_sdk(**kw)
        monkeypatch.setitem(sys.modules, "mvsdk", sdk)
        from cvflow.camera import mindvision_cam
        monkeypatch.setattr(mindvision_cam, "_sdk", None)
        return sdk
    return install


def make_cam(**cfg):
    from cvflow.camera.mindvision_cam import MindVisionCamera
    return MindVisionCamera("cam0", cfg)


def test_opens_grabs_and_closes(fake_sdk):
    """一条龙：打开 → 取一帧彩色图 → 关闭。"""
    sdk = fake_sdk()
    cam = make_cam()
    cam.open()
    assert cam.is_open
    img = cam.grab(1.0)
    assert img is not None and img.data.shape == (4, 8, 3)     # BGR
    assert img.data[0, 0, 0] == 1 and img.data[3, 0, 0] == 4   # 行号对得上，没有错位
    cam.close()
    assert not cam.is_open
    kinds = [c[0] for c in sdk.calls]
    assert kinds.count("init") == 1 and "play" in kinds and "uninit" in kinds
    assert "release" in kinds                                  # 每帧都要还回去，否则缓冲会耗尽
    assert "free" in kinds                                     # 对齐分配的缓冲也要释放


def test_mono_camera_gives_single_channel(fake_sdk):
    fake_sdk(mono=True)
    cam = make_cam()
    cam.open()
    img = cam.grab(1.0)
    assert img is not None and img.data.ndim == 2 and img.data.shape == (4, 8)
    cam.close()


def test_selects_camera_by_serial_name_model_or_index(fake_sdk):
    """source 支持序列号 / 友好名 / 型号 / 索引，和海康那个后端保持一致。"""
    for want, expect in (("SN002", "SN002"), ("相机乙", "SN002"), ("MV-B", "SN002"),
                         ("1", "SN002"), ("", "SN001"), ("0", "SN001")):
        sdk = fake_sdk()
        cam = make_cam(source=want)
        cam.open()
        assert ("init", expect) in sdk.calls, f"source={want!r} 选错了相机"
        cam.close()


def test_unknown_camera_says_what_is_available(fake_sdk):
    fake_sdk()
    cam = make_cam(source="不存在的相机")
    with pytest.raises(CameraError) as e:
        cam.open()
    assert "相机甲" in str(e.value) and "相机乙" in str(e.value)   # 报错里列出可用的


def test_settings_map_to_the_vendor_api(fake_sdk):
    """曝光/增益/触发要映射到 mvsdk 自己的函数，而不是 GenICam 那套特性名。"""
    sdk = fake_sdk()
    cam = make_cam(exposure_us=5000, gain=2.5, trigger_mode="software")
    cam.open()
    assert ("trigger_mode", 1) in sdk.calls                     # 0=连续 1=软触发 2=硬触发
    assert ("exposure", 5000.0) in sdk.calls
    assert ("gain", 2.5) in sdk.calls
    assert ("ae", 0) in sdk.calls                               # 设曝光前必须关自动曝光
    cam.software_trigger()
    assert ("soft_trigger",) in sdk.calls
    cam.close()


def test_hardware_and_free_run_trigger_modes(fake_sdk):
    for mode, want in (("hardware", 2), ("off", 0)):
        sdk = fake_sdk()
        cam = make_cam(trigger_mode=mode)
        cam.open()
        assert ("trigger_mode", want) in sdk.calls
        cam.close()


def test_keep_does_not_touch_the_trigger_mode(fake_sdk):
    """keep＝沿用相机当前设置，不该去改它。"""
    sdk = fake_sdk()
    cam = make_cam(trigger_mode="keep")
    cam.open()
    assert not any(c[0] == "trigger_mode" for c in sdk.calls)
    cam.close()


def test_timeout_returns_none_instead_of_raising(fake_sdk):
    """取图超时是产线常态（等硬触发），要返回 None 让上层处理，不能抛异常。"""
    fake_sdk(fail_timeout=True)
    cam = make_cam()
    cam.open()
    assert cam.grab(0.1) is None
    cam.close()


def test_image_is_flipped_only_on_windows(fake_sdk, monkeypatch):
    """SDK 在 Windows 上输出自下而上的位图，不翻转整幅图是倒的；Linux 上不该翻。"""
    import platform
    for system, flipped in (("Windows", True), ("Linux", False)):
        sdk = fake_sdk()
        monkeypatch.setattr(platform, "system", lambda s=system: s)
        cam = make_cam()
        cam.open()
        cam.grab(1.0)
        assert any(c[0] == "flip" for c in sdk.calls) is flipped, system
        cam.close()


def test_missing_sdk_explains_how_to_install(monkeypatch):
    """没装 SDK 时报错要说清楚去哪儿找 mvsdk.py。"""
    from cvflow.camera import mindvision_cam
    monkeypatch.setattr(mindvision_cam, "_sdk", None)
    monkeypatch.setitem(sys.modules, "mvsdk", None)           # 让 import mvsdk 失败
    monkeypatch.setattr(mindvision_cam, "_SDK_ROOTS", ["/不存在的目录"])
    with pytest.raises(CameraError) as e:
        mindvision_cam.load_sdk()
    msg = str(e.value)
    assert "mvsdk" in msg and "MVSDK_PATH" in msg and "sdk_path" in msg


def test_enumerate_lists_cameras_for_the_search_dialog(fake_sdk):
    """"搜索相机"要能列出迈德威视的设备。"""
    fake_sdk()
    from cvflow.camera.mindvision_cam import enumerate_mindvision
    devs = enumerate_mindvision()
    assert [d.serial for d in devs] == ["SN001", "SN002"]
    assert devs[0].user_name == "相机甲" and devs[0].source == "mindvision"
    assert devs[0].extra["port"] == "USB3.0"


def test_registered_as_a_camera_kind():
    from cvflow.camera.manager import CAMERA_KINDS
    assert "mindvision" in CAMERA_KINDS


# ==================================================== OpenCV 后端选择与诊断命令
def test_opencv_backend_names_map_to_opencv_constants():
    """采集后端的名字要对上 OpenCV 的常量：Windows 默认走 MSMF，只认 UVC；
    厂商注册的 DirectShow 滤镜（迈德威视的 MindVision.ax）只有 dshow 看得见。"""
    import cv2
    from cvflow.camera.opencv_cam import BACKENDS
    assert BACKENDS["dshow"] == getattr(cv2, "CAP_DSHOW", 700)
    assert BACKENDS["msmf"] == getattr(cv2, "CAP_MSMF", 1400)
    assert BACKENDS["auto"] == 0


def test_opencv_rejects_unknown_backend():
    from cvflow.camera.manager import create_camera
    cam = create_camera("opencv", "c", {"source": 0, "backend": "没这个后端"})
    with pytest.raises(CameraError) as e:
        cam.open()
    assert "未知的采集后端" in str(e.value)


def test_opencv_failure_hints_at_dshow(monkeypatch):
    """用默认后端按设备号打不开时，要提示可能得换 dshow——这正是迈德威视相机的情形。"""
    import cv2
    from cvflow.camera.manager import create_camera

    class Dead:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: Dead())
    cam = create_camera("opencv", "c", {"source": 0, "backend": "auto"})
    with pytest.raises(CameraError) as e:
        cam.open()
    assert "dshow" in str(e.value)


def test_cameras_command_reports_every_route(capsys, monkeypatch):
    """cvflow cameras 要把每条取图路线分别报一遍，并在缺 mvsdk 时说清它在哪个包里。"""
    from cvflow import cli
    from cvflow.camera import mindvision_cam
    monkeypatch.setattr(mindvision_cam, "sdk_available", lambda: False)
    monkeypatch.setattr("cvflow.camera.opencv_cam.probe_indices", lambda b, n: [] if b != "auto" else [0])
    assert cli.main(["cameras", "--probe", "2"]) == 0
    out = capsys.readouterr().out
    assert "OpenCV" in out and "迈德威视" in out and "海康" in out
    assert "设备号 0" in out                                  # 探到的设备号要列出来
    assert "mvsdk" in out and "Python Demo" in out            # 告诉用户去哪个包里找


# ==================================================== 颜色从厂商软件存的配置文件来
def _config_file(tmp_path):
    f = tmp_path / "cam.config"
    f.write_text("fake", encoding="utf-8")
    return str(f)


def test_loads_the_config_file(fake_sdk, tmp_path):
    """白平衡、颜色这些都在厂商软件存的 .config 里，打开相机时整套交给 SDK 加载。"""
    path = _config_file(tmp_path)
    sdk = fake_sdk()
    cam = make_cam(param_file=path)
    cam.open()
    assert ("load_file", path) in sdk.calls
    cam.close()


def test_without_a_config_file_nothing_is_loaded(fake_sdk):
    sdk = fake_sdk()
    cam = make_cam()
    cam.open()
    assert not any(c[0] in ("load_file", "load_team") for c in sdk.calls)
    cam.close()


def test_missing_config_file_is_an_error(fake_sdk, tmp_path):
    sdk = fake_sdk()
    cam = make_cam(param_file=str(tmp_path / "没有这个文件.config"))
    with pytest.raises(CameraError) as e:
        cam.open()
    assert "找不到配置文件" in str(e.value)
    assert ("uninit",) in sdk.calls                        # 开到一半失败要把相机关掉，不占着


def test_config_file_loads_before_format_and_exposure(fake_sdk, tmp_path):
    """配置文件里也带输出格式和曝光，所以必须先加载、再设我们自己的，否则会被覆盖回去。"""
    sdk = fake_sdk()
    cam = make_cam(param_file=_config_file(tmp_path), exposure_us=3000)
    cam.open()
    order = [c[0] for c in sdk.calls]
    assert order.index("load_file") < order.index("fmt")
    assert order.index("load_file") < order.index("exposure")
    cam.close()


def test_white_balance_is_never_touched(fake_sdk):
    """白平衡只从配置文件来：这边一个白平衡的函数都不调，旧方案里留下的白平衡设置也不理。"""
    sdk = fake_sdk()
    cam = make_cam(wb_mode="manual", wb_gain="1.0,1.0,1.6", param_group="A")
    cam.open()
    cam.grab(0.1)
    assert not any(c[0] in ("wb_mode", "wb_once", "wb_gain", "load_team") for c in sdk.calls)
    cam.close()


def test_camera_node_passes_the_config_file_through(tmp_path):
    """配置文件得真从节点传到相机那边，否则界面上选了也没用。"""
    from cvflow.operators.source import CameraSource
    path = _config_file(tmp_path)
    node = CameraSource("n1")
    node.set("kind", "mindvision")
    node.set("param_file", path)
    cfg = node._config()
    assert cfg["param_file"] == path
    assert not ({"wb_mode", "wb_gain", "param_group"} & set(cfg))


def test_old_solution_with_removed_white_balance_params_still_loads():
    """以前存的方案里带着已经删掉的白平衡 / 参数组设置，打开时不能报错。"""
    from cvflow.operators.source import CameraSource
    node = CameraSource.from_dict({"id": "n1", "name": "相机", "values": {
        "kind": "mindvision", "camera": "cam1", "wb_mode": "manual", "wb_gain": "1,1,1.6", "param_group": "A"}})
    assert node.get("camera") == "cam1" and node.get("kind") == "mindvision"
    assert not ({"wb_mode", "wb_gain", "param_group"} & set(node._config()))


# ==================================================== 参数按相机类型露面
def test_camera_params_are_filtered_by_camera_kind():
    """选了哪种相机就只留哪种用得上的参数——别让客户在一堆厂商专有项里找。"""
    from cvflow.operators.source import CameraSource
    node = CameraSource("n")
    names = lambda: {p.name for p in node.visible_params()}

    node.set("kind", "folder")
    assert not (names() & {"backend", "cti", "sdk_path", "user_set", "param_file", "exposure_us"})

    node.set("kind", "mindvision")
    assert {"param_file", "sdk_path", "exposure_us"} <= names()
    assert not (names() & {"cti", "backend", "user_set"})   # 这几样迈德威视用不上

    node.set("kind", "hik")
    assert {"user_set", "sdk_path"} <= names()
    assert not (names() & {"param_file", "cti", "backend"})

    node.set("kind", "genicam")
    assert {"cti", "user_set", "features"} <= names()

    node.set("kind", "opencv")
    assert "backend" in names() and not (names() & {"cti", "sdk_path", "param_file"})
    assert "exposure_us" in names()

    # 白平衡不在节点上调（在厂商软件里调好、存下来），所以哪种相机都没有这几项
    assert not ({"wb_mode", "wb_gain", "param_group"} & {p.name for p in CameraSource.params})


def test_hidden_params_still_have_values():
    """只是不显示，取值照常在——节点代码读到的永远是完整的一套。"""
    from cvflow.operators.source import CameraSource
    node = CameraSource("n")
    node.set("kind", "folder")
    assert "user_set" not in {p.name for p in node.visible_params()}
    assert node.get("user_set") == "keep"
    assert node._config()["user_set"] == "keep"


def test_changing_the_camera_kind_triggers_a_panel_rebuild():
    """改了相机类型，面板得知道要整块重建，否则藏起来的参数还挂在那儿。"""
    from cvflow.operators.source import CameraSource
    node = CameraSource("n")
    assert [p.name for p in node.params_watching("kind")]
    assert node.params_watching("exposure_us") == []


def test_enum_choices_are_shown_in_chinese_but_stored_raw():
    """下拉框翻译只管显示：存进方案文件的必须还是原始取值。"""
    from cvflow.ui.i18n import tr_choice
    assert tr_choice("trigger_mode", "hardware") == "硬触发"
    assert tr_choice("kind", "mindvision") == "迈德威视"
    # 同名参数在不同节点上含义不同，按参数名分域查，不会串味
    assert tr_choice("method", "linear") == "线性拉伸"
    assert tr_choice("interpolation", "linear") == "双线性"
    assert tr_choice("mode", "list") == "全部（不分层）"
    # 表里没有的原样返回，插件自定义的选项不会出错
    assert tr_choice("没这个参数", "whatever") == "whatever"


def test_every_enum_choice_has_a_chinese_label():
    """新加 enum 选项忘了配翻译，这条会拦住——只放过符号和专有名词。"""
    import re
    import cvflow.operators  # noqa: F401
    from cvflow.core.registry import registry
    from cvflow.ui.i18n import tr_choice
    keep_as_is = {"BGR", "RGB", "HSV", "HLS", "Lab", "NCHW", "NHWC",
                  "PNG", "JPG", "BMP", "CPU", "TensorRT", "FFmpeg", "GStreamer"}
    missing = set()
    for cls in registry.all():
        if not cls.__module__.startswith("cvflow.operators"):
            continue                                        # 第三方插件自己的选项不强求
        for p in getattr(cls, "params", []):
            if p.kind != "enum":
                continue
            for c in p.choices:
                shown = tr_choice(p.name, str(c))
                if shown in keep_as_is or not re.search(r"[A-Za-z]{2}", shown):
                    continue
                if re.search(r"[一-鿿]", shown):     # 带中文说明就算翻过了
                    continue
                missing.add(f"{p.name}.{c}")
    assert not missing, f"这些选项还没有中文：{sorted(missing)}"


# ==================================================== 设置了没生效要说出来
def test_rejected_setting_is_an_error_not_a_silent_no_op(fake_sdk):
    """SDK 的设置类函数失败时可能只返回错误码、不抛异常。不看返回值的话，现场就是"设了没反应也不报错"。"""
    sdk = fake_sdk()
    sdk.CameraSetExposureTime = lambda hc, v: -4
    sdk.CameraGetErrorString = lambda code: "不支持的参数".encode("gbk")
    cam = make_cam(exposure_us=3000)
    with pytest.raises(CameraError) as e:
        cam.open()
    msg = str(e.value)
    assert "设置曝光时间失败" in msg and "不支持的参数" in msg and "-4" in msg
    assert ("uninit",) in sdk.calls                        # 开到一半失败要把相机关掉，不占着

    for name, cfg, want in (("CameraSetTriggerMode", {"trigger_mode": "software"}, "设置触发方式失败"),
                            ("CameraSetAnalogGainX", {"gain": 2.0}, "设置增益失败"),
                            ("CameraSetIspOutFormat", {}, "设置输出格式失败")):
        sdk = fake_sdk()
        setattr(sdk, name, lambda *a: -1)
        with pytest.raises(CameraError) as e:
            make_cam(**cfg).open()
        assert want in str(e.value) and "错误码 -1" in str(e.value), name


def test_config_file_that_did_not_load_is_an_error(fake_sdk, tmp_path):
    """配置文件没加载上，相机就停在别的参数上，颜色自然不对——这种失败不能悄悄过去。"""
    sdk = fake_sdk()
    sdk.CameraReadParameterFromFile = lambda hc, path: -6
    with pytest.raises(CameraError) as e:
        make_cam(param_file=_config_file(tmp_path)).open()
    assert "加载配置文件" in str(e.value) and "错误码 -6" in str(e.value)

    sdk = fake_sdk()                                       # 老版本 SDK 没有这个函数，也不能当没这回事
    del sdk.CameraReadParameterFromFile
    with pytest.raises(CameraError) as e:
        make_cam(param_file=_config_file(tmp_path)).open()
    assert "CameraReadParameterFromFile" in str(e.value)


def add_getters(sdk, **state):
    """给假 SDK 配上读状态的函数。"""
    st = {"trigger": 0, "ae": 1, "exposure": 30000.0, "gain": 2.0, "rgb": (118, 100, 160), "mirror": (0, 0)}
    st.update(state)
    sdk.CameraGetTriggerMode = lambda hc: st["trigger"]
    sdk.CameraGetAeState = lambda hc: st["ae"]
    sdk.CameraGetExposureTime = lambda hc: st["exposure"]
    sdk.CameraGetAnalogGainX = lambda hc: st["gain"]
    sdk.CameraGetGain = lambda hc: st["rgb"]
    sdk.CameraGetMirror = lambda hc, d: st["mirror"][d]    # 真 SDK 返回 0/1：0=水平 1=垂直
    return st


def test_opening_logs_what_the_camera_actually_runs_with(fake_sdk, caplog, tmp_path):
    """打开时把相机实际用的那一套读回来写进日志：和厂商软件里的数一对，就知道配置文件加载上没有。"""
    path = _config_file(tmp_path)
    sdk = fake_sdk()
    add_getters(sdk, trigger=1, ae=1, exposure=1200000.0, mirror=(1, 0))
    cam = make_cam(param_file=path)
    with caplog.at_level("INFO", logger="cvflow.camera"):
        cam.open()
    line = next(r.getMessage() for r in caplog.records if "已打开" in r.getMessage())
    for want in (f"配置文件 {path}", "触发=软触发", "曝光=1200 毫秒（自动曝光）", "增益=2 倍", "R/G/B 增益=118/100/160",
                 "软件镜像=左右"):
        assert want in line, want
    cam.close()

    sdk = fake_sdk()                                       # 没选配置文件也要说清楚用的是哪一套
    add_getters(sdk)
    caplog.clear()
    cam = make_cam()
    with caplog.at_level("INFO", logger="cvflow.camera"):
        cam.open()
    assert "没有指定配置文件" in next(r.getMessage() for r in caplog.records if "已打开" in r.getMessage())
    cam.close()


@pytest.mark.parametrize("mirror, want", [((0, 0), "软件镜像=关"), ((1, 0), "软件镜像=左右"),
                                          ((0, 1), "软件镜像=上下"), ((1, 1), "软件镜像=左右+上下")])
def test_software_mirror_is_read_back(fake_sdk, mirror, want):
    """软件镜像在电脑上的 SDK 里做，厂商软件里勾了带不过来，只能靠配置文件——读回来才知道文件里有没有。"""
    add_getters(fake_sdk(), mirror=mirror)
    cam = make_cam()
    cam.open()
    assert want in cam.describe_state()
    cam.close()


def test_state_is_described_even_when_the_sdk_has_no_getters(fake_sdk):
    """各版本 SDK 接口有出入：读不出来的项略过，不能因为多看一眼把相机开挂了。"""
    fake_sdk()
    cam = make_cam()
    cam.open()
    assert cam.describe_state() == "这个版本的 SDK 读不出相机状态"
    cam.close()
    assert cam.describe_state() == "相机没有打开"


def test_slow_frame_says_where_the_time_went(fake_sdk, caplog, monkeypatch):
    from cvflow.camera import mindvision_cam
    monkeypatch.setattr(mindvision_cam, "_SLOW_GRAB_S", 0.0)       # 让每一帧都算"慢"
    sdk = fake_sdk()
    st = add_getters(sdk, trigger=0, ae=1, exposure=1100000.0)
    cam = make_cam()
    cam.open()
    with caplog.at_level("INFO", logger="cvflow.camera"):
        cam.grab(0.1)
        cam.grab(0.1)                                              # 连着慢只报一次，不刷屏
    hits = [r.getMessage() for r in caplog.records if "等相机出图用了" in r.getMessage()]
    assert len(hits) == 1 and "当前曝光 1100 毫秒（自动曝光开着）" in hits[0]

    st["trigger"] = 2                                              # 硬触发：等信号本来就要等，不算慢
    cam._slow_told = 0.0
    caplog.clear()
    with caplog.at_level("INFO", logger="cvflow.camera"):
        cam.grab(0.1)
    assert not [r for r in caplog.records if "等相机出图用了" in r.getMessage()]
    cam.close()


def test_failed_image_processing_is_not_passed_off_as_a_frame(fake_sdk):
    sdk = fake_sdk()
    sdk.CameraImageProcess = lambda hc, raw, buf, head: -1
    cam = make_cam()
    cam.open()
    with pytest.raises(CameraError) as e:
        cam.grab(0.1)
    assert "图像处理失败" in str(e.value)
    assert ("release",) in sdk.calls                       # 出错也要把相机的缓冲还回去
    cam.close()


def test_failed_soft_trigger_is_reported(fake_sdk):
    sdk = fake_sdk()
    sdk.CameraSoftTrigger = lambda hc: -1
    cam = make_cam(trigger_mode="software")
    cam.open()
    with pytest.raises(CameraError) as e:
        cam.software_trigger()
    assert "软触发失败" in str(e.value)
    cam.close()


# ==================================================== 相机被反复关开要看得见
def _folder_with_image(tmp_path, name):
    import cv2
    d = tmp_path / name
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), np.zeros((4, 4, 3), np.uint8))
    return str(d)


def test_two_nodes_fighting_over_one_camera_name_is_reported(tmp_path, caplog):
    """两个设置不同的节点共用一个相机名，会轮流把相机关掉重开：流程照样跑，只是每张图多花一次开相机的时间。"""
    from cvflow.camera.manager import CameraManager
    mgr = CameraManager()
    a = {"source": _folder_with_image(tmp_path, "a"), "exposure_us": 1000}
    b = {"source": _folder_with_image(tmp_path, "b"), "exposure_us": 2000}
    with caplog.at_level("WARNING", logger="cvflow.camera"):
        cam_a = mgr.get_or_create("cam0", "folder", a, owner=("n1", "相机1"))
        cam_a.grab(0.1)
        cam_b = mgr.get_or_create("cam0", "folder", b, owner=("n2", "相机2"))
        assert cam_b is not cam_a and not cam_a.is_open        # 前一个节点的相机被关掉了
        mgr.get_or_create("cam0", "folder", a, owner=("n1", "相机1"))
    hits = [r.getMessage() for r in caplog.records if "共用" in r.getMessage()]
    assert len(hits) == 1                                      # 来回抢只提醒一次，不刷屏
    assert "相机1" in hits[0] and "相机2" in hits[0] and "来源" in hits[0] and "曝光时间" in hits[0]
    mgr.close_all()


def test_editing_one_node_or_sharing_identical_settings_is_not_a_clash(tmp_path, caplog):
    from cvflow.camera.manager import CameraManager
    mgr = CameraManager()
    src = _folder_with_image(tmp_path, "a")
    with caplog.at_level("WARNING", logger="cvflow.camera"):
        mgr.get_or_create("cam0", "folder", {"source": src, "exposure_us": 1000}, owner=("n1", "相机1"))
        mgr.get_or_create("cam0", "folder", {"source": src, "exposure_us": 2000}, owner=("n1", "相机1"))  # 改参数
        mgr.get_or_create("cam0", "folder", {"source": src, "exposure_us": 2000}, owner=("n2", "相机2"))  # 设置一样
    assert not [r for r in caplog.records if "共用" in r.getMessage()]
    mgr.close_all()


def test_camera_node_tells_the_manager_who_is_asking(tmp_path, monkeypatch):
    from cvflow.operators import source
    seen = []
    real = source.camera_manager.get_or_create

    def spy(name, kind, config=None, owner=None):
        seen.append(owner)
        return real(name, kind, config, owner=owner)

    monkeypatch.setattr(source.camera_manager, "get_or_create", spy)
    node = source.CameraSource("相机1")
    node.set("camera", "_who_asks")
    node.set("source", _folder_with_image(tmp_path, "a"))
    try:
        node.setup()
        assert seen == [(node.id, node.name)]
    finally:
        node.teardown()


def test_opening_inside_a_grab_is_logged_with_its_duration(tmp_path, caplog):
    """开相机的时间算在那一次取图里。只该头一帧碰上；每帧都有这一行，就是相机在被反复关开。"""
    from cvflow.camera.manager import create_camera
    cam = create_camera("folder", "cam0", {"source": _folder_with_image(tmp_path, "a")})
    with caplog.at_level("INFO", logger="cvflow.camera"):
        cam.grab(0.1)
        cam.grab(0.1)
    assert len([r for r in caplog.records if "先打开用了" in r.getMessage()]) == 1
    cam.close()


# ==================================================== 几条流程用同一台实体相机（生产 + 自动标定）
@pytest.fixture
def exclusive_sdk(fake_sdk):
    """像真 SDK 一样独占：同一台相机没关就再开一次，报 -45 禁止访问。"""
    from cvflow.camera import base, camera_manager
    camera_manager.close_all()
    base._holders.clear()
    sdk = fake_sdk()
    sdk.held, sdk.opened, sdk.hw = {}, [], []          # 句柄→序列号 / 打开过的 / 待来的硬触发帧
    sdk.mode = {}

    def init(dev, a, b):
        sn = dev.GetSn().decode()
        if sn in sdk.held.values():
            raise sdk.CameraException(-45, "禁止访问")
        sdk.opened.append(sn)
        sdk.held[len(sdk.opened)] = sn
        return len(sdk.opened)

    def uninit(h):
        assert h in sdk.held
        del sdk.held[h]

    grab = sdk.CameraGetImageBuffer

    def get(h, ms):
        assert h in sdk.held, "相机已经关了还在取图"
        if sdk.mode.get(h) == 2:
            if not _wait(lambda: sdk.hw, ms / 1000):       # 等满超时，和真 SDK 一样
                raise sdk.CameraException(sdk.CAMERA_STATUS_TIME_OUT, "timeout")
            sdk.hw.pop()
        return grab(h, ms)

    sdk.CameraInit, sdk.CameraUnInit, sdk.CameraGetImageBuffer = init, uninit, get
    sdk.CameraSetTriggerMode = lambda h, m: sdk.mode.__setitem__(h, m)
    yield sdk
    camera_manager.close_all()
    base._holders.clear()


def _cam_flow(name, cam, **values):
    from cvflow.core.graph import Graph
    from cvflow.core.runtime import FlowRunner
    from cvflow.operators.source import CameraSource
    g = Graph(name)
    node = CameraSource("相机")                             # 参数是节点 id：各流程故意相同，复制的流程就是这样
    for k, v in {"camera": cam, "kind": "mindvision", "source": "SN001", **values}.items():
        node.set(k, v)
    g.add_node(node)
    return FlowRunner(g)


def _wait(cond, timeout=5.0):
    import time
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _ok(runner):
    r = runner.trigger(wait=True, timeout=10)
    assert r is not None and r.ok, r and [n.error for n in r.node_results.values()]


def test_two_flows_same_settings_share_one_handle(exclusive_sdk):
    """相机名不同、设置一样：共用一个句柄，切换流程不重开相机。"""
    prod, calib = _cam_flow("三工位", "cam1"), _cam_flow("标定", "calib1")
    try:
        assert prod.start() == [] and calib.start() == []
        for r in (prod, calib, prod):
            _ok(r)
        assert exclusive_sdk.opened == ["SN001"]
        prod.stop()
        _ok(calib)                                         # 一条流程停了，不能把另一条还用着的关掉
        assert exclusive_sdk.opened == ["SN001"]
    finally:
        prod.stop()
        calib.stop()
    assert not exclusive_sdk.held                          # 都停了要真的放开，厂商软件才打得开


def test_two_flows_different_settings_take_turns(exclusive_sdk):
    """设置不同：启动时不抢、不报错，取图时接手；来源写法不同（序列号 / 索引）也认得出是同一台。"""
    prod = _cam_flow("三工位", "cam1")
    calib = _cam_flow("标定", "calib1", source="0", exposure_us=9000.0, trigger_mode="software")
    try:
        assert prod.start() == [] and calib.start() == []
        assert exclusive_sdk.opened == ["SN001"]           # 标定流程启动时没有把生产的相机抢走
        for r in (prod, calib, calib, prod):
            _ok(r)
        assert len(exclusive_sdk.opened) == 3              # 只在换人时重开
    finally:
        prod.stop()
        calib.stop()
    assert not exclusive_sdk.held


def test_concurrent_flows_never_deadlock_or_use_a_closed_camera(exclusive_sdk):
    import threading
    a = _cam_flow("a", "cam1")
    b = _cam_flow("b", "calib1", exposure_us=9000.0)
    results = []

    def spin(r):
        for _ in range(30):
            results.append(r.trigger(wait=True, timeout=10))
    try:
        a.start(), b.start()
        ts = [threading.Thread(target=spin, args=(r,), daemon=True) for r in (a, b)]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        assert len(results) == 60 and all(r is not None and r.ok for r in results)
    finally:
        a.stop()
        b.stop()


@pytest.mark.parametrize("calib_cfg", [{"trigger_mode": "software", "exposure_us": 9000.0},
                                       {"trigger_mode": "hardware", "exposure_us": 9000.0},   # 也勾着来图自动运行
                                       {"trigger_mode": "hardware"}])                         # 和生产完全一样
def test_calibration_borrows_from_a_hardware_triggered_flow(exclusive_sdk, calib_cfg):
    """生产流程在守硬触发：标定借用一帧再还，之后硬触发照常驱动生产，帧不会跑进标定流程。"""
    sdk = exclusive_sdk
    prod = _cam_flow("三工位", "cam1", trigger_mode="hardware")
    calib = _cam_flow("标定", "calib1", **calib_cfg)
    calib_node = next(iter(calib.graph.nodes.values()))
    try:
        assert prod.start() == []
        assert _wait(lambda: next(iter(prod.graph.nodes.values()))._listen_cam is not None)
        assert calib.start() == []
        if calib_cfg["trigger_mode"] == "hardware":
            assert _wait(lambda: calib_node._listen_denied)
        sdk.hw.append(1)
        assert _wait(lambda: prod.stats.count == 1)
        assert calib.stats.count == 0
        calib.trigger()
        if calib_cfg["trigger_mode"] == "hardware":        # 标定等的也是外部信号
            import time
            time.sleep(0.3)
            sdk.hw.append(1)
        assert _wait(lambda: calib.stats.count == 1)
        assert calib.last_result.ok, [n.error for n in calib.last_result.node_results.values()]
        assert _wait(lambda: len(sdk.held) == 1)
        sdk.hw.append(1)
        assert _wait(lambda: prod.stats.count == 2)        # 还回来了，生产继续
        assert calib.stats.count == 1
    finally:
        prod.stop()
        calib.stop()
    assert not sdk.held


def test_connection_test_does_not_steal_a_running_camera(exclusive_sdk):
    from cvflow.camera import test_camera as check
    prod = _cam_flow("三工位", "cam1")
    try:
        prod.start()
        ok, msg = check("mindvision", "SN001")
        assert not ok and "cam1" in msg
        _ok(prod)
        assert exclusive_sdk.opened == ["SN001"]
    finally:
        prod.stop()
