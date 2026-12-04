"""海康 MVS 后端的 SDK 装载路径测试（找模块、挂运行库、报错怎么说）。

手上没有这台相机，但"装没装上"这条路最容易在现场出事，而且和硬件无关：
MvImport 是普通的 .py，可以造一个替身顶上去，连「模块找到了但运行库加载不了」
（打包版报 PyInstallerImportError 的那种）都能在这里复现。
"""
from __future__ import annotations

import sys

import pytest

from cvflow.camera import hik_cam
from cvflow.camera.base import CameraError


@pytest.fixture()
def clean_sdk_state(monkeypatch):
    """每个用例都从"还没装载过"开始，并且不把 sys.path / sys.modules 留给下一个用例。"""
    monkeypatch.setattr(hik_cam, "_mv", None)
    monkeypatch.setattr(hik_cam, "_runtime_tried", set())
    monkeypatch.setattr(hik_cam, "_SDK_ROOTS", [])
    monkeypatch.setattr(hik_cam, "_RUNTIME_ROOTS", [])
    path, mods = list(sys.path), dict(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - set(mods):
        del sys.modules[name]


def _fake_mvimport(tmp_path, body: str):
    """造一个顶替 MvCameraControl_class 的目录，返回这个目录。"""
    d = tmp_path / "MvImport"
    d.mkdir()
    (d / "MvCameraControl_class.py").write_text(body, encoding="utf-8")
    return str(d)


def test_runtime_dir_found_under_the_given_root(tmp_path, clean_sdk_state):
    """运行库目录按架构子目录找，sdk_path 填到 Runtime 这一级也认。"""
    sub = hik_cam._runtime_subdirs()[0]
    d = tmp_path / "Runtime" / sub
    d.mkdir(parents=True)
    (d / hik_cam._LIB_NAME).write_bytes(b"")
    assert hik_cam._runtime_dirs(str(tmp_path / "Runtime")) == [str(d)]
    assert hik_cam._runtime_dirs(str(tmp_path / "没这个目录")) == []


def test_runtime_search_path_is_opened_before_the_module_is_imported(tmp_path, monkeypatch, clean_sdk_state):
    """顺序不能反：模块一导入就会去加载运行库，搜索路径必须在那之前挂好。"""
    log = tmp_path / "order.txt"
    monkeypatch.setenv("CVFLOW_TEST_ORDER", str(log))
    monkeypatch.setattr(hik_cam, "_open_runtime_search_path",
                        lambda extra="": log.open("a").write("runtime\n"))
    hik_cam._SDK_ROOTS.append(_fake_mvimport(
        tmp_path, "import os\nopen(os.environ['CVFLOW_TEST_ORDER'], 'a').write('import\\n')\n"))
    hik_cam.load_sdk()
    assert log.read_text().split() == ["runtime", "import"]


def test_dll_load_failure_says_it_is_the_runtime_not_a_missing_mvs(tmp_path, clean_sdk_state):
    """模块找到了、运行库没加载上（打包版的 PyInstallerImportError 就是这种）：

    报错要指向运行库目录和 MVCAM_COMMON_RUNENV，而不是再劝一遍「请安装 MVS」；
    而且这种 OSError 不能漏出去——sdk_available() 还得照常回 False。
    """
    rt = tmp_path / "Runtime" / hik_cam._runtime_subdirs()[0]
    rt.mkdir(parents=True)
    (rt / hik_cam._LIB_NAME).write_bytes(b"")
    hik_cam._RUNTIME_ROOTS.append(str(tmp_path / "Runtime"))
    hik_cam._SDK_ROOTS.append(_fake_mvimport(
        tmp_path, "raise OSError(\"Failed to load dynlib/dll 'MvCameraControl.dll'\")\n"))

    with pytest.raises(CameraError) as e:
        hik_cam.load_sdk()
    msg = str(e.value)
    assert hik_cam._LIB_NAME in msg and "MVCAM_COMMON_RUNENV" in msg and str(rt) in msg
    assert "请先安装 MVS" not in msg
    assert hik_cam.sdk_available() is False


def test_missing_module_explains_how_to_install(clean_sdk_state):
    """真的没装 MVS 时，报错要说清去哪儿找 MvImport。"""
    hik_cam._SDK_ROOTS.append("/不存在的目录")
    with pytest.raises(CameraError) as e:
        hik_cam.load_sdk()
    msg = str(e.value)
    assert "MvCameraControl_class" in msg and "MVCAM_SDK_PATH" in msg and "sdk_path" in msg


def test_sdk_module_is_cached_after_a_successful_load(tmp_path, clean_sdk_state):
    hik_cam._SDK_ROOTS.append(_fake_mvimport(tmp_path, "MV_GIGE_DEVICE = 1\n"))
    mv = hik_cam.load_sdk()
    assert mv.MV_GIGE_DEVICE == 1
    assert hik_cam.load_sdk() is mv
    assert hik_cam.sdk_available() is True


# ---- 枚举特性：触发选择、被拒时的提示（用假的 MVS 句柄，没有真相机）----

class _EnumValue:
    def __init__(self):
        self.nCurValue = 0
        self.nSupportedNum = 0
        self.nSupportValue = [0] * 64


class _EnumEntry:
    def __init__(self):
        self.nValue = 0
        self.chSymbolic = b""


class _FakeMv:
    MVCC_ENUMVALUE = _EnumValue
    MVCC_ENUMENTRY = _EnumEntry


class _FakeHandle:
    """只认枚举的 MVS 句柄：enums = {特性名: [当前值, [可选值...]]}，按下标当数值。"""

    def __init__(self, enums):
        self.enums = enums
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    def MV_CC_SetEnumValueByString(self, name, value):
        self.calls.append((name, value))
        if name not in self.enums or value not in self.enums[name][1]:
            return 0x80000004
        self.enums[name][0] = value
        return 0

    def MV_CC_GetEnumValue(self, name, ev):
        if name not in self.enums:
            return 0x80000001
        cur, opts = self.enums[name]
        ev.nCurValue = opts.index(cur)
        ev.nSupportedNum = len(opts)
        ev.nSupportValue[:len(opts)] = range(len(opts))
        return 0

    def MV_CC_GetEnumEntrySymbolic(self, name, e):
        e.chSymbolic = self.enums[name][1][e.nValue].encode()
        return 0

    def MV_CC_StopGrabbing(self):
        return 0

    def MV_CC_CloseDevice(self):
        self.closed = True
        return 0

    def MV_CC_DestroyHandle(self):
        return 0


def _cam_with(enums):
    cam = hik_cam.HikCamera("cam1", {})
    cam._cam, cam._mv = _FakeHandle(enums), _FakeMv
    return cam


def test_trigger_selector_moved_to_frame_trigger_before_mode_and_source():
    """相机停在别的触发组时，先切到帧触发再设 TriggerMode / TriggerSource。"""
    cam = _cam_with({"TriggerSelector": ["LineStart", ["FrameBurstStart", "LineStart"]],
                     "TriggerMode": ["Off", ["Off", "On"]],
                     "TriggerSource": ["Software", ["Line0", "Line2", "Software"]]})
    cam.apply_settings({"trigger_mode": "hardware", "trigger_source": "Line0"})
    assert cam._cam.calls == [("TriggerSelector", "FrameBurstStart"), ("TriggerMode", "On"),
                              ("TriggerSource", "Line0")]


def test_camera_without_trigger_selector_is_left_alone():
    cam = _cam_with({"TriggerMode": ["Off", ["Off", "On"]],
                     "TriggerSource": ["Software", ["Line0", "Software"]]})
    cam.apply_settings({"trigger_mode": "software"})
    assert cam._cam.calls == [("TriggerMode", "On"), ("TriggerSource", "Software")]


def test_rejected_trigger_source_lists_what_the_camera_accepts():
    """MVS 只回 0x80000004，报错里要列出这台相机认的触发源。"""
    cam = _cam_with({"TriggerSelector": ["FrameBurstStart", ["FrameBurstStart"]],
                     "TriggerMode": ["Off", ["Off", "On"]],
                     "TriggerSource": ["Software", ["Line1", "Line2", "Software"]]})
    with pytest.raises(CameraError) as e:
        cam.apply_settings({"trigger_mode": "hardware", "trigger_source": "Line0"})
    msg = str(e.value)
    assert "0x80000004" in msg and "Line1、Line2、Software" in msg and "FrameBurstStart" in msg
    assert "触发信号线" in msg


def test_trigger_source_case_is_corrected_to_the_camera_spelling():
    cam = _cam_with({"TriggerMode": ["Off", ["Off", "On"]],
                     "TriggerSource": ["Software", ["Line0", "Software"]]})
    cam.apply_settings({"trigger_mode": "hardware", "trigger_source": "line0 "})
    assert cam._cam.enums["TriggerSource"][0] == "Line0"


def test_settings_rejected_on_open_closes_the_handle():
    """设置被拒时要把独占打开的句柄关掉，否则下一次打开报被占用。"""
    handle = _FakeHandle({"AcquisitionMode": ["Continuous", ["Continuous"]],
                          "TriggerMode": ["Off", ["Off", "On"]],
                          "TriggerSource": ["Software", ["Line1", "Software"]]})

    class Mv(_FakeMv):
        MV_GIGE_DEVICE, MV_ACCESS_Exclusive = 1, 1

        @staticmethod
        def MvCamera():
            return handle

    handle.MV_CC_CreateHandle = lambda info: 0
    handle.MV_CC_OpenDevice = lambda mode, key: 0
    cam = hik_cam.HikCamera("cam1", {"trigger_mode": "hardware", "trigger_source": "Line0"})

    class Info:
        nTLayerType = 2

    with pytest.raises(CameraError):
        cam._open_device(Mv, Info())
    assert handle.closed and cam._cam is None and not cam.is_open
