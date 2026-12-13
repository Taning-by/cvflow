import queue
import socket
import struct
import threading
import time

import numpy as np
import pytest

from cvflow.camera import discovery, enumerate_cameras
from cvflow.camera.base import Camera, CameraError
from cvflow.camera import test_camera as camera_test
from cvflow.camera.discovery import GigEDevice, build_discovery_ack, parse_discovery_ack

FAKE = GigEDevice(ip="192.168.1.20", mac="C4:2F:90:11:22:33", subnet="255.255.255.0", manufacturer="Hikrobot",
                  model="MV-CA050-10GM", version="V1.6.2", serial="DA1234567", user_name="cam1")


class FakeGigECamera(threading.Thread):
    """Answers GVCP discovery / readreg / forceip on 127.0.0.1:3956."""

    def __init__(self):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", discovery.GVCP_PORT))
        self.sock.settimeout(0.2)
        self.stop = threading.Event()
        self.forced_ip = None

    def run(self):
        while not self.stop.is_set():
            try:
                data, addr = self.sock.recvfrom(1024)
            except socket.timeout:
                continue
            if len(data) < 8 or data[0] != 0x42:
                continue
            cmd, length, rid = struct.unpack(">HHH", data[2:8])
            if cmd == 0x0002:
                self.sock.sendto(build_discovery_ack(FAKE, rid), addr)
            elif cmd == 0x0080:
                (address,) = struct.unpack(">I", data[8:12])
                value = 0x00010002 if address == 0 else 0
                self.sock.sendto(struct.pack(">HHHH", 0, 0x0081, 4, rid) + struct.pack(">I", value), addr)
            elif cmd == 0x0004:
                self.forced_ip = socket.inet_ntoa(data[8 + 20:8 + 24])
                self.sock.sendto(struct.pack(">HHHH", 0, 0x0005, 0, rid), addr)

    def close(self):
        self.stop.set()
        self.join(1.0)
        self.sock.close()


@pytest.fixture
def fake_cam():
    try:
        cam = FakeGigECamera()
    except OSError as e:
        pytest.skip(f"cannot bind GVCP port: {e}")
    cam.start()
    yield cam
    cam.close()


def test_discovery_packet_roundtrip():
    pkt = build_discovery_ack(FAKE, 9)
    assert struct.unpack(">HHHH", pkt[:8]) == (0, 0x0003, 248, 9)
    d = parse_discovery_ack(pkt[8:])
    assert (d.ip, d.mac, d.manufacturer, d.model, d.serial, d.user_name) == \
        ("192.168.1.20", "C4:2F:90:11:22:33", "Hikrobot", "MV-CA050-10GM", "DA1234567", "cam1")
    assert d.subnet == "255.255.255.0" and d.display_name == "cam1"
    assert parse_discovery_ack(b"\x00" * 10) is None


def test_discover_by_ip_and_connection_test(fake_cam):
    devs = discovery.discover(timeout=0.5, targets=["127.0.0.1"])
    assert len(devs) == 1 and devs[0].serial == "DA1234567" and devs[0].model == "MV-CA050-10GM"
    ok, msg = discovery.test_connection("127.0.0.1", timeout=1.0)
    assert ok and "1.2" in msg
    assert discovery.read_register("127.0.0.1", 0x0000) == 0x00010002
    ok, msg = discovery.test_connection("127.0.0.1" if False else "192.0.2.1", timeout=0.3)
    assert not ok and "无应答" in msg


def test_enumerate_cameras_includes_gvcp(fake_cam):
    devs = enumerate_cameras(timeout=0.5, targets=["127.0.0.1"])
    assert any(d.serial == "DA1234567" and "gvcp" in d.extra.get("sources", []) for d in devs)


def test_test_camera_helper(images_dir):
    ok, msg = camera_test("folder", str(images_dir))
    assert ok
    ok, msg = camera_test("hik", "192.0.2.1")
    assert not ok and "无应答" in msg
    ok, msg = camera_test("folder", "/nonexistent/dir")
    assert not ok


def test_camera_node_software_trigger_and_settings(reg, images_dir):
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph()
    n = g.add_node(reg.create("source.camera", values={"camera": "trig_cam", "kind": "folder", "source": str(images_dir),
                                                       "trigger_mode": "software", "exposure_us": 5000, "gain": 2.0}))
    eng = Engine(g)
    r = eng.run()
    assert r.ok and r.node_results[n.id].outputs["frame_id"] == 1
    eng.teardown_nodes()


# ---------------------------------------------------------------- 硬触发：来图自动运行
class _PulsedCamera(Camera):
    """假的硬触发相机：``pulse()`` 相当于外部信号来了一次，相机出一帧；没信号时取图超时。"""

    kind = "hik"
    made: dict = {}

    def __init__(self, name, config=None):
        super().__init__(name, config)
        self.frames: queue.Queue = queue.Queue()
        _PulsedCamera.made[name] = self

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

    def _grab_raw(self, timeout_s):
        try:
            return self.frames.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def pulse(self, value=0):
        self.frames.put(np.full((4, 4), value, np.uint8))


@pytest.fixture
def pulsed_camera(monkeypatch):
    from cvflow.camera import manager
    monkeypatch.setitem(manager.CAMERA_KINDS, "hik", _PulsedCamera)
    _PulsedCamera.made = {}
    yield _PulsedCamera.made
    manager.camera_manager.close_all()


def _hw_runner(reg, **values):
    from cvflow.core import FlowRunner, Graph
    g = Graph("hw")
    n = g.add_node(reg.create("source.camera", name="相机", values={
        "camera": "hw_cam", "kind": "hik", "trigger_mode": "hardware", "timeout_s": 0.2, **values}))
    return FlowRunner(g), n


def _until(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_hardware_trigger_runs_the_flow_once_per_frame(reg, pulsed_camera):
    """硬触发的节拍在相机那一头：运行模式下来一帧跑一次，没信号时既不跑也不报错。"""
    from cvflow.core import TriggerSource
    runner, node = _hw_runner(reg)
    try:
        assert runner.start() == []
        assert runner.frame_listeners() == [node.id]
        time.sleep(0.5)                                   # 没有触发信号：安静地等，不产生运行
        assert runner.stats.count == 0
        cam = pulsed_camera["hw_cam"]
        for i in range(3):
            cam.pulse(i + 1)
            assert _until(lambda: runner.stats.count == i + 1)
        r = runner.last_result
        assert r.ok and r.trigger.source == TriggerSource.CAMERA
        out = r.node_results[node.id].outputs
        assert out["frame_id"] == 3 and int(out["image"].data[0, 0]) == 3     # 用的就是相机送来的那一帧
        assert "frames" not in r.trigger.to_dict()                            # 图像不进触发记录
    finally:
        runner.stop()
    assert runner.frame_listeners() == []
    assert not pulsed_camera["hw_cam"].is_open


def test_hardware_trigger_listener_is_opt_out_and_only_for_hardware_mode(reg, pulsed_camera):
    for values in ({"run_on_frame": False}, {"trigger_mode": "software"}, {"trigger_mode": "off"}):
        runner, _ = _hw_runner(reg, **values)
        try:
            runner.start()
            assert runner.frame_listeners() == []
        finally:
            runner.stop()


def test_hardware_trigger_manual_run_explains_the_timeout(reg, pulsed_camera):
    """编辑模式下手动点运行：信号没来时的报错要告诉用户硬触发该怎么用。"""
    runner, node = _hw_runner(reg)
    r = runner.run_once()
    assert not r.ok
    assert "硬触发" in r.node_results[node.id].error and "运行模式" in r.node_results[node.id].error
    pulsed_camera["hw_cam"].pulse(7)                      # 信号在等待窗口里到了，手动运行照样能取到
    assert runner.run_once().ok
    runner.engine.teardown_nodes()


def test_hardware_trigger_listener_recovers_after_camera_error(reg, pulsed_camera, monkeypatch):
    """相机一开始没接上（取图报错）：守帧线程隔一会儿重试，接上之后自己恢复，不用重启运行模式。"""
    from cvflow.core import FlowRunner
    monkeypatch.setattr(FlowRunner, "FRAME_RETRY_S", 0.05)
    runner, node = _hw_runner(reg)
    state = {"fail": True, "calls": 0}
    orig = node.wait_frame

    def flaky(timeout_s):
        state["calls"] += 1
        if state["fail"]:
            raise CameraError("MVS：未发现任何相机")
        return orig(timeout_s)

    node.wait_frame = flaky
    try:
        runner.start()
        assert _until(lambda: state["calls"] >= 2)        # 出错后在重试，线程没死
        assert runner.stats.count == 0
        state["fail"] = False                             # 相机接上了
        pulsed_camera["hw_cam"].pulse(1)
        assert _until(lambda: runner.stats.count == 1)
    finally:
        runner.stop()


def test_hardware_trigger_other_runs_wait_for_the_listener_instead_of_grabbing(reg, pulsed_camera):
    """运行模式下守帧线程在跑时又来一次手动 / 通信触发：这次运行等守帧线程把下一帧交给它，
    不自己去相机取图（两个线程抢同一台相机谁拿到全凭运气），而且这一帧只进一次流程。"""
    from cvflow.core import Trigger, TriggerSource
    runner, node = _hw_runner(reg, timeout_s=3.0)
    try:
        runner.start()
        cam = pulsed_camera["hw_cam"]
        grabbers = set()
        orig = cam._grab_raw

        def spy(timeout_s):
            grabbers.add(threading.current_thread().name)
            return orig(timeout_s)

        cam._grab_raw = spy
        done = {}
        t = threading.Thread(target=lambda: done.update(
            r=runner.trigger(Trigger(TriggerSource.MANUAL), wait=True, timeout=10)), daemon=True)
        t.start()
        time.sleep(0.4)                                   # 手动那次运行已经停在相机节点上等帧
        cam.pulse(9)
        t.join(10)
        r = done["r"]
        assert r is not None and r.ok and r.trigger.source == TriggerSource.MANUAL
        assert int(r.node_results[node.id].outputs["image"].data[0, 0]) == 9
        time.sleep(0.4)
        assert runner.stats.count == 1                    # 同一帧没有再另起一次运行
        assert all(name.startswith("frames-") for name in grabbers), grabbers   # 取图的只有守帧线程
        cam.pulse(10)                                     # 之后照常来一帧跑一次
        assert _until(lambda: runner.stats.count == 2)
        assert runner.last_result.trigger.source == TriggerSource.CAMERA
    finally:
        runner.stop()


def test_hardware_trigger_manual_run_in_run_mode_times_out_cleanly(reg, pulsed_camera):
    from cvflow.core import Trigger, TriggerSource
    runner, node = _hw_runner(reg, timeout_s=0.3)
    try:
        runner.start()
        t0 = time.time()
        r = runner.trigger(Trigger(TriggerSource.MANUAL), wait=True, timeout=10)
        assert r is not None and not r.ok and time.time() - t0 < 2.0
        assert "硬触发" in r.node_results[node.id].error
        pulsed_camera["hw_cam"].pulse(1)                  # 超时之后流程没被卡住，来图照常跑
        assert _until(lambda: runner.stats.count == 2 and runner.last_result.ok)
    finally:
        runner.stop()


def test_continuous_mode_steps_aside_for_a_hardware_triggered_camera(reg, pulsed_camera):
    """以前硬触发只能开"连续运行"去撞，没信号时每轮都报"没有取到图像"。现在来图驱动，定时器让路。"""
    runner, _ = _hw_runner(reg, timeout_s=0.1)
    try:
        runner.set_continuous(0.05)
        runner.start()
        time.sleep(0.6)
        assert runner.continuous and runner.stats.count == 0 and runner.stats.error == 0
        pulsed_camera["hw_cam"].pulse(1)
        assert _until(lambda: runner.stats.count == 1)
        assert runner.stats.error == 0
    finally:
        runner.stop()


def test_hardware_trigger_only_runs_its_own_branch(reg, pulsed_camera):
    """两台相机各有触发节点时，哪台来图就只跑哪一路，另一路不被拖去取图。"""
    from cvflow.core import FlowRunner, Graph
    from cvflow.core.node import NodeStatus
    g = Graph("two")
    cams = {}
    for name in ("a", "b"):
        trig = g.add_node(reg.create("source.trigger", name=f"触发{name}"))
        cam = g.add_node(reg.create("source.camera", name=f"相机{name}", values={
            "camera": f"hw_{name}", "kind": "hik", "trigger_mode": "hardware", "timeout_s": 0.2}))
        g.add_link(trig.id, "trigger", cam.id, "trigger")
        cams[name] = cam
    runner = FlowRunner(g)
    try:
        assert runner.start() == []
        assert sorted(runner.frame_listeners()) == sorted(c.id for c in cams.values())
        pulsed_camera["hw_a"].pulse(5)
        assert _until(lambda: runner.last_result is not None)
        time.sleep(0.5)
        r = runner.last_result
        assert r.ok and r.node_results[cams["a"].id].status == NodeStatus.OK
        assert cams["b"].id not in r.node_results or r.node_results[cams["b"].id].status != NodeStatus.OK
        assert runner.stats.count == 1 and runner.stats.error == 0
        pulsed_camera["hw_b"].pulse(6)
        assert _until(lambda: runner.stats.count == 2)
        r = runner.last_result
        assert r.ok and int(r.node_results[cams["b"].id].outputs["image"].data[0, 0]) == 6
    finally:
        runner.stop()


def test_camera_node_setup_does_not_reopen_an_open_camera(reg, pulsed_camera):
    """厂商 SDK 是独占的：相机已经开着时再 open 一次会报"被占用"。"""
    runner, node = _hw_runner(reg)
    opens = []
    node.setup()
    cam = pulsed_camera["hw_cam"]
    orig = cam.open
    cam.open = lambda: (opens.append(1), orig())[1]
    node.setup()
    assert cam.is_open and opens == []
    node.teardown()


class _DeviceCamera(Camera):
    """假的硬触发相机，按序列号（source）区分实体相机：打开要一会儿，没开着时来的触发信号就丢了。"""

    kind = "hik"
    exclusive = True
    OPEN_S = 0.3
    devices: dict = {}                       # 序列号 → 正开着它的那个相机对象

    def __init__(self, name, config=None):
        super().__init__(name, config)
        self.frames: queue.Queue = queue.Queue()

    def open(self):
        with self._own_device(str(self.config.get("source"))):
            time.sleep(self.OPEN_S)
            self.frames = queue.Queue()
            _DeviceCamera.devices[str(self.config.get("source"))] = self
            self.is_open = True

    def close(self):
        if _DeviceCamera.devices.get(str(self.config.get("source"))) is self:
            del _DeviceCamera.devices[str(self.config.get("source"))]
        self.is_open = False

    def _grab_raw(self, timeout_s):
        try:
            return self.frames.get(timeout=timeout_s)
        except queue.Empty:
            return None

    @classmethod
    def pulse(cls, serial, value=0) -> bool:
        cam = cls.devices.get(serial)
        if cam is None:
            return False                     # 相机没在采集：信号丢了
        cam.frames.put(np.full((4, 4), value, np.uint8))
        return True


def test_hardware_trigger_lost_while_taking_over_a_shared_camera_is_explained(reg, monkeypatch):
    """生产、标定两个相机名指着同一台相机、设置不同：标定第一次触发时才从生产手里接过相机、重开一次，
    这期间到的硬触发信号相机收不到。报错要说清楚是这个原因，而不是"没有收到触发信号"；接过来以后照常出图。"""
    from cvflow.camera import manager
    from cvflow.core import FlowRunner, Graph, Trigger, TriggerSource
    monkeypatch.setitem(manager.CAMERA_KINDS, "hik", _DeviceCamera)
    _DeviceCamera.devices = {}

    def flow(name, camera, exposure):
        g = Graph(name)
        n = g.add_node(reg.create("source.camera", name=f"{name}相机", values={
            "camera": camera, "kind": "hik", "source": "SN1", "trigger_mode": "hardware",
            "run_on_frame": False, "exposure_us": exposure, "timeout_s": 0.5}))
        return FlowRunner(g), n

    prod, prod_node = flow("生产", "2-1", 1000.0)
    calib, calib_node = flow("标定", "cal", 5000.0)
    try:
        prod_node.preload()                  # 打开方案时生产先把相机开了；标定的先不打开
        calib_node.preload()
        assert manager.camera_manager.get("2-1").is_open and not manager.camera_manager.get("cal").is_open
        prod.start(); calib.start()
        job = threading.Thread(target=lambda: calib.trigger(Trigger(TriggerSource.COMM), wait=True, timeout=5))
        job.start()
        time.sleep(0.05)
        assert not _DeviceCamera.pulse("SN1", 1)          # 标定第一个点：信号到的时候相机正在换人重开
        job.join()
        err = calib.last_result.node_results[calib_node.id].error
        assert "还没打开" in err and "刚从相机名 '2-1' 手里接过来" in err and "设置改成一样" in err
        assert "没有收到外部触发信号" not in err
        for k in (2, 3):                                  # 接过来以后：后面的点照常出图
            job = threading.Thread(target=lambda: calib.trigger(Trigger(TriggerSource.COMM), wait=True, timeout=5))
            job.start()
            time.sleep(0.05)
            assert _DeviceCamera.pulse("SN1", k)
            job.join()
            r = calib.last_result
            assert r.ok and int(r.node_results[calib_node.id].outputs["image"].data[0, 0]) == k
    finally:
        prod.stop(); calib.stop()
        manager.camera_manager.close_all()


def test_genicam_fetch_timeout_is_no_frame_not_an_error():
    """harvesters 的超时异常消息可能是空的，只能靠类型名认出来；认不出来的话等硬触发时每一轮都报错。"""
    from cvflow.camera.genicam_cam import GenICamCamera

    class TimeoutException(Exception):
        pass

    class Acquirer:
        def __init__(self, exc):
            self.exc = exc

        def fetch(self, timeout=None):
            raise self.exc

    cam = GenICamCamera("g", {})
    for exc in (TimeoutException(), RuntimeError("GenTL: operation timed out"), RuntimeError("fetch timeout")):
        cam._ia = Acquirer(exc)
        assert cam._grab_raw(0.01) is None
    cam._ia = Acquirer(RuntimeError("device lost"))
    with pytest.raises(RuntimeError):
        cam._grab_raw(0.01)
    cam._ia = None


def test_hardware_trigger_drops_frames_when_the_flow_cannot_keep_up(reg, pulsed_camera):
    """来图比流程跑得快：排队有上限，超出的丢掉并计数，不能无限攒图把内存吃光。"""
    from cvflow.core import FlowRunner, Graph
    g = Graph("slow")
    cam_node = g.add_node(reg.create("source.camera", name="相机", values={
        "camera": "hw_cam", "kind": "hik", "trigger_mode": "hardware", "timeout_s": 0.2}))
    delay = g.add_node(reg.create("logic.delay", name="慢", values={"ms": 150}))
    g.add_link(cam_node.id, "frame_id", delay.id, "value")
    runner = FlowRunner(g)
    try:
        assert runner.start() == []
        cam = pulsed_camera["hw_cam"]
        for i in range(40):
            cam.pulse(i)
        assert _until(lambda: cam.frames.empty() and runner.pending() == 0 and not runner.busy, timeout=15)
        time.sleep(0.3)
        assert runner.stats.dropped > 0
        assert runner.stats.count + runner.stats.dropped == 40          # 每一帧要么跑了、要么记了丢弃
        assert runner.stats.count <= FlowRunner.FRAME_QUEUE_MAX + 12
        assert runner.stats.error == 0
        cam.pulse(1)                                                    # 缓过来之后照常工作
        n = runner.stats.count
        assert _until(lambda: runner.stats.count == n + 1)
    finally:
        runner.stop()


# ---------------------------------------------------------------- 一条流程里几台相机同时取图
class _SlowCamera(Camera):
    """取一帧要 ``DELAY`` 秒的假相机；记下每次软触发 / 取图在哪个线程、什么时候。来源写 fail 的取图报错。"""

    kind = "hik"
    DELAY = 0.3
    log: list = []

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

    def software_trigger(self):
        _SlowCamera.log.append(("trigger", self.name, time.perf_counter(), threading.current_thread().name))

    def _grab_raw(self, timeout_s):
        t0 = time.perf_counter()
        time.sleep(self.DELAY)
        _SlowCamera.log.append(("grab", self.name, t0, threading.current_thread().name))
        if self.config.get("source") == "fail":
            raise CameraError(f"相机 {self.name} 掉线了")
        return np.zeros((4, 4), np.uint8)


@pytest.fixture
def slow_camera(monkeypatch):
    from cvflow.camera import manager
    monkeypatch.setitem(manager.CAMERA_KINDS, "hik", _SlowCamera)
    _SlowCamera.log = []
    yield _SlowCamera.log
    manager.camera_manager.close_all()


def _cam(reg, g, name, camera=None, **values):
    return g.add_node(reg.create("source.camera", name=name, values={
        "camera": camera or name, "kind": "hik", "source": camera or name, "timeout_s": 2.0, **values}))


def _grab_threads(log):
    return {name: thread for what, name, _t, thread in log if what == "grab"}


def test_cameras_in_one_flow_grab_at_the_same_time(reg, slow_camera):
    """整条流程跑一次：三台相机同时取图，取图时间是最慢的那一台而不是三台相加。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("three")
    nodes = [_cam(reg, g, f"cam{i}", trigger_mode="software") for i in range(3)]
    eng = Engine(g)
    eng.setup_nodes()
    t0 = time.perf_counter()
    r = eng.run()
    took = time.perf_counter() - t0
    assert r.ok, r.error
    assert all(r.node_results[n.id].outputs["image"] is not None for n in nodes)
    assert took < 2 * _SlowCamera.DELAY, f"三台相机用了 {took:.2f} 秒，没有同时取"
    triggers = [t for what, _n, t, _th in slow_camera if what == "trigger"]
    assert len(triggers) == 3 and max(triggers) - min(triggers) < _SlowCamera.DELAY / 2   # 软触发几乎同时发出
    eng.teardown_nodes()


def test_cameras_behind_trigger_nodes_also_grab_together_on_a_whole_flow_run(reg, slow_camera):
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("t")
    for i in range(2):
        c = _cam(reg, g, f"cam{i}")
        t = g.add_node(reg.create("source.trigger", name=f"T{i}"))
        g.add_link(t.id, "trigger", c.id, "trigger")
    eng = Engine(g)
    eng.setup_nodes()
    t0 = time.perf_counter()
    assert eng.run().ok
    assert time.perf_counter() - t0 < 2 * _SlowCamera.DELAY
    eng.teardown_nodes()


def test_nodes_on_the_same_camera_still_take_turns_in_order(reg, slow_camera):
    """同一台相机的几个节点按原来的顺序取：先到的节点拿第一帧。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("same")
    a = _cam(reg, g, "A", camera="shared")
    b = _cam(reg, g, "B", camera="shared")
    _cam(reg, g, "C")
    eng = Engine(g)
    eng.setup_nodes()
    order = [nid for nid in g.topological_order() if nid in (a.id, b.id)]
    for _ in range(3):
        r = eng.run()
        assert r.ok
        ids = [r.node_results[nid].outputs["frame_id"] for nid in order]
        assert ids[1] == ids[0] + 1
    eng.teardown_nodes()


def test_a_camera_that_waits_for_another_node_grabs_in_its_own_place(reg, slow_camera):
    """触发输入接了别的节点（不是「触发」节点）的相机，要等上游跑完再自己取，不提前。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("dep")
    _cam(reg, g, "A")
    _cam(reg, g, "B")
    c = _cam(reg, g, "C")
    k = g.add_node(reg.create("source.constant", name="先做的事"))
    g.add_link(k.id, "value", c.id, "trigger")
    eng = Engine(g)
    eng.setup_nodes()
    assert eng.run().ok
    threads = _grab_threads(slow_camera)
    assert threads["C"] == threading.current_thread().name
    assert threads["A"].startswith("capture-") and threads["B"].startswith("capture-")
    eng.teardown_nodes()


def test_parallel_grab_can_be_switched_off_per_camera(reg, slow_camera):
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("off")
    for i in range(3):
        _cam(reg, g, f"cam{i}", parallel_grab=False)
    eng = Engine(g)
    eng.setup_nodes()
    assert eng.run().ok
    assert set(_grab_threads(slow_camera).values()) == {threading.current_thread().name}
    eng.teardown_nodes()


def test_a_camera_error_is_reported_on_its_own_node_as_before(reg, slow_camera):
    from cvflow.core import Graph, NodeStatus
    from cvflow.core.engine import Engine
    g = Graph("err")
    ok = _cam(reg, g, "好的")
    bad = g.add_node(reg.create("source.camera", name="坏的", values={
        "camera": "bad", "kind": "hik", "source": "fail"}))
    eng = Engine(g)
    eng.setup_nodes()
    r = eng.run()
    assert not r.ok
    assert r.node_results[ok.id].status == NodeStatus.OK
    assert r.node_results[bad.id].status == NodeStatus.ERROR
    assert "掉线了" in r.node_results[bad.id].error
    eng.teardown_nodes()


def test_a_disabled_camera_is_not_grabbed(reg, slow_camera):
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("dis")
    _cam(reg, g, "A")
    _cam(reg, g, "B")
    _cam(reg, g, "C").set_enabled(False)
    eng = Engine(g)
    eng.setup_nodes()
    assert eng.run().ok
    assert set(_grab_threads(slow_camera)) == {"A", "B"}
    eng.teardown_nodes()


def test_a_frame_sent_with_the_trigger_is_not_grabbed_again(reg, slow_camera):
    """硬触发送来的那一帧直接用，只有别的相机去取。"""
    from cvflow.core import Graph, Trigger, TriggerSource
    from cvflow.core.engine import Engine
    from cvflow.core.types import Image
    g = Graph("hwmix")
    a = _cam(reg, g, "A")
    _cam(reg, g, "B")
    _cam(reg, g, "C")
    eng = Engine(g)
    eng.setup_nodes()
    frame = Image(data=np.ones((4, 4), np.uint8), frame_id=99)
    r = eng.run(Trigger(TriggerSource.CAMERA, frames={a.id: frame}))
    assert r.ok and r.node_results[a.id].outputs["frame_id"] == 99
    assert set(_grab_threads(slow_camera)) == {"B", "C"}
    eng.teardown_nodes()


def test_camera_preload_opens_the_camera_and_teardown_closes_it(reg, slow_camera):
    """打开方案后后台先把相机打开；关方案（teardown）时照常关掉。"""
    from cvflow.camera import camera_manager
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("pre")
    n = _cam(reg, g, "P")
    n.preload()
    cam = camera_manager.get("P")
    assert cam is not None and cam.is_open and n._is_setup
    eng = Engine(g)
    assert eng.setup_nodes() == []
    eng.teardown_nodes()
    assert not cam.is_open


def test_camera_preload_skips_a_disabled_node(reg, slow_camera):
    from cvflow.camera import camera_manager
    from cvflow.core import Graph
    g = Graph("pre2")
    n = _cam(reg, g, "Q")
    n.set_enabled(False)
    n.preload()
    assert camera_manager.get("Q") is None and not n._is_setup
