import socket
import time

import pytest

from cvflow.core import EventBus, FlowRunner, Graph, Solution
from cvflow.comm import CommManager, ReceiveRule, SendRule
from cvflow.comm.mc import McDevice, McSimulatorServer, parse_address


def _wait(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _flow(reg, delay_ms=0):
    g = Graph("main")
    c = g.add_node(reg.create("source.constant", name="C", values={"kind": "int", "value": "3"}))
    p = g.add_node(reg.create("output.publish", name="P", values={"name_a": "count"}))
    g.add_link(c.id, "value", p.id, "a")
    if delay_ms:
        d = g.add_node(reg.create("logic.delay", name="D", values={"ms": delay_ms}))
        g.add_link(c.id, "value", d.id, "value")
    return g


def test_connection_tests_for_text_and_modbus_devices():
    mgr = CommManager(EventBus())
    srv = mgr.add_device("srv", "tcp_server", {"host": "127.0.0.1", "port": 0})
    ok, msg = srv.test_connection()
    assert ok and "可用" in msg
    srv.connect()
    ok, msg = srv.test_connection()
    assert ok and "监听" in msg
    cli = mgr.add_device("cli", "tcp_client", {"host": "127.0.0.1", "port": srv.bound_port})
    ok, msg = cli.test_connection()
    assert ok and "可连接" in msg
    dead = mgr.add_device("dead", "tcp_client", {"host": "127.0.0.1", "port": 1})
    ok, msg = dead.test_connection()
    assert not ok and "失败" in msg
    udp = mgr.add_device("udp", "udp", {"host": "127.0.0.1", "port": 9, "local_port": 0})
    assert udp.test_connection()[0]
    mbs = mgr.add_device("mbs", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0})
    mbs.connect()
    mbs.write_registers(0, [42])
    mbc = mgr.add_device("mbc", "modbus_tcp_client", {"host": "127.0.0.1", "port": mbs.bound_port, "poll_ms": 0})
    ok, msg = mbc.test_connection()
    assert ok and "= 42" in msg
    assert mgr.test_connection("nope") == (False, "没有名为 'nope' 的设备")
    mgr.shutdown()


def test_modbus_client_float32_array_point_and_chunked_requests():
    """40 个浮点一次写完：主站一条功能码 16 请求，从站按同一张点表解回 40 个值。"""
    mgr = CommManager(EventBus())
    points = [{"name": "traj", "area": "holding", "address": 10, "dtype": "float32", "count": 40,
               "layout": "CDAB", "direction": "read_write"}]
    srv = mgr.add_device("plc", "modbus_tcp_server",
                         {"host": "127.0.0.1", "port": 0, "register_count": 512}, points=points)
    srv.connect()
    cli = mgr.add_device("cli", "modbus_tcp_client",
                         {"host": "127.0.0.1", "port": srv.bound_port, "poll_ms": 0}, points=points)
    traj = [[i * 0.5, -i * 0.25] for i in range(20)]
    flat = [v for xy in traj for v in xy]
    c = cli._client_or_open()
    before = c.requests
    cli.write_point("traj", traj)                       # 嵌套的点列直接写
    assert c.requests - before == 1                     # 80 个寄存器＝一条请求，PLC 看到的是整块
    assert srv.read_point("traj") == pytest.approx(flat)
    assert cli.read_point("traj") == pytest.approx(flat)
    assert len(srv.read_registers(10, 80)) == 80

    # 超过单次协议上限会自动拆：写 200 个寄存器＝两条 FC16，读 200 个＝两条 FC3
    before = c.requests
    cli.write_registers(100, list(range(300, 500)))
    assert c.requests - before == 2
    before = c.requests
    assert cli.read_registers(100, 200) == list(range(300, 500))
    assert c.requests - before == 2
    mgr.shutdown()


def test_modbus_handshake_busy_and_trigger_reset(reg):
    pytest.importorskip("pymodbus")
    from pymodbus.client import ModbusTcpClient
    bus = EventBus()
    sol = Solution("hs", bus)
    g = sol.add_flow(_flow(reg, delay_ms=300))
    runner = FlowRunner(g, sol.variables, bus)
    mgr = CommManager(bus, sol.variables)
    dev = mgr.add_device("plc", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0, "busy_address": 5, "trigger_reset": True})
    mgr.add_receive_rule(ReceiveRule(name="trig", device="plc", match="register_rising", address=0, flow="main"))
    mgr.add_send_rule(SendRule(name="res", device="plc", flow="main", template="",
                               registers=[{"address": 10, "expr": "{out.count}", "kind": "int16"}]))
    mgr.set_runners({"main": runner})
    mgr.connect_all()
    runner.start()
    try:
        c = ModbusTcpClient("127.0.0.1", port=dev.bound_port, timeout=2)
        assert c.connect()
        c.write_register(0, 1, device_id=1)
        assert _wait(lambda: dev.read_value(5) == 1, 2.0)          # busy while the flow runs
        assert dev.read_value(0) == 0                               # trigger register was reset at once
        assert _wait(lambda: dev.read_value(10) == 3 and dev.read_value(5) == 0, 3.0)  # result then busy cleared
        assert runner.stats.count == 1
        c.write_register(0, 1, device_id=1)                       # second cycle works because the edge is clean
        assert _wait(lambda: runner.stats.count == 2, 3.0)
        c.close()
    finally:
        runner.stop()
        mgr.shutdown()


def test_modbus_and_tcp_heartbeats():
    mgr = CommManager(EventBus())
    mbs = mgr.add_device("plc", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0, "heartbeat_address": 20, "heartbeat_s": 0.05})
    tcp = mgr.add_device("hmi", "tcp_server", {"host": "127.0.0.1", "port": 0, "heartbeat_s": 0.05, "heartbeat_text": "HB\\n"})
    mgr.connect_all()
    try:
        s = socket.create_connection(("127.0.0.1", tcp.bound_port), timeout=3)
        s.settimeout(3)
        assert _wait(lambda: mbs.read_value(20) >= 3, 2.0)
        buf = b""
        while buf.count(b"HB\n") < 2:
            buf += s.recv(64)
        s.close()
    finally:
        mgr.shutdown()
    v = mbs.read_value(20)
    time.sleep(0.2)
    assert mbs.read_value(20) == v  # heartbeat stopped with the manager


def test_mc_protocol_against_simulator(reg):
    assert parse_address("D100") == ("D", 100) and parse_address("X1F") == ("X", 31) and parse_address(7, "W") == ("W", 7)
    sim = McSimulatorServer().start()
    bus = EventBus()
    sol = Solution("mc", bus)
    g = sol.add_flow(_flow(reg))
    runner = FlowRunner(g, sol.variables, bus)
    mgr = CommManager(bus, sol.variables)
    dev: McDevice = mgr.add_device("plc", "mc", {"host": "127.0.0.1", "port": sim.bound_port, "poll_ms": 20,
                                                 "watch_address": 0, "watch_count": 4, "busy_address": 1, "trigger_reset": True})
    mgr.add_receive_rule(ReceiveRule(name="trig", device="plc", match="register_rising", address=0, flow="main"))
    mgr.add_send_rule(SendRule(name="res", device="plc", flow="main", template="",
                               registers=[{"address": "D10", "expr": "{out.count}", "kind": "int16"},
                                          {"address": "D12", "expr": "{duration_ms}", "kind": "float32"}]))
    mgr.set_runners({"main": runner})
    try:
        ok, msg = dev.test_connection()
        assert ok and "可用" in msg
        dev.write_value("D100", -5, "int16")
        assert sim.get_word("D", 100) == 0xFFFB and dev.read_value("D100", "int16") == -5
        dev.write_value("D200", 1.5, "float32")
        assert dev.read_value("D200", "float32") == 1.5
        dev.write_value("D300", 70000, "int32")
        assert dev.read_value("D300", "int32") == 70000
        dev.write_value("M10", True)
        assert dev.read_value("M10") is True and dev.read_value("M11") is False
        mgr.connect_all()
        runner.start()
        assert _wait(lambda: dev.connected)
        sim.set_word("D", 0, 1)                                     # PLC raises the trigger word
        assert _wait(lambda: runner.stats.count == 1, 3.0)
        assert _wait(lambda: sim.get_word("D", 10) == 3 and sim.get_word("D", 0) == 0 and sim.get_word("D", 1) == 0, 3.0)
        assert sim.get_word("D", 12) != 0 or sim.get_word("D", 13) != 0
    finally:
        runner.stop()
        mgr.shutdown()
        sim.stop()


def test_s7_against_snap7_server(reg):
    snap7 = pytest.importorskip("snap7")
    from snap7.type import SrvArea
    db = bytearray(64)
    server = snap7.server.Server()
    server.register_area(SrvArea.DB, 1, db)
    try:
        server.start(tcp_port=11102)
    except Exception as e:
        pytest.skip(f"snap7 server unavailable: {e}")
    bus = EventBus()
    sol = Solution("s7", bus)
    g = sol.add_flow(_flow(reg))
    runner = FlowRunner(g, sol.variables, bus)
    mgr = CommManager(bus, sol.variables)
    dev = mgr.add_device("plc", "s7", {"host": "127.0.0.1", "rack": 0, "slot": 1, "port": 11102, "db_number": 1,
                                       "poll_ms": 20, "watch_offset": 0, "watch_bytes": 8, "busy_address": 2, "trigger_reset": True})
    mgr.add_receive_rule(ReceiveRule(name="trig", device="plc", match="register_rising", address=0, flow="main"))
    mgr.add_send_rule(SendRule(name="res", device="plc", flow="main", template="",
                               registers=[{"address": 10, "expr": "{out.count}", "kind": "int16"},
                                          {"address": 20, "expr": "{duration_ms}", "kind": "float32"}]))
    mgr.set_runners({"main": runner})
    try:
        ok, msg = dev.test_connection()
        assert ok, msg
        dev.write_value(30, -1234, "int16")
        assert dev.read_value(30, "int16") == -1234 and db[30:32] == b"\xfb\x2e"
        dev.write_value(40, 2.5, "float32")
        assert dev.read_value(40, "float32") == 2.5
        mgr.connect_all()
        runner.start()
        assert _wait(lambda: dev.connected)
        db[0:2] = b"\x00\x01"                                        # PLC raises DBW0
        assert _wait(lambda: runner.stats.count == 1, 3.0)
        assert _wait(lambda: db[10:12] == b"\x00\x03" and db[0:2] == b"\x00\x00" and db[2:4] == b"\x00\x00", 3.0)
    finally:
        runner.stop()
        mgr.shutdown()
        server.stop()
        server.destroy()


# ---------------------------------------------------------------- 从站拒绝请求 ≠ 断线
class _PickyPlc:
    """只认 ``valid`` 里那些保持寄存器地址的最小 Modbus TCP 从站，别的一律回异常码 02。

    现场的 PLC 就是这样：只开放程序里映射过的那几段，地址不连续，读到没映射的就拒绝。
    """

    def __init__(self, valid):
        import socket
        import threading
        self.valid = set(valid)
        self.values: dict[int, int] = {}
        self.requests: list[tuple[int, int, int]] = []
        self._srv = socket.socket()
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(4)
        self.port = self._srv.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        import threading
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        import struct
        try:
            while True:
                head = conn.recv(7)
                if len(head) < 7:
                    return
                tid, _proto, length, unit = struct.unpack(">HHHB", head)
                pdu = conn.recv(length - 1)
                fc = pdu[0]
                addr, count = struct.unpack(">HH", pdu[1:5])
                self.requests.append((fc, addr, count))
                if fc == 3 and all(a in self.valid for a in range(addr, addr + count)):
                    out = bytes([3, count * 2]) + b"".join(
                        struct.pack(">H", self.values.get(a, 0)) for a in range(addr, addr + count))
                else:
                    out = bytes([fc | 0x80, 2])
                conn.sendall(struct.pack(">HHHB", tid, 0, len(out) + 1, unit) + out)
        except OSError:
            pass

    def close(self):
        self._srv.close()


@pytest.fixture
def picky_plc():
    made = []

    def make(valid):
        made.append(_PickyPlc(valid))
        return made[-1]

    yield make
    for p in made:
        p.close()


def _point(name, address, **kw):
    return {"name": name, "area": "holding", "address": address, "dtype": "int16", "poll_ms": 20, **kw}


def _picky_client(mgr, plc, points=(), **cfg):
    dev = mgr.add_device("plc", "modbus_tcp_client",
                         {"host": "127.0.0.1", "port": plc.port, "poll_ms": 20, "watch_count": 0, **cfg})
    assert dev.load_points(list(points)) == []
    return dev


def test_test_connection_says_which_address_was_rejected(picky_plc):
    """现场报的就是这句"已连接但请求被拒绝…异常码 2"：要说清被拒的是哪个地址，否则没法查。"""
    mgr = CommManager(EventBus())
    try:
        dev = _picky_client(mgr, picky_plc(range(100, 110)))          # PLC 没有 40001
        ok, msg = dev.test_connection()
        assert not ok
        assert "已连接但请求被拒绝" in msg and "异常码 2" in msg
        assert "协议地址 0" in msg and "40001" in msg                  # 被拒绝的是哪个地址
        assert "监视起始地址" in msg                                    # 以及这个地址是哪来的
        dev.load_points([_point("trigger", 100)])
        ok, msg = dev.test_connection()
        assert ok and "trigger" in msg
    finally:
        mgr.shutdown()


def test_rejected_watch_window_does_not_take_the_device_down(picky_plc):
    """老方案里存着"监视窗口 0 起 8 个"，而 PLC 没开放这一段：以前整台设备永远连不上。"""
    plc = picky_plc(range(100, 110))
    plc.values[100] = 5
    mgr = CommManager(EventBus())
    try:
        dev = _picky_client(mgr, plc, [_point("trigger", 100)], watch_address=0, watch_count=8)
        dev.connect()
        assert _wait(lambda: dev.connected)
        assert _wait(lambda: dev.point_value("trigger").valid)
        assert dev.point_value("trigger").value == 5                   # 数据点照常读
        assert _wait(lambda: "监视窗口" in dev.last_error)
        assert "协议地址 0…7" in dev.last_error and "监视字数" in dev.last_error
        time.sleep(0.3)
        assert dev.connected                                           # 一直连着，没有反复重连
        assert dev.generation == 1
    finally:
        mgr.shutdown()


def test_one_rejected_point_leaves_the_others_running(picky_plc):
    plc = picky_plc(range(100, 110))
    mgr = CommManager(EventBus())
    try:
        dev = _picky_client(mgr, plc, [_point("good", 100), _point("bad", 500)])
        changes = []
        dev.on_point_change(lambda d, p, old, new: changes.append((p.name, old, new)))
        dev.connect()
        assert _wait(lambda: dev.connected and dev.point_value("good").valid)
        assert _wait(lambda: "bad" in dev.last_error)
        assert "协议地址 500" in dev.last_error
        bad = dev.point_value("bad")
        assert not bad.valid and "协议地址 500" in bad.error
        plc.values[100] = 1
        assert _wait(lambda: ("good", 0, 1) in changes)                # 好的那个点照常触发
        assert dev.connected and dev.generation == 1
        errors = dev.stats["errors"]
        time.sleep(0.3)
        assert dev.stats["errors"] == errors                           # 同一条原因只报一次，不刷屏
    finally:
        mgr.shutdown()


def test_rejected_point_recovers_once_the_plc_maps_it(picky_plc, monkeypatch):
    from cvflow.comm.modbus import ModbusTcpClientDevice
    monkeypatch.setattr(ModbusTcpClientDevice, "REJECT_RETRY_S", 0.05)
    plc = picky_plc(range(100, 110))
    mgr = CommManager(EventBus())
    try:
        dev = _picky_client(mgr, plc, [_point("late", 500)])
        dev.connect()
        assert _wait(lambda: "late" in dev.last_error)
        plc.values[500] = 9
        plc.valid.add(500)                                             # 电气把这个地址加进了映射
        assert _wait(lambda: dev.point_value("late").valid)
        pv = dev.point_value("late")
        assert pv.value == 9 and not pv.stale and not pv.error
        assert dev.last_error == ""
    finally:
        mgr.shutdown()


def test_merged_read_over_an_unmapped_gap_falls_back_to_single_points(picky_plc):
    """相邻的点会合并成一次读、顺手读到中间的空洞；空洞在 PLC 里不存在时整块被拒，
    而每个点单独读都是好的——这时要拆开读，不能让两个好点一起读不到。"""
    plc = picky_plc({100, 104})
    plc.values.update({100: 3, 104: 4})
    mgr = CommManager(EventBus())
    try:
        dev = _picky_client(mgr, plc, [_point("a", 100), _point("b", 104)])
        dev.connect()
        assert _wait(lambda: dev.point_value("a").valid and dev.point_value("b").valid)
        assert (dev.point_value("a").value, dev.point_value("b").value) == (3, 4)
        assert (3, 100, 5) in plc.requests                             # 先试过合并读
        assert dev.connected and dev.last_error == ""
        n = plc.requests.count((3, 100, 5))
        time.sleep(0.2)
        assert plc.requests.count((3, 100, 5)) == n                    # 之后不再合并读
    finally:
        mgr.shutdown()
