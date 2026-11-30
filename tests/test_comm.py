import socket
import time

import pytest

from cvflow.core import EventBus, FlowRunner, Graph, Solution, Trigger, TriggerSource
from cvflow.comm import CommManager, ReceiveRule, SendRule, format_template
from cvflow.comm.modbus import registers_to_value, value_to_registers


def _flow(reg, name="main"):
    g = Graph(name)
    c = g.add_node(reg.create("source.constant", name="C", values={"kind": "int", "value": "3"}))
    j = g.add_node(reg.create("logic.judge", name="J", values={"op": "==", "low": 3}))
    p = g.add_node(reg.create("output.publish", name="P", values={"name_a": "count"}))
    g.add_link(c.id, "value", j.id, "value")
    g.add_link(c.id, "value", p.id, "a")
    return g


def _wait(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


class _LineReader:
    """Read one line at a time even when several replies arrive in a single TCP segment."""

    def __init__(self, sock, timeout=5.0):
        sock.settimeout(timeout)
        self._sock = sock
        self._buf = b""

    def line(self) -> str:
        while b"\n" not in self._buf:
            chunk = self._sock.recv(1024)
            if not chunk:
                break
            self._buf += chunk
        line, sep, rest = self._buf.partition(b"\n")
        self._buf = rest
        return (line + sep).decode()


def test_format_template(reg):
    from cvflow.core.engine import Engine
    g = _flow(reg)
    r = Engine(g).run()
    s = format_template("{status},{ok},{run_id},{out.count},{out.missing},{node[C].value:03d},{var.x}\\n", r, {"x": "A"})
    assert s == "OK,1,1,3,,003,A\n"


def test_tcp_server_trigger_and_reply(reg):
    bus = EventBus()
    sol = Solution("t", bus)
    g = sol.add_flow(_flow(reg))
    runner = FlowRunner(g, sol.variables, bus)
    mgr = CommManager(bus, sol.variables)
    dev = mgr.add_device("plc", "tcp_server", {"host": "127.0.0.1", "port": 0})
    mgr.add_receive_rule(ReceiveRule(name="trig", device="plc", match="startswith", pattern="TRIG", flow="main"))
    mgr.add_send_rule(SendRule(name="res", device="plc", flow="main", template="{status},{out.count}\\n"))
    mgr.set_runners({"main": runner})
    assert not mgr.connect_all()
    runner.start()
    try:
        s = socket.create_connection(("127.0.0.1", dev.bound_port), timeout=3)
        rd = _LineReader(s)
        assert _wait(lambda: dev.client_count == 1)
        s.sendall(b"TRIG,1\n")
        assert rd.line() == "OK,3\n"
        # a message that matches no rule does nothing
        s.sendall(b"HELLO\n")
        time.sleep(0.2)
        assert runner.stats.count == 1
        # two frames in one packet
        s.sendall(b"TRIG\nTRIG\n")
        assert rd.line() == "OK,3\n" and rd.line() == "OK,3\n"
        assert runner.stats.count == 3  # counted before the reply was sent
        assert _wait(lambda: dev.stats["rx"] == 4 and dev.stats["tx"] == 3)
        s.close()
    finally:
        runner.stop()
        mgr.shutdown()


def test_tcp_client_reconnects_and_receives(reg):
    bus = EventBus()
    got = []
    bus.subscribe("comm_received", lambda **kw: got.append(kw["text"]))
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0)); srv.listen(1); srv.settimeout(5)
    port = srv.getsockname()[1]
    mgr = CommManager(bus)
    dev = mgr.add_device("robot", "tcp_client", {"host": "127.0.0.1", "port": port, "reconnect_s": 0.1})
    mgr.add_receive_rule(ReceiveRule(name="setvar", device="robot", match="regex", pattern=r"^PROD=(\w+)",
                                     action="set_variable", variable="product"))
    try:
        dev.connect()
        conn, _ = srv.accept()
        assert _wait(lambda: dev.connected)
        conn.sendall(b"PROD=A17\r\n")
        assert _wait(lambda: mgr.variables.get("product") == "PROD=A17")
        assert mgr.send("robot", "HI\n")
        assert conn.recv(16) == b"HI\n"
        conn.close()
        assert _wait(lambda: not dev.connected)
        conn2, _ = srv.accept()  # auto reconnect
        assert _wait(lambda: dev.connected)
        conn2.close()
    finally:
        mgr.shutdown()
        srv.close()


def test_udp_loopback(reg):
    bus = EventBus()
    mgr = CommManager(bus)
    a = mgr.add_device("a", "udp", {"host": "127.0.0.1", "port": 0, "local_port": 0})
    b = mgr.add_device("b", "udp", {"host": "127.0.0.1", "port": 0, "local_port": 0})
    got = []
    b.on_receive(lambda d, data: got.append(data))
    try:
        mgr.connect_all()
        a.config["port"] = b._sock.getsockname()[1]
        assert a.send("ping")
        assert _wait(lambda: got == [b"ping"])
    finally:
        mgr.shutdown()


def test_register_conversions():
    assert value_to_registers(-2, "int16") == [0xFFFE] and registers_to_value([0xFFFE], "int16") == -2
    regs = value_to_registers(3.5, "float32")
    assert len(regs) == 2 and registers_to_value(regs, "float32") == 3.5
    regs = value_to_registers(-70000, "int32")
    assert registers_to_value(regs, "int32") == -70000
    assert value_to_registers(True, "bool") == [1]


def test_modbus_server_rising_edge_and_result(reg):
    pymodbus = pytest.importorskip("pymodbus")
    from pymodbus.client import ModbusTcpClient
    bus = EventBus()
    sol = Solution("m", bus)
    g = sol.add_flow(_flow(reg))
    runner = FlowRunner(g, sol.variables, bus)
    mgr = CommManager(bus, sol.variables)
    dev = mgr.add_device("plc", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0, "register_count": 64})
    mgr.add_receive_rule(ReceiveRule(name="trig", device="plc", match="register_rising", address=0, flow="main"))
    mgr.add_send_rule(SendRule(name="res", device="plc", flow="main", template="",
                               registers=[{"address": 10, "expr": "{out.count}", "kind": "int16"},
                                          {"address": 11, "expr": "{ok}", "kind": "uint16"},
                                          {"address": 12, "expr": "{duration_ms}", "kind": "float32"},
                                          {"address": 20, "expr": "{ok}", "kind": "bool"}]))
    mgr.set_runners({"main": runner})
    mgr.connect_all()
    runner.start()
    try:
        c = ModbusTcpClient("127.0.0.1", port=dev.bound_port, timeout=2)
        assert c.connect()
        c.write_register(0, 1, device_id=1)                       # rising edge 0 -> 1 triggers the flow
        assert _wait(lambda: runner.stats.count == 1)
        assert _wait(lambda: dev.read_value(10, "int16") == 3)
        rr = c.read_holding_registers(10, count=4, device_id=1)
        assert not rr.isError() and rr.registers[0] == 3 and rr.registers[1] == 1
        assert registers_to_value(rr.registers[2:4], "float32") >= 0
        assert c.read_coils(20, count=1, device_id=1).bits[0] is True
        c.write_register(0, 1, device_id=1)                       # no edge -> no trigger
        c.write_register(0, 0, device_id=1)
        time.sleep(0.2)
        assert runner.stats.count == 1
        c.write_registers(0, [1, 5, 6], device_id=1)              # FC16 edge
        assert _wait(lambda: runner.stats.count == 2)
        bad = c.read_holding_registers(1000, count=1, device_id=1)
        assert bad.isError()
        c.close()
    finally:
        runner.stop()
        mgr.shutdown()


def test_modbus_client_polls_server(reg):
    pytest.importorskip("pymodbus")
    bus = EventBus()
    mgr = CommManager(bus)
    srv = mgr.add_device("plc_sim", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0})
    srv.connect()
    cli = mgr.add_device("plc", "modbus_tcp_client", {"host": "127.0.0.1", "port": srv.bound_port, "poll_ms": 20,
                                                      "watch_address": 0, "watch_count": 4})
    changes = []
    cli.on_register_change(lambda d, a, o, n: changes.append((a, o, n)))
    try:
        cli.connect()
        assert _wait(lambda: cli.connected)
        srv.write_registers(2, [7])
        assert _wait(lambda: (2, 0, 7) in changes)
        cli.write_value(30, -1.25, "float32")
        assert srv.read_value(30, "float32") == -1.25
        cli.write_value(5, 1, "bool")
        assert srv.coils[5] is True and cli.read_value(5, "bool") is True
    finally:
        mgr.shutdown()


def test_solution_comm_config_roundtrip(reg, tmp_path):
    bus = EventBus()
    mgr = CommManager(bus)
    mgr.add_device("plc", "tcp_server", {"port": 0})
    mgr.add_receive_rule(ReceiveRule(name="t", device="plc"))
    mgr.add_send_rule(SendRule(name="s", device="plc"))
    cfg = mgr.to_dict()
    mgr2 = CommManager(EventBus())
    assert mgr2.load_dict(cfg) == []
    assert "plc" in mgr2.devices and len(mgr2.receive_rules) == 1 and mgr2.send_rules[0].name == "s"


# ============================================================ 发送：期限、断连、对端收得慢
def _stalled_peer_events(bus):
    seen = []
    bus.subscribe("comm_error", lambda **k: seen.append(("error", k.get("error", ""))))
    bus.subscribe("comm_disconnected", lambda **k: seen.append(("disconnected", k.get("reason", ""))))
    return seen


def _drain(sock, timeout=3.0) -> tuple[int, bool]:
    """把对端发来的全读完。返回（字节数，是否读到了连接关闭）。"""
    sock.settimeout(timeout)
    total = 0
    try:
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                return total, True
            total += len(chunk)
    except socket.timeout:
        return total, False


def test_tcp_send_is_not_cut_off_by_the_receive_poll_interval():
    """对端 1 秒后才开始收：这比接收线程的 0.5 秒轮询间隔长，但远没到发送超时，报文必须完整送到。

    以前 ``sendall`` 吃的是那 0.5 秒：对端半秒没收就判发送失败。
    """
    import threading
    bus = EventBus()
    mgr = CommManager(bus)
    dev = mgr.add_device("hmi", "tcp_server", {"host": "127.0.0.1", "port": 0, "send_timeout_s": 10})
    seen = _stalled_peer_events(bus)
    mgr.connect_all()
    c = socket.socket()
    c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    c.connect(("127.0.0.1", dev.bound_port))
    try:
        assert _wait(lambda: dev.client_count == 1)
        payload = b"X" * (8 * 1024 * 1024)            # 远大于收发缓冲，发送一定会卡住等对端
        got = {}

        def late_reader():
            time.sleep(1.0)
            got["n"], got["closed"] = _drain(c, timeout=1.5)

        t = threading.Thread(target=late_reader, daemon=True)
        t.start()
        assert dev.send(payload, raw=True) is True
        t.join(15)
        assert got["n"] == len(payload) and got["closed"] is False
        assert dev.client_count == 1 and not seen       # 客户端还在名单里，没有报错也没有断开
    finally:
        mgr.shutdown()
        c.close()


def test_tcp_server_really_disconnects_a_client_that_stops_reading():
    """客户端连着但一直不收：到了发送超时，服务端把这条连接**真的关掉**并报出原因。

    以前是把它从名单里悄悄拿掉、连接留着：界面显示无客户端，对端却以为还连着，
    之后的发送全部"成功"，实际一条也没送到，也没有任何报错。
    """
    bus = EventBus()
    mgr = CommManager(bus)
    dev = mgr.add_device("hmi", "tcp_server", {"host": "127.0.0.1", "port": 0, "send_timeout_s": 0.3})
    seen = _stalled_peer_events(bus)
    mgr.connect_all()
    c = socket.socket()
    c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    c.connect(("127.0.0.1", dev.bound_port))
    try:
        assert _wait(lambda: dev.client_count == 1)
        results = [dev.send(b"X" * 60000 + b"\n", raw=True) for _ in range(200) if dev.client_count]
        assert results and results[-1] is False          # 卡住的那一次明确算失败
        assert any(kind == "error" and "没有把数据收走" in text and "已断开" in text for kind, text in seen)
        assert dev.client_count == 0 and not dev.peers
        _, closed = _drain(c)
        assert closed                                    # 对端也看到连接关了，可以重连，而不是蒙在鼓里
    finally:
        mgr.shutdown()
        c.close()


def test_tcp_client_drops_a_stalled_connection_and_reconnects_clean():
    """视觉做客户端：对端不收数据，到了发送超时就断开重连，重连后的连接能正常发。"""
    bus = EventBus()
    mgr = CommManager(bus)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    dev = mgr.add_device("plc", "tcp_client", {"host": "127.0.0.1", "port": srv.getsockname()[1],
                                               "send_timeout_s": 0.3, "reconnect_s": 0.1})
    seen = _stalled_peer_events(bus)
    mgr.connect_all()
    first, _ = srv.accept()
    try:
        assert _wait(lambda: dev.connected)
        results = []
        while dev.generation == 1 and dev.connected and len(results) < 200:
            results.append(dev.send(b"X" * 60000 + b"\n", raw=True))
        assert results[-1] is False
        assert _wait(lambda: any(kind == "disconnected" and "没有把数据收走" in text
                                 for kind, text in list(seen))), seen
        assert all(text for _, text in seen)             # 每条报错都写了原因，没有空的
        second, _ = srv.accept()                         # 自动重连进来的新连接
        assert _wait(lambda: dev.connected and dev.generation == 2)
        assert dev.send("OK\n", raw=True) is True
        second.settimeout(3)
        assert second.recv(100) == b"OK\n"
        second.close()
    finally:
        mgr.shutdown()
        first.close()
        srv.close()


def test_udp_keeps_receiving_after_a_send_to_a_closed_port():
    """Windows 上往没人监听的端口发过一包之后，下一次 ``recvfrom`` 会抛 ConnectionResetError。

    那只是"上一包没人收"，套接字本身没坏。以前接收线程在这里退出：发过一次就再也收不到报文，
    状态却还显示已连接。Linux 上系统不报这个错，所以这里用一个替身套接字把它演出来。
    """
    bus = EventBus()
    mgr = CommManager(bus)
    dev = mgr.add_device("u", "udp", {"host": "127.0.0.1", "port": 9, "local_host": "127.0.0.1", "local_port": 0})
    mgr.connect_all()

    class ResetOnce:
        def __init__(self, sock):
            self._sock, self.raised = sock, False

        def recvfrom(self, n):
            if not self.raised:
                self.raised = True
                raise ConnectionResetError(10054, "远程主机强迫关闭了一个现有的连接")
            return self._sock.recvfrom(n)

        def __getattr__(self, name):
            return getattr(self._sock, name)

    proxy = ResetOnce(dev._sock)
    dev._sock = proxy
    peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        assert _wait(lambda: proxy.raised, 3)
        peer.sendto(b"T1", ("127.0.0.1", dev.bound_port))
        assert _wait(lambda: dev.stats["rx"] == 1), "发过一次之后接收线程不能死"
        assert dev._thread.is_alive() and dev.connected
    finally:
        mgr.shutdown()
        peer.close()

