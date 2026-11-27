"""倍福 ADS：协议层按**实际字节**核对，设备层从对端（模拟 PLC）观察。

* 报文：用原始套接字扮演 PLC，直接比对客户端发出的请求帧，不依赖项目自带的模拟器。
* 设备：对着 ``AdsSimulatorServer`` 跑连接测试、按变量名读写、轮询触发、类型核对、
  句柄失效、断线重连、缺路由、自动加路由。
* 互通：装了 pyads 时，再对着它的测试服务器（第三方独立实现）跑一遍；没装就跳过。
* 示例：``demo_ads.json`` 的完整握手闭环。
"""
from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path

import pytest

from cvflow.comm import CommManager, ReceiveRule, SendRule, set_manager
from cvflow.comm.ads import (AdsDevice, AdsPoint, AdsSimulatorServer, check_symbol, decode_ads,
                             encode_ads, guess_point_type, parse_raw_address)
from cvflow.comm.ads_client import (AdsClient, AdsError, SymbolInfo, add_route, build_add_route,
                                    build_frame, build_net_id_query, default_net_id,
                                    format_net_id, parse_ams, parse_net_id, parse_symbol_entry,
                                    query_net_id, split_frames)
from cvflow.comm.base import CommError
from cvflow.comm.modbus_map import MapError
from cvflow.core import EventBus, FlowRunner, Graph, Solution, registry

ROOT = Path(__file__).resolve().parents[1]
SOLUTIONS = ROOT / "examples" / "solutions"
registry.load_builtins()


def _wait(cond, timeout=5.0, step=0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(step)
    return False


def _flow(reg):
    g = Graph("main")
    c = g.add_node(reg.create("source.constant", name="C", values={"kind": "int", "value": "3"}))
    p = g.add_node(reg.create("output.publish", name="P", values={"name_a": "count"}))
    g.add_link(c.id, "value", p.id, "a")
    return g


@pytest.fixture
def plc():
    sim = AdsSimulatorServer()
    sim.add_symbol("MAIN.bTrigger", "bool", False)
    sim.add_symbol("MAIN.nRequestId", "int32", 0)
    sim.add_symbol("MAIN.nCount", "int16", 7, comment="件数")
    sim.add_symbol("GVL.fWidth", "float64", 1.5)
    sim.add_symbol("GVL.fSpeed", "float32", 0.0)
    sim.add_symbol("GVL.aTraj", "float32", [0.0] * 40, count=40)
    sim.add_symbol("GVL.sName", "string", "abc", length=20)
    sim.add_symbol("GVL.nBig", "int64", 0)
    sim.add_symbol("GVL.nBeat", "uint16", 65534)
    sim.start()
    yield sim
    sim.stop()


def _device(plc, points=None, **config) -> AdsDevice:
    dev = AdsDevice("plc", {"host": "127.0.0.1", "port": plc.bound_port, "reconnect_s": 0.1,
                            "request_timeout_s": 1.0, **config})
    assert dev.load_points(points or []) == []
    return dev


# ============================================================ 报文字节
def test_ads_net_id_parsing():
    assert parse_net_id("192.168.1.10.1.1") == bytes([192, 168, 1, 10, 1, 1])
    assert format_net_id(bytes([5, 23, 45, 67, 1, 1])) == "5.23.45.67.1.1"
    assert default_net_id("192.168.1.10") == "192.168.1.10.1.1"
    for bad in ("", "192.168.1.10", "1.2.3.4.5.256", "a.b.c.d.e.f", "1.2.3.4.5.6.7"):
        with pytest.raises(CommError):
            parse_net_id(bad)


def test_ads_frame_bytes_match_specification():
    """读请求：索引组 0x4020、偏移 0x64、读 2 字节。逐字节对照协议文档里的布局。"""
    frame = build_frame(parse_net_id("192.168.1.10.1.1"), 851, parse_net_id("192.168.1.50.1.1"),
                        30001, 2, 0x0004, 0x12345678, struct.pack("<III", 0x4020, 100, 2))
    assert frame.hex() == (
        "0000" "2c000000"                    # AMS/TCP 头：保留 + 后续 44 字节
        "c0a8010a0101" "5303"                # 目标 Net ID + 端口 851
        "c0a801320101" "3175"                # 源 Net ID + 端口 30001
        "0200" "0400"                        # 命令 2（读），状态标志：请求
        "0c000000" "00000000" "78563412"     # 数据长度 12，错误码 0，调用编号
        "20400000" "64000000" "02000000")    # 索引组、索引偏移、长度
    buf = bytearray(frame[:20])
    assert split_frames(buf) == [] and len(buf) == 20        # 半帧：留在缓冲里
    buf += frame[20:] + frame
    packets = split_frames(buf)
    assert len(packets) == 2 and not buf                      # 粘包：切成两帧
    parsed = parse_ams(packets[0][1])
    assert (parsed.target_port, parsed.source_port, parsed.command) == (851, 30001, 2)
    assert parsed.invoke_id == 0x12345678 and not parsed.is_response
    with pytest.raises(CommError):
        split_frames(bytearray(struct.pack("<HI", 0, 0x7FFFFFFF)))   # 长度离谱：不是 ADS


class _RawPlc:
    """用原始套接字扮演 PLC：记下客户端发来的每一帧，按脚本回应答。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list = []
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        conn, _ = self.srv.accept()
        buf = bytearray()
        try:
            while self.replies:
                data = conn.recv(65536)
                if not data:
                    return
                buf += data
                for _, packet in split_frames(buf):
                    req = parse_ams(packet)
                    self.requests.append(req)
                    reply = self.replies.pop(0)
                    if reply is None:
                        return
                    for extra_invoke, body, error in reply:
                        conn.sendall(build_frame(req.source, req.source_port, req.target,
                                                 req.target_port, req.command, 0x0005,
                                                 req.invoke_id + extra_invoke, body, error))
        finally:
            conn.close()
            self.srv.close()


def test_ads_client_requests_byte_exact_and_ignores_stale_replies():
    ok = struct.pack("<I", 0)
    raw = _RawPlc([
        [(0, ok + struct.pack("<I", 4) + struct.pack("<I", 77), 0)],          # 取句柄
        # 先来一条调用编号对不上的旧应答，再来真的：旧的必须被丢掉
        [(-1, ok + struct.pack("<I", 2) + b"\xEE\xEE", 0), (0, ok + struct.pack("<I", 2) + b"\x39\x30", 0)],
        [(0, ok, 0)],                                                         # 写
        [(0, struct.pack("<II", 0x710, 0), 0)],                               # 返回码：找不到符号
        [(0, b"", 0x7)],                                                      # AMS 头里的错误
    ])
    c = AdsClient("127.0.0.1", raw.port, "192.168.1.10.1.1", 851, "192.168.1.50.1.1", 30001)
    assert c.get_handle("MAIN.nCount") == 77
    assert c.read(0xF005, 77, 2) == b"\x39\x30" and c.discarded == 1
    c.write(0xF005, 77, b"\x01\x00")
    with pytest.raises(AdsError) as e1:
        c.read(0xF005, 78, 2)
    assert e1.value.code == 0x710 and "找不到符号" in str(e1.value)
    with pytest.raises(AdsError) as e2:
        c.read_state()
    assert e2.value.code == 0x7 and "路由" in str(e2.value)
    c.close()
    r = raw.requests
    assert [x.command for x in r] == [9, 2, 3, 2, 4]
    assert format_net_id(r[0].target) == "192.168.1.10.1.1" and r[0].target_port == 851
    assert format_net_id(r[0].source) == "192.168.1.50.1.1" and r[0].source_port == 30001
    assert r[0].flags == 0x0004
    # 取句柄：读写命令，索引组 0xF003，读 4 字节，写入以 0 结尾的变量名
    assert r[0].data == struct.pack("<IIII", 0xF003, 0, 4, 12) + b"MAIN.nCount\x00"
    assert r[1].data == struct.pack("<III", 0xF005, 77, 2)
    assert r[2].data == struct.pack("<III", 0xF005, 77, 2) + b"\x01\x00"
    assert len({x.invoke_id for x in r}) == 5                  # 调用编号每次都不同


def test_ads_sum_read_request_and_per_item_errors():
    ok = struct.pack("<I", 0)
    body = struct.pack("<II", 0, 0x710) + b"\x07\x00" + b"\x00\x00\x00\x00"
    raw = _RawPlc([[(0, ok + struct.pack("<I", len(body)) + body, 0)]])
    c = AdsClient("127.0.0.1", raw.port)
    out = c.sum_read([(0xF005, 1, 2), (0xF005, 2, 4)])
    c.close()
    assert out == [(0, b"\x07\x00"), (0x710, b"\x00\x00\x00\x00")]   # 一个量出错不影响另一个
    # 批量读：索引组 0xF080，偏移＝子请求个数，读长度＝每个 4 字节返回码 + 数据
    assert raw.requests[0].data == (struct.pack("<IIII", 0xF080, 2, 8 + 6, 24)
                                    + struct.pack("<III", 0xF005, 1, 2)
                                    + struct.pack("<III", 0xF005, 2, 4))


def test_ads_symbol_entry_parsing():
    name, tname, comment = b"GVL.counter", b"UINT", b" Counter (in pulses)"
    body = name + b"\x00" + tname + b"\x00" + comment + b"\x00"
    entry = struct.pack("<IIIIIIHHH", 30 + len(body), 16448, 385000, 2, 18, 8,
                        len(name), len(tname), len(comment)) + body
    info, used = parse_symbol_entry(entry + b"tail")
    assert used == len(entry)
    assert (info.name, info.type_name, info.comment) == ("GVL.counter", "UINT", " Counter (in pulses)")
    assert (info.index_group, info.index_offset, info.size, info.dtype) == (16448, 385000, 2, "uint16")
    with pytest.raises(CommError):
        parse_symbol_entry(entry[:20])


def test_ads_udp_packets_byte_exact():
    """查询 Net ID 与添加路由的 UDP 报文，按抓包得到的布局逐字节核对。"""
    assert build_net_id_query().hex() == ("03661471" "00000000" "01000000"
                                          "010101010101" "1027" "00000000")
    pkt = build_add_route("192.168.1.50.1.1", "192.168.1.50", "Administrator", "1", "cvflow")
    assert pkt.hex() == (
        "03661471" "00000000" "06000000"            # 标识、调用编号、服务号 6（添加路由）
        "c0a801320101" "1027" "05000000"            # 发送方 Net ID、端口 10000、5 个字段
        "0c00" "0700" + b"cvflow\x00".hex()         # 路由名
        + "0700" "0600" "c0a801320101"              # 要登记的 Net ID
        + "0d00" "0e00" + b"Administrator\x00".hex()   # 用户名
        + "0200" "0200" + b"1\x00".hex()            # 密码
        + "0500" "0d00" + b"192.168.1.50\x00".hex())   # 本机地址


# ============================================================ 值编解码
def test_ads_value_encoding_is_little_endian():
    assert encode_ads(0x1234, "int16") == b"\x34\x12"
    assert encode_ads(-2, "int32") == b"\xfe\xff\xff\xff"
    assert encode_ads(1.5, "float32") == struct.pack("<f", 1.5)
    assert encode_ads(1.5, "float64") == struct.pack("<d", 1.5)
    assert encode_ads(True, "bool") == b"\x01" and encode_ads("false", "bool") == b"\x00"
    assert encode_ads([1, 0, 1], "bool", 3) == b"\x01\x00\x01"
    assert encode_ads([[1, 2], [3, 4]], "int16", 4) == struct.pack("<4h", 1, 2, 3, 4)
    assert encode_ads(70000, "int16") == struct.pack("<h", 32767)        # 越界截住，不回绕
    assert encode_ads(-5, "uint8") == b"\x00"
    assert encode_ads(2 ** 62 + 1, "int64") == struct.pack("<q", 2 ** 62 + 1)   # 不经过浮点
    assert encode_ads("AB", "string", length=4) == b"AB\x00\x00\x00"     # STRING(4) 占 5 字节
    assert encode_ads("ABCDEFG", "string", length=4) == b"ABCD\x00"
    assert decode_ads(b"AB\x00zz", "string", length=4) == "AB"
    assert decode_ads(struct.pack("<3f", 1, 2, 3), "float32", 3) == [1.0, 2.0, 3.0]
    assert decode_ads(b"\x01", "bool") is True and decode_ads(b"\x00\x02", "bool", 2) == [False, True]
    with pytest.raises(MapError):
        encode_ads([1, 2], "int16", 3)
    assert parse_raw_address("0x4020:100") == (0x4020, 100) and parse_raw_address("16416:0x10") == (16416, 16)
    assert parse_raw_address("MAIN.x") is None


def test_ads_point_validation_and_scaling():
    p = AdsPoint(name="w", symbol="GVL.fWidth", dtype="float32", scale=0.01, direction="read_write")
    assert p.size == 4 and p.iec_type == "REAL"
    assert p.encode(1.5) == struct.pack("<f", 150.0)                     # 写：值 ÷ 缩放
    assert p.decode(list(struct.pack("<f", 150.0))) == pytest.approx(1.5)   # 读：PLC 值 × 缩放
    arr = AdsPoint(name="t", symbol="GVL.aTraj", dtype="float32", count=40)
    assert arr.size == 160 and arr.iec_type == "ARRAY[0..39] OF REAL"
    assert AdsPoint(name="s", symbol="GVL.s", dtype="string", length=80).size == 81
    assert AdsPoint.from_dict({**p.to_dict(), "unknown": 1}).to_dict() == p.to_dict()
    for bad in ({"symbol": ""}, {"dtype": "float16"}, {"count": 0}, {"direction": "up"},
                {"dtype": "string", "count": 2}, {"dtype": "string", "length": 0}, {"poll_ms": -1}):
        with pytest.raises(MapError):
            AdsPoint(**{"name": "x", "symbol": "MAIN.x", **bad})


def test_ads_type_check_against_plc_symbol():
    lreal = SymbolInfo("GVL.f", "LREAL", "", 0x4040, 0, 8, 5)
    dint = SymbolInfo("GVL.n", "DINT", "", 0x4040, 0, 4, 3)
    arr = SymbolInfo("GVL.a", "ARRAY [0..39] OF REAL", "", 0x4040, 0, 160, 65)
    st = SymbolInfo("MAIN.st", "ST_Result", "", 0x4040, 0, 24, 65)
    s80 = SymbolInfo("GVL.s", "STRING(80)", "", 0x4040, 0, 81, 30)

    def pt(dtype, **kw):
        return AdsPoint(name="p", symbol="X", dtype=dtype, **kw)
    assert check_symbol(pt("float64"), lreal) == ""
    assert "字节数不一致" in check_symbol(pt("float32"), lreal)
    assert "一个是浮点一个是整数" in check_symbol(pt("float32"), dint)
    assert check_symbol(pt("uint32"), dint) == ""                         # 只差符号位：放行
    assert check_symbol(pt("float32", count=40), arr) == ""
    assert check_symbol(pt("float32", count=20), arr) == ""               # 只读数组的前一半：合法
    assert "超出了变量本身的大小" in check_symbol(pt("float32", count=41), arr)
    assert "类型不一致" in check_symbol(pt("int16"), SymbolInfo("s", "STRING(1)", "", 0, 0, 2, 30))
    assert guess_point_type(lreal) == ("float64", 1, 0)
    assert guess_point_type(arr) == ("float32", 40, 0)
    assert guess_point_type(s80) == ("string", 1, 80)
    assert guess_point_type(st) is None                                   # 结构体：得拆成员
    assert guess_point_type(SymbolInfo("b", "BOOL", "", 0, 0, 1, 33)) == ("bool", 1, 0)
    assert guess_point_type(SymbolInfo("t", "TIME", "", 0, 0, 4, 19)) == ("uint32", 1, 0)


# ============================================================ 设备 ↔ 模拟 PLC
def test_ads_connection_test_reports_device_state_and_first_point(plc):
    dev = _device(plc, [{"name": "count", "symbol": "MAIN.nCount", "dtype": "int16", "poll_ms": 20}])
    ok, msg = dev.test_connection()
    assert ok, msg
    assert "CVFlow Sim 3.1.4024" in msg and "运行" in msg and "count（MAIN.nCount）=7" in msg
    assert "127.0.0.1.1.1 端口 851" in msg
    assert dev._client is None                       # 只是测一下：不留连接
    plc.state = 6
    ok, msg = dev.test_connection()
    assert ok and "停止" in msg and "PLC 不在运行状态" in msg


def test_ads_connection_test_failures_say_why(plc):
    port = plc.bound_port
    ok, msg = _device(plc, ams_port=801).test_connection()
    assert not ok and "0x6" in msg and "851" in msg                      # ADS 端口号填错
    ok, msg = _device(plc, net_id="10.0.0.9.1.1").test_connection()
    assert not ok and "0x7" in msg and "AMS Net ID" in msg               # 目标 Net ID 填错
    ok, msg = _device(plc, net_id="1.2.3").test_connection()
    assert not ok and "六段" in msg
    dev = _device(plc, [{"name": "x", "symbol": "MAIN.nNope", "dtype": "int16"}])
    ok, msg = dev.test_connection()
    assert not ok and "可用" in msg and "数据点「x」读不到" in msg and "找不到符号" in msg
    plc.stop()
    ok, msg = AdsDevice("gone", {"host": "127.0.0.1", "port": port,
                                 "connect_timeout_s": 0.5}).test_connection()
    assert not ok and "连不上" in msg


def test_ads_missing_route_is_explained_and_auto_route_fixes_it():
    """PLC 上没有指向本机的路由：连接被直接挂断。提示里要给出该登记的 Net ID。"""
    sim = AdsSimulatorServer(routes=[], udp_port=0, password="secret")
    sim.add_symbol("MAIN.nCount", "int16", 5)
    sim.start()
    base = {"host": "127.0.0.1", "port": sim.bound_port, "udp_port": sim.bound_udp_port,
            "net_id": "127.0.0.1.1.1", "connect_timeout_s": 1.0}
    try:
        ok, msg = AdsDevice("a", base).test_connection()
        assert not ok and "路由" in msg and "127.0.0.1.1.1" in msg and "自动添加路由" in msg
        ok, msg = AdsDevice("b", {**base, "auto_route": True, "route_password": "wrong"}).test_connection()
        assert not ok and "用户名或密码不对" in msg
        dev = AdsDevice("c", {**base, "auto_route": True, "route_password": "secret"})
        assert dev.load_points([{"name": "n", "symbol": "MAIN.nCount", "dtype": "int16"}]) == []
        ok, msg = dev.test_connection()
        assert ok and "n（MAIN.nCount）=5" in msg, msg
        assert sim.routes == {"127.0.0.1.1.1"}
        # 目标 Net ID 留空：向 PLC 查询
        assert query_net_id("127.0.0.1", 1.0, sim.bound_udp_port) == "127.0.0.1.1.1"
        sim.net_id = "5.23.45.67.1.1"
        auto = AdsDevice("d", {**base, "net_id": ""})
        ok, msg = auto.test_connection()
        assert ok and "5.23.45.67.1.1" in msg, msg
        with pytest.raises(CommError):
            add_route("127.0.0.1", "1.2.3.4.1.1", "1.2.3.4", "Administrator", "bad",
                      port=sim.bound_udp_port)
    finally:
        sim.stop()


def test_ads_read_write_by_symbol_name(plc):
    dev = _device(plc, [
        {"name": "count", "symbol": "main.ncount", "dtype": "int16", "direction": "read_write"},
        {"name": "width", "symbol": "GVL.fWidth", "dtype": "float64", "direction": "read_write"},
        {"name": "traj", "symbol": "GVL.aTraj", "dtype": "float32", "count": 40, "direction": "read_write"},
        {"name": "name", "symbol": "GVL.sName", "dtype": "string", "length": 20, "direction": "read_write"},
        {"name": "big", "symbol": "GVL.nBig", "dtype": "int64", "direction": "read_write"},
        {"name": "ro", "symbol": "MAIN.nRequestId", "dtype": "int32"},
    ])
    try:
        assert dev.read_point("count") == 7                  # 变量名不分大小写
        dev.write_point("count", -5)
        assert plc.get("MAIN.nCount") == -5
        dev.write_point("width", 12.25)
        assert plc.get("GVL.fWidth") == 12.25 and dev.read_point("width") == 12.25
        pts = [[i, i + 0.5] for i in range(20)]              # 轨迹：20 个点摊平成 40 个 REAL
        dev.write_point("traj", pts)
        assert plc.get("GVL.aTraj") == [v for p in pts for v in p]
        assert dev.read_point("traj")[:4] == [0.0, 0.5, 1.0, 1.5]
        with pytest.raises(MapError):
            dev.write_point("traj", [1.0, 2.0])
        dev.write_point("name", "hello")
        assert plc.get("GVL.sName") == "hello" and dev.read_point("name") == "hello"
        dev.write_point("big", 2 ** 62 + 1)
        assert plc.get("GVL.nBig") == 2 ** 62 + 1 and dev.read_point("big") == 2 ** 62 + 1
        with pytest.raises(CommError, match="不允许写"):
            dev.write_point("ro", 1)
        # 不建数据点，直接按变量名读写：类型由 PLC 说了算
        assert dev.read_value("GVL.fWidth") == 12.25 and dev.read_value("GVL.sName") == "hello"
        dev.write_value("GVL.fSpeed", 3.5)
        assert plc.get("GVL.fSpeed") == 3.5
        dev.write_value("MAIN.nCount", 9, "int16")
        assert dev.read_value("MAIN.nCount", "int16") == 9
        with pytest.raises(CommError, match="请建数据点"):
            dev.read_value("GVL.aTraj")
        # 索引组:偏移 的写法，不走符号表
        info = dev.symbol_info("MAIN.nCount")
        assert dev.read_value(f"0x{info.index_group:X}:{info.index_offset}", "int16") == 9
        names = {s.name: s for s in dev.list_symbols()}
        assert names["MAIN.nCount"].comment == "件数" and names["GVL.aTraj"].size == 160
        assert guess_point_type(names["GVL.aTraj"]) == ("float32", 40, 0)
    finally:
        dev.disconnect()


def test_ads_wrong_type_is_refused_not_misread(plc):
    """LREAL 配成 REAL：PLC 肯给前 4 个字节，但那是个错的数——所以直接拒绝。"""
    dev = _device(plc, [
        {"name": "width", "symbol": "GVL.fWidth", "dtype": "float32", "direction": "read_write"},
        {"name": "loose", "symbol": "GVL.fWidth", "dtype": "float32", "direction": "read_write"}])
    try:
        with pytest.raises(CommError, match="LREAL（8 字节）.*REAL（4 字节）.*字节数不一致"):
            dev.read_point("width")
        with pytest.raises(CommError, match="字节数不一致"):
            dev.write_point("width", 2.0)
        assert plc.get("GVL.fWidth") == 1.5                   # 没有被写坏
        assert dev.point_value("width").valid is False and "字节数不一致" in dev.point_value("width").error
        assert dev.read_value("GVL.fWidth") == 1.5            # 同一个变量按对的类型照样能读
    finally:
        dev.disconnect()
    off = _device(plc, [{"name": "width", "symbol": "GVL.fWidth", "dtype": "float32"}], check_types=False)
    try:
        assert isinstance(off.read_point("width"), float)     # 关掉核对：照 PLC 给的读
    finally:
        off.disconnect()


def test_ads_polling_fires_point_changes_in_one_snapshot(plc):
    dev = _device(plc, [
        {"name": "trigger", "symbol": "MAIN.bTrigger", "dtype": "bool", "poll_ms": 10},
        {"name": "request_id", "symbol": "MAIN.nRequestId", "dtype": "int32", "poll_ms": 10},
        {"name": "missing", "symbol": "MAIN.nNope", "dtype": "int16", "poll_ms": 10},
        {"name": "idle", "symbol": "MAIN.nCount", "dtype": "int16"}])
    seen = []
    dev.on_point_change(lambda d, p, old, new: seen.append(
        (p.name, old, new, d.point_value("request_id").value)))
    dev.connect()
    try:
        assert _wait(lambda: dev.connected)
        assert _wait(lambda: dev.point_value("trigger").valid)
        assert seen == []                                     # 第一次读到只建基线，不算变化
        with plc.lock:                                        # PLC 在一个周期里同时改两个变量
            plc.set("MAIN.nRequestId", 1001)
            plc.set("MAIN.bTrigger", True)
        assert _wait(lambda: len(seen) == 2)
        # 触发位的通知发出来时，请求编号已经是同一份快照里的新值
        assert ("trigger", False, True, 1001) in seen and ("request_id", 0, 1001, 1001) in seen
        bad = dev.point_value("missing")
        assert not bad.valid and "找不到符号" in bad.error       # 配错的点不影响别的点
        assert dev.point_value("idle").valid is False            # 不轮询的点不会去读
        assert dev.info()["ads_state"] == "运行" and "运行" in dev.peer_text()
        # 一轮只发一条批量读（0xF080），不是每个点一条
        plc.commands.clear()
        time.sleep(0.2)
        reads = [c for c in plc.commands if c[0] == 2]
        sums = [c for c in plc.commands if c[0] == 9 and c[1] == 0xF080]
        assert len(sums) >= 5 and not reads
    finally:
        dev.disconnect()
    assert dev.point_value("trigger").stale                   # 断开后旧值标成过期
    assert not plc._handles                                   # 正常断开：句柄都还给 PLC 了


def test_ads_falls_back_when_plc_has_no_sum_or_symbol_info(plc):
    plc.sum_supported = False
    plc.info_supported = False
    dev = _device(plc, [
        {"name": "trigger", "symbol": "MAIN.bTrigger", "dtype": "bool", "poll_ms": 10},
        {"name": "count", "symbol": "MAIN.nCount", "dtype": "int16", "poll_ms": 10}])
    seen = []
    dev.on_point_change(lambda d, p, old, new: seen.append((p.name, new)))
    dev.connect()
    try:
        assert _wait(lambda: dev.point_value("count").valid and dev.point_value("trigger").valid)
        assert dev._sum_ok is False
        plc.set("MAIN.nCount", 8)
        assert _wait(lambda: ("count", 8) in seen)
        plc.commands.clear()
        time.sleep(0.15)
        assert not [c for c in plc.commands if c[1] == 0xF080]      # 试过一次不行就不再试
    finally:
        dev.disconnect()


def test_ads_recovers_from_stale_handles_and_reconnects(plc):
    dev = _device(plc, [
        {"name": "count", "symbol": "MAIN.nCount", "dtype": "int16", "direction": "read_write", "poll_ms": 10},
        {"name": "trigger", "symbol": "MAIN.bTrigger", "dtype": "bool", "poll_ms": 10}])
    dev.connect()
    try:
        assert _wait(lambda: dev.point_value("count").value == 7)
        plc.invalidate_handles()                              # PLC 重新下载了程序
        plc.set("MAIN.nCount", 11)
        assert _wait(lambda: dev.point_value("count").value == 11 and not dev.point_value("count").stale)
        plc.invalidate_handles()
        dev.write_point("count", 12)                          # 主动写：当场重新取句柄
        assert plc.get("MAIN.nCount") == 12
        gen = dev.generation
        plc.drop_clients()                                    # 网线拔了一下
        assert _wait(lambda: dev.generation > gen and dev.connected, 5.0)
        plc.set("MAIN.nCount", 13)
        assert _wait(lambda: dev.point_value("count").value == 13)
        plc.state = 15                                        # PLC 切到配置模式：ADS 端口消失
        assert _wait(lambda: not dev.connected, 5.0) and "0x6" in dev.last_error
        assert dev.point_value("count").stale
        plc.state = 5
        assert _wait(lambda: dev.connected, 5.0)
    finally:
        dev.disconnect()


def test_ads_heartbeat_point_increments_and_wraps(plc):
    dev = _device(plc, [{"name": "beat", "symbol": "GVL.nBeat", "dtype": "uint16",
                         "direction": "read_write"}], heartbeat_point="beat")
    dev.connect()
    try:
        assert _wait(lambda: dev.connected)
        dev.heartbeat()
        assert plc.get("GVL.nBeat") == 65535
        dev.heartbeat()
        assert plc.get("GVL.nBeat") == 0                      # 到顶回零，不卡在最大值
    finally:
        dev.disconnect()


# ============================================================ 管理器：触发 → 流程 → 回写
def test_ads_trigger_runs_flow_and_writes_results(reg):
    sim = AdsSimulatorServer()
    for name, dtype in (("MAIN.bTrigger", "bool"), ("MAIN.nCount", "int16"), ("MAIN.fTime", "float32"),
                        ("MAIN.bOk", "bool")):
        sim.add_symbol(name, dtype, 0)
    sim.start()
    bus = EventBus()
    sol = Solution("ads", bus)
    g = sol.add_flow(_flow(reg))
    runner = FlowRunner(g, sol.variables, bus)
    mgr = CommManager(bus, sol.variables)
    dev = mgr.add_device("plc", "ads", {"host": "127.0.0.1", "port": sim.bound_port}, points=[
        {"name": "trigger", "symbol": "MAIN.bTrigger", "dtype": "bool", "poll_ms": 10},
        {"name": "count", "symbol": "MAIN.nCount", "dtype": "int16", "direction": "write"}])
    mgr.add_receive_rule(ReceiveRule(name="trig", device="plc", source="datapoint", match="rising",
                                     point="trigger", flow="main"))
    mgr.add_send_rule(SendRule(name="res", device="plc", flow="main", template="",
                               points=[{"point": "count", "source": "out.count"}],
                               registers=[{"address": "MAIN.fTime", "expr": "{duration_ms}", "kind": "float32"},
                                          {"address": "MAIN.bOk", "expr": "{ok}", "kind": "auto"}]))
    mgr.set_runners({"main": runner})
    try:
        assert isinstance(dev, AdsDevice) and mgr.validate() == []
        ok, msg = mgr.test_connection("plc")
        assert ok, msg
        mgr.connect_all()
        runner.start()
        assert _wait(lambda: dev.connected)
        sim.set("MAIN.bTrigger", True)
        assert _wait(lambda: runner.stats.count == 1, 5.0)
        assert _wait(lambda: sim.get("MAIN.nCount") == 3 and sim.get("MAIN.bOk") is True, 5.0)
        assert sim.get("MAIN.fTime") > 0
        time.sleep(0.2)
        assert runner.stats.count == 1                        # 触发位一直为真：不重复执行
        sim.set("MAIN.bTrigger", False)
        time.sleep(0.1)
        sim.set("MAIN.bTrigger", True)
        assert _wait(lambda: runner.stats.count == 2, 5.0)
        # 保存再读回来：数据点还是 ADS 的那一种
        saved = mgr.to_dict()
        assert saved["devices"][0]["points"][0]["symbol"] == "MAIN.bTrigger"
        other = CommManager(EventBus(), sol.variables)
        assert other.load_dict(json.loads(json.dumps(saved))) == []
        clone = other.devices["plc"]
        assert isinstance(clone, AdsDevice) and clone.point("count").symbol == "MAIN.nCount"
        other.shutdown()
        copy = mgr.duplicate_device("plc")
        assert copy.points.names() == ["trigger", "count"] and isinstance(copy.point("count"), AdsPoint)
    finally:
        runner.stop()
        mgr.shutdown()
        sim.stop()


# ============================================================ 互通：第三方 pyads
def test_ads_interoperates_with_pyads_test_server():
    """对端是 pyads 自带的测试服务器（第三方独立实现的 ADS 服务端）。没装 pyads 就跳过。"""
    pytest.importorskip("pyads")
    from pyads import constants
    from pyads.testserver import AdsTestServer, AdvancedHandler, PLCVariable
    handler = AdvancedHandler()
    handler.add_variable(PLCVariable("MAIN.bTrigger", False, constants.ADST_BIT, "BOOL"))
    handler.add_variable(PLCVariable("MAIN.nCount", 7, constants.ADST_INT16, "INT"))
    handler.add_variable(PLCVariable("GVL.fWidth", 1.5, constants.ADST_REAL64, "LREAL"))
    srv = AdsTestServer(handler=handler, ip_address="127.0.0.1", port=0, logging=False)
    port = srv.server.getsockname()[1]
    srv.start()
    # 它的批量读只认「索引组 + 偏移」，不认句柄，所以这里关掉批量读，逐个按句柄读
    dev = AdsDevice("plc", {"host": "127.0.0.1", "port": port, "sum_read": False, "reconnect_s": 0.1})
    assert dev.load_points([
        {"name": "trigger", "symbol": "MAIN.bTrigger", "dtype": "bool", "poll_ms": 10},
        {"name": "count", "symbol": "MAIN.nCount", "dtype": "int16", "direction": "read_write", "poll_ms": 10},
        {"name": "width", "symbol": "GVL.fWidth", "dtype": "float64", "direction": "read_write"}]) == []
    seen = []
    dev.on_point_change(lambda d, p, old, new: seen.append((p.name, old, new)))
    try:
        ok, msg = dev.test_connection()
        assert ok and "TestServer 1.2.3" in msg and "count" not in msg.split("trigger")[0], msg
        c = AdsClient("127.0.0.1", port)
        info = c.symbol_info("GVL.fWidth")
        assert (info.name, info.type_name, info.size, info.dtype) == ("GVL.fWidth", "LREAL", 8, "float64")
        assert c.sum_read([(info.index_group, info.index_offset, 8)]) == [(0, struct.pack("<d", 1.5))]
        c.close()
        dev.connect()
        assert _wait(lambda: dev.connected and dev.point_value("count").value == 7)
        handler.get_variable_by_name("MAIN.bTrigger").write(b"\x01")
        assert _wait(lambda: ("trigger", False, True) in seen)
        dev.write_point("width", 2.75)
        assert struct.unpack("<d", handler.get_variable_by_name("GVL.fWidth").value)[0] == 2.75
        dev.write_point("count", -3)
        assert _wait(lambda: ("count", 7, -3) in seen)
    finally:
        dev.disconnect()
        srv.stop()


def test_ads_udp_packets_match_pyads(monkeypatch):
    """添加路由 / 查询 Net ID 的报文和 pyads 发出去的逐字节一致。没装 pyads 就跳过。"""
    ex = pytest.importorskip("pyads.pyads_ex")
    sent = []
    head = b"\x03\x66\x14\x71" + bytes(4)
    tail = bytes([5, 1, 2, 3, 1, 1]) + struct.pack("<H", 10000)

    def fake(ip, message, expected):
        sent.append(message)
        if message[8] == 6:
            return head + b"\x06\x00\x00\x80" + tail + struct.pack("<IHHI", 1, 1, 4, 0), None
        return head + b"\x01\x00\x00\x80" + tail + bytes(8), None
    monkeypatch.setattr(ex, "send_raw_udp_message", fake)
    assert ex.adsAddRouteToPLC("192.168.1.50.1.1", "192.168.1.50", "192.168.1.10",
                               "Administrator", "1", route_name="cvflow") is True
    assert sent[-1] == build_add_route("192.168.1.50.1.1", "192.168.1.50", "Administrator", "1", "cvflow")
    assert ex.adsGetNetIdForPLC("192.168.1.10") == "5.1.2.3.1.1"
    assert sent[-1] == build_net_id_query()


# ============================================================ 示例方案 demo_ads
def test_ads_example_solution_full_handshake_cycle():
    path = SOLUTIONS / "demo_ads.json"
    assert path.is_file(), f"{path} 不存在，请先运行 python examples/build_handshake_demos.py demo_ads"
    data = json.loads(path.read_text(encoding="utf-8"))
    sim = AdsSimulatorServer()
    for p in data["comm"]["devices"][0]["points"]:            # PLC 里照数据点表声明变量
        sim.add_symbol(p["symbol"], p["dtype"], 0)
    sim.start()
    data["comm"]["devices"][0]["config"]["port"] = sim.bound_port
    sol = Solution.from_dict(data, base_dir=path.parent)
    sol.path = path
    from cvflow.core import paths
    paths.set_base_dir(path.parent)
    mgr = CommManager(sol.bus, sol.variables)
    errors = mgr.load_dict(sol.comm_config)
    runners = {n: FlowRunner(g, sol.variables, sol.bus) for n, g in sol.flows.items()}
    mgr.set_runners(runners)
    set_manager(mgr)
    g = "GVL_Vision."
    try:
        assert errors == [] and mgr.validate() == [], (errors, mgr.validate())
        start_errors = mgr.connect_all()
        for r in runners.values():
            start_errors += r.start()
        assert start_errors == []
        dev = mgr.devices["PLC"]
        assert _wait(lambda: dev.connected, 10)
        assert _wait(lambda: sim.get(g + "bReady") is True, 10)        # Ready 由视觉写上来
        with sim.lock:
            sim.set(g + "nRequestId", 4001)
            sim.set(g + "bTrigger", True)
        assert _wait(lambda: sim.get(g + "bDone") is True, 15)
        assert sim.get(g + "bBusy") is False and sim.get(g + "nResult") in (1, 2)
        assert sim.get(g + "nErrorCode") == 0
        assert sim.get(g + "nDoneId") == 4001                           # 完成编号＝请求编号
        assert sim.get(g + "nHoles") == 3
        assert 0 <= sim.get(g + "fX") < 2000 and 300 < sim.get(g + "fWidth") < 500
        assert runners["main"].stats.count == 1
        sim.set(g + "bTrigger", False)
        sim.set(g + "bAck", True)                                      # 确认 → 复位
        assert _wait(lambda: sim.get(g + "bDone") is False, 10)
        assert _wait(lambda: sim.get(g + "bReady") is True, 10)
        assert _wait(lambda: sim.get(g + "nHeartbeat") >= 1, 10)        # 心跳
        sim.set(g + "bAck", False)
        time.sleep(0.1)
        with sim.lock:
            sim.set(g + "nRequestId", 4002)
            sim.set(g + "bTrigger", True)
        assert _wait(lambda: sim.get(g + "nDoneId") == 4002, 15)
        assert runners["main"].stats.count == 2
    finally:
        for r in runners.values():
            r.stop()
        mgr.shutdown()
        set_manager(None)
        sim.stop()
