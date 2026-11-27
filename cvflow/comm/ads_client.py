"""倍福 ADS 协议层（AMS/TCP）：报文拼装/解析、按符号名读写、批量读写、符号表，
以及 UDP 48899 上的两个辅助请求（查询对端的 AMS Net ID、在 PLC 上登记路由）。

为什么自己实现而不用 pyads：
* **本机不用装 TwinCAT**。pyads 在 Windows 上调的是 TwinCAT 自带的 ``TcAdsDll.dll``，视觉工控机
  得先装一套倍福的运行库才能用。这里直接用 TCP 连 PLC 的 48898 端口，协议自己拼，
  只要 PLC 上有一条指向本机的路由就能通。
* **统一调度**。和 Modbus 主站同样的理由：轮询与流程里的主动读写排在同一把锁上，应答按
  调用编号（Invoke ID）对号入座，迟到的应答和 PLC 主动推来的通知一律丢弃，不会错配。

pyads 只作为**测试对端**（第三方独立实现）使用，不是运行时依赖。

报文结构（全部小端）::

    AMS/TCP 头 6 字节：保留(2)=0 | 后续长度(4)
    AMS 头    32 字节：目标 NetId(6) 目标端口(2) | 源 NetId(6) 源端口(2)
                       命令号(2) 状态标志(2) 数据长度(4) 错误码(4) 调用编号(4)
    数据：     随命令而定；应答的前 4 字节是 ADS 返回码

用到的命令：1 读设备信息、2 读、3 写、4 读状态、9 读写。按符号名访问走索引组
0xF003（按名字取句柄）/ 0xF005（按句柄读写）/ 0xF006（释放句柄）/ 0xF009（符号信息），
批量读写走 0xF080 / 0xF081，符号表上传走 0xF00C / 0xF00B。
"""
from __future__ import annotations

import socket
import struct
import threading
from dataclasses import dataclass
from typing import Any

from .base import CommError

ADS_TCP_PORT = 48898
ADS_UDP_PORT = 48899

CMD_READ_DEVICE_INFO = 1
CMD_READ = 2
CMD_WRITE = 3
CMD_READ_STATE = 4
CMD_WRITE_CONTROL = 5
CMD_ADD_NOTIFICATION = 6
CMD_DEL_NOTIFICATION = 7
CMD_NOTIFICATION = 8
CMD_READ_WRITE = 9

FLAG_REQUEST = 0x0004            # ADS 命令，请求
FLAG_RESPONSE = 0x0005           # ADS 命令，应答

IG_SYM_HNDBYNAME = 0xF003
IG_SYM_VALBYHND = 0xF005
IG_SYM_RELEASEHND = 0xF006
IG_SYM_INFOBYNAMEEX = 0xF009
IG_SYM_UPLOAD = 0xF00B
IG_SYM_UPLOADINFO = 0xF00C
IG_SUMUP_READ = 0xF080
IG_SUMUP_WRITE = 0xF081

#: 一条批量请求里最多放多少个子请求（倍福的建议上限）。
SUM_MAX_ITEMS = 500
#: 单帧上限。正常的 ADS 报文远小于这个数；超过就当成畸形报文，不去分配内存。
MAX_FRAME = 16 * 1024 * 1024

ADS_STATES = {0: "无效", 1: "空闲", 2: "复位", 3: "初始化", 4: "启动中", 5: "运行", 6: "停止",
              7: "保存配置", 8: "加载配置", 9: "掉电", 10: "上电", 11: "错误", 12: "关机",
              13: "挂起", 14: "恢复", 15: "配置模式", 16: "重新配置"}
STATE_RUN, STATE_STOP, STATE_CONFIG = 5, 6, 15

#: 返回码的中文说明。只收常见的；其余按十六进制原样报。
ERROR_TEXT = {
    0x001: "内部错误",
    0x002: "没有实时运行环境",
    0x004: "邮箱已满，报文没发出去",
    0x006: "目标端口不存在（PLC 程序没在运行，或 ADS 端口号填错：TwinCAT 3 是 851，TwinCAT 2 是 801）",
    0x007: "找不到目标机器（目标 AMS Net ID 填错，或缺少路由）",
    0x008: "未知的命令号",
    0x00D: "端口未连接",
    0x00F: "AMS Net ID 无效",
    0x012: "端口被禁用",
    0x018: "AMS 端口无效",
    0x01E: "访问被拒绝（PLC 要求加密的 Secure ADS）",
    0x700: "设备错误",
    0x701: "对端不支持这项服务",
    0x702: "索引组无效",
    0x703: "索引偏移无效",
    0x704: "不允许读/写",
    0x705: "数据长度不对（数据点的类型或数量和 PLC 里的变量不一致）",
    0x706: "参数值无效",
    0x707: "设备未就绪",
    0x708: "设备忙",
    0x70A: "PLC 内存不足",
    0x70B: "参数值无效",
    0x70C: "找不到对象",
    0x70D: "语法错误",
    0x70E: "对象不匹配",
    0x70F: "对象已存在",
    0x710: "找不到符号（变量名写错，或变量没有被 PLC 程序用到所以没进符号表）",
    0x711: "符号版本失效（PLC 程序改过，句柄要重新取）",
    0x712: "服务器状态无效",
    0x713: "不支持的通知方式",
    0x714: "通知句柄无效",
    0x716: "通知句柄用完了",
    0x718: "设备未初始化",
    0x719: "设备超时",
    0x722: "符号未激活（PLC 程序改过，句柄要重新取）",
    0x723: "访问被拒绝",
    0x724: "缺少授权",
    0x745: "ADS 超时",
    0x746: "端口未打开",
    0x748: "没有 AMS 地址",
}
#: 句柄失效类的返回码：重新按名字取一次句柄就能恢复（PLC 重新下载过程序之后常见）。
STALE_HANDLE_CODES = (0x70C, 0x710, 0x711, 0x714, 0x722)
#: 对端根本不认这种请求（老控制器没有批量读写、没有符号信息）。
UNSUPPORTED_CODES = (0x701, 0x702, 0x703)

#: 数据类型 → (struct 格式, 字节数, ADS 类型号, IEC 61131 里的写法)。全部小端。
ADS_TYPES: dict[str, tuple[str, int, int, str]] = {
    "bool":    ("B", 1, 33, "BOOL"),
    "int8":    ("b", 1, 16, "SINT"),
    "uint8":   ("B", 1, 17, "USINT / BYTE"),
    "int16":   ("h", 2, 2,  "INT"),
    "uint16":  ("H", 2, 18, "UINT / WORD"),
    "int32":   ("i", 4, 3,  "DINT"),
    "uint32":  ("I", 4, 19, "UDINT / DWORD"),
    "int64":   ("q", 8, 20, "LINT"),
    "uint64":  ("Q", 8, 21, "ULINT / LWORD"),
    "float32": ("f", 4, 4,  "REAL"),
    "float64": ("d", 8, 5,  "LREAL"),
    "string":  ("",  0, 30, "STRING"),
}
ADST_STRING, ADST_BIT, ADST_BIGTYPE = 30, 33, 65
#: ADS 类型号 → 数据类型。PLC 把 BOOL 报成 33（位），个别版本报成 17（字节）。
DTYPE_BY_ADST = {adst: name for name, (_, _, adst, _) in ADS_TYPES.items()}


class AdsError(CommError):
    """PLC 回了非零的返回码——链路是通的，是这一次请求被拒绝了。"""

    def __init__(self, code: int, where: str = "") -> None:
        self.code = int(code)
        text = ERROR_TEXT.get(self.code, "")
        super().__init__(f"ADS{f' {where}' if where else ''}：返回码 0x{self.code:X}"
                         + (f"，{text}" if text else ""))


# ----------------------------------------------------------------- AMS Net ID
def parse_net_id(text: str) -> bytes:
    """``"192.168.1.10.1.1"`` → 6 个字节。写法不对抛 ``CommError``。"""
    parts = str(text or "").strip().split(".")
    try:
        vals = [int(p) for p in parts]
    except ValueError:
        vals = []
    if len(vals) != 6 or any(not 0 <= v <= 255 for v in vals):
        raise CommError(f"AMS Net ID {text!r} 不对：要六段 0…255 的数字，形如 192.168.1.10.1.1")
    return bytes(vals)


def format_net_id(raw: bytes) -> str:
    return ".".join(str(b) for b in bytes(raw)[:6])


def default_net_id(ip: str) -> str:
    """没有另外指定时的惯例：IP 后面补 ``.1.1``。"""
    try:
        socket.inet_aton(ip)
        if ip.count(".") == 3:
            return f"{ip}.1.1"
    except OSError:
        pass
    return "127.0.0.1.1.1"


# ----------------------------------------------------------------- 符号信息
@dataclass
class SymbolInfo:
    """PLC 符号表里的一条：名字、类型、占多少字节、在哪个索引组/偏移。"""

    name: str = ""
    type_name: str = ""
    comment: str = ""
    index_group: int = 0
    index_offset: int = 0
    size: int = 0
    data_type: int = 0
    flags: int = 0

    @property
    def dtype(self) -> str:
        """能直接对上的数据类型；结构体、数组这类对不上的给空串。"""
        kind = DTYPE_BY_ADST.get(self.data_type, "")
        if kind == "uint8" and self.type_name.strip().upper() == "BOOL":
            return "bool"                # 个别版本把 BOOL 报成字节
        return kind

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.type_name, "comment": self.comment,
                "size": self.size, "dtype": self.dtype}


_ENTRY = struct.Struct("<IIIIIIHHH")


def _ads_text(raw: bytes) -> str:
    """符号表里的文字。变量名都是 ASCII；注释可能是中文，新版 TwinCAT 用 UTF-8，老版本跟着
    编程电脑的系统代码页走（中文系统是 GBK），所以挨个试。"""
    data = bytes(raw).split(b"\x00", 1)[0]
    for encoding in ("utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("cp1252", errors="replace")


def parse_symbol_entry(data: bytes, offset: int = 0) -> tuple[SymbolInfo, int]:
    """解析一条符号信息，返回 ``(符号, 这一条占的字节数)``。

    名字、类型、注释按各自的长度字段切，中间各隔一个结束符。
    """
    if len(data) - offset < _ENTRY.size:
        raise CommError("ADS：符号信息不完整")
    entry_len, group, offs, size, data_type, flags, n_name, n_type, n_comment = \
        _ENTRY.unpack_from(data, offset)
    p = offset + _ENTRY.size
    name = _ads_text(data[p:p + n_name])
    p += n_name + 1
    type_name = _ads_text(data[p:p + n_type])
    p += n_type + 1
    comment = _ads_text(data[p:p + n_comment])
    info = SymbolInfo(name=name, type_name=type_name, comment=comment, index_group=group,
                      index_offset=offs, size=size, data_type=data_type, flags=flags)
    return info, (entry_len if entry_len >= _ENTRY.size else len(data) - offset)


# ----------------------------------------------------------------- 报文
_AMS = struct.Struct("<6sH6sHHHIII")


def build_frame(target: bytes, target_port: int, source: bytes, source_port: int,
                command: int, flags: int, invoke_id: int, payload: bytes = b"",
                error: int = 0) -> bytes:
    """拼一帧完整的 AMS/TCP 报文。"""
    ams = _AMS.pack(target, target_port, source, source_port, command, flags,
                    len(payload), error, invoke_id) + payload
    return struct.pack("<HI", 0, len(ams)) + ams


@dataclass
class AmsFrame:
    target: bytes
    target_port: int
    source: bytes
    source_port: int
    command: int
    flags: int
    error: int
    invoke_id: int
    data: bytes

    @property
    def is_response(self) -> bool:
        return bool(self.flags & 0x0001)


def parse_ams(packet: bytes) -> AmsFrame:
    """解析 AMS 头 + 数据（不含 6 字节的 AMS/TCP 头）。"""
    if len(packet) < _AMS.size:
        raise CommError(f"ADS：报文只有 {len(packet)} 字节，不够一个 AMS 头")
    target, tport, source, sport, command, flags, length, error, invoke = _AMS.unpack_from(packet)
    return AmsFrame(target, tport, source, sport, command, flags, error, invoke,
                    bytes(packet[_AMS.size:_AMS.size + length]))


def split_frames(buf: bytearray) -> list[tuple[int, bytes]]:
    """从接收缓冲里切出所有完整的帧，返回 ``[(保留字, AMS 报文), …]``；不完整的留在缓冲里。"""
    out: list[tuple[int, bytes]] = []
    while len(buf) >= 6:
        reserved, length = struct.unpack_from("<HI", buf)
        if length > MAX_FRAME:
            raise CommError(f"ADS：帧长度 {length} 不合理，对端发来的不是 ADS 报文")
        if len(buf) < 6 + length:
            break
        out.append((reserved, bytes(buf[6:6 + length])))
        del buf[:6 + length]
    return out


# ----------------------------------------------------------------- 客户端
class AdsClient:
    """一条到 PLC 的 ADS 连接。所有请求串行，按调用编号匹配应答。"""

    def __init__(self, host: str, port: int = ADS_TCP_PORT, target_net_id: str = "",
                 target_port: int = 851, source_net_id: str = "", source_port: int = 0,
                 timeout: float = 1.0, connect_timeout: float = 3.0) -> None:
        self.host, self.port = str(host), int(port)
        self.target_net_id = target_net_id or default_net_id(self.host)
        self.target_port = int(target_port)
        self.source_net_id = source_net_id
        self.source_port = int(source_port)
        self.timeout = float(timeout)
        self.connect_timeout = float(connect_timeout)
        self.requests = 0
        self.failures = 0
        self.responses = 0            # 本次连接上收到过几条有效应答
        self.discarded = 0            # 丢掉的迟到应答 / 通知
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._invoke = 0
        self._lock = threading.RLock()
        self._target = parse_net_id(self.target_net_id)
        self._source = parse_net_id(self.source_net_id) if self.source_net_id else b""

    # ---- 连接 ----
    @property
    def is_open(self) -> bool:
        return self._sock is not None

    def open(self) -> None:
        with self._lock:
            if self._sock is not None:
                return
            try:
                s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
            except OSError as e:
                raise CommError(f"连不上 {self.host}:{self.port}：{e}") from None
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = s
            self._buf.clear()
            self.responses = 0
            local_ip, local_port = s.getsockname()[:2]
            if not self.source_net_id:
                # 惯例：本机 IP.1.1。PLC 上的路由登记的就得是这个 ID
                self.source_net_id = default_net_id(local_ip)
            self._source = parse_net_id(self.source_net_id)
            if not self.source_port:
                self.source_port = 30000 + (local_port % 30000)

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            self._buf.clear()

    def _route_hint(self, hung_up: bool = True) -> str:
        """连上了却立刻被挂断：倍福的路由器对没有登记过的来源就是这么处理的。"""
        if self.responses:
            return ""
        if not hung_up:
            return (f"（这条连接上还没收到过任何应答：检查 PLC 上有没有指向本机 "
                    f"{self.source_net_id} 的路由，以及 PLC 的 AMS Net ID {self.target_net_id} 对不对）")
        return (f"。PLC 没有应答就挂断了，通常是 PLC 上没有指向本机的路由："
                f"到 TwinCAT 的路由（Routes）里添加一条，AMS Net ID 填 {self.source_net_id}、"
                f"地址填本机 IP，或者在设备参数里打开「自动添加路由」")

    # ---- 一问一答 ----
    def request(self, command: int, payload: bytes = b"") -> bytes:
        """发一条请求，返回应答的数据区（不含返回码之外的任何头）。"""
        with self._lock:
            self.open()
            assert self._sock is not None
            self._invoke = (self._invoke % 0xFFFFFFFF) + 1
            invoke = self._invoke
            frame = build_frame(self._target, self.target_port, self._source, self.source_port,
                                command, FLAG_REQUEST, invoke, payload)
            self.requests += 1
            try:
                self._sock.settimeout(self.timeout)
                self._sock.sendall(frame)
                reply = self._wait_reply(command, invoke)
            except AdsError:
                self.failures += 1
                raise
            except socket.timeout:
                self.failures += 1
                raise CommError(f"ADS：{self.timeout:g} 秒内没有收到应答"
                                f"{self._route_hint(hung_up=False)}") from None
            except OSError as e:
                self.failures += 1
                hint = self._route_hint()
                self.close()
                raise CommError(f"ADS：连接中断（{e}）{hint}") from None
            except CommError:
                self.failures += 1
                self.close()
                raise
            self.responses += 1
            return reply

    def _wait_reply(self, command: int, invoke: int) -> bytes:
        assert self._sock is not None
        while True:
            for reserved, packet in split_frames(self._buf):
                if reserved != 0:                 # 路由器的内部帧，不是 ADS 命令
                    self.discarded += 1
                    continue
                frame = parse_ams(packet)
                if not frame.is_response or frame.invoke_id != invoke or frame.command != command:
                    self.discarded += 1           # 迟到的应答，或 PLC 主动推来的通知
                    continue
                if frame.error:
                    raise AdsError(frame.error)
                if len(frame.data) < 4:
                    raise CommError("ADS：应答里没有返回码")
                code = struct.unpack_from("<I", frame.data)[0]
                if code:
                    raise AdsError(code)
                return frame.data[4:]
            chunk = self._sock.recv(65536)
            if not chunk:
                raise CommError(f"ADS：对端关闭了连接{self._route_hint()}")
            self._buf += chunk

    # ---- 基本命令 ----
    def read_device_info(self) -> tuple[str, str]:
        """返回 ``(设备名, 版本)``，如 ``("Plc30 App", "3.1.4024")``。"""
        data = self.request(CMD_READ_DEVICE_INFO)
        if len(data) < 4:
            raise CommError("ADS：设备信息应答太短")
        major, minor, build = struct.unpack_from("<BBH", data)
        return _ads_text(data[4:20]), f"{major}.{minor}.{build}"

    def read_state(self) -> tuple[int, int]:
        """返回 ``(ADS 状态, 设备状态)``。ADS 状态 5 是运行、6 是停止、15 是配置模式。"""
        data = self.request(CMD_READ_STATE)
        if len(data) < 4:
            raise CommError("ADS：状态应答太短")
        return struct.unpack_from("<HH", data)

    def read(self, group: int, offset: int, length: int) -> bytes:
        data = self.request(CMD_READ, struct.pack("<III", group, offset, length))
        return _sized(data)

    def write(self, group: int, offset: int, data: bytes) -> None:
        self.request(CMD_WRITE, struct.pack("<III", group, offset, len(data)) + bytes(data))

    def read_write(self, group: int, offset: int, read_length: int, data: bytes = b"") -> bytes:
        payload = struct.pack("<IIII", group, offset, read_length, len(data)) + bytes(data)
        return _sized(self.request(CMD_READ_WRITE, payload))

    # ---- 符号 ----
    def get_handle(self, name: str) -> int:
        """按变量名取句柄。之后的读写都拿句柄去做，PLC 不用每次再查一遍符号表。"""
        try:
            data = self.read_write(IG_SYM_HNDBYNAME, 0, 4, _name_bytes(name))
        except AdsError as e:
            raise AdsError(e.code, f"符号 {name!r}") from None
        if len(data) < 4:
            raise CommError(f"ADS：取符号 {name!r} 的句柄时应答太短")
        return struct.unpack_from("<I", data)[0]

    def release_handle(self, handle: int) -> None:
        self.write(IG_SYM_RELEASEHND, 0, struct.pack("<I", handle))

    def symbol_info(self, name: str) -> SymbolInfo:
        """问 PLC 这个变量是什么类型、占多少字节。"""
        raw = _name_bytes(name)
        try:
            try:
                data = self.read_write(IG_SYM_INFOBYNAMEEX, 0, 2048, raw)
            except AdsError as e:
                if e.code != 0x705:
                    raise
                data = self.read_write(IG_SYM_INFOBYNAMEEX, 0, 0xFFFF, raw)   # 注释特别长的符号
        except AdsError as e:
            raise AdsError(e.code, f"符号 {name!r}") from None
        return parse_symbol_entry(data)[0]

    def list_symbols(self) -> list[SymbolInfo]:
        """上传整张符号表（PLC 里所有能按名字访问的变量）。"""
        head = self.read(IG_SYM_UPLOADINFO, 0, 8)
        if len(head) < 8:
            raise CommError("ADS：符号表信息应答太短")
        count, size = struct.unpack_from("<II", head)
        if not count or not size:
            return []
        data = self.read(IG_SYM_UPLOAD, 0, size)
        out: list[SymbolInfo] = []
        p = 0
        while p + _ENTRY.size <= len(data) and len(out) < count:
            info, used = parse_symbol_entry(data, p)
            if used <= 0:
                break
            out.append(info)
            p += used
        return out

    # ---- 批量 ----
    def sum_read(self, items: list[tuple[int, int, int]]) -> list[tuple[int, bytes]]:
        """一条请求读多个量。``items`` 是 ``(索引组, 索引偏移, 字节数)``；

        返回与之一一对应的 ``(返回码, 数据)``——某一个量出错不影响其它量。
        """
        out: list[tuple[int, bytes]] = []
        for i in range(0, len(items), SUM_MAX_ITEMS):
            chunk = items[i:i + SUM_MAX_ITEMS]
            total = sum(n for _, _, n in chunk)
            req = b"".join(struct.pack("<III", g, o, n) for g, o, n in chunk)
            data = self.read_write(IG_SUMUP_READ, len(chunk), 4 * len(chunk) + total, req)
            if len(data) < 4 * len(chunk) + total:
                raise CommError(f"ADS：批量读应答只有 {len(data)} 字节，应为 {4 * len(chunk) + total}")
            codes = struct.unpack_from(f"<{len(chunk)}I", data)
            p = 4 * len(chunk)
            for code, (_, _, n) in zip(codes, chunk):
                out.append((code, data[p:p + n]))
                p += n
        return out

    def sum_write(self, items: list[tuple[int, int, bytes]]) -> list[int]:
        """一条请求写多个量，返回每个量的返回码。"""
        out: list[int] = []
        for i in range(0, len(items), SUM_MAX_ITEMS):
            chunk = items[i:i + SUM_MAX_ITEMS]
            req = b"".join(struct.pack("<III", g, o, len(d)) for g, o, d in chunk)
            req += b"".join(bytes(d) for _, _, d in chunk)
            data = self.read_write(IG_SUMUP_WRITE, len(chunk), 4 * len(chunk), req)
            if len(data) < 4 * len(chunk):
                raise CommError("ADS：批量写应答太短")
            out.extend(struct.unpack_from(f"<{len(chunk)}I", data))
        return out


def _sized(data: bytes) -> bytes:
    """读类应答：长度(4) + 数据。"""
    if len(data) < 4:
        raise CommError("ADS：读应答里没有长度字段")
    n = struct.unpack_from("<I", data)[0]
    if len(data) < 4 + n:
        raise CommError(f"ADS：读应答声明 {n} 字节，实际只有 {len(data) - 4}")
    return data[4:4 + n]


def _name_bytes(name: str) -> bytes:
    text = str(name or "").strip()
    if not text:
        raise CommError("ADS：符号名为空")
    try:
        return text.encode("ascii") + b"\x00"
    except UnicodeEncodeError:
        return text.encode("utf-8") + b"\x00"


# ----------------------------------------------------------------- UDP 辅助
_UDP_MAGIC = b"\x03\x66\x14\x71"
_UDP_SERVICE_PORT = 10000
_TAG_PASSWORD, _TAG_HOST, _TAG_NET_ID, _TAG_ROUTE_NAME, _TAG_USER = 2, 5, 7, 12, 13


def _udp_exchange(ip: str, packet: bytes, timeout: float, port: int = ADS_UDP_PORT) -> bytes:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(timeout)
        try:
            s.connect((ip, port))           # 连上再发：端口没人听时马上知道，不用等到超时
            s.send(packet)
            data = s.recv(2048)
        except socket.timeout:
            raise CommError(f"{ip} 没有回应 UDP {port}（不是倍福控制器，或防火墙挡了）") from None
        except OSError as e:
            raise CommError(f"向 {ip} 发 UDP {port} 失败：{e}") from None
    if len(data) < 24 or data[:4] != _UDP_MAGIC or data[11] != 0x80:
        raise CommError(f"{ip} 回的不是 ADS 的 UDP 应答")
    return data


def build_net_id_query() -> bytes:
    return (_UDP_MAGIC + b"\x00\x00\x00\x00" + struct.pack("<I", 1)
            + bytes([1, 1, 1, 1, 1, 1]) + struct.pack("<H", _UDP_SERVICE_PORT) + b"\x00\x00\x00\x00")


def query_net_id(ip: str, timeout: float = 1.0, port: int = ADS_UDP_PORT) -> str:
    """问一台倍福控制器它的 AMS Net ID 是多少（不需要路由，也不需要账号）。"""
    return format_net_id(_udp_exchange(ip, build_net_id_query(), timeout, port)[12:18])


def _tag(tag: int, data: bytes) -> bytes:
    return struct.pack("<HH", tag, len(data)) + data


def build_add_route(local_net_id: str, local_address: str, user: str, password: str,
                    route_name: str = "") -> bytes:
    """登记路由的请求报文：让 PLC 认识「这个 Net ID 在这个地址上」。"""
    def z(text: str) -> bytes:
        return str(text).encode("utf-8") + b"\x00"
    net = parse_net_id(local_net_id)
    return (_UDP_MAGIC + b"\x00\x00\x00\x00" + struct.pack("<I", 6)
            + net + struct.pack("<H", _UDP_SERVICE_PORT) + struct.pack("<I", 5)
            + _tag(_TAG_ROUTE_NAME, z(route_name or local_address))
            + _tag(_TAG_NET_ID, net)
            + _tag(_TAG_USER, z(user))
            + _tag(_TAG_PASSWORD, z(password))
            + _tag(_TAG_HOST, z(local_address)))


def add_route(ip: str, local_net_id: str, local_address: str, user: str, password: str,
              route_name: str = "", timeout: float = 2.0, port: int = ADS_UDP_PORT) -> None:
    """在 PLC 上登记一条指向本机的路由（要 PLC 的管理员账号）。失败抛 ``CommError``。"""
    data = _udp_exchange(ip, build_add_route(local_net_id, local_address, user, password,
                                             route_name), timeout, port)
    # 应答里带一个 4 字节的结果：0 成功，0x704 账号或密码不对
    code = struct.unpack_from("<I", data, 28)[0] if len(data) >= 32 else -1
    if code == 0:
        return
    if code == 0x704:
        raise CommError(f"在 {ip} 上添加路由失败：用户名或密码不对")
    raise CommError(f"在 {ip} 上添加路由失败：" + (f"返回码 0x{code:X}" if code >= 0 else "应答太短"))


def local_ip_for(ip: str, port: int = ADS_TCP_PORT) -> str:
    """本机用哪个网卡地址去连这台 PLC（多网卡时不能瞎猜）。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((ip, port))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def value_size(dtype: str, count: int = 1, length: int = 0) -> int:
    """一个量占多少字节。``STRING(80)`` 是 81 字节（多一个结束符）。"""
    if dtype == "string":
        return int(length) + 1
    if dtype not in ADS_TYPES:
        raise CommError(f"未知的数据类型 {dtype!r}，可用：{', '.join(ADS_TYPES)}")
    return ADS_TYPES[dtype][1] * max(1, int(count))


def pack_values(values: list[Any], dtype: str) -> bytes:
    fmt = ADS_TYPES[dtype][0]
    return struct.pack(f"<{len(values)}{fmt}", *values)


def unpack_values(data: bytes, dtype: str, count: int = 1) -> list[Any]:
    fmt, size = ADS_TYPES[dtype][0], ADS_TYPES[dtype][1]
    n = max(1, int(count))
    if len(data) < size * n:
        raise CommError(f"{dtype}×{n} 要 {size * n} 字节，只收到 {len(data)} 字节")
    return list(struct.unpack_from(f"<{n}{fmt}", data))
