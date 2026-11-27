"""倍福 TwinCAT PLC（ADS 协议），自带实现，本机不需要装 TwinCAT。

* ``AdsDevice``：直接用 TCP 连 PLC 的 48898 端口，按**变量名**读写（``MAIN.bTrigger``、
  ``GVL.nResult``）。数据点表里一行就是一个 PLC 变量：名字、类型、数量、方向、轮询周期、
  绑定变量。流程、触发规则和检测握手都按数据点的名字引用，和 Modbus 的用法完全一样。
* ``AdsSimulatorServer``：一个最小的 ADS 服务端，没有 PLC 时用来联调和做自动化测试。

连接前 PLC 侧要做的一件事：**添加一条指向本机的路由**（AMS Net ID 默认是「本机 IP.1.1」）。
没有路由时 PLC 会直接挂断连接，测试连接会把这一点明说出来；也可以在设备参数里填上 PLC 的
管理员账号，让软件自己去登记。

变化检测靠轮询：到点的数据点合成一条批量读请求（索引组 0xF080），一次往返读完，
读到的是同一时刻的快照。老控制器不认批量读时自动退回逐个读。
"""
from __future__ import annotations

import re
import socket
import struct
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

from .ads_client import (ADS_STATES, ADS_TCP_PORT, ADS_TYPES, ADS_UDP_PORT, ADST_BIGTYPE,
                         CMD_READ, CMD_READ_DEVICE_INFO, CMD_READ_STATE,
                         CMD_READ_WRITE, CMD_WRITE, FLAG_RESPONSE, IG_SUMUP_READ, IG_SUMUP_WRITE,
                         IG_SYM_HNDBYNAME, IG_SYM_INFOBYNAMEEX, IG_SYM_RELEASEHND, IG_SYM_UPLOAD,
                         IG_SYM_UPLOADINFO, IG_SYM_VALBYHND, STALE_HANDLE_CODES, STATE_RUN,
                         UNSUPPORTED_CODES, AdsClient, AdsError, SymbolInfo, add_route,
                         build_frame, default_net_id, format_net_id, local_ip_for, pack_values,
                         parse_ams, parse_net_id, query_net_id, split_frames, unpack_values,
                         value_size)
from .base import CommDevice, CommError, Peer
from .framing import decode_text, encode_text
from .modbus import _PointHost
from .modbus_map import DIRECTIONS, MapError, PointValue, _truthy, flatten_numbers

ADS_DTYPES = tuple(ADS_TYPES)
ADS_DTYPE_LABELS = {
    "bool": "BOOL", "int8": "SINT", "uint8": "USINT / BYTE", "int16": "INT",
    "uint16": "UINT / WORD", "int32": "DINT", "uint32": "UDINT / DWORD / TIME",
    "int64": "LINT", "uint64": "ULINT / LWORD", "float32": "REAL", "float64": "LREAL",
    "string": "STRING",
}
_INT_LIMITS = {"int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767),
               "uint16": (0, 65535), "int32": (-2 ** 31, 2 ** 31 - 1), "uint32": (0, 2 ** 32 - 1),
               "int64": (-2 ** 63, 2 ** 63 - 1), "uint64": (0, 2 ** 64 - 1)}
_FLOATS = ("float32", "float64")



class AdsPointError(CommError):
    """这一个数据点配得不对（类型和 PLC 里的变量对不上）。链路没问题，别的点照常。"""


#: ``0x4020:100`` 这种写法：不走符号表，直接给索引组和索引偏移（%M 区是 0x4020，按字节偏移）。
_RAW_ADDRESS = re.compile(r"^\s*(0x[0-9a-f]+|\d+)\s*:\s*(0x[0-9a-f]+|\d+)\s*$", re.I)


def parse_raw_address(text: str) -> tuple[int, int] | None:
    """``"0x4020:100"`` → ``(0x4020, 100)``；是变量名就返回 None。"""
    m = _RAW_ADDRESS.match(str(text or ""))
    if not m:
        return None
    return int(m.group(1), 0), int(m.group(2), 0)


# ----------------------------------------------------------------- 值编解码
def encode_ads(value: Any, dtype: str, count: int = 1, length: int = 0,
               encoding: str = "ascii") -> bytes:
    """一个值（或一组值）→ PLC 里的字节。整数越界按类型的上下限截住，不回绕。"""
    if dtype == "string":
        n = int(length)
        raw = encode_text("" if value is None else str(value), encoding)[:n]
        return raw.ljust(n + 1, b"\x00")
    if dtype not in ADS_TYPES:
        raise MapError(f"未知的数据类型 {dtype!r}，可用：{', '.join(ADS_DTYPES)}")
    n = max(1, int(count))
    if dtype == "bool":
        items = list(value) if isinstance(value, (list, tuple)) else None
        if items is None and hasattr(value, "tolist"):
            listed = value.tolist()
            items = listed if isinstance(listed, list) else [listed]
        if items is None:
            items = [value]
        vals: list[Any] = [1 if _truthy(v) else 0 for v in items]
    else:
        # 整数原样走，不经过浮点：LINT / ULINT 超过 2^53 之后浮点表示不了
        exact = isinstance(value, int) and not isinstance(value, bool)
        nums = [value] if exact else flatten_numbers(value)
        if dtype in _FLOATS:
            vals = [float(v) for v in nums]
        else:
            lo, hi = _INT_LIMITS[dtype]
            vals = [max(lo, min(hi, int(round(v)))) for v in nums]
    if len(vals) != n:
        raise MapError(f"{dtype}×{n} 要 {n} 个值，收到 {len(vals)} 个")
    return pack_values(vals, dtype)


def decode_ads(data: bytes, dtype: str, count: int = 1, length: int = 0,
               encoding: str = "ascii") -> Any:
    """PLC 里的字节 → 值。数组（``count`` > 1）给列表。"""
    if dtype == "string":
        return decode_text(bytes(data).split(b"\x00", 1)[0], encoding)
    if dtype not in ADS_TYPES:
        raise MapError(f"未知的数据类型 {dtype!r}")
    vals = unpack_values(bytes(data), dtype, count)
    if dtype == "bool":
        vals = [bool(v) for v in vals]
    return vals if max(1, int(count)) > 1 else vals[0]


# ----------------------------------------------------------------- 数据点
@dataclass
class AdsPoint:
    """一个命名的 PLC 变量。名字在一个设备内唯一，流程和规则都按名字引用。

    和 Modbus 的 ``DataPoint`` 是同一套用法（方向、轮询、缩放、绑定变量），区别只在地址：
    这里填的是 PLC 里的变量名，不是寄存器号。
    """

    name: str = "point"
    symbol: str = ""                # PLC 变量名，如 MAIN.bTrigger；也可写 0x4020:100 直接给索引组:偏移
    dtype: str = "int16"
    count: int = 1                  # 数组长度：ARRAY[0..39] OF REAL 填 40；1 = 单个值
    length: int = 80                # STRING 的长度：STRING(80) 填 80，STRING 不写长度也是 80
    direction: str = "read"
    poll_ms: int = 0                # 0 = 不轮询（只在被读写时访问）
    scale: float = 1.0              # 读：PLC 值 × scale；写：值 ÷ scale
    encoding: str = "ascii"         # STRING 用；PLC 里放中文一般是 gbk
    variable: str = ""              # 绑定的全局变量；读到新值时写入
    description: str = ""
    enabled: bool = True

    #: 数据点页那张表上「数据区」一列显示什么
    area = "symbol"
    area_label = "PLC 变量"
    bits = False                    # 不是 Modbus 的位数据区：布尔数组也是一个字节一个
    layout = "小端"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not str(self.name).strip():
            raise MapError("数据点名称不能为空")
        if not str(self.symbol).strip():
            raise MapError(f"数据点 {self.name!r}：没有填 PLC 变量名（形如 MAIN.bTrigger）")
        if self.dtype not in ADS_TYPES:
            raise MapError(f"数据点 {self.name!r}：未知的数据类型 {self.dtype!r}，"
                           f"可用：{', '.join(ADS_DTYPES)}")
        if self.direction not in DIRECTIONS:
            raise MapError(f"数据点 {self.name!r}：未知的读写方向 {self.direction!r}")
        if int(self.count) < 1:
            raise MapError(f"数据点 {self.name!r}：数量必须 ≥ 1")
        if self.dtype == "string":
            if int(self.count) != 1:
                raise MapError(f"数据点 {self.name!r}：字符串的数量只能是 1，长度请用「字符串长度」设置")
            if not 1 <= int(self.length) <= 65534:
                raise MapError(f"数据点 {self.name!r}：字符串长度要在 1…65534 之间"
                               f"（STRING(80) 填 80）")
        if int(self.poll_ms) < 0:
            raise MapError(f"数据点 {self.name!r}：轮询周期不能是负数")

    # ---- 派生 ----
    @property
    def size(self) -> int:
        """这个点在 PLC 里占多少字节。"""
        return value_size(self.dtype, self.count, self.length)

    @property
    def words(self) -> int:
        return self.size

    @property
    def reads(self) -> bool:
        return self.direction in ("read", "read_write")

    @property
    def writes(self) -> bool:
        return self.direction in ("write", "read_write")

    @property
    def address(self) -> str:
        return self.symbol

    @property
    def reference(self) -> str:
        return ""

    @property
    def iec_type(self) -> str:
        """PLC 里对应的声明写法，给界面提示用。"""
        base = ADS_DTYPE_LABELS[self.dtype].split(" / ")[0]
        if self.dtype == "string":
            return f"STRING({int(self.length)})"
        n = max(1, int(self.count))
        return f"ARRAY[0..{n - 1}] OF {base}" if n > 1 else base

    def layout_hint(self) -> str:
        return f"PLC 里声明成 {self.iec_type}，共 {self.size} 字节；ADS 固定小端，不用选字节序"

    # ---- 值换算 ----
    def decode(self, data: Any) -> Any:
        """字节 → 值。数组数据点给出长度为 ``count`` 的列表。"""
        raw = (bytes(data) if isinstance(data, (bytes, bytearray))
               else bytes(int(b) & 0xFF for b in data))
        v = decode_ads(raw, self.dtype, self.count, self.length, self.encoding)
        if self.dtype not in ("bool", "string") and self.scale not in (1.0, 0):
            k = float(self.scale)
            return [x * k for x in v] if isinstance(v, list) else v * k
        return v

    def encode(self, value: Any) -> bytes:
        """值 → 字节。数组数据点要正好 ``count`` 个值（嵌套序列会先摊平）。"""
        if self.dtype in ("bool", "string"):
            try:
                return encode_ads(value, self.dtype, self.count, self.length, self.encoding)
            except MapError as e:
                raise MapError(f"数据点 {self.name!r}：{e}") from None
        n = max(1, int(self.count))
        unscaled = self.scale in (1.0, 0)
        if n == 1 and unscaled and isinstance(value, int) and not isinstance(value, bool):
            return encode_ads(value, self.dtype, 1)
        vals = flatten_numbers(value)
        if len(vals) != n:
            hint = ("（「写数据点」节点把「数量不符」设成「自动补齐」就会多的截掉、少的补 0）"
                    if n > 1 else "")
            raise MapError(f"数据点 {self.name!r} 要写 {n} 个 {self.dtype} 值，"
                           f"收到 {len(vals)} 个{hint}")
        if not unscaled:
            k = float(self.scale)
            vals = [v / k for v in vals]
        return encode_ads(vals, self.dtype, n)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AdsPoint":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


#: PLC 里的类型名 → 数据点类型。
IEC_DTYPES = {"BOOL": "bool", "BIT": "bool", "SINT": "int8", "USINT": "uint8", "BYTE": "uint8",
              "INT": "int16", "UINT": "uint16", "WORD": "uint16", "DINT": "int32",
              "UDINT": "uint32", "DWORD": "uint32", "TIME": "uint32", "TOD": "uint32",
              "DATE": "uint32", "DT": "uint32", "LINT": "int64", "ULINT": "uint64",
              "LWORD": "uint64", "REAL": "float32", "LREAL": "float64"}
_ARRAY_TYPE = re.compile(r"^ARRAY\s*\[\s*(-?\d+)\s*\.\.\s*(-?\d+)\s*\]\s*OF\s+(\w+)$", re.I)


def guess_point_type(info: SymbolInfo) -> tuple[str, int, int] | None:
    """PLC 符号 → 数据点该怎么配：``(类型, 数量, 字符串长度)``。

    认得出的只有基本类型、基本类型的一维数组和 STRING；结构体、功能块、多维数组返回 None，
    这些得拆成成员逐个建数据点（``MAIN.stResult.fWidth``）。
    """
    text = (info.type_name or "").strip()
    upper = text.upper()
    if upper.startswith("STRING") or info.dtype == "string":
        return "string", 1, max(1, info.size - 1)
    m = _ARRAY_TYPE.match(text)
    if m:
        lo, hi, base = int(m.group(1)), int(m.group(2)), m.group(3).upper()
        dtype = IEC_DTYPES.get(base)
        n = hi - lo + 1
        if dtype and n >= 1 and info.size == ADS_TYPES[dtype][1] * n:
            return dtype, n, 0
        return None
    dtype = IEC_DTYPES.get(upper) or info.dtype
    # 按位寻址的 BOOL（%MX0.0 这类）大小报的是 0，读写时照样是一个字节
    if dtype and dtype != "string" and (info.size == ADS_TYPES[dtype][1]
                                        or (dtype == "bool" and info.size == 0)):
        return dtype, 1, 0
    return None


def check_symbol(point: AdsPoint, info: SymbolInfo) -> str:
    """数据点的配置和 PLC 里这个变量对不对得上。对得上返回空串，否则返回说明。

    读写的字节数不一致时 PLC 多半也肯应答（按句柄读一个 LREAL 的前 4 个字节是合法的），
    只是解出来的数是错的，而且错得不明显——所以在连上的时候就拦住。
    """
    what = f"PLC 里的 {point.symbol} 是 {info.type_name or '未知类型'}（{info.size} 字节）"
    mine = f"数据点「{point.name}」按 {point.iec_type}（{point.size} 字节）配置"
    if info.size and point.size > info.size:
        return f"{what}，{mine}，超出了变量本身的大小"
    kind = info.dtype
    if not kind or info.data_type == ADST_BIGTYPE or int(point.count) != 1:
        return ""                    # 数组、结构体、别名类型：只查不越界
    if kind == "string" or point.dtype == "string":
        return "" if kind == point.dtype else f"{what}，{mine}，类型不一致"
    if info.size == 0:
        return ""                    # 按位寻址的 BOOL：大小报 0，没法比
    if info.size != point.size:
        return f"{what}，{mine}，字节数不一致"
    if (kind in _FLOATS) != (point.dtype in _FLOATS):
        return f"{what}，{mine}，一个是浮点一个是整数，读出来的数会是错的"
    return ""


# ----------------------------------------------------------------- 设备
class AdsDevice(CommDevice, _PointHost):
    kind = "ads"
    role = "master"
    byte_stream = False
    supports_registers = True
    point_class = AdsPoint
    point_kind = "ads"
    config_schema = [
        ("host", "string", "PLC 地址", "192.168.1.10", "倍福控制器的 IP"),
        ("port", "int", "TCP 端口", ADS_TCP_PORT, "ADS 固定用 48898，一般不用改"),
        ("net_id", "string", "PLC 的 AMS Net ID", "",
         "留空 = 先向 PLC 查询，查不到按「PLC 的 IP.1.1」。TwinCAT 的 Routes / About 里能看到"),
        ("ams_port", "int", "ADS 端口", 851,
         "TwinCAT 3 的 PLC 是 851（第二个运行时 852），TwinCAT 2 是 801"),
        ("local_net_id", "string", "本机的 AMS Net ID", "",
         "留空 = 本机 IP.1.1。PLC 上的路由登记的必须是这个 ID"),
        ("sum_read", "bool", "批量读取", True,
         "到点的数据点合成一条请求读完。老控制器（BC / BX）不支持时会自动改成逐个读"),
        ("check_types", "bool", "连接时核对变量类型", True,
         "向 PLC 查每个变量的类型和大小，和数据点配置不一致就报错，不让错的数进流程"),
        ("auto_route", "bool", "自动添加路由", False,
         "连接前用下面的账号在 PLC 上登记本机的路由（UDP 48899）。也可以在 TwinCAT 里手动加"),
        ("route_user", "string", "PLC 用户名", "Administrator", "自动添加路由时使用"),
        ("route_password", "string", "PLC 密码", "",
         "自动添加路由时使用。注意：会明文保存在方案文件里"),
        ("heartbeat_point", "string", "心跳数据点", "", "留空关闭；按心跳间隔自增（整数类型的数据点）"),
    ]

    def __init__(self, name, config=None, bus=None, device_id=None, enabled=True):
        CommDevice.__init__(self, name, config, bus, device_id, enabled)
        _PointHost.__init__(self)
        self._client: AdsClient | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._handles: dict[str, int] = {}          # 变量名（大写）→ 句柄
        self._infos: dict[str, SymbolInfo] = {}     # 变量名（大写）→ 符号信息
        self._bad: dict[Any, tuple[float, CommError]] = {}  # 变量名或配置 → (下次再试的时刻, 错误)
        self._checked: set[tuple] = set()           # 已经和 PLC 核对过类型的（变量, 类型, 数量, 长度）
        self._next_poll: dict[str, float] = {}
        self._next_probe = 0.0
        self._sum_ok = True
        self._target_net_id = ""
        self._asked_net_id = ("", "")
        self.ads_state = 0
        self.device_name = ""
        self.device_version = ""

    # ---- 连接 ----
    def _resolve_net_id(self) -> str:
        """目标 AMS Net ID：填了用填的，没填先问 PLC，问不到按惯例补 .1.1。"""
        text = str(self.config.get("net_id", "") or "").strip()
        if text:
            parse_net_id(text)
            return text
        host = str(self.config.get("host", ""))
        if self._asked_net_id[0] == host:
            return self._asked_net_id[1]           # 问到过就不再问：重连不该每次多等一个超时
        try:
            found = query_net_id(host, min(0.5, self.connect_timeout),
                                 self.cfg_int("udp_port", ADS_UDP_PORT))
        except CommError:
            return default_net_id(host)
        self._asked_net_id = (host, found)
        return found

    def _client_or_open(self) -> AdsClient:
        with self._lock:
            if self._client is None:
                host = str(self.config.get("host", "") or "").strip()
                if not host:
                    raise CommError("没有填 PLC 地址")
                local = str(self.config.get("local_net_id", "") or "").strip()
                if local:
                    parse_net_id(local)
                self._target_net_id = self._resolve_net_id()
                if self.config.get("auto_route"):
                    self._add_route(host, local)
                self._client = AdsClient(
                    host, self.cfg_int("port", ADS_TCP_PORT), self._target_net_id,
                    self.cfg_int("ams_port", 851), local, timeout=self.request_timeout,
                    connect_timeout=self.connect_timeout)
                self._infos.clear()
                self._bad.clear()
                self._checked.clear()
                self._sum_ok = bool(self.config.get("sum_read", True))
                fresh = True
            else:
                fresh = not self._client.is_open
            self._client.timeout = self.request_timeout
            if fresh:
                # 套接字连上不算数：路由不对时 PLC 会接受连接再挂断。读一次状态才是真的通了
                self._handles.clear()
                self._client.open()
                self.ads_state = self._client.read_state()[0]
                self._next_probe = time.monotonic() + 1.0
            return self._client

    def _add_route(self, host: str, local_net_id: str) -> None:
        ip = local_ip_for(host, self.cfg_int("port", ADS_TCP_PORT))
        add_route(host, local_net_id or default_net_id(ip), ip,
                  str(self.config.get("route_user", "") or "Administrator"),
                  str(self.config.get("route_password", "") or ""),
                  route_name=f"cvflow-{ip}", timeout=max(1.0, self.connect_timeout),
                  port=self.cfg_int("udp_port", ADS_UDP_PORT))

    def _close(self, release: bool = False) -> None:
        """关连接。``release`` 为真时先把句柄还给 PLC（正常断开才做，链路已断就不必了）。"""
        with self._lock:
            c = self._client
            if c is not None:
                if release and c.is_open:
                    for handle in list(self._handles.values()):
                        try:
                            c.release_handle(handle)
                        except AdsError:
                            continue
                        except CommError:
                            break
                try:
                    c.close()
                except Exception:
                    pass
                self._client = None
            self._handles.clear()

    def peer_text(self) -> str:
        net = self._target_net_id or str(self.config.get("net_id", "") or "")
        state = f"，{ADS_STATES.get(self.ads_state, self.ads_state)}" if self.connected else ""
        return (f"{self.config.get('host')}:{self.config.get('port')}"
                f"{f' {net}' if net else ''} 端口 {self.config.get('ams_port')}{state}")

    # ---- 符号 ----
    def _locate(self, symbol: str, point: AdsPoint | None = None) -> tuple[int, int]:
        """变量名 → 读写用的 ``(索引组, 索引偏移)``。按名字的走句柄，句柄有缓存。

        变量不存在、类型对不上这类错不会自己好，所以记下来隔两秒才再问一次 PLC，
        不让一个配错的点把每个轮询周期都拖慢。
        """
        raw = parse_raw_address(symbol)
        if raw is not None:
            return raw
        key = str(symbol).strip().upper()
        check = point is not None and bool(self.config.get("check_types", True))
        sig = (key, point.dtype, int(point.count), int(point.length)) if check else None
        with self._lock:
            for k in (key, sig):
                bad = self._bad.get(k) if k is not None else None
                if bad is not None:
                    if time.monotonic() < bad[0]:
                        raise bad[1]
                    del self._bad[k]
            c = self._client_or_open()
            handle = self._handles.get(key)
            if handle is None:
                try:
                    handle = c.get_handle(symbol)
                except AdsError as e:
                    self._bad[key] = (time.monotonic() + 2.0, e)       # 变量不存在
                    raise
                self._handles[key] = handle
            if sig is not None and sig not in self._checked:
                try:
                    self._check(c, key, point)
                except (AdsError, AdsPointError) as e:
                    self._bad[sig] = (time.monotonic() + 2.0, e)       # 这种配法对不上
                    raise
                self._checked.add(sig)
            return IG_SYM_VALBYHND, handle

    def _check(self, client: AdsClient, key: str, point: AdsPoint) -> None:
        """这个数据点的类型和 PLC 里的变量对不对得上。对不上抛 ``AdsPointError``。"""
        info = self._infos.get(key)
        if info is None:
            try:
                info = client.symbol_info(point.symbol)
            except AdsError as e:
                if e.code not in UNSUPPORTED_CODES:
                    raise
                return                   # 老控制器没有符号信息这项服务：不核对
            self._infos[key] = info
        problem = check_symbol(point, info)
        if problem:
            raise AdsPointError(problem)

    def _forget(self, symbol: str) -> None:
        with self._lock:
            self._handles.pop(str(symbol).strip().upper(), None)

    def symbol_info(self, symbol: str) -> SymbolInfo:
        """问 PLC 某个变量的类型和大小（界面上「从 PLC 选择变量」用）。"""
        with self._lock:
            return self._client_or_open().symbol_info(symbol)

    def list_symbols(self) -> list[SymbolInfo]:
        """PLC 的整张符号表。"""
        with self._lock:
            return self._client_or_open().list_symbols()

    # ---- 读写 ----
    def read_bytes(self, symbol: str, size: int, point: AdsPoint | None = None) -> bytes:
        """读一个变量的原始字节。句柄失效（PLC 重新下载过程序）会重新取一次再读。"""
        for attempt in (0, 1):
            group, offset = self._locate(symbol, point)
            try:
                with self._lock:
                    data = self._client_or_open().read(group, offset, size)
                break
            except AdsError as e:
                if attempt or e.code not in STALE_HANDLE_CODES or group != IG_SYM_VALBYHND:
                    raise AdsError(e.code, f"读 {symbol}") from None
                self._forget(symbol)
        if len(data) != size:
            raise CommError(f"读 {symbol}：要 {size} 字节，PLC 给了 {len(data)} 字节")
        self.stats["rx"] += 1
        self.last_rx = time.time()
        return data

    def write_bytes(self, symbol: str, data: bytes, point: AdsPoint | None = None) -> None:
        for attempt in (0, 1):
            group, offset = self._locate(symbol, point)
            try:
                with self._lock:
                    self._client_or_open().write(group, offset, data)
                break
            except AdsError as e:
                if attempt or e.code not in STALE_HANDLE_CODES or group != IG_SYM_VALBYHND:
                    raise AdsError(e.code, f"写 {symbol}") from None
                self._forget(symbol)
        self.stats["tx"] += 1
        self.last_tx = time.time()

    def _kind(self, symbol: str, kind: str) -> tuple[str, int]:
        """``read_value`` / ``write_value`` 的类型：``auto`` 表示去问 PLC。返回 ``(类型, 字符串长度)``。"""
        kind = str(kind or "auto").lower()
        if kind != "auto":
            if kind not in ADS_TYPES or kind == "string":
                raise CommError(f"不支持的类型 {kind!r}（字符串请建数据点）")
            return kind, 0
        if parse_raw_address(symbol) is not None:
            raise CommError(f"{symbol} 是索引组:偏移的写法，PLC 查不到类型，请指定类型")
        info = self.symbol_info(symbol)
        dtype = info.dtype
        if not dtype or (dtype != "string" and info.size != ADS_TYPES[dtype][1]):
            raise CommError(f"{symbol} 是 {info.type_name}（{info.size} 字节），不是单个数值，请建数据点")
        return dtype, max(0, info.size - 1)

    def read_value(self, address: str, kind: str = "auto") -> Any:
        """不建数据点，直接按变量名读一个值。``kind`` 为 ``auto`` 时类型由 PLC 说了算。"""
        symbol = str(address)
        dtype, length = self._kind(symbol, kind)
        raw = self.read_bytes(symbol, value_size(dtype, 1, length))
        return decode_ads(raw, dtype, 1, length)

    def write_value(self, address: str, value: Any, kind: str = "auto") -> None:
        symbol = str(address)
        dtype, length = self._kind(symbol, kind)
        self.write_bytes(symbol, encode_ads(value, dtype, 1, length))

    # ---- 数据点 ----
    def read_point(self, name: str) -> Any:
        p = self.point(name)
        try:
            raw = self.read_bytes(p.symbol, p.size, p)
        except CommError as e:
            self._mark(p, str(e))
            raise
        return self._store(p, list(raw))

    def write_point(self, name: str, value: Any) -> None:
        p = self.point(name)
        if not p.writes:
            raise CommError(f"数据点 {p.name!r} 的方向是“{p.direction}”，不允许写")
        self.write_bytes(p.symbol, p.encode(value), p)

    def _mark(self, point: AdsPoint, error: str) -> None:
        """这个点读不到：记下原因，值标成无效。别的点照常。"""
        with self._point_lock:
            pv = self.values.setdefault(point.name, PointValue())
            if pv.valid:
                pv.stale = True
            pv.error, pv.updated = error, time.time()

    # ---- 生命周期 ----
    def connect(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"ads-{self.name}", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(3.0)
            self._thread = None
        self._close(release=self.connected)
        self.invalidate_points()
        self._next_poll.clear()
        self._set_connected(False, "已关闭")

    def _send_bytes(self, data: bytes, peer: Peer | None = None) -> None:
        raise CommError("ADS 设备不发送原始报文，请写数据点或用 write_value()")

    def test_connection(self) -> tuple[bool, str]:
        """真连一次：读设备信息和运行状态，再读第一个数据点。"""
        t0 = time.perf_counter()
        host = self.config.get("host")
        running = bool(self._thread and self._thread.is_alive())
        try:
            with self._lock:
                c = self._client_or_open()
                name, version = c.read_device_info()
                state = c.read_state()[0]
            self.ads_state, self.device_name, self.device_version = state, name, version
            link = (f"{host} {self._target_net_id} 端口 {self.config.get('ams_port')} 可用，"
                    f"{name or '设备'} {version}，{ADS_STATES.get(state, state)}")
            first = next((p for p in self.points if p.enabled and p.reads), None)
            value = ""
            if first is not None:
                try:
                    value = f"，{first.name}（{first.symbol}）={self.read_point(first.name)}"
                except (AdsError, AdsPointError) as e:
                    return False, f"{link}；但数据点「{first.name}」读不到：{e}"
            text = f"{link}{value}，耗时 {(time.perf_counter() - t0) * 1000:.0f} ms"
            if state != STATE_RUN:
                text += "。注意：PLC 不在运行状态，变量能读写但程序不会响应"
            return True, text
        except Exception as e:
            return False, f"{host} 连接失败：{e}"
        finally:
            if not running:
                self._close(release=True)     # 只是测一下：不留一条没人维护的连接

    def heartbeat(self) -> None:
        name = str(self.config.get("heartbeat_point", "") or "").strip()
        if not self.connected or not name:
            return
        p = self.point(name)
        if p.dtype in _FLOATS or p.dtype in ("bool", "string") or int(p.count) != 1:
            raise CommError(f"心跳数据点 {name!r} 要是单个整数")
        lo, hi = _INT_LIMITS[p.dtype]
        cur = int(struct.unpack_from("<" + ADS_TYPES[p.dtype][0], self.read_bytes(p.symbol, p.size, p))[0])
        self.write_bytes(p.symbol, pack_values([lo if cur >= hi else cur + 1], p.dtype), p)

    # ---- 轮询 ----
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._client_or_open()
                did = self._poll_points()
                self._probe()
                self._set_connected(True)       # 基线建立之后才显示"已连接"，避免漏掉首次变化
                if not did:
                    self._stop.wait(0.02)
            except Exception as e:
                if self.connected or not self.last_error:
                    self._error(str(e))
                self._set_connected(False, str(e))
                self.invalidate_points(str(e))
                self._next_poll.clear()
                self._close()
                if not self.auto_reconnect:
                    return
                self._stop.wait(self.reconnect_interval)

    def _probe(self) -> None:
        """每秒读一次运行状态：没有轮询点时靠它发现断线，也顺带知道 PLC 是不是停了。"""
        now = time.monotonic()
        if now < self._next_probe:
            return
        self._next_probe = now + 1.0
        with self._lock:
            self.ads_state = self._client_or_open().read_state()[0]

    def _poll_points(self) -> bool:
        """到点的数据点读一次。返回这一轮有没有真的发请求。"""
        now = time.monotonic()
        due: list[AdsPoint] = []
        for p in self.points:
            if not (p.enabled and p.reads and p.poll_ms > 0):
                continue
            if now < self._next_poll.get(p.name, 0.0):
                continue
            self._next_poll[p.name] = now + max(0.005, p.poll_ms / 1000.0)
            due.append(p)
        if not due:
            return False
        located: list[tuple[AdsPoint, int, int]] = []
        for p in due:
            try:
                group, offset = self._locate(p.symbol, p)
            except (AdsError, AdsPointError) as e:
                self._mark(p, str(e))             # 这个变量有问题，别的照读；链路问题交给外层重连
                continue
            located.append((p, group, offset))
        if not located:
            return True
        results = self._read_many(located)
        self.stats["rx"] += 1
        self.last_rx = time.time()
        deferred: list = []
        for (p, group, _), (code, data) in zip(located, results):
            if code:
                if code in STALE_HANDLE_CODES and group == IG_SYM_VALBYHND:
                    self._forget(p.symbol)        # 下一轮重新取句柄
                self._mark(p, str(AdsError(code, f"读 {p.symbol}")))
                continue
            self._store(p, list(data), defer=deferred)
        # 一次轮询读到的是一份快照：全部落地之后再派发变化通知，触发规则才能读到
        # 同一快照里的请求编号（PLC 通常先写编号、再置触发位）
        for point, old, new_value in deferred:
            self._notify_point(point, old, new_value)
        return True

    def _read_many(self, located: list[tuple[AdsPoint, int, int]]) -> list[tuple[int, bytes]]:
        with self._lock:
            c = self._client_or_open()
            if self._sum_ok and len(located) > 1:
                try:
                    return c.sum_read([(g, o, p.size) for p, g, o in located])
                except AdsError as e:
                    if e.code not in UNSUPPORTED_CODES:
                        raise
                    self._sum_ok = False          # 这台控制器不认批量读，之后逐个读
            out: list[tuple[int, bytes]] = []
            for p, g, o in located:
                try:
                    data = c.read(g, o, p.size)
                    out.append((0x705, b"") if len(data) != p.size else (0, data))
                except AdsError as e:
                    out.append((e.code, b""))
            return out

    # ---- 序列化 ----
    def info(self):
        d = super().info()
        if self._client is not None:
            d.update({"requests": self._client.requests, "failures": self._client.failures})
        d["points"] = len(self.points)
        d["ads_state"] = ADS_STATES.get(self.ads_state, str(self.ads_state)) if self.connected else ""
        return d

    def to_dict(self) -> dict:
        d = super().to_dict()
        if len(self.points):
            d["points"] = self.points_to_list()
        return d


# ----------------------------------------------------------------- 模拟 PLC
@dataclass
class _SimSymbol:
    name: str
    dtype: str
    count: int
    length: int
    data: bytearray
    group: int
    offset: int
    comment: str = ""

    @property
    def type_name(self) -> str:
        base = ADS_DTYPE_LABELS[self.dtype].split(" / ")[0]
        if self.dtype == "string":
            return f"STRING({self.length})"
        return f"ARRAY [0..{self.count - 1}] OF {base}" if self.count > 1 else base

    @property
    def data_type(self) -> int:
        return ADST_BIGTYPE if self.count > 1 else ADS_TYPES[self.dtype][2]

    def entry(self) -> bytes:
        name, tname, comment = (s.encode("utf-8")
                                for s in (self.name, self.type_name, self.comment))
        body = name + b"\x00" + tname + b"\x00" + comment + b"\x00"
        return struct.pack("<IIIIIIHHH", 30 + len(body), self.group, self.offset, len(self.data),
                           self.data_type, 8, len(name), len(tname), len(comment)) + body


class AdsSimulatorServer:
    """最小的 ADS 服务端：一张符号表，支持按名字取句柄、按句柄或按索引组/偏移读写、
    批量读写、符号信息与符号表上传、读设备信息与状态。

    ``routes`` 给定时只认这些来源 Net ID，别的来源一来报文就挂断——这是真实的倍福路由器
    对没登记路由的来源的做法，用来测「没加路由」时的提示。``udp_port`` 给定时同时应答
    查询 Net ID 与添加路由这两个 UDP 请求。
    """

    #: 模拟的数据区：所有符号都排在这个索引组里（TwinCAT 3 的 PLC 数据区）。
    DATA_GROUP = 0x4040

    def __init__(self, host: str = "127.0.0.1", port: int = 0, net_id: str = "127.0.0.1.1.1",
                 ams_port: int = 851, routes: list[str] | None = None,
                 udp_port: int | None = None, user: str = "Administrator",
                 password: str = "1") -> None:
        self.host, self.port = host, port
        self.net_id, self.ams_port = net_id, int(ams_port)
        self.routes = None if routes is None else {str(r) for r in routes}
        self.udp_port = udp_port
        self.user, self.password = user, password
        self.state = STATE_RUN
        self.sum_supported = True
        self.info_supported = True
        self.requests = 0
        self.commands: list[tuple[int, int, int]] = []      # (命令号, 索引组, 索引偏移)
        self.lock = threading.RLock()
        self._symbols: dict[str, _SimSymbol] = {}
        self._handles: dict[int, _SimSymbol] = {}
        self._next_handle = 1
        self._next_offset = 0x1000
        self._srv: socket.socket | None = None
        self._udp: socket.socket | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._conns: list[socket.socket] = []

    # ---- 启停 ----
    @property
    def bound_port(self) -> int:
        return self._srv.getsockname()[1] if self._srv else self.port

    @property
    def bound_udp_port(self) -> int:
        return self._udp.getsockname()[1] if self._udp else int(self.udp_port or 0)

    def start(self) -> "AdsSimulatorServer":
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(4)
        s.settimeout(0.3)
        self._srv = s
        self._stop.clear()
        self._threads = [threading.Thread(target=self._accept, daemon=True)]
        if self.udp_port is not None:
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            u.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            u.bind((self.host, int(self.udp_port)))
            u.settimeout(0.3)
            self._udp = u
            self._threads.append(threading.Thread(target=self._udp_loop, daemon=True))
        for t in self._threads:
            t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        for sock in [self._srv, self._udp, *self._conns]:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._srv = self._udp = None
        self._conns = []
        for t in self._threads:
            t.join(2.0)
        self._threads = []

    def drop_clients(self) -> None:
        """挂断所有已连接的客户端（测断线重连用），监听照常。"""
        for sock in list(self._conns):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    # ---- 符号表 ----
    def add_symbol(self, name: str, dtype: str, value: Any = None, count: int = 1,
                   length: int = 80, comment: str = "") -> None:
        """声明一个变量。``dtype`` 用数据点的类型名（``bool`` / ``int16`` / ``float32`` …）。"""
        size = value_size(dtype, count, length)
        with self.lock:
            sym = _SimSymbol(name, dtype, max(1, int(count)), int(length), bytearray(size),
                             self.DATA_GROUP, self._next_offset, comment)
            self._next_offset += (size + 7) // 8 * 8
            self._symbols[name.upper()] = sym
        if value is not None:
            self.set(name, value)

    def remove_symbol(self, name: str) -> None:
        with self.lock:
            sym = self._symbols.pop(name.upper(), None)
            for h in [h for h, s in self._handles.items() if s is sym]:
                del self._handles[h]

    def invalidate_handles(self) -> None:
        """模拟 PLC 重新下载了程序：以前发出去的句柄全部作废。"""
        with self.lock:
            self._handles.clear()

    def _sym(self, name: str) -> _SimSymbol:
        sym = self._symbols.get(str(name).upper())
        if sym is None:
            raise KeyError(f"模拟 PLC 里没有变量 {name!r}")
        return sym

    def set(self, name: str, value: Any) -> None:
        sym = self._sym(name)
        with self.lock:
            sym.data[:] = encode_ads(value, sym.dtype, sym.count, sym.length)

    def get(self, name: str) -> Any:
        sym = self._sym(name)
        with self.lock:
            return decode_ads(bytes(sym.data), sym.dtype, sym.count, sym.length)

    # ---- TCP ----
    def _accept(self) -> None:
        while not self._stop.is_set() and self._srv:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(0.3)
        buf = bytearray()
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    break
                buf += data
                for reserved, packet in split_frames(buf):
                    if reserved != 0:
                        continue
                    reply = self._handle(packet)
                    if reply is None:
                        return                      # 没有路由：直接挂断
                    conn.sendall(reply)
        except (OSError, CommError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            if conn in self._conns:
                self._conns.remove(conn)

    def _handle(self, packet: bytes) -> bytes | None:
        req = parse_ams(packet)
        if self.routes is not None and format_net_id(req.source) not in self.routes:
            return None
        self.requests += 1
        error, body = 0, b""
        if format_net_id(req.target) != self.net_id:
            error = 0x7                              # 找不到目标机器
        elif req.target_port != self.ams_port or self.state == 15:
            error = 0x6                              # 目标端口不存在
        else:
            try:
                with self.lock:
                    body = self._command(req.command, req.data)
            except AdsError as e:
                body = struct.pack("<I", e.code) + (
                    struct.pack("<I", 0) if req.command in (CMD_READ, CMD_READ_WRITE) else b"")
        if error:
            body = struct.pack("<I", error)
        return build_frame(req.source, req.source_port, req.target, req.target_port, req.command,
                           FLAG_RESPONSE, req.invoke_id, body, error)

    def _command(self, command: int, data: bytes) -> bytes:
        ok = struct.pack("<I", 0)
        if command == CMD_READ_DEVICE_INFO:
            self.commands.append((command, 0, 0))
            return ok + struct.pack("<BBH", 3, 1, 4024) + b"CVFlow Sim".ljust(16, b"\x00")
        if command == CMD_READ_STATE:
            self.commands.append((command, 0, 0))
            return ok + struct.pack("<HH", self.state, 0)
        if command == CMD_READ:
            group, offset, length = struct.unpack_from("<III", data)
            self.commands.append((command, group, offset))
            out = self._read(group, offset, length)
            return ok + struct.pack("<I", len(out)) + out
        if command == CMD_WRITE:
            group, offset, length = struct.unpack_from("<III", data)
            self.commands.append((command, group, offset))
            self._write(group, offset, data[12:12 + length])
            return ok
        if command == CMD_READ_WRITE:
            group, offset, rlen, wlen = struct.unpack_from("<IIII", data)
            self.commands.append((command, group, offset))
            out = self._read_write(group, offset, rlen, data[16:16 + wlen])
            return ok + struct.pack("<I", len(out)) + out
        raise AdsError(0x701)

    def _by_address(self, group: int, offset: int) -> tuple[_SimSymbol, int]:
        """按索引组/偏移找变量，返回 ``(变量, 变量内的字节偏移)``。"""
        if group == IG_SYM_VALBYHND:
            sym = self._handles.get(offset)
            if sym is None or sym.name.upper() not in self._symbols:
                raise AdsError(0x710)
            return sym, 0
        if group != self.DATA_GROUP:
            raise AdsError(0x702)
        for sym in self._symbols.values():
            if sym.offset <= offset < sym.offset + len(sym.data):
                return sym, offset - sym.offset
        raise AdsError(0x703)

    def _read(self, group: int, offset: int, length: int) -> bytes:
        if group == IG_SYM_UPLOADINFO:
            table = b"".join(s.entry() for s in self._symbols.values())
            return struct.pack("<II", len(self._symbols), len(table))[:length]
        if group == IG_SYM_UPLOAD:
            return b"".join(s.entry() for s in self._symbols.values())[:length]
        sym, at = self._by_address(group, offset)
        if at + length > len(sym.data):
            raise AdsError(0x705)
        return bytes(sym.data[at:at + length])

    def _write(self, group: int, offset: int, payload: bytes) -> None:
        if group == IG_SYM_RELEASEHND:
            self._handles.pop(struct.unpack_from("<I", payload)[0], None)
            return
        sym, at = self._by_address(group, offset)
        if at + len(payload) > len(sym.data):
            raise AdsError(0x705)
        sym.data[at:at + len(payload)] = payload

    def _named(self, payload: bytes) -> _SimSymbol:
        name = bytes(payload).split(b"\x00", 1)[0].decode("utf-8", "replace")
        sym = self._symbols.get(name.upper())
        if sym is None:
            raise AdsError(0x710)
        return sym

    def _read_write(self, group: int, offset: int, rlen: int, payload: bytes) -> bytes:
        if group == IG_SYM_HNDBYNAME:
            sym = self._named(payload)
            handle = self._next_handle
            self._next_handle += 1
            self._handles[handle] = sym
            return struct.pack("<I", handle)
        if group == IG_SYM_INFOBYNAMEEX:
            if not self.info_supported:
                raise AdsError(0x701)
            entry = self._named(payload).entry()
            if len(entry) > rlen:
                raise AdsError(0x705)
            return entry
        if group in (IG_SUMUP_READ, IG_SUMUP_WRITE):
            if not self.sum_supported:
                raise AdsError(0x701)
            n = offset
            if group == IG_SUMUP_READ:
                codes, blobs = [], []
                for i in range(n):
                    g, o, size = struct.unpack_from("<III", payload, 12 * i)
                    try:
                        codes.append(0)
                        blobs.append(self._read(g, o, size))
                    except AdsError as e:
                        codes[-1] = e.code
                        blobs.append(bytes(size))        # 出错的量也占位，后面的量才对得上
                return struct.pack(f"<{n}I", *codes) + b"".join(blobs)
            codes, p = [], 12 * n
            for i in range(n):
                g, o, size = struct.unpack_from("<III", payload, 12 * i)
                try:
                    self._write(g, o, payload[p:p + size])
                    codes.append(0)
                except AdsError as e:
                    codes.append(e.code)
                p += size
            return struct.pack(f"<{n}I", *codes)
        out = self._read(group, offset, rlen)
        self._write(group, offset, payload)
        return out

    # ---- UDP：查询 Net ID / 添加路由 ----
    def _udp_loop(self) -> None:
        while not self._stop.is_set() and self._udp:
            try:
                data, addr = self._udp.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            reply = self._udp_reply(data)
            if reply:
                try:
                    self._udp.sendto(reply, addr)
                except OSError:
                    pass

    def _udp_reply(self, data: bytes) -> bytes:
        if len(data) < 24 or data[:4] != b"\x03\x66\x14\x71":
            return b""
        service = struct.unpack_from("<I", data, 8)[0]
        head = (data[:8] + struct.pack("<I", service | 0x80000000) + parse_net_id(self.net_id)
                + struct.pack("<H", 10000))
        if service == 1:                             # 查询 Net ID
            name = b"CVFLOW-SIM\x00"
            return head + struct.pack("<I", 1) + struct.pack("<HH", 5, len(name)) + name
        if service != 6:                             # 添加路由
            return b""
        tags: dict[int, bytes] = {}
        p = 24
        for _ in range(struct.unpack_from("<I", data, 20)[0]):
            if p + 4 > len(data):
                break
            tag, size = struct.unpack_from("<HH", data, p)
            tags[tag] = data[p + 4:p + 4 + size]
            p += 4 + size

        def text(tag: int) -> str:
            return tags.get(tag, b"").split(b"\x00", 1)[0].decode("utf-8", "replace")
        status = 0 if (text(13), text(2)) == (self.user, self.password) else 0x704
        if status == 0 and len(tags.get(7, b"")) == 6:
            with self.lock:
                if self.routes is None:
                    self.routes = set()
                self.routes.add(format_net_id(tags[7]))
        return head + struct.pack("<I", 1) + struct.pack("<HHI", 1, 4, status)


__all__ = ["AdsDevice", "AdsPoint", "AdsPointError", "AdsSimulatorServer", "guess_point_type", "ADS_DTYPES", "ADS_DTYPE_LABELS",
           "ADS_UDP_PORT", "check_symbol", "decode_ads", "encode_ads", "parse_raw_address"]
