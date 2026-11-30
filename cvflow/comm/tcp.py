"""TCP 客户端、TCP 服务端与 UDP。

三者都在自己的后台线程里收发，不占用界面线程。字节流分帧由 ``Framer`` 负责，**每条连接一个
分帧器**——两个客户端的字节流绝不能混在一个缓冲里。

TCP 服务端支持按客户端发送：``send(data, peer="192.168.0.20:51234")`` 只发给那一个客户端，
``send(data)`` 按 ``default_target`` 决定广播还是只发给最近通信的那个。检测握手回复**必须**
指定对端，否则多台上位机同时连进来时结果会发错地方。

UDP 记住每个来源地址，``send(data, peer=...)`` 回到来源；``reply_to_source`` 打开时，
不指定对端的发送也会回到最近一次的来源，而不是配置里的固定目标。

发送和接收用的是同一个套接字，但**期限各管各的**：套接字上那 0.5 秒超时只是让接收线程定时醒来
（看看要不要停、有没有半条报文攒太久），发送的期限是设备配置里的「发送超时」，见 ``_send_all``。
"""
from __future__ import annotations

import socket
import threading
import time

from .base import CommDevice, CommError, Peer
from .framing import Framer


#: 接收线程每隔这么久醒一次。只管接收轮询，**不是**发送期限
_POLL_S = 0.5

_SEND_TIMEOUT_FIELD = ("send_timeout_s", "float", "发送超时（秒）", 3.0,
                       "对端一直不把数据收走时，一条报文最多等这么久；超过就断开这条连接")


class SendStalled(CommError):
    """对端迟迟不收数据，报文没能在期限内发完。``sent`` 是已经发出去的字节数。"""

    def __init__(self, sent: int, total: int, timeout: float) -> None:
        self.sent, self.total = sent, total
        done = "一个字节也没发出去" if not sent else f"只发出 {sent}/{total} 字节"
        super().__init__(f"对端 {timeout:g} 秒没有把数据收走（网线断了，或对端程序没在读），"
                         f"这条报文{done}")


def _send_all(sock: socket.socket, data: bytes, timeout: float) -> None:
    """把一条报文完整发出去，最多等 ``timeout`` 秒。

    以前这里直接 ``sock.sendall``，吃的是套接字上给接收轮询用的 0.5 秒超时：对端半秒没把数据
    收走就算发送失败，报文还可能已经发出去一半，后面的报文接在半条报文后面，对端全部解析错位。
    服务端广播时更糟——这一下超时被当成"客户端已断开"，客户端从名单里悄悄拿掉，连接却没关：
    界面显示无客户端，对端以为还连着，之后的结果一条也发不过去。

    现在每次 ``send`` 仍然最多等 0.5 秒（套接字的超时），但整条报文的期限是 ``timeout``；
    到期还没发完就抛 ``SendStalled``，由调用方把这条连接**真的断开**。
    """
    view, sent = memoryview(data), 0
    deadline = time.monotonic() + max(0.0, timeout)
    while sent < len(view):
        try:
            sent += sock.send(view[sent:])
        except (socket.timeout, BlockingIOError, InterruptedError):
            if time.monotonic() >= deadline:
                raise SendStalled(sent, len(view), timeout) from None


def _hang_up(sock: socket.socket) -> None:
    """挂断一条连接：对端立刻知道，正阻塞在 ``recv`` 上的接收线程也立刻醒来。

    这里只挂断、不 ``close``——套接字归接收线程所有，由它醒来后收尾并关闭。别的线程直接关掉
    一个正在被 ``recv`` 等着的套接字，接收线程要等到下一次轮询才发现。
    """
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass                       # 连接已经不在了，接收线程自己会发现


class TcpClientDevice(CommDevice):
    kind = "tcp_client"
    role = "client"
    config_schema = [
        ("host", "string", "目标地址", "127.0.0.1", "对端 IP 或主机名"),
        ("port", "int", "目标端口", 5000, ""),
        ("heartbeat_text", "string", "心跳报文", "HB\\n", "按心跳间隔发送，让对端知道视觉在线"),
        _SEND_TIMEOUT_FIELD,
    ]

    def __init__(self, name, config=None, bus=None, device_id=None, enabled=True):
        super().__init__(name, config, bus, device_id, enabled)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._abort = ""              # 发送那边主动断开连接时留下的原因，接收线程收尾时用

    @property
    def send_timeout(self) -> float:
        return max(0.1, self.cfg_float("send_timeout_s", 3.0))

    def connect(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"tcpc-{self.name}", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._stop.set()
        self._close("用户关闭")
        if self._thread:
            self._thread.join(2.0)
            self._thread = None

    def _close(self, reason: str) -> None:
        with self._lock:
            if self._sock:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
        self.reset_framer()
        self._set_connected(False, reason)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                s = socket.create_connection((self.config["host"], self.cfg_int("port", 5000)),
                                             timeout=self.connect_timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(_POLL_S)
                with self._lock:
                    self._sock, self._abort = s, ""
                self.reset_framer()
                peer = self._add_peer(f"{self.config['host']}:{self.config.get('port')}")
                self._set_connected(True)
                while not self._stop.is_set():
                    try:
                        data = s.recv(4096)
                    except socket.timeout:
                        self.check_frame_timeout()
                        continue
                    if not data:
                        raise ConnectionError("对端关闭了连接")
                    self._feed(data, peer)
            except (OSError, ConnectionError) as e:
                if not self._stop.is_set():
                    # 是发送那边因为发不出去主动断的：写它留下的原因，而不是一句"对端关闭了连接"
                    reason = self._abort or str(e)      # _abort 留到下次连上时再清，见 _send_bytes
                    if self.connected or not self.last_error:
                        self._error(reason)
                    self._close(reason)
                    if not self.auto_reconnect:
                        return
                    self._stop.wait(self.reconnect_interval)

    def _send_bytes(self, data: bytes, peer: Peer | None = None) -> None:
        sock = self._sock
        if sock is None or self._abort:      # _abort：刚因为发不出去挂断了，接收线程还没来得及收尾
            raise CommError("未连接")
        try:
            _send_all(sock, data, self.send_timeout)
        except SendStalled as e:
            # 发不出去的连接不能留着：线上可能已经有半条报文，留着只会让后面的全部错位。
            # 挂断后接收线程按「自动重连」重新连，连上就是一条干净的连接
            self._abort = f"{e}，已断开重连"
            _hang_up(sock)
            raise CommError(self._abort) from None

    def test_connection(self) -> tuple[bool, str]:
        host, port = self.config["host"], self.cfg_int("port", 5000)
        t0 = time.perf_counter()
        try:
            s = socket.create_connection((host, port), timeout=self.connect_timeout)
            s.close()
            return True, f"{host}:{port} 可连接，耗时 {(time.perf_counter() - t0) * 1000:.0f} ms"
        except OSError as e:
            return False, f"{host}:{port} 连接失败：{e}"


class _Client:
    """服务端侧的一个客户端连接：套接字 + 对端信息 + 它自己的分帧器。"""

    __slots__ = ("sock", "peer", "framer")

    def __init__(self, sock: socket.socket, peer: Peer, framer: Framer) -> None:
        self.sock, self.peer, self.framer = sock, peer, framer


class TcpServerDevice(CommDevice):
    kind = "tcp_server"
    role = "server"
    supports_peers = True
    config_schema = [
        ("host", "string", "监听地址", "0.0.0.0", "0.0.0.0 表示所有网卡"),
        ("port", "int", "监听端口", 6000, ""),
        ("max_clients", "int", "最大客户端数", 8, "超过时拒绝新连接"),
        ("default_target", "enum:broadcast,last,none", "不指定对端时发给谁", "broadcast",
         "broadcast 广播给所有客户端；last 只发给最近通信的那个；none 不发并计一次丢弃"),
        ("heartbeat_text", "string", "心跳报文", "HB\\n", "按心跳间隔广播"),
        _SEND_TIMEOUT_FIELD,
    ]

    def __init__(self, name, config=None, bus=None, device_id=None, enabled=True):
        super().__init__(name, config, bus, device_id, enabled)
        self._server: socket.socket | None = None
        self._clients: dict[str, _Client] = {}
        self._last_peer: str = ""
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---- 状态 ----
    @property
    def send_timeout(self) -> float:
        return max(0.1, self.cfg_float("send_timeout_s", 3.0))

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def bound_port(self) -> int:
        return self._server.getsockname()[1] if self._server else self.cfg_int("port", 6000)

    def client_ids(self) -> list[str]:
        return list(self._clients)

    @property
    def last_peer(self) -> str:
        return self._last_peer

    def peer_text(self) -> str:
        if not self._clients:
            return f"监听 {self.config.get('host')}:{self.bound_port}，无客户端"
        if len(self._clients) == 1:
            return next(iter(self._clients.values())).peer.address
        return f"{len(self._clients)} 个客户端"

    def test_connection(self) -> tuple[bool, str]:
        if self._server is not None:
            return True, (f"正在监听 {self.config['host']}:{self.bound_port}，"
                          f"当前 {self.client_count} 个客户端"
                          + (f"：{', '.join(self.client_ids())}" if self._clients else ""))
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((self.config["host"], self.cfg_int("port", 6000)))
            s.close()
            return True, f"端口 {self.config['port']} 可用（设备尚未启动监听）"
        except OSError as e:
            return False, f"无法监听 {self.config['host']}:{self.config['port']}：{e}"

    # ---- 生命周期 ----
    def connect(self) -> None:
        if self._server:
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.config["host"], self.cfg_int("port", 6000)))
        srv.listen(max(1, self.cfg_int("max_clients", 8)))
        srv.settimeout(0.5)
        self._server = srv
        self._stop.clear()
        self._thread = threading.Thread(target=self._accept_loop, name=f"tcps-{self.name}", daemon=True)
        self._thread.start()
        self._set_connected(True)       # 服务端的"已连接"＝正在监听

    def disconnect(self) -> None:
        self._stop.set()
        with self._lock:
            for c in list(self._clients.values()):
                try:
                    c.sock.close()
                except OSError:
                    pass
            self._clients.clear()
            if self._server:
                try:
                    self._server.close()
                except OSError:
                    pass
                self._server = None
        if self._thread:
            self._thread.join(2.0)
            self._thread = None
        self._set_connected(False, "已关闭")

    def _accept_loop(self) -> None:
        assert self._server is not None
        while not self._stop.is_set():
            try:
                conn, addr = self._server.accept()
            except socket.timeout:
                for c in list(self._clients.values()):      # 顺带检查不完整报文超时
                    for err in c.framer.check_timeout():
                        self._error(f"{c.peer.id}：{err}")
                continue
            except OSError:
                break
            if len(self._clients) >= max(1, self.cfg_int("max_clients", 8)):
                self._error(f"客户端数已达上限 {self.cfg_int('max_clients', 8)}，拒绝 {addr[0]}:{addr[1]}")
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(_POLL_S)
            pid = f"{addr[0]}:{addr[1]}"
            peer = self._add_peer(pid, pid)
            client = _Client(conn, peer, Framer(self.framing))
            with self._lock:
                self._clients[pid] = client
                self._last_peer = pid
            threading.Thread(target=self._client_loop, args=(client,), daemon=True,
                             name=f"tcps-{self.name}-{pid}").start()

    def _client_loop(self, client: _Client) -> None:
        try:
            while not self._stop.is_set():
                try:
                    data = client.sock.recv(4096)
                except socket.timeout:
                    for err in client.framer.check_timeout():
                        self._error(f"{client.peer.id}：{err}")
                    continue
                except OSError:
                    break
                if not data:
                    break
                # 不拿设备锁：发送时锁是一直占着的，对端收得慢的话接收线程会被一起拖住
                self._last_peer = client.peer.id
                if not self.byte_stream:
                    self._dispatch_rx(data, client.peer)
                    continue
                frames = client.framer.feed(data)
                for err in client.framer.take_errors():
                    self._error(f"{client.peer.id}：{err}")
                for frame in frames:
                    self._dispatch_rx(frame, client.peer)
        finally:
            self._forget(client)
            try:
                client.sock.close()
            except OSError:
                pass

    def _forget(self, client: _Client) -> None:
        """把一个客户端从名单里拿掉（只拿它自己：同一个地址重连进来的新连接不能被误删）。"""
        with self._lock:
            if self._clients.get(client.peer.id) is client:
                del self._clients[client.peer.id]
                self._drop_peer(client.peer.id)

    def _send_to(self, client: _Client, data: bytes) -> None:
        """发给一个客户端。发不出去就把这条连接**真的关掉**并说明原因。

        名单和连接必须一致：以前发送失败只把客户端从名单里拿掉、连接留着，于是界面显示
        "无客户端"，对端却以为还连着，它发来的触发照常进来，回给它的结果一条也发不出去。
        """
        try:
            _send_all(client.sock, data, self.send_timeout)
        except OSError as e:               # SendStalled 不是 OSError，走下面那一支
            reason = f"客户端 {client.peer.id} 的连接已失效（{e}），已断开"
        except SendStalled as e:
            reason = f"客户端 {client.peer.id}：{e}，已断开这条连接"
        else:
            return
        self._forget(client)
        _hang_up(client.sock)
        raise CommError(reason)

    def _send_bytes(self, data: bytes, peer: Peer | None = None) -> None:
        if peer is not None:
            client = self._clients.get(peer.id)
            if client is None:
                raise CommError(f"客户端 {peer.id} 已断开")
            self._send_to(client, data)
            return
        target = str(self.config.get("default_target", "broadcast"))
        if target == "none" or not self._clients:
            self.stats["dropped"] += 1
            return                       # 没人连着不算错误：服务端本来就可能空闲
        if target == "last":
            client = self._clients.get(self._last_peer)
            if client is None:
                self.stats["dropped"] += 1
                return
            self._send_to(client, data)
            return
        failed: list[str] = []
        delivered = 0
        for client in list(self._clients.values()):
            try:
                self._send_to(client, data)
                client.peer.tx += 1
                delivered += 1
            except CommError as e:
                failed.append(str(e))
        if failed and not delivered:
            raise CommError("；".join(failed))       # 一个也没送到：这次发送算失败
        for msg in failed:                            # 有人收到了：发送算成功，掉队的单独报出来
            self._error(msg)

    def info(self):
        d = super().info()
        d["clients"] = self.client_count
        return d


class UdpDevice(CommDevice):
    kind = "udp"
    role = "peer"
    byte_stream = False         # 一个数据报就是一条报文，边界由协议保证
    supports_peers = True
    config_schema = [
        ("host", "string", "目标地址", "127.0.0.1", ""),
        ("port", "int", "目标端口", 7000, ""),
        ("local_host", "string", "本地绑定地址", "0.0.0.0", ""),
        ("local_port", "int", "本地绑定端口", 7001, "0 表示由系统分配"),
        ("reply_to_source", "bool", "回复发给来源", True,
         "打开时，不指定对端的发送回到最近一次来源地址，而不是上面的固定目标"),
        ("encoding", "string", "文本编码", "utf-8", ""),
        ("max_frame", "int", "单个数据报上限（字节）", 65535, ""),
        ("heartbeat_text", "string", "心跳报文", "", "留空关闭"),
    ]

    def __init__(self, name, config=None, bus=None, device_id=None, enabled=True):
        super().__init__(name, config, bus, device_id, enabled)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_peer: str = ""

    @property
    def bound_port(self) -> int:
        return self._sock.getsockname()[1] if self._sock else self.cfg_int("local_port", 0)

    @property
    def last_peer(self) -> str:
        return self._last_peer

    def peer_text(self) -> str:
        fixed = f"{self.config.get('host')}:{self.config.get('port')}"
        if self._last_peer:
            return f"来源 {self._last_peer} / 目标 {fixed}"
        return f"目标 {fixed}"

    def connect(self) -> None:
        if self._sock:
            return
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((str(self.config.get("local_host", "0.0.0.0") or "0.0.0.0"), self.cfg_int("local_port", 0)))
        s.settimeout(0.5)
        self._sock = s
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"udp-{self.name}", daemon=True)
        self._thread.start()
        self._set_connected(True)

    def disconnect(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread:
            self._thread.join(2.0)
            self._thread = None
        self._set_connected(False, "已关闭")

    def _loop(self) -> None:
        limit = max(1, self.cfg_int("max_frame", 65535))
        while not self._stop.is_set() and self._sock:
            try:
                data, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except ConnectionResetError:
                # Windows：上一次 sendto 发到了没人监听的端口，对方回了"端口不可达"，系统把它记在
                # 这个套接字上，下一次 recvfrom 就抛这个错。UDP 没有连接，套接字本身是好的——
                # 以前在这里退出了接收线程，于是**发过一次之后就再也收不到任何报文**，状态却还是已连接
                self.stats["dropped"] += 1
                continue
            except OSError:
                break
            pid = f"{addr[0]}:{addr[1]}"
            peer = self._add_peer(pid, pid)
            self._last_peer = pid
            if len(data) > limit:
                self._error(f"数据报 {len(data)} 字节超过上限 {limit}，已截断")
                data = data[:limit]
            self._dispatch_rx(data, peer)

    def _send_bytes(self, data: bytes, peer: Peer | None = None) -> None:
        if not self._sock:
            raise CommError("未打开")
        if peer is not None:
            host, _, port = peer.address.rpartition(":")
            self._sock.sendto(data, (host, int(port)))
            return
        if self.config.get("reply_to_source") and self._last_peer:
            host, _, port = self._last_peer.rpartition(":")
            self._sock.sendto(data, (host, int(port)))
            return
        self._sock.sendto(data, (self.config["host"], self.cfg_int("port", 7000)))

    def test_connection(self) -> tuple[bool, str]:
        if self._sock is not None:
            return True, (f"UDP 已绑定 {self.config.get('local_host', '0.0.0.0')}:{self.bound_port}，"
                          f"目标 {self.config['host']}:{self.config['port']}"
                          + (f"，最近来源 {self._last_peer}" if self._last_peer else ""))
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((str(self.config.get("local_host", "0.0.0.0") or "0.0.0.0"), self.cfg_int("local_port", 0)))
            s.sendto(b"", (self.config["host"], self.cfg_int("port", 7000)))
            s.close()
            return True, (f"UDP 无连接概念；本地端口 {self.config.get('local_port', 0)} 可绑定，"
                          f"远端 {self.config['host']}:{self.config['port']} 可寻址")
        except OSError as e:
            return False, f"UDP 端口检查失败：{e}"
