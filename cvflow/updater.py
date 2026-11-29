"""检查更新：软件启动时去读一个很小的"版本清单"，发现比自己新就提示用户去下载。

分工是这样的：

* **清单** ``latest.json`` 放在 GitHub 仓库的 ``release-info`` 分支上（这个分支里只有它一个文件）。
  几百字节：最新版本号、更新说明、下载页面（网盘分享链接）和提取码、安装包的文件名 / 大小 / SHA-256。
  发版时由 ``tools/publish_update.py`` 生成并推上去。
* **安装包**放在网盘里。网盘的分享链接是个要登录的网页，程序没法自己去下，所以下载这一步
  由用户在浏览器里完成；下完之后回到软件里选中那个文件，软件核对 SHA-256，对得上才启动安装程序。

清单地址可以换：把 ``update.json`` 放到程序旁边（格式见 ``packaging/update.example.json``），
就能指到别的服务器，不用改代码。可以填多个，前一个连不上再试下一个。

这个模块不依赖 Qt，界面在 ``cvflow/ui/update_dialog.py``。
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from . import __version__

log = logging.getLogger("cvflow.updater")

REPO = "Taning-by/cvflow"
BRANCH = "release-info"
MANIFEST_NAME = "latest.json"
CONFIG_NAME = "update.json"
#: 同一个文件的两个读法，前一个连不上再试后一个：GitHub 的接口地址和原始文件地址走的是不同的
#: 服务器，现场网络常常只通其中一个
DEFAULT_MANIFEST_URLS = (
    f"https://api.github.com/repos/{REPO}/contents/{MANIFEST_NAME}?ref={BRANCH}",
    f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{MANIFEST_NAME}",
)
CHECK_TIMEOUT_S = 8.0
_MANIFEST_MAX_BYTES = 1 << 20


class UpdateError(Exception):
    """检查更新或核对安装包失败。消息是写给人看的。"""


# ---------------------------------------------------------------- 版本号
def parse_version(text: str) -> tuple[int, ...]:
    """``"v1.2.3"`` → ``(1, 2, 3)``。后面跟的 ``-ci`` / ``rc1`` 这类尾巴不参与比较。"""
    m = re.match(r"\s*[vV]?(\d+(?:\.\d+)*)", str(text))
    if not m:
        raise ValueError(f"版本号 {text!r} 认不出来，要写成 1.2.3 这样")
    return tuple(int(p) for p in m.group(1).split("."))


def is_newer(candidate: str, current: str) -> bool:
    """candidate 是不是比 current 新。位数不同时按补 0 比（1.2 等于 1.2.0）。"""
    a, b = parse_version(candidate), parse_version(current)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


# ---------------------------------------------------------------- 更新源配置
@dataclass
class UpdateConfig:
    #: 关掉之后启动时不再自动检查（内网部署、不想让现场弹窗时用）；菜单里手动检查仍然可以
    enabled: bool = True
    manifest_urls: list[str] = field(default_factory=lambda: list(DEFAULT_MANIFEST_URLS))

    @classmethod
    def from_dict(cls, d: dict) -> "UpdateConfig":
        urls = d.get("manifest_urls")
        if urls is None:
            urls = list(DEFAULT_MANIFEST_URLS)
        if isinstance(urls, str):
            urls = [urls]
        urls = [str(u).strip() for u in urls if str(u).strip()]
        for u in urls:
            if urlsplit(u).scheme not in ("http", "https"):
                raise ValueError(f"清单地址 {u!r} 要以 http:// 或 https:// 开头")
        return cls(enabled=bool(d.get("enabled", True)), manifest_urls=urls)


def config_candidates() -> list[Path]:
    out = []
    env = os.environ.get("CVFLOW_UPDATE_CONFIG")
    if env:
        out.append(Path(env))
    if getattr(sys, "frozen", False):
        out.append(Path(sys.executable).resolve().parent / CONFIG_NAME)     # 装完之后现场也能放一个
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            out.append(Path(meipass) / CONFIG_NAME)                         # 打包时带进去的
    out.append(Path(__file__).resolve().parent / CONFIG_NAME)
    return out


def load_config() -> UpdateConfig:
    """读更新源配置；没有配置文件就用默认的 GitHub 地址。写错了抛 ValueError。"""
    for path in config_candidates():
        if path.is_file():
            try:
                return UpdateConfig.from_dict(json.loads(path.read_text(encoding="utf-8-sig")))
            except (ValueError, TypeError, AttributeError) as e:
                raise ValueError(f"更新配置 {path} 写得不对：{e}") from e
    return UpdateConfig()


# ---------------------------------------------------------------- 版本清单
@dataclass
class UpdateInfo:
    version: str
    notes: str = ""
    released: str = ""
    page: str = ""          # 下载页面：网盘的分享链接
    code: str = ""          # 提取码，没有就留空
    filename: str = ""      # 安装包的文件名，告诉用户该下哪一个
    sha256: str = ""        # 有它才能核对用户下回来的文件
    size: int = 0
    source: str = ""        # 这份清单是从哪个地址读到的

    @classmethod
    def from_manifest(cls, d: dict, source: str = "") -> "UpdateInfo":
        if not isinstance(d, dict) or not d.get("version"):
            raise ValueError("清单里没有 version")
        version = str(d["version"]).strip()
        parse_version(version)
        page = str(d.get("page", "")).strip()
        if page and urlsplit(page).scheme not in ("http", "https"):
            raise ValueError("清单里的下载页面不是 http(s) 地址")     # 界面会拿它去开浏览器，别的协议一律不认
        sha = str(d.get("sha256", "")).strip().lower()
        if sha and not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("清单里的 sha256 不是 64 位十六进制")
        return cls(version=version, notes=str(d.get("notes", "")).strip(), released=str(d.get("released", "")),
                   page=page, code=str(d.get("code", "")).strip(), filename=str(d.get("filename", "")).strip(),
                   sha256=sha, size=int(d.get("size", 0) or 0), source=source)

    def to_manifest(self) -> dict:
        return {"version": self.version, "released": self.released, "notes": self.notes, "page": self.page,
                "code": self.code, "filename": self.filename, "sha256": self.sha256, "size": self.size}


def describe_error(e: BaseException) -> str:
    """把联网的异常说成人话。"""
    import socket
    import ssl
    if isinstance(e, UpdateError):
        return str(e)
    if isinstance(e, urllib.error.HTTPError):
        if e.code == 404:
            return "服务器上没有清单文件（404）——可能还没有发布过版本"
        if e.code in (403, 429):
            return f"服务器暂时拒绝了请求（{e.code}，多半是访问太频繁）"
        return f"服务器返回 {e.code} {e.reason}"
    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(reason, ssl.SSLCertVerificationError):
        return (f"证书校验没通过（{reason.verify_message}）。常见原因：电脑时间不对，"
                "或杀毒软件 / 公司网关在拦截加密连接")
    if isinstance(reason, socket.gaierror):
        return "查不到服务器的地址——这台电脑可能没有连外网"
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return "连接超时"
    return f"{reason or type(e).__name__}"


#: Python 自己找不到根证书时去这几个地方找（Linux 各发行版放的位置不一样）
_CA_BUNDLES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
               "/etc/ssl/ca-bundle.pem", "/etc/ssl/cert.pem")


def _ssl_context():
    """校验证书用的上下文。照常校验，只是在 Python 找不到任何根证书时帮它找一份。

    Windows 上 Python 直接用系统的证书库，不会走到后面；自己编译的 Python（Linux 上常见）
    默认的证书目录可能是空的，那样的话所有 https 都会"证书校验没通过"，和网站本身无关。
    """
    import ssl
    ctx = ssl.create_default_context()
    if ctx.cert_store_stats().get("x509_ca", 0) == 0:
        bundles = list(_CA_BUNDLES)
        try:
            import certifi
            bundles.insert(0, certifi.where())
        except ImportError:
            pass
        for path in bundles:
            if os.path.isfile(path):
                try:
                    ctx.load_verify_locations(cafile=path)
                    break
                except (OSError, ssl.SSLError):
                    continue
    return ctx


def fetch_manifest(url: str, timeout: float = CHECK_TIMEOUT_S) -> UpdateInfo:
    req = urllib.request.Request(url, headers={
        "User-Agent": f"CVFlow/{__version__}",
        "Accept": "application/vnd.github.raw+json, application/json, */*",   # 让 GitHub 接口直接给文件内容
    })
    # urlopen 会跟随跳转、使用系统代理
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        raw = resp.read(_MANIFEST_MAX_BYTES + 1)
    if len(raw) > _MANIFEST_MAX_BYTES:
        raise UpdateError("清单文件大得不正常")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
        if isinstance(data, dict) and "version" not in data and data.get("encoding") == "base64":
            # GitHub 接口没按 Accept 给原文时，文件内容是包在一层 JSON 里的 base64
            data = json.loads(base64.b64decode(data.get("content", "")).decode("utf-8-sig"))
        return UpdateInfo.from_manifest(data, source=url)
    except (ValueError, TypeError, KeyError) as e:
        raise UpdateError(f"清单内容不对：{e}") from e


def check(current: str = __version__, config: UpdateConfig | None = None,
          timeout: float = CHECK_TIMEOUT_S) -> UpdateInfo | None:
    """查一次更新。有比 current 新的版本返回它的信息，已经是最新返回 None。

    清单地址逐个试，第一个读得到的说了算。全都读不到抛 ``UpdateError``，消息里逐条写了原因——
    没外网的电脑走的就是这条路，启动时的自动检查应当安静地忽略它。
    """
    cfg = config if config is not None else load_config()
    if not cfg.manifest_urls:
        raise UpdateError("没有配置清单地址")
    errors = []
    for url in cfg.manifest_urls:
        try:
            info = fetch_manifest(url, timeout)
        except Exception as e:  # noqa: BLE001 - 一个源坏了接着试下一个
            errors.append(f"{urlsplit(url).netloc}：{describe_error(e)}")
            continue
        return info if is_newer(info.version, current) else None
    raise UpdateError("；".join(errors))


# ---------------------------------------------------------------- 核对用户下回来的安装包
def sha256_of(path: Path, cancelled: Callable[[], bool] | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            if cancelled is not None and cancelled():
                raise UpdateError("已取消")
            h.update(chunk)
    return h.hexdigest()


def verify_installer(path: Path, info: UpdateInfo, cancelled: Callable[[], bool] | None = None) -> None:
    """核对 path 是不是清单里说的那个安装包；不是就抛 ``UpdateError`` 并说清哪里对不上。

    清单里没有 SHA-256 时没法核对，同样抛错——由界面决定要不要让用户自己担这个风险。
    """
    path = Path(path)
    if not path.is_file():
        raise UpdateError(f"找不到文件 {path}")
    if path.suffix.lower() != ".exe":
        raise UpdateError("这不是安装程序（要选 .exe 文件）。网盘里下回来的如果是压缩包，先解压")
    if not info.sha256:
        raise UpdateError("清单里没有校验值，没法核对这个文件")
    size = path.stat().st_size
    if info.size and size != info.size:
        raise UpdateError(f"文件大小对不上（这个文件 {size:,} 字节，新版本应为 {info.size:,} 字节）——"
                          "多半是没下完，或者选错了文件")
    if sha256_of(path, cancelled) != info.sha256:
        raise UpdateError("文件校验没通过：内容和发布的安装包不一致（下载损坏，或者不是这个版本的安装包）。"
                          "请重新下载")


def can_install() -> bool:
    """这台电脑能不能运行安装包：安装包是 Windows 的。"""
    return os.name == "nt"


def launch_installer(path: Path) -> None:
    """启动安装向导。调用方随后应当退出自己，安装程序要覆盖正在用的文件。

    用 ShellExecute 而不是 CreateProcess：安装程序要管理员权限，得让系统弹出那个"是否允许"的框。
    用户在那个框里点了"否"会抛 ``UpdateError``。
    """
    if not can_install():
        raise UpdateError("安装程序只能在 Windows 上运行")
    import ctypes
    rc = ctypes.windll.shell32.ShellExecuteW(None, "open", str(path), None, str(Path(path).parent), 1)
    if rc <= 32:
        why = "没有同意以管理员身份运行" if rc == 5 else f"错误码 {rc}"
        raise UpdateError(f"安装程序没能启动（{why}）。也可以关掉软件后手动双击：{path}")


# ---------------------------------------------------------------- 发版那一头
def build_manifest(version: str, page: str, code: str = "", notes: str = "", released: str = "",
                   installer: Path | None = None) -> dict:
    """生成清单内容（发版时用，见 tools/publish_update.py）。给了安装包就顺带写上文件名、大小和 SHA-256。"""
    info = UpdateInfo(version=str(version).strip(), notes=notes.strip(), released=released,
                      page=page.strip(), code=code.strip())
    if installer is not None:
        installer = Path(installer)
        info.filename, info.size, info.sha256 = installer.name, installer.stat().st_size, sha256_of(installer)
    return UpdateInfo.from_manifest(info.to_manifest()).to_manifest()      # 过一遍校验，写错了当场报
