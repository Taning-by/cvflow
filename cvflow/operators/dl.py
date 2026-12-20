"""Deep-learning and scripting nodes.

* OnnxInference / OnnxClassifier / OnnxDetector run any exported model with onnxruntime.
* PythonScript executes user code (PyTorch, an RL policy, anything importable) inside the flow.

For a reusable algorithm write a plugin file instead (see examples/plugins).
"""
from __future__ import annotations

import builtins
import linecache
import logging
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2
import numpy as np

from ..core import paths
from ..core.batching import BatchExecutor
from ..core.node import Node, NodeError, Param, Port
from ..core.registry import register
from ..core.types import DataType, Image, Overlay, Rect
from ._util import as_bgr, as_gray, parse_floats, require_image

_COLOR = "#ad1457"
log = logging.getLogger("cvflow.dl")


def _load_labels(path: str) -> list[str]:
    path = paths.resolve(path)
    if not path or not os.path.isfile(path):
        return []
    return [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]


# --------------------------------------------------------------------------- 模型输入形状
def read_input_spec(session) -> dict:
    """读出模型第一个输入的形状，推断布局、通道数与固定的高宽。

    返回的 ``height`` / ``width`` / ``layout`` / ``channels`` 只在模型把它们写死时才有值，
    动态维度一律是 None，表示由节点参数决定。
    """
    inp = session.get_inputs()[0]
    shape = list(inp.shape or [])
    spec = {"name": inp.name, "shape": shape, "dynamic_batch": True,
            "layout": None, "channels": None, "height": None, "width": None}
    if not shape:
        return spec
    spec["dynamic_batch"] = not isinstance(shape[0], int)
    if len(shape) == 4:
        def at(i):
            return shape[i] if isinstance(shape[i], int) else None
        c_first, c_last = at(1), at(3)
        if c_first in (1, 3, 4) and c_last not in (1, 3, 4):
            spec.update(layout="NCHW", channels=c_first, height=at(2), width=at(3))
        elif c_last in (1, 3, 4) and c_first not in (1, 3, 4):
            spec.update(layout="NHWC", channels=c_last, height=at(1), width=at(2))
    return spec


def describe_shape(shape: list) -> str:
    return "×".join(str(d) if isinstance(d, int) else f"{d or '动态'}" for d in shape) if shape else "未知"


# --------------------------------------------------------------------------- 共享会话
#: 本进程内失败过的 ``(后端, 显卡编号)``，不再重复尝试。
#: **带上显卡编号**是必须的：显卡编号填错时 CUDA 会注册失败，如果只记后端名，
#: 把编号改回来之后 CUDA 仍然被当成不可用，只能重启软件才能恢复（用户就是这么被卡住的）。
_FAILED_PROVIDERS: set[tuple[str, int]] = set()
_PROVIDER_NAMES = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider",
                   "tensorrt": "TensorrtExecutionProvider"}
_GPU_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider")
def frozen() -> bool:
    """是不是打包成 exe 的版本（装的是安装包，不是源码环境）。"""
    return bool(getattr(sys, "frozen", False))


_PROVIDER_FIX = {
    "CUDAExecutionProvider": "改装 GPU 版：先 pip uninstall -y onnxruntime onnxruntime-gpu 把两个都卸干净"
                             "（CPU 版和 GPU 版是同一个模块，共存时互相覆盖），再 pip install -e \".[dev,gpu]\"，"
                             "CUDA 12 与 cuDNN 9 会一起装上；步骤详见 docs/install.md",
    "TensorrtExecutionProvider": "TensorRT 后端除了 GPU 版 onnxruntime，还要另外安装 TensorRT 本体；"
                                 "只想用显卡的话，推理后端选 cuda 或 auto 即可",
}
#: 等批处理结果的兜底超时。原来是个用户参数，但跨节点合批去掉之后已经没有"等别的节点"这回事，
#: 剩下的等待只有本节点的窗口（最多 1 秒）加上一次推理，所以固定给一个宽松值就够了。
_SUBMIT_TIMEOUT_S = 300.0
_WHEEL_CONFLICT_WARNED = False
_GPU_RUNTIME_PRELOADED = False
_PROVIDER_LOADABLE: dict[str, bool] = {}   # GPU 后端的动态库能否加载，探测一次就记住
_CUDA_DEVICES: int | None = None           # 本机可见的 CUDA 显卡数，探测一次就记住（-1＝问不出来）


def cuda_device_count() -> int:
    """本机**可见**的 CUDA 显卡数量；问不出来时返回 -1。

    问的是驱动自己的 API（Linux ``libcuda.so.1`` / Windows ``nvcuda.dll``），所以数出来的编号
    和 onnxruntime 用的编号完全一致——``CUDA_VISIBLE_DEVICES`` 对两边同样生效，被它屏蔽的卡
    这里也数不到。不用 nvidia-smi：那个数的是物理卡，屏蔽时会多出几个根本用不了的编号，
    反而会把"编号不存在"误判成存在。
    """
    global _CUDA_DEVICES
    if _CUDA_DEVICES is not None:
        return _CUDA_DEVICES
    import ctypes
    _CUDA_DEVICES = -1
    for name in (("nvcuda.dll",) if os.name == "nt" else ("libcuda.so.1", "libcuda.so")):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue                               # 驱动没装（或没有 NVIDIA 显卡）
        try:
            rc = lib.cuInit(0)
            if rc == 100:                          # CUDA_ERROR_NO_DEVICE：驱动在，但一块卡都没有
                _CUDA_DEVICES = 0
            elif rc == 0:
                n = ctypes.c_int(0)
                if lib.cuDeviceGetCount(ctypes.byref(n)) == 0:
                    _CUDA_DEVICES = int(n.value)
        except Exception:                          # pragma: no cover - 取决于本机驱动
            pass
        break
    return _CUDA_DEVICES


def device_range_text() -> str:
    """可用显卡编号的说法，用在报错里。问不出显卡数时返回空字符串。"""
    n = cuda_device_count()
    if n < 0:
        return ""
    if n == 0:
        return "本机没有可见的 CUDA 显卡"
    return f"本机可见 {n} 块 CUDA 显卡，编号 0" + (f"~{n - 1}" if n > 1 else "")


def reset_provider_cache() -> None:
    """忘掉"哪个后端失败过"，让下一次建会话重新探测。

    改了推理后端或显卡编号就该重试一次：失败往往是**配置**造成的（编号填到不存在的卡上），
    改对了必须立刻生效，不能逼着用户重启软件。
    """
    _FAILED_PROVIDERS.clear()
    _PROVIDER_LOADABLE.clear()


def nvidia_dll_dirs(roots: list[str] | None = None) -> list[str]:
    """nvidia-* 包放 DLL 的目录：``<根>/nvidia/<包>/bin``（Windows）。

    源码运行时根是 site-packages；打包成 exe 之后没有 site-packages，CUDA / cuDNN 的 DLL
    被收进了程序目录（PyInstaller 的 ``_internal``），所以要先找冻结环境的那个根。
    """
    import glob
    import sysconfig
    if roots is None:
        roots = []
        if getattr(sys, "frozen", False):          # 打包后的程序：DLL 在 _internal 里
            roots.append(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable))))
        roots += sorted({sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})
    found: list[str] = []
    for root in roots:
        found += sorted(d for d in glob.glob(os.path.join(root, "nvidia", "*", "bin")) if os.path.isdir(d))
    return found


def _open_cudnn_search_path() -> None:
    r"""把 pip 装的 CUDA / cuDNN 目录加进 Windows 的 DLL 搜索路径，并补装 ORT 名单外的 cuDNN 子库。

    onnxruntime 的 preload_dlls() 加载的是一张**写死的** DLL 名单（cudnn_graph64_9.dll 等 7 个）。
    但 cuDNN 9 会在运行时按名字再去 LoadLibrary 自己的引擎子库，名单覆盖不到新增的那些——
    比如 cuDNN 9.27 新加的 cudnn_engines_tensor_ir64_9.dll。而 site-packages\nvidia\cudnn\bin
    并不在 DLL 搜索路径上，于是：

        Could not locate cudnn_engines_tensor_ir64_9.dll
        CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED → Conv 节点失败
        → onnxruntime 捕获 EP_FAIL，把整个会话**悄悄重建成 CPU-only**

    现象极具迷惑性：日志里后端还写着 CUDA、显存也涨了（上下文建起来了），但算子全在 CPU 上跑。
    这里把那几个目录同时加进 DLL 搜索目录和 PATH（前者管带标志位的 LoadLibraryEx，
    后者管朴素的 LoadLibraryA），再把 cuDNN 目录下 ORT 没加载的 DLL 补上一遍。
    """
    if os.name != "nt":
        return                                    # Linux 上子库靠 RPATH=$ORIGIN 找得到
    import ctypes
    import glob
    dirs = nvidia_dll_dirs()
    if not dirs:
        return
    path = os.environ.get("PATH", "")
    for d in dirs:
        try:
            os.add_dll_directory(d)               # LoadLibraryEx(LOAD_LIBRARY_SEARCH_*) 用得上
        except (AttributeError, OSError):         # pragma: no cover - 取决于系统
            pass
        if d.lower() not in path.lower():
            path = d + os.pathsep + path
    os.environ["PATH"] = path                     # 朴素的 LoadLibraryA 只认 PATH
    for d in dirs:
        if os.path.basename(os.path.dirname(d)).lower() != "cudnn":
            continue
        for dll in sorted(glob.glob(os.path.join(d, "cudnn*.dll"))):
            try:
                ctypes.CDLL(dll)                  # 按名字再加载时，已在进程里的模块直接命中
            except OSError:                       # pragma: no cover - 取决于本机安装
                log.debug("预加载 %s 失败", dll)


def _preload_gpu_runtime(ort) -> None:
    """把 pip 装的 CUDA / cuDNN 运行库预加载进来，让 GPU 后端能被 dlopen 到。

    onnxruntime-gpu 的 CUDA 后端是一个单独的动态库，运行时才去找 libcublasLt、libcudnn 等等。
    用 pip 装的 nvidia-* 包并不在系统库搜索路径里（Linux 的 LD_LIBRARY_PATH / Windows 的 PATH），
    于是会出现"包里明明有 CUDA 后端却加载失败"。onnxruntime 自带的 preload_dlls() 正是为此准备的，
    Windows 与 Linux 都适用；没有这个接口的老版本就跳过，行为和以前一样。
    """
    global _GPU_RUNTIME_PRELOADED
    if _GPU_RUNTIME_PRELOADED:
        return
    _GPU_RUNTIME_PRELOADED = True
    _open_cudnn_search_path()                      # 先把搜索路径打开，preload_dlls 之后 cuDNN 还会自己找子库
    if not hasattr(ort, "preload_dlls"):
        return
    try:
        ort.preload_dlls()
    except Exception as e:                             # pragma: no cover - 取决于本机安装
        log.debug("预加载 CUDA/cuDNN 运行库失败：%s", e)


def _provider_loadable(ort, provider: str) -> bool:
    """GPU 后端的动态库能不能真的加载进来，探测一次就记住。

    必须先剔掉不可用的后端再建会话：onnxruntime 的行为是只要列表里有一个后端加载失败，
    整个会话就退回 CPU——装了 GPU 版但没装 TensorRT 时，auto 会因为 TensorRT 失败而
    把本来能用的 CUDA 一起丢掉，结果整个流程都跑在 CPU 上。
    """
    cached = _PROVIDER_LOADABLE.get(provider)
    if cached is not None:
        return cached
    why = _why_provider_failed(ort, provider)
    _PROVIDER_LOADABLE[provider] = not why
    if why and provider == "TensorrtExecutionProvider":
        log.info("推理后端 %s 的运行库加载不了（%s），跳过它；没装 TensorRT 本体时这是正常的", provider, why)
    elif why:
        log.warning("推理后端 %s 的运行库加载不了（%s），本次运行跳过它，推理会落在 CPU 上", provider, why)
    return not why


def _why_provider_failed(ort, provider: str) -> str:
    """GPU 后端加载失败时，把缺的那个库名找出来（onnxruntime 自己只把它写到 stderr）。"""
    import ctypes
    import glob
    tag = "tensorrt" if provider == "TensorrtExecutionProvider" else "cuda"
    base = os.path.join(os.path.dirname(os.path.abspath(ort.__file__)), "capi")
    for lib in sorted(glob.glob(os.path.join(base, f"*providers_{tag}*"))):
        try:
            if os.name == "nt":
                # 按绝对路径加载时，Windows 默认不会去这个 DLL 自己的目录里找它的依赖
                # （provider 库要用到同目录的 onnxruntime_providers_shared.dll），
                # 必须带上 LOAD_WITH_ALTERED_SEARCH_PATH，否则会误判成"加载不了"。
                ctypes.CDLL(lib, winmode=0x00000008)
            else:
                ctypes.CDLL(lib)
        except OSError as e:
            return str(e)
        except Exception:                              # pragma: no cover
            return ""
    return ""


def _warn_if_both_wheels_installed() -> None:
    """同时装了 onnxruntime 和 onnxruntime-gpu 时提醒一次。

    两个包装的是同一个 Python 模块，谁后装谁覆盖，常见症状就是"明明装了 GPU 版还是只有 CPU 后端"。
    """
    global _WHEEL_CONFLICT_WARNED
    if _WHEEL_CONFLICT_WARNED:
        return
    _WHEEL_CONFLICT_WARNED = True
    try:
        from importlib.metadata import distributions
        names = {d.metadata["Name"].lower() for d in distributions() if d.metadata["Name"]}
    except Exception:                                  # pragma: no cover
        return
    if {"onnxruntime", "onnxruntime-gpu"} <= names:
        log.warning("同时安装了 onnxruntime 与 onnxruntime-gpu，它们会互相覆盖，可能导致 GPU 后端不可用；"
                    "建议 pip uninstall onnxruntime，只保留 onnxruntime-gpu")


class _SharedSession:
    """一份已加载的模型权重。

    共享的粒度由 ``_OnnxBase._session_key`` 决定：
    ``(模型文件, 修改时间, 后端, 显卡编号, 会话归属)``。归属为空表示全软件共用一份——
    CPU 上默认如此；GPU 上默认按合批分组/节点各加载一份，以便用各自的 CUDA 流并行。
    预处理参数不同不影响共享，它只决定批处理器怎么分。
    """

    def __init__(self, session, spec: dict, providers: list[str] | None = None) -> None:
        self.session = session
        self.spec = spec
        self.providers = providers or []       # 建会话时生效的推理后端，第一个是主用的
        self.fell_back = False                 # 第一次推理后 onnxruntime 是否把会话降级成了 CPU
        self.refs = 0
        self.warmed = False                    # 已经空跑过一次（见 _OnnxBase._warm_up）
        self.warm_lock = threading.Lock()


_SESSIONS: dict[tuple, _SharedSession] = {}
_EXECUTORS: dict[tuple, "_Runner"] = {}
_CACHE_LOCK = threading.RLock()


def _get_or_create_session(key: tuple, factory) -> _SharedSession:
    with _CACHE_LOCK:
        holder = _SESSIONS.get(key)
        if holder is None:
            holder = factory()
            _SESSIONS[key] = holder
        return holder


def _acquire_preloaded(key: tuple, factory) -> _SharedSession:
    """为"提前加载"占一个引用，返回加载好的那一份。

    权重是跨节点共享的，预加载也必须计数：否则两个节点都预加载了同一个模型，
    其中一个被禁用就会把另一个还在用的那份权重也删掉。
    """
    with _CACHE_LOCK:
        holder = _SESSIONS.get(key)
        if holder is None:
            holder = factory()
            _SESSIONS[key] = holder
        holder.refs += 1
        return holder


def _release_preloaded(key: tuple) -> None:
    """放掉一个"提前加载"的引用，没人再用时才真正释放权重。"""
    with _CACHE_LOCK:
        holder = _SESSIONS.get(key)
        if holder is None:
            return
        holder.refs -= 1
        if holder.refs <= 0:
            _SESSIONS.pop(key, None)


def _drop_session(key: tuple) -> None:
    with _CACHE_LOCK:
        holder = _SESSIONS.get(key)
        if holder is not None and holder.refs <= 0:
            _SESSIONS.pop(key, None)


def active_sessions() -> int:
    """当前存活的推理会话数量，供测试与诊断使用。"""
    with _CACHE_LOCK:
        return len(_SESSIONS)


def _check_silent_cpu_fallback(holder: _SharedSession) -> None:
    """推理之后确认后端没被 onnxruntime 悄悄换成 CPU。

    GPU 后端注册成功、但第一次执行某个算子时失败（最典型的是 cuDNN 找不到自己的引擎子库），
    onnxruntime 的 Python 封装会捕获 EP_FAIL，**把整个会话重建成 CPU-only 再重试一次**，
    只往 stderr 打几行，不抛异常。结果是"日志写着 CUDA、显存也涨了，速度却和 CPU 一样"。
    建会话时记下的后端此时已经不作数了，所以推理后再问一次会话本人。
    """
    if holder.fell_back or not any(p in _GPU_PROVIDERS for p in holder.providers):
        return
    try:
        now = list(holder.session.get_providers())
    except Exception:                                  # pragma: no cover - 取决于本机安装
        return
    if any(p in _GPU_PROVIDERS for p in now):
        return
    holder.fell_back = True
    holder.providers = now
    log.warning("推理后端已被 onnxruntime 降级为 %s：GPU 后端注册成功，但真正执行算子时失败了，"
                "于是会话被重建成 CPU-only（stderr 上通常有 cuDNN/CUDA 的报错）。"
                "后面这个模型都会跑在 CPU 上。常见原因是 cuDNN 的引擎子库没找到"
                "（Could not locate cudnn_*.dll）——用 cvflow gpu 模型.onnx --bench 可以定位",
                "、".join(now) or "CPU")


class _Item:
    """提交给批处理器的一个条目：一路输入的一帧。"""

    __slots__ = ("buf", "row", "index", "token", "meta", "image")

    def __init__(self, buf, row: int, index: int, token: object, meta: dict, image) -> None:
        self.buf = buf                             # 预处理后的连续缓冲
        self.row = row                             # 这一帧在缓冲里的行号
        self.index = index                         # 第几路输入（0 起）
        self.token = token                         # 哪一次提交（一条支路运行一个）
        self.meta = meta                           # 预处理的还原信息，decode 要用
        self.image = image                         # 原图，画叠加层要用


class _BatchOutcome:
    """一个批次的执行结果，批次里所有条目共用同一份。"""

    __slots__ = ("merged", "size", "carrier")

    def __init__(self, merged: dict, size: int, carrier: object) -> None:
        self.merged = merged                       # {输入序号: (原始输出, meta, 原图)}
        self.size = size                           # 这一批实际几张图
        self.carrier = carrier                     # 由哪一次提交负责带着结果往下游跑


# --------------------------------------------------------------------------- 批处理执行器
class _Runner:
    """一组相同预处理配置共用的批处理执行器，背后是共享的推理会话。"""

    def __init__(self, session_key: tuple, holder: _SharedSession, max_batch: int, wait_s: float, name: str) -> None:
        self.session_key = session_key
        self.holder = holder
        self.refs = 0
        self._buffer: np.ndarray | None = None       # 批次输入缓冲，由领队线程独占使用
        holder.refs += 1
        # 模型的批次维是固定的时候只能一张一张推，批上限强制为 1
        self.executor = BatchExecutor(self._run_batch, max_batch=max_batch if self.dynamic_batch else 1,
                                      wait_s=wait_s, name=name, chunk=False)

    @property
    def spec(self) -> dict:
        return self.holder.spec

    @property
    def dynamic_batch(self) -> bool:
        return bool(self.holder.spec.get("dynamic_batch", True))

    def _assemble(self, items: list) -> np.ndarray:
        """把提交的条目拼成一个批次输入。

        条目是 ``_Item``。同一次提交的若干路输入共用一块连续缓冲，此时整批可以直接拿去推理，
        一次拷贝都不用；多条支路各自提交时才需要汇集到一起。
        """
        buf = items[0].buf
        if all(it.buf is buf for it in items) and [it.row for it in items] == list(range(len(items))) \
                and buf.shape[0] == len(items):
            return buf
        shape = (len(items),) + buf.shape[1:]
        out = self._buffer
        if out is None or out.shape != shape or out.dtype != buf.dtype:
            out = self._buffer = np.empty(shape, dtype=buf.dtype)
        for k, it in enumerate(items):
            out[k] = it.buf[it.row]
        return out

    def _run_batch(self, items: list):
        """执行一个批次。条目可能来自不同的支路运行（异步到达），也可能超过批次上限。

        切块在这里做而不是交给批处理器：领队要对**整批**负责（谁把结果带去下游是个全局决定），
        只看到自己那一块就决定不了。
        """
        limit = max(1, int(self.executor.max_batch))
        merged: dict = {}
        ran = 0
        for start in range(0, len(items), limit):
            chunk = items[start:start + limit]
            x = self._assemble(chunk)
            try:
                outs = self.holder.session.run(None, {self.spec["name"]: x})
                _check_silent_cpu_fallback(self.holder)
            except Exception as e:
                raise NodeError(f"推理失败：模型期望输入 {describe_shape(self.spec['shape'])}，"
                                f"实际送入 {describe_shape(list(x.shape))}。"
                                f"请检查节点的宽度、高度、颜色、张量布局是否与模型一致。原始错误：{e}") from e
            n = len(chunk)
            ran = max(ran, n)
            # 按"输入序号 → (原始输出, meta, 原图)"汇总：异步到达时这一批里的条目来自不同的
            # 支路运行，只有把整批收齐的那一个提交者才能产出完整的节点输出。
            for k, it in enumerate(chunk):
                if it.index in merged:             # 同一路在一批里出现两次：每路一个工作线程时不该发生
                    log.warning("%s：一个批次里第 %d 路输入出现了多次，先到的那一帧结果会被覆盖",
                                self.name, it.index + 1)
                merged[it.index] = (_slice_outputs(outs, k, n), it.meta, it.image)
        batch = _BatchOutcome(merged, ran, items[0].token)
        return [batch] * len(items)

    def close(self) -> None:
        self.executor.close()
        self._buffer = None
        self.holder.refs -= 1
        if self.holder.refs <= 0:
            _drop_session(self.session_key)
        self.holder = None


def _slice_outputs(outs, i: int, n: int) -> list:
    """把批量输出按第一维拆给第 i 个输入，保留批次维，使后处理与单张推理完全一致。

    第一维不等于批大小的输出（例如与批无关的常量）原样给每一个调用者。
    """
    row = []
    for o in outs:
        a = np.asarray(o)
        row.append(a[i:i + 1] if a.ndim >= 1 and a.shape[0] == n else a)
    return row


def _acquire_runner(key: tuple, factory) -> _Runner:
    with _CACHE_LOCK:
        runner = _EXECUTORS.get(key)
        if runner is None:
            runner = factory()
            _EXECUTORS[key] = runner
        runner.refs += 1
        return runner


def _release_runner(key: tuple) -> None:
    with _CACHE_LOCK:
        runner = _EXECUTORS.get(key)
        if runner is None:
            return
        runner.refs -= 1
        if runner.refs <= 0:
            _EXECUTORS.pop(key, None)
            runner.close()


def active_runners() -> int:
    """当前存活的批处理执行器数量，供测试与诊断使用。"""
    with _CACHE_LOCK:
        return len(_EXECUTORS)


MAX_INPUTS = 8

_POOL: "ThreadPoolExecutor | None" = None
_POOL_LOCK = threading.Lock()


def _preprocess_pool() -> "ThreadPoolExecutor":
    """多路输入时用来并行做预处理的线程池，按需创建、全局共用。"""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=min(MAX_INPUTS, (os.cpu_count() or 4)),
                                       thread_name_prefix="dl-pre")
        return _POOL


def _input_port_name(i: int) -> str:
    return "image" if i == 0 else f"image{i + 1}"


def _output_port_name(base: str, i: int) -> str:
    return base if i == 0 else f"{base}{i + 1}"


class _OnnxBase(Node):
    """共享的模型加载、预处理与批量推理。

    节点可以设置多个图像输入。一次运行里，所有已连接输入的图像会被拼成一个批次做一次推理，
    再按来源把输出拆回各自的端口。

    图像不一定同时到达（例如每路相机一个流程、各自被 PLC 触发）。这种情况下给这些节点填上
    相同的「合批分组」，它们就共用一个批处理器：先到的在等待窗口里等后到的，凑够「批次上限」
    或窗口到期就执行，没赶上的留给下一批，谁都不会被永远卡住。
    """

    #: 每个输入各自对应的输出端口，子类覆盖
    per_input_outputs: list[tuple[str, DataType]] = []

    #: 改了这些参数就该重新预加载（它们决定加载哪个模型、加载到哪里）
    preload_params = ("model_path", "provider", "device_id", "session_scope", "weight_group")

    #: 旧方案文件里的参数名（合批分组曾经同时决定排队和权重归属，现在只管权重）
    legacy_params = {"batch_group": "weight_group"}

    params = [Param("model_path", "", "file", filter="ONNX models (*.onnx)"),
              Param("input_count", 1, "int", min=1, max=MAX_INPUTS,
                    description="图像输入的个数，多个输入合成一批推理"),
              Param("max_batch", 8, "int", min=1, max=64,
                    description="一批最多几张图。模型的批次维是动态的才能大于 1"),
              Param("arrival", "sync", "enum", choices=["sync", "async"],
                    description="sync：整条流程一次触发，各输入同时到达。async：各路相机分别触发，在本节点凑批推理，由其中一路继续往下跑"),
              Param("wait_ms", 0.0, "float", min=0, max=1000,
                    description="async 下等其它输入的时间，sync 下不生效"),
              Param("width", 224, "int", min=1, max=8192), Param("height", 224, "int", min=1, max=8192),
              Param("letterbox", False, "bool", description="Keep aspect ratio, pad to size"),
              Param("color", "rgb", "enum", choices=["rgb", "bgr", "gray"]),
              Param("scale", 1 / 255.0, "float", min=0, max=1000, description="Multiply pixels by this"),
              Param("mean", "0,0,0", "string", description="Per-channel mean (after scaling)"),
              Param("std", "1,1,1", "string", description="Per-channel std (after scaling)"),
              Param("layout", "NCHW", "enum", choices=["NCHW", "NHWC"]),
              Param("provider", "auto", "enum", choices=["auto", "cpu", "cuda", "tensorrt"],
                    description="auto 按 TensorRT → CUDA → CPU 选第一个能用的，实际用的哪个看日志"),
              Param("device_id", 0, "int", min=0, max=15,
                    description="显卡编号，从 0 开始。CPU 后端忽略"),
              Param("session_scope", "auto", "enum", choices=["auto", "shared", "exclusive"], advanced=True,
                    description="权重加载几份。shared：全软件一份。exclusive：每个节点（或权重共享组）一份，"
                                "GPU 上可并行，显存成倍。auto：CPU 上 shared，GPU 上 exclusive"),
              Param("weight_group", "", "string", advanced=True,
                    description="名字相同的节点共用一份权重，省显存")]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._runner: _Runner | None = None
        self._runner_key: tuple | None = None
        self._failed_exclusive: tuple | None = None   # 独占会话失败过的键，不再反复重试
        self._preloaded_key: tuple | None = None      # 已经提前加载好的会话键
        self._rebuild_ports()

    # ---- 动态端口 ----
    @classmethod
    def build_ports(cls, count: int, every_input_optional: bool = False) -> tuple[list[Port], list[Port]]:
        """按输入个数生成端口。

        ``every_input_optional``：异步到达方式下每一路都可以单独到达，所以**全部输入都是可选的**
        （某一路相机被触发时，别的路这一轮根本没跑，第一路也可能是空的）。同步方式下仍然要求
        第一路必须连接，否则这个节点没有任何图像可处理。
        """
        count = max(1, min(MAX_INPUTS, int(count)))
        ins = [Port(_input_port_name(i), DataType.IMAGE, optional=every_input_optional or i > 0,
                    description="" if i == 0 else "未连接时这一路输出为空")
               for i in range(count)]
        outs = [Port(_output_port_name(base, i), dtype) for i in range(count) for base, dtype in cls.per_input_outputs]
        outs += [Port("infer_ms", DataType.FLOAT, description="本次推理耗时，整批共用"),
                 Port("batch_size", DataType.INT, description="本次推理实际的批大小")]
        return ins, outs

    def _rebuild_ports(self) -> None:
        self.inputs, self.outputs = self.build_ports(self.get("input_count", 1),
                                                     every_input_optional=self.is_async)

    def on_param_changed(self, name: str, value) -> None:
        if name in ("input_count", "arrival"):
            self._rebuild_ports()
        if name in ("provider", "device_id"):
            # 换后端或换卡是一次明确的"再试一次"：把失败记忆清掉，否则上一次失败会一直粘着
            reset_provider_cache()

    @property
    def input_count(self) -> int:
        return len(self.inputs)

    # ---- 会话与批处理执行器 ----
    def _weight_owner(self) -> str:
        """权重（推理会话）的归属：填了权重共享组的节点共用一份，否则一个节点一份。"""
        group = str(self.get("weight_group")).strip()
        return f"group:{group}" if group else f"node:{self.id}"

    @property
    def is_async(self) -> bool:
        """输入是不是各自到达（每路相机各自被触发，在本节点汇合）。"""
        return str(self.get("arrival")) == "async"

    def _wait_s(self) -> float:
        """等本节点其它输入到达的窗口。只在 async 到达方式下生效。

        sync 下一个节点的多路输入是一次提交进去的，队列里不可能出现第二个提交者，
        等下去只会白白增加节拍，所以按 0 处理。
        """
        if not self.is_async:
            return 0.0
        return max(0.0, float(self.get("wait_ms"))) / 1000.0

    def _preprocess_key(self) -> tuple:
        """批处理器（队列）的归属：**永远一个节点一个**。

        合批只在本节点的多路输入之间进行。跨节点合批已经去掉了：它要求几个节点共用一个队列，
        于是互相排队、还要陪着等待窗口，实测比各自一个队列慢 6%（吃满 GPU 的模型）到
        27%（吃不满的小模型）；而跨节点真正值得共享的是**权重**，那个由权重共享组单独决定，
        代价只有 0~6%。
        """
        pre = (int(self.get("width")), int(self.get("height")), bool(self.get("letterbox")), self.get("color"),
               float(self.get("scale")), self.get("mean"), self.get("std"), self.get("layout"))
        return (pre, int(self.get("max_batch")), round(self._wait_s(), 4), f"node:{self.id}")

    def _resolve_providers(self) -> tuple[list[str], bool]:
        """定出本次要尝试的推理后端，并告诉调用方是否会落在 GPU 上。

        get_available_providers() 列的是编译进包里的后端，不代表运行时真能加载；
        本进程里已经失败过的 ``(后端, 显卡编号)`` 记在 _FAILED_PROVIDERS 里，不再重复尝试——
        只记这一块卡，换一块（或把填错的编号改回来）照样会再试一次。
        """
        try:
            import onnxruntime as ort
        except ImportError:                       # 真正的报错留给 _create_session
            return ["CPUExecutionProvider"], False
        device = int(self.get("device_id"))
        avail = [p for p in ort.get_available_providers() if (p, device) not in _FAILED_PROVIDERS]
        prov = str(self.get("provider"))
        if prov == "auto":
            order = ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
            providers = [p for p in order if p in avail]
        else:
            want = _PROVIDER_NAMES[prov]
            providers = [want] if want in avail else []
        if any(p in _GPU_PROVIDERS for p in providers):
            _preload_gpu_runtime(ort)             # 先把 CUDA/cuDNN 拉进来，否则探测必然失败
            providers = [p for p in providers if p not in _GPU_PROVIDERS or _provider_loadable(ort, p)]
        providers = providers or ["CPUExecutionProvider"]
        return providers, providers[0] != "CPUExecutionProvider"

    def _check_device(self) -> None:
        """要用显卡时先确认显卡编号真的存在，不存在就立刻把话说明白。

        不拦住的后果很隐蔽：onnxruntime 对着不存在的编号注册 CUDA 会**静默失败**，会话退回
        CPU-only，而我们只能看到"后端没注册上"，于是报成"缺少运行库"并把 CUDA 整个记成不可用——
        用户按提示去重装 onnxruntime 当然修不好，而且把编号改回来也不管用了。
        """
        if not self._resolve_providers()[1]:           # 这次根本不用显卡：没什么要检查的
            return
        n, device = cuda_device_count(), int(self.get("device_id"))
        if n > 0 and device >= n:
            raise NodeError(f"显卡编号 {device} 不存在：{device_range_text()}。"
                            f"把「显卡编号」改回这个范围即可"
                            + ("（多卡机器上注意 CUDA_VISIBLE_DEVICES 会重排编号）" if n > 1 else ""))

    def _session_owner(self, on_gpu: bool) -> str:
        """推理会话（权重）的归属：空字符串＝全软件共用一份。

        CPU 上共享永远更划算：权重只占一份内存，而共用会话并不会让推理互相阻塞
        （onnxruntime 的 Run 本身线程安全），限制并行度的是核心数而不是会话。
        GPU 上则跟着权重共享组走：填了同一个组名的节点共用一份权重（省显存，实测代价 0~6%），
        没填组名的节点各加载一份，才有机会用各自的 CUDA 流并行，代价是显存成倍。
        """
        scope = str(self.get("session_scope"))
        if scope == "shared":
            return ""
        if scope == "exclusive":
            return self._weight_owner()
        return self._weight_owner() if on_gpu else ""

    def _session_key(self, path: str) -> tuple:
        providers, on_gpu = self._resolve_providers()
        device = int(self.get("device_id")) if on_gpu else -1
        return (path, os.path.getmtime(path), str(self.get("provider")), device, self._session_owner(on_gpu))

    def _ensure_runner(self) -> _Runner:
        path = paths.resolve(self.get("model_path"))
        if not path:
            raise NodeError("未设置模型文件")
        if not os.path.isfile(path):
            raise NodeError(f"模型文件不存在：{path}")
        self._check_device()                  # 编号不对就先报出来，别等会话悄悄退回 CPU
        skey = self._session_key(path)
        if skey[-1] and skey == self._failed_exclusive:
            skey = skey[:-1] + ("",)          # 这套配置上次独占就失败了，直接用共享的，别每次运行都重试
        try:
            holder = _get_or_create_session(skey, lambda: self._create_session(path))
        except Exception as e:
            if not skey[-1]:
                raise
            # 独占一份权重失败，多半是显存不够：退回共享会话，宁可慢一点也不要整条流程挂掉
            log.warning("%s：按独占方式加载模型失败（%s），改为与其它节点共用同一份权重", self.name, e)
            self._failed_exclusive = skey
            skey = skey[:-1] + ("",)
            holder = _get_or_create_session(skey, lambda: self._create_session(path))
        self.adopt_model_spec(holder.spec)      # 模型把输入形状写死时，按它修正预处理参数
        self._warm_up(holder)
        key = skey + self._preprocess_key()
        if self._runner_key == key and self._runner is not None:
            return self._runner
        self._release_runner()
        # 只在配置变化、真正要建执行器时提示一次，不在每次运行时刷屏
        if int(self.get("max_batch")) > 1 and not holder.spec.get("dynamic_batch", True):
            log.warning("%s：模型的批次维固定，无法合批，批上限设置不会生效（输入形状 %s）；"
                        "要用上合批需要把模型导出成批次维动态的", self.name, describe_shape(holder.spec["shape"]))
        try:
            self._runner = _acquire_runner(key, lambda: _Runner(
                skey, holder, int(self.get("max_batch")), self._wait_s(),
                name=os.path.basename(path)))
        except Exception:
            _drop_session(skey)
            raise
        self._runner_key = key
        return self._runner

    def adopt_model_spec(self, spec: dict) -> list[str]:
        """模型固定了输入形状时按它修正参数，并返回改动说明。

        形状写死的情况下任何别的取值都会被 onnxruntime 直接拒绝，所以这里的修正不存在歧义；
        形状是动态的则完全听节点参数的。
        """
        changed: list[str] = []
        for name, want, label in (("height", spec.get("height"), "高度"), ("width", spec.get("width"), "宽度")):
            if want and int(self.get(name)) != int(want):
                self.set(name, int(want))
                changed.append(f"{label}→{want}")
        if spec.get("layout") and self.get("layout") != spec["layout"]:
            self.set("layout", spec["layout"])
            changed.append(f"张量布局→{spec['layout']}")
        ch = spec.get("channels")
        if ch == 1 and self.get("color") != "gray":
            self.set("color", "gray")
            changed.append("颜色→gray")
        elif ch in (3, 4) and self.get("color") == "gray":
            self.set("color", "rgb")
            changed.append("颜色→rgb")
        if changed:
            log.info("%s：模型输入为 %s，已自动调整 %s", self.name, describe_shape(spec["shape"]), "，".join(changed))
        return changed

    def _create_session(self, path: str) -> _SharedSession:
        # 注意：get_available_providers() 列的是编译进包里的后端，不代表运行时真能加载。
        # 装了 GPU 版但缺 CUDA 运行库时，CUDA 后端会加载失败并静默回退到 CPU，
        # 所以失败过的后端记在 _FAILED_PROVIDERS 里不再重试，并把实际用的后端报出来。
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover
            raise NodeError("未安装推理运行时。CPU 用 pip install -e \".[cpu]\"，"
                            "显卡用 pip install -e \".[gpu]\"（两者互斥，只装一个）") from e
        providers, on_gpu = self._resolve_providers()
        if any(p in _GPU_PROVIDERS for p in providers):
            _preload_gpu_runtime(ort)                  # 先把 CUDA/cuDNN 拉进来，否则 GPU 后端会加载失败
        device = int(self.get("device_id"))
        # 显卡编号通过 provider 选项传给 CUDA / TensorRT；CPU 后端没有这个概念
        request = [(p, {"device_id": device}) if p in _GPU_PROVIDERS else p for p in providers]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        try:
            session = ort.InferenceSession(path, so, providers=request)
        except Exception as e:
            raise NodeError(f"加载模型失败：{os.path.basename(path)}：{e}") from e
        active = list(session.get_providers())
        for p in providers:
            if p != "CPUExecutionProvider" and p not in active:
                _FAILED_PROVIDERS.add((p, device))     # 只记这一块卡，换卡还会再试
                why = _why_provider_failed(ort, p)
                # Windows 的加载错误里不一定带库名，所以提示按后端给，不靠关键字猜
                if p == "TensorrtExecutionProvider":
                    hint = "；缺 TensorRT 本体，只想用显卡的话把推理后端改成 cuda 或 auto"
                elif not why:
                    # 动态库本身加载得上，却没注册成功：和运行库无关，多半是这块卡用不了
                    hint = (f"；运行库是好的，问题在显卡本身——{self._device_hint(device)}"
                            f"。换一块卡或把「显卡编号」改对再试")
                elif frozen():
                    hint = "；安装时没勾「GPU 推理支持」组件，重新运行安装程序勾上即可"
                elif "cudnn" in why:
                    hint = "；缺 cuDNN，可装 pip install nvidia-cudnn-cu12"
                else:
                    hint = "；缺 CUDA 运行库，pip install -e \".[gpu]\" 会把它们一起装上"
                log.warning("推理后端 %s（%d 号卡）无法加载（%s），本次运行不再用这块卡试它%s",
                            p, device, why or "onnxruntime 没报原因，只写到了 stderr", hint)
        prov = str(self.get("provider"))
        where = active[0] if active else "?"
        if active and active[0] in _GPU_PROVIDERS:
            where = f"{active[0]}（{device} 号卡）"
        if prov != "auto" and _PROVIDER_NAMES[prov] not in active:
            want = _PROVIDER_NAMES[prov]
            if want not in ort.get_available_providers():
                # 根本没编译进这个 onnxruntime 包里——装的多半是 CPU 版
                reason = "当前安装的 onnxruntime 里没有这个后端"
                fix = _PROVIDER_FIX.get(want, "")
            elif want in _GPU_PROVIDERS and not _why_provider_failed(ort, want):
                # 运行库都加载得上，所以不是装歪了：按本机的显卡情况说原因，别让人去重装
                reason = f"运行库正常，但 {device} 号卡用不了——{self._device_hint(device)}"
                fix = "先把「显卡编号」对上（0 号卡一定存在的话就填 0），再用 cvflow gpu 看本机有几块卡"
            else:
                reason = "这个后端在本机加载失败（缺少对应的运行库）"
                fix = _PROVIDER_FIX.get(want, "")
            log.warning("%s：请求的推理后端 %s 不可用（%s），实际使用 %s。%s",
                        self.name, prov, reason, where, fix)
            _warn_if_both_wheels_installed()
        else:
            log.info("%s：模型 %s 使用推理后端 %s", self.name, os.path.basename(path), where)
        return _SharedSession(session, read_input_spec(session), active)

    @staticmethod
    def _device_hint(device: int) -> str:
        """``device`` 这个编号在本机的处境，用在报错与提示里。"""
        n = cuda_device_count()
        if n < 0:
            return "问不出本机有几块 CUDA 显卡（驱动没装好？）"
        if n == 0:
            return "本机没有可见的 CUDA 显卡"
        if device >= n:
            return f"{device_range_text()}，{device} 号卡不存在"
        return f"{device_range_text()}，编号本身没问题（可能是显存不足或这块卡被别的程序占住）"

    def _release_runner(self) -> None:
        if self._runner_key is not None:
            _release_runner(self._runner_key)
        self._runner, self._runner_key = None, None

    def on_enabled_changed(self, enabled: bool) -> None:
        """禁用就把权重从显存/内存里放掉；重新启用时由界面触发预加载。"""
        if not enabled:
            self.unload()

    def unload(self) -> None:
        """释放本节点占用的推理资源。权重是共享的，只有没人再用时才真正被释放。"""
        self._release_runner()
        if self._preloaded_key is not None:
            stale, self._preloaded_key = self._preloaded_key, None
            _release_preloaded(stale)

    def preload(self) -> None:
        """把模型提前加载进内存/显存，让第一次运行不用再等几秒的加载时间。

        只预热共享的推理会话（真正重的那一步），不碰本节点的批处理器状态——
        界面是在后台线程调用这个方法的，而此刻流程可能正在运行，动 runner 会把正在用的执行器关掉。
        """
        path = paths.resolve(self.get("model_path"))
        if not path or not os.path.isfile(path) or not self.enabled:
            return                                    # 禁用的节点不占显存
        self._check_device()
        skey = self._session_key(path)
        if skey == self._preloaded_key:
            return                                    # 这套配置已经加载过了
        t0 = time.perf_counter()
        holder = _acquire_preloaded(skey, lambda: self._create_session(path))
        stale, self._preloaded_key = self._preloaded_key, skey
        if stale is not None and stale != skey:
            _release_preloaded(stale)                 # 换了模型/后端/显卡：上一份没人用就放掉
        if not self.enabled:                          # 加载过程中被禁用了：别把它留在显存里
            self.unload()
            return
        self._warm_up(holder)
        log.info("%s：模型 %s 已就绪（加载耗时 %.0f ms）",
                 self.name, os.path.basename(path), (time.perf_counter() - t0) * 1000)

    def _warm_up(self, holder: _SharedSession) -> None:
        """拿一张全黑的图按本节点的预处理空跑一次推理，结果不要。

        显卡上每个模型的第一次推理要多花一两秒（cuDNN 挑卷积算法、加载 CUDA 内核），之后每次
        只要十几毫秒。不在这里先跑掉，这一两秒就落在第一次运行上，几个模型一个接一个地等。
        每份会话只空跑一次；空跑失败（多半是节点的宽高和模型对不上）不报错，真正运行时会报。
        """
        if holder.warmed:
            return
        with holder.warm_lock:
            if holder.warmed:
                return
            t0 = time.perf_counter()
            try:
                w, h = int(self.get("width")), int(self.get("height"))
                blob, _meta = self._preprocess(Image(data=np.zeros((h, w, 3), np.uint8)))
                holder.session.run(None, {holder.spec["name"]: blob})
                _check_silent_cpu_fallback(holder)
            except Exception as e:                     # noqa: BLE001
                log.debug("%s：空跑一次推理没成功（%s），第一次运行时会照常推理", self.name, e)
            else:
                log.info("%s：已空跑一次推理（%.0f ms），第一次运行不用再等", self.name,
                         (time.perf_counter() - t0) * 1000)
            holder.warmed = True

    def setup(self, ctx=None):
        if self.get("model_path"):
            self._ensure_runner()

    def teardown(self):
        self.unload()

    @property
    def supports_batching(self) -> bool:
        return self._runner is not None and self._runner.dynamic_batch

    # ---- 预处理 ----
    def _to_canvas(self, img: Image):
        """缩放或等比填充到网络输入尺寸，返回 uint8 画布（彩色保持 BGR）与还原坐标用的元信息。"""
        w, h = int(self.get("width")), int(self.get("height"))
        data = as_gray(img) if self.get("color") == "gray" else as_bgr(img)
        meta = {"scale": 1.0, "pad": (0, 0), "orig": (img.width, img.height)}
        if self.get("letterbox"):
            r = min(w / img.width, h / img.height)
            nw, nh = int(round(img.width * r)), int(round(img.height * r))
            resized = cv2.resize(data, (nw, nh))
            canvas = np.full((h, w) + (() if resized.ndim == 2 else (resized.shape[2],)), 114, dtype=np.uint8)
            dx, dy = (w - nw) // 2, (h - nh) // 2
            canvas[dy:dy + nh, dx:dx + nw] = resized
            meta["scale"], meta["pad"] = r, (dx, dy)
            return canvas, meta
        meta["scale"] = (w / img.width, h / img.height)
        return cv2.resize(data, (w, h)), meta

    def _norm_params(self, channels: int):
        scale = float(self.get("scale"))
        mean = np.array(parse_floats(self.get("mean"), channels, 0.0), dtype=np.float32)
        std = np.array(parse_floats(self.get("std"), channels, 1.0), dtype=np.float32)
        return scale, mean, std

    def _preprocess(self, img: Image):
        canvas, meta = self._to_canvas(img)
        c = 1 if canvas.ndim == 2 else canvas.shape[2]
        scale, mean, std = self._norm_params(c)
        w, h = int(self.get("width")), int(self.get("height"))
        rgb = self.get("color") == "rgb"
        # 快速路径：OpenCV 把缩放、减均值、乘系数、通道交换、转 NCHW 合成一次 C++ 调用，
        # 全程释放 GIL，多路输入并行预处理时比逐步的 numpy 运算快近一个数量级。
        # 它的 scalefactor 只能是标量，所以要求各通道 std 相同。
        if self.get("layout") == "NCHW" and scale != 0 and np.all(std == std[0]) and std[0] != 0:
            alpha = float(scale / std[0])
            mean_cv = tuple(float(v) for v in (mean / scale))      # OpenCV 先减均值再乘系数，均值是原始像素量纲
            blob = cv2.dnn.blobFromImage(canvas, alpha, (w, h), mean_cv if c > 1 else float(mean_cv[0]),
                                         swapRB=rgb, crop=False)
            return blob, meta
        # 通用路径：NHWC 布局或各通道 std 不同
        if rgb and canvas.ndim == 3:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        if canvas.ndim == 2:
            canvas = canvas[:, :, None]
        alpha = (scale / std).astype(np.float32)
        beta = (-mean / std).astype(np.float32)
        x = canvas.astype(np.float32)
        if np.all(alpha == alpha[0]) and not beta.any():
            if alpha[0] != 1.0:
                x *= float(alpha[0])
        else:
            x *= alpha
            x += beta
        if self.get("layout") == "NCHW":
            x = x.transpose(2, 0, 1)
        return np.ascontiguousarray(x[None]), meta

    # ---- 批量推理 ----
    def _gather_images(self, inputs: dict) -> list:
        imgs = []
        for i in range(self.input_count):
            v = inputs.get(_input_port_name(i))
            if v is None:
                imgs.append(None)
            else:
                imgs.append(require_image(v, _input_port_name(i)))
        if all(im is None for im in imgs):
            raise NodeError("没有任何已连接的输入图像")
        return imgs

    def _infer_batch(self, images: list) -> tuple[dict, float, int, bool]:
        """对所有非空图像做一次批量推理。

        返回 ``(整批的结果, 耗时毫秒, 实际批大小, 本次提交是否负责带结果往下游)``。
        「整批的结果」是 ``{输入序号: (原始输出, meta, 原图)}``——异步到达时这一批里会有别的
        支路提交的帧，所以条目要自带 meta 和原图，否则领队无法替它们解码。
        """
        runner = self._ensure_runner()
        order = [i for i, im in enumerate(images) if im is not None]
        token = object()                               # 本次提交的身份，一条支路运行一个
        if len(order) == 1:
            blob, meta = self._preprocess(images[order[0]])
            items = [_Item(blob, 0, order[0], token, meta, images[order[0]])]
        else:
            # 并行预处理，并直接写进同一块连续缓冲：拷贝也在并行区完成，
            # 之后整批推理不必再汇集一次。
            pool = _preprocess_pool()
            done = list(pool.map(lambda i: self._preprocess(images[i]), order))
            buf = np.empty((len(order),) + done[0][0].shape[1:], dtype=done[0][0].dtype)
            list(pool.map(lambda k: buf.__setitem__(k, done[k][0][0]), range(len(order))))
            items = [_Item(buf, k, i, token, done[k][1], images[i]) for k, i in enumerate(order)]
        t0 = time.perf_counter()
        results = runner.executor.submit(items, timeout=_SUBMIT_TIMEOUT_S)
        ms = (time.perf_counter() - t0) * 1000
        batch = results[0]
        return batch.merged, ms, batch.size, batch.carrier is token

    def _empty_result(self) -> dict:
        """未连接的输入对应的输出，全部为 None，保持端口语义稳定。"""
        return {base: None for base, _ in self.per_input_outputs}

    def process(self, ctx, inputs):
        images = self._gather_images(inputs)
        merged, ms, batch, carried = self._infer_batch(images)
        if not carried:
            # 异步到达：这一帧已经并进别人的批次里推理完了，由那一路继续往下游跑。
            # 这里跳过，下游就不会被同一批重复执行一遍。
            return {"__skip__": f"已汇入本批（{batch} 张），由先到的那一路继续"}
        result: dict = {"infer_ms": ms, "batch_size": batch}
        for i in range(self.input_count):
            if i in merged:
                raw, meta, img = merged[i]
                # 每一路的叠加层都画出来并标记来源，图像窗口按当前查看的输入过滤
                with ctx.overlay_group(_input_port_name(i)):
                    one = self.decode(ctx, raw, meta, img)
            else:
                one = self._empty_result()
            for base, _ in self.per_input_outputs:
                result[_output_port_name(base, i)] = one.get(base)
        return result

    def decode(self, ctx, outs: list, meta: dict, img: Image) -> dict:
        """把一路的原始输出转成该路的输出字典，子类实现。"""
        raise NotImplementedError


@register
class OnnxInference(_OnnxBase):
    type_id = "dl.onnx"
    category = "Deep Learning"
    label = "ONNX Inference"
    description = "运行任意 ONNX 模型，输出原始张量。"
    color = _COLOR
    per_input_outputs = [("outputs", DataType.LIST), ("output0", DataType.TENSOR)]
    inputs, outputs = Node.inputs, Node.outputs      # 占位，下面用 build_ports 覆盖

    def decode(self, ctx, outs, meta, img):
        return {"outputs": outs, "output0": outs[0]}


@register
class OnnxClassifier(_OnnxBase):
    type_id = "dl.onnx_classifier"
    category = "Deep Learning"
    label = "ONNX Classifier"
    description = "图像分类：对第一个输出做 softmax，标签取自文本文件。"
    color = _COLOR
    per_input_outputs = [("class_id", DataType.INT), ("label", DataType.STRING),
                         ("score", DataType.FLOAT), ("probs", DataType.LIST)]
    params = _OnnxBase.params + [Param("labels_path", "", "file", filter="Text (*.txt)"),
                                 Param("softmax", True, "bool")]

    def decode(self, ctx, outs, meta, img):
        logits = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        if self.get("softmax"):
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
        else:
            probs = logits
        cid = int(probs.argmax())
        labels = _load_labels(self.get("labels_path"))
        label = labels[cid] if cid < len(labels) else str(cid)
        ctx.add_overlay(Overlay.text(8, 20, f"{label} {float(probs[cid]):.3f}", "#ffff00"))
        return {"class_id": cid, "label": label, "score": float(probs[cid]), "probs": probs.tolist()}


@register
class OnnxDetector(_OnnxBase):
    type_id = "dl.onnx_detector"
    category = "Deep Learning"
    label = "ONNX Detector (YOLO)"
    description = "YOLOv5/v8/v11 检测：解码 [1,84,N] 或 [1,N,85] 输出并做 NMS。"
    color = _COLOR
    per_input_outputs = [("detections", DataType.LIST), ("count", DataType.INT),
                         ("boxes", DataType.LIST), ("best_label", DataType.STRING)]
    params = [p if p.name not in ("width", "height", "letterbox") else
              Param(p.name, {"width": 640, "height": 640, "letterbox": True}[p.name], p.kind, min=p.min, max=p.max,
                    description=p.description, advanced=p.advanced)
              for p in _OnnxBase.params] + [
        Param("labels_path", "", "file", filter="Text (*.txt)"),
        Param("conf", 0.25, "float", min=0, max=1, step=0.01), Param("iou", 0.45, "float", min=0, max=1, step=0.01)]

    def decode(self, ctx, outs, meta, img):
        pred = np.asarray(outs[0], dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            raise NodeError(
                f"无法解析检测输出：期望 [批, 属性, 候选框] 或 [批, 候选框, 属性] 的张量，"
                f"实际是 {describe_shape(list(np.shape(outs[0])))}。"
                f"该模型可能不是 YOLO 系列的检测模型；可以改用 ONNX 推理节点，再接 Python 脚本节点自行后处理。")
        # 属性维（4 个框坐标 + 类别分数）至少 5 个；v8 布局为 [84, N]，v5 为 [N, 85]
        if pred.shape[1] < 5 or (pred.shape[0] >= 5 and pred.shape[0] < pred.shape[1]):
            pred = pred.T
        if pred.shape[1] < 5:
            raise NodeError(
                f"无法解析检测输出：每个候选框至少要有 4 个坐标加 1 个类别分数，"
                f"实际只有 {pred.shape[1]} 个属性（输出形状 {describe_shape(list(np.shape(outs[0])))}）。")
        if pred.shape[1] > 5 and pred.shape[1] - 5 >= 1 and self._looks_v5(pred):
            obj = pred[:, 4:5]
            cls_scores = pred[:, 5:] * obj
        else:
            cls_scores = pred[:, 4:]
        cls_ids = cls_scores.argmax(1)
        scores = cls_scores.max(1)
        keep = scores >= float(self.get("conf"))
        boxes_xywh, scores, cls_ids = pred[keep, :4], scores[keep], cls_ids[keep]
        if self.get("letterbox"):
            r, (dx, dy) = meta["scale"], meta["pad"]
            sx = sy = 1.0 / r
            ox, oy = dx, dy
        else:
            sx, sy = 1.0 / meta["scale"][0], 1.0 / meta["scale"][1]
            ox = oy = 0
        rects = []
        for (cx, cy, w, h) in boxes_xywh:
            x0 = (cx - w / 2 - ox) * sx
            y0 = (cy - h / 2 - oy) * sy
            rects.append([int(x0), int(y0), int(w * sx), int(h * sy)])
        idx = cv2.dnn.NMSBoxes(rects, scores.tolist(), float(self.get("conf")), float(self.get("iou"))) if rects else []
        idx = np.asarray(idx).reshape(-1)
        labels = _load_labels(self.get("labels_path"))
        # 送进来的图若是上游按固定 ROI 裁出来的小图：框画在小图上（和面板显示对得齐），
        # 输出的坐标加上裁剪原点换回**原始帧**——给下游 / PLC 的始终是原始帧坐标
        fx, fy = img.origin
        dets = []
        for i in idx:
            x, y, w, h = rects[i]
            cid = int(cls_ids[i])
            name = labels[cid] if cid < len(labels) else str(cid)
            dets.append({"x": x + fx, "y": y + fy, "w": w, "h": h, "score": float(scores[i]), "class_id": cid, "label": name})
            ctx.add_overlay(Overlay.rect(Rect(x, y, w, h), "#00ff00", f"{name} {scores[i]:.2f}"))
        dets.sort(key=lambda d: -d["score"])
        return {"detections": dets, "count": len(dets),
                "boxes": [Rect(d["x"], d["y"], d["w"], d["h"]) for d in dets],
                "best_label": dets[0]["label"] if dets else ""}

    @staticmethod
    def _looks_v5(pred: np.ndarray) -> bool:
        # v5: column 4 is objectness in [0,1] and there are 85 columns for COCO; v8 has 84 (no objectness).
        return pred.shape[1] in (85, 6) or (pred.shape[1] > 6 and float(pred[:, 4].max()) <= 1.0 and float(pred[:, 5:].max()) <= 1.0 and pred.shape[1] % 2 == 1)


for _cls in (OnnxInference, OnnxClassifier, OnnxDetector):
    _cls.inputs, _cls.outputs = _cls.build_ports(1)      # 类级端口用于节点库展示，实例按 input_count 重建


SCRIPT_MAX_PORTS = 16           # 脚本节点 in/out 端口的上限，再多节点图元就太长了

_SCRIPT_TEMPLATE = '''"""自定义节点代码。可用对象：np, cv2, Image, Overlay, Rect, Point, Line, Circle。
调试：print(...) 和 log.info / log.warning / log.error(...) 的输出都在日志面板里，带节点名。

模块顶层的代码和 setup(state)（可选）：进入运行模式、手动运行一次、试运行、应用代码后执行一次，
   运行模式下的连续触发不重复执行。标定文件之类在这里读；顶层的全局变量会重置，要留住的数据放 state。
def process(ctx, inputs, params, state) -> dict: 每张图执行一次。
   inputs: {"image": Image|None, "in1".."inN": 任意，未连接为 None}
   返回 {"image": Image, "out1".."outM": 任意}，没返回的输出为 None
   N、M 在参数面板的"输入个数""输出个数"里调。
"""
def process(ctx, inputs, params, state):
    img = inputs["image"]
    if img is None:
        return {}
    gray = img.data if img.is_gray else cv2.cvtColor(img.data, cv2.COLOR_BGR2GRAY)
    state["runs"] = state.get("runs", 0) + 1
    ctx.add_overlay(Overlay.text(8, 20, f"script run {state['runs']}", "#ffff00"))
    return {"image": img.derive(gray), "out1": float(gray.mean()), "out2": state["runs"]}
'''


_script_log = logging.getLogger("cvflow.script")


class ScriptErrorInfo(NamedTuple):
    lineno: int | None
    message: str
    source: str                        # 出错时跑的是哪一版代码：编辑区里的代码改过了，行号就对不上了


class ScriptError(NodeError):
    """脚本代码出错。消息是一行带行号的摘要，``details`` 是只含脚本自身代码的堆栈（引擎记日志时附上）。"""

    def __init__(self, message: str, lineno: int | None = None, details: str = "") -> None:
        super().__init__(message)
        self.lineno = lineno
        self.details = details

    @classmethod
    def from_exception(cls, e: BaseException, filename: str) -> "ScriptError | None":
        head = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        if isinstance(e, SyntaxError) and e.filename == filename:
            text = (e.text or "").rstrip("\n")
            where = f"第 {e.lineno} 行"
            msg = f"{where} 语法错误：{e.msg}" + (f"　→　{text.strip()}" if text.strip() else "")
            details = ["脚本语法错误：", f"  {where}", f"    {text}"]
            if e.offset and text:
                details.append("    " + " " * (e.offset - 1) + "^")
            details.append(f"{type(e).__name__}: {e.msg}")
            return cls(msg, e.lineno, "\n".join(details))
        frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == filename]
        if not frames:
            return None
        last = frames[-1]
        where = f"第 {last.lineno} 行" + ("" if last.name == "<module>" else f" {last.name}()")
        msg = f"{where}：{head}" + (f"　→　{last.line.strip()}" if last.line else "")
        details = ["脚本堆栈（只列脚本自己的代码，最后一行是出错的地方）："]
        for f in frames:
            details.append(f"  第 {f.lineno} 行，{'模块顶层' if f.name == '<module>' else f.name + '()'}")
            if f.line:
                details.append(f"    {f.line.strip()}")
        details.append(head)
        return cls(msg, last.lineno, "\n".join(details))


class _ScriptLog:
    """脚本里可用的 ``log``：``log.info("x=%s", x)``，输出进日志面板，前面带节点名。"""

    def __init__(self, node: Node) -> None:
        self._node = node

    def _log(self, level: int, msg, *args) -> None:
        text = str(msg) % args if args else str(msg)
        _script_log.log(level, "[%s] %s", self._node.name, text)

    def debug(self, msg, *args) -> None:
        self._log(logging.DEBUG, msg, *args)

    def info(self, msg, *args) -> None:
        self._log(logging.INFO, msg, *args)

    def warning(self, msg, *args) -> None:
        self._log(logging.WARNING, msg, *args)

    def error(self, msg, *args) -> None:
        self._log(logging.ERROR, msg, *args)


@register
class PythonScript(Node):
    type_id = "script.python"
    category = "Script"
    label = "Python Script"
    color = "#ef6c00"
    inputs, outputs = Node.inputs, Node.outputs      # 占位，类定义之后用 build_ports 覆盖
    params = [Param("input_count", 4, "int", min=0, max=SCRIPT_MAX_PORTS, label="输入个数",
                    description="除 image 外的输入个数，端口名 in1、in2……，可以接任意类型。调小时，多出端口上的连线会断开"),
              Param("output_count", 4, "int", min=0, max=SCRIPT_MAX_PORTS, label="输出个数",
                    description="除 image 外的输出个数，端口名 out1、out2……。调小时，多出端口上的连线会断开"),
              Param("code", _SCRIPT_TEMPLATE, "code")]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._ns: dict | None = None
        self._compiled_src = None
        self._stale = False                              # 要求重新加载（见 reload）
        self._ns_lock = threading.Lock()                 # 几条支路可能同时跑到这个节点
        self._warned_extra: frozenset[str] = frozenset()
        #: 最近一次出错的位置（成功运行一次就清掉）。脚本编辑区用它标红出错行
        self.script_error: ScriptErrorInfo | None = None
        self._rebuild_ports()

    # ---- 动态端口 ----
    @staticmethod
    def build_ports(n_in: int, n_out: int) -> tuple[list[Port], list[Port]]:
        n_in = max(0, min(SCRIPT_MAX_PORTS, int(n_in)))
        n_out = max(0, min(SCRIPT_MAX_PORTS, int(n_out)))
        ins = [Port("image", DataType.IMAGE, optional=True)]
        ins += [Port(f"in{i}", DataType.ANY, optional=True) for i in range(1, n_in + 1)]
        outs = [Port("image", DataType.IMAGE)]
        outs += [Port(f"out{i}", DataType.ANY) for i in range(1, n_out + 1)]
        return ins, outs

    def _rebuild_ports(self) -> None:
        self.inputs, self.outputs = self.build_ports(self.get("input_count", 4), self.get("output_count", 4))

    # ---- 编译与执行 ----
    @property
    def script_filename(self) -> str:
        """堆栈里脚本的"文件名"。带节点 id，两个同名节点的报错也分得清。"""
        return f"<script:{self.id}>"

    def _namespace(self) -> dict:
        """脚本的全局变量表。代码改过、或者要求重新加载时，把模块顶层和 ``setup(state)`` 再执行一遍。"""
        with self._ns_lock:
            return self._load_namespace()

    def _load_namespace(self) -> dict:
        src = self.get("code")
        if self._stale or self._compiled_src != src:
            # 先清标记再执行：执行到一半又要求重新加载的，下一次还会再来；执行失败的下一次也会重试
            self._stale, self._compiled_src = False, None
            from ..core.types import Circle, Line, Point
            fname = self.script_filename
            # 登记进 linecache：堆栈里才显示得出出错的那一行源码（mtime=None，checkcache 不会清掉它）
            linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
            ns = {"np": np, "cv2": cv2, "Image": Image, "Overlay": Overlay, "Rect": Rect,
                  "Point": Point, "Line": Line, "Circle": Circle, "NodeError": NodeError,
                  "print": self._print, "log": _ScriptLog(self), "__name__": f"script_{self.id}"}
            try:
                exec(compile(src, fname, "exec"), ns)
                if "process" not in ns or not callable(ns["process"]):
                    raise NodeError("脚本必须定义 process(ctx, inputs, params, state)")
                if callable(ns.get("setup")):
                    ns["setup"](self.state)
            except Exception as e:
                self._raise_script_error(e, src)
            self._ns, self._compiled_src = ns, src
        return self._ns

    def _print(self, *args, sep=" ", end="\n", file=None, flush=False):
        """脚本里的 print：进日志面板（打包后的界面没有控制台，标准输出等于丢掉）。"""
        if file is not None and file not in (sys.stdout, sys.stderr):
            builtins.print(*args, sep=sep, end=end, file=file, flush=flush)   # 写文件之类照常
            return
        text = (" " if sep is None else sep).join(str(a) for a in args)
        _script_log.log(logging.WARNING if file is sys.stderr else logging.INFO, "[%s] %s", self.name, text)

    def _raise_script_error(self, e: Exception, src: str):
        """把脚本里的异常换成带行号的 ScriptError 抛出；记下出错行，脚本编辑区据此标红。"""
        if isinstance(e, NodeError) and not isinstance(e, ScriptError):
            self.script_error = None
            raise e                            # 脚本自己 raise NodeError("…")：那是写给操作员看的，原样给
        err = ScriptError.from_exception(e, self.script_filename)
        if err is None:                        # 出错位置不在脚本里（比如 process 的参数签名不对）
            self.script_error = None
            raise e
        self.script_error = ScriptErrorInfo(err.lineno, str(err), src)
        raise err from None                    # 摘要和脚本堆栈已经说清楚了，不再挂一层框架内部的起因

    def on_param_changed(self, name, value):
        if name == "code":
            self._stale = True
            self.script_error = None
        elif name in ("input_count", "output_count"):
            self._rebuild_ports()

    def reload(self):
        self._stale = True

    def setup(self, ctx=None):
        self._namespace()

    def process(self, ctx, inputs):
        ns = self._namespace()
        try:
            out = ns["process"](ctx, inputs, dict(self.values), self.state)
        except Exception as e:
            self._raise_script_error(e, self._compiled_src or "")
        self.script_error = None
        if isinstance(out, dict):
            # 脚本返回了没有对应端口的键（多半是输出个数调小了）：下游拿不到，提醒一次
            declared = {p.name for p in self.outputs} | {"__skip__"}
            extra = frozenset(k for k in out if k not in declared)
            if extra and extra != self._warned_extra:
                log.warning("脚本节点 %s 返回了没有对应输出端口的键 %s，下游拿不到；"
                            "需要的话把\"输出个数\"调大", self.name, ", ".join(sorted(extra)))
            self._warned_extra = extra
        return out or {}


PythonScript.inputs, PythonScript.outputs = PythonScript.build_ports(4, 4)   # 类级端口用于节点库展示
