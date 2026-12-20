"""Node model: ports, parameter descriptors and the Node base class.

A node is the unit of work in a flow. Subclasses declare their interface with
class attributes and implement ``process``::

    @register
    class Threshold(Node):
        type_id = "preprocess.threshold"
        category = "Preprocess"
        label = "Threshold"
        inputs = [Port("image", DataType.IMAGE)]
        outputs = [Port("image", DataType.IMAGE)]
        params = [Param("thresh", 128, "int", min=0, max=255)]

        def process(self, ctx, inputs):
            ...
            return {"image": out_img}

Anything a user can write in Python (an ONNX model, a PyTorch network, a
reinforcement-learning agent) fits this interface, which is what makes the
platform open: algorithms are plugins, not a fixed operator catalogue.
"""
from __future__ import annotations

import copy
import enum
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .types import DataType, Rect, to_jsonable

if TYPE_CHECKING:  # pragma: no cover
    from .engine import RunContext


class NodeStatus(str, enum.Enum):
    IDLE = "idle"
    RUNNING = "running"
    OK = "ok"
    NG = "ng"
    ERROR = "error"
    SKIPPED = "skipped"


class NodeError(Exception):
    """Raise from ``process`` for a clean, user-facing failure message."""


#: "触发"节点往下游连的端口名。接到采集节点的同名输入上，就声明了"这一路由谁触发"。
#: 节点、流程图切分、通信的触发动作三处都按这个名字找端口，所以只在这里写一次。
TRIGGER_PORT = "trigger"


@dataclass
class Port:
    name: str
    dtype: DataType = DataType.ANY
    label: str = ""
    optional: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.name
        if not isinstance(self.dtype, DataType):
            self.dtype = DataType(self.dtype)


PARAM_KINDS = ("int", "float", "bool", "string", "enum", "choice", "file", "dir", "rect", "code",
               "color", "list", "json")


@dataclass
class Param:
    """Declarative parameter description; the UI builds editors from these."""

    name: str
    default: Any = None
    kind: str = "float"
    label: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list = field(default_factory=list)
    description: str = ""
    advanced: bool = False
    filter: str = ""  # file-dialog filter for kind == "file"
    #: kind == "rect" 时，框的尺寸由另外两个 int 参数决定，写成 ``"宽参数名,高参数名"``。
    #: 界面上这种框只能拖位置、不能拉大小——尺寸是喂给模型的张量尺寸，随手拖出来的尺寸就是事故。
    locked_size: str = ""
    #: 只在另一个参数取到某些值时才显示，写成 ``"参数名=值1|值2"``（或 ``"参数名!=值1|值2"``）。
    #: 相机节点就靠它收口：选了"文件夹模拟"就不该看见 GenTL 驱动和厂商 SDK 目录，
    #: 选了海康也不该看见迈德威视的参数组——参数表是全的，面板上只露出当下用得上的那些。
    #: 只影响显示，不影响取值：藏起来的参数照样有默认值，节点代码照常读。
    visible_if: str = ""
    #: kind == "choice" 时的候选来源名（见 ``cvflow.ui.param_options``）。
    #: 候选是**运行时才知道**的——配了哪些通信设备、哪些数据点、哪些流程——所以不能像 enum
    #: 那样写死在 choices 里。界面渲染成可编辑下拉框：能从列表里挑，也能手填（配置顺序不限）。
    options: str = ""

    def __post_init__(self) -> None:
        if self.kind not in PARAM_KINDS:
            raise ValueError(f"参数 {self.name!r}：未知类型 {self.kind!r}")
        if not self.label:
            self.label = self.name.replace("_", " ").title()
        if self.kind == "enum" and not self.choices:
            raise ValueError(f"参数 {self.name!r}：enum 类型需要 choices")
        if self.kind == "choice" and not self.options:
            raise ValueError(f"参数 {self.name!r}：choice 类型需要 options（候选来源名）")
        if self.visible_if and "=" not in self.visible_if:
            raise ValueError(f"参数 {self.name!r}：visible_if 要写成 '参数名=值1|值2'")
        if self.locked_size:
            if self.kind != "rect":
                raise ValueError(f"参数 {self.name!r}：locked_size 只能用在 rect 上")
            if len(self.locked_size.split(",")) != 2:
                raise ValueError(f"参数 {self.name!r}：locked_size 要写成 '宽参数名,高参数名'")
        self.default = self.coerce(self.default)

    def depends_on(self) -> str:
        """visible_if 盯着哪个参数；没写就是空。"""
        if not self.visible_if:
            return ""
        return self.visible_if.split("!=")[0].split("=")[0].strip()

    def is_visible(self, values: dict[str, Any]) -> bool:
        """按 visible_if 判断这个参数在当前取值下该不该露面。"""
        if not self.visible_if:
            return True
        negate = "!=" in self.visible_if
        key, _, rhs = self.visible_if.partition("!=" if negate else "=")
        wanted = {v.strip() for v in rhs.split("|")}
        return (str(values.get(key.strip(), "")) in wanted) is not negate

    def coerce(self, value: Any) -> Any:
        """Convert and clamp ``value`` so stored parameters are always well typed."""
        k = self.kind
        if k == "int":
            v = int(round(float(value))) if value is not None else 0
            return self._clamp(v)
        if k == "float":
            v = float(value) if value is not None else 0.0
            return self._clamp(v)
        if k == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if k in ("string", "choice", "file", "dir", "code", "color"):
            # choice 存的就是普通字符串：列表只是候选，手填的值一样有效，老方案也照常读
            return "" if value is None else str(value)
        if k == "enum":
            return value if value in self.choices else self.choices[0]
        if k == "rect":
            if value is None:
                return None
            if isinstance(value, Rect):
                return value.to_dict()
            if isinstance(value, dict) and {"x", "y", "w", "h"} <= set(value):
                return {"x": float(value["x"]), "y": float(value["y"]), "w": float(value["w"]),
                        "h": float(value["h"]), "angle": float(value.get("angle", 0.0))}
            raise ValueError(f"参数 {self.name!r}：无效的矩形 {value!r}")
        if k == "list":
            return list(value) if value is not None else []
        if k == "json":
            return copy.deepcopy(value)
        return value

    def _clamp(self, v):
        if self.min is not None and v < self.min:
            v = type(v)(self.min)
        if self.max is not None and v > self.max:
            v = type(v)(self.max)
        return v

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "label": self.label, "default": self.default,
                "min": self.min, "max": self.max, "step": self.step, "choices": list(self.choices),
                "options": self.options, "locked_size": self.locked_size,
                "description": self.description, "advanced": self.advanced}


class Node:
    """Base class for all algorithm / IO nodes. See module docstring."""

    # ---- class-level interface declaration (override in subclasses) ----
    type_id: str = ""
    category: str = "Misc"
    label: str = ""
    description: str = ""
    inputs: list[Port] = []
    outputs: list[Port] = []
    params: list[Param] = []

    #: 旧参数名 → 现在的名字。方案文件里可能还存着旧名字，读进来时翻译过去。
    legacy_params: dict[str, str] = {}

    #: 能不能单独触发这一路（取一帧图、沿本路跑到深度学习节点汇合）。
    #: 置 True 的节点会在画布上带一个可点的触发图标，产线上同一个动作由 PLC 报文触发。
    triggerable: bool = False

    #: 是不是"路径入口"（触发节点）：把 ``TRIGGER_PORT`` 输出接到采集节点上，
    #: 它和它的下游就构成一条**独立的路**——被触发时只跑这一路，别的路不动。
    #: 通信面板的触发规则可以直接指定触发哪一个这样的节点。
    is_trigger_entry: bool = False
    color: str = "#4a6fa5"      # title colour hint for the editor
    is_judge: bool = False      # if True, a False "ok" output marks the node (and run) NG

    #: 这个节点要在同批就绪的节点里**最后**执行——它汇报的是本次运行的结论，
    #: 所以必须等判定与叠加层都齐了（存图、渲染、回传结果都属于这一类）。
    #: Output 分类默认就是这样，无需显式设置。
    runs_last: bool = False

    def __init__(self, node_id: str | None = None, name: str | None = None) -> None:
        self.id: str = node_id or uuid.uuid4().hex[:8]
        self.name: str = name or self.label or self.type_id
        self.values: dict[str, Any] = {p.name: copy.deepcopy(p.default) for p in self.params}
        self.enabled: bool = True
        self.position: list[float] = [0.0, 0.0]
        self.status: NodeStatus = NodeStatus.IDLE
        self.last_error: str = ""
        self.last_time_ms: float = 0.0
        # Persistent, per-node runtime state (model weights path, learning statistics,
        # frame counters ...). Saved with the solution when JSON-serialisable.
        self.state: dict[str, Any] = {}
        self._is_setup: bool = False

    # ---- parameters ----
    def param_def(self, name: str) -> Param:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"{self.type_id}：没有参数 {name!r}")

    def visible_params(self) -> list[Param]:
        """当前取值下该显示在参数面板上的参数（见 ``Param.visible_if``）。"""
        return [p for p in self.params if p.is_visible(self.values)]

    def params_watching(self, name: str) -> list[Param]:
        """有哪些参数的显示与否盯着 ``name``——改完它面板就得重建。"""
        return [p for p in self.params if p.depends_on() == name]

    def get(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)

    def set(self, name: str, value: Any) -> None:
        name = self.legacy_params.get(name, name)
        p = self.param_def(name)
        self.values[name] = p.coerce(value)
        self.on_param_changed(name, self.values[name])

    def update(self, values: dict[str, Any]) -> None:
        for k, v in values.items():
            k = self.legacy_params.get(k, k)
            if any(p.name == k for p in self.params):
                self.set(k, v)

    def rect(self, name: str) -> Rect | None:
        return Rect.from_dict(self.values.get(name))

    def on_param_changed(self, name: str, value: Any) -> None:  # noqa: B027
        """Hook for nodes that cache derived data (e.g. reload a template image)."""

    # ---- lifecycle ----
    def set_enabled(self, enabled: bool) -> None:
        """启用 / 禁用节点。禁用的节点在流程里会被跳过，顺带让它把占用的资源放掉。"""
        enabled = bool(enabled)
        if enabled == self.enabled:
            return
        self.enabled = enabled
        self.on_enabled_changed(enabled)

    def on_enabled_changed(self, enabled: bool) -> None:  # noqa: B027
        """可选钩子：节点被启用/禁用时调用。禁用时适合把重资源（模型权重、相机连接）放掉。"""

    def preload(self) -> None:  # noqa: B027
        """可选钩子：参数选好之后提前把重资源准备好（例如把模型加载进显存）。

        界面在用户改完参数、或打开方案之后会在后台线程调用它，目的是让第一次运行不用再等加载。
        所以实现必须能在后台线程里跑，并且在"已经准备好"时直接返回；失败就抛异常，由调用方记日志，
        真正运行时还会照常再试一次。
        """

    def reload(self) -> None:  # noqa: B027
        """可选钩子：之前一次性加载好的东西作废，下一次 ``setup`` / ``process`` 时重新加载。

        进入运行模式、手动运行一次、试运行之前会调用它（见 ``Engine.reload_nodes``），连续触发时不调用。
        只做个标记、不要在这里真正去加载：它在界面线程里被调用，那时节点也可能正在别的线程里执行。
        """

    def setup(self, ctx: "RunContext | None" = None) -> None:  # noqa: B027
        """Acquire resources (open camera, load model). Called once before running."""

    def teardown(self) -> None:  # noqa: B027
        """Release resources acquired in ``setup``."""

    def reset_state(self) -> None:
        self.state.clear()

    def process(self, ctx: "RunContext", inputs: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    # ---- introspection ----
    @classmethod
    def is_late(cls) -> bool:
        """是否属于"最后执行"的一类。见 ``runs_last``。"""
        return bool(cls.runs_last) or cls.category == "Output"

    @classmethod
    def input_port(cls, name: str) -> Port | None:
        return next((p for p in cls.inputs if p.name == name), None)

    @classmethod
    def output_port(cls, name: str) -> Port | None:
        return next((p for p in cls.outputs if p.name == name), None)

    def get_input_port(self, name: str) -> Port | None:
        return next((p for p in self.inputs if p.name == name), None)

    def get_output_port(self, name: str) -> Port | None:
        return next((p for p in self.outputs if p.name == name), None)

    @classmethod
    def describe(cls) -> dict:
        return {
            "type": cls.type_id, "category": cls.category, "label": cls.label,
            "description": cls.description,
            "inputs": [{"name": p.name, "dtype": p.dtype.value, "optional": p.optional} for p in cls.inputs],
            "outputs": [{"name": p.name, "dtype": p.dtype.value} for p in cls.outputs],
            "params": [p.to_dict() for p in cls.params],
        }

    # ---- serialisation ----
    def to_dict(self) -> dict:
        d = {
            "id": self.id, "type": self.type_id, "name": self.name, "enabled": self.enabled,
            "position": [float(self.position[0]), float(self.position[1])],
            "values": to_jsonable(self.values),
        }
        try:
            state = to_jsonable(self.state)
            if state:
                d["state"] = state
        except Exception:  # pragma: no cover - defensive
            pass
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        node = cls(node_id=d.get("id"), name=d.get("name"))
        node.enabled = bool(d.get("enabled", True))
        pos = d.get("position") or [0, 0]
        node.position = [float(pos[0]), float(pos[1])]
        for k, v in (d.get("values") or {}).items():
            try:
                node.set(k, v)
            except (KeyError, ValueError):
                pass  # tolerate parameters removed in newer node versions
        node.state = dict(d.get("state") or {})
        return node

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} id={self.id}>"
