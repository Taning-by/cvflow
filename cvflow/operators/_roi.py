"""固定 ROI 裁剪：「裁剪 ROI」节点的参数、裁法和坐标约定。

裁剪只在「裁剪 ROI」这一个节点上做：从图里裁出固定尺寸的一块，直接喂给深度学习节点。
尺寸定死了，换相机、换分辨率都不会悄悄改变送进网络的张量尺寸。

尺寸由 roi_w / roi_h 两个参数定，框只能拖位置（Param 的 locked_size）。每个工位一个位置，
标定一次填进去就不动了；位置可以在图像上拖，也可以直接把训练导出的 rois.json 里的数填进来。

采集节点（相机 / 图像文件 / 图像文件夹）以前自己也能裁，现在不带了；老方案里开着的，
读进来时改接成后面跟一个「裁剪 ROI」节点（见 ``split_source_roi``）。

坐标约定（全软件只有这一套，见 ``Image.origin``）：

* 裁出来的图在 ``meta["roi"] = [x, y, w, h]`` 里记着自己是**原始帧**的哪一块；连着裁两次会累加，
  始终相对最原始那帧。
* 节点画的叠加层用送进它那张图的坐标——面板上显示裁剪后的小图时，叠加层就落在小图上该在的地方。
* 节点输出的坐标（轨迹点、检测框、这里给出的 roi / offset）用原始帧坐标——PLC / 执行机构拿到的就是它。
"""
from __future__ import annotations

import logging

import numpy as np

from ..core import graph
from ..core.node import Node, NodeError, Param
from ..core.types import Image, Rect

log = logging.getLogger("cvflow.graph")

#: ROI 框在图上的颜色（橙色，和算法结果的绿 / 红分开）
ROI_COLOR = "#ffa500"


def roi_params(w: int = 628, h: int = 768) -> list[Param]:
    """固定 ROI 的一组参数：宽、高、位置。"""
    return [
        Param("roi_w", w, "int", min=8, max=20000, label="ROI 宽",
              description="要等于模型的输入宽度（sidecar json 里的 width）"),
        Param("roi_h", h, "int", min=8, max=20000, label="ROI 高",
              description="要等于模型的输入高度（sidecar json 里的 height）"),
        Param("roi", None, "rect", label="ROI 位置", locked_size="roi_w,roi_h",
              description="在图上拖框定位置，尺寸由上面的宽/高决定。不设则取画面中央"),
    ]


def fixed_roi_xy(node: Node, img: Image) -> tuple[int, int, int, int]:
    """按节点上的 ROI 宽/高和位置算出要裁的 (x, y, w, h)，在送进来这张图的坐标里。

    尺寸以参数为准、中心保持不动（改了宽/高框不用重摆）；还没摆过框就取正中，拖一下就定下来；
    框会被压回画面里（画面放得下的话）——出了画面就是在喂黑边。
    """
    w, h = int(node.get("roi_w")), int(node.get("roi_h"))
    if w <= 0 or h <= 0:
        raise NodeError("ROI 宽/高必须为正")
    r = node.rect("roi")
    if r is None or r.is_empty():
        x, y = (img.width - w) // 2, (img.height - h) // 2
    else:
        x, y = int(round(r.cx - w / 2)), int(round(r.cy - h / 2))
    x = min(max(0, x), max(0, img.width - w))
    y = min(max(0, y), max(0, img.height - h))
    return x, y, w, h


def crop_fixed(img: Image, x: int, y: int, w: int, h: int, ctx=None) -> tuple[Image, Rect]:
    """从 ``img`` 里裁出 (x, y, w, h) 这一块，输出尺寸**严格**等于 w×h。

    这是要送进网络的张量尺寸，差一个像素模型就得重导，所以框超出画面时补黑边，
    而不是像普通 ROI 那样取交集缩小。

    返回 (裁好的图, 这块图在原始帧里的矩形)。裁好的图的 ``meta["roi"]`` 记着同一个矩形，
    下游据此把坐标换算回原始帧；送进来的图若已经是裁过一次的，原点会累加上去。
    """
    if w <= 0 or h <= 0:
        raise NodeError("ROI 宽/高必须为正")
    data = img.data
    sx0, sy0 = max(0, x), max(0, y)
    sx1, sy1 = min(data.shape[1], x + w), min(data.shape[0], y + h)
    if sx1 <= sx0 or sy1 <= sy0:
        raise NodeError(f"ROI ({x},{y} {w}×{h}) 和图像（{img.width}×{img.height}）没有交集")
    out = np.zeros((h, w) + data.shape[2:], data.dtype)
    out[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = data[sy0:sy1, sx0:sx1]
    if (sx1 - sx0, sy1 - sy0) != (w, h) and ctx is not None:
        ctx.log(f"ROI ({x},{y} {w}×{h}) 超出图像 {img.width}×{img.height}，缺的部分补黑", "warning")
    ox, oy = img.origin
    rect = Rect(float(ox + x), float(oy + y), float(w), float(h))
    cropped = img.derive(out)
    cropped.meta["roi"] = [ox + x, oy + y, w, h]
    return cropped, rect


# ---------------------------------------------------------------- 老方案改接
#: 以前自己带「固定 ROI 裁剪」的采集节点
_OLD_CROPPING_SOURCES = ("source.image_file", "source.image_folder", "source.camera")
#: 画布上一列的间距（节点宽 184）
_COLUMN = 210.0


def split_source_roi(d: dict) -> dict:
    """老方案里采集节点上开着的「固定 ROI 裁剪」，改接成它后面跟一个「裁剪 ROI」节点。

    采集节点现在不裁了。老方案要是原样读进来，下游就会从"收到裁好的小图"悄悄变成"收到整张原图"，
    深度学习节点照样能跑出结果，只是全错。所以读的时候替它补上：新节点用原来的宽/高/位置，
    原来从采集节点 image / roi 口接出去的线都挪到新节点上——裁法是同一套，跑出来的图一模一样。

    采集节点右边的节点整体右移一列，给新节点腾地方。没开裁剪的采集节点不动。
    """
    nodes = [dict(n) for n in d.get("nodes") or []]
    olds = [n for n in nodes if n.get("type") in _OLD_CROPPING_SOURCES
            and (n.get("values") or {}).get("roi_enabled")]
    if not olds:
        return d
    links = [dict(l) for l in d.get("links") or []]

    def pos(n):
        p = n.get("position") or [0, 0]
        return float(p[0]), float(p[1])

    # 这些采集节点各占哪几列：x 相差不到半列的算同一列，记每一列最靠右的 x。
    # 明显在某一列右边的节点（隔着半列以上）才右移，和它们排在同一列的不动
    cols: list[list[float]] = []
    for x in sorted({pos(n)[0] for n in olds}):
        if cols and x - cols[-1][0] < _COLUMN / 2:
            cols[-1][1] = x
        else:
            cols.append([x, x])
    for n in nodes:
        x, y = pos(n)
        n["position"] = [x + _COLUMN * sum(1 for _, right in cols if x - right >= _COLUMN / 2), y]

    ids = {n.get("id") for n in nodes}
    for src in olds:
        vals = src.get("values") or {}
        cid = f"{src['id']}_roi"
        while cid in ids:
            cid += "_"
        ids.add(cid)
        x, y = pos(src)
        name = f"{src['name']} 裁剪" if src.get("name") else "裁剪 ROI"
        nodes.insert(nodes.index(src) + 1, {
            "id": cid, "type": "preprocess.crop", "name": name, "enabled": True,
            "position": [x + _COLUMN, y],
            "values": {"roi_w": vals.get("roi_w", 628), "roi_h": vals.get("roi_h", 768), "roi": vals.get("roi")}})
        for l in links:
            node_id, port = l.get("src") or [None, None]
            if node_id == src["id"] and port in ("image", "roi"):
                l["src"] = [cid, port]
        links.append({"src": [src["id"], "image"], "dst": [cid, "image"]})
        log.warning("流程 %s：节点「%s」上的固定 ROI 裁剪已经改成它后面的「%s」节点（采集节点不再带裁剪），"
                    "裁的位置和尺寸不变。保存方案后就固定成这样", d.get("name", "main"), src.get("name") or src["id"], name)
    return {**d, "nodes": nodes, "links": links}


graph.MIGRATIONS.append(split_source_roi)
