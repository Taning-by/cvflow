"""功能黑盒测试：每个节点按公开接口（输入、参数 → 输出）验证，期望值来自可解析计算的合成图像。
测试函数命名 test_<分类>_<节点>_<场景>，报告脚本据此按节点归类。"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvflow.core import Image, Point, Rect, registry
from cvflow.core.node import NodeError, NodeStatus
from nodes_helpers import (ROOT, disk_gray, make_channel_mean_classifier, make_constant_detector, make_identity_model,
                           noisy_gray, qr_bgr, ramp_gray, run_node, run_ok, squares_bgr, squares_gray, step_gray, unique_gray)

registry.load_builtins()
registry.load_plugin_dir(ROOT / "examples" / "plugins")
IMAGES = ROOT / "examples" / "images"
reg = registry

# 一个用例同时覆盖多个节点时，在这里声明额外覆盖的节点（报告脚本使用）
EXTRA_COVERAGE = {
    "test_output_comm_send_and_modbus_write_with_manager": ["output.modbus_write"],
    "test_logic_variables_roundtrip_and_default": ["logic.set_variable", "logic.get_variable"],
}


# =============================================================== Source
def test_source_image_file_color_gray_and_missing(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), squares_bgr().data)
    nr = run_ok(reg, "source.image_file", values={"path": str(p)})
    assert nr.outputs["image"].channels == 3 and nr.outputs["path"] == str(p)
    nr = run_ok(reg, "source.image_file", values={"path": str(p), "grayscale": True})
    assert nr.outputs["image"].is_gray
    nr, _, _ = run_node(reg, "source.image_file", values={"path": str(tmp_path / "missing.png")})
    assert nr.status == NodeStatus.ERROR and "不存在" in nr.error
    nr, _, _ = run_node(reg, "source.image_file", values={"path": ""})
    assert nr.status == NodeStatus.ERROR


def test_source_image_folder_modes(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"i{i}.png"), np.full((4, 4), i * 50, np.uint8))
    node = reg.create("source.image_folder", values={"directory": str(tmp_path), "mode": "next", "loop": False})
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph(); g.add_node(node); eng = Engine(g)
    seen = [eng.run().node_results[node.id].outputs["index"] for _ in range(3)]
    assert seen == [0, 1, 2]
    r = eng.run()
    assert r.node_results[node.id].status == NodeStatus.ERROR and "末尾" in r.node_results[node.id].error
    node.set("loop", True)
    assert eng.run().node_results[node.id].outputs["index"] == 0
    nr = run_ok(reg, "source.image_folder", values={"directory": str(tmp_path), "mode": "fixed", "index": 2})
    assert nr.outputs["index"] == 2 and nr.outputs["path"].endswith("i2.png") and nr.outputs["image"].data.max() == 100
    nr = run_ok(reg, "source.image_folder", values={"directory": str(tmp_path), "mode": "random"})
    assert 0 <= nr.outputs["index"] <= 2


def test_source_nodes_do_not_crop():
    """裁剪只归「裁剪 ROI」节点：相机 / 图像文件 / 图像文件夹不带 ROI 参数，也没有 roi 输出口。"""
    for type_id in ("source.image_file", "source.image_folder", "source.camera"):
        cls = reg.get(type_id)
        assert not [p.name for p in cls.params if p.name.startswith("roi")], type_id
        assert "roi" not in [p.name for p in cls.outputs], type_id


def _old_source(node_id, path, pos, enabled, name=None):
    """老方案里图像文件节点存下来的样子（那时采集节点自己带「固定 ROI 裁剪」）。"""
    d = {"id": node_id, "type": "source.image_file", "position": list(pos),
         "values": {"path": str(path), "roi_enabled": enabled, "roi_w": 41, "roi_h": 41,
                    "roi": {"x": 20, "y": 80, "w": 41, "h": 41}}}
    if name:
        d["name"] = name
    return d


def test_source_old_solution_with_roi_crop_gets_a_crop_node(tmp_path):
    """老方案里采集节点开着固定 ROI 裁剪：读进来时在它后面补一个「裁剪 ROI」节点，下游收到的图和以前一模一样。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), squares_bgr().data)
    old = {"name": "main",
           "nodes": [_old_source("src", p, (40, 60), True, name="相机1"),
                     {"id": "blob", "type": "analysis.blob", "position": [250, 60], "values": {"min_area": 10}}],
           "links": [{"src": ["src", "image"], "dst": ["blob", "image"]}]}
    g = Graph.from_dict(old, reg)
    assert list(g.nodes) == ["src", "src_roi", "blob"]
    crop = g.nodes["src_roi"]
    assert crop.type_id == "preprocess.crop" and crop.name == "相机1 裁剪"
    assert (crop.get("roi_w"), crop.get("roi_h")) == (41, 41) and crop.rect("roi") == Rect(20, 80, 41, 41)
    assert sorted(l.id for l in g.links) == ["src.image->src_roi.image", "src_roi.image->blob.image"]
    # 新节点放在采集节点右边一列，原来在右边的节点让出一列
    assert g.nodes["src"].position == [40, 60] and crop.position == [250, 60] and g.nodes["blob"].position == [460, 60]

    r = Engine(g).run()
    assert r.node_results["src"].outputs["image"].data.shape[:2] == (200, 200)          # 采集节点出的是整张图
    small = r.node_results["src_roi"].outputs["image"]
    assert small.data.shape[:2] == (41, 41) and small.meta["roi"] == [20, 80, 41, 41] and small.data.min() == 255
    assert r.node_results["blob"].origin == (20, 80)                                    # Blob 收到的还是那块小图

    again = Graph.from_dict(g.to_dict(), reg)                                           # 存过一次之后就是普通方案，不会再补
    assert list(again.nodes) == ["src", "src_roi", "blob"] and len(again.links) == 2
    assert old["nodes"][0]["position"] == [40, 60] and len(old["links"]) == 1          # 传进来的 dict 不被改动


def test_source_old_solution_rewires_roi_links_and_leaves_uncropped_sources_alone(tmp_path):
    from cvflow.core import Graph
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), squares_bgr().data)
    crop_vals = {"roi_w": 10, "roi_h": 10}
    old = {"name": "main",
           "nodes": [_old_source("a", p, (40, 60), True),                    # 开着裁剪
                     _old_source("b", p, (46, 220), False),                  # 同一列，没开裁剪
                     {"id": "left", "type": "preprocess.crop", "position": [-200, 60], "values": crop_vals},
                     {"id": "ca", "type": "preprocess.crop", "position": [250, 60], "values": crop_vals},
                     {"id": "cb", "type": "preprocess.crop", "position": [250, 220], "values": crop_vals}],
           "links": [{"src": ["a", "image"], "dst": ["ca", "image"]}, {"src": ["a", "roi"], "dst": ["ca", "roi"]},
                     {"src": ["b", "image"], "dst": ["cb", "image"]}, {"src": ["b", "roi"], "dst": ["cb", "roi"]}]}
    g = Graph.from_dict(old, reg)
    assert set(g.nodes) == {"a", "a_roi", "b", "left", "ca", "cb"}            # 没开裁剪的 b 后面不补节点
    assert g.nodes["a_roi"].name == "裁剪 ROI"
    links = sorted(l.id for l in g.links)
    assert "a_roi.image->ca.image" in links and "a_roi.roi->ca.roi" in links and "a.image->a_roi.image" in links
    assert "b.image->cb.image" in links
    assert not [l for l in links if l.startswith(("a.roi", "b.roi"))]        # 采集节点已经没有 roi 口，b 的那根线丢掉，方案照常打开
    assert g.nodes["left"].position == [-200, 60] and g.nodes["b"].position == [46, 220]   # 左边和同一列的不动
    assert g.nodes["a_roi"].position == [250, 60]
    assert g.nodes["ca"].position == [460, 60] and g.nodes["cb"].position == [460, 220]    # 右边的整体右移一列
    nr, _, _ = run_node(reg, "source.image_folder", values={"directory": str(tmp_path / "none")})
    assert nr.status == NodeStatus.ERROR


def test_source_camera_folder_and_errors(tmp_path):
    nr = run_ok(reg, "source.camera", values={"camera": "bb_cam", "kind": "folder", "source": str(IMAGES)})
    assert nr.outputs["frame_id"] == 1 and nr.outputs["image"].width == 640
    nr, _, _ = run_node(reg, "source.camera", values={"camera": "bb_cam2", "kind": "folder", "source": str(tmp_path)})
    assert nr.status == NodeStatus.ERROR
    nr, _, _ = run_node(reg, "source.camera", values={"camera": "bb_cam3", "kind": "opencv", "source": "/nonexistent.avi"})
    assert nr.status == NodeStatus.ERROR
    from cvflow.camera import camera_manager
    camera_manager.close_all()


def test_source_constant_kinds():
    assert run_ok(reg, "source.constant", values={"kind": "float", "value": "1.5"}).outputs["value"] == 1.5
    assert run_ok(reg, "source.constant", values={"kind": "int", "value": "7.9"}).outputs["value"] == 7
    assert run_ok(reg, "source.constant", values={"kind": "bool", "value": "yes"}).outputs["value"] is True
    assert run_ok(reg, "source.constant", values={"kind": "string", "value": "ab"}).outputs["value"] == "ab"
    nr, _, _ = run_node(reg, "source.constant", values={"kind": "float", "value": "x"})
    assert nr.status == NodeStatus.ERROR


def test_source_trigger_only_triggers():
    """「触发」节点只做一件事：声明一条路的入口。不带参数、不带数据。

    本次请求的参数去「解析报文」节点取（来源＝触发），见 test_comm_nodes。
    """
    from cvflow.core import FlowRunner, Graph, Trigger, TriggerSource
    n = reg.create("source.trigger")
    assert [p.name for p in n.outputs] == ["trigger"] and n.params == []
    assert n.is_trigger_entry and n.triggerable
    g = Graph(); g.add_node(n)
    r = FlowRunner(g).run_once(Trigger(TriggerSource.COMM, device="plc", message="TRIG,7"))
    assert r.node_results[n.id].outputs == {"trigger": True}


# =============================================================== Preprocess
def test_preprocess_color_modes_and_channel():
    img = Image(np.zeros((2, 2, 3), np.uint8)); img.data[:, :] = (255, 0, 0)  # 纯蓝 (BGR)
    assert run_ok(reg, "preprocess.color", {"image": img}, {"mode": "gray"}).outputs["image"].is_gray
    rgb = run_ok(reg, "preprocess.color", {"image": img}, {"mode": "rgb"}).outputs["image"].data
    assert tuple(rgb[0, 0]) == (0, 0, 255)
    hsv = run_ok(reg, "preprocess.color", {"image": img}, {"mode": "hsv"}).outputs["image"].data
    assert hsv[0, 0, 0] == 120 and hsv[0, 0, 1] == 255 and hsv[0, 0, 2] == 255
    ch = run_ok(reg, "preprocess.color", {"image": img}, {"mode": "bgr", "channel": 0}).outputs["image"]
    assert ch.is_gray and ch.data[0, 0] == 255


@pytest.mark.parametrize("method", ["gaussian", "median", "box", "bilateral"])
def test_preprocess_blur_reduces_noise(method):
    img = noisy_gray()
    sigma = 75.0 if method == "bilateral" else 2.0
    out = run_ok(reg, "preprocess.blur", {"image": img}, {"method": method, "ksize": 7, "sigma": sigma}).outputs["image"]
    assert out.data.shape == img.data.shape and out.data.std() < img.data.std() * 0.8


def test_preprocess_threshold_methods():
    img = ramp_gray()
    b = run_ok(reg, "preprocess.threshold", {"image": img}, {"method": "binary", "thresh": 100}).outputs["image"].data
    assert b[0, 100] == 0 and b[0, 101] == 255 and set(np.unique(b)) <= {0, 255}
    bi = run_ok(reg, "preprocess.threshold", {"image": img}, {"method": "binary_inv", "thresh": 100}).outputs["image"].data
    assert bi[0, 100] == 255 and bi[0, 101] == 0
    nr = run_ok(reg, "preprocess.threshold", {"image": img}, {"method": "otsu"})
    assert 100 <= nr.outputs["thresh"] <= 155
    rg = run_ok(reg, "preprocess.threshold", {"image": img}, {"method": "range", "thresh": 50, "high": 60}).outputs["image"].data
    assert rg[0, 49] == 0 and rg[0, 50] == 255 and rg[0, 60] == 255 and rg[0, 61] == 0
    ad = run_ok(reg, "preprocess.threshold", {"image": squares_gray()}, {"method": "adaptive_mean", "block_size": 31, "c": 5}).outputs["image"].data
    assert ad[100, 40] == 255
    linked = run_ok(reg, "preprocess.threshold", {"image": img, "thresh": 200}, {"thresh": 10}).outputs
    assert linked["thresh"] == 200.0 and linked["image"].data[0, 200] == 0 and linked["image"].data[0, 201] == 255
    color = run_ok(reg, "preprocess.threshold", {"image": squares_bgr()}, {"thresh": 128}).outputs["image"]
    assert color.is_gray


def test_preprocess_morphology_effects():
    img = squares_gray()
    area = lambda d: int((d > 0).sum())  # noqa: E731
    base = area(img.data)
    er = run_ok(reg, "preprocess.morphology", {"image": img}, {"op": "erode", "ksize": 5, "shape": "rect"}).outputs["image"].data
    di = run_ok(reg, "preprocess.morphology", {"image": img}, {"op": "dilate", "ksize": 5, "shape": "rect"}).outputs["image"].data
    assert area(er) == 3 * 37 * 37 and area(di) == 3 * 45 * 45 and base == 3 * 41 * 41
    speck = img.copy(); speck.data[10, 10] = 255
    op = run_ok(reg, "preprocess.morphology", {"image": speck}, {"op": "open", "ksize": 3, "shape": "rect"}).outputs["image"].data
    assert op[10, 10] == 0 and area(op) == base
    op_e = run_ok(reg, "preprocess.morphology", {"image": speck}, {"op": "open", "ksize": 3, "shape": "ellipse"}).outputs["image"].data
    assert area(op_e) == base - 3 * 4          # 3×3 椭圆核是十字形，每个方块削掉 4 个角
    hole = img.copy(); hole.data[100, 40] = 0
    cl = run_ok(reg, "preprocess.morphology", {"image": hole}, {"op": "close", "ksize": 3}).outputs["image"].data
    assert cl[100, 40] == 255
    gr = run_ok(reg, "preprocess.morphology", {"image": img}, {"op": "gradient", "ksize": 3}).outputs["image"].data
    assert gr[100, 40] == 0 and gr[80, 20] == 255


def test_preprocess_resize_scale_and_size():
    img = squares_bgr()
    o = run_ok(reg, "preprocess.resize", {"image": img}, {"mode": "scale", "scale": 0.25}).outputs
    assert o["image"].data.shape[:2] == (50, 50) and o["scale_x"] == 0.25
    o = run_ok(reg, "preprocess.resize", {"image": img}, {"mode": "size", "width": 123, "height": 45, "interpolation": "nearest"}).outputs
    assert o["image"].data.shape[:2] == (45, 123) and abs(o["scale_y"] - 0.225) < 1e-9


def test_preprocess_crop_param_input_and_errors():
    """「裁剪 ROI」节点：尺寸由宽/高参数定，框只定位置，输出尺寸严格等于宽×高。"""
    img = squares_bgr()
    vals = {"roi_w": 41, "roi_h": 41, "roi": {"x": 20, "y": 80, "w": 41, "h": 41}}
    o = run_ok(reg, "preprocess.crop", {"image": img}, vals).outputs
    assert o["image"].data.shape[:2] == (41, 41) and o["image"].data.min() == 255 and o["offset"] == Point(20, 80)
    assert o["roi"] == Rect(20, 80, 41, 41) and o["image"].meta["roi"] == [20, 80, 41, 41]   # 下游据此换算回原图
    # 改了宽/高不用重摆框：中心不动、尺寸以参数为准
    o = run_ok(reg, "preprocess.crop", {"image": img}, {**vals, "roi_w": 61, "roi_h": 61}).outputs
    assert o["image"].data.shape[:2] == (61, 61) and o["roi"] == Rect(10, 70, 61, 61)
    # 没摆过框：取画面正中，不再报错
    o = run_ok(reg, "preprocess.crop", {"image": img}, {"roi_w": 100, "roi_h": 50}).outputs
    assert o["image"].data.shape[:2] == (50, 100) and o["roi"] == Rect(50, 75, 100, 50)
    # 上游接进来的框：位置和尺寸都以它为准；伸出画面时补黑，尺寸不变（这是送进网络的张量尺寸）
    o = run_ok(reg, "preprocess.crop", {"image": img, "roi": Rect(190, 190, 50, 50)}, {}).outputs
    assert o["image"].data.shape[:2] == (50, 50) and o["roi"] == Rect(190, 190, 50, 50)
    assert o["image"].data[:10, :10].max() == 0 and o["image"].data[10:, 10:].max() == 0
    nr, _, _ = run_node(reg, "preprocess.crop", {"image": img}, {"roi_w": 10, "roi_h": 10, "roi": {"x": 500, "y": 500, "w": 10, "h": 10}})
    assert nr.status.value == "ok" and nr.outputs["roi"] == Rect(190, 190, 10, 10)   # 摆出画面的框被压回画面里
    nr, _, _ = run_node(reg, "preprocess.crop", {"image": img, "roi": Rect(500, 500, 10, 10)}, {})
    assert nr.status == NodeStatus.ERROR and "没有交集" in nr.error


def test_preprocess_crop_chains_keep_original_frame_origin():
    """连着裁两次：meta 里的原点累加，始终相对最原始那帧。"""
    full = squares_bgr()
    first = Image(full.data[50:150, 10:110].copy(), meta={"roi": [10, 50, 100, 100]})     # 相当于前一个「裁剪 ROI」裁出来的
    o = run_ok(reg, "preprocess.crop", {"image": first}, {"roi_w": 41, "roi_h": 41, "roi": {"x": 10, "y": 30, "w": 41, "h": 41}}).outputs
    assert o["image"].meta["roi"] == [20, 80, 41, 41] and o["roi"] == Rect(20, 80, 41, 41) and o["offset"] == Point(20, 80)
    assert o["image"].data.min() == 255                                                   # 正好是左边那个白方块
    assert o["image"].origin == (20, 80) and first.origin == (10, 50) and full.origin == (0, 0)


def test_preprocess_crop_loads_old_solutions_that_only_had_a_free_box():
    """老方案里这个节点只有一个随手拖的框、没有宽/高参数：框多大就裁多大，行为不变。"""
    node = reg.node_from_dict({"id": "c1", "type": "preprocess.crop",
                               "values": {"roi": {"x": 10, "y": 70, "w": 60, "h": 30}}})
    assert (node.get("roi_w"), node.get("roi_h")) == (60, 30)
    node = reg.node_from_dict({"id": "c2", "type": "preprocess.crop",
                               "values": {"roi_w": 100, "roi_h": 80, "roi": {"x": 10, "y": 70, "w": 60, "h": 30}}})
    assert (node.get("roi_w"), node.get("roi_h")) == (100, 80)                            # 新方案以宽/高参数为准


def test_crop_overlay_origin_is_recorded_and_overlays_can_be_aligned_to_the_full_frame():
    """各节点的叠加层画在自己输入图的坐标里；运行结果记下这张图在原始帧里的原点，合到整帧上显示时按它平移。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine, align_overlays
    from cvflow.core.draw import render_overlays
    from nodes_helpers import _Feeder
    full = squares_bgr()
    g = Graph("roi")
    feed = g.add_node(_Feeder({"image": full}))
    crop = g.add_node(reg.create("preprocess.crop", values={"roi_w": 41, "roi_h": 41, "roi": {"x": 20, "y": 80, "w": 41, "h": 41}}))
    blob = g.add_node(reg.create("analysis.blob", values={"min_area": 10}))
    g.add_link(feed.id, "image", crop.id, "image")
    g.add_link(crop.id, "image", blob.id, "image")
    r = Engine(g).run()
    assert r.node_results[crop.id].origin == (0, 0) and r.node_results[blob.id].origin == (20, 80)
    rects = [ov for ov in r.node_results[blob.id].overlays if ov.kind == "rect"]
    assert len(rects) == 1 and (rects[0].geometry["x"], rects[0].geometry["y"]) == (0, 0)   # 小图坐标：和显示的小图对得齐
    aligned = [ov for ov in align_overlays(r.node_results.values(), full) if ov.kind == "rect" and ov.color == "#00ff00"]
    assert (aligned[0].geometry["x"], aligned[0].geometry["y"]) == (20, 80)                   # 搬到整帧上：落在方块上
    small = r.node_results[crop.id].outputs["image"]
    same = [ov for ov in align_overlays(r.node_results.values(), small) if ov.kind == "rect" and ov.color == "#00ff00"]
    assert (same[0].geometry["x"], same[0].geometry["y"]) == (0, 0)                           # 搬到小图上：原样
    # 渲染节点把全部叠加层画到整帧上：方块的框应该画在 (20,80)，而不是左上角
    rendered = render_overlays(full, align_overlays(r.node_results.values(), full))
    assert tuple(rendered.data[80, 20]) == (0, 255, 0) and tuple(rendered.data[0, 0]) == (0, 0, 0)


def test_preprocess_canny_edges_of_square():
    d = np.zeros((100, 100), np.uint8); d[30:70, 30:70] = 255
    e = run_ok(reg, "preprocess.canny", {"image": Image(d)}, {"low": 50, "high": 150}).outputs["image"].data
    assert e.dtype == np.uint8 and 140 <= int((e > 0).sum()) <= 170   # 周长 160 左右
    assert e[50, 50] == 0 and (e[28:33, 50] > 0).any()


def test_preprocess_enhance_methods():
    img = Image(np.full((4, 4), 100, np.uint8))
    lin = run_ok(reg, "preprocess.enhance", {"image": img}, {"method": "linear", "alpha": 1.5, "beta": -20}).outputs["image"].data
    assert lin[0, 0] == 130
    ramp = Image(np.tile(np.arange(100, 200, dtype=np.uint8), (4, 1)))
    nz = run_ok(reg, "preprocess.enhance", {"image": ramp}, {"method": "normalize"}).outputs["image"].data
    assert nz.min() == 0 and nz.max() == 255
    eq = run_ok(reg, "preprocess.enhance", {"image": ramp}, {"method": "equalize"}).outputs["image"].data
    assert eq.min() < 10 and eq.max() > 245 and np.all(np.diff(eq[0].astype(int)) >= 0)
    cl = run_ok(reg, "preprocess.enhance", {"image": noisy_gray()}, {"method": "clahe", "clip_limit": 2.0, "tile": 4}).outputs["image"]
    assert cl.is_gray and cl.data.shape == (128, 128)


def test_preprocess_transform_pixel_mapping():
    img = unique_gray(4, 6)
    r90 = run_ok(reg, "preprocess.transform", {"image": img}, {"rotate": "90"}).outputs["image"].data
    assert r90.shape == (6, 4) and r90[0, 3] == img.data[0, 0] and r90[5, 3] == img.data[0, 5]
    r180 = run_ok(reg, "preprocess.transform", {"image": img}, {"rotate": "180"}).outputs["image"].data
    assert r180[0, 0] == img.data[3, 5]
    r270 = run_ok(reg, "preprocess.transform", {"image": img}, {"rotate": "270"}).outputs["image"].data
    assert r270.shape == (6, 4) and r270[0, 0] == img.data[0, 5]
    fh = run_ok(reg, "preprocess.transform", {"image": img}, {"flip": "horizontal"}).outputs["image"].data
    assert fh[0, 0] == img.data[0, 5]
    fv = run_ok(reg, "preprocess.transform", {"image": img}, {"flip": "vertical"}).outputs["image"].data
    assert fv[0, 0] == img.data[3, 0]
    both = run_ok(reg, "preprocess.transform", {"image": img}, {"flip": "both"}).outputs["image"].data
    assert both[0, 0] == img.data[3, 5]


def test_preprocess_bitwise_ops():
    a = Image(np.array([[0b1100, 0b1010]], np.uint8)); b = Image(np.array([[0b1010, 0b0110]], np.uint8))
    got = {op: run_ok(reg, "preprocess.bitwise", {"a": a, "b": b}, {"op": op}).outputs["image"].data[0].tolist()
           for op in ("and", "or", "xor", "subtract", "absdiff")}
    assert got["and"] == [0b1000, 0b0010] and got["or"] == [0b1110, 0b1110] and got["xor"] == [0b0110, 0b1100]
    assert got["subtract"] == [2, 4] and got["absdiff"] == [2, 4]
    nt = run_ok(reg, "preprocess.bitwise", {"a": a}, {"op": "not"}).outputs["image"].data[0].tolist()
    assert nt == [255 - 0b1100, 255 - 0b1010]
    nr, _, _ = run_node(reg, "preprocess.bitwise", {"a": a, "b": Image(np.zeros((2, 2), np.uint8))}, {"op": "and"})
    assert nr.status == NodeStatus.ERROR and "尺寸" in nr.error


# =============================================================== Analysis
def test_analysis_blob_geometry_sorting_filters():
    img = squares_gray()
    o = run_ok(reg, "analysis.blob", {"image": img}, {"min_area": 100, "max_area": 10000, "sort": "left_to_right"}).outputs
    assert o["count"] == 3 and [b["area"] for b in o["blobs"]] == [1681.0] * 3
    assert [round(b["cx"]) for b in o["blobs"]] == [40, 100, 160] and all(round(b["cy"]) == 100 for b in o["blobs"])
    assert [(b["x"], b["y"], b["w"], b["h"]) for b in o["blobs"]][0] == (20, 80, 41, 41)
    assert o["total_area"] == 3 * 1681 and o["largest_area"] == 1681 and int((o["mask"].data > 0).sum()) == 3 * 1681
    assert run_ok(reg, "analysis.blob", {"image": img}, {"min_area": 2000}).outputs["count"] == 0
    assert run_ok(reg, "analysis.blob", {"image": img}, {"max_count": 2}).outputs["count"] == 2
    assert run_ok(reg, "analysis.blob", {"image": img}, {"min_width": 50}).outputs["count"] == 0
    diag = np.zeros((10, 10), np.uint8); diag[2, 2] = diag[3, 3] = 255
    assert run_ok(reg, "analysis.blob", {"image": Image(diag)}, {"min_area": 1, "connectivity": "8"}).outputs["count"] == 1
    assert run_ok(reg, "analysis.blob", {"image": Image(diag)}, {"min_area": 1, "connectivity": "4"}).outputs["count"] == 2
    big = squares_gray(); big.data[0:10, 0:10] = 255
    o = run_ok(reg, "analysis.blob", {"image": big}, {"min_area": 1, "sort": "area_asc"}).outputs
    assert o["blobs"][0]["area"] == 100.0
    o = run_ok(reg, "analysis.blob", {"image": squares_bgr()}, {"min_area": 100}).outputs      # 彩色输入，自动二值化
    assert o["count"] == 3 and o["binary"].data.max() == 255
    part = Image(cv2.imread(str(IMAGES / "part_00.png")))
    assert run_ok(reg, "analysis.blob", {"image": part}, {"polarity": "dark", "min_area": 500, "max_area": 5000}).outputs["count"] == 3
    assert run_ok(reg, "analysis.blob", {"image": part}, {"binarize": "manual", "low": 0, "high": 100, "min_area": 500, "max_area": 5000}).outputs["count"] == 3


def test_analysis_contours_count_area_approx():
    o = run_ok(reg, "analysis.contours", {"image": squares_gray()}, {"min_area": 100}).outputs
    assert o["count"] == 3 and all(abs(a - 1600) < 1 for a in o["areas"]) and len(o["largest"]) == 1
    o = run_ok(reg, "analysis.contours", {"image": squares_gray()}, {"min_area": 100, "approx_eps": 2.0}).outputs
    assert all(len(c) == 4 for c in o["contours"])
    inner = squares_gray(); inner.data[95:105, 35:45] = 0
    assert run_ok(reg, "analysis.contours", {"image": inner}, {"mode": "external", "min_area": 10}).outputs["count"] == 3
    assert run_ok(reg, "analysis.contours", {"image": inner}, {"mode": "tree", "min_area": 10}).outputs["count"] == 4


def test_analysis_template_match_position_threshold_cropped_input_and_errors(tmp_path):
    img = squares_bgr()
    tpl = Image(img.data[70:130, 10:70].copy())
    o = run_ok(reg, "analysis.template_match", {"image": img, "template": tpl}, {"min_score": 0.9, "max_matches": 5, "overlap": 0.1}).outputs
    assert o["found"] and o["count"] == 3 and o["score"] > 0.99
    assert sorted(round(m["cx"]) for m in o["matches"]) == [40, 100, 160]
    # 节点不带搜索区域：要缩小范围就在前面裁。裁出的小图带着原点，输出的中心仍是整帧坐标，叠加层画在小图上
    sub = Image(img.data[60:140, 120:200].copy(), meta={"roi": [120, 60, 80, 80]})
    nr = run_ok(reg, "analysis.template_match", {"image": sub, "template": tpl}, {"max_matches": 1})
    o = nr.outputs
    assert o["count"] == 1 and round(o["center"].x) == 160 and round(o["center"].y) == 100 and round(o["rect"].x) == 130
    drawn = [ov for ov in nr.overlays if ov.kind == "rect"]
    assert len(drawn) == 1 and round(drawn[0].geometry["x"]) == 10 and round(drawn[0].geometry["y"]) == 10
    noise_tpl = Image(np.random.default_rng(1).integers(0, 255, (30, 30), np.uint8))
    o = run_ok(reg, "analysis.template_match", {"image": img, "template": noise_tpl}, {"min_score": 0.9}).outputs
    assert not o["found"] and o["count"] == 0
    p = tmp_path / "t.png"; cv2.imwrite(str(p), tpl.data)
    assert run_ok(reg, "analysis.template_match", {"image": img}, {"template_path": str(p), "min_score": 0.9}).outputs["found"]
    nr, _, _ = run_node(reg, "analysis.template_match", {"image": img, "template": Image(np.zeros((300, 300), np.uint8))}, {})
    assert nr.status == NodeStatus.ERROR
    nr, _, _ = run_node(reg, "analysis.template_match", {"image": img}, {"template_path": ""})
    assert nr.status == NodeStatus.ERROR


def test_analysis_caliper_positions_polarity_select_direction():
    img = step_gray()
    o = run_ok(reg, "analysis.caliper", {"image": img}, {"select": "all", "min_contrast": 20, "smooth": 1}).outputs
    assert o["count"] == 2 and abs(o["edges"][0] - 49.5) < 0.6 and abs(o["edges"][1] - 149.5) < 0.6 and abs(o["width"] - 100) < 1
    assert abs(run_ok(reg, "analysis.caliper", {"image": img}, {"polarity": "dark_to_light", "smooth": 1}).outputs["first"] - 49.5) < 0.6
    assert abs(run_ok(reg, "analysis.caliper", {"image": img}, {"polarity": "light_to_dark", "smooth": 1}).outputs["first"] - 149.5) < 0.6
    assert run_ok(reg, "analysis.caliper", {"image": img}, {"select": "first", "smooth": 1}).outputs["count"] == 1
    assert abs(run_ok(reg, "analysis.caliper", {"image": img}, {"select": "last", "smooth": 1}).outputs["first"] - 149.5) < 0.6
    assert run_ok(reg, "analysis.caliper", {"image": img}, {"select": "strongest", "smooth": 1}).outputs["count"] == 1
    vert = Image(np.ascontiguousarray(img.data.T))
    o = run_ok(reg, "analysis.caliper", {"image": vert}, {"direction": "vertical", "smooth": 1}).outputs
    assert o["count"] == 2 and abs(o["edges"][0] - 49.5) < 0.6
    assert run_ok(reg, "analysis.caliper", {"image": img}, {"min_contrast": 250}).outputs["count"] == 0
    # 卡尺不带 ROI：要量的那一条由前面的「裁剪 ROI」裁出来。裁出的小图带着原点，输出位置仍是整帧坐标，
    # 画的线却在小图坐标里（面板上显示的就是小图）
    strip = Image(img.data[40:60, 10:290].copy(), meta={"roi": [10, 40, 280, 20]})
    nr = run_ok(reg, "analysis.caliper", {"image": strip}, {"select": "all", "min_contrast": 20, "smooth": 1})
    o = nr.outputs
    assert o["count"] == 2 and abs(o["edges"][0] - 49.5) < 0.6 and abs(o["edges"][1] - 149.5) < 0.6 and abs(o["width"] - 100) < 1
    lines = [ov.geometry for ov in nr.overlays if ov.kind == "line"]
    assert len(lines) == 2 and abs(lines[0]["x1"] - 39.5) < 0.6 and lines[0]["y2"] == 20
    vstrip = Image(vert.data[10:290, 40:60].copy(), meta={"roi": [40, 10, 20, 280]})
    o = run_ok(reg, "analysis.caliper", {"image": vstrip}, {"direction": "vertical", "smooth": 1}).outputs
    assert o["count"] == 2 and abs(o["edges"][0] - 49.5) < 0.6


def test_analysis_circle_fit_and_hough_accuracy():
    img = disk_gray(cx=100, cy=90, r=40)
    o = run_ok(reg, "analysis.circle", {"image": img}, {"method": "contour_fit", "min_radius": 10, "max_radius": 100}).outputs
    assert o["found"] and abs(o["cx"] - 100) < 1 and abs(o["cy"] - 90) < 1 and abs(o["radius"] - 40) < 1 and o["count"] == 1
    o = run_ok(reg, "analysis.circle", {"image": img}, {"method": "hough", "min_radius": 30, "max_radius": 50, "param2": 20}).outputs
    assert o["found"] and abs(o["cx"] - 100) < 3 and abs(o["radius"] - 40) < 3
    assert not run_ok(reg, "analysis.circle", {"image": img}, {"method": "contour_fit", "min_radius": 50, "max_radius": 100}).outputs["found"]
    two = img.copy(); cv2.circle(two.data, (160, 160), 20, 255, -1)
    o = run_ok(reg, "analysis.circle", {"image": two}, {"method": "contour_fit", "min_radius": 10, "max_radius": 100, "max_count": 5}).outputs
    assert o["count"] == 2 and abs(o["radius"] - 40) < 1     # 最大轮廓优先
    # 不带 ROI：要找哪块就先裁哪块。裁出的小图带着原点，圆心输出仍是整帧坐标，叠加层画在小图上
    sub = Image(two.data[130:190, 130:190].copy(), meta={"roi": [130, 130, 60, 60]})
    nr = run_ok(reg, "analysis.circle", {"image": sub}, {"method": "contour_fit", "min_radius": 10, "max_radius": 100})
    o = nr.outputs
    assert o["count"] == 1 and abs(o["cx"] - 160) < 1 and abs(o["cy"] - 160) < 1 and abs(o["circle"].cx - 160) < 1
    drawn = [ov for ov in nr.overlays if ov.kind == "circle"]
    assert len(drawn) == 1 and abs(drawn[0].geometry["cx"] - 30) < 1


def test_analysis_outputs_are_original_frame_coordinates_when_input_was_cropped():
    """上游「裁剪 ROI」裁过的小图带着原点：Blob、轮廓、二维码输出的坐标都换回整帧，叠加层仍在小图坐标里。"""
    full = squares_gray()
    sub = Image(full.data[60:140, 10:130].copy(), meta={"roi": [10, 60, 120, 80]})     # 含左边两个方块
    nr = run_ok(reg, "analysis.blob", {"image": sub}, {"min_area": 100, "sort": "left_to_right"})
    o = nr.outputs
    assert o["count"] == 2 and [(b["x"], b["y"]) for b in o["blobs"]] == [(20, 80), (80, 80)]
    assert [round(c.x) for c in o["centers"]] == [40, 100] and all(round(c.y) == 100 for c in o["centers"])
    rects = [ov.geometry for ov in nr.overlays if ov.kind == "rect"]
    assert sorted((r["x"], r["y"]) for r in rects) == [(10, 20), (70, 20)]                 # 小图坐标
    o = run_ok(reg, "analysis.contours", {"image": sub}, {"min_area": 100}).outputs
    pts = np.concatenate([c.reshape(-1, 2) for c in o["contours"]])
    assert pts[:, 0].min() == 20 and pts[:, 1].min() == 80 and o["largest"][0].dtype == np.int32
    plain = run_ok(reg, "analysis.contours", {"image": Image(sub.data.copy())}, {"min_area": 100}).outputs
    assert np.concatenate([c.reshape(-1, 2) for c in plain["contours"]])[:, 0].min() == 10   # 没裁过：原样
    qr = qr_bgr("CVFLOW")
    base = run_ok(reg, "analysis.qrcode", {"image": qr}).outputs
    shifted = run_ok(reg, "analysis.qrcode", {"image": Image(qr.data, meta={"roi": [300, 40, qr.width, qr.height]})}).outputs
    assert base["found"] and shifted["text"] == "CVFLOW"
    assert np.allclose(np.array(shifted["points"]) - np.array(base["points"]), [300, 40])


def test_analysis_intensity_stats_exact():
    d = np.zeros((10, 10), np.uint8); d[:, 5:] = 200
    o = run_ok(reg, "analysis.intensity", {"image": Image(d)}, {"fill_thresh": 128}).outputs
    assert o["mean"] == 100 and o["min"] == 0 and o["max"] == 200 and o["fill_ratio"] == 0.5 and abs(o["std"] - 100) < 1e-6
    o = run_ok(reg, "analysis.intensity", {"image": Image(d[:, 5:].copy())}).outputs           # 不带 ROI：量哪块先裁哪块
    assert o["mean"] == 200 and o["fill_ratio"] == 1.0


def test_analysis_qrcode_decode_and_absent():
    o = run_ok(reg, "analysis.qrcode", {"image": qr_bgr("CVFLOW-2026")}).outputs
    assert o["found"] and o["text"] == "CVFLOW-2026" and len(o["points"]) == 4
    o = run_ok(reg, "analysis.qrcode", {"image": squares_bgr()}).outputs
    assert not o["found"] and o["text"] == "" and o["points"] == []


# =============================================================== Deep learning / script
def test_dl_onnx_inference_identity(tmp_path):
    model = make_identity_model(tmp_path / "id.onnx", (1, 3, 8, 8))
    img = Image(np.full((8, 8, 3), 255, np.uint8))
    o = run_ok(reg, "dl.onnx", {"image": img}, {"model_path": str(model), "width": 8, "height": 8, "scale": 1 / 255}).outputs
    assert o["output0"].shape == (1, 3, 8, 8) and np.allclose(o["output0"], 1.0) and o["infer_ms"] >= 0 and len(o["outputs"]) == 1
    o = run_ok(reg, "dl.onnx", {"image": img}, {"model_path": str(model), "width": 8, "height": 8, "scale": 1 / 255, "mean": "0.5", "std": "0.5"}).outputs
    assert np.allclose(o["output0"], 1.0)
    nr, _, _ = run_node(reg, "dl.onnx", {"image": img}, {"model_path": str(tmp_path / "no.onnx")})
    assert nr.status == NodeStatus.ERROR and "不存在" in nr.error


def test_dl_onnx_classifier_picks_brightest_channel(tmp_path):
    model = make_channel_mean_classifier(tmp_path / "cls.onnx", 8)
    (tmp_path / "labels.txt").write_text("blue\ngreen\nred\n", encoding="utf-8")
    img = Image(np.zeros((8, 8, 3), np.uint8)); img.data[:, :, 1] = 255      # BGR 中的绿色通道
    o = run_ok(reg, "dl.onnx_classifier", {"image": img}, {"model_path": str(model), "width": 8, "height": 8, "color": "bgr",
                                                           "labels_path": str(tmp_path / "labels.txt")}).outputs
    assert o["class_id"] == 1 and o["label"] == "green" and abs(sum(o["probs"]) - 1) < 1e-5 and o["score"] == max(o["probs"])
    o = run_ok(reg, "dl.onnx_classifier", {"image": img}, {"model_path": str(model), "width": 8, "height": 8, "color": "rgb"}).outputs
    assert o["class_id"] == 1 and o["label"] == "1"
    img.data[:] = 0; img.data[:, :, 0] = 255                                  # 蓝色：bgr 第 0 类，rgb 第 2 类
    assert run_ok(reg, "dl.onnx_classifier", {"image": img}, {"model_path": str(model), "width": 8, "height": 8, "color": "bgr"}).outputs["class_id"] == 0
    assert run_ok(reg, "dl.onnx_classifier", {"image": img}, {"model_path": str(model), "width": 8, "height": 8, "color": "rgb"}).outputs["class_id"] == 2


def test_dl_onnx_detector_decodes_boxes_and_nms(tmp_path):
    boxes = [(320, 320, 100, 50, 0, 0.9), (322, 321, 100, 50, 0, 0.6), (100, 100, 40, 40, 2, 0.8), (500, 500, 20, 20, 5, 0.1)]
    model = make_constant_detector(tmp_path / "det.onnx", boxes)
    (tmp_path / "coco.txt").write_text("\n".join(f"c{i}" for i in range(80)), encoding="utf-8")
    img = Image(np.zeros((640, 640, 3), np.uint8))
    o = run_ok(reg, "dl.onnx_detector", {"image": img}, {"model_path": str(model), "labels_path": str(tmp_path / "coco.txt"), "conf": 0.25, "iou": 0.45}).outputs
    assert o["count"] == 2 and o["best_label"] == "c0"
    d0 = o["detections"][0]
    assert (d0["x"], d0["y"], d0["w"], d0["h"], d0["class_id"]) == (270, 295, 100, 50, 0) and abs(d0["score"] - 0.9) < 1e-6
    assert o["detections"][1]["label"] == "c2" and isinstance(o["boxes"][0], Rect)
    o = run_ok(reg, "dl.onnx_detector", {"image": Image(np.zeros((480, 640, 3), np.uint8))}, {"model_path": str(model), "conf": 0.25}).outputs
    d = o["detections"][0]                                                    # letterbox: r=1, 竖向填充 80 像素
    assert (d["x"], d["y"]) == (270, 215)
    # 上游按固定 ROI 裁过的小图：输出框换回原始帧坐标（给 PLC 的），叠加层仍画在小图坐标里（和面板显示对得齐）
    cropped = Image(np.zeros((640, 640, 3), np.uint8), meta={"roi": [1000, 300, 640, 640]})
    nr = run_ok(reg, "dl.onnx_detector", {"image": cropped}, {"model_path": str(model), "conf": 0.25, "iou": 0.45})
    d0 = nr.outputs["detections"][0]
    assert (d0["x"], d0["y"]) == (1270, 595) and nr.outputs["boxes"][0] == Rect(1270, 595, 100, 50)
    drawn = [ov for ov in nr.overlays if ov.kind == "rect"]
    assert (drawn[0].geometry["x"], drawn[0].geometry["y"]) == (270, 295)


def test_script_python_template_custom_setup_state_and_errors():
    img = squares_bgr()
    o = run_ok(reg, "script.python", {"image": img}).outputs
    assert o["image"].is_gray and isinstance(o["out1"], float) and o["out2"] == 1
    code = ("def setup(state):\n    state['init'] = True\n"
            "def process(ctx, inputs, params, state):\n    state['n'] = state.get('n', 0) + 1\n    return {'out1': inputs['in1'] * 2, 'out2': state['n'], 'out3': state['init']}\n")
    nr, _, node = run_node(reg, "script.python", {"in1": 21}, {"code": code})
    assert nr.outputs["out1"] == 42 and nr.outputs["out2"] == 1 and nr.outputs["out3"] is True
    nr, _, _ = run_node(reg, "script.python", {}, {"code": "x = 1"})
    assert nr.status == NodeStatus.ERROR and "process" in nr.error
    nr, _, _ = run_node(reg, "script.python", {}, {"code": "def process(ctx, inputs, params, state):\n    raise ValueError('boom')\n"})
    assert nr.status == NodeStatus.ERROR and "boom" in nr.error
    nr, _, _ = run_node(reg, "script.python", {}, {"code": "def process(:\n"})
    assert nr.status == NodeStatus.ERROR


_BUGGY = ("def helper(x):\n"
          "    return x['a']\n"
          "\n"
          "def process(ctx, inputs, params, state):\n"
          "    return {'out1': helper({})}\n")


def test_script_error_names_the_script_line_and_source():
    """节点上的报错要说出脚本里哪一行、哪一句，不能只有一句 KeyError: 'a'。"""
    nr, _, node = run_node(reg, "script.python", {}, {"code": _BUGGY})
    assert nr.status == NodeStatus.ERROR
    assert nr.error.startswith("第 2 行 helper()：KeyError: 'a'") and "return x['a']" in nr.error
    assert "起因" not in nr.error
    assert node.script_error.lineno == 2 and node.script_error.source == _BUGGY


def test_script_error_log_shows_only_script_frames_with_source(caplog):
    with caplog.at_level("ERROR", logger="cvflow.engine"):
        run_node(reg, "script.python", {}, {"code": _BUGGY})
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "第 5 行，process()" in text and "return {'out1': helper({})}" in text
    assert "第 2 行，helper()" in text and "return x['a']" in text
    assert not any(r.exc_info for r in caplog.records)              # 框架内部的栈不再混进来
    assert "engine.py" not in text and "dl.py" not in text


def test_script_syntax_error_points_at_the_line():
    code = "def process(ctx, inputs, params, state):\n    x = (1,\n    return {}\n"
    nr, _, node = run_node(reg, "script.python", {}, {"code": code})
    assert nr.status == NodeStatus.ERROR and "语法错误" in nr.error and nr.error.startswith("第 ")
    assert "起因" not in nr.error and node.script_error.lineno is not None


def test_script_error_in_setup_and_module_level_code_has_line():
    nr, _, _ = run_node(reg, "script.python", {}, {"code": "x = 1\ny = 1 / 0\ndef process(c, i, p, s):\n    return {}\n"})
    assert nr.error.startswith("第 2 行：ZeroDivisionError")
    code = "def setup(state):\n    state['k'] = undefined_name\n\ndef process(c, i, p, s):\n    return {}\n"
    nr, _, _ = run_node(reg, "script.python", {}, {"code": code})
    assert nr.error.startswith("第 2 行 setup()：NameError")


def test_script_raising_node_error_keeps_its_own_message():
    """脚本自己 raise NodeError("…") 是写给操作员看的，原样给出，不加行号。"""
    code = "def process(ctx, inputs, params, state):\n    raise NodeError('没有找到目标')\n"
    nr, _, node = run_node(reg, "script.python", {}, {"code": code})
    assert nr.error == "没有找到目标" and node.script_error is None


def test_script_error_is_cleared_after_a_good_run():
    nr, r, node = run_node(reg, "script.python", {}, {"code": _BUGGY})
    assert node.script_error is not None
    node.set("code", "def process(ctx, inputs, params, state):\n    return {}\n")
    assert node.script_error is None


def test_two_script_nodes_with_the_same_name_have_distinct_filenames():
    a, b = reg.create("script.python", name="s"), reg.create("script.python", name="s")
    assert a.script_filename != b.script_filename


def test_script_print_and_log_go_to_the_log_panel(caplog):
    """打包后的界面没有控制台：print 和 log.* 都要进 cvflow 日志（日志面板），并带节点名。"""
    code = ("def process(ctx, inputs, params, state):\n"
            "    print('mean', 1.5)\n"
            "    log.warning('x=%s', 3)\n"
            "    log.info('100% done')\n"
            "    return {}\n")
    with caplog.at_level("INFO", logger="cvflow.script"):
        nr, _, node = run_node(reg, "script.python", {}, {"code": code})
    assert nr.status == NodeStatus.OK
    msgs = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "cvflow.script"]
    assert ("INFO", f"[{node.name}] mean 1.5") in msgs
    assert ("WARNING", f"[{node.name}] x=3") in msgs
    assert ("INFO", f"[{node.name}] 100% done") in msgs


def test_engine_run_node_reuses_upstream_outputs_of_the_last_run():
    """试运行：拿上一次运行里上游的输出，只重跑一个节点，不改 last_result、不动下游。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    from nodes_helpers import _Feeder
    g = Graph("trial")
    feeder = g.add_node(_Feeder({"in1": 21}))
    node = g.add_node(reg.create("script.python", values={
        "code": "def process(ctx, inputs, params, state):\n    return {'out1': inputs['in1'] * 2}\n"}))
    g.add_link(feeder.id, "in1", node.id, "in1")
    eng = Engine(g)
    r = eng.run()
    assert r.node_results[node.id].outputs["out1"] == 42
    node.set("code", "def process(ctx, inputs, params, state):\n    return {'out1': inputs['in1'] + 1}\n")
    trial = eng.run_node(node.id, r)
    assert trial.status == NodeStatus.OK and trial.outputs["out1"] == 22
    assert eng.last_result is r and r.node_results[node.id].outputs["out1"] == 42
    skipped = eng.run_node(node.id, None)                     # 还没运行过：上游没有结果
    assert skipped.status == NodeStatus.SKIPPED and "无结果" in skipped.error


def _calib_script(path, where: str) -> str:
    """读标定文件的脚本：在模块顶层读，或者在 setup(state) 里读。runs 数顶层 / setup 执行了几次。"""
    head = (f"import json, os\nPATH = {str(path)!r}\n"
            "def load():\n    print('load')\n    return json.load(open(PATH)) if os.path.exists(PATH) else None\n")
    if where == "top":
        return head + "K = load()\ndef process(ctx, inputs, params, state):\n    return {'out1': K}\n"
    return head + ("def setup(state):\n    state['K'] = load()\n"
                   "def process(ctx, inputs, params, state):\n    return {'out1': state['K']}\n")


@pytest.mark.parametrize("where", ["top", "setup"])
def test_script_rereads_files_on_trial_run_and_run_mode_but_not_on_every_trigger(tmp_path, caplog, where):
    """标定文件后来才生成 / 重新标定过：试运行、进入运行模式都要读到新的；连续触发不重复读。"""
    from cvflow.core import FlowRunner, Graph
    f = tmp_path / "calib.json"
    g = Graph("calib")
    node = g.add_node(reg.create("script.python", values={"code": _calib_script(f, where)}))
    r = FlowRunner(g)
    out = lambda res: res.node_results[node.id].outputs["out1"]                      # noqa: E731
    loads = lambda: sum(m.getMessage().endswith("] load") for m in caplog.records)   # noqa: E731
    with caplog.at_level("INFO", logger="cvflow.script"):
        assert out(r.run_once()) is None and loads() == 1
        f.write_text("1")
        assert out(r.run_once()) is None and loads() == 1           # 自动 / 连续运行：不重新读
        assert r.engine.run_node(node.id, None).outputs["out1"] == 1 and loads() == 2
        f.write_text("2")
        try:
            assert r.start() == [] and loads() == 3                 # 启动时就读好，不等第一个触发
            assert [out(r.trigger(wait=True, timeout=5)) for _ in range(3)] == [2, 2, 2] and loads() == 3
            f.write_text("3")
            assert out(r.trigger(wait=True, timeout=5)) == 2 and loads() == 3
        finally:
            r.stop()
        try:
            assert r.start() == [] and loads() == 4                 # 退出再进入运行模式
            assert out(r.trigger(wait=True, timeout=5)) == 3 and loads() == 4
        finally:
            r.stop()


def test_script_reload_keeps_state_and_reports_a_missing_file_at_start(tmp_path):
    from cvflow.core import FlowRunner, Graph
    f = tmp_path / "calib.json"
    f.write_text("1")
    code = (f"K = open({str(f)!r}).read()\n"
            "def process(ctx, inputs, params, state):\n"
            "    state['n'] = state.get('n', 0) + 1\n    return {'out1': K, 'out2': state['n']}\n")
    g = Graph("calib")
    node = g.add_node(reg.create("script.python", values={"code": code}))
    r = FlowRunner(g)
    r.run_once()
    r.engine.reload_nodes()
    assert r.run_once().node_results[node.id].outputs["out2"] == 2          # state 里的数据留着
    f.unlink()
    try:
        errors = r.start()
        assert len(errors) == 1 and "FileNotFoundError" in errors[0]        # 不能拿旧标定接着跑
        assert r.trigger(wait=True, timeout=5).node_results[node.id].status == NodeStatus.ERROR
        f.write_text("5")
        assert r.trigger(wait=True, timeout=5).node_results[node.id].outputs["out1"] == "5"   # 文件有了就恢复
    finally:
        r.stop()


def test_script_reload_skips_disabled_nodes_and_nodes_outside_the_branch():
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph("reload")
    a, b, c = (g.add_node(reg.create("script.python", name=n)) for n in "abc")
    other = g.add_node(reg.create("logic.get_variable"))
    c.set_enabled(False)
    eng = Engine(g)
    assert eng.reload_nodes() == [a, b]
    assert eng.reload_nodes({b.id, c.id, other.id}) == [b]


def test_script_reload_while_branches_run_concurrently():
    """几条支路同时跑到同一个脚本节点、同时又在要求重新加载：不能拿到空的或执行了一半的脚本。"""
    import threading
    node = reg.create("script.python", values={
        "code": "import time\nA = 1\ntime.sleep(0.001)\nB = 2\n"
                "def process(ctx, inputs, params, state):\n    return {'out1': A + B}\n"})
    bad = []

    def work():
        for _ in range(60):
            node.reload()
            try:
                if node.process(None, {}) != {"out1": 3}:
                    bad.append("wrong output")
            except Exception as e:                       # noqa: BLE001
                bad.append(repr(e))
    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert bad == []


def test_script_reload_requested_during_loading_is_not_lost():
    """正在加载时又要求重新加载（这次读到的可能还是旧文件）：下一次执行要再来一遍。"""
    node = reg.create("script.python", values={
        "code": "def setup(state):\n    state['loads'] = state.get('loads', 0) + 1\n"
                "    hook = state.pop('hook', None)\n    hook and hook()\n"
                "def process(ctx, inputs, params, state):\n    return {'out1': state['loads']}\n"})
    node.state["hook"] = node.reload
    assert [node.process(None, {})["out1"] for _ in range(3)] == [1, 2, 2]


# =============================================================== Logic
@pytest.mark.parametrize("op,value,params,expected", [
    ("in_range", 5, {"low": 0, "high": 10}, True), ("in_range", 11, {"low": 0, "high": 10}, False),
    ("==", 3, {"low": 3}, True), ("!=", 3, {"low": 3}, False), ("<", 2, {"low": 3}, True), ("<=", 3, {"low": 3}, True),
    (">", 3, {"low": 3}, False), (">=", 3, {"low": 3}, True), ("is_true", 0, {}, False), ("is_true", "x", {}, True),
    ("contains", "ABC-1", {"text": "BC"}, True), ("==", "A1", {"text": "A1"}, True), ("!=", "A1", {"text": "A2"}, True),
])
def test_logic_judge_operators(op, value, params, expected):
    nr, r, _ = run_node(reg, "logic.judge", {"value": value}, {"op": op, "name": "t", **params})
    assert nr.outputs["ok"] is expected and nr.outputs["value"] == value
    assert r.judgement is expected and nr.status == (NodeStatus.OK if expected else NodeStatus.NG)
    assert (nr.outputs["reason"] == "") == expected


def test_logic_expression_math_vars_and_safety():
    assert run_ok(reg, "logic.expression", {"a": 3, "b": 4}, {"expression": "sqrt(a**2 + b**2)"}).outputs["value"] == 5
    assert run_ok(reg, "logic.expression", {"a": [1, 2, 3]}, {"expression": "len(a) + max(a)"}).outputs["value"] == 6
    assert run_ok(reg, "logic.expression", {"a": 1}, {"expression": "1.0 if a == 1 else 0.0"}).outputs["value"] == 1.0
    assert run_ok(reg, "logic.expression", {"a": 1}, {"expression": "round(pi, 2)"}).outputs["value"] == 3.14
    for bad in ("__import__('os')", "open('x')", "a.__class__"):
        nr, _, _ = run_node(reg, "logic.expression", {"a": 1}, {"expression": bad})
        assert nr.status == NodeStatus.ERROR, bad
    nr, _, _ = run_node(reg, "logic.expression", {"a": 1}, {"expression": "a / 0"})
    assert nr.status == NodeStatus.ERROR


def test_logic_variables_roundtrip_and_default():
    from cvflow.core import FlowRunner, Graph
    g = Graph()
    c = g.add_node(reg.create("source.constant", values={"kind": "int", "value": "42"}))
    s = g.add_node(reg.create("logic.set_variable", values={"name": "v1"}))
    gt = g.add_node(reg.create("logic.get_variable", values={"name": "v1", "default": "none"}))
    g.add_link(c.id, "value", s.id, "value"); g.add_link(s.id, "value", gt.id, "value") if gt.get_input_port("value") else None
    runner = FlowRunner(g)
    r = runner.run_once()
    assert r.variables["v1"] == 42 and r.node_results[s.id].outputs["value"] == 42
    assert runner.run_once().node_results[gt.id].outputs["value"] == 42
    assert run_ok(reg, "logic.get_variable", values={"name": "missing", "default": "d"}).outputs["value"] == "d"


def test_logic_format_specs_and_errors():
    assert run_ok(reg, "logic.format", {"a": 3, "b": 2.345, "c": "x"}, {"template": "R,{a:03d},{b:.1f},{c}"}).outputs["text"] == "R,003,2.3,x"
    assert run_ok(reg, "logic.format", {}, {"template": "run{run_id}"}).outputs["text"] == "run1"
    nr, _, _ = run_node(reg, "logic.format", {"a": 1}, {"template": "{zzz}"})
    assert nr.status == NodeStatus.ERROR and "模板" in nr.error


def test_logic_gate_pass_block_invert():
    nr, _, _ = run_node(reg, "logic.gate", {"condition": True, "value": 7})
    assert nr.status == NodeStatus.OK and nr.outputs["value"] == 7
    nr, _, _ = run_node(reg, "logic.gate", {"condition": 0, "value": 7})
    assert nr.status == NodeStatus.SKIPPED and "value" not in nr.outputs
    nr, _, _ = run_node(reg, "logic.gate", {"condition": 0, "value": 7}, {"invert": True})
    assert nr.status == NodeStatus.OK and nr.outputs["value"] == 7


def test_logic_delay_waits():
    t0 = time.perf_counter()
    nr = run_ok(reg, "logic.delay", {"value": "x"}, {"ms": 120})
    assert nr.outputs["value"] == "x" and time.perf_counter() - t0 >= 0.11 and nr.time_ms >= 110


def test_logic_counter_increments_conditionally_and_resets():
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    g = Graph(); n = g.add_node(reg.create("logic.counter")); eng = Engine(g)
    assert [eng.run().node_results[n.id].outputs["count"] for _ in range(3)] == [1, 2, 3]
    n.set("reset", True)
    assert eng.run().node_results[n.id].outputs["count"] == 1 and n.get("reset") is False
    g2 = Graph(); c = g2.add_node(reg.create("source.constant", values={"kind": "bool", "value": "false"}))
    n2 = g2.add_node(reg.create("logic.counter")); g2.add_link(c.id, "value", n2.id, "count_if"); eng2 = Engine(g2)
    assert eng2.run().node_results[n2.id].outputs["count"] == 0
    c.set("value", "true")
    assert eng2.run().node_results[n2.id].outputs["count"] == 1


# =============================================================== Output
def test_output_publish_names_linked_only():
    nr, r, _ = run_node(reg, "output.publish", {"a": 1, "c": "z"}, {"name_a": "count", "name_c": "code"})
    assert r.outputs == {"count": 1, "code": "z"} and nr.outputs == {}


def test_output_render_draws_overlays_and_stamp():
    from cvflow.core import DataType, Graph, Node, Overlay, Port
    from cvflow.core.engine import Engine

    class Src(Node):
        type_id = "bb.src"; outputs = [Port("image", DataType.IMAGE)]
        def process(self, ctx, inputs):
            ctx.add_overlay(Overlay.rect(Rect(5, 5, 50, 50), "#ff0000")); ctx.add_overlay(Overlay.circle(__import__("cvflow.core", fromlist=["Circle"]).Circle(100, 100, 20), "#00ff00"))
            ctx.judge(False, "x"); return {"image": squares_gray()}
    g = Graph(); s = g.add_node(Src()); rnd = g.add_node(reg.create("output.render", values={"thickness": 2}))
    g.add_link(s.id, "image", rnd.id, "image")
    out = Engine(g).run().node_results[rnd.id].outputs["image"].data
    assert out.ndim == 3 and (out[5:56, 5] == (0, 0, 255)).all(axis=1).sum() > 40 and tuple(out[100, 120]) == (0, 255, 0)
    assert (out[5:35, 5:60] == (0, 0, 255)).all(axis=2).any()                   # NG 印章为红色
    g2 = Graph(); s2 = g2.add_node(Src()); rnd2 = g2.add_node(reg.create("output.render", values={"stamp_result": False}))
    g2.add_link(s2.id, "image", rnd2.id, "image")
    out2 = Engine(g2).run().node_results[rnd2.id].outputs["image"].data
    assert not (out2[8:28, 8:40] == (0, 0, 255)).all(axis=2).any()


def test_output_save_image_modes_formats_and_name(tmp_path):
    img = squares_bgr()
    for fmt in ("png", "jpg", "bmp"):
        nr = run_ok(reg, "output.save_image", {"image": img}, {"directory": str(tmp_path), "format": fmt, "subfolder_by_result": False})
        assert Path(nr.outputs["path"]).suffix == f".{fmt}" and Path(nr.outputs["path"]).is_file()
    nr = run_ok(reg, "output.save_image", {"image": img, "name": "part7"},
                {"directory": str(tmp_path), "prefix": "x_", "subfolder_by_result": True, "naming": "none"})
    assert nr.outputs["path"].endswith("x_part7.png") and (tmp_path / "OK" / "x_part7.png").is_file()
    assert run_ok(reg, "output.save_image", {"image": img}, {"directory": str(tmp_path), "when": "ng_only"}).outputs["path"] == ""
    assert run_ok(reg, "output.save_image", {"image": img}, {"directory": str(tmp_path), "when": "ok_only"}).outputs["path"] != ""


def _save_runner(tmp_path, values: dict, judge_ng: bool = False):
    """同一个存图节点反复运行：序号要接着数，所以不能每次都新建节点。返回 (跑一次的函数, 节点)。"""
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    from nodes_helpers import _Feeder

    class _Judge(_Feeder):
        def process(self, ctx, inputs):
            if judge_ng:
                ctx.judge(False, "forced")
            return super().process(ctx, inputs)

    g = Graph("save")
    img = squares_bgr()
    img.timestamp = 1_760_000_000.345678                 # 固定的采集时间：文件名里的时间可以精确断言
    feed = g.add_node(_Judge({"image": img, "name": "A1"}))
    node = g.add_node(reg.create("output.save_image", values={"directory": str(tmp_path), "subfolder_by_result": False, **values}))
    g.add_link(feed.id, "image", node.id, "image")
    if values.get("_link_name"):
        g.add_link(feed.id, "name", node.id, "name")
    eng = Engine(g)
    return (lambda: eng.run().node_results[node.id].outputs), node


def test_output_save_image_time_suffix_uses_capture_time_and_format(tmp_path):
    """默认按采集时间命名，精确到毫秒；时间格式可改；撞名不覆盖而是加尾号。"""
    from datetime import datetime
    run, node = _save_runner(tmp_path, {"prefix": "S1_"})
    expect = datetime.fromtimestamp(1_760_000_000.345678).strftime("%Y%m%d_%H%M%S") + "_345"
    o = run()
    assert Path(o["path"]).name == f"S1_{expect}.png" and o["index"] == 0
    assert Path(run()["path"]).name == f"S1_{expect}-1.png"                       # 同一时间再存：加尾号，不覆盖
    node.set("time_format", "%H%M%S")
    assert Path(run()["path"]).name == "S1_" + datetime.fromtimestamp(1_760_000_000.345678).strftime("%H%M%S") + ".png"
    node.set("time_format", "%Q")                                                   # 写坏的格式退回默认，存图不失败
    assert Path(run()["path"]).name.startswith("S1_" + expect[:8])


def test_output_save_image_index_suffix_counts_pads_wraps_and_persists(tmp_path):
    """序号从起始值开始、按位数补零、到上限回头循环覆盖；计数记在节点状态里，重新加载方案接着数；没存图不消耗序号。"""
    run, node = _save_runner(tmp_path, {"naming": "index", "index_start": 7, "index_digits": 3, "index_max": 9})
    names = [Path(run()["path"]).name for _ in range(4)]
    assert names == ["007.png", "008.png", "009.png", "007.png"]                    # 到 9 之后回到 7 覆盖
    assert (tmp_path / "007.png").is_file() and not (tmp_path / "010.png").exists()
    assert node.state["next_index"] == 8
    clone = reg.node_from_dict(node.to_dict())                                      # 随方案保存的状态
    assert clone.state["next_index"] == 8 and clone._next_index() == 8
    node.set("index_start", 100)                                                     # 改起始序号：从头数
    assert Path(run()["path"]).name == "100.png"
    node.set("index_max", 0); node.set("index_digits", 2)
    assert [Path(run()["path"]).name for _ in range(2)] == ["101.png", "102.png"]   # 不限上限；位数不够照实写
    run_ng, _ = _save_runner(tmp_path / "ng", {"naming": "index", "when": "ng_only"})
    assert run_ng() == {"path": "", "index": 0}                                     # 条件不满足：不存、也不占序号
    run_ng2, _ = _save_runner(tmp_path / "ng2", {"naming": "index", "when": "ng_only"}, judge_ng=True)
    o = run_ng2()
    assert Path(o["path"]).name == "0001.png" and o["index"] == 1


def test_output_save_image_name_input_sits_between_prefix_and_suffix(tmp_path):
    run, _ = _save_runner(tmp_path, {"prefix": "P_", "naming": "time_index", "_link_name": True})
    name = Path(run()["path"]).name
    assert name.startswith("P_A1_") and name.endswith("_345_0001.png")


def test_output_log_passthrough():
    assert run_ok(reg, "output.log", {"value": 3.5}, {"prefix": "v=", "level": "warning"}).outputs["value"] == 3.5


def test_output_comm_send_and_modbus_write_with_manager():
    from cvflow.comm import CommManager, set_manager
    from cvflow.core import EventBus
    mgr = CommManager(EventBus())
    dev = mgr.add_device("plc", "modbus_tcp_server", {"host": "127.0.0.1", "port": 0}); dev.connect()
    tcp = mgr.add_device("hmi", "tcp_server", {"host": "127.0.0.1", "port": 0}); tcp.connect()
    set_manager(mgr)
    try:
        nr = run_ok(reg, "output.modbus_write", {"value": 12.5}, {"device": "plc", "address": "30", "kind": "float32"})
        assert nr.outputs["ok"] is True and dev.read_value(30, "float32") == 12.5
        assert run_ok(reg, "output.modbus_write", {"value": 3}, {"device": "plc", "address": "5", "kind": "int16", "scale": 10}).outputs["ok"] and dev.read_value(5) == 30
        assert run_ok(reg, "output.modbus_write", {"value": 1}, {"device": "nope", "address": "0"}).outputs["ok"] is False
        assert run_ok(reg, "output.comm_send", {"text": "hi"}, {"device": "hmi"}).outputs["sent"] is True   # 无客户端时静默丢弃
        assert run_ok(reg, "output.comm_send", {"text": "hi"}, {"device": "nope"}).outputs["sent"] is False
    finally:
        set_manager(None); mgr.shutdown()
    nr, _, _ = run_node(reg, "output.comm_send", {"text": "hi"}, {"device": "hmi"})
    assert nr.status == NodeStatus.ERROR


# =============================================================== Plugins
def test_learning_bandit_threshold_converges_and_freezes():
    from cvflow.core import Graph
    from cvflow.core.engine import Engine
    node = reg.create("learning.bandit_threshold", values={"low": 100, "high": 120, "step": 10, "epsilon": 0.0, "learning_rate": 0.5})
    g = Graph(); g.add_node(node); eng = Engine(g)
    from nodes_helpers import _Feeder
    rewards = {100: 0.0, 110: 1.0, 120: 0.2}
    for arm in (100, 110, 120, 110, 110):
        node.state["last_arm"] = arm
        f = _Feeder({"reward": rewards[arm]}); g.add_node(f); g.add_link(f.id, "reward", node.id, "reward")
        eng.run(); g.remove_node(f.id)
    out = eng.run().node_results[node.id].outputs
    assert out["best"] == 110 and out["threshold"] == 110 and out["q_values"]["110"] > out["q_values"]["120"] > out["q_values"]["100"]
    node.set("frozen", True); q = dict(node.state["q"])
    f = _Feeder({"reward": 0.0}); g.add_node(f); g.add_link(f.id, "reward", node.id, "reward")
    o = eng.run().node_results[node.id].outputs
    assert o["threshold"] == 110 and o["explore"] is False and node.state["q"] == q


def test_learning_torch_template_reports_missing_torch_cleanly():
    pytest.importorskip("numpy")
    try:
        import torch  # noqa: F401
        pytest.skip("torch 已安装")
    except ImportError:
        pass
    nr, _, _ = run_node(reg, "learning.torch_template", {"image": squares_bgr()})
    assert nr.status == NodeStatus.ERROR and "torch" in nr.error.lower()


# ---- 轨迹节点：不自己裁剪，坐标按送进来那张图的原点换回原始帧（见 trajectory_node._to_canvas / decode） ----
def _traj_canvas(values: dict, w: int, h: int, meta: dict | None = None):
    """直接问节点：这张图它会按什么缩放比送进网络、输出坐标要加回哪个原点。"""
    node = reg.create("dl.onnx_trajectory", values=values)
    _, m = node._to_canvas(Image(np.zeros((h, w, 3), np.uint8), meta=meta or {}))
    return m


def test_traj_has_no_crop_roi_of_its_own():
    """裁剪只在「裁剪 ROI」节点上做；轨迹节点不再带"裁剪区 ROI"，老方案里的这个参数读进来会被忽略。"""
    node = reg.create("dl.onnx_trajectory")
    assert all(p.kind != "rect" for p in node.params)
    old = reg.node_from_dict({"id": "t", "type": "dl.onnx_trajectory",
                              "values": {"roi": {"x": 0, "y": 0, "w": 1280, "h": 1024}, "width": 628, "height": 768}})
    assert (old.get("width"), old.get("height")) == (628, 768) and "roi" not in old.values


def test_traj_matching_size_passes_through_and_mismatch_scales_with_warning():
    vals = {"width": 1280, "height": 1024}
    ok = _traj_canvas(vals, 1280, 1024)
    assert ok["scale"] == (1.0, 1.0) and ok["origin"] == (0, 0) and not ok["warn"]
    big = _traj_canvas(vals, 1920, 1440)
    assert big["scale"] == (1280 / 1920, 1024 / 1440) and "整图缩放" in big["warn"] and "1280/1024" in big["warn"]
    small = _traj_canvas(vals, 640, 512)
    assert small["scale"] == (2.0, 2.0) and small["warn"]


def test_traj_takes_origin_from_upstream_crop():
    m = _traj_canvas({"width": 628, "height": 768}, 628, 768, meta={"roi": [300, 200, 628, 768]})
    assert m["origin"] == (300, 200) and m["scale"] == (1.0, 1.0) and not m["warn"]


class _Ctx:
    """decode 用到的最小上下文：收叠加层、收判定、收日志。"""

    def __init__(self):
        self.overlays, self.judged, self.logs = [], [], []

    def add_overlay(self, ov):
        self.overlays.append(ov)

    def judge(self, ok, reason=""):
        self.judged.append((ok, reason))

    def log(self, msg, level="info"):
        self.logs.append((level, msg))


def test_traj_outputs_original_frame_points_but_draws_on_the_cropped_image():
    """上游裁过：输出给 PLC 的点是原始帧坐标，叠加层却画在送进来的小图上——面板显示的就是这张小图。"""
    node = reg.create("dl.onnx_trajectory", values={"width": 4, "height": 4, "num_points": 3, "conf": 0.5})
    img = Image(np.zeros((4, 4, 3), np.uint8), meta={"roi": [100, 50, 4, 4]})
    _, meta = node._to_canvas(img)
    outs = [np.array([[0, 0], [2, 2], [4, 4]], np.float32), np.array([[1, 1]], np.float32), np.array([0.9], np.float32)]
    ctx = _Ctx()
    o = node.decode(ctx, outs, meta, img)
    assert o["points"] == [[100, 50], [102, 52], [104, 54]] and o["aux"] == [[101, 51]]
    assert o["start"] == Point(100, 50) and o["end"] == Point(104, 54) and o["valid"] and abs(o["length"] - 2 * 2 ** 1.5) < 1e-4
    drawn = [tuple(p) for ov in ctx.overlays if ov.kind == "points" for p in ov.geometry["points"]]
    assert set(drawn) == {(0, 0), (2, 2), (4, 4), (1, 1)}                           # 小图坐标，不带原点
    lines = [ov.geometry for ov in ctx.overlays if ov.kind == "line"]
    assert lines[0] == {"x1": 0, "y1": 0, "x2": 2, "y2": 2}
    assert ctx.judged == [(True, "轨迹不可执行（空夹具/遮挡/刀已插入）")] and not ctx.logs
    # 上游没裁：两套坐标相同，行为和以前一样
    plain = Image(np.zeros((4, 4, 3), np.uint8))
    o2 = node.decode(_Ctx(), outs, node._to_canvas(plain)[1], plain)
    assert o2["points"] == [[0, 0], [2, 2], [4, 4]]


def test_traj_mismatched_input_still_maps_back_through_scale_and_origin():
    """尺寸对不上会整图缩放并每次提醒；换算仍然先除缩放比、再加原点。"""
    node = reg.create("dl.onnx_trajectory", values={"width": 4, "height": 4, "num_points": 2, "conf": 0.5})
    img = Image(np.zeros((8, 8, 3), np.uint8), meta={"roi": [10, 20, 8, 8]})
    _, meta = node._to_canvas(img)
    ctx = _Ctx()
    o = node.decode(ctx, [np.array([[0, 0], [4, 4]], np.float32)], meta, img)
    assert o["points"] == [[10, 20], [18, 28]] and ctx.logs and ctx.logs[0][0] == "warning" and "8×8" in ctx.logs[0][1]
