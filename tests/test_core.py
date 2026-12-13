import json
import time

import pytest

from cvflow.core import (DataType, EventBus, FlowRunner, Graph, GraphError, Node, NodeStatus, Param,
                         Port, Solution, Trigger, TriggerSource, events)
from cvflow.core.engine import Engine


def test_param_coercion():
    p = Param("k", 5, "int", min=1, max=9)
    assert p.coerce("12") == 9 and p.coerce(0.4) == 1
    assert Param("b", False, "bool").coerce("true") is True
    assert Param("e", "a", "enum", choices=["a", "b"]).coerce("zzz") == "a"
    assert Param("r", None, "rect").coerce({"x": 1, "y": 2, "w": 3, "h": 4})["angle"] == 0.0


def test_node_roundtrip(reg):
    n = reg.create("preprocess.threshold", values={"thresh": 77, "method": "otsu"})
    n.position = [10, 20]
    d = json.loads(json.dumps(n.to_dict()))
    m = reg.node_from_dict(d)
    assert m.get("thresh") == 77 and m.get("method") == "otsu" and m.position == [10, 20] and m.id == n.id


def test_graph_links_and_cycles(reg):
    g = Graph("t")
    a = g.add_node(reg.create("source.constant", values={"kind": "float", "value": "3"}))
    b = g.add_node(reg.create("logic.expression", values={"expression": "a * 2"}))
    c = g.add_node(reg.create("logic.expression", values={"expression": "a + 1"}))
    g.add_link(a.id, "value", b.id, "a")
    g.add_link(b.id, "value", c.id, "a")
    with pytest.raises(GraphError):
        g.add_link(c.id, "value", b.id, "b")  # cycle
    with pytest.raises(GraphError):
        g.add_link(a.id, "value", a.id, "a")  # self link
    img = g.add_node(reg.create("preprocess.blur"))
    g.add_link(a.id, "value", img.id, "image")  # ANY -> IMAGE is allowed (checked at run time)
    order = g.topological_order()
    assert order[0] == a.id and order.index(b.id) < order.index(c.id)
    # replacing a link on the same input
    d = g.add_node(reg.create("source.constant", values={"kind": "float", "value": "10"}))
    g.add_link(d.id, "value", b.id, "a")
    assert len([l for l in g.links if l.dst_node == b.id and l.dst_port == "a"]) == 1
    g.remove_node(b.id)
    assert all(b.id not in (l.src_node, l.dst_node) for l in g.links)


def test_type_mismatch(reg):
    g = Graph()
    s = g.add_node(reg.create("logic.format"))  # outputs STRING
    t = g.add_node(reg.create("preprocess.blur"))  # input IMAGE
    with pytest.raises(GraphError):
        g.add_link(s.id, "text", t.id, "image")


def test_engine_pipeline_and_judge(reg):
    g = Graph("judge")
    a = g.add_node(reg.create("source.constant", values={"kind": "float", "value": "7"}))
    e = g.add_node(reg.create("logic.expression", values={"expression": "a * 2"}))
    j = g.add_node(reg.create("logic.judge", values={"op": "in_range", "low": 0, "high": 10}))
    g.add_link(a.id, "value", e.id, "a")
    g.add_link(e.id, "value", j.id, "value")
    r = Engine(g).run()
    assert r.ok and r.judgement is False and r.status_text == "NG"
    assert r.node_results[j.id].status == NodeStatus.NG
    j.set("high", 20)
    r = Engine(g).run()
    assert r.passed and r.status_text == "OK"


def test_engine_error_isolation(reg):
    g = Graph("iso")
    a = g.add_node(reg.create("source.constant", values={"kind": "float", "value": "1"}))
    bad = g.add_node(reg.create("logic.expression", values={"expression": "a / 0"}))
    after_bad = g.add_node(reg.create("logic.expression", values={"expression": "a + 1"}))
    good = g.add_node(reg.create("logic.expression", values={"expression": "a + 1"}))
    g.add_link(a.id, "value", bad.id, "a")
    g.add_link(bad.id, "value", after_bad.id, "a")
    g.add_link(a.id, "value", good.id, "a")
    r = Engine(g).run()
    assert not r.ok and r.status_text == "ERROR"
    assert r.node_results[bad.id].status == NodeStatus.ERROR
    assert r.node_results[after_bad.id].status == NodeStatus.SKIPPED
    assert r.node_results[good.id].status == NodeStatus.OK and r.node_results[good.id].outputs["value"] == 2


def test_gate_skips_downstream(reg):
    g = Graph("gate")
    c = g.add_node(reg.create("source.constant", values={"kind": "bool", "value": "false"}))
    v = g.add_node(reg.create("source.constant", values={"kind": "int", "value": "5"}))
    gate = g.add_node(reg.create("logic.gate"))
    down = g.add_node(reg.create("logic.expression", values={"expression": "a"}))
    g.add_link(c.id, "value", gate.id, "condition")
    g.add_link(v.id, "value", gate.id, "value")
    g.add_link(gate.id, "value", down.id, "a")
    r = Engine(g).run()
    assert r.ok and r.node_results[gate.id].status == NodeStatus.SKIPPED
    assert r.node_results[down.id].status == NodeStatus.SKIPPED
    c.set("value", "true")
    r = Engine(g).run()
    assert r.node_results[down.id].outputs["value"] == 5


def test_node_results_record_when_each_node_ran(reg):
    """每个节点的结果带着几点跑完的（界面上和耗时写在一起，看它到底跑没跑）；跳过的也有。"""
    g = Graph("when")
    a = g.add_node(reg.create("source.constant", values={"kind": "float", "value": "1"}))
    e = g.add_node(reg.create("logic.expression", values={"expression": "a + 1"}))
    t = g.add_node(reg.create("preprocess.threshold"))            # 必填输入没接：跳过
    g.add_link(a.id, "value", e.id, "a")
    eng = Engine(g)
    t0 = time.time()
    r1 = eng.run()
    t1 = time.time()
    for nid in (a.id, e.id, t.id):
        assert t0 <= r1.node_results[nid].finished_at <= t1
    assert r1.node_results[a.id].finished_at <= r1.node_results[e.id].finished_at   # 按执行顺序
    time.sleep(0.01)
    r2 = eng.run()
    assert r2.node_results[e.id].finished_at > r1.node_results[e.id].finished_at
    solo = eng.run_node(e.id, r2)                                   # 脚本试运行也记
    assert solo.finished_at >= r2.node_results[e.id].finished_at


def test_unconnected_required_input_is_skipped(reg):
    g = Graph()
    t = g.add_node(reg.create("preprocess.threshold"))
    r = Engine(g).run()
    assert r.ok and r.node_results[t.id].status == NodeStatus.SKIPPED
    assert "未连接" in r.node_results[t.id].error


def test_runner_threaded_and_timer(reg):
    bus = EventBus()
    seen = []
    bus.subscribe(events.RUN_FINISHED, lambda result: seen.append(result.run_id))
    g = Graph("rt")
    a = g.add_node(reg.create("source.constant", values={"kind": "int", "value": "1"}))
    cnt = g.add_node(reg.create("logic.counter"))
    g.add_link(a.id, "value", cnt.id, "count_if")
    runner = FlowRunner(g, bus=bus)
    assert runner.trigger() is None  # not started -> ignored
    runner.start()
    try:
        r = runner.trigger(Trigger(TriggerSource.COMM, message="GO"), wait=True, timeout=5)
        assert r is not None and r.node_results[cnt.id].outputs["count"] == 1
        runner.set_continuous(0.02)
        time.sleep(0.3)
        assert runner.stats.count >= 3
        runner.set_continuous(None)
    finally:
        runner.stop()
    assert not runner.running and len(seen) == runner.stats.count
    assert cnt.state["count"] == runner.stats.count  # state persisted across runs


# =============================================================== 触发节点（路径入口）
def build_two_paths(reg, images_dir):
    """两条互相独立的路：触发 → 采集 → 发布（发布是两路共用的汇报节点）。"""
    g = Graph("paths")
    t1 = g.add_node(reg.create("source.trigger", name="触发A"))
    t2 = g.add_node(reg.create("source.trigger", name="触发B"))
    a = g.add_node(reg.create("source.image_folder", name="采集A", values={"directory": str(images_dir)}))
    b = g.add_node(reg.create("source.image_folder", name="采集B", values={"directory": str(images_dir)}))
    pub = g.add_node(reg.create("output.publish", name="发布", values={"name_a": "pa", "name_b": "pb"}))
    g.add_link(t1.id, "trigger", a.id, "trigger")
    g.add_link(t2.id, "trigger", b.id, "trigger")
    g.add_link(a.id, "path", pub.id, "a")
    g.add_link(b.id, "path", pub.id, "b")
    return g, t1, t2, a, b, pub


def test_trigger_node_splits_the_flow_into_paths(reg, images_dir):
    """「触发」节点的 trigger 接到采集节点上，就声明了一条路。"""
    g, t1, t2, a, b, pub = build_two_paths(reg, images_dir)
    assert set(g.trigger_entries()) == {t1.id, t2.id}
    assert g.trigger_owner(a.id) == t1.id and g.trigger_owner(b.id) == t2.id
    assert g.trigger_owner(t1.id) == t1.id
    assert g.trigger_owner(pub.id) is None                  # 两路共用的节点不归任何一路
    path_a = g.trigger_path(t1.id)
    assert path_a == {t1.id, a.id, pub.id}                  # 本路 + 共用的下游
    assert t2.id not in path_a and b.id not in path_a       # 另一路一个都不跑
    assert g.trigger_path(t2.id) == {t2.id, b.id, pub.id}


def test_trigger_node_without_links_is_just_trigger_data(reg):
    """没往下游接的「触发」节点只是在读本次触发的参数，不切分流程（老方案的行为不变）。"""
    g = Graph("one")
    t = g.add_node(reg.create("source.trigger", name="触发数据"))
    c = g.add_node(reg.create("source.constant"))
    assert g.trigger_entries() == [] and g.trigger_owner(t.id) is None
    runner = FlowRunner(g)
    assert runner.branch_only(t.id) is None                 # 整条流程照常跑
    assert runner.branch_only(c.id) is None


def test_trigger_node_runs_only_its_own_path(reg, images_dir):
    """触发一路：这一路的采集与下游执行，别的路这一轮根本不进场（相机不会被白取一帧）。"""
    g, t1, t2, a, b, pub = build_two_paths(reg, images_dir)
    runner = FlowRunner(g)
    assert runner.branch_only(t1.id) == {t1.id, a.id, pub.id}
    r = runner.trigger_source(t1.id, Trigger(TriggerSource.COMM, message="GO"), wait=True, timeout=10)
    assert r is not None
    assert r.node_results[a.id].status == NodeStatus.OK
    assert r.node_results[t1.id].outputs["trigger"] is True
    assert b.id not in r.node_results and t2.id not in r.node_results
    assert r.node_results[pub.id].status == NodeStatus.OK    # 共用的下游跟着这一路跑
    assert r.outputs.get("pa") and not r.outputs.get("pb")
    runner.stop()


def test_trigger_node_path_survives_a_renamed_node(reg, images_dir):
    """路径是按连线算的，和节点名无关（规则里存的是 id，改名也不受影响）。"""
    g, t1, t2, a, b, pub = build_two_paths(reg, images_dir)
    a.name = "采集A（改过名）"
    assert g.trigger_path(t1.id) == {t1.id, a.id, pub.id}


def test_graph_drops_links_whose_ports_are_gone(reg, caplog):
    """老方案里连到已经不存在的端口上的线：丢掉那根线继续打开，而不是整个方案打不开。

    节点的端口会随版本变（比如「触发」节点收掉了那几个数据输出），为此让 Solution.load
    整个失败太重——用户会以为方案文件坏了。
    """
    doc = {"name": "old", "nodes": [
        {"id": "t1", "type": "source.trigger", "name": "触发", "values": {}},
        {"id": "p1", "type": "output.publish", "name": "发布", "values": {}}],
        "links": [{"src": ["t1", "request_id"], "dst": ["p1", "a"]},      # 端口没了
                  {"src": ["t1", "trigger"], "dst": ["p1", "b"]}]}        # 这根还在
    with caplog.at_level("WARNING", logger="cvflow.graph"):
        g = Graph.from_dict(doc, reg)
    assert set(g.nodes) == {"t1", "p1"}
    assert [l.src_port for l in g.links] == ["trigger"]
    assert any("已失效" in r.getMessage() for r in caplog.records)


def test_event_bus_wildcard():
    bus = EventBus()
    got = []
    bus.subscribe("*", lambda event, **kw: got.append((event, kw)))
    bus.subscribe("x", lambda **kw: got.append(("direct", kw)))
    bus.emit("x", a=1)
    assert ("x", {"a": 1}) in got and ("direct", {"a": 1}) in got


def test_solution_roundtrip(tmp_path, reg, plugins_dir):
    sol = Solution("demo")
    g = sol.add_flow(name="main")
    a = g.add_node(reg.create("source.constant", values={"kind": "float", "value": "2"}))
    e = g.add_node(reg.create("logic.expression", values={"expression": "a ** 2"}))
    g.add_link(a.id, "value", e.id, "a")
    sol.variables.define("product", "A1", "string")
    sol.comm_config = {"devices": [{"name": "plc", "kind": "tcp_server", "config": {"port": 0}}],
                       "receive_rules": [], "send_rules": []}
    sol.plugin_dirs = [str(plugins_dir)]
    p = tmp_path / "s.json"
    sol.save(p)
    s2 = Solution.load(p)
    assert s2.name == "demo" and "main" in s2.flows and s2.variables.get("product") == "A1"
    assert s2.comm_config["devices"][0]["name"] == "plc"
    r = Engine(s2.flows["main"]).run()
    assert r.node(e.name).outputs["value"] == 4
    assert reg.has("learning.bandit_threshold")  # loaded from plugin_dirs


def test_solution_records_the_folder_of_plugin_nodes_it_uses(tmp_path, reg):
    """插件在别处加载过（另一个方案、启动时自动加载），这个方案只是用了它的节点：存盘时要把
    插件所在的文件夹记进方案，否则重开软件后这个方案会因为"未知的节点类型"打不开。"""
    plug = tmp_path / "my_plugins"; plug.mkdir()
    (plug / "hello.py").write_text(
        "from cvflow.core import Node, Port, DataType\n"
        "class Hello(Node):\n    type_id='coretest.hello'; category='t'; label='hello'\n"
        "    outputs=[Port('v', DataType.INT)]\n    def process(self, ctx, inputs):\n        return {'v': 7}\n",
        encoding="utf-8")
    reg.load_plugin_dir(plug)                            # 不经过任何方案
    try:
        sol = Solution("uses_plugin")
        g = sol.add_flow(name="main")
        n = g.add_node(reg.create("coretest.hello"))
        assert sol.plugin_dirs == []
        p = tmp_path / "sol" / "s.json"; p.parent.mkdir()
        sol.save(p)
        sol.save(p)                                      # 存两次也只记一条
        assert sol.plugin_dirs == [str(plug.resolve())]
        reg.unregister("coretest.hello")                 # 相当于重开软件：注册表里没有这个节点了
        s2 = Solution.load(p)
        assert reg.has("coretest.hello") and Engine(s2.flows["main"]).run().node(n.name).outputs["v"] == 7
    finally:
        reg.unregister("coretest.hello")


def _write_core_plugin(folder, type_id: str, value: int, extra_out: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    outs = "Port('v', DataType.INT)" + (f", Port({extra_out!r}, DataType.INT)" if extra_out else "")
    (folder / "plug.py").write_text(
        "from cvflow.core import Node, Port, Param, DataType\n"
        f"class P(Node):\n    type_id={type_id!r}; category='t'; label='p'\n"
        f"    inputs=[Port('x', DataType.INT)]\n    outputs=[{outs}]\n"
        "    params=[Param('k', 1, 'int')]\n"
        f"    def process(self, ctx, inputs):\n        return {{'v': {value}}}\n", encoding="utf-8")


def test_solution_can_be_opened_without_loading_its_plugin_folders(tmp_path, reg):
    """界面里插件由软件自己管：打开方案时不跟着加载方案里记的插件文件夹，缺插件就是缺插件。"""
    from cvflow.core.registry import UnknownNodeType
    plug = tmp_path / "plugs"
    _write_core_plugin(plug, "coretest.noload", 1)
    reg.load_plugin_dir(plug)
    try:
        sol = Solution("s")
        sol.add_flow(name="main").add_node(reg.create("coretest.noload"))
        p = tmp_path / "s.json"
        sol.save(p)
        reg.unload_plugin_dir(plug)
        with pytest.raises(UnknownNodeType) as e:
            Solution.load(p, load_plugins=False)
        assert e.value.type_id == "coretest.noload" and "未知的节点类型" in str(e.value)
        assert not reg.has("coretest.noload")
        Solution.load(p)                                  # 命令行照旧：跟着方案加载
        assert reg.has("coretest.noload")
    finally:
        reg.unregister("coretest.noload")


def test_registry_unloads_a_plugin_folder_and_gives_back_the_builtin_it_replaced(tmp_path, reg):
    builtin = reg.get("source.constant")
    plug = tmp_path / "plugs"; plug.mkdir()
    (plug / "a.py").write_text(
        "from cvflow.core import Node\n"
        "class Mine(Node):\n    type_id='coretest.mine'; label='m'\n"
        "class Shadow(Node):\n    type_id='source.constant'; label='shadow'\n", encoding="utf-8")
    other = tmp_path / "other"
    _write_core_plugin(other, "coretest.other", 1)
    reg.load_plugin_dir(plug)
    reg.load_plugin_dir(other)
    try:
        assert reg.get("source.constant") is not builtin
        snap = reg.snapshot()
        gone = reg.unload_plugin_dir(str(plug) + "/.")    # 同一个文件夹换个写法
        assert sorted(gone) == ["coretest.mine", "source.constant"]
        assert not reg.has("coretest.mine") and reg.get("source.constant") is builtin
        assert reg.source_of("source.constant") == "builtin"
        assert reg.has("coretest.other")                  # 别的文件夹不动
        reg.restore(snap)                                 # 撤回
        assert reg.has("coretest.mine") and reg.get("source.constant") is not builtin
        reg.unload_plugin_dir(plug)
        assert reg.get("source.constant") is builtin
    finally:
        reg.unload_plugin_dir(plug)
        reg.unload_plugin_dir(other)
        reg.register(builtin)


def test_graph_replace_node_keeps_links_that_still_fit(tmp_path, reg):
    """插件重新加载：节点换成新代码的同 id 实例，参数和还接得上的线都留着。"""
    plug = tmp_path / "plugs"
    _write_core_plugin(plug, "coretest.swap", 1, extra_out="w")
    reg.load_plugin_dir(plug)
    try:
        g = Graph("main")
        a = g.add_node(reg.create("source.constant", values={"kind": "int", "value": "3"}))
        p = g.add_node(reg.create("coretest.swap", values={"k": 5}))
        e1 = g.add_node(reg.create("logic.expression", name="e1", values={"expression": "a"}))
        e2 = g.add_node(reg.create("logic.expression", name="e2", values={"expression": "a"}))
        g.add_link(a.id, "value", p.id, "x")
        g.add_link(p.id, "v", e1.id, "a")
        g.add_link(p.id, "w", e2.id, "a")
        _write_core_plugin(plug, "coretest.swap", 9)      # 新代码：输出 9，没有 w 了
        reg.load_plugin_dir(plug)
        new = reg.node_from_dict(p.to_dict())
        assert type(new) is not type(p) and new.id == p.id and new.get("k") == 5
        dropped = g.replace_node(new)
        assert [l.src_port for l in dropped] == ["w"]
        assert [(l.src_node, l.dst_node) for l in g.links] == [(a.id, p.id), (p.id, e1.id)]
        assert g.nodes[p.id] is new
        assert Engine(g).run().node(e1.name).outputs["value"] == 9
    finally:
        reg.unregister("coretest.swap")


def test_plugin_bandit_learns(reg, plugins_dir):
    reg.load_plugin_dir(plugins_dir)
    node = reg.create("learning.bandit_threshold", values={"low": 100, "high": 120, "step": 10, "epsilon": 0.0,
                                                           "learning_rate": 0.5})
    g = Graph()
    g.add_node(node)
    eng = Engine(g)
    # reward only when the agent picks 110; feed the reward from the previous action
    class RewardNode(Node):
        type_id = "test.reward"
        outputs = [Port("r", DataType.FLOAT)]
        def process(self, ctx, inputs):
            last = node.state.get("last_arm")
            return {"r": 1.0 if last == 110 else 0.0}
    rw = g.add_node(RewardNode())
    g.add_link(rw.id, "r", node.id, "reward")
    # force exploration of every arm once by rotating last_arm manually
    for arm in (100, 110, 120):
        node.state["last_arm"] = arm
        eng.run()
    for _ in range(5):
        eng.run()
    assert node.state["q"]["110"] > node.state["q"]["100"]
    assert eng.last_result.node_results[node.id].outputs["best"] == 110
