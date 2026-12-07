"""C-287：瞬移边执行 / find_path 升级（to_x+speed_pct+A*）/ feet_offset 统一 / 静态背景过滤。

对照 SKILL.md Phase 3（寻路与瞬移防回拉）/ Phase 2（定位口径统一）。
全部离线：不碰窗口/进程，图与边均为合成对象。
"""
import os
import sys
import time
import unittest

sys.path.insert(0, ".")
sys.path.insert(0, "web")
sys.path.insert(0, "tools")

from src.engine.path_fsm import PathFSM                       # noqa: E402
from src.engine.platform_graph import (                       # noqa: E402
    PlatformGraph, PlatformEdge, PlatformGraphBuilder)
from src.vision.player_dot import StaticBgFilter              # noqa: E402
from src.vision import minimap_locator as ML                  # noqa: E402
from src.engine.platform_resolve import (                     # noqa: E402
    resolve_platform, DEFAULT_FOOT_OFFSET_PX)


# ---------------- 合成件 ----------------
class _Node:
    def __init__(self, nid, x0, x1, y):
        self.id, self.x_min, self.x_max, self.y = nid, x0, x1, y
        self.center_x = (x0 + x1) / 2.0
        self.center_y = y
        self.length = x1 - x0

    def surface_y_at(self, x):
        return float(self.y)


class _RC:
    def __init__(self, graph):
        self.drv = _Drv()
        self.graph = graph
        self.jump_key = "space"
        self.feet_offset_world = 38.0
        self.world_fn = (lambda: (500.0, 0.0))

    def platform_of(self, w, prefer_pid=None, to_id=None):
        return prefer_pid


class _Drv:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", str(k)))

    def key_up(self, k):
        self.events.append(("up", str(k)))


def _graph_3row():
    """三块同高平台（0..1000 / 1000..2000 / 2000..3000）+ 相互 JUMP 边。"""
    g = PlatformGraph(map_id=1)
    for nid, (x0, x1) in ((1, (0.0, 1000.0)), (2, (1000.0, 2000.0)), (3, (2000.0, 3000.0))):
        g.add_node(_Node(nid, x0, x1, 0.0))
    g.add_edge(PlatformEdge(from_id=1, to_id=2, action="JUMP_RIGHT", cost=0.5,
                            trigger_x=980, landing_x=1020))
    g.add_edge(PlatformEdge(from_id=2, to_id=1, action="JUMP_LEFT", cost=0.5,
                            trigger_x=1020, landing_x=980))
    g.add_edge(PlatformEdge(from_id=2, to_id=3, action="JUMP_RIGHT", cost=0.5,
                            trigger_x=1980, landing_x=2020))
    g.add_edge(PlatformEdge(from_id=3, to_id=2, action="JUMP_LEFT", cost=0.5,
                            trigger_x=2020, landing_x=1980))
    return g


def _tp_fsm(distance=180.0, key="x", **kw):
    g = kw.pop("graph", None) or _graph_3row()
    tp = {"key": key, "settle_sec": 0.39, "cooldown_sec": 0.55,
          "distance_px": distance}
    fsm = PathFSM(g, _RC(g), lambda: (500.0, 0.0), log=lambda m: None,
                  teleport=tp)
    fsm.logs = []
    fsm.log = lambda m: fsm.logs.append(str(m))
    return fsm


def _tp_edge(action="TELEPORT_UP", frm=1, to=2, tx=500.0, lx=500.0):
    e = PlatformEdge(from_id=frm, to_id=to, action=action, cost=0.3,
                     trigger_x=tx, landing_x=lx)
    e.takeoff_x = tx
    return e


class TeleportEdgeTest(unittest.TestCase):
    """① 未配置/超距过滤 + 几何计价。"""

    def test_01_未配置key全过滤(self):
        fsm = _tp_fsm(key="")
        self.assertFalse(fsm._teleport_ready())
        self.assertFalse(fsm._feasible_geom(_tp_edge()),
                         "没配 teleport_key 时 TELEPORT_* 必须不可行")

    def test_02_上行距离达标可行(self):
        fsm = _tp_fsm(distance=180.0)
        fsm.graph.nodes[2].y = -100.0            # 层距 100 ≤ 180
        self.assertTrue(fsm._feasible_geom(_tp_edge("TELEPORT_UP", tx=500, lx=500)))

    def test_03_上行超距过滤(self):
        fsm = _tp_fsm(distance=180.0)
        fsm.graph.nodes[2].y = -300.0            # 层距 300 > 180
        self.assertFalse(fsm._feasible_geom(_tp_edge("TELEPORT_UP")))

    def test_04_横移可行与超距(self):
        fsm = _tp_fsm(distance=180.0)
        ok = _tp_edge("TELEPORT_RIGHT", frm=1, to=2, tx=900.0, lx=1050.0)   # dx=150
        self.assertTrue(fsm._feasible_geom(ok))
        far = _tp_edge("TELEPORT_RIGHT", frm=1, to=2, tx=900.0, lx=1500.0)  # dx=600
        self.assertFalse(fsm._feasible_geom(far))

    def test_05_静态断言_计划层过滤与执行相位在位(self):
        src = open("src/engine/path_fsm.py", encoding="utf-8").read()
        self.assertIn('elif st == "TELEPORT":', src)
        self.assertIn("def _tick_teleport", src)
        self.assertIn("def _teleport_geom_ok", src)
        self.assertIn("TELEPORT", src.split("if st in (\"WALK\", \"JUMP\", \"VERIFY\"")[0]
                      + src.split("if st in (\"WALK\", \"JUMP\", \"VERIFY\"")[1][:120],
                      "EDGE_TIMEOUT 兜底必须包含 TELEPORT 相位")
        gb = open("src/engine/grind_bot.py", encoding="utf-8").read()
        self.assertIn("teleport=_tp_cfg", gb, "grind_bot 必须把瞬移配置传给 PathFSM")


class TeleportPhaseTest(unittest.TestCase):
    """② TELEPORT 施法时序（松键→方向+瞬移键→settle→VERIFY）。"""

    def _drive(self, action="TELEPORT_UP"):
        fsm = _tp_fsm()
        fsm.edge = _tp_edge(action)
        fsm._walk_target = 500.0
        now = time.perf_counter()
        fsm._goto("TELEPORT", now)
        return fsm, now

    def test_10_完整时序到VERIFY(self):
        fsm, now = self._drive("TELEPORT_RIGHT")
        fsm._tick_teleport(now)                              # stage0 → 1（松键静置）
        self.assertEqual(fsm._tp_stage, 1)
        fsm._tick_teleport(now + 0.2)                        # stage1 → 2（按方向+瞬移键）
        ev = fsm.rc.drv.events
        self.assertIn(("down", "right"), ev, "横向瞬移必须先按住方向键")
        self.assertIn(("down", "x"), ev, "必须按下 teleport_key")
        fsm._tick_teleport(now + 0.4)                        # stage2 → 3（松键 + settle）
        ev = fsm.rc.drv.events
        self.assertIn(("up", "x"), ev)
        self.assertIn(("up", "right"), ev, "施法完必须松方向键，不能粘键")
        self.assertEqual(fsm.tp_last_cast_at, now + 0.4)
        fsm._tick_teleport(now + 0.4 + 0.5)                  # settle 到点 → VERIFY
        self.assertEqual(fsm.state, "VERIFY")

    def test_11_UP不按方向键(self):
        fsm, now = self._drive("TELEPORT_UP")
        fsm._tick_teleport(now)
        fsm._tick_teleport(now + 0.2)            # stage1：先预压方向
        # C-292：垂直瞬移要预压 up 40ms 才按瞬移键，所以再走一帧到 stage4 到点
        fsm._tick_teleport(now + 0.2 + fsm.TP_DIR_PREHOLD_SEC + 0.005)
        ev = fsm.rc.drv.events
        self.assertIn(("down", "up"), ev, "C-291/C-292：UP 必须按住 up")
        self.assertIn(("down", "x"), ev)
        self.assertNotIn(("down", "left"), ev)
        self.assertNotIn(("down", "right"), ev)

    def test_12_冷却期内不白按(self):
        fsm, now = self._drive("TELEPORT_UP")
        fsm.tp_last_cast_at = now + 0.1          # 刚放过一次（冷却中）
        fsm._tick_teleport(now)
        fsm._tick_teleport(now + 0.2)            # stage1：冷却未到 → 不按键
        self.assertEqual(fsm._tp_stage, 1, "冷却期内必须原地等待")
        self.assertNotIn(("down", "x"), fsm.rc.drv.events)
        fsm._tick_teleport(now + 1.2)            # 冷却过 → 按方向（预压）
        fsm._tick_teleport(now + 1.2 + fsm.TP_DIR_PREHOLD_SEC + 0.005)   # → 按瞬移键
        self.assertIn(("down", "x"), fsm.rc.drv.events)


class TeleportPricingTest(unittest.TestCase):
    """③ _layer_switch_penalty 对 TELEPORT_* 计价（基础罚 ×0.6 + 冷却）。"""

    def test_20_基础罚与冷却(self):
        fsm = _tp_fsm()
        pen = fsm._layer_switch_penalty(_tp_edge("TELEPORT_UP"))
        want = fsm.LAYER_SWITCH_PENALTY * 0.6 + fsm.tp_cooldown_sec
        self.assertAlmostEqual(pen, want, delta=0.02,
                               msg=f"瞬移基础罚应 = 跳跃×0.6 + cooldown，got {pen:.3f}")

    def test_21_逆目标方向加罚(self):
        g = _graph_3row()
        g.nodes[1].y = 100.0                     # 目标 #1 在下层（y 越大越低）
        g.nodes[2].y = 0.0                       # 出发 #2
        g.nodes[3].y = -120.0                    # 瞬移往更上的 #3
        fsm = _tp_fsm(graph=g)
        fsm.target_pid = 1                        # 目标在下面，却往上瞬移 → 典型绕路
        up_away = _tp_edge("TELEPORT_UP", frm=2, to=3, tx=1500.0, lx=1500.0)
        pen = fsm._layer_switch_penalty(up_away)
        self.assertGreater(pen, fsm.LAYER_SWITCH_PENALTY * 0.6 + fsm.tp_cooldown_sec,
                           f"逆目标方向的瞬移必须吃到 backtrack 罚，got {pen:.3f}")


class FindPathUpgradeTest(unittest.TestCase):
    """④ find_path_from_position：to_x / speed_pct / A* 启发式。"""

    def test_30_to_x近侧更便宜(self):
        g = _graph_3row()
        near = g.find_path_from_position(1, 100.0, 2, to_x=1050.0, return_metric=True)
        far = g.find_path_from_position(1, 100.0, 2, to_x=1950.0, return_metric=True)
        self.assertTrue(near[0])
        self.assertLess(near[1][0], far[1][0],
                        "落点选在靠近出发一侧时总成本必须更小")

    def test_31_speed_pct缩放成本(self):
        g = _graph_3row()
        base = g.find_path_from_position(1, 100.0, 3, return_metric=True)
        fast = g.find_path_from_position(1, 100.0, 3, return_metric=True, speed_pct=2.0)
        self.assertTrue(base[0] and fast[0])
        self.assertLess(fast[1][0], base[1][0], "speed_pct=2.0 时行走成本应显著下降")
        self.assertEqual(base[0], fast[0], "纯速度缩放不改变最优路线")

    def test_32_character_speed_pct注入(self):
        md = {"id": 1, "footholds": [
            {"id": i + 1, "x1": x0, "y1": 0, "x2": x1, "y2": 0,
             "prev": 0, "next": 0, "layerId": 0, "piece": 1, "groupId": 0}
            for i, (x0, x1) in enumerate([(0, 500), (520, 1000)])]}
        g = PlatformGraphBuilder.build_from_map_dict(
            md, merge_short_platforms=False, movement_speed_percent=150)
        self.assertAlmostEqual(g.character_speed_pct, 1.5,
                               msg="builder 必须把 movement_speed_percent/100 注入图")

    def test_33_启发式可采纳(self):
        g = _graph_3row()
        route, metric = g.find_path_from_position(1, 100.0, 3, return_metric=True)
        self.assertTrue(route)
        # 真实剩余成本：中途状态 (2, 1020) 的 g 后缀 —— 用相同查询反推
        suffix = g.find_path_from_position(2, 1020.0, 3, return_metric=True)
        h = g._h_cost(2, 1020.0, 3, 2500.0, 125.0)
        self.assertLessEqual(h, suffix[1][0] + 1.0,
                             "可采纳下界不许高估剩余成本")

    def test_34_等代价多段路径可达(self):
        g = _graph_3row()
        route = g.find_path_from_position(3, 2500.0, 1, to_x=60.0)
        self.assertEqual(len(route), 2, "3→2→1 两段等代价路径应完整规划")
        self.assertEqual([e.from_id for e in route], [3, 2])


class FeetOffsetTest(unittest.TestCase):
    """⑤ feet_offset 口径统一（config 优先）。"""

    def setUp(self):
        self._old = ML.FOOT_OFFSET_PX

    def tearDown(self):
        ML.FOOT_OFFSET_PX = self._old

    def test_40_config注入38(self):
        v = ML.configure_foot_offset({"minimap_feet_offset_world": 38})
        self.assertEqual(v, 38.0)
        self.assertEqual(ML.FOOT_OFFSET_PX, 38.0)

    def test_41_回退player_hat_to_feet(self):
        ML.configure_foot_offset({"player_hat_to_feet": 42})
        self.assertEqual(ML.FOOT_OFFSET_PX, 42.0)

    def test_42_乱值不采纳(self):
        ML.FOOT_OFFSET_PX = 45.0
        ML.configure_foot_offset({"minimap_feet_offset_world": 9999})
        self.assertEqual(ML.FOOT_OFFSET_PX, 45.0)
        ML.configure_foot_offset({})
        self.assertEqual(ML.FOOT_OFFSET_PX, 45.0)

    def test_43_resolve默认口径38(self):
        self.assertEqual(DEFAULT_FOOT_OFFSET_PX, 38.0)

    def test_44_run_grind接线(self):
        src = open("tools/run_grind.py", encoding="utf-8").read()
        self.assertIn("configure_foot_offset(cfg)", src)


class StaticBgFilterTest(unittest.TestCase):
    """⑥ 静态背景黄块过滤（时间维度证据）。"""

    def test_50_长期驻留判背景(self):
        f = StaticBgFilter(confirm_frames=5, ttl_sec=120.0)
        t = 1000.0
        for i in range(6):
            f.observe([(100.0, 50.0, 20)], t + i)
        pts = f.banned_pts(t + 6)
        self.assertEqual(len(pts), 1, "驻留超确认帧数的候选必须进背景黑名单")

    def test_51_玩家采纳点永不进黑名单(self):
        f = StaticBgFilter(confirm_frames=5, ttl_sec=120.0)
        t = 1000.0
        for i in range(30):
            f.observe([(100.0, 50.0, 20)], t + i, accepted_xy=(101.0, 51.0))
        self.assertEqual(f.banned_pts(t + 30), [],
                         "玩家站桩时本体候选被 accepted 豁免，不许误伤")

    def test_52_ttl过期自动解除(self):
        f = StaticBgFilter(confirm_frames=2, ttl_sec=10.0)
        f.observe([(100.0, 50.0, 20)], 1000.0)
        f.observe([(100.0, 50.0, 20)], 1001.0)
        self.assertEqual(len(f.banned_pts(1002.0)), 1)
        self.assertEqual(f.banned_pts(2000.0), [], "TTL 过期后必须重新取证")

    def test_53_位置漂移重计证据(self):
        f = StaticBgFilter(confirm_frames=4, ttl_sec=120.0)
        for i in range(10):
            f.observe([(100.0 + i * 5.0, 50.0, 20)], 1000.0 + i)   # 每帧都在动
        self.assertEqual(f.banned_pts(1010.0), [], "会移动的候选（玩家）永远攒不够证据")


class PortalPhaseTest(unittest.TestCase):
    """⑦ PORTAL 相位（allow_portal=True 才可达；走到门→按 up→VERIFY）。"""

    def test_60_按up后进VERIFY(self):
        g = _graph_3row()
        fsm = PathFSM(g, _RC(g), lambda: (500.0, 0.0), log=lambda m: None,
                      allow_portal=True)
        fsm.logs = []
        fsm.log = lambda m: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=1, to_id=2, action="PORTAL", cost=1.0,
                         trigger_x=500, landing_x=500)
        fsm.edge = e
        fsm._walk_target = 500.0
        now = time.perf_counter()
        fsm._goto("PORTAL", now)
        fsm._tick_portal(now)                        # stage0 → 1（停稳）
        fsm._tick_portal(now + 0.2)                  # stage1 → 2（按住 up）
        self.assertIn(("down", "up"), fsm.rc.drv.events)
        fsm._tick_portal(now + 0.2 + 0.5)            # 到点松 up → VERIFY
        self.assertIn(("up", "up"), fsm.rc.drv.events)
        self.assertEqual(fsm.state, "VERIFY")

    def test_61_静态断言_分派与按键在位(self):
        src = open("src/engine/path_fsm.py", encoding="utf-8").read()
        self.assertIn('elif st == "PORTAL":', src)
        self.assertIn("act == \"PORTAL\"", src)
        self.assertIn("def _tick_portal", src)


if __name__ == "__main__":
    unittest.main()
