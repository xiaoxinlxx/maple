"""test_c293_click_slope_rope_tp.py —— C-293（拟人点击 / 斜坡接缝 / 绳列兜底 / 瞬移惩罚）

对照 `SKILL.md` Phase 1（`dir + teleport` 组合键与本地输入适配器边界）/
Phase 3（攀爬、斜坡与崖边安全距）/ Phase 8（门禁）。全部离线：
桩驱动 + 合成节点（含斜坡）+ 临时状态，不碰 Win32 / 不抓屏 / 不读内存。

背景（`logs/grind_20261207_161343.log` 与所有者点名）：
  · 启动"点一下画面恢复键盘焦点"用 `move_to_screen()` 一步绝对瞬移，
    光标闪现到目标点，行为上完全不像人。
  · 斜坡接缝（dx≈0 换 id）被 `WALK_EDGE_SOFT_PX` / `SCAN_EDGE_KEEP_PX`
    当成台沿 → 斜坡上提前松键、原地打转。
  · `anchor` 丢失时 `_rope_above(now, None)` 直接废掉 `RopeSensor.cols`，
    HOLD 拿不到任何视觉证据 → `rope_above=None` 一路到底。
  · `TELEPORT_UP` 4 次只成 1 次，`+30s` 惩罚压不住 A* 反复选回同一条边。

覆盖：
  A. `InterceptionDriver` 相对分段缓动移动 / 抖动 / 停顿与按住时长 / 退化路径 / 无新增禁用 API
  B. 斜坡接缝平台边界合并（`_plat_bounds` / `_plat_x_range`）
  C. `anchor=None` 时 `_expect_rope_screen_x` 兜底 + `_tick_hold` 实际传值
  D. `_start_climb` 注入 `rc.hint_dir`（无下一条边则 None）
  E. `TELEPORT_UP` 连续失败惩罚（1 次温和 / ≥2 次重罚 / 冷却过期回落）
  F. 斜坡 `JUMP_UP` 起跳点夹紧 + 斜坡"保守落差"

运行：`.venv/Scripts/python.exe -m unittest tests.test_c293_click_slope_rope_tp -v`
"""
from __future__ import annotations

import math
import os
import sys
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core import interception_driver as ID                          # noqa: E402
from src.engine.climb_fsm import ClimbCfg, ClimbSession                 # noqa: E402
from src.engine.jump_model import peak_height                           # noqa: E402
from src.engine.path_fsm import PathFSM                                 # noqa: E402
from src.engine.platform_graph import PlatformEdge                      # noqa: E402


# ---------------------------------------------------------------- 合成件
class _Node:
    """平台节点：`slope=(y0, y1)` 表示从 x_min 到 x_max 线性变化的表面。"""

    def __init__(self, nid, x0, x1, y=0.0, slope=None):
        self.id, self.x_min, self.x_max, self.y = nid, float(x0), float(x1), float(y)
        self.slope = slope
        self.center_x = (x0 + x1) / 2.0
        self.center_y = y
        self.length = x1 - x0

    def surface_y_at(self, x):
        if self.slope is None:
            return float(self.y)
        y0, y1 = float(self.slope[0]), float(self.slope[1])
        span = max(1e-9, self.x_max - self.x_min)
        t = (float(x) - self.x_min) / span
        return y0 + t * (y1 - y0)


class _Graph:
    def __init__(self, nodes, seams=None, ropes=None):
        self.nodes = {n.id: n for n in nodes}
        self.seam_map = dict(seams or {})
        self.ladder_ropes = dict(ropes or {})

    def get_edges_from(self, pid):
        return ()

    def walk_siblings(self, pid, wx, dy_tol=None):
        return {int(pid)} | set(self.seam_map.get(int(pid), ()))

    def seam_peers(self, pid):
        return {int(pid)} | set(self.seam_map.get(int(pid), ()))

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        return (min(xs), max(xs), 0.0, 400.0)


class _Rope:
    def __init__(self, y1, y2):
        self.y1, self.y2 = float(y1), float(y2)


class _Drv:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", str(k)))

    def key_up(self, k):
        self.events.append(("up", str(k)))

    def press_key(self, k, ms=60):
        self.events.append(("press", str(k)))

    def downs(self):
        return [k for ev, k in self.events if ev == "down"]

    def ups(self):
        return [k for ev, k in self.events if ev == "up"]


class _RC:
    jump_key = "alt"

    def __init__(self, graph, world):
        self.drv = _Drv()
        self.graph = graph
        self.feet_offset_world = 38.0
        self.world_fn = lambda: tuple(world)
        self.hint_dir = None

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes or w is None:
            return None
        x = float(w[0])
        for pid, n in nodes.items():
            if float(n.x_min) <= x <= float(n.x_max):
                return pid
        return next(iter(nodes))


class _Sensor:
    def __init__(self, latest):
        self.latest = latest


def _make_climb(world, rope_world, graph, bottom_y=None):
    rc = _RC(graph, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0, bottom_y=bottom_y)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (None, None, tuple(world))
    s.st.held_dir = None
    return s


# ================================================================ A
class HumanizedClickTest(unittest.TestCase):
    """A. 拟人化相对移动点击（几何部分纯计算，注入部分用桩驱动）。"""

    def test_a1_ease_in_out_shape(self):
        ease = ID.InterceptionDriver._ease_in_out
        self.assertAlmostEqual(ease(0.0), 0.0)
        self.assertAlmostEqual(ease(0.5), 0.5)
        self.assertAlmostEqual(ease(1.0), 1.0)
        prev = -1.0
        for i in range(0, 11):
            v = ease(i / 10.0)
            self.assertGreaterEqual(v, prev - 1e-9, "缓动必须单调不减")
            prev = v
        # 起步慢 / 中段快的特征：前半段位移占比 < 40%
        self.assertLess(ease(0.25), 0.30)

    def test_a2_plan_sums_exactly_and_segments(self):
        plan = ID.InterceptionDriver.plan_relative_moves(240, -90)
        self.assertGreaterEqual(len(plan), ID.InterceptionDriver.MOVE_STEP_MIN)
        self.assertLessEqual(len(plan), ID.InterceptionDriver.MOVE_STEP_MAX)
        self.assertEqual(sum(p[0] for p in plan), 240, "末段必须精确闭合，不许累积取整误差")
        self.assertEqual(sum(p[1] for p in plan), -90)
        total = sum(p[2] for p in plan)
        self.assertGreaterEqual(total, ID.InterceptionDriver.MOVE_TOTAL_MIN - 1e-6)
        self.assertLessEqual(total, ID.InterceptionDriver.MOVE_TOTAL_MAX + 1e-6)
        # 缓入缓出：中段单步位移必须大于起步段
        mid = plan[len(plan) // 2]
        self.assertGreater(abs(mid[0]) + abs(mid[1]),
                           abs(plan[0][0]) + abs(plan[0][1]))

    def test_a3_plan_has_lateral_arc(self):
        # 纯水平位移 → 中间段的 y 分量为弧线扰动（端点归零）
        plan = ID.InterceptionDriver.plan_relative_moves(300, 0, rng=_Rng(arc=4.0))
        self.assertTrue(any(p[1] != 0 for p in plan), "应有横向弧线扰动")
        self.assertEqual(sum(p[1] for p in plan), 0, "弧线两头归零，总位移不能漂")

    def test_a4_zero_move_returns_empty(self):
        self.assertEqual(ID.InterceptionDriver.plan_relative_moves(0, 0), [])

    def _driver(self, cursor=(100, 100), humanize=True):
        d = ID.InterceptionDriver.__new__(ID.InterceptionDriver)
        d.mice = [11]
        d.context = 0
        d.target_hwnd = 0
        d.humanize_click = humanize
        d._last_focus = 0.0
        d.strokes = []
        d._mouse_send = lambda strokes: (d.strokes.extend(strokes) or len(strokes))
        d._cursor_screen_pos = lambda: cursor
        d.ensure_focus = lambda force=False: True
        d.move_to_screen = lambda sx, sy: (d.strokes.append(("abs", sx, sy)) or True)
        return d

    def test_a5_click_uses_segmented_relative_moves(self):
        d = self._driver()
        rect = {"left": 10, "top": 20, "width": 800, "height": 600}
        with mock.patch.object(ID.random, "uniform", return_value=0.0), \
                mock.patch.object(ID.time, "sleep") as sleep:
            ok = d.click_client(600, 300, window_rect=rect, humanize=True)
        self.assertTrue(ok)
        moves = [s for s in d.strokes if not isinstance(s, tuple) and s.state == 0]
        self.assertGreaterEqual(len(moves), ID.InterceptionDriver.MOVE_STEP_MIN,
                                "必须分段移动，不能一步到位")
        for s in moves:
            self.assertEqual(s.flags, ID.MOUSE_MOVE_RELATIVE, "必须是相对移动包")
        self.assertEqual(sum(s.x for s in moves), 610 - 100)
        self.assertEqual(sum(s.y for s in moves), 320 - 100)
        self.assertLess(abs(moves[-1].x) + abs(moves[-1].y),
                        abs(moves[len(moves) // 2].x) + abs(moves[len(moves) // 2].y),
                        "临尾必须减速（末段增量小于中段）")
        # 左键 down → up 顺序与停留时长
        btn = [s.state for s in d.strokes if not isinstance(s, tuple) and s.state != 0]
        self.assertEqual(btn[-2:], [ID.MOUSE_LEFT_DOWN, ID.MOUSE_LEFT_UP])
        delays = [c.args[0] for c in sleep.call_args_list if c.args]
        self.assertTrue(any(0.03 <= v <= 0.10 for v in delays), delays)

    def test_a6_jitter_stays_inside_client(self):
        d = self._driver()
        rect = {"left": 10, "top": 20, "width": 800, "height": 600}
        # 目标点是客户区左上角：抖动必须夹回区内，不能出现负坐标
        with mock.patch.object(ID.random, "uniform", return_value=-6.0), \
                mock.patch.object(ID.time, "sleep"):
            d.click_client(0, 0, window_rect=rect, humanize=True)
        moves = [s for s in d.strokes if not isinstance(s, tuple) and s.state == 0]
        moves = [s for s in d.strokes if not isinstance(s, tuple) and s.state == 0]
        self.assertEqual(sum(s.x for s in moves), 10 - 100, "抖动被夹到客户区原点")

    def test_a7_non_humanized_single_move(self):
        d = self._driver()
        rect = {"left": 0, "top": 0, "width": 800, "height": 600}
        with mock.patch.object(ID.time, "sleep"):
            d.click_client(400, 200, window_rect=rect, humanize=False)
        moves = [s for s in d.strokes if not isinstance(s, tuple) and s.state == 0]
        self.assertEqual(len(moves), 1, "关掉拟人化 → 单段移动（仍走相对包）")
        self.assertEqual((moves[0].x, moves[0].y), (400 - 100, 200 - 100),
                         "单段相对包 = 目标 - 当前光标")

    def test_a8_cursor_unavailable_falls_back_absolute(self):
        d = self._driver(cursor=None)
        rect = {"left": 0, "top": 0, "width": 800, "height": 600}
        with mock.patch.object(ID.random, "uniform", return_value=0.0), \
                mock.patch.object(ID.time, "sleep"):
            ok = d.click_client(300, 100, window_rect=rect)
        self.assertTrue(ok)
        self.assertIn(("abs", 300, 100), d.strokes, "拿不到光标位置时退回绝对移屏")

    def test_a9_no_new_forbidden_api(self):
        with open(os.path.join(ROOT, "src", "core", "interception_driver.py"),
                  encoding="utf-8") as fp:
            src = fp.read()
        for bad in ("SendInput", "SetCursorPos", "ReadProcessMemory", "import mss"):
            self.assertNotIn(bad, src, f"生产模块不得新增 {bad}")
        self.assertIn("GetCursorPos", src, "只允许只读查询光标位置")
        self.assertIn("MOUSE_MOVE_RELATIVE", src, "相对移动包")


class _Rng:
    """给 `plan_relative_moves` 用的确定性随机源（只固定弧线幅度）。"""

    def __init__(self, arc=0.0):
        self.arc = arc

    def uniform(self, a, b):
        if a == -ID.InterceptionDriver.MOVE_ARC_PX:
            return self.arc
        return (a + b) / 2.0

    def random(self):
        return 0.5


# ================================================================ B
class SeamBoundsTest(unittest.TestCase):
    """B. 斜坡接缝合并（否则接缝被当成台沿 → 提前停步/反向扫绳）。"""

    def test_b1_seam_merged_into_union(self):
        g = _Graph([_Node(1, 0, 100, y=200), _Node(2, 100, 220, y=205)], seams={1: {2}})
        s = _make_climb((50.0, 200.0), 50.0, g)
        self.assertEqual(s._plat_bounds((50.0, 200.0)), (0.0, 220.0),
                         "接缝两侧应合并成联合区间")
        self.assertEqual(s._plat_x_range((50.0, 200.0)), (0.0, 220.0))

    def test_b2_real_step_not_merged(self):
        # dy=92 是真台阶（不是接缝），不许合并
        g = _Graph([_Node(1, 0, 100, y=200), _Node(2, 100, 220, y=292)], seams={1: {2}})
        s = _make_climb((50.0, 200.0), 50.0, g)
        self.assertEqual(s._plat_bounds((50.0, 200.0)), (0.0, 100.0))

    def test_b3_room_at_seam_not_zero(self):
        g = _Graph([_Node(1, 0, 100, y=200), _Node(2, 100, 220, y=204)], seams={1: {2}})
        s = _make_climb((95.0, 200.0), 60.0, g)
        room = s._pre_adj_room(1.0, (95.0, 200.0))   # 往右还有多少空间
        self.assertGreater(room, 100.0, "接缝处不该算成'贴台沿没空间'")

    def test_b4_no_seam_api_still_works(self):
        class _G2(_Graph):
            seam_peers = property()
        g = _Graph([_Node(1, 0, 100, y=200)])
        g.seam_peers = lambda pid: (_ for _ in ()).throw(RuntimeError("no api"))
        s = _make_climb((50.0, 200.0), 50.0, g)
        self.assertEqual(s._plat_bounds((50.0, 200.0)), (0.0, 100.0),
                         "拿不到接缝信息时退回单节点边界，不许抛")


# ================================================================ C
class RopeAboveFallbackTest(unittest.TestCase):
    """C. anchor 丢失时用"屏幕中心 + 绳与角色的世界 x 差"估绳的预期屏幕 X。"""

    def test_c1_estimate_from_world_delta(self):
        g = _Graph([_Node(1, 0, 2000)])
        s = _make_climb((700.0, -100.0), 787.0, g)
        s.SCREEN_CENTER_X = 683.0
        self.assertAlmostEqual(s._expect_rope_screen_x(None, (700.0, -100.0)),
                               683.0 + (787.0 - 700.0))
        # anchor 存在时原样返回
        self.assertAlmostEqual(s._expect_rope_screen_x((555.0, 321.0), (700.0, -100.0)), 555.0)
        # 连世界坐标都没有 → 退到视口中心（仍能让 cols 参与匹配）
        self.assertAlmostEqual(s._expect_rope_screen_x(None, None), 683.0)

    def test_c2_sensor_cols_still_used_without_anchor(self):
        g = _Graph([_Node(1, 0, 2000)])
        s = _make_climb((700.0, -100.0), 787.0, g)
        s.SCREEN_CENTER_X = 683.0
        now = time.perf_counter()

        class _Col:
            def __init__(self, x):
                self.x = x

        # 绳列落在估算位置 → True；落在远处 → False（都不该是 None）
        s.sensor = _Sensor((now, None, None, (700.0, -100.0), [_Col(770.0)]))
        self.assertIs(s._rope_above(now, s._expect_rope_screen_x(None, (700.0, -100.0))), True)
        s._ra_cache = None
        s.sensor = _Sensor((now, None, None, (700.0, -100.0), [_Col(200.0)]))
        self.assertIs(s._rope_above(now, s._expect_rope_screen_x(None, (700.0, -100.0))), False,
                      "锚点丢失也必须给出 True/False，不能退化成 None")

    def test_c3_tick_hold_passes_estimated_x(self):
        g = _Graph([_Node(1, 0, 2000)])
        s = _make_climb((700.0, -100.0), 787.0, g)
        s.SCREEN_CENTER_X = 683.0
        s.st.phase = "HOLD"
        now = time.perf_counter()
        s.st.t_phase = now - 1.2
        s.st.y0_world = -100.0
        s.st.best_y_world = -100.0
        s._hold_verified = True
        s._dropped_layer = lambda: False
        seen = []

        def _fake(now_, expect):
            seen.append(expect)
            return None

        s._rope_above = _fake
        s._tick_hold(now)
        self.assertTrue(seen, "HOLD 诊断分支必须问一次 rope_above")
        self.assertIsNotNone(seen[0], "传 None 会让 RopeSensor.cols 彻底失效")
        self.assertAlmostEqual(seen[0], 683.0 + 87.0)


# ================================================================ D
class HintDirTest(unittest.TestCase):
    """D. 爬绳前注入"踏出方向"，让 `_step_off_dir` 朝下一段路线走。"""

    def _fsm(self, next_tx, path_len=2):
        g = _Graph([_Node(1, 0, 1000, y=0), _Node(2, 0, 1000, y=-400)],
                   ropes={7: _Rope(0.0, -400.0)})
        rc = _RC(g, (500.0, 0.0))
        fsm = PathFSM(g, rc, lambda: (500.0, 0.0), log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=1, to_id=2, action="JUMP_CLIMB_ROPE_UP", cost=1.0,
                         trigger_x=700, landing_x=700, target_y=-400)
        e.takeoff_x = 700.0
        e.ladder_id = 7
        fsm.edge = e
        fsm.target_pid = 2
        nxt = PlatformEdge(from_id=2, to_id=3, action="WALK", cost=1.0,
                           trigger_x=next_tx, landing_x=next_tx, target_y=-400)
        nxt.takeoff_x = float(next_tx)
        fsm.path = [e, nxt] if path_len >= 2 else [e]
        fsm.state = "CLIMB"
        fsm.t_state = time.perf_counter()
        fsm._climb_prev = None
        fsm._release_all = lambda: None
        return fsm

    def test_d1_hint_right_when_next_edge_is_right(self):
        fsm = self._fsm(820)
        fsm._start_climb(time.perf_counter())
        self.assertEqual(fsm.rc.hint_dir, "right")
        self.assertTrue(any("注入踏出方向 hint=right" in m for m in fsm.logs), fsm.logs[-3:])

    def test_d2_hint_left(self):
        fsm = self._fsm(600)
        fsm._start_climb(time.perf_counter())
        self.assertEqual(fsm.rc.hint_dir, "left")

    def test_d3_no_next_edge_clears_hint(self):
        fsm = self._fsm(820, path_len=1)
        fsm.rc.hint_dir = "right"          # 上一段留下的陈旧值必须被清掉
        fsm._start_climb(time.perf_counter())
        self.assertIsNone(fsm.rc.hint_dir)

    def test_d4_tiny_offset_not_forced(self):
        fsm = self._fsm(704)               # 距绳 4px → 视为原地，不给方向
        fsm._start_climb(time.perf_counter())
        self.assertIsNone(fsm.rc.hint_dir)


# ================================================================ E
class TeleportFailPenaltyTest(unittest.TestCase):
    """E. TELEPORT_UP 连续失败：1 次温和、≥2 次重罚、冷却过期回落。"""

    def _fsm(self, fails, fail_age=0.0):
        g = _Graph([_Node(1, 0, 1000, y=0), _Node(2, 0, 1000, y=-120)])
        rc = _RC(g, (500.0, 0.0))
        fsm = PathFSM(g, rc, lambda: (500.0, 0.0), log=lambda m: None,
                      teleport={"key": "x", "enabled": True})
        e = PlatformEdge(from_id=1, to_id=2, action="TELEPORT_UP", cost=0.72,
                         trigger_x=500, landing_x=500, target_y=-120)
        e.takeoff_x = 500.0
        fsm.edge = e
        key = fsm._edge_key(e)
        fsm._fails = {key: fails}
        fsm._tp_fail_at = {key: time.perf_counter() - fail_age}
        fsm._feasible = lambda edge: True
        fsm._layer_switch_penalty = lambda edge: 0.0
        fsm._is_only_route = lambda edge: False
        return fsm, e

    def test_e1_single_fail_is_soft(self):
        fsm, e = self._fsm(1)
        pen = fsm.edge_penalty(e)
        self.assertGreaterEqual(pen, 30.0)
        self.assertLess(pen, 1000.0, "偶发一次仍应保留这条边可用")

    def test_e2_two_fails_heavy_within_cooldown(self):
        fsm, e = self._fsm(2, fail_age=1.0)
        pen = fsm.edge_penalty(e)
        self.assertGreaterEqual(pen, fsm.TP_FAIL_HARD_PEN,
                                "连续 2 次失败必须重罚，否则 A* 下一轮又选回来")

    def test_e3_cooldown_expired_falls_back(self):
        fsm, e = self._fsm(2, fail_age=PathFSM.TP_FAIL_COOLDOWN_SEC + 5.0)
        pen = fsm.edge_penalty(e)
        self.assertLess(pen, 1000.0, "冷却过期后回落（不永久拉黑一条可能可用的边）")
        self.assertGreaterEqual(pen, 100.0)

    def test_e4_jump_up_unaffected(self):
        fsm, _ = self._fsm(3)
        e = PlatformEdge(from_id=1, to_id=2, action="JUMP_UP", cost=0.55,
                         trigger_x=500, landing_x=500, target_y=-120)
        e.takeoff_x = 500.0
        key = fsm._edge_key(e)
        fsm._fails = {key: 2}
        pen = fsm.edge_penalty(e)
        self.assertLess(pen, 1000.0, "惩罚只针对垂直瞬移，普通跳不受牵连")


# ================================================================ F
class SlopeTakeoffAndGapTest(unittest.TestCase):
    """F. 斜坡：JUMP_UP 起跳点别落在更低处；站立抓落差取保守值。"""

    def _fsm(self, slope):
        # y 随 x 减小 → 越往右越高（y 越小）
        nd = _Node(1, 0, 1000, slope=slope)
        dst = _Node(2, 0, 1000, y=0.0)
        g = _Graph([nd, dst])
        rc = _RC(g, (900.0, 0.0))
        fsm = PathFSM(g, rc, lambda: (900.0, 0.0), log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        return fsm, nd, dst

    def test_f1_slope_clamp_keeps_higher_takeoff(self):
        fsm, nd, dst = self._fsm((300.0, -200.0))
        y_clamped = nd.surface_y_at(950.0)
        peak = peak_height()
        dst.y = y_clamped - peak * 0.95          # 抬升已逼近跳跃顶点
        e = PlatformEdge(from_id=1, to_id=2, action="JUMP_UP", cost=0.55,
                         trigger_x=950, landing_x=950, target_y=dst.y)
        e.takeoff_x = 995.0                      # 原起跳点在台沿外侧 → 被夹到 950
        fsm.edge = e
        tx = fsm._clamp_takeoff(995.0, 1)
        self.assertNotAlmostEqual(tx, 950.0, msg="抬升逼近顶点时必须改挑更高的坡段")
        self.assertLess(nd.surface_y_at(tx), y_clamped, "新起跳点的表面必须更高")
        self.assertGreaterEqual(tx - nd.x_min, 12.0, "距左台沿至少 12px")
        self.assertLessEqual(nd.x_max - tx, 12.0 + 1e-6 + 44.0, "不越出右侧安全区")
        self.assertTrue(any("斜坡内缩把起跳点推到更低处" in m for m in fsm.logs), fsm.logs[-2:])

    def test_f2_flat_platform_untouched(self):
        fsm, nd, dst = self._fsm(None)           # 平地
        nd.y = 100.0
        dst.y = 40.0
        e = PlatformEdge(from_id=1, to_id=2, action="JUMP_UP", cost=0.55,
                         trigger_x=800, landing_x=800, target_y=40)
        e.takeoff_x = 800.0
        fsm.edge = e
        self.assertEqual(fsm._clamp_takeoff(800.0, 1), 800.0)

    def test_f3_slope_gap_is_conservative(self):
        # 斜坡：越往右越高 → 角色站位(700)比绳位(800)更低 → 真实落差更大
        nd = _Node(1, 0, 2000, slope=(800.0, 0.0))
        g = _Graph([nd])
        s = _make_climb((700.0, -100.0), 800.0, g, bottom_y=-560.0)
        graceful = s._conservative_gap(18.0, (700.0, -100.0))
        expect = nd.surface_y_at(700.0) - (-560.0)
        self.assertAlmostEqual(graceful, expect)
        self.assertGreater(graceful, 18.0, "斜坡上站立抓的落差必须放大（宁跳不站）")

    def test_f4_flat_gap_unchanged(self):
        g = _Graph([_Node(1, 0, 2000, y=100.0)])
        s = _make_climb((700.0, 100.0), 800.0, g, bottom_y=60.0)
        self.assertEqual(s._conservative_gap(18.0, (700.0, 100.0)), 18.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
