"""C-289：魔法密林（101000000）实测四类问题的离线单测。

对照 `SKILL.md` Phase 2（定位快路径/边缘匹配）/ Phase 3（崖边安全距、攀爬方向）
与 Phase 8（验收门禁）。全部离线：合成图 + 桩对象，不碰窗口/进程。

覆盖：
  A. `climb_fsm` 扫绳语义：`_scan_toward_rope=True` 时重抓**不再反向抛物线**
     （旧实现把刚走近的位移原地抵消，实测 41→48 的 Δx 一路 -51→-138px）
  B. `climb_fsm` 越扫越远止损：连续两轮残差同号增大且 >90px → 提前 abort
  C. `path_fsm` 崖边硬门控：`_edge_room <= 0` 绝不向外发方向键，
     先在台内退一小步；`0 < _edge_room <= 8.5` 跳过同向预压（纯垂直起跳）
  D. `path_fsm` 起跳未触发重试：`_room <= 0` 直接 `_fail_edge` 重规划
  E. `minimap_locator` scrolled 快路径阈值分级 + 贴边宽容 + `reset_fast_path`
  F. `grind_bot` RECOVER 无世界坐标自愈脱困（4s 阈值 / 3 轮 / 5s 冷却）
  G. `platform_graph` 边缘窄台连跳风险代价 + 瞬移边开关

运行：`.venv/Scripts/python.exe -m unittest tests.test_c289_climb_edge_scrolled -v`
"""
from __future__ import annotations

import os
import sys
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession          # noqa: E402
from src.engine.path_fsm import PathFSM                          # noqa: E402
from src.engine.platform_graph import (                          # noqa: E402
    PlatformEdge, PlatformGraph, PlatformGraphBuilder)
from src.engine.grind_bot import ControlWorker                   # noqa: E402
from src.vision import minimap_locator as ML                     # noqa: E402


# ---------------------------------------------------------------- 合成件
class _Node:
    def __init__(self, nid, x0, x1, y=0.0):
        self.id, self.x_min, self.x_max, self.y = nid, x0, x1, y
        self.center_x = (x0 + x1) / 2.0
        self.center_y = y
        self.length = x1 - x0

    def surface_y_at(self, x):
        return float(self.y)


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return ()

    def walk_siblings(self, pid, wx):
        return {int(pid)}

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        return (min(xs), max(xs), 0.0, 400.0)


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
        return [k for a, k in self.events if a == "down"]


class _RC:
    jump_key = "alt"

    def __init__(self, graph, world):
        self.drv = _Drv()
        self.graph = graph
        self.feet_offset_world = 38.0
        self.world_fn = lambda: tuple(world)
        self._world = tuple(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes:
            return None
        x = float(w[0])
        for pid, n in nodes.items():
            if float(n.x_min) <= x <= float(n.x_max):
                return pid
        return next(iter(nodes))


class _Anchor:
    def __init__(self, x, y=400.0):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


class _Rope:
    def __init__(self, x):
        self.x = x


def _make_climb(world=(700.0, -216.0), rope_world=787.0, node=None):
    g = _Graph([node or _Node(6, 372.0, 1061.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (None, None, tuple(world))     # 视野不可信
    s.st.held_dir = None
    s.st.phase = "JUMP"
    s.st.t_phase = 0.0
    s._settle_done = True
    s._grab_retry = 0
    s._scan_prev_dir = None
    s._micro_done_at = 0.0
    s._off_edge_dx = 0.0
    s._pending_air_key = None
    s._air_hold_sec = 0.17
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    return s


def _prep_scan_jump(s, now, prev_dir, toward, resid):
    """把 `_tick_jump` 推到"扫绳重抓的抛物线判定"。"""
    s._grab_retry = 1
    s._visual_dx = lambda *a, **k: None            # 视野不可信
    s._scan_prev_dir = prev_dir
    s._scan_toward_rope = toward
    s._scan_world_resid = resid
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    s.st.t_phase = now - 1.0
    s._settle_started_at = now - 1.0


# ---------------------------------------------------------------- A
class ScanDirectionTest(unittest.TestCase):
    """A. 扫绳语义：朝绳走近过就不再反向跳。"""

    def test_a1_toward_rope_keeps_direction(self):
        s = _make_climb()
        now = time.perf_counter()
        # 上次往 left 走近（back=left），世界残差 +160（绳在左）
        _prep_scan_jump(s, now, prev_dir="left", toward=True, resid=160.0)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left",
                         "朝绳走近过就必须继续朝绳，绝不能按 _scan_prev_dir 反跳")
        self.assertTrue(any("继续朝绳" in m for m in s.logs), s.logs[-2:])

    def test_a2_toward_rope_with_small_resid_is_vertical(self):
        s = _make_climb()
        now = time.perf_counter()
        _prep_scan_jump(s, now, prev_dir="left", toward=True, resid=12.0)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left", "C-366：retry>=1 绝不原地纯垂直，继续朝绳 left 做抛物线斜跳")
        self.assertTrue(any(("抛物线斜跳" in m or "继续朝绳" in m) for m in s.logs), s.logs[-2:])

    def test_a3_reverse_still_allowed_for_micro_scan(self):
        s = _make_climb()
        now = time.perf_counter()
        # 小残差交替微扫（toward=False）+ 上次退开 right → 仍反向扫回 left
        _prep_scan_jump(s, now, prev_dir="right", toward=False, resid=None)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left")
        self.assertTrue(any("反向扫" in m for m in s.logs), s.logs[-2:])

    def test_a4_toward_flag_ignored_when_resid_missing(self):
        s = _make_climb()
        now = time.perf_counter()
        _prep_scan_jump(s, now, prev_dir="right", toward=True, resid=None)
        s._tick_jump(now)
        # 没有世界残差 → 退回老的"反向扫"策略，不能崩
        self.assertEqual(s._pending_air_key, "left")


# ---------------------------------------------------------------- B
class ScanDriftAbortTest(unittest.TestCase):
    """B. 越扫越远止损。"""

    def _hold_session(self, prev_resid, resid):
        # resid = _wx(wp) - rope_world_x；wp=(600,-100) 固定 → 反推绳位
        s = _make_climb(world=(600.0, -100.0), rope_world=600.0 - float(resid))
        now = time.perf_counter()
        s.st.phase = "HOLD"
        s.st.t_phase = now - 2.0          # el > 1.6s
        s.st.y0_world = -100.0
        s.st.best_y_world = -100.0        # rise_now = 0，从没挂上绳
        s.st.last_progress = now - 5.0
        s.st.held_dir = "up"
        s._grab_retry = 1                 # 本轮计数会变 2
        s._scan_prev_resid = prev_resid
        s._scan_prev_src = "world"
        s._scan_prev_dir = None
        s._dropped_layer = lambda: False
        s._scan_allowed = lambda *a, **k: True
        s._eff_wx = lambda wp: 600.0 if wp is not None else None
        s._world = lambda: (600.0, -100.0)
        return s, now, float(resid)

    def test_b1_abort_when_resid_grows_past_90(self):
        # resid 符号：`_eff_wx - rope_world_x` = -400（同号、增大、>90）
        s, now, _ = self._hold_session(prev_resid=-300.0, resid=-400.0)
        s._tick_hold(now)
        self.assertTrue(s.done, "应提前 abort（不再耗扫绳预算）")
        self.assertFalse(s.ok)
        self.assertIn("越扫越远", str(s.result.get("reason", "")))

    def test_b2_no_abort_when_under_threshold(self):
        # C-352（所有者指令）：抓空后 |resid| > 45px 一律回 WALK 走近，不再原地扫绳；
        # 但"中止(abort)"仍只在 >90px 的越扫越远时发生。
        s, now, _ = self._hold_session(prev_resid=-60.0, resid=-80.0)
        s._tick_hold(now)
        self.assertFalse(s.done, "|resid| 未超 90px 不该中止")
        self.assertEqual(s.st.phase, "WALK", ">45px 应回 WALK 走近（C-352）")


# ---------------------------------------------------------------- C
class EdgeJumpTest(unittest.TestCase):
    """C. 崖边硬门控。"""

    def _fsm(self, world, action="JUMP_LEFT", nodes=None, frm=2, to=1):
        g = _Graph(nodes or [_Node(1, 0.0, 1000.0), _Node(2, 1000.0, 2000.0)])
        rc = _RC(g, world)
        fsm = PathFSM(g, rc, lambda: tuple(world), log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=frm, to_id=to, action=action, cost=0.5,
                         trigger_x=1000.0, landing_x=900.0)
        e.takeoff_x = 1000.0
        fsm.edge = e
        fsm.state = "JUMP"
        fsm.t_state = time.perf_counter() - 1.0
        fsm._jump_stage = 1
        fsm._jump_at = 0.0
        fsm._wx_vx = 0.0
        fsm._last_walk_dir = "left"
        fsm._jump_aim = None
        fsm._jump_brake_done = False
        fsm._edge_fix_tries = 0
        return fsm

    def test_c1_inside_room_steps_back(self):
        fsm = self._fsm(world=(1000.0, 0.0))    # 离左沿 0px（已到沿上）
        fsm._jump_cache_reset = True
        fsm._tick_jump(time.perf_counter())
        downs = fsm.rc.drv.downs()
        self.assertNotIn("left", downs, "已在沿上还敢按 left = 自己走下台")
        self.assertIn("right", downs, "内侧有余量 → 先向台内退一小步")
        self.assertEqual(fsm._jump_stage, 0, "退回后回到停稳相位")
        self.assertTrue(any("禁止向外预压" in m for m in fsm.logs), fsm.logs[-2:])

    def test_c2_no_inside_room_fails_edge(self):
        # 起点就在最左端、平台又极窄 → 内侧也没有 12px
        fsm = self._fsm(world=(1000.0, 0.0),
                        nodes=[_Node(1, 0.0, 1000.0), _Node(2, 1000.0, 1005.0)])
        fsm._tick_jump(time.perf_counter())
        self.assertEqual(fsm.state, "PLAN", "台内无余量 → 直接判边失败并重规划")
        self.assertTrue(any("台沿外" in m for m in fsm.logs), fsm.logs[-2:])

    def test_c3_critical_room_skips_preload(self):
        fsm = self._fsm(world=(1005.0, 0.0))    # 离左沿 5px ≤ 8.5
        fsm._tick_jump(time.perf_counter())
        self.assertNotIn("left", fsm.rc.drv.downs(), "≤8.5px 不许同向预压")
        self.assertEqual(fsm._jump_stage, 2, "应直接进起跳相位")
        self.assertTrue(any("纯垂直起跳" in m for m in fsm.logs), fsm.logs[-2:])

    def test_c4_stage2_presses_aim_in_air(self):
        fsm = self._fsm(world=(1005.0, 0.0))
        fsm._jump_stage = 2
        fsm._jump_at = 0.0
        fsm._jump_aim = None
        fsm._tick_jump(time.perf_counter())
        self.assertEqual(fsm._jump_aim, "left",
                         "地面没预压时，方向键必须在离地同时按下")
        self.assertEqual(fsm._jump_stage, 3)


# ---------------------------------------------------------------- D
class RetryOutsideEdgeTest(unittest.TestCase):
    """D. 起跳未触发重试的越界判定。"""

    def test_d1_room_negative_fails_edge(self):
        # #1 [0,999] 不含 1000 → 世界 x=1000 唯一归属 #2；#2 只有 5px 宽 →
        # 朝左余量 0、内侧余量 5 < 12，退不回去，只能 fail_edge
        g = _Graph([_Node(1, 0.0, 999.0), _Node(2, 1000.0, 1005.0)])
        world = (1000.0, 0.0)
        rc = _RC(g, world)
        fsm = PathFSM(g, rc, lambda: world, log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=2, to_id=1, action="JUMP_LEFT", cost=0.5,
                         trigger_x=1000.0, landing_x=900.0)
        e.takeoff_x = 1000.0
        fsm.edge = e
        fsm.state = "JUMP"
        fsm._jump_stage = 5
        fsm._jump_retry = 0
        fsm._jump_at = 0.0
        fsm._jump_land_at = time.perf_counter() - 1.0   # 已过起跳观察窗
        fsm._jump_y0 = fsm._jump_y_lo = fsm._jump_y_hi = 0.0
        fsm._release_jump_keys = lambda: None
        fsm._jump_retry += 1        # 已用完 1 次重按 → 走到微调分支
        fsm._tick_jump(time.perf_counter())
        self.assertEqual(fsm.state, "PLAN", "站位在台沿外 → 必须快速 fail_edge")
        self.assertTrue(any("台沿外" in m for m in fsm.logs), fsm.logs[-2:])


# ---------------------------------------------------------------- E
class FastPathThresholdTest(unittest.TestCase):
    """E. scrolled 快路径阈值分级。"""

    def _loc(self, mode=ML.MODE_SCROLLED, chain=2, pad=12):
        loc = ML.MinimapLocator.__new__(ML.MinimapLocator)
        loc.pad_px = pad
        loc.minimap_mode = mode
        loc._fast_chain = chain
        return loc

    def _shapes(self, pad=12, cw=176, ch=76, vw=30, vh=30):
        padded = np.zeros((ch + 2 * pad, cw + 2 * pad), dtype=np.uint8)
        view = np.zeros((vh, vw), dtype=np.uint8)
        return padded, view

    def test_e1_full_thumb_stays_strict(self):
        loc = self._loc(mode=ML.MODE_FULL_THUMB, chain=9)
        padded, view = self._shapes()
        thr, loose = loc._fast_threshold(40, 20, view, padded, 2.0)
        self.assertAlmostEqual(thr, 0.62, places=6)
        self.assertFalse(loose)

    def test_e2_no_chain_keeps_strict(self):
        loc = self._loc(chain=0)
        padded, view = self._shapes()
        thr, _ = loc._fast_threshold(40, 20, view, padded, 2.0)
        self.assertAlmostEqual(thr, 0.62, places=6, msg="首帧/刚丢失时必须严格")

    def test_e3_scrolled_with_chain_lowers(self):
        loc = self._loc(chain=2)
        padded, view = self._shapes()
        # C-298：纵向尽头也计入"贴边放宽"，本用例只验"不在边缘 → 0.57"，
        # 故把 py 放到画布纵向中间（py=20 时 top=8 ≤ MATCH_WINDOW，会被判成贴边）。
        thr, loose = loc._fast_threshold(40, 35, view, padded, 3.0)
        self.assertAlmostEqual(thr, 0.57, places=6)
        self.assertFalse(loose)

    def test_e4_big_camera_jump_keeps_strict(self):
        loc = self._loc(chain=2)
        padded, view = self._shapes()
        thr, _ = loc._fast_threshold(40, 20, view, padded, 15.0)
        self.assertAlmostEqual(thr, 0.62, places=6,
                               msg="横移超过半个搜索窗 = 疑似锁错，宁可走慢路径")

    def test_e5_canvas_edge_loosens(self):
        loc = self._loc(chain=2)
        padded, view = self._shapes()
        thr, loose = loc._fast_threshold(loc.pad_px + 2, 20, view, padded, 2.0)
        self.assertAlmostEqual(thr, 0.52, places=6)
        self.assertTrue(loose, "贴左尽头 → 标记为边缘宽容命中")

    def test_e6_reset_fast_path_clears_chain_and_scale(self):
        loc = self._loc(chain=5)
        loc._last_offset = (3.0, 4.0)
        loc._last_scale = 0.75
        loc._vy_pending_seq = [1.0, 2.0]
        loc.reset_fast_path()
        self.assertIsNone(loc._last_offset)
        self.assertIsNone(loc._last_scale)
        self.assertIsNone(loc._vy_pending_seq)
        self.assertEqual(loc._fast_chain, 0)
        self.assertEqual(loc.fast_path_resets, 1)


# ---------------------------------------------------------------- F
class RecoverEscapeTest(unittest.TestCase):
    """F. RECOVER 无世界坐标自愈脱困。"""

    def _worker(self):
        w = ControlWorker.__new__(ControlWorker)
        w.logs = []
        w.log = lambda m, *a, **k: w.logs.append(str(m))
        w.state = "IDLE"
        w._set_state = lambda s, why="": setattr(w, "state", (s, why))
        w.holds = []
        w.releases = []
        w._hold_dir = lambda d: w.holds.append(d)
        w._release_moves = lambda: w.releases.append(1)
        w.vision = None                  # 无 locator 也不能崩
        w.patrol_dir = "right"
        w._home_bounds = (100.0, 300.0)
        w._recover_cooldown_until = 0.0
        w._last_matched_world = ((180.0, -50.0), 0.0)   # home 中心 200 > 180 → right
        w._world_lost_since = None
        w._world_escape_tries = 0
        w._world_escape_release_at = 0.0
        w._world_escape_until = 0.0
        w._world_escape_warned = False
        return w

    def test_f1_short_loss_does_nothing(self):
        w = self._worker()
        now = 1000.0
        self.assertFalse(w._recover_world_escape(now))
        self.assertFalse(w._recover_world_escape(now + 1.0))
        self.assertEqual(w.holds, [], "4s 内不该动角色")

    def test_f2_escape_triggers_pulse_after_4s(self):
        w = self._worker()
        now = 1000.0
        w._recover_world_escape(now)
        self.assertTrue(w._recover_world_escape(now + 5.0))
        self.assertEqual(w.holds, ["right"], "应朝 home 中心方向发脉冲")
        self.assertEqual(w._world_escape_tries, 1)
        self.assertGreater(w._world_escape_release_at, now + 5.0)

    def test_f3_pulse_released_then_settle(self):
        w = self._worker()
        now = 1000.0
        w._recover_world_escape(now)
        w._recover_world_escape(now + 5.0)
        rel = w._world_escape_release_at
        self.assertTrue(w._recover_world_escape(rel + 0.01))
        self.assertTrue(w.releases, "脉冲到点必须松键")
        self.assertGreater(w._world_escape_until, rel)

    def test_f4_gives_up_after_plan_exhausted(self):
        # C-290：轮数上限 3 → 5（挂绳时横向脉冲无效，需要方向+跳/up/down+跳）
        w = self._worker()
        t = 1000.0
        w._recover_world_escape(t)
        for i in range(ControlWorker.WORLD_ESCAPE_MAX_TRIES + 1):
            t += 5.0
            w._recover_world_escape(t)
            t = max(t, w._world_escape_release_at + 0.01)
            w._recover_world_escape(t)
            t = max(t, w._world_escape_until + 0.01)
        self.assertLessEqual(w._world_escape_tries, ControlWorker.WORLD_ESCAPE_MAX_TRIES,
                             "轮数不超过上限")
        self.assertTrue(any("仍失败" in m for m in w.logs), w.logs[-3:])
        self.assertGreater(w._recover_cooldown_until, 0.0, "应进 5s 冷却")


# ---------------------------------------------------------------- G
class GraphRiskTest(unittest.TestCase):
    """G. 边缘窄台连跳风险 + 瞬移边开关。"""

    def _build(self, risk):
        g = PlatformGraph(map_id=101000000)
        # 宽平台 0..1000 定义地图 X 极值；三块 60px 窄台贴着左极值 → 风险边
        for n in (_Node(1, 0.0, 1000.0, 0.0), _Node(2, 0.0, 60.0, 0.0),
                  _Node(3, 0.0, 60.0, 0.0), _Node(4, 0.0, 60.0, 0.0),
                  _Node(5, 0.0, 1000.0, -200.0)):
            g.add_node(n)

        def add(frm, to, action, cost, x=530.0):
            e = PlatformEdge(from_id=frm, to_id=to, action=action, cost=cost,
                             trigger_x=x, landing_x=x)
            e.takeoff_x = x
            g.add_edge(e)

        add(1, 2, "JUMP_LEFT", 0.1, 30.0)
        add(2, 3, "JUMP_RIGHT", 0.1, 30.0)
        add(3, 4, "JUMP_LEFT", 0.1, 30.0)
        add(4, 5, "JUMP_UP", 1.0, 30.0)
        add(1, 5, "JUMP_UP", 2.0, 30.0)      # 直连（少跳但单步贵）
        g.EDGE_RISK_EXTRA = risk
        return g

    def test_g1_risky_narrow_edge_detection(self):
        g = self._build(3.0)
        e_narrow = [e for e in g.get_edges_from(3) if e.to_id == 4][0]
        self.assertTrue(g._risky_narrow_edge(e_narrow),
                        "宽 60 <70 且贴地图左极值 → 风险边")
        e_wide = [e for e in g.get_edges_from(1) if e.to_id == 5][0]
        self.assertFalse(g._risky_narrow_edge(e_wide), "宽 500 的中心平台不算风险")

    def test_g2_risk_penalty_changes_route(self):
        g0 = self._build(0.0)
        r0, m0 = g0.find_path_from_position(1, 30.0, 5, return_metric=True)
        g1 = self._build(3.0)
        r1, m1 = g1.find_path_from_position(1, 30.0, 5, return_metric=True)
        self.assertEqual([e.action for e in r0],
                         ["JUMP_LEFT", "JUMP_RIGHT", "JUMP_LEFT", "JUMP_UP"],
                         "无风险罚时应走 4 步廉价横跳链")
        self.assertEqual([e.action for e in r1], ["JUMP_UP"],
                         "加罚后应选直连，而不是连跳边缘窄台")
        self.assertGreater(m1[0], m0[0], "罚值必须体现在 metric 上")

    def test_g3_teleport_edges_follow_config(self):
        off = PlatformGraphBuilder.build_from_map_dict
        import json
        path = os.path.join(ROOT, "assets", "maps", "211040000.json")
        if not os.path.isfile(path):
            self.skipTest("缺 assets/maps/211040000.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        g_off = off(data, merge_short_platforms=True, enable_teleport=False,
                    teleport_distance_px=180, movement_speed_percent=100)
        g_on = off(data, merge_short_platforms=True, enable_teleport=True,
                   teleport_distance_px=180, movement_speed_percent=100)
        n_off = sum(1 for n in g_off.nodes for e in g_off.get_edges_from(n)
                    if str(e.action).startswith("TELEPORT"))
        n_on = sum(1 for n in g_on.nodes for e in g_on.get_edges_from(n)
                   if str(e.action).startswith("TELEPORT"))
        self.assertEqual(n_off, 0, "未启用时不得出现瞬移边")
        self.assertGreater(n_on, 0, "启用后必须生成 TELEPORT_* 边")


if __name__ == "__main__":
    unittest.main(verbosity=2)
