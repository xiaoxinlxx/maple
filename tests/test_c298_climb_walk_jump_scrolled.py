"""test_c298_climb_walk_jump_scrolled.py —— C-298（D-246）

对照 `SKILL.md` Phase 2（60Hz 小地图定位 / 滚动视口）与 Phase 3（物理、平台图与
导航 FSM、崖边安全距），并直接对应实机日志 `logs/grind_20261207_204106.log`：

  · 20:41~20:42 全程 `慢路径占比 85%`、`锚点源 hat:75`、末尾
    `[pathfsm] 中止 规划阶段拿不到世界坐标` + `[recover] 回位失败（第 1 次）`
    —— 竖版滚动小地图（101000000，inner=179×112 / canvas=179×322）在**纵向贴边**
    与**低分区间**都没有放行口径，`world_fn()` 连续十几秒 None。
  · 20:42:04 起跳段：`wx=201`、绳 `206`、`残差=+5px`、`anchor=None`（屏幕差无）
    → 旧实现强制抛物线 → `_parabola_sweep_side` 走 "offset" 兜底 →
    空中按住 right 200ms → Δx 直接摆出 40~104px（空中无横向阻尼）。

覆盖：
  A. `_tick_walk` 移动中用滞后补偿位置 `_eff_wx` 判到达；静止停稳后回到观测 `_wx`；
     高速到位清过冲历史 + 短停稳（ALIGN 窗口内不发键）
  B. `_tick_jump` 首次起跳 + 绳在头顶 + 世界已对齐 → 纯垂直 `↑+跳`（不许 offset 大斜跳）；
     抓空后（`_grab_retry > 0`）才走抛物线；`_air_hold_for` 短距缩放；`offset_small` 收口
  C. `minimap_locator`：`_fast_threshold` 纵向贴边放宽 + 两轴位移门控；
     慢路径低分不污染先验；scrolled 低分 + 有效 prior 放行；`reset_fast_path` 清连续命中判据

全部离线（合成图 + 桩对象 + 假时钟），不依赖真机。

运行：
  `.venv/Scripts/python.exe -m unittest tests.test_c298_climb_walk_jump_scrolled -v`
"""
from __future__ import annotations

import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np                                                   # noqa: E402

from src.engine.climb_fsm import ClimbCfg, ClimbSession               # noqa: E402
from src.vision import minimap_locator as ML                          # noqa: E402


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

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes or w is None:
            return None
        x = float(w[0])
        for pid, n in nodes.items():
            if float(n.x_min) <= x <= float(n.x_max):
                return pid
        return next(iter(nodes))


def _make_climb(world=(700.0, -216.0), rope_world=700.0, graph=None, bias=0.0):
    g = graph or _Graph([_Node(6, 600.0, 1000.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0)
    s.rope_x_bias = float(bias)          # 去掉默认 6.5px 系统偏差，数值更直观
    s._world = lambda: tuple(world)
    s._sense = lambda now: (None, None, tuple(world))
    s.st.held_dir = None
    return s


# ================================================================ A
class WalkEffArrivalTest(unittest.TestCase):
    """A. `_tick_walk`：移动中用 `_eff_wx` 判到达；静止时回到 `_wx`。"""

    def _walk(self, wx, held="right", hist=None):
        s = _make_climb(world=(wx, -216.0), rope_world=700.0)
        s.st.phase = "WALK"
        s.st.t_phase = time.perf_counter() - 0.5
        s.st.walk_y0 = -216.0
        s.st.held_dir = held
        s._narrow_walk = False
        s._clamped_target_x = None
        if hist:
            s._wx_hist = list(hist)
        return s

    def _hist(self, wx, vx=120.0, span=0.3):
        """构造一段 {span} 秒内匀速 vx 的世界 x 历史（供 `_wx_velocity` 用）。"""
        now = time.perf_counter()
        return [(now - span, wx - vx * span),
                (now - span * 0.5, wx - vx * span * 0.5),
                (now, wx)]

    def test_a1_moving_uses_eff_position(self):
        # 观测 wx=676 → 观测残差 +24（>tol 12，旧实现会继续按右）；
        # 但 vx=+120px/s、obs_lag=0.115s → 真实位置 ≈689.8 → 残差 ≈+10.2 → 该停。
        s = self._walk(676.0, held="right", hist=self._hist(676.0, 120.0))
        s._tick_walk(time.perf_counter())
        self.assertEqual(s.st.phase, "ALIGN",
                         "移动中必须用滞后补偿位置判到达，否则松键后惯性再过冲 15~20px")
        self.assertTrue(any("补偿后" in m for m in s.logs), s.logs[-2:])

    def test_a2_stationary_uses_observed_position(self):
        # 没按方向键（刚松键/停稳）→ 只用观测 `_wx`：残差 +24 还没到，继续走
        s = self._walk(676.0, held=None, hist=self._hist(676.0, 120.0))
        s._tick_walk(time.perf_counter())
        self.assertEqual(s.st.phase, "WALK", "静止核对不能被历史速度骗成到位")
        self.assertIn("right", s.rc.drv.downs())

    def test_a3_fast_arrival_clears_history_and_settles(self):
        s = self._walk(676.0, held="right", hist=self._hist(676.0, 120.0))
        now = time.perf_counter()
        s._tick_walk(now)
        self.assertTrue(any("高速横移" in m for m in s.logs), s.logs[-2:])
        self.assertEqual(s._wx_hist, [], "到位必须清过冲历史（前馈源）")
        self.assertGreater(s._walk_settle_until, now, "高速到位要留短停稳")
        self.assertFalse(s._settle_done)
        self.assertEqual(s._walk_overshoot_clears, 1)
        # ALIGN 的停稳窗内：一个键都不发
        n_ev = len(s.rc.drv.events)
        s._tick_align(now + 0.01)
        self.assertEqual(len(s.rc.drv.events), n_ev,
                         "停稳窗内不许再发方向键（否则把行进速度带进起跳）")
        self.assertEqual(s.st.phase, "ALIGN")

    def test_a4_slow_arrival_no_settle_flag(self):
        # 慢速（vx=20px/s < 60）→ 不触发"高速到位"分支，行为与旧版一致
        s = self._walk(700.0, held="right", hist=self._hist(700.0, 20.0))
        now = time.perf_counter()
        s._tick_walk(now)
        self.assertEqual(s.st.phase, "ALIGN")
        self.assertEqual(int(getattr(s, "_walk_overshoot_clears", 0) or 0), 0)
        self.assertLessEqual(float(getattr(s, "_walk_settle_until", 0.0) or 0.0), now)


# ================================================================ B
class JumpFirstNoOffsetTest(unittest.TestCase):
    """B. 首次起跳：绳在头顶 + 世界已对齐 → 纯垂直 `↑+跳`。"""

    def _jump(self, wx=201.0, rope=206.0, retry=0, prev_dir=None,
              screen_diff=None, world_resid=5.0, off_edge=0.0):
        s = _make_climb(world=(wx, -216.0), rope_world=rope)
        now = time.perf_counter()
        s.st.phase = "JUMP"
        s.st.t_phase = now
        s.st.held_dir = None
        s._settle_done = True
        s._settle_started_at = now - 1.0
        s._up_pressed = False
        s._up_at = 0.0
        s._grab_mode = "jump"
        s._grab_retry = int(retry)
        s._scan_prev_dir = prev_dir
        s._scan_toward_rope = False
        s._scan_world_resid = None
        s._jump_screen_diff = screen_diff
        s._jump_world_resid = world_resid
        s._off_edge_dx = off_edge
        s._force_jump_grab = False
        s._hold_miss = 0
        return s, now

    def test_b1_first_jump_overhead_aligned_is_vertical(self):
        s, now = self._jump(retry=0, screen_diff=None, world_resid=5.0)
        s._tick_jump(now)
        self.assertIn("up", s.rc.drv.downs(), "必须先按住 ↑")
        self.assertIsNone(s._pending_air_key, "首次已对齐 → 不许预置左右键")
        self.assertEqual([k for k in s.rc.drv.downs() if k in ("left", "right")], [],
                         "不许 200ms 大斜跳（实机 wx=201 / 绳=206 仍飞出 40~104px）")
        self.assertFalse(any("抛物线" in m for m in s.logs), s.logs)
        # 再走一帧：跳键下发，仍然没有横向键
        s._tick_jump(now + 0.20)
        self.assertIn("alt", s.rc.drv.downs())
        self.assertEqual([k for k in s.rc.drv.downs() if k in ("left", "right")], [])

    def test_b2_retry_after_miss_uses_parabola(self):
        # C-366 新契约：retry>=1 全部走真实「起跳带方向抛物线斜跳」，绝不原地纯垂直或延迟补按：
        # 1) prev_dir="right" + 近距残差 6px → 反向 left 抛物线扫回
        s, now = self._jump(wx=800.0, rope=806.0, retry=1, prev_dir="right",
                            screen_diff=None, world_resid=6.0)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left")
        self.assertIsNone(getattr(s, "_air_press_key", None))
        self.assertGreaterEqual(float(s._air_hold_sec), 0.08)
        self.assertLessEqual(float(s._air_hold_sec), 0.20)

        # 2) prev_dir="right" + 中距残差 26px → 反向 left 真抛物线横穿
        s2, now2 = self._jump(wx=780.0, rope=806.0, retry=1, prev_dir="right",
                              screen_diff=None, world_resid=26.0)
        s2._tick_jump(now2)
        self.assertEqual(s2._pending_air_key, "left")
        self.assertIsNone(getattr(s2, "_air_press_key", None))
        self.assertGreaterEqual(float(s2._air_hold_sec), 0.14)
        self.assertLessEqual(float(s2._air_hold_sec), 0.20)

        # 3) 远距 |残差| > 45px → 仍保留反向抛物线横穿绳轴
        s3, now3 = self._jump(wx=740.0, rope=806.0, retry=1, prev_dir="right",
                              screen_diff=None, world_resid=66.0)
        s3._tick_jump(now3)
        self.assertEqual(s3._pending_air_key, "left",
                         "远距重抓且上次朝 right 退开 → 本轮反向扫")
        self.assertGreaterEqual(float(s3._air_hold_sec), 0.14)
        self.assertLessEqual(float(s3._air_hold_sec), 0.20)
        self.assertTrue(any("抛物线" in m for m in s3.logs), s3.logs[-2:])

    def test_b3_first_jump_no_vision_but_aligned_logs_refusal(self):
        s, now = self._jump(wx=300.0, rope=302.0, retry=0, screen_diff=None,
                            world_resid=2.0)
        s._tick_jump(now)
        self.assertIsNone(s._pending_air_key)
        self.assertFalse(any("offset" in m for m in s.logs))


class AirHoldScalingTest(unittest.TestCase):
    """B'. `_air_hold_for`：短距斜跳按时长收口，不再一律 ≥0.14s。"""

    def _s(self):
        return _make_climb(world=(800.0, -216.0), rope_world=806.0)

    def test_b4_short_want_scales_down(self):
        s = self._s()
        self.assertAlmostEqual(s._air_hold_for(20.0, 0.30), 0.13, places=4)
        self.assertAlmostEqual(s._air_hold_for(10.0, 0.30), 0.08, places=4)
        self.assertAlmostEqual(s._air_hold_for(24.0, 0.30), 0.13, places=4)

    def test_b5_long_want_keeps_standard_band(self):
        s = self._s()
        self.assertAlmostEqual(s._air_hold_for(60.0, 0.30), 0.20, places=4)
        self.assertAlmostEqual(s._air_hold_for(60.0, 0.10), 0.14, places=4)

    def test_b6_offset_small_capped_at_012(self):
        s = self._s()
        self.assertAlmostEqual(s._air_hold_for(22.0, 0.30, "offset_small"), 0.12, places=4)
        self.assertAlmostEqual(s._air_hold_for(38.0, 0.30, "offset_small"), 0.12, places=4)


class ParabolaSweepSmallTest(unittest.TestCase):
    """B''. `_parabola_sweep_side` 的 "offset" 兜底：人已在绳下/没退步空间 → 小步横穿。"""

    def _s(self, wx=802.0):
        g = _Graph([_Node(6, 600.0, 1000.0)])
        return _make_climb(world=(wx, -216.0), rope_world=806.0, graph=g)

    def test_b7_under_rope_is_offset_small(self):
        s = self._s()
        key, want, src = s._parabola_sweep_side(None, 5.0, (802.0, -216.0))
        self.assertEqual(src, "offset_small", "已在绳正下方时不许再放大斜跳")
        self.assertLessEqual(want, 22.0)
        self.assertIn(key, ("left", "right"))

    def test_b8_no_room_is_offset_small(self):
        # 窄台（600~660，宽 60）：两侧余量各 30px < `parabola_offset_px+10`=38
        # → 没有真正的"先退到绳外侧"空间，只能小步横穿
        g = _Graph([_Node(6, 600.0, 660.0)])
        s = _make_climb(world=(630.0, -216.0), rope_world=632.0, graph=g)
        key, want, src = s._parabola_sweep_side(None, None, (630.0, -216.0))
        self.assertEqual(src, "offset_small")
        self.assertLessEqual(want, 22.0)

    def test_b9_room_available_keeps_full_offset(self):
        s = self._s(800.0)
        key, want, src = s._parabola_sweep_side(None, None, (800.0, -216.0))
        self.assertEqual(src, "offset")
        self.assertGreaterEqual(want, 38.0, "两侧都有空间时才做 28+10 的偏置扫")

    def test_b10_offset_small_jump_capped(self):
        s = self._s(802.0)
        now = time.perf_counter()
        s.st.phase = "JUMP"
        s.st.t_phase = now
        s._settle_done = True
        s._settle_started_at = now - 1.0
        s._up_pressed = False
        s._up_at = 0.0
        s._grab_retry = 1
        s._scan_prev_dir = None
        s._scan_toward_rope = False
        s._scan_world_resid = None
        s._jump_screen_diff = None
        s._jump_world_resid = 4.0
        s._off_edge_dx = 0.0
        s._force_jump_grab = False
        s._hold_miss = 0
        s._tick_jump(now)
        # C-366：retry=1 且 |残差|=4px → 走受限小斜跳（offset_small ≤ 0.12s），绝不原地纯垂直空跳
        self.assertIn(s._pending_air_key, ("left", "right"))
        self.assertIsNone(getattr(s, "_air_press_key", None))
        self.assertLessEqual(float(s._air_hold_sec), 0.12 + 1e-9,
                             "近距重抓不允许放大斜跳")


# ================================================================ C
class ScrolledFastPathTest(unittest.TestCase):
    """C. 竖版滚动小地图：纵向贴边放宽 / 两轴门控 / 先验与低分放行。"""

    def _loc(self, mode=ML.MODE_SCROLLED, chain=2, pad=8, warm=True):
        loc = ML.MinimapLocator.__new__(ML.MinimapLocator)
        loc.pad_px = pad
        loc.minimap_mode = mode
        loc._fast_chain = chain
        loc._fast_warm = warm
        loc.min_min = 0.0
        return loc

    def test_c1_vertical_edge_loosens(self):
        loc = self._loc()
        padded = np.zeros((120, 200), np.uint8)      # ch=120 → 有效 104，观测 60 高
        view = np.zeros((60, 60), np.uint8)
        thr, loose = loc._fast_threshold(100, loc.pad_px + 2, view, padded, 1.0, 1.0)
        self.assertAlmostEqual(thr, 0.52, places=6,
                               msg="贴上下尽头必须放宽（101000000 竖向滚动，旧实现只判左右）")
        self.assertTrue(loose)
        self.assertEqual(loc._edge_axis, "y")

    def test_c2_horizontal_edge_still_loosens(self):
        loc = self._loc()
        padded = np.zeros((120, 200), np.uint8)
        view = np.zeros((60, 60), np.uint8)
        thr, loose = loc._fast_threshold(loc.pad_px + 2, 30, view, padded, 1.0, 1.0)
        self.assertAlmostEqual(thr, 0.52, places=6)
        self.assertTrue(loose)
        self.assertEqual(loc._edge_axis, "x")

    def test_c3_vertical_displacement_gate(self):
        loc = self._loc()
        padded = np.zeros((120, 200), np.uint8)
        view = np.zeros((60, 60), np.uint8)
        thr, _ = loc._fast_threshold(100, 30, view, padded, 2.0, 15.0)
        self.assertAlmostEqual(thr, 0.62, places=6,
                               msg="纵向位移超过半个搜索窗 = 疑似锁到别层，宁走慢路径")

    def test_c4_center_stays_at_scrolled_threshold(self):
        loc = self._loc()
        padded = np.zeros((120, 200), np.uint8)
        view = np.zeros((60, 60), np.uint8)
        thr, loose = loc._fast_threshold(100, 30, view, padded, 2.0, 2.0)
        self.assertAlmostEqual(thr, 0.57, places=6)
        self.assertFalse(loose)


class SlowPathPriorTest(unittest.TestCase):
    """C'. 慢路径低分不污染先验；高分才更新。"""

    def _loc(self, canvas):
        loc = ML.MinimapLocator.__new__(ML.MinimapLocator)
        loc.pad_px = 0
        loc._scale_cache = {}
        loc._canvas_gray = canvas
        loc._canvas_grad = None
        loc._last_offset = (3.0, 4.0)
        loc._last_scale = 1.0
        loc._last_scale_used = 1.0
        loc.minimap_mode = ML.MODE_SCROLLED
        loc._fast_chain = 0
        loc._fast_warm = False
        loc._vy_pending_seq = None
        loc.fast_hits = loc.slow_hits = 0
        return loc

    def _frame(self, view):
        f = np.zeros((30, 30, 3), np.uint8)
        f[0:view.shape[0], 0:view.shape[1]] = view[..., None]
        return f

    def test_c5_low_score_keeps_prior(self):
        # canvas 与 view 是两段互不相关的噪声 → 最佳相关 ≈0.17（正数，但远低于 0.45）
        canvas = (np.random.default_rng(11).random((60, 60)) * 255).astype(np.uint8)
        view = (np.random.default_rng(99).random((24, 24)) * 255).astype(np.uint8)
        loc = self._loc(canvas)
        off, score, _ = loc._match_offset(self._frame(view), 0, 0, 24, 24)
        self.assertIsNotNone(off)
        self.assertLess(float(score), 0.45, "本用例要求确实落到低分区间")
        self.assertEqual(loc._last_offset, (3.0, 4.0), "极低分不许写先验（会把快路径带偏）")
        self.assertEqual(loc._last_scale, 1.0)
        self.assertEqual(int(loc.stale_prior_skips), 1)
        self.assertEqual(float(loc._last_scale_used), 1.0)

    def test_c6_high_score_updates_prior(self):
        canvas = (np.random.default_rng(11).random((60, 60)) * 255).astype(np.uint8)
        view = canvas[10:34, 20:44].copy()      # 唯一纹理 → 命中分 1.0、位置 (20,10)
        loc = self._loc(canvas)
        # 纵向先验先对到同一层：否则 C-285 的"纵向跳变 3 帧共识"会只采纳横向
        # （那是有意设计，不属于本用例的验证目标）。
        loc._last_offset = (3.0, 10.0)
        off, score, _ = loc._match_offset(self._frame(view), 0, 0, 24, 24)
        self.assertGreaterEqual(float(score), 0.90)
        self.assertEqual(loc._last_offset, (20.0, 10.0))
        self.assertEqual(loc._last_scale, 1.0)
        self.assertEqual(float(loc._last_scale_used), 1.0)


class LocateLowScorePassTest(unittest.TestCase):
    """C''. `locate()`：scrolled + 有效 prior + 0.46≤score<min_score → 放行。"""

    class _Tracker:
        is_detected = True
        inner_box = (0, 0, 60, 60)
        subpixel_pos = (20.0, 30.0)
        pixel_pos = (20, 30)

    def _loc(self, mode=ML.MODE_SCROLLED, score=0.50, pid=None):
        loc = ML.MinimapLocator.__new__(ML.MinimapLocator)
        loc.minimap_mode = mode
        loc.min_score = 0.55
        loc._last_offset = (10.0, 12.0)
        loc._last_scale = 1.0
        loc._last_scale_used = 1.0
        loc._last_pid = None
        loc._fast_chain = 0
        loc._fast_delta_px = None
        loc.classify = lambda box: mode
        loc._match_offset = lambda f, bx, by, bw, bh: ((10.0, 12.0), float(score), "")
        loc._canvas_to_world = lambda cx, cy, half_px=False: (1200.0, -400.0)
        loc._resolve_platform = lambda wx, wy, prefer_pid=None: (pid, None)
        return loc

    def _frame(self):
        return np.zeros((70, 70, 3), np.uint8)

    def test_c7_scrolled_rope_hanging_passes(self):
        # pid=None 模拟"挂在绳中间、离所有站立面都远"（实机 PLAN 超时的现场）
        loc = self._loc(pid=None)
        res = loc.locate(self._frame(), self._Tracker())
        self.assertTrue(res.matched, "scrolled 低分 + 有效先验必须放行，否则 world_fn 断档")
        self.assertEqual(res.degraded_reason, "scrolled_low_score_prior")
        self.assertIsNone(res.platform_id)
        self.assertEqual(int(loc.scrolled_prior_passes), 1)

    def test_c8_below_band_stays_unmatched(self):
        loc = self._loc(score=0.40)
        res = loc.locate(self._frame(), self._Tracker())
        self.assertFalse(res.matched, "0.40 太低，更像锁错位置，不许放行")

    def test_c9_full_thumb_not_passed_by_this_rule(self):
        loc = self._loc(mode=ML.MODE_FULL_THUMB, score=0.50)
        self.assertFalse(loc._scrolled_low_score_ok(0.50))

    def test_c10_no_prior_not_passed(self):
        loc = self._loc(score=0.50)
        loc._last_offset = None
        self.assertFalse(loc._scrolled_low_score_ok(0.50))

    def test_c11_fast_chain_small_delta_passes(self):
        loc = self._loc(score=0.50)
        loc._fast_chain = 3
        loc._fast_delta_px = (2.0, 1.0)
        self.assertTrue(loc._scrolled_low_score_ok(0.50))

    def test_c12_reset_clears_fast_delta(self):
        loc = self._loc(score=0.50)
        loc._fast_delta_px = (1.0, 1.0)
        loc._vy_pending_seq = None
        loc.fast_path_resets = 0
        loc.reset_fast_path()
        self.assertIsNone(loc._fast_delta_px)


if __name__ == "__main__":
    unittest.main(verbosity=2)
