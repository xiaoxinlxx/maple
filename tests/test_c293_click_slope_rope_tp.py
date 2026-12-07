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
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core import interception_driver as ID                          # noqa: E402
from src.engine import grind_bot as GB                                  # noqa: E402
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
        # C-294：时长不再固定 0.18~0.35s，而是按距离算（240,90 → 256px）
        self.assertGreaterEqual(total, 1.5 * math.hypot(240, 90)
                                / ID.InterceptionDriver.MOVE_MAX_SPEED_PX_S - 1e-6,
                                "smoothstep 峰值 1.5·dist/total，必须压住速度上限")
        self.assertLess(total, 1.0, "256px 不该慢到 1 秒以上")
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
        btns = [s for s in d.strokes if not isinstance(s, tuple)
                and s.state in (ID.MOUSE_LEFT_DOWN, ID.MOUSE_LEFT_UP)]
        btn = [s.state for s in btns]
        self.assertEqual(len(btns), 2, "一次点击只该有一个 down + 一个 up")
        self.assertEqual(btn[-2:], [ID.MOUSE_LEFT_DOWN, ID.MOUSE_LEFT_UP])
        # C-295：按键包必须是相对标志 + 零位移。绝对标志 + (0,0) 会让驱动在按下
        # 左键的同一包里把光标瞬移到屏幕左上角（实机"鼠标飞走"Bug）。
        for s in btns:
            self.assertEqual(s.flags, ID.MOUSE_MOVE_RELATIVE,
                             "左键按下/松开必须用相对包")
            self.assertEqual((s.x, s.y), (0, 0), "原地点击：按键包位移必须为 0")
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

    def test_a10_click_packets_never_absolute(self):
        """C-295 回归：按下/松开左键的包严禁 `MOUSE_MOVE_ABSOLUTE`。

        实机 Bug：旧实现是
        `InterceptionMouseStroke(state=MOUSE_LEFT_DOWN, flags=MOUSE_MOVE_ABSOLUTE,
         x=0, y=0)`。绝对标志且不带 `MOUSE_VIRTUAL_DESKTOP` 时 x/y 是 0~65535 归一化
        全屏坐标 → `(0,0)` 就是屏幕左上角，驱动在按下左键的同一包里先把光标瞬移过去，
        点击落到窗口外。修法：按键包用相对标志 + 零位移。
        """
        d = self._driver(cursor=(500, 400))
        rect = {"left": 100, "top": 50, "width": 1366, "height": 768}
        for humanize in (True, False):
            d.strokes = []
            with mock.patch.object(ID.random, "uniform", return_value=0.0), \
                    mock.patch.object(ID.time, "sleep"):
                self.assertTrue(d.click_client(700, 300, window_rect=rect,
                                               humanize=humanize))
            pkts = [s for s in d.strokes if not isinstance(s, tuple)]
            self.assertTrue(pkts, f"应当发出鼠标包（humanize={humanize}）")
            for s in pkts:
                self.assertNotEqual(
                    s.flags, ID.MOUSE_MOVE_ABSOLUTE,
                    f"点击路径出现绝对坐标包（humanize={humanize}），"
                    f"会把光标瞬移到 (0,0)")
                if s.state in (ID.MOUSE_LEFT_DOWN, ID.MOUSE_LEFT_UP):
                    self.assertEqual(s.flags, ID.MOUSE_MOVE_RELATIVE,
                                     "左键包必须是相对标志")
                    self.assertEqual((s.x, s.y), (0, 0),
                                     "按键包不许带位移，否则驱动会顺带移动光标")
            states = [s.state for s in pkts
                      if s.state in (ID.MOUSE_LEFT_DOWN, ID.MOUSE_LEFT_UP)]
            self.assertEqual(states, [ID.MOUSE_LEFT_DOWN, ID.MOUSE_LEFT_UP])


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


# ================================================================ A2
class SpeedAndStepLimitTest(unittest.TestCase):
    """A2. C-294：长距离限速 + 动态时长/步数（不再固定 0.18~0.35s / 8~13 段）。"""

    D = ID.InterceptionDriver

    @staticmethod
    def _peak(plan):
        return max(math.hypot(a, b) / max(1e-9, c) for a, b, c in plan)

    @staticmethod
    def _max_step(plan):
        return max(math.hypot(a, b) for a, b, c in plan)

    def test_s1_long_move_peak_speed_capped(self):
        plan = self.D.plan_relative_moves(1200, 0)
        self.assertTrue(plan)
        self.assertLessEqual(self._peak(plan), self.D.MOVE_MAX_SPEED_PX_S * 1.001,
                             f"1200px 的单段瞬时速度超限：{self._peak(plan):.0f}px/s")
        total = sum(p[2] for p in plan)
        self.assertGreaterEqual(total, 1.5 * 1200 / self.D.MOVE_MAX_SPEED_PX_S - 1e-6,
                                "峰值 1.5·d/total ⇒ 长距离必须靠加时长压住速度")
        self.assertGreater(total, 1.0, "旧实现 0.35s 走 1200px = 5143px/s，必须变慢")

    def test_s2_duration_scales_with_distance(self):
        short = sum(p[2] for p in self.D.plan_relative_moves(120, 0))
        long_ = sum(p[2] for p in self.D.plan_relative_moves(900, 0))
        self.assertGreater(long_, short * 3.0, "不同距离不许共用同一段 0.18~0.35s")
        self.assertLess(short, 0.5, "120px 仍要有人类手速，不能慢成散步")
        self.assertGreater(short, 0.05, "再短也得比一次采样长")

    def test_s3_steps_grow_with_distance_but_bounded(self):
        p60 = self.D.plan_relative_moves(60, 0)
        p1200 = self.D.plan_relative_moves(1200, 0)
        self.assertGreater(len(p1200), len(p60))
        self.assertEqual(len(p60), self.D.MOVE_STEP_MIN, "60px ≈2 段 → 抬到下限 8")
        self.assertLessEqual(len(p1200), self.D.MOVE_STEP_MAX)
        self.assertLessEqual(1200 / len(p1200), self.D.MOVE_MAX_STEP_PX + 1e-6,
                             "平均单步不得超过 MOVE_MAX_STEP_PX")
        self.assertLessEqual(self._max_step(p1200),
                             1.6 * self.D.MOVE_MAX_STEP_PX + 1.0,
                             "缓动峰值段约等于平均的 1.5 倍，不能失控")

    def test_s4_delay_jitter_kept_and_speed_still_capped(self):
        import random as _r
        plan = self.D.plan_relative_moves(600, 0, rng=_r.Random(7))
        delays = [p[2] for p in plan]
        self.assertGreater(max(delays) - min(delays), 1e-4, "每段 delay 要有非均匀抖动")
        self.assertGreaterEqual(sum(delays),
                                1.5 * 600 / self.D.MOVE_MAX_SPEED_PX_S - 1e-6)
        self.assertLessEqual(self._peak(plan), self.D.MOVE_MAX_SPEED_PX_S * 1.001)

    def test_s5_long_move_exact_closure_and_arc_zero(self):
        plan = self.D.plan_relative_moves(-1200, 0, rng=_Rng(arc=2.0))
        self.assertEqual(sum(p[0] for p in plan), -1200, "末段必须精确闭合")
        self.assertEqual(sum(p[1] for p in plan), 0, "弧线两端归零，总位移不能漂")

    def test_s6_correction_uses_slower_cap(self):
        # 修正段限速 420px/s，短距离（≤48px）整段耗时明显长于主段同距离
        slow = sum(p[2] for p in self.D.plan_relative_moves(
            48, 0, max_speed=self.D.CORRECT_SPEED_PX_S))
        fast = sum(p[2] for p in self.D.plan_relative_moves(48, 0))
        self.assertGreater(slow, fast, "闭环修正必须比主段更慢")


class _CursorDevice:
    """会累积相对位移的假光标设备；gain>1 模拟 Windows 指针加速。"""

    def __init__(self, x, y, gain=1.0):
        self.x, self.y, self.gain = int(x), int(y), float(gain)
        self.strokes = 0

    def send(self, strokes):
        for s in strokes:
            if isinstance(s, tuple):                 # 绝对移屏桩（不该被走到）
                self.x, self.y = s[1], s[2]
            elif s.state == 0:                       # 相对移动
                self.x += int(round(s.x * self.gain))
                self.y += int(round(s.y * self.gain))
                self.strokes += 1
        return len(strokes)


# ================================================================ A3
class ResidualCorrectTest(unittest.TestCase):
    """A3. C-294：主段之后的闭环微调（抵消指针加速造成的落点偏差）。"""

    D = ID.InterceptionDriver

    def _driver(self, cur):
        d = self.D.__new__(self.D)
        d.mice, d.context, d.target_hwnd = [11], 0, 0
        d.humanize_click = True
        d._last_focus = 0.0
        d._correct_count = 0
        d._last_correct_giveup = 0.0
        d._mouse_send = cur.send
        d._cursor_screen_pos = lambda: (cur.x, cur.y)
        d.ensure_focus = lambda force=False: True
        d.move_to_screen = lambda sx, sy: True
        return d

    def test_c1_residual_corrected_under_acceleration(self):
        cur = _CursorDevice(100, 100, gain=1.25)     # 注入 100px 实际走 125px
        d = self._driver(cur)
        rect = {"left": 0, "top": 0, "width": 800, "height": 600}
        with mock.patch.object(ID.random, "uniform", return_value=0.0), \
                mock.patch.object(ID.time, "sleep"):
            ok = d.click_client(200, 100, window_rect=rect)
        self.assertTrue(ok)
        self.assertGreater(d._correct_count, 0, "有残差必须补，否则加速下越点越偏")
        self.assertLessEqual(abs(cur.x - 200), self.D.CORRECT_PX + 1,
                             f"闭环后必须落在目标附近（实际 x={cur.x}）")

    def test_c2_far_residual_gives_up(self):
        cur = _CursorDevice(100, 100, gain=0.0)      # 光标完全不响应注入
        d = self._driver(cur)
        rect = {"left": 0, "top": 0, "width": 800, "height": 600}
        with mock.patch.object(ID.random, "uniform", return_value=0.0), \
                mock.patch.object(ID.time, "sleep"):
            d.click_client(500, 100, window_rect=rect)
        self.assertEqual(d._correct_count, 0,
                         "偏差 > CORRECT_MAX_STEP_PX 时不许追着跑（防死循环）")
        self.assertGreaterEqual(d._last_correct_giveup, 300)

    def test_c3_already_on_target_no_correction(self):
        cur = _CursorDevice(200, 100)
        d = self._driver(cur)
        rect = {"left": 0, "top": 0, "width": 800, "height": 600}
        with mock.patch.object(ID.random, "uniform", return_value=0.0), \
                mock.patch.object(ID.time, "sleep"):
            self.assertTrue(d.click_client(200, 100, window_rect=rect))
        self.assertEqual(d._correct_count, 0, "已经到位就不该再发修正包")
        self.assertEqual(cur.strokes, 0, "零位移不该产生相对移动包")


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


# ================================================================ G
class _FocusDriver:
    """桩驱动：记录 click_client 调用（含线程名），可选模拟拟人移动耗时。"""

    def __init__(self, wait=0.0):
        self.calls = []
        self.wait = float(wait)

    def click_client(self, x, y, humanize=True):
        if self.wait > 0:
            time.sleep(self.wait)
        self.calls.append((int(x), int(y), threading.current_thread().name))
        return True


class _KeyDriver(_FocusDriver):
    def __init__(self):
        super().__init__()
        self.downs, self.ups = [], []

    def key_down(self, k):
        self.downs.append(str(k))

    def key_up(self, k):
        self.ups.append(str(k))

    def ensure_focus(self, force=False):
        return True


class _NoGapHuman:
    def turn_gap(self):
        return 0.0


class FocusClickAsyncTest(unittest.TestCase):
    """G. C-294：点画面恢复焦点 —— 非阻塞 + 冷却 + 焦点窗口门控。

    实机 `logs/grind_20261207_172043.log`：`_check_stuck` 每 1.2s 调一次
    `_click_game_view`，每次 `time.sleep(0.25)` + 拟人分段移动，`[control] tick`
    峰值 813/840ms（40Hz 主环预算 25ms）。
    """

    def _worker(self, drv, cfg=None, mode=None):
        cw = GB.ControlWorker.__new__(GB.ControlWorker)
        cw.cfg = dict(cfg or {})
        cw.driver = drv
        cw.log = (lambda m: None)
        cw.dry_run = False
        cw.actions = 0
        cw.vision = None
        cw._stopped = threading.Event()
        cw._focus_click_at = 0.0
        cw._focus_click_busy = False
        cw._focus_settle_until = 0.0
        cw._focus_click_count = 0
        cw._focus_click_skip = 0
        cw._focus_click_q = None
        cw._focus_click_thread = None
        cw._focus_click_dispatch = None
        cw._focus_click_done = True
        # C-295：模式默认取 cfg，显式 `mode=` 优先
        raw = mode if mode is not None else cw.cfg.get("focus_click_mode")
        cw.focus_click_mode = GB.ControlWorker._norm_focus_click_mode(raw)
        cw._focus_click_boot_done = False
        return cw

    def _stuck_puppet(self, cw, drv):
        """把 `_check_stuck` 的自救动作全部打桩：用例只关心"点没点画面"。"""
        cw._focus_click_dispatch = (lambda r: drv.click_client(700, 300))
        cw._release_moves = (lambda: None)
        cw._key_down = (lambda k: None)
        cw._at = (lambda t, fn: None)
        cw._hold_dir = (lambda d: None)
        cw._tap_async = (lambda k, ms=70: None)
        cw._maybe_switch_input_mode = (lambda: None)
        cw._held_dir = "right"
        cw.patrol_dir = "right"
        cw._stuck_mark = None
        cw._stuck_hits = 0
        cw.no_move_events = 0
        cw._last_attack = 0.0
        cw._tp_settle_until = 0.0
        cw._fence_released_at = 0.0
        cw._chase = None
        cw._mode_switched = True
        return cw

    def test_g1_click_game_view_returns_immediately(self):
        drv = _FocusDriver(wait=0.30)                 # 拟人长距离移动的典型耗时
        cw = self._worker(drv, mode="auto")
        t0 = time.perf_counter()
        ok = cw._click_game_view("测试")
        dt = time.perf_counter() - t0
        try:
            self.assertTrue(ok)
            self.assertLess(dt, 0.10, f"主环被点击阻塞了 {dt * 1000:.0f}ms")
            self.assertEqual(drv.calls, [], "点击必须后台执行，不能同步完成")
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline and (
                    not drv.calls or cw._focus_click_busy):
                time.sleep(0.01)
            self.assertEqual(len(drv.calls), 1, "请求应被后台线程兑现一次")
            self.assertNotEqual(drv.calls[0][2], threading.current_thread().name,
                                "必须在后台线程执行，否则仍然阻塞控制环")
            self.assertFalse(cw._focus_click_busy, "完成后必须清掉门控标志")
            self.assertGreater(cw._focus_settle_until, 0.0)
        finally:
            cw._stopped.set()

    def test_g2_stuck_focus_click_is_throttled(self):
        drv = _FocusDriver()
        cw = self._worker(drv, {"focus_click_cooldown_sec": 9.0,
                                "stuck_check_sec": 1.2,
                                "stuck_min_norm": 0.004}, mode="auto")
        self._stuck_puppet(cw, drv)
        snap = SimpleNamespace(dot_norm=(0.405, 0.5))
        clock = {"t": 1000.0}
        with mock.patch.object(GB.time, "perf_counter", lambda: clock["t"]):
            for _ in range(10):                       # 10 次 × 1.3s ≈ 13s
                clock["t"] += 1.3
                cw._check_stuck(snap)
        self.assertEqual(len(drv.calls), 2,
                         f"13s 内只该点 2 次（冷却 9s），实际 {len(drv.calls)} 次")
        self.assertGreaterEqual(cw._focus_click_skip, 6, "被冷却挡下的请求要计数")

    def test_g3_hold_dir_gated_during_focus_window(self):
        drv = _KeyDriver()
        cw = self._worker(drv)
        cw.human = _NoGapHuman()
        cw._turn_pending_dir = None
        cw._turn_pending_at = 0.0
        cw._chase = None
        cw._turn_blocked = 0
        cw._turn_block_log_at = 0.0
        cw._held_dir = None
        cw._focus_settle_until = time.perf_counter() + 0.5
        cw._hold_dir("right")
        self.assertEqual(drv.downs, [], "焦点恢复窗口内不许发方向键（游戏收不到）")
        self.assertIsNone(cw._held_dir, "被门控挡下时不能留下假状态")
        cw._focus_settle_until = 0.0
        cw._hold_dir("right")
        self.assertEqual(drv.downs, ["right"], "窗口过去后必须能正常按下")

    def test_g4_no_cfg_uses_defaults(self):
        """冷却默认 9s 仍生效（模式显式 auto）；未配置模式时默认 off 见 g8。"""
        drv = _FocusDriver()
        cw = self._worker(drv, mode="auto")
        self.assertEqual(cw.cfg.get("focus_click_cooldown_sec",
                                    GB.ControlWorker.FOCUS_CLICK_COOLDOWN_SEC), 9.0)
        cw._focus_click_dispatch = (lambda r: drv.click_client(700, 300))
        self.assertTrue(cw._click_game_view("启动"))
        self.assertFalse(cw._click_game_view("检测到无位移"),
                         "默认 9s 冷却内第二次必须被挡")
        self.assertEqual(len(drv.calls), 1)
        cw._stopped.set()

    def test_g5_pending_turn_gated_too(self):
        """换向的"到点补按"也必须让位于焦点窗口（否则 20~70ms 间隙里漏发一次）。"""
        drv = _KeyDriver()
        cw = self._worker(drv)
        cw.human = _NoGapHuman()
        cw._held_dir = None
        cw._turn_pending_dir = "left"
        cw._turn_pending_at = 0.0
        cw._focus_settle_until = time.perf_counter() + 0.5
        cw._flush_pending_dir(time.perf_counter())
        self.assertEqual(drv.downs, [], "焦点窗口内不许补按换向键")
        self.assertEqual(cw._turn_pending_dir, "left", "意图必须保留，不许丢")
        cw._focus_settle_until = 0.0
        cw._flush_pending_dir(time.perf_counter())
        self.assertEqual(drv.downs, ["left"], "窗口过去后补上")

    # ---- C-295：自动鼠标点击可关闭 ----
    def test_g6_off_mode_never_touches_mouse(self):
        """`off`：不点、不起后台线程、不推 settle（方向键照常发）。"""
        drv = _KeyDriver()
        cw = self._worker(drv, mode="off")
        cw.human = _NoGapHuman()
        cw._turn_pending_dir = None
        cw._turn_pending_at = 0.0
        cw._chase = None
        cw._turn_blocked = 0
        cw._turn_block_log_at = 0.0
        cw._held_dir = None
        self.assertFalse(cw._click_game_view("检测到无位移"))
        self.assertEqual(drv.calls, [], "off 模式绝不调用 click_client")
        self.assertIsNone(cw._focus_click_q, "不该启动后台点击线程")
        self.assertIsNone(cw._focus_click_thread)
        self.assertEqual(cw._focus_settle_until, 0.0, "不该推 settle 窗口")
        self.assertFalse(cw._focus_settle_active())
        self.assertGreaterEqual(cw._focus_click_skip, 1, "被模式挡下的请求要计数")
        cw._hold_dir("right")
        self.assertEqual(drv.downs, ["right"], "off 模式不许拦住方向键")

    def test_g7_startup_mode_clicks_once(self):
        """`startup`：启动点一次；之后 `_check_stuck` 反复请求也不再点。"""
        drv = _FocusDriver()
        cw = self._worker(drv, {"stuck_check_sec": 1.2,
                                "stuck_min_norm": 0.004}, mode="startup")
        self._stuck_puppet(cw, drv)
        self.assertTrue(cw._click_game_view("启动"), "启动那次必须允许")
        self.assertEqual(len(drv.calls), 1)
        self.assertTrue(cw._focus_click_boot_done)
        snap = SimpleNamespace(dot_norm=(0.405, 0.5))
        clock = {"t": 1000.0}
        with mock.patch.object(GB.time, "perf_counter", lambda: clock["t"]):
            for _ in range(12):                       # ≈15.6s，远超 9s 冷却
                clock["t"] += 1.3
                cw._check_stuck(snap)
        self.assertEqual(len(drv.calls), 1,
                         f"startup 模式启动外不许再点，实际 {len(drv.calls)} 次")
        cw._stopped.set()

    def test_g8_mode_normalization_and_default_off(self):
        """非法值一律回落 `off`；默认值就是 `off`，且 `config.json` 落盘一致。"""
        norm = GB.ControlWorker._norm_focus_click_mode
        self.assertEqual(GB.ControlWorker.FOCUS_CLICK_MODE, "off", "默认必须关")
        self.assertEqual(norm(None), "off")
        self.assertEqual(norm(""), "off")
        self.assertEqual(norm("OFF "), "off")
        self.assertEqual(norm("Startup"), "startup")
        self.assertEqual(norm("auto"), "auto")
        for bad in ("yes", "1", "true", "always", "on"):
            self.assertEqual(norm(bad), "off", f"非法值 {bad!r} 必须回落 off")
        import json
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fp:
            cfg = json.load(fp)
        self.assertEqual(cfg["grind"].get("focus_click_mode"), "off",
                         "config.json 的 grind.focus_click_mode 必须默认 off")
        # 未配置该键的旧配置：默认 off
        cw = self._worker(_FocusDriver())
        self.assertEqual(cw.focus_click_mode, "off")

    def test_g9_focus_if_needed_logs_once_when_off(self):
        """`off` 下 `_focus_if_needed` 只打一条提示，且从不点击。"""
        drv = _FocusDriver()
        logs = []
        cw = self._worker(drv, mode="off")
        cw.log = logs.append
        cw._focus_click_done = False
        cw._focus_if_needed()
        cw._focus_if_needed()
        cw._focus_if_needed()
        self.assertEqual(drv.calls, [], "off 模式从不点画面")
        self.assertEqual(len(logs), 1, f"启动提示只该打一条，实际 {logs}")
        self.assertIn("已关闭", logs[0])
        self.assertTrue(cw._focus_click_done)


if __name__ == "__main__":
    unittest.main(verbosity=2)
