"""C-366：恢复真实「起跳带方向抛物线斜跳」与 211040000 x_offset 标定离线单测。

覆盖：
  1. 起跳键序：斜跳时必须先按下方向键、再按下跳键（确保离地帧赋予水平初速度）
  2. 抓空重抓（retry>=1）即使残差为 0px 或 -9px，也绝不原地纯垂直空跳，且连续重抓自动左右交替
  3. RECEDE 退开 right 后重抓，按 left 真抛物线斜跳扫回绳轴
  4. 窄台或贴崖空间不足时，保持压短或安全回退纯垂直，不冲下台
  5. config.json 中 211040000.x_offset == -35.7、y_offset == -54.0、grind.potions.enabled 为 False
"""
from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace

from src.engine.climb_fsm import ClimbCfg, ClimbSession


class _Node:
    def __init__(self, nid: int, x_min: float, x_max: float, y: float = 500.0):
        self.id = int(nid)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)

    @property
    def length(self) -> float:
        return self.x_max - self.x_min

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    def surface_y_at(self, _x: float) -> float:
        return self.y


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, _pid):
        return ()

    def walk_siblings(self, pid, _wx):
        return {int(pid)}


class _RecDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", str(k)))

    def key_up(self, k):
        self.events.append(("up", str(k)))

    def press_key(self, k, ms=60):
        self.events.append(("press", str(k), ms))

    def release_all_keys(self):
        self.events.append(("release_all", ""))


class _RC:
    jump_key = "alt"

    def __init__(self, graph, world):
        self.drv = _RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self._world = tuple(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        x = float(w[0])
        for pid, n in self.graph.nodes.items():
            if n.x_min <= x <= n.x_max:
                return pid
        return next(iter(self.graph.nodes), None)


def _make_session(*, nodes=None, world=(787.0, -216.0), rope_world=787.0, resid=0.0):
    g = _Graph(nodes or [_Node(1, 0.0, 1500.0, y=-178.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.start(rope_world, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda _now: (None, None, tuple(world))
    s._visual_dx = lambda *_a, **_k: None
    s._eff_wx = lambda wp=None, _r=float(rope_world), _d=float(resid): (_r - _d)
    now = 100.0
    s.st.phase = "JUMP"
    s.st.t_phase = now - 1.0
    s.st.t_start = now - 1.0
    s.st.last_progress = now
    s.st.held_dir = None
    s._settle_done = True
    s._settle_started_at = now - 1.0
    s._grab_retry = 0
    s._scan_prev_dir = None
    s._scan_toward_rope = False
    s._scan_world_resid = None
    s._off_edge_dx = 0.0
    s._pending_air_key = None
    s._air_hold_sec = 0.0
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    return s, logs, now


class TestC366ParabolaClimbAndXCal(unittest.TestCase):
    def test_parabola_takeoff_presses_dir_before_jump_key(self):
        s, _logs, now = _make_session()
        s._grab_retry = 1
        s._scan_prev_dir = "right"
        cur = now
        for step in range(85):
            cur = now + 0.010 * step
            s.tick(cur)
            if s.st.phase == "HOLD":
                break
        downs = [k for op, k in s.rc.drv.events if op == "down"]
        self.assertIn("left", downs)
        self.assertIn("alt", downs)
        self.assertLess(
            downs.index("left"),
            downs.index("alt"),
            f"斜跳必须在按跳键之前按下方向键：{s.rc.drv.events}",
        )

    def test_retry_zero_or_small_resid_never_repeats_pure_vertical_and_alternates(self):
        # 复现 16:05:11：retry>=1 且残差为 0px 时，绝不再原地纯垂直，必须左右交替短斜跳
        s, logs, now = _make_session(resid=0.0)
        s._grab_retry = 1
        s._scan_toward_rope = True
        s._scan_world_resid = 0.0
        s._tick_jump(now)
        k1 = s._pending_air_key
        h1 = float(s._air_hold_sec)
        self.assertIn(k1, ("left", "right"))
        self.assertIsNone(getattr(s, "_air_press_key", None))
        self.assertGreaterEqual(h1, 0.08)
        self.assertLessEqual(h1, 0.14)
        self.assertFalse(any("纯垂直" in m for m in logs), logs)

        # 连续第二次重抓（仍为 0px）：方向自动翻转
        s.st.jump_done = False
        s._up_pressed = False
        s._pending_air_key = None
        s._grab_retry = 2
        s._tick_jump(now + 1.0)
        k2 = s._pending_air_key
        self.assertIn(k2, ("left", "right"))
        self.assertNotEqual(k1, k2, f"连续 0px 重抓必须左右交替扫绳：k1={k1} k2={k2}")

        # 复现 16:05:37：世界残差 -9px（|resid|<=12）且 retry>=1，同样不纯垂直，朝 left 斜跳
        s3, logs3, now3 = _make_session(resid=-9.0)
        s3._grab_retry = 1
        s3._tick_jump(now3)
        self.assertEqual(s3._pending_air_key, "left")
        self.assertIsNone(getattr(s3, "_air_press_key", None))
        self.assertFalse(any("纯垂直" in m for m in logs3), logs3)

    def test_retry_after_recede_sweeps_back_across_rope(self):
        # 复现 16:05:32：扫绳退开 right 后重抓 → left 真抛物线斜跳扫回
        s, logs, now = _make_session(resid=-28.0)
        s._grab_retry = 1
        s._scan_prev_dir = "right"
        s._scan_toward_rope = False
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left")
        self.assertIsNone(getattr(s, "_air_press_key", None))
        self.assertGreaterEqual(float(s._air_hold_sec), 0.14)
        self.assertLessEqual(float(s._air_hold_sec), 0.20)
        self.assertTrue(any("抛物线斜跳" in m for m in logs), logs)

    def test_narrow_ledge_or_cliff_caps_or_falls_back_safely(self):
        # 窄台（80px < 100px）：hold 被收口到 <= 0.12s，ok=False
        narrow = [_Node(9, 600.0, 680.0)]
        s_narrow, _logs_n, now = _make_session(nodes=narrow, world=(640.0, -216.0), rope_world=640.0)
        k_n, hold_n, ok_n = s_narrow._parabola_plan(now, 38.0, "right")
        self.assertEqual(k_n, "right")
        self.assertFalse(ok_n)
        self.assertLessEqual(hold_n, 0.12 + 1e-9)

        # 贴崖无退步/起跳空间（x=605 朝 left）：hold==0.0 触发首跳安全回退纯垂直
        s_cliff, logs_c, now_c = _make_session(
            nodes=[_Node(9, 600.0, 900.0)],
            world=(605.0, -216.0),
            rope_world=585.0,
            resid=-20.0,
        )
        s_cliff._grab_retry = 0
        s_cliff._jump_world_resid = -5.0
        s_cliff._tick_jump(now_c)
        self.assertIsNone(s_cliff._pending_air_key)
        self.assertEqual(float(s_cliff._air_hold_sec), 0.0)
        self.assertTrue(any("回退纯垂直" in m for m in logs_c), logs_c)

    def test_config_211040000_x_offset_calibrated_and_potions_untouched(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cal = cfg["minimap_calibration"]["211040000"]
        self.assertAlmostEqual(float(cal["x_offset"]), -35.7, places=3)
        self.assertAlmostEqual(float(cal["y_offset"]), -54.0, places=3)
        self.assertIs(bool(cfg["grind"]["potions"]["enabled"]), False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
