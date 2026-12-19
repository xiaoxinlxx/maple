"""C-383 单测：静态边 vs 惯性边分流、有符号 TOP_HOLD 区间、STUCK_JUMP_WAIT 保护窗、撞墙反向轻拉。"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.path_fsm import PathFSM


class _RecDrv:
    def __init__(self):
        self.events = []
        self.down = set()
        self.release_all_calls = 0

    def key_down(self, k):
        ks = str(k)
        self.events.append(("down", ks))
        self.down.add(ks)

    def key_up(self, k):
        ks = str(k)
        self.events.append(("up", ks))
        self.down.discard(ks)

    def release_all_keys(self):
        self.release_all_calls += 1
        for k in list(self.down):
            self.events.append(("up", k))
        self.down.clear()


class _TimedDrv(_RecDrv):
    def __init__(self, clock_fn):
        super().__init__()
        self._clock = clock_fn

    def key_down(self, k):
        ks = str(k)
        self.events.append((float(self._clock()), "down", ks))
        self.down.add(ks)

    def key_up(self, k):
        ks = str(k)
        self.events.append((float(self._clock()), "up", ks))
        self.down.discard(ks)


class _Node:
    def __init__(self, pid: int, x_min: float, x_max: float, y: float):
        self.id = pid
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)

    def surface_y_at(self, _x: float) -> float:
        return self.y


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.edges = {}
        self.ladder_ropes = {}
        self.character_speed_pct = 1.05


def _make_climb_sess(
    *,
    wx=700.0,
    wy=-216.0,
    rope_world_x=787.0,
    plat_min=100.0,
    plat_max=1100.0,
    dst_pid=6,
    dst_y=-457.0,
    feet_offset=38.0,
    cfg=None,
    clock_box=None,
):
    nodes = [
        _Node(1, plat_min, plat_max, y=float(wy) + float(feet_offset)),
        _Node(dst_pid, 372.0, 1061.0, y=float(dst_y)),
    ]
    g = _Graph(nodes)
    cur_w = [float(wx), float(wy)]
    cur_pid = [1]
    drv = _TimedDrv(lambda: clock_box[0]) if clock_box is not None else _RecDrv()
    rc = SimpleNamespace(
        drv=drv,
        jump_key="alt",
        ladder_jump_first=False,
        minimap_x_offset=-15.3,
        feet_offset_world=feet_offset,
        graph=g,
        world_fn=lambda: (cur_w[0], cur_w[1]),
        platform_of=lambda _w, **_kw: cur_pid[0],
        hint_dir=None,
        sensor=None,
    )
    logs = []
    sess = ClimbSession(rc, cfg or ClimbCfg(speed_pct=105.0), log=logs.append)
    sess.rope_x_bias = 0.0
    sess.start(
        rope_world_x,
        gap_px=56.0,
        top_y=-455.0,
        bottom_y=-202.0,
        dst_y=dst_y,
        dst_pid=dst_pid,
    )
    sess._world = lambda: (cur_w[0], cur_w[1])
    sess._sense = lambda _now: ((683.0, 420.0), None, (cur_w[0], cur_w[1]))
    sess._visual_dx = lambda *a, **k: None
    return sess, drv, logs, cur_w, cur_pid


class TestC383MotionPrimitives(unittest.TestCase):
    def test_momentum_edge_keeps_dir_key_staggers_jump_and_releases_air_hold(self):
        clock = [100.0]
        sess, drv, logs, cur_w, _pid = _make_climb_sess(
            wx=720.0,
            wy=-184.0,
            rope_world_x=787.0,
            plat_min=100.0,
            plat_max=1100.0,
            clock_box=clock,
            cfg=ClimbCfg(speed_pct=105.0, momentum_edge_enabled=True),
        )
        # Walk steadily right at ~130 px/s into [15, 42] px window
        steps = [
            (100.00, 720.0),
            (100.05, 726.5),
            (100.10, 733.0),
            (100.15, 739.5),
            (100.20, 746.0),
            (100.25, 752.5),  # resid = 787 - 752.5 = 34.5px ∈ [15, 42]
        ]
        for ts, x_val in steps:
            clock[0] = ts
            cur_w[0] = x_val
            sess.tick(ts)
            if sess.st.phase == "JUMP":
                break

        self.assertEqual(sess.st.phase, "JUMP", logs)
        self.assertTrue(sess._momentum_jump)
        self.assertIn("right", drv.down)
        self.assertIn("up", drv.down)
        self.assertTrue(any("惯性边顺向斜跳 right" in m for m in logs), logs)
        # Direction key "right" stayed held continuously from acquisition into JUMP (never dropped before JUMP)
        t_right_down = next(t for t, act, k in drv.events if act == "down" and k == "right")
        right_ups_before_jump = [
            ev for ev in drv.events if ev[0] > t_right_down and ev[1] == "up" and ev[2] == "right"
        ]
        self.assertEqual(right_ups_before_jump, [], drv.events)

        # Before 25ms stagger elapses, jump key is NOT yet pressed
        t_jump_enter = clock[0]
        clock[0] = t_jump_enter + 0.010
        sess.tick(clock[0])
        self.assertNotIn("alt", drv.down)

        # After >=25ms stagger, jump key fires while right+up remain held
        clock[0] = t_jump_enter + 0.030
        sess.tick(clock[0])
        self.assertIn("alt", drv.down)
        self.assertIn("right", drv.down)
        self.assertIn("up", drv.down)
        t_jump_press = clock[0]

        # Run ticks through air hold release & jump release until HOLD
        for dt in (0.04, 0.07, 0.10, 0.13):
            clock[0] = t_jump_press + dt
            sess.tick(clock[0])
            if sess.st.phase == "HOLD":
                break

        self.assertEqual(sess.st.phase, "HOLD", logs)
        self.assertIn("up", drv.down)
        self.assertNotIn("right", drv.down)
        self.assertNotIn("alt", drv.down)

        # Verify KeyScheduler minimum pulse (>=38ms) & stagger (>=20ms up->alt)
        up_press_t = next(t for t, act, k in drv.events if act == "down" and k == "up")
        alt_press_t = next(t for t, act, k in drv.events if act == "down" and k == "alt")
        alt_rel_t = next(t for t, act, k in drv.events if act == "up" and k == "alt")
        right_rel_t = next(
            t for t, act, k in drv.events if act == "up" and k == "right" and t > t_right_down
        )
        self.assertGreaterEqual(alt_press_t - up_press_t, 0.020)
        self.assertGreaterEqual(alt_rel_t - alt_press_t, 0.038)
        self.assertGreaterEqual(right_rel_t - t_jump_press, 0.050)

    def test_static_edge_preserves_align_settle_when_within_10px(self):
        clock = [200.0]
        sess, drv, logs, cur_w, _pid = _make_climb_sess(
            wx=730.0, wy=-184.0, rope_world_x=787.0, clock_box=clock
        )
        # Walk with momentum_min_px=15 -> skip [15..42] by jumping directly into |resid|=6px
        sess.tick(200.00)
        cur_w[0] = 738.0
        clock[0] = 200.06
        sess.tick(200.06)
        cur_w[0] = 744.0
        clock[0] = 200.12
        sess.tick(200.12)
        cur_w[0] = 781.0  # resid = +6px <= 10px (static edge!)
        clock[0] = 200.20
        sess.tick(200.20)
        self.assertEqual(sess.st.phase, "ALIGN", logs)
        self.assertFalse(any("惯性边顺向斜跳" in m for m in logs), logs)

    def test_momentum_edge_blocked_on_narrow_platform_or_low_clearance(self):
        # 1) Platform width 90px (< 120px) -> must NOT momentum jump
        clock1 = [300.0]
        sess_n, _, logs_n, cur_w_n, _ = _make_climb_sess(
            wx=720.0, wy=-184.0, rope_world_x=787.0,
            plat_min=710.0, plat_max=800.0, clock_box=clock1,
            cfg=ClimbCfg(speed_pct=105.0, momentum_edge_enabled=True),
        )
        for dt, xv in ((0.0, 720.0), (0.06, 730.0), (0.12, 740.0), (0.18, 755.0)):
            clock1[0] = 300.0 + dt
            cur_w_n[0] = xv
            sess_n.tick(clock1[0])
        self.assertFalse(any("惯性边顺向斜跳" in m for m in logs_n), logs_n)
        self.assertNotEqual(sess_n.st.phase, "JUMP", logs_n)

        # 2) Wide platform [100, 790], rope at 787, forward clearance at wx=755 is 790-755=35 < 45px
        clock2 = [310.0]
        sess_e, _, logs_e, cur_w_e, _ = _make_climb_sess(
            wx=720.0, wy=-184.0, rope_world_x=787.0,
            plat_min=100.0, plat_max=790.0, clock_box=clock2,
            cfg=ClimbCfg(speed_pct=105.0, momentum_edge_enabled=True),
        )
        for dt, xv in ((0.0, 720.0), (0.06, 730.0), (0.12, 740.0), (0.18, 755.0)):
            clock2[0] = 310.0 + dt
            cur_w_e[0] = xv
            sess_e.tick(clock2[0])
        self.assertFalse(any("惯性边顺向斜跳" in m for m in logs_e), logs_e)

    def test_signed_top_hold_band_transitions_and_completes_r20_without_start_platform(self):
        # Case A: HOLD -> TOP_HOLD via signed band (dst_y - 24 <= feet_wy <= dst_y + 8)
        sess, drv, logs, cur_w, cur_pid = _make_climb_sess(
            wx=787.0, wy=-184.0, rope_world_x=787.0, dst_pid=6, dst_y=-457.0, feet_offset=38.0
        )
        sess.st.top_y = -455.0
        sess.st.bottom_y = -202.0  # span=253; 0.85*253=215, 0.70*253=177
        t = 400.0
        sess._goto("HOLD", t)
        sess.st.y0_world = -184.0
        sess.st.best_y_world = -184.0
        sess._hold_verified = True
        sess._grab_lock_until = 0.0
        sess._rope_above = lambda *a, **k: False

        # Sub-case 1: feet_wy = -435 (> -457+8 = -449) even on #6 -> NOT in signed band yet
        cur_w[1] = -473.0  # rise = 289? Wait: test mid climb span 400
        sess.st.bottom_y = -50.0  # span = 405; 0.85*405=344, 0.70*405=283.5
        cur_w[1] = -473.0  # rise = 289 (< 344, >= 283.5), feet_wy = -435 (> -449)
        cur_pid[0] = 6
        sess.tick(t + 0.2)
        self.assertEqual(sess.st.phase, "HOLD")

        # Sub-case 2: feet_wy = -460 ∈ [-481, -449] on #6 -> switches cleanly to TOP_HOLD
        cur_w[1] = -498.0
        sess.tick(t + 0.4)
        self.assertEqual(sess.st.phase, "TOP_HOLD", logs)
        self.assertTrue(any("有符号高度区间" in m for m in logs), logs)

        # Case B: TOP_HOLD exits cleanly to VERIFY without 0.30s extensions,
        # AND VERIFY succeeds even if start_platform is None (180058 R20 bug fix!)
        sess2, drv2, logs2, cur_w2, cur_pid2 = _make_climb_sess(
            wx=787.0, wy=-493.0, rope_world_x=787.0, dst_pid=6, dst_y=-457.0, feet_offset=38.0
        )
        sess2.st.start_platform = None
        sess2.st.y0_world = -187.5
        cur_pid2[0] = 6
        cur_w2[1] = -493.0  # feet_wy = -455.0 ∈ [-481, -449]
        sess2._goto("TOP_HOLD", 500.0)
        sess2.tick(500.0)
        sess2.tick(500.25)
        sess2.tick(500.48)  # el=0.48s >= 0.45s, stable >= 0.30s
        self.assertEqual(sess2.st.phase, "VERIFY", logs2)
        self.assertEqual(sess2._th_ext, 0)
        self.assertTrue(any("有符号区间到位" in m for m in logs2), logs2)

        # Drive VERIFY -> STEP_OFF -> DONE
        for t_so in (500.52, 500.60, 500.75, 500.85, 500.90, 500.95):
            sess2.tick(t_so)
            if sess2.done:
                break
        self.assertTrue(sess2.done, logs2)
        self.assertTrue(sess2.ok, logs2)

    def test_stuck_jump_wait_protects_air_jump_in_path_and_climb_fsm(self):
        # 1) PathFSM STUCK_JUMP_WAIT protection
        clock = [600.0]
        g = _Graph([_Node(1, 100.0, 900.0, y=-184.0), _Node(6, 372.0, 1061.0, y=-457.0)])
        cur_w = [400.0, -222.0]
        cur_pid = [1]
        drv = _TimedDrv(lambda: clock[0])
        rc = SimpleNamespace(
            drv=drv, jump_key="alt", graph=g,
            world_fn=lambda: (cur_w[0], cur_w[1]),
            platform_of=lambda _w, **_kw: cur_pid[0],
            feet_offset_world=38.0, sensor=None,
        )
        logs = []
        fsm = PathFSM(g, rc, lambda: (cur_w[0], cur_w[1]), log=logs.append)
        edge = SimpleNamespace(
            from_id=1, to_id=6, action="JUMP_RIGHT",
            trigger_x=600.0, takeoff_x=600.0, landing_x=620.0, cost=1.0,
        )
        fsm.path = [edge]
        fsm.edge = edge
        fsm._walk_target = 600.0
        fsm._goto("WALK", 600.0)
        fsm._walk_stalls = 2
        fsm._walk_mode = "back"
        fsm._recover_until = 600.0

        fsm.tick(600.0)
        self.assertEqual(fsm.state, "STUCK_JUMP_WAIT", logs)
        self.assertEqual(drv.release_all_calls, 0)
        self.assertIn("right", drv.down)
        self.assertNotIn("alt", drv.down)

        # Simulate spurious deviation & frozen x inside 0.38s protection window
        cur_pid[0] = 6
        clock[0] = 600.03
        fsm.tick(clock[0])
        self.assertEqual(fsm.state, "STUCK_JUMP_WAIT")
        self.assertIn("alt", drv.down)

        clock[0] = 600.08
        fsm.tick(clock[0])
        self.assertIn("alt", drv.down)  # min pulse >= 38ms!
        self.assertEqual(fsm.state, "STUCK_JUMP_WAIT")

        clock[0] = 600.20
        fsm.tick(clock[0])
        self.assertNotIn("alt", drv.down)
        self.assertNotIn("right", drv.down)
        self.assertEqual(fsm.state, "STUCK_JUMP_WAIT")  # still inside 0.38s window, no PLAN cut-off!

        clock[0] = 600.40
        fsm.tick(clock[0])
        self.assertEqual(fsm.state, "WALK")
        self.assertEqual(drv.release_all_calls, 0)

        # 2) ClimbSession STUCK_JUMP_WAIT protection
        clock2 = [700.0]
        sess, drv2, logs2, cur_w2, _ = _make_climb_sess(
            wx=600.0, wy=-184.0, rope_world_x=787.0, clock_box=clock2
        )
        sess._last_wx = 600.0
        sess._last_progress_wx = 698.5
        sess.st.held_dir = "right"
        sess.tick(700.0)
        self.assertEqual(sess.st.phase, "STUCK_JUMP_WAIT", logs2)
        clock2[0] = 700.04
        sess.tick(700.04)
        self.assertIn("alt", drv2.down)
        clock2[0] = 700.14
        sess.tick(700.14)
        self.assertEqual(sess.st.phase, "STUCK_JUMP_WAIT")
        clock2[0] = 700.40
        sess.tick(700.40)
        self.assertEqual(sess.st.phase, "WALK")
        alt_d = next(t for t, a, k in drv2.events if a == "down" and k == "alt")
        alt_u = next(t for t, a, k in drv2.events if a == "up" and k == "alt" and t > alt_d)
        self.assertGreaterEqual(alt_u - alt_d, 0.038)

    def test_wall_bump_triggers_reverse_pull_200ms_before_replan(self):
        clock = [800.0]
        g = _Graph([_Node(1, 100.0, 900.0, y=-184.0), _Node(6, 372.0, 1061.0, y=-457.0)])
        cur_w = [500.0, -222.0]
        drv = _TimedDrv(lambda: clock[0])
        rc = SimpleNamespace(
            drv=drv, jump_key="alt", graph=g,
            world_fn=lambda: (cur_w[0], cur_w[1]),
            platform_of=lambda _w, **_kw: 1,
            feet_offset_world=38.0, sensor=None,
        )
        logs = []
        fsm = PathFSM(g, rc, lambda: (cur_w[0], cur_w[1]), log=logs.append)
        edge = SimpleNamespace(
            from_id=1, to_id=6, action="JUMP_RIGHT",
            trigger_x=800.0, takeoff_x=800.0, landing_x=820.0, cost=1.0,
        )
        fsm.path = [edge]
        fsm.edge = edge
        fsm._walk_target = 800.0
        fsm._goto("WALK", 800.0)

        # Start holding right against a wall at x=500 (past WALK_LAND_GRACE=0.5s, >=0.70s wall-bump)
        fsm.tick(800.0)
        self.assertIn("right", drv.down)
        for dt in (0.55, 0.90, 1.30):
            clock[0] = 800.0 + dt
            cur_w[0] = 502.0  # displaced only 2px (< 5px)
            fsm.tick(clock[0])

        self.assertEqual(fsm._walk_mode, "wall_pull", logs)
        self.assertNotIn("right", drv.down)
        self.assertIn("left", drv.down)
        self.assertEqual(fsm.state, "WALK")  # has not replanned yet during 200ms pull!

        # Finish 0.20s reverse pull -> releases left & enters PLAN
        clock[0] = 801.55
        fsm.tick(clock[0])
        self.assertNotIn("left", drv.down)
        self.assertEqual(fsm.state, "PLAN", logs)
        self.assertTrue(any("反向轻拉完成" in m for m in logs), logs)

    # ---- C-383 修订（实机 204055 0/5 回归） ----
    def test_default_cfg_overhead_rope_never_momentum_jumps(self):
        clock = [900.0]
        sess, _drv, logs, cur_w, _ = _make_climb_sess(
            wx=720.0, wy=-184.0, rope_world_x=787.0, clock_box=clock
        )
        self.assertFalse(bool(sess.cfg.momentum_edge_enabled))
        for ts, xv in ((900.00, 720.0), (900.05, 726.5), (900.10, 733.0),
                       (900.15, 739.5), (900.20, 746.0), (900.25, 752.5), (900.30, 759.0)):
            clock[0] = ts
            cur_w[0] = xv
            sess.tick(ts)
        self.assertFalse(any("惯性边顺向斜跳" in m for m in logs), logs)
        self.assertNotEqual(sess.st.phase, "JUMP", logs)

    def test_retry_after_align_confirmed_centered_jumps_vertical(self):
        sess, _drv, logs, cur_w, _ = _make_climb_sess(
            wx=775.0, wy=-184.0, rope_world_x=787.0
        )
        t = 950.0
        sess._goto("JUMP", t)
        sess._grab_retry = 1
        sess._from_walk_align_retry = True
        sess._scan_prev_vertical = False
        sess._jump_screen_diff = 3.0
        sess._jump_world_resid = 12.0
        sess._settle_done = True
        sess._up_pressed = False
        sess._up_at = 0.0
        sess.st.jump_done = False
        sess._off_edge_dx = 0.0
        sess._tick_jump(t + 0.01)
        self.assertIsNone(sess._pending_air_key, logs)
        self.assertTrue(any("ALIGN 已确认居中" in m for m in logs), logs)

    def test_climb_wall_bump_suppressed_on_walk_entry_and_knockback(self):
        sess, _drv, _logs, _cw, _ = _make_climb_sess(wx=600.0, wy=-184.0, rope_world_x=787.0)
        sess._goto("WALK", 1000.0)
        self.assertTrue(sess._wall_bump_suppressed(1000.5, 180.0))   # WALK 入场 0.9s 宽限
        self.assertFalse(sess._wall_bump_suppressed(1001.2, 180.0))
        self.assertTrue(sess._wall_bump_suppressed(1001.2, 30.0))    # 近绳脉冲区
        sess._knock_at = 1001.0
        self.assertTrue(sess._wall_bump_suppressed(1001.8, 180.0))   # 受击后 1.5s
        self.assertFalse(sess._wall_bump_suppressed(1002.6, 180.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
