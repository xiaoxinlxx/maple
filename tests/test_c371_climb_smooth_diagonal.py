"""tests/test_c371_climb_smooth_diagonal.py - C-371 绳下防震荡与斜跳抓绳优化单测

覆盖三组行为（全离线）：
  A. XKalman & UnifiedNavEstimator：无微观测不覆写 kf.t、不塌缩协方差、停步 1~2 帧收敛无 60px 过冲；
  B. ClimbSession 绳下防走来走去 + ALIGN 防超时 + _world_bias 隔离（宽台短脉冲、过零阻尼、ALIGN 短脉冲与过零收敛、松键停稳窗拒锚定）；
  C. 斜跳抓绳优化（_just_micro 后走纯垂直、视野重抓不被残留 _world_bias 反号、_air_hold_for ≤0.16s 早松键、[26,45]px 黄金距直跳与同侧再失退回 RECEDE）。
"""
from __future__ import annotations

import os
import sys
import time
import unittest
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.vision.x_kalman import CameraDeadzoneProjector, UnifiedNavEstimator, XKalman


class _RecDrv:
    def __init__(self):
        self.events = []
        self.down_keys = set()

    def key_down(self, k):
        self.events.append(("down", k))
        self.down_keys.add(k)

    def key_up(self, k):
        self.events.append(("up", k))
        self.down_keys.discard(k)

    def downs(self):
        return [e[1] for e in self.events if e[0] == "down"]


class _Node:
    def __init__(self, nid, x_min, x_max, y=-216.0):
        self.id = nid
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)

    def surface_y_at(self, _x):
        return self.y


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}


def _make_session(
    *,
    wx=700.0,
    wy=-216.0,
    rope_world_x=700.0,
    plat_min=100.0,
    plat_max=1200.0,
    anchor_x=None,
    rope_screen_x=None,
):
    drv = _RecDrv()
    g = _Graph([_Node(1, plat_min, plat_max, y=wy)])
    cur_w = [wx, wy]
    rc = SimpleNamespace(
        drv=drv,
        jump_key="alt",
        graph=g,
        world_fn=lambda: (cur_w[0], cur_w[1]),
        platform_of=lambda _w: 1,
        hint_dir=None,
        sensor=None,
    )
    logs = []
    sess = ClimbSession(rc, ClimbCfg(), log=logs.append)
    sess.rope_x_bias = 0.0
    sess.start(rope_world_x, bottom_y=wy, top_y=wy - 220.0)
    sess.st.start_platform = 1
    sess._world = lambda: (cur_w[0], cur_w[1])
    _anc = None if anchor_x is None else (float(anchor_x), 400.0)
    _rp = None if rope_screen_x is None else SimpleNamespace(x=float(rope_screen_x))
    sess._sense = lambda _now: (_anc, _rp, (cur_w[0], cur_w[1]))
    sess._dropped_layer = lambda: False
    sess._rope_above = lambda *_a, **_k: None
    return sess, drv, logs, cur_w


class TestC371KalmanAndNav(unittest.TestCase):
    """A. XKalman & UnifiedNavEstimator 无微观测停步收敛，不再过冲 60px。"""

    def test_a1_no_micro_does_not_overwrite_kf_t_or_collapse_gain(self):
        kf = XKalman(walk_speed_px_s=130.0)
        proj = CameraDeadzoneProjector(map_bounds=(0.0, 2000.0), frame_w=1366.0)
        nav = UnifiedNavEstimator(kf, proj, quant_step=16.0)

        t = 10.0
        nav.update_macro(t, 600.0, -358.0, matched=True, dir_cmd=1)
        self.assertEqual(kf.t, 10.0)

        # 高频 60Hz 调用 update_micro(anchor_x=None)：绝不覆盖 kf.t
        for i in range(1, 12):
            t_i = t + i * (1.0 / 60.0)
            nav.update_micro(t_i, anchor_x=None, anchor_score=0.0, dir_cmd=1)
            self.assertEqual(kf.t, 10.0, "无微观测分支严禁篡改 kf.t")

    def test_a2_stop_after_walk_converges_without_60px_overshoot(self):
        kf = XKalman(walk_speed_px_s=130.0)
        proj = CameraDeadzoneProjector(map_bounds=(0.0, 2000.0), frame_w=1366.0)
        nav = UnifiedNavEstimator(kf, proj, quant_step=16.0)

        # 向右走到 694 停住（仅 5Hz 小地图 + 无微观测）
        t = 20.0
        true_x = 564.0
        for step_i in range(6):
            true_x += 26.0  # 130px/s * 0.2s
            q_x = round(true_x / 16.0) * 16.0
            nav.update_macro(t, q_x, -358.0, matched=True, dir_cmd=1)
            for m in range(1, 8):
                nav.update_micro(t + m * 0.025, anchor_x=None, anchor_score=0.0, dir_cmd=1)
            t += 0.20

        # 人物已经在 true_x=694 停下，后续两帧 5Hz 测量都给量化后的 688（贴近真实 694）
        stopped_meas = 688.0
        errs = []
        for k in range(2):
            for m in range(1, 8):
                nav.update_micro(t + m * 0.025, anchor_x=None, anchor_score=0.0, dir_cmd=0)
            t += 0.20
            ns = nav.update_macro(t, stopped_meas, -358.0, matched=True, dir_cmd=0)
            errs.append(abs(ns.world_x - stopped_meas))

        self.assertLessEqual(errs[-1], 18.0, f"停步后 2 个 5Hz 周期内必须收敛，不应拖着 60px 过冲：{errs}")
        self.assertLessEqual(abs(kf.v), 50.0, f"停步后速度必须快速衰减：{kf.v}")


class TestC371WalkAlignOscillation(unittest.TestCase):
    """B. 宽台近绳脉冲、过零折返阻尼、ALIGN 短脉冲与过零收敛、_world_bias 隔离。"""

    def test_b1_wide_platform_walk_near_rope_uses_short_pulse_and_zero_cross_enters_align(self):
        sess, drv, logs, cur_w = _make_session(wx=680.0, rope_world_x=700.0, plat_min=100.0, plat_max=1200.0)
        self.assertFalse(sess._narrow_walk)

        t0 = 100.0
        sess.st.phase = "WALK"
        sess.st.t_phase = t0
        sess._tick_walk(t0)

        # 第一拍应该发短脉冲而非持续 _hold（st.held_dir 为 None，_pulse_key="right"）
        self.assertEqual(sess._pulse_key, "right", "宽台 ≤24px 必须走短脉冲逼近")
        self.assertIn("right", drv.downs())

        # 到点松键进入停稳窗口
        t_up = sess._pulse_up_at + 0.002
        sess._tick_walk(t_up)
        self.assertIsNone(sess._pulse_key)

        # 下一拍若跨过绳轴过零（+20 -> -15），直接进 ALIGN 不再来回跑
        cur_w[0] = 715.0  # d = 700 - 715 = -15
        sess._tick_walk(t_up + 0.02)
        self.assertEqual(sess.st.phase, "ALIGN", logs[-3:])
        self.assertTrue(any("WALK 过零折返" in m for m in logs), logs)

    def test_b2_align_uses_short_pulse_and_exits_on_zero_cross_oscillation(self):
        sess, drv, logs, cur_w = _make_session(wx=678.0, rope_world_x=700.0)
        t0 = 200.0
        sess._goto("ALIGN", t0)
        sess._align_wx_prev = 678.0
        sess._align_stable_n = 3

        # 残差 +22px（>tol=12, ≤40）：发短脉冲而不是连续 _hold
        sess._tick_align(t0 + 0.01)
        self.assertEqual(sess._align_pulse_key, "right")
        self.assertIsNone(sess.st.held_dir)

        # 到点松键
        t_rel = sess._align_pulse_up_at + 0.002
        sess._tick_align(t_rel)
        self.assertIsNone(sess._align_pulse_key)

        # 残差过零翻转到 -15px（≤18px）→ 立即收敛进 JUMP，绝不等 8s 超时
        cur_w[0] = 715.0  # resid = -15
        sess._tick_align(t_rel + 0.02)
        self.assertEqual(sess.st.phase, "JUMP", logs[-3:])
        self.assertTrue(any("精对齐过零收敛" in m for m in logs), logs)

    def test_b3_reanchor_blocked_shortly_after_release_and_walk_clears_world_bias(self):
        sess, _drv, _logs, _cur_w = _make_session(wx=700.0, rope_world_x=700.0)
        sess.st.phase = "ALIGN"
        sess.st.held_dir = None
        now = time.perf_counter()
        sess._dir_released_at = now - 0.05  # 刚松键 50ms < 0.4s 停稳窗
        sess._reanchor_prev_err = -45.0
        sess._reanchor_world_x(-45.0, 45.0, 0.0, "window")
        self.assertAlmostEqual(sess._world_bias, 0.0, places=6, msg="刚松键停稳窗内绝不能锁入 _world_bias")

        # 确认 _goto("WALK") 会彻底清掉旧 _world_bias
        sess._world_bias = 47.0
        sess._reanchor_prev_err = 47.0
        sess._goto("WALK", now + 1.0)
        self.assertAlmostEqual(sess._world_bias, 0.0, places=6)
        self.assertIsNone(sess._reanchor_prev_err)


class TestC371DiagonalOptimizations(unittest.TestCase):
    """C. 斜跳抓绳优化：不叠加 _just_micro、不反号、早松横向键、黄金距直跳。"""

    def test_c1_just_micro_first_jump_goes_pure_vertical_without_double_fling(self):
        sess, _drv, logs, _cur_w = _make_session(
            wx=700.0, rope_world_x=700.0, anchor_x=680.0, rope_screen_x=703.0
        )
        now = time.perf_counter()
        sess._goto("JUMP", now)
        sess._settle_done = True
        sess._settle_started_at = now - 1.0
        sess._grab_retry = 0
        sess._micro_done_at = now - 0.10  # 刚完成 _micro_key
        sess._tick_jump(now)

        self.assertIsNone(sess._pending_air_key, f"刚微修正后首跳必须纯垂直，不能叠加同向斜跳：{logs}")
        self.assertEqual(float(sess._air_hold_sec), 0.0)
        self.assertTrue(sess._scan_prev_vertical)
        self.assertTrue(any("起跳前修正已完成 → 纯垂直" in m for m in logs), logs)

    def test_c2_recede_vision_not_flipped_by_stale_world_bias(self):
        # 复现 221400.log L587->600：视野给出 _scan_prev_src="视野", _scan_world_resid=+30（人偏右 → 往 left），
        # 但残留 _world_bias=+47 把 wx 偏移成 rope_world_x - (wx - bias) > 0 差点反跳 right。
        sess, _drv, logs, _cur_w = _make_session(
            wx=715.0, rope_world_x=700.0, anchor_x=None, rope_screen_x=None
        )
        now = time.perf_counter()
        sess._goto("JUMP", now)
        sess._settle_done = True
        sess._settle_started_at = now - 1.0
        sess._grab_retry = 1
        sess._from_recede = True
        sess._scan_toward_rope = True
        sess._scan_prev_dir = "left"
        sess._scan_prev_src = "视野"
        sess._scan_world_resid = 30.0
        sess._world_bias = 47.0
        sess._tick_jump(now)

        self.assertEqual(sess._pending_air_key, "left", f"残留 _world_bias 绝不能翻转视野方向：{logs}")

    def test_c3_air_hold_for_early_release_on_mid_diagonal(self):
        sess, _drv, _logs, _cur_w = _make_session()
        h38 = sess._air_hold_for(38.0, 0.25)
        self.assertGreaterEqual(h38, 0.14 - 1e-9)
        self.assertLessEqual(h38, 0.16 + 1e-9, f"常规斜跳应在 140~160ms 早松横向键：{h38}")
        # 大跨度与短距回归契约保持
        self.assertAlmostEqual(sess._air_hold_for(60.0, 0.30), 0.20, places=4)
        self.assertAlmostEqual(sess._air_hold_for(18.0, 0.30), 0.13, places=4)

    def test_c4_hold_miss_in_golden_zone_jumps_directly_then_falls_back_on_second_miss(self):
        # 人物站 wx=734、绳在 700 → resid = +34（处于 [26, 45] 黄金斜跳距）
        sess, _drv, logs, _cur_w = _make_session(wx=734.0, rope_world_x=700.0)
        now = time.perf_counter()
        sess._goto("HOLD", now - 2.0)
        sess.st.t_phase = now - 2.0
        sess.st.y0_world = -216.0
        sess.st.best_y_world = -216.0
        sess.st.last_progress = now - 2.0
        sess._hold_verified = True
        sess._grab_lock_until = 0.0

        sess._tick_hold(now)
        self.assertEqual(sess.st.phase, "JUMP", f"[26,45]px 黄金距抓空应跳过地面挪步直接进 JUMP：{logs}")
        self.assertTrue(sess._last_direct_diag)
        self.assertTrue(sess._from_recede)
        self.assertEqual(sess._scan_prev_dir, "left")

        # 验证进 JUMP settle 后跳过 _pre_adj，保住 [26, 45]px 起跳距（即使视觉也有 -34px）
        sess._sense = lambda _n: ((734.0, 400.0), SimpleNamespace(x=700.0), (734.0, -216.0))
        sess._tick_jump(now + 0.25)   # 完成 settle，设 _up_at = now + 0.25 + 0.02
        sess._tick_jump(now + 0.28)   # 进入 step 1 按住 UP + 调度斜跳
        self.assertEqual(sess._pending_air_key, "left", f"应直接朝绳斜跳，而非先走步破坏距离：{logs}")

        # 若同侧直跳再抓空，下一次必须退回常规 RECEDE，不无限直跳死循环
        sess._goto("HOLD", now + 2.0)
        sess.st.t_phase = now + 0.0
        sess.st.y0_world = -216.0
        sess.st.best_y_world = -216.0
        sess.st.last_progress = now + 0.0
        sess._hold_verified = True
        sess._grab_lock_until = 0.0
        sess._tick_hold(now + 2.0)
        self.assertEqual(sess.st.phase, "RECEDE", f"同侧连续直跳失败后应退回 RECEDE：{logs}")
        self.assertFalse(sess._last_direct_diag)


if __name__ == "__main__":
    unittest.main()
