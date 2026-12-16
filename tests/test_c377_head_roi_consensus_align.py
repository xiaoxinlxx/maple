"""C-377 单测：宽头顶 ROI (±85px) + 多帧共识门槛 + ALIGN 视觉最高优先级 + 211040000 x_offset 校准。"""
from __future__ import annotations

import json
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbSession
from src.engine.rope_sensor import HeadRopeHit, RopeSensor
from src.vision.masked_template import (
    HEAD_ROI_DX,
    HEAD_ROI_W,
    head_safe_roi,
    load_index,
    match_head_roi,
    templates_for,
)


class _DummyDrv:
    def __init__(self):
        self.down = []
        self.up = []

    def key_down(self, key):
        self.down.append(str(key))

    def key_up(self, key):
        self.up.append(str(key))


class _Node:
    def __init__(self, pid: int, x_min: float, x_max: float, y: float = -216.0):
        self.id = pid
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)

    def surface_y_at(self, _x: float) -> float:
        return self.y


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}


class _DummyRc:
    def __init__(self, world_box, nodes=None, sensor=None):
        self.drv = _DummyDrv()
        self.jump_key = "alt"
        self.ladder_jump_first = False
        self.minimap_x_offset = -15.3
        self.screen_center_x = 683.0
        self.sensor = sensor
        self.graph = _Graph(nodes or [_Node(1, 500.0, 1000.0)])
        self._world_box = world_box
        self._anchor = (683.0, 500.0)

    def world_fn(self):
        return self._world_box[0]

    def platform_of(self, _wp):
        return 1

    def _frame_anchor_rope(self, *args, **kwargs):
        return None, self._anchor, None


class _ConsensusMockSensor:
    HEAD_SCORE_OK = 0.70

    def __init__(self, score: float, dx: float, ts: float, accepted: bool):
        self.last_head = (float(score), float(dx), float(ts))
        self.last_head_accepted = (
            (float(score), float(dx), float(ts), "consensus") if accepted else None
        )
        self.latest = (float(ts), (683.0, 500.0), None, (787.0, -216.0), [], self.last_head)
        self._accepted = bool(accepted)

    def set(self, score: float, dx: float, ts: float, accepted: bool):
        self.last_head = (float(score), float(dx), float(ts))
        self.last_head_accepted = (
            (float(score), float(dx), float(ts), "consensus") if accepted else None
        )
        self.latest = (float(ts), (683.0, 500.0), None, (787.0, -216.0), [], self.last_head)
        self._accepted = bool(accepted)

    def is_head_accepted(self, now=None, ttl=0.6):
        cur = self.last_head[2] if now is None else float(now)
        if (cur - self.last_head[2]) > float(ttl):
            return None
        return bool(self._accepted)

    def head_accepted_dx(self, now=None, ttl=0.6):
        if self.is_head_accepted(now=now, ttl=ttl) is not True:
            return None
        return float(self.last_head_accepted[1])


class C377HeadRoiConsensusAlignTests(unittest.TestCase):
    def test_head_roi_widened_to_85px_and_hits_at_plus70px(self):
        self.assertEqual(HEAD_ROI_DX, 85)
        self.assertEqual(HEAD_ROI_W, 170)
        self.assertEqual(head_safe_roi(700, 600, (768, 1366)), (615, 785, 480, 550))

        idx = load_index()
        tpls = templates_for(211040000, idx, rope_id=4, limit=3)
        if not tpls:
            self.skipTest("rope templates not present")
        t = tpls[0]
        frame = np.full((768, 1366, 3), 235, np.uint8)
        cx = 770  # +70px right of feet_x=700 (old ±50px would clip it!)
        from src.vision.masked_template import make_short_templates
        st = make_short_templates([t])[0]
        x0 = cx - st.w // 2
        y0 = 505
        roi = frame[y0:y0 + st.h, x0:x0 + st.w].astype(np.float32)
        a = (st.alpha.astype(np.float32) / 255.0)[:, :, None]
        frame[y0:y0 + st.h, x0:x0 + st.w] = (st.image.astype(np.float32) * a + roi * (1.0 - a)).astype(np.uint8)

        hit = match_head_roi(frame, tpls, (700.0, 600.0), expected_x=700.0, threshold=0.0)
        self.assertIsNotNone(hit)
        self.assertGreaterEqual(hit[0], 0.70)
        self.assertLessEqual(abs(hit[2] - 70.0), 3.0)

    def test_rope_sensor_consensus_accept_and_reject_rules(self):
        rc = SimpleNamespace(world_fn=lambda: (787.0, -216.0))
        sens = RopeSensor(rc, frame_fn=lambda: None)
        self.assertAlmostEqual(float(sens.HEAD_CONSENSUS_MIN_SCORE), 0.64, places=3)
        t0 = 100.0

        # 0. False snow/ice pillar range 0.58~0.62 must be rejected even across consecutive frames
        self.assertIsNone(sens._record_head_sample(0.60, 18.0, t0 - 0.30))
        self.assertIsNone(sens._record_head_sample(0.62, 19.0, t0 - 0.20))
        self.assertIs(sens.is_head_accepted(now=t0 - 0.15), False)

        # 1. Single frame below 0.70 (0.65 >= 0.64) is NOT accepted yet
        self.assertIsNone(sens._record_head_sample(0.65, 18.0, t0))
        self.assertIs(sens.is_head_accepted(now=t0 + 0.05), False)
        self.assertIsNone(sens.head_accepted_dx(now=t0 + 0.05))

        # 2. Second consecutive frame >= 0.64 within 6px jitter IS accepted
        acc = sens._record_head_sample(0.66, 22.0, t0 + 0.10)
        self.assertIsNotNone(acc)
        self.assertEqual(acc[3], "consensus")
        self.assertAlmostEqual(acc[1], 20.0, places=3)
        self.assertIs(sens.is_head_accepted(now=t0 + 0.15), True)
        self.assertAlmostEqual(sens.head_accepted_dx(now=t0 + 0.15), 20.0, places=3)

        # 3. Jitter > 6px breaks consensus
        self.assertIsNone(sens._record_head_sample(0.65, 35.0, t0 + 0.20))
        self.assertIs(sens.is_head_accepted(now=t0 + 0.25), False)

        # 4. Score < 0.64 clears history & rejects
        self.assertIsNone(sens._record_head_sample(0.61, 35.0, t0 + 0.30))
        self.assertIsNone(sens._record_head_sample(0.66, 35.0, t0 + 0.40))
        self.assertIs(sens.is_head_accepted(now=t0 + 0.41), False)

        # 5. Next frame restores consensus
        acc2 = sens._record_head_sample(0.65, 37.0, t0 + 0.50)
        self.assertIsNotNone(acc2)
        self.assertAlmostEqual(acc2[1], 36.0, places=3)

        # 6. Window gap > 0.60s resets history so 1st post-gap frame isn't paired with stale history
        self.assertIsNone(sens._record_head_sample(0.65, 37.0, t0 + 1.30))
        self.assertIs(sens.is_head_accepted(now=t0 + 1.31), False)

        # 7. Single frame >= 0.70 is immediately accepted ("high")
        acc3 = sens._record_head_sample(0.74, -12.0, t0 + 1.40)
        self.assertIsNotNone(acc3)
        self.assertEqual(acc3[3], "high")
        self.assertAlmostEqual(sens.head_accepted_dx(now=t0 + 1.41), -12.0, places=3)

    def test_rope_near_anchor_accepts_consensus_hit(self):
        rc = SimpleNamespace(world_fn=lambda: (787.0, -216.0))
        sens = RopeSensor(rc, frame_fn=lambda: None)
        sens._record_head_sample(0.64, 24.0, 99.9)
        sens._find_cols = lambda *a, **kw: []

        def _fake_head_roi_match(_f, _anchor, expect_x=None):
            sens._record_head_sample(0.66, 26.0, 100.0)
            return (0.66, 26.0)

        sens.head_roi_match = _fake_head_roi_match
        hit = sens._rope_near_anchor(np.zeros((10, 10, 3), np.uint8), (683.0, 500.0))
        self.assertIsInstance(hit, HeadRopeHit)
        self.assertAlmostEqual(hit.delta_x, 25.0, places=3)
        self.assertAlmostEqual(hit.x, 708.0, places=3)

    def test_align_visual_dx_overrides_zero_world_resid_until_within_6px(self):
        world_box = [(785.0, -216.0)]  # resid = 787 - 785 = +2px (already <= 8px!)
        t = 100.0
        sens = _ConsensusMockSensor(score=0.63, dx=+22.0, ts=t, accepted=True)
        rc = _DummyRc(world_box, sensor=sens)
        logs = []
        s = ClimbSession(rc, log=logs.append)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s.st.top_y = -455.0
        s.st.bottom_y = -202.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._plat_lo = 500.0
        s._plat_hi = 1000.0
        s._align_wx_prev = 785.0
        s._align_stable_n = 3

        # 1) vis_dx = +22px -> MUST NOT enter JUMP; must pulse right
        s._tick_align(t)
        self.assertEqual(s.st.phase, "ALIGN")
        self.assertEqual(s._align_pulse_key, "right")
        self.assertIn("right", rc.drv.down)

        # Finish pulse release
        t_up = t + 0.08
        s._tick_align(t_up)
        self.assertIsNone(s._align_pulse_key)

        # 2) Still in cooldown with vis_dx = +7px -> still ALIGN, must not JUMP yet
        t_mid = t_up + 0.05
        sens.set(score=0.64, dx=+7.0, ts=t_mid, accepted=True)
        s._tick_align(t_mid)
        self.assertEqual(s.st.phase, "ALIGN")

        # 3) After cooldown with vis_dx = +7px -> pulses right again (blocked > 6px)
        t_p2 = t_up + 0.20
        sens.set(score=0.64, dx=+7.0, ts=t_p2, accepted=True)
        s._tick_align(t_p2)
        self.assertEqual(s.st.phase, "ALIGN")
        self.assertEqual(s._align_pulse_key, "right")
        t_up2 = t_p2 + 0.06
        s._tick_align(t_up2)

        # 4) Visual error reduced to +4px <= 6px -> enters JUMP with visual screen diff = +4.0
        t_ok = t_up2 + 0.20
        sens.set(score=0.66, dx=+4.0, ts=t_ok, accepted=True)
        s._tick_align(t_ok)
        self.assertEqual(s.st.phase, "JUMP")
        self.assertAlmostEqual(float(s._jump_screen_diff), 4.0, places=3)
        self.assertTrue(any("ALIGN 视觉优先脉冲" in m for m in logs), logs)

    def test_align_rejects_vis_dx_inconsistent_with_world_resid(self):
        # Reproduce 13:56:53 bug: world_resid = -4px (already centered), false ice-pillar hit vis_dx = -63px
        # even when world_x appears frozen and _visual_dx returns HeadRopeHit(delta_x=-63)
        world_box = [(791.0, -216.0)]  # resid = 787 - 791 = -4px
        t = 300.0
        sens = _ConsensusMockSensor(score=0.66, dx=-63.0, ts=t, accepted=True)
        rc = _DummyRc(world_box, sensor=sens)
        logs = []
        s = ClimbSession(rc, log=logs.append)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._last_wx_obs = 791.0
        s._align_wx_prev = 791.0
        s._align_stable_n = 3
        s._align_vis_active = True

        # Replace _sense with frozen world + HeadRopeHit(delta_x=-63) to also test resid restore
        bad_hit = HeadRopeHit(x=620.0, score=0.66, delta_x=-63.0)
        s._sense = lambda _now: ((683.0, 500.0), bad_hit, world_box[0])
        s._tick_align(t)

        self.assertFalse(getattr(s, "_align_vis_active", False))
        self.assertNotIn("left", rc.drv.down)
        self.assertEqual(s.st.phase, "JUMP")
        self.assertIsNone(s._jump_screen_diff)
        self.assertTrue(any("ALIGN 视觉误检拒收" in m for m in logs), logs)

    def test_align_visual_pulse_clears_consensus_and_blocks_stale_retrigger(self):
        world_box = [(770.0, -216.0)]  # resid = +17px
        t = 400.0
        rc = _DummyRc(world_box)
        sens = RopeSensor(rc, frame_fn=lambda: None)
        rc.sensor = sens
        sens._record_head_sample(0.65, +21.0, t - 0.10)
        sens._record_head_sample(0.66, +23.0, t)

        logs = []
        s = ClimbSession(rc, log=logs.append)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0

        # Trigger first visual pulse -> must immediately clear RopeSensor._head_hist & last_head_accepted
        s._tick_align(t)
        self.assertEqual(s.st.phase, "ALIGN")
        self.assertEqual(s._align_pulse_key, "right")
        self.assertEqual(len(sens._head_hist), 0)
        self.assertIsNone(sens.last_head_accepted)

        # Finish pulse release at t + 0.08
        t_up = t + 0.08
        s._tick_align(t_up)
        self.assertIsNone(s._align_pulse_key)

        # Old timestamp sample arriving before release or without a 2nd consensus frame must NOT retrigger pulse
        sens._record_head_sample(0.66, +20.0, t + 0.05)  # stale during key press -> dropped by _head_min_ts
        self.assertIsNone(sens.last_head_accepted)
        sens._record_head_sample(0.66, +12.0, t_up + 0.10)  # only 1 post-pulse sample -> consensus not ready
        self.assertIsNone(sens.last_head_accepted)

        # Wait past 0.18s cooldown; without 2nd consensus frame, second visual pulse is forbidden
        t_after = t_up + 0.22
        down_before = list(rc.drv.down)
        s._tick_align(t_after)
        self.assertEqual(rc.drv.down, down_before)
        self.assertIsNone(s._align_pulse_key)

        # Once 2nd consecutive post-pulse sample arrives within jitter, consensus is restored
        sens._record_head_sample(0.67, +14.0, t_after + 0.02)
        self.assertIs(sens.is_head_accepted(now=t_after + 0.03), True)
        s._tick_align(t_after + 0.20)
        self.assertEqual(s._align_pulse_key, "right")

    def test_align_visual_le_6px_bypasses_small_world_drift_and_side_rope_guard(self):
        # Case A: world_resid = +14px (> 8px), but head_roi vis_dx = +3px <= 6px -> enter JUMP directly
        world_box = [(773.0, -216.0)]
        t = 200.0
        sens = _ConsensusMockSensor(score=0.72, dx=+3.0, ts=t, accepted=True)
        rc = _DummyRc(world_box, sensor=sens)
        s = ClimbSession(rc, log=lambda _m: None)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._tick_align(t)
        self.assertEqual(s.st.phase, "JUMP")
        self.assertAlmostEqual(float(s._jump_screen_diff), 3.0, places=3)

        # Case B: Side rope (_clamped_target_x = 755, wx = 755, _off_edge_dx = +32 > 25)
        # Since abs(rope_world_x - _clamped_target_x) = 32 > 15 (_vis_side_rope=True),
        # C-377 visual-priority pulse walk is disabled and ALIGN enters JUMP without a "right" pulse.
        world_box_side = [(755.0, -216.0)]
        sens2 = _ConsensusMockSensor(score=0.75, dx=+32.0, ts=t, accepted=True)
        rc2 = _DummyRc(world_box_side, sensor=sens2)
        s2 = ClimbSession(rc2, log=lambda _m: None)
        s2.sensor = sens2
        s2.st.phase = "ALIGN"
        s2.st.t_start = t - 1.0
        s2.st.t_phase = t
        s2.st.rope_world_x = 787.0
        s2._clamped_target_x = 755.0
        s2._off_edge_dx = 32.0
        s2._align_wx_prev = 755.0
        s2._align_stable_n = 3
        s2._tick_align(t)
        self.assertEqual(s2.st.phase, "JUMP")
        self.assertFalse(getattr(s2, "_align_vis_active", False))
        self.assertIsNone(getattr(s2, "_align_pulse_key", None))
        self.assertNotIn("right", rc2.drv.down)

    def test_config_211040000_calibrated_to_minus_15_3(self):
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cal = cfg["minimap_calibration"]["211040000"]
        self.assertAlmostEqual(float(cal["x_offset"]), -15.3, places=3)
        self.assertAlmostEqual(float(cal["y_offset"]), -4.0, places=3)
        self.assertIs(bool(cfg["grind"]["potions"]["enabled"]), False)

    def test_align_static_visual_wait_waits_up_to_032s_and_pulses_when_vis_dx_gt_6(self):
        # Case 1: world resid=+2px, settled, _hvis_dx=None -> waits up to 0.32s without sleep;
        # when consensus arrives with vis_dx=+7.0px (>6px) at t+0.15s, immediately pulses right.
        world_box = [(785.0, -216.0)]
        t = 500.0
        sens = _ConsensusMockSensor(score=0.55, dx=+7.0, ts=t, accepted=False)
        rc = _DummyRc(world_box, sensor=sens)
        logs = []
        s = ClimbSession(rc, log=logs.append)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._align_wx_prev = 785.0
        s._align_stable_n = 3

        s._tick_align(t)
        self.assertEqual(s.st.phase, "ALIGN")
        self.assertGreater(s._align_vis_wait_since, 0.0)
        self.assertTrue(any("ALIGN 停稳静态视觉等待" in m for m in logs), logs)

        s._tick_align(t + 0.10)
        self.assertEqual(s.st.phase, "ALIGN")

        sens.set(score=0.66, dx=+7.0, ts=t + 0.15, accepted=True)
        s._tick_align(t + 0.15)
        self.assertEqual(s.st.phase, "ALIGN")
        self.assertEqual(s._align_pulse_key, "right")
        self.assertIn("right", rc.drv.down)

        # Case 2: if consensus arrives within wait window with vis_dx=+4.0px (<=6px) -> JUMP immediately
        sens2 = _ConsensusMockSensor(score=0.55, dx=+4.0, ts=t, accepted=False)
        rc2 = _DummyRc(world_box, sensor=sens2)
        s2 = ClimbSession(rc2, log=lambda _m: None)
        s2.sensor = sens2
        s2.st.phase = "ALIGN"
        s2.st.t_start = t - 1.0
        s2.st.t_phase = t
        s2.st.rope_world_x = 787.0
        s2._clamped_target_x = 787.0
        s2._off_edge_dx = 0.0
        s2._align_wx_prev = 785.0
        s2._align_stable_n = 3
        s2._tick_align(t)
        self.assertEqual(s2.st.phase, "ALIGN")
        sens2.set(score=0.67, dx=+4.0, ts=t + 0.15, accepted=True)
        s2._tick_align(t + 0.15)
        self.assertEqual(s2.st.phase, "JUMP")
        self.assertAlmostEqual(float(s2._jump_screen_diff), 4.0, places=3)

    def test_align_static_visual_wait_times_out_after_032s_and_falls_back_to_jump(self):
        world_box = [(785.0, -216.0)]
        t = 600.0
        sens = _ConsensusMockSensor(score=0.50, dx=+10.0, ts=t, accepted=False)
        rc = _DummyRc(world_box, sensor=sens)
        logs = []
        s = ClimbSession(rc, log=logs.append)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._align_wx_prev = 785.0
        s._align_stable_n = 3

        s._tick_align(t)
        self.assertEqual(s.st.phase, "ALIGN")
        s._tick_align(t + 0.30)
        self.assertEqual(s.st.phase, "ALIGN")
        sens.set(score=0.50, dx=+10.0, ts=t + 0.34, accepted=False)
        s._tick_align(t + 0.34)
        self.assertEqual(s.st.phase, "JUMP")
        self.assertIsNone(s._jump_screen_diff)
        self.assertTrue(any("ALIGN 静态视觉等待超时" in m for m in logs), logs)

    def test_align_static_visual_wait_skipped_in_iframe_or_no_template_map(self):
        world_box = [(785.0, -216.0)]
        t = 700.0
        # Iframe active
        sens = _ConsensusMockSensor(score=0.50, dx=+10.0, ts=t, accepted=False)
        rc = _DummyRc(world_box, sensor=sens)
        s = ClimbSession(rc, log=lambda _m: None)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._align_wx_prev = 785.0
        s._align_stable_n = 3
        s._iframe_until = t + 0.8
        s._tick_align(t)
        self.assertEqual(s.st.phase, "JUMP")

        # No-template map (_head_tpl_available = False)
        sens2 = _ConsensusMockSensor(score=0.50, dx=+10.0, ts=t, accepted=False)
        sens2._head_tpl_available = False
        rc2 = _DummyRc(world_box, sensor=sens2)
        s2 = ClimbSession(rc2, log=lambda _m: None)
        s2.sensor = sens2
        s2.st.phase = "ALIGN"
        s2.st.t_start = t - 1.0
        s2.st.t_phase = t
        s2.st.rope_world_x = 787.0
        s2._clamped_target_x = 787.0
        s2._off_edge_dx = 0.0
        s2._align_wx_prev = 785.0
        s2._align_stable_n = 3
        s2._tick_align(t)
        self.assertEqual(s2.st.phase, "JUMP")

    def test_align_exit_unifies_screen_diff_and_drops_stale_color_mask_59px(self):
        # Reproduce 14:47:07: calibrated map (-15.3), world_resid=+12px,
        # no head consensus, stale color rope at x=742 (+59px) with _world_bias=0
        # -> _visual_dx skips reanchor because calm_sec hasn't elapsed, waits 0.32s,
        #    and on exit drops the +59px stale color mask -> _jump_screen_diff is None.
        world_box = [(776.0, -216.0)]  # resid = +11px -> calm window active from _dir_released_at=t
        t = 800.0
        sens = _ConsensusMockSensor(score=0.52, dx=+5.0, ts=t, accepted=False)
        rc = _DummyRc(world_box, sensor=sens)
        logs = []
        s = ClimbSession(rc, log=logs.append)
        s.sensor = sens
        s.st.phase = "ALIGN"
        s.st.t_start = t - 1.0
        s.st.t_phase = t
        s.st.rope_world_x = 787.0
        s._clamped_target_x = 787.0
        s._off_edge_dx = 0.0
        s._align_wx_prev = 776.0
        s._align_stable_n = 3
        s._dir_released_at = t  # just finished pulse/stop (0.4s calm window skips _reanchor_world_x)
        s._sense = lambda _now: ((683.0, 500.0), SimpleNamespace(x=742.0), world_box[0])

        s._tick_align(t)
        self.assertEqual(s.st.phase, "ALIGN")  # waiting in 0.32s static visual window
        world_box[0] = (777.0, -216.0)
        sens.set(score=0.52, dx=+5.0, ts=t + 0.34, accepted=False)
        s._tick_align(t + 0.34)
        self.assertEqual(s.st.phase, "JUMP")
        self.assertIsNone(s._jump_screen_diff)
        self.assertTrue(any("ALIGN 出口屏蔽无共识颜色掩码" in m for m in logs), logs)

        # Case B: when head_accepted_dx IS valid (+5.0px), exit unifies near=5.0 even if raw rope=742 (+59px)
        sens2 = _ConsensusMockSensor(score=0.68, dx=+5.0, ts=t, accepted=True)
        rc2 = _DummyRc(world_box, sensor=sens2)
        s2 = ClimbSession(rc2, log=lambda _m: None)
        s2.sensor = sens2
        s2.st.phase = "ALIGN"
        s2.st.t_start = t - 1.0
        s2.st.t_phase = t
        s2.st.rope_world_x = 787.0
        s2._clamped_target_x = 787.0
        s2._off_edge_dx = 0.0
        s2._align_wx_prev = 779.0
        s2._align_stable_n = 3
        s2._sense = lambda _now: ((683.0, 500.0), SimpleNamespace(x=742.0), world_box[0])
        s2._tick_align(t)
        self.assertEqual(s2.st.phase, "JUMP")
        self.assertAlmostEqual(float(s2._jump_screen_diff), 5.0, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
