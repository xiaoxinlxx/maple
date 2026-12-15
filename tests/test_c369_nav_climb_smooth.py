"""C-369：魔法森林寻路爬绳反向甩飞、假击退、近绳碎步与导航微观漂移修复离线单测。

覆盖：
  A. UnifiedNavEstimator 无锚点/失活时不继续外推积分位移、vx 阻尼衰减，漂离宏观 >24px 自动复位
  B. VisionWorker._micro_anchor_usable 拒绝纯 hat 模板与低分锚点，仅放行 yolo/nametag/nametag_hat >=0.65
  C. ClimbSession 重抓方向与时长防甩飞：
     - 退回 WALK→ALIGN 对准后重抓（_from_recede=False, |resid|<=12px）走短斜跳 <=0.13s（不甩飞 0.20s）
     - RECEDE 把角色挪到绳下后进 JUMP，按实时残差改走短斜跳/实时方向，不按 RECEDE 前旧残差反向甩飞
  D. ClimbSession 松键 0.35s 内不误触发假击退；ALIGN 在 micro_active=False 时不被滞后 vx=-198 卡死
  E. PathFSM 宽台近绳 50px 连续走位不打碎步；_corridor_micro_fix 不与贴边目标打架；已校准图 rope_x_bias=0
  F. config.json 中 101000000.x_offset == -20.3、y_offset == 0.0、grind.potions.enabled is False
"""
from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.grind_bot import VisionWorker
from src.engine.path_fsm import PathFSM
from src.vision.x_kalman import CameraDeadzoneProjector, NavState, UnifiedNavEstimator, XKalman


class _RecDrv:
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
    def __init__(self, nodes, edges=()):
        self.nodes = {n.id: n for n in nodes}
        self._edges = list(edges)
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return [e for e in self._edges if int(e.from_id) == int(pid)]

    def seam_peers(self, pid):
        return ()

    def walk_siblings(self, pid, _wx):
        return {int(pid)}


def _make_climb(*, nodes=None, world=(700.0, 200.0), rope_x=700.0, resid=0.0):
    g = _Graph(nodes or [_Node(1, 0.0, 1500.0, y=240.0)])
    drv = _RecDrv()
    rc = SimpleNamespace(
        drv=drv,
        jump_key="alt",
        graph=g,
        world_fn=lambda: tuple(world),
        platform_of=lambda _w: 1,
        sensor=None,
        hint_dir=None,
        rope_world_x=float(rope_x),
        feet_offset_world=38.0,
    )
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.start(rope_x, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda _now: (None, None, tuple(world))
    s._visual_dx = lambda *_a, **_k: None
    s._eff_wx = lambda wp=None, _r=float(rope_x), _d=float(resid): (_r - _d)
    return s, logs, drv


class TestC369NavClimbSmooth(unittest.TestCase):
    def test_a1_nav_no_anchor_does_not_integrate_position_and_resets_drift(self):
        kf = XKalman(walk_speed_px_s=125.0)
        proj = CameraDeadzoneProjector(map_bounds=(-1200.0, 1600.0), frame_w=1366.0)
        nav = UnifiedNavEstimator(kf, proj, quant_step=16.0)

        t = 10.0
        nav.update_macro(t, 200.0, 100.0, matched=True, dir_cmd=0)
        kf.v = -180.0
        x_before = float(kf.x)
        last_ns = None
        for _ in range(15):
            t += 1.0 / 30.0
            last_ns = nav.update_micro(t, anchor_x=None, anchor_score=0.0, dir_cmd=0)
        self.assertIsNotNone(last_ns)
        self.assertLess(abs(last_ns.world_x - x_before), 0.5)
        self.assertLess(abs(last_ns.vx), 25.0)

        # 微观位置人为漂离宏观 >24px，丢失锚点一帧即自动拉回 macro_wx
        kf.x = 240.0
        kf.v = -120.0
        ns_reset = nav.update_micro(t + 0.04, anchor_x=None, anchor_score=0.0, dir_cmd=0)
        self.assertIsNotNone(ns_reset)
        self.assertAlmostEqual(ns_reset.world_x, 200.0, places=3)
        self.assertEqual(ns_reset.vx, 0.0)
        self.assertFalse(ns_reset.micro_active)
        self.assertEqual(ns_reset.regime, "minimap_only")

    def test_b1_vision_worker_rejects_hat_only_micro_anchor(self):
        self.assertFalse(VisionWorker._micro_anchor_usable((700.0, 400.0), "hat", 0.92))
        self.assertFalse(VisionWorker._micro_anchor_usable((700.0, 400.0), "none", 0.99))
        self.assertFalse(VisionWorker._micro_anchor_usable((700.0, 400.0), "nametag", 0.55))
        self.assertTrue(VisionWorker._micro_anchor_usable((700.0, 400.0), "nametag", 0.72))
        self.assertTrue(VisionWorker._micro_anchor_usable((700.0, 400.0), "nametag_hat", 0.80))
        self.assertTrue(VisionWorker._micro_anchor_usable((700.0, 400.0), "yolo", 0.65))

    def test_c1_retry_after_walk_align_stays_short_not_200ms_fling(self):
        # 抓空后回 WALK→ALIGN 重新对准（_grab_retry=1, _from_recede=False, 残差 +11px）：
        # 只能给 <=0.13s 短斜跳，不得强行放大到 0.20s 甩飞
        s, logs, _ = _make_climb(resid=11.0)
        now = 100.0
        s.st.phase = "JUMP"
        s.st.t_phase = now - 1.0
        s._settle_done = True
        s._grab_retry = 1
        s._from_recede = False
        s._tick_jump(now)
        self.assertIn(s._pending_air_key, ("left", "right"))
        self.assertLessEqual(float(s._air_hold_sec), 0.13, logs)

    def test_c2_recede_uses_live_residual_when_reached_or_overshot_rope(self):
        # 场景1：RECEDE 前 _scan_world_resid=+19（人偏右），扫绳后实时已站到绳下（live_r=+1.8px）：
        # 禁止按旧 +19px 走 200ms 大斜跳，必须降成 <=0.13s 短斜跳
        s, logs, _ = _make_climb(resid=1.8)
        now = 200.0
        s.st.phase = "JUMP"
        s.st.t_phase = now - 1.0
        s._settle_done = True
        s._grab_retry = 1
        s._from_recede = True
        s._scan_toward_rope = True
        s._scan_world_resid = 19.0
        s._scan_prev_dir = "left"
        s._tick_jump(now)
        self.assertLessEqual(float(s._air_hold_sec), 0.13, logs)

        # 场景2：RECEDE 前 _scan_world_resid=+30（偏右），扫左过头变成实时 live_r=+22（绳在右！）：
        # 注意 _live_r = rope_x - eff_wx = +22 > 0 与 _sres = wx - rope_x = +30 同号 → 已跨过绳轴，必须向右扫回
        s2, logs2, _ = _make_climb(resid=22.0)
        s2.st.phase = "JUMP"
        s2.st.t_phase = now - 1.0
        s2._settle_done = True
        s2._grab_retry = 1
        s2._from_recede = True
        s2._scan_toward_rope = True
        s2._scan_world_resid = 30.0
        s2._scan_prev_dir = "left"
        s2._tick_jump(now)
        self.assertEqual(s2._pending_air_key, "right", logs2)

    def test_d1_no_false_knock_after_release_and_align_ignores_inactive_micro_vx(self):
        s, _logs, _drv = _make_climb(resid=0.0)
        now = 300.0
        s.st.held_dir = "right"
        s._detect_knock(now, (700.0, 200.0), (683.0, 500.0))
        s._release_dir(now + 0.05)
        # 松键后 0.15s 内出现 25px 小地图+帽子抖动，绝不误判击退
        hit = s._detect_knock(now + 0.20, (725.0, 200.0), (658.0, 500.0))
        self.assertFalse(hit)

        # ALIGN 中 micro_active=False 即使带有滞后 vx=-198，也不卡可行性等待
        ns_inactive = NavState(world_x=700.0, world_y=200.0, vx=-198.0, confidence=0.55,
                               regime="minimap_only", micro_active=False)
        s2 = ClimbSession(s.rc, ClimbCfg(), log=lambda _m: None, nav_state_fn=lambda: ns_inactive)
        s2.start(700.0)
        s2._world = lambda: (700.0, 200.0)
        s2._sense = lambda _now: (None, None, (700.0, 200.0))
        s2._visual_dx = lambda *_a, **_k: None
        s2._goto("ALIGN", now)
        s2._align_wx_prev = 700.0
        s2._align_stable_n = 3
        s2._tick_align(now + 0.05)
        self.assertEqual(s2.st.phase, "JUMP")
        self.assertEqual(s2.feasibility_delays, 0)

    def test_e1_path_fsm_wide_climb_continuous_walk_and_corridor_edge_target(self):
        n1 = _Node(1, 144.0, 340.0, y=500.0)
        n2 = _Node(2, 100.0, 300.0, y=250.0)
        edge = SimpleNamespace(
            from_id=1, to_id=2, action="JUMP_CLIMB_ROPE_UP",
            trigger_x=149.0, takeoff_x=149.0, landing_x=149.0, cost=2.0,
        )
        g = _Graph([n1, n2], [edge])
        drv = _RecDrv()
        rc = SimpleNamespace(
            drv=drv, jump_key="alt", graph=g, world_fn=lambda: (200.0, 462.0),
            platform_of=lambda _w: 1, hint_dir=None, sensor=None,
            minimap_x_offset=-20.3,
        )
        fsm = PathFSM(g, rc, lambda: (200.0, 462.0), log=lambda _m: None)
        fsm.edge = edge
        fsm._walk_target = 149.0
        fsm._goto("WALK", 10.0)
        # 宽台 196px 距目标 51px（>24px）：直接连续走位，不触发脉冲碎步
        fsm._tick_walk(10.05)
        self.assertEqual(fsm._walk_dir, "left")
        self.assertIsNone(getattr(fsm, "_pulse_key", None))

        # 目标本身就在左沿 149（台 [144,340]），role wx=148 走左不应触发向台内向右微修
        fsm2 = PathFSM(g, rc, lambda: (148.0, 462.0), log=lambda _m: None)
        fsm2.edge = edge
        fsm2._walk_target = 149.0
        fsm2._walk_dir = "left"
        self.assertFalse(fsm2._corridor_micro_fix(10.1, (148.0, 462.0), edge))

        # 已校准图（minimap_x_offset=-20.3）：_start_climb 自动将 rope_x_bias 归零
        rope = SimpleNamespace(id=7, x=149.0, top_y=250.0, bottom_y=450.0, is_ladder=False)
        g.ladder_ropes = {7: rope}
        edge.rope_id = 7
        fsm.path = [edge]
        fsm._start_climb(10.2)
        self.assertIsNotNone(fsm.climb)
        self.assertEqual(float(fsm.climb.rope_x_bias), 0.0)

    def test_f1_config_101000000_x_offset_and_potions_disabled(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cal = cfg["minimap_calibration"]["101000000"]
        # C-372：切回怀旧服 retro_unity 地图（174x310 + trim=(3,9)），恢复 C-306 实测零偏置
        self.assertEqual(float(cal["x_offset"]), 0.0)
        self.assertEqual(float(cal["y_offset"]), 0.0)
        self.assertIs(bool(cfg["grind"]["potions"]["enabled"]), False)


if __name__ == "__main__":
    unittest.main()
