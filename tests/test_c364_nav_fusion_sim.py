"""C-364：镜头死区融合定位、起跳动作可行性门控、走廊微修与离线仿真器测试。

覆盖：
  A. 镜头边缘死区钳制 & 正常跟随 1px 级还原、抹平 16px 台阶、无 cam_dx 严禁直算、Self 防跳锁、背景位移 <2ms
  B. PathFSM / ClimbSession 起跳前可行性门控（余速过大延迟起跳）与 WALK 走廊微修
  C. tools/simulate_pathfinding.py 离线蒙特卡洛仿真器对比验证
"""
from __future__ import annotations

import os
import time
import unittest
from types import SimpleNamespace

import numpy as np

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.jump_model import evaluate_jump_feasibility
from src.engine.path_fsm import PathFSM
from src.vision.motion_fill import estimate_bg_cam_dx
from src.vision.x_kalman import (
    CameraDeadzoneProjector,
    NavState,
    UnifiedNavEstimator,
    XKalman,
)
from tools.simulate_pathfinding import run_simulation


class _Node:
    def __init__(self, nid: int, x_min: float, x_max: float, y: float = 400.0):
        self.id = int(nid)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)
        self.length = float(x_max - x_min)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    def surface_y_at(self, _x: float) -> float:
        return self.y


class _Graph:
    def __init__(self, nodes, edges=None):
        self.nodes = {n.id: n for n in nodes}
        self._edges = list(edges or [])
        self.ladder_ropes = {}

    def get_node(self, pid: int):
        return self.nodes.get(int(pid))

    def get_edges_from(self, pid: int):
        return [e for e in self._edges if e.from_id == int(pid)]

    def walk_siblings(self, pid: int, _wx: float):
        return {int(pid)}


class _RecDrv:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k, ms))


class TestCameraDeadzoneAndFusion(unittest.TestCase):
    """A. 镜头边缘死区 / 跟随还原、抹平 16px 台阶、Self 防跳锁与背景位移。"""

    def test_a1_left_deadzone_smooths_16px_minimap_staircase(self):
        # 地图 [0, 3000]，左死区 x <= 683-16=667：镜头不动，角色在左死区内向右以 120px/s 走
        # 小地图每 12 帧刷新且被 16px 量化；主屏 anchor_x 以 60Hz (+2px/帧) 推进。
        kf = XKalman(walk_speed_px_s=120.0)
        proj = CameraDeadzoneProjector(map_bounds=(0.0, 3000.0), frame_w=1366.0)
        nav = UnifiedNavEstimator(kf, proj, quant_step=16.0)

        t = 10.0
        true_wx = 192.0
        nav.update_macro(t, round(true_wx / 16.0) * 16.0, 400.0, matched=True, dir_cmd=1)
        anchor_x = 192.0
        xs = []
        errs = []
        last_ns = None
        for frame_i in range(1, 49):
            t += 1.0 / 60.0
            true_wx += 2.0
            anchor_x += 2.0
            if frame_i % 12 == 0:
                q_wx = round(true_wx / 16.0) * 16.0
                nav.update_macro(t, q_wx, 400.0, matched=True, dir_cmd=1)
            last_ns = nav.update_micro(
                t, anchor_x=anchor_x, anchor_score=0.95, cam_dx_screen=0.0, dir_cmd=1
            )
            self.assertIsNotNone(last_ns)
            xs.append(float(last_ns.world_x))
            errs.append(abs(last_ns.world_x - true_wx))

        self.assertIsNotNone(last_ns)
        self.assertEqual(last_ns.regime, "left_deadzone")
        max_step_err = max(abs((xs[i] - xs[i - 1]) - 2.0) for i in range(1, len(xs)))
        self.assertLessEqual(max_step_err, 1.5, f"存在 16px 台阶跳变：max_step_err={max_step_err:.2f}")
        self.assertLessEqual(max(errs), 2.5, f"死区融合误差过大：{errs}")
        self.assertGreater(last_ns.vx, 90.0)

    def test_a2_follow_regime_reconstructs_world_motion_and_rejects_uncompensated(self):
        # 地图 [0, 3000]，中间跟随区 wx=1200：角色 anchor_x 稳定在 683 附近，
        # 镜头向右跟随导致背景屏幕位移 cam_dx_screen = -2.0px/帧 → 真实世界 dx = +2.0px/帧。
        kf = XKalman(walk_speed_px_s=120.0)
        proj = CameraDeadzoneProjector(map_bounds=(0.0, 3000.0), frame_w=1366.0)
        nav = UnifiedNavEstimator(kf, proj, quant_step=16.0)

        t = 20.0
        true_wx = 1200.0
        nav.update_macro(t, 1200.0, 400.0, matched=True, dir_cmd=1)

        # 未提供 cam_dx_screen 时严禁把 Δanchor_x 当世界位移
        cd_bad = proj.project(t + 0.02, anchor_x=685.0, anchor_score=0.9, macro_wx=1200.0, cam_dx_screen=None)
        cd_bad2 = proj.project(t + 0.04, anchor_x=689.0, anchor_score=0.9, macro_wx=1200.0, cam_dx_screen=None)
        self.assertFalse(cd_bad2.valid)
        self.assertEqual(cd_bad2.reason, "no_cam_dx_in_follow")
        proj.reset()

        last_ns = None
        for _ in range(25):
            t += 1.0 / 60.0
            true_wx += 2.0
            last_ns = nav.update_micro(
                t, anchor_x=683.0, anchor_score=0.92, cam_dx_screen=-2.0, dir_cmd=1
            )
        self.assertIsNotNone(last_ns)
        self.assertEqual(last_ns.regime, "follow")
        self.assertLessEqual(abs(last_ns.world_x - true_wx), 2.5)
        self.assertGreater(last_ns.vx, 80.0)

        # 微观失活超过 0.30s → 自动退回纯小地图 + 冲量预测
        nav.update_micro(t + 0.5, anchor_x=None, anchor_score=0.0, dir_cmd=1)
        ns_fb = nav.update_macro(t + 0.55, 1264.0, 400.0, matched=True, dir_cmd=1)
        self.assertIsNotNone(ns_fb)
        self.assertEqual(ns_fb.regime, "minimap_only")
        self.assertFalse(ns_fb.micro_active)

    def test_a3_self_continuity_rejects_other_player_jump(self):
        proj = CameraDeadzoneProjector(map_bounds=(0.0, 3000.0), frame_w=1366.0)
        d0 = proj.project(1.00, anchor_x=300.0, anchor_score=0.95, macro_wx=300.0, cam_dx_screen=0.0)
        self.assertFalse(d0.valid)
        d1 = proj.project(1.02, anchor_x=302.0, anchor_score=0.95, macro_wx=302.0, cam_dx_screen=0.0)
        self.assertTrue(d1.valid)
        # 下一帧突然跳到 560 (+258px，误锁路人) → 拒绝，不污染位移
        d_jump = proj.project(1.04, anchor_x=560.0, anchor_score=0.95, macro_wx=304.0, cam_dx_screen=0.0)
        self.assertFalse(d_jump.valid)
        self.assertEqual(d_jump.reason, "self_jump")

    def test_a4_estimate_bg_cam_dx_on_synthetic_frame_is_fast_and_accurate(self):
        rng = np.random.default_rng(7)
        h, w = 768, 1366
        # 构造带自然频域纹理的全屏背景，并向右整体移动镜头 4px（即画面内容左移 -4px）
        base = rng.integers(30, 210, size=(h, w + 40), dtype=np.uint8)
        # 平滑一点使模板匹配稳定
        import cv2
        base = cv2.GaussianBlur(base, (5, 5), 1.2)
        prev_g = base[:, :w]
        cur_g = base[:, 4:w + 4]
        # 跳过 OpenCV matchTemplate 首次懒初始化，测量稳态单帧平均耗时
        _warm = estimate_bg_cam_dx(cur_g, prev_g, exclude_anchor=(683.0, 400.0))
        self.assertIsNotNone(_warm)
        t0 = time.perf_counter()
        dx = None
        for _ in range(5):
            dx = estimate_bg_cam_dx(cur_g, prev_g, exclude_anchor=(683.0, 400.0))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        self.assertIsNotNone(dx)
        self.assertLessEqual(abs(dx - (-4.0)), 1.5, f"估计相机位移偏差过大：{dx}")
        self.assertLess(dt_ms, 2.0, f"背景相机位移稳态估算过慢：{dt_ms:.2f}ms")


class TestFeasibilityGateAndCorridorFix(unittest.TestCase):
    """B. 起跳前动作可行性评估 + 走廊微修。"""

    def test_b1_evaluate_jump_feasibility_rules(self):
        f_up_fast = evaluate_jump_feasibility("JUMP_UP", world_x=300.0, vx=105.0, confidence=0.9)
        self.assertFalse(f_up_fast.ok)
        self.assertEqual(f_up_fast.decision, "brake")

        f_up_ok = evaluate_jump_feasibility("JUMP_UP", world_x=300.0, vx=12.0, confidence=0.9)
        self.assertTrue(f_up_ok.ok)

        f_low_conf = evaluate_jump_feasibility("JUMP_UP", world_x=300.0, vx=5.0, confidence=0.2)
        self.assertFalse(f_low_conf.ok)

        f_edge = evaluate_jump_feasibility(
            "JUMP_RIGHT", world_x=497.0, vx=120.0, confidence=0.9,
            from_bounds=(100.0, 500.0), aim_dir="right", min_edge_margin=10.0,
        )
        self.assertFalse(f_edge.ok)
        self.assertEqual(f_edge.decision, "realign")

    def test_b2_path_fsm_delays_jump_up_when_vx_excessive_then_fires(self):
        n1 = _Node(1, 0.0, 800.0, y=500.0)
        n2 = _Node(2, 200.0, 600.0, y=440.0)
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_UP", trigger_x=400, takeoff_x=400.0, landing_x=400.0, cost=1.0)
        g = _Graph([n1, n2], [edge])
        rc = SimpleNamespace(drv=_RecDrv(), jump_key="alt", world_fn=None, graph=g,
                             platform_of=lambda wp: 1 if wp and wp[1] > 470 else 2,
                             hint_dir=None, sensor=None)
        nav_box = [NavState(world_x=400.0, world_y=455.0, vx=110.0, confidence=0.9, regime="follow", micro_active=True)]
        fsm = PathFSM(g, rc, lambda: (400.0, 455.0), log=lambda _m: None, nav_state_fn=lambda: nav_box[0])
        fsm.edge = edge
        fsm._goto("JUMP", 10.0)
        fsm._jump_stage = 1
        fsm._jump_at = 10.0

        # 余速 110px/s → 可行性门控拦截延迟，暂不按跳键
        fsm._tick_jump(10.01)
        self.assertEqual(fsm.stats.feasibility_delays, 1)
        self.assertFalse(any(ev == ("down", "alt") for ev in rc.drv.events))

        # 余速刹停到 10px/s → stage 1 通过可行性门控进入 stage 2，再推进一帧实际按跳键
        nav_box[0] = NavState(world_x=400.0, world_y=455.0, vx=10.0, confidence=0.9, regime="follow", micro_active=True)
        fsm._tick_jump(fsm._jump_at + 0.01)
        self.assertEqual(fsm._jump_stage, 2)
        fsm._tick_jump(fsm._jump_at + 0.01)
        self.assertTrue(any(ev == ("down", "alt") for ev in rc.drv.events))

    def test_b3_climb_session_align_delays_on_excessive_vx(self):
        n1 = _Node(1, 0.0, 800.0, y=500.0)
        rc = SimpleNamespace(
            drv=_RecDrv(), jump_key="alt", world_fn=lambda: (400.0, 455.0),
            graph=_Graph([n1]), platform_of=lambda _wp: 1,
            sensor=None, hint_dir=None, rope_world_x=400.0,
        )
        nav_box = [NavState(world_x=400.0, world_y=455.0, vx=95.0, confidence=0.9, regime="follow", micro_active=True)]
        sess = ClimbSession(rc, ClimbCfg(), log=lambda _m: None, nav_state_fn=lambda: nav_box[0])
        sess.start(400.0)
        sess._goto("ALIGN", 10.0)
        sess._align_stable_n = 3
        sess._tick_align(10.05)
        self.assertEqual(sess.st.phase, "ALIGN")
        self.assertGreaterEqual(sess.feasibility_delays, 1)

        nav_box[0] = NavState(world_x=400.0, world_y=455.0, vx=8.0, confidence=0.9, regime="follow", micro_active=True)
        sess._tick_align(10.10)
        self.assertEqual(sess.st.phase, "JUMP")

    def test_b4_walk_corridor_micro_fix_prevents_cliff_walk_off(self):
        n1 = _Node(1, 0.0, 500.0, y=500.0)
        n2 = _Node(2, 100.0, 400.0, y=440.0)
        edge = SimpleNamespace(from_id=1, to_id=2, action="JUMP_UP", trigger_x=300, takeoff_x=300.0, landing_x=300.0, cost=1.0)
        g = _Graph([n1, n2], [edge])
        rc = SimpleNamespace(drv=_RecDrv(), jump_key="alt", world_fn=None, graph=g,
                             platform_of=lambda _wp: 1, hint_dir=None, sensor=None)
        nav_box = [NavState(world_x=490.0, world_y=455.0, vx=90.0, confidence=0.9, regime="follow", micro_active=True)]
        fsm = PathFSM(g, rc, lambda: (490.0, 455.0), log=lambda _m: None, nav_state_fn=lambda: nav_box[0])
        fsm.edge = edge
        fsm._walk_target = 300.0
        fsm._walk_dir = "right"
        fsm._goto("WALK", 10.0)
        fsm._tick_walk(10.05)
        self.assertEqual(fsm.stats.corridor_fixes, 1)
        self.assertEqual(fsm._walk_mode, "edgeback")
        self.assertEqual(fsm._walk_dir, "left")


class TestOfflinePathfindingSimulator(unittest.TestCase):
    """C. 离线蒙特卡洛寻路仿真器对比测试。"""

    def test_c1_simulator_runs_on_211040000_and_104040000_and_improves(self):
        for mid in ("211040000", "104040000"):
            base = run_simulation(mid, trials=40, use_fusion=False, use_feasibility=False, seed=42)
            fused = run_simulation(mid, trials=40, use_fusion=True, use_feasibility=True, seed=42)
            self.assertGreater(base["reachable_pairs"], 0)
            self.assertEqual(base["paths_run"], 40)
            self.assertGreaterEqual(fused["path_success_rate"], base["path_success_rate"])
            self.assertGreater(fused["feasibility_saves"], 0)
            for item in base["risky_edges"]:
                self.assertIn("suggested_penalty", item)


if __name__ == "__main__":
    unittest.main()
