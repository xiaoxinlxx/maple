"""test_c305_tall_map_2mag_ladder.py —— C-305（D-253）：魔法密林 101000000 寻路登顶 #85 专项回归测试。

覆盖本次实测揪出的 4 项修复（全离线、零硬件/窗口依赖）：
  A. MinimapLocator Unity alpha 裁边小地图自动启用 `2^mag` + 平台/梯绳相关恢复 `(trim_x, trim_y)`；
     未裁边画布不受影响。
  B. platform_tracker.identify_platform 悬空/挂绳距最近平台 >110px 时绝不强认平台。
  C. PathFSM._tick_plan 挂绳自脱困（兼容 dict 形态 ladder_ropes，按 surface_y_at 选方向且中途不翻向，
     上台后立即松键）。
  D. should_stop_on_arrive 在 PathFSM 处于 CLIMB 或挂绳脱困按住方向键时绝不提前退出。
"""
import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.platform_tracker import identify_platform
from src.engine.path_fsm import PathFSM
from src.vision.minimap_locator import MinimapLocator
from src.vision.offline_maps import load_map_dict
from tools import run_grind as RG


class TrimmedCanvas2MagTest(unittest.TestCase):
    """A. Unity alpha 裁边小地图自动检测与 2^mag 严格换算（SKILL.md Phase 2 §2）。"""

    def test_a1_101000000_auto_recovers_trim_and_uses_2mag(self):
        md, _src = load_map_dict("101000000", allow_wz=False)
        graph = PlatformGraphBuilder().build_from_map_dict(md)
        loc = MinimapLocator(graph, map_id=101000000)
        self.assertTrue(loc._use_mag_scale, "101000000 Unity 裁边画布应启用 2^mag 换算")
        self.assertEqual(loc._mag_scale, 16.0)
        self.assertGreaterEqual(loc._trim_score, 0.25)
        self.assertAlmostEqual(loc._trim_x, 3.0, delta=1.5)
        self.assertAlmostEqual(loc._trim_y, 9.0, delta=1.5)
        # 用 #60 附近的画布坐标检验：不再出现 +71px 漂移
        wx, wy = loc._canvas_to_world(100.0, 150.0, half_px=False)
        self.assertAlmostEqual(wx, (100.0 + loc._trim_x) * 16.0 - 1283.0, places=3)
        self.assertAlmostEqual(wy, (150.0 + loc._trim_y) * 16.0 - 4654.0, places=3)

    def test_a2_untrimmed_canvas_keeps_legacy_ratio(self):
        import base64
        import cv2
        import numpy as np

        # 构造未裁边画布：width=1600, height=800, mag=4 -> full=100x50，画布正好 100x50
        img = np.zeros((50, 100, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        fake_graph = SimpleNamespace(
            nodes={},
            ladder_ropes={},
            minimap_meta={
                "width": 1600, "height": 800, "centerX": 800, "centerY": 400,
                "magnification": 4, "canvasWidth": 100, "canvasHeight": 50,
                "canvas": b64,
            },
        )
        loc = MinimapLocator(fake_graph, map_id=999999)
        self.assertFalse(loc._use_mag_scale, "未裁边画布不得误触发 trim 补偿")
        wx, wy = loc._canvas_to_world(50.0, 25.0, half_px=False)
        self.assertAlmostEqual(wx, 0.0, places=3)
        self.assertAlmostEqual(wy, 0.0, places=3)


class HangRopePlatformGuardTest(unittest.TestCase):
    """B. 挂绳距最近平台 >110px 时 identify_platform 不得强认该平台。"""

    def test_b1_hanging_below_85_returns_none(self):
        import numpy as np

        md, _src = load_map_dict("101000000", allow_wz=False)
        graph = PlatformGraphBuilder().build_from_map_dict(md)
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        # 角色挂在 #85 下方梯子 (-465, -3558)，距 #85 表面 -3793.7 差 274px
        info = identify_platform(
            graph, frame, anchor=(680, 420), world_x=-465.0,
            frame_w=1366, prev_y=-3558.0, foot_offset=38.0,
        )
        self.assertTrue(info is None or info.platform_id is None,
                        f"挂在平台下方 274px 绳上绝不可强认成 #85，收到 {info}")


class PathFsmPlanLadderEscapeTest(unittest.TestCase):
    """C. PathFSM._tick_plan 挂绳脱困：兼容 dict ladder_ropes、按 surface_y_at 选向、不中途翻向、上台松键。"""

    def test_c1_holds_up_on_dict_ladder_and_releases_on_platform(self):
        events = []

        class _FakeDrv:
            def key_down(self, k):
                events.append(("down", k))

            def key_up(self, k):
                events.append(("up", k))

        n85 = SimpleNamespace(
            id=85, x_min=-508.0, x_max=213.0, y=-3658.0, length=721.0,
            surface_y_at=lambda x: -3793.0 if x < -400 else -3600.0,
        )
        lr35 = SimpleNamespace(id=35, x=-455.0, y1=-3790.0, y2=-3117.0)
        graph = SimpleNamespace(nodes={85: n85}, ladder_ropes={35: lr35})
        rc = SimpleNamespace(drv=_FakeDrv(), jump_key="alt")

        state = {"wp": (-465.0, -3558.0), "pid": None}
        pf = PathFSM(
            graph=graph,
            climber=rc,
            world_fn=lambda: state["wp"],
            log=lambda *_: None,
        )
        pf._pid = lambda wp, prefer_pid=None: state["pid"]
        pf.target_pid = 85
        pf.state = "PLAN"
        pf.t_state = 100.0

        # 等待 0.7s 后触发挂绳爬离 → 按住 up
        pf._tick_plan(100.7)
        self.assertIn(("down", "up"), events)
        self.assertEqual(pf._plan_rope_key, "up")

        # 爬到 y=-3718（高于均值 -3658，但仍低于左侧真实面 -3793）→ 不得翻向按 down
        state["wp"] = (-465.0, -3718.0)
        pf._tick_plan(101.5)
        self.assertEqual(pf._plan_rope_key, "up")
        self.assertNotIn(("down", "down"), events)

        # 站上 #85 → 立即松开 up 并完成
        state["wp"] = (-450.0, -3810.0)
        state["pid"] = 85
        pf._tick_plan(102.0)
        self.assertIn(("up", "up"), events)
        self.assertIsNone(pf._plan_rope_key)
        self.assertTrue(pf.done and pf.ok)


class StopOnArriveClimbGuardTest(unittest.TestCase):
    """D. should_stop_on_arrive 在爬绳/挂绳脱困期间不得半路退出。"""

    def test_d1_blocks_early_stop_during_climb_or_plan_rope(self):
        pf_climb = SimpleNamespace(done=False, ok=False, state="CLIMB", _plan_rope_key=None)
        stop, at = RG.should_stop_on_arrive(100.0, 99.0, 85, 85, need_sec=0.5, path_fsm=pf_climb)
        self.assertFalse(stop)
        self.assertIsNone(at)

        pf_rope = SimpleNamespace(done=False, ok=False, state="PLAN", _plan_rope_key="up")
        stop2, at2 = RG.should_stop_on_arrive(100.0, 99.0, 85, 85, need_sec=0.5, path_fsm=pf_rope)
        self.assertFalse(stop2)
        self.assertIsNone(at2)

        pf_done = SimpleNamespace(done=True, ok=True, state="DONE", _plan_rope_key=None)
        stop3, _ = RG.should_stop_on_arrive(100.0, None, 85, 85, need_sec=0.5, path_fsm=pf_done)
        self.assertTrue(stop3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
