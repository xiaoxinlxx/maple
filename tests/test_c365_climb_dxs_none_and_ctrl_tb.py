"""C-365：修复 climb_fsm 扫绳后 dxs=None 引发 TypeError 崩溃 + ControlWorker 异常堆栈可观测性。

覆盖：
  1. retry > 0 且 _vis_rope_ignored=True 进入 _tick_jump：触发「扫绳后视野不可信」置 dxs=None，不抛 TypeError
  2. retry > 0 且 |dxs| > 45 进入 _tick_jump：触发「扫绳后视野不可信」置 dxs=None，安全跳过微修正进起跳抓
  3. _pre_adj_room(None, world) 防御性判空不抛异常
  4. ControlWorker.run() 捕获 _tick 未预期异常：记录完整 traceback、写 [ctrl][FATAL] 日志并在 finally 释放全部按键
"""
from __future__ import annotations

import time
import unittest
from types import SimpleNamespace

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.grind_bot import ControlWorker, Snapshot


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
        self.release_all_calls = 0

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k, ms))

    def release_all_keys(self):
        self.release_all_calls += 1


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


class _DummyVision:
    last_move_cmd_at: float = 0.0

    def snapshot(self):
        return Snapshot(ts=time.perf_counter())


def _make_jump_session(*, vis_dx: float, vis_rope_ignored: bool = False):
    world = (700.0, -216.0)
    rope_world = 730.0
    g = _Graph([_Node(6, 372.0, 1061.0, y=-178.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.start(rope_world, gap_px=80.0)
    s._world = lambda: world
    s._sense = lambda _now: (SimpleNamespace(x=660.0, y=400.0), SimpleNamespace(x=690.0), world)
    s._visual_dx = lambda *_a, **_k: vis_dx
    now = 100.0
    s.st.phase = "JUMP"
    s.st.t_phase = now - 1.0
    s.st.held_dir = None
    s._settle_done = False
    s._settle_started_at = now - 1.0
    s._grab_retry = 1
    s._scan_prev_dir = None
    s._off_edge_dx = 0.0
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    s._vis_rope_ignored = bool(vis_rope_ignored)
    s._force_jump_grab = True
    return s, logs, now


class TestClimbDxsNoneAndCtrlTraceback(unittest.TestCase):
    def test_retry_vis_rope_ignored_sets_dxs_none_no_typeerror(self):
        s, logs, now = _make_jump_session(vis_dx=30.0, vis_rope_ignored=True)
        # 未修复前此处直接抛 TypeError: float() argument must be a string or a real number, not 'NoneType'
        s._tick_jump(now)
        self.assertTrue(any("扫绳后视野不可信" in m for m in logs), f"缺少不可信日志：{logs}")
        self.assertTrue(s._settle_done)
        self.assertEqual(s._grab_mode, "jump")

    def test_retry_large_dxs_over_45_sets_dxs_none_no_typeerror(self):
        s, logs, now = _make_jump_session(vis_dx=60.0, vis_rope_ignored=False)
        s._tick_jump(now)
        self.assertTrue(any("扫绳后视野不可信" in m for m in logs), f"缺少不可信日志：{logs}")
        self.assertTrue(s._settle_done)
        self.assertEqual(s._grab_mode, "jump")

    def test_pre_adj_room_none_safe(self):
        s, _logs, _now = _make_jump_session(vis_dx=30.0, vis_rope_ignored=False)
        self.assertIsNone(s._pre_adj_room(None, (700.0, -216.0)))  # type: ignore[arg-type]

    def test_control_worker_run_logs_full_traceback_and_releases_keys(self):
        drv = _RecDriver()
        logs = []
        ctrl = ControlWorker(
            _DummyVision(),
            drv,
            _Graph([_Node(1, 0.0, 1000.0)]),
            {"control_hz": 100, "focus_click_mode": "off"},
            dry_run=False,
            log=lambda m: logs.append(str(m)),
        )
        ctrl._emergency_pressed = lambda: False
        ctrl._hotkey_pressed = lambda: False

        def _boom(_snap):
            raise RuntimeError("boom_ctrl_test")

        ctrl._tick = _boom
        ctrl.run()

        self.assertIsInstance(ctrl.last_exception, RuntimeError)
        self.assertIn("boom_ctrl_test", str(ctrl.last_exception))
        self.assertIn("Traceback", ctrl.last_traceback)
        self.assertIn("RuntimeError: boom_ctrl_test", ctrl.last_traceback)
        self.assertTrue(ctrl._stopped.is_set())
        self.assertTrue(
            any(
                "[ctrl][FATAL]" in m and "RuntimeError: boom_ctrl_test" in m and "Traceback" in m
                for m in logs
            ),
            f"未记录完整致命堆栈日志：{logs}",
        )
        self.assertGreaterEqual(drv.release_all_calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
