"""C-367：双机围栏卡向硬件粘键脱困 + 爬绳脏状态/HOLD瞬间误中止/远距起跳离线单测。

覆盖 logs/grind_20261215_185639.log、185723.log、190003.log 复现的根因：
  1. KeyScheduler SOCD + cancel_moves 竞态：pop _held 后 cancel_moves 删堆绝不漏发 KU left；
  2. KeyScheduler 延迟 up 排队期间再次 key_down → 撤销旧 up、保持按下；
  3. KeyScheduler.cancel_moves(force_sink_up=True) 即使持仓为空也能强松底层 sink；
  4. ControlWorker._world_fence 反向漂移看门狗（>35px 且持续 ≥0.8s 触发 RA+重发）
     及连续 3 次 4.5s 超时触发 RA + 反方向轻点释放；
  5. ClimbSession 退回 WALK 清空旧 _scan_world_resid / _scan_toward_rope / _scan_prev_dir；
  6. ClimbSession 重进 HOLD 复位独立 wy 停滞计时，绝不在 HOLD t=0s 当场误中止；
  7. ClimbSession 反号击退（+1→-156px）回 WALK 不再原地远跳，且首跳 settle 期间被击退 >45px 回 WALK。
"""
from __future__ import annotations

import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from src.core.key_scheduler import KeyScheduler            # noqa: E402
from src.engine.climb_fsm import ClimbCfg, ClimbSession    # noqa: E402
from test_c329_key_timing import make_bot, _Snap           # noqa: E402


class _TrackSink:
    def __init__(self):
        self.events = []
        self.held = set()

    def key_down(self, key, vk_code=None):
        k = str(key)
        self.events.append(("down", k, time.perf_counter()))
        self.held.add(k)

    def key_up(self, key, vk_code=None):
        k = str(key)
        self.events.append(("up", k, time.perf_counter()))
        self.held.discard(k)

    def release_all_keys(self):
        self.events.append(("all", "", time.perf_counter()))
        self.held.clear()

    def count(self, kind, key=None):
        return sum(1 for k, ky, _ in self.events if k == kind and (key is None or ky == key))


def _wait_until(pred, timeout=1.5, step=0.005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


class _FakeNode:
    def __init__(self, nid, x_min, x_max, y=-178.0):
        self.id = int(nid)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)
        self.center_x = 0.5 * (self.x_min + self.x_max)
        self.length = self.x_max - self.x_min

    def surface_y_at(self, _x):
        return self.y


class _FakeGraph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, _pid):
        return ()

    def walk_siblings(self, pid, _wx):
        return {int(pid)}


class _FakeDrv:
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


class _FakeRC:
    jump_key = "alt"

    def __init__(self, graph, world):
        self.drv = _FakeDrv()
        self.graph = graph
        self.feet_offset_world = 38.0
        self._world = tuple(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        x = float(w[0])
        for pid, n in self.graph.nodes.items():
            if n.x_min <= x <= n.x_max:
                return pid
        return next(iter(self.graph.nodes), None)


def _make_climb(world=(787.0, -210.0), rope_world=787.0):
    g = _FakeGraph([_FakeNode(1, 0.0, 1500.0, y=-172.0)])
    rc = _FakeRC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda _now: (None, None, tuple(world))
    s._visual_dx = lambda *_a, **_k: None
    return s


class TestKeySchedulerRaces(unittest.TestCase):
    def test_socd_then_cancel_moves_never_drops_ku_left(self):
        sink = _TrackSink()
        sch = KeyScheduler(sink, min_pulse_ms=50, pulse_range_ms=(50, 50),
                           repress_range_ms=(50, 50), stagger_ms=(5, 10))
        try:
            sch.key_down("left")
            self.assertTrue(_wait_until(lambda: "left" in sink.held))
            # 触发 SOCD（把 left 从 _held 移出并推 up left 入堆），立刻 cancel_moves 删堆
            sch.key_down("right")
            sch.cancel_moves()
            self.assertTrue(_wait_until(lambda: "left" not in sink.held and "right" not in sink.held),
                            f"cancel_moves 后不得残留按下键：held={sink.held} disp={sch._disp_held}")
            self.assertGreaterEqual(sink.count("up", "left"), 1, "必须真正向 sink 下发 KU left")
        finally:
            sch.close()

    def test_repress_during_pending_up_keeps_key_held(self):
        sink = _TrackSink()
        sch = KeyScheduler(sink, min_pulse_ms=80, pulse_range_ms=(80, 80),
                           repress_range_ms=(40, 40), stagger_ms=(1, 2))
        try:
            sch.key_down("right")
            self.assertTrue(_wait_until(lambda: "right" in sink.held))
            # min_pulse=80ms 内调 key_up → up 排队；紧接着再按 right → 应撤销该 up
            sch.key_up("right")
            ok = sch.key_down("right")
            time.sleep(0.14)
            self.assertTrue(ok)
            self.assertIn("right", sink.held, f"旧 up 不应反杀新按下的 right：{sink.events}")
            self.assertEqual(sink.count("up", "right"), 0, sink.events)
        finally:
            sch.close()

    def test_cancel_moves_force_sink_up_even_when_empty(self):
        sink = _TrackSink()
        sch = KeyScheduler(sink, min_pulse_ms=40)
        try:
            # 模拟底层硬件因丢包粘在按下，但调度器账本为空
            sink.held.update({"left", "right"})
            sch.cancel_moves(("left", "right"), force_sink_up=True)
            self.assertEqual(sink.count("up", "left"), 1)
            self.assertEqual(sink.count("up", "right"), 1)
            self.assertEqual(sink.held, set())
        finally:
            sch.close()


class TestWfenceWrongWayAndRelease(unittest.TestCase):
    def test_wrong_way_drift_triggers_force_release_and_resends_direction(self):
        w = make_bot()
        ra_calls = []
        taps = []
        w.driver.release_all_keys = lambda: ra_calls.append("RA")
        w.driver.tap = lambda k, ms=40: taps.append((str(k), ms))

        # 节点中心在 700（make_bot 中 node #6 [372, 1061] -> center=716.5）
        # 左侧越界：x=300 < lo(437)，期望往 right 走
        s0 = _Snap(world_x=300.0, pid=6)
        s0.world_y = -64.0
        self.assertTrue(w._world_fence(s0))
        self.assertEqual(w._wfence_dir, "right")

        # 模拟硬件卡在 left，导致 world_x 持续向左远离中点（300 -> 200 -> 150）
        s1 = _Snap(world_x=200.0, pid=6)
        s1.world_y = -64.0
        w._world_fence(s1)
        time.sleep(float(w.FENCE_WRONG_WAY_SEC) + 0.05)
        s2 = _Snap(world_x=150.0, pid=6)
        s2.world_y = -64.0
        downs_before = len(w.driver.downs("right"))
        w._world_fence(s2)

        self.assertGreaterEqual(len(ra_calls), 1, "反向漂移 ≥0.8s 必须触发 release_all_keys()")
        self.assertGreater(len(w.driver.downs("right")), downs_before, "强松后必须立刻重发 right")
        self.assertTrue(any("反向漂移自救" in m for m in w.logs), w.logs[-5:])

    def test_three_consecutive_timeouts_tap_opposite_key_to_unstick(self):
        w = make_bot()
        ra_calls = []
        taps = []
        w.driver.release_all_keys = lambda: ra_calls.append("RA")
        w.driver.tap = lambda k, ms=40: taps.append((str(k), ms))

        now = time.perf_counter()
        for i in range(3):
            w._wfence_active = True
            w._wfence_pid = 6
            w._wfence_dir = "right"
            w._wfence_started_at = now - 5.0
            w._held_dir = "right"
            w._fence_force_exit(f"FENCE 持续 4.5s 未回安全区 #{i+1}", now + i)

        self.assertEqual(w._wfence_consec_timeouts, 3)
        self.assertGreaterEqual(len(ra_calls), 2, "第 2/3 次超时应发 release_all_keys()")
        self.assertIn(("left", 40), taps, "连续 3 次超时应轻点释放反方向 left 清粘键")


class TestClimbResetAndGuards(unittest.TestCase):
    def test_goto_walk_clears_stale_scan_memory(self):
        s = _make_climb(world=(785.0, -210.0), rope_world=787.0)
        s._eff_wx = lambda wp=None: 785.0
        now = 100.0
        # 污染上轮扫绳残留（185723.log L390 场景）
        s._scan_world_resid = -127.0
        s._scan_toward_rope = True
        s._scan_prev_dir = "right"
        s._scan_prev_resid = -127.0

        # 回 WALK 重对齐后再进 JUMP
        s._goto("WALK", now)
        self.assertIsNone(s._scan_world_resid)
        self.assertFalse(s._scan_toward_rope)
        self.assertIsNone(s._scan_prev_dir)

        s.st.phase = "JUMP"
        s.st.t_phase = now - 1.0
        s._settle_done = True
        s._settle_started_at = now - 1.0
        s._grab_retry = 1
        s._jump_world_resid = 0.0
        s._jump_screen_diff = None
        s._tick_jump(now)
        self.assertFalse(any("世界残差 -127px" in m for m in s.logs), s.logs)

    def test_goto_hold_resets_wy_stagnation_watchdog(self):
        s = _make_climb(world=(787.0, -210.0), rope_world=787.0)
        # 模拟上一轮 HOLD 停滞在 wy=-210 长达 4.0s
        s._hold_wy_ref = -210.0
        s._hold_wy_since = 90.0
        s._hold_ay_ref = 460.0
        s._hold_ay_since = 90.0
        s.st.y0_world = -210.0
        s.st.best_y_world = -210.0
        s._grab_lock_until = 101.0

        now = 100.0
        s._goto("HOLD", now)
        s._tick_hold(now)
        self.assertFalse(s.done, f"HOLD t=0s 不应误触发爬升长期停滞：{s.logs}")

    def test_opposite_sign_knockback_walks_back_and_settle_knockback_aborts_jump(self):
        # 1) 185639.log L128：prev_resid=+1px，被击退到 -161.5px（live=+161.5）→ 应直接回 WALK
        s = _make_climb(world=(625.5, -166.6), rope_world=787.0)
        s._eff_wx = lambda wp=None: 625.5
        now = 100.0
        s.st.phase = "HOLD"
        s.st.t_phase = now - 2.0
        s.st.y0_world = -210.0
        s.st.best_y_world = -210.0
        s.st.last_progress = now - 2.0
        s._grab_retry = 1
        s._scan_prev_resid = 1.0
        s._hold_verified = True
        s._dropped_layer = lambda: False
        s._scan_allowed = lambda *a, **k: True
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "WALK", f"反号击退 >45px 应直接回 WALK：{s.logs}")

        # 2) 首跳 settle 期间被击退 >45px（wr=0 但 live=60px）→ 放弃硬跳，回 WALK
        s2 = _make_climb(world=(727.0, -210.0), rope_world=787.0)
        s2._eff_wx = lambda wp=None: 727.0   # resid = 60 > 45
        s2.st.phase = "JUMP"
        s2.st.t_phase = now - 1.0
        s2._settle_done = True
        s2._grab_retry = 0
        s2._jump_world_resid = 0.0
        s2._jump_screen_diff = None
        s2._tick_jump(now)
        self.assertEqual(s2.st.phase, "WALK", f"起跳前被击退 >45px 应放弃起跳回 WALK：{s2.logs}")


if __name__ == "__main__":
    unittest.main()
