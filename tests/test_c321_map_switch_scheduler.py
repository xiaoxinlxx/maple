"""C-321：全图寻怪（mode=map + auto_switch）多因子评分调度与 home_pid 同步单测。

覆盖：
  1. map 模式切层到达后同步更新 home_pid，且 _recover_step 不拉回初始平台（patrol 模式保留回位）
  2. 饥饿度 + 防回头冷却：高饥饿平台定期清扫，刚离开的平台受 revisit_cooldown_sec 保护
  3. 视野怪量 + A* 路径代价：视野内堆怪且路近的平台优先得分更高，无路径平台直接跳过
  4. PathFSM 失败退避：ok=False 后施加 fail_backoff_sec 并记失败次数，不死磕同一平台
  5. fast_leave_sec 快速清场换层（零 time.sleep）与 config.json 默认参数核对

运行：`.venv\\Scripts\\python.exe -m unittest tests.test_c321_map_switch_scheduler -v`
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from dataclasses import dataclass
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.grind_bot import ControlWorker, Snapshot  # noqa: E402


class _FakeDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", str(k)))

    def key_up(self, k):
        self.events.append(("up", str(k)))

    def press_key(self, k, duration_ms=60):
        self.events.append(("press", str(k), duration_ms))

    def release_all_keys(self):
        self.events.append(("release_all",))


class _DummyVision:
    def latest(self):
        return Snapshot(ts=0.0)


@dataclass
class _Node:
    id: int
    x_min: int
    x_max: int
    y: int
    length: int = 400

    def surface_y_at(self, x: float) -> float:
        return float(self.y)


@dataclass
class _Edge:
    from_id: int
    to_id: int
    cost: float = 2.0


class _FakeGraph:
    def __init__(self, nodes, cost_map):
        self.nodes = {n.id: n for n in nodes}
        self._cost_map = dict(cost_map)      # (from_id, to_id) -> float or None

    def find_path(self, from_id: int, to_id: int, **_kw):
        c = self._cost_map.get((int(from_id), int(to_id)))
        if c is None:
            return []
        return [_Edge(int(from_id), int(to_id), float(c))]


class _Mob:
    def __init__(self, cx: float, feet_y: float, w: int = 40, h: int = 40):
        self.bbox = (cx - w / 2.0, feet_y - h, w, h)
        self.center = (cx, feet_y - h / 2.0)
        self.dying = False
        self.name = "mob"


class _FakePathFSM:
    def __init__(self, target_pid: int, ok: bool = True):
        self.target_pid = int(target_pid)
        self.done = False
        self.ok = bool(ok)
        self.prof = {}

    def tick(self, now: float):
        self.done = True


def _make_worker(mode="map", sw_cfg=None, graph=None):
    auto_sw = {
        "enabled": True,
        "idle_sec": 12.0,
        "fast_leave_sec": 3.0,
        "revisit_cooldown_sec": 6.0,
        "fail_backoff_sec": 20.0,
        "starve_cap_sec": 30.0,
        "w_mob": 2.0,
        "w_starve": 0.25,
        "w_cost": 1.0,
        "platforms": [1, 2, 3],
    }
    if sw_cfg:
        auto_sw.update(sw_cfg)
    cfg = {
        "mode": mode,
        "attack_key": "q",
        "jump_key": "alt",
        "auto_switch": auto_sw,
        "potions": {"enabled": False},
    }
    g = graph or _FakeGraph(
        [
            _Node(1, 0, 500, 300, 500),
            _Node(2, 0, 500, 180, 500),
            _Node(3, 0, 500, 60, 500),
        ],
        {
            (1, 2): 2.0, (2, 1): 2.0,
            (1, 3): 5.0, (3, 1): 5.0,
            (2, 3): 2.0, (3, 2): 2.0,
        },
    )
    drv = _FakeDriver()
    cw = ControlWorker(_DummyVision(), drv, g, cfg, dry_run=False, log=lambda *a, **k: None)
    cw._focus_if_needed = lambda: None
    return cw, drv


class MapSwitchSchedulerTest(unittest.TestCase):
    def test_map_mode_syncs_home_pid_and_disables_recover_pullback(self):
        cw, _ = _make_worker(mode="map")
        cw.home_pid = 1
        cw._sw_target_pid = 2
        cw.path_fsm = _FakePathFSM(target_pid=2, ok=True)

        now = 100.0
        snap2 = Snapshot(ts=now, world_x=250.0, world_y=180.0, locate_ok=True,
                         dot_norm=(0.5, 0.5), map_platform_id=2)
        cw._platform_now = lambda s: 2

        with mock.patch("src.engine.grind_bot.time.perf_counter", return_value=now):
            cw._tick(snap2)
        self.assertIsNone(cw.path_fsm)
        self.assertEqual(cw.home_pid, 2, "map 模式切层到达后必须同步更新 home_pid")

        # 即使 home_pid 仍意外指向 #1，map 模式下 _recover_step 也绝不拉回
        cw.home_pid = 1
        self.assertFalse(cw._recover_step(snap2))
        self.assertIsNone(cw.path_fsm)

        # patrol 模式仍保持原有回位逻辑（不会直接返回 False）
        cw_pat, _ = _make_worker(mode="patrol", sw_cfg={"enabled": False})
        cw_pat.home_pid = 1
        cw_pat._world_fn = lambda: (250.0, 180.0)
        cw_pat._platform_now = lambda s: 2
        cw_pat._recover_since = 0.0
        started = []
        cw_pat.start_path = lambda pid: (started.append(pid) or True)
        self.assertTrue(cw_pat._recover_step(snap2))
        self.assertEqual(started, [1])

    def test_starvation_sweep_and_revisit_cooldown(self):
        # 平台 #2 和 #3 路径代价相同，#2 刚离开过、#3 很久没去 → 必须选高饥饿度的 #3
        g = _FakeGraph(
            [_Node(1, 0, 500, 300), _Node(2, 0, 500, 180), _Node(3, 0, 500, 60)],
            {(1, 2): 2.0, (1, 3): 2.0, (2, 1): 2.0, (2, 3): 2.0, (3, 1): 2.0, (3, 2): 2.0},
        )
        cw, _ = _make_worker(mode="map", graph=g)
        now = 200.0
        cw._sw_last_visited_ts = {2: 195.0, 3: 150.0}      # #2 饥饿 5s，#3 饥饿 50s（封顶 30s）
        cw._sw_cooldown_until = {}
        snap = Snapshot(ts=now, world_x=250.0, world_y=300.0, locate_ok=True, dot_norm=(0.5, 0.5))
        cw._platform_now = lambda s: 1
        nxt = cw._next_switch_platform(1, snap=snap, now=now)
        self.assertEqual(nxt, 3)

        # 刚离开 #1 后立即从 #3 评估：#1 在 revisit_cooldown_sec(6s) 内应被跳过而选 #2
        cw._sw_last_visited_ts[1] = 200.0
        cw._sw_cooldown_until[1] = 206.0
        cw._sw_last_visited_ts[2] = 199.0
        nxt_from_3 = cw._next_switch_platform(3, snap=snap, now=202.0)
        self.assertEqual(nxt_from_3, 2)

    def test_visible_mobs_and_path_cost_scoring_skips_unreachable(self):
        # 从 #1 出发：#2 路近(cost=2)且视野内有 3 只怪；#3 路远(cost=6)且 0 只怪；#4 不可达
        g = _FakeGraph(
            [_Node(1, 0, 500, 300), _Node(2, 0, 500, 180),
             _Node(3, 0, 500, 60), _Node(4, 0, 500, -60)],
            {(1, 2): 2.0, (1, 3): 6.0, (1, 4): None},
        )
        cw, _ = _make_worker(mode="map", sw_cfg={"platforms": [1, 2, 3, 4]}, graph=g)
        now = 300.0
        cw._sw_last_visited_ts = {2: 290.0, 3: 270.0, 4: 200.0}
        # 角色在 #1 (world_x=250, y=300)，anchor=(600, 500) → #2 (y=180) 在屏幕 feet_y=380 处
        mobs_on_p2 = [_Mob(550.0, 380.0), _Mob(600.0, 380.0), _Mob(650.0, 380.0)]
        snap = Snapshot(
            ts=now, world_x=250.0, world_y=300.0, locate_ok=True,
            dot_norm=(0.5, 0.5), player_anchor=(600.0, 500.0), monsters=mobs_on_p2,
        )
        cw._platform_now = lambda s: 1
        scored = cw._score_switch_candidates(1, snap, now)
        pids = [p for _sc, p, _d in scored]
        self.assertNotIn(4, pids, "无可行路径的平台必须跳过")
        self.assertEqual(pids[0], 2, "视野内堆怪且路程近的平台应排第一")
        self.assertEqual(int(scored[0][2]["mobs"]), 3)

    def test_pathfsm_failure_triggers_backoff_and_avoids_stuck_platform(self):
        g = _FakeGraph(
            [_Node(1, 0, 500, 300), _Node(2, 0, 500, 180), _Node(3, 0, 500, 60)],
            {(1, 2): 1.0, (1, 3): 4.0},
        )
        cw, _ = _make_worker(mode="map", sw_cfg={"fail_backoff_sec": 20.0}, graph=g)
        cw._platform_now = lambda s: 1
        now = 400.0
        snap1 = Snapshot(ts=now, world_x=250.0, world_y=300.0, locate_ok=True, dot_norm=(0.5, 0.5))

        # 模拟前往 #2 的 PathFSM 失败
        cw._sw_target_pid = 2
        cw.path_fsm = _FakePathFSM(target_pid=2, ok=False)
        with mock.patch("src.engine.grind_bot.time.perf_counter", return_value=now):
            cw._tick(snap1)
        self.assertEqual(cw._sw_fail_counts.get(2), 1)
        self.assertAlmostEqual(cw._sw_fail_backoff_until.get(2), 420.0, places=3)

        # 退避期内（now=405）选层应跳过 #2，改选 #3
        self.assertEqual(cw._next_switch_platform(1, snap=snap1, now=405.0), 3)
        # 退避过期后（now=425），#2 恢复参与竞争并因路近胜出
        self.assertEqual(cw._next_switch_platform(1, snap=snap1, now=425.0), 2)

    def test_fast_leave_sec_triggers_without_sleep_and_config_defaults(self):
        cw, _ = _make_worker(mode="map", sw_cfg={"idle_sec": 12.0, "fast_leave_sec": 3.0})
        cw._platform_now = lambda s: 1
        cw._last_target_at = 500.0
        started = []
        cw.start_path = lambda pid: (started.append(pid) or True)
        empty_snap = Snapshot(ts=502.5, world_x=250.0, world_y=300.0,
                              locate_ok=True, dot_norm=(0.5, 0.5), monsters=[])

        with mock.patch("time.sleep", side_effect=AssertionError("禁止 time.sleep")):
            # 2.5s < 3.0s：不切
            self.assertFalse(cw._maybe_auto_switch(empty_snap, now=502.5))
            # 3.1s >= 3.0s（远早于旧 idle_sec=12.0s）：立即触发评分切层
            self.assertTrue(cw._maybe_auto_switch(empty_snap, now=503.1))
            self.assertEqual(len(started), 1)
            self.assertEqual(cw._sw_target_pid, started[0])
            # 离开 #1 后写入防回头冷却
            self.assertAlmostEqual(cw._sw_last_visited_ts[1], 503.1, places=3)
            self.assertAlmostEqual(cw._sw_cooldown_until[1], 509.1, places=3)

        # config.json 配置项核对
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
            raw_cfg = json.load(f)
        sw = raw_cfg["grind"]["auto_switch"]
        self.assertIs(sw["enabled"], False)
        for key in ("fast_leave_sec", "revisit_cooldown_sec", "fail_backoff_sec",
                    "starve_cap_sec", "w_mob", "w_starve", "w_cost"):
            self.assertIn(key, sw)
        self.assertEqual(raw_cfg["monster_models"].get("211030000"), "models/211030000/best.onnx")

        # 源码守卫：--grind-mode map 自动开启 auto_switch & models/<map_id>/best.onnx 自动发现
        with open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8") as f:
            rg_src = f.read()
        self.assertIn('--grind-mode map → 自动开启评分切层调度', rg_src)
        self.assertIn('自动发现本图权重', rg_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
