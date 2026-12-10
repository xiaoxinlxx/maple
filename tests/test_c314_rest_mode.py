"""C-314：模拟真人定期休息（Rest Mode）离线单测。

覆盖：
  1. `status_bars.py` EXP 条读取（含抗白色文字遮挡、纯黑/未配置返回 None、旧 2-tuple 兼容）
  2. `ExpAccumulator` 防抖、正常累计、升级跨级 (>0.85 → <0.25) 与异常大跌拒绝
  3. 时长先达触发、经验先达触发（含升级跨级）、零 time.sleep 红线
  4. `REST_SEEK`（优先无怪平台 / 优先挂绳及下绳脱离 / 寻路超时兜底）
  5. `RESTING` 期间暂停卡死检测、保留喝药保命
  6. 恢复分支：全图巡怪（auto_switch=True 就近恢复）vs 固定平台（先 REST_RETURN 回原平台）
  7. Web `RuntimeEngine` 配置持久化、`/api/state` 回显与遥测合并

运行：`.venv\\Scripts\\python.exe -m unittest tests.test_c314_rest_mode -v`
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from dataclasses import dataclass
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.grind_bot import ControlWorker, Snapshot            # noqa: E402
from src.engine.rest_mode import ExpAccumulator, RestCfg, RestMode  # noqa: E402
from src.vision.status_bars import BarsConfig, read_bars, read_exp  # noqa: E402
from web import runtime_engine as RE                                # noqa: E402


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


@dataclass
class _Rope:
    id: int
    x: int
    y1: int
    y2: int
    bottom_platform_id: int


class _FakeGraph:
    def __init__(self, nodes, edges=None, ropes=None):
        self.nodes = {n.id: n for n in nodes}
        self._edges = edges or {}
        self.ladder_ropes = {r.id: r for r in (ropes or [])}

    def get_edges_from(self, pid: int):
        return list(self._edges.get(pid, []))


class _Mob:
    def __init__(self, cx: float, feet_y: float = 500.0, w: int = 40, h: int = 40):
        self.bbox = (cx - w / 2.0, feet_y - h, w, h)
        self.center = (cx, feet_y - h / 2.0)
        self.dying = False
        self.name = "mob"


def _make_worker(rest_cfg=None, auto_switch=False, mode="patrol", graph=None, extra=None):
    cfg = {
        "mode": mode,
        "attack_key": "q",
        "jump_key": "alt",
        "auto_switch": {"enabled": bool(auto_switch), "idle_sec": 15.0, "platforms": [1, 2]},
        "potions": {
            "enabled": True,
            "hp_key": "1",
            "mp_key": "2",
            "hp_threshold": 0.50,
            "mp_threshold": 0.30,
            "cooldown_sec": 0.5,
            "eval_hz": 100.0,
        },
        "rest": rest_cfg or {"enabled": True},
    }
    if extra:
        cfg.update(extra)
    drv = _FakeDriver()
    g = graph or _FakeGraph([_Node(1, 0, 500, 300, 500), _Node(2, 0, 500, 150, 500)],
                            edges={1: [_Edge(1, 2)], 2: [_Edge(2, 1)]})
    cw = ControlWorker(_DummyVision(), drv, g, cfg, dry_run=False, log=lambda *a, **k: None)
    cw._focus_if_needed = lambda: None
    return cw, drv


# ================================================================ 1
class StatusBarExpTest(unittest.TestCase):
    """1. status_bars EXP 条像素读取、抗文字遮挡与无效帧保护。"""

    def _frame(self):
        return np.zeros((768, 1366, 3), dtype=np.uint8)

    def test_exp_bar_reading_occlusion_and_invalid(self):
        cfg = BarsConfig.from_dict({
            "hp_rect": [465, 747, 160, 16],
            "mp_rect": [633, 747, 160, 16],
            "exp_rect": [810, 747, 160, 16],
            "fill_threshold": 0.40,
        })
        self.assertEqual(cfg.exp_rect, (810, 747, 160, 16))

        # 纯黑帧 → None
        blank = self._frame()
        self.assertIsNone(read_exp(blank, cfg))
        self.assertEqual(read_bars(blank, cfg), (None, None))
        self.assertEqual(read_bars(blank, cfg, with_exp=True), (None, None, None))

        # 填充 50% 黄绿（BGR=(0, 200, 185) → HSV H≈32,S=255,V=200）+ 内部白色数字遮挡
        f = self._frame()
        x, y, w, h = cfg.exp_rect
        f[y:y + h, x:x + 80] = (0, 200, 185)
        f[y:y + h, x + 80:x + w] = (158, 158, 158)       # 灰色底
        f[y:y + h, x + 30:x + 42] = (240, 240, 240)      # 前沿内白色数字
        hp, mp, exp = read_bars(f, cfg, with_exp=True)
        self.assertIsNone(hp)
        self.assertIsNone(mp)
        self.assertIsNotNone(exp)
        self.assertAlmostEqual(exp, 0.50, delta=0.02)

        # 未配置 exp_rect → read_exp 返回 None，read_bars 仍兼容 2-tuple
        cfg_no_exp = BarsConfig.from_dict({"hp_rect": [465, 747, 160, 16]})
        self.assertIsNone(cfg_no_exp.exp_rect)
        self.assertIsNone(read_exp(f, cfg_no_exp))
        self.assertEqual(len(read_bars(f, cfg_no_exp)), 2)


# ================================================================ 2
class ExpAccumulatorTest(unittest.TestCase):
    """2. EXP 防抖、单调累计、升级跨级与异常跳变保护。"""

    def test_debounce_normal_gain_and_levelup_wraparound(self):
        acc = ExpAccumulator(confirm_n=2, stable_tol=0.012, max_step=0.08,
                             levelup_hi=0.85, levelup_lo=0.25)
        # 初始稳定在 0.80
        self.assertEqual(acc.update(0.80), 0.0)
        self.assertEqual(acc.update(0.80), 0.0)
        self.assertAlmostEqual(acc.prev, 0.80, places=4)

        # 单帧毛刺忽略
        self.assertEqual(acc.update(0.10), 0.0)
        self.assertEqual(acc.update(None), 0.0)
        self.assertAlmostEqual(acc.gain, 0.0, places=4)

        # 正常涨到 0.86 → +0.06
        acc.update(0.86)
        self.assertAlmostEqual(acc.update(0.86), 0.06, places=4)
        # 再涨到 0.92 → +0.06（累计 0.12）
        acc.update(0.92)
        self.assertAlmostEqual(acc.update(0.92), 0.06, places=4)

        # 升级跨级：0.92 → 0.05，应计入 (1.0 - 0.92) + 0.05 = 0.13
        acc.update(0.05)
        d = acc.update(0.05)
        self.assertAlmostEqual(d, 0.13, places=4)
        self.assertEqual(acc.levelups, 1)
        self.assertAlmostEqual(acc.gain, 0.25, places=4)

        # 死亡/异常回落（0.05 → 0.01，不在 >0.85 跨级区间）→ 不算负、不减累计
        acc.update(0.01)
        self.assertEqual(acc.update(0.01), 0.0)
        self.assertAlmostEqual(acc.gain, 0.25, places=4)
        self.assertEqual(acc.rejected, 1)


# ================================================================ 3
class RestTriggerAndSafetyTest(unittest.TestCase):
    """3. 时长先达 / 经验先达（含跨级）、零 sleep、休息中禁用卡死与保留喝药。"""

    def test_duration_first_trigger_and_no_sleep(self):
        cw, _drv = _make_worker(rest_cfg={
            "enabled": True,
            "grind_minutes_range": [1.0, 1.0],       # 60s
            "exp_gain_target_pct": 50.0,
            "rest_minutes_range": [2.0, 2.0],
            "spot_preference": "platform",
            "seek_timeout_sec": 15.0,
        })
        cw._platform_now = lambda s: 1
        snap = Snapshot(ts=100.0, world_x=250.0, world_y=300.0, locate_ok=True,
                        dot_norm=(0.5, 0.5), exp_ratio=0.10)

        with mock.patch("time.sleep", side_effect=AssertionError("禁止 time.sleep")):
            cw._rest.observe(snap, now=100.0)
            self.assertFalse(cw._rest.tick(snap, now=130.0))
            self.assertEqual(cw._rest.state, RestMode.GRIND)
            # 达到 60s → 立即进入 REST_SEEK，并记录 pre_rest_platform_id=1
            self.assertTrue(cw._rest.tick(snap, now=160.5))
            self.assertEqual(cw._rest.pre_rest_platform_id, 1)
            self.assertIn(cw._rest.state, (RestMode.SEEK, RestMode.RESTING))
            self.assertIn("时长", cw._rest.trigger_reason)

    def test_exp_first_trigger_across_levelup(self):
        cw, _drv = _make_worker(rest_cfg={
            "enabled": True,
            "grind_minutes_range": [30.0, 40.0],     # 时长远未到
            "exp_gain_target_pct": 15.0,             # 经验目标 15%
            "rest_minutes_range": [2.0, 2.0],
            "spot_preference": "platform",
        })
        cw._platform_now = lambda s: 1
        t = 100.0
        for ratio in (0.90, 0.90, 0.90, 0.94, 0.94, 0.94, 0.12, 0.12, 0.12):
            t += 1.0
            snap = Snapshot(ts=t, world_x=250.0, world_y=300.0, locate_ok=True,
                            dot_norm=(0.5, 0.5), exp_ratio=ratio)
            cw._rest.observe(snap, now=t)
        # 累计 = (0.94-0.90) + (1.0-0.94+0.12) = 0.04 + 0.18 = 0.22 (22% >= 15%)
        self.assertGreaterEqual(cw._rest.exp_gain_accum, 0.219)
        self.assertTrue(cw._rest.tick(snap, now=t))
        self.assertEqual(cw._rest.state, RestMode.SEEK)
        self.assertIn("经验", cw._rest.trigger_reason)

    def test_resting_blocks_stuck_check_and_keeps_potions(self):
        cw, drv = _make_worker(rest_cfg={
            "enabled": True,
            "grind_minutes_range": [0.1, 0.1],
            "rest_minutes_range": [1.0, 1.0],
            "spot_preference": "platform",
        })
        cw._platform_now = lambda s: 1
        now = 1000.0
        snap = Snapshot(ts=now, world_x=250.0, world_y=300.0, locate_ok=True,
                        dot_norm=(0.5, 0.5), hp_ratio=0.30, mp_ratio=0.80)
        cw._rest.observe(snap, now=now)
        cw._rest.tick(snap, now=now + 10.0)          # GRIND -> REST_SEEK
        cw._rest.tick(snap, now=now + 10.1)          # 已在安全点 x=250 -> RESTING
        self.assertEqual(cw._rest.state, RestMode.RESTING)

        # 强行模拟方向按住 + 长期不动，调 _check_stuck 绝不能累加卡死次数
        cw._held_dir = "right"
        cw._stuck_mark = (now - 10.0, 0.5)
        cw._check_stuck(snap)
        self.assertEqual(cw._stuck_hits, 0)
        self.assertEqual(cw.no_move_events, 0)

        # 休息期间通过主 _tick：仍会调用 _maybe_drink 喝血保命
        drank = []
        cw._maybe_drink = lambda s: drank.append(s.hp_ratio)
        with mock.patch("src.engine.grind_bot.time.perf_counter", return_value=now + 15.0):
            cw._tick(Snapshot(ts=now + 14.9, world_x=250.0, world_y=300.0,
                              locate_ok=True, dot_norm=(0.5, 0.5), hp_ratio=0.25))
        self.assertEqual(drank, [0.25])
        self.assertEqual(cw._rest.state, RestMode.RESTING)


# ================================================================ 4
class RestSeekRopeAndRecoveryTest(unittest.TestCase):
    """4. 选点（平台/绳梯/超时）与恢复分支（全图就近 vs 固定平台先回原平台）。"""

    def test_rope_seek_hang_exit_and_seek_timeout(self):
        graph = _FakeGraph(
            [_Node(1, 0, 500, 300, 500), _Node(2, 0, 500, 120, 500)],
            edges={1: [_Edge(1, 2)]},
            ropes=[_Rope(id=7, x=220, y1=120, y2=300, bottom_platform_id=1)],
        )
        cw, drv = _make_worker(rest_cfg={
            "enabled": True,
            "grind_minutes_range": [0.1, 0.1],
            "rest_minutes_range": [0.1, 0.1],        # 6s
            "spot_preference": "rope",
            "seek_timeout_sec": 15.0,
        }, auto_switch=True, mode="map", graph=graph)
        cw._rest.rng = random.Random(1)
        cw._platform_now = lambda s: 1

        # 触发 → 选中绳#7
        s0 = Snapshot(ts=10.0, world_x=220.0, world_y=300.0, locate_ok=True, dot_norm=(0.5, 0.5))
        cw._rest.observe(s0, now=10.0)
        cw._rest.tick(s0, now=20.0)
        self.assertEqual(cw._rest.seek_kind, "rope")
        # 对齐绳下 → 按住 up 起跳抓绳
        cw._rest.tick(s0, now=20.1)
        self.assertEqual(cw._rest.rope_phase, "CLIMB")
        # 爬到中段（y 减少 115px > 180*0.60）→ 松 up 挂绳进入 RESTING
        s_mid = Snapshot(ts=21.0, world_x=220.0, world_y=185.0, locate_ok=True, dot_norm=(0.5, 0.4))
        cw._rest.tick(s_mid, now=21.0)
        self.assertEqual(cw._rest.state, RestMode.RESTING)
        self.assertTrue(cw._rest.on_rope)

        # 休息到期 → 先进入 REST_EXIT 下绳
        cw._rest.tick(s_mid, now=cw._rest.rest_end_ts + 0.1)
        self.assertEqual(cw._rest.state, RestMode.EXIT)
        # 落回平台 y=300 → 脱离绳梯并恢复 GRIND
        cw._rest.tick(s0, now=cw._rest.exit_start + 1.0)
        self.assertFalse(cw._rest.on_rope)
        self.assertEqual(cw._rest.state, RestMode.GRIND)
        self.assertEqual(cw._rest.cycles, 1)

        # 寻路超时兜底：一直未到达 → 触发 seek_timeout_sec 就地休息
        cw._rest.seek_start = 100.0
        cw._rest.state = RestMode.SEEK
        cw._rest.seek_kind = "platform"
        cw._rest.target_x = 450.0
        cw._rest.tick(Snapshot(ts=116.0, world_x=100.0, world_y=300.0, locate_ok=True), now=116.0)
        self.assertEqual(cw._rest.state, RestMode.RESTING)

    def test_recovery_full_map_nearby_vs_fixed_platform_return(self):
        # 场景 A：全图巡怪（auto_switch.enabled=True）→ 休息在平台 #2 结束后就近恢复，不走 REST_RETURN
        graph = _FakeGraph(
            [_Node(1, 0, 500, 300, 500), _Node(2, 0, 500, 150, 500)],
            edges={1: [_Edge(1, 2)], 2: [_Edge(2, 1)]},
        )
        cw_map, _ = _make_worker(rest_cfg={
            "enabled": True,
            "grind_minutes_range": [0.1, 0.1],
            "rest_minutes_range": [0.1, 0.1],
            "spot_preference": "platform",
        }, auto_switch=True, mode="map", graph=graph)
        cur_pid = [1]
        cw_map._platform_now = lambda s: cur_pid[0]
        path_calls = []
        cw_map.start_path = lambda pid: (path_calls.append(pid) or True)

        # 平台 #1 有怪、#2 无怪 → 优先选 #2 休息
        snap1 = Snapshot(ts=10.0, world_x=250.0, world_y=300.0, locate_ok=True,
                         player_anchor=(500.0, 500.0), monsters=[_Mob(520.0, 500.0)])
        cw_map._rest.observe(snap1, now=10.0)
        cw_map._rest.tick(snap1, now=20.0)
        self.assertEqual(cw_map._rest.pre_rest_platform_id, 1)
        self.assertEqual(cw_map._rest.target_pid, 2)

        # 假设到达平台 #2 并完成休息
        cur_pid[0] = 2
        snap2 = Snapshot(ts=21.0, world_x=250.0, world_y=150.0, locate_ok=True)
        cw_map._rest.tick(snap2, now=21.0)
        self.assertEqual(cw_map._rest.state, RestMode.RESTING)
        path_calls.clear()
        cw_map._rest.tick(snap2, now=cw_map._rest.rest_end_ts + 0.1)
        self.assertEqual(cw_map._rest.state, RestMode.GRIND)
        self.assertEqual(cw_map.home_pid, 2, "全图巡怪模式应就近在平台 #2 恢复")
        self.assertEqual(path_calls, [], "全图巡怪模式不应强制寻路回原平台")
        self.assertEqual(cw_map._rest.exp_gain_accum, 0.0)

        # 场景 B：固定平台模式（auto_switch.enabled=False）→ 先 REST_RETURN 调 PathFSM 回 #1，到了才恢复
        cw_fix, _ = _make_worker(rest_cfg={
            "enabled": True,
            "grind_minutes_range": [0.1, 0.1],
            "rest_minutes_range": [0.1, 0.1],
            "spot_preference": "platform",
        }, auto_switch=False, mode="patrol", graph=graph, extra={"patrol_platforms": [1]})
        cur_fix = [1]
        cw_fix._platform_now = lambda s: cur_fix[0]
        fix_paths = []
        cw_fix.start_path = lambda pid: (fix_paths.append(pid) or True)

        cw_fix._rest.observe(snap1, now=10.0)
        cw_fix._rest.tick(snap1, now=20.0)
        self.assertEqual(cw_fix._rest.pre_rest_platform_id, 1)
        self.assertEqual(cw_fix._rest.target_pid, 2)

        # 模拟已在 #2 休息完毕
        cur_fix[0] = 2
        cw_fix._rest.tick(snap2, now=21.0)
        self.assertEqual(cw_fix._rest.state, RestMode.RESTING)
        fix_paths.clear()
        cw_fix._rest.tick(snap2, now=cw_fix._rest.rest_end_ts + 0.1)
        self.assertEqual(cw_fix._rest.state, RestMode.RETURN)
        self.assertEqual(fix_paths, [1], "固定平台模式应通过 PathFSM 返回原平台 #1")

        # 回到 #1 后立刻重置并恢复 GRIND
        cur_fix[0] = 1
        cw_fix._rest.tick(snap1, now=cw_fix._rest.return_start + 3.0)
        self.assertEqual(cw_fix._rest.state, RestMode.GRIND)
        self.assertEqual(cw_fix._rest.cycles, 1)
        self.assertEqual(cw_fix._rest.exp_gain_accum, 0.0)


# ================================================================ 5
class WebRestConfigAndTelemetryTest(unittest.TestCase):
    """5. Web RuntimeEngine 定期休息配置持久化与遥测回显。"""

    def test_update_params_and_snapshot_rest(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            base_cfg = {"grind": {"mode": "patrol", "rest": {"enabled": False}}}
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(base_cfg, f)

            with mock.patch.object(RE, "CONFIG_PATH", cfg_path):
                eng = RE.RuntimeEngine(cfg=dict(base_cfg))
                res = eng._update_params({
                    "rest": {
                        "enabled": True,
                        "grind_minutes_range": [40, 20],   # 故意倒序，后端应归一化为 [20, 40]
                        "exp_gain_target_pct": 25.5,
                        "rest_minutes_range": [2, 6],
                        "spot_preference": "rope",
                        "seek_timeout_sec": 18,
                    }
                })
                self.assertTrue(res["ok"])
                self.assertIn("rest", res["changed"])
                with open(cfg_path, encoding="utf-8") as _f:
                    saved = json.load(_f)
                self.assertTrue(saved["grind"]["rest"]["enabled"])
                self.assertEqual(saved["grind"]["rest"]["grind_minutes_range"], [20.0, 40.0])
                self.assertEqual(saved["grind"]["rest"]["exp_gain_target_pct"], 25.5)
                self.assertEqual(saved["grind"]["rest"]["spot_preference"], "rope")
                self.assertEqual(saved["grind"]["rest"]["seek_timeout_sec"], 18.0)

                # snapshot 回显 rest_cfg 并合并遥测 rest
                fake_tm = {"rest": {"enabled": True, "state": "RESTING", "rest_left_sec": 120.0}}
                with mock.patch.object(eng, "telemetry", return_value=fake_tm):
                    st = eng.snapshot()
                self.assertTrue(st["rest_cfg"]["enabled"])
                self.assertEqual(st["rest"]["state"], "RESTING")
                self.assertEqual(st["rest"]["rest_left_sec"], 120.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
