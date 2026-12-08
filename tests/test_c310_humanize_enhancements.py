"""C-310：非阻塞拟人化增强单测（冷却容差 / 非阻塞摸鱼 / 爬绳时序抖动 / 收手惯性与追怪短跳 / 喝药长周期漂移）。

全部纯离线，严禁阻塞 `time.sleep`。
运行：`.venv\\Scripts\\python.exe -m unittest tests.test_c310_humanize_enhancements -v`
"""
from __future__ import annotations

import os
import sys
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core.humanize import Humanizer                         # noqa: E402
from src.engine.climb_fsm import ClimbCfg, ClimbSession         # noqa: E402
from src.engine.grind_bot import ControlWorker, Snapshot        # noqa: E402
from src.engine.potion_guard import PotionGuard                 # noqa: E402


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


class _Mob:
    def __init__(self, cx: float, cy: float = 500.0, w: int = 40, h: int = 40, name: str = "白狼"):
        self.bbox = (cx - w / 2.0, cy - h, w, h)
        self.center = (cx, cy - h / 2.0)
        self.name = name
        self.score = 0.9
        self.dying = False
        self.class_id = 0


class _DummyVision:
    def latest(self):
        return Snapshot(ts=0.0)


class _DummyGraph:
    def __init__(self):
        self.nodes = {}
        self.ladder_ropes = {}


def _make_worker(cfg_extra=None):
    cfg = {
        "attack_key": "q",
        "jump_key": "alt",
        "attack_mode": "hold",
        "attack_empty_grace_ms": 100,
        "level_band_px": 70,
        "attack": {"front": 150, "back": 150, "up": 100, "down": 100, "two_way": True, "min_targets": 1},
        "job": "ice_lightning",
        "teleport_enabled": True,
        "teleport_key": "x",
        "teleport_trigger_dist": 200.0,
        "teleport_cooldown_sec": 0.55,
        "teleport_settle_sec": 0.35,
        "physics": {"teleport_distance": 150.0, "speed_pct": 100.0},
        "skills": {
            "mode": "coexist",
            "aoe": {"key": "w", "reach": 150.0, "height": 100.0, "aoe": True, "cooldown": 0.6, "min_targets": 2},
            "single": {"key": "q", "reach": 200.0, "height": 100.0, "aoe": True, "cooldown": 0.65, "min_targets": 1},
        },
        "potions": {
            "enabled": True,
            "hp_key": "1",
            "mp_key": "2",
            "hp_threshold": 0.50,
            "mp_threshold": 0.30,
            "cooldown_sec": 0.6,
            "eval_hz": 100.0,
        },
    }
    if cfg_extra:
        cfg.update(cfg_extra)
    drv = _FakeDriver()
    cw = ControlWorker(_DummyVision(), drv, _DummyGraph(), cfg, dry_run=False, log=lambda *a, **k: None)
    cw._focus_if_needed = lambda: None
    return cw, drv


# ================================================================ 1
class CooldownFidgetDwellTest(unittest.TestCase):
    """1. 冷却额外容差、非阻塞摸鱼（零 time.sleep + 仅安全态）、按键驻留拟人化。"""

    def test_cd_extra_distribution_and_applied_to_aoe_and_teleport(self):
        h = Humanizer(seed=42)
        extras = [h.cd_extra() for _ in range(200)]
        self.assertTrue(all(0.050 <= v <= 0.200 for v in extras))
        self.assertGreater(max(extras) - min(extras), 0.03, "cd_extra 必须呈非固定波动")

        cw, _drv = _make_worker()
        cw.human = Humanizer(seed=7)
        snap = Snapshot(
            ts=100.0, frame_hw=(768, 1366), player_anchor=(400.0, 500.0),
            world_x=400.0, world_y=0.0, locate_ok=True,
            monsters=[_Mob(450.0), _Mob(490.0)],
        )
        now = time.perf_counter()
        ok_aoe = cw._maybe_aoe_attack(snap, now, feet_y=500.0, band=70)
        self.assertTrue(ok_aoe)
        aoe_delta = cw._aoe_cd_until - now
        self.assertGreaterEqual(aoe_delta, 0.6 + 0.05 - 1e-6)
        self.assertLessEqual(aoe_delta, 0.6 + 0.20 + 1e-6)

        # 瞬移冷却叠加 cd_extra 且驻留走拟人区间（不再写死 60ms）
        cw._tp_safe = lambda s, d, dist: True
        taps = []
        cw._tap_nb = lambda k, ms=None: taps.append((k, ms))
        t0 = time.perf_counter()
        ok_tp = cw._maybe_teleport(300.0, snap, "right")
        self.assertTrue(ok_tp)
        tp_delta = cw._tp_cd_until - t0
        self.assertGreaterEqual(tp_delta, 0.55 + 0.05 - 0.02)
        self.assertLessEqual(tp_delta, 0.55 + 0.20 + 0.05)
        self.assertEqual(len(taps), 1)
        self.assertEqual(taps[0][0], "x")
        self.assertTrue(50 <= int(taps[0][1]) <= 95, f"瞬移驻留应在 [50,95]ms 拟人区间，实得 {taps[0]}")

    def test_next_fidget_pause_is_nonblocking_and_only_in_safe_idle(self):
        def _forbid_sleep(*_a, **_k):
            raise AssertionError("禁止在非阻塞摸鱼逻辑中调用 time.sleep")

        with mock.patch("time.sleep", side_effect=_forbid_sleep):
            h = Humanizer(seed=123, fidget_every=5)
            pauses = [h.next_fidget_pause(prob=1.0) for _ in range(25)]
            nonzero = [p for p in pauses if p > 0.0]
            self.assertEqual(len(nonzero), 5)
            self.assertTrue(all(0.5 <= p <= 2.0 for p in nonzero))

            # ControlWorker 非阻塞摸鱼：危险/忙碌状态一律禁止触发
            cw, _drv = _make_worker()
            cw.human = Humanizer(seed=1, fidget_every=5)
            cw.human._actions = 4  # 下一次计数命中 fidget_every
            snap = Snapshot(ts=100.0, frame_hw=(768, 1366), player_anchor=(400.0, 500.0))

            # ATTACK / path_fsm / climb_sess / fence / recover / dead 均不能触发
            for setup in (
                lambda: setattr(cw, "state", "ATTACK"),
                lambda: (setattr(cw, "state", "PATROL"), setattr(cw, "path_fsm", object())),
                lambda: (setattr(cw, "path_fsm", None), setattr(cw, "climb_sess", object())),
                lambda: (setattr(cw, "climb_sess", None), setattr(cw, "_wfence_active", True)),
                lambda: (setattr(cw, "_wfence_active", False), setattr(cw, "_recover_active", True)),
            ):
                setup()
                self.assertFalse(cw._maybe_fidget_pause(snap, now=100.0))
                self.assertEqual(cw._fidget_until, 0.0)

            cw._recover_active = False
            cw.state = "PATROL"
            dead_snap = Snapshot(ts=100.0, dead=True)
            self.assertFalse(cw._maybe_fidget_pause(dead_snap, now=100.0))

            # 空闲安全态：触发非阻塞停顿，记录 _fidget_until，期间全松键且零 sleep
            cw.human.next_fidget_pause = lambda: 1.25
            self.assertTrue(cw._maybe_fidget_pause(snap, now=100.0))
            self.assertAlmostEqual(cw._fidget_until, 101.25, places=3)
            self.assertEqual(cw.state, "IDLE")
            # 未到期前持续保持停顿，不重新采样
            cw.human.next_fidget_pause = lambda: 0.0
            self.assertTrue(cw._maybe_fidget_pause(snap, now=100.8))
            # 到期后自动恢复
            self.assertFalse(cw._maybe_fidget_pause(snap, now=101.3))

    def test_recover_clear_and_tap_async_use_humanized_dwell(self):
        cw, _drv = _make_worker({"attack_mode": "tap"})
        cw.human = Humanizer(seed=9)
        recorded_ms = []
        orig = cw._tap_async

        def _spy(key, ms=None):
            if ms is None:
                ms = cw._dwell_ms()
            recorded_ms.append(int(ms))
            return orig(key, ms)

        cw._tap_async = _spy
        snap = Snapshot(ts=100.0, frame_hw=(768, 1366), player_anchor=(400.0, 500.0))
        for i in range(15):
            cw._recover_clear_next_tap = 0.0
            cw._recover_clear_engage(snap, [_Mob(450.0)], now=100.0 + i)
        self.assertEqual(len(recorded_ms), 15)
        self.assertTrue(all(50 <= m <= 120 for m in recorded_ms))
        self.assertGreater(len(set(recorded_ms)), 1, "驻留时长应带拟人波动而非恒定 70ms")


# ================================================================ 2
class ClimbTimingJitterTest(unittest.TestCase):
    """2. ClimbCfg 默认基准不变，ClimbSession 每次执行在安全下限内微抖动。"""

    def test_climb_cfg_defaults_preserved_and_session_timings_jitter_safely(self):
        base = ClimbCfg()
        self.assertAlmostEqual(base.prehold, 0.10, places=6)
        self.assertAlmostEqual(base.jump_hold, 0.085, places=6)
        self.assertAlmostEqual(base.top_hold_sec, 1.0, places=6)
        self.assertAlmostEqual(base.scan_step_sec, 0.11, places=6)

        class _RC:
            jump_key = "alt"
            drv = _FakeDriver()
            graph = None
            world_fn = None
            feet_offset_world = 38.0

        sess = ClimbSession(_RC(), cfg=ClimbCfg(), log=lambda *_: None)
        preholds, jholds, topholds, scans = [], [], [], []
        for _ in range(60):
            sess.start(rope_world_x=200.0)
            preholds.append(sess._eff_prehold())
            jholds.append(sess._eff_jump_hold())
            topholds.append(sess._eff_top_hold_sec())
            scans.append(sess._eff_scan_step_sec())

        self.assertTrue(all(0.085 - 1e-6 <= v <= 0.115 + 1e-6 for v in preholds))
        self.assertTrue(all(0.072 - 1e-6 <= v <= 0.098 + 1e-6 for v in jholds))
        self.assertTrue(all(0.85 - 1e-6 <= v <= 1.15 + 1e-6 for v in topholds))
        self.assertTrue(all(0.11 - 1e-6 <= v <= 0.1265 + 1e-6 for v in scans))
        for name, arr in (("prehold", preholds), ("jump_hold", jholds),
                          ("top_hold_sec", topholds), ("scan_step_sec", scans)):
            self.assertGreater(max(arr) - min(arr), 0.003, f"{name} 必须存在拟人波动")


# ================================================================ 3
class CombatInertiaAndApproachJumpTest(unittest.TestCase):
    """3. 战斗收手反应余量与长距追怪偶发短跳（均纯时间戳非阻塞）。"""

    def test_attack_finish_margin_and_nonblocking_hold_inertia(self):
        cw, _drv = _make_worker({"attack_mode": "hold", "attack_empty_grace_ms": 100})
        margins = [cw._sample_attack_finish_margin_ms() for _ in range(100)]
        self.assertTrue(all(50.0 <= m <= 200.0 for m in margins))
        self.assertGreater(max(margins) - min(margins), 20.0)

        # 模拟刚打完最后一只怪（由命中设置了 extra=120ms → 总宽限 220ms）
        now = time.perf_counter()
        cw.state = "ATTACK"
        cw._attack_last_hit_at = now - 0.15   # 150ms > 100ms 基础宽限，但 < 220ms（含收手惯性）
        cw._attack_grace_extra_ms = 120.0
        cw._holding_attack = True
        cw._held_attack_key = "q"
        cw._maybe_drink = lambda s: None
        cw._patrol_step = lambda s: cw._set_state("PATROL", "patrol")

        empty_snap = Snapshot(
            ts=now, frame_hw=(768, 1366), player_anchor=(400.0, 500.0),
            dot_norm=(0.5, 0.5), locate_ok=False, monsters=[],
        )
        with mock.patch("time.sleep", side_effect=AssertionError("禁止 sleep")):
            cw._tick(empty_snap)
            self.assertEqual(cw.state, "ATTACK", "150ms 仍在 100+120ms 收手惯性窗内，应维持 ATTACK")
            # 超过 220ms 后立即收手切走
            cw._attack_last_hit_at = time.perf_counter() - 0.30
            cw._tick(empty_snap)
            self.assertNotEqual(cw.state, "ATTACK", "超过收手惯性窗后应正常收手切走")
            self.assertEqual(cw._attack_grace_extra_ms, 0.0)

    def test_long_distance_approach_jump_respects_distance_and_edges(self):
        cw, _drv = _make_worker()
        jumps = []
        cw._tap_nb = lambda k, ms=None: jumps.append((k, ms))
        cw._hold_dir = lambda d: None
        cw._safe_band = lambda s: (100, 1200)

        with mock.patch("random.random", return_value=0.01):
            # 近距不跳
            snap_mid = Snapshot(ts=10.0, player_anchor=(600.0, 500.0))
            self.assertFalse(cw._maybe_approach_jump(120.0, snap_mid, "right", now=10.0))
            # 靠边不跳（px=150 离左界 100 只有 50 <= 80）
            snap_edge = Snapshot(ts=11.0, player_anchor=(150.0, 500.0))
            cw._approach_jump_check_at = 0.0
            self.assertFalse(cw._maybe_approach_jump(300.0, snap_edge, "right", now=11.0))
            # 长距 + 安全中段 → 触发一次非阻塞短跳并进入冷却
            cw._approach_jump_check_at = 0.0
            self.assertTrue(cw._maybe_approach_jump(320.0, snap_mid, "right", now=12.0))
            self.assertEqual(len(jumps), 1)
            self.assertEqual(jumps[0][0], "alt")
            self.assertGreaterEqual(cw._approach_jump_cd_until, 12.0 + 3.0)
            # 冷却期内不再触发
            self.assertFalse(cw._maybe_approach_jump(320.0, snap_mid, "right", now=13.0))


# ================================================================ 4
class PotionDriftAndCooldownJitterTest(unittest.TestCase):
    """4. 喝药阈值每 10~20 分钟漂移刷新 + 喝药冷却正态抖动。"""

    def test_potion_thresholds_refresh_periodically_and_cooldown_jitters(self):
        cw, _drv = _make_worker()
        pot = cw.potions
        t0 = 1000.0
        # 首次初始化
        self.assertTrue(cw._refresh_potion_human(t0, pot))
        hp1, mp1 = cw._hp_thr_rand, cw._mp_thr_rand
        refresh_at = cw._pot_thr_refresh_at
        self.assertGreaterEqual(refresh_at - t0, 600.0 - 1e-6)
        self.assertLessEqual(refresh_at - t0, 1200.0 + 1e-6)

        # 未到期不刷新
        self.assertFalse(cw._refresh_potion_human(t0 + 300.0, pot))
        self.assertEqual((cw._hp_thr_rand, cw._mp_thr_rand), (hp1, mp1))

        # 推进多个 10~20 分钟周期：阈值刷新且持续落在安全范围内
        seen_hp, seen_mp = {round(hp1, 5)}, {round(mp1, 5)}
        cur = t0
        for _ in range(8):
            cur = cw._pot_thr_refresh_at + 1.0
            self.assertTrue(cw._refresh_potion_human(cur, pot))
            self.assertTrue(0.25 <= cw._hp_thr_rand <= 0.90)
            self.assertTrue(0.10 <= cw._mp_thr_rand <= 0.80)
            seen_hp.add(round(cw._hp_thr_rand, 5))
            seen_mp.add(round(cw._mp_thr_rand, 5))
        self.assertGreater(len(seen_hp), 1, "HP 阈值必须随长周期漂移刷新")
        self.assertGreater(len(seen_mp), 1, "MP 阈值必须随长周期漂移刷新")

        # 冷却抖动分布校验
        cds = [cw._potion_cooldown_sec(0.6) for _ in range(100)]
        self.assertTrue(all(0.6 * 0.82 - 1e-6 <= c <= 0.6 * 1.22 + 1e-6 for c in cds))
        self.assertGreater(max(cds) - min(cds), 0.05, "喝药冷却必须带正态抖动而非恒定 0.6s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
