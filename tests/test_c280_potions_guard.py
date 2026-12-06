"""C-280 / D-229：自动喝药的读数保护与节流（`src/engine/potion_guard.py`）。

这些用例刻意不去构造 `ControlWorker`（它要先连窗口/驱动），只测纯判定层——
喝药事故的根因从来不是"键没按下去"，而是"在不该按的时候按了"。
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.potion_guard import PotionGuard      # noqa: E402


def _tick(g, now, hp=0.5, mp=0.5, ht=0.6, mt=0.35, hpl=0.0, mpl=0.0, cd=0.6, **kw):
    return g.tick(hp=hp, mp=mp, now=now, hp_threshold=ht, mp_threshold=mt,
                  hp_last_drink=hpl, mp_last_drink=mpl, cooldown_sec=cd, **kw)


class RateGateTest(unittest.TestCase):
    def test_10hz_gate_skips_within_interval(self):
        g = PotionGuard({"eval_hz": 10.0})           # 100ms 一次
        self.assertNotEqual(_tick(g, 1.000, hp=0.2)["skipped"], "rate")
        self.assertEqual(_tick(g, 1.050, hp=0.2)["skipped"], "rate",
                         "40Hz 循环里 10Hz 评估：间隔内的 tick 必须直接放过")
        self.assertNotEqual(_tick(g, 1.120, hp=0.2)["skipped"], "rate")

    def test_eval_hz_configurable(self):
        g = PotionGuard({"eval_hz": 2.0})            # 500ms
        _tick(g, 2.0, hp=0.5)
        self.assertEqual(_tick(g, 2.2, hp=0.5)["skipped"], "rate")
        self.assertNotEqual(_tick(g, 2.6, hp=0.5)["skipped"], "rate")


class DrinkDecisionTest(unittest.TestCase):
    def test_drinks_below_threshold(self):
        g = PotionGuard()
        d = _tick(g, 5.0, hp=0.30, mp=0.20, ht=0.6, mt=0.35)
        self.assertTrue(d["hp"])
        self.assertTrue(d["mp"])

    def test_no_drink_above_threshold(self):
        g = PotionGuard()
        d = _tick(g, 5.0, hp=0.90, mp=0.90)
        self.assertFalse(d["hp"])
        self.assertFalse(d["mp"])

    def test_cooldown_blocks_second_drink(self):
        g = PotionGuard()
        d1 = _tick(g, 10.0, hp=0.20, hpl=0.0, cd=0.6)
        self.assertTrue(d1["hp"])
        # 冷却内（把刚喝过的时间传回去）
        d2 = _tick(g, 10.3, hp=0.20, hpl=10.0, cd=0.6)
        self.assertFalse(d2["hp"], "冷却期内的低血读数不许再按药")
        d3 = _tick(g, 10.7, hp=0.20, hpl=10.0, cd=0.6)
        self.assertTrue(d3["hp"], "冷却结束后应恢复")


class AnomalyGuardTest(unittest.TestCase):
    def test_none_readings_suspend_then_recover(self):
        g = PotionGuard({"anomaly_frames": 5, "recover_frames": 3})
        t = 20.0
        for i in range(4):
            t += 0.2
            d = _tick(g, t, hp=None)
            self.assertFalse(d["hp"], "读数为 None 时一次都不许按")
            self.assertFalse(d["hp_suspended"], f"第 {i + 1} 次异常还不该悬挂")
        t += 0.2
        d = _tick(g, t, hp=None)
        self.assertTrue(d["hp_suspended"], "连续 5 次异常必须悬挂该通道")
        # 悬挂期间即使给出一个"低血"正常值也不按键（要先连续恢复）
        t += 0.2
        d = _tick(g, t, hp=0.10)
        self.assertFalse(d["hp"], "悬挂中不许立刻恢复喝药，必须先攒够正常读数")
        for _ in range(3):
            t += 0.2
            d = _tick(g, t, hp=0.10)
        self.assertFalse(d["hp_suspended"], "连续 3 次正常读数后应自动恢复")
        self.assertTrue(d["hp"], "恢复后低血应重新开始喝药")

    def test_below_min_valid_is_anomaly(self):
        g = PotionGuard({"min_valid": 0.02})
        self.assertFalse(_tick(g, 30.0, hp=0.01)["hp"],
                         "1% 这类读数多半是遮挡/未标定，不许据此灌药")

    def test_sudden_drop_is_anomaly(self):
        g = PotionGuard({"max_drop": 0.75})
        self.assertFalse(_tick(g, 40.0, hp=0.95)["hp"])
        d = _tick(g, 40.2, hp=0.05)          # 单次跌 0.90 > 0.75
        self.assertFalse(d["hp"], "换图/复活造成的假暴跌不许触发喝药")
        self.assertIn("单次下跌", d["hp_reason"])

    def test_channels_are_independent(self):
        g = PotionGuard({"anomaly_frames": 2})
        _tick(g, 50.0, hp=None, mp=0.2)
        _tick(g, 50.2, hp=None, mp=0.2)
        d = _tick(g, 50.4, hp=None, mp=0.2)
        self.assertTrue(d["hp_suspended"], "HP 悬挂")
        self.assertFalse(d["mp_suspended"], "MP 不该被 HP 的异常连带")


class ContextBlockTest(unittest.TestCase):
    def test_override_blocks_everything(self):
        g = PotionGuard()
        d = _tick(g, 60.0, hp=0.1, mp=0.1, override=True)
        self.assertEqual(d["skipped"], "override_active")
        self.assertFalse(d["hp"] or d["mp"])

    def test_dead_blocks_everything(self):
        g = PotionGuard()
        d = _tick(g, 61.0, hp=0.0, mp=0.0, dead=True)
        self.assertEqual(d["skipped"], "dead")
        self.assertFalse(d["hp"] or d["mp"])

    def test_stale_snapshot_blocks(self):
        g = PotionGuard({"snap_stale_sec": 0.75})
        d = _tick(g, 62.0, hp=0.1, snap_age=2.0)
        self.assertEqual(d["skipped"], "stale_snapshot")
        self.assertFalse(d["hp"])

    def test_status_reports_state(self):
        g = PotionGuard()
        _tick(g, 70.0, hp=0.3, mp=0.9)
        st = g.status()
        self.assertEqual(st["eval_hz"], 10.0)
        self.assertEqual(st["counters"]["hp_drink"], 1)
        self.assertIn("ratio", st["hp"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
