"""C-307：`tools/run_grind.py` 透传顶层 `skills` 配置至 `ControlWorker` 回归测试。

背景：
  `config.json` 中 `skills`（含 `mode` / `aoe` / `single` / `melee_push`）位于顶层，
  但 `tools/run_grind.py` 传给 `ControlWorker` 的是扁平的 `grind` 子字典，先前仅挂了
  `physics` 而漏传 `skills`，导致 `ControlWorker._skills_cfg()` 恒返 `None`，
  `skills.mode="aoe_only"` 与 `aoe.key` 失效并回退成 `grind.attack_key`。

纯离线：不碰硬件、不连网、不启线程、不写 config.json。
运行：`.venv\\Scripts\\python.exe -m unittest tests.test_c307_run_grind_skills -v`
"""
from __future__ import annotations

import inspect
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.grind_bot import ControlWorker, Snapshot  # noqa: E402
from tools import run_grind as RG                         # noqa: E402


class _Mob:
    """最小活怪桩：满足 `collect_hits` / `choose_skill` 接口。"""

    def __init__(self, cx: float, cy: float = 500.0, w: int = 40, h: int = 40, name: str = "白狼"):
        self.bbox = (cx - w / 2.0, cy - h, w, h)
        self.center = (cx, cy - h / 2.0)
        self.name = name
        self.score = 0.92
        self.dying = False
        self.class_id = 0


class _DummyVision:
    def latest(self):
        return Snapshot(ts=0.0)


class _DummyDriver:
    def key_down(self, k):
        pass

    def key_up(self, k):
        pass

    def press_key(self, k, ms=60):
        pass

    def release_all_keys(self):
        pass


class _DummyGraph:
    def __init__(self):
        self.nodes = {}
        self.ladder_ropes = {}


class RunGrindSkillsForwardTest(unittest.TestCase):
    """验证 `run_grind.assemble_grind_config` 透传顶层 `skills` 后 ControlWorker 正常识别。"""

    def _sample_cfg(self, mode: str = "aoe_only") -> dict:
        return {
            "grind": {
                "attack_key": "q",
                "jump_key": "alt",
                "level_band_px": 70,
                "attack": {"front": 150, "back": 150, "up": 100, "down": 100, "two_way": False, "min_targets": 1},
            },
            "physics": {"teleport_distance": 150.0, "speed_pct": 100.0},
            "skills": {
                "mode": mode,
                "aoe_min_targets": 2,
                "aoe": {"key": "w", "reach": 150.0, "height": 100.0, "aoe": True, "cooldown": 0.6, "min_targets": 2},
                "single": {"key": "q", "reach": 320.0, "height": 100.0, "aoe": True, "cooldown": 0.65, "min_targets": 1},
                "melee_push": {"key": "e", "reach": 150.0, "height": 100.0, "aoe": True, "cooldown": 0.6, "min_targets": 2},
            },
        }

    def test_aoe_only_uses_aoe_key_instead_of_grind_attack_key(self):
        cfg = self._sample_cfg(mode="aoe_only")
        grind = RG.assemble_grind_config(cfg)

        # 顶层 skills / physics 均已挂入，且不污染原始 cfg["grind"]
        self.assertIn("skills", grind)
        self.assertIn("physics", grind)
        self.assertNotIn("skills", cfg["grind"])

        cw = ControlWorker(_DummyVision(), _DummyDriver(), _DummyGraph(), grind, dry_run=True, log=lambda *a, **k: None)
        self.assertIsNotNone(cw._skills_cfg(), "ControlWorker._skills_cfg() 不应为 None")
        self.assertEqual(cw._skills_mode(), "aoe_only")

        aoe_params, aoe_cfg = cw._aoe_params()
        self.assertIsNotNone(aoe_params)
        self.assertEqual(aoe_cfg.get("key"), "w")

        push_params, push_cfg = cw._melee_push_cfg()
        self.assertIsNotNone(push_params)
        self.assertEqual(push_cfg.get("key"), "e")

        # aoe_only 下即使只有 1 只怪，也必须选用群攻键 w，而不是回退到 grind.attack_key (q)
        snap = Snapshot(
            ts=100.0,
            frame_hw=(768, 1366),
            player_anchor=(400.0, 500.0),
            monsters=[_Mob(470.0, 500.0)],
        )
        choice = cw._choose_skill(snap, now=100.0)
        self.assertEqual(choice.kind, "aoe", f"aoe_only 应选 aoe，实际 {choice}")
        self.assertEqual(choice.key, "w", f"应使用 skills.aoe.key='w'，不能回退成 grind.attack_key='q'")
        self.assertNotEqual(choice.key, cfg["grind"]["attack_key"])

    def test_coexist_mode_switches_between_single_and_aoe(self):
        cfg = self._sample_cfg(mode="coexist")
        grind = RG.assemble_grind_config(cfg)
        cw = ControlWorker(_DummyVision(), _DummyDriver(), _DummyGraph(), grind, dry_run=True, log=lambda *a, **k: None)
        self.assertEqual(cw._skills_mode(), "coexist")

        snap_one = Snapshot(
            ts=100.0, frame_hw=(768, 1366), player_anchor=(400.0, 500.0),
            monsters=[_Mob(470.0, 500.0)],
        )
        ch_one = cw._choose_skill(snap_one, now=100.0)
        self.assertEqual(ch_one.kind, "single")
        self.assertEqual(ch_one.key, "q")

        snap_two = Snapshot(
            ts=101.0, frame_hw=(768, 1366), player_anchor=(400.0, 500.0),
            monsters=[_Mob(460.0, 500.0), _Mob(500.0, 500.0)],
        )
        ch_two = cw._choose_skill(snap_two, now=101.0)
        self.assertEqual(ch_two.kind, "aoe")
        self.assertEqual(ch_two.key, "w")

    def test_setdefault_preserves_explicit_grind_skills(self):
        cfg = self._sample_cfg(mode="aoe_only")
        cfg["grind"]["skills"] = {"mode": "single_only", "single": {"key": "z", "reach": 180.0, "height": 90.0}}
        grind = RG.assemble_grind_config(cfg)
        self.assertEqual(grind["skills"]["mode"], "single_only")
        self.assertEqual(grind["skills"]["single"]["key"], "z")

    def test_main_uses_assemble_grind_config(self):
        src = inspect.getsource(RG.main)
        self.assertIn("assemble_grind_config(cfg)", src)


if __name__ == "__main__":
    unittest.main()
