"""C-281 / D-230：`coexist` 单群共存模式的技能选择（`src/engine/skill_select.py` + `grind_bot`）。

四个必须覆盖的验收场景（对应用户要求）：
  A. 群攻与单体范围重叠区内 **≥2 只活怪** → 必选群攻；
  B. 重叠区只有 **1 只活怪** → 选单体；
  C. 持续单体（含 hold）过程中第 2 只怪进入群攻范围 → **CAST_LOCK 结束后立即切群攻**；
  D. **死亡中的怪不计入** "≥2 触发群攻" 的计数。

另外锁住 D-230 修掉的三个缺陷，防止回退：
  E. 转身即可覆盖（非 two_way 群攻的身后侧也算数）；
  F. `hold` 空窗宽限不再抢占群攻判定；
  G. 命中口径唯一（`skill_select.collect`）：屏蔽区/死亡/层级带三处同源。
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.attack_range import AttackParams                     # noqa: E402
from src.engine.combat_lock import ChaseLock                        # noqa: E402
from src.engine.skill_select import (choose_skill, collect,         # noqa: E402
                                     pool_min_targets, SkillChoice)

ANCHOR = (400.0, 500.0)          # 角色脚底中心
BAND = 70.0
FW = 1366


class Mob:
    """最小怪物桩：只有 `bbox / center / name`（+ 可选 dying / class_id）。"""

    def __init__(self, cx, cy=500, name="野狼", w=40, h=40, dying=False, class_id=0):
        self.bbox = (cx - w // 2, cy - h, w, h)     # 脚底在 cy
        self.center = (cx, cy - h // 2)
        self.name = name
        self.score = 0.9
        self.dying = dying
        self.class_id = class_id


def aoe(front=150, back=150, up=100, down=100, two_way=True, min_targets=2):
    return AttackParams(front=front, back=back, up=up, down=down,
                        two_way=two_way, min_targets=min_targets)


def single(front=200, back=40, up=100, down=100, two_way=False, min_targets=1):
    return AttackParams(front=front, back=back, up=up, down=down,
                        two_way=two_way, min_targets=min_targets)


AOE_CFG = {"key": "e", "cooldown": 0.6}


def pick(mobs, *, aoe_params=None, single_params=None, mode="coexist",
         now=100.0, aoe_cd=0.0, min_targets=2, can_turn=True, current_kind="",
         is_dead=None, in_region=None):
    return choose_skill(
        monsters=mobs, anchor=ANCHOR, facing="right", frame_w=FW, band=BAND,
        aoe_params=aoe_params, aoe_cfg=AOE_CFG,
        single_params=single_params, single_key="q",
        mode=mode, now=now, aoe_cd_until=aoe_cd, aoe_min_targets=min_targets,
        can_turn=can_turn, current_kind=current_kind,
        is_dead=is_dead, in_region=in_region)


# ---------------------------------------------------------------- A
class PriorityTwoOrMoreTest(unittest.TestCase):
    """A：重叠区 ≥2 只活怪 → 必选群攻（哪怕单体也够得着、哪怕单体更近）。"""

    def test_two_alive_in_overlap_picks_aoe(self):
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe(150), single_params=single(320))
        self.assertEqual(ch.kind, "aoe", ch.reason)
        self.assertEqual(ch.key, "e")
        self.assertGreaterEqual(ch.aoe_count, 2)

    def test_single_can_reach_but_aoe_still_wins(self):
        # 单攻 reach 320 完全覆盖、群攻只有 150：重叠区 2 只仍必须群攻
        ch = pick([Mob(430), Mob(470)], aoe_params=aoe(150), single_params=single(320))
        self.assertEqual(ch.kind, "aoe")
        self.assertEqual(ch.single_count, 2, "单体确实也命中 2 只，但不能抢占")

    def test_three_alive_when_threshold_three(self):
        ch = pick([Mob(430), Mob(470), Mob(505)],
                  aoe_params=aoe(150), single_params=single(320), min_targets=3)
        self.assertEqual(ch.kind, "aoe")
        self.assertEqual(ch.threshold, 3)
        ch2 = pick([Mob(430), Mob(470)],
                   aoe_params=aoe(150), single_params=single(320), min_targets=3)
        self.assertEqual(ch2.kind, "single", "2 只 < 阈值 3 → 单体")

    def test_threshold_cannot_go_below_two(self):
        self.assertEqual(pool_min_targets(1), 2, "配置成 1 也要抬到 2（否则退化成单体）")
        self.assertEqual(pool_min_targets(0), 2)
        self.assertEqual(pool_min_targets(None), 2)
        self.assertEqual(pool_min_targets("3"), 3)
        ch = pick([Mob(460)], aoe_params=aoe(150), single_params=single(320), min_targets=1)
        self.assertEqual(ch.kind, "single", "1 只绝不允许触发群攻")


# ---------------------------------------------------------------- B
class SingleWhenOneTest(unittest.TestCase):
    """B：重叠区只有 1 只 → 选单体。"""

    def test_one_alive_picks_single(self):
        ch = pick([Mob(460)], aoe_params=aoe(150), single_params=single(320))
        self.assertEqual(ch.kind, "single", ch.reason)
        self.assertEqual(ch.key, "q")

    def test_aoe_in_cooldown_falls_back_to_single(self):
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe(150), single_params=single(320),
                  now=100.0, aoe_cd=100.5)
        self.assertEqual(ch.kind, "single", "群攻冷却中且单体可用 → 单体")
        self.assertFalse(ch.aoe_ready)

    def test_nothing_in_range_returns_none(self):
        ch = pick([Mob(900)], aoe_params=aoe(150), single_params=single(320))
        self.assertEqual(ch.kind, "none", ch.reason)
        self.assertEqual(ch.single_count, 0)


# ---------------------------------------------------------------- C
class CastLockSwitchTest(unittest.TestCase):
    """C：单体施法中第 2 只怪进入群攻范围 → CAST_LOCK 结束后立即切群攻。"""

    def test_defer_while_single_cast_locked_then_switch(self):
        aoe_p, sin_p = aoe(150), single(320)
        lock = ChaseLock(cast_ms=220.0)

        # tick1：只有 1 只 → 单体，并开施法锁
        t1 = 200.0
        ch1 = pick([Mob(460)], aoe_params=aoe_p, single_params=sin_p, now=t1)
        self.assertEqual(ch1.kind, "single")
        lock.note_attack(t1)

        # tick2（+50ms，锁内）：第 2 只走进来 → defer，不许半途换键
        t2 = t1 + 0.05
        ch2 = pick([Mob(460), Mob(500)], aoe_params=aoe_p, single_params=sin_p,
                   now=t2, can_turn=(t2 >= lock.cast_until),
                   current_kind="single")
        self.assertEqual(ch2.kind, "defer", ch2.reason)
        self.assertEqual(ch2.key, "", "defer 不允许带技能键（带了就会被按出去）")
        self.assertEqual(ch2.aoe_count, 2, "计数要能看见 2 只，便于核对")

        # tick3（锁结束后）：立刻切群攻
        t3 = lock.cast_until + 0.001
        ch3 = pick([Mob(460), Mob(500)], aoe_params=aoe_p, single_params=sin_p,
                   now=t3, can_turn=(t3 >= lock.cast_until),
                   current_kind="single")
        self.assertEqual(ch3.kind, "aoe", ch3.reason)
        self.assertIsNotNone(ch3.target)

    def test_single_to_aoe_switches_immediately_when_no_cast(self):
        aoe_p, sin_p = aoe(150), single(320)
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe_p, single_params=sin_p,
                  now=300.0, can_turn=True, current_kind="single")
        self.assertEqual(ch.kind, "aoe", "没有施法锁时不需要等")


# ---------------------------------------------------------------- D
class DyingExcludedTest(unittest.TestCase):
    """D：死亡中的怪不计入 ≥2 的计数。"""

    def test_dying_class_name_not_counted(self):
        ch = pick([Mob(460), Mob(500, name="野狼_dying")],
                  aoe_params=aoe(150), single_params=single(320),
                  is_dead=lambda m: "dying" in m.name)
        self.assertEqual(ch.aoe_count, 1, "死怪被 -dying 名为死，只剩 1 只")
        self.assertEqual(ch.kind, "single", "1 只活怪 → 单体，不许拿尸体凑数")

    def test_dying_flag_not_counted(self):
        ch = pick([Mob(460), Mob(500, dying=True)],
                  aoe_params=aoe(150), single_params=single(320),
                  is_dead=lambda m: bool(getattr(m, "dying", False)))
        self.assertEqual(ch.kind, "single")
        self.assertEqual(ch.aoe_count, 1)

    def test_two_dying_and_two_alive(self):
        mobs = [Mob(430), Mob(470),
                Mob(440, dying=True), Mob(480, dying=True)]
        ch = pick(mobs, aoe_params=aoe(150), single_params=single(320),
                  is_dead=lambda m: bool(getattr(m, "dying", False)))
        self.assertEqual(ch.aoe_count, 2)
        self.assertEqual(ch.kind, "aoe", "活怪 2 只仍要放群攻")

    def test_one_alive_one_dying_does_not_trigger_aoe(self):
        ch = pick([Mob(460), Mob(480, dying=True)],
                  aoe_params=aoe(150), single_params=single(320),
                  is_dead=lambda m: bool(getattr(m, "dying", False)))
        self.assertEqual(ch.kind, "single", "1 活 + 1 死 不许触发群攻")


# ---------------------------------------------------------------- E
class TurnToCoverTest(unittest.TestCase):
    """E：非 two_way 群攻时，"转身即可覆盖"也要算进群攻范围。"""

    def test_rear_two_alive_turns_and_casts_aoe(self):
        # back=0 → 群攻盒严格朝前（400..550）；身后的 250..400 只能靠转身覆盖
        ch = pick([Mob(340), Mob(300)], aoe_params=aoe(150, back=0, two_way=False),
                  single_params=single(200), can_turn=True)
        self.assertEqual(ch.kind, "aoe", ch.reason)
        self.assertEqual(ch.turn, "left", "怪在身后 → 必须先转身")
        self.assertGreaterEqual(ch.rear_aoe_count, 2)
        self.assertEqual(ch.aoe_count, 0, "当前朝向的群攻盒里 0 只")

    def test_rear_two_alive_but_cast_locked_defers(self):
        ch = pick([Mob(340), Mob(300)], aoe_params=aoe(150, back=0, two_way=False),
                  single_params=single(200), can_turn=False)
        self.assertEqual(ch.kind, "defer", ch.reason)

    def test_two_way_aoe_has_no_rear_box(self):
        ch = pick([Mob(340), Mob(300)], aoe_params=aoe(150, two_way=True),
                  single_params=single(200))
        self.assertEqual(ch.rear_aoe_count, 0)
        self.assertEqual(ch.kind, "aoe", "two_way 本来就双向，直接打")
        self.assertIsNone(ch.turn)

    def test_rear_single_still_works_when_aoe_short(self):
        ch = pick([Mob(340)], aoe_params=aoe(150, back=0, two_way=False),
                  single_params=single(200))
        self.assertEqual(ch.kind, "rear_single", ch.reason)
        self.assertEqual(ch.turn, "left")


# ---------------------------------------------------------------- F/G
class UnifiedCountTest(unittest.TestCase):
    """F：命中口径唯一（屏蔽区 / 层级带 / 盒相交）。"""

    def test_masked_monster_not_counted(self):
        def in_region(bbox):
            return bbox[0] < 100        # 假装左侧是 UI 面板
        ch = pick([Mob(460), Mob(60)], aoe_params=aoe(200), single_params=single(320),
                  in_region=in_region)
        self.assertEqual(ch.aoe_count, 1, "屏蔽区里的框不许计数")
        self.assertEqual(ch.kind, "single")

    def test_other_level_not_counted(self):
        # 脚底差 200px > band 70 → 上下层怪不计入
        ch = pick([Mob(460), Mob(500, cy=500 - 200)],
                  aoe_params=aoe(150), single_params=single(320))
        self.assertEqual(ch.aoe_count, 1, "跨层怪不计入（同一层才算）")
        self.assertEqual(ch.kind, "single")

    def test_edge_touch_is_not_a_hit(self):
        # 群攻盒 right=550（400+150）；怪框正好贴边（ox=0）不算相交
        box, hits = collect([Mob(571, w=40)], ANCHOR, "right", aoe(150), FW, BAND, 500.0)
        self.assertEqual(box[2], 550.0)
        self.assertEqual(len(hits), 0, "贴边不算命中（与 targets_in_box 同口径）")

    def test_counts_are_observable(self):
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe(150), single_params=single(320),
                  min_targets=3)
        c = ch.counts()
        for k in ("aoe_hits", "single_hits", "aoe_threshold", "skill_kind", "aoe_ready"):
            self.assertIn(k, c)
        self.assertEqual(c["aoe_hits"], 2)
        self.assertEqual(c["aoe_threshold"], 3)
        self.assertEqual(c["skill_kind"], "single")


# ---------------------------------------------------------------- H
class ModeTest(unittest.TestCase):
    def test_single_only_never_aoe(self):
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe(150), single_params=single(320),
                  mode="single_only")
        self.assertEqual(ch.kind, "single")

    def test_aoe_only_prefers_aoe_when_threshold_met(self):
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe(150), single_params=single(320),
                  mode="aoe_only")
        self.assertEqual(ch.kind, "aoe")

    def test_illegal_mode_falls_back_to_coexist(self):
        ch = pick([Mob(460), Mob(500)], aoe_params=aoe(150), single_params=single(320),
                  mode="weird")
        self.assertEqual(ch.kind, "aoe")


# ---------------------------------------------------------------- I
def _worker(skills, *, cast_until=0.0, filter_names=(), filter_ids=(),
            monster_regions=(), aoe_cd=0.0):
    """`ControlWorker.__new__` 桩：只装 `_choose_skill` 需要的东西，不连窗口/驱动。"""
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "w", "level_band_px": 70, "job": "ice_lightning",
             "skills": skills}
    w.job = "ice_lightning"
    w.facing = "right"
    w.dbg = {}
    w.attack_params = single(320, back=40, two_way=True)
    w._active_attack_key = "q"
    w._active_skill_params = None
    w._active_skill_kind = "single"
    w._held_attack_key = None
    w._holding_attack = False
    w._aoe_cd_until = aoe_cd
    w._filter_class_names = list(filter_names)
    w._filter_class_ids = tuple(filter_ids)
    w._monster_regions = tuple(monster_regions)
    w._chase = ChaseLock(cast_ms=220.0)
    if cast_until > 0.0:
        w._chase.cast_until = float(cast_until)
    return w


SKILLS = {"mode": "coexist",
          "aoe": {"key": "e", "reach": 150, "height": 100, "aoe": True,
                  "cooldown": 0.6, "min_targets": 2},
          "single": {"key": "q", "reach": 320, "height": 100, "aoe": True,
                     "cooldown": 0.65, "min_targets": 1}}


class WorkerWiringTest(unittest.TestCase):
    """I：`ControlWorker._choose_skill` 真的把上下文喂进了纯选择器。"""

    def test_worker_picks_aoe_and_exposes_counts(self):
        w = _worker(SKILLS)
        w._choose_skill(_Snap([Mob(460), Mob(500)]), 100.0)
        self.assertEqual(w.dbg["skill_kind"], "aoe")
        self.assertEqual(w.dbg["aoe_hits"], 2)
        self.assertEqual(w.dbg["aoe_threshold"], 2)
        self.assertIsNotNone(w._last_choice)

    def test_dead_class_name_prefix_is_excluded(self):
        w = _worker(SKILLS, filter_names=("mob_wolf_dying",))
        mobs = [Mob(460), Mob(500, name="mob_wolf_dying")]
        ch = w._choose_skill(_Snap(mobs), 100.0)
        self.assertEqual(ch.aoe_count, 1, "死怪不被计入 ≥2")
        self.assertEqual(ch.kind, "single")

    def test_dead_by_flag_or_class_id_is_excluded(self):
        w = _worker(SKILLS, filter_ids=(7,))
        mobs = [Mob(460), Mob(500, dying=True), Mob(480, class_id=7)]
        ch = w._choose_skill(_Snap(mobs), 100.0)
        self.assertEqual(ch.aoe_count, 1, "dying 标记 + class_id 黑名单都要挡")
        self.assertTrue(w._is_dead_mob(mobs[1]))
        self.assertTrue(w._is_dead_mob(mobs[2]))

    def test_monster_ui_region_is_excluded(self):
        w = _worker(SKILLS, monster_regions=[(0, 0, 200, 200)])
        ch = w._choose_skill(_Snap([Mob(460), Mob(100, cy=100)]), 100.0)
        self.assertEqual(ch.aoe_count, 1, "小地图面板里的框不计入")
        self.assertEqual(ch.kind, "single")

    def test_cast_lock_defers_single_to_aoe(self):
        w = _worker(SKILLS, cast_until=100.2)
        ch = w._choose_skill(_Snap([Mob(460), Mob(500)]), 100.0)
        self.assertEqual(ch.kind, "defer", ch.reason)
        self.assertTrue(w._cast_locked(100.0))
        self.assertFalse(w._cast_locked(100.3))

    def test_aoe_min_targets_precedence(self):
        w = _worker({**SKILLS, "aoe_min_targets": 4})
        self.assertEqual(w._aoe_min_targets(), 4)
        w2 = _worker(SKILLS)
        self.assertEqual(w2._aoe_min_targets(), 2)
        w3 = _worker({**SKILLS, "aoe": {**SKILLS["aoe"], "min_targets": 1}})
        self.assertEqual(w3._aoe_min_targets(), 2, "配置成 1 也要抬到 2")
        w4 = _worker(SKILLS)
        w4.cfg["combat"] = {"aoe_min_targets": 3}
        self.assertEqual(w4._aoe_min_targets(), 3)

    def test_apply_skill_records_kind(self):
        w = _worker(SKILLS)
        w._release_attack = lambda: None
        w._apply_skill("e", aoe(150), "aoe")
        self.assertEqual(w._active_skill_kind, "aoe")
        self.assertEqual(w._active_attack_key, "e")


class _Snap:
    def __init__(self, mobs, anchor=ANCHOR):
        self.monsters = mobs
        self.player_anchor = anchor
        self.frame_hw = (768, 1366)
        self.ts = 0.0


class SourceGuardTest(unittest.TestCase):
    """J：源码级防回退（D-230 三个缺陷各锁一条）。"""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8") as fh:
            cls.src = fh.read()

    def test_tick_uses_selector(self):
        self.assertIn("_ch0 = self._choose_skill(snap, now)", self.src,
                      "主判定必须走统一选择器，不许再自己 if/else 一套")

    def test_grace_branch_consults_selector(self):
        self.assertIn("_can_act = bool(_ch_g is not None and _ch_g.is_attack)", self.src,
                      "空窗宽限必须让位给'有目标可打'（否则 群攻 永远等不到评估）")
        idx = self.src.index("# C-244：**空窗宽限**")
        seg = self.src[idx:idx + 3000]
        self.assertIn("self._choose_skill(snap, now)", seg,
                      "宽限分支内部就要跑一次选择（缺陷②的修法）")

    def test_grace_returns_only_when_no_target(self):
        idx = self.src.index("# C-244：**空窗宽限**")
        seg = self.src[idx:idx + 3000]
        i = seg.index("_can_act = bool(")
        j = seg.index("if _can_act:", i)
        k = seg.index("else:", j)
        r = seg.index("return", k)
        self.assertLess(j, k, "先判 _can_act 再分叉")
        self.assertLess(k, r, "宽限的 return 必须落在'没有目标可打'的分支里")

    def test_maybe_aoe_attack_uses_shared_collect(self):
        self.assertIn("box, cand = collect_hits(snap.monsters, snap.player_anchor, self.facing",
                      self.src, "老入口 `_maybe_aoe_attack` 也要用同一套命中口径")

    def test_dead_and_region_are_wired(self):
        self.assertIn("is_dead=self._is_dead_mob", self.src)
        self.assertIn("in_region=self._monster_in_ui", self.src)
        self.assertIn("current_kind=str(getattr(self, \"_active_skill_kind\", \"\") or \"\")",
                      self.src)

    def test_skill_select_module_is_pure(self):
        with open(os.path.join(ROOT, "src", "engine", "skill_select.py"), encoding="utf-8") as fh:
            mod = fh.read()
        for bad in ("time.sleep", "import time", "perf_counter", "cv2.", "open("):
            self.assertNotIn(bad, mod, f"选择器必须纯逻辑（不许 {bad}）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
