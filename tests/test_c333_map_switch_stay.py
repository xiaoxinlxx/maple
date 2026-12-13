"""test_c333_map_switch_stay.py —— C-333：全图打怪自动换台（本台真判 / max_stay 强换 / 公平评分）

覆盖：
  A. 上下层有怪、本台无怪 → 正常触发换台（旧实现被全屏兜底挡住）
  B. 本台持续刷怪、驻留超 `max_stay_sec` → 强制换台（松攻击/移动键 + start_path）
  C. 施法锁内不强换；本台有怪未超时 → 不换台并刷新 `_last_target_at`
  D. 评分公平性：饥饿归一化 + 反往返/最近去过惩罚，且失败退避仍生效
  E. 非阻塞：`_maybe_auto_switch` 全程纯时间戳，无 `time.sleep`（源码断言）

运行：`.venv\\Scripts\\python.exe tests/test_c333_map_switch_stay.py`
"""
from __future__ import annotations

import os
import re
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_c321_map_switch_scheduler import (      # noqa: E402
    _FakeGraph, _FakePathFSM, _Mob, _Node, _make_worker,
)


class Snap:
    """最小快照桩：world_x/y + 锚点 + 平台 + 怪物列表。"""

    def __init__(self, world_x=250.0, world_y=300.0, pid=1, mobs=None,
                 locate_ok=True):
        self.world_x = float(world_x)
        self.world_y = float(world_y)
        self.platform_id = pid
        self.map_platform_id = pid
        self.monsters = list(mobs or [])
        self.locate_ok = locate_ok
        self.player_anchor = (400, 500)
        self.frame_hw = (768, 1366)
        self.dead = False
        self.dot_norm = (0.5, 0.5)
        self.ts = time.perf_counter()


def mob_at(world_dx, world_dy=0.0, w=40, h=40):
    """构造一只位于"角色右侧 world_dx、下方 world_dy"的怪（视口坐标反推）。"""
    ax, ay = 400, 500
    cx = ax + world_dx
    cy = ay + world_dy - h / 2.0
    return _Mob(cx, cy, w, h)


class MapSwitchStayTest(unittest.TestCase):
    def setUp(self):
        self.cw, self.drv = _make_worker(mode="map", sw_cfg={"max_stay_sec": 30.0})
        self.cw.auto_switch_enabled = True
        self.cw._focus_if_needed = lambda: None

    # ---------------- A ----------------
    def test_other_floor_mobs_do_not_block_switch(self):
        """上下层有怪、本台（#1）无怪 → 应触发换台。"""
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 100.0
        # 视野里只有"下层(#2, y=180)"和"上层(#3, y=60)"的怪：#1 平面 y=300
        snap = Snap(pid=1, mobs=[mob_at(60, world_dy=-120), mob_at(-80, world_dy=-240)])
        switched = cw._maybe_auto_switch(snap, now=104.0)   # 超过 fast_leave 3s
        self.assertTrue(switched, "本台无怪时应换台")
        self.assertIsNotNone(cw.path_fsm, "应启动 PathFSM")

    def test_same_floor_mob_keeps_staying(self):
        """本台有怪（同层同高）→ 不换台，且刷新 `_last_target_at`。"""
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 100.0
        snap = Snap(pid=1, mobs=[mob_at(80, world_dy=0.0)])
        self.assertFalse(cw._maybe_auto_switch(snap, now=104.0))
        self.assertIsNone(cw.path_fsm)
        self.assertAlmostEqual(cw._last_target_at, 104.0, places=3)

    def test_unlocated_snapshot_is_neutral(self):
        """**有怪但无法归属**（locate_ok=False）→ 三态返回 None：不换台也不刷新计时。

        注：空怪物列表是硬结论（本台无怪），不受定位可用性影响 —— 见
        `test_empty_screen_switches_even_without_locate`。
        """
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 100.0
        snap = Snap(pid=1, locate_ok=False, mobs=[mob_at(60, world_dy=0.0)])
        self.assertIsNone(cw._cur_platform_has_targets(snap))
        self.assertFalse(cw._maybe_auto_switch(snap, now=120.0))
        self.assertAlmostEqual(cw._last_target_at, 100.0, places=3)

    def test_empty_screen_switches_even_without_locate(self):
        """视野里一只怪都没有 → 即使定位不可用也判定"本台无怪"，允许换台。"""
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 100.0
        snap = Snap(pid=1, locate_ok=False, mobs=[])
        self.assertFalse(cw._cur_platform_has_targets(snap))
        self.assertTrue(cw._maybe_auto_switch(snap, now=120.0))

    # ---------------- B ----------------
    def test_max_stay_forces_switch_even_with_mobs(self):
        """本台持续刷怪，但驻留 31s ≥ max_stay 30s → 强制换台并松键。"""
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 130.0          # 刚刚还有目标（非"无怪"路径）
        cw._held_dir = "right"
        cw._holding_attack = True
        snap = Snap(pid=1, mobs=[mob_at(80, world_dy=0.0)])
        switched = cw._maybe_auto_switch(snap, now=131.0)    # stay = 31s
        self.assertTrue(switched, "超 max_stay 应强制换台")
        self.assertIsNone(cw._held_dir, "应松开方向键")
        self.assertFalse(cw._holding_attack, "应松开攻击键")
        self.assertIsNotNone(cw.path_fsm)

    def test_cast_lock_blocks_forced_switch(self):
        """施法锁内（cast_until 未到）不强制换台。"""
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 130.0
        cw._chase.cast_until = 132.0        # 131 仍在施法锁内
        snap = Snap(pid=1, mobs=[mob_at(80, world_dy=0.0)])
        self.assertFalse(cw._maybe_auto_switch(snap, now=131.0))
        self.assertIsNone(cw.path_fsm)
        # 锁过期后同一帧条件即可强换
        cw._chase.cast_until = 0.0
        self.assertTrue(cw._maybe_auto_switch(snap, now=131.0))

    def test_stay_timer_resets_on_platform_change(self):
        """平台变了 → 驻留计时重算（不会把上一台的时长带过来）。"""
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        self.assertAlmostEqual(cw._stay_sec(1, 110.0), 10.0, places=3)
        cw._touch_stay(2, 111.0)
        self.assertAlmostEqual(cw._stay_sec(2, 115.0), 4.0, places=3)
        self.assertAlmostEqual(cw._stay_sec(1, 115.0), 0.0, places=3)

    # ---------------- D ----------------
    def test_scoring_normalizes_starve_and_penalizes_pingpong(self):
        """饥饿归一化 + 反往返惩罚：从 #1 来 #2、#2 又不饿 → #3（饿）应胜出。"""
        cw = self.cw
        now = 300.0
        cw._sw_last_visited_ts = {2: 295.0, 3: 100.0}   # #2 饿 5s，#3 饿 200s（封顶 30）
        cw._sw_cooldown_until = {}
        cw._sw_fail_backoff_until = {}
        cw._sw_prev_pid = 2
        cw._sw_history = [2]
        snap = Snap(pid=1, mobs=[])
        scored = cw._score_switch_candidates(1, snap, now)
        self.assertTrue(scored)
        top_pid = scored[0][1]
        self.assertEqual(top_pid, 3, f"应选饥饿的 #3，实际 {[(s[1], round(s[0], 2)) for s in scored]}")

    def test_fail_backoff_still_respected(self):
        """失败退避中的平台不被优先选中（保留 fail_backoff_sec 语义）。"""
        cw = self.cw
        now = 400.0
        cw._sw_last_visited_ts = {2: 100.0, 3: 100.0}
        cw._sw_cooldown_until = {}
        cw._sw_fail_backoff_until = {2: 410.0}
        snap = Snap(pid=1, mobs=[])
        scored = cw._score_switch_candidates(1, snap, now)
        self.assertTrue(scored)
        self.assertNotEqual(scored[0][1], 2, "退避中的平台不应排第一")

    # ---------------- E ----------------
    def test_switch_path_is_non_blocking(self):
        """源码层断言：`_maybe_auto_switch` 及其新助手内不得出现 sleep。"""
        p = os.path.join(ROOT, "src", "engine", "grind_bot.py")
        src = open(p, encoding="utf-8").read()
        for fn in ("_maybe_auto_switch", "_score_switch_candidates",
                   "_cur_platform_has_targets", "_touch_stay", "_in_cast_lock"):
            m = re.search(rf"    def {fn}\(.*?\n(?=    def )", src, re.S)
            self.assertIsNotNone(m, f"找不到 {fn}")
            body = m.group(0)
            self.assertNotIn("time.sleep", body, f"{fn} 里出现 time.sleep")
        # 运行时：整条路径耗时应该远小于 1 帧
        cw = self.cw
        cw.home_pid = 1
        cw._touch_stay(1, 100.0)
        cw._last_target_at = 100.0
        snap = Snap(pid=1, mobs=[mob_at(60, world_dy=-120)])
        t0 = time.perf_counter()
        cw._maybe_auto_switch(snap, now=105.0)
        cost_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(cost_ms, 50.0, f"单次换台判定耗时 {cost_ms:.1f}ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
