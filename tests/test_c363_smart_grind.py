"""C-363：智能刷怪效率 4 项升级离线单元测试。

覆盖：
  A. 1D 扫描线黄金重心偏置（<0.5ms，左右游走留缓冲）+ `aoe_only` 聚怪走位合打
  B. 落点预演瞬移（低于 trigger_dist 但能明显多打怪即瞬移）+ 悬崖护栏 + 新鲜视觉关键帧提前解锁
  C. L3 宽屏视野提前折返（半侧空场全入镜且无怪 → 提前掉头，有怪或窄台不误折返）
  D. L4 在线出怪热力滑窗（MobHeatmap 过期淘汰 + 扫描线黄金蹲点 + 巡逻待机回蹲点）
"""
from __future__ import annotations

import inspect
import os
import time
import unittest
from types import SimpleNamespace

from src.engine.attack_range import AttackParams
from src.engine.grind_bot import ControlWorker, Snapshot
from src.engine.skill_select import MobHeatmap, find_best_aoe_stand_x


def _mob(cx: float, cy: float = 400.0, w: float = 40.0, h: float = 40.0, name: str = "mob"):
    return SimpleNamespace(
        bbox=(cx - w / 2.0, cy - h, w, h),
        center=(cx, cy - h / 2.0),
        name=name,
        dying=False,
        cls_id=0,
    )


class _Node:
    def __init__(self, nid: int, x_min: float, x_max: float, y: float = 400.0):
        self.id = int(nid)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)
        self.length = float(x_max - x_min)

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


class _FakeDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k, ms))


class _FakeHuman:
    def reaction(self):
        return 0.0

    def turn_gap(self):
        return 0.0

    def cd_extra(self):
        return 0.0

    def next_fidget_pause(self):
        return 0.0

    def dwell(self, *_a, **_k):
        return 0.06

    def attack_interval(self, base: float = 0.65, *_a, **_k):
        return float(base)


class _DummyVision:
    last_move_cmd_at: float = 0.0

    def snapshot(self):
        return Snapshot(ts=time.perf_counter())


def _make_worker(*, cfg_extra=None, nodes=None, home_pid=1, facing="right") -> ControlWorker:
    nodes = nodes or [_Node(1, 0.0, 1800.0)]
    cfg = {
        "attack_key": "q",
        "attack_mode": "tap",
        "attack_interval_sec": 0.4,
        "jump_key": "alt",
        "level_band_px": 70.0,
        "approach_ratio": 3.2,
        "snapshot_stale_sec": 0.75,
        "fence_margin_px": 70,
        "fence_release_extra_px": 70,
        "custom_fence_bounds": {},
        "patrol_range_mode": "platform",
        "focus_click_mode": "off",
        "job": "ice_lightning",
        "teleport_enabled": True,
        "teleport_key": "x",
        "teleport_trigger_dist": 260.0,
        "teleport_cooldown_sec": 0.55,
        "teleport_settle_sec": 0.39,
        "physics": {"teleport_distance": 180.0},
        "potions": {"enabled": False},
        "skills": {
            "mode": "aoe_only",
            "single": {"key": "q", "front": 160, "back": 10, "up": 100, "down": 100, "two_way": False, "min_targets": 1},
            "aoe": {"key": "w", "front": 150, "back": 150, "up": 100, "down": 100, "two_way": True, "min_targets": 2, "cooldown": 0.6},
        },
        "smart_grind": {
            "center_bias_enabled": True,
            "center_bias": 0.85,
            "aoe_only_reposition": True,
            "aoe_reposition_max_dx": 240.0,
            "teleport_preview_enabled": True,
            "teleport_preview_min_gain": 1,
            "teleport_fresh_unlock": True,
            "teleport_max_settle_sec": 0.40,
            "widescreen_turnback_enabled": True,
            "widescreen_edge_pad_px": 45.0,
            "widescreen_turnback_cd_sec": 1.2,
            "heatmap_camp_enabled": True,
            "heatmap_window_sec": 240.0,
            "heatmap_grid_px": 40.0,
            "heatmap_min_samples": 3,
            "heatmap_camp_prob": 1.0,
        },
    }
    if cfg_extra:
        cfg.update(cfg_extra)
    w = ControlWorker(_DummyVision(), _FakeDriver(), _Graph(nodes), cfg, dry_run=False, log=lambda _msg: None)
    w.human = _FakeHuman()
    w.home_pid = home_pid
    w.facing = facing
    w._world_fn = None
    w._focus_if_needed = lambda: None
    w._move_ready_at = 0.0
    w._dwell_until = 0.0
    w._jump_at = 1e9
    return w


class TestCenterBiasedSweepLine(unittest.TestCase):
    """A. 1D 扫描线黄金重心偏置 + aoe_only 聚怪合打。"""

    def test_a1_center_bias_leaves_wander_buffer_and_under_half_ms(self):
        # 区间 [470, 650] 覆盖 500, 560, 620 三怪；无偏置贴边 470（若 620 右移 5px 就脱靶），
        # center_bias=0.85 向黄金重心 560 偏置 → 落到 ~546.5，留足左右余量。
        mobs = [_mob(200), _mob(500), _mob(560), _mob(620)]
        aoe = AttackParams(front=150, back=150, up=100, down=100, two_way=True, min_targets=2)
        edge = find_best_aoe_stand_x(mobs, aoe, anchor_x=100.0, anchor_y=400.0, center_bias=0.0)
        gold = find_best_aoe_stand_x(mobs, aoe, anchor_x=100.0, anchor_y=400.0, center_bias=0.85)
        self.assertIsNotNone(edge)
        self.assertIsNotNone(gold)
        self.assertAlmostEqual(edge[0], 470.0, places=2)
        self.assertGreater(gold[0], 530.0)
        self.assertLess(gold[0], 575.0)
        self.assertEqual(gold[2], 3)

        t0 = time.perf_counter()
        for _ in range(50):
            find_best_aoe_stand_x(mobs, aoe, anchor_x=100.0, anchor_y=400.0, center_bias=0.85)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        self.assertLess(avg_ms, 0.5, f"黄金重心扫描线单次超 0.5ms：{avg_ms:.3f}ms")

    def test_a2_aoe_only_repositions_to_golden_center_before_casting(self):
        # aoe_only：角色在 ax=360，怪 480 在射程内（1只），560/620 在右；
        # 关闭瞬移时，应走位到黄金重心位（approach_for_aoe）合打 3 只而不是原地只炸 1 只。
        w = _make_worker()
        w.cfg["teleport_enabled"] = False
        now = time.perf_counter()
        snap = Snapshot(
            ts=now, yolo_ts=now, world_x=600.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.5, 0.5), frame_hw=(768, 1366),
            player_anchor=(360.0, 400.0),
            platform_bounds=(100, 1200, "map"),
            monsters=[_mob(480), _mob(560), _mob(620)],
        )
        w._tick(snap)
        self.assertEqual(w.dbg.get("skill_used"), "approach_for_aoe")
        self.assertEqual(w.dbg.get("aoe_stand_hits"), 3)
        self.assertGreater(w.dbg.get("aoe_stand_x", 0.0), 470.0)
        self.assertEqual(w._held_dir, "right")


class TestPreviewTeleportAndFreshUnlock(unittest.TestCase):
    """B. 落点预演瞬移 + 悬崖护栏 + 新鲜视觉关键帧提前解锁。"""

    def test_b1_preview_teleport_fires_below_trigger_dist_when_gain_is_clear(self):
        # 距离目标仅 160px < teleport_trigger_dist(260)，但右侧落点 (ax+180) 能一次覆盖 3 怪（原地仅 0/1）
        w = _make_worker()
        now = time.perf_counter()
        snap = Snapshot(
            ts=now, yolo_ts=now, world_x=700.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.5, 0.5), frame_hw=(768, 1366),
            player_anchor=(400.0, 400.0),
            monsters=[_mob(560), _mob(600), _mob(640)],
        )
        ok = w._maybe_teleport(160.0, snap, "right")
        self.assertTrue(ok)
        self.assertTrue(w.dbg.get("teleport", {}).get("preview"))
        self.assertLessEqual(w._tp_settle_until - time.perf_counter(), 0.40 + 0.02)

    def test_b2_cliff_guardrail_blocks_preview_teleport_near_edge(self):
        # 平台 [0, 1800] 安全区上限 1730，当前 wx=1650，往右 180 落到 1830 出崖 → 即使能打 3 怪也绝不瞬移
        w = _make_worker()
        now = time.perf_counter()
        snap = Snapshot(
            ts=now, yolo_ts=now, world_x=1650.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.9, 0.5), frame_hw=(768, 1366),
            player_anchor=(1050.0, 400.0),
            monsters=[_mob(1210), _mob(1240), _mob(1270)],
        )
        self.assertFalse(w._maybe_teleport(160.0, snap, "right"))
        self.assertFalse(w._maybe_preview_teleport(snap, now, cur_aoe_count=0))
        self.assertEqual(w._tp_total, 0)

    def test_b3_fresh_keyframe_with_world_shift_unlocks_early_no_sleep(self):
        # 新鲜关键帧解锁：旧帧/未位移帧/补帧不解锁；收到新 yolo_ts 且 world_x 前进 → 立即解锁并出手
        self.assertNotIn("time.sleep", inspect.getsource(ControlWorker._maybe_teleport))
        self.assertNotIn("time.sleep", inspect.getsource(ControlWorker._update_tp_settle))
        self.assertNotIn("time.sleep", inspect.getsource(ControlWorker._maybe_preview_teleport))

        w = _make_worker()
        t0 = time.perf_counter()
        snap0 = Snapshot(
            ts=t0, yolo_ts=t0, world_x=600.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.5, 0.5), frame_hw=(768, 1366),
            player_anchor=(400.0, 400.0),
            monsters=[_mob(600), _mob(630)],
        )
        self.assertTrue(w._maybe_teleport(180.0, snap0, "right"))
        # 人为把触发时刻前推 90ms（绕过 60ms 最小护窗），模拟实际异步帧到达
        w._tp_sent_at = time.perf_counter() - 0.09
        sent_at = w._tp_sent_at
        w._tp_sent_yolo_ts = sent_at - 0.02

        # 1) 补帧（yolo_ts 未更新、world_x 还没动）→ 继续锁定
        stale_snap = Snapshot(
            ts=sent_at + 0.04, yolo_ts=w._tp_sent_yolo_ts, filled_count=2,
            world_x=605.0, world_y=400.0, platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.5, 0.5), frame_hw=(768, 1366), player_anchor=(400.0, 400.0),
        )
        self.assertTrue(w._update_tp_settle(stale_snap, time.perf_counter()))
        self.assertGreater(w._tp_settle_until, 0.0)

        # 2) 新鲜 YOLO 关键帧到达且 world_x 推进 165px → 立即解锁，同时 _tick 当拍立刻施放 AOE
        fresh_snap = Snapshot(
            ts=time.perf_counter(), yolo_ts=time.perf_counter(), filled_count=0,
            world_x=765.0, world_y=400.0, platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.55, 0.5), frame_hw=(768, 1366),
            player_anchor=(565.0, 400.0),
            platform_bounds=(100, 1250, "map"),
            monsters=[_mob(610), _mob(640)],
        )
        w._tick(fresh_snap)
        self.assertEqual(w._tp_settle_until, 0.0)
        self.assertIn("tp_unlock_ms", w.dbg)
        self.assertTrue(str(w.dbg.get("skill_used", "")).startswith("aoe("))


class TestWidescreenTurnback(unittest.TestCase):
    """C. L3 宽屏视野提前折返。"""

    def test_c1_turns_back_early_when_right_half_visible_and_empty(self):
        # 平台 [0, 1800] 安全 [70, 1730]，当前 wx=1150, px=683, frame_w=1366 → vis=[512, 1788]
        # 右尽头 1730 全落视野且同台无怪，左侧仍有未见区 [70, 512] → 提前折返向左
        w = _make_worker()
        w._patrol_target_norm = 0.92
        w._move_ready_at = 0.0
        w._dwell_until = 0.0
        snap = Snapshot(
            ts=time.perf_counter(), world_x=1150.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.64, 0.5), frame_hw=(768, 1366),
            player_anchor=(683.0, 400.0),
            platform_bounds=(50, 1280, "map"),
            monsters=[],
        )
        w._patrol_step(snap)
        self.assertEqual(w.dbg.get("l3_turnback_dir"), "left")
        self.assertEqual(w._held_dir, "left")
        self.assertLess(w._patrol_target_norm, 0.5)

    def test_c2_no_turnback_when_platform_fits_whole_screen_or_has_mobs(self):
        w = _make_worker(nodes=[_Node(1, 300.0, 1000.0)])  # 安全 [370, 930]，全平台尽在 1366 屏内
        w._patrol_target_norm = 0.92
        snap = Snapshot(
            ts=time.perf_counter(), world_x=600.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.5, 0.5), frame_hw=(768, 1366),
            player_anchor=(683.0, 400.0),
            platform_bounds=(200, 1000, "map"),
            monsters=[],
        )
        w._patrol_step(snap)
        self.assertNotIn("l3_turnback_dir", w.dbg)


class TestHeatmapCamping(unittest.TestCase):
    """D. L4 热力扫描线黄金蹲点与过期点淘汰。"""

    def test_d1_heatmap_picks_hot_zone_and_evicts_expired_points(self):
        hm = MobHeatmap(window_sec=60.0, grid_px=40.0, sample_interval_sec=0.5, min_samples=3)
        aoe = AttackParams(front=150, back=150, up=100, down=100, two_way=True, min_targets=2)
        # t=10..12s：热区在 600..660（高频），冷点在 1200（1次）
        for t, xs in ((10.0, [610, 640, 650]), (11.0, [605, 645, 1200]), (12.0, [620, 660])):
            hm.record(1, xs, t)
        camp1 = hm.golden_camp_x(1, aoe, now=12.5, anchor_x=900.0, x_min=70.0, x_max=1730.0)
        self.assertIsNotNone(camp1)
        self.assertTrue(500.0 <= camp1[0] <= 760.0, f"旧热区蹲点偏移异常：{camp1}")

        # 推进到 t=80s（60s 窗口外，旧热区全过期淘汰），新热区转移到 1120..1220
        for t, xs in ((78.0, [1120, 1160]), (79.0, [1180, 1210]), (80.0, [1150, 1200])):
            hm.record(1, xs, t)
        camp2 = hm.golden_camp_x(1, aoe, now=80.5, anchor_x=400.0, x_min=70.0, x_max=1730.0)
        self.assertIsNotNone(camp2)
        self.assertTrue(1020.0 <= camp2[0] <= 1300.0, f"过期未淘汰，未纠偏到新热区：{camp2}")

    def test_d2_patrol_step_prefers_heatmap_golden_camp(self):
        w = _make_worker()
        hm = w._ensure_heatmap()
        now = time.perf_counter()
        # 在平台 #1 [70, 1730] 记录高频出怪热区 wx≈500（当前人在 wx=1100，屏幕 px=683）
        hm.record(1, [480.0, 500.0, 520.0, 510.0], now - 2.0, force=True)
        w._patrol_target_norm = None
        snap = Snapshot(
            ts=now, world_x=1100.0, world_y=400.0,
            platform_id=1, map_platform_id=1, locate_ok=True,
            dot_norm=(0.6, 0.5), frame_hw=(768, 1366),
            player_anchor=(683.0, 400.0),
            platform_bounds=(100, 1266, "map"),
            monsters=[],
        )
        w._patrol_step(snap)
        self.assertIn("heatmap_camp_x", w.dbg)
        self.assertTrue(400.0 <= w.dbg["heatmap_camp_x"] <= 600.0)
        self.assertLess(w._patrol_target_norm, 0.35, f"未优先返回热力蹲点：{w._patrol_target_norm}")


if __name__ == "__main__":
    unittest.main()
