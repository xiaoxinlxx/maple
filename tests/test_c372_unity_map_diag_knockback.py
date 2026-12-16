"""tests/test_c372_unity_map_diag_knockback.py - C-372 地图源/防穿透/斜跳/击飞恢复单测

覆盖三组行为（全离线）：
  A. offline_maps.load_map_dict() 优先返回 retro_unity 缓存（不被 BeiDou WZ 覆盖），101000000 恢复零偏置；
  B. _tick_jump _micro_key 不穿透进 Step 1、ALIGN 双确认防单帧帽子噪音翻案、WALK→ALIGN 回正重抓纯垂直；
  C. 怪物碰撞击飞全闭环：移动中反向击飞识别、击飞未落地等待、按距离分流抢抓、HOLD 爬升中被撞落绳秒级恢复。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.vision.offline_maps import load_map_dict, write_single_entry


class _RecDrv:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", str(k)))

    def key_up(self, k):
        self.events.append(("up", str(k)))

    def press_key(self, k, ms=60):
        self.events.append(("press", str(k), ms))

    def downs(self):
        return [e[1] for e in self.events if e[0] == "down"]

    def ups(self):
        return [e[1] for e in self.events if e[0] == "up"]


class _Node:
    def __init__(self, nid, x_min, x_max, y=-216.0):
        self.id = int(nid)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)

    def surface_y_at(self, _x):
        return self.y


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}


def _make_session(
    *,
    wx=700.0,
    wy=-216.0,
    rope_world_x=700.0,
    plat_min=100.0,
    plat_max=1200.0,
):
    drv = _RecDrv()
    g = _Graph([_Node(1, plat_min, plat_max, y=wy)])
    cur_w = [float(wx), float(wy)]
    rc = SimpleNamespace(
        drv=drv,
        jump_key="alt",
        graph=g,
        world_fn=lambda: (cur_w[0], cur_w[1]),
        platform_of=lambda _w: 1,
        hint_dir=None,
        sensor=None,
    )
    logs = []
    sess = ClimbSession(rc, ClimbCfg(), log=logs.append)
    sess.rope_x_bias = 0.0
    sess.start(rope_world_x, top_y=wy - 240.0, bottom_y=wy)
    sess.st.start_platform = 1
    sess._world = lambda: (cur_w[0], cur_w[1])
    sess._sense = lambda _now: (None, None, (cur_w[0], cur_w[1]))
    sess._dropped_layer = lambda: False
    sess._rope_above = lambda *_a, **_k: None
    return sess, drv, logs, cur_w


class TestC372MapPriorityAndConfig(unittest.TestCase):
    """A. 地图源优先加载怀旧服 retro_unity 缓存 + 101000000 恢复零偏置。"""

    def test_a1_retro_unity_cache_beats_beidou_wz_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            single_dir = os.path.join(tmp, "maps")
            agg_path = os.path.join(tmp, "maps_offline.json")
            # 写入 retro_unity 怀旧服分图
            write_single_entry(
                101000000,
                {"id": 101000000, "_source": "retro_unity", "footholds": [{"id": 1}], "miniMap": {"canvasWidth": 174, "canvasHeight": 310}},
                single_dir,
                source="retro_unity",
            )
            # 传入一个假 WZ 客户端目录；若还走 allow_wz 优先，则会先构造/读不到报错，但应直接命中 single retro_unity
            fake_wz = os.path.join(tmp, "FakeBeiDou")
            os.makedirs(os.path.join(fake_wz, "Data", "Map"), exist_ok=True)
            data, src = load_map_dict(
                101000000,
                client_roots=[fake_wz],
                offline_path=agg_path,
                allow_wz=True,
                allow_unity=False,
                single_dir=single_dir,
            )
            self.assertEqual(data["_source"], "retro_unity")
            self.assertEqual(data["miniMap"]["canvasWidth"], 174)
            self.assertTrue(src.startswith("single:"), src)

    def test_a2_config_101000000_x_offset_zero_and_211040000_kept(self):
        with open(os.path.join(ROOT, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cal = cfg["minimap_calibration"]
        self.assertEqual(float(cal["101000000"]["x_offset"]), -7.5)
        self.assertEqual(float(cal["101000000"]["y_offset"]), 0.0)
        self.assertEqual(float(cal["211040000"]["x_offset"]), -35.7)
        self.assertIs(bool(cfg["grind"]["potions"]["enabled"]), False)


class TestC372JumpBleedNoiseAndVerticalRetry(unittest.TestCase):
    """B. _micro_key 不穿透、噪音帽子不翻案、WALK→ALIGN 回正重抓走纯垂直。"""

    def test_b1_micro_key_never_bleeds_into_up_or_diagonal_before_release(self):
        sess, drv, logs, _cur_w = _make_session(wx=700.0, rope_world_x=700.0)
        now = 100.0
        sess._goto("JUMP", now)
        sess._grab_retry = 0
        sess._jump_world_resid = 14.0
        sess._jump_screen_diff = None
        # settle 期间返回 +22px 屏幕差触发 _micro_key="right"
        sess._sense = lambda _n: ((700.0, 400.0), SimpleNamespace(x=722.0), (700.0, -216.0))
        sess._tick_jump(now + 0.20)
        self.assertEqual(sess._micro_key, "right")
        self.assertNotIn("up", drv.downs(), "微修正按下瞬间绝不能按 UP")

        # 微修正按住期间推进多帧：绝不穿透进 Step 1 按 UP
        sess._tick_jump(now + 0.24)
        self.assertNotIn("up", drv.downs(), f"微修正未松开前绝不能穿透进 Step 1：{drv.events}")
        self.assertIsNone(sess._pending_air_key)

        # 微修正到点松开 → _micro_key 清零且不立刻按 UP
        t_rel = sess._micro_until + 0.002
        sess._tick_jump(t_rel)
        self.assertIsNone(sess._micro_key)
        self.assertIn("right", drv.ups())
        self.assertNotIn("up", drv.downs())

        # 等待停稳窗口后按 UP，且走纯垂直（不叠加同向斜跳）
        sess._tick_jump(sess._up_at + 0.005)
        self.assertIn("up", drv.downs())
        self.assertIsNone(sess._pending_air_key)

    def test_b2_aligned_world_and_screen_ignores_hat_spike(self):
        sess, _drv, logs, _cur_w = _make_session(wx=703.0, rope_world_x=700.0)
        now = 200.0
        sess._goto("JUMP", now)
        sess._settle_done = True
        sess._settle_started_at = now - 1.0
        sess._grab_retry = 0
        sess._jump_world_resid = -3.0
        sess._jump_screen_diff = -4.0
        # 100ms 后帽子噪音导致视觉突然报 +19px（与 ALIGN -4px 差 >12px）
        sess._sense = lambda _n: ((700.0, 400.0), SimpleNamespace(x=719.0), (703.0, -216.0))
        sess._tick_jump(now)
        self.assertIsNone(sess._pending_air_key, f"ALIGN 双居中时不应被单帧帽子噪音翻案：{logs}")
        self.assertTrue(any("忽略单帧视觉跳变" in m for m in logs), logs)

    def test_b3_walk_align_retry_centered_uses_pure_vertical_unless_prev_vertical(self):
        sess, _drv, logs, _cur_w = _make_session(wx=700.0, rope_world_x=700.0)
        now = 300.0
        sess._grab_retry = 1
        sess._goto("ALIGN", now)
        sess._align_wx_prev = 700.0
        sess._align_stable_n = 3
        sess._tick_align(now + 0.01)
        self.assertEqual(sess.st.phase, "JUMP")
        self.assertTrue(sess._from_walk_align_retry)

        # 上一轮非纯垂直且现已正对绳轴（0px）→ 纯垂直 ↑+跳，不再原地 154ms 斜跳甩飞
        sess._scan_prev_vertical = False
        sess._settle_done = True
        sess._settle_started_at = now - 0.5
        sess._up_at = now
        sess._tick_jump(now + 0.02)
        self.assertIsNone(sess._pending_air_key, f"回正到 0px 时不应继续斜跳甩飞：{logs}")
        self.assertTrue(any("重对齐已正对绳轴" in m for m in logs), logs)

        # 若上一轮已经是纯垂直（_scan_prev_vertical=True），绝不连续赌纯垂直
        sess2, _drv2, _logs2, _cur_w2 = _make_session(wx=700.0, rope_world_x=700.0)
        sess2._grab_retry = 1
        sess2._from_walk_align_retry = True
        sess2._scan_prev_vertical = True
        sess2.st.phase = "JUMP"
        sess2._settle_done = True
        sess2._up_at = now
        sess2._tick_jump(now + 0.02)
        self.assertIsNotNone(sess2._pending_air_key, "连续两轮绝不重复赌纯垂直")


class TestC372KnockbackFullRecovery(unittest.TestCase):
    """C. 怪物碰撞击飞全闭环恢复。"""

    def test_c1_counter_direction_knock_while_moving_detected(self):
        sess, _drv, logs, _cur_w = _make_session(wx=700.0, rope_world_x=700.0)
        now = 400.0
        sess.st.phase = "WALK"
        sess.st.held_dir = "right"
        sess._detect_knock(now, (700.0, -216.0), None)
        # 同向走位不误报
        self.assertFalse(sess._detect_knock(now + 0.05, (740.0, -216.0), None))
        # 按住 right 却突然向左飞 40px → 触发移动中反向击飞
        hit = sess._detect_knock(now + 0.10, (700.0, -216.0), None)
        self.assertTrue(hit, logs)
        self.assertGreater(sess._iframe_until, now + 1.0)
        self.assertGreater(sess._knock_land_until, now + 0.15)
        self.assertEqual(sess._wx_hist, [])

    def test_c2_airborne_knock_waits_landing_then_routes_by_distance(self):
        sess, drv, logs, cur_w = _make_session(wx=668.0, rope_world_x=700.0)
        now = 500.0
        sess._goto("ALIGN", now)
        sess._iframe_until = now + 1.4
        sess._knock_land_until = now + 0.20

        # 击飞小弹跳未落地（now+0.05 < _knock_land_until）：等落地，不动也不切状态
        sess._tick_align(now + 0.05)
        self.assertEqual(sess.st.phase, "ALIGN")
        self.assertEqual(drv.downs(), [])

        # 落地后 resid = +32px（12..48 黄金斜跳区）→ 立即无敌帧切 JUMP 抢抓
        sess._tick_align(now + 0.22)
        self.assertEqual(sess.st.phase, "JUMP", logs)
        self.assertTrue(sess._last_direct_diag)

        # 若落地后距绳 > 48px → 立即回 WALK 快跑
        sess2, _drv2, logs2, _cur_w2 = _make_session(wx=630.0, rope_world_x=700.0)
        sess2._goto("ALIGN", now)
        sess2._iframe_until = now + 1.4
        sess2._knock_land_until = now + 0.15
        sess2._tick_align(now + 0.20)
        self.assertEqual(sess2.st.phase, "WALK", logs2)

    def test_c3_hold_knocked_off_rope_recovers_immediately(self):
        # 情况 1：爬升到 rise=110 后被怪撞落回 ground (rise_now=2) 且离绳 36px → 无敌帧直跳重抓
        sess, drv, logs, cur_w = _make_session(wx=700.0, wy=-216.0, rope_world_x=700.0)
        now = 600.0
        sess._goto("HOLD", now)
        sess.st.y0_world = -216.0
        sess.st.best_y_world = -326.0  # rise = 110 (>= 95, 真上过绳)
        sess._grab_lock_until = now + 0.15
        sess._hold_verified = True

        # 刚过锁后被撞落回地面且偏离绳 36px，连续 2 帧确认（仅经过 0.25s << 1.6s）
        cur_w[0] = 736.0
        cur_w[1] = -218.0  # rise_now = 2px
        sess._tick_hold(now + 0.22)
        self.assertEqual(sess.st.phase, "HOLD", "单帧不立即触发")
        sess._tick_hold(now + 0.25)
        self.assertEqual(sess.st.phase, "JUMP", f"第 2 帧应立刻触发撞落绳直跳恢复：{logs}")
        self.assertIn("up", drv.ups())
        self.assertGreater(sess._iframe_until, now + 1.0)
        self.assertTrue(any("爬升中被怪撞落绳" in m for m in logs), logs)

        # 情况 2：被撞飞超过 48px（+62px）→ 立刻切 WALK 奔回
        sess2, _drv2, logs2, cur_w2 = _make_session(wx=700.0, wy=-216.0, rope_world_x=700.0)
        sess2._goto("HOLD", now)
        sess2.st.y0_world = -216.0
        sess2.st.best_y_world = -326.0
        sess2._grab_lock_until = now + 0.15
        sess2._hold_verified = True
        cur_w2[0] = 762.0
        cur_w2[1] = -218.0
        sess2._tick_hold(now + 0.22)
        sess2._tick_hold(now + 0.25)
        self.assertEqual(sess2.st.phase, "WALK", f"撞落超过 48px 应立刻回 WALK：{logs2}")


if __name__ == "__main__":
    unittest.main()
