"""tests/test_c373_climb_golden_takeoff_and_cliff.py - C-373 黄金斜跳起跳距、101000000 -7.5px 标定、悬崖防掉层与假撞落单测

覆盖四组行为（全离线）：
  A. config.json 中 101000000.x_offset 校准为 -7.5（保留 y_offset=0.0 与 potions.enabled=false）；
  B. PathFSM 宽台安全绳 40px 黄金区交接、ClimbSession 宽台首跳在 [24,44]px 直接黄金斜跳（窄台/贴崖不触发）、
     小残差退步 RETREAT_HOLD_MAX=0.28s 仅作用于 _toward_side is None、22..46px 黄金距直跳；
  C. _scan_round 屏蔽与世界残差反号的噪点视野、斜跳抓空后扫正至 ±6px 转纯垂直；
  D. WALK/ALIGN 连续 2 帧掉层秒中止、起步低于绳底 >110px 秒中止、台旁窄台脉冲冷却 >=0.20s 与远侧容差收紧到 <=7px；
  E. 82px 普通跳空顶点不误判撞落、旁侧 +65px 小台阶离绳 >=24px 停滞判抓空重抓而非 4s 停滞中止。
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.path_fsm import PathFSM

try:
    from src.engine.platform_graph import ActionEdge, EdgeAction
except Exception:
    ActionEdge = None
    EdgeAction = None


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


class _Node:
    def __init__(self, nid, x_min, x_max, y=-216.0):
        self.id = int(nid)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y = float(y)
        self.length = float(x_max) - float(x_min)

    @property
    def center_x(self):
        return (self.x_min + self.x_max) * 0.5

    def surface_y_at(self, _x):
        return self.y


class _Graph:
    def __init__(self, nodes, edges=None, ropes=None):
        self.nodes = {n.id: n for n in nodes}
        self.edges = list(edges or [])
        self.ladder_ropes = dict(ropes or {})

    def get_edges_from(self, pid):
        return [e for e in self.edges if getattr(e, "from_id", None) == pid]

    def walk_siblings(self, pid, _wx):
        return {int(pid)}

    def seam_peers(self, _pid):
        return ()


def _make_session(
    *,
    wx=700.0,
    wy=-216.0,
    rope_world_x=700.0,
    plat_min=100.0,
    plat_max=1200.0,
    top_y=-456.0,
    bottom_y=None,
    cfg=None,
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
    sess = ClimbSession(rc, cfg or ClimbCfg(), log=logs.append)
    sess.rope_x_bias = 0.0
    sess.start(
        rope_world_x,
        gap_px=80.0,
        top_y=top_y,
        bottom_y=(wy - 40.0) if bottom_y is None else bottom_y,
    )
    sess._world = lambda: (cur_w[0], cur_w[1])
    sess._sense = lambda _now: (None, None, (cur_w[0], cur_w[1]))
    sess._visual_dx = lambda *a, **k: None
    return sess, drv, logs, cur_w


class TestC373ConfigCalibration(unittest.TestCase):
    def test_a1_config_101000000_x_offset_calibrated_minus_7_5(self):
        with open(os.path.join(ROOT, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cal = cfg["minimap_calibration"]["101000000"]
        self.assertEqual(float(cal["x_offset"]), -7.5)
        self.assertEqual(float(cal["y_offset"]), 0.0)
        self.assertIs(bool(cfg["grind"]["potions"]["enabled"]), False)


class TestC373GoldenTakeoffAndRetreat(unittest.TestCase):
    def test_b1_wide_platform_golden_diag_approach_launches_at_30_40px(self):
        n1 = _Node(1, 100.0, 900.0, y=-200.0)
        n2 = _Node(2, 300.0, 700.0, y=-420.0)
        act = EdgeAction.JUMP_CLIMB_ROPE_UP if EdgeAction is not None else "JUMP_CLIMB_ROPE_UP"
        edge = SimpleNamespace(
            from_id=1, to_id=2, action=act,
            trigger_x=500.0, takeoff_x=500.0, landing_x=500.0,
            rope_id=1, ladder_id=1, cost=2.0,
        )
        rope = SimpleNamespace(id=1, x=500.0, y1=-420.0, y2=-240.0, is_ladder=False)
        g = _Graph([n1, n2], [edge], {1: rope})

        # 0) C-375 默认关闭行进间宽台黄金斜跳（需显式开启 golden_diag_approach）
        rc_default = SimpleNamespace(
            drv=_RecDrv(), jump_key="alt", graph=g,
            world_fn=lambda: (465.0, -238.0),
            platform_of=lambda _w: 1, hint_dir=None, sensor=None,
            minimap_x_offset=-7.5,
        )
        fsm_def = PathFSM(g, rc_default, lambda: (465.0, -238.0), log=lambda _m: None)
        fsm_def.path = [edge]
        fsm_def.edge = edge
        fsm_def._walk_target = 500.0
        fsm_def._goto("WALK", 10.0)
        fsm_def._tick_walk(10.05)
        # 默认 22px 容差，35px 仍在 WALK（不触发 40px 黄金区交接）
        self.assertEqual(fsm_def.state, "WALK")

        # 1) 显式开启 golden_diag_approach=True 时，PathFSM 宽台安全绳交接提前停在 <=40px，且给 ClimbSession 开启
        drv = _RecDrv()
        cur_w = [465.0, -238.0]  # 距绳 35px (24..44 黄金区内)
        rc = SimpleNamespace(
            drv=drv, jump_key="alt", graph=g,
            world_fn=lambda: (cur_w[0], cur_w[1]),
            platform_of=lambda _w: 1, hint_dir=None, sensor=None,
            minimap_x_offset=-7.5,
            golden_diag_approach=True,
        )
        pf_logs = []
        fsm = PathFSM(g, rc, lambda: (cur_w[0], cur_w[1]), log=pf_logs.append)
        fsm.path = [edge]
        fsm.edge = edge
        fsm._walk_target = 500.0
        fsm._goto("WALK", 10.0)
        fsm._tick_walk(10.05)
        self.assertEqual(fsm.state, "CLIMB", pf_logs)
        self.assertIsNotNone(fsm.climb)
        self.assertTrue(bool(fsm.climb.cfg.golden_diag_approach))

        # 2) ClimbSession 开启 golden_diag_approach=True 在宽台 32px 处直接进 JUMP 并消费为斜跳
        sess, cdrv, clogs, _cw = _make_session(
            wx=468.0, wy=-238.0, rope_world_x=500.0,
            plat_min=100.0, plat_max=900.0,
            cfg=ClimbCfg(golden_diag_approach=True),
        )
        now = 20.0
        sess._tick_walk(now)
        self.assertEqual(sess.st.phase, "JUMP", clogs)
        self.assertTrue(bool(getattr(sess, "_golden_diag_jump", False)))

        # settle 后跳过 _pre_adj，下一拍 step 1 消费 _golden_diag_jump 走黄金斜跳 right
        sess._tick_jump(now + 0.20)
        sess._tick_jump(now + 0.25)
        self.assertEqual(sess._pending_air_key, "right", clogs)
        self.assertGreaterEqual(float(sess._air_hold_sec), 0.14)
        self.assertLessEqual(float(sess._air_hold_sec), 0.16)
        self.assertTrue(any("宽台黄金斜跳" in m for m in clogs), clogs)

        # 3) 贴崖/窄台不触发宽台黄金斜跳
        sess_cliff, _, _, _ = _make_session(
            wx=171.0, wy=-238.0, rope_world_x=139.0,
            plat_min=178.0, plat_max=588.0,
            cfg=ClimbCfg(golden_diag_approach=True),
        )
        sess_cliff._tick_walk(30.0)
        self.assertEqual(sess_cliff.st.phase, "WALK")

    def test_b2_small_resid_recede_uses_retreat_hold_max_280ms_on_wide_platform(self):
        # 小残差 (<12px) 宽台退步放宽至 RETREAT_HOLD_MAX=0.28s 拉出黄金距
        sess, _, logs, _ = _make_session(
            wx=700.0, wy=-216.0, rope_world_x=702.0,
            plat_min=100.0, plat_max=1200.0,
        )
        now = 50.0
        sess._goto("HOLD", now - 2.0)
        sess.st.last_progress = now - 2.0
        sess.st.y0_world = -216.0
        sess.st.best_y_world = -216.0
        sess._hold_verified = True
        sess._grab_retry = 0
        sess._tick_hold(now)
        self.assertEqual(sess.st.phase, "RECEDE", logs)
        self.assertGreater(float(sess._recede_hold), sess.SCAN_HOLD_MAX, logs)
        self.assertLessEqual(float(sess._recede_hold), sess.RETREAT_HOLD_MAX + 1e-6, logs)

        # 对照：大残差朝绳 (>=12px) 仍严格受 SCAN_HOLD_MAX=0.15s 约束
        sess2, _, logs2, _ = _make_session(
            wx=700.0, wy=-216.0, rope_world_x=860.0,
            plat_min=100.0, plat_max=1200.0,
        )
        sess2._goto("HOLD", now - 2.0)
        sess2.st.last_progress = now - 2.0
        sess2.st.y0_world = -216.0
        sess2.st.best_y_world = -216.0
        sess2._hold_verified = True
        sess2._grab_retry = 0
        sess2._tick_hold(now)
        self.assertEqual(sess2.st.phase, "RECEDE", logs2)
        self.assertLessEqual(float(sess2._recede_hold), sess2.SCAN_HOLD_MAX + 1e-6, logs2)

    def test_b3_golden_direct_diag_widened_to_22px_preserves_20px(self):
        # 23px（>=22px）抓空直跳重抓
        sess, _, logs, _ = _make_session(wx=677.0, wy=-216.0, rope_world_x=700.0)
        now = 60.0
        sess._goto("HOLD", now - 2.0)
        sess.st.last_progress = now - 2.0
        sess.st.y0_world = -216.0
        sess.st.best_y_world = -216.0
        sess._hold_verified = True
        sess._tick_hold(now)
        self.assertEqual(sess.st.phase, "JUMP", logs)
        self.assertTrue(any("斜跳黄金距" in m for m in logs), logs)

        # 20px（<22px）保留走 RECEDE，兼容既有 test_c290 契约
        sess2, _, logs2, _ = _make_session(wx=680.0, wy=-216.0, rope_world_x=700.0)
        sess2._goto("HOLD", now - 2.0)
        sess2.st.last_progress = now - 2.0
        sess2.st.y0_world = -216.0
        sess2.st.best_y_world = -216.0
        sess2._hold_verified = True
        sess2._tick_hold(now)
        self.assertEqual(sess2.st.phase, "RECEDE", logs2)


class TestC373ScanVisionAndCenteredPureVert(unittest.TestCase):
    def test_c1_scan_round_rejects_opposite_sign_hat_vision(self):
        # 世界残差 -32px（绳在左 left），噪点 hat 视野报 +20px（右 right）→ 必须忽略噪点朝 left 跳
        sess, _, logs, _ = _make_session(wx=732.0, wy=-216.0, rope_world_x=700.0)
        sess._visual_dx = lambda *a, **k: 20.0
        now = 80.0
        sess._goto("JUMP", now - 1.0)
        sess._settle_done = True
        sess._grab_retry = 1
        sess._from_recede = True
        sess._scan_toward_rope = True
        sess._scan_prev_dir = "left"
        sess._scan_world_resid = 32.0
        sess._tick_jump(now)
        self.assertEqual(sess._pending_air_key, "left", logs)
        self.assertTrue(any("反号" in m for m in logs), logs)

    def test_c2_recede_centered_after_diag_miss_uses_pure_vertical(self):
        # 上轮斜跳抓空 (_scan_prev_vertical=False)，RECEDE 已走到正对绳轴 (-2px) → 改纯垂直
        sess, _, logs, _ = _make_session(wx=702.0, wy=-216.0, rope_world_x=700.0)
        now = 90.0
        sess._goto("JUMP", now - 1.0)
        sess._settle_done = True
        sess._grab_retry = 1
        sess._from_recede = True
        sess._scan_prev_vertical = False
        sess._scan_toward_rope = True
        sess._scan_prev_dir = "left"
        sess._scan_world_resid = 22.0
        sess._tick_jump(now)
        self.assertIsNone(sess._pending_air_key, logs)
        self.assertEqual(float(sess._air_hold_sec), 0.0)
        self.assertTrue(sess._scan_prev_vertical)
        self.assertTrue(any("纯垂直" in m for m in logs), logs)


class TestC373CliffDropAndFalseKnockFixes(unittest.TestCase):
    def test_d1_walk_align_drop_layer_unreachable_and_cliff_pulse(self):
        # 1) 起步即低于绳底 >110px → 立刻中止
        drv_u = _RecDrv()
        g_u = _Graph([_Node(1, 100.0, 900.0, y=-1008.0)])
        rc_u = SimpleNamespace(
            drv=drv_u, jump_key="alt", graph=g_u,
            world_fn=lambda: (200.0, -1008.0),
            platform_of=lambda _w: 1, hint_dir=None, sensor=None,
        )
        logs_u = []
        sess_u = ClimbSession(rc_u, ClimbCfg(), log=logs_u.append)
        sess_u.start(139.0, gap_px=250.0, top_y=-1696.0, bottom_y=-1231.0)
        self.assertTrue(sess_u.done)
        self.assertFalse(sess_u.ok)
        self.assertIn("不可达", sess_u.result.get("reason", ""))

        # 2) WALK 期连续 2 帧掉层 (>72px) 不等 0.8s 直接中止
        sess, _, logs, cur_w = _make_session(wx=200.0, wy=-1230.0, rope_world_x=139.0, plat_min=178.0, plat_max=588.0)
        cur_w[1] = -1008.0
        sess._tick_walk(10.05)
        self.assertFalse(sess.done)
        sess._tick_walk(10.08)
        self.assertTrue(sess.done)
        self.assertFalse(sess.ok)
        self.assertTrue(any("掉层" in m for m in logs), logs)

        # 3) 台旁窄台脉冲冷却 >= 0.22s，且远侧容差收紧到 <=7px
        sess_c, cdrv, _, cw = _make_session(
            wx=199.0, wy=-1230.0, rope_world_x=139.0,
            plat_min=178.0, plat_max=588.0, top_y=-1696.0, bottom_y=-1231.0,
        )
        sess_c._tick_walk(20.0)
        # wx=199, clamped_target=188 -> d=-11 (远侧且 >7px) -> 走左脉冲而不是直接进 ALIGN!
        self.assertEqual(sess_c.st.phase, "WALK")
        self.assertEqual(sess_c._pulse_key, "left")
        up_at = float(sess_c._pulse_up_at)
        sess_c._tick_walk(up_at + 0.001)
        self.assertGreaterEqual(float(sess_c._pulse_ready_at) - (up_at + 0.001), 0.21)

    def test_e1_normal_jump_apex_82px_no_false_knock_and_side_ledge_retries(self):
        # 1) 跳跃顶点 rise=82px 持续 0.9s 后落回 GROUND 且离绳 40px → 严禁误判"爬升中被怪撞落绳"
        sess, _, logs, cur_w = _make_session(wx=700.0, wy=-216.0, rope_world_x=700.0)
        now = 100.0
        sess._goto("HOLD", now)
        sess.st.y0_world = -216.0
        sess.st.best_y_world = -216.0
        sess._grab_lock_until = 0.0
        sess._hold_verified = True
        cur_w[1] = -298.0  # rise_now = 82px (<88px 门槛)
        sess._tick_hold(now + 0.20)
        sess._tick_hold(now + 1.05)
        self.assertFalse(sess._climbed_on_rope)
        cur_w[0] = 740.0
        cur_w[1] = -216.0
        sess._tick_hold(now + 1.15)
        sess._tick_hold(now + 1.20)
        self.assertFalse(any("撞落绳" in m for m in logs), logs)

        # 2) 跳空落旁侧 +65px 小台阶（rise=80, rise_now=65, 离绳 32px, 停滞 >1s）→ 判抓空重抓，不干等 4s 停滞中止
        sess2, _, logs2, cw2 = _make_session(wx=732.0, wy=-216.0, rope_world_x=700.0)
        t0 = 200.0
        sess2._goto("HOLD", t0)
        sess2.st.y0_world = -216.0
        sess2.st.best_y_world = -296.0  # rise=80 (<95)
        sess2.st.last_progress = t0 - 1.5
        sess2._grab_lock_until = 0.0
        sess2._hold_verified = True
        cw2[0] = 732.0
        cw2[1] = -281.0  # rise_now = 65px (>= grab_rise_min=25)
        sess2._tick_hold(t0 + 2.0)
        self.assertIn(sess2.st.phase, ("RECEDE", "JUMP"), logs2)
        self.assertFalse(sess2.done)


if __name__ == "__main__":
    unittest.main()
