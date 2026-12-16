"""test_c374_dual_rope_bench.py - C-374：S06/S09 爬绳修复与双机 50 轮闭环压测单测。"""
from __future__ import annotations

import ast
import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.dual_rope_bench import (
    DualBenchConfig,
    DualRopeBenchFSM,
    classify_failure,
    format_bench_summary,
    select_bench_target,
    summarize_bench_records,
)


class _DummyDriver:
    def __init__(self) -> None:
        self.active_keys = {}
        self.released = 0
        self.events = []

    def key_down(self, key: str) -> None:
        k = str(key).lower()
        self.active_keys[k] = True
        self.events.append(("down", k))

    def key_up(self, key: str) -> None:
        k = str(key).lower()
        self.active_keys.pop(k, None)
        self.events.append(("up", k))

    def release_all_keys(self) -> None:
        self.active_keys.clear()
        self.released += 1
        self.events.append(("release_all", ""))


class _DummyNode:
    def __init__(self, pid: int, y: float, x_min: float, x_max: float) -> None:
        self.id = pid
        self.pid = pid
        self.y = y
        self.x_min = x_min
        self.x_max = x_max
        self.length = x_max - x_min

    def surface_y_at(self, _x: float) -> float:
        return float(self.y)


class _DummyEdge:
    def __init__(self, from_id: int, to_id: int, action: str, ladder_id: int | None,
                 takeoff_x: float, cost: float = 1.0) -> None:
        self.from_id = from_id
        self.to_id = to_id
        self.action = action
        self.ladder_id = ladder_id
        self.trigger_x = takeoff_x
        self.trigger_x_range = (-280.0, 280.0) if action == "DOWN_JUMP" else None
        self.takeoff_x = takeoff_x
        self.landing_x = takeoff_x
        self.cost = cost


class _DummyGraph:
    def __init__(self) -> None:
        self.nodes = {
            1: _DummyNode(1, 0.0, -500.0, 500.0),
            6: _DummyNode(6, -250.0, -300.0, 300.0),
        }
        self._e_up = _DummyEdge(1, 6, "JUMP_CLIMB_ROPE_UP", 4, 0.0, cost=2.0)
        self._e_dn = _DummyEdge(6, 1, "DOWN_JUMP", None, 0.0, cost=0.8)
        self.edges = {
            1: [self._e_up],
            6: [self._e_dn],
        }
        self.ladder_ropes = {
            4: SimpleNamespace(
                id=4, x=0.0, y1=-250.0, y2=-60.0,
                bottom_platform_id=1, top_platform_id=6,
            ),
        }

    def seam_peers(self, _pid: int):
        return []

    def find_path(self, src_pid: int, dst_pid: int, **_kwargs):
        if src_pid == 6 and dst_pid == 1:
            return [self._e_dn]
        if src_pid == 1 and dst_pid == 6:
            return [self._e_up]
        return []

    def platform_of(self, wx: float, wy: float):
        if abs(wy - (-250.0)) <= 28.0 and -300.0 <= wx <= 300.0:
            return 6
        if abs(wy - 0.0) <= 28.0 and -500.0 <= wx <= 500.0:
            return 1
        return None


class _DummyClimber:
    def __init__(self, drv: _DummyDriver, wx_ref: dict) -> None:
        self.drv = drv
        self.jump_key = "space"
        self.graph = None
        self.sensor = None
        self.world_fn = lambda: (wx_ref["wx"], wx_ref["wy"])
        self.minimap_x_offset = 0.0
        self.feet_offset_world = 38.0

    def _world_pos(self):
        return (self._world_x, self._world_y)

    def platform_of(self, wp, **_kwargs):
        if wp is None or self.graph is None:
            return None
        return self.graph.platform_of(wp[0], wp[1])

    @property
    def _world_x(self):
        return self.world_fn()[0]

    @property
    def _world_y(self):
        return self.world_fn()[1]


class TestClimbS06S09Fixes(unittest.TestCase):
    def test_s06_golden_diag_uses_shorter_settle_and_vertical_when_slid_to_12px(self) -> None:
        drv = _DummyDriver()
        state = {"wx": 12.0, "wy": 0.0}
        climber = _DummyClimber(drv, state)
        cs = ClimbSession(climber, ClimbCfg(golden_diag_approach=True), log=lambda _m: None)
        cs.start(0.0, gap_px=80.0, top_y=-250.0, bottom_y=-80.0)
        cs._goto("JUMP", 1.0)
        cs._golden_diag_jump = True
        cs._golden_diag_dir = "left"
        cs.st.world_x = 12.0

        # 0.11s > 0.10s (S06 缩短后的 settle) 且 < 0.18s（旧阈值）
        cs.tick(1.11)
        self.assertTrue(getattr(cs, "_settle_done", False))
        # _up_at = 1.11 + 0.02 = 1.13，1.14s 进入 step 1 消费 _golden_diag_jump
        cs.tick(1.14)
        # 残差 12px <= 14px，不再误发长斜跳，改为纯垂直 ↑+跳
        self.assertIsNone(cs._pending_air_key)
        self.assertTrue(getattr(cs, "_scan_prev_vertical", False))

    def test_s09_short_rope_ground_apex_does_not_false_top_hold(self) -> None:
        drv = _DummyDriver()
        state = {"wx": 0.0, "wy": -14.0}  # 跳起后落回地面附近：rise_now=14px < 45px
        climber = _DummyClimber(drv, state)
        cs = ClimbSession(climber, ClimbCfg(), log=lambda _m: None)
        cs.start(0.0, gap_px=0.0, top_y=-133.0, bottom_y=0.0)
        cs._goto("HOLD", 1.0)
        cs._hold_verified = True
        cs.st.start_y = 0.0
        cs.st.best_y = -81.0          # 跳跃最高点到达 81px（61% >= 60%）
        cs.st.last_progress = 1.0     # 已停滞超过 stall_sec=1.3s
        cs._hold_wy_ref = -14.0
        cs._hold_wy_since = 2.4       # 还没触发 HOLD_STAG_SEC=4.0s

        # 模拟 RopeSensor 暂时没返回视觉绳列
        cs._rope_above = lambda _now, _ex=None: False
        cs.tick(2.45)
        self.assertNotEqual(cs.st.phase, "TOP_HOLD")


class TestDualRopeBenchFSM(unittest.TestCase):
    def test_failure_classification_separates_knockback_and_algo(self) -> None:
        r_kb, is_kb = classify_failure(ok=False, knock_events=1, abort_reason="扫绳 5 次仍未抓住")
        self.assertEqual(r_kb, "knockback_interrupted")
        self.assertTrue(is_kb)

        r_vis, is_kb2 = classify_failure(ok=False, knock_events=0, abort_reason="连续重锚失败")
        self.assertEqual(r_vis, "vision_reanchor_overflow")
        self.assertFalse(is_kb2)

        r_fall, _ = classify_failure(ok=False, end_wy=120.0, bottom_y=0.0, end_pid=99, bottom_pid=1)
        self.assertEqual(r_fall, "fell_off")

        r_to, _ = classify_failure(ok=False, timed_out=True)
        self.assertEqual(r_to, "timeout")

        r_miss, _ = classify_failure(ok=False, abort_reason="扫绳 5 次仍未抓住")
        self.assertEqual(r_miss, "miss_grab")

    def test_50_round_closed_loop_sim_and_jsonl(self) -> None:
        graph = _DummyGraph()
        target = select_bench_target(graph, ladder_id=4)
        drv = _DummyDriver()
        sim = {
            "wx": 0.0,
            "wy": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "on_rope": False,
            "air": False,
            "now": time.perf_counter(),
        }
        climber = _DummyClimber(drv, sim)
        climber.graph = graph
        sensor = SimpleNamespace(latest=None)
        climber.sensor = sensor

        def _nav_fn():
            return SimpleNamespace(vx=sim["vx"])

        with tempfile.TemporaryDirectory() as tmpd, patch("time.perf_counter", side_effect=lambda: sim["now"]):
            jsonl_path = os.path.join(tmpd, "bench50.jsonl")
            cfg = DualBenchConfig(rounds=50, seed=42, jsonl_path=jsonl_path, max_consec_failures=10)
            fsm = DualRopeBenchFSM(
                graph,
                climber,
                target,
                cfg=cfg,
                world_fn=lambda: (sim["wx"], sim["wy"]),
                platform_fn=lambda: graph.platform_of(sim["wx"], sim["wy"]),
                sensor=sensor,
                nav_state_fn=_nav_fn,
                log=lambda _m: None,
            )

            fsm.start(sim["now"])
            dt = 0.025
            prev_jump_on = False
            for step in range(40000):
                if fsm.done:
                    break
                sim["now"] += dt
                now = sim["now"]
                # 极简 40Hz 二维抛物线物理模拟（走位 / 边沿跳起 / 下跳 / 抓绳上爬）
                left_on = drv.active_keys.get("left", False)
                right_on = drv.active_keys.get("right", False)
                up_on = drv.active_keys.get("up", False)
                down_on = drv.active_keys.get("down", False)
                jump_on = drv.active_keys.get("space", False)
                jump_edge = jump_on and not prev_jump_on
                prev_jump_on = jump_on

                if down_on and jump_edge and abs(sim["wy"] - (-250.0)) < 5.0 and not sim["on_rope"]:
                    sim["wy"] = 0.0
                    sim["vy"] = 0.0
                    sim["vx"] = 0.0
                    sim["air"] = False
                elif sim["on_rope"]:
                    sim["vx"] = 0.0
                    sim["vy"] = 0.0
                    sim["air"] = False
                    if up_on:
                        sim["wy"] = max(-250.0, sim["wy"] - 140.0 * dt)
                        if sim["wy"] <= -250.0:
                            sim["wy"] = -250.0
                            sim["on_rope"] = False
                elif sim["air"]:
                    # 空中抛物线：方向键推进，垂直重力回落至 #1 平台 (wy=0)
                    if left_on and not right_on:
                        sim["vx"] = -125.0
                    elif right_on and not left_on:
                        sim["vx"] = 125.0
                    sim["wx"] += sim["vx"] * dt
                    sim["vy"] += 1600.0 * dt
                    sim["wy"] = min(0.0, sim["wy"] + sim["vy"] * dt)
                    if sim["wy"] >= 0.0:
                        sim["wy"] = 0.0
                        sim["vy"] = 0.0
                        sim["air"] = False
                    if up_on and abs(sim["wx"] - target.rope_x) <= 12.0 and -120.0 <= sim["wy"] <= -30.0:
                        sim["on_rope"] = True
                        sim["air"] = False
                        sim["wx"] = target.rope_x
                        sim["vx"] = 0.0
                        sim["vy"] = 0.0
                else:
                    if left_on and not right_on:
                        sim["vx"] = -125.0
                    elif right_on and not left_on:
                        sim["vx"] = 125.0
                    else:
                        sim["vx"] = 0.0
                    sim["wx"] += sim["vx"] * dt
                    if jump_edge and not down_on and abs(sim["wy"]) < 1.0:
                        sim["air"] = True
                        sim["vy"] = -520.0
                        if up_on and abs(sim["wx"] - target.rope_x) <= 12.0:
                            sim["on_rope"] = True
                            sim["air"] = False
                            sim["wx"] = target.rope_x
                            sim["wy"] = -60.0
                            sim["vx"] = 0.0
                            sim["vy"] = 0.0

                # 每 4 个 tick 更新一次 RopeSensor 头顶匹配得分
                if step % 4 == 0:
                    sc = 0.78 if abs(sim["wx"] - target.rope_x) <= 30.0 else 0.71
                    sensor.latest = (now, (683, 400), target.rope_x, (sim["wx"], sim["wy"]), [], (sc, 0.0, now))

                fsm.tick(now)

            self.assertTrue(fsm.done)
            self.assertEqual(fsm.state, "DONE")
            self.assertEqual(len(fsm.records), 50)

            with open(jsonl_path, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(lines), 50)

            summary = summarize_bench_records(fsm.records)
            self.assertEqual(summary["total_rounds"], 50)
            self.assertEqual(summary["success_rounds"], 50)
            self.assertGreater(summary["one_shot_rate"], 0.0)
            self.assertLessEqual(summary["one_shot_rate"], 1.0)
            self.assertGreaterEqual(summary["head_hit_rate"], 0.95)
            self.assertEqual(summary["by_direction"]["left"]["rounds"], 25)
            self.assertEqual(summary["by_direction"]["right"]["rounds"], 25)
            self.assertGreaterEqual(len(summary["phase_coverage"]), 10)
            for r in fsm.records:
                self.assertGreaterEqual(abs(r["offset_signed_px"]), 50.0)
                self.assertLessEqual(abs(r["offset_signed_px"]), 160.0)
            text = format_bench_summary(summary)
            self.assertIn("50/50", text)

    def test_consec_failure_abort_and_zero_sleep(self) -> None:
        graph = _DummyGraph()
        target = select_bench_target(graph, ladder_id=4)
        drv = _DummyDriver()
        sim = {"wx": 0.0, "wy": 0.0}
        climber = _DummyClimber(drv, sim)
        cfg = DualBenchConfig(rounds=10, offset_timeout_sec=0.5, max_consec_failures=3, seed=1)
        fsm = DualRopeBenchFSM(
            graph, climber, target, cfg=cfg,
            world_fn=lambda: (sim["wx"], sim["wy"]),
            platform_fn=lambda: 1,
            log=lambda _m: None,
        )
        now = time.perf_counter()
        fsm.start(now)
        # 人物坐标原地不动 -> 每轮在 OFFSET_MOVE 超时，连败 3 轮触发安全中止
        for _ in range(100):
            now += 0.05
            fsm.tick(now)
            if fsm.done:
                break
        self.assertTrue(fsm.done)
        self.assertEqual(fsm.state, "ABORTED")
        self.assertEqual(len(fsm.records), 3)
        self.assertGreaterEqual(drv.released, 3)

        # 静态校验：dual_rope_bench.py 禁止出现 time.sleep
        bench_src = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "src", "engine", "dual_rope_bench.py",
        )
        with open(bench_src, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=bench_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertFalse(
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "time"
                    and node.func.attr == "sleep",
                    "dual_rope_bench.py 不得调用 time.sleep",
                )

    def test_cli_list_ropes_on_211040000(self) -> None:
        from tools.bench_rope_grab_dual import main as bench_main
        rc = bench_main(["--map", "211040000", "--list-ropes"])
        self.assertEqual(rc, 0)

    def test_sensor_world_fn_and_descend_strict_platform_guard(self) -> None:
        graph = _DummyGraph()
        target = select_bench_target(graph, ladder_id=4)
        drv = _DummyDriver()
        sim = {"wx": 0.0, "wy": -250.0, "pid": 6}
        climber = _DummyClimber(drv, sim)
        climber.world_fn = None

        wfn = lambda: (sim["wx"], sim["wy"])
        fsm = DualRopeBenchFSM(
            graph, climber, target,
            cfg=DualBenchConfig(rounds=2, max_consec_failures=5, seed=7),
            world_fn=wfn,
            platform_fn=lambda: sim["pid"],
            log=lambda _m: None,
        )
        # DualRopeBenchFSM 自动同步 world_fn 给 climber，且默认关闭 golden_diag_approach
        self.assertIs(climber.world_fn, wfn)
        self.assertFalse(DualBenchConfig().golden_diag_approach)

        now = time.perf_counter()
        fsm.start(now)
        self.assertEqual(fsm.state, "DESCEND")
        # 模拟 PathFSM 尚未 done 但 coords 瞬时闪到 #1 时，不得提前掐断 PathFSM
        sim["wy"] = 0.0
        sim["pid"] = 1
        fsm._path_fsm = SimpleNamespace(done=False, ok=False, tick=lambda _t: None)
        fsm.tick(now + 0.025)
        self.assertEqual(fsm.state, "DESCEND")

        # PathFSM 结束后必须在目标底台稳定 0.35s 才进入 OFFSET_MOVE，刚到瞬间不得切走
        fsm._path_fsm = SimpleNamespace(done=True, ok=True, tick=lambda _t: None)
        fsm.tick(now + 0.05)
        self.assertEqual(fsm.state, "DESCEND")
        fsm.tick(now + 0.25)
        self.assertEqual(fsm.state, "DESCEND")
        fsm.tick(now + 0.42)
        self.assertEqual(fsm.state, "OFFSET_MOVE")

        # 若新轮次 PathFSM 结束后仍站在错误平台 #99，必须判 descend_failed 而非进入 OFFSET_MOVE/CLIMB
        sim["wy"] = -250.0
        sim["pid"] = 99
        fsm._enter("DESCEND", now + 0.50)
        fsm._path_fsm = SimpleNamespace(done=True, ok=True, tick=lambda _t: None)
        fsm.tick(now + 0.525)
        self.assertEqual(len(fsm.records), 1)
        self.assertFalse(fsm.records[0]["ok"])
        self.assertEqual(fsm.records[0]["failure_reason"], "descend_failed")

        # 源码约束：禁止把 Thread.start() 返回值赋给 sensor，且显式设置 climber.world_fn
        cli_src = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "tools", "bench_rope_grab_dual.py",
        )
        with open(cli_src, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("climber.world_fn = _world_fn", src)
        self.assertIn("sensor.start()", src)
        self.assertNotIn(").start()\n        climber.sensor", src.replace("\r\n", "\n"))

    def test_calibrated_map_ignores_color_mask_pre_adj_without_head_template(self) -> None:
        """C-375：已标定地图且世界对齐、无头顶模板命中时，禁止树干颜色掩码推动角色；未标定地图保留原逻辑。"""
        from src.engine.climb_fsm import ClimbCfg, ClimbSession

        def _run_case(*, x_offset: float, dxs_val: float, head_score=None):
            drv = _DummyDriver()
            logs: list[str] = []
            node = SimpleNamespace(
                id=13, x_min=-484.0, x_max=1015.0, y=-448.8, length=1499.0,
                surface_y_at=lambda _x: -448.8,
            )
            graph = SimpleNamespace(
                nodes={13: node}, edges={}, ladder_ropes={},
                walk_siblings=lambda pid, _wx: {int(pid)}, seam_peers=lambda _pid: (),
            )
            sensor = SimpleNamespace(last_head=None if head_score is None else (head_score, 0.0, 99.9), HEAD_SCORE_OK=0.70)
            rc = SimpleNamespace(
                drv=drv, jump_key="alt", graph=graph,
                world_fn=lambda: (710.0, -448.8),
                platform_of=lambda _w: 13, hint_dir=None,
                sensor=sensor, minimap_x_offset=x_offset,
            )
            sess = ClimbSession(rc, ClimbCfg(), log=logs.append)
            sess.rope_x_bias = 0.0 if abs(x_offset) > 1e-3 else 6.5
            sess.start(707.0, gap_px=80.0, top_y=-762.8, bottom_y=-488.8)
            sess._world = lambda: (710.0, -448.8)
            sess._sense = lambda _now: (None, None, (710.0, -448.8))
            sess._visual_dx = lambda *a, **k: dxs_val
            now = 100.0
            sess._goto("JUMP", now - 0.5)
            sess._settle_done = False
            sess._jump_world_resid = -3.0
            sess._tick_jump(now)
            return sess, drv, logs

        # 1) 已标定 (-7.5) + 世界残差 -3px + 无模板 + 假视野 +42px/+153px -> 不得按 right 推走或斜跳
        for fake_dx in (42.0, 153.0):
            sess, drv, logs = _run_case(x_offset=-7.5, dxs_val=fake_dx, head_score=None)
            self.assertNotIn("right", drv.active_keys, logs)
            self.assertIsNone(sess._pending_air_key, logs)
            self.assertTrue(any("跳过起跳前修正" in m for m in logs), logs)

        # 2) 已标定 (-7.5) + retry=1 + 世界残差 +25px + 假视野 +29px (C-223/C-258 原 21..45 盲区) -> 禁止起跳前地推
        drv_r = _DummyDriver()
        logs_r: list[str] = []
        node_r = SimpleNamespace(
            id=13, x_min=-484.0, x_max=1015.0, y=-448.8, length=1499.0,
            surface_y_at=lambda _x: -448.8,
        )
        graph_r = SimpleNamespace(
            nodes={13: node_r}, edges={}, ladder_ropes={},
            walk_siblings=lambda pid, _wx: {int(pid)}, seam_peers=lambda _pid: (),
        )
        rc_r = SimpleNamespace(
            drv=drv_r, jump_key="alt", graph=graph_r,
            world_fn=lambda: (682.0, -448.8), platform_of=lambda _w: 13,
            hint_dir=None, sensor=SimpleNamespace(last_head=None, HEAD_SCORE_OK=0.70),
            minimap_x_offset=-7.5,
        )
        sess_r = ClimbSession(rc_r, ClimbCfg(), log=logs_r.append)
        sess_r.rope_x_bias = 0.0
        sess_r.start(707.0, gap_px=80.0, top_y=-762.8, bottom_y=-488.8)
        sess_r._world = lambda: (682.0, -448.8)
        sess_r._sense = lambda _now: (None, None, (682.0, -448.8))
        sess_r._visual_dx = lambda *a, **k: 29.0
        sess_r._goto("JUMP", 99.5)
        sess_r._settle_done = False
        sess_r._grab_retry = 1
        sess_r._jump_world_resid = 25.0
        sess_r._tick_jump(100.0)
        self.assertNotIn("right", drv_r.active_keys, logs_r)
        self.assertTrue(any("跳过起跳前修正" in m for m in logs_r), logs_r)

        # 3) 未标定地图 (x_offset=0.0) 兼容原有逻辑：仍按视野修正
        sess_uncal, drv_uncal, logs_uncal = _run_case(x_offset=0.0, dxs_val=20.0, head_score=None)
        self.assertIn("right", drv_uncal.active_keys, logs_uncal)

    def test_scan_round_ignores_color_mask_gap_gt_20_and_uses_pure_vertical(self) -> None:
        """C-375：已标定无模板时，_scan_round 屏蔽与世界残差(-8)偏差>20px的假视野(-42)，转纯垂直 ↑+跳。"""
        from src.engine.climb_fsm import ClimbCfg, ClimbSession

        drv = _DummyDriver()
        logs: list[str] = []
        node = SimpleNamespace(
            id=13, x_min=-484.0, x_max=1015.0, y=-448.8, length=1499.0,
            surface_y_at=lambda _x: -448.8,
        )
        graph = SimpleNamespace(
            nodes={13: node}, edges={}, ladder_ropes={},
            walk_siblings=lambda pid, _wx: {int(pid)}, seam_peers=lambda _pid: (),
        )
        rc = SimpleNamespace(
            drv=drv, jump_key="alt", graph=graph,
            world_fn=lambda: (715.0, -448.8),
            platform_of=lambda _w: 13, hint_dir=None,
            sensor=SimpleNamespace(last_head=None, HEAD_SCORE_OK=0.70),
            minimap_x_offset=-7.5,
        )
        sess = ClimbSession(rc, ClimbCfg(), log=logs.append)
        sess.rope_x_bias = 0.0
        sess.start(707.0, gap_px=80.0, top_y=-762.8, bottom_y=-488.8)
        sess._world = lambda: (715.0, -448.8)
        sess._sense = lambda _now: (None, None, (715.0, -448.8))
        sess._visual_dx = lambda *a, **k: -42.0
        sess._goto("JUMP", 119.0)
        sess._settle_done = True
        sess._grab_retry = 1
        sess._from_recede = False
        sess._scan_prev_vertical = False
        sess._tick_jump(120.0)
        self.assertIsNone(sess._pending_air_key, logs)
        self.assertEqual(float(sess._air_hold_sec), 0.0, logs)
        self.assertTrue(sess._scan_prev_vertical, logs)
        self.assertTrue(any("忽略颜色掩码视野" in m for m in logs), logs)
        self.assertTrue(any("纯垂直" in m for m in logs), logs)

    def test_scan_round_else_pure_vertical_when_centered_after_diag_miss(self) -> None:
        """C-375：斜跳抓空回 WALK/重抓后世界残差 <=8px 且上轮非纯垂直 -> 直接纯垂直 ↑+跳。"""
        from src.engine.climb_fsm import ClimbCfg, ClimbSession

        drv = _DummyDriver()
        logs: list[str] = []
        node = SimpleNamespace(
            id=13, x_min=-484.0, x_max=1015.0, y=-448.8, length=1499.0,
            surface_y_at=lambda _x: -448.8,
        )
        graph = SimpleNamespace(
            nodes={13: node}, edges={}, ladder_ropes={},
            walk_siblings=lambda pid, _wx: {int(pid)}, seam_peers=lambda _pid: (),
        )
        rc = SimpleNamespace(
            drv=drv, jump_key="alt", graph=graph,
            world_fn=lambda: (710.0, -448.8),
            platform_of=lambda _w: 13, hint_dir=None,
            sensor=None, minimap_x_offset=-7.5,
        )
        sess = ClimbSession(rc, ClimbCfg(), log=logs.append)
        sess.rope_x_bias = 0.0
        sess.start(707.0, gap_px=80.0, top_y=-762.8, bottom_y=-488.8)
        sess._world = lambda: (710.0, -448.8)
        sess._sense = lambda _now: (None, None, (710.0, -448.8))
        sess._visual_dx = lambda *a, **k: None
        now = 110.0
        sess._goto("JUMP", now - 1.0)
        sess._settle_done = True
        sess._grab_retry = 1
        sess._from_recede = False
        sess._scan_prev_vertical = False
        sess._tick_jump(now)
        self.assertIsNone(sess._pending_air_key, logs)
        self.assertEqual(float(sess._air_hold_sec), 0.0, logs)
        self.assertTrue(sess._scan_prev_vertical, logs)
        self.assertTrue(any("重抓已正对绳轴" in m for m in logs), logs)


if __name__ == "__main__":
    unittest.main()
