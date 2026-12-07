"""test_c292_map_first_hold_stag_tp_walk.py —— C-292（实测五项修复）

对照 `SKILL.md` Phase 1（`dir + teleport` 组合键）/ Phase 3（攀爬与崖边安全距）/
Phase 7（Web 参数回环）/ Phase 8（门禁）。全部离线：临时配置 + 合成图 + 桩对象。

背景（`logs/grind_20261207_151428.log`）：
  · 浏览器 `localStorage` 记的是 101000000，但页面刷新后被 `config.last_map_id`
    的 211040000 抢走 —— `syncMapInputs()` 先填空输入框，`restoreRememberedMap()`
    再看到"非空"就跳过。
  · `HOLD t=17s rise=352px (76% < 80%)`、`wy` 连续 17~18s 不动，却被
    `last_progress = now` 一直续命，干等到 24s 总超时。
  · `TELEPORT_UP` 已按出 `up + x 80ms`，25→35 / 53→60 / 55→60 仍 `Y幅度=0px`。
  · `WALK` 在台沿附近直接走出去掉层；扫绳单次 0.22s 过冲 45~85px 来回震荡。
  · `临跳点过冲反转 1 次 → 直接提交` 之后紧跟 `起跳点已在台沿外（-25 ~ -127px）`。

覆盖：
  A. 首帧记忆值优先 / `syncMapInputs` 不再无条件覆写
  B. `TELEPORT_UP` 预压方向 40ms 再按瞬移键；拓扑跨度 ≤145px、落点距两端 ≥15px；
     `TELEPORT_UP` 失败加罚
  C. `HOLD` 独立 wy 停滞计时：≥65% → TOP_HOLD，<65% → 提前 abort；绳匹配容差 28px
  D. `climb._tick_walk` 台沿防掉层（越界退回 / 近沿轻停）；扫绳 0.15s 上限
  E. `_walk_reversal_commit` 越界拦截（按起跳方向）

运行：`.venv/Scripts/python.exe -m unittest tests.test_c292_map_first_hold_stag_tp_walk -v`
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
WEB = os.path.join(ROOT, "web")
if WEB not in sys.path:
    sys.path.insert(0, WEB)

from src.engine.climb_fsm import ClimbCfg, ClimbSession              # noqa: E402
from src.engine.path_fsm import PathFSM                              # noqa: E402
from src.engine.platform_graph import (PlatformEdge, PlatformGraph,  # noqa: E402
                                       PlatformGraphBuilder, PlatformNode)
import runtime_engine as RE                                          # noqa: E402


# ---------------------------------------------------------------- 合成件
class _Node:
    def __init__(self, nid, x0, x1, y=0.0):
        self.id, self.x_min, self.x_max, self.y = nid, x0, x1, y
        self.center_x = (x0 + x1) / 2.0
        self.center_y = y
        self.length = x1 - x0

    def surface_y_at(self, x):
        return float(self.y)


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return ()

    def walk_siblings(self, pid, wx):
        return {int(pid)}

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        return (min(xs), max(xs), 0.0, 400.0)


class _Drv:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", str(k)))

    def key_up(self, k):
        self.events.append(("up", str(k)))

    def press_key(self, k, ms=60):
        self.events.append(("press", str(k)))

    def downs(self):
        return [k for ev, k in self.events if ev == "down"]

    def ups(self):
        return [k for ev, k in self.events if ev == "up"]


class _RC:
    jump_key = "alt"

    def __init__(self, graph, world):
        self.drv = _Drv()
        self.graph = graph
        self.feet_offset_world = 38.0
        self.world_fn = lambda: tuple(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes or w is None:
            return None
        x = float(w[0])
        for pid, n in nodes.items():
            if float(n.x_min) <= x <= float(n.x_max):
                return pid
        return next(iter(nodes))


def _make_climb(world=(700.0, -216.0), rope_world=787.0, graph=None):
    g = graph or _Graph([_Node(6, 372.0, 1061.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (None, None, tuple(world))
    s.st.held_dir = None
    return s


# ================================================================ A
class MapFirstFrameMemoryTest(unittest.TestCase):
    """A. 首帧记忆值优先于后端默认值。"""

    @classmethod
    def setUpClass(cls) -> None:
        with open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8") as fp:
            cls.js = fp.read()

    def test_a1_memory_runs_before_sync(self):
        _pull = self.js[self.js.index("async function pullState"):]
        _pull = _pull[:_pull.index("$('#pillFps')")]
        self.assertIn("maybeRestoreMapMemory(st)", _pull,
                      "首帧必须先处理记忆值")
        self.assertLess(_pull.index("maybeRestoreMapMemory(st)"),
                        _pull.index("syncMapInputs(st, prevMapId)"),
                        "顺序反了就会被后端默认值抢走（本 bug 的根因）")

    def test_a2_set_map_sent_for_memory(self):
        _fn = self.js[self.js.index("function maybeRestoreMapMemory"):]
        _fn = _fn[:_fn.index("function renderMapName")]
        self.assertIn("cmd('set_map'", _fn, "记忆值必须同步给后端（并落盘 last_map_id）")
        self.assertIn("mapPending", _fn)
        # 三条护栏：运行中 / 用户在输入 / 后端已是同值
        self.assertIn("st.running", _fn)
        self.assertIn("mapInputBusy()", _fn)
        self.assertIn("id === backId", _fn)

    def test_a3_sync_does_not_overwrite_user_input(self):
        _fn = self.js[self.js.index("function syncMapInputs"):]
        _fn = _fn[:_fn.index("/* ---------------- 视图切换")]
        self.assertIn("changedBackend", _fn, "后端确实换图才允许覆写")
        self.assertIn("if (cur && !changedBackend && !running) return;", _fn,
                      "输入框有内容、后端没换图 → 保留用户输入")
        self.assertIn("APP.mapPending && APP.mapPending !== id", _fn,
                      "等后端追平期间不许用旧快照盖回")

    def test_a4_remembered_map_still_persisted_by_engine(self):
        # 回归：前端 set_map 最终仍然由后端落盘（C-291 的 _remember_map）
        d = tempfile.mkdtemp(prefix="c292_cfg_")
        path = os.path.join(d, "config.json")
        with open(path, "w", encoding="utf-8") as fp:
            json.dump({"last_map_id": "211040000", "grind": {}}, fp)
        saved = []

        def _load():
            with open(path, encoding="utf-8") as fp:
                return json.load(fp)

        def _save(cfg):
            saved.append(dict(cfg))
            with open(path, "w", encoding="utf-8") as fp:
                json.dump(cfg, fp)

        with mock.patch.object(RE, "load_config", _load), \
                mock.patch.object(RE, "save_config", _save), \
                mock.patch.object(RE.RuntimeEngine, "map_meta", return_value={}):
            eng = RE.RuntimeEngine({"web_hotkey_enabled": False,
                                    "last_map_id": "211040000"})
            eng.command("set_map", {"map_id": "101000000"})
        self.assertEqual(saved[-1]["last_map_id"], "101000000",
                         "记忆值必须落盘，重启后仍然生效")


# ================================================================ B
class TeleportPreholdTest(unittest.TestCase):
    """B. TELEPORT_UP：先预压方向 40ms，再按瞬移键。"""

    def _fsm(self, action="TELEPORT_UP", tp_key="x"):
        g = _Graph([_Node(1, 0.0, 1000.0, 0.0), _Node(2, 0.0, 1000.0, -120.0)])
        rc = _RC(g, (500.0, 0.0))
        fsm = PathFSM(g, rc, lambda: (500.0, 0.0), log=lambda m: None,
                      teleport={"key": tp_key, "enabled": True})
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=1, to_id=2, action=action, cost=0.6,
                         trigger_x=500, landing_x=500, target_y=-120)
        e.takeoff_x = 500.0
        fsm.edge = e
        fsm.state = "TELEPORT"
        fsm.t_state = time.perf_counter() - 1.0
        fsm._walk_target = 500.0
        fsm._tp_stage = 1
        fsm._tp_stage_at = 0.0
        fsm.tp_last_cast_at = 0.0
        return fsm

    def test_b1_vertical_preholds_direction_first(self):
        fsm = self._fsm("TELEPORT_UP")
        now = time.perf_counter()
        fsm._tick_teleport(now)
        downs = fsm.rc.drv.downs()
        self.assertEqual(downs, ["up"], "第一步只按方向键，不能同帧连按瞬移键")
        self.assertEqual(fsm._tp_stage, 4, "进入预压 stage")
        self.assertTrue(any("预压方向 up" in m for m in fsm.logs), fsm.logs[-2:])
        # 预压未到点：什么都不发
        fsm._tick_teleport(now + 0.01)
        self.assertNotIn("x", fsm.rc.drv.downs())
        # 预压到点：按瞬移键，方向键保持按住
        fsm._tick_teleport(now + fsm.TP_DIR_PREHOLD_SEC + 0.005)
        self.assertIn("x", fsm.rc.drv.downs())
        self.assertEqual(fsm._tp_stage, 2)
        self.assertGreaterEqual(fsm.rc.drv.downs().count("up"), 1,
                                "预压的 up 不能再松开")

    def test_b2_horizontal_no_prehold_stage(self):
        fsm = self._fsm("TELEPORT_LEFT")
        fsm._tick_teleport(time.perf_counter())
        self.assertEqual(fsm._tp_stage, 2, "横向瞬移不需要预压 stage")
        self.assertIn("left", fsm.rc.drv.downs())
        self.assertIn("x", fsm.rc.drv.downs())

    def test_b3_release_order_key_then_dir(self):
        fsm = self._fsm("TELEPORT_UP")
        now = time.perf_counter()
        fsm._tick_teleport(now)
        fsm._tick_teleport(now + fsm.TP_DIR_PREHOLD_SEC + 0.005)
        fsm._tp_stage_at = 0.0
        fsm._tick_teleport(now + 1.0)
        ups = fsm.rc.drv.ups()
        self.assertIn("x", ups)
        self.assertIn("up", ups)
        self.assertEqual(ups.index("x"), 0, "先松瞬移键再松方向键")

    def test_b4_prehold_sec_is_40ms(self):
        self.assertAlmostEqual(PathFSM.TP_DIR_PREHOLD_SEC, 0.04, places=3)


class TeleportCapTest(unittest.TestCase):
    """B'. 拓扑：垂直瞬移跨度 ≤145px、落点距两端 ≥15px、失败加罚。"""

    def _pair(self, src_y, dst_y, src_raw=(0, 400), dst_raw=(0, 400),
              dst_bounds=None):
        def _node(nid, y, raw, bounds):
            b = bounds or raw
            return PlatformNode(id=nid, x_min=b[0], x_max=b[1], y=int(y),
                                length=b[1] - b[0], foothold_ids=[nid],
                                raw_lines=[{"id": nid, "x1": raw[0], "y1": int(y),
                                            "x2": raw[1], "y2": int(y)}])
        return PlatformGraphBuilder(), _node(1, src_y, src_raw, src_raw), \
            _node(2, dst_y, dst_raw, dst_bounds)

    def test_b5_rise_over_cap_rejected(self):
        B, src, dst = self._pair(0, -160)
        e = B._best_vertical_foothold_jump(PlatformGraph(), src, dst,
                                           enable_teleport=True,
                                           teleport_distance_px=180.0)
        self.assertIsNone(e, "160px > 145px 上限 → 垂直瞬移物理到不了，不该生成边")

    def test_b6_rise_within_cap_generates_teleport(self):
        B, src, dst = self._pair(0, -140)
        e = B._best_vertical_foothold_jump(PlatformGraph(), src, dst,
                                           enable_teleport=True,
                                           teleport_distance_px=180.0)
        self.assertIsNotNone(e)
        self.assertEqual(e.action, "TELEPORT_UP")
        self.assertEqual(PlatformGraphBuilder.TELEPORT_RISE_CAP_PX, 145.0)

    def test_b7_landing_too_close_to_target_edge_rejected(self):
        # 目标节点实际只到 x=210（raw line 到 400），中心落点 200 距右端仅 10px
        B, src, dst = self._pair(0, -140, dst_bounds=(0, 210))
        e = B._best_vertical_foothold_jump(PlatformGraph(), src, dst,
                                           enable_teleport=True,
                                           teleport_distance_px=180.0)
        self.assertIsNone(e, "落点距目标台沿 <15px → 半个身子悬空，不许生成")
        self.assertEqual(PlatformGraphBuilder.TELEPORT_EDGE_MARGIN_PX, 15.0)

    def test_b8_teleport_up_failure_gets_extra_penalty(self):
        g = _Graph([_Node(1, 0.0, 1000.0, 0.0), _Node(2, 0.0, 1000.0, -120.0)])
        rc = _RC(g, (500.0, 0.0))
        fsm = PathFSM(g, rc, lambda: (500.0, 0.0), log=lambda m: None)
        e = PlatformEdge(from_id=1, to_id=2, action="TELEPORT_UP", cost=0.6,
                         trigger_x=500, landing_x=500, target_y=-120)
        e.takeoff_x = 500.0
        fsm.edge = e
        key = fsm._edge_key(e)
        base = fsm.edge_penalty(e)
        fsm._fails[key] = 1
        fsm._pen_cache.clear()
        after = fsm.edge_penalty(e)
        self.assertGreaterEqual(after - base, 30.0,
                                "垂直瞬移失败一次至少 +30s，逼 A* 回退 JUMP_UP")
        # JUMP_UP 不叠加这份惩罚
        e2 = PlatformEdge(from_id=1, to_id=2, action="JUMP_UP", cost=0.55,
                          trigger_x=500, landing_x=500, target_y=-120)
        e2.takeoff_x = 500.0
        k2 = fsm._edge_key(e2)
        p0 = fsm.edge_penalty(e2)
        fsm._fails[k2] = 1
        fsm._pen_cache.clear()
        self.assertLess(fsm.edge_penalty(e2) - p0, 30.0)


# ================================================================ C
class HoldStagnationTest(unittest.TestCase):
    """C. HOLD 独立 wy 停滞计时（不被 last_progress 续命）。"""

    def _hold(self, rise, span=200.0, vis=None, wy=None):
        wy = -216.0 - float(rise) if wy is None else float(wy)
        s = _make_climb(world=(700.0, wy), rope_world=787.0)
        now = time.perf_counter()
        s.st.phase = "HOLD"
        s.st.t_phase = now - 20.0          # 已进 HOLD 很久（原实现会干等到 24s）
        s.st.y0_world = -216.0
        s.st.best_y_world = -216.0 - float(rise)
        s.st.last_progress = now - 20.0
        if span is not None:
            s.st.top_y = -216.0 - float(span)
            s.st.bottom_y = -216.0
        else:
            s.st.top_y = None
            s.st.bottom_y = None
        s.st.held_dir = "up"
        s._hold_verified = True
        s._dropped_layer = lambda: False
        s._scan_allowed = lambda *a, **k: False
        s._rope_above = lambda *a, **k: vis
        s._world = lambda: (700.0, wy)
        s._sense = lambda _n: (None, None, (700.0, wy))
        s._last_rise = float(rise)
        return s, now

    def test_c1_stagnant_over_65_percent_goes_top_hold(self):
        s, now = self._hold(132.0)          # 66% of 200
        s._hold_wy_ref = -216.0 - 132.0     # 上一帧同值 → 计时已起
        s._hold_wy_since = now - 4.0
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "TOP_HOLD",
                         "wy 停滞 4s 且已爬 66% → 切 TOP_HOLD 自查，别干等 24s")

    def test_c2_stagnant_below_65_percent_aborts(self):
        s, now = self._hold(80.0)           # 40% of 200
        s._hold_wy_ref = -216.0 - 80.0
        s._hold_wy_since = now - 4.0
        s._tick_hold(now)
        self.assertTrue(s.done and not s.ok, "爬不到 65% 还停滞 → 立刻 abort 交回 PathFSM")
        self.assertIn("爬升长期停滞", str(s.result.get("reason", "")))

    def test_c3_no_span_low_rise_aborts(self):
        s, now = self._hold(40.0, span=None)
        s._hold_wy_ref = -216.0 - 40.0
        s._hold_wy_since = now - 4.0
        s._tick_hold(now)
        self.assertTrue(s.done and not s.ok, "无绳长且 rise<80 → 不该继续等")

    def test_c4_moving_wy_keeps_climbing(self):
        s, now = self._hold(100.0)
        s._hold_wy_ref = -216.0 - 150.0     # 上一帧在更高处（-366）
        s._hold_wy_since = now - 10.0
        # 本帧 wy=-316，与 ref 差 50px > 2px → 视为还在动
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "HOLD", "wy 还在变 = 人还在爬，别收尾")
        self.assertFalse(s.done)

    def test_c5_stagnation_not_refreshed_by_last_progress(self):
        s, now = self._hold(80.0)
        s._hold_wy_ref = -216.0 - 80.0
        s._hold_wy_since = now - 4.0
        # 老实现里 60% 分支会把 last_progress 刷成 now；这里先刷一遍再 tick
        s.st.last_progress = now
        s._tick_hold(now)
        self.assertTrue(s.done, "last_progress 被刷新不该让独立停滞计时失效")


class RopeAboveToleranceTest(unittest.TestCase):
    """C'. 绳列匹配容差 12 → 28px。"""

    def _session(self, col_x, expect_x=700.0):
        s = _make_climb()
        s.sensor = type("S", (), {
            "latest": (time.perf_counter(), 0, 0, 0,
                       [type("C", (), {"x": float(col_x)})()]),
        })()
        s._ra_cache = None
        return s, expect_x

    def test_c6_within_28_px_is_true(self):
        s, ex = self._session(726.0)
        self.assertTrue(s._rope_above(time.perf_counter(), ex),
                        "差 26px（≈1.6 格量化）仍算绳在头上")

    def test_c7_beyond_28_px_is_false(self):
        s, ex = self._session(760.0)
        self.assertFalse(s._rope_above(time.perf_counter(), ex),
                         "差 60px 确实不是同一根绳")


# ================================================================ D
class ClimbWalkEdgeTest(unittest.TestCase):
    """D. climb._tick_walk 台沿防掉层 + 扫绳 0.15s 上限。"""

    def _walk(self, wx, rope_world=787.0, nodes=None, lead=0.0):
        g = _Graph(nodes or [_Node(6, 600.0, 1000.0)])
        s = _make_climb(world=(wx, -216.0), rope_world=rope_world, graph=g)
        s.st.phase = "WALK"
        s.st.t_phase = time.perf_counter() - 0.5
        s.st.walk_y0 = -216.0
        s._narrow_walk = False
        s._clamped_target_x = None
        # 滞后补偿位置：真实位置比小地图超前 `lead` px（等效 v*obs_lag）
        s._eff_wx = lambda wp: (None if wp is None else float(wp[0]) + float(lead))
        return s

    def test_d1_overrun_steps_back_inside(self):
        s = self._walk(1010.0)               # 已越出右沿 10px，台内还有 400px
        now = time.perf_counter()
        s._tick_walk(now)
        self.assertEqual(s._walk_back_key, "left", "越界后必须向台内退")
        self.assertIn("left", s.rc.drv.downs())
        self.assertEqual(s._walk_back_tries, 1)
        self.assertTrue(any("越出right台沿" in m for m in s.logs), s.logs[-2:])

    def test_d2_backstep_releases_after_window(self):
        s = self._walk(1010.0)
        now = time.perf_counter()
        s._tick_walk(now)
        s._tick_walk(now + s.WALK_BACK_SEC + 0.01)
        self.assertIsNone(s._walk_back_key)
        self.assertIn("left", s.rc.drv.ups(), "短步到点必须松键")

    def test_d3_near_edge_brakes_once(self):
        # 绳在台外（raw 993.5 > 990）→ 目标夹到 990；当前位置 972 + 超前 14 = 986
        # → 距右沿 14px < 18px，残差 18px（>tol 12、≤24）→ 提前松键停稳
        s = self._walk(972.0, rope_world=1000.0, lead=14.0)
        now = time.perf_counter()
        s._tick_walk(now)
        self.assertTrue(s._walk_soft_done)
        self.assertNotIn("right", s.rc.drv.downs(), "接近台沿不该继续往外推")
        self.assertTrue(any("提前松键停稳" in m for m in s.logs), s.logs[-2:])

    def test_d4_scan_hold_capped_at_15s(self):
        s = _make_climb(world=(700.0, -216.0), rope_world=900.0)
        now = time.perf_counter()
        s.st.phase = "HOLD"
        s.st.t_phase = now - 2.0
        s.st.y0_world = -216.0
        s.st.best_y_world = -216.0
        s.st.last_progress = now - 3.0
        s.st.top_y = -416.0
        s.st.bottom_y = -216.0
        s.st.held_dir = "up"
        s._hold_verified = True
        s._dropped_layer = lambda: False
        s._rope_above = lambda *a, **k: None
        s._grab_retry = 0
        s._sense = lambda _n: (None, None, (700.0, -216.0))
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "RECEDE", "抓空 → 扫绳")
        self.assertLessEqual(s._recede_hold, 0.15 + 1e-6,
                            "单次扫绳 0.22 → 0.15s，减少地面过冲")
        self.assertEqual(s.SCAN_HOLD_MAX, 0.15)

    def test_d5_scan_not_outward_near_edge(self):
        # 站在台子右端 10px 内，残差却让它往右扫 → 必须翻向左，防掉层
        g = _Graph([_Node(6, 600.0, 1000.0)])
        s = _make_climb(world=(990.0, -216.0), rope_world=1060.0, graph=g)
        now = time.perf_counter()
        s.st.phase = "HOLD"
        s.st.t_phase = now - 2.0
        s.st.y0_world = -216.0
        s.st.best_y_world = -216.0
        s.st.last_progress = now - 3.0
        s.st.top_y = -416.0
        s.st.bottom_y = -216.0
        s.st.held_dir = "up"
        s._hold_verified = True
        s._dropped_layer = lambda: False
        s._rope_above = lambda *a, **k: None
        s._grab_retry = 0
        s._sense = lambda _n: (None, None, (990.0, -216.0))
        s._tick_hold(now)
        self.assertEqual(s._recede_key, "left",
                         "右侧距台沿仅 10px，禁止朝台外扫绳")


# ================================================================ E
class ReversalOverrunTest(unittest.TestCase):
    """E. `_walk_reversal_commit` 按起跳方向拦截越界提交。"""

    def _fsm(self, world, action="JUMP_RIGHT", nodes=None, frm=1, to=2):
        g = _Graph(nodes or [_Node(1, 0.0, 1000.0), _Node(2, 1200.0, 1600.0)])
        rc = _RC(g, world)
        fsm = PathFSM(g, rc, lambda: tuple(world), log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=frm, to_id=to, action=action, cost=0.5,
                         trigger_x=1000.0, landing_x=1200.0)
        e.takeoff_x = 1000.0
        fsm.edge = e
        fsm.state = "WALK"
        fsm._walk_reversals = 2
        fsm._rev_walkback = 0
        fsm._walk_target = 1000.0
        return fsm

    def test_e1_overrun_vetoes_commit_and_steps_back(self):
        fsm = self._fsm(world=(1010.0, 0.0))     # 已越出右沿 10px，台内 1010px
        handled = fsm._walk_reversal_commit(time.perf_counter(), d=5.0,
                                           wp=(1010.0, 0.0), pid=1,
                                           from_id=1, walk_drop=False)
        self.assertTrue(handled, "本 tick 已处理（不提交 JUMP）")
        self.assertEqual(fsm.state, "WALK", "绝不能在台外提交起跳")
        self.assertEqual(fsm._walk_mode, "edgeback")
        self.assertEqual(fsm._rev_walkback, 1)
        self.assertIn("left", fsm.rc.drv.downs(), "先向台内退回")
        self.assertTrue(any("越出right台沿" in m for m in fsm.logs), fsm.logs[-2:])

    def test_e2_no_overrun_commits_normally(self):
        fsm = self._fsm(world=(700.0, 0.0))
        fsm._commit_next_action = lambda now: setattr(fsm, "state", "JUMP")
        handled = fsm._walk_reversal_commit(time.perf_counter(), d=5.0,
                                           wp=(700.0, 0.0), pid=1,
                                           from_id=1, walk_drop=False)
        self.assertTrue(handled)
        self.assertEqual(fsm.state, "JUMP", "安全区内仍走原来的过冲提交")

    def test_e3_gives_up_after_max_tries(self):
        fsm = self._fsm(world=(1010.0, 0.0))
        fsm._rev_walkback = fsm.WALK_BACK_TRIES_MAX
        fsm._commit_next_action = lambda now: setattr(fsm, "state", "JUMP")
        handled = fsm._walk_reversal_commit(time.perf_counter(), d=5.0,
                                           wp=(1010.0, 0.0), pid=1,
                                           from_id=1, walk_drop=False)
        self.assertFalse(handled, "退回上限用尽 → 交回常规 WALK，不提交也不死锁")
        self.assertEqual(fsm.state, "WALK")

    def test_e4_vertical_action_not_affected(self):
        fsm = self._fsm(world=(700.0, 0.0), action="JUMP_UP")
        fsm._commit_next_action = lambda now: setattr(fsm, "state", "JUMP")
        fsm._walk_reversal_commit(time.perf_counter(), d=5.0,
                                  wp=(700.0, 0.0), pid=1,
                                  from_id=1, walk_drop=False)
        self.assertEqual(fsm.state, "JUMP", "原地跳没有水平方向，不受此拦截")


if __name__ == "__main__":
    unittest.main(verbosity=2)
