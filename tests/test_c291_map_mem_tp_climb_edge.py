"""test_c291_map_mem_tp_climb_edge.py —— C-291（实测四问题专项）

对照 `SKILL.md` Phase 1（`dir + teleport` 原子组合）/ Phase 3（攀爬与崖边安全距）/
Phase 7（Web 参数回环）/ Phase 8（门禁）。全部离线：临时配置 + 合成图 + 桩对象。

背景（`logs/grind_20261207_142749.log`）：
  · `边失败 (25, 35, 'TELEPORT_UP') 落点不符 … Y幅度=0px` —— `_tick_teleport()` 给
    `*_UP` / `*_DOWN` 设了 `_tp_dir_key=None`，法师瞬移变成"原地按一下"，垂直一次
    都没上去。
  · 爬绳 `HOLD t=0s rise=29px` 之后就开始"抓空 → 扫绳 → 纯垂直跳 → 又抓空"，
    残差在同侧反复横跳；`rope_above=None` 时 60% 就被当成"到顶"→ 地面罚站。
  · 崖边退回 0.08s 不够时直接 `_fail_edge` 拉黑整条边（其实人还在判定带里）。

覆盖：
  A. Web 地图记忆：`set_map` / `_start` 持久化 `config.last_map_id`；前端
     localStorage 记忆与"不覆盖搜索输入"
  B. `TELEPORT_UP/DOWN` 必须按住 up/down（stage 2 一起释放）；拓扑收紧 + cost
  C. `ClimbSession`：连续纯垂直抓空 → 交替抛物线；`rope_above=None` 时 60% 不认
     到顶（80% 才认）；踏出前量台沿余量；world_x 中值平滑
  D. `PathFSM`：崖边越界回退 WALK（不拉黑）；WALK 连续停滞 → 提前 PLAN

运行：`.venv/Scripts/python.exe -m unittest tests.test_c291_map_mem_tp_climb_edge -v`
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


def _make_climb(world=(700.0, -216.0), rope_world=787.0, node=None, graph=None):
    g = graph or _Graph([node or _Node(6, 372.0, 1061.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (None, None, tuple(world))
    s.st.held_dir = None
    s.st.phase = "JUMP"
    s.st.t_phase = 0.0
    s._settle_done = True
    s._grab_retry = 0
    s._scan_prev_dir = None
    s._micro_done_at = 0.0
    s._off_edge_dx = 0.0
    s._pending_air_key = None
    s._air_hold_sec = 0.17
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    return s


# ================================================================ A
class MapMemoryTest(unittest.TestCase):
    """A. `set_map` / `_start` 持久化 `config.last_map_id`；前端本地记忆。"""

    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp(prefix="c291_cfg_")
        self.path = os.path.join(self.dir, "config.json")
        with open(self.path, "w", encoding="utf-8") as fp:
            json.dump({"last_map_id": "211040000", "grind": {}}, fp)
        self.p_load = mock.patch.object(RE, "load_config", self._load)
        self.p_save = mock.patch.object(RE, "save_config", self._save)
        self.p_load.start()
        self.p_save.start()
        self.saved = []

    def tearDown(self) -> None:
        self.p_load.stop()
        self.p_save.stop()

    def _load(self):
        with open(self.path, encoding="utf-8") as fp:
            return json.load(fp)

    def _save(self, cfg):
        self.saved.append(dict(cfg))
        with open(self.path, "w", encoding="utf-8") as fp:
            json.dump(cfg, fp)

    def test_a1_set_map_persists_last_map_id(self):
        eng = RE.RuntimeEngine({"web_hotkey_enabled": False, "last_map_id": "211040000"})
        with mock.patch.object(RE.RuntimeEngine, "map_meta", return_value={}):
            res = eng.command("set_map", {"map_id": "101000000"})
        self.assertTrue(res["ok"])
        self.assertEqual(self.saved[-1]["last_map_id"], "101000000",
                         "切图必须落盘 last_map_id（重启后恢复上次所选）")
        self.assertEqual(eng.cfg.get("last_map_id"), "101000000")

    def test_a2_bad_map_id_not_persisted(self):
        eng = RE.RuntimeEngine({"web_hotkey_enabled": False, "last_map_id": "211040000"})
        self.assertFalse(eng._remember_map("魔法密林"))
        self.assertFalse(eng._remember_map(""))
        self.assertEqual(self.saved, [], "非数字编号绝不写盘")

    def test_a3_start_persists_map(self):
        eng = RE.RuntimeEngine({"web_hotkey_enabled": False, "last_map_id": "211040000"})
        started = {}

        class _FakePopen:
            def __init__(self, cmd, **kw):
                started["cmd"] = cmd
                self.stdout = iter([])

            def poll(self):
                return 0

        with mock.patch.object(RE.subprocess, "Popen", _FakePopen), \
                mock.patch("builtins.print"):
            try:
                eng._start({"seconds": "0", "dry_run": True, "map_id": "101000000"})
            except Exception:
                pass
        self.assertTrue(any(c.get("last_map_id") == "101000000" for c in self.saved),
                        f"启动带图也必须落盘：{self.saved}")

    def test_a4_frontend_localstorage_memory(self):
        with open(os.path.join(ROOT, "web", "static", "app.js"),
                  encoding="utf-8") as fp:
            js = fp.read()
        self.assertIn("maple_last_map_id", js, "记忆键必须固定，便于清理/排查")
        # applyMapPick 选中即记忆
        _pick = js[js.index("async function applyMapPick"):]
        _pick = _pick[:_pick.index("function bindMapCombo")]
        self.assertIn("rememberMapId(id)", _pick)
        # 载入拓扑也记忆
        _load_btn = js[js.index("$('#btnTopoLoad')"):]
        _load_btn = _load_btn[:_load_btn.index("$('#btnTopoReset')")]
        self.assertIn("rememberMapId(", _load_btn)
        # 初始化回填：boot 与 pullState 首帧
        self.assertIn("restoreRememberedMap()", js[js.index("function boot("):])
        # 不覆盖正在进行的搜索/已有内容
        _restore = js[js.index("function restoreRememberedMap"):]
        _restore = _restore[:_restore.index("/** 选中地图")]
        self.assertIn("if (String(el.value || '').trim()) return;", _restore)
        self.assertIn("document.activeElement === el", _restore)


# ================================================================ B
class TeleportDirKeyTest(unittest.TestCase):
    """B. TELEPORT_UP/DOWN 必须按住 up/down（`dir + teleport`）。"""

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

    def test_b1_up_holds_up_key(self):
        fsm = self._fsm("TELEPORT_UP")
        now = time.perf_counter()
        fsm._tick_teleport(now)                    # 先预压方向（C-292）
        downs = fsm.rc.drv.downs()
        self.assertEqual(downs, ["up"], "TELEPORT_UP 必须按住 up，否则垂直位移为 0")
        fsm._tick_teleport(now + fsm.TP_DIR_PREHOLD_SEC + 0.005)
        downs = fsm.rc.drv.downs()
        self.assertIn("up", downs)
        self.assertIn("x", downs)
        self.assertEqual(downs.index("up"), 0, "先按方向键再按瞬移键（组合原子性）")
        self.assertTrue(any("按住 up" in m for m in fsm.logs), fsm.logs[-2:])

    def test_b2_down_holds_down_key(self):
        fsm = self._fsm("TELEPORT_DOWN")
        fsm._tick_teleport(time.perf_counter())
        self.assertIn("down", fsm.rc.drv.downs())

    def test_b3_left_right_unchanged(self):
        left = self._fsm("TELEPORT_LEFT")
        left._tick_teleport(time.perf_counter())
        self.assertIn("left", left.rc.drv.downs())
        right = self._fsm("TELEPORT_RIGHT")
        right._tick_teleport(time.perf_counter())
        self.assertIn("right", right.rc.drv.downs())

    def test_b4_stage2_releases_dir_and_key(self):
        fsm = self._fsm("TELEPORT_UP")
        now = time.perf_counter()
        fsm._tick_teleport(now)                    # stage1 → 4（预压方向）
        fsm._tick_teleport(now + fsm.TP_DIR_PREHOLD_SEC + 0.005)   # → 2（按瞬移键）
        fsm._tp_stage_at = 0.0
        fsm._tick_teleport(now + 1.0)              # stage2 → 3（松键）
        ups = fsm.rc.drv.ups()
        self.assertIn("x", ups)
        self.assertIn("up", ups, "stage 2 必须把方向键与瞬移键一起放开")
        self.assertLess(ups.index("x"), ups.index("up"),
                        "C-292：先松瞬移键再松方向键")
        self.assertEqual(fsm._tp_stage, 3)

    def test_b5_skill_md_combo(self):
        with open(os.path.join(ROOT, "SKILL.md"), encoding="utf-8") as fp:
            src = fp.read()
        self.assertIn("dir + teleport", src, "规范依据：批量组合键")


class TeleportEdgeGenTest(unittest.TestCase):
    """B'. 拓扑：垂直瞬移的触发条件与 cost。"""

    def _builder(self, src_y, dst_y, src_span=(0, 400), dst_span=(0, 400)):
        src = PlatformNode(id=1, x_min=src_span[0], x_max=src_span[1], y=int(src_y),
                           length=src_span[1] - src_span[0],
                           foothold_ids=[1],
                           raw_lines=[{"id": 1, "x1": src_span[0], "y1": int(src_y),
                                       "x2": src_span[1], "y2": int(src_y)}])
        dst = PlatformNode(id=2, x_min=dst_span[0], x_max=dst_span[1], y=int(dst_y),
                           length=dst_span[1] - dst_span[0],
                           foothold_ids=[2],
                           raw_lines=[{"id": 2, "x1": dst_span[0], "y1": int(dst_y),
                                       "x2": dst_span[1], "y2": int(dst_y)}])
        graph = PlatformGraph()
        return PlatformGraphBuilder, graph, src, dst

    def test_b6_teleport_cost_above_jump_up(self):
        B, g, src, dst = self._builder(0, -140)
        edge = B._best_vertical_foothold_jump(g, src, dst, enable_teleport=True,
                                             teleport_distance_px=180.0)
        self.assertIsNotNone(edge)
        self.assertEqual(edge.action, "TELEPORT_UP")
        self.assertGreater(edge.cost, 0.55,
                           "瞬移 cost 必须高于确定性 JUMP_UP(0.55)，有跳就别切瞬移")

    def test_b7_narrow_overlap_rejected(self):
        # 只重叠 20px → 贴着台沿起跳/落点，不安全，不许生成垂直瞬移
        B, g, src, dst = self._builder(0, -140, src_span=(0, 400), dst_span=(380, 800))
        edge = B._best_vertical_foothold_jump(g, src, dst, enable_teleport=True,
                                             teleport_distance_px=180.0)
        if edge is not None:
            self.assertNotEqual(edge.action, "TELEPORT_UP",
                               "重叠安全区不足 24px 不该生成 TELEPORT_UP")

    def test_b8_beyond_teleport_distance_rejected(self):
        B, g, src, dst = self._builder(0, -400)
        edge = B._best_vertical_foothold_jump(g, src, dst, enable_teleport=True,
                                             teleport_distance_px=180.0)
        self.assertIsNone(edge, "高差超过瞬移距离 → 这条边本来就不存在")

    def test_b9_jump_up_kept_when_within_jump(self):
        B, g, src, dst = self._builder(0, -60)
        edge = B._best_vertical_foothold_jump(g, src, dst, enable_teleport=True,
                                             teleport_distance_px=180.0)
        self.assertIsNotNone(edge)
        self.assertEqual(edge.action, "JUMP_UP", "跳得到就必须还是 JUMP_UP")


# ================================================================ C
def _prep_scan_jump(s, now, prev_dir, toward, resid, prev_vertical=None,
                    prev_resid=None):
    s._grab_retry = 1
    s._visual_dx = lambda *a, **k: None
    s._scan_prev_dir = prev_dir
    s._scan_toward_rope = toward
    s._scan_world_resid = resid
    s._scan_prev_vertical = prev_vertical
    if prev_resid is not None:
        s._scan_prev_resid = prev_resid
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    s.st.t_phase = now - 1.0
    s._settle_started_at = now - 1.0


class ClimbNoRepeatVerticalTest(unittest.TestCase):
    """C1. 连续纯垂直跳抓空 → 强制交替抛物线。"""

    def test_c1_repeat_vertical_switches_to_parabola(self):
        s = _make_climb()
        now = time.perf_counter()
        _prep_scan_jump(s, now, prev_dir="right", toward=True, resid=15.0,
                        prev_vertical=True, prev_resid=13.0)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left",
                         "残差没变就说明原地没动 → 必须换方向做抛物线，不能又垂直跳")
        self.assertFalse(s._scan_prev_vertical)
        self.assertTrue(any(("抛物线斜跳" in m or "纯垂直跳连续抓空" in m) for m in s.logs), s.logs[-2:])

    def test_c2_first_vertical_still_allowed(self):
        s = _make_climb()
        now = time.perf_counter()
        _prep_scan_jump(s, now, prev_dir="left", toward=True, resid=12.0)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left", "C-366：retry>=1 禁止原地纯垂直，继续朝绳斜跳")
        self.assertFalse(s._scan_prev_vertical)
        self.assertIsNone(getattr(s, "_air_press_key", None))

    def test_c3_resid_changed_keeps_vertical(self):
        s = _make_climb()
        now = time.perf_counter()
        _prep_scan_jump(s, now, prev_dir="right", toward=True, resid=15.0,
                        prev_vertical=True, prev_resid=-60.0)
        s._tick_jump(now)
        self.assertEqual(s._pending_air_key, "left", "C-366：retry>=1 禁止原地纯垂直，继续朝绳斜跳")
        self.assertFalse(s._scan_prev_vertical)
        self.assertIsNone(getattr(s, "_air_press_key", None))


class ClimbTopHoldGateTest(unittest.TestCase):
    """C2. `rope_above=None` 时 60% 不认到顶，80% 才认。"""

    def _hold(self, rise, span=200.0, vis=None):
        s = _make_climb(world=(700.0, -216.0 - float(rise)), rope_world=787.0)
        now = time.perf_counter()
        s.st.phase = "HOLD"
        s.st.t_phase = now - 2.0
        s.st.y0_world = -216.0
        s.st.best_y_world = -216.0 - float(rise)
        s.st.last_progress = now - 5.0
        s.st.top_y = -216.0 - float(span)
        s.st.bottom_y = -216.0
        s.st.held_dir = "up"
        s._hold_verified = True
        s._dropped_layer = lambda: False
        s._scan_allowed = lambda *a, **k: False
        s._rope_above = lambda *a, **k: vis
        s._world = lambda: (700.0, -216.0 - float(rise))
        s._last_rise = float(rise)
        return s, now

    def test_c4_sixty_percent_without_vision_not_top(self):
        s, now = self._hold(130.0)          # 65% of 200
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "HOLD",
                         "rope_above=None 时 60~80% 的停滞不能认到顶（跳跃本身就有 ~80px）")
        self.assertTrue(any("不认到顶" in m for m in s.logs), s.logs[-3:])

    def test_c5_eighty_percent_without_vision_is_top(self):
        s, now = self._hold(170.0)          # 85% of 200
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "TOP_HOLD")

    def test_c6_sixty_percent_with_vision_true_keeps_climbing(self):
        s, now = self._hold(130.0, vis=True)
        s._tick_hold(now)
        self.assertEqual(s.st.phase, "HOLD", "头顶还有绳 → 继续按 ↑ 爬")
        self.assertTrue(any("绳仍在头顶" in m for m in s.logs), s.logs[-3:])


class ClimbStepOffEdgeTest(unittest.TestCase):
    """C3. 踏出前量台沿余量（刚爬上去别踩空）。"""

    def _verify(self, wx, hint_dir="right"):
        # 起点平台 1（y=0），目标平台 2 更高（y=-200）；wx 落在平台 2 上
        g = _Graph([_Node(1, 0.0, 400.0, 0.0), _Node(2, 400.0, 1000.0, -200.0)])
        s = _make_climb(world=(wx, -200.0), rope_world=700.0, graph=g)
        s.rc.hint_dir = hint_dir
        s.st.start_platform = 1
        s.st.y0_world = 0.0
        s.st.best_y_world = -200.0
        s.st.phase = "VERIFY"
        now = time.perf_counter()
        s.st.t_phase = now - 0.2
        s._sense = lambda _n: (None, None, (wx, -200.0))
        return s, now

    def test_c7_too_close_skips_step_off(self):
        s, now = self._verify(995.0)        # 距右沿 5px
        s._tick_verify(now)
        self.assertEqual(s.st.phase, "STEP_OFF")
        self.assertLessEqual(s._so_step_sec, 0.0, "贴沿 5px 不许再往外踏")
        s._tick_step_off(time.perf_counter())
        self.assertEqual(s._so_stage, 1, "跳过踏出，直接进静置观察")
        self.assertNotIn("right", s.rc.drv.downs())

    def test_c8_near_edge_taps_briefly(self):
        s, now = self._verify(985.0)        # 距右沿 15px
        s._tick_verify(now)
        self.assertAlmostEqual(s._so_step_sec, 0.05, places=2)

    def test_c9_roomy_uses_normal_step(self):
        s, now = self._verify(500.0)
        s._tick_verify(now)
        self.assertAlmostEqual(s._so_step_sec, s.STEP_OFF_SEC, places=2)


class ClimbWxSmoothTest(unittest.TestCase):
    """C4. world_x 中值平滑（scrolled 16px 量化）。"""

    def test_c10_median_filters_single_frame_jump(self):
        s = _make_climb()
        s._wx_hist = [(1.0, 100.0), (2.0, 116.0), (3.0, 100.0)]
        self.assertEqual(s._wx_smooth(), 100.0, "3 帧中值应压掉单帧 16px 跳变")
        s._wx_hist = [(1.0, 116.0), (2.0, 100.0), (3.0, 100.0)]
        self.assertEqual(s._wx_smooth(), 100.0)

    def test_c11_fallback_without_history(self):
        s = _make_climb()
        s._wx_hist = []
        self.assertEqual(s._wx_smooth(123.0), 123.0)


# ================================================================ D
class EdgeWalkbackTest(unittest.TestCase):
    """D1. 崖边越界 → 回 WALK 走回安全起跳点，不拉黑边。"""

    def _fsm(self, world, action="JUMP_LEFT", nodes=None, frm=2, to=1):
        g = _Graph(nodes or [_Node(1, 0.0, 1000.0), _Node(2, 1000.0, 2000.0)])
        rc = _RC(g, world)
        fsm = PathFSM(g, rc, lambda: tuple(world), log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=frm, to_id=to, action=action, cost=0.5,
                         trigger_x=1000.0, landing_x=900.0)
        e.takeoff_x = 1000.0
        fsm.edge = e
        fsm.state = "JUMP"
        fsm.t_state = time.perf_counter() - 1.0
        fsm._jump_stage = 1
        fsm._jump_at = 0.0
        fsm._wx_vx = 0.0
        fsm._last_walk_dir = "left"
        fsm._jump_aim = None
        fsm._jump_brake_done = False
        fsm._edge_fix_tries = 1          # 0.08s 退回已经试过
        fsm._edge_walkback_tries = 0
        fsm._walk_target = 1060.0
        return fsm

    def test_d1_walks_back_instead_of_failing(self):
        fsm = self._fsm(world=(990.0, 0.0))     # 已越过左沿 10px，内侧还有 1010px
        fsm._tick_jump(time.perf_counter())
        self.assertEqual(fsm.state, "WALK", "人还在判定带里 → 走回安全起跳点，不该拉黑")
        self.assertEqual(fsm._edge_walkback_tries, 1)
        self.assertTrue(any("退回 WALK" in m for m in fsm.logs), fsm.logs[-2:])

    def test_d2_gives_up_after_max_tries(self):
        fsm = self._fsm(world=(990.0, 0.0))
        fsm._edge_walkback_tries = fsm.EDGE_WALKBACK_TRIES_MAX
        fsm._tick_jump(time.perf_counter())
        self.assertEqual(fsm.state, "PLAN", "重试上限到了才判失败（防死循环）")

    def test_d3_no_inside_room_still_fails(self):
        fsm = self._fsm(world=(990.0, 0.0),
                        nodes=[_Node(1, 0.0, 1000.0), _Node(2, 990.0, 1000.0)])
        fsm._tick_jump(time.perf_counter())
        self.assertEqual(fsm.state, "PLAN", "台内没空间可退 → 只能重规划")


class WalkStallReplanTest(unittest.TestCase):
    """D2. WALK 连续停滞 3 次 + 距目标 >120px → 提前 PLAN。"""

    def _fsm(self, d=200.0):
        g = _Graph([_Node(1, 0.0, 400.0), _Node(2, 800.0, 1200.0)])
        rc = _RC(g, (100.0, 0.0))
        fsm = PathFSM(g, rc, lambda: (100.0, 0.0), log=lambda m: None)
        fsm.logs = []
        fsm.log = lambda m, *a, **k: fsm.logs.append(str(m))
        e = PlatformEdge(from_id=1, to_id=2, action="JUMP_RIGHT", cost=0.5,
                         trigger_x=390.0, landing_x=820.0)
        e.takeoff_x = 390.0
        fsm.edge = e
        fsm.state = "WALK"
        fsm.t_state = time.perf_counter() - 1.0
        fsm._walk_target = 100.0 + d
        fsm._walk_mode = "drive"
        fsm._walk_stalls = 2
        fsm._walk_last_x = 100.0
        fsm._walk_progress_at = time.perf_counter() - 3.0
        fsm._walk_best_d = abs(d)
        fsm._stall_replans = 0
        fsm._stall_replan_key = fsm._edge_key(e)
        return fsm, d

    def test_d4_stall_three_replans(self):
        fsm, d = self._fsm(200.0)
        handled = fsm._walk_deadlock_guard(time.perf_counter(), (100.0, 0.0), d)
        self.assertTrue(handled)
        self.assertEqual(fsm.state, "PLAN", "连续停滞 3 次还差 200px → 提前止损重规划")
        self.assertEqual(fsm._stall_replans, 1)

    def test_d5_near_target_keeps_recovering(self):
        fsm, d = self._fsm(60.0)            # 距目标只有 60px，接着走就行
        fsm._walk_deadlock_guard(time.perf_counter(), (100.0, 0.0), d)
        self.assertEqual(fsm.state, "WALK")

    def test_d6_replan_capped(self):
        fsm, d = self._fsm(200.0)
        fsm._stall_replans = fsm.WALK_REPLAN_TRIES_MAX
        fsm._walk_deadlock_guard(time.perf_counter(), (100.0, 0.0), d)
        self.assertEqual(fsm.state, "WALK", "计数到上限后回落常规脱困/超时，防死循环")


if __name__ == "__main__":
    unittest.main(verbosity=2)
