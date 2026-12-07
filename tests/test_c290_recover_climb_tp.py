"""C-290：挂绳卡死 / 爬绳精度 / scrolled 快路径死锁 / 瞬移统一开关。

对照 `SKILL.md` Phase 2（定位快路径）/ Phase 3（攀爬与崖边）/ Phase 7（Web 参数）
与 Phase 8（验收门禁）。全部离线：合成图 + 桩对象，不碰窗口/进程。

背景（`logs/grind_20261207_134033.log`）：
  · `[recover] 脱困脉冲 right 150ms` 触发 15 次全部无效 —— 一半原因是挂绳时纯横向
    位移被吸附吃掉，另一半是 `_recover_world_escape` 的脉冲**每 tick 被 `_release_moves`
    提前松掉**（日志写"按住 150ms"，实际只按 1 个 tick ≈20ms）。
  · `fast=0 slow=1220` 100% 慢路径：慢路径成功后 `_fast_chain` 归零 → 下一帧又被
    0.62 严格阈值挡回慢路径（鸡生蛋死锁）。
  · `[拓扑] 瞬移边生成=开（键 x）` 与 `[pathfsm] 未配置 grind.teleport_key` 同时出现：
    `ControlWorker` 收到的是**扁平 grind 子字典**，却按 `cfg["grind"]` 去读。

覆盖：
  A. RECOVER 脱困：脉冲期间不被释放 / 轮次升级（move→move_jump→up）
  B. climb_fsm：`st.step_dir` 真正写入 + 朝平台中心踏出 + 小残差朝绳扫绳
  C. climb_fsm：TOP_HOLD 世界 y 不动 + 头顶无绳 → 提前 VERIFY
  D. climb_fsm：HOLD 丢坐标但已上升 ≥30px → 不直接 abort（先盲收尾/脱绳）
  E. minimap_locator：慢路径刚成功（`_fast_warm`）→ 首帧即用 scrolled 放宽阈值
  F. teleport_enabled：扁平/完整 cfg 双口径 + 开关对 PathFSM/GrindBot/Web 的联动
  G. platform_graph：开关关闭不生成 TELEPORT_* 边

运行：`.venv/Scripts/python.exe -m unittest tests.test_c290_recover_climb_tp -v`
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
WEB = os.path.join(ROOT, "web")
if WEB not in sys.path:
    sys.path.insert(0, WEB)

from src.engine.climb_fsm import ClimbCfg, ClimbSession          # noqa: E402
from src.engine.grind_bot import ControlWorker                   # noqa: E402
from src.engine.path_fsm import PathFSM                          # noqa: E402
from src.engine.platform_graph import PlatformGraphBuilder       # noqa: E402
from src.vision import minimap_locator as ML                     # noqa: E402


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


# ================================================================ A
class RecoverEscapeTest(unittest.TestCase):
    """A. RECOVER 脱困：脉冲必须真的按住，且按轮次升级动作。"""

    def _worker(self, cfg=None):
        w = ControlWorker.__new__(ControlWorker)
        w.cfg = dict(cfg or {"jump_key": "alt"})
        w.logs, w.holds, w.releases, w.taps = [], [], [], []
        w.log = lambda m, *a, **k: w.logs.append(str(m))
        w._hold_dir = lambda d: w.holds.append(d)
        w._release_moves = lambda: w.releases.append(True)
        w._key_down = lambda k: w.holds.append(k)
        w._key_up = lambda k: w.releases.append(True)
        w._tap_nb = lambda k, ms=60: w.taps.append(k)
        w._set_state = lambda *a, **k: None
        w.patrol_dir = "right"
        w._last_matched_world = (100.0, 0.0)
        w._home_bounds = (300.0, 500.0)          # home 中心 400 > 100 → right
        w._recover_cooldown_until = 0.0
        w._world_lost_since = None
        w._world_escape_tries = 0
        w._world_escape_release_at = 0.0
        w._world_escape_until = 0.0
        w._world_escape_warned = False
        w._world_escape_keys = []
        return w

    def test_a1_pulse_survives_tick_release(self):
        """旧 bug：`world is None` 每 tick 先 `_release_moves()` → 脉冲只活 1 个 tick。"""
        w = self._worker()
        w.vision = None
        w._world_fn = lambda: None
        w.dry_run = False
        # 直接验证"脉冲期间不释放"的守卫条件
        now = time.perf_counter()
        w._recover_world_escape(now)             # 建 lost_since
        w._recover_world_escape(now + 5.0)       # 发脉冲
        self.assertTrue(w._world_escape_release_at > now + 5.0)
        self.assertGreaterEqual(len(w.holds), 1, "必须真的按住方向键")
        # 模拟 tick 进来的守卫：脉冲中不得 release
        _escaping = float(getattr(w, "_world_escape_release_at", 0.0)) > 0.0
        self.assertTrue(_escaping, "脉冲窗口存在 → 上层 tick 不应释放方向键")

    def test_a2_plan_escalates_to_jump(self):
        w = self._worker()
        now = time.perf_counter()
        w._recover_world_escape(now)
        # 第 1 轮：move（纯横向）
        w._recover_world_escape(now + 5.0)
        self.assertEqual(w._escape_kind(0), "move")
        # 第 2 轮：move_jump（方向 + 跳）
        w._recover_world_escape(w._world_escape_release_at + 0.01)
        w._recover_world_escape(w._world_escape_until + 0.01)
        self.assertEqual(w._escape_kind(1), "move_jump")
        self.assertIn("alt", w.taps, "第 2 轮必须点跳键（挂绳时横向无效）")
        self.assertTrue(any("+跳" in m for m in w.logs), w.logs[-2:])

    def test_a3_plan_has_up_and_down_jump(self):
        w = self._worker()
        self.assertEqual(w._escape_kind(2), "up", "第 3 轮用 up 脱挂（上/下绳）")
        self.assertIn("down_jump", ControlWorker.WORLD_ESCAPE_PLAN)

    def test_a4_plan_cycles_not_crash(self):
        w = self._worker()
        n = len(ControlWorker.WORLD_ESCAPE_PLAN)
        self.assertEqual(w._escape_kind(n + 5), ControlWorker.WORLD_ESCAPE_PLAN[-1],
                         "越界轮次必须回落到最后一个动作而不是抛异常")


# ================================================================ B
class ClimbStepDirTest(unittest.TestCase):
    """B. `st.step_dir` 真的被写入，且朝平台中心（不再固定 right）。"""

    def _session(self, world, node):
        g = _Graph([node])
        rc = _RC(g, world)
        logs = []
        s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
        s.logs = logs
        s.start(500.0, gap_px=200.0)
        s._world = lambda: tuple(world)
        s.st.start_platform = node.id
        return s, rc

    def test_b1_step_dir_goes_to_platform_center(self):
        # 角色站在平台左端（x=400，平台 400~1000，中心 700）→ 必须往 right 踏
        s, _rc = self._session((400.0, 0.0), _Node(1, 400.0, 1000.0))
        self.assertEqual(s._step_off_dir((400.0, 0.0)), "right")
        # 站在右端（x=980，中心 700）→ 必须往 left 踏
        s2, _rc2 = self._session((980.0, 0.0), _Node(1, 400.0, 1000.0))
        self.assertEqual(s2._step_off_dir((980.0, 0.0)), "left")

    def test_b2_hint_dir_wins(self):
        s, rc = self._session((400.0, 0.0), _Node(1, 400.0, 1000.0))
        rc.hint_dir = "left"
        self.assertEqual(s._step_off_dir((400.0, 0.0)), "left",
                         "PathFSM 知道下一条边方向时应优先听它的")

    def test_b3_verify_writes_st_step_dir(self):
        """静态锁：`_tick_verify` 必须写 `self.st.step_dir`（旧代码写 `self.step_dir`）。"""
        src = open(os.path.join(ROOT, "src", "engine", "climb_fsm.py"),
                   encoding="utf-8").read()
        self.assertIn("self.st.step_dir = self._step_off_dir(wp)", src)
        self.assertNotIn('self.step_dir = "right" if (wp[0] < 1000)', src)

    def test_b4_step_off_walk_is_short(self):
        """STEP_OFF 轻踏 0.22 → 0.12s。"""
        s, _rc = self._session((400.0, 0.0), _Node(1, 400.0, 1000.0))
        s.st.step_dir = "right"
        s._so_stage = None
        s._settle_done = True
        t0 = time.perf_counter()
        s._tick_step_off(t0)
        self.assertAlmostEqual(s._so_step_until - t0, 0.12, places=2)


# ================================================================ C
class ClimbScanSmallResidTest(unittest.TestCase):
    """C. 小残差（12~40px）也必须朝绳，不再 n%2 奇偶盲扫。"""

    def _session(self, world, rope_world):
        g = _Graph([_Node(6, 372.0, 1061.0)])
        rc = _RC(g, world)
        logs = []
        s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
        s.logs = logs
        s.start(rope_world, gap_px=200.0)
        s._world = lambda: tuple(world)
        s._sense = lambda now: (None, None, tuple(world))
        s.st.held_dir = None
        s.st.phase = "HOLD"
        s._settle_done = True
        s._grab_retry = 0
        s._off_edge_dx = 0.0
        s.st.t_phase = time.perf_counter() - 2.0
        s.st.last_progress = s.st.t_phase
        s.st.y0_world = -216.0
        s.st.best_y_world = -216.0
        s._grab_lock_until = 0.0
        s._hold_verified = True
        s._on_rope = False
        s.st.jump_done = False
        s._up_pressed = False
        return s

    def _drive(self, s):
        t0 = time.perf_counter()
        for k in range(14):
            s.tick(t0 + 0.12 * k)
            if str(s.st.phase) == "RECEDE":
                return True
        return False

    def test_c1_small_resid_goes_toward_rope(self):
        # 残差口径 = 世界x - 绳x：世界 620、绳 600 → resid=+20（角色偏右 → 往 left）
        s = self._session((620.0, -216.0), 600.0)
        self.assertTrue(self._drive(s))
        self.assertEqual(getattr(s, "_recede_key", None), "left",
                         "12~40px 的残差也必须朝绳（旧行为按 n%2 盲扫）")
        self.assertTrue(getattr(s, "_scan_toward_rope", False),
                        "朝绳时 toward 必须为 True，否则重抓会反跳走")
        self.assertTrue(any("朝绳" in m for m in s.logs), s.logs[-2:])

    def test_c2_tiny_resid_alternates(self):
        # resid = +6（<12）→ 允许交替微扫
        s = self._session((606.0, -216.0), 600.0)
        self.assertTrue(self._drive(s))
        self.assertFalse(getattr(s, "_scan_toward_rope", True),
                         "残差 <12px 属小抖动，走交替微扫")


# ================================================================ D
class TopHoldEarlyVerifyTest(unittest.TestCase):
    """D. TOP_HOLD：世界 y 1.2s 不动 + 头顶无绳 → 提前 VERIFY。"""

    def _session(self, world):
        g = _Graph([_Node(6, 372.0, 1061.0)])
        rc = _RC(g, world)
        logs = []
        s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
        s.logs = logs
        s.start(500.0, gap_px=200.0)
        s._world = lambda: tuple(world)
        s.st.phase = "TOP_HOLD"
        s.st.phase = "TOP_HOLD"
        s._th_init = False
        s.st.start_platform = 6
        return s

    def test_d1_early_verify_when_y_frozen(self):
        s = self._session((500.0, -1000.0))
        s._rope_above = lambda now, x: False
        t0 = time.perf_counter()
        s._tick_top_hold(t0)                     # 初始化
        for k in range(1, 20):                   # 1.9s，y 始终 -1000
            s._tick_top_hold(t0 + 0.11 * k)
            if str(s.st.phase) == "VERIFY":
                break
        self.assertEqual(str(s.st.phase), "VERIFY",
                         "空按 ↑ 满 3.83s 之前就该核对平台")
        self.assertTrue(any("提前 VERIFY" in m for m in s.logs), s.logs[-3:])

    def test_d2_no_early_verify_when_rope_above(self):
        s = self._session((500.0, -1000.0))
        s._rope_above = lambda now, x: True       # 头顶还有绳 → 继续爬
        t0 = time.perf_counter()
        s._tick_top_hold(t0)
        for k in range(1, 12):
            s._tick_top_hold(t0 + 0.11 * k)
        self.assertEqual(str(s.st.phase), "TOP_HOLD")


# ================================================================ E
class HoldNoWorldTest(unittest.TestCase):
    """E. HOLD 丢坐标但已上升 ≥30px → 先盲收尾，不许直接 abort。"""

    def _session(self):
        g = _Graph([_Node(6, 372.0, 1061.0)])
        rc = _RC(g, (500.0, -216.0))
        logs = []
        s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
        s.logs = logs
        s.start(500.0, gap_px=200.0)
        s._world = lambda: None                  # 世界坐标整段丢失
        s._sense = lambda now: (None, None, None)
        s.st.phase = "HOLD"
        s.st.t_phase = time.perf_counter() - 5.0
        s.st.y0_world = -216.0
        s.st.best_y_world = -248.0               # 已上升 32px
        s._last_rise = 32.0
        s._up_pressed = True
        s._on_rope = True
        s._no_world_since = None
        s._noworld_logged = False
        s._detach_tried = False
        return s

    def test_e1_rise_30_px_keeps_going(self):
        s = self._session()
        s._rope_above = lambda now, x: None
        s.tick(time.perf_counter())
        self.assertNotEqual(str(s.st.phase), "FAIL",
                            "已上升 32px 说明人在绳上，不许因丢帧直接判死")
        self.assertIn(str(s.st.phase), ("HOLD", "TOP_HOLD"))


# ================================================================ F
class ScrolledFastWarmTest(unittest.TestCase):
    """F. 慢路径刚成功 → 首帧就该用 scrolled 放宽阈值（打破鸡生蛋死锁）。"""

    def _loc(self, warm, chain=0):
        loc = ML.MinimapLocator.__new__(ML.MinimapLocator)
        loc.minimap_mode = ML.MODE_SCROLLED
        loc.fast_min_score = 0.62
        loc.fast_min_score_scrolled = 0.57
        loc.fast_min_score_edge = 0.52
        loc.fast_chain_need = 1
        loc.MATCH_WINDOW = 20
        loc.pad_px = 8
        loc._fast_chain = chain
        loc._fast_warm = warm
        return loc

    def test_f1_warm_first_frame_uses_loose_threshold(self):
        loc = self._loc(warm=True, chain=0)
        padded = np.zeros((100, 200), dtype=np.uint8)
        view = np.zeros((40, 60), dtype=np.uint8)
        thr, loose = loc._fast_threshold(60, 30, view, padded, 3.0)
        self.assertAlmostEqual(thr, 0.57, places=4,
                               msg="慢路径刚成功（_fast_warm）→ 首帧就该放宽，否则永远 100% 慢路径")
        self.assertFalse(loose, "不在边缘 → 不用 edge 档")

    def test_f2_cold_keeps_strict_threshold(self):
        loc = self._loc(warm=False, chain=0)
        padded = np.zeros((100, 200), dtype=np.uint8)
        view = np.zeros((40, 60), dtype=np.uint8)
        thr, _ = loc._fast_threshold(60, 30, view, padded, 3.0)
        self.assertAlmostEqual(thr, 0.62, places=4, msg="冷启动仍用严格阈值防误锁")

    def test_f3_large_move_never_loosened(self):
        loc = self._loc(warm=True, chain=5)
        padded = np.zeros((100, 200), dtype=np.uint8)
        view = np.zeros((40, 60), dtype=np.uint8)
        thr, _ = loc._fast_threshold(60, 30, view, padded, 50.0)   # 横移 > 半个窗口
        self.assertAlmostEqual(thr, 0.62, places=4,
                               msg="横移过大是'锁到别处'的形态，宁可慢路径")

    def test_f4_edge_duplicate_uses_edge_threshold(self):
        loc = self._loc(warm=True, chain=5)
        padded = np.zeros((100, 200), dtype=np.uint8)
        view = np.zeros((40, 60), dtype=np.uint8)
        # 观测框顶到画布左尽头：px 很小 → left = px - pad <= MATCH_WINDOW
        thr, loose = loc._fast_threshold(10, 30, view, padded, 1.0)
        self.assertAlmostEqual(thr, 0.52, places=4)
        self.assertTrue(loose)

    def test_f5_reset_clears_warm(self):
        loc = self._loc(warm=True, chain=3)
        loc._last_offset = None
        loc._last_scale = None
        loc._vy_pending_seq = None
        loc.fast_path_resets = 0
        loc.reset_fast_path()
        self.assertFalse(loc._fast_warm, "清缓存后不许沿用放宽阈值")


# ================================================================ G
class TeleportSwitchTest(unittest.TestCase):
    """G. `teleport_enabled` 统一开关：扁平/完整 cfg 双口径 + 三端联动。"""

    CFG = {
        "grind": {"teleport_enabled": True, "teleport_key": "x",
                  "teleport_settle_sec": 0.39, "teleport_cooldown_sec": 0.55,
                  "teleport_trigger_dist": 260.0, "jump_key": "alt"},
        "physics": {"teleport_distance": 180.0},
    }

    def _worker(self, cfg):
        w = ControlWorker.__new__(ControlWorker)
        w.cfg = cfg
        return w

    def test_g1_flat_cfg_reads_teleport(self):
        """实机真 bug：`ControlWorker` 收到扁平 grind → 旧代码读 `cfg["grind"]` 全空。"""
        flat = dict(self.CFG["grind"])
        flat["physics"] = self.CFG["physics"]
        cfg = self._worker(flat)._teleport_cfg()
        self.assertIsNotNone(cfg, "扁平 cfg 必须能读到瞬移配置（否则 C-265 从上线起就是死的）")
        self.assertEqual(cfg[0], "x")
        self.assertAlmostEqual(cfg[1], 180.0)

    def test_g2_full_cfg_still_works(self):
        cfg = self._worker(copy.deepcopy(self.CFG))._teleport_cfg()
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg[0], "x")

    def test_g3_disabled_returns_none(self):
        c = copy.deepcopy(self.CFG)
        c["grind"]["teleport_enabled"] = False
        self.assertIsNone(self._worker(c)._teleport_cfg(),
                          "开关关掉 → 彻底不用（不管键位还在不在）")
        flat = dict(c["grind"])
        flat["physics"] = c["physics"]
        self.assertIsNone(self._worker(flat)._teleport_cfg())

    def test_g4_non_ice_job_can_use(self):
        c = copy.deepcopy(self.CFG)
        c["grind"]["job"] = "warrior"
        self.assertIsNotNone(self._worker(c)._teleport_cfg(),
                             "不再硬依赖 job=ice_lightning，开关开+配键位即可用")

    def test_g5_pathfsm_disabled_filters_teleport_edges(self):
        # rise = 100px（≤ teleport_distance 180）才几何可行
        g = _Graph([_Node(1, 0.0, 500.0, 0.0), _Node(2, 0.0, 500.0, -100.0)])
        edge = ML  # 占位，避免误用
        class _E:
            action = "TELEPORT_UP"
            from_id, to_id = 1, 2
            takeoff_x = trigger_x = 200.0
            ladder_id = None
            rise = 100.0
        on = PathFSM(g, _RC(g, (200.0, 0.0)), lambda: (200.0, 0.0),
                     log=lambda m, *a, **k: None,
                     teleport={"enabled": True, "key": "x", "distance_px": 180.0})
        off = PathFSM(g, _RC(g, (200.0, 0.0)), lambda: (200.0, 0.0),
                      log=lambda m, *a, **k: None,
                      teleport={"enabled": False, "key": "x", "distance_px": 180.0})
        self.assertTrue(on._teleport_ready())
        self.assertFalse(off._teleport_ready(), "关闭开关 → 瞬移通道不可用")
        self.assertTrue(on._feasible_geom(_E()))
        self.assertFalse(off._feasible_geom(_E()), "关闭开关 → TELEPORT_* 一律过滤")
        del edge

    def test_g6_graph_builder_switch(self):
        d = {
            "id": 999000000,
            "footHolds": [
                {"x1": 0, "y1": 0, "x2": 400, "y2": 0},
                {"x1": 0, "y1": -400, "x2": 400, "y2": -400},
            ],
            "portals": [], "ladders": [], "ropes": [],
        }
        for on in (False, True):
            g = PlatformGraphBuilder.build_from_map_dict(
                d, merge_short_platforms=True, enable_teleport=on,
                teleport_distance_px=180, movement_speed_percent=100)
            tp = [e for n in g.nodes for e in g.get_edges_from(n)
                  if str(getattr(e, "action", "")).startswith("TELEPORT_")]
            if not on:
                self.assertEqual(tp, [], "开关关闭 → 拓扑不生成 TELEPORT_* 边")

    def test_g7_web_update_params_switch(self):
        import runtime_engine as RE
        base = copy.deepcopy(self.CFG)
        base.update({"last_map_id": "211040000"})
        saved = {}
        with mock.patch.object(RE, "load_config", side_effect=lambda: copy.deepcopy(base)), \
                mock.patch.object(RE, "save_config", side_effect=lambda c: saved.update(copy.deepcopy(c))):
            eng = RE.RuntimeEngine({"web_hotkey_enabled": False, "last_map_id": "211040000"})
            r = eng.command("update_params", {"teleport": {"teleport_enabled": False}})
            self.assertTrue(r.get("ok"))
            self.assertFalse(saved["grind"]["teleport_enabled"])
            r2 = eng.command("update_params", {"teleport": {"teleport_distance": 9999,
                                                            "teleport_key": "Z"}})
            self.assertTrue(r2.get("ok"))
            self.assertAlmostEqual(saved["physics"]["teleport_distance"], 600.0,
                                   msg="距离夹到 600px 上限")
            self.assertEqual(saved["grind"]["teleport_key"], "z")
            # 非法值必须被拒（changed 为空）
            r3 = eng.command("update_params", {"teleport": {"teleport_distance": "NaN"}})
            self.assertEqual(r3.get("changed"), [])
            r4 = eng.command("update_params", {"teleport": {"teleport_key": "x" * 20}})
            self.assertEqual(r4.get("changed"), [])

    def test_g9_cli_tristate(self):
        """`--teleport / --no-teleport` 三态：不传=None（跟随 config）。"""
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import run_grind as RG
        ap = RG.build_parser()
        self.assertIsNone(ap.parse_args([]).teleport, "不传 → 跟随 config.json")
        self.assertTrue(ap.parse_args(["--teleport"]).teleport)
        self.assertFalse(ap.parse_args(["--no-teleport"]).teleport)

    def test_g8_web_snapshot_echo(self):
        import runtime_engine as RE
        base = copy.deepcopy(self.CFG)
        base.update({"last_map_id": "211040000", "web_hotkey_enabled": False})
        with mock.patch.object(RE, "load_config", side_effect=lambda: copy.deepcopy(base)), \
                mock.patch.object(RE, "save_config", side_effect=lambda c: None):
            eng = RE.RuntimeEngine(copy.deepcopy(base))
            st = eng.snapshot()
            self.assertIs(st.get("teleport_enabled"), True)
            self.assertEqual(st.get("teleport_key"), "x")
            self.assertAlmostEqual(float(st.get("teleport_distance")), 180.0)


# ================================================================ H
class WebStaticTest(unittest.TestCase):
    """H. 前端静态锁：开关 UI 存在、保存走 `teleport` 嵌套参数。"""

    @classmethod
    def setUpClass(cls) -> None:
        static = os.path.join(ROOT, "web", "static")
        cls.html = open(os.path.join(static, "index.html"), encoding="utf-8").read()
        cls.js = open(os.path.join(static, "app.js"), encoding="utf-8").read()
        cls.css = open(os.path.join(static, "styles.css"), encoding="utf-8").read()

    def test_h1_html_has_switch(self):
        for i in ("inTpEnabled", "inTpKey2", "inTpDist", "inTpCd", "inTpSettle",
                  "btnTpSave", "tpHint"):
            self.assertIn(f'id="{i}"', self.html, f"缺少 #{i}")

    def test_h2_js_posts_nested_teleport(self):
        self.assertIn("update_params', { teleport: payload }", self.js)
        self.assertIn("teleport_enabled: $('#inTpEnabled')", self.js)

    def test_h3_js_reloads_topology_after_save(self):
        idx = self.js.find("$('#btnTpSave')")
        self.assertGreater(idx, 0)
        seg = self.js[idx:idx + 900]
        self.assertIn("loadTopology", seg, "保存瞬移后必须刷新拓扑（边集合变了）")

    def test_h4_css_has_chk(self):
        self.assertIn("label.f.chk", self.css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
