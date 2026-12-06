"""test_c285_fence_minimap_climb.py - C-285 四块补齐的离线单测

对应 SKILL.md Phase 2 / 3 / 6（网页）+ Phase 8：
  A. 网页虚拟围栏：`_update_params` 持久化 fence / custom_fence_bounds
     （钳位校验、lo<hi 校验、留空恢复默认）+ `snapshot().fence_cfg` 回显；
  B. minimap_locator：滚动视口偏移跳变 **3 帧连续共识**（合成 canvas 驱动
     `_match_offset` 快路径）+ XKalman `apply_tap_impulse` 原子脉冲；
  C. climb_fsm：JUMP→HOLD 全路径 ~150ms 起跳抓绳锁定（含梯子路径）+
     HOLD 首帧判空被锁定窗抑制；
  D. 网页/源码静态断言 + 双机 local 待切换项标注。

全部离线合成，零窗口、零注入（SKILL Step 1）。
"""
from __future__ import annotations

import math
import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

import numpy as np

import runtime_engine as RE
from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.vision.minimap_locator import MinimapLocator
from src.vision.x_kalman import XKalman


# ================================================================ A. 围栏设置
class TestFenceParams(unittest.TestCase):
    def setUp(self):
        self.saved = {}
        self._orig_load, self._orig_save = RE.load_config, RE.save_config

    def tearDown(self):
        RE.load_config, RE.save_config = self._orig_load, self._orig_save

    def _engine(self, cfg):
        RE.load_config = lambda: dict(cfg)
        RE.save_config = lambda c: self.saved.update({"cfg": c})
        return RE.RuntimeEngine(cfg=dict(cfg))

    def test_a1_fence边距持久化与钳位(self):
        eng = self._engine({"grind": {"fence_margin_px": 80}})
        r = eng._update_params({"fence": {
            "fence_margin_px": 5,              # < 20 → 钳到 20
            "fence_left_margin_px": 120,
            "fence_right_margin_px": None,     # 留空 → 跟随通用
            "fence_release_extra_px": 999,     # > 300 → 钳到 300
        }})
        self.assertIn("fence_margin_px", r["changed"])
        cfg = self.saved["cfg"]["grind"]
        self.assertEqual(cfg["fence_margin_px"], 20)
        self.assertEqual(cfg["fence_left_margin_px"], 120)
        self.assertIsNone(cfg["fence_right_margin_px"])
        self.assertEqual(cfg["fence_release_extra_px"], 300)

    def test_a2_fence非法值拒绝(self):
        eng = self._engine({"grind": {}})
        r = eng._update_params({"fence": {
            "fence_margin_px": "NaN",
            "fence_release_extra_px": "abc",
        }})
        self.assertEqual(r["changed"], [], "NaN/非法字符串必须整体拒绝")
        self.assertNotIn("cfg", self.saved)

    def test_a3_custom_bounds合法写入与恢复默认(self):
        eng = self._engine({"grind": {"custom_fence_bounds":
                                      {"211040000": {"1": [-300, 1200]}}}})
        r = eng._update_params({"custom_fence_bounds": {
            "211040000": {"1": [-300, 1200], "2": None},   # #2 恢复默认
            "999": None,                                    # 整图恢复默认
        }})
        self.assertTrue(r["ok"])
        cb = self.saved["cfg"]["grind"]["custom_fence_bounds"]
        self.assertEqual(cb.get("211040000", {}).get("1"), [-300, 1200])
        self.assertNotIn("2", cb.get("211040000", {}))
        self.assertNotIn("999", cb)

    def test_a4_custom_bounds_lo_ge_hi拒绝(self):
        eng = self._engine({"grind": {}})
        eng._logs = []
        r = eng._update_params({"custom_fence_bounds": {
            "211040000": {"1": [1200, -300],       # lo >= hi → 拒绝
                          "2": [50, 50]},          # 相等 → 拒绝
        }})
        self.assertTrue(r["ok"])
        self.assertNotIn("cfg", self.saved)
        self.assertGreaterEqual(len(eng._logs), 2, "拒绝时必须给操作员告警")

    def test_a5_snapshot_fence_cfg回显(self):
        eng = self._engine({"grind": {"fence_margin_px": 65,
                                      "custom_fence_bounds": {"211040000": {"1": [0, 900]}}},
                            "last_map_id": 211040000})
        st = eng.snapshot()
        fc = st.get("fence_cfg") or {}
        self.assertEqual(fc.get("fence_margin_px"), 65)
        self.assertEqual(fc.get("custom_fence_bounds", {}).get("211040000", {}).get("1"),
                         [0, 900])
        self.assertEqual(str(fc.get("map_id")), "211040000")


# ================================================================ B. 小地图 / Kalman
class _DummyGraph:
    minimap_meta = {}
    map_id = 0


def _textured_canvas(w=96, h=72):
    gx = np.arange(w, dtype=np.float32)[None, :]
    gy = np.arange(h, dtype=np.float32)[:, None]
    base = (gx * 3.0 + gy * 5.0) % 251.0
    noise = (np.sin(gx * 0.7) * 12 + np.cos(gy * 0.9) * 12)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


class TestVyConsensus(unittest.TestCase):
    def _locator(self):
        loc = MinimapLocator(_DummyGraph())
        loc._canvas_gray = _textured_canvas()
        loc._last_scale = 1.0
        loc._last_scale_used = 1.0
        loc._last_offset = (0.0, 0.0)
        loc._scale_cache.clear()
        return loc

    def _frame_at(self, loc, dx, dy, vw=40, vh=30):
        padded = loc._scaled_padded(1.0)
        p = loc.pad_px
        x0 = p + int(dx)
        y0 = p + int(dy)
        return padded[y0:y0 + vh, x0:x0 + vw].copy()

    def test_b1_跳变需3帧共识才采纳(self):
        loc = self._locator()
        frame = self._frame_at(loc, 0, 12)      # 纵向跳 12px（> VY_JUMP_MAX=3）
        # 第 1、2 帧：沿用旧 offset（y=0）
        for i in range(2):
            off, score, reason = loc._match_offset(frame, 0, 0, 40, 30)
            self.assertEqual(off[1], 0.0, f"第{i+1}帧未到 3 帧共识，y 必须沿用旧值")
            self.assertEqual(loc._last_offset[1], 0.0)
        # 第 3 帧：共识达成 → 采纳新 y
        off, score, _ = loc._match_offset(frame, 0, 0, 40, 30)
        self.assertEqual(off[1], 12.0, "连续 3 帧一致后必须采纳新 offset")
        self.assertEqual(loc._last_offset[1], 12.0)
        self.assertGreaterEqual(getattr(loc, "vy_jump_suppressed", 0), 2)

    def test_b2_共识链断裂重新计数(self):
        loc = self._locator()
        f12 = self._frame_at(loc, 0, 12)
        f17 = self._frame_at(loc, 0, 17)        # 与 12 差 5 > VY_JUMP_TOL=2
        for _ in range(2):
            loc._match_offset(f12, 0, 0, 40, 30)
        loc._match_offset(f17, 0, 0, 40, 30)    # 链断 → 重新计数
        off, _, _ = loc._match_offset(f12, 0, 0, 40, 30)
        self.assertEqual(off[1], 0.0, "断链后不满 3 帧 → 仍沿用旧 y")

    def test_b3_小步移位不进抑制(self):
        loc = self._locator()
        frame = self._frame_at(loc, 0, 2)       # dy=2 ≤ VY_JUMP_MAX
        off, _, _ = loc._match_offset(frame, 0, 0, 40, 30)
        self.assertEqual(off[1], 2.0, "阈值内的正常移位必须直接采纳")
        self.assertIsNone(getattr(loc, "_vy_pending_seq", None))


class TestTapImpulse(unittest.TestCase):
    def test_c1_原子平移_不动速度与时间(self):
        kf = XKalman()
        kf.step(0.0, 100.0)
        v0, t0 = kf.v, kf.t
        x = kf.apply_tap_impulse(7.5)
        self.assertAlmostEqual(x, 107.5, places=6)
        self.assertAlmostEqual(kf.v, v0, places=6)
        self.assertEqual(kf.t, t0, "脉冲不是观测，绝不更新 t")
        self.assertEqual(kf.impulses, 1)

    def test_c2_负脉冲与后续测量融合(self):
        kf = XKalman()
        kf.step(0.0, 200.0)
        kf.apply_tap_impulse(-30.0)
        x = kf.step(0.025, 170.0)
        self.assertAlmostEqual(x, 170.0, delta=3.0, msg="脉冲后下一帧测量照常融合")

    def test_c3_未初始化与非法值无操作(self):
        kf = XKalman()
        self.assertIsNone(kf.apply_tap_impulse(5.0))
        kf.step(0.0, 100.0)
        self.assertAlmostEqual(kf.apply_tap_impulse(float("nan")), 100.0)
        self.assertAlmostEqual(kf.apply_tap_impulse(float("inf")), 100.0)
        self.assertAlmostEqual(kf.apply_tap_impulse("abc"), 100.0)
        self.assertEqual(kf.impulses, 0)

    def test_c4_locator委托与kf关闭(self):
        loc = MinimapLocator(_DummyGraph())
        self.assertIsNone(loc.apply_tap_impulse(3.0), "kf_enabled=False → 无操作")
        loc2 = MinimapLocator(_DummyGraph(), kf_enabled=True)
        loc2._kf.step(0.0, 500.0)
        self.assertAlmostEqual(loc2.apply_tap_impulse(2.5), 502.5)


# ================================================================ D. 起跳锁定
class _Node:
    def __init__(self, nid, x_min, x_max, y=500.0):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.length = float(x_max) - float(x_min)

    @property
    def center_x(self):
        return (self.x_min + self.x_max) / 2.0

    def surface_y_at(self, x):
        return self.y


class _Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return ()

    def walk_siblings(self, pid, wx):
        return {int(pid)}


class _RecDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k))

    def ups(self):
        return [k for a, k in self.events if a == "up"]


class _RC:
    jump_key = "space"

    def __init__(self, graph, world):
        self.drv = _RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self._w = list(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        return 6


class _Anchor:
    def __init__(self, x, y=400.0):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


class _Rope:
    def __init__(self, x):
        self.x = x


def _make_session(world=(700.0, -216.0), rope=787.0):
    g = _Graph([_Node(6, 372.0, 1061.0)])
    rc = _RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (_Anchor(660.0), _Rope(660.0), tuple(world))
    s.st.held_dir = None
    s._dropped_layer = lambda: False
    s._grab_retry = 0
    s._hold_miss = 0
    s._hold_verified = False
    s._grab_lock_until = 0.0
    s._jump_screen_diff = None
    s._jump_world_resid = None
    s._pending_air_key = None
    s._air_hold_sec = 0.17
    s._settle_done = True
    s._micro_done_at = 0.0
    return s


class TestPostJumpLockout(unittest.TestCase):
    CONST = 0.15

    def test_d1_常量与两条JUMPHOLD边都设锁定(self):
        import inspect
        from src.engine.climb_fsm import ClimbSession
        self.assertAlmostEqual(ClimbSession.POST_JUMP_LOCK_SEC, self.CONST)
        src = inspect.getsource(ClimbSession)
        hits = src.count("_grab_lock_until = now + self.POST_JUMP_LOCK_SEC")
        self.assertGreaterEqual(hits, 2,
                                f"普通起跳与梯子起跳两条 JUMP→HOLD 边都要设锁定（现 {hits} 处）")

    def test_d2_梯子路径起跳即锁定(self):
        s = _make_session()
        s.st.rope_world_x = 700.0               # 绳正头顶（resid_eff≈0，不走跑跳分支）
        s._off_edge_dx = 0.0
        now = time.perf_counter()
        s.st.phase = "JUMP"
        s.st.t_phase = now - 1.0
        s.st.jump_done = True
        s._settle_done = True
        s._micro_key = None
        s._up_pressed = False
        s._up_at = now - 0.01
        s._ladder_jump_first = True
        s._ladder_up_at = now - 0.01
        s._tick_jump(now)                       # tick B：按住 ↑（_up_pressed=True）
        now2 = now + 0.02
        s._tick_jump(now2)                      # tick C：梯子分支 → HOLD
        self.assertEqual(str(s.st.phase), "HOLD")
        left = float(s._grab_lock_until) - now2
        self.assertGreater(left, self.CONST - 0.02,
                           f"梯子 JUMP→HOLD 必须带 ~150ms 锁定（余 {left*1000:.0f}ms）")
        self.assertTrue(any("抓绳锁定" in m for m in s.logs))

    def test_d3_普通起跳路径锁定不改(self):
        s = _make_session()
        s.st.rope_world_x = 700.0
        s._off_edge_dx = 0.0
        now = time.perf_counter()
        s.st.phase = "JUMP"
        s.st.t_phase = now - 1.0
        s.st.jump_done = False
        s._settle_done = True
        s._micro_key = None
        s._up_pressed = True                    # ↑ 已按住，只差按跳
        s._jump_at = now - 0.01
        s._tick_jump(now)                       # "2) 按跳"分支：设起跳锁定
        self.assertGreater(float(s._grab_lock_until) - now, self.CONST - 0.02)

    def test_d4_锁定窗内HOLD首帧不判空不松键(self):
        s = _make_session()
        s.st.phase = "HOLD"
        s.st.y0_world = -216.0
        s._visual_dx = lambda *a, **k: 195.0            # 实机同款假 HOLD 大偏差
        now = time.perf_counter()
        s._grab_lock_until = now + self.CONST           # 锁定窗内
        s._tick_hold(now)
        self.assertFalse(s._hold_verified, "锁定窗内不得完成首帧验证")
        self.assertEqual(int(s._hold_miss), 0)
        self.assertFalse(s.rc.drv.events, "锁定窗内绝不松键")
        self.assertEqual(str(s.st.phase), "HOLD")

    def test_d5_锁定过期后正常判空(self):
        s = _make_session()
        s.st.phase = "HOLD"
        s.st.y0_world = -216.0
        s._world = lambda: (700.0, -210.0)              # 已落地
        s._visual_dx = lambda *a, **k: 195.0
        now = time.perf_counter()
        s._grab_lock_until = now - 0.5                  # 锁已过期
        s._tick_hold(now)
        self.assertEqual(int(s._hold_miss), 1, "锁过期后应恢复假 HOLD 判定")


# ================================================================ E. 静态断言
class TestWebAndSource(unittest.TestCase):
    def _read(self, p):
        with open(os.path.join(ROOT, p), encoding="utf-8") as f:
            return f.read()

    def test_e1_index围栏控件(self):
        html = self._read("web/static/index.html")
        for i in ("inFenceMargin", "inFenceLeft", "inFenceRight", "inFenceRelease",
                  "inFencePid", "inFenceBounds", "btnFenceSave", "btnFenceClear"):
            self.assertIn(i, html, f"缺少控件 {i}")

    def test_e2_appjs围栏逻辑与SVG(self):
        js = self._read("web/static/app.js")
        self.assertIn("custom_fence_bounds", js)
        self.assertIn("lo < hi", js, "保存前必须校验 lo < hi")
        self.assertIn("围栏 ", js, "拓扑 SVG 围栏标注缺失")
        self.assertIn("fence_lo", js)

    def test_e3_runtime_fence分支(self):
        src = self._read("web/runtime_engine.py")
        self.assertIn('"fence_cfg"', src)
        self.assertIn('k == "fence"', src)
        self.assertIn('k == "custom_fence_bounds"', src)
        self.assertIn("lo < hi", src, "后端也必须校验 lo < hi")
        self.assertIn("max(20, fn)", src, "边距下限 20 与 grind_bot 同口径")

    def test_e4_local模式待切换项已标注(self):
        src = self._read("tools/calib_checklist.py")
        self.assertIn("capture_source", src)
        self.assertIn("input_sink", src)
        self.assertIn("input_sink='kvm'", src)


if __name__ == "__main__":
    unittest.main()
