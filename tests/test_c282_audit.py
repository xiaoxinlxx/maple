"""C-282：性能与稳定性自检（对照 SKILL.md 五块）的四个补齐项。

G1  怪物帧间小 ROI 模板补帧（motion_fill）—— YOLO 间隔帧不再沿用旧 bbox；
G2  独立视觉朝向估计 + 控制层连续确认采纳（防击退背身空打）；
G3  override_active 冻结控制循环 + 恢复沿全量清残留（不再和网页小游戏抢键盘）；
G4  pause/resume 重置对称化（控制台路径与 F10 路径同口径，恢复沿也清理）。
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.vision.motion_fill import fill_detections, DEFAULTS
from src.vision.yolo_detector import Detection


def _frame_with_rect(size=(120, 160), rect=(40, 40, 30, 30), base=180):
    """灰度图：黑底 + 一个**带横向纹理**的矩形（纯色块 NCC 无方差，必 0 分）。"""
    img = np.zeros(size, dtype=np.uint8)
    x, y, w, h = rect
    gx = np.linspace(base, base + 40, w)
    gy = np.linspace(0, 25, h)
    patch = (gx[None, :] + gy[:, None]).astype(np.uint8)
    img[y:y + h, x:x + w] = patch
    return img


def _det(x, y, w=30, h=30, name="mob", score=0.9):
    return Detection(class_id=0, name=name, score=score,
                     bbox=(x, y, w, h), center=(x + w / 2.0, y + h / 2.0))


class MotionFillTest(unittest.TestCase):
    """G1：纯函数补帧 —— 位移检出 / 低分保留旧框 / 相机位移中位数。"""

    def test_shifted_rect_is_followed(self):
        prev = _frame_with_rect(rect=(40, 40, 30, 30))
        cur = _frame_with_rect(rect=(46, 43, 30, 30))       # 右移 6px 下移 3px
        out, cam_dx = fill_detections(cur, prev, [_det(40, 40)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].bbox, (46, 43, 30, 30))
        self.assertAlmostEqual(out[0].center[0], 61.0)
        self.assertAlmostEqual(out[0].center[1], 58.0)

    def test_low_score_keeps_old_box(self):
        # 当前帧与上一帧完全无关（黑图）→ 匹配分低 → 保留旧框
        prev = _frame_with_rect(rect=(40, 40, 30, 30))
        cur = np.zeros_like(prev)
        out, _ = fill_detections(cur, prev, [_det(40, 40)])
        self.assertEqual(out[0].bbox, (40, 40, 30, 30), "宁旧勿错")

    def test_camera_dx_is_median_of_shifts(self):
        prev = _frame_with_rect(rect=(30, 40, 20, 20))
        # 两个框同向位移 5px（相机滚动）→ dx 中位数 = 5
        # _frame_with_rect 只画一个矩形，手工拼两矩形帧
        prev = _frame_with_rect(rect=(30, 40, 20, 20))
        prev = np.maximum(prev, _frame_with_rect(rect=(90, 40, 20, 20)))
        cur = _frame_with_rect(rect=(35, 40, 20, 20))
        cur = np.maximum(cur, _frame_with_rect(rect=(95, 40, 20, 20)))
        out, cam_dx = fill_detections(cur, prev, [_det(30, 40, 20, 20), _det(90, 40, 20, 20)])
        self.assertEqual(cam_dx, 5)
        self.assertEqual(out[0].bbox, (35, 40, 20, 20))
        self.assertEqual(out[1].bbox, (95, 40, 20, 20))

    def test_shape_mismatch_returns_original(self):
        prev = _frame_with_rect((120, 160))
        cur = _frame_with_rect((100, 160))
        dets = [_det(40, 40)]
        out, cam = fill_detections(cur, prev, dets)
        self.assertEqual(out[0].bbox, (40, 40, 30, 30))
        self.assertIsNone(cam)

    def test_empty_dets_is_noop(self):
        prev = _frame_with_rect()
        out, cam = fill_detections(prev.copy(), prev, [])
        self.assertEqual(out, [])
        self.assertIsNone(cam)

    def test_too_small_template_is_kept(self):
        prev = _frame_with_rect(rect=(40, 40, 4, 4))
        dets = [_det(40, 40, 4, 4)]
        out, _ = fill_detections(prev.copy(), prev, dets)
        self.assertEqual(out[0].bbox, (40, 40, 4, 4))


class _StubSnap:
    def __init__(self, facing=None, conf=0.0):
        self.visual_facing = facing
        self.visual_facing_conf = conf


def _make_worker(cfg=None, cast_locked=False):
    """`ControlWorker.__new__` 桩：只装采纳/冻结逻辑需要的东西。"""
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = dict(cfg or {})
    w.facing = "right"
    w.dbg = {}
    w.logs = []
    w.log = lambda msg: w.logs.append(str(msg))
    w._vf_streak = 0
    w._override_active = False
    w._holding_attack = False
    w._held_attack_key = None
    w._active_skill_kind = ""
    w._attack_resume_at = 0.0
    w._chase = None
    w._cast_locked = lambda now: cast_locked
    w._release_moves = lambda: w.logs.append("release_moves")
    w._release_attack = lambda: w.logs.append("release_attack")
    w.states = []
    w._set_state = lambda s, why="": w.states.append((s, why))
    w._tp_reset = lambda why="": w.logs.append(f"tp_reset:{why}")
    return w


class FacingAdoptTest(unittest.TestCase):
    """G2：视觉朝向连续确认才翻转，CAST_LOCK 内不翻转。"""

    def test_three_consecutive_mismatches_flip(self):
        w = _make_worker()
        snap = _StubSnap("left", 0.8)
        w._adopt_visual_facing(snap, 100.0)
        w._adopt_visual_facing(snap, 100.0)
        self.assertEqual(w.facing, "right", "2 次不够")
        w._adopt_visual_facing(snap, 100.0)
        self.assertEqual(w.facing, "left")
        self.assertTrue(any("采纳视觉" in m for m in w.logs))

    def test_streak_resets_on_agree(self):
        w = _make_worker()
        bad = _StubSnap("left", 0.8)
        good = _StubSnap("right", 0.8)
        w._adopt_visual_facing(bad, 100.0)
        w._adopt_visual_facing(bad, 100.0)
        w._adopt_visual_facing(good, 100.0)      # 一致 → 清零
        w._adopt_visual_facing(bad, 100.0)
        self.assertEqual(w.facing, "right", "中断后重新计数")

    def test_zero_confidence_never_flips(self):
        w = _make_worker()
        snap = _StubSnap("left", 0.0)
        for _ in range(5):
            w._adopt_visual_facing(snap, 100.0)
        self.assertEqual(w.facing, "right", "置信分为 0（挥刀遮挡等）不采信")

    def test_cast_lock_blocks_flip(self):
        w = _make_worker(cast_locked=True)
        snap = _StubSnap("left", 0.8)
        for _ in range(5):
            w._adopt_visual_facing(snap, 100.0)
        self.assertEqual(w.facing, "right", "施法锁内不改向")

    def test_confirm_is_configurable(self):
        w = _make_worker({"visual_facing_confirm": 2})
        snap = _StubSnap("left", 0.8)
        w._adopt_visual_facing(snap, 100.0)
        w._adopt_visual_facing(snap, 100.0)
        self.assertEqual(w.facing, "left")


class OverrideFreezeTest(unittest.TestCase):
    """G3：接管沿冻结（松键+OVERRIDE），恢复沿全量清残留。"""

    def _w(self, flag=[False]):
        w = _make_worker()
        w.override_check = lambda: flag[0]
        return w, flag

    def test_rising_edge_freezes_and_releases(self):
        w, flag = self._w()
        w._holding_attack = True
        w._held_attack_key = "q"
        flag[0] = True
        self.assertTrue(w._poll_override(100.0))
        self.assertIn("release_moves", w.logs)
        self.assertIn("release_attack", w.logs)
        self.assertTrue(any(s == "OVERRIDE" for s, _ in w.states))
        self.assertTrue(w._override_active)

    def test_held_edge_stays_frozen(self):
        w, flag = self._w()
        flag[0] = True
        w._poll_override(100.0)
        w.logs.clear()
        self.assertTrue(w._poll_override(100.1))
        self.assertEqual(w.logs, [], "持续接管不重复松键/打日志")

    def test_falling_edge_resets_transient(self):
        w, flag = self._w()
        flag[0] = True
        w._poll_override(100.0)
        w._holding_attack = True
        w._active_skill_kind = "single"
        w._attack_resume_at = 123.0
        w.logs.clear()
        flag[0] = False
        self.assertFalse(w._poll_override(100.2))
        self.assertFalse(w._holding_attack)
        self.assertIsNone(w._held_attack_key)
        self.assertEqual(w._active_skill_kind, "")
        self.assertEqual(w._attack_resume_at, 0.0)
        self.assertTrue(any("已清零" in m for m in w.logs), "恢复沿有 _tp_reset")

    def test_no_check_callable_returns_false(self):
        w = _make_worker()
        w.override_check = None
        self.assertFalse(w._poll_override(100.0))
        self.assertFalse(w._override_active)


class PauseSymmetryTest(unittest.TestCase):
    """G4：两条暂停路径（控制台 / F10）的恢复沿都要清残留（源码级）。"""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8") as fh:
            cls.src = fh.read()

    def test_console_pause_path_resets_both_edges(self):
        i = self.src.index("def _poll_pause_request")
        seg = self.src[i:self.src.index("\n    def ", i)]
        self.assertIn('self._reset_transient("控制台暂停")', seg)
        self.assertIn('self._reset_transient("控制台恢复")', seg)

    def test_f10_path_resets_resume_edge(self):
        i = self.src.index("def _poll_pause_hotkey")
        seg = self.src[i:self.src.index("\n    def ", i)]
        self.assertIn('self._tp_reset("暂停")', seg)
        self.assertIn('self._reset_transient("F10 恢复")', seg,
                      "F10 恢复沿也必须清残留（旧实现只有暂停沿）")

    def test_reset_transient_clears_all(self):
        i = self.src.index("def _reset_transient")
        seg = self.src[i:self.src.index("\n    def ", i)]
        for key in ("_release_attack()", "_release_moves()", "cast_until = 0.0",
                    "_holding_attack = False", "_held_attack_key = None",
                    "_active_skill_kind = \"\"", "_attack_resume_at = 0.0",
                    "_tp_reset(why)"):
            self.assertIn(key, seg, f"_reset_transient 必须清 {key}")

    def test_run_loop_freezes_on_override(self):
        self.assertIn("if self._poll_override(time.perf_counter()):\n                    continue", self.src,
                      "主循环必须在 paused 之后、snapshot 之前查接管")


class VisionWiringTest(unittest.TestCase):
    """G1/G2 视觉侧接线（源码级 + Snapshot 字段）。"""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8") as fh:
            cls.src = fh.read()

    def test_snapshot_has_new_fields(self):
        for f in ("fill_dx", "filled_count", "visual_facing", "visual_facing_conf"):
            self.assertIn(f + ":", self.src, f"Snapshot 缺 {f}")

    def test_fill_only_on_interval_frames(self):
        self.assertIn("fill_detections(", self.src)
        idx = self.src.index("fill_detections(")
        seg = self.src[max(0, idx - 600):idx]
        self.assertIn("n % self.yolo_every_n != 0", seg,
                      "补帧只允许在 YOLO 间隔帧（关键帧自带新框）")
        self.assertIn("except Exception:", self.src[idx:idx + 700],
                      "补帧异常必须兜底（退回旧框）")

    def test_facing_estimate_is_throttled(self):
        idx = self.src.index("self._hero_locator.find(frame")
        seg = self.src[max(0, idx - 500):idx]
        self.assertIn("_facing_next_at", seg, "朝向估计必须节流（~1s）")

    def test_snapshot_publishes_new_fields(self):
        for f in ("fill_dx=self._fill_cam_dx", "visual_facing=self._visual_facing"):
            self.assertIn(f, self.src)

    def test_run_grind_passes_cfg(self):
        with open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8") as fh:
            rg = fh.read()
        self.assertIn("fill_cfg=cfg.get(\"frame_fill\")", rg)
        self.assertIn("facing_cfg=cfg.get(\"visual_facing\")", rg)

    def test_config_has_new_blocks(self):
        import json
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fh:
            c = json.load(fh)
        self.assertTrue(c["frame_fill"]["enabled"])
        self.assertTrue(c["visual_facing"]["enabled"])
        self.assertGreaterEqual(c["visual_facing"]["confirm"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
