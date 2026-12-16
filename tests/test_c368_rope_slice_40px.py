"""C-368：211040000 40px 带真 Alpha 绳切片 + middle_segment 默认 40px + 实机截图校验。"""
from __future__ import annotations

import json
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.rope_sensor import RopeSensor                # noqa: E402
from src.vision.masked_template import (                     # noqa: E402
    HEAD_SCORE_HIGH, load_template_png, match_head_roi, templates_for)
from tools.extract_rope_templates import middle_segment      # noqa: E402


class TestC368RopeSlice40px(unittest.TestCase):
    def test_middle_segment_defaults_to_40px_and_keeps_alpha(self):
        img = np.zeros((240, 16, 4), dtype=np.uint8)
        img[20:220, 6:10, :3] = (90, 80, 150)
        img[20:220, 6:10, 3] = 255
        seg = middle_segment(img)
        self.assertEqual(seg.shape, (40, 16, 4))
        self.assertEqual(int((seg[:, :, 3] == 255).sum()), 160)
        self.assertEqual(int((seg[:, :, 3] == 0).sum()), 480)

    def test_index_211040000_bound_to_40px_with_true_alpha(self):
        idx_path = os.path.join(ROOT, "assets", "templates", "ropes", "index.json")
        with open(idx_path, encoding="utf-8") as fp:
            data = json.load(fp)
        m211 = (data.get("maps") or {}).get("211040000") or {}
        ropes = m211.get("ropes") or {}
        self.assertTrue(ropes, "211040000 ropes 绑定不应为空")
        for rid in ("0", "4", "11"):
            self.assertEqual(ropes.get(rid), "shot_211040000_rope_40")
        meta = (data.get("templates") or {}).get("shot_211040000_rope_40") or {}
        self.assertTrue(32 <= int(meta.get("height", 0)) <= 48)
        tpl_path = os.path.join(ROOT, meta["path"])
        raw = cv2.imdecode(np.fromfile(tpl_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(raw)
        self.assertEqual(raw.shape[2], 4)
        self.assertTrue(32 <= raw.shape[0] <= 48)
        self.assertGreaterEqual(int((raw[:, :, 3] == 255).sum()), 40)
        self.assertGreater(int((raw[:, :, 3] == 0).sum()), 0, "背景区应为真透明 alpha=0")

    def test_head_roi_match_synthetic_snow_and_dark(self):
        tpls = templates_for(211040000, rope_id=4, limit=3)
        self.assertTrue(tpls)
        t = tpls[0]
        for bg in (235, 28):
            frame = np.full((768, 1366, 3), bg, dtype=np.uint8)
            x0, y0 = 700 - t.w // 2, 490
            af = (t.alpha.astype(np.float32) / 255.0)[:, :, None]
            roi = frame[y0:y0 + t.h, x0:x0 + t.w].astype(np.float32)
            frame[y0:y0 + t.h, x0:x0 + t.w] = (
                t.image.astype(np.float32) * af + roi * (1.0 - af)
            ).astype(np.uint8)
            rs = RopeSensor(None, lambda f=frame: f,
                            map_id_fn=lambda: 211040000, rope_id_fn=lambda: 4)
            hit = rs.head_roi_match(frame, (700.0, 600.0), expect_x=700)
            self.assertIsNotNone(hit, f"bg={bg} 应命中")
            score, ddx = hit
            self.assertGreaterEqual(score, HEAD_SCORE_HIGH, f"bg={bg} 分数={score:.3f}")
            self.assertLessEqual(abs(ddx), 2.0, f"bg={bg} ΔX={ddx}")

    def test_head_roi_match_on_real_211040000_screenshot(self):
        shot_path = os.path.join(ROOT, "logs", "_probe", "shot.png")
        if not os.path.exists(shot_path):
            self.skipTest("logs/_probe/shot.png 不存在")
        f = cv2.imdecode(np.fromfile(shot_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(f)
        rs = RopeSensor(None, lambda: f, map_id_fn=lambda: 211040000, rope_id_fn=lambda: 4)
        for rx, fy in ((673.5, 700.0), (727.5, 620.0), (775.0, 620.0)):
            hit = rs.head_roi_match(f, (rx, fy), expect_x=int(rx))
            self.assertIsNotNone(hit)
            score, ddx = hit
            self.assertGreaterEqual(score, HEAD_SCORE_HIGH,
                                    f"实机绳 x={rx} fy={fy} score={score:.3f}")
            self.assertLessEqual(abs(ddx), 2.0, f"实机绳 x={rx} fy={fy} ΔX={ddx}")
        # 天空空白区负样本不应误报 >= 0.70
        neg = rs.head_roi_match(f, (300.0, 300.0), expect_x=300)
        self.assertTrue(neg is None or neg[0] < HEAD_SCORE_HIGH, f"天空误报: {neg}")

    def test_index_211040000_uvc_variant_40px_and_rope_sensor_load(self):
        idx_path = os.path.join(ROOT, "assets", "templates", "ropes", "index.json")
        with open(idx_path, encoding="utf-8") as fp:
            data = json.load(fp)
        meta = (data.get("templates") or {}).get("shot_211040000_rope_uvc_40") or {}
        self.assertEqual(int(meta.get("width", 0)), 16)
        self.assertEqual(int(meta.get("height", 0)), 40)
        tpl_path = os.path.join(ROOT, meta["path"])
        raw = cv2.imdecode(np.fromfile(tpl_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(raw)
        self.assertEqual(raw.shape, (40, 16, 4))
        self.assertEqual(int((raw[:, :, 3] == 255).sum()), 240)
        self.assertEqual(int((raw[:, :, 3] == 0).sum()), 400)

        tpls = templates_for(211040000, rope_id=4, limit=3)
        names = [os.path.basename(t.path) for t in tpls]
        self.assertIn("shot_211040000_rope_40.png", names)
        self.assertIn("shot_211040000_rope_uvc_40.png", names)

        uvc_tpl = next(t for t in tpls if os.path.basename(t.path) == "shot_211040000_rope_uvc_40.png")
        for bg in (235, 28):
            frame = np.full((768, 1366, 3), bg, dtype=np.uint8)
            x0, y0 = 700 - uvc_tpl.w // 2, 490
            af = (uvc_tpl.alpha.astype(np.float32) / 255.0)[:, :, None]
            roi = frame[y0:y0 + uvc_tpl.h, x0:x0 + uvc_tpl.w].astype(np.float32)
            frame[y0:y0 + uvc_tpl.h, x0:x0 + uvc_tpl.w] = (
                uvc_tpl.image.astype(np.float32) * af + roi * (1.0 - af)
            ).astype(np.uint8)
            rs = RopeSensor(None, lambda f=frame: f,
                            map_id_fn=lambda: 211040000, rope_id_fn=lambda: 4)
            hit = rs.head_roi_match(frame, (700.0, 600.0), expect_x=700)
            self.assertIsNotNone(hit, f"UVC variant bg={bg} 应命中")
            self.assertGreaterEqual(hit[0], HEAD_SCORE_HIGH)
            self.assertLessEqual(abs(hit[1]), 2.0)


if __name__ == "__main__":
    unittest.main()
