"""C-312 离线单元测试：tools/pick_uvc_crop.py。

覆盖：
1. 配置读取与 CLI 覆盖（device_index / device / device_name / width / height / fps / fourcc / crop / auto_crop）；
2. 自适应缩放比与显示坐标 ↔ 原始像素坐标严格换算、任意方向拉框规范化；
3. 键盘 1px/多步长微调（方向键调 x/y，I/K/J/L 与 W/S/A/D 调 h/w）及画幅边界钳位；
4. 1366/768 (1.7786) 宽高比偏差校验；
5. 1366x768 还原预览、config.json 参考框叠加（minimap / status_bars / bottom_bar / ocr_roi）与局部放大镜渲染；
6. 原子保存 uvc.crop 与可选关闭 uvc.auto_crop，以及离线主入口输出格式校验。
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import cv2
import numpy as np

from tools import pick_uvc_crop as picker


class TestPickUvcCrop(unittest.TestCase):
    def test_resolve_picker_uvc_cfg_defaults_and_overrides(self):
        cfg = {
            "uvc": {
                "device": 2,
                "device_name": "USB3.0 Capture",
                "width": 1920,
                "height": 1080,
                "fps": 60,
                "fourcc": "mjpg",
                "buffersize": 1,
                "crop": [345, 208, 1229, 768],
                "auto_crop": True,
            }
        }
        args = picker.build_parser().parse_args([])
        out = picker.resolve_picker_uvc_cfg(args, cfg)
        self.assertEqual(out["device_index"], 2)
        self.assertEqual(out["device_name"], "USB3.0 Capture")
        self.assertEqual((out["width"], out["height"], out["fps"]), (1920, 1080, 60))
        self.assertEqual(out["fourcc"], "MJPG")
        self.assertEqual(out["initial_crop"], (345, 208, 1229, 768))
        self.assertTrue(out["auto_crop"])

        # CLI 显式覆盖优先于 config.json
        args2 = picker.build_parser().parse_args([
            "--device", "1",
            "--width", "1280",
            "--height", "720",
            "--fps", "30",
            "--fourcc", "yuy2",
            "--save",
            "--disable-auto-crop",
        ])
        out2 = picker.resolve_picker_uvc_cfg(args2, cfg)
        self.assertEqual(out2["device_index"], 1)
        self.assertEqual((out2["width"], out2["height"], out2["fps"]), (1280, 720, 30))
        self.assertEqual(out2["fourcc"], "YUY2")
        self.assertTrue(args2.save)
        self.assertTrue(args2.disable_auto_crop)

        # device_index 优先于旧字段 device
        cfg_idx = {"uvc": {"device_index": 3, "device": 1, "crop": "auto"}}
        out3 = picker.resolve_picker_uvc_cfg(args, cfg_idx)
        self.assertEqual(out3["device_index"], 3)
        self.assertIsNone(out3["initial_crop"])

    def test_display_scale_and_coord_mapping(self):
        sc = picker.compute_display_scale(1920, 1080, max_w=1280, max_h=720)
        self.assertAlmostEqual(sc, 1280.0 / 1920.0, places=6)
        # 小画幅不放大
        self.assertEqual(picker.compute_display_scale(800, 600, max_w=1280, max_h=720), 1.0)

        # 显示坐标 ↔ 原始像素坐标
        rx, ry = picker.disp_to_raw(200, 100, sc, 1920, 1080)
        self.assertEqual((rx, ry), (300, 150))
        dx, dy = picker.raw_to_disp(rx, ry, sc)
        self.assertEqual((dx, dy), (200, 100))

        # 越界坐标钳位
        self.assertEqual(picker.disp_to_raw(-50, 9999, sc, 1920, 1080), (0, 1079))

        # 正向与反向拖拽规范化
        self.assertEqual(picker.normalize_drag_rect((100, 200), (499, 499), 1920, 1080), (100, 200, 400, 300))
        self.assertEqual(picker.normalize_drag_rect((499, 499), (100, 200), 1920, 1080), (100, 200, 400, 300))
        # 过小拖拽返回 None
        self.assertIsNone(picker.normalize_drag_rect((100, 100), (105, 105), 1920, 1080))

    def test_adjust_rect_and_keyboard_1px_fine_tune(self):
        rect = (345, 208, 1229, 768)
        # Windows 方向键：上/下/左/右微调 x/y
        self.assertEqual(picker.apply_key_to_rect(2490368, rect, 1920, 1080, step=1), (345, 207, 1229, 768))
        self.assertEqual(picker.apply_key_to_rect(2621440, rect, 1920, 1080, step=1), (345, 209, 1229, 768))
        self.assertEqual(picker.apply_key_to_rect(2424832, rect, 1920, 1080, step=1), (344, 208, 1229, 768))
        self.assertEqual(picker.apply_key_to_rect(2555904, rect, 1920, 1080, step=1), (346, 208, 1229, 768))

        # I/K/J/L 与 W/S/A/D 微调 h/w
        self.assertEqual(picker.apply_key_to_rect(ord("i"), rect, 1920, 1080, step=1), (345, 208, 1229, 767))
        self.assertEqual(picker.apply_key_to_rect(ord("k"), rect, 1920, 1080, step=1), (345, 208, 1229, 769))
        self.assertEqual(picker.apply_key_to_rect(ord("j"), rect, 1920, 1080, step=1), (345, 208, 1228, 768))
        self.assertEqual(picker.apply_key_to_rect(ord("l"), rect, 1920, 1080, step=1), (345, 208, 1230, 768))

        self.assertEqual(picker.apply_key_to_rect(ord("W"), rect, 1920, 1080, step=5), (345, 208, 1229, 763))
        self.assertEqual(picker.apply_key_to_rect(ord("S"), rect, 1920, 1080, step=5), (345, 208, 1229, 773))
        self.assertEqual(picker.apply_key_to_rect(ord("A"), rect, 1920, 1080, step=5), (345, 208, 1224, 768))
        self.assertEqual(picker.apply_key_to_rect(ord("D"), rect, 1920, 1080, step=5), (345, 208, 1234, 768))

        # 非微调键返回 None
        self.assertIsNone(picker.apply_key_to_rect(ord("x"), rect, 1920, 1080, step=1))

        # 边界钳位：左上不小于 0，右下不超出 frame_w/frame_h
        clamped = picker.adjust_rect((-20, -10, 500, 400), dx=-5, dy=-5, frame_w=640, frame_h=480)
        self.assertEqual(clamped, (0, 0, 500, 400))
        clamped2 = picker.adjust_rect((600, 450, 200, 200), frame_w=640, frame_h=480)
        self.assertEqual(clamped2, (440, 280, 200, 200))

    def test_format_aspect_status(self):
        st_exact = picker.format_aspect_status(1366, 768)
        self.assertTrue(st_exact["ok"])
        self.assertAlmostEqual(st_exact["diff_pct"], 0.0, places=4)
        self.assertIn("1.7786", st_exact["text"])

        st_1080 = picker.format_aspect_status(1920, 1080)
        self.assertTrue(st_1080["ok"])

        st_narrow = picker.format_aspect_status(1229, 768)
        self.assertFalse(st_narrow["ok"])
        self.assertLess(st_narrow["diff_pct"], -5.0)

    def test_collect_reference_boxes_and_render_preview_and_editor(self):
        cfg = {
            "recognition_exclusion_base_size": [1366, 768],
            "recognition_exclusion_regions": [
                {"label": "minimap_panel", "x": 0, "y": 0, "w": 240, "h": 195},
                {"label": "bottom_bar", "x": 0, "y": 698, "w": 1366, "h": 70},
            ],
            "minimap": {"x": 8, "y": 24, "w": 200, "h": 140},
            "status_bars": {
                "frame_w": 1366,
                "frame_h": 768,
                "hp_rect": [228, 725, 118, 12],
                "mp_rect": [356, 725, 118, 12],
                "exp_rect": [556, 756, 260, 8],
            },
            "status_bar_ocr": {
                "roi": {"x": 200, "y": 710, "w": 500, "h": 58},
            },
        }
        boxes = picker.collect_reference_boxes(cfg)
        labels = [b[0] for b in boxes]
        for expected in ("minimap_panel", "bottom_bar", "minimap", "HP", "MP", "EXP", "ocr_roi"):
            self.assertIn(expected, labels)

        raw = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        raw[100:868, 200:1566] = (90, 120, 150)

        preview = picker.build_preview_1366(raw, (200, 100, 1366, 768), cfg)
        self.assertEqual(preview.shape, (768, 1366, 3))
        self.assertEqual(preview.dtype, np.uint8)
        # 叠加层与顶部提示条必须实际绘制进画面
        plain = raw[100:868, 200:1566]
        self.assertGreater(int(np.abs(preview.astype(np.int16) - plain.astype(np.int16)).sum()), 0)

        # 放大镜与编辑画布（无 GUI 纯离屏渲染）
        lp = picker.render_loupe(raw, 200, 100, radius=20, zoom=4, title="TL")
        self.assertEqual(lp.shape, (164, 164, 3))

        sc = picker.compute_display_scale(1920, 1080, 1280, 720)
        canvas_idle = picker.render_editor_canvas(raw, (200, 100, 1366, 768), sc, cursor_raw=(300, 200), dragging=False)
        self.assertEqual(canvas_idle.shape, (720, 1280, 3))
        canvas_drag = picker.render_editor_canvas(raw, (200, 100, 1366, 768), sc, cursor_raw=(300, 200), dragging=True)
        self.assertEqual(canvas_drag.shape, (720, 1280, 3))

    def test_save_uvc_crop_to_config_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            orig = {
                "client_size": [1366, 768],
                "uvc": {
                    "device_index": 0,
                    "width": 1920,
                    "height": 1080,
                    "auto_crop": True,
                    "crop": [0, 0, 1366, 768],
                },
            }
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(orig, fh)

            # 仅改 crop，保留 auto_crop=True
            picker.save_uvc_crop_to_config(cfg_path, (345, 208, 1229, 768), disable_auto_crop=None)
            reloaded = picker.load_json_config(cfg_path)
            self.assertEqual(reloaded["client_size"], [1366, 768])
            self.assertEqual(reloaded["uvc"]["crop"], [345, 208, 1229, 768])
            self.assertTrue(reloaded["uvc"]["auto_crop"])

            # 同时关闭 auto_crop
            picker.save_uvc_crop_to_config(cfg_path, (277, 156, 1366, 768), disable_auto_crop=True)
            reloaded2 = picker.load_json_config(cfg_path)
            self.assertEqual(reloaded2["uvc"]["crop"], [277, 156, 1366, 768])
            self.assertFalse(reloaded2["uvc"]["auto_crop"])

    def test_main_offline_image_save_and_stdout_format(self):
        with tempfile.TemporaryDirectory() as td:
            img_path = os.path.join(td, "sample.png")
            cfg_path = os.path.join(td, "config.json")
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ok, enc = cv2.imencode(".png", img)
            self.assertTrue(ok)
            enc.tofile(img_path)
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump({"uvc": {"device_index": 0, "auto_crop": True}}, fh)

            buf = io.StringIO()
            with mock.patch.object(
                picker,
                "_edit_frozen_frame",
                return_value=("confirm", (345, 208, 1229, 768)),
            ), mock.patch.object(cv2, "destroyAllWindows"):
                with redirect_stdout(buf):
                    rc = picker.main([
                        "--image", img_path,
                        "--config", cfg_path,
                        "--save",
                        "--disable-auto-crop",
                    ])

            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("345,208,1229,768", out)
            self.assertIn("[345, 208, 1229, 768]", out)

            saved = picker.load_json_config(cfg_path)
            self.assertEqual(saved["uvc"]["crop"], [345, 208, 1229, 768])
            self.assertFalse(saved["uvc"]["auto_crop"])


if __name__ == "__main__":
    unittest.main()
