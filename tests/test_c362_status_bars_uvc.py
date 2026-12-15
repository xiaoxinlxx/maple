"""C-362：怀旧服实际端（双机 UVC 1366×768）血蓝条抗干扰识别与 --uvc 一键标定测试。

全部离线运行，不依赖真实采集卡与游戏窗口，不修改仓库根目录 config.json。
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from src.engine.potion_guard import PotionGuard
from src.net.frame_source import detect_game_client_rect
from src.vision.status_bars import BarsConfig, read_bars
from tools.calibrate_status_bars import (
    _draw_synthetic,
    detect_bars,
    grab_uvc_frame,
    write_status_bars_config,
)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _FakeUvcCapture:
    """离线假采集卡：首帧输出纯黑模拟冷启动，随后输出合成画面并记录 release()。"""

    def __init__(self, frame: np.ndarray, *, black_warmup: int = 1) -> None:
        self._frame = frame
        self._warmup = black_warmup
        self._reads = 0
        self.opened = True
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opened

    def set(self, prop: int, val: float) -> bool:
        self.props[int(prop)] = float(val)
        return True

    def get(self, prop: int) -> float:
        return self.props.get(int(prop), 0.0)

    def read(self):
        self._reads += 1
        if self._reads <= self._warmup:
            return True, np.zeros_like(self._frame)
        return True, self._frame.copy()

    def release(self) -> None:
        self.released = True
        self.opened = False


class TestRetroStatusBarsMjpg(unittest.TestCase):
    """1. 怀旧服紧邻血蓝条 + 白字黑边数字 + UVC MJPG 压缩精度与 <3ms 性能。"""

    HP_RECT = (465, 747, 167, 16)
    MP_RECT = (633, 747, 167, 16)

    def test_mjpg_outlined_digits_within_2pct_and_under_3ms(self):
        cfg = BarsConfig(hp_rect=self.HP_RECT, mp_rect=self.MP_RECT)
        levels = [
            (0.12, 0.98, "[323/2692]", "[1750/1785]"),
            (0.35, 0.15, "[942/2692]", "[268/1785]"),
            (0.58, 0.42, "[1561/2692]", "[750/1785]"),
            (0.80, 0.68, "[2153/2692]", "[1214/1785]"),
            (0.98, 0.88, "[2638/2692]", "[1571/1785]"),
        ]
        for hp_gt, mp_gt, hp_lbl, mp_lbl in levels:
            frame = _draw_synthetic(
                (1366, 768),
                list(self.HP_RECT),
                list(self.MP_RECT),
                hp_fill=hp_gt,
                mp_fill=mp_gt,
                adjacent_bevel=True,
                jpeg_quality=75,
                hp_label=hp_lbl,
                mp_label=mp_lbl,
            )
            if hp_gt >= 0.30 and mp_gt >= 0.30:
                got = detect_bars(frame, 0.80)
                self.assertIsNotNone(got["hp_rect"], f"hp 未检出 level={hp_gt}")
                self.assertIsNotNone(got["mp_rect"], f"mp 未检出 level={mp_gt}")
                self.assertNotIn("没找到同一行带的红/蓝配对", " ".join(got["warnings"]))
                # HP 与 MP 轨道严禁跨分隔缝重叠
                self.assertLessEqual(
                    got["hp_rect"][0] + got["hp_rect"][2],
                    got["mp_rect"][0] + 1,
                    f"检测到 HP/MP 跨缝重叠：{got}",
                )
            hp_v, mp_v = read_bars(frame, cfg)
            self.assertIsNotNone(hp_v)
            self.assertIsNotNone(mp_v)
            self.assertLessEqual(
                abs(hp_v - hp_gt), 0.02,
                f"HP 误差超 2%：gt={hp_gt:.3f} got={hp_v:.3f}",
            )
            self.assertLessEqual(
                abs(mp_v - mp_gt), 0.02,
                f"MP 误差超 2%：gt={mp_gt:.3f} got={mp_v:.3f}",
            )

        # 耗时预算校验（100 次采样均值必须 < 3.0ms）
        sample = _draw_synthetic(
            (1366, 768), list(self.HP_RECT), list(self.MP_RECT),
            hp_fill=0.58, mp_fill=0.42, adjacent_bevel=True, jpeg_quality=75,
            hp_label="[1561/2692]", mp_label="[750/1785]",
        )
        t0 = time.perf_counter()
        for _ in range(100):
            read_bars(sample, cfg, with_exp=True)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        self.assertLess(avg_ms, 3.0, f"read_bars 单帧均值超 3ms：{avg_ms:.3f}ms")


class TestOcclusionSafetyAndPotionGuard(unittest.TestCase):
    """2. 遮挡返回 None 安全门控与 PotionGuard 连续异常挂起/恢复联动。"""

    def setUp(self) -> None:
        self.cfg = BarsConfig(hp_rect=(465, 747, 167, 16), mp_rect=(633, 747, 167, 16))

    def test_popup_and_black_frame_return_none_not_zero(self):
        # 1) 纯黑切图帧 -> None
        black = np.zeros((768, 1366, 3), np.uint8)
        self.assertEqual(read_bars(black, self.cfg), (None, None))

        # 2) 均匀纯白弹窗盖住血/蓝条 -> None（绝不冒充 0%）
        white_popup = np.zeros((768, 1366, 3), np.uint8)
        white_popup[740:768, 450:820] = (248, 248, 248)
        self.assertEqual(read_bars(white_popup, self.cfg), (None, None))

        # 3) 异色（绿色/金色）提示弹窗盖住状态栏 -> None
        green_popup = np.zeros((768, 1366, 3), np.uint8)
        green_popup[740:768, 450:820] = (60, 210, 60)
        self.assertEqual(read_bars(green_popup, self.cfg), (None, None))

    def test_potion_guard_suspends_on_none_and_recovers(self):
        guard = PotionGuard({
            "eval_hz": 10.0,
            "min_valid": 0.02,
            "anomaly_frames": 5,
            "recover_frames": 3,
            "max_drop": 0.75,
        })
        popup = np.zeros((768, 1366, 3), np.uint8)
        popup[740:768, 450:820] = (245, 245, 245)

        now = 1.0
        for _ in range(5):
            hp, mp = read_bars(popup, self.cfg)
            self.assertIsNone(hp)
            self.assertIsNone(mp)
            res = guard.tick(
                hp=hp, mp=mp, now=now,
                hp_threshold=0.35, mp_threshold=0.15,
                hp_last_drink=0.0, mp_last_drink=0.0, cooldown_sec=0.6,
            )
            self.assertFalse(res["hp"])
            self.assertFalse(res["mp"])
            now += 0.15
        self.assertTrue(guard.hp.suspended)
        self.assertTrue(guard.mp.suspended)

        # 恢复正常画面后连续 3 帧有效读数解除挂起（未低于阈值则不乱喝，低于阈值才正常触发）
        valid = _draw_synthetic(
            (1366, 768), list(self.cfg.hp_rect), list(self.cfg.mp_rect),
            hp_fill=0.80, mp_fill=0.80, adjacent_bevel=True,
            hp_label="[2153/2692]", mp_label="[1428/1785]",
        )
        for _ in range(3):
            hp, mp = read_bars(valid, self.cfg)
            self.assertIsNotNone(hp)
            guard.tick(
                hp=hp, mp=mp, now=now,
                hp_threshold=0.35, mp_threshold=0.15,
                hp_last_drink=0.0, mp_last_drink=0.0, cooldown_sec=0.6,
            )
            now += 0.15
        self.assertFalse(guard.hp.suspended)
        self.assertFalse(guard.mp.suspended)


class TestRealProbeCapturesRegression(unittest.TestCase):
    """3. 若本地留有实机 UVC / 客户区抓帧样本，校验全轨道检出与精度。"""

    def test_probe_frames_if_present(self):
        cases = [
            ("logs/_probe/uvc_1080.png", True, (0.96, 1.01), (0.96, 1.01)),
            ("logs/_probe/uvc_live.png", True, (0.90, 0.96), (0.96, 1.01)),
            ("logs/_probe/shot.png", False, (0.506, 0.546), (0.731, 0.771)),
        ]
        for rel_path, need_crop, hp_rng, mp_rng in cases:
            full = os.path.join(ROOT, rel_path)
            if not os.path.isfile(full):
                continue
            im = cv2.imdecode(np.fromfile(full, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(im, rel_path)
            if need_crop and im.shape[:2] == (1080, 1920):
                r = detect_game_client_rect(im)
                self.assertIsNotNone(r, f"{rel_path} auto_crop 失败")
                rx, ry, rw, rh = r
                im = cv2.resize(im[ry:ry + rh, rx:rx + rw], (1366, 768))

            got = detect_bars(im, 0.80)
            self.assertIsNotNone(got["hp_rect"], f"{rel_path} 未检出 hp_rect")
            self.assertIsNotNone(got["mp_rect"], f"{rel_path} 未检出 mp_rect")
            self.assertNotIn("没找到同一行带的红/蓝配对", " ".join(got["warnings"]), rel_path)
            self.assertGreaterEqual(got["hp_rect"][2], 160, rel_path)
            self.assertLessEqual(got["hp_rect"][2], 172, rel_path)
            self.assertGreaterEqual(got["mp_rect"][2], 160, rel_path)
            self.assertLessEqual(got["mp_rect"][2], 172, rel_path)
            self.assertLessEqual(
                got["hp_rect"][0] + got["hp_rect"][2],
                got["mp_rect"][0] + 1,
                f"{rel_path} HP/MP 轨道重叠：{got}",
            )
            hp_v, mp_v = read_bars(
                im,
                BarsConfig(hp_rect=tuple(got["hp_rect"]), mp_rect=tuple(got["mp_rect"])),
            )
            self.assertIsNotNone(hp_v)
            self.assertIsNotNone(mp_v)
            self.assertTrue(hp_rng[0] <= hp_v <= hp_rng[1], f"{rel_path} hp={hp_v:.4f} out of {hp_rng}")
            self.assertTrue(mp_rng[0] <= mp_v <= mp_rng[1], f"{rel_path} mp={mp_v:.4f} out of {mp_rng}")


class TestUvcCalibrateAndAtomicWrite(unittest.TestCase):
    """4. calibrate_status_bars --uvc 抓取与 --write 合并写回测试。"""

    def test_grab_uvc_frame_applies_crop_skips_black_and_releases(self):
        client = _draw_synthetic(
            (1366, 768), [465, 747, 167, 16], [633, 747, 167, 16],
            hp_fill=0.70, mp_fill=0.55, adjacent_bevel=True,
            hp_label="[1884/2692]", mp_label="[982/1785]",
        )
        canvas_1080 = np.full((1080, 1920, 3), 25, np.uint8)
        canvas_1080[120:120 + 768, 200:200 + 1366] = client
        fake_cap = _FakeUvcCapture(canvas_1080, black_warmup=2)

        cfg = {
            "client_size": [1366, 768],
            "uvc": {
                "device_index": 2,
                "width": 1920,
                "height": 1080,
                "fps": 60,
                "fourcc": "MJPG",
                "auto_crop": False,
                "crop": [200, 120, 1366, 768],
                "output_size": [1366, 768],
            },
        }
        frame, meta = grab_uvc_frame(
            cfg, timeout_sec=3.0,
            open_fn=lambda _idx, _backend: fake_cap,
        )
        self.assertTrue(fake_cap.released, "UvcFrameSource 退出必须释放采集卡")
        self.assertEqual(meta["device_index"], 2)
        self.assertEqual(frame.shape, (768, 1366, 3))
        got = detect_bars(frame, 0.80)
        self.assertIsNotNone(got["hp_rect"])
        self.assertIsNotNone(got["mp_rect"])

    def test_write_status_bars_preserves_exp_and_potions_gate(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            seed = {
                "grind": {"potions": {"enabled": False, "hp_threshold": 0.35}},
                "status_bars": {
                    "hp_rect": [10, 10, 100, 12],
                    "mp_rect": [120, 10, 100, 12],
                    "exp_rect": [810, 747, 167, 16],
                    "fill_threshold": 0.4,
                    "note": "keep-me",
                },
            }
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(seed, fh)

            written = write_status_bars_config(
                cfg_path,
                {"hp_rect": [465, 747, 167, 16], "mp_rect": [633, 747, 167, 16]},
                frame_shape=(768, 1366, 3),
                source_label="uvc(dev=0)",
            )
            with open(cfg_path, encoding="utf-8") as fh:
                after = json.load(fh)
            self.assertEqual(written["hp_rect"], [465, 747, 167, 16])
            self.assertEqual(written["mp_rect"], [633, 747, 167, 16])
            self.assertEqual(after["status_bars"]["exp_rect"], [810, 747, 167, 16])
            self.assertEqual(after["status_bars"]["note"], "keep-me")
            self.assertFalse(after["grind"]["potions"]["enabled"])


if __name__ == "__main__":
    unittest.main()
