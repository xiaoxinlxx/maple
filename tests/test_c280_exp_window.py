"""C-280 / D-229：经验三指标（总获得 / 平均时速 / 滑动窗口实时时速）与 EXP ROI 标定。

对应需求：「保留 total_gain 与 avg_exp_per_hour，新增 realtime_exp_per_hour（默认 300s 窗口）」，
并且**不阻塞主循环**：OCR 由独立 1Hz 线程完成，本文件只测数学与配置契约。
"""
from __future__ import annotations

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.vision.status_bar_reader import (ExperienceRateTracker,  # noqa: E402
                                          StatusBarReader, derive_roi_from_bars)

SHOT = os.path.join(ROOT, "logs", "_probe", "shot.png")


class TotalAndAverageTest(unittest.TestCase):
    def test_total_gain_and_average_rate(self):
        t = ExperienceRateTracker(window_sec=300.0)
        t.update(1000, 10.0, timestamp=0.0)          # 起点（不计入增量）
        t.update(1500, 15.0, timestamp=60.0)
        t.update(2000, 20.0, timestamp=120.0)
        self.assertEqual(t.total_gain, 1000, "总获得 = 各次增量之和")
        # 120s 拿到 1000 exp → 30000/h
        self.assertAlmostEqual(t.per_hour(120.0), 30000.0)
        self.assertAlmostEqual(t.avg_per_hour(120.0), 30000.0, "avg 是 per_hour 的语义别名")

    def test_rate_none_before_first_sample(self):
        t = ExperienceRateTracker()
        self.assertIsNone(t.per_hour(10.0))
        self.assertIsNone(t.realtime_per_hour(10.0))

    def test_level_up_rollover_counts_remaining_of_old_level(self):
        t = ExperienceRateTracker()
        t.update(9000, 90.0, timestamp=0.0)          # 满级前 90%
        t.update(500, 5.0, timestamp=10.0)           # 升级后新等级的 500
        # 估算旧级上限 = 9000/0.9 = 10000 → 剩余 1000 + 新级 500 = 1500
        self.assertEqual(t.total_gain, 1500)

    def test_outlier_is_rejected(self):
        t = ExperienceRateTracker()
        t.update(1000, 10.0, timestamp=0.0)
        # 经验倒退但百分比没倒退（同级内不可能）→ OCR 离群，整条丢弃
        t.update(900, 12.0, timestamp=1.0)
        self.assertEqual(t.total_gain, 0)
        self.assertEqual(t.rejected, 1)
        # 经验不变是合法状态（挂机没打死怪），不该计入 rejected
        t.update(1000, 10.0, timestamp=2.0)
        self.assertEqual(t.rejected, 1)
        t.update(10 ** 9, 50.0, timestamp=3.0)       # 离谱跳变 → 仍拒绝
        self.assertEqual(t.total_gain, 0)
        self.assertGreaterEqual(t.rejected, 2)

    def test_negative_and_percent_bounds_rejected(self):
        t = ExperienceRateTracker()
        t.update(-5, 10.0, timestamp=0.0)
        t.update(100, 120.0, timestamp=1.0)          # 百分比 >=100 不合法
        self.assertIsNone(t.started_at, "非法样本连起点都不该建立")


class RealtimeWindowTest(unittest.TestCase):
    def test_realtime_uses_only_recent_window(self):
        tr = ExperienceRateTracker(window_sec=300.0, min_span_sec=5.0)
        # 0~600s 之间匀速：每 60s +1000
        for i in range(11):
            tr.update(1000 * i, 1.0 * i, timestamp=float(i * 60))
        rt = tr.realtime_per_hour(600.0)
        # 窗口中只剩最近 300s（±1 个锚点）→ 速率应仍接近 60000/h，而不是被更早的样本稀释
        self.assertIsNotNone(rt)
        self.assertGreater(rt, 45000.0)
        self.assertLess(rt, 75000.0)

    def test_realtime_detects_recent_slowdown(self):
        # 窗口 120s：足够短，能只看到"最近变慢"那一段
        tr = ExperienceRateTracker(window_sec=120.0, min_span_sec=5.0)
        # 前 10 分钟每小时 36000，最近 3 分钟几乎不动
        ts = 0.0
        exp = 0
        for _ in range(10):
            exp += 600
            ts += 60.0
            tr.update(exp, 1.0, timestamp=ts)
        last = exp
        for _ in range(3):
            exp += 10
            ts += 60.0
            tr.update(exp, 1.0, timestamp=ts)
        avg = tr.per_hour(ts)
        rt = tr.realtime_per_hour(ts)
        self.assertIsNotNone(rt)
        self.assertLess(rt, avg, "最近变慢时，实时时速必须低于会话平均")
        self.assertLess(rt, 3000.0, "窗口内几乎不涨经验，实时时速必须显著降下来")
        self.assertGreater(avg, 20000.0, "会话平均仍被早期的高速段拉高")

    def test_realtime_none_until_min_span(self):
        tr = ExperienceRateTracker(window_sec=300.0, min_span_sec=30.0)
        tr.update(100, 1.0, timestamp=0.0)
        tr.update(200, 2.0, timestamp=10.0)
        self.assertIsNone(tr.realtime_per_hour(10.0), "跨度过短不许编造速率")

    def test_samples_are_pruned(self):
        tr = ExperienceRateTracker(window_sec=60.0, min_span_sec=1.0)
        for i in range(20):
            tr.update(1000 + 100 * i, 1.0 + i * 0.01, timestamp=float(i * 10))
        self.assertLessEqual(len(tr.samples), 10, "60s 窗口里只该保留 ~7 个样本 + 1 个锚点")

    def test_stats_has_all_three_metrics(self):
        tr = ExperienceRateTracker()
        tr.update(100, 1.0, timestamp=0.0)
        tr.update(700, 2.0, timestamp=60.0)
        st = tr.stats(60.0)
        for k in ("total_gain", "avg_exp_per_hour", "realtime_exp_per_hour",
                  "elapsed_sec", "window_sec", "samples", "rejected"):
            self.assertIn(k, st)
        self.assertEqual(st["total_gain"], 600)


class RoiCalibrationTest(unittest.TestCase):
    """真实配置契约：三条色条同排，ROI 必须能盖住 文字 + 三条。"""

    def _cfg(self) -> dict:
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
            return json.load(fh)

    def test_status_bars_has_three_rects(self):
        bars = self._cfg().get("status_bars") or {}
        for key in ("hp_rect", "mp_rect", "exp_rect"):
            self.assertIn(key, bars, f"{key} 必须在 status_bars 里（C-280 实测三条同排）")
            self.assertEqual(len(bars[key]), 4)

    def test_configured_roi_survives_resolve(self):
        cfg = self._cfg()
        roi = (cfg.get("status_bar_ocr") or {}).get("roi")
        self.assertIsInstance(roi, dict, "status_bar_ocr.roi 应已按真机截图标定")
        got = StatusBarReader.resolve_roi((768, 1366, 3), roi)
        self.assertIsNotNone(got, "标定 ROI 必须能在 1366x768 上解析出来")
        x, y, w, h = got
        bars = cfg["status_bars"]
        for key in ("hp_rect", "mp_rect", "exp_rect"):
            bx, by, bw, bh = bars[key]
            self.assertGreaterEqual(bx, x)
            self.assertGreaterEqual(by, y)
            self.assertLessEqual(bx + bw, x + w)
            self.assertLessEqual(by + bh, y + h, f"{key} 必须落在 OCR ROI 内")

    def test_derive_roi_from_bars_covers_all_three(self):
        bars = self._cfg()["status_bars"]
        roi = derive_roi_from_bars(bars, (768, 1366, 3))
        self.assertIsNotNone(roi)
        self.assertIsNone(derive_roi_from_bars({}, (768, 1366, 3)), "没有矩形就不许瞎猜")
        x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
        for key in ("hp_rect", "mp_rect", "exp_rect"):
            bx, by, bw, bh = bars[key]
            self.assertLessEqual(bx + bw, x + w)
            self.assertLessEqual(by + bh, y + h)

    def test_roi_scales_with_frame_size(self):
        roi = self._cfg()["status_bar_ocr"]["roi"]      # 1366x768 标定
        half = StatusBarReader.resolve_roi((384, 683, 3), roi)
        full = StatusBarReader.resolve_roi((768, 1366, 3), roi)
        self.assertIsNotNone(half)
        self.assertLess(half[2], full[2], "换分辨率时 ROI 应按 frame_w/h 等比缩放")


class DecoupleTest(unittest.TestCase):
    """EXP OCR 必须能在独立线程里跑，且不改主循环节奏。"""

    def test_worker_imports_and_config_defaults(self):
        from src.engine.status_ocr import StatusOcrWorker, resolve_config
        cfg = resolve_config(None)
        self.assertTrue(cfg["enabled"])
        self.assertFalse(cfg["ocr_hp_mp"], "稳定运行时只认 EXP 行，HP/MP 走色条")
        self.assertGreaterEqual(cfg["max_fail"], 1)
        self.assertTrue(hasattr(StatusOcrWorker, "snapshot"))

    def test_worker_snapshot_has_three_metrics(self):
        from src.engine.status_ocr import StatusOcrWorker

        class _V:                      # 假视觉线程：不提供帧 → 线程只报"没有可用帧"
            def latest_frame(self):
                return None

            def latest_frame_age(self):
                return 99.0

        w = StatusOcrWorker(_V(), bars_cfg={}, ocr_cfg={"enabled": False}, log=lambda *_: None)
        st = w.snapshot()
        for k in ("total_gain", "avg_exp_per_hour", "realtime_exp_per_hour",
                  "ok", "reason", "exp_percent"):
            self.assertIn(k, st)
        self.assertFalse(st["ok"])


@unittest.skipUnless(os.path.isfile(SHOT), "缺少真机截图 logs/_probe/shot.png")
class RealFrameOcrTest(unittest.TestCase):
    """真机截图端到端：EXP 1101614 / 25.30%，HP/MP 色条 52.8% / 75.2%。"""

    def test_ocr_reads_exp_and_bars_from_real_frame(self):
        try:
            import cv2
            import numpy as np
        except Exception:                                   # pragma: no cover
            self.skipTest("缺 cv2/numpy")
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
            cfg = json.load(fh)
        img = cv2.imdecode(np.fromfile(SHOT, dtype="uint8"), cv2.IMREAD_COLOR)
        reader = StatusBarReader()
        rd = reader.read(img, cfg["status_bar_ocr"]["roi"], run_ocr=True, ocr_hp_mp=False)
        self.assertTrue(rd.roi_valid)
        self.assertTrue(rd.layout_confident, "三条色条应被连通域识别出来")
        self.assertEqual(rd.exp_current, 1101614)
        self.assertAlmostEqual(rd.exp_percent, 25.3, places=1)
        self.assertAlmostEqual(rd.hp_bar_percent, 52.8, places=0)
        self.assertAlmostEqual(rd.mp_bar_percent, 75.2, places=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
