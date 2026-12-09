"""C-308：EXP OCR 解析与经验收益离群防护回归测试。

背景（`logs/grind_20261208_220347.log` & `logs/live_telemetry.json`）：
  831s 实测出现 `total_gain=418,454,652` / `avg_exp_per_hour=1.81B/h` / `exp_current=117766`
  （真实为 `1177666[27.05%]`）。根因三条：
  1. `_normalise_ocr_text` 抹掉空格 + `parse_ocr_lines` 贪婪正则 `EXP\\D*(\\d+).*?(\\d+(?:\\.\\d+)?)%`：
     - 漏识 `[` 时把 `EXP117766627.05%` 错拆成 `exp=11776662, pct=7.05%`；
     - 小数点带 `-` 噪声时（实拍 `uvc_1080.png` 为 `EXP250475[38-.23%]`）跳过 `38-.` 错拆成 `23.0%`。
  2. `ExperienceRateTracker` 对任意 `exp < last_exp and pct < last_pct` 均按升级回卷加满一整级经验，
     且缺少同级 `implied_max` 守恒与百分比增量一致性校验，单次跳变上限竟达 `max(10M, last_exp*20)`。
  3. `StatusOcrWorker` 未对外过滤被 tracker 拒绝的坏 `exp_current`。

纯离线；涉及真实图用例仅在文件存在时只读校验。
运行：`.venv\\Scripts\\python.exe -m unittest tests.test_c308_exp_ocr_guard -v`
"""
from __future__ import annotations

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.status_ocr import StatusOcrWorker                              # noqa: E402
from src.vision.status_bar_reader import (ExperienceRateTracker,               # noqa: E402
                                          StatusBarReader, StatusBarReading)

UVC_1080 = os.path.join(ROOT, "logs", "_probe", "uvc_1080.png")


class ParseOcrLinesTest(unittest.TestCase):
    """A. EXP 文本正则防错拆与噪声小数点修复。"""

    def test_bracketed_clean_and_noisy_decimal(self):
        p1 = StatusBarReader.parse_ocr_lines(["EXP 1101614[25.30%] "])
        self.assertEqual(p1["exp_current"], 1101614)
        self.assertAlmostEqual(p1["exp_percent"], 25.30, places=2)

        # 实拍 logs/_probe/uvc_1080.png 真实 OCR 输出：曾被错解析为 23.0%
        p2 = StatusBarReader.parse_ocr_lines(["EXP250475[38-.23%] "])
        self.assertEqual(p2["exp_current"], 250475)
        self.assertAlmostEqual(p2["exp_percent"], 38.23, places=2)

        # 实拍 logs/_probe/uvc_101.png 2x OCR 输出：横杠替代小数点
        p3 = StatusBarReader.parse_ocr_lines([" EXP 250564[38-24%] "])
        self.assertEqual(p3["exp_current"], 250564)
        self.assertAlmostEqual(p3["exp_percent"], 38.24, places=2)

    def test_glued_digits_without_bracket_are_rejected(self):
        # 漏识 `[` 导致数字粘连：绝不能贪婪拆成 11776662 + 7.05%
        p = StatusBarReader.parse_ocr_lines(["EXP117766627.05%"])
        self.assertNotIn("exp_current", p)
        self.assertNotIn("exp_percent", p)

        # 坏尾字符（% 被认成 8/X）同样拒收
        for bad in ("EXP117766627.058）", "EXP117708627-05X"):
            pb = StatusBarReader.parse_ocr_lines([bad])
            self.assertNotIn("exp_current", pb, f"{bad} 不应被误解析")

    def test_space_separated_fallback_works(self):
        # 保留空格后，无括号但有显式空格分隔的文本能准确拆出
        p = StatusBarReader.parse_ocr_lines(["EXP 1177666 27.05%]"])
        self.assertEqual(p["exp_current"], 1177666)
        self.assertAlmostEqual(p["exp_percent"], 27.05, places=2)


class ExperienceTrackerGuardTest(unittest.TestCase):
    """B. 经验追踪器防百万级假回卷、防丢位/插位、防冷启动污染、兼容死亡掉经验与真升级。"""

    def test_digit_drop_ping_pong_never_explodes(self):
        tr = ExperienceRateTracker(window_sec=300.0)
        tr.update(1_177_666, 27.05, timestamp=0.0)
        # 模拟 100 轮实测丢位抖动（1177666 <-> 117766，伴随百分比抖动 27.04/27.05）
        for i in range(1, 101):
            tr.update(117_766, 27.04, timestamp=float(i * 2 - 1))
            tr.update(1_177_666, 27.05, timestamp=float(i * 2))
        self.assertEqual(tr.total_gain, 0, "丢位乒乓绝不能触发假升级回卷")
        self.assertEqual(tr.last_exp, 1_177_666)
        self.assertGreaterEqual(tr.rejected, 100)

    def test_digit_insertion_and_high_place_glitches_rejected(self):
        tr = ExperienceRateTracker(window_sec=300.0)
        tr.update(1_177_666, 27.05, timestamp=0.0)
        # 1) 经验暴涨但百分比反而下降（丢 `[` 错拆典型症状）
        self.assertFalse(tr.update(11_776_662, 7.05, timestamp=1.0))
        # 2) 多读一位但百分比不变
        self.assertFalse(tr.update(11_776_666, 27.05, timestamp=2.0))
        # 3) 高位单字误识（+20,000 但百分比纹丝不动）
        self.assertFalse(tr.update(1_197_666, 27.05, timestamp=3.0))
        # 4) 同经验值但百分比突变成 23.0%
        self.assertFalse(tr.update(1_177_666, 23.00, timestamp=4.0))
        self.assertEqual(tr.total_gain, 0)
        self.assertEqual(tr.last_exp, 1_177_666)
        self.assertAlmostEqual(tr.last_percent, 27.05, places=2)

    def test_normal_lv84_kills_tracked_accurately(self):
        tr = ExperienceRateTracker(window_sec=300.0)
        # 真实 Lv.84 升级上限约 4,353,664
        tr.update(1_177_000, 27.03, timestamp=0.0)
        self.assertTrue(tr.update(1_177_666, 27.05, timestamp=10.0))
        self.assertTrue(tr.update(1_178_500, 27.07, timestamp=20.0))
        self.assertTrue(tr.update(1_179_800, 27.10, timestamp=30.0))
        self.assertEqual(tr.total_gain, 2800)
        self.assertAlmostEqual(tr.per_hour(30.0), 2800 * 3600.0 / 30.0, places=1)
        self.assertEqual(tr.rejected, 0)

    def test_cold_start_poison_recovers_without_fake_gain(self):
        tr = ExperienceRateTracker(window_sec=300.0)
        # 首帧丢了一位 `6`
        tr.update(117_766, 27.05, timestamp=0.0)
        # 随后 3 帧连续真实读数 → 零假增量重锚定，且只计真实区间增量 (834)
        tr.update(1_177_666, 27.05, timestamp=1.0)
        tr.update(1_178_100, 27.06, timestamp=2.0)
        self.assertTrue(tr.update(1_178_500, 27.07, timestamp=3.0))
        self.assertEqual(tr.last_exp, 1_178_500)
        self.assertEqual(tr.total_gain, 834)
        # 后续正常击杀继续累加
        self.assertTrue(tr.update(1_179_200, 27.09, timestamp=10.0))
        self.assertEqual(tr.total_gain, 1534)

    def test_death_exp_loss_reanchors_without_fake_rollover(self):
        tr = ExperienceRateTracker(window_sec=300.0)
        tr.update(1_172_666, 26.93, timestamp=0.0)
        tr.update(1_177_666, 27.05, timestamp=60.0)
        self.assertEqual(tr.total_gain, 5000)
        # 角色死亡掉 5% 经验（27.05% -> 22.05%），连续 3 帧稳定后重锚定，不加假回卷
        tr.update(960_000, 22.05, timestamp=65.0)
        tr.update(960_000, 22.05, timestamp=66.0)
        self.assertTrue(tr.update(960_000, 22.05, timestamp=67.0))
        self.assertEqual(tr.total_gain, 5000, "死亡掉经验绝不能误算成升级增量")
        self.assertEqual(tr.last_exp, 960_000)
        # 复活继续打怪正常计入
        self.assertTrue(tr.update(960_700, 22.07, timestamp=80.0))
        self.assertEqual(tr.total_gain, 5700)

    def test_real_level_up_rollover_still_works_at_high_scale(self):
        tr = ExperienceRateTracker(window_sec=300.0)
        # 上一级 95%（上限 ~4,353,684），升级后新等级 4%（新上限 ~5,000,000）
        tr.update(4_136_000, 95.00, timestamp=0.0)
        self.assertTrue(tr.update(200_000, 4.00, timestamp=10.0))
        expected = (int(round(4_136_000 * 100.0 / 95.0)) - 4_136_000) + 200_000
        self.assertEqual(tr.total_gain, expected)
        self.assertEqual(tr.last_exp, 200_000)


class WorkerExposesTrustedExpTest(unittest.TestCase):
    """C. StatusOcrWorker 对外遥测发布经 tracker 过滤的可信 exp_current。"""

    def test_single_frame_outlier_not_leaked_to_snapshot(self):
        import numpy as np

        class _FakeVision:
            def __init__(self):
                self._f = np.zeros((768, 1366, 3), dtype=np.uint8)

            def latest_frame(self):
                return self._f

            def latest_frame_age(self):
                return 0.01

        class _FakeReader:
            def __init__(self, seq):
                self._seq = list(seq)
                self._idx = 0

            def read(self, frame, roi, run_ocr=True, ocr_hp_mp=False):
                exp, pct = self._seq[min(self._idx, len(self._seq) - 1)]
                self._idx += 1
                return StatusBarReading(
                    timestamp=float(self._idx),
                    exp_current=exp, exp_percent=pct,
                    ocr_confidence=0.9, ocr_lines=(f"EXP {exp}[{pct:.2f}%]",),
                    roi_valid=True, layout_confident=True,
                )

        w = StatusOcrWorker(
            _FakeVision(), bars_cfg={},
            ocr_cfg={"roi": {"x": 460, "y": 726, "w": 520, "h": 42, "frame_w": 1366, "frame_h": 768}},
            log=lambda *_: None,
        )
        w._reader = _FakeReader([(1_177_666, 27.05), (117_766, 27.04)])
        w._tick()
        w._tick()
        st = w.snapshot()
        self.assertEqual(st["exp_current"], 1_177_666, "单帧丢位坏值不得污染对外快照")
        self.assertAlmostEqual(st["exp_percent"], 27.05, places=2)
        self.assertEqual(st["total_gain"], 0)


@unittest.skipUnless(os.path.isfile(UVC_1080), "缺少真机 UVC 截图 logs/_probe/uvc_1080.png")
class RealUvcExpOcrTest(unittest.TestCase):
    """D. 真机 UVC 截图 logs/_probe/uvc_1080.png 端到端校验（38.23% 不再误解析成 23.0%）。"""

    def test_uvc_1080_reads_exact_exp_and_percent(self):
        import cv2
        import numpy as np

        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
            cfg = json.load(fh)
        raw = cv2.imdecode(np.fromfile(UVC_1080, dtype="uint8"), cv2.IMREAD_COLOR)
        # logs/_probe/uvc_1080.png 为 C-304 固定历史截图（窗口位于 345,208,1229,768），
        # 不应受用户后续移动窗口修改 config.json["uvc"]["crop"] 影响。
        cx, cy, cw, ch = (345, 208, 1229, 768)
        frame = cv2.resize(raw[cy:cy + ch, cx:cx + cw], (1366, 768), interpolation=cv2.INTER_LINEAR)
        rd = StatusBarReader().read(frame, cfg["status_bar_ocr"]["roi"], run_ocr=True, ocr_hp_mp=False)
        self.assertTrue(rd.roi_valid)
        self.assertEqual(rd.exp_current, 250475)
        self.assertAlmostEqual(rd.exp_percent, 38.23, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
