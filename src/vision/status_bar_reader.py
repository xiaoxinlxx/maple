"""Visual reader for the classic-game HP/MP/EXP status bar.

The reader deliberately separates fast colour-bar measurements from slower OCR.
Potion decisions can therefore react to the bar at 10 Hz without running an OCR
model at the same rate.  OCR is used for the exact values and EXP accounting.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class StatusBarReading:
    timestamp: float
    hp_bar_percent: Optional[float] = None
    mp_bar_percent: Optional[float] = None
    hp_current: Optional[int] = None
    hp_max: Optional[int] = None
    mp_current: Optional[int] = None
    mp_max: Optional[int] = None
    exp_current: Optional[int] = None
    exp_percent: Optional[float] = None
    ocr_confidence: float = 0.0
    ocr_lines: Tuple[str, ...] = ()
    roi_valid: bool = False
    layout_confident: bool = False

    @property
    def hp_percent(self) -> Optional[float]:
        if self.hp_current is not None and self.hp_max:
            return max(0.0, min(100.0, self.hp_current * 100.0 / self.hp_max))
        return self.hp_bar_percent

    @property
    def mp_percent(self) -> Optional[float]:
        if self.mp_current is not None and self.mp_max:
            return max(0.0, min(100.0, self.mp_current * 100.0 / self.mp_max))
        return self.mp_bar_percent


class StatusBarReader:
    """Read a user-selected status-bar ROI from a BGR game frame."""

    def __init__(self, full_ocr_fallback_sec: float = 10.0) -> None:
        self.full_ocr_fallback_sec = max(2.0, float(full_ocr_fallback_sec or 10.0))
        self._ocr = None
        self._ocr_init_lock = threading.Lock()
        # 状态栏布局固定为 HP / MP / EXP 三段。正常路径直接把三段文字送
        # 入识别模型，跳过耗时最大的文本检测网络；只有快速路径缺字段时
        # 才低频回退一次完整检测，避免异常 ROI 令 CPU 长期满载。
        self._next_full_ocr_fallback_at = 0.0
        self._last_ocr_text_band: Optional[np.ndarray] = None
        self._last_ocr_values: Dict[str, Any] = {}
        self._last_ocr_confidence = 0.0
        self._last_ocr_lines: Tuple[str, ...] = ()
        self._last_ocr_mode = ""

    def _get_ocr(self):
        if self._ocr is not None:
            return self._ocr
        with self._ocr_init_lock:
            if self._ocr is None:
                # Import lazily so an unused status card adds no startup cost.
                from rapidocr_onnxruntime import RapidOCR

                self._ocr = RapidOCR(
                    intra_op_num_threads=1,
                    inter_op_num_threads=1,
                )
        return self._ocr

    @staticmethod
    def resolve_roi(
        frame_shape: Sequence[int], roi: Optional[Dict[str, Any]]
    ) -> Optional[Tuple[int, int, int, int]]:
        if not roi or len(frame_shape) < 2:
            return None
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        if fw <= 0 or fh <= 0:
            return None
        try:
            if all(k in roi for k in ("nx", "ny", "nw", "nh")):
                x = int(round(float(roi["nx"]) * fw))
                y = int(round(float(roi["ny"]) * fh))
                w = int(round(float(roi["nw"]) * fw))
                h = int(round(float(roi["nh"]) * fh))
            else:
                source_w = int(roi.get("frame_w", fw) or fw)
                source_h = int(roi.get("frame_h", fh) or fh)
                sx = fw / max(1, source_w)
                sy = fh / max(1, source_h)
                x = int(round(float(roi["x"]) * sx))
                y = int(round(float(roi["y"]) * sy))
                w = int(round(float(roi["w"]) * sx))
                h = int(round(float(roi["h"]) * sy))
        except (KeyError, TypeError, ValueError):
            return None
        x = max(0, min(fw - 1, x))
        y = max(0, min(fh - 1, y))
        w = max(0, min(fw - x, w))
        h = max(0, min(fh - y, h))
        if w < 90 or h < 18:
            return None
        return x, y, w, h

    @staticmethod
    def _track_boxes_with_confidence(
        crop: np.ndarray,
    ) -> Tuple[List[Tuple[int, int, int, int]], bool]:
        """Locate the three long framed bars in the lower half of the ROI."""
        h, w = crop.shape[:2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bright = (gray > 60).astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bright, 8)
        boxes: List[Tuple[int, int, int, int]] = []
        for idx in range(1, count):
            x, y, bw, bh, _area = (int(v) for v in stats[idx])
            if (
                y >= int(h * 0.35)
                and bw >= int(w * 0.18)
                and bw <= int(w * 0.45)
                and bh >= max(6, int(h * 0.18))
                and bh <= int(h * 0.75)
            ):
                boxes.append((x, y, bw, bh))
        # Suppress nested components created by the coloured fill.
        boxes.sort(key=lambda b: (-b[2], b[0]))
        selected: List[Tuple[int, int, int, int]] = []
        for candidate in boxes:
            cx = candidate[0] + candidate[2] / 2.0
            if any(abs(cx - (b[0] + b[2] / 2.0)) < min(candidate[2], b[2]) * 0.5 for b in selected):
                continue
            selected.append(candidate)
        selected.sort(key=lambda b: b[0])
        if len(selected) >= 3:
            return selected[:3], True

        # Tight user crops retain stable thirds even if a theme/scale changes
        # the border contrast enough to defeat connected components.
        thirds = (0.0, 1.0 / 3.0, 0.65, 1.0)
        fallback = []
        for left, right in zip(thirds, thirds[1:]):
            x1 = int(round(w * left))
            x2 = int(round(w * right))
            fallback.append((x1, int(h * 0.48), max(1, x2 - x1), max(1, int(h * 0.42))))
        return fallback, False

    @staticmethod
    def _track_boxes(crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Compatibility wrapper for callers that only need the rectangles."""
        boxes, _confident = StatusBarReader._track_boxes_with_confidence(crop)
        return boxes

    @staticmethod
    def _colour_fill_percent(
        crop: np.ndarray, box: Tuple[int, int, int, int], kind: str
    ) -> Optional[float]:
        x, y, w, h = box
        pad_x = max(1, int(round(w * 0.018)))
        pad_y = max(1, int(round(h * 0.14)))
        inner = crop[
            y + pad_y : y + h - pad_y,
            x + pad_x : x + w - pad_x,
        ]
        if inner.size == 0 or inner.shape[1] < 8:
            return None
        hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        if kind == "hp":
            mask = (((hue <= 10) | (hue >= 170)) & (sat >= 120) & (val >= 110))
        elif kind == "mp":
            mask = ((hue >= 90) & (hue <= 135) & (sat >= 90) & (val >= 85))
        else:
            mask = ((hue >= 15) & (hue <= 42) & (sat >= 90) & (val >= 100))

        # A column counts as filled when colour appears in at least a quarter
        # of its interior pixels.  Use the right-most filled column so bevels
        # and sparse shine pixels do not depress the estimate.
        occupied = np.mean(mask, axis=0) >= 0.25
        positions = np.flatnonzero(occupied)
        if positions.size == 0:
            return 0.0
        rightmost = int(positions[-1]) + 1
        # Ignore isolated colour noise far away from the leading contiguous run.
        gaps = np.flatnonzero(~occupied[:rightmost])
        if gaps.size:
            long_gap_start = None
            run = 0
            for i, is_on in enumerate(occupied[:rightmost]):
                if is_on:
                    run = 0
                else:
                    run += 1
                    if run >= 4:
                        long_gap_start = i - run + 1
                        break
            if long_gap_start is not None:
                rightmost = long_gap_start
        return max(0.0, min(100.0, rightmost * 100.0 / inner.shape[1]))

    @staticmethod
    def _normalise_ocr_text(text: str) -> str:
        # C-308：保留单空格分隔符（不再 .replace(" ", "")），防止漏识 `[` 时
        # `EXP 1177666 27.05%` 被粘成 `EXP117766627.05%` 进而被贪婪正则误拆。
        s = (
            str(text)
            .upper()
            .replace("[", "(")
            .replace("]", ")")
            .replace("（", "(")
            .replace("）", ")")
            .replace("{", "(")
            .replace("}", ")")
            .replace("，", ".")
            .replace(",", ".")
        )
        return re.sub(r"\s+", " ", s).strip()

    @classmethod
    def parse_ocr_lines(cls, lines: Sequence[str]) -> Dict[str, Any]:
        joined = " ".join(cls._normalise_ocr_text(x) for x in lines)
        values: Dict[str, Any] = {}
        hp = re.search(r"HP\D*(\d+)\D+(\d+)", joined)
        mp = re.search(r"MP\D*(\d+)\D+(\d+)", joined)
        # C-308：EXP 优先匹配标准括号格式 `EXP 1177666(27.05%)`，兼容小数点被
        # 误识为 `-.` / `-`（实拍 `uvc_1080.png` 为 `EXP250475[38-.23%]`）；
        # 无括号时必须存在显式空白/斜杠分隔，严禁把粘连数字 `117766627.05%` 错拆成
        # `11776662` + `7.05%`（实测 4.18 亿经验暴涨的直接源头之一）。
        exp = re.search(
            r"EXP\s*[:：]?\s*(\d+)\s*\(\s*(\d{1,2}(?:[.\-]+\d{1,3})?)\s*%\s*\)?",
            joined,
        )
        if not exp:
            exp = re.search(
                r"EXP\s*[:：]?\s*(\d+)[\s/|]+(\d{1,2}(?:[.\-]+\d{1,3})?)\s*%",
                joined,
            )
        if hp:
            current, maximum = int(hp.group(1)), int(hp.group(2))
            if 0 <= current <= maximum and maximum > 0:
                values.update(hp_current=current, hp_max=maximum)
        if mp:
            current, maximum = int(mp.group(1)), int(mp.group(2))
            if 0 <= current <= maximum and maximum > 0:
                values.update(mp_current=current, mp_max=maximum)
        if exp:
            current = int(exp.group(1))
            raw_pct = re.sub(r"[.\-]+", ".", exp.group(2))
            try:
                percent = float(raw_pct)
            except ValueError:
                percent = -1.0
            if current >= 0 and 0.0 <= percent < 100.0:
                values.update(exp_current=current, exp_percent=percent)
        return values

    def read(
        self,
        frame_bgr: np.ndarray,
        roi: Optional[Dict[str, Any]],
        *,
        run_ocr: bool = False,
        ocr_hp_mp: bool = True,
    ) -> StatusBarReading:
        now = time.perf_counter()
        resolved = self.resolve_roi(frame_bgr.shape, roi)
        if resolved is None:
            return StatusBarReading(timestamp=now)
        x, y, w, h = resolved
        crop = frame_bgr[y : y + h, x : x + w]
        boxes, layout_confident = self._track_boxes_with_confidence(crop)
        hp_bar = self._colour_fill_percent(crop, boxes[0], "hp")
        mp_bar = self._colour_fill_percent(crop, boxes[1], "mp")
        reading = StatusBarReading(
            timestamp=now,
            hp_bar_percent=hp_bar,
            mp_bar_percent=mp_bar,
            roi_valid=True,
            layout_confident=layout_confident,
        )
        if not run_ocr:
            return reading

        # 数值文字位于三条色条上方。内容未发生视觉变化时直接复用上次
        # 精确值；血条颜色仍由上面的快速路径逐次读取，不受此缓存影响。
        left_pad = max(4, int(round(w * 0.035)))
        ocr_indices = list(range(min(3, len(boxes)))) if ocr_hp_mp else [2]
        text_crops = []
        for index in ocr_indices:
            if index >= len(boxes):
                continue
            bx, by, bw, _bh = boxes[index]
            text_crop = crop[
                0:min(h, by + 2),
                max(0, bx - left_pad):min(w, bx + bw + 2),
            ]
            if text_crop.size:
                text_crops.append(text_crop)
        if ocr_hp_mp:
            text_bottom = min(h, max((box[1] + 2 for box in boxes[:3]), default=h))
            text_band = cv2.cvtColor(crop[:text_bottom], cv2.COLOR_BGR2GRAY)
            ocr_mode = "full"
        elif text_crops:
            text_band = cv2.cvtColor(text_crops[-1], cv2.COLOR_BGR2GRAY)
            ocr_mode = "exp_only"
        else:
            text_band = np.empty((0, 0), dtype=np.uint8)
            ocr_mode = "exp_only"
        if (
            self._last_ocr_text_band is not None
            and self._last_ocr_mode == ocr_mode
            and self._last_ocr_text_band.shape == text_band.shape
            and self._last_ocr_values
        ):
            changed_ratio = float(np.mean(
                cv2.absdiff(self._last_ocr_text_band, text_band) > 18
            ))
            # 单个数字字形变化通常只占整条文字带约 0.3%~0.8%；阈值
            # 必须低于这个比例，同时用 18 灰度差过滤捕获抖动。
            if changed_ratio <= 0.0015:
                return replace(
                    reading,
                    **self._last_ocr_values,
                    ocr_confidence=self._last_ocr_confidence,
                    ocr_lines=self._last_ocr_lines,
                )

        ocr = self._get_ocr()
        lines: List[str] = []
        confidences: List[float] = []

        def append_recognition_result(result, *, detection_mode: bool) -> None:
            for item in result or []:
                if not item:
                    continue
                # RapidOCR 完整检测输出 [box, text, score]；关闭检测后对
                # 单行图直接输出 [text, score]。
                if detection_mode and len(item) >= 3:
                    text, confidence = item[1], item[2]
                elif not detection_mode and len(item) >= 2:
                    text, confidence = item[0], item[1]
                else:
                    continue
                lines.append(str(text))
                try:
                    confidences.append(float(confidence))
                except (TypeError, ValueError):
                    pass

        # HP/MP只需初次安全校验和低频最大值复核；稳定运行时仅识别EXP，
        # 百分比和自动补给始终读取上面的颜色条快路径。
        for text_crop in text_crops:
            result, _elapsed = ocr(
                text_crop,
                use_det=False,
                use_cls=False,
                use_rec=True,
            )
            append_recognition_result(result, detection_mode=False)

        parsed = self.parse_ocr_lines(lines)
        required = (
            {
                "hp_current", "hp_max", "mp_current", "mp_max",
                "exp_current", "exp_percent",
            }
            if ocr_hp_mp else {"exp_current", "exp_percent"}
        )
        if not required.issubset(parsed) and now >= self._next_full_ocr_fallback_at:
            # 非标准皮肤/框选偏差仍保留原完整 OCR 作为兼容兜底，但至多
            # 每 10 秒一次，绝不能再次形成 0.5 秒周期追赶 1 秒推理的死循环。
            self._next_full_ocr_fallback_at = now + self.full_ocr_fallback_sec
            enlarged = cv2.resize(
                crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC
            )
            result, _elapsed = ocr(enlarged)
            fallback_lines: List[str] = []
            fallback_confidences: List[float] = []
            for item in result or []:
                if item and len(item) >= 3:
                    fallback_lines.append(str(item[1]))
                    try:
                        fallback_confidences.append(float(item[2]))
                    except (TypeError, ValueError):
                        pass
            fallback_parsed = self.parse_ocr_lines(fallback_lines)
            if len(fallback_parsed) > len(parsed):
                parsed.update(fallback_parsed)
                lines = fallback_lines
                confidences = fallback_confidences

        confidence = (sum(confidences) / len(confidences)) if confidences else 0.0
        if required.issubset(parsed):
            self._last_ocr_text_band = text_band.copy()
            self._last_ocr_values = dict(parsed)
            self._last_ocr_confidence = confidence
            self._last_ocr_lines = tuple(lines)
            self._last_ocr_mode = ocr_mode

        return replace(
            reading,
            **parsed,
            ocr_confidence=confidence,
            ocr_lines=tuple(lines),
        )


class ExperienceRateTracker:
    """Accumulate observed EXP gains and expose session + realtime hourly rates.

    C-280 扩展（D-229）：
      - `total_gain`     本轮总获得经验（保留）
      - `per_hour()`     平均经验/时 = total_gain / 累计时长（保留原名，GUI 在用）
      - `avg_per_hour()` 同上，语义化别名（网页用）
      - `realtime_per_hour()`  **滑动窗口**实时经验/时（默认最近 300s，可配置）
      - `stats()`        一次性打包给遥测/网页

    升级回卷（百分比倒退）与 OCR 离群值过滤逻辑保持不变；滑动窗口只消费
    **已通过过滤**的样本，因此不会被坏读数带飞。
    """

    # C-308：升级回卷与离群防护常量
    # 只有"接近满级(>=85%) → 跌回低位(<=25%)"才允许判定为升级回卷；
    # 防止 OCR 丢位抖动或死亡掉经验触发百万级假回卷。
    ROLLOVER_MIN_PREV_PCT = 85.0
    ROLLOVER_MAX_NEW_PCT = 25.0
    REANCHOR_CONFIRM_COUNT = 3
    CONSISTENCY_MIN_EXP = 10_000
    CONSISTENCY_MIN_PCT = 1.0

    def __init__(self, window_sec: float = 300.0, min_span_sec: float = 5.0) -> None:
        self.window_sec = max(10.0, float(window_sec or 300.0))
        self.min_span_sec = max(1.0, float(min_span_sec or 5.0))
        self.reset()

    def reset(self) -> None:
        self.started_at: Optional[float] = None
        self.last_exp: Optional[int] = None
        self.last_percent: Optional[float] = None
        self.total_gain = 0
        self.samples: List[Tuple[float, int]] = []   # (ts, 累计 total_gain)
        self.rejected = 0                            # 被过滤掉的坏样本数（诊断用）
        self._pending_reanchor: List[Tuple[float, int, float]] = []

    @staticmethod
    def _implied_max(exp_val: int, pct: float) -> Optional[float]:
        if exp_val <= 0 or pct < 0.5:
            return None
        return float(exp_val) * 100.0 / float(pct)

    def _record_reanchor_candidate(self, now: float, exp_value: int, exp_percent: float) -> bool:
        """连续 N 帧彼此自洽的新基准（如首帧被坏读数污染，或角色死亡掉经验）→ 零假增量重锚定。"""
        cand = (now, int(exp_value), float(exp_percent))
        if not self._pending_reanchor:
            self._pending_reanchor = [cand]
            return False
        _pt, p_exp, p_pct = self._pending_reanchor[-1]
        consistent = (
            exp_value >= p_exp
            and exp_percent >= p_pct - 0.05
            and (exp_value - p_exp) <= max(200_000, int(p_exp * 0.25) + 10_000)
        )
        if consistent and p_exp >= self.CONSISTENCY_MIN_EXP and p_pct >= self.CONSISTENCY_MIN_PCT and exp_percent >= self.CONSISTENCY_MIN_PCT:
            m_prev = self._implied_max(p_exp, p_pct)
            m_cur = self._implied_max(exp_value, exp_percent)
            if m_prev and m_cur:
                rel_tol = max(0.05, 0.10 / min(p_pct, exp_percent))
                if abs(m_cur - m_prev) / m_prev > rel_tol:
                    consistent = False
        if not consistent:
            self._pending_reanchor = [cand]
            return False
        self._pending_reanchor.append(cand)
        if len(self._pending_reanchor) < self.REANCHOR_CONFIRM_COUNT:
            return False
        # 连续一致样本达标：安全重锚定，绝不叠加假增量
        t0, e0, _p0 = self._pending_reanchor[0]
        if self.total_gain == 0 and len(self.samples) <= 2:
            # 冷启动首帧被污染：直接用这批连续自洽样本重建起点与真实增量
            self.started_at = t0
            self.samples = [(t, max(0, e - e0)) for (t, e, _p) in self._pending_reanchor]
            self.total_gain = max(0, int(exp_value) - int(e0))
        else:
            # 运行中掉经验（如角色死亡）：保留已有 total_gain，仅重锚定 last_exp/last_percent
            self.samples.append((now, int(self.total_gain)))
        self.last_exp = int(exp_value)
        self.last_percent = float(exp_percent)
        self._pending_reanchor.clear()
        self._prune(now)
        return True

    # ---------------- 采样 ----------------
    def update(self, exp_value: int, exp_percent: float, timestamp: Optional[float] = None) -> bool:
        now = time.perf_counter() if timestamp is None else float(timestamp)
        if exp_value < 0 or not 0.0 <= exp_percent < 100.0:
            self.rejected += 1
            return False
        if self.started_at is None:
            self.started_at = now
            self.last_exp = int(exp_value)
            self.last_percent = float(exp_percent)
            self.samples.append((now, 0))
            return True
        assert self.last_exp is not None
        delta = 0
        is_rollover = False
        if exp_value == self.last_exp:
            # 经验值未变但百分比剧烈跳变（如 38.23% 误识为 23.0%）→ 丢弃，不污染 last_percent
            if (
                self.last_percent is not None
                and self.last_exp >= self.CONSISTENCY_MIN_EXP
                and abs(exp_percent - self.last_percent) > 1.0
            ):
                self.rejected += 1
                return self._record_reanchor_candidate(now, exp_value, exp_percent)
            delta = 0
        elif exp_value > self.last_exp:
            # 同级内经验上涨而百分比反而下降 → 必为 OCR 错识（如丢 `[` 致 1177666 → 11776662 & 27.05% → 7.05%）
            if self.last_percent is not None and exp_percent < self.last_percent - 0.05:
                self.rejected += 1
                return False
            delta = exp_value - self.last_exp
            # 实机量级下（last_exp >= 10000 且 pct >= 1%）：用同级 implied_max 守恒 + 百分比增量双重拦截丢位/插位
            if (
                self.last_exp >= self.CONSISTENCY_MIN_EXP
                and self.last_percent is not None
                and self.last_percent >= self.CONSISTENCY_MIN_PCT
                and exp_percent >= self.CONSISTENCY_MIN_PCT
            ):
                m_old = self._implied_max(self.last_exp, self.last_percent)
                m_new = self._implied_max(exp_value, exp_percent)
                if m_old and m_new:
                    rel_tol = max(0.03, 0.06 / min(self.last_percent, exp_percent))
                    if abs(m_new - m_old) / m_old > rel_tol:
                        self.rejected += 1
                        return self._record_reanchor_candidate(now, exp_value, exp_percent)
                    pct_delta = max(0.0, exp_percent - self.last_percent)
                    max_from_pct = max(2500.0, (pct_delta + 0.05) / 100.0 * m_old + 500.0)
                    if delta > max_from_pct or delta > m_old:
                        self.rejected += 1
                        return self._record_reanchor_candidate(now, exp_value, exp_percent)
            else:
                # 低级/刚升级兜底硬上限，拦截 10^9 级跳变
                hard_cap = max(200_000, self.last_exp * 5 + 10_000)
                if delta > hard_cap:
                    self.rejected += 1
                    return self._record_reanchor_candidate(now, exp_value, exp_percent)
        elif (
            self.last_percent is not None
            and self.last_percent >= self.ROLLOVER_MIN_PREV_PCT
            and exp_percent <= self.ROLLOVER_MAX_NEW_PCT
        ):
            # 真正升级回卷：上一帧已接近满级（>=85%）且当前落入新等级低位（<=25%）
            estimated_max = int(round(self.last_exp * 100.0 / self.last_percent))
            if exp_percent >= self.CONSISTENCY_MIN_PCT and self.last_exp >= self.CONSISTENCY_MIN_EXP:
                new_max = self._implied_max(exp_value, exp_percent)
                if new_max is not None and not (0.7 * estimated_max <= new_max <= 5.0 * estimated_max):
                    self.rejected += 1
                    return self._record_reanchor_candidate(now, exp_value, exp_percent)
            delta = max(0, estimated_max - self.last_exp) + exp_value
            if delta > max(200_000, int(estimated_max * 1.5)):
                self.rejected += 1
                return False
            is_rollover = True
        else:
            # 未接近满级却出现经验倒退：可能是单帧 OCR 丢位（如 1177666 → 117766），
            # 也可能是角色死亡掉经验；单帧直接拒绝，连续 3 帧一致才零增量重锚定。
            self.rejected += 1
            return self._record_reanchor_candidate(now, exp_value, exp_percent)

        self._pending_reanchor.clear()
        self.total_gain += max(0, int(delta))
        self.last_exp = int(exp_value)
        self.last_percent = float(exp_percent)
        self.samples.append((now, int(self.total_gain)))
        if is_rollover or len(self.samples) > 1:
            self._prune(now)
        return True

    def _prune(self, now: float) -> None:
        """只保留窗口内的样本；窗口内不足 2 个时才借一个"窗口外锚点"当起点。

        借锚点是为了让"刚过窗口边界、还没攒到新样本"时也能算出速率；但锚点只在
        样本不足时借，不能常驻——否则实时速率会被窗口外的老数据稀释
        （C-280 实测：常驻锚点会把 120s 窗口拉成 240s，实时时速虚高一倍）。
        """
        horizon = now - self.window_sec
        kept = [s for s in self.samples if s[0] >= horizon]
        if len(kept) < 2:
            before = [s for s in self.samples if s[0] < horizon]
            if before:
                kept = [before[-1]] + kept
        self.samples = kept

    # ---------------- 速率 ----------------
    def per_hour(self, timestamp: Optional[float] = None) -> Optional[float]:
        if self.started_at is None:
            return None
        now = time.perf_counter() if timestamp is None else float(timestamp)
        elapsed = now - self.started_at
        if elapsed <= 0.0:
            return None
        return self.total_gain * 3600.0 / elapsed

    def avg_per_hour(self, timestamp: Optional[float] = None) -> Optional[float]:
        """会话平均经验/时（与 `per_hour` 同值，给网页一个明确命名的入口）。"""
        return self.per_hour(timestamp)

    def realtime_per_hour(self, timestamp: Optional[float] = None) -> Optional[float]:
        """滑动窗口内的实时经验/时；样本不足或跨度过短 → None（不编造）。"""
        if len(self.samples) < 2:
            return None
        now = time.perf_counter() if timestamp is None else float(timestamp)
        ts0, g0 = self.samples[0]
        ts1, g1 = self.samples[-1]
        span = ts1 - ts0
        if span < self.min_span_sec or span <= 0.0:
            return None
        gain = max(0, int(g1) - int(g0))
        return gain * 3600.0 / span

    def stats(self, timestamp: Optional[float] = None) -> Dict[str, Any]:
        now = time.perf_counter() if timestamp is None else float(timestamp)
        elapsed = (now - self.started_at) if self.started_at is not None else 0.0
        return {
            "total_gain": int(self.total_gain),
            "avg_exp_per_hour": self.per_hour(now),
            "realtime_exp_per_hour": self.realtime_per_hour(now),
            "elapsed_sec": round(max(0.0, elapsed), 1),
            "window_sec": float(self.window_sec),
            "samples": len(self.samples),
            "rejected": int(self.rejected),
            "last_exp": self.last_exp,
            "last_percent": self.last_percent,
        }


def derive_roi_from_bars(bars: Optional[Dict[str, Any]],
                         frame_shape: Sequence[int],
                         pad_top: int = 44, pad_bottom: int = 14,
                         pad_x: int = 10) -> Optional[Dict[str, Any]]:
    """C-280：从已标定的 `status_bars`（HP/MP 条矩形）推导 EXP OCR 的 ROI。

    状态栏三段（HP/MP/EXP）在真实端是**同一块面板**：色条在下面，数值文字在
    色条上方。`StatusBarReader` 需要一块同时包含文字与三条色条的矩形，所以这里
    取 hp/mp 矩形的并集，向上扩 `pad_top`（文字行）、向下扩 `pad_bottom`（第三条
    条/边框）、左右各扩 `pad_x`。

    返回的字典带 `frame_w/frame_h`（= 标定帧尺寸），由 `resolve_roi` 按实际帧缩放
    —— 这样换分辨率也不用重新标定。**推导不出来就返回 None**，让调用方显式报告
    "EXP 未标定"，绝不瞎猜。
    """
    if not isinstance(bars, dict) or len(frame_shape) < 2:
        return None
    rects = []
    for key in ("hp_rect", "mp_rect", "exp_rect"):
        raw = bars.get(key)
        if isinstance(raw, (list, tuple)) and len(raw) >= 4:
            try:
                rects.append(tuple(int(v) for v in raw[:4]))
            except (TypeError, ValueError):
                continue
    if not rects:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    fw = int(bars.get("frame_w") or frame_shape[1])
    fh = int(bars.get("frame_h") or frame_shape[0])
    roi = {"x": max(0, x0 - pad_x),
           "y": max(0, y0 - pad_top),
           "w": max(1, (x1 - x0) + 2 * pad_x),
           "h": max(1, (y1 - y0) + pad_top + pad_bottom),
           "frame_w": fw, "frame_h": fh}
    if roi["w"] < 90 or roi["h"] < 18:      # 与 resolve_roi 的下限一致
        return None
    return roi
