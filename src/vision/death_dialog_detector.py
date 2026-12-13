"""Conservative visual detection of the in-game death/respawn dialog.

C-335（`grind_20261213_133037.log` 的 2526.7ms 尖峰）：
旧实现在**视觉线程**里同步跑 RapidOCR（首次还要加载 ONNX 模型 1~3s），
一次 `detect()` 最慢 2.5s，直接把抓图/定位卡死（world_x 冻结、爬绳误判）。

现在的结构：
  · `detect()` 只做**廉价前置门**（中心裁剪 + 蓝色模态连通域，实测 <1ms）；
  · 门通过后把**降采样**后的裁剪图丢给**后台 worker 线程**（单槽、限频），
    立即返回"上一次的判定结果"——永不阻塞调用方；
  · OCR/模型加载全部发生在 worker 线程里，且同一时刻最多一个任务（超时自动丢弃）。
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class DeathDialogDetector:
    """Require the respawn instruction itself, not merely an empty HP bar."""

    def __init__(self, min_interval_sec: float = 1.0,
                 downscale_width: int = 320,
                 verdict_ttl_sec: float = 6.0) -> None:
        self._ocr = None
        self._ocr_lock = threading.Lock()
        self.min_interval_sec = max(0.05, float(min_interval_sec))
        self.downscale_width = max(160, int(downscale_width))
        self.verdict_ttl_sec = max(1.0, float(verdict_ttl_sec))
        # —— 异步状态 ——
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
        self._worker: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._verdict = False
        self._verdict_at = 0.0
        self._last_request_at = 0.0
        self._last_cost_ms = 0.0
        self._busy = False
        # OCR 线程是 CPU 密集的 Python 代码，默认 GIL 切换间隔 5ms 会让
        # `detect()` 的墙钟时间被抬到 5ms 以上。压到 1ms 后调用方基本无感。
        try:
            sys.setswitchinterval(0.0005)   # 0.5ms：OCR 线程抢 GIL 时调用方几乎无感
        except Exception:
            pass

    # ------------------------------------------------------------ OCR（仅 worker 用）
    def _get_ocr(self):
        if self._ocr is None:
            with self._ocr_lock:
                if self._ocr is None:
                    from rapidocr_onnxruntime import RapidOCR
                    self._ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        return self._ocr

    def _recognize(self, crop: np.ndarray) -> list[tuple[str, float]]:
        result, _ = self._get_ocr()(crop)
        return [(str(item[1]), float(item[2])) for item in (result or [])
                if len(item) >= 3]

    # ------------------------------------------------------------ 廉价门
    @staticmethod
    def _center_crop(frame: np.ndarray) -> Optional[np.ndarray]:
        if frame is None or frame.ndim != 3:
            return None
        h, w = frame.shape[:2]
        if h < 300 or w < 500:
            return None
        half_width = min(int(w * 0.28), 360)
        x0, x1 = w // 2 - half_width, w // 2 + half_width
        y0, y1 = int(h * 0.08), min(h, int(h * 0.50))
        return frame[y0:y1, x0:x1]

    @staticmethod
    def _has_blue_modal(crop: np.ndarray, area_scale: float = 1.0) -> bool:
        """蓝色模态快速门。`area_scale` 为"缩图面积 / 原图面积"，用于按比例缩放阈值。"""
        _s = max(0.05, float(area_scale))
        _lin = _s ** 0.5
        min_area = max(120, int(5000 * _s))
        min_w = max(30, int(140 * _lin))
        min_h = max(12, int(45 * _lin))
        mask = cv2.inRange(crop, (125, 75, 35), (225, 195, 145))
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
        return any(
            stats[index, cv2.CC_STAT_AREA] >= min_area
            and stats[index, cv2.CC_STAT_WIDTH] >= min_w
            and stats[index, cv2.CC_STAT_HEIGHT] >= min_h
            for index in range(1, count)
        )

    def _shrink(self, crop: np.ndarray, width: Optional[int] = None) -> np.ndarray:
        h, w = crop.shape[:2]
        _w = int(width if width is not None else self.downscale_width)
        if w <= _w:
            return crop
        scale = _w / float(w)
        return cv2.resize(crop, (_w, max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------ 后台 OCR
    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run, name="death-ocr", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        while True:
            try:
                crop = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            if crop is None:
                return
            with self._state_lock:
                self._busy = True
            t0 = time.perf_counter()
            try:
                lines = self._recognize(crop)
                text = "".join(line.replace(" ", "") for line, conf in lines
                               if conf >= 0.55)
                hit = ("复活" in text
                       and ("确定键" in text or "安全的村落" in text))
            except Exception:
                hit = False
            with self._state_lock:
                self._verdict = bool(hit)
                self._verdict_at = time.perf_counter()
                self._busy = False
                self._last_cost_ms = (self._verdict_at - t0) * 1000.0

    def _maybe_request(self, crop: np.ndarray, now: float) -> None:
        with self._state_lock:
            if (now - self._last_request_at) < self.min_interval_sec:
                return
            if self._busy:
                return
            self._last_request_at = now
        try:
            self._ensure_worker()
            small = self._shrink(crop, self.downscale_width)
            try:
                self._q.put_nowait(small)
            except queue.Full:
                pass
        except Exception:
            pass

    # ------------------------------------------------------------ 公开 API
    def detect(self, frame: np.ndarray) -> bool:
        """**永不阻塞**：廉价门 + 异步 OCR，返回最近一次判定（含 TTL）。"""
        crop = self._center_crop(frame)
        if crop is None:
            return False
        # C-335：门限刷在**缩小后**的小图上（500x570 → 200x228），
        # `connectedComponentsWithStats` 的单帧成本降到 0.1~0.3ms 量级。
        gate = self._shrink(crop, 200)
        try:
            scale = float(gate.shape[1]) / float(max(1, crop.shape[1]))
        except Exception:
            scale = 1.0
        if not self._has_blue_modal(gate, area_scale=scale * scale):
            # 没有蓝色模态 → 一定不是死亡弹窗（顺手把旧判定作废）
            with self._state_lock:
                self._verdict = False
                self._verdict_at = 0.0
            return False
        now = time.perf_counter()
        self._maybe_request(crop, now)
        with self._state_lock:
            if (now - self._verdict_at) > self.verdict_ttl_sec:
                return False
            return bool(self._verdict)

    def warmup(self, timeout_sec: float = 10.0) -> bool:
        """预热 OCR（**只在启动阶段调用**）：把 1.8~2.5s 的模型加载挡在视觉循环之前。

        实测：ONNX 首次 session 创建期间会长时间占住 GIL，即使 `detect()` 已经异步，
        调用方也可能被拖到 300ms+。所以模型加载必须发生在**线程起转之前**。
        """
        t0 = time.perf_counter()
        try:
            self._get_ocr()
        except Exception:
            return False
        warm = np.zeros((64, 160, 3), dtype=np.uint8)
        try:
            self._recognize(warm)
        except Exception:
            pass
        self._warm_ms = (time.perf_counter() - t0) * 1000.0
        return True

    def stats(self) -> dict:
        with self._state_lock:
            return {"verdict": self._verdict,
                    "last_ocr_ms": round(self._last_cost_ms, 1),
                    "warm_ms": round(float(getattr(self, "_warm_ms", 0.0)), 1),
                    "busy": self._busy}

    def find_confirm_button(self, frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """Return the OCR-located Confirm button centre in client coordinates.

        Only called while the death modal is already confirmed present (rare),
        所以这里允许同步 OCR；同样先降采样以压低耗时。
        """
        crop = self._center_crop(frame)
        if crop is None or not self._has_blue_modal(crop):
            return None
        small = self._shrink(crop)
        scale = float(crop.shape[1]) / float(small.shape[1]) if small.shape[1] else 1.0
        try:
            items, _ = self._get_ocr()(small)
        except Exception:
            return None
        items = [item for item in (items or []) if len(item) >= 3]
        text = "".join(str(item[1]).replace(" ", "") for item in items
                       if float(item[2]) >= 0.55)
        if "复活" not in text or ("确定键" not in text and "安全的村落" not in text):
            return None
        h, w = frame.shape[:2]
        half_width = min(int(w * 0.28), 360)
        x0, y0 = w // 2 - half_width, int(h * 0.08)
        for box, label, confidence in items:
            if str(label).strip() not in ("确定", "确认") or float(confidence) < 0.65:
                continue
            if len(box) < 4:
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            if (max(xs) - min(xs)) > 85 or (max(ys) - min(ys)) > 45:
                continue
            cx = int(round(x0 + (min(xs) + max(xs)) / 2.0 * scale))
            cy = int(round(y0 + (min(ys) + max(ys)) / 2.0 * scale))
            if abs(cx - w / 2.0) <= min(180, w * 0.18):
                return cx, cy
        return None
