"""rope_vision.py - 主视口绳索列检测（轻量、通用）

绳索在客户端是 2~3px 宽的竖直"卡其/米黄"细条（见 `_probe/rope_zoom.png`）。
做法：在角色头顶上方的水平带里，逐列统计"米黄色"像素数量，取连续高值列作为绳体。

判据（HSV）：H 15~35（黄橙），S 40~140（低饱和，不是明黄），V 90~230。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class RopeColumn:
    x: int
    score: float      # 该列命中像素占比
    top_y: int
    bottom_y: int


def find_rope_columns(frame: np.ndarray, y1: int = 60, y2: Optional[int] = None,
                      min_ratio: float = 0.12, x_min: int = 150,
                      x_max: Optional[int] = None,
                      expect_x: Optional[int] = None,
                      map_id: Optional[int] = None,
                      use_templates: bool = True,
                      rope_id=None) -> List[RopeColumn]:
    if frame is None or frame.ndim != 3:
        return []
    # C-339：**该图专属的 Alpha 掩码模板优先**（背景颜色完全不参与打分，
    # 雪地/暗色都能稳定命中）。未命中再走原来的颜色掩码 + 边缘投影兜底。
    if use_templates:
        try:
            from src.vision.masked_template import match_columns, templates_for
            tpls = _get_tpls(map_id, rope_id)
            if tpls:
                hits = match_columns(frame, tpls,
                                     roi=(x_min, x_max, y1, y2),
                                     expect_x=expect_x)
                if hits:
                    return [RopeColumn(x=int(cx), top_y=int(y1), bottom_y=int(y2),
                                       score=float(sc)) for sc, cx, cy, s in hits]
        except Exception:
            pass
    h, w = frame.shape[:2]
    y2 = y2 if y2 is not None else int(h * 0.62)
    x_max = x_max if x_max is not None else w - 150
    y1 = max(0, y1)
    y2 = min(h, y2)
    if y2 - y1 < 20:
        return []
    roi = frame[y1:y2, x_min:x_max]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([15, 40, 90], np.uint8), np.array([35, 140, 230], np.uint8))
    ratio = (mask > 0).mean(axis=0)                      # 每列命中比例
    cols = []
    x = 0
    W = ratio.shape[0]
    while x < W:
        if ratio[x] >= min_ratio:
            start = x
            while x + 1 < W and ratio[x + 1] >= min_ratio:
                x += 1
            end = x
            # 只保留窄列（≤8px），宽的大多是草地/土块
            if 0 < end - start + 1 <= 8:
                cx = (start + end) // 2
                sub = mask[:, start:end + 1]
                ys = np.where(sub.max(axis=1) > 0)[0]
                if ys.size > 30:
                    cols.append(RopeColumn(x=cx + x_min,
                                           score=float(ratio[start:end + 1].max()),
                                           top_y=int(ys.min()) + y1,
                                           bottom_y=int(ys.max()) + y1))
            x = end + 1
        else:
            x += 1
    cols.sort(key=lambda c: c.score, reverse=True)
    # C-337：颜色掩码在亮色雪地背景下经常整段失效（rope_above 恒 None）。
    # 此时用**纵向边缘投影**兜底；给了 `expect_x` 只搜它 ±130px，实测 < 3ms。
    if not cols:
        cols = _find_by_vertical_edges(frame, y1, y2, expect_x=expect_x)
    return cols

_TPL_CACHE: dict = {}


def _get_tpls(map_id, rope_id=None):
    """按 (地图, rope_id) 缓存掩码模板（分级：rope_id → 该图 → 地区 → 通用）。"""
    key = (int(map_id) if map_id is not None else None, str(rope_id) if rope_id is not None else None)
    if key in _TPL_CACHE:
        return _TPL_CACHE[key]
    try:
        from src.vision.masked_template import templates_for
        tpls = templates_for(key[0], rope_id=key[1], limit=3)
    except Exception:
        tpls = []
    _TPL_CACHE[key] = tpls
    return tpls


def nearest_rope(frame: np.ndarray, target_x: int, **kw) -> Optional[RopeColumn]:
    cols = find_rope_columns(frame, **kw)
    if not cols:
        return None
    return min(cols, key=lambda c: abs(c.x - target_x))


def _find_by_vertical_edges(frame: np.ndarray, y1: int, y2: int,
                            min_ratio: float = 0.45,
                            expect_x: Optional[int] = None,
                            roi_px: int = 130) -> List["RopeColumn"]:
    """C-337：**纵向边缘投影**兜底（亮色雪地背景下颜色掩码全灭时用）。

    绳索 = 细长 + 两侧稳定竖向边缘。做法：
      1. 取 ROI 并**降到半宽**（1366 → ~683），Sobel(dx) 只要 1~2ms；
      2. 每列统计"强边缘行占比"，阈值用自适应（`mean + 1.2*std`，抗雪地整体偏亮）；
      3. 占比达标的**窄峰**（1~46px，绳索边缘可能只有 1~2 列）就是候选列。
    `expect_x` 给定时只搜它 ±`roi_px`（世界预期 X 附近），成本更低。
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return []
    h, w = frame.shape[:2]
    y2 = min(int(y2), h)
    y1 = max(0, int(y1))
    if y2 - y1 < 40:
        return []
    x0, x1 = 0, w
    if expect_x is not None:
        try:
            x0 = max(0, int(expect_x) - int(roi_px))
            x1 = min(w, int(expect_x) + int(roi_px))
        except Exception:
            x0, x1 = 0, w
    if x1 - x0 < 30:
        return []
    roi = frame[y1:y2, x0:x1]
    # 半分辨率（只影响横向采样密度，对"找竖条"足够）
    try:
        if roi.shape[1] > 720:
            scale = 0.5
            roi = cv2.resize(roi, (int(roi.shape[1] * scale),
                                   max(24, int(roi.shape[0] * scale))),
                             interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    except Exception:
        return []
    gx = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)).astype(np.float32)
    col_max = gx.max(axis=0)
    thr = float(col_max.mean() + 1.2 * col_max.std()) or 1.0
    ratio = (gx >= thr).mean(axis=0)
    out: List["RopeColumn"] = []
    W = int(ratio.shape[0])
    x = 0
    while x < W:
        if ratio[x] < float(min_ratio):
            x += 1
            continue
        start_x = x
        while x + 1 < W and ratio[x + 1] >= float(min_ratio):
            x += 1
        end_x = x
        width_px = (end_x - start_x + 1) / max(1e-6, scale)
        if 1.0 <= width_px <= 46.0:
            cx = int(round(((start_x + end_x) / 2.0) / max(1e-6, scale))) + x0
            out.append(RopeColumn(x=int(cx), top_y=int(y1), bottom_y=int(y2),
                                  score=float(ratio[start_x:end_x + 1].max())))
        x += 1
    out.sort(key=lambda c: -c.score)
    return out[:6]
