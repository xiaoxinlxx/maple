"""ladder_vision.py - 梯子检测

**为什么需要单独做**：`rope_vision.find_rope_columns` 只能找到"细长竖条"，梯子是
"两根竖杆 + 周期横档"，实测在同一帧里**完全找不到梯子**（只找到远处的绳索列）。

做法（主）：**模板匹配**
  模板 `assets/templates/ladder.png`（37×180，取自实机截图），
  多尺度（0.85~1.15）`TM_CCOEFF_NORMED`，阈值 0.72，NMS 去重。
做法（辅）：颜色 + 几何（棕黄掩码 → 竖条 → 横档周期性），模板缺失时兜底。

返回 `LadderColumn(x, top_y, bottom_y, rungs, score)`。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

LOWER = np.array([8, 40, 70], np.uint8)
UPPER = np.array([32, 175, 235], np.uint8)

MIN_HEIGHT = 60
MIN_WIDTH = 8
MAX_WIDTH = 44
RUNG_COVER = 0.55
MIN_RUNGS = 3
RUNG_GAP = (6.0, 22.0)

_TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "assets", "templates", "ladder.png")


@dataclass
class LadderColumn:
    x: int
    top_y: int
    bottom_y: int
    rungs: int = 0
    score: float = 0.0

    @property
    def length(self) -> int:
        return self.bottom_y - self.top_y


def _template_match(frame: np.ndarray, threshold: float = 0.72) -> List[LadderColumn]:
    if not os.path.exists(_TEMPLATE_PATH):
        return []
    tpl0 = cv2.imdecode(np.fromfile(_TEMPLATE_PATH, dtype=np.uint8), cv2.IMREAD_COLOR)
    if tpl0 is None:
        return []
    out: List[LadderColumn] = []
    for scale in (1.0, 0.92, 0.85, 1.08, 1.15):
        tpl = tpl0 if abs(scale - 1.0) < 1e-3 else cv2.resize(
            tpl0, (max(8, int(tpl0.shape[1] * scale)), max(20, int(tpl0.shape[0] * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if tpl.shape[0] >= frame.shape[0] or tpl.shape[1] >= frame.shape[1]:
            continue
        res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= threshold)
        for y, x in zip(ys, xs):
            out.append(LadderColumn(x=int(x + tpl.shape[1] / 2), top_y=int(y),
                                    bottom_y=int(y + tpl.shape[0]), rungs=0,
                                    score=float(res[y, x])))
    # NMS（按 score 去重，中心相距 <25px 视为同一个）
    out.sort(key=lambda c: -c.score)
    keep: List[LadderColumn] = []
    for c in out:
        if all(abs(c.x - k.x) > 25 or abs(c.top_y - k.top_y) > 40 for k in keep):
            keep.append(c)
    return keep


def _color_geom(frame: np.ndarray, y1: int, y2: int) -> List[LadderColumn]:
    h, w = frame.shape[:2]
    roi = frame[y1:y2, 60:w - 20]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(merged, connectivity=8)
    out: List[LadderColumn] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (MIN_WIDTH <= bw <= MAX_WIDTH and bh >= MIN_HEIGHT):
            continue
        sub = merged[y:y + bh, x:x + bw]
        cover = (sub > 0).mean(axis=1)
        rows = np.where(cover >= RUNG_COVER)[0]
        gaps = np.diff(rows)
        good = [g for g in gaps if RUNG_GAP[0] <= g <= RUNG_GAP[1]]
        if len(good) + 1 < MIN_RUNGS:
            continue
        out.append(LadderColumn(x=int(cent[i][0]) + 60, top_y=int(y + y1),
                                bottom_y=int(y + bh + y1), rungs=len(good) + 1,
                                score=0.5 + 0.05 * len(good)))
    return out


def find_ladder_columns(frame: np.ndarray, y1: int = 40, y2: Optional[int] = None,
                        threshold: float = 0.72,
                        map_id: Optional[int] = None,
                        expect_x: Optional[int] = None,
                        rope_id=None) -> List[LadderColumn]:
    if frame is None or frame.size == 0:
        return []
    # C-339：该图专属 Alpha 掩码模板优先（只比前景像素，背景色无关）
    try:
        from src.vision.masked_template import match_columns, templates_for
        tpls = [t for t in templates_for(map_id, rope_id=rope_id) if t.is_ladder] \
            or templates_for(map_id, rope_id=rope_id)
        if tpls:
            hits = match_columns(frame, tpls, roi=(0, frame.shape[1], y1, y2 or frame.shape[0]),
                                 expect_x=expect_x)
            if hits:
                return [LadderColumn(x=int(cx), top_y=int(y1),
                                     bottom_y=int(y2 or frame.shape[0]),
                                     rungs=0, score=float(sc))
                        for sc, cx, cy, s in hits]
    except Exception:
        pass
    h = frame.shape[0]
    y2 = h - 60 if y2 is None else min(y2, h)
    cols = _template_match(frame, threshold=threshold)
    cols = [c for c in cols if c.top_y >= 0 and c.bottom_y <= h]
    if not cols:
        cols = _color_geom(frame, y1, y2)
    cols.sort(key=lambda c: -c.length)
    return cols


def nearest_ladder(cols: List[LadderColumn], x: int) -> Optional[LadderColumn]:
    if not cols:
        return None
    return min(cols, key=lambda c: abs(c.x - x))
