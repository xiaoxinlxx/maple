"""namebar_locator.py - 用"自己的名字条"定位角色（比称号条更唯一）

称号条（中级冒险家勋章）在很多玩家身上都有，同图人多时会误匹配到别人 →
锚点抖动 → 速度估计失效。名字条含角色名，唯一性强。

接口与 `PlayerLocator.find()` 一致（返回 .anchor / .matched / .score）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class NameResult:
    anchor: Optional[Tuple[int, int]]
    score: float
    matched: bool
    source: str = "namebar"


class NamebarLocator:
    def __init__(self, template_path: str, threshold: float = 0.55,
                 prev_radius: int = 420):
        self.threshold = float(threshold)
        self.prev_radius = int(prev_radius)
        self.tpl = None
        if os.path.isfile(template_path):
            img = cv2.imdecode(np.fromfile(template_path, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self.tpl = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @property
    def available(self) -> bool:
        return self.tpl is not None

    def find(self, frame: np.ndarray, prev=None) -> NameResult:
        if frame is None or self.tpl is None:
            return NameResult(None, 0.0, False)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        th, tw = self.tpl.shape[:2]
        if gray.shape[0] < th or gray.shape[1] < tw:
            return NameResult(None, 0.0, False)
        res = cv2.matchTemplate(gray, self.tpl, cv2.TM_CCOEFF_NORMED)
        if prev is not None:
            cx = int(prev[0] - tw // 2)
            cy = int(prev[1])
            r = self.prev_radius
            x1, y1 = max(0, cx - r), max(0, cy - r)
            x2, y2 = min(res.shape[1], cx + r + 1), min(res.shape[0], cy + r + 1)
            sub = res[y1:y2, x1:x2]
            if sub.size:
                _, score, _, loc = cv2.minMaxLoc(sub)
                loc = (loc[0] + x1, loc[1] + y1)
            else:
                _, score, _, loc = cv2.minMaxLoc(res)
        else:
            _, score, _, loc = cv2.minMaxLoc(res)
        if score < self.threshold:
            return NameResult(None, float(score), False)
        anchor = (int(loc[0] + tw // 2), int(loc[1]))
        return NameResult(anchor, float(score), True)
