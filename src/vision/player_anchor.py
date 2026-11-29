"""player_anchor.py - 主视口角色锚点定位（脚底中心）

原理：角色脚下固定有一块「称号条」（蓝底金边 + 白色文字）。它随角色移动、
不随朝向翻转，形状稳定，比直接找角色立绘可靠得多。

用法：
    loc = PlayerAnchorLocator("assets/templates/player_title_bar.png")
    res = loc.find(frame)     # -> AnchorResult(anchor=(feet_x, feet_y), score)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

DEFAULT_TEMPLATE = os.path.join("assets", "templates", "player_title_bar.png")


@dataclass
class AnchorResult:
    anchor: Optional[Tuple[int, int]]   # 脚底中心（视口像素）
    score: float
    matched: bool


class PlayerAnchorLocator:
    def __init__(self, template_path: str, threshold: float = 0.70,
                 feet_gap: int = 2, max_scale: float = 1.15,
                 prev_threshold: float = 0.50, prev_radius: int = 420):
        """feet_gap：称号条顶边到脚底的像素差（实测约 2px，可微调）。

        prev_threshold/prev_radius：有上一帧锚点时，只在附近窗口内找，且允许更低分数
        （实测 UI 遮挡时分数会掉到 0.6，但位置仍然正确）。
        """
        self.template_path = template_path
        self.threshold = float(threshold)
        self.prev_threshold = float(prev_threshold)
        self.prev_radius = int(prev_radius)
        self.feet_gap = int(feet_gap)
        self.max_scale = float(max_scale)
        self._templates = []
        self._load()

    def _load(self):
        if not os.path.isfile(self.template_path):
            return
        tpl = cv2.imdecode(np.fromfile(self.template_path, np.uint8), cv2.IMREAD_COLOR)
        if tpl is None:
            return
        self._templates.append(tpl)
        # 预留轻微缩放容忍（DPI / 窗口缩放变化时）
        for s in (1.05, 0.95):
            if abs(s - 1.0) <= self.max_scale - 1.0 + 1e-6:
                self._templates.append(cv2.resize(tpl, None, fx=s, fy=s,
                                                  interpolation=cv2.INTER_AREA))

    @property
    def available(self) -> bool:
        return bool(self._templates)

    def find(self, frame: np.ndarray, prev=None) -> AnchorResult:
        if frame is None or not self._templates:
            return AnchorResult(None, 0.0, False)
        best = (0.0, None, None)
        for tpl in self._templates:
            th, tw = tpl.shape[:2]
            if frame.shape[0] < th or frame.shape[1] < tw:
                continue
            res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
            if prev is not None:
                # 只在上一帧锚点附近取峰值，避免 UI/其它玩家名字抢分
                cx, cy = int(prev[0] - tw // 2), int(prev[1] - th // 2)
                r = self.prev_radius
                y1 = max(0, cy - r)
                y2 = min(res.shape[0], cy + r + 1)
                x1 = max(0, cx - r)
                x2 = min(res.shape[1], cx + r + 1)
                if y2 > y1 and x2 > x1:
                    sub = res[y1:y2, x1:x2]
                    _, score, _, loc = cv2.minMaxLoc(sub)
                    loc = (loc[0] + x1, loc[1] + y1)
                    score = float(score) * 1.06   # 近邻匹配给一点补偿
                else:
                    _, score, _, loc = cv2.minMaxLoc(res)
                    score = float(score)
            else:
                _, score, _, loc = cv2.minMaxLoc(res)
                score = float(score)
            if score > best[0]:
                best = (score, loc, (tw, th))
        score, loc, size = best
        limit = self.prev_threshold if prev is not None else self.threshold
        if not loc or score < limit:
            return AnchorResult(None, score, False)
        tw, th = size
        feet_x = int(loc[0] + tw // 2)
        feet_y = int(loc[1] - self.feet_gap)
        return AnchorResult((feet_x, feet_y), score, True)
