"""player_locator.py - 主视口角色定位（铭牌为主 + 帽子为辅）

参考包 `main_view_detector._load_player_templates` 的做法：
  1. 铭牌切成多部件（full / left / right / mid / 6 个重叠小块），每块记录
     "相对铭牌中心的 x 偏移" 与 "脚底偏移"，命中后反推铭牌中心，做一致性投票；
  2. 帽子（player_hat.png）作为辅证：在候选锚点上方窗口内匹配，命中则用它
     修正锚点 x，并在铭牌被遮挡时提供备用定位。

产出：AnchorResult(anchor=(feet_x, feet_y), score, matched, source)
  source ∈ {"nametag", "hat", "none"}
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

TEMPLATE_DIR = os.path.join("assets", "templates")


@dataclass
class AnchorResult:
    anchor: Optional[Tuple[int, int]]
    score: float
    matched: bool
    source: str = "none"
    hat_score: float = 0.0
    votes: int = 0


class PlayerLocator:
    def __init__(self, template_dir: str, min_score: float = 0.55,
                 prev_radius: int = 420, min_votes: int = 2):
        self.template_dir = template_dir
        self.min_score = float(min_score)
        self.prev_radius = int(prev_radius)
        self.min_votes = max(1, int(min_votes))
        self.parts: List[Tuple[str, np.ndarray, float, float]] = []  # name, gray, dx, dy
        self.nametag_size = (0, 0)
        self.feet_offset_y = 0
        self.hat: Optional[np.ndarray] = None
        self._load()

    # ---------- 模板 ----------
    def _load(self):
        nt_path = os.path.join(self.template_dir, "player_nametag.png")
        if not os.path.isfile(nt_path):
            return
        img = cv2.imdecode(np.fromfile(nt_path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        h, w = img.shape[:2]
        self.nametag_size = (w, h)
        # 铭牌条模式（h 小、横向长）：脚底在铭牌顶边
        self.feet_offset_y = 0 if (h <= 50 or w / max(1, h) >= 1.8) else max(45, h - 45)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.parts.append(("full", gray, 0.0, self.feet_offset_y))
        if w >= 24:
            self.parts.append(("left", gray[:, :w // 2], -w / 4.0, self.feet_offset_y))
            self.parts.append(("right", gray[:, w // 2:], w / 4.0, self.feet_offset_y))
            self.parts.append(("mid", gray[:, w // 4: 3 * w // 4], 0.0, self.feet_offset_y))
        if w >= 48 and h >= 24:
            specs = [
                ("top_left", 0, max(30, w * 40 // 100), 0, h // 2),
                ("top_mid", w * 22 // 100, w * 68 // 100, 0, h // 2),
                ("top_right", w * 55 // 100, w, 0, h // 2),
                ("bottom_left", 0, max(30, w * 40 // 100), h // 2, h),
                ("bottom_mid", w * 22 // 100, w * 68 // 100, h // 2, h),
                ("bottom_right", w * 55 // 100, w, h // 2, h),
            ]
            for label, x1, x2, y1, y2 in specs:
                x1, x2, y1, y2 = int(x1), int(x2), int(y1), int(y2)
                if x2 - x1 < 20 or y2 - y1 < 12:
                    continue
                self.parts.append((label, gray[y1:y2, x1:x2],
                                   ((x1 + x2) / 2.0) - (w / 2.0),
                                   self.feet_offset_y - y1))

        hat_path = os.path.join(self.template_dir, "player_hat.png")
        if os.path.isfile(hat_path):
            hat = cv2.imdecode(np.fromfile(hat_path, np.uint8), cv2.IMREAD_COLOR)
            if hat is not None and hat.shape[0] >= 10 and hat.shape[1] >= 10:
                self.hat = cv2.cvtColor(hat, cv2.COLOR_BGR2GRAY)

    @property
    def available(self) -> bool:
        return bool(self.parts) or self.hat is not None

    # ---------- 匹配 ----------
    def find(self, frame: np.ndarray, prev=None) -> AnchorResult:
        if frame is None or not self.available:
            return AnchorResult(None, 0.0, False)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        votes: List[Tuple[float, float, float]] = []   # (feet_x, feet_y, score)

        # **性能关键**：有上一帧位置时只在本地区域做匹配（全画面 1366×768 模板匹配约 110ms/帧）
        crop = None
        if prev is not None:
            R = 240
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 80)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= 60 and gy2 - gy1 >= 60:
                crop = (gx1, gy1, gray[gy1:gy2, gx1:gx2])
        for name, tpl, dx, dy in self.parts:
            th, tw = tpl.shape[:2]
            if th < 8 or tw < 8 or gray.shape[0] < th or gray.shape[1] < tw:
                continue
            src = crop[2] if crop is not None and crop[2].shape[0] >= th and crop[2].shape[1] >= tw else gray
            res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
            if crop is not None and src is crop[2]:
                # 局部搜索：把结果贴回"全局坐标"语义
                pad_top = crop[1]
                pad_left = crop[0]
            else:
                pad_top = pad_left = 0
            if prev is not None:
                cx = int(prev[0] - dx - tw / 2)
                cy = int(prev[1] - dy)
                r = self.prev_radius
                x1, y1 = max(0, cx - r), max(0, cy - r)
                x2, y2 = min(res.shape[1], cx + r + 1), min(res.shape[0], cy + r + 1)
                sub = res[y1:y2, x1:x2]
                if sub.size == 0:
                    continue
                _, score, _, loc = cv2.minMaxLoc(sub)
                loc = (loc[0] + x1 + pad_left, loc[1] + y1 + pad_top)
            else:
                _, score, _, loc = cv2.minMaxLoc(res)
                loc = (loc[0] + pad_left, loc[1] + pad_top)
            if score < self.min_score:
                continue
            feet_x = loc[0] + tw / 2.0 + dx
            feet_y = loc[1] + dy
            votes.append((feet_x, feet_y, float(score)))

        if not votes:
            hat = self._find_hat(gray, prev)
            if hat is not None:
                return hat
            return AnchorResult(None, 0.0, False)

        # 一致性投票：以最高分票为基准，把 ±40px 内的票聚成一簇
        votes.sort(key=lambda v: v[2], reverse=True)
        ref = votes[0]
        cluster = [v for v in votes if abs(v[0] - ref[0]) <= 40 and abs(v[1] - ref[1]) <= 25]
        if len(cluster) < self.min_votes and len(self.parts) > 1:
            # 票数不足时仍接受最高分单票（局部被遮挡常见）
            cluster = [ref]
        xs = [v[0] for v in cluster]
        ys = [v[1] for v in cluster]
        score = max(v[2] for v in cluster)
        anchor = (int(np.median(xs)), int(np.median(ys)))
        return AnchorResult(anchor, float(score), True, "nametag", 0.0, len(cluster))

    def _find_hat(self, gray: np.ndarray, prev=None) -> Optional[AnchorResult]:
        if self.hat is None:
            return None
        th, tw = self.hat.shape[:2]
        if gray.shape[0] < th or gray.shape[1] < tw:
            return None
        res = cv2.matchTemplate(gray, self.hat, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.62:
            return None
        # 帽子中心 x ≈ 角色中心 x；帽子底边到脚底约 60px（本角色实测）
        feet_x = int(loc[0] + tw / 2)
        feet_y = int(loc[1] + th + 60)
        return AnchorResult((feet_x, feet_y), float(score), True, "hat", float(score), 1)
