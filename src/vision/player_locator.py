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
    # 早退阈值：整块铭牌匹配到这个分数就认为命中，不再跑其余 9 个碎片
    EARLY_EXIT_SCORE = 0.80
    # 有 prev 时的搜索半径（4 帧内人物移动不了多远，150px 足够）
    PREV_RADIUS = 150

    def find(self, frame: np.ndarray, prev=None) -> AnchorResult:
        if frame is None or not self.available:
            return AnchorResult(None, 0.0, False)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        votes: List[Tuple[float, float, float]] = []

        # ---- 有 prev：小窗口 + 整块铭牌早退（1 次匹配，通常 <10ms）----
        if prev is not None:
            R = self.PREV_RADIUS
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 60)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= 60 and gy2 - gy1 >= 60:
                sub = gray[gy1:gy2, gx1:gx2]
                full = next((p for p in self.parts if p[0] == "full"), None)
                if full is not None:
                    _n, tpl, dx, dy = full
                    th, tw = tpl.shape[:2]
                    if sub.shape[0] >= th and sub.shape[1] >= tw:
                        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
                        _, score, _, loc = cv2.minMaxLoc(res)
                        if score >= self.EARLY_EXIT_SCORE:
                            feet_x = gx1 + loc[0] + tw / 2.0 + dx
                            feet_y = gy1 + loc[1] + dy
                            return AnchorResult((int(feet_x), int(feet_y)), float(score),
                                                True, "nametag_fast", 0.0, 1)
                # 分不够 → 走完整投票（仍然只在窗口内）
                return self._vote(gray, prev, crop=(gx1, gy1, sub))

        # ---- 无 prev：整图搜索（先整块铭牌，命中即早退）----
        full = next((p for p in self.parts if p[0] == "full"), None)
        if full is not None:
            _n, tpl, dx, dy = full
            th, tw = tpl.shape[:2]
            if gray.shape[0] >= th and gray.shape[1] >= tw:
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score >= self.EARLY_EXIT_SCORE:
                    feet_x = loc[0] + tw / 2.0 + dx
                    feet_y = loc[1] + dy
                    return AnchorResult((int(feet_x), int(feet_y)), float(score),
                                        True, "nametag_fast", 0.0, 1)
        return self._vote(gray, prev, crop=None)

    def _vote(self, gray: np.ndarray, prev, crop=None) -> AnchorResult:
        """完整多部件投票（无早退）。crop=(gx1, gy1, sub) 时只在窗口内搜。"""
        votes: List[Tuple[float, float, float]] = []
        pad_left = pad_top = 0
        src = gray
        if crop is not None:
            pad_left, pad_top, src = crop
        for name, tpl, dx, dy in self.parts:
            th, tw = tpl.shape[:2]
            if th < 8 or tw < 8 or src.shape[0] < th or src.shape[1] < tw:
                continue
            res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
            if prev is not None:
                cx = int(prev[0] - dx - tw / 2) - pad_left
                cy = int(prev[1] - dy) - pad_top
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
            votes.append((loc[0] + tw / 2.0 + dx, loc[1] + dy, float(score)))

        if not votes:
            hat = self._find_hat(gray, prev)
            if hat is not None:
                return hat
            return AnchorResult(None, 0.0, False)

        votes.sort(key=lambda v: v[2], reverse=True)
        ref = votes[0]
        cluster = [v for v in votes if abs(v[0] - ref[0]) <= 40 and abs(v[1] - ref[1]) <= 25]
        if len(cluster) < self.min_votes and len(self.parts) > 1:
            cluster = [ref]
        xs = [v[0] for v in cluster]
        ys = [v[1] for v in cluster]
        score = max(v[2] for v in cluster)
        return AnchorResult((int(np.median(xs)), int(np.median(ys))), float(score),
                            True, "nametag", 0.0, len(cluster))

    def _find_hat(self, gray: np.ndarray, prev=None) -> Optional[AnchorResult]:
        """帽子兜底：**有 prev 时只搜窗口**；无 prev 时 0.5x 粗搜 + 原图精修。

        之前这里永远全图匹配（1366×768），一次就是几百毫秒，是"快照过期"的主因之一。
        """
        if self.hat is None:
            return None
        th, tw = self.hat.shape[:2]
        if gray.shape[0] < th or gray.shape[1] < tw:
            return None

        if prev is not None:
            R = 220
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 120)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= tw and gy2 - gy1 >= th:
                sub = gray[gy1:gy2, gx1:gx2]
                res = cv2.matchTemplate(sub, self.hat, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score >= 0.62:
                    return AnchorResult((int(gx1 + loc[0] + tw / 2), int(gy1 + loc[1] + th + 60)),
                                        float(score), True, "hat", float(score), 1)
                return None

        # 无 prev：0.5x 粗搜 + 原图 ±10px 精修
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sth, stw = max(8, int(th * 0.5)), max(8, int(tw * 0.5))
        if small.shape[0] < sth or small.shape[1] < stw:
            return None
        stpl = cv2.resize(self.hat, (stw, sth), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(small, stpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.55:
            return None
        cx, cy = loc[0] * 2, loc[1] * 2
        x1, y1 = max(0, cx - 10), max(0, cy - 10)
        x2, y2 = min(gray.shape[1], cx + tw + 10), min(gray.shape[0], cy + th + 10)
        sub = gray[y1:y2, x1:x2]
        if sub.shape[0] < th or sub.shape[1] < tw:
            return None
        res2 = cv2.matchTemplate(sub, self.hat, cv2.TM_CCOEFF_NORMED)
        _, score2, _, loc2 = cv2.minMaxLoc(res2)
        if score2 < 0.62:
            return None
        return AnchorResult((int(x1 + loc2[0] + tw / 2), int(y1 + loc2[1] + th + 60)),
                            float(score2), True, "hat", float(score2), 1)
