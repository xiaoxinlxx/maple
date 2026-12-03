"""hero_locator.py - 用「铭牌 + 帽子(左/右)」定位自己，并判定朝向

素材（**C-183 起只维护 3 张**，与 `PlayerLocator` 读同一套，换客户端只裁一遍）：
    assets/templates/player_nametag.png  铭牌/名字条（主）
    assets/templates/hat_left.png        帽子朝左
    assets/templates/hat_right.png       帽子朝右

    兼容回落：老目录若还有 nameplate.png，会与 player_nametag.png 一起加载取高分。

定位优先级：
    1. 铭牌匹配成功 → 锚点 = (铭牌中心X, 铭牌顶Y)；同时用帽子辅助校验/判朝向
    2. 铭牌被遮挡 → 用帽子定位：锚点 X = 帽子中心X，脚底 Y = 帽子底 + hat_to_feet
    3. 两者都失败 → 返回未匹配

朝向：hat_left / hat_right 谁的分高就是朝哪边（帽子会随朝向镜像）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class HeroPose:
    anchor: Optional[Tuple[int, int]]     # 脚底中心（视口像素）
    facing: Optional[str]                 # "left" / "right" / None
    plate_score: float = 0.0
    hat_left_score: float = 0.0
    hat_right_score: float = 0.0
    source: str = "none"                  # "nameplate" / "hat" / "none"

    @property
    def matched(self) -> bool:
        return self.anchor is not None


class HeroLocator:
    def __init__(self, template_dir: str, plate_threshold: float = 0.55,
                 hat_threshold: float = 0.60, prev_radius: int = 420,
                 hat_to_feet: int = 62):
        self.dir = template_dir
        self.plate_threshold = float(plate_threshold)
        self.hat_threshold = float(hat_threshold)
        self.prev_radius = int(prev_radius)
        self.hat_to_feet = int(hat_to_feet)     # 帽子底边到脚底的像素差
        # C-183：与 PlayerLocator 统一到同一套文件名（player_nametag 主、nameplate 兼容回落）。
        # 原先还加载 player_namebar.png —— 它和铭牌是同一种图像，纯属重复，已并入整合。
        self.plates = [t for t in (self._load("player_nametag.png"),
                                   self._load("nameplate.png")) if t is not None]
        self.plate = self.plates[0] if self.plates else None
        self.hat_l = self._load("hat_left.png")
        self.hat_r = self._load("hat_right.png")

    def _load(self, name: str):
        p = os.path.join(self.dir, name)
        if not os.path.isfile(p):
            return None
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @property
    def available(self) -> bool:
        return bool(self.plates) or self.hat_l is not None or self.hat_r is not None

    def _match(self, gray, tpl, prev):
        th, tw = tpl.shape[:2]
        if gray.shape[0] < th or gray.shape[1] < tw:
            return 0.0, None
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        if prev is not None:
            cx, cy = int(prev[0] - tw // 2), int(prev[1] + th)
            r = self.prev_radius
            x1, y1 = max(0, cx - r), max(0, cy - r)
            x2, y2 = min(res.shape[1], cx + r + 1), min(res.shape[0], cy + r + 1)
            sub = res[y1:y2, x1:x2]
            if sub.size:
                _, s, _, loc = cv2.minMaxLoc(sub)
                return float(s), (loc[0] + x1, loc[1] + y1)
        _, s, _, loc = cv2.minMaxLoc(res)
        return float(s), loc

    def find(self, frame: np.ndarray, prev=None) -> HeroPose:
        if frame is None or not self.available:
            return HeroPose(None, None)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        plate_s, plate_loc, plate_tpl = 0.0, None, None
        for tpl in self.plates:
            sc, lc = self._match(gray, tpl, prev)
            if sc > plate_s:
                plate_s, plate_loc, plate_tpl = sc, lc, tpl

        hl_s = hr_s = 0.0
        hl_loc = hr_loc = None
        if self.hat_l is not None:
            hl_s, hl_loc = self._match(gray, self.hat_l, prev)
        if self.hat_r is not None:
            hr_s, hr_loc = self._match(gray, self.hat_r, prev)

        facing = None
        if hl_s > 0 or hr_s > 0:
            facing = "left" if hl_s >= hr_s else "right"

        # 1) 铭牌优先
        if plate_loc is not None and plate_s >= self.plate_threshold:
            tw = plate_tpl.shape[1]
            anchor = (int(plate_loc[0] + tw // 2), int(plate_loc[1]))
            return HeroPose(anchor, facing, plate_s, hl_s, hr_s, "nameplate")

        # 2) 帽子兜底
        hat_s, hat_loc, hat_tpl = (hl_s, hl_loc, self.hat_l) if hl_s >= hr_s else (hr_s, hr_loc, self.hat_r)
        if hat_loc is not None and hat_tpl is not None and hat_s >= self.hat_threshold:
            th, tw = hat_tpl.shape[:2]
            anchor = (int(hat_loc[0] + tw // 2), int(hat_loc[1] + th + self.hat_to_feet))
            return HeroPose(anchor, facing, plate_s, hl_s, hr_s, "hat")

        return HeroPose(None, facing, plate_s, hl_s, hr_s, "none")
