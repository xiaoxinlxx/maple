"""player_dot.py - 小地图角色标记提取

颜色语义（**所有者已确认**）：
  - **黄色 = 本角色**（H24~42，S≥90，V≥170）；
  - **红色 = 其他玩家**（H<10 或 >170），**绝不能用来定位自己**；
  - 青色 = 小地图传送点图标。

因此：只认黄色；红色候选函数保留但**默认不参与**（供将来做"其他玩家识别"用）。
多候选取"最接近上一帧位置"；连续性失效返回 None（不回退到远处黄块）。
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

# 红色（角色）
RED_LO1 = (0, 120, 120)
RED_HI1 = (10, 255, 255)
RED_LO2 = (170, 120, 120)
RED_HI2 = (180, 255, 255)

# 黄色（兜底）
LOWER = np.array([24, 90, 170], np.uint8)
UPPER = np.array([42, 255, 255], np.uint8)

MIN_SIZE = 3
MAX_SIZE = 7
MIN_AREA = 6
MAX_AREA = 42
MIN_ASPECT = 0.55
MAX_ASPECT = 1.8


def _blobs(mask: np.ndarray, w: int, h: int) -> List[Tuple[float, float, int]]:
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: List[Tuple[float, float, int]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (MIN_SIZE <= bw <= MAX_SIZE and MIN_SIZE <= bh <= MAX_SIZE):
            continue
        if area < MIN_AREA or area > MAX_AREA:
            continue
        aspect = bw / max(1.0, float(bh))
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        # 贴边不再直接丢弃：角色在地图边缘时黄点会紧贴画布边框
        if x < 0 or y < 0 or x + bw > w or y + bh > h:
            continue
        if (x == 0 or y == 0 or x + bw == w or y + bh == h) and area < 12:
            continue   # 极小的贴边噪点仍排除
        out.append((float(centroids[i][0]), float(centroids[i][1]), int(area)))
    return out


def _red_candidates(inner_bgr: np.ndarray) -> List[Tuple[float, float, int]]:
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array(RED_LO1, np.uint8), np.array(RED_HI1, np.uint8))
    m2 = cv2.inRange(hsv, np.array(RED_LO2, np.uint8), np.array(RED_HI2, np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    h, w = inner_bgr.shape[:2]
    return _blobs(mask, w, h)


def _yellow_candidates(inner_bgr: np.ndarray) -> List[Tuple[float, float, int]]:
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    h, w = inner_bgr.shape[:2]
    return _blobs(mask, w, h)


# 兼容旧接口
def _candidates(inner_bgr: np.ndarray) -> List[Tuple[float, float, int]]:
    reds = _red_candidates(inner_bgr)
    return reds if reds else _yellow_candidates(inner_bgr)


def find_player_dot(
    inner_bgr: np.ndarray,
    prev: Optional[Tuple[float, float]] = None,
    max_jump: float = 60.0,
) -> Optional[Tuple[float, float]]:
    """返回内画布坐标系下的 (x, y)；优先红色角色标记。"""
    if inner_bgr is None or inner_bgr.size == 0:
        return None
    for cands in (_yellow_candidates(inner_bgr),):
        if not cands:
            continue
        if prev is not None:
            near = [c for c in cands
                    if abs(c[0] - prev[0]) <= max_jump and abs(c[1] - prev[1]) <= max_jump]
            if near:
                return min(near, key=lambda c: (c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2)[:2]
            return None      # 连续性失效：宁可 None，也不要跳到别处的同色块
        h, w = inner_bgr.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        best = min(cands, key=lambda c: ((c[0] - cx) ** 2 + (c[1] - cy) ** 2) / max(1, c[2]))
        return best[0], best[1]
    return None
