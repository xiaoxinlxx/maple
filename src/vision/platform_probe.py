"""platform_probe.py - 平台巡逻：从画面识别"脚下这块平台"的左右边界

不依赖世界坐标，任何地图都能用：
  1. 从角色脚底往下扫若干行，找"连续同色横带"（平台表面）；
  2. 以角色所在列为中心向左右扩展，得到平台在屏幕上的 [left, right]；
  3. 巡逻方向 = 离得远的那一侧，接近边缘安全边距时反向。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PlatformSpan:
    left: int
    right: int
    surface_y: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)


def _run_around(row: np.ndarray, x: int, tolerance: int) -> Tuple[int, int, int]:
    """在单行里以 x 为中心向左右扩展，返回 (left, right, run_len)。"""
    ref = row[x].astype(np.int16)
    ok = np.abs(row.astype(np.int16) - ref[None, :]).sum(axis=1) <= tolerance
    left = x
    while left > 0 and ok[left - 1]:
        left -= 1
    right = x
    w = row.shape[0]
    while right < w - 1 and ok[right + 1]:
        right += 1
    return left, right, right - left


def probe_platform(frame: np.ndarray, feet: Tuple[int, int],
                   max_drop: int = 160, tolerance: int = 46,
                   min_run: int = 220) -> Optional[PlatformSpan]:
    """向下扫描找脚下平台；返回屏幕区间。识别不到返回 None。"""
    if frame is None or feet is None:
        return None
    fx, fy = int(feet[0]), int(feet[1])
    h, w = frame.shape[:2]
    if not (0 <= fx < w):
        return None
    best: Optional[PlatformSpan] = None
    start = max(1, min(h - 2, fy))
    for y in range(start, min(h - 2, fy + max_drop)):
        left, right, run = _run_around(frame[y], fx, tolerance)
        if run >= min_run:
            # 优先取最靠上的一条（离脚最近的地面）
            best = PlatformSpan(left=left, right=right, surface_y=y)
            break
    return best


def choose_patrol_direction(span: PlatformSpan, player_x: int, margin: int = 70) -> str:
    """平台巡逻方向：离哪边远往哪边走；贴边则反向。"""
    left_room = player_x - span.left
    right_room = span.right - player_x
    if left_room <= margin and right_room > margin:
        return "right"
    if right_room <= margin and left_room > margin:
        return "left"
    return "right" if right_room >= left_room else "left"
