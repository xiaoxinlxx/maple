"""status_bars.py - 从底部状态栏读取 HP / MP 比例（像素法，不用 OCR）

实测几何（1366x768 客户区）：
    HP 条   x 466..644, y 747..763
    MP 条   x 656..834, y 747..763
判据：逐列统计彩色像素占比，>=40% 视为"已填充"列；比例 = 填充列数 / 条宽。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class BarsConfig:
    hp_rect: Tuple[int, int, int, int] = (466, 747, 178, 16)   # x, y, w, h
    mp_rect: Tuple[int, int, int, int] = (656, 747, 178, 16)
    fill_threshold: float = 0.40

    @classmethod
    def from_dict(cls, raw: Optional[dict]) -> "BarsConfig":
        """从 `config.json: status_bars` 构造；缺项回落默认矩形。

        SKILL.md 可移植性：矩形只在配置文件里，代码不写死客户端几何。
        换客户端（测试端 1366×768 / 怀旧服实际客户区）必须重标并写回 config。
        """
        cfg = cls()
        if not isinstance(raw, dict):
            return cfg

        def _rect(key: str, fallback: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
            v = raw.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 4:
                try:
                    vals = tuple(int(round(float(x))) for x in v)
                except (TypeError, ValueError):
                    return fallback
                if vals[2] > 0 and vals[3] > 0:
                    return vals  # type: ignore[return-value]
            return fallback

        cfg.hp_rect = _rect("hp_rect", cfg.hp_rect)
        cfg.mp_rect = _rect("mp_rect", cfg.mp_rect)
        try:
            thr = float(raw.get("fill_threshold", cfg.fill_threshold))
            if 0.05 <= thr <= 0.95:
                cfg.fill_threshold = thr
        except (TypeError, ValueError):
            pass
        return cfg


def _fill_ratio(frame: np.ndarray, rect: Tuple[int, int, int, int],
                lower1, upper1, lower2=None, upper2=None,
                fill_threshold: float = 0.40) -> Optional[float]:
    x, y, w, h = rect
    if frame.shape[0] < y + h or frame.shape[1] < x + w:
        return None
    roi = frame[y:y + h, x:x + w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower1, np.uint8), np.array(upper1, np.uint8))
    if lower2 is not None:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lower2, np.uint8),
                                               np.array(upper2, np.uint8)))
    if h <= 0 or w <= 0:
        return None
    col_hits = (mask > 0).sum(axis=0) / float(h)
    filled = int((col_hits >= fill_threshold).sum())
    return filled / float(w)


def read_bars(frame: np.ndarray, cfg: Optional[BarsConfig] = None) -> Tuple[Optional[float], Optional[float]]:
    """返回 (hp_ratio, mp_ratio)，各自 0.0~1.0；读不到返回 None。"""
    if frame is None or frame.ndim != 3:
        return None, None
    cfg = cfg or BarsConfig()
    hp = _fill_ratio(frame, cfg.hp_rect, (0, 120, 100), (12, 255, 255),
                     (168, 120, 100), (180, 255, 255), cfg.fill_threshold)
    mp = _fill_ratio(frame, cfg.mp_rect, (98, 120, 100), (138, 255, 255),
                     None, None, cfg.fill_threshold)
    return hp, mp
