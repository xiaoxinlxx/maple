"""status_bars.py - 从底部状态栏读取 HP / MP 比例（像素法，不用 OCR）

实测几何（1366x768 客户区）：
    HP 条   x 466..644, y 747..763
    MP 条   x 656..834, y 747..763
判据（C-284 重写）：
  1. 逐列统计彩色像素占比，>=40% 视为"已填充"列；
  2. 血条上的**白色数字/特效**会把已填充列拦腰截断 → 旧口径系统性偏低
     （实机 HP 读数偏低 ~0.08）。白色低饱和像素记为"遮挡列"，凡位于
     **最后一个有效彩色列（前沿）**之前的遮挡列按已填充计——数字永远画在
     条身内部，不会整体越过填充前沿；
  3. 前沿取"最后一列彩色"；若其前一列连填充都不算（孤立特效/噪点列）→
     退一格再试，防止特效把比例顶到虚高；
  4. 全条彩色+文字证据 < 2% → **None**（纯黑/无效切图帧），绝不返回 0.0 冒充。

C-314：新增 EXP 条（`status_bars.exp_rect`，未配置则不读、返回 None）。
  实测 `logs/_probe/shot.png`（1366x768）EXP 填充色 HSV≈(32~33, 252, 196)，
  未填充底色为灰 (0,0,158)；沿用同一套抗数字遮挡 / 无效帧返回 None 口径。
  `read_bars()` 默认仍返回 (hp, mp) 二元组（兼容旧调用方），
  `with_exp=True` 时返回 (hp, mp, exp)；也可单独调 `read_exp()`。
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
    # C-314：EXP 条矩形；None = 未标定（不读，exp_ratio 恒 None）
    exp_rect: Optional[Tuple[int, int, int, int]] = None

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
        _exp = _rect("exp_rect", (0, 0, 0, 0))
        cfg.exp_rect = _exp if _exp[2] > 0 and _exp[3] > 0 else None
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
    """单条填充比例。**返回 None = 无效帧**（纯黑/切图失效），不伪造 0（C-284）。

    口径见模块 docstring：彩色列 + 前沿内白色文字遮挡列，前沿 = 最后一列彩色。
    """
    x, y, w, h = rect
    if frame is None or w <= 0 or h <= 0:
        return None
    if frame.shape[0] < y + h or frame.shape[1] < x + w:
        return None
    roi = frame[y:y + h, x:x + w]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, np.array(lower1, np.uint8), np.array(upper1, np.uint8))
    if lower2 is not None:
        color = cv2.bitwise_or(color, cv2.inRange(hsv, np.array(lower2, np.uint8),
                                                  np.array(upper2, np.uint8)))
    # 白色数字/特效（低饱和高亮度）+ 黑边数字轮廓（低亮度）：穿透白字黑边数字遮挡
    text = cv2.inRange(hsv, np.array((0, 0, 170), np.uint8),
                       np.array((180, 60, 255), np.uint8))
    dark = cv2.inRange(hsv, np.array((0, 0, 0), np.uint8),
                       np.array((180, 100, 75), np.uint8))
    # 纯黑/无效切图帧：彩色 + 文字证据都几乎没有 → None（读不到就说读不到）
    if ((color > 0).sum() + (text > 0).sum()) < 0.02 * w * h:
        return None
    # 异色弹窗/非本条面板大面积遮挡 → None，避免误报低血或 0%
    foreign = (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 70) & (color == 0)
    if float(foreign.mean()) > 0.35:
        return None
    col_color = (color > 0).sum(axis=0) / float(h)
    col_text = (text > 0).sum(axis=0) / float(h)
    col_dark = (dark > 0).sum(axis=0) / float(h)
    colored = col_color >= fill_threshold
    occluded = (~colored) & (
        (col_text >= fill_threshold)
        | (((col_color + col_text + col_dark) >= fill_threshold)
           & ((col_text >= 0.08) | ((col_color >= 0.15) & (col_dark >= 0.15))))
    )
    cidx = np.where(colored)[0]
    if cidx.size == 0:
        # 整片纯白/均匀高亮弹窗盖住时返回 None，不冒充 0%
        if float((text > 0).mean()) > 0.85 or float(roi.std()) < 6.0:
            return None
        # 没有任何有效彩色列：条在（有真实数字对比度）但填充低于文字宽度 → 空条 0.0
        # （血条真排空时按 0 处理，PotionGuard 的 min_valid 会兜住误触发）
        return 0.0
    filled = colored | occluded
    # 前沿 = 最后一列彩色；若其前一列连填充都不算（孤立特效列）→ 退一格再试
    last = int(cidx[-1])
    if last > 0 and not bool(filled[last - 1]):
        cidx = cidx[:-1]
        if cidx.size == 0:
            return 0.0
        last = int(cidx[-1])
    return float(filled[:last + 1].sum()) / float(w)


# 怀旧服 + UVC MJPG 压缩实测色带（边缘略有掉饱和/变暗，同时远离 HUD 暗底与灰空槽）
HP_HSV_LO1 = (0, 95, 75)
HP_HSV_HI1 = (14, 255, 255)
HP_HSV_LO2 = (165, 95, 75)
HP_HSV_HI2 = (180, 255, 255)
HP_HSV_RANGES = ((HP_HSV_LO1, HP_HSV_HI1), (HP_HSV_LO2, HP_HSV_HI2))

MP_HSV_LO = (92, 95, 75)
MP_HSV_HI = (138, 255, 255)
MP_HSV_RANGES = ((MP_HSV_LO, MP_HSV_HI),)

# C-314：EXP 条色带（黄绿，H≈32；与 HP 红 0~14/165~180、MP 蓝 92~138 互不重叠）
EXP_HSV_LO = (18, 120, 100)
EXP_HSV_HI = (48, 255, 255)


def read_exp(frame: np.ndarray, cfg: Optional[BarsConfig] = None) -> Optional[float]:
    """EXP 比例 0.0~1.0；未配置 exp_rect / 无效帧 → None（C-314）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    cfg = cfg or BarsConfig()
    if not cfg.exp_rect:
        return None
    return _fill_ratio(frame, cfg.exp_rect, EXP_HSV_LO, EXP_HSV_HI,
                       None, None, cfg.fill_threshold)


def read_bars(frame: np.ndarray, cfg: Optional[BarsConfig] = None, with_exp: bool = False):
    """返回 (hp_ratio, mp_ratio)，各自 0.0~1.0；读不到/无效帧返回 None（C-284）。

    `with_exp=True` → 返回 (hp, mp, exp)（C-314）。
    """
    if frame is None or frame.ndim != 3:
        return (None, None, None) if with_exp else (None, None)
    cfg = cfg or BarsConfig()
    hp = _fill_ratio(frame, cfg.hp_rect, HP_HSV_LO1, HP_HSV_HI1,
                     HP_HSV_LO2, HP_HSV_HI2, cfg.fill_threshold)
    mp = _fill_ratio(frame, cfg.mp_rect, MP_HSV_LO, MP_HSV_HI,
                     None, None, cfg.fill_threshold)
    if with_exp:
        return hp, mp, read_exp(frame, cfg)
    return hp, mp
