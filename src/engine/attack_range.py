"""attack_range.py - 攻击范围（动态攻击盒）判定

设计（与参考 `main_view_detector.calculate_attack_box` 同构，但参数全部可配）：

    锚点 = 角色脚底中心 (px, py)
    朝右: ax1 = px - back,  ax2 = px + front
    朝左: ax1 = px - front, ax2 = px + back
    双向技能(two_way): ax1 = px - front, ax2 = px + front
    纵向: ay1 = py - up,   ay2 = py + down

命中判定两种：
  - center : 怪物框中心点落入盒内（快、够用）
  - aabb   : 两矩形相交（大体型怪更准）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]      # x1, y1, x2, y2（视口像素）


@dataclass
class AttackParams:
    front: int = 200       # 前方射程
    back: int = 40         # 身后判定
    up: int = 150          # 向上高度
    down: int = 40         # 向下高度
    two_way: bool = False  # 是否双向（冰咆哮这类以角色为中心的群攻）
    min_targets: int = 1   # 盒内至少几只怪才出手
    mode: str = "aabb"     # center | aabb


def build_box(anchor: Tuple[float, float], facing: str, p: AttackParams,
              frame_w: int, base_w: int = 1366) -> Box:
    """按锚点+朝向生成攻击盒；按分辨率等比缩放。"""
    px, py = float(anchor[0]), float(anchor[1])
    scale = max(0.4, float(frame_w) / float(base_w))
    front, back = p.front * scale, p.back * scale
    up, down = p.up * scale, p.down * scale
    if p.two_way:
        ax1, ax2 = px - front, px + front
    elif facing == "left":
        ax1, ax2 = px - front, px + back
    else:
        ax1, ax2 = px - back, px + front
    return (ax1, py - up, ax2, py + down)


def monster_key_points(bbox: Sequence[float]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """返回 (中心点, 脚底中心点)。bbox = (x, y, w, h)。"""
    x, y, w, h = bbox[:4]
    return (x + w / 2.0, y + h / 2.0), (x + w / 2.0, y + h)


def in_box(bbox: Sequence[float], box: Box, mode: str = "aabb",
           use_feet: bool = False) -> bool:
    ax1, ay1, ax2, ay2 = box
    if mode == "center":
        cx, cy = monster_key_points(bbox)[1 if use_feet else 0]
        return ax1 <= cx <= ax2 and ay1 <= cy <= ay2
    x, y, w, h = bbox[:4]
    mx1, my1, mx2, my2 = x, y, x + w, y + h
    ox = max(0.0, min(ax2, mx2) - max(ax1, mx1))
    oy = max(0.0, min(ay2, my2) - max(ay1, my1))
    return ox > 0 and oy > 0


def targets_in_box(monsters: Iterable, box: Box, p: AttackParams) -> List:
    out = []
    for m in monsters:
        bbox = getattr(m, "bbox", None)
        if bbox is None:
            continue
        if in_box(bbox, box, p.mode):
            out.append(m)
    return out


def box_contains_point(box: Box, x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]
