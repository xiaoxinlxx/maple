"""platform_tracker.py - 用地图文件（foothold 拓扑）确定"脚下平台"，视觉只做裁剪地图的兜底

主路径（参考包做法）：
    world_x = 地图X范围上把黄点 nx 线性映射
    平台   = graph.find_player_platform(world_x, world_y)
    屏幕区间 = 由 world 边界反算到视口（主视口 1:1 像素）

兜底（森林迷宫4 这类小地图 Y 轴被裁剪、canvas 匹配不上的地图）：
    用 `platform_probe` 从画面扫出脚下平台的 [left, right]，
    再用 world_x 把屏幕边界换算成世界坐标，去地图文件里"认领"最匹配的平台，
    认领成功 → 依然用地图文件的精确边界；认领失败 → 直接用视觉区间。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from src.vision.platform_probe import probe_platform


@dataclass
class PlatformInfo:
    platform_id: Optional[int]
    left_screen: int
    right_screen: int
    source: str          # "map" | "visual"
    world_left: float = 0.0
    world_right: float = 0.0


def world_x_from_norm(nx: float, x_min: float, x_max: float) -> float:
    return x_min + max(0.0, min(1.0, nx)) * (x_max - x_min)


def identify_platform(graph, frame, anchor: Tuple[int, int], world_x: Optional[float],
                      frame_w: int, tol: int = 160,
                      prev_y: Optional[float] = None,
                      prefer_pid: Optional[int] = None) -> Optional[PlatformInfo]:
    """返回脚下平台的屏幕区间；优先地图文件，必要时用视觉 + 地图认领。

    ``prev_y`` / ``prefer_pid``：视觉量不到脚下平台、只能用"包含该 X 的平台"兜底时，
    不要选最宽的那条（底层平台往往最宽，会让围栏突然变成整层宽度 → 走下平台）。
    优先沿用上一帧认定的 ``prefer_pid``，其次选与 ``prev_y`` 高度最近的候选。
    """
    if graph is None or anchor is None:
        return None
    ax = int(anchor[0])

    # ---- 视觉区间（裁剪地图也能量到）----
    span = probe_platform(frame, anchor)
    vis_left, vis_right = (span.left, span.right) if span else (None, None)

    # ---- 1) 有世界 X：直接把屏幕区间换算成世界坐标去匹配地图平台 ----
    if world_x is not None and vis_left is not None:
        wl = world_x - (ax - vis_left)
        wr = world_x + (vis_right - ax)
        best = None
        best_cost = None
        for pid, node in graph.nodes.items():
            if not (node.x_min - tol <= world_x <= node.x_max + tol):
                continue
            cost = abs(node.x_min - wl) + abs(node.x_max - wr)
            if best_cost is None or cost < best_cost:
                best, best_cost = pid, cost
        if best is not None and best_cost is not None and best_cost <= 4 * tol:
            node = graph.nodes[best]
            return PlatformInfo(
                platform_id=best,
                left_screen=int(ax - (world_x - node.x_min)),
                right_screen=int(ax + (node.x_max - world_x)),
                source="map",
                world_left=float(node.x_min),
                world_right=float(node.x_max),
            )

    # ---- 2) 有世界 X 但视觉没量到：在包含该 X 的候选里挑"最像脚下"的平台 ----
    #      旧实现直接 max(length) → 底层最宽平台会把高层平台的围栏撑成整层宽度（D-121/D-122）
    if world_x is not None:
        cands = [n for n in graph.nodes.values() if n.x_min <= world_x <= n.x_max]
        if cands:
            node = None
            if prefer_pid is not None:
                cand_prev = next((n for n in cands if n.id == prefer_pid), None)
                # 上一帧的平台只有在"高度也吻合"时才沿用：刚掉层时高度会突变，此时改用最近高度
                if cand_prev is not None and (
                        prev_y is None or abs(float(cand_prev.y) - float(prev_y)) <= 60):
                    node = cand_prev
            if node is None and prev_y is not None:
                node = min(cands, key=lambda n: abs(float(n.y) - float(prev_y)))
            if node is None:
                node = max(cands, key=lambda n: n.length)
            return PlatformInfo(
                platform_id=node.id,
                left_screen=int(ax - (world_x - node.x_min)),
                right_screen=int(ax + (node.x_max - world_x)),
                source="map",
                world_left=float(node.x_min),
                world_right=float(node.x_max),
            )

    # ---- 3) 纯视觉 ----
    if vis_left is not None:
        return PlatformInfo(None, int(vis_left), int(vis_right), "visual")
    return None


def find_ladder_back(graph, from_pid: Optional[int], to_pid: Optional[int]):
    """找一条从 from 平台能爬回 to 平台的梯/绳。"""
    if graph is None or from_pid is None or to_pid is None:
        return None
    best = None
    for rope in graph.ladder_ropes.values():
        if rope.bottom_platform_id == from_pid and rope.top_platform_id == to_pid:
            if best is None or rope.length < best.length:
                best = rope
    return best
