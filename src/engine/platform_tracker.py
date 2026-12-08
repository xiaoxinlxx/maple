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


def _surface_at(node, world_x: float) -> float:
    """平台在指定 X 的**真实**表面高度（斜坡上不等于 `node.y` 平均值）。"""
    try:
        return float(node.surface_y_at(float(world_x)))
    except Exception:
        return float(node.y)


HYSTERESIS_PX = 25.0        # C-228：与 platform_resolve 的 DEFAULT_HYSTERESIS_PX 同口径
self_HYST = HYSTERESIS_PX   # 兼容占位（模块内引用）


def identify_platform(graph, frame, anchor: Tuple[int, int], world_x: Optional[float],
                      frame_w: int, tol: int = 160,
                      prev_y: Optional[float] = None,
                      prefer_pid: Optional[int] = None,
                      y_tol: float = 70.0,
                      foot_offset: float = 38.0) -> Optional[PlatformInfo]:
    """返回脚下平台的屏幕区间；优先地图文件，必要时用视觉 + 地图认领。

    ``prev_y`` / ``prefer_pid``：视觉量不到脚下平台、只能用"包含该 X 的平台"兜底时，
    不要选最宽的那条（底层平台往往最宽，会让围栏突然变成整层宽度 → 走下平台）。
    优先沿用上一帧认定的 ``prefer_pid``，其次选与 ``prev_y`` 高度最近的候选。

    ``y_tol`` / ``foot_offset``（C-200）：第 1 步（视觉区间轮廓匹配）原本只看 X 端点。
    超高图 101000000 的世界 Y 跨 4553px，同一段 X 在几十层里反复出现 —— 实测底层
    角色被认成 `#80`（y 差 3286px），围栏被压成 129px，角色走两步就"到边界"。
    现在先用"该 X 处的真实表面高度"把不在同一高度的候选剔掉，再做 X 轮廓比价：

      · 高度用 `surface_y_at(wx)` 而不是 `node.y` —— #5 是斜坡（y 7~241，平均 87），
        平均高度会让底层的角色被判成头顶的斜坡；
      · `foot_offset` 把定位得到的 `world_y`（脚点略上）换算到站立面；
      · 高度残差优先于轮廓代价：视觉量到的往往只是脚下的一段地面，用局部宽度去比
        整条合并平台的 x_min/x_max 端点本身就不公平（底层 #1 宽 2762px 永远输）。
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
        rows = []
        vis_w = max(0.0, wr - wl)
        for pid, node in graph.nodes.items():
            if not (node.x_min - tol <= world_x <= node.x_max + tol):
                continue
            if prev_y is None and vis_w > 0 and (node.x_max - node.x_min) < vis_w * 0.8:
                # 首次定位（还没有 prev_y）时，用一个弱的几何约束兜底：视觉量到的
                # 脚下地面一定落在平台内部，比它窄得多的平台不可能是脚下那层。
                continue
            dev = 0.0
            if prev_y is not None:
                dev = abs(_surface_at(node, world_x) - (float(prev_y) + float(foot_offset)))
                if dev > y_tol:
                    continue
            cost = abs(node.x_min - wl) + abs(node.x_max - wr)
            rows.append((0 if dev <= 30.0 else 1, dev, cost, pid))
        if rows:
            rows.sort()
            _band, _dev, best_cost, best = rows[0]
            # C-228：**prefer_pid 滞回**（与 `platform_resolve` 同口径）——
            # 上一帧认定的平台若也在候选里、且高度/代价不差太多（≤ HYSTERESIS），
            # 就优先沿用，避免接缝处上下层来回切换。
            if prefer_pid is not None:
                _pref = next((r for r in rows if int(r[3]) == int(prefer_pid)), None)
                if _pref is not None:
                    _pband, _pdev, _pcost, _ppid = _pref
                    if (_pband <= _band and (_pdev - _dev) <= self_HYST) or \
                            (_pcost - best_cost) <= self_HYST:
                        _band, _dev, best_cost, best = _pband, _pdev, _pcost, _ppid
            # 没有高度信息时仍沿用旧门槛（防止匹配到完全不相干的平台）；
            # 有高度信息时候选已被 y_tol 收窄，直接取"高度最贴合 + 轮廓最像"的那条。
            if prev_y is not None or best_cost <= 4 * tol:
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
                        prev_y is None
                        or abs(_surface_at(cand_prev, world_x)
                               - (float(prev_y) + float(foot_offset))) <= 60):
                    node = cand_prev
            if node is None and prev_y is not None:
                # 这里同样必须用该 X 处的真实表面：斜坡平台的平均 y 会把
                # "站在地面"判成"站在头顶斜坡上"（101000000 底层实测）。
                best_n = min(cands, key=lambda n: abs(_surface_at(n, world_x)
                                                      - (float(prev_y) + float(foot_offset))))
                # C-305：挂绳/悬空时距最近平台仍 > max(y_tol, 110px) 绝不强认平台
                # （防止挂在 #85 下方 270px 绳上被误判"已到 #85"而触发围栏/提前退出）。
                if abs(_surface_at(best_n, world_x)
                       - (float(prev_y) + float(foot_offset))) <= max(float(y_tol), 110.0):
                    node = best_n
            elif node is None:
                node = max(cands, key=lambda n: n.length)
            if node is not None:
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
