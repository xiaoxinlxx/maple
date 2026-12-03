"""exclusion.py - `recognition_exclusion_regions` 的分辨率自适应（C-187 / D-135）

背景（真机实测，D-133）：
  `config.json` 里 4 个屏蔽区是按 **1366×768** 手标的，但当前北斗客户端客户区是
  **1280×720**。原样套用有两个后果：
  1. `bottom_bar(x=0, y=700, w=1366, h=68)` 在 720 高的画面上只剩**最后 20px**
     （700..720）有效，聊天栏/技能栏上半截完全漏在识别范围里 —— 真机正是在这块
     打出了 `score=0.989` 的 HUD 假峰，把角色锚点永久锁到 `(119,702)`；
  2. `skill_grid(1204,606,152,90)` 这种右下角组件在缩放后位置偏移，既挡不住真正的
     技能栏，又会误伤画面上方的怪物。

做法（只做"收窄识别范围"，不碰任何坐标换算）：
  - 以 `base_size`（默认 1366×768）为基准做等比缩放；
  - 贴右边（`x+w >= base_w-2`）→ 右边钉在帧右缘（UI 是右锚定的）；
  - 贴底边（`y+h >= base_h-8`）→ 底边钉在帧底，且**高度至少 `bottom_min_ratio × 帧高`**
    （否则缩放后仍然只盖住最底下一条）；
  - 位于画面底部 30%（`y >= 0.70 × base_h`）的组件同样按底边锚定 —— 技能栏在
    1280×720 下实测顶部约 634px，等比缩放会把它错误地放到 568px（画面上方）；
  - 帧尺寸与基准完全相同时**原样返回**，不动已经标定过的 1366×768 配置。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BASE_SIZE: Tuple[int, int] = (1366, 768)
BOTTOM_MIN_RATIO: float = 0.12     # 底栏至少覆盖帧高的 12%（1280×720 → 86px）
BOTTOM_ANCHOR_RATIO: float = 0.70  # y 超过基准高 70% → 视为贴底 UI，底边钉在帧底
EDGE_EPS_PX: float = 2.0


def _as_size(size: Optional[Sequence[int]]) -> Tuple[int, int]:
    if isinstance(size, (list, tuple)) and len(size) >= 2:
        try:
            w, h = int(size[0]), int(size[1])
            if w > 0 and h > 0:
                return w, h
        except (TypeError, ValueError):
            pass
    return BASE_SIZE


def needs_rescale(frame_w: int, frame_h: int,
                  base_size: Optional[Sequence[int]] = None) -> bool:
    """帧尺寸与屏蔽区基准尺寸是否不一致（不一致才需要重算）。

    `base_size=None` 表示调用方**没有声明**基准尺寸 —— 此时一律返回 False，
    矩形按"已经是当前帧坐标"处理。理由：合成帧 / 录像 / 单测里传进来的矩形
    本来就贴着那一帧，硬套 1366×768 会把它挪走（真机则相反，必须声明基准）。
    """
    if base_size is None:
        return False
    bw, bh = _as_size(base_size)
    return int(frame_w) != bw or int(frame_h) != bh


def scale_regions(regions: Optional[Iterable[Dict[str, Any]]],
                  frame_w: int, frame_h: int,
                  base_size: Optional[Sequence[int]] = None,
                  bottom_min_ratio: float = BOTTOM_MIN_RATIO,
                  bottom_anchor_ratio: float = BOTTOM_ANCHOR_RATIO) -> List[Dict[str, Any]]:
    """把按 `base_size` 标的屏蔽区换算到当前帧尺寸。

    只改 `x/y/w/h` 四个字段，其余键（`monster` / `player` / `label`）原样保留；
    非法条目（宽高 ≤0 或字段缺失）直接跳过，不抛异常。
    """
    src = [dict(r) for r in (regions or []) if isinstance(r, dict)]
    if not src:
        return []
    if base_size is None:
        return src                      # 未声明基准尺寸 → 视为已经是帧坐标
    bw0, bh0 = _as_size(base_size)
    fw, fh = int(frame_w), int(frame_h)
    if fw <= 0 or fh <= 0:
        return src
    if fw == bw0 and fh == bh0:
        # 基准分辨率原样返回：已标定过的值优先，不做任何"改良"
        return src
    sx, sy = fw / float(bw0), fh / float(bh0)
    min_bottom_px = max(1.0, float(fh) * max(0.0, float(bottom_min_ratio)))
    out: List[Dict[str, Any]] = []
    for r in src:
        try:
            rx, ry = float(r["x"]), float(r["y"])
            rw, rh = float(r["w"]), float(r["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if rw <= 0 or rh <= 0:
            continue
        x, y, w, h = rx * sx, ry * sy, rw * sx, rh * sy

        right_anchored = (bw0 - (rx + rw)) <= max(16.0, bw0 * 0.02)
        bottom_edge = (ry + rh) >= bh0 - 8.0
        bottom_ui = ry >= bh0 * float(bottom_anchor_ratio)

        if right_anchored:
            x = fw - w
        if bottom_edge:
            h = max(h, min_bottom_px)      # 底栏：至少盖住帧高 12%
        if bottom_edge or bottom_ui:
            y = fh - h                     # 底边钉在帧底（UI 是底锚定的固定像素组件）

        nx = int(round(max(0.0, min(fw - 1.0, x))))
        ny = int(round(max(0.0, min(fh - 1.0, y))))
        nw = int(round(max(1.0, min(fw - nx, min(w, fw)))))
        nh = int(round(max(1.0, min(fh - ny, min(h, fh)))))
        n = dict(r)
        n["x"], n["y"], n["w"], n["h"] = nx, ny, nw, nh
        n["_base"] = [int(rx), int(ry), int(rw), int(rh)]
        out.append(n)
    return out


def bottom_band_height(regions: Optional[Iterable[Dict[str, Any]]],
                       frame_h: int, *, player_only: bool = False,
                       monster_only: bool = False) -> int:
    """诊断用：当前屏蔽区里"贴底那一条"实际盖住了多高（像素）。"""
    best = 0
    for r in (regions or []):
        if not isinstance(r, dict):
            continue
        if player_only and not bool(r.get("player", False)):
            continue
        if monster_only and not bool(r.get("monster", False)):
            continue
        try:
            y, h = int(r["y"]), int(r["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if y + h >= int(frame_h) - 4:
            best = max(best, h)
    return best
