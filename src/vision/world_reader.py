"""world_reader.py - 世界坐标读取器（带死推算兜底）

问题（实测 D-101）：小地图匹配偶尔整帧失败（`matched=False`，例如角色贴地图边缘、
小地图内部滚动时），一旦失败，WALK / 抓绳 / 平台判定全部停摆。

做法：
  1. 正常路径：`MinimapLocator.locate_from_dot()`；
  2. 失败时**用上一次成功的位置 + 黄点位移做死推算**：
     `world = world_last + (dot_now − dot_last) * 每像素世界单位`
     （比例取自 `miniMap.width / canvas_w`，104040000 实测 ≈16.09）；
  3. 死推算有 TTL（默认 2.5s）与位移上限（默认 400px），超限就返回 None，避免污染下游。
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

from src.vision.player_dot import find_player_dot


class WorldReader:
    def __init__(self, locator, tracker, log: Callable[[str], None] = print,
                 ttl_sec: float = 2.5, max_step_px: float = 400.0):
        self.loc = locator
        self.tracker = tracker
        self.log = log
        self.ttl = ttl_sec
        self.max_step = max_step_px
        self._last_world: Optional[Tuple[float, float]] = None
        self._last_dot: Optional[Tuple[float, float]] = None
        self._last_ts: float = 0.0
        self._scale = 16.0
        try:
            w = float((getattr(locator, "_meta", {}) or {}).get("width", 0) or 0)
            cw = float(getattr(locator, "_canvas_size", (0, 0))[0] or 0)
            if w > 0 and cw > 0:
                self._scale = w / cw
        except Exception:
            pass
        self.dead_reckon_hits = 0
        self.miss = 0

    def _dead_reckon(self, dot) -> Optional[Tuple[float, float]]:
        if self._last_world is None or self._last_dot is None:
            return None
        if time.time() - self._last_ts > self.ttl:
            return None
        dx = (dot[0] - self._last_dot[0]) * self._scale
        dy = (dot[1] - self._last_dot[1]) * self._scale
        if abs(dx) > self.max_step or abs(dy) > self.max_step:
            return None
        return (self._last_world[0] + dx, self._last_world[1] + dy)

    def read(self, frame) -> Optional[Tuple[float, float]]:
        if frame is None:
            return None
        res = self.tracker.detect(frame)
        box = getattr(res, "inner_box", None)
        if not box:
            self.miss += 1
            return None
        bx, by, bw, bh = box
        dot = find_player_dot(frame[by:by + bh, bx:bx + bw])
        if dot is None:
            self.miss += 1
            return None
        r = self.loc.locate_from_dot(frame, box, dot)
        if r is not None and getattr(r, "matched", False):
            world = (float(r.world_x), float(r.world_y))
            if (self._last_world is not None and time.time() - self._last_ts < 1.5
                    and (abs(world[0] - self._last_world[0]) > 600.0
                         or abs(world[1] - self._last_world[1]) > 600.0)):
                # 误匹配（模板对到了别的区域）→ 用死推算，别让坐标乱跳
                self.suspect = getattr(self, "suspect", 0) + 1
                est = self._dead_reckon(dot)
                if est is not None:
                    self._last_dot = (float(dot[0]), float(dot[1]))
                    return est
                return None
            self._last_world = world
            self._last_dot = (float(dot[0]), float(dot[1]))
            self._last_ts = time.time()
            return world
        # 常规匹配失败 → 先试"滚动视口匹配"（小地图只显示局部时可用，阈值放宽到 0.45）
        try:
            rs = self.loc.locate_scrolled(frame, box, dot, min_score=0.45)
        except Exception:
            rs = None
        if rs is not None and getattr(rs, "matched", False):
            world = (float(rs.world_x), float(rs.world_y))
            self._last_world = world
            self._last_dot = (float(dot[0]), float(dot[1]))
            self._last_ts = time.time()
            self.scroll_hits = getattr(self, "scroll_hits", 0) + 1
            if self.scroll_hits % 10 == 1:
                self.log(f"[world] 滚动视口匹配命中 world=({world[0]:.0f},{world[1]:.0f}) score={rs.score:.2f}")
            return world
        # 匹配失败 → 夹取兜底（角色贴边时的低置信用法）
        try:
            rc_ = self.loc.world_from_dot_clamped(box, dot, confidence=0.35)
        except Exception:
            rc_ = None
        if rc_ is not None:
            world = (float(rc_.world_x), float(rc_.world_y))
            if (self._last_world is not None and time.time() - self._last_ts < 1.2
                    and (abs(world[0] - self._last_world[0]) > 600.0
                         or abs(world[1] - self._last_world[1]) > 600.0)):
                world = None          # 突变过大 → 不采信
            if world is not None:
                self._last_world = world
                self._last_dot = (float(dot[0]), float(dot[1]))
                self._last_ts = time.time()
                self.clamped_hits = getattr(self, "clamped_hits", 0) + 1
                if self.clamped_hits % 10 == 1:
                    self.log(f"[world] 贴边夹取兜底 world=({world[0]:.0f},{world[1]:.0f})（低置信）")
                return world
        # 匹配失败 → 死推算
        est = self._dead_reckon(dot)
        if est is not None:
            self.dead_reckon_hits += 1
            self._last_world = est
            self._last_dot = (float(dot[0]), float(dot[1]))
            self._last_ts = time.time()
            if self.dead_reckon_hits % 10 == 1:
                self.log(f"[world] 小地图匹配失败 → 死推算 world=({est[0]:.0f},{est[1]:.0f})")
            return est
        self.miss += 1
        return None
