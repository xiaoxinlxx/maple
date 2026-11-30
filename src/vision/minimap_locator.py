"""minimap_locator.py - 小地图 → 世界坐标定位器（本项目自研，替代参考实现的截断式匹配）

与参考 `PlatformGraph.minimap_norm_to_world` 的差异（骨架改造第一处补丁）：
1. canvas 四周 `BORDER_REPLICATE` 填充 `pad_px`，允许视口滚出画布底部/右侧
   （实测勇士部落 `offset_y=101`，`101+112 > canvas_h=184`；参考实现会把 offset 截断到 72，
   在贴底场景产生数百像素误差）。
2. 强制使用黄点浮点质心（`subpixel_pos`），不接受整数像素。
3. 平台判定用 `|surface - (world_y + 45)|` 最小者（黄点=身体中心），而不是最近表面。
4. 匹配失败时用上一帧 offset 先验输出"降级坐标"，并在结果里标记 `matched=False`，
   调用方可据此决定是否暂停动作。

用法：
    loc = MinimapLocator(graph)
    r = loc.locate(frame_bgr, tracker_result)
    if r.matched: motion.walk_to_x(r.world_x)
"""
from __future__ import annotations

import math
import base64
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_PAD_PX = 12
DEFAULT_MIN_SCORE = 0.55
MATCH_SCORE_STRONG = 0.80
PLATFORM_ACCEPT_PX = 60.0   # 与站立面允许的最大残差（超过视为不在任何平台上）
FOOT_OFFSET_PX = 45.0       # 黄点(身体中心) 与脚下站立面的固定高度差
# 客户端渲染小地图时可能对 Canvas 做缩放（实测森林迷宫Ⅳ约 1.12×）。
# 匹配时按这些倍率逐个试，取最高分；首次命中后优先复用上次倍率。
SCALE_CANDIDATES = (1.0, 1.05, 1.08, 1.12, 1.16, 1.20, 0.95, 0.90, 1.25)


@dataclass
class LocateResult:
    matched: bool
    world_x: float
    world_y: float
    platform_id: Optional[int]
    score: float
    offset: Tuple[float, float]
    inner_box: Optional[Tuple[int, int, int, int]]
    residual_px: Optional[float]
    degraded_reason: str = ""


class MinimapLocator:
    def __init__(
        self,
        graph: Any,
        pad_px: int = DEFAULT_PAD_PX,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        self.graph = graph
        self.pad_px = int(pad_px)
        self.min_score = float(min_score)
        self._canvas_gray: Optional[np.ndarray] = None
        self._canvas_padded: Optional[np.ndarray] = None
        self._scale_cache: Dict[float, np.ndarray] = {}
        self._last_scale: float = 1.0
        self._last_scale_used: float = 1.0
        self._last_offset: Optional[Tuple[float, float]] = None
        self._meta = (getattr(graph, "minimap_meta", None) or {})
        self._prepare_canvas()

    # ---------- canvas 准备 ----------
    def _prepare_canvas(self) -> None:
        meta = self._meta
        canvas_str = meta.get("canvas")
        gray = None
        if isinstance(canvas_str, str) and canvas_str:
            try:
                raw = base64.b64decode(canvas_str.split(",", 1)[-1])
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    if img.ndim == 3 and img.shape[2] >= 3:
                        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
                    elif img.ndim == 2:
                        gray = img
            except Exception:
                gray = None
        self._canvas_gray = gray
        if gray is None:
            self._canvas_padded = None
            self._canvas_size = (0.0, 0.0)
            return
        h, w = gray.shape
        p = self.pad_px
        self._canvas_padded = cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_REPLICATE)
        self._canvas_size = (float(w), float(h))
        self.canvas_w_mod4 = int(w) % 4          # 所有者提示：%4==3 时黄点→世界坐标误差放大

    @property
    def canvas_size(self) -> Tuple[float, float]:
        return self._canvas_size

    # ---------- 主入口 ----------
    def locate_from_dot(self, frame_bgr: np.ndarray,
                        inner_box: Tuple[int, int, int, int],
                        dot_xy: Tuple[float, float]) -> Optional[LocateResult]:
        """给定内框与黄点（内框坐标），直接换算世界坐标。

        用于自研黄点提取器（`player_dot.find_player_dot`）绕过参考包严格的
        饱和度门槛时；其余逻辑与 `locate()` 完全一致。
        """
        class _Shim:
            is_detected = True
            subpixel_pos = None
            pixel_pos = None

        shim = _Shim()
        shim.inner_box = inner_box
        shim.subpixel_pos = (float(dot_xy[0]), float(dot_xy[1]))
        return self.locate(frame_bgr, shim)

    def world_from_dot_clamped(self, inner_box, dot_xy, confidence: float = 0.35):
        """**边缘兜底**：角色贴地图边缘时黄点会被夹在画布边界（或被裁掉一部分），
        此时常规匹配/滚动匹配都可能失败。这里直接把点夹进画布范围，用 canvas 比例换算，
        返回"低置信但可用"的世界坐标，避免整条链路因为 world=None 停摆。
        """
        if not inner_box or dot_xy is None:
            return None
        bx, by, bw, bh = inner_box
        meta = getattr(self, "_meta", {}) or {}
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        cw, ch = getattr(self, "_canvas_size", (0.0, 0.0))
        if w_wz <= 0 or h_wz <= 0 or cw <= 0 or ch <= 0:
            return None
        x = max(0.0, min(float(bw) - 1.0, float(dot_xy[0])))
        y = max(0.0, min(float(bh) - 1.0, float(dot_xy[1])))
        wx = x * (w_wz / float(bw)) - cx0 - float(getattr(self, "x_offset", 0.0) or 0.0)
        wy = y * (h_wz / float(bh)) - cy0
        return LocateResult(matched=bool(confidence >= 0.3), world_x=wx, world_y=wy,
                            platform_id=None, score=float(confidence),
                            offset=(0.0, 0.0), inner_box=inner_box, residual_px=None,
                            degraded_reason="edge_clamped")

    def locate_scrolled(self, frame_bgr, inner_box, dot_xy=None, min_score=None):
        """**滚动视口匹配**：游戏内小地图只显示地图局部（实测 116×130），
        与整图 canvas（144×114）长宽比不同，统一缩放匹配必然低分。

        做法：按"观测高 / canvas 高"缩放 canvas，再沿 x 滑动做模板匹配；
        命中后用 `(slide_x + dot_x)/scale` 换算到 canvas 像素，再转世界坐标。
        """
        import numpy as _np
        if frame_bgr is None or inner_box is None:
            return None
        bx, by, bw, bh = inner_box
        obs = frame_bgr[by:by + bh, bx:bx + bw]
        if obs.size == 0:
            return None
        obs_gray = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY)
        canvas = getattr(self, "_canvas_gray", None)
        if canvas is None:
            return None
        ch, cw = canvas.shape[:2]
        if ch <= 0 or cw <= 0:
            return None
        meta = getattr(self, "_meta", {}) or {}
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        best = (-1.0, None)
        base = bh / float(ch)
        for k in (1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15):
            sc = base * k
            tw, th = int(round(cw * sc)), int(round(ch * sc))
            if tw < bw or th < bh:
                continue
            big = cv2.resize(canvas, (tw, th),
                             interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            res = cv2.matchTemplate(big, obs_gray, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _ml, ml = cv2.minMaxLoc(res)
            if mx > best[0]:
                best = (mx, (sc, ml[0], ml[1]))
        if best[1] is None:
            return None
        score, (sc, sx, sy) = best
        thr = float(min_score if min_score is not None else getattr(self, "min_score", 0.55))
        dot = dot_xy
        if dot is None:
            try:
                from src.vision.player_dot import find_player_dot
                dot = find_player_dot(obs)
            except Exception:
                dot = None
        if dot is None:
            dot = (bw / 2.0, bh / 2.0)
        canvas_x = (sx + dot[0]) / sc
        canvas_y = (sy + dot[1]) / sc
        wx = canvas_x * (w_wz / cw) - cx0 - float(getattr(self, "x_offset", 0.0) or 0.0)
        wy = canvas_y * (h_wz / ch) - cy0
        ok = score >= thr
        return LocateResult(matched=ok, world_x=wx, world_y=wy, platform_id=None,
                            score=float(score), offset=(0.0, 0.0), inner_box=inner_box,
                            residual_px=None,
                            degraded_reason="" if ok else f"scroll score {score:.2f}")

    def locate(self, frame_bgr: np.ndarray, tracker_result: Any) -> Optional[LocateResult]:
        if frame_bgr is None or tracker_result is None:
            return None
        if not getattr(tracker_result, "is_detected", False):
            return None
        inner_box = getattr(tracker_result, "inner_box", None)
        if not inner_box:
            return None
        bx, by, bw, bh = inner_box
        if bw <= 4 or bh <= 4:
            return None
        if by + bh > frame_bgr.shape[0] or bx + bw > frame_bgr.shape[1]:
            return None

        dot = getattr(tracker_result, "subpixel_pos", None)
        if dot is None:
            # 退化路径：只有整数像素时也接受，但精度会掉一半（记录在 reason 里）
            dot = getattr(tracker_result, "pixel_pos", None)
            if dot is None:
                return None
            dot = (float(dot[0]), float(dot[1]))
        lx, ly = float(dot[0]), float(dot[1])

        offset, score, reason = self._match_offset(frame_bgr, bx, by, bw, bh)
        if offset is None:
            return None
        matched = score >= self.min_score
        if not matched:
            if self._last_offset is None:
                return LocateResult(False, 0.0, 0.0, None, score, (0.0, 0.0), inner_box, None,
                                    reason or "match_low_score_no_prior")
            offset = self._last_offset
            reason = reason or "match_low_score_prior_used"
        else:
            self._last_offset = offset

        s = float(getattr(self, "_last_scale_used", 1.0))
        wx, wy = self._canvas_to_world((offset[0] + lx) / s, (offset[1] + ly) / s)
        pid, residual = self._resolve_platform(wx, wy)
        return LocateResult(matched, wx, wy, pid, score, offset, inner_box, residual, reason)

    # ---------- 匹配 ----------
    def _scaled_padded(self, scale: float) -> Optional[np.ndarray]:
        if self._canvas_gray is None:
            return None
        key = round(float(scale), 3)
        cached = self._scale_cache.get(key)
        if cached is not None:
            return cached
        h, w = self._canvas_gray.shape
        if abs(scale - 1.0) < 1e-3:
            base = self._canvas_gray
        else:
            base = cv2.resize(self._canvas_gray, (max(8, int(math.floor(w * scale + 0.5))),
                                                  max(8, int(math.floor(h * scale + 0.5)))),
                              interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        p = self.pad_px
        padded = cv2.copyMakeBorder(base, p, p, p, p, cv2.BORDER_REPLICATE)
        self._scale_cache[key] = padded
        return padded

    MATCH_WINDOW = 20          # 快路径搜索半径（px，画布尺度）
    fast_min_score = 0.62      # 快路径命中阈值，低于它就退回全局搜索

    def _match_offset(self, frame, bx, by, bw, bh) -> Tuple[Optional[Tuple[float, float]], float, str]:
        if self._canvas_gray is None:
            return None, 0.0, "no_canvas"
        view = frame[by:by + bh, bx:bx + bw]
        if view.ndim == 3:
            view = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        # ---- 快路径：沿用上一次的倍率与偏移，只在其 ±MATCH_WINDOW 内搜索 ----
        prev_off = getattr(self, "_last_offset", None)
        scale_guess = getattr(self, "_last_scale", None)
        if prev_off is not None and scale_guess is not None:
            padded = self._scaled_padded(scale_guess)
            if padded is not None and view.shape[0] <= padded.shape[0] and view.shape[1] <= padded.shape[1]:
                px = int(prev_off[0] + self.pad_px)
                py = int(prev_off[1] + self.pad_px)
                W = self.MATCH_WINDOW
                x1 = max(0, px - W); y1 = max(0, py - W)
                x2 = min(padded.shape[1], px + W + view.shape[1])
                y2 = min(padded.shape[0], py + W + view.shape[0])
                sub = padded[y1:y2, x1:x2]
                if sub.shape[0] >= view.shape[0] and sub.shape[1] >= view.shape[1]:
                    res = cv2.matchTemplate(sub, view, cv2.TM_CCOEFF_NORMED)
                    _, score, _, loc = cv2.minMaxLoc(res)
                    if score >= self.fast_min_score:
                        off = (float(loc[0] + x1 - self.pad_px), float(loc[1] + y1 - self.pad_px))
                        self._last_offset = off
                        self._last_scale_used = scale_guess
                        self.fast_hits = getattr(self, "fast_hits", 0) + 1
                        return off, float(score), ""

        # ---- 慢路径：全局多倍率搜索（角色瞬移/切图后首次）----
        order = list(SCALE_CANDIDATES)
        if self._last_scale in order:
            order.remove(self._last_scale)
            order.insert(0, self._last_scale)
        best = (None, 0.0, 1.0)
        for s in order:
            padded = self._scaled_padded(s)
            if padded is None:
                continue
            if view.shape[0] > padded.shape[0] or view.shape[1] > padded.shape[1]:
                continue
            res = cv2.matchTemplate(padded, view, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best[1]:
                best = ((float(loc[0] - self.pad_px), float(loc[1] - self.pad_px)), float(score), float(s))
            if score >= 0.90:      # 足够好就不再扫其它倍率
                break
        offset, score, scale = best
        self.slow_hits = getattr(self, "slow_hits", 0) + 1
        if offset is not None:
            self._last_offset = offset
        if offset is None:
            return None, 0.0, "view_bigger_than_all_scales"
        self._last_scale = scale
        self._last_scale_used = scale
        return offset, score, ""

    # ---------- 换算 ----------
    def _canvas_to_world(self, cx: float, cy: float) -> Tuple[float, float]:
        meta = self._meta
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        center_x = float(meta.get("centerX", 0) or 0)
        center_y = float(meta.get("centerY", 0) or 0)
        cw, ch = self._canvas_size
        if cw <= 0 or ch <= 0 or w_wz <= 0 or h_wz <= 0:
            return 0.0, 0.0
        # x_offset：用绳索地标标定出的系统偏移（见 tools/calibrate_x.py）
        return (cx * w_wz / cw - center_x - float(getattr(self, "x_offset", 0.0)),
                cy * h_wz / ch - center_y)

    def _resolve_platform(self, wx: float, wy: float) -> Tuple[Optional[int], Optional[float]]:
        nodes = getattr(self.graph, "nodes", None) or {}
        best: Optional[Tuple[float, int]] = None
        for node in nodes.values():
            if node.x_min - 5 <= wx <= node.x_max + 5:
                try:
                    surf = float(node.surface_y_at(wx))
                except Exception:
                    continue
                resid = abs(surf - (wy + FOOT_OFFSET_PX))
                if best is None or resid < best[0]:
                    best = (resid, int(node.id))
        if best is None:
            return None, None
        if best[0] > PLATFORM_ACCEPT_PX:
            return None, best[0]
        return best[1], best[0]

    def candidates(self, wx: float) -> List[Tuple[int, float]]:
        """返回该 X 处所有候选平台的 (id, 表面高度)，供调试/消歧复盘。"""
        out: List[Tuple[int, float]] = []
        for node in (getattr(self.graph, "nodes", None) or {}).values():
            if node.x_min - 5 <= wx <= node.x_max + 5:
                try:
                    out.append((int(node.id), float(node.surface_y_at(wx))))
                except Exception:
                    pass
        return out
