"""debug_overlay.py - 轻量可视化调试叠加层（不阻塞识别/控制线程）

设计要点：
  - **绝不修改原始帧**：所有绘制都在 `frame.copy()` 上进行；
  - 由 `DebugViewer` 在**独立低优先级线程**里以 15~20 FPS 刷新与写视频，主循环只做一次 `submit()`（O(1)）；
  - 调试小窗默认缩放 0.5~0.6x，便于摆在游戏窗口旁边；窗口标题带 `[旁观]` 提示，不抢游戏焦点。

C-199：单窗画中画（PiP）拆成**双窗口**
  1. `debug [旁观]`：屏幕空间调试（HUD / 屏蔽区 / 锚点 / 围栏 / 怪物框 / attack_box），
     右上角不再叠加小地图画中画（`extra["draw_pip"]=True` 才画，默认关）；
  2. `topo [旁观]`：物理拓扑窗（台阶线段 / 梯 / 绳 / 平台编号 / 当前与目标平台高亮 /
     玩家世界坐标 / PathFSM 当前动作边 / scrolled 视口框）。`graph=None` 时退化为
     小地图裁剪放大图，不影响旧调用方。
  两个窗口都由同一个线程刷新、共用一次 `cv2.waitKey(1)`，并统一打上
  `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`（批量枚举，见 `_find_own_preview_windows`）。

用法（在工具里）：
    viewer = DebugViewer(preview=True, video_path="logs/debug_xxx.mp4", scale=0.55,
                         graph=graph)
    viewer.start()
    ...
    viewer.submit(frame, snap, control_state, path_fsm)   # 只入队，不做绘制
    ...
    viewer.stop()
"""
from __future__ import annotations

import math
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# 当前绘制用的 UI 放大系数（C-194）。
#
# 预览窗口会把整幅画面按 `--debug-scale` 缩小（默认 0.55），而文字是**先画在大图上**
# 再跟着缩的：0.45 的字号 × 0.55 只剩 ~7px，HUD 和画中画底条直接糊成一片。
# 所以绘制前把字号/线宽/面板尺寸按 `1/scale` 预放大，缩回去才等于设计尺寸。
# 只对"UI 元素"生效；游戏坐标（人物/怪物/围栏的像素位置）一律不缩放。
_UI = [1.0]


def _ui() -> float:
    return _UI[0]


def _uix(v: float, lo: int = 1) -> int:
    """UI 尺寸取整（线宽/标记长度这类必须整数的参数）。"""
    return max(lo, int(round(float(v) * _UI[0])))


def _put(img, text: str, org, color=(255, 255, 255), scale=0.45, thick=1):
    # Hershey 字体没有中文字形（会画成方框），先转成 ASCII 问号，别让人对着"???"猜
    text = str(text).encode("ascii", "replace").decode("ascii")
    ui = _UI[0]
    cv2.putText(img, text, org, _FONT, scale * ui, (0, 0, 0),
                max(1, int(round(thick * ui))) + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale * ui, color,
                _uix(thick), cv2.LINE_AA)


def _hud_panel(img, lines: Sequence[str], x: int = 8, y: int = 8,
               w: int = 360, lh: int = 18):
    ui = _UI[0]
    x, y = int(x * ui), int(y * ui)
    w, lh = int(w * ui), max(8, int(lh * ui))
    h = int(10 * ui) + lh * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    for i, line in enumerate(lines):
        _put(img, line, (x + int(8 * ui), y + int(16 * ui) + i * lh))


# ---------------- 虚线（OpenCV 没有现成的） ----------------
def _dashed_line(img, p1, p2, color, thick: int = 1, dash: int = 6):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    dx, dy = x2 - x1, y2 - y1
    dist = float((dx * dx + dy * dy) ** 0.5)
    if dist < 1.0:
        return
    steps = max(1, int(dist // max(2, dash)))
    for i in range(steps + 1):
        t0 = i / float(steps + 1)
        t1 = min(1.0, t0 + 0.5 / (steps + 1))
        a = (int(x1 + dx * t0), int(y1 + dy * t0))
        b = (int(x1 + dx * t1), int(y1 + dy * t1))
        cv2.line(img, a, b, color, thick, cv2.LINE_AA)


def _dashed_rect(img, p1, p2, color, thick: int = 1, dash: int = 6):
    x1, y1 = p1
    x2, y2 = p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                 ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        _dashed_line(img, a, b, color, thick, dash)


# ---------------- 小地图画中画（C-193） ----------------
_PIP_TEXT_H = 34          # 画中画底部两行文字条高度
_PIP_MARGIN = 8


def _draw_minimap_pip(img, frame, mm: Dict[str, Any], scale: float = 2.0) -> Optional[tuple]:
    """右上角画小地图放大图 + 黄点/视口框；返回占位矩形 (x, y, w, h)。

    `mm` 由 `VisionWorker` 每 5Hz 填一次（`Snapshot.minimap`），字段见那里的注释。
    任何缺字段/越界/裁剪失败都**静默跳过**，绝不抛异常打断预览线程。
    """
    try:
        box = mm.get("inner_box")
        if not box:
            return None
        bx, by, bw, bh = [int(v) for v in box[:4]]
        H, W = frame.shape[:2]
        bx = max(0, min(bx, W - 2)); by = max(0, min(by, H - 2))
        bw = min(bw, W - bx); bh = min(bh, H - by)
        if bw < 8 or bh < 8:
            return None
        crop = frame[by:by + bh, bx:bx + bw]
        if crop.size == 0:
            return None

        # 放大倍数：以 mm 里的 2x 为基准，但限制最大宽度（别盖住半个屏幕）
        # ui：整幅画面随后会被缩到 `--debug-scale`，这里先按 1/scale 预放大，
        #     小地图在预览窗口里才和全尺寸预览时一样大、一样看得清。
        ui = _UI[0] or 1.0
        sc = max(1.0, float(scale or 2.0)) * ui
        max_w = min(_uix(430), int(W * 0.40))
        if bw * sc > max_w:
            sc = max(0.5, max_w / float(bw))
        pw, ph = int(bw * sc), int(bh * sc)
        margin = int(_PIP_MARGIN * ui)
        x0 = W - pw - margin
        y0 = margin
        if x0 < 8 or y0 < 8:
            return None

        pip = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_NEAREST)
        img[y0:y0 + ph, x0:x0 + pw] = pip
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (0, 255, 255), _uix(1))

        # ---- 黄点：实心圆 + 十字 + 归一化坐标 ----
        dot = mm.get("dot")
        if dot is not None:
            dx, dy = float(dot[0]), float(dot[1])
            px = int(x0 + dx * sc)
            py = int(y0 + dy * sc)
            cv2.drawMarker(img, (px, py), (0, 255, 255), cv2.MARKER_CROSS, _uix(16), _uix(2))
            cv2.circle(img, (px, py), _uix(7), (0, 255, 255), _uix(1), cv2.LINE_AA)
        nx, ny = mm.get("dot_norm") or (0.0, 0.0)

        # ---- 底部信息条：上行 dot 归一化坐标 / 降级原因，下行 模式/分数/偏移/世界坐标 ----
        # 注意顺序：信息条必须在画完底条**之后**再写字。C-193 里 `dot nx=` 画在底条之前，
        # 被黑色矩形整条盖住，实跑预览里根本看不到（C-194 抓图确认）。
        mode = str(mm.get("mode") or "?")
        score = float(mm.get("score") or 0.0)
        off = mm.get("offset") or (0.0, 0.0)
        world = mm.get("world") or (0.0, 0.0)
        bar_h = int(_PIP_TEXT_H * ui)
        bar_y = y0 + ph
        cv2.rectangle(img, (x0, bar_y), (x0 + pw, bar_y + bar_h), (0, 0, 0), -1)
        bad = str(mm.get("degraded") or "")
        if bad:
            _put(img, bad[:34], (x0 + int(2 * ui), bar_y + int(12 * ui)), (0, 160, 255), 0.36)
        else:
            _put(img, f"dot nx={nx:.3f} ny={ny:.3f}",
                 (x0 + int(2 * ui), bar_y + int(12 * ui)), (0, 255, 255), 0.36)
        line2 = (f"{mode} s={score:.2f} off=({off[0]:.0f},{off[1]:.0f}) "
                 f"wx={world[0]:.0f}")
        _put(img, line2, (x0 + int(2 * ui), bar_y + int(26 * ui)),
             (0, 255, 0) if mode == "full_thumb" else (130, 220, 255), 0.40)

        # ---- scrolled 模式：再叠一个 canvas 全图缩略 + 视口框 ----
        cw, ch = mm.get("canvas") or (0.0, 0.0)
        iw, ih = mm.get("inner") or (float(bw), float(bh))
        if mode == "scrolled" and cw > 1.0 and ch > 1.0 and (cw > iw * 1.05 or ch > ih * 1.05):
            mw = _uix(104)
            mh = max(_uix(24), int(mw * ch / cw))
            if mh > ph * 0.85:              # 纵向超高的图（如魔法密林）按高度反算宽度
                mh = int(ph * 0.85)
                mw = max(24, int(mh * cw / ch))
            mx = x0 + pw - mw
            my = y0 + ph - mh
            if mx > x0 and my > y0:
                cv2.rectangle(img, (mx, my), (mx + mw, my + mh), (0, 0, 0), -1)
                cv2.rectangle(img, (mx, my), (mx + mw, my + mh), (200, 200, 200), _uix(1))
                s_scale = float(mm.get("scale") or 1.0) or 1.0
                vx = float(off[0]) / s_scale
                vy = float(off[1]) / s_scale
                vw = iw / s_scale
                vh = ih / s_scale
                kx = mw / float(cw)
                ky = mh / float(ch)
                rx1 = mx + int(max(0.0, min(cw, vx)) * kx)
                ry1 = my + int(max(0.0, min(ch, vy)) * ky)
                rx2 = mx + int(max(0.0, min(cw, vx + vw)) * kx)
                ry2 = my + int(max(0.0, min(ch, vy + vh)) * ky)
                cv2.rectangle(img, (rx1, ry1), (max(rx1 + 1, rx2), max(ry1 + 1, ry2)),
                              (0, 200, 255), _uix(1))
                _put(img, "view", (mx + int(2 * ui), my + int(10 * ui)), (0, 200, 255), 0.34)
        return (x0, y0, pw, bar_h + ph)
    except Exception:
        return None


# ---------------- 独立小地图 / 拓扑预览窗（C-199） ----------------
TOPO_TITLE = "topo [旁观] - q/esc 关闭"

TOPO_W = 520                  # 拓扑窗固定像素宽（不跟 --debug-scale 缩放）
TOPO_MIN_PLOT_H = 220
TOPO_MAX_PLOT_H = 620
TOPO_MARGIN = 14
TOPO_INFO_H = 50              # 底部信息条（三行）

_TOPO_BG = (26, 26, 30)
_TOPO_GRID = (40, 40, 46)
_TOPO_AXIS_TXT = (72, 72, 82)
_TOPO_FOOT = (110, 170, 110)
_TOPO_FOOT_NOW = (0, 255, 255)      # 当前平台：黄
_TOPO_FOOT_TGT = (255, 0, 255)      # 目标平台：品红
_TOPO_LADDER = (0, 165, 255)        # 梯：橙
_TOPO_ROPE = (200, 230, 60)         # 绳：黄绿
_TOPO_PLAYER = (255, 255, 255)      # 玩家：白
_TOPO_EDGE = (0, 200, 255)          # 当前动作边：橙黄
_TOPO_VIEW = (255, 255, 0)          # scrolled 视口框：青


def _fnum(v, default=None):
    """宽松转 float：脏值（None/NaN/inf/字符串）一律退回 `default`。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _inode(v):
    f = _fnum(v, None)
    return int(round(f)) if f is not None else None


def _topo_geometry(graph, w: int = TOPO_W,
                   h_total: Optional[int] = None) -> Dict[str, float]:
    """世界坐标 → 拓扑窗像素的统一变换（等比 + 居中，y 与世界同向）。"""
    x_min, x_max, y_min, y_max = graph.get_world_bounds()
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)
    ww = max(1.0, x_max - x_min)
    wh = max(1.0, y_max - y_min)
    w = max(80, int(w))
    if h_total is not None:
        plot_h = max(40, int(h_total) - TOPO_INFO_H)
    else:
        avail_w = max(20.0, w - 2.0 * TOPO_MARGIN)
        plot_h = int(round(wh * avail_w / ww)) + 2 * TOPO_MARGIN
        plot_h = max(TOPO_MIN_PLOT_H, min(TOPO_MAX_PLOT_H, plot_h))
    sc = min((w - 2.0 * TOPO_MARGIN) / ww,
             (max(1, plot_h) - 2.0 * TOPO_MARGIN) / wh)
    sc = max(1e-4, sc)
    return {
        "w": float(w), "plot_h": float(plot_h), "h": float(plot_h + TOPO_INFO_H),
        "scale": sc,
        "ox": (w - ww * sc) / 2.0, "oy": (plot_h - wh * sc) / 2.0,
        "x_min": x_min, "y_min": y_min,
        "bounds": (x_min, x_max, y_min, y_max),
    }


def _topo_px(g: Dict[str, float], wx: float, wy: float) -> Tuple[int, int]:
    return (int(round(g["ox"] + (float(wx) - g["x_min"]) * g["scale"])),
            int(round(g["oy"] + (float(wy) - g["y_min"]) * g["scale"])))


def _topo_node_segments(node) -> List[Tuple[float, float, float, float]]:
    """平台的真实 foothold 线段；没有 raw_lines 时退回 [x_min,x_max]@y 水平线。"""
    out: List[Tuple[float, float, float, float]] = []
    for line in (getattr(node, "raw_lines", None) or []):
        try:
            out.append((float(line["x1"]), float(line["y1"]),
                        float(line["x2"]), float(line["y2"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not out:
        y = _fnum(getattr(node, "y", None), 0.0)
        out.append((float(getattr(node, "x_min", 0)), y,
                    float(getattr(node, "x_max", 0)), y))
    return out


def _render_topo_base(graph, w: int = TOPO_W) -> np.ndarray:
    """预渲染**静态**拓扑底图：网格 + 台阶线段 + 梯/绳 + 平台编号（只做一次）。"""
    try:
        g = _topo_geometry(graph, w)
        W_, H_ = int(g["w"]), int(g["h"])
        plot_h = int(g["plot_h"])
        img = np.full((H_, W_, 3), _TOPO_BG, np.uint8)
        x0, x1, y0, y1 = g["bounds"]

        # 网格：每 200 世界像素一条虚线，兼作比例尺参考
        step = 200
        gx = int(math.floor(x0 / step) * step)
        while gx <= x1:
            if gx >= x0:
                _dashed_line(img, _topo_px(g, gx, y0), _topo_px(g, gx, y1),
                             _TOPO_GRID, 1, 10)
                p = _topo_px(g, gx, y0)
                _put(img, f"{gx}", (p[0] + 2, plot_h - 4), _TOPO_AXIS_TXT, 0.30)
            gx += step
        gy = int(math.floor(y0 / step) * step)
        while gy <= y1:
            if gy >= y0:
                _dashed_line(img, _topo_px(g, x0, gy), _topo_px(g, x1, gy),
                             _TOPO_GRID, 1, 10)
                p = _topo_px(g, x0, gy)
                _put(img, f"{gy}", (p[0] + 2, max(10, p[1] - 3)), _TOPO_AXIS_TXT, 0.30)
            gy += step
        cv2.rectangle(img, (0, 0), (W_ - 1, plot_h - 1), (62, 62, 70), 1)

        # 平台 foothold 线段（真实坡度/台阶，不是压平的平均线）
        for node in (getattr(graph, "nodes", None) or {}).values():
            for (lx1, ly1, lx2, ly2) in _topo_node_segments(node):
                cv2.line(img, _topo_px(g, lx1, ly1), _topo_px(g, lx2, ly2),
                         _TOPO_FOOT, 2, cv2.LINE_AA)
            try:
                cx = (float(node.x_min) + float(node.x_max)) / 2.0
                span = (float(node.x_max) - float(node.x_min)) * g["scale"]
                if span >= 10:
                    px, py = _topo_px(g, cx, float(node.y))
                    _put(img, f"#{node.id}", (px - 6, max(9, py - 4)),
                         (185, 215, 185), 0.34)
            except (TypeError, ValueError):
                continue

        # 梯子 / 绳索：竖线 + 编号（L=梯 R=绳；Hershey 没有中文字形）
        for lr in (getattr(graph, "ladder_ropes", None) or {}).values():
            try:
                x = float(lr.x)
                ya, yb = float(min(lr.y1, lr.y2)), float(max(lr.y1, lr.y2))
            except (TypeError, ValueError):
                continue
            is_ladder = bool(getattr(lr, "is_ladder", False))
            color = _TOPO_LADDER if is_ladder else _TOPO_ROPE
            cv2.line(img, _topo_px(g, x, ya), _topo_px(g, x, yb), color, 2, cv2.LINE_AA)
            # 两端各一个小横杠，和平台线段区分开
            for yy in (ya, yb):
                p = _topo_px(g, x, yy)
                cv2.line(img, (p[0] - 3, p[1]), (p[0] + 3, p[1]), color, 2)
            pm = _topo_px(g, x, (ya + yb) / 2.0)
            _put(img, f"{'L' if is_ladder else 'R'}{getattr(lr, 'id', '?')}",
                 (pm[0] + 3, pm[1] + 3), color, 0.32)

        _put(img, f"map {getattr(graph, 'map_id', '?')}  "
                  f"plat={len(getattr(graph, 'nodes', None) or {})}  "
                  f"rope={len(getattr(graph, 'ladder_ropes', None) or {})}",
             (6, 14), (150, 150, 162), 0.34)
        return img
    except Exception:
        return np.full((TOPO_MIN_PLOT_H + TOPO_INFO_H, int(w), 3), _TOPO_BG, np.uint8)


def _topo_view_inset(img, mm: Dict[str, Any], plot_h: int) -> None:
    """scrolled 模式：右上角叠一个 canvas 缩略图 + 当前视口框（角标形式）。"""
    try:
        if str(mm.get("mode") or "") != "scrolled":
            return
        cw = _fnum((mm.get("canvas") or (0, 0))[0], 0.0) or 0.0
        ch = _fnum((mm.get("canvas") or (0, 0))[1], 0.0) or 0.0
        iw = _fnum((mm.get("inner") or (0, 0))[0], 0.0) or 0.0
        ih = _fnum((mm.get("inner") or (0, 0))[1], 0.0) or 0.0
        if cw <= 1.0 or ch <= 1.0:
            return
        if cw <= iw * 1.05 and ch <= ih * 1.05:
            return                       # canvas ≈ 视口 → 没有可滚动的范围
        mw = 84
        mh = max(20, int(mw * ch / cw))
        if mh > plot_h * 0.5:
            mh = max(20, int(plot_h * 0.5))
            mw = max(20, int(mh * cw / ch))
        mx = img.shape[1] - mw - 8
        my = 8
        if mx <= 4 or mh <= 4:
            return
        cv2.rectangle(img, (mx, my), (mx + mw, my + mh), (0, 0, 0), -1)
        cv2.rectangle(img, (mx, my), (mx + mw, my + mh), (150, 150, 150), 1)
        sc = _fnum(mm.get("scale"), 1.0) or 1.0
        off = mm.get("offset") or (0.0, 0.0)
        vx = (_fnum(off[0], 0.0) or 0.0) / sc
        vy = (_fnum(off[1], 0.0) or 0.0) / sc
        vw = iw / sc
        vh = ih / sc
        kx, ky = mw / cw, mh / ch
        rx1 = mx + int(max(0.0, min(cw, vx)) * kx)
        ry1 = my + int(max(0.0, min(ch, vy)) * ky)
        rx2 = mx + int(max(0.0, min(cw, vx + vw)) * kx)
        ry2 = my + int(max(0.0, min(ch, vy + vh)) * ky)
        cv2.rectangle(img, (rx1, ry1), (max(rx1 + 1, rx2), max(ry1 + 1, ry2)),
                      _TOPO_VIEW, 1)
        _put(img, "view", (mx + 2, my + 10), _TOPO_VIEW, 0.32)
    except Exception:
        return


def _topo_edge_layer(img, g, graph, path_fsm) -> None:
    """当前动作边：起点(trigger_x) → 落点(landing_x)，带箭头与动作名。"""
    edge = getattr(path_fsm, "edge", None) if path_fsm is not None else None
    if edge is None:
        return
    try:
        fid = _inode(getattr(edge, "from_id", None))
        tid = _inode(getattr(edge, "to_id", None))
        fn = graph.nodes.get(fid) if fid is not None else None
        tn = graph.nodes.get(tid) if tid is not None else None
        tx = _fnum(getattr(edge, "trigger_x", None), None)
        if tx is None and fn is not None:
            tx = float(fn.center_x)
        lx = _fnum(getattr(edge, "landing_x", None), None)
        if lx is None:
            lr = getattr(edge, "landing_x_range", None)
            if isinstance(lr, (list, tuple)) and len(lr) >= 2:
                lo, hi = _fnum(lr[0], None), _fnum(lr[1], None)
                if lo is not None and hi is not None:
                    lx = (lo + hi) / 2.0
        if lx is None and tn is not None:
            lx = float(tn.center_x)
        fy = float(fn.y) if fn is not None else None
        ty = float(tn.y) if tn is not None else None
        if None in (tx, fy, lx, ty):
            return
        p1 = _topo_px(g, tx, fy)
        p2 = _topo_px(g, lx, ty)
        _dashed_line(img, p1, p2, _TOPO_EDGE, 2, 5)
        # 箭头（指向落点）
        ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        for da in (2.6, -2.6):
            cv2.line(img, p2, (int(p2[0] + 9 * math.cos(ang + da)),
                               int(p2[1] + 9 * math.sin(ang + da))), _TOPO_EDGE, 2, cv2.LINE_AA)
        cv2.circle(img, p1, 3, _TOPO_EDGE, -1, cv2.LINE_AA)
        cv2.circle(img, p2, 4, _TOPO_EDGE, 1, cv2.LINE_AA)
        # 边贴到画面边缘时文字会被裁掉：统一夹到绘图区内
        _w, _h = img.shape[1], int(g["plot_h"])
        _put(img, "T", (min(_w - 10, p1[0] + 3), max(11, p1[1] - 4)), _TOPO_EDGE, 0.34)
        _put(img, "L", (min(_w - 10, p2[0] + 3), max(11, p2[1] - 4)), _TOPO_EDGE, 0.34)
        act_txt = str(getattr(edge, "action", "") or "?")[:18]
        mid = (min(_w - 6 * len(act_txt), (p1[0] + p2[0]) // 2),
               max(12, min(_h - 4, (p1[1] + p2[1]) // 2 - 5)))
        _put(img, act_txt, mid, _TOPO_EDGE, 0.38)
    except Exception:
        return


def _topo_fallback(base_canvas, snap, extra, frame=None) -> np.ndarray:
    """`graph=None` 的降级路径：小地图裁剪放大图 + 状态文字（绝不抛异常）。"""
    base = None
    if isinstance(base_canvas, np.ndarray) and base_canvas.ndim == 3 and base_canvas.size:
        base = base_canvas
    img = base.copy() if base is not None else np.full(
        (TOPO_INFO_H + 240, TOPO_W, 3), _TOPO_BG, np.uint8)
    H_, W_ = img.shape[:2]
    y_info = max(TOPO_INFO_H, H_ - TOPO_INFO_H)
    plot_h = y_info

    mm = getattr(snap, "minimap", None) or {}
    crop = None
    try:
        box = mm.get("inner_box")
        if frame is not None and box:
            bx, by, bw, bh = [int(v) for v in box[:4]]
            fh, fw = frame.shape[:2]
            bx, by = max(0, min(bx, fw - 2)), max(0, min(by, fh - 2))
            bw, bh = min(bw, fw - bx), min(bh, fh - by)
            if bw >= 8 and bh >= 8:
                crop = frame[by:by + bh, bx:bx + bw]
    except (TypeError, ValueError, IndexError):
        crop = None

    if crop is not None and crop.size:
        sc = min((W_ - 24) / float(crop.shape[1]),
                 (plot_h - 24) / float(crop.shape[0]))
        sc = max(0.2, sc)
        pw, ph = max(1, int(crop.shape[1] * sc)), max(1, int(crop.shape[0] * sc))
        x0, y0 = (W_ - pw) // 2, max(0, (plot_h - ph) // 2)
        img[y0:y0 + ph, x0:x0 + pw] = cv2.resize(crop, (pw, ph),
                                                 interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (0, 255, 255), 1)
    else:
        _put(img, "no PlatformGraph / no minimap crop", (12, 28), (0, 160, 255), 0.42)
        _put(img, "graph=None -> minimap fallback", (12, 48), (150, 150, 160), 0.36)

    cv2.rectangle(img, (0, y_info), (W_ - 1, H_ - 1), (0, 0, 0), -1)
    mode = str(mm.get("mode") or "-")
    score = _fnum(mm.get("score"), 0.0) or 0.0
    wx = _fnum(getattr(snap, "world_x", None), None)
    wy = _fnum(getattr(snap, "world_y", None), None)
    pid = _inode(getattr(snap, "map_platform_id", None))
    tgt = _inode((extra or {}).get("target_pid"))
    _put(img, f"mode={mode} score={score:.2f}  (graph missing)", (6, y_info + 15),
         (0, 255, 255), 0.36)
    txt = (f"wx={'?' if wx is None else f'{wx:.0f}'} "
           f"wy={'?' if wy is None else f'{wy:.0f}'} "
           f"plat=#{pid} target=#{tgt}")
    _put(img, txt, (6, y_info + 31), (0, 255, 0), 0.38)
    return img


def draw_minimap_topo(base_canvas: Any = None, graph: Any = None, snap: Any = None,
                      path_fsm: Any = None, extra: Optional[Dict[str, Any]] = None,
                      frame: Any = None) -> np.ndarray:
    """拓扑窗单帧：`base_canvas.copy()` 上只叠动态层（静态底图预渲染，见 `_render_topo_base`）。

    动态层：当前平台（黄）/ 目标平台（品红）/ 玩家世界坐标（白十字+圆点）/
    PathFSM 当前动作边（trigger_x→landing_x 箭头 + 动作名）/ scrolled 视口角标。
    `graph=None` 或底图损坏 → `_topo_fallback`（小地图裁剪放大 + 状态文字）。
    任何字段缺失都只是少画，**绝不抛异常**（预览线程不能被打断）。
    """
    _prev_ui = _UI[0]
    _UI[0] = 1.0            # 拓扑窗按固定像素绘制，不继承主界面的 1/scale 预放大
    try:
        ex = extra or {}
        if graph is None or not getattr(graph, "nodes", None):
            return _topo_fallback(base_canvas, snap, ex, frame)
        base = base_canvas
        if (not isinstance(base, np.ndarray) or base.ndim != 3
                or base.size == 0 or base.dtype != np.uint8):
            base = _render_topo_base(graph)
        img = base.copy()
        g = _topo_geometry(graph, img.shape[1], img.shape[0])
        y_info = max(TOPO_INFO_H, img.shape[0] - TOPO_INFO_H)
        plot_h = y_info

        # 当前 / 目标平台高亮（画真实 foothold 线段）
        now_pid = _inode(getattr(snap, "map_platform_id", None)) if snap is not None else None
        tgt_pid = _inode(ex.get("target_pid"))
        for pid, color, label in ((now_pid, _TOPO_FOOT_NOW, "now"),
                                  (tgt_pid, _TOPO_FOOT_TGT, "target")):
            node = graph.nodes.get(pid) if pid is not None else None
            if node is None:
                continue
            for (lx1, ly1, lx2, ly2) in _topo_node_segments(node):
                cv2.line(img, _topo_px(g, lx1, ly1), _topo_px(g, lx2, ly2),
                         color, 3, cv2.LINE_AA)
            try:
                px, py = _topo_px(g, (float(node.x_min) + float(node.x_max)) / 2.0,
                                  float(node.y))
                _put(img, f"{label} #{pid}", (px - 10, max(9, py - 16)), color, 0.36)
            except (TypeError, ValueError):
                pass

        # PathFSM 当前动作边
        _topo_edge_layer(img, g, graph, path_fsm)

        # 玩家实时世界坐标
        wx = _fnum(getattr(snap, "world_x", None), None) if snap is not None else None
        wy = _fnum(getattr(snap, "world_y", None), None) if snap is not None else None
        # C-211：世界 y 是**身体中心**，拓扑线段是**站立面** —— 不加脚底偏移就会
        # 稳定浮在平台上方 45~55px（`SKILL.md` Phase 7 / `platform_resolve` 同口径）。
        _foot = _fnum((extra or {}).get("foot_offset_px"), None)
        if _foot is None:
            _foot = _fnum(getattr(snap, "foot_offset_px", None), None)
        if _foot is None:
            _foot = 45.0
        wy_feet = None if wy is None else float(wy) + float(_foot)
        if wx is not None and wy_feet is not None:
            px, py = _topo_px(g, wx, wy_feet)
            if 0 <= px < img.shape[1] and 0 <= py < plot_h:
                cv2.drawMarker(img, (px, py), _TOPO_PLAYER, cv2.MARKER_CROSS, 14, 2)
                cv2.circle(img, (px, py), 7, _TOPO_PLAYER, 1, cv2.LINE_AA)
                # 贴底时坐标标签改画在上方，避免压到平台编号/被信息条切掉
                ly = py - 8 if py > plot_h - 26 else py + 16
                lx = max(2, min(img.shape[1] - 46, px + 9))
                _put(img, f"{wx:.0f},{wy:.0f}", (lx, max(11, min(plot_h - 3, ly))),
                     _TOPO_PLAYER, 0.34)

        # scrolled 视口角标
        mm = getattr(snap, "minimap", None) or {}
        _topo_view_inset(img, mm, plot_h)

        # 底部信息条（三行）
        cv2.rectangle(img, (0, y_info), (img.shape[1] - 1, img.shape[0] - 1),
                      (0, 0, 0), -1)
        mode = str(mm.get("mode") or "-")
        score = _fnum(mm.get("score"), 0.0) or 0.0
        kf = str(mm.get("kf") or "-")
        deg = str(mm.get("degraded") or "")
        line1 = f"mode={mode} score={score:.2f} kf={kf}" + (f" deg={deg[:26]}" if deg else "")
        _put(img, line1, (6, y_info + 15),
             (0, 255, 255) if mode != "scrolled" else (130, 220, 255), 0.36)
        wx_txt = "?" if wx is None else f"{wx:.0f}"
        wy_txt = "?" if wy is None else f"{wy:.0f}"
        _feet_txt = "?" if wy is None else f"{float(wy) + float(_foot):.0f}"
        _put(img, f"wx={wx_txt} wy={wy_txt}(feet={_feet_txt}) plat=#{now_pid} target=#{tgt_pid}",
             (6, y_info + 31), (0, 255, 0), 0.38)
        edge = getattr(path_fsm, "edge", None) if path_fsm is not None else None
        if edge is None:
            line3 = f"PATH {getattr(path_fsm, 'state', '-') if path_fsm is not None else '-'} | -"
        else:
            _tx = _fnum(getattr(edge, "trigger_x", None), None)
            _lx = _fnum(getattr(edge, "landing_x", None), None)
            line3 = (f"PATH {getattr(path_fsm, 'state', '-')} | "
                     f"{getattr(edge, 'action', '?')} "
                     f"#{getattr(edge, 'from_id', '?')}->#{getattr(edge, 'to_id', '?')} "
                     f"T={'-' if _tx is None else f'{_tx:.0f}'} "
                     f"L={'-' if _lx is None else f'{_lx:.0f}'}")
        _put(img, line3[:64], (6, y_info + 46), _TOPO_EDGE, 0.34)
        return img
    except Exception:
        # 最后兜底：给调用方一张可 imshow 的图，绝不把异常抛进预览线程
        try:
            if isinstance(base_canvas, np.ndarray) and base_canvas.ndim == 3 and base_canvas.size:
                return base_canvas.copy()
        except Exception:
            pass
        return np.full((TOPO_MIN_PLOT_H + TOPO_INFO_H, TOPO_W, 3), _TOPO_BG, np.uint8)
    finally:
        _UI[0] = _prev_ui


def _draw_exclusion_regions(img, regions: Sequence[Dict[str, Any]]):
    """虚线框标出屏蔽区：player=青、monster=橙红（两者都设时画双色）。"""
    for r in (regions or []):
        if not isinstance(r, dict):
            continue
        try:
            x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        p1, p2 = (x, y), (x + w, y + h)
        is_p = bool(r.get("player"))
        is_m = bool(r.get("monster"))
        color = (255, 200, 0) if (is_p and not is_m) else ((0, 120, 255) if not is_p else (200, 0, 255))
        _dashed_rect(img, p1, p2, color, _uix(1), _uix(7))
        label = str(r.get("label") or "")
        if label:
            tag = ("P" if is_p else "") + ("M" if is_m else "")
            _put(img, f"{tag} {label}"[:26], (x + _uix(2), max(_uix(11), y + _uix(11))),
                 color, 0.34)


def _dash_rect(img, p1, p2, color, thick=1, dash=6, gap=4):
    """C-238：画虚线矩形（`rear_box` 等"非主判定"框用）。"""
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    step = max(2, int(dash) + int(gap))
    for x in range(x1, x2, step):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thick)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thick)
    for y in range(y1, y2, step):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thick)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thick)


def draw_debug(frame: np.ndarray, snap: Any = None, control_state: str = "",
               path_fsm: Any = None, held_keys: Sequence[str] = (),
               fps: float = 0.0, extra: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """在 frame 的**副本**上绘制全部调试信息并返回。

    `extra["ui_scale"]`：预览按 scale 缩小时传 `1/scale`，让字号/线宽/面板
    缩回去仍是设计尺寸（C-194）。缺省 1.0，绘制结果与旧版逐像素一致。
    """
    try:
        _ui_want = float((extra or {}).get("ui_scale") or 1.0)
    except (TypeError, ValueError):
        _ui_want = 1.0
    _prev_ui = _UI[0]
    _UI[0] = min(3.0, max(0.6, _ui_want))
    try:
        return _draw_all(frame, snap, control_state, path_fsm, held_keys, fps, extra)
    finally:
        _UI[0] = _prev_ui


def _draw_all(frame, snap, control_state, path_fsm, held_keys, fps, extra) -> np.ndarray:
    img = frame.copy()

    # ---------- 左上 HUD ----------
    lines = [f"state: {control_state or '-'}    fps: {fps:.1f}"]
    if snap is not None:
        pid = getattr(snap, "map_platform_id", None)
        lines.append(f"platform: #{pid}   target: {(extra or {}).get('target_pid', '-')}")
        lines.append(f"world: ({getattr(snap, 'world_x', 0):.0f}, {getattr(snap, 'world_y', 0):.0f})"
                     f"  locate_ok={getattr(snap, 'locate_ok', False)}")
        hp = getattr(snap, "hp_ratio", None)
        mp = getattr(snap, "mp_ratio", None)
        if hp is not None or mp is not None:
            # 血蓝条几何是照旧端 UI 写死的：本端读数是伪值（D-140）时明确标出来
            _bars_ok = (extra or {}).get("bars_trusted", True) is not False
            lines.append(f"hp: {'-' if hp is None else f'{hp*100:.0f}%'}   "
                         f"mp: {'-' if mp is None else f'{mp*100:.0f}%'}"
                         + ("" if _bars_ok else "   (uncalibrated)"))
        # C-193：定位模式/匹配分/降级原因、锚点来源与分数 —— 降级与漂移一眼可见
        mm = getattr(snap, "minimap", None)
        if mm:
            _kf = str(mm.get("kf") or "")
            lines.append(f"minimap: {mm.get('mode') or '?'} "
                         f"score={float(mm.get('score') or 0):.2f}"
                         f" matched={int(bool(mm.get('matched')))}"
                         + (f" kf={_kf}" if _kf else ""))
            _dg = str(mm.get("degraded") or "")
            if _dg:
                lines.append(f"  degraded: {_dg[:44]}")
        _src = str(getattr(snap, "anchor_source", "") or "-")
        _asc = float(getattr(snap, "anchor_score", 0.0) or 0.0)
        lines.append(f"anchor: {_src} {_asc:.2f}")
    if path_fsm is not None:
        st = getattr(path_fsm, "state", "?")
        edge = getattr(path_fsm, "edge", None)
        e_txt = "-" if edge is None else f"{getattr(edge,'action','')} trigger_x={getattr(edge,'trigger_x',None)}"
        lines.append(f"PATH: {st}  {e_txt}")
    lines.append("keys: " + (" ".join(f"[{k.upper()}]" for k in held_keys) if held_keys else "-"))
    _hud_panel(img, lines)

    if snap is None:
        return img

    # ---------- 屏蔽区（虚线：P=player 青 / M=monster 橙红 / 两者都是紫）----------
    _excl = (extra or {}).get("exclusion_regions")
    if _excl:
        _draw_exclusion_regions(img, _excl)

    # ---------- 人物 / 平台 / 围栏 / 巡逻目标 ----------
    anchor = getattr(snap, "player_anchor", None)
    if anchor is not None:
        ax, ay = int(anchor[0]), int(anchor[1])
        cv2.drawMarker(img, (ax, ay), (0, 255, 255), cv2.MARKER_CROSS, _uix(18), _uix(2))
        # C-193：锚点旁直接标来源与分数（nametag_fast 0.96 / hat 0.81 / none 0.00）
        _src = str(getattr(snap, "anchor_source", "") or "anchor")
        _asc = float(getattr(snap, "anchor_score", 0.0) or 0.0)
        _put(img, f"{_src} {_asc:.2f}", (ax + _uix(10), ay + _uix(14)),
             (0, 255, 255) if _asc >= 0.70 else (0, 128, 255))

    bounds = getattr(snap, "platform_bounds", None)
    if bounds and len(bounds) >= 2:
        l, r = int(bounds[0]), int(bounds[1])
        # C-238：长平台会被裁到可视范围，容易误以为围栏"缩水"了。
        # 这里明确标出**当前生效的是世界围栏还是屏幕围栏**。
        _fsrc = str((extra or {}).get("fence_src") or "")
        _ftag = {"world": "bounds·wfence", "screen": "bounds·sfence"}.get(_fsrc, "bounds")
        cv2.line(img, (l, 0), (l, img.shape[0]), (0, 200, 255), _uix(1))
        cv2.line(img, (r, 0), (r, img.shape[0]), (0, 200, 255), _uix(1))
        _put(img, _ftag, (l + _uix(2), _uix(20)), (0, 200, 255))

    # 安全行走带：fence_lo / fence_hi 两条线 + 巡逻目标点（C-193 补齐 fence_hi）
    for key, color, label, thick in (("fence_lo", (255, 0, 255), "fence_lo", 2),
                                     ("fence_hi", (255, 0, 255), "fence_hi", 2),
                                     ("patrol_target", (0, 255, 0), "patrol", 2)):
        v = (extra or {}).get(key)
        if v is None:
            continue
        try:
            x = int(v)
        except (TypeError, ValueError):
            continue
        if x < -20000 or x > 20000:      # 脏值（inf/nan 转 int 后可能极大）
            continue
        cv2.line(img, (x, 0), (x, img.shape[0]), color, _uix(thick))
        _put(img, label, (x + _uix(2), _uix(40)), color)


    # ---------- 怪物 / 攻击盒 ----------
    # C-238：`Detection` 的置信度字段是 **`score`**（`conf` 不存在）——旧代码取 `m.conf`
    # 永远是 None，预览里所有怪物都不显示置信度。这里优先 score，兼容 conf。
    # 颜色按 `SKILL.md` Phase 4 区分三档：
    #   · 攻击盒内命中      → 绿色（会被打）
    #   · 同层候选（未进盒）→ 橙色（可追击）
    #   · 异层/需过滤类别   → 暗灰（忽略）
    _box = (extra or {}).get("attack_box")
    _box_hits = (extra or {}).get("attack_targets")
    _filter_cls = set((extra or {}).get("filter_classes") or ())
    mobs = getattr(snap, "monsters", None) or []
    for m in mobs:
        bb = getattr(m, "bbox", None)
        if not bb:
            continue
        x, y, w, h = [int(v) for v in bb[:4]]
        cf = getattr(m, "score", None)
        if cf is None:
            cf = getattr(m, "conf", None)
        nm = getattr(m, "name", "")
        _is_filtered = str(nm) in _filter_cls
        _in_box = False
        if _box_hits is not None:
            _in_box = any(m is t for t in _box_hits)
        elif _box and len(_box) == 4:
            bx1, by1, bx2, by2 = [float(v) for v in _box]
            _cx, _cy = x + w / 2.0, y + h / 2.0
            _in_box = (bx1 <= _cx <= bx2 and by1 <= _cy <= by2)
        if _is_filtered:
            _color, _tag = (110, 110, 110), "ign"
        elif _in_box:
            _color, _tag = (0, 220, 60), "hit"
        else:
            _color, _tag = (0, 128, 255), "cand"
        cv2.rectangle(img, (x, y), (x + w, y + h), _color, _uix(1))
        _txt = f"{nm} {'' if cf is None else f'{float(cf):.2f}'}"
        if _tag != "cand":
            _txt += f" [{_tag}]"
        _put(img, _txt, (x, max(_uix(12), y - _uix(4))), _color, 0.4)

    box = (extra or {}).get("attack_box")
    if box and len(box) == 4:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), _uix(1))
        _put(img, "attack_box", (x1 + _uix(2), max(_uix(12), y1 - _uix(4))), (0, 255, 0), 0.4)

    # C-238：**rear_box（回身攻击盒）**用虚线画。`two_way=false` 时正面盒只盖住
    # 朝向一侧，现场很容易误以为"身后的怪应该被打到"——把它画出来就一目了然。
    _rear = (extra or {}).get("rear_box")
    if _rear and len(_rear) == 4:
        rx1, ry1, rx2, ry2 = [int(v) for v in _rear]
        _dash_rect(img, (rx1, ry1), (rx2, ry2), (0, 200, 255), _uix(1))
        _put(img, "rear_box", (rx1 + _uix(2), max(_uix(12), ry1 - _uix(4))), (0, 200, 255), 0.4)

    tgt = (extra or {}).get("target_center")
    if tgt is not None and anchor is not None:
        cv2.line(img, (int(anchor[0]), int(anchor[1])), (int(tgt[0]), int(tgt[1])),
                 (255, 255, 0), _uix(1))

    # ---------- 小地图画中画（C-199 默认关闭：右上角留给怪物框/屏蔽区核对）----------
    # 只有显式 `extra["draw_pip"]=True` 才画；拓扑信息已迁到独立 `topo` 窗。
    mm = getattr(snap, "minimap", None)
    if mm and (extra or {}).get("draw_pip", False):
        _draw_minimap_pip(img, frame, mm, scale=float((extra or {}).get("minimap_scale", 2.0) or 2.0))

    return img


_PREVIEW_TITLE_HINTS = ("debug", "topo")


def _find_own_preview_windows(titles: Sequence[str] = ()) -> List[int]:
    """枚举本进程**所有**可见的调试预览窗口句柄（C-199：双窗口）。

    `FindWindowW(None, title)` 不可靠：OpenCV 的 highgui 用 ANSI 设标题，
    标题里的中文（"旁观"）取回来会变成乱码，按标题精确匹配必然落空。
    改成枚举顶层窗口、按**进程 PID** + 可见性筛选，再用标题里的 ASCII 片段
    （`debug` / `topo`）加分：只要有一个命中就只返回命中的那些，避免把同进程
    的其它隐藏窗口误加 `WS_EX_NOACTIVATE`；一个都没命中时退回全部可见窗口
    （与旧版只取 1 个的行为兼容）。
    """
    try:
        import ctypes
        import os
        from ctypes import wintypes as w
        u = ctypes.windll.user32
        pid = os.getpid()
        hints = tuple(str(t).lower() for t in (titles or _PREVIEW_TITLE_HINTS))
        cands: List[Tuple[int, str, int]] = []       # (score, title, hwnd)

        @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        def cb(h, _l):
            try:
                if not u.IsWindowVisible(h):
                    return True
                p = w.DWORD()
                u.GetWindowThreadProcessId(h, ctypes.byref(p))
                if int(p.value) != pid:
                    return True
                n = int(u.GetWindowTextLengthW(h))
                buf = ctypes.create_unicode_buffer(max(1, n + 1))
                u.GetWindowTextW(h, buf, max(1, n + 1))
                txt = buf.value or ""
            except Exception:
                return True
            low = txt.lower()
            score = 2 if any(k in low for k in hints) else 1
            cands.append((score, txt, int(h)))
            return True

        u.EnumWindows(cb, 0)
        if not cands:
            return []
        strong = [h for (s, _t, h) in cands if s >= 2]
        return strong if strong else [h for (_s, _t, h) in cands]
    except Exception:
        return []


def _find_own_preview_window(title: str = "") -> int:
    """兼容旧接口：返回得分最高的一个预览窗口句柄（0=没找到）。"""
    wins = _find_own_preview_windows((title,) if title else ())
    return int(wins[0]) if wins else 0


def _make_nonfocus(titles: Any = (), need: int = 1) -> bool:
    """把所有调试预览窗口设为"不抢焦点"。

    `WS_EX_NOACTIVATE`：点击/`imshow` 都不会抢游戏前台，Interception 发键才有效；
    `WS_EX_TOOLWINDOW`：不占任务栏、不出现在 Alt+Tab。
    `need`：至少需要确认几个窗口（双窗 = 2）。只有当**找到的数量 ≥ need 且全部
    设置成功**时才返回 True —— 调用方据此在重试次数内继续等第二个窗口弹出来。
    """
    try:
        import ctypes
        u = ctypes.windll.user32
        if isinstance(titles, str):
            titles = (titles,)
        wins = _find_own_preview_windows(tuple(titles or ()))
        if len(wins) < max(1, int(need)):
            return False
        GWL_EXSTYLE = -20
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010
        ok = 0
        for hwnd in wins:
            try:
                cur = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
                want = cur | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
                u.SetWindowLongW(hwnd, GWL_EXSTYLE, want)
                u.SetWindowPos(hwnd, 0, 0, 0, 0, 0,
                               SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
                if u.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_NOACTIVATE:
                    ok += 1
            except Exception:
                continue
        return ok >= max(1, int(need)) and ok == len(wins)
    except Exception:
        return False


class DebugViewer:
    """独立线程：绘制 + 缩放 + imshow + VideoWriter，全部不阻塞主循环。"""

    WINDOW_TITLE = "debug [旁观] - q/esc 关闭"

    def __init__(self, preview: bool = False, video_path: Optional[str] = None,
                 scale: float = 0.55, fps: float = 18.0, log=print,
                 exclusion_regions: Optional[Sequence[Dict[str, Any]]] = None,
                 regions_base_size: Optional[Sequence[int]] = None,
                 minimap_scale: float = 2.0,
                 graph: Any = None, topo: bool = True,
                 draw_pip: bool = False):
        self.preview = bool(preview)
        self.video_path = video_path
        self.scale = float(scale)
        self.interval = 1.0 / max(5.0, fps)
        self.log = log
        self._q: "queue.Queue" = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self._writer = None
        self.frames = 0
        self.dropped = 0
        # C-193：屏蔽区虚线框 + 画中画放大倍数（按帧尺寸懒缩放，同一尺寸只算一次）
        self._excl_raw = tuple(exclusion_regions or ())
        self._excl_base = tuple(regions_base_size) if regions_base_size else None
        self._excl_key = None
        self._excl_cache: Optional[list] = None
        self.minimap_scale = float(minimap_scale)
        self._nonfocus_tries = 0
        # C-199：拓扑窗（graph=None 时该窗降级为小地图裁剪放大图）
        self.graph = graph
        self.show_topo = bool(topo)
        self.draw_pip = bool(draw_pip)
        self._topo_base: Optional[np.ndarray] = None
        self._topo_key: Any = None
        self._topo_err_logged = False
        self.topo_frames = 0
        # 双窗都要确认不抢焦点；第二个窗口可能比第一个晚一拍映射出来
        self._nonfocus_need = 2 if (self.preview and self.show_topo) else 1

    def _topo_canvas(self) -> Optional[np.ndarray]:
        """静态拓扑底图（只渲染一次，之后每帧 `copy()` 叠动态层）。"""
        g = self.graph
        if g is None or not getattr(g, "nodes", None):
            return None
        try:
            key = (id(g), len(g.nodes), len(getattr(g, "ladder_ropes", None) or {}))
        except Exception:
            key = id(g)
        if self._topo_base is None or self._topo_key != key:
            t0 = time.perf_counter()
            self._topo_base = _render_topo_base(g)
            self._topo_key = key
            _h, _w = self._topo_base.shape[:2]
            self.log(f"[debug] 拓扑底图预渲染 {_w}x{_h}"
                     f"（{len(getattr(g, 'nodes', {}) or {})} 平台 / "
                     f"{len(getattr(g, 'ladder_ropes', {}) or {})} 梯绳，"
                     f"{(time.perf_counter() - t0) * 1000:.1f}ms）")
        return self._topo_base

    def _regions_for(self, shape) -> Optional[list]:
        """把配置里的屏蔽区换算到当前帧尺寸；同一尺寸只算一次（O(1) 命中）。"""
        if not self._excl_raw:
            return None
        try:
            key = (int(shape[1]), int(shape[0]))
        except (IndexError, TypeError, ValueError):
            return None
        if key == self._excl_key:
            return self._excl_cache
        self._excl_key = key
        try:
            from src.vision.exclusion import scale_regions
            self._excl_cache = scale_regions(self._excl_raw, key[0], key[1], self._excl_base)
        except Exception:
            self._excl_cache = None
        return self._excl_cache


    # ---------- 生命周期 ----------
    def start(self):
        if not self.preview and not self.video_path:
            return
        self._th = threading.Thread(target=self._run, daemon=True, name="debug-view")
        self._th.start()
        self.log(f"[debug] 可视化线程启动 preview={self.preview} video={self.video_path}")

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=2.0)
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
        # 两个窗口逐个关（destroyAllWindows 兜底）。即使 preview 中途被置 False
        # （imshow 失败）也要尝试，避免已经建出来的窗口句柄泄漏。
        for _title in (self.WINDOW_TITLE, TOPO_TITLE):
            try:
                cv2.destroyWindow(_title)
            except Exception:
                pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        self.log(f"[debug] 可视化线程结束 frames={self.frames} "
                 f"topo_frames={self.topo_frames} dropped={self.dropped}")

    # ---------- 主循环调用（O(1)，不绘制） ----------
    def submit(self, frame, snap=None, control_state: str = "", path_fsm=None,
               held_keys: Sequence[str] = (), fps: float = 0.0, extra=None):
        if frame is None or (not self.preview and not self.video_path):
            return
        try:
            self._q.put_nowait((frame, snap, control_state, path_fsm, tuple(held_keys), fps,
                                dict(extra or {})))
        except queue.Full:
            self.dropped += 1        # 队列满就丢帧，绝不阻塞调用方

    # ---------- 线程体 ----------
    def _run(self):
        last = 0.0
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            now = time.perf_counter()
            if now - last < self.interval:
                continue
            last = now
            frame, snap, st, fsm, keys, fps, extra = item
            # C-199：画中画默认关（右上角留给怪物框/屏蔽区核对）；拓扑信息在独立窗
            extra["minimap_scale"] = self.minimap_scale
            extra["draw_pip"] = bool(self.draw_pip)
            # C-194：画面接下来要按 scale 缩小，UI 元素先按 1/scale 预放大
            if self.scale and abs(self.scale - 1.0) > 1e-6:
                extra["ui_scale"] = 1.0 / float(self.scale)
            try:
                _ex = self._regions_for(frame.shape) if frame is not None else None
                if _ex:
                    extra["exclusion_regions"] = _ex
            except Exception:
                pass
            try:
                img = draw_debug(frame, snap, st, fsm, keys, fps, extra)
            except Exception as exc:
                self.log(f"[debug] 绘制异常：{exc}")
                continue
            # 拓扑窗只在预览时画（视频只录主界面，避免编码开销翻倍）
            topo_img = None
            if self.preview and self.show_topo:
                try:
                    topo_img = draw_minimap_topo(self._topo_canvas(), self.graph,
                                                 snap, fsm, extra, frame)
                    self.topo_frames += 1
                except Exception as exc:
                    if not self._topo_err_logged:
                        self._topo_err_logged = True
                        self.log(f"[debug] 拓扑窗绘制异常（已忽略）：{exc}")
                    topo_img = None
            if self.scale and self.scale != 1.0:
                img = cv2.resize(img, None, fx=self.scale, fy=self.scale,
                                 interpolation=cv2.INTER_AREA)
            self.frames += 1
            if self.video_path:
                try:
                    if self._writer is None:
                        h, w = img.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        self._writer = cv2.VideoWriter(self.video_path, fourcc, 18.0, (w, h))
                    self._writer.write(img)
                except Exception as exc:
                    self.log(f"[debug] 写视频失败：{exc}")
                    self.video_path = None
            if self.preview:
                try:
                    if not getattr(self, "_win_ready", False):
                        # 必须用 AUTOSIZE：WINDOW_NORMAL 会让 Win32 后端自己挑一个
                        # 默认窗口尺寸（实测 304x281 去装 751x422 的画面），
                        # 画面被非等比拉伸，HUD 文字直接糊掉（C-194 实测抓图确认）。
                        cv2.namedWindow(self.WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
                        if self.show_topo:
                            cv2.namedWindow(TOPO_TITLE, cv2.WINDOW_AUTOSIZE)
                        self._win_ready = True
                        _h, _w = img.shape[:2]
                        self.log(f"[debug] 预览窗口 {_w}x{_h}（图像 1:1；要更小就调 --debug-scale）"
                                 + (f" + 拓扑窗 {topo_img.shape[1]}x{topo_img.shape[0]}"
                                    if topo_img is not None else ""))
                    cv2.imshow(self.WINDOW_TITLE, img)
                    if topo_img is not None:
                        cv2.imshow(TOPO_TITLE, topo_img)
                    # 两个窗口共用一次 waitKey（同一线程，顺序刷新）
                    cv2.waitKey(1)
                    # 窗口映射后才能改扩展样式：前 60 次循环（≈3s）持续尝试，
                    # 直到**两个**窗口都被确认设成 WS_EX_NOACTIVATE 才停。
                    if (not getattr(self, "_nonfocus_done", False)
                            and self._nonfocus_tries < 60):
                        self._nonfocus_tries += 1
                        if _make_nonfocus((self.WINDOW_TITLE, TOPO_TITLE),
                                          need=self._nonfocus_need):
                            self._nonfocus_done = True
                            self.log(f"[debug] {self._nonfocus_need} 个预览窗口已设为"
                                     f"不抢焦点（WS_EX_NOACTIVATE）")
                except Exception as exc:
                    self.log(f"[debug] imshow 失败：{exc}")
                    self.preview = False
