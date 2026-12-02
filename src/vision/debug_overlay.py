"""debug_overlay.py - 轻量可视化调试叠加层（不阻塞识别/控制线程）

设计要点：
  - **绝不修改原始帧**：所有绘制都在 `frame.copy()` 上进行；
  - 由 `DebugViewer` 在**独立低优先级线程**里以 15~20 FPS 刷新与写视频，主循环只做一次 `submit()`（O(1)）；
  - 调试小窗默认缩放 0.5~0.6x，便于摆在游戏窗口旁边；窗口标题带 `[旁观]` 提示，不抢游戏焦点。

用法（在工具里）：
    viewer = DebugViewer(preview=True, video_path="logs/debug_xxx.mp4", scale=0.55)
    viewer.start()
    ...
    viewer.submit(frame, snap, control_state, path_fsm)   # 只入队，不做绘制
    ...
    viewer.stop()
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Dict, Optional, Sequence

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
        cv2.line(img, (l, 0), (l, img.shape[0]), (0, 200, 255), _uix(1))
        cv2.line(img, (r, 0), (r, img.shape[0]), (0, 200, 255), _uix(1))
        _put(img, "bounds", (l + _uix(2), _uix(20)), (0, 200, 255))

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
    mobs = getattr(snap, "monsters", None) or []
    for m in mobs:
        bb = getattr(m, "bbox", None)
        if not bb:
            continue
        x, y, w, h = [int(v) for v in bb[:4]]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 128, 255), _uix(1))
        cf = getattr(m, "conf", None)
        nm = getattr(m, "name", "")
        _put(img, f"{nm} {'' if cf is None else f'{cf:.2f}'}",
             (x, max(_uix(12), y - _uix(4))), (0, 128, 255), 0.4)

    box = (extra or {}).get("attack_box")
    if box and len(box) == 4:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), _uix(1))
        _put(img, "attack_box", (x1 + _uix(2), max(_uix(12), y1 - _uix(4))), (0, 255, 0), 0.4)

    tgt = (extra or {}).get("target_center")
    if tgt is not None and anchor is not None:
        cv2.line(img, (int(anchor[0]), int(anchor[1])), (int(tgt[0]), int(tgt[1])),
                 (255, 255, 0), _uix(1))

    # ---------- 小地图画中画（最后画，压在最上层，避免被怪物框盖住）----------
    mm = getattr(snap, "minimap", None)
    if mm:
        _draw_minimap_pip(img, frame, mm, scale=float((extra or {}).get("minimap_scale", 2.0) or 2.0))

    return img


def _find_own_preview_window(title: str):
    """找本进程的预览窗口句柄（C-193）。

    `FindWindowW(None, title)` 不可靠：OpenCV 的 highgui 用 ANSI 设标题，
    标题里的中文（"旁观"）取回来会变成乱码，按标题精确匹配必然落空。
    改成枚举顶层窗口、按**进程 PID** + 可见性筛选，再用标题做加分项。
    """
    try:
        import ctypes
        import os
        from ctypes import wintypes as w
        u = ctypes.windll.user32
        pid = os.getpid()
        cands = []

        @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        def cb(h, _l):
            if not u.IsWindowVisible(h):
                return True
            p = w.DWORD()
            u.GetWindowThreadProcessId(h, ctypes.byref(p))
            if int(p.value) != pid:
                return True
            try:
                n = int(u.GetWindowTextLengthW(h))
                buf = ctypes.create_unicode_buffer(max(1, n + 1))
                u.GetWindowTextW(h, buf, max(1, n + 1))
                txt = buf.value or ""
            except Exception:
                txt = ""
            # 控制台窗口通常不属于本进程；标题里带 debug/旁观 的优先
            score = 2 if ("debug" in txt.lower() or "旁观" in txt) else 1
            cands.append((score, int(h)))
            return True

        u.EnumWindows(cb, 0)
        if not cands:
            return 0
        cands.sort(reverse=True)
        return cands[0][1]
    except Exception:
        return 0


def _make_nonfocus(title: str) -> bool:
    """把预览窗口设为"不抢焦点"（WS_EX_NOACTIVATE），避免 Interception 前台发键失效。"""
    try:
        import ctypes
        u = ctypes.windll.user32
        hwnd = _find_own_preview_window(title)
        if not hwnd:
            return False
        GWL_EXSTYLE = -20
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        cur = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
        u.SetWindowLongW(hwnd, GWL_EXSTYLE, cur | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        SWP_NOMOVE = 0x0002
        SWP_NOSIZE = 0x0001
        SWP_NOACTIVATE = 0x0010
        u.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        return True
    except Exception:
        return False


class DebugViewer:
    """独立线程：绘制 + 缩放 + imshow + VideoWriter，全部不阻塞主循环。"""

    WINDOW_TITLE = "debug [旁观] - q/esc 关闭"

    def __init__(self, preview: bool = False, video_path: Optional[str] = None,
                 scale: float = 0.55, fps: float = 18.0, log=print,
                 exclusion_regions: Optional[Sequence[Dict[str, Any]]] = None,
                 regions_base_size: Optional[Sequence[int]] = None,
                 minimap_scale: float = 2.0):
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
        if self.preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        self.log(f"[debug] 可视化线程结束 frames={self.frames} dropped={self.dropped}")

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
            # C-193：把屏蔽区（已按本帧尺寸缩放）与画中画倍数塞进 extra，只做一次浅拷贝
            extra["minimap_scale"] = self.minimap_scale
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
                        self._win_ready = True
                        _h, _w = img.shape[:2]
                        self.log(f"[debug] 预览窗口 {_w}x{_h}（图像 1:1；要更小就调 --debug-scale）")
                    cv2.imshow(self.WINDOW_TITLE, img)
                    cv2.waitKey(1)
                    # 窗口映射后才能改扩展样式：前 40 次循环里持续尝试，成功即停
                    if (not getattr(self, "_nonfocus_done", False)
                            and self._nonfocus_tries < 40):
                        self._nonfocus_tries += 1
                        if _make_nonfocus(self.WINDOW_TITLE):
                            self._nonfocus_done = True
                            self.log("[debug] 预览窗口已设为不抢焦点（WS_EX_NOACTIVATE）")
                except Exception as exc:
                    self.log(f"[debug] imshow 失败：{exc}")
                    self.preview = False
