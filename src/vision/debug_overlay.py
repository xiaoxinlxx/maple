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


def _put(img, text: str, org, color=(255, 255, 255), scale=0.45, thick=1):
    cv2.putText(img, text, org, _FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale, color, thick, cv2.LINE_AA)


def _hud_panel(img, lines: Sequence[str], x: int = 8, y: int = 8,
               w: int = 360, lh: int = 18):
    h = 10 + lh * len(lines)
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    for i, line in enumerate(lines):
        _put(img, line, (x + 8, y + 16 + i * lh))


def draw_debug(frame: np.ndarray, snap: Any = None, control_state: str = "",
               path_fsm: Any = None, held_keys: Sequence[str] = (),
               fps: float = 0.0, extra: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """在 frame 的**副本**上绘制全部调试信息并返回。"""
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
            lines.append(f"hp: {'-' if hp is None else f'{hp*100:.0f}%'}   "
                         f"mp: {'-' if mp is None else f'{mp*100:.0f}%'}")
    if path_fsm is not None:
        st = getattr(path_fsm, "state", "?")
        edge = getattr(path_fsm, "edge", None)
        e_txt = "-" if edge is None else f"{getattr(edge,'action','')} trigger_x={getattr(edge,'trigger_x',None)}"
        lines.append(f"PATH: {st}  {e_txt}")
    lines.append("keys: " + (" ".join(f"[{k.upper()}]" for k in held_keys) if held_keys else "-"))
    _hud_panel(img, lines)

    if snap is None:
        return img

    # ---------- 人物 / 平台 / 围栏 / 巡逻目标 ----------
    anchor = getattr(snap, "player_anchor", None)
    if anchor is not None:
        ax, ay = int(anchor[0]), int(anchor[1])
        cv2.drawMarker(img, (ax, ay), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
        _put(img, "player", (ax + 10, ay + 14), (0, 255, 255))

    bounds = getattr(snap, "platform_bounds", None)
    if bounds and len(bounds) >= 2:
        l, r = int(bounds[0]), int(bounds[1])
        cv2.line(img, (l, 0), (l, img.shape[0]), (0, 200, 255), 1)
        cv2.line(img, (r, 0), (r, img.shape[0]), (0, 200, 255), 1)
        _put(img, "bounds", (l + 2, 20), (0, 200, 255))

    for key, color, label in (("fence_lo", (255, 0, 255), "fence"),
                              ("patrol_target", (0, 255, 0), "patrol")):
        v = (extra or {}).get(key)
        if v is None:
            continue
        try:
            x = int(v)
        except Exception:
            continue
        cv2.line(img, (x, 0), (x, img.shape[0]), color, 2)
        _put(img, label, (x + 2, 40), color)

    # ---------- 怪物 / 攻击盒 ----------
    mobs = getattr(snap, "monsters", None) or []
    for m in mobs:
        bb = getattr(m, "bbox", None)
        if not bb:
            continue
        x, y, w, h = [int(v) for v in bb[:4]]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 128, 255), 1)
        cf = getattr(m, "conf", None)
        nm = getattr(m, "name", "")
        _put(img, f"{nm} {'' if cf is None else f'{cf:.2f}'}", (x, max(12, y - 4)), (0, 128, 255), 0.4)

    box = (extra or {}).get("attack_box")
    if box and len(box) == 4:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        _put(img, "attack_box", (x1 + 2, max(12, y1 - 4)), (0, 255, 0), 0.4)

    tgt = (extra or {}).get("target_center")
    if tgt is not None and anchor is not None:
        cv2.line(img, (int(anchor[0]), int(anchor[1])), (int(tgt[0]), int(tgt[1])), (255, 255, 0), 1)

    return img


def _make_nonfocus(title: str) -> bool:
    """把预览窗口设为"不抢焦点"（WS_EX_NOACTIVATE），避免 Interception 前台发键失效。"""
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, title)
        if not hwnd:
            return False
        GWL_EXSTYLE = -20
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOOLWINDOW = 0x00000080
        cur = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
        u.SetWindowLongW(hwnd, GWL_EXSTYLE, cur | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        SWP_NOMOVE = 0x0002; SWP_NOSIZE = 0x0001; SWP_NOACTIVATE = 0x0010
        u.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
        return True
    except Exception:
        return False


class DebugViewer:
    """独立线程：绘制 + 缩放 + imshow + VideoWriter，全部不阻塞主循环。"""

    WINDOW_TITLE = "debug [旁观] - q/esc 关闭"

    def __init__(self, preview: bool = False, video_path: Optional[str] = None,
                 scale: float = 0.55, fps: float = 18.0, log=print):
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
                        cv2.namedWindow(self.WINDOW_TITLE, cv2.WINDOW_NORMAL)
                        self._win_ready = True
                    cv2.imshow(self.WINDOW_TITLE, img)
                    cv2.waitKey(1)
                    if not getattr(self, "_nonfocus_done", False):
                        if _make_nonfocus(self.WINDOW_TITLE):
                            self._nonfocus_done = True
                            self.log("[debug] 预览窗口已设为不抢焦点（WS_EX_NOACTIVATE）")
                except Exception as exc:
                    self.log(f"[debug] imshow 失败：{exc}")
                    self.preview = False
