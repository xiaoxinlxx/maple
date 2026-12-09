"""pick_uvc_crop.py —— USB HDMI 采集卡（UVC）客户区交互式框选与 1366x768 对齐校验工具。

用法：
  # 默认按根目录 config.json 的 uvc 配置打开采集卡
  .venv\\Scripts\\python.exe tools\\pick_uvc_crop.py

  # 覆盖采集卡索引/分辨率，并在最终确认后直接写回 config.json
  .venv\\Scripts\\python.exe tools\\pick_uvc_crop.py --device 0 --width 1920 --height 1080 --save

  # 离线对静态截图框选（调试/无采集卡时可用）
  .venv\\Scripts\\python.exe tools\\pick_uvc_crop.py --image logs\\_probe\\uvc_1080.png

交互操作：
  【实时画面阶段】
    Space / S  定格当前清晰帧进入框选
    Q / Esc    退出

  【框选与微调阶段】
    鼠标左键拖拽           拉选客户区矩形（角落实时显示 4× 放大镜）
    方向键 (↑↓←→)         1px 微调 x / y 位置
    W/S/A/D 或 I/K/J/L    1px 微调高度 h / 宽度 w
    [ / ]                 切换微调步长（1px / 5px / 10px）
    G                     调用 detect_game_client_rect 自动预填框
    R                     返回实时流重新抓一帧
    Enter                 裁剪并还原 1366x768 叠加参考框校验
    Q / Esc               退出

  【1366x768 还原预览阶段】
    Y / Enter             最终确认并输出（按需写入 config.json）
    N / Esc               返回框选微调

说明：
  - 复用 `src/net/frame_source.py::UvcFrameSource` 打开采集卡；
  - 入口调用 `cv2.setNumThreads(1)`，零本地抓屏 API、零本地合成输入。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    cv2.setNumThreads(1)
except Exception:
    pass

from src.net.frame_source import (  # noqa: E402
    UvcFrameSource,
    detect_game_client_rect,
    parse_crop,
)

DEFAULT_CONFIG_PATH = os.path.join(ROOT, "config.json")
TARGET_W = 1366
TARGET_H = 768
TARGET_ASPECT = TARGET_W / float(TARGET_H)  # 1.7786458...

# Windows / Linux OpenCV waitKeyEx 方向键编码兼容表
KEY_UP_CODES = {2490368, 65362, 63232}
KEY_DOWN_CODES = {2621440, 65364, 63233}
KEY_LEFT_CODES = {2424832, 65361, 63234}
KEY_RIGHT_CODES = {2555904, 65363, 63235}


# ---------------------------------------------------------------------------
#  纯函数：配置读取 / 坐标换算 / 框选微调 / 宽高比校验 / 1366x768 参考叠加 / 落盘
# ---------------------------------------------------------------------------
def load_json_config(path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def resolve_picker_uvc_cfg(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """合并 CLI 与 `config.json["uvc"]`（兼容 `device_index` / `device` / `device_name`）。"""
    uvc = dict((cfg or {}).get("uvc") or {})
    raw_dev = getattr(args, "device", None)
    if raw_dev is None:
        raw_dev = uvc.get("device_index", uvc.get("device", 0))
    try:
        device_index = int(raw_dev) if raw_dev is not None else 0
    except (TypeError, ValueError):
        device_index = 0

    w_arg = int(getattr(args, "width", 0) or 0)
    h_arg = int(getattr(args, "height", 0) or 0)
    fps_arg = int(getattr(args, "fps", 0) or 0)
    fcc_arg = str(getattr(args, "fourcc", "") or "").strip()

    width = w_arg if w_arg > 0 else int(uvc.get("width", 1920) or 1920)
    height = h_arg if h_arg > 0 else int(uvc.get("height", 1080) or 1080)
    fps = fps_arg if fps_arg > 0 else int(uvc.get("fps", 60) or 60)
    fourcc = (fcc_arg or str(uvc.get("fourcc") or "MJPG")).strip().upper()
    buffersize = int(uvc.get("buffersize", 1) if uvc.get("buffersize") is not None else 1)

    init_crop = None
    raw_crop = uvc.get("crop")
    if raw_crop is not None and str(raw_crop).strip().lower() != "auto":
        try:
            init_crop = parse_crop(raw_crop)
        except ValueError:
            init_crop = None

    return {
        "device_index": device_index,
        "device_name": str(uvc.get("device_name") or "").strip(),
        "width": width,
        "height": height,
        "fps": fps,
        "fourcc": fourcc,
        "buffersize": buffersize,
        "initial_crop": init_crop,
        "auto_crop": bool(uvc.get("auto_crop", False)),
    }


def compute_display_scale(
    frame_w: int,
    frame_h: int,
    max_w: int = 1280,
    max_h: int = 720,
) -> float:
    """计算自适应显示缩放比（<= 1.0，不放大低清源图）。"""
    fw = max(1, int(frame_w))
    fh = max(1, int(frame_h))
    mw = max(160, int(max_w))
    mh = max(120, int(max_h))
    return min(1.0, float(mw) / fw, float(mh) / fh)


def disp_to_raw(dx: float, dy: float, scale: float, frame_w: int, frame_h: int) -> Tuple[int, int]:
    """显示窗口坐标 → 采集卡原始像素坐标（严格钳位至 [0, W-1] × [0, H-1]）。"""
    sc = max(1e-6, float(scale))
    rx = int(round(float(dx) / sc))
    ry = int(round(float(dy) / sc))
    return (
        max(0, min(int(frame_w) - 1, rx)),
        max(0, min(int(frame_h) - 1, ry)),
    )


def raw_to_disp(rx: float, ry: float, scale: float) -> Tuple[int, int]:
    """原始像素坐标 → 显示窗口坐标。"""
    sc = max(1e-6, float(scale))
    return (int(round(float(rx) * sc)), int(round(float(ry) * sc)))


def normalize_drag_rect(
    p0: Tuple[int, int],
    p1: Tuple[int, int],
    frame_w: int,
    frame_h: int,
    min_w: int = 16,
    min_h: int = 16,
) -> Optional[Tuple[int, int, int, int]]:
    """将任意方向拖拽两点规范为原始分辨率下的 ``(x, y, w, h)``。"""
    x0 = max(0, min(int(frame_w) - 1, min(int(p0[0]), int(p1[0]))))
    y0 = max(0, min(int(frame_h) - 1, min(int(p0[1]), int(p1[1]))))
    x1 = max(x0 + 1, min(int(frame_w), max(int(p0[0]), int(p1[0])) + 1))
    y1 = max(y0 + 1, min(int(frame_h), max(int(p0[1]), int(p1[1])) + 1))
    w, h = x1 - x0, y1 - y0
    if w < int(min_w) or h < int(min_h):
        return None
    return (x0, y0, w, h)


def adjust_rect(
    rect: Tuple[int, int, int, int],
    *,
    dx: int = 0,
    dy: int = 0,
    dw: int = 0,
    dh: int = 0,
    frame_w: int = 1920,
    frame_h: int = 1080,
    min_w: int = 64,
    min_h: int = 64,
) -> Tuple[int, int, int, int]:
    """1 像素（或步长）微调 ``(x, y, w, h)`` 并严格钳位在原始画幅内。"""
    fw, fh = max(min_w, int(frame_w)), max(min_h, int(frame_h))
    x, y, w, h = (int(v) for v in rect)
    w = max(int(min_w), min(fw, w + int(dw)))
    h = max(int(min_h), min(fh, h + int(dh)))
    x = max(0, min(fw - w, x + int(dx)))
    y = max(0, min(fh - h, y + int(dy)))
    # 若宽度/高度扩大触碰右下边，反钳至剩余空间
    w = max(int(min_w), min(fw - x, w))
    h = max(int(min_h), min(fh - y, h))
    return (x, y, w, h)


def format_aspect_status(
    w: int,
    h: int,
    target_w: int = TARGET_W,
    target_h: int = TARGET_H,
) -> Dict[str, Any]:
    """计算当前框宽高比及相对 ``1366/768 (1.7786)`` 的偏差。"""
    ww = max(1, int(w))
    hh = max(1, int(h))
    ratio = ww / float(hh)
    target_ratio = float(target_w) / float(target_h)
    diff_pct = (ratio - target_ratio) / target_ratio * 100.0
    ok = abs(diff_pct) <= 1.5
    text = (
        f"ratio={ratio:.4f} vs {target_w}/{target_h}({target_ratio:.4f}) "
        f"diff={diff_pct:+.2f}%"
    )
    return {
        "ratio": ratio,
        "target_ratio": target_ratio,
        "diff_pct": diff_pct,
        "ok": ok,
        "text": text,
    }


def collect_reference_boxes(
    cfg: Dict[str, Any],
    target_size: Tuple[int, int] = (TARGET_W, TARGET_H),
) -> List[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int]]]:
    """从 `config.json` 收集用于 1366x768 校验叠加的参考框：[(label, (x,y,w,h), BGR)]。"""
    tw, th = int(target_size[0]), int(target_size[1])
    boxes: List[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int]]] = []

    def _scale_rect(x, y, w, h, bw, bh) -> Tuple[int, int, int, int]:
        sx = tw / float(max(1, int(bw or tw)))
        sy = th / float(max(1, int(bh or th)))
        return (
            int(round(float(x) * sx)),
            int(round(float(y) * sy)),
            int(round(float(w) * sx)),
            int(round(float(h) * sy)),
        )

    # 1) recognition_exclusion_regions（minimap_panel / bottom_bar / skill_grid / quest）
    base_sz = (cfg or {}).get("recognition_exclusion_base_size") or [tw, th]
    bw = base_sz[0] if isinstance(base_sz, (list, tuple)) and len(base_sz) >= 2 else tw
    bh = base_sz[1] if isinstance(base_sz, (list, tuple)) and len(base_sz) >= 2 else th
    color_map = {
        "minimap_panel": (255, 220, 40),       # 青黄：小地图
        "bottom_bar": (0, 220, 255),           # 亮黄：底部状态栏
        "skill_grid": (220, 140, 255),         # 浅紫：右下技能格
        "ad_banner_and_quest": (180, 180, 180),
    }
    for reg in ((cfg or {}).get("recognition_exclusion_regions") or []):
        if not isinstance(reg, dict):
            continue
        if not all(k in reg for k in ("x", "y", "w", "h")):
            continue
        lbl = str(reg.get("label") or "region")
        col = color_map.get(lbl, (160, 220, 160))
        boxes.append((lbl, _scale_rect(reg["x"], reg["y"], reg["w"], reg["h"], bw, bh), col))

    # 2) 兼容显式顶层 minimap 矩形配置
    mm = (cfg or {}).get("minimap")
    if isinstance(mm, dict) and all(k in mm for k in ("x", "y", "w", "h")):
        boxes.append(("minimap", _scale_rect(mm["x"], mm["y"], mm["w"], mm["h"],
                                             mm.get("frame_w", tw), mm.get("frame_h", th)),
                      (255, 255, 0)))
    elif isinstance(mm, (list, tuple)) and len(mm) == 4:
        boxes.append(("minimap", _scale_rect(mm[0], mm[1], mm[2], mm[3], tw, th), (255, 255, 0)))

    # 3) status_bars（hp_rect / mp_rect / exp_rect）
    sb = (cfg or {}).get("status_bars")
    if isinstance(sb, dict):
        s_fw = sb.get("frame_w", tw)
        s_fh = sb.get("frame_h", th)
        for key, lbl, col in (
            ("hp_rect", "HP", (60, 60, 255)),
            ("mp_rect", "MP", (255, 130, 40)),
            ("exp_rect", "EXP", (40, 230, 255)),
        ):
            r = sb.get(key)
            if isinstance(r, (list, tuple)) and len(r) == 4:
                boxes.append((lbl, _scale_rect(r[0], r[1], r[2], r[3], s_fw, s_fh), col))

    # 4) status_bar_ocr.roi
    ocr_roi = ((cfg or {}).get("status_bar_ocr") or {}).get("roi")
    if isinstance(ocr_roi, dict) and all(k in ocr_roi for k in ("x", "y", "w", "h")):
        boxes.append((
            "ocr_roi",
            _scale_rect(ocr_roi["x"], ocr_roi["y"], ocr_roi["w"], ocr_roi["h"],
                        ocr_roi.get("frame_w", tw), ocr_roi.get("frame_h", th)),
            (255, 90, 220),
        ))

    return boxes


def build_preview_1366(
    raw_frame: np.ndarray,
    rect: Tuple[int, int, int, int],
    cfg: Optional[Dict[str, Any]] = None,
    target_size: Tuple[int, int] = (TARGET_W, TARGET_H),
) -> np.ndarray:
    """按 ``rect=(x,y,w,h)`` 裁剪并缩放到 ``1366x768``，半透明叠加配置参考框。"""
    fh, fw = int(raw_frame.shape[0]), int(raw_frame.shape[1])
    x, y, w, h = adjust_rect(rect, frame_w=fw, frame_h=fh, min_w=16, min_h=16)
    cropped = raw_frame[y : y + h, x : x + w]
    tw, th = int(target_size[0]), int(target_size[1])
    if int(cropped.shape[1]) != tw or int(cropped.shape[0]) != th:
        preview = cv2.resize(cropped, (tw, th), interpolation=cv2.INTER_LINEAR)
    else:
        preview = cropped.copy()

    overlay = preview.copy()
    boxes = collect_reference_boxes(cfg or {}, target_size=(tw, th))
    for label, (bx, by, bw, bh), color in boxes:
        x0 = max(0, min(tw - 1, bx))
        y0 = max(0, min(th - 1, by))
        x1 = max(x0 + 1, min(tw - 1, bx + bw))
        y1 = max(y0 + 1, min(th - 1, by + bh))
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(overlay, 0.22, preview, 0.78, 0.0, preview)

    for label, (bx, by, bw, bh), color in boxes:
        x0 = max(0, min(tw - 1, bx))
        y0 = max(0, min(th - 1, by))
        x1 = max(x0 + 1, min(tw - 1, bx + bw))
        y1 = max(y0 + 1, min(th - 1, by + bh))
        cv2.rectangle(preview, (x0, y0), (x1, y1), color, 2)
        ty = max(16, y0 - 5) if y0 > 20 else min(th - 6, y0 + 16)
        cv2.putText(preview, label, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(preview, label, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)

    # 顶部确认提示条
    asp = format_aspect_status(w, h, tw, th)
    bar = preview.copy()
    cv2.rectangle(bar, (0, 0), (tw, 32), (18, 20, 26), -1)
    cv2.addWeighted(bar, 0.72, preview, 0.28, 0.0, preview)
    msg = f"[Y/Enter] Confirm  [N/Esc] Back  |  crop=({x},{y},{w},{h}) -> {tw}x{th}  {asp['text']}"
    cv2.putText(preview, msg, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (80, 255, 160) if asp["ok"] else (60, 220, 255), 1, cv2.LINE_AA)
    return preview


def render_loupe(
    raw_frame: np.ndarray,
    cx: int,
    cy: int,
    *,
    radius: int = 24,
    zoom: int = 4,
    title: str = "",
) -> np.ndarray:
    """从原始分辨率帧截取以 ``(cx, cy)`` 为中心的局部放大镜（最近邻插值，带十字准星）。"""
    fh, fw = int(raw_frame.shape[0]), int(raw_frame.shape[1])
    cx = max(0, min(fw - 1, int(cx)))
    cy = max(0, min(fh - 1, int(cy)))
    r = max(8, int(radius))
    side = 2 * r + 1
    patch = np.zeros((side, side, 3), dtype=np.uint8)

    sx0, sy0 = max(0, cx - r), max(0, cy - r)
    sx1, sy1 = min(fw, cx + r + 1), min(fh, cy + r + 1)
    dx0, dy0 = sx0 - (cx - r), sy0 - (cy - r)
    patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = raw_frame[sy0:sy1, sx0:sx1]

    z = max(2, int(zoom))
    out = cv2.resize(patch, (side * z, side * z), interpolation=cv2.INTER_NEAREST)
    oh, ow = out.shape[:2]
    mid = r * z + z // 2
    cv2.line(out, (mid, 0), (mid, oh - 1), (0, 255, 255), 1)
    cv2.line(out, (0, mid), (ow - 1, mid), (0, 255, 255), 1)
    cv2.rectangle(out, (r * z, r * z), ((r + 1) * z, (r + 1) * z), (0, 80, 255), 1)
    cv2.rectangle(out, (0, 0), (ow - 1, oh - 1), (220, 220, 220), 2)
    label = f"{title} ({cx},{cy})".strip()
    cv2.rectangle(out, (2, 2), (min(ow - 2, 10 + len(label) * 7), 20), (15, 15, 20), -1)
    cv2.putText(out, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render_editor_canvas(
    raw_frame: np.ndarray,
    rect: Optional[Tuple[int, int, int, int]],
    scale: float,
    *,
    cursor_raw: Optional[Tuple[int, int]] = None,
    step: int = 1,
    dragging: bool = False,
) -> np.ndarray:
    """绘制框选/微调画布（主图缩放显示 + 原始像素选区框 + 局部放大镜 + 左上角 HUD）。"""
    fh, fw = int(raw_frame.shape[0]), int(raw_frame.shape[1])
    dw = max(1, int(round(fw * scale)))
    dh = max(1, int(round(fh * scale)))
    canvas = (
        cv2.resize(raw_frame, (dw, dh), interpolation=cv2.INTER_AREA)
        if scale < 0.999 else raw_frame.copy()
    )

    if rect is not None:
        rx, ry, rw, rh = rect
        p0 = raw_to_disp(rx, ry, scale)
        p1 = raw_to_disp(rx + rw - 1, ry + rh - 1, scale)
        # 选区外轻微压暗，便于辨认边界是否吃进白色标题栏
        dim = (canvas.astype(np.float32) * 0.55).astype(np.uint8)
        y0d, y1d = max(0, p0[1]), min(dh, p1[1] + 1)
        x0d, x1d = max(0, p0[0]), min(dw, p1[0] + 1)
        dim[y0d:y1d, x0d:x1d] = canvas[y0d:y1d, x0d:x1d]
        canvas = dim
        cv2.rectangle(canvas, p0, p1, (60, 255, 120), 2)

    # 左上角实时 HUD：坐标、宽高比偏差、快捷键说明
    hud = canvas.copy()
    cv2.rectangle(hud, (6, 6), (min(dw - 6, 700), 78), (15, 18, 24), -1)
    cv2.addWeighted(hud, 0.78, canvas, 0.22, 0.0, canvas)
    if rect is not None:
        rx, ry, rw, rh = rect
        asp = format_aspect_status(rw, rh)
        line1 = f"crop: x={rx} y={ry} w={rw} h={rh}  |  step={step}px  |  raw={fw}x{fh}"
        line2 = asp["text"] + ("  [OK]" if asp["ok"] else "  [CHECK ASPECT]")
        col2 = (80, 255, 140) if asp["ok"] else (60, 210, 255)
    else:
        line1 = f"Drag left mouse to select game client area  |  raw={fw}x{fh}"
        line2 = "Tip: Press [G] for auto-detect, [R] re-grab live frame, [Esc] quit"
        col2 = (180, 220, 255)
    line3 = "Arrows: move x/y | W/S/A/D or I/K/J/L: resize h/w | [/]: step | Enter: 1366x768 preview"
    cv2.putText(canvas, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col2, 1, cv2.LINE_AA)
    cv2.putText(canvas, line3, (14, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 200, 215), 1, cv2.LINE_AA)

    # 角落 4× 放大镜：拖拽时跟随鼠标，非拖拽且已有框时同时显示左上(TL)与右下(BR)角点
    loupes: List[np.ndarray] = []
    if dragging and cursor_raw is not None:
        loupes.append(render_loupe(raw_frame, cursor_raw[0], cursor_raw[1], radius=22, zoom=4, title="CURSOR"))
    elif rect is not None:
        rx, ry, rw, rh = rect
        loupes.append(render_loupe(raw_frame, rx, ry, radius=20, zoom=4, title="TL"))
        loupes.append(render_loupe(raw_frame, rx + rw - 1, ry + rh - 1, radius=20, zoom=4, title="BR"))
    elif cursor_raw is not None:
        loupes.append(render_loupe(raw_frame, cursor_raw[0], cursor_raw[1], radius=22, zoom=4, title="CURSOR"))

    # 贴在右上角纵向排布（若不够空间则自动跳过）
    pad = 8
    y_cur = pad
    for lp in loupes:
        lh, lw = lp.shape[:2]
        x_dst = dw - lw - pad
        if x_dst >= 0 and y_cur + lh <= dh - pad:
            canvas[y_cur : y_cur + lh, x_dst : x_dst + lw] = lp
            y_cur += lh + pad

    return canvas


def save_uvc_crop_to_config(
    config_path: str,
    rect: Tuple[int, int, int, int],
    *,
    disable_auto_crop: Optional[bool] = None,
) -> Dict[str, Any]:
    """原子更新 ``config.json`` 中 ``uvc.crop = [x, y, w, h]``（可选关闭 ``uvc.auto_crop``）。"""
    cfg = load_json_config(config_path)
    uvc = dict(cfg.get("uvc") or {})
    uvc["crop"] = [int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])]
    if disable_auto_crop is True:
        uvc["auto_crop"] = False
    elif disable_auto_crop is False:
        # 显式 False 表示保留原值不改
        pass
    cfg["uvc"] = uvc
    parent = os.path.dirname(os.path.abspath(config_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = config_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, config_path)
    return cfg


def apply_key_to_rect(
    key: int,
    rect: Tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    step: int = 1,
) -> Optional[Tuple[int, int, int, int]]:
    """把键盘按键映射为微调后的新矩形；非微调键返回 ``None``。"""
    s = max(1, int(step))
    low = key & 0xFF if key >= 0 else -1
    if key in KEY_UP_CODES:
        return adjust_rect(rect, dy=-s, frame_w=frame_w, frame_h=frame_h)
    if key in KEY_DOWN_CODES:
        return adjust_rect(rect, dy=s, frame_w=frame_w, frame_h=frame_h)
    if key in KEY_LEFT_CODES:
        return adjust_rect(rect, dx=-s, frame_w=frame_w, frame_h=frame_h)
    if key in KEY_RIGHT_CODES:
        return adjust_rect(rect, dx=s, frame_w=frame_w, frame_h=frame_h)
    if low in (ord("i"), ord("I"), ord("w"), ord("W")):
        return adjust_rect(rect, dh=-s, frame_w=frame_w, frame_h=frame_h)
    if low in (ord("k"), ord("K"), ord("s"), ord("S")):
        return adjust_rect(rect, dh=s, frame_w=frame_w, frame_h=frame_h)
    if low in (ord("j"), ord("J"), ord("a"), ord("A")):
        return adjust_rect(rect, dw=-s, frame_w=frame_w, frame_h=frame_h)
    if low in (ord("l"), ord("L"), ord("d"), ord("D")):
        return adjust_rect(rect, dw=s, frame_w=frame_w, frame_h=frame_h)
    return None


# ---------------------------------------------------------------------------
#  交互式 OpenCV 流程
# ---------------------------------------------------------------------------
def _grab_frozen_frame(src: UvcFrameSource, max_w: int, max_h: int) -> Optional[np.ndarray]:
    win = "UVC Live - Press [Space]/[S] to Freeze, [Esc] Quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    frozen: Optional[np.ndarray] = None
    try:
        while True:
            frame = src.read()
            if frame is None:
                blank = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Waiting for UVC signal...", (140, 185),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, blank)
            else:
                fh, fw = frame.shape[:2]
                sc = compute_display_scale(fw, fh, max_w=max_w, max_h=max_h)
                view = (cv2.resize(frame, (int(round(fw * sc)), int(round(fh * sc))),
                                   interpolation=cv2.INTER_AREA)
                        if sc < 0.999 else frame.copy())
                st = src.stats()
                hud = view.copy()
                cv2.rectangle(hud, (6, 6), (min(view.shape[1] - 6, 640), 42), (15, 18, 24), -1)
                cv2.addWeighted(hud, 0.75, view, 0.25, 0.0, view)
                cv2.putText(
                    view,
                    f"LIVE {fw}x{fh} ({st.get('capture_fps', 0):.1f} FPS) | [Space]/[S] Freeze  [Esc] Quit",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 160), 1, cv2.LINE_AA,
                )
                cv2.imshow(win, view)
            k = cv2.waitKeyEx(15)
            low = k & 0xFF if k >= 0 else -1
            if low in (27, ord("q"), ord("Q")):
                return None
            if low in (32, ord("s"), ord("S")) and frame is not None:
                frozen = frame.copy()
                return frozen
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass


def _confirm_1366_preview(
    raw_frame: np.ndarray,
    rect: Tuple[int, int, int, int],
    cfg: Dict[str, Any],
    max_w: int,
    max_h: int,
) -> bool:
    win = "1366x768 Alignment Preview - [Y/Enter] Confirm  [N/Esc] Back"
    preview = build_preview_1366(raw_frame, rect, cfg, target_size=(TARGET_W, TARGET_H))
    sc = compute_display_scale(preview.shape[1], preview.shape[0], max_w=max_w, max_h=max_h)
    shown = (
        cv2.resize(preview, (int(round(preview.shape[1] * sc)), int(round(preview.shape[0] * sc))),
                   interpolation=cv2.INTER_AREA)
        if sc < 0.999 else preview
    )
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(win, shown)
        while True:
            k = cv2.waitKeyEx(30)
            low = k & 0xFF if k >= 0 else -1
            if low in (ord("y"), ord("Y"), 13, 10):
                return True
            if low in (ord("n"), ord("N"), 27, ord("q"), ord("Q")):
                return False
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return False
    finally:
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass


def _edit_frozen_frame(
    raw_frame: np.ndarray,
    init_rect: Optional[Tuple[int, int, int, int]],
    cfg: Dict[str, Any],
    max_w: int,
    max_h: int,
) -> Tuple[str, Optional[Tuple[int, int, int, int]]]:
    """返回 ``("confirm", rect)`` / ``("regrab", rect)`` / ``("cancel", None)``。"""
    fh, fw = int(raw_frame.shape[0]), int(raw_frame.shape[1])
    scale = compute_display_scale(fw, fh, max_w=max_w, max_h=max_h)
    steps = (1, 5, 10)
    step_idx = 0

    state: Dict[str, Any] = {
        "rect": adjust_rect(init_rect, frame_w=fw, frame_h=fh) if init_rect else None,
        "dragging": False,
        "drag_p0": None,
        "cursor_raw": None,
    }

    win = "Pick UVC Crop - Drag / Arrows / WASD(IJKL) / [Enter] Preview"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    def _on_mouse(event, x, y, _flags, _param):
        rx, ry = disp_to_raw(x, y, scale, fw, fh)
        state["cursor_raw"] = (rx, ry)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["drag_p0"] = (rx, ry)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"] and state["drag_p0"] is not None:
            r = normalize_drag_rect(state["drag_p0"], (rx, ry), fw, fh)
            if r is not None:
                state["rect"] = r
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            if state["drag_p0"] is not None:
                r = normalize_drag_rect(state["drag_p0"], (rx, ry), fw, fh)
                if r is not None:
                    state["rect"] = r
            state["drag_p0"] = None

    cv2.setMouseCallback(win, _on_mouse)
    try:
        while True:
            canvas = render_editor_canvas(
                raw_frame,
                state["rect"],
                scale,
                cursor_raw=state["cursor_raw"],
                step=steps[step_idx],
                dragging=state["dragging"],
            )
            cv2.imshow(win, canvas)
            k = cv2.waitKeyEx(20)
            if k < 0:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return ("cancel", None)
                continue
            low = k & 0xFF
            if low in (27, ord("q"), ord("Q")):
                return ("cancel", None)
            if low in (ord("r"), ord("R")):
                return ("regrab", state["rect"])
            if low == ord("["):
                step_idx = max(0, step_idx - 1)
                continue
            if low == ord("]"):
                step_idx = min(len(steps) - 1, step_idx + 1)
                continue
            if low in (ord("g"), ord("G")):
                det = detect_game_client_rect(raw_frame)
                if det is not None:
                    state["rect"] = adjust_rect(det, frame_w=fw, frame_h=fh)
                    print(f"[auto] detect_game_client_rect 命中：{state['rect']}")
                else:
                    print("[auto] detect_game_client_rect 未命中游戏客户区，请手动框选")
                continue
            if low in (13, 10):
                if state["rect"] is None:
                    print("[提示] 请先用鼠标拖拽框选游戏客户区（或按 G 自动预选）")
                    continue
                if _confirm_1366_preview(raw_frame, state["rect"], cfg, max_w, max_h):
                    return ("confirm", state["rect"])
                continue
            if state["rect"] is not None:
                updated = apply_key_to_rect(k, state["rect"], fw, fh, step=steps[step_idx])
                if updated is not None:
                    state["rect"] = updated
    finally:
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass


# ---------------------------------------------------------------------------
#  CLI 入口
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="UVC 采集卡游戏客户区交互式框选与 1366x768 对齐校验工具")
    ap.add_argument("--device", "--index", dest="device", type=int, default=None,
                    help="采集卡设备索引（默认取 config.json 中 uvc.device_index / device，缺省 0）")
    ap.add_argument("--width", type=int, default=0, help="采集卡请求宽度（默认取 config.uvc.width）")
    ap.add_argument("--height", type=int, default=0, help="采集卡请求高度（默认取 config.uvc.height）")
    ap.add_argument("--fps", type=int, default=0, help="采集卡请求帧率（默认取 config.uvc.fps）")
    ap.add_argument("--fourcc", default="", help="采集卡 FourCC（默认取 config.uvc.fourcc）")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="配置文件路径（默认仓库根目录 config.json）")
    ap.add_argument("--image", default="", help="可选：直接打开本地静态截图进行框选（不打开采集卡）")
    ap.add_argument("--max-display", default="1280x720", help="显示窗口最大尺寸 WxH（默认 1280x720）")
    ap.add_argument("--save", action="store_true", help="最终确认后直接将 uvc.crop 写入 config.json")
    ap.add_argument("--disable-auto-crop", action="store_true",
                    help="保存时同时将 config.json 中的 uvc.auto_crop 设为 false")
    return ap


def _parse_wh(text: str, default: Tuple[int, int] = (1280, 720)) -> Tuple[int, int]:
    try:
        parts = str(text).lower().replace("×", "x").replace(",", "x").split("x")
        if len(parts) == 2:
            w, h = int(parts[0].strip()), int(parts[1].strip())
            if w > 0 and h > 0:
                return (w, h)
    except Exception:
        pass
    return default


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_json_config(args.config)
    uopt = resolve_picker_uvc_cfg(args, cfg)
    max_w, max_h = _parse_wh(args.max_display, (1280, 720))

    raw_frame: Optional[np.ndarray] = None
    src: Optional[UvcFrameSource] = None
    init_rect = uopt["initial_crop"]
    final_rect: Optional[Tuple[int, int, int, int]] = None

    try:
        if args.image:
            raw_frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw_frame is None or raw_frame.size == 0:
                print(f"[失败] 无法读取图像：{args.image}")
                return 2
            print(f"[图像] 已载入 {args.image} ({raw_frame.shape[1]}x{raw_frame.shape[0]})")
            action, final_rect = _edit_frozen_frame(raw_frame, init_rect, cfg, max_w, max_h)
            if action != "confirm" or final_rect is None:
                print("[取消] 未确认裁剪框，退出。")
                return 1
        else:
            if uopt["device_name"]:
                print(f"[uvc] 配置设备名={uopt['device_name']}，按索引 device={uopt['device_index']} 打开")
            src = UvcFrameSource(
                device_index=uopt["device_index"],
                width=uopt["width"],
                height=uopt["height"],
                fps=uopt["fps"],
                fourcc=uopt["fourcc"],
                buffersize=uopt["buffersize"],
                crop=None,
                output_size=None,
                auto_crop=False,
                reconnect_sec=0.5,
                log=print,
            ).start()
            first = src.read_wait(5.0)
            if first is None:
                print(f"[失败] 无法打开采集卡 device={uopt['device_index']}（{src.last_error}）")
                print("[提示] 请关闭 OBS / 相机等占用采集卡的程序，或用 --device 更换索引。")
                return 2
            print(f"[uvc] 已连接 device={uopt['device_index']} 原始画面={first.shape[1]}x{first.shape[0]} "
                  f"（按 Space/S 定格进入框选）")
            cur_rect = init_rect
            while True:
                frozen = _grab_frozen_frame(src, max_w, max_h)
                if frozen is None:
                    print("[取消] 用户退出。")
                    return 1
                action, res_rect = _edit_frozen_frame(frozen, cur_rect, cfg, max_w, max_h)
                if action == "regrab":
                    cur_rect = res_rect
                    continue
                if action == "confirm" and res_rect is not None:
                    final_rect = res_rect
                    break
                print("[取消] 未确认裁剪框，退出。")
                return 1
    finally:
        if src is not None:
            try:
                src.close()
            except Exception:
                pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    if final_rect is None:
        return 1

    x, y, w, h = final_rect
    asp = format_aspect_status(w, h)
    web_str = f"{x},{y},{w},{h}"
    json_str = f"[{x}, {y}, {w}, {h}]"
    print("\n" + "=" * 64)
    print("  UVC 客户区裁剪结果")
    print("=" * 64)
    print(f"  网页粘贴格式 : {web_str}")
    print(f"  JSON 格式   : {json_str}")
    print(f"  宽高比校验   : {asp['text']}")
    print("=" * 64)

    want_save = bool(args.save)
    disable_auto: Optional[bool] = True if args.disable_auto_crop else None
    is_tty = bool(sys.stdin and sys.stdin.isatty())

    if not want_save and is_tty:
        try:
            ans = input(f"是否将 uvc.crop = {json_str} 写入 {args.config}？[y/N] ").strip().lower()
            want_save = ans in ("y", "yes")
        except EOFError:
            want_save = False

    if want_save:
        if disable_auto is None and uopt["auto_crop"] and is_tty:
            try:
                ans2 = input(
                    "当前 config.json 中 uvc.auto_crop=true（开启时会忽略手动 crop），"
                    "是否同时设为 false？[Y/n] "
                ).strip().lower()
                disable_auto = ans2 not in ("n", "no")
            except EOFError:
                disable_auto = False
        save_uvc_crop_to_config(args.config, final_rect, disable_auto_crop=disable_auto)
        print(f"[已保存] {args.config}: uvc.crop = {json_str}"
              + ("，uvc.auto_crop = false" if disable_auto is True else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
