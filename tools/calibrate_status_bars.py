"""血/蓝条 ROI 标定：支持实机截图与 USB HDMI 采集卡（--uvc）自动找出 HP（红）与 MP（蓝）条矩形。

为什么需要：`src/vision/status_bars.py` 的默认矩形是**测试客户端 1366×768** 的几何，
换到怀旧服后读出来是恒定伪值（D-140 因此挂起自动喝药）。ROI 必须按实际画面重标。

用法：
    # 1) 双机模式直接从 UVC 采集卡抓一帧 1366×768 还原画面标定（只读，不改配置）
    python tools/calibrate_status_bars.py --uvc
    # 2) 确认误差与坐标合理后一键写回 config.json（保留已有 exp_rect，不自动开启喝药）
    python tools/calibrate_status_bars.py --uvc --write
    # 3) 从已有截图文件标定（若是 1920×1080 采集卡整帧，可加 --auto-crop 自动框选还原）
    python tools/calibrate_status_bars.py --frame logs/_probe/shot.png
    python tools/calibrate_status_bars.py --frame logs/_probe/uvc_1080.png --auto-crop --write
    # 4) 没有截图/采集卡时，用合成条自检算法本身
    python tools/calibrate_status_bars.py --selftest

输出的矩形与 `BarsConfig` 完全一致：`[x, y, w, h]`（像素，客户端内坐标）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

cv2.setNumThreads(1)          # SKILL.md Step 1：视觉入口单线程

from src.vision.status_bars import (  # noqa: E402
    BarsConfig,
    HP_HSV_RANGES,
    MP_HSV_RANGES,
    read_bars,
)

HP_RANGES = HP_HSV_RANGES
MP_RANGES = MP_HSV_RANGES
# 宽松掩码：备用空轨道探测
HP_LOOSE = (((0, 60, 35), (14, 255, 255)), ((166, 60, 35), (180, 255, 255)))
MP_LOOSE = (((92, 60, 35), (140, 255, 255)),)


def _mask(hsv: np.ndarray, ranges) -> np.ndarray:
    out = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        out = m if out is None else cv2.bitwise_or(out, m)
    return out if out is not None else np.zeros(hsv.shape[:2], np.uint8)


def _best_bar(mask: np.ndarray, min_w: int = 32, min_h: int = 8,
              max_h: int = 26) -> list:
    """列出所有"像条"的填充段（横向长条、高度在 8~26 之间），按 x 升序。"""
    kernel = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w < min_w or not (min_h <= h <= max_h):
            continue
        if w / float(max(1, h)) < 2.5:          # 血/蓝条必然横向长条
            continue
        out.append((x, y, w, h, area))
    return sorted(out)


def _extend_to_track(
    band: np.ndarray,
    filled: tuple,
    *,
    own_mask: Optional[np.ndarray] = None,
    other_mask: Optional[np.ndarray] = None,
    min_x: int = 0,
    max_x: Optional[int] = None,
    max_left_extend: int = 4,
) -> tuple:
    """把"填充段"向左右扩到整条轨道。

    针对怀旧服 + UVC MJPG 的实测修正（C-362）：
      1. 有效列 = 至少 65% 行是非深色 HUD 底（min_ch > 70 或本条色）且不踩入对方颜色掩码；
      2. 血/蓝条恒从左向右填充，向左至多外扩 `max_left_extend`（默认 4px 含左内边框），
         防止单条模式向左越界吞进另一条空槽；
      3. 配对紧邻时由 `min_x` / `max_x` 硬锁在分隔缝 `seam_x` 两侧，防止 MJPG 模糊 1px
         黑线导致 HP 与 MP 跨缝重叠。
    """
    x, y, w, h = filled[:4]
    width_total = band.shape[1]
    y0, y1 = max(0, y), min(band.shape[0], y + h)
    sub = band[y0:y1]
    bright = sub.min(axis=2) > 70
    if own_mask is not None:
        bright = bright | (own_mask[y0:y1] > 0)
    col_ok = bright.mean(axis=0) >= 0.65
    if other_mask is not None:
        other_ratio = (other_mask[y0:y1] > 0).mean(axis=0)
        col_ok = col_ok & (other_ratio < 0.20)

    lo_bound = max(0, min(int(min_x), x), x - max(0, int(max_left_extend)))
    hi_limit = width_total - 1 if max_x is None else min(width_total - 1, max(int(max_x), x + w - 1))

    left = x
    while left - 1 >= lo_bound and bool(col_ok[left - 1]):
        left -= 1
    right = x + w - 1
    while right + 1 <= hi_limit and bool(col_ok[right + 1]):
        right += 1
    return (left, y, right - left + 1, h)


def _find_adjacent_seam(
    band: np.ndarray,
    hp_fill: tuple,
    mp_fill: tuple,
) -> Optional[int]:
    """当 HP 与 MP 紧邻且之间被 MJPG 模糊成连续亮桥时，定位 1px 分隔缝列 `seam_x`。"""
    hp_right = hp_fill[0] + hp_fill[2] - 1
    mp_left = mp_fill[0]
    if mp_left <= hp_right + 1:
        return None
    y0 = max(0, min(hp_fill[1], mp_fill[1]))
    y1 = min(band.shape[0], max(hp_fill[1] + hp_fill[3], mp_fill[1] + mp_fill[3]))
    if y1 <= y0:
        return None
    bridge = (band[y0:y1, hp_right + 1:mp_left].min(axis=2) > 70).mean(axis=0) >= 0.65
    # 若中间原本就有明确深底空隙（如合成条/有间距布局），无需强行找紧邻分隔缝
    if not bool(np.all(bridge)):
        return None
    s_a = max(hp_right + 1, mp_left - 8)
    s_b = mp_left - 1
    if s_b < s_a:
        return None
    col_mean = band[y0:y1, s_a:s_b + 1].mean(axis=(0, 2))
    return s_a + int(np.argmin(col_mean))


def detect_bars(frame: np.ndarray, bottom_ratio: float = 0.80) -> dict:
    """在底部带里找 HP/MP 条；返回 {hp_rect, mp_rect}（找不到的为 None）。

    步骤：HSV 掩码找填充段 → 找「同一行带、MP 在 HP 右侧、0 <= gap <= 220」
    的红/蓝配对（同时支持怀旧服紧邻满条 gap=2~8px 与有空隙布局）→ 必要时锁定
    MJPG 模糊分隔缝 → 各自扩到整条轨道。
    """
    h = frame.shape[0]
    y0 = int(h * bottom_ratio)
    band = frame[y0:, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hp_mask = _mask(hsv, HP_RANGES)
    mp_mask = _mask(hsv, MP_RANGES)
    hp_runs = _best_bar(hp_mask, max_h=22)
    mp_runs = _best_bar(mp_mask, max_h=22)
    out: Dict[str, Any] = {
        "hp_rect": None,
        "mp_rect": None,
        "hp_filled": None,
        "mp_filled": None,
        "warnings": [],
    }

    best = None
    for hp in hp_runs:
        for mp in mp_runs:
            if abs(hp[1] - mp[1]) > 4:
                continue
            gap = mp[0] - (hp[0] + hp[2])
            if not (0 <= gap <= 220) or mp[0] <= hp[0]:
                continue
            if abs(hp[3] - mp[3]) > 4:
                continue
            score = hp[4] + mp[4] - abs(hp[1] - mp[1]) * 60 - abs(hp[3] - mp[3]) * 60
            if best is None or score > best[0]:
                best = (score, hp, mp)

    paired = best is not None
    if paired:
        hp_fill, mp_fill = best[1], best[2]
    else:
        hp_fill = hp_runs[0] if hp_runs else None
        mp_fill = mp_runs[0] if mp_runs else None
        if hp_fill is not None or mp_fill is not None:
            out["warnings"].append("没找到同一行带的红/蓝配对，单条结果需人工确认")

    hp_max_x: Optional[int] = None
    mp_min_x: int = 0
    if paired and hp_fill is not None and mp_fill is not None:
        seam_x = _find_adjacent_seam(band, hp_fill, mp_fill)
        if seam_x is not None:
            hp_max_x = max(hp_fill[0] + hp_fill[2] - 1, seam_x - 1)
            mp_min_x = min(mp_fill[0], seam_x + 1)

    configs = (
        ("hp", hp_fill, hp_mask, mp_mask, 0, hp_max_x),
        ("mp", mp_fill, mp_mask, hp_mask, mp_min_x, None),
    )
    for key, fill, own_mask, other_mask, min_x, max_x in configs:
        if fill is None:
            out["warnings"].append(f"{key} 未找到填充段")
            continue
        track = _extend_to_track(
            band,
            fill,
            own_mask=own_mask,
            other_mask=other_mask,
            min_x=min_x,
            max_x=max_x,
            max_left_extend=4,
        )
        out[key + "_filled"] = [fill[0], fill[1] + y0, fill[2], fill[3]]
        out[key + "_rect"] = [track[0], track[1] + y0, track[2], track[3]]
        if track[2] < fill[2] * 1.05:
            out["warnings"].append(
                f"{key} 轨道与填充段接近同宽（{track[2]}px），"
                f"截图时可能接近满/空，轨道右边界建议结合数字复核"
            )
    return out


def _load(path: str) -> Optional[np.ndarray]:
    if not os.path.isfile(path):
        return None
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _save_png(path: str, frame: np.ndarray) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{path}")
    buf.tofile(path)


def _load_config(config_path: Optional[str] = None) -> dict:
    path = config_path or os.path.join(ROOT, "config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def _apply_auto_crop_1366(frame: np.ndarray, output_size: Tuple[int, int] = (1366, 768)) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """用首帧框选器把采集卡整帧裁剪并缩放到标准客户区尺寸（默认 1366×768）。"""
    from src.net.frame_source import detect_game_client_rect

    rect = detect_game_client_rect(frame)
    work = frame
    if rect is not None:
        rx, ry, rw, rh = rect
        work = np.ascontiguousarray(frame[ry:ry + rh, rx:rx + rw])
    tw, th = int(output_size[0]), int(output_size[1])
    if (work.shape[1], work.shape[0]) != (tw, th):
        work = cv2.resize(work, (tw, th), interpolation=cv2.INTER_LINEAR)
    return work, rect


def grab_uvc_frame(
    cfg: Optional[dict] = None,
    *,
    device_index: Optional[int] = None,
    size: str = "",
    fps: int = 0,
    fourcc: str = "",
    crop: Optional[str] = None,
    auto_crop: Optional[bool] = None,
    output_size: Optional[Tuple[int, int]] = None,
    timeout_sec: float = 6.0,
    open_fn: Optional[Callable[[int, int], Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """直接从 UVC 采集卡抓一帧并按 `config.uvc` / CLI 还原客户区（退出保证 release）。"""
    from src.net.frame_source import UvcFrameSource, parse_crop, parse_output_size

    cfg = cfg or {}
    uvc_cfg = dict(cfg.get("uvc") or {})
    idx = int(uvc_cfg.get("device_index", 0) if device_index is None else device_index)

    size_text = str(size or "").strip()
    if size_text:
        wh = parse_output_size(size_text)
        if wh is None:
            raise ValueError(f"--uvc-size 格式错误：{size_text!r}")
        width, height = wh
    else:
        width = int(uvc_cfg.get("width", 1920) or 1920)
        height = int(uvc_cfg.get("height", 1080) or 1080)

    fps_val = int(fps) if int(fps or 0) > 0 else int(uvc_cfg.get("fps", 60) or 60)
    fourcc_val = (str(fourcc or "").strip() or str(uvc_cfg.get("fourcc") or "MJPG")).strip().upper()

    if crop is not None and str(crop).strip():
        c_str = str(crop).strip().lower()
        if c_str == "auto":
            crop_val = None
            auto_val = True if auto_crop is None else bool(auto_crop)
        else:
            crop_val = parse_crop(crop)
            auto_val = False if auto_crop is None else bool(auto_crop)
    else:
        raw_crop = uvc_cfg.get("crop")
        if isinstance(raw_crop, str) and raw_crop.strip().lower() == "auto":
            crop_val = None
            auto_val = True if auto_crop is None else bool(auto_crop)
        else:
            crop_val = parse_crop(raw_crop)
            auto_val = bool(uvc_cfg.get("auto_crop", False)) if auto_crop is None else bool(auto_crop)

    out_sz = output_size
    if out_sz is None:
        out_sz = parse_output_size(uvc_cfg.get("output_size")) or parse_output_size(cfg.get("client_size")) or (1366, 768)

    src = UvcFrameSource(
        device_index=idx,
        width=width,
        height=height,
        fps=fps_val,
        fourcc=fourcc_val,
        crop=crop_val,
        output_size=out_sz,
        auto_crop=auto_val,
        buffersize=int(uvc_cfg.get("buffersize", 1) if uvc_cfg.get("buffersize") is not None else 1),
        reconnect_sec=float(uvc_cfg.get("reconnect_sec", 1.0) or 1.0),
        stale_sec=float(uvc_cfg.get("stale_sec", 1.0) or 1.0),
        open_fn=open_fn,
        log=lambda _msg: None,
    )
    src.start()
    try:
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        cand = src.read_wait(timeout=max(0.5, deadline - time.monotonic()))
        frame = cand
        while frame is not None and float(frame.mean()) < 5.0 and time.monotonic() < deadline:
            time.sleep(0.02)
            nxt = src.read()
            if nxt is not None:
                frame = nxt
        if frame is None:
            raise RuntimeError(
                f"UVC 未收到画面（device={idx}, {width}x{height}@{fps_val}, err={src.last_error}）"
            )
        meta = {
            "device_index": idx,
            "raw_size": (width, height),
            "fps": fps_val,
            "fourcc": fourcc_val,
            "auto_crop": auto_val,
            "crop": src.crop,
            "output_size": out_sz,
            "frames": src.frames,
        }
        return np.ascontiguousarray(frame), meta
    finally:
        src.close()


def write_status_bars_config(
    config_path: str,
    got: Dict[str, Any],
    *,
    frame_shape: Tuple[int, ...],
    source_label: str,
) -> dict:
    """原子合并写回 `config.json: status_bars`，保留既有 `exp_rect` 等字段且不改动喝药开关。"""
    with open(config_path, encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    existing = dict(cfg.get("status_bars") or {})
    base = BarsConfig.from_dict(existing)
    bars = dict(existing)
    bars["hp_rect"] = got.get("hp_rect") or list(base.hp_rect)
    bars["mp_rect"] = got.get("mp_rect") or list(base.mp_rect)
    bars["fill_threshold"] = float(existing.get("fill_threshold", base.fill_threshold))
    if len(frame_shape) >= 2:
        bars["frame_w"] = int(frame_shape[1])
        bars["frame_h"] = int(frame_shape[0])
    bars["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    bars["calibrated_from"] = source_label
    if base.exp_rect is not None and "exp_rect" not in bars:
        bars["exp_rect"] = list(base.exp_rect)

    cfg["status_bars"] = bars
    tmp = config_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, config_path)
    return bars


def _draw_synthetic(
    size,
    hp_rect,
    mp_rect,
    hp_fill=0.72,
    mp_fill=0.45,
    *,
    adjacent_bevel: bool = False,
    jpeg_quality: Optional[int] = None,
    hp_label: str = "",
    mp_label: str = "",
):
    """造一张带已知血/蓝条的帧（含亮灰空轨道 + 可选紧邻分隔缝/白字黑边/MJPG 压缩）。"""
    w, h = size
    frame = np.full((h, w, 3), 40, np.uint8)
    if adjacent_bevel:
        x0 = min(hp_rect[0], mp_rect[0]) - 2
        y0 = min(hp_rect[1], mp_rect[1]) - 2
        x1 = max(hp_rect[0] + hp_rect[2], mp_rect[0] + mp_rect[2]) + 2
        y1 = max(hp_rect[1] + hp_rect[3], mp_rect[1] + mp_rect[3]) + 2
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 0), -1)

    for rect, fill, fill_bgr, label in (
        (hp_rect, hp_fill, (40, 40, 220), hp_label),
        (mp_rect, mp_fill, (220, 120, 30), mp_label),
    ):
        x, y, bw, bh = rect
        if not adjacent_bevel:
            cv2.rectangle(frame, (x - 2, y - 2), (x + bw + 2, y + bh + 2), (12, 12, 12), -1)
        cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), (175, 175, 175), -1)
        if adjacent_bevel:
            cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), (225, 225, 225), 1)
        fw = max(0, int(round(bw * fill)))
        if fw > 0:
            cv2.rectangle(frame, (x + 1, y + 1), (x + fw - 1, y + bh - 2), fill_bgr, -1)
        if label:
            org = (x + 28, y + bh - 4)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    if jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if ok:
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return frame


def _run_selftest() -> int:
    size = (1366, 768)
    cases = [
        ("标准间隙条", {"hp_rect": [300, 700, 180, 14], "mp_rect": [520, 700, 180, 14]}, 0.72, 0.45, False, None, "", ""),
        ("怀旧服紧邻+MJPG+数字", {"hp_rect": [465, 747, 167, 16], "mp_rect": [633, 747, 167, 16]}, 0.96, 0.95, True, 75, "[2580/2692]", "[1695/1785]"),
    ]
    ok_all = True
    for title, known, hp_gt, mp_gt, adj, jpg_q, hp_lbl, mp_lbl in cases:
        frame = _draw_synthetic(
            size, known["hp_rect"], known["mp_rect"],
            hp_fill=hp_gt, mp_fill=mp_gt,
            adjacent_bevel=adj, jpeg_quality=jpg_q,
            hp_label=hp_lbl, mp_label=mp_lbl,
        )
        got = detect_bars(frame, 0.80)
        ok = True
        for key in ("hp_rect", "mp_rect"):
            g, k = got[key], known[key]
            same = (
                g is not None
                and all(abs(a - b) <= 2 for a, b in zip(g[:2], k[:2]))
                and abs(g[2] - k[2]) <= 4
                and abs(g[3] - k[3]) <= 2
            )
            print(f"[自检:{title}] {key}: 期望 {k} → 实测 {g}  {'OK' if same else '不一致'}")
            ok = ok and same
        if got["hp_rect"] and got["mp_rect"]:
            overlap = got["hp_rect"][0] + got["hp_rect"][2] - got["mp_rect"][0]
            if overlap > 1:
                print(f"[自检:{title}] 失败：HP 与 MP 重叠 {overlap}px")
                ok = False
        hp, mp = read_bars(
            frame,
            BarsConfig(
                hp_rect=tuple(got["hp_rect"] or known["hp_rect"]),
                mp_rect=tuple(got["mp_rect"] or known["mp_rect"]),
            ),
        )
        print(f"[自检:{title}] read_bars: hp={hp}（目标 {hp_gt:.2f}） mp={mp}（目标 {mp_gt:.2f}）")
        ok = (
            ok
            and hp is not None and abs(hp - hp_gt) <= 0.04
            and mp is not None and abs(mp - mp_gt) <= 0.04
        )
        ok_all = ok_all and ok
    print("结论:", "算法自检通过" if ok_all else "算法自检失败")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="血/蓝条 ROI 标定（支持 --uvc 采集卡与 --frame 截图）")
    ap.add_argument("--frame", default="", help="实机截图路径（PNG/JPG）")
    ap.add_argument("--auto-crop", action="store_true",
                    help="对 --frame 输入的 1920x1080 采集卡画面先做首帧框选并缩放到 1366x768")
    ap.add_argument("--uvc", action="store_true", help="直接从 config.uvc 指定的 USB HDMI 采集卡抓取一帧并标定")
    ap.add_argument("--uvc-index", type=int, default=None, help="覆盖 config.uvc.device_index")
    ap.add_argument("--uvc-size", default="", help="覆盖采集卡输入分辨率（如 1920x1080）")
    ap.add_argument("--uvc-fps", type=int, default=0, help="覆盖采集卡帧率（默认取 config.uvc.fps）")
    ap.add_argument("--uvc-fourcc", default="", help="覆盖采集卡 FourCC（如 MJPG）")
    ap.add_argument("--capture-crop", default=None, help="覆盖客户区裁剪 x,y,w,h 或 auto")
    ap.add_argument("--no-auto-crop", action="store_true", help="UVC 抓帧禁用首帧自动框选（改用 --capture-crop 或 config.uvc.crop）")
    ap.add_argument("--uvc-timeout", type=float, default=6.0, help="等待 UVC 首帧超时（秒，默认 6.0）")
    ap.add_argument("--save-frame", default="", help="可选：把本次用于标定的 1366x768 还原帧保存为 PNG")
    ap.add_argument("--bottom-ratio", type=float, default=0.80, help="只搜底部多少比例（默认 0.80）")
    ap.add_argument("--write", action="store_true", help="确认无误后写回 config.json 的 status_bars")
    ap.add_argument("--selftest", action="store_true", help="合成条自检（不需要截图/采集卡）")
    args = ap.parse_args()

    if args.selftest:
        return _run_selftest()

    config_path = os.path.join(ROOT, "config.json")
    cfg = _load_config(config_path)

    if args.uvc:
        try:
            auto_opt: Optional[bool] = False if args.no_auto_crop else None
            frame, meta = grab_uvc_frame(
                cfg,
                device_index=args.uvc_index,
                size=args.uvc_size,
                fps=args.uvc_fps,
                fourcc=args.uvc_fourcc,
                crop=args.capture_crop,
                auto_crop=auto_opt,
                timeout_sec=args.uvc_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[失败] UVC 抓帧失败：{exc}")
            return 2
        source_label = f"uvc(dev={meta['device_index']}, crop={meta['crop']})"
        print(
            f"[输入] UVC dev={meta['device_index']} {meta['raw_size'][0]}x{meta['raw_size'][1]}@{meta['fps']}"
            f"({meta['fourcc']}) auto_crop={meta['auto_crop']} crop={meta['crop']} → {frame.shape[1]}x{frame.shape[0]}"
        )
    else:
        if not args.frame:
            print("[失败] 需要 --uvc、--frame <截图> 或 --selftest")
            return 2
        frame = _load(args.frame)
        if frame is None:
            print(f"[失败] 读不到截图：{args.frame}")
            return 2
        if args.auto_crop:
            from src.net.frame_source import parse_output_size
            out_sz = parse_output_size((cfg.get("uvc") or {}).get("output_size")) or parse_output_size(cfg.get("client_size")) or (1366, 768)
            frame, auto_rect = _apply_auto_crop_1366(frame, out_sz)
            print(f"[输入] {args.frame}  auto_crop={auto_rect} → {frame.shape[1]}x{frame.shape[0]}")
        else:
            print(f"[输入] {args.frame}  {frame.shape[1]}x{frame.shape[0]}")
        source_label = os.path.basename(args.frame)

    if args.save_frame:
        _save_png(args.save_frame, frame)
        print(f"[保存] 标定帧已写入 {args.save_frame}")

    got = detect_bars(frame, args.bottom_ratio)
    print(f"[检测] hp_rect={got['hp_rect']}  mp_rect={got['mp_rect']}")
    for wmsg in got.get("warnings") or []:
        print(f"[提示] {wmsg}")

    if got["hp_rect"] and got["mp_rect"]:
        base_cfg = BarsConfig.from_dict(cfg.get("status_bars"))
        test_cfg = BarsConfig(
            hp_rect=tuple(got["hp_rect"]),
            mp_rect=tuple(got["mp_rect"]),
            exp_rect=base_cfg.exp_rect,
            fill_threshold=base_cfg.fill_threshold,
        )
        t0 = time.perf_counter()
        hp_v, mp_v, exp_v = read_bars(frame, test_cfg, with_exp=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hp_s = f"{hp_v * 100:.1f}%" if hp_v is not None else "None"
        mp_s = f"{mp_v * 100:.1f}%" if mp_v is not None else "None"
        exp_s = f"{exp_v * 100:.1f}%" if exp_v is not None else "None"
        print(f"[复算] HP={hp_s}  MP={mp_s}  EXP={exp_s}  耗时={dt_ms:.2f}ms")

    if not got["hp_rect"] or not got["mp_rect"]:
        print("[警告] 有一条没找到：可能是画面里血/蓝条被遮挡、未对齐 1366x768 客户区，或客户端处于黑屏/选角界面。")

    if not args.write:
        print("\n[只读] 请对照游戏画面数值确认误差 <= 2% 后，再加 --write 写回 config.json")
        return 0 if (got["hp_rect"] and got["mp_rect"]) else 1

    if not got["hp_rect"] or not got["mp_rect"]:
        print("[拒绝写入] 未同时检测到 HP 与 MP 矩形，跳过写回 config.json")
        return 1

    bars = write_status_bars_config(
        config_path,
        got,
        frame_shape=frame.shape,
        source_label=source_label,
    )
    potions_enabled = bool(((cfg.get("grind") or {}).get("potions") or {}).get("enabled", False))
    print(f"[写入] config.json status_bars = {bars}")
    print(
        f"[安全门控] grind.potions.enabled 当前为 {str(potions_enabled).lower()}；"
        "请先带 --dry-run --preview 实测确认 HP/MP 读数误差稳定 <= 2% 后，再手动开启自动喝药。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
