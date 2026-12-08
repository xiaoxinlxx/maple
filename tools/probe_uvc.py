"""probe_uvc.py —— USB HDMI 采集卡只读探测与客户区 crop 推荐工具（C-301 / Route 1）

用法：
  # 枚举 0~5 号采集卡并打印分辨率/帧率/建议 crop
  .venv\\Scripts\\python.exe tools\\probe_uvc.py

  # 单独测试指定索引并保存一帧预览图（确认黑边与客户区位置）
  .venv\\Scripts\\python.exe tools\\probe_uvc.py --index 0 --size 1920x1080 --fps 60 --save logs\\_probe\\uvc_probe.png

说明：
  - 只读 DirectShow（``UvcFrameSource``），零本地抓屏 API、零合成输入、``cv2.setNumThreads(1)``；
  - 运行前请关闭 OBS / 相机等占用采集卡的程序。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    cv2.setNumThreads(1)
except Exception:
    pass

from src.net.frame_source import UvcFrameSource  # noqa: E402


def suggest_crop(
    frame: Optional[np.ndarray],
    target_size: Optional[Tuple[int, int]] = None,
    black_thr: int = 12,
    min_active_ratio: float = 0.02,
) -> Optional[Tuple[int, int, int, int]]:
    """分析一帧 BGR 画面，检测四周黑边并给出建议 ``(x, y, w, h)``。

    规则：
      - 若画面已无明显黑边（内容覆盖宽高 ≥98%），且不等于黑屏 → 返回 ``None``（无需裁剪）；
      - 若检测到四周黑边 → 返回非黑区域最小外接矩形 ``(x, y, w, h)``；
      - 若指定 ``target_size=(tw, th)`` 且外接框与目标尺寸接近（差值 ≤8px），直接对齐目标宽高。
    """
    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim < 2:
        return None
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fw < 16 or fh < 16:
        return None
    gray = frame.max(axis=2) if frame.ndim == 3 else frame
    mask = gray > int(black_thr)
    row_active = mask.mean(axis=1) >= float(min_active_ratio)
    col_active = mask.mean(axis=0) >= float(min_active_ratio)
    ys = np.flatnonzero(row_active)
    xs = np.flatnonzero(col_active)
    if ys.size == 0 or xs.size == 0:
        return None
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    w, h = x1 - x0, y1 - y0
    if w >= int(fw * 0.98) and h >= int(fh * 0.98):
        return None
    if target_size is not None:
        tw, th = int(target_size[0]), int(target_size[1])
        if abs(w - tw) <= 8 and abs(h - th) <= 8 and x0 + tw <= fw and y0 + th <= fh:
            w, h = tw, th
    if w <= 0 or h <= 0:
        return None
    return (x0, y0, w, h)


def _save_png(path: str, img: np.ndarray) -> bool:
    """兼容 Windows 中文路径写 PNG（imencode + tofile）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def probe_device(
    index: int,
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    fourcc: str = "MJPG",
    seconds: float = 1.5,
    save_path: str = "",
) -> Optional[dict]:
    src = UvcFrameSource(
        device_index=int(index),
        width=int(width),
        height=int(height),
        fps=int(fps),
        fourcc=str(fourcc),
        buffersize=1,
        reconnect_sec=0.3,
        log=lambda *_: None,
    ).start()
    try:
        first = src.read_wait(2.5)
        if first is None:
            return None
        t0 = time.monotonic()
        while time.monotonic() - t0 < max(0.2, float(seconds)):
            time.sleep(0.05)
        latest = src.read()
        if latest is None:
            latest = first
        st = src.stats()
        crop = suggest_crop(latest, target_size=(1366, 768))
        saved = ""
        if save_path:
            if _save_png(save_path, latest):
                saved = save_path
        return {
            "index": int(index),
            "size": (int(latest.shape[1]), int(latest.shape[0])),
            "frames": int(st.get("frames", 0)),
            "capture_fps": float(st.get("capture_fps", 0.0)),
            "dropped": int(st.get("dropped", 0)),
            "suggest_crop": crop,
            "saved": saved,
        }
    finally:
        src.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="USB HDMI 采集卡只读探测与 crop 推荐")
    ap.add_argument("--index", type=int, default=None, help="只探测指定设备索引（默认扫描 0..5）")
    ap.add_argument("--max-index", type=int, default=5, help="枚举扫描最大索引（含，默认 5）")
    ap.add_argument("--size", default="1920x1080", help="请求分辨率 WxH（默认 1920x1080）")
    ap.add_argument("--fps", type=int, default=60, help="请求帧率（默认 60）")
    ap.add_argument("--fourcc", default="MJPG", help="请求 FourCC（默认 MJPG）")
    ap.add_argument("--seconds", type=float, default=1.5, help="每设备采样秒数（默认 1.5）")
    ap.add_argument("--save", default="", help="保存首帧 PNG 路径（如 logs/_probe/uvc_probe.png）")
    return ap


def main() -> int:
    from tools.run_grind import parse_uvc_size
    args = build_parser().parse_args()
    w, h = parse_uvc_size(args.size)
    indices = [args.index] if args.index is not None else list(range(0, max(0, int(args.max_index)) + 1))
    found = []
    for idx in indices:
        info = probe_device(
            idx, width=w, height=h, fps=args.fps, fourcc=args.fourcc,
            seconds=args.seconds, save_path=(args.save if args.index is not None else ""),
        )
        if info is None:
            print(f"[uvc] index={idx}: 无信号或打不开")
            continue
        found.append(info)
        cw, ch = info["size"]
        crop_s = (",".join(str(v) for v in info["suggest_crop"])
                  if info["suggest_crop"] else "无需裁剪")
        print(f"[uvc] index={idx}: 实测={cw}x{ch} fps≈{info['capture_fps']:.1f} "
              f"frames={info['frames']} 建议crop={crop_s}"
              + (f" 已保存={info['saved']}" if info["saved"] else ""))
        cmd = (f".venv\\Scripts\\python.exe tools\\run_grind.py --capture-source uvc "
               f"--uvc-index {idx} --uvc-size {w}x{h} --uvc-fps {args.fps} "
               f"--uvc-fourcc {args.fourcc} --dry-run --seconds 20 --preview")
        if info["suggest_crop"]:
            cmd += f" --capture-crop {crop_s}"
        print(f"      试跑命令: {cmd}")
    if not found:
        print("[uvc] 未发现可用采集卡（请确认已插入 USB 采集卡并关闭 OBS/相机）")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
