"""record_frames.py - 采集游戏帧用于 YOLO 数据集 / 检测基线

用法：
    .venv\\Scripts\\python.exe tools\\record_frames.py --seconds 20 --fps 10 --tag fire
输出：
    datasets/frames/<tag>_<时间戳>/frame_00000.png ... + meta.json（含地图 id、客户区、时间戳）
注意：运行期间游戏窗口必须可见（不要最小化/被其它窗口完全覆盖）。
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

import cv2
import numpy as np

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "frames"))
    args = ap.parse_args()

    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口")
        return 2
    rect = wm.get_client_rect()
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=max(15, int(args.fps * 2)))
    first = cap.capture_frame()
    if first is None:
        print("[失败] 抓不到画面（窗口可能被遮挡或最小化）")
        return 2
    h, w = first.shape[:2]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"{args.tag}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    interval = 1.0 / max(0.5, args.fps)
    meta = {"tag": args.tag, "client": rect, "shape": [w, h], "fps": args.fps,
            "started_at": stamp, "frames": []}

    print(f"[录制] {out_dir}  目标 {args.seconds:.0f}s @ {args.fps}fps，客户区 {w}x{h}")
    t0 = time.perf_counter()
    n = 0
    next_t = t0
    while time.perf_counter() - t0 < args.seconds:
        frame = cap.capture_frame()
        dt = time.perf_counter() - t0
        if frame is None:
            time.sleep(interval)
            continue
        name = f"frame_{n:05d}.png"
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            buf.tofile(os.path.join(out_dir, name))
            meta["frames"].append({"file": name, "t": round(dt, 3)})
            n += 1
        next_t += interval
        sleep = next_t - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
    cap.release()

    meta["count"] = n
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[完成] 共 {n} 帧，平均 {n / max(0.001, time.perf_counter() - t0):.1f} fps -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
