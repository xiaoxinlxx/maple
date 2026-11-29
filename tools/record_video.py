"""record_video.py - 把游戏客户区录成 mp4（供 MCP evaluate_video 做零标注评估）

用法：
  .venv\\Scripts\\python.exe tools\\record_video.py --seconds 25 --fps 15 --tag forest4
输出：datasets/videos/<tag>_<时间戳>.mp4
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "videos"))
    args = ap.parse_args()

    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口")
        return 2
    rect = wm.get_client_rect()
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=int(args.fps * 2))
    first = cap.capture_frame()
    if first is None:
        print("[失败] 抓不到画面")
        return 2
    h, w = first.shape[:2]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.tag}_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    if not vw.isOpened():
        print("[失败] VideoWriter 打不开")
        return 2

    print(f"[录制] {path}  {w}x{h} @ {args.fps}fps  时长 {args.seconds}s  窗口 {rect}")
    t0 = time.perf_counter()
    n = 0
    interval = 1.0 / args.fps
    next_t = t0
    while time.perf_counter() - t0 < args.seconds:
        frame = cap.capture_frame()
        if frame is not None:
            vw.write(frame)
            n += 1
        next_t += interval
        sleep = next_t - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
    vw.release()
    cap.release()
    dur = time.perf_counter() - t0
    print(f"[完成] {n} 帧 / {dur:.1f}s (实际 {n / dur:.1f}fps) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
