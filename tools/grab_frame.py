"""抓一张当前游戏客户区的静帧，落盘 PNG（QA/标定用，仅 tools/，不进生产链路）。

用途：标定 `status_bars` ROI、核对屏蔽区边界、跑 `verify_player_stack.py --frame`。
SKILL.md 的双机边界要求**生产代码**零本地抓屏；本文件是 tools/ 下的标定点工具，
与 `tools/beidou_mem_reader.py` 同类，不被 `src/`、`web/` 任何模块 import。

用法：
    python tools/grab_frame.py                       # 存到 logs/_probe/shot.png
    python tools/grab_frame.py --out logs/bars.png
    python tools/grab_frame.py --title 冒险岛怀旧服
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

cv2.setNumThreads(1)


def main() -> int:
    ap = argparse.ArgumentParser(description="抓一张游戏客户区静帧")
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "_probe", "shot.png"))
    ap.add_argument("--title", default="", help="窗口标题关键字（默认用 find_game_window）")
    args = ap.parse_args()

    from src.vision.capture import ScreenCapture, WindowManager

    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口（客户端没开？）")
        return 2
    rect = wm.get_client_rect()
    print(f"[窗口] hwnd={hwnd} 客户区={rect}")

    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=False, max_fps=30.0)
    frame = None
    for _ in range(30):
        frame = cap.capture_frame()
        if frame is not None and frame.size:
            break
    if frame is None:
        print("[失败] 抓不到画面（窗口可能最小化/被完全遮挡）——先把游戏窗口切到前台再试")
        return 2

    h, w = frame.shape[:2]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        print("[失败] PNG 编码失败")
        return 3
    buf.tofile(args.out)
    mean = float(frame.mean())
    print(f"[抓帧] {args.out}  {w}x{h} 均值亮度={mean:.1f}")
    if mean < 3.0:
        print("[警告] 画面几乎全黑，可能窗口未刷新或被遮挡；标定前先让游戏窗口可见")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
