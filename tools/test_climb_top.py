"""test_climb_top.py - 从底层一路爬到最上层（连爬测试）

循环：
  1. 找头顶上方的绳索列（`rope_vision`，只搜锚点上方）；
  2. 对齐到角色锚点 → 预按 UP + 跳（或跑跳）；
  3. 按住 UP 一路爬，直到锚点 y 不再下降（到顶或卡住）→ 轻点方向踏到平台；
  4. 记录每段起止高度 + 截图，最多 N 段。

用法：
  python tools/test_climb_top.py --max-hops 6
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.player_locator import PlayerLocator
from src.engine.rope_climber import RopeClimber


def save(cap, name):
    f = cap.capture_frame()
    if f is None:
        return
    ok, b = cv2.imencode(".png", f)
    b.tofile(os.path.join(ROOT, "_probe", name + ".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hops", type=int, default=6)
    ap.add_argument("--climb-sec", type=float, default=6.0)
    args = ap.parse_args()

    wm = WindowManager()
    hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm)
    drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    loc = PlayerLocator(os.path.join(ROOT, "assets", "templates"))
    rc = RopeClimber(drv, cap, loc, jump_key="space")

    try:
        start = rc.anchor()
        print(f"起点锚点: {start}")
        history = [start]
        for hop in range(1, args.max_hops + 1):
            _f, anchor, rope = rc._frame_anchor_rope()
            if rope is None:
                print(f"[跳 {hop}] 头顶没有检测到绳索，尝试跑跳找绳")
                if not rc.run_up_to_rope("right"):
                    print(f"[跳 {hop}] 跑跳也失败，结束")
                    break
            else:
                print(f"[跳 {hop}] 绳索列 x={rope.x}（底{rope.bottom_y} / 顶{rope.top_y}），角色 {anchor}")
                if not rc.align_to_rope():
                    print(f"[跳 {hop}] 对齐失败，结束")
                    break
                if not rc.grab():
                    print(f"[跳 {hop}] 抓绳失败，结束")
                    break
            save(cap, f"c{hop}_grabbed")

            # 一路向上爬，直到 y 不再变化
            t0 = time.time()
            last_y = rc.anchor()[1]
            stable = 0
            drv.key_down("up")
            try:
                while time.time() - t0 < args.climb_sec:
                    time.sleep(0.25)
                    a = rc.anchor()
                    if a is None:
                        continue
                    if last_y - a[1] < 3:
                        stable += 1
                    else:
                        stable = 0
                    last_y = a[1]
                    if stable >= 4:      # 1 秒没再上升 → 到顶/卡住
                        break
            finally:
                drv.key_up("up")
            time.sleep(0.3)
            # 到顶后踏出平台
            drv.key_down("right"); time.sleep(0.15); drv.key_up("right"); time.sleep(0.35)
            now = rc.anchor()
            history.append(now)
            print(f"[跳 {hop}] ↓ 到达 锚点 {now}（本段上升 {last_y - (now[1] if now else last_y)}px）")
            save(cap, f"c{hop}_top")

        print("轨迹:", history)
        if len(history) >= 2 and history[0] and history[-1]:
            print(f"总上升: {history[0][1] - history[-1][1]}px（屏幕像素，越大越高）")
    finally:
        drv.release_all_keys()
        cap.release()
        drv.close()


if __name__ == "__main__":
    main()
