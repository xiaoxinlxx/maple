"""check_keys.py - 键位核对工具：逐个按键发送，记录角色反应并留截图

用途：确认游戏内真实键位（跳跃 / 攻击 / 坐下 等），避免把"坐下"当成"跳跃"。

做法：对每个键
  1. 记录按键前的角色锚点 y；
  2. 发送一次按键（按住 120ms）；
  3. 随后 0.8s 内每 40ms 采样锚点 y，取最高点（跳跃会明显上移）；
  4. 存三张截图：before / peak / after，并打印 y 变化。

判读：
  - 锚点 y 明显减小（>25px）→ 跳跃类动作；
  - 锚点 y 基本不变、但角色姿态改变（看截图）→ 坐下/其它；
  - 无变化 → 该键在游戏里没用或需要条件。

用法：
  python tools/check_keys.py --keys space,alt,w,ctrl,v,z,x,c,1,2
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
from src.vision.hero_locator import HeroLocator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="space,alt,w,ctrl,v,z,x,c,1,2")
    ap.add_argument("--hold", type=float, default=0.12)
    ap.add_argument("--watch", type=float, default=0.9)
    args = ap.parse_args()

    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    hero = HeroLocator(os.path.join(ROOT, "assets", "templates"))
    out_dir = os.path.join(ROOT, "_probe", "keys")
    os.makedirs(out_dir, exist_ok=True)

    def shot(tag):
        f = cap.capture_frame()
        if f is None:
            return None, None
        a = hero.find(f)
        ok, b = cv2.imencode(".png", f)
        b.tofile(os.path.join(out_dir, f"{tag}.png"))
        return f, (a.anchor if a.matched else None)

    try:
        print(f"准备核对 {len(keys)} 个键：{keys}")
        for k in keys:
            drv.release_all_keys(); time.sleep(0.2)
            _f0, a0 = shot(f"before_{k}")
            y0 = a0[1] if a0 else None
            drv.key_down(k); time.sleep(args.hold); drv.key_up(k)
            best = y0
            t0 = time.time()
            while time.time() - t0 < args.watch:
                _f, a = shot(f"watch_{k}")
                if a and best is not None and a[1] < best:
                    best = a[1]
                time.sleep(0.04)
            _f1, a1 = shot(f"after_{k}")
            dy = None if (y0 is None or best is None) else y0 - best
            verdict = "?"
            if dy is None:
                verdict = "无法测量（角色未定位）"
            elif dy > 25:
                verdict = "跳跃类（明显上移）"
            elif dy > 8:
                verdict = "轻微上移（可能动作/受击）"
            else:
                verdict = "无位移（坐下/技能/无效，需看截图）"
            print(f"  键 {k:6s}: anchor_y {y0} → 最低 {best}  上移={dy}px  → {verdict}")
            time.sleep(0.4)
    finally:
        drv.release_all_keys(); cap.release(); drv.close()
    print("截图目录:", out_dir)


if __name__ == "__main__":
    main()
