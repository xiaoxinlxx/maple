"""test_rope4.py - 主视口绳索列对齐 + 抓绳实测

思路（粗导航靠地图坐标，精对齐靠主视口绳索列）：
  1. 屏幕上找到绳索列（`src/vision/rope_vision.py`，米黄色窄竖条）；
  2. 角色常驻屏幕中心（非地图边缘时），所以"绳索列 → 屏幕中心"就是走到绳下：
     绳索在中心左侧 → 按左；在右侧 → 按右；
  3. 绳索列与中心差 ≤ 6px 后：先试「原地按 UP」，再试「预按 UP + 跳」。

用法：
  python tools/test_rope4.py            # 最近一条绳
  python tools/test_rope4.py --jump     # 只测跳跃抓绳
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

from test_rope import Prober
from src.vision.rope_vision import find_rope_columns

CENTER_X = 683


def save(p, name):
    f = p.cap.capture_frame()
    if f is None:
        return
    ok, b = cv2.imencode(".png", f)
    b.tofile(os.path.join(ROOT, "_probe", name + ".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jump", action="store_true", help="只测跳跃抓绳")
    ap.add_argument("--tol", type=float, default=6.0)
    args = ap.parse_args()

    p = Prober()
    try:
        # ---- 先用粗定位走到绳子附近（视野内出现绳即可）----
        f = p.cap.capture_frame()
        cols = find_rope_columns(f, y1=60, y2=470)
        print("视野内绳索列:", [(c.x, round(c.score, 2), c.bottom_y) for c in cols[:5]])
        if not cols:
            print("当前视野没有绳索：先走到绳索附近（地图坐标粗导航），再跑本脚本")
            return 1

        # ---- 精对齐：让绳索列逼近屏幕中心 ----
        t0 = time.time()
        direction = None
        last_x = None
        for _ in range(160):
            if time.time() - t0 > 12.0:
                break
            f = p.cap.capture_frame()
            rope = None
            cols = find_rope_columns(f, y1=60, y2=470)
            if cols:
                rope = min(cols, key=lambda c: abs(c.x - (last_x or CENTER_X)))
            if rope is None:
                time.sleep(0.05)
                continue
            delta = rope.x - CENTER_X
            if abs(delta) <= args.tol:
                if direction:
                    p.drv.key_up(direction)
                    direction = None
                break
            # 绳索在左 → 往左走（镜头左移，绳索在屏幕上右移靠近中心）
            need = "left" if delta < 0 else "right"
            if direction != need:
                if direction:
                    p.drv.key_up(direction)
                p.drv.key_down(need)
                direction = need
            last_x = rope.x
            time.sleep(0.02)
        if direction:
            p.drv.key_up(direction)
        time.sleep(0.15)

        f = p.cap.capture_frame()
        cols = find_rope_columns(f, y1=60, y2=470)
        rope = min(cols, key=lambda c: abs(c.x - CENTER_X)) if cols else None
        print("对齐后绳索列:", None if rope is None else (rope.x, rope.top_y, rope.bottom_y),
              "偏差:", None if rope is None else rope.x - CENTER_X)
        save(p, "t4_aligned")

        # ---- 抓绳尝试 ----
        if not args.jump:
            before = p.sample()
            p.drv.key_down("up")
            time.sleep(0.9)
            p.drv.key_up("up")
            time.sleep(0.25)
            after = p.sample()
            print(f"① 原地+UP: ny {before[1]} -> {after[1]}  "
                  f"{'抓到了' if Prober._climbed(before, after) else '没抓到'}")

        before = p.sample()
        p.drv.key_down("up")
        time.sleep(0.25)          # 预按 UP（SKILL.md：提前按住，越过判定线瞬间吸附）
        p.drv.press_key("alt", 90)
        time.sleep(1.3)
        p.drv.key_up("up")
        time.sleep(0.3)
        after = p.sample()
        print(f"② 预按UP+跳: ny {before[1]} -> {after[1]}  "
              f"{'抓到了' if Prober._climbed(before, after) else '没抓到'}")
        save(p, "t4_after_jump")
    finally:
        p.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
