"""measure_jump.py - 实测跳跃物理参数（对照所有者给的参考值）

测三件事：
  1. 站立跳高度（世界 y 变化 / 屏幕锚点 y 变化）
  2. 跑跳水平跨度（起跳瞬间 → 落地瞬间的世界 x 差）
  3. 滞空时间

参考值（所有者提供，2026-11-29）：
  单跳高度 75~85px（保守 60~70）
  平地跑跳水平跨度 120~150px（140% 满速 160~190）
  斜上跳高台（抬高 50~65px）水平缩到 60~90px
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.hero_locator import HeroLocator
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--map", type=int, default=104040000)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    tracker = MinimapTracker()
    hero = HeroLocator(os.path.join(ROOT, "assets", "templates"))

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)

    def world():
        f = cap.capture_frame()
        res = tracker.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None, None
        bx, by, bw, bh = box
        d = find_player_dot(f[by:by + bh, bx:bx + bw])
        if d is None:
            return None, None
        r = mmloc.locate_from_dot(f, box, d)
        if r is None or not r.matched:
            return None, None
        return float(r.world_x), float(r.world_y)

    def anchor_y():
        a = hero.find(cap.capture_frame())
        return a.anchor[1] if a.matched else None

    try:
        print("=== 1) 站立跳高度 ===")
        for i in range(args.trials):
            y0 = anchor_y()
            drv.key_down("space"); time.sleep(0.09); drv.key_up("space")
            lowest = y0
            t0 = time.time()
            while time.time() - t0 < 0.9:
                y = anchor_y()
                if y is not None and y < lowest:
                    lowest = y
                time.sleep(0.03)
            print(f"  站立跳 #{i+1}: 锚点 y {y0} -> {lowest}  高度≈{None if (y0 is None or lowest is None) else y0 - lowest}px")
            time.sleep(0.4)

        print("=== 2) 跑跳水平跨度 / 滞空 ===")
        for i in range(args.trials):
            # 先向左走一点留出助跑距离，再向右跑跳
            drv.key_down("left"); time.sleep(0.25); drv.key_up("left"); time.sleep(0.25)
            wx0, wy0 = world()
            drv.key_down("right")
            time.sleep(0.35)                       # 助跑
            wx1, wy1 = world()
            t_air = time.time()
            drv.key_down("space"); time.sleep(0.09); drv.key_up("space")
            # 等落地（world y 回到起跳高度 ±8 或超时）
            landed = False
            t0 = time.time()
            while time.time() - t0 < 1.2:
                wx, wy = world()
                if wx is not None and wy is not None and wy1 is not None and abs(wy - wy1) <= 8:
                    if time.time() - t_air > 0.25:
                        landed = True
                        break
                time.sleep(0.03)
            air = time.time() - t_air
            wx2, wy2 = world()
            drv.key_up("right"); time.sleep(0.25)
            span = None if (wx1 is None or wx2 is None) else wx2 - wx1
            print(f"  跑跳 #{i+1}: 起跳x={None if wx1 is None else round(wx1,1)} "
                  f"落地x={None if wx2 is None else round(wx2,1)} "
                  f"水平≈{None if span is None else round(span)}px  滞空≈{air:.3f}s "
                  f"落地={landed}")
            time.sleep(0.5)
    finally:
        drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
