"""calibrate_x.py - 小地图世界 X 的偏移标定（用绳索当已知地标）

原理（不依赖任何假设）：
  1. 选一条地图里已知世界 X 的绳索（如 绳索#1: world x = 675）；
  2. **用屏幕坐标**走过去，直到"绳索列"与"角色锚点"重合（|Δ| ≤ 4px）；
     此刻角色世界 X 必然等于该绳的世界 X（地标对齐）；
  3. 读小地图解出的世界 X → `offset = 绳世界X − 小地图世界X`；
  4. 把 offset 写进 config（`minimap_x_offset`），之后所有世界 X 都减掉它。

用法：
  python tools/calibrate_x.py --rope-x 675 --count 3
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.hero_locator import HeroLocator
from src.vision.rope_vision import find_rope_columns
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--rope-x", type=float, default=675.0, help="用作地标的绳索世界 X")
    ap.add_argument("--count", type=int, default=3)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    hero = HeroLocator(os.path.join(ROOT, "assets", "templates"))

    def frame_all():
        f = cap.capture_frame()
        if f is None:
            return None, None, None, None
        a = hero.find(f)
        anchor = a.anchor if a.matched else None
        cols = find_rope_columns(f, y1=40, y2=470)
        res = tracker.detect(f)
        box = getattr(res, "inner_box", None)
        wx = None
        if box:
            bx, by, bw, bh = box
            d = find_player_dot(f[by:by + bh, bx:bx + bw])
            if d is not None:
                r = mmloc.locate_from_dot(f, box, d)
                if r is not None and r.matched:
                    wx = float(r.world_x)
        return f, anchor, cols, wx

    try:
        offsets = []
        for i in range(1, args.count + 1):
            # 屏幕闭环：让绳索列对准角色锚点
            t0 = time.time()
            direction = None
            while time.time() - t0 < 12.0:
                _f, anchor, cols, _wx = frame_all()
                if anchor is None or not cols:
                    time.sleep(0.05)
                    continue
                rope = min(cols, key=lambda c: abs(c.x - anchor[0]))
                d = rope.x - anchor[0]
                if abs(d) <= 4:
                    if direction:
                        drv.key_up(direction)
                        direction = None
                    break
                need = "right" if d > 0 else "left"
                if direction != need:
                    if direction:
                        drv.key_up(direction)
                    drv.key_down(need)
                    direction = need
                time.sleep(0.02)
            if direction:
                drv.key_up(direction)
            time.sleep(0.25)
            _f, anchor, cols, wx = frame_all()
            if anchor is None or not cols or wx is None:
                print(f"  [{i}] 数据不全，跳过")
                continue
            rope = min(cols, key=lambda c: abs(c.x - anchor[0]))
            d = rope.x - anchor[0]
            off = args.rope_x - wx
            offsets.append(off)
            print(f"  [{i}] 绳列={rope.x} 锚点={anchor[0]} Δ={d:+.0f} | "
                  f"小地图 world_x={wx:.0f} → offset={off:+.0f}")
            time.sleep(0.3)

        if offsets:
            med = statistics.median(offsets)
            print(f"\n偏移中位数 = {med:+.0f}（样本 {[round(o) for o in offsets]}）")
            cfg2 = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
            cfg2["minimap_x_offset"] = round(med, 1)
            json.dump(cfg2, open(os.path.join(ROOT, "config.json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            print("已写入 config.minimap_x_offset =", cfg2["minimap_x_offset"])
        else:
            print("没有有效样本")
    finally:
        drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
