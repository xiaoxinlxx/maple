"""walk_trace.py - 走位轨迹探针：连续按方向键 N 秒，每 0.25s 打印 world(x,y) 与平台 id

用途（只做诊断）：排查"走在连续平台中间却掉层"这类问题 —— 逐点看世界 y 何时跳变、
跳变前那一刻锚点/黄点在什么位置，从而分清是"人真的掉下去"还是"坐标读数漂移"。

用法：
  .venv\\Scripts\\python.exe tools/walk_trace.py --dir right --seconds 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator
from src.vision.player_dot import find_player_dot
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder

CLIENT = first_client_root()  # C-194：不再写死客户端路径


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--dir", default="right", choices=("left", "right"))
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--dry", action="store_true", help="只观测，不发键")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口")
        return 2
    reader = WzMapReader(first_map_root(), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(
        reader.load_map(args.map), merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    locator = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
    feet = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)

    driver = None
    if not args.dry:
        from src.core.interception_driver import InterceptionDriver
        driver = InterceptionDriver(hwnd, window_mgr=wm)
        # 关键：Interception 是驱动级注入，按键只会送到**前台窗口**。
        # 不切焦点的话，键会打到终端上，看起来像"角色走不动/坐标冻结"。
        driver.ensure_focus(True)
        print(f"[输入] driver={type(driver).__name__}（已确保游戏在前台）")

    prev_dot = None

    def one():
        nonlocal prev_dot
        f = cap.capture_frame()
        if f is None:
            return None
        res = tracker.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None
        bx, by, bw, bh = box
        inner = f[by:by + bh, bx:bx + bw]
        dot = find_player_dot(inner, prev=prev_dot) if inner.size else None
        if dot is None:
            return None
        prev_dot = dot
        loc = locator.locate_from_dot(f, box, dot)
        if loc is None or not getattr(loc, "matched", False):
            return (None, None, None, None, dot[0] / max(1, bw))
        pid = None
        best = None
        for n in graph.nodes.values():
            if n.x_min - 30 <= loc.world_x <= n.x_max + 30:
                d = abs(n.y - (loc.world_y + feet))
                if best is None or d < best:
                    best, pid = d, n.id
        return (loc.world_x, loc.world_y, pid, best, dot[0] / max(1, bw))

    r0 = one()
    print("起点:", None if r0 is None else
          f"world=({r0[0]:.0f},{r0[1]:.0f}) 平台=#{r0[2]} 残差={r0[3]:.0f}")
    # 画面滚动量（1/8 灰度图的相邻帧平均绝对差）：用来量化"人到底动没动"
    import cv2
    import numpy as np
    prev_small = None

    def scene_diff(f):
        nonlocal prev_small
        if f is None:
            return None
        small = cv2.cvtColor(cv2.resize(f, (170, 96)), cv2.COLOR_BGR2GRAY)
        d = None if prev_small is None else float(np.mean(cv2.absdiff(small, prev_small)))
        prev_small = small
        return d

    if driver is not None:
        driver.key_down(args.dir)
    t0 = time.time()
    last_y = None
    try:
        while time.time() - t0 < args.seconds:
            time.sleep(args.step)
            f = cap.capture_frame()
            sd = scene_diff(f)
            r = one()
            if r is None or r[0] is None:
                print(f"  t={time.time()-t0:5.2f}s  定位失败  画面差={sd}")
                continue
            jump = "" if last_y is None else f" Δy={r[1]-last_y:+.0f}"
            print(f"  t={time.time()-t0:5.2f}s  world=({r[0]:7.0f},{r[1]:6.0f}) "
                  f"平台=#{r[2]} 残差={r[3]:.0f}  锚点x={r[4]:.3f} "
                  f"画面差={'None' if sd is None else f'{sd:5.2f}'}{jump}")
            last_y = r[1]
    finally:
        if driver is not None:
            driver.key_up(args.dir)
            driver.release_all_keys()
            driver.close()
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
