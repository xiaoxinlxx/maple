"""test_route_up.py - 按"当前平台"动态选绳梯，从底层一路往上爬

与 test_climb_chain 的区别：**不用静态链条**，每爬完一段重新判定所在平台，
再从地图里挑"从这块平台往上"的绳梯。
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

import cv2

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.engine.rope_climber import RopeClimber
from src.engine.rope_router import RopeRouter
from src.core.run_logger import RunLogger
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--hops", type=int, default=5)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    print("小地图 X 偏移:", mmloc.x_offset)
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    log_path = os.path.join(ROOT, "logs", time.strftime("route_%Y%m%d_%H%M%S.jsonl"))
    rl = RunLogger(log_path)
    print("结构化日志:", log_path)
    rc = RopeClimber(drv, cap, jump_key="space", run_log=rl, world_fn=None)

    def world_fn():
        f = cap.capture_frame()
        res = tracker.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None
        bx, by, bw, bh = box
        d = find_player_dot(f[by:by + bh, bx:bx + bw])
        if d is None:
            return None
        r = mmloc.locate_from_dot(f, box, d)
        if r is None or not r.matched:
            return None
        return float(r.world_x), float(r.world_y)

    rc.world_fn = world_fn          # 跑跳门控用世界坐标
    rc.graph = graph                # 边界判定用
    router = RopeRouter(graph, rc, world_fn, log=print, run_log=rl)
    try:
        for hop in range(1, args.hops + 1):
            wp = world_fn()
            if wp is None:
                print(f"[跳 {hop}] 拿不到世界坐标，停")
                break
            pid = router.current_platform(*wp)
            node = graph.nodes.get(pid)
            print(f"\n=== 跳 {hop}：平台#{pid} y={None if node is None else node.y} "
                  f"world=({wp[0]:.0f},{wp[1]:.0f}) ===")
            ok = router.climb_one()
            wp2 = world_fn()
            pid2 = router.current_platform(*wp2) if wp2 else None
            print(f"  结果: {'成功' if ok else '失败'} → 平台#{pid2} world="
                  f"{None if wp2 is None else (round(wp2[0]), round(wp2[1]))}")
            if not ok:
                print("  终止")
                break
            if pid2 == pid:
                print("  平台没变，终止（可能抓空或爬到同一层）")
                break
            f = cap.capture_frame()
            ok2, b = cv2.imencode(".png", f)
            b.tofile(os.path.join(ROOT, "_probe", f"route{hop}.png"))
    finally:
        rl.close(); drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
