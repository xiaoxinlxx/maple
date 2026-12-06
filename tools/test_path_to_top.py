"""test_path_to_top.py - 用图规划 + PathExecutor 从当前位置走到顶层平台（#23）

用法：python tools/test_path_to_top.py [--target 23]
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
from src.engine.rope_climber import RopeClimber
from src.engine.path_executor import PathExecutor
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot
from src.core.run_logger import RunLogger
from src.vision.world_reader import WorldReader
from tools.run_grind import detect_map_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=23)
    ap.add_argument("--map", type=int, default=104040000)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    # 先探测当前所在地图（角色可能被传送到别的图）
    _wm0 = WindowManager(); _hwnd0 = _wm0.find_game_window()
    _cap0 = ScreenCapture(_wm0, use_async_thread=False, prefer_wgc=True, max_fps=20)
    _f0 = _cap0.capture_frame(); _cap0.release()
    _det = detect_map_id(_f0) if _f0 is not None else None
    if _det and _det != args.map:
        print(f"[地图] 实机地图 {_det} ≠ 参数 {args.map} → 用实机地图")
        args.map = _det
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    rc = RopeClimber(drv, cap, jump_key="space"); rc.graph = graph
    rl = RunLogger(os.path.join(ROOT, "logs", time.strftime("path_%Y%m%d_%H%M%S.jsonl")))
    print("结构化日志:", rl.path)

    reader = WorldReader(mmloc, tracker, log=print)

    def world():
        return reader.read(cap.capture_frame())

    rc.world_fn = world
    ex = PathExecutor(graph, rc, world, log=print, run_log=rl)
    try:
        wp = world()
        cur = ex.platform_of(wp) if wp else None
        print(f"起点: world={tuple(round(v) for v in wp) if wp else None} 平台 #{cur}")
        def _map_probe():
            try:
                _f = cap.capture_frame()
                return detect_map_id(_f) if _f is not None else None
            except Exception:
                return None

        ok = ex.go_to(args.target, map_probe=_map_probe)
        wp2 = world()
        print(f"结果: {ok}  终点: world={tuple(round(v) for v in wp2) if wp2 else None} "
              f"平台 #{ex.platform_of(wp2) if wp2 else None}")
        rl.log("path_done", ok=ok, target=args.target,
               world=None if wp2 is None else [round(wp2[0], 1), round(wp2[1], 1)])
    finally:
        rl.close(); drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
