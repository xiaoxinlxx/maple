"""test_rope_dismount.py - 专测"绳顶怎么下绳"

流程：
  1. 走到绳索#1（world x=675）并用已知可用的方式爬到顶；
  2. 依次尝试候选"下绳动作"，每次记录世界 (x, y) 与"横向是否可动"；
  3. 输出哪种动作能把角色送到平台面（#6: y=-85）并恢复横向移动。

候选动作：
  A 按住 ↑ 1.0s
  B 按住 ↑ 1.5s
  C 按方向 0.30s
  D 方向 + 跳（重叠）
  E 原地跳

用法：python tools/test_rope_dismount.py
"""
from __future__ import annotations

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
from src.engine.climb_fsm import ClimbSession, ClimbCfg
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot


def main():
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(104040000),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    rc = RopeClimber(drv, cap, jump_key="space"); rc.graph = graph

    def world():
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
        return (round(float(r.world_x)), round(float(r.world_y)))

    rc.world_fn = world

    def platform_y():
        w = world()
        if w is None:
            return None, None
        pid = rc.platform_of(w)
        n = graph.nodes.get(pid) if pid else None
        return (pid, None if n is None else n.y)

    def climb_to_top():
        """用非阻塞 FSM 爬到绳顶（它用世界坐标判定，可靠）。"""
        sess = ClimbSession(rc, ClimbCfg(), log=print)
        sess.start(675.0)
        t_end = time.time() + 25
        while not sess.done and time.time() < t_end:
            sess.tick()
            time.sleep(0.02)
        return sess.ok

    try:
        print("起点:", world(), "平台:", platform_y())
        if not climb_to_top():
            print("上绳失败，重试一次")
            time.sleep(0.5)
            if not climb_to_top():
                print("仍然上不去，退出")
                return
        time.sleep(0.3)
        top = world()
        print(f"到绳顶后: world={top} 平台={platform_y()}")

        probes = [
            ("A 按住↑1.0s", lambda: (drv.key_down("up"), time.sleep(1.0), drv.key_up("up"))),
            ("B 按住↑1.5s", lambda: (drv.key_down("up"), time.sleep(1.5), drv.key_up("up"))),
            ("C 按方向0.30s", lambda: (drv.key_down("right"), time.sleep(0.30), drv.key_up("right"))),
            ("D 方向+跳", lambda: (drv.key_down("right"), time.sleep(0.10), drv.key_down("space"), time.sleep(0.09), drv.key_up("space"), time.sleep(0.25), drv.key_up("right"))),
            ("E 原地跳", lambda: (drv.key_down("space"), time.sleep(0.09), drv.key_up("space"))),
        ]
        for name, act in probes:
            before = world()
            act()
            time.sleep(0.5)
            after = world()
            # 横移能力测试
            x0 = world()
            drv.key_down("right"); time.sleep(0.30); drv.key_up("right"); time.sleep(0.35)
            x1 = world()
            moved = None
            if x0 and x1:
                moved = abs(x1[0] - x0[0])
            print(f"  {name}: {before} → {after} | 横移 {moved}px | 平台={platform_y()}")
            time.sleep(0.3)
    finally:
        drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
