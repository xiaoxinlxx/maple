"""test_climb_chain.py - 按地图绳梯链，从底层逐段爬到最上层

链条来自地图文件（104040000）：
    绳索#1 x=675  1→6
    绳索#4 x=336  6→12
    绳索#6 x=708  12→18
    绳索#8 x=958  20→23
做法：对每一段
    ① 用世界坐标（小地图）走到该绳索 x 附近（±30 世界px）
    ② 主视口绳索列精对齐到角色锚点（±5px）
    ③ 预按 UP + space 抓绳
    ④ 按住 UP 爬到顶（锚点 y 1 秒不降即视为到顶）→ 轻点方向踏出平台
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
from src.vision.player_locator import PlayerLocator
from src.engine.rope_climber import RopeClimber
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot


def load_map(map_id: int):
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    g = PlatformGraphBuilder.build_from_map_dict(reader.load_map(map_id),
                                                merge_short_platforms=True, enable_teleport=False)
    loc = MinimapLocator(g, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                         min_score=0.55)
    return g, loc, cfg


def world_x_of(cap, loc, tracker):
    f = cap.capture_frame()
    res = tracker.detect(f)
    box = getattr(res, "inner_box", None)
    if not box:
        return None
    bx, by, bw, bh = box
    d = find_player_dot(f[by:by + bh, bx:bx + bw])
    if d is None:
        return None
    r = loc.locate_from_dot(f, box, d)
    return float(r.world_x) if (r is not None and r.matched) else None


def save(cap, name):
    f = cap.capture_frame()
    if f is None:
        return
    ok, b = cv2.imencode(".png", f)
    b.tofile(os.path.join(ROOT, "_probe", name + ".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--climb-sec", type=float, default=8.0)
    args = ap.parse_args()

    graph, mmloc, cfg = load_map(args.map)
    chain = [1, 4, 6, 8]        # 地图上的上行链
    ropes = {r.id: r for r in graph.ladder_ropes.values()}
    print("链条:", [(i, ropes[i].kind_name, ropes[i].x,
                     ropes[i].bottom_platform_id, ropes[i].top_platform_id)
                    for i in chain if i in ropes])

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    
    rc = RopeClimber(drv, cap, jump_key="space")   # 默认 HeroLocator
    tracker = MinimapTracker()

    try:
        print("起点:", rc.anchor())
        # 若角色正挂在绳上，横向键无效 → 先跳离绳体落到平台
        rc.down_jump("right"); time.sleep(0.6)
        print("下绳后:", rc.anchor())
        for i, rid in enumerate(chain, 1):
            rope = ropes.get(rid)
            if rope is None:
                continue
            print(f"\n=== 第 {i} 段：{rope.kind_name}#{rid} x={rope.x} "
                  f"({rope.bottom_platform_id} → {rope.top_platform_id}) ===")
            # ① 世界坐标走到绳索附近
            t0 = time.time()
            while time.time() - t0 < 20:
                wx = world_x_of(cap, mmloc, tracker)
                if wx is None:
                    time.sleep(0.05)
                    continue
                d = rope.x - wx
                if abs(d) <= 30:
                    print(f"  世界逼近完成 d={d:.0f}")
                    break
                need = "right" if d > 0 else "left"
                expect = 1.0 if d > 0 else -1.0
                t_run = time.time()

                def cond(_need=need, _expect=expect, _rope=rope):
                    w2 = world_x_of(cap, mmloc, tracker)
                    if w2 is None:
                        return False
                    return (_rope.x - w2) * _expect <= 24.0   # 留延迟提前量

                drv.key_down(need)
                try:
                    while time.time() - t_run < min(8.0, abs(d) / 110.0 + 0.8):
                        if cond():
                            break
                        time.sleep(0.02)
                finally:
                    drv.key_up(need)
                time.sleep(0.15)
            # ② 绳索列精对齐 + ③ 抓绳
            # 跑跳为主：grab_rope 内部会判断"已在绳下"还是需要退到起跳点起跑
            if not rc.grab_rope():
                print("  抓绳失败，终止")
                break
            save(cap, f"chain{i}_grab")
            # ④ 爬到顶：按住 ↑ 到"连续 0.5s 不再上升"，立刻松手（不额外按方向）
            rc.climb_to_top(max_sec=args.climb_sec + 2.0, stall_sec=0.5)
            print(f"  爬到顶: 锚点 {rc.anchor()}")
            save(cap, f"chain{i}_top")
        save(cap, "chain_final")
        print("\n最终:", rc.anchor())
    finally:
        drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
