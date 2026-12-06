"""test_rope2.py - 按地图文件的绳梯坐标去抓绳（参考 motion_controller 的抓绳机制）

思路：
  1. 从地图文件读 `ladderRopes`（world x / y1 / y2）；
  2. 用黄点 nx 的线性假设估算每条绳的 nx = (rope.x - map_xmin) / (map_xmax - map_xmin)；
  3. 走到该 nx（小步左右修正），然后：
     A. 平走抓绳：提前按住 up（参考实现里 prehold ≈ 0.1s 提前量）
     B. 起跳抓绳：原地跳 + 空中按住 up
  4. 判据：小地图黄点 ny 变化 > 0.008 视为吸附成功。

用法：
  python tools/test_rope2.py --limit 4             # 依次试最近的几条绳
  python tools/test_rope2.py --mode jump           # 只测起跳抓绳
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.test_rope import Prober
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder

CONFIG = os.path.join(ROOT, "config.json")


def load_graph():
    import json
    cfg = json.load(open(CONFIG, encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"),
                         iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    map_id = 105040304
    data = reader.load_map(map_id)
    graph = PlatformGraphBuilder.build_from_map_dict(data, merge_short_platforms=True)
    xs = [(n.x_min, n.x_max) for n in graph.nodes.values()]
    return graph, min(a for a, _ in xs), max(b for _, b in xs)


def walk_to_nx(p: Prober, target_nx: float, tol=0.008, timeout=6.0):
    t0 = time.time()
    direction = None
    while time.time() - t0 < timeout:
        nx, ny, _a = p.sample()
        if nx is None:
            time.sleep(0.05)
            continue
        if abs(nx - target_nx) <= tol:
            if direction:
                p.drv.key_up(direction)
            return True, nx
        need = "right" if target_nx > nx else "left"
        if direction != need:
            if direction:
                p.drv.key_up(direction)
            p.drv.key_down(need)
            direction = need
        time.sleep(0.03)
    if direction:
        p.drv.key_up(direction)
    nx, _ny, _a = p.sample()
    return False, nx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["walk", "jump", "both"], default="both")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--hold", type=float, default=0.9)
    args = ap.parse_args()

    graph, xmin, xmax = load_graph()
    ropes = sorted(graph.ladder_ropes.values(), key=lambda r: r.id)
    print(f"地图绳梯 {len(ropes)} 条, world x 范围 [{xmin},{xmax}]")
    for r in ropes:
        nx = (r.x - xmin) / max(1.0, (xmax - xmin))
        print(f"  #{r.id} {r.kind_name} x={r.x} y=[{r.y1},{r.y2}] -> nx≈{nx:.3f}")

    p = Prober()
    try:
        cur_nx, cur_ny, anchor = p.sample()
        print(f"\n起点 nx={cur_nx} ny={cur_ny} anchor={anchor}")
        order = sorted(ropes, key=lambda r: abs((r.x - xmin) / max(1.0, (xmax - xmin)) - (cur_nx or 0.5)))
        for rope in order[: args.limit]:
            nx = (rope.x - xmin) / max(1.0, (xmax - xmin))
            ok_walk, got = walk_to_nx(p, nx)
            print(f"\n[{rope.kind_name}#{rope.id}] 目标 nx={nx:.3f} 实际 nx={got} 走到={ok_walk}")
            if args.mode in ("walk", "both"):
                before = p.sample()
                p.drv.key_down("up")
                time.sleep(args.hold)
                p.drv.key_up("up")
                time.sleep(0.25)
                after = p.sample()
                print(f"  平走+UP: ny {before[1]} -> {after[1]}  {'抓到了' if Prober._climbed(before, after) else '没抓到'}")
                if Prober._climbed(before, after):
                    continue
            if args.mode in ("jump", "both"):
                before = p.sample()
                p.drv.press_key("alt", 80)
                p.drv.key_down("up")
                time.sleep(args.hold)
                p.drv.key_up("up")
                time.sleep(0.3)
                after = p.sample()
                print(f"  起跳+UP: ny {before[1]} -> {after[1]}  {'抓到了' if Prober._climbed(before, after) else '没抓到'}")
    finally:
        p.close()


if __name__ == "__main__":
    main()
