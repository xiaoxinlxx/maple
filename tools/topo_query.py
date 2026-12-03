"""topo_query.py - 只读拓扑摸底：最底层/最顶层候选平台 + 连通路径（不发按键）

用途：跨层跑图前确认 `--home-pid`。它会列出
  · 最底层（Y 最大，即屏幕最下方）与最顶层（Y 最小）的候选平台；
  · 从起点到每个顶层候选的 A* 路径（步数 / 代价 / 动作序列）；
  · 默认**排除 PORTAL 边**，因为 `PathFSM` 只会执行物理动作（走/跳/爬绳），
    规划出传送边反而会在真机上卡住（见 D-149）。

用法：
  .venv\\Scripts\\python.exe tools\\topo_query.py --map 101000000
  .venv\\Scripts\\python.exe tools\\topo_query.py --map 101000000 --from 1 --to 87 --detail
  .venv\\Scripts\\python.exe tools\\topo_query.py --map 101000000 --allow-portal   # 只看"含传送的最短路"
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

from src.engine.platform_graph import PlatformGraphBuilder  # noqa: E402
from src.vision.offline_maps import (DEFAULT_OFFLINE_PATH, MapSourceError,  # noqa: E402
                                     candidate_client_roots, load_map_dict)


def _load_graph(map_id: int, offline_only: bool = False, client_root: str = ""):
    cfg_path = os.path.join(ROOT, "config.json")
    cfg = {}
    if os.path.isfile(cfg_path):
        try:
            cfg = json.load(open(cfg_path, encoding="utf-8-sig"))
        except Exception:
            cfg = {}
    roots = candidate_client_roots(cfg, extra=[client_root])
    map_dict, source = load_map_dict(map_id, roots, offline_path=DEFAULT_OFFLINE_PATH,
                                     allow_wz=not offline_only)
    graph = PlatformGraphBuilder.build_from_map_dict(
        map_dict, merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    return graph, source


def _fmt_node(graph, nid: int) -> str:
    n = graph.nodes[nid]
    return (f"#{n.id:<3} y={n.y:<6} x=[{n.x_min},{n.x_max}] "
            f"宽={n.x_max - n.x_min:<5} 中心={n.center_x}")


def _route_line(graph, route, allow_portal: bool) -> str:
    acts = [str(e.action) for e in route]
    cost = sum(float(e.cost) for e in route)
    dy = 0
    for e in route:
        a = graph.nodes.get(e.from_id)
        b = graph.nodes.get(e.to_id)
        if a is not None and b is not None:
            dy += int(b.y) - int(a.y)
    return (f"{len(route)} 步 / 代价 {cost:.1f}s / 净升 {-dy}px"
            + ("" if allow_portal else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=101000000)
    ap.add_argument("--from", dest="src", type=int, default=0,
                    help="起点平台（默认取最底层最宽的平台）")
    ap.add_argument("--to", dest="dst", type=int, default=0,
                    help="目标平台（默认对最顶层候选逐个试）")
    ap.add_argument("--top", type=int, default=5, help="列出最顶层候选数")
    ap.add_argument("--bottom", type=int, default=4, help="列出最底层候选数")
    ap.add_argument("--min-width", type=int, default=90, help="候选平台最小宽度（可站立）")
    ap.add_argument("--allow-portal", action="store_true",
                    help="允许 PORTAL 边（默认排除：PathFSM 不执行传送）")
    ap.add_argument("--detail", action="store_true", help="打印路径每一步")
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--client-root", default="")
    args = ap.parse_args()

    try:
        graph, source = _load_graph(args.map, args.offline_only, args.client_root)
    except MapSourceError as exc:
        print("[失败] 地图数据不可用：")
        for line in str(exc).splitlines():
            print("   " + line.strip())
        return 2

    b = graph.get_world_bounds()
    nodes = [n for n in graph.nodes.values() if (n.x_max - n.x_min) >= args.min_width]
    print(f"[地图] {args.map}  来源={source}")
    print(f"[拓扑] 平台 {len(graph.nodes)}（可站立 {len(nodes)}）  梯绳 {len(graph.ladder_ropes)}")
    print(f"[世界] x[{b[0]}, {b[1]}]  y[{b[2]}, {b[3]}]  高度 {b[3] - b[2]}px")

    bottoms = sorted(nodes, key=lambda n: -n.y)[:args.bottom]
    tops = sorted(nodes, key=lambda n: n.y)[:args.top]

    print(f"\n=== 最底层候选（Y 最大 = 屏幕最下，取前 {args.bottom}）===")
    for n in bottoms:
        print("  " + _fmt_node(graph, n.id))

    src_id = args.src or bottoms[0].id
    src = graph.nodes.get(src_id)
    if src is None:
        print(f"[失败] --from #{src_id} 不存在")
        return 2
    src_x = float(src.center_x)
    print(f"\n[起点] {_fmt_node(graph, src_id)}（按平台中心 x={src_x:.0f} 起算）")

    print(f"\n=== 最顶层候选（Y 最小 = 屏幕最上，取前 {args.top}）===")
    reachable = []
    for n in tops:
        if n.id == src_id:
            continue
        route = graph.find_path_from_position(
            src_id, src_x, n.id, allow_portal=args.allow_portal) or []
        if route:
            reachable.append(n.id)
            tail = " | ".join(str(e.action) for e in route[:4])
            print(f"  {_fmt_node(graph, n.id)}")
            print(f"      可达：{_route_line(graph, route, args.allow_portal)}")
            print(f"      起手：{tail}{' ...' if len(route) > 4 else ''}")
        else:
            print(f"  {_fmt_node(graph, n.id)}")
            print("      不可达（无物理上行通路）")
    if not reachable:
        print("\n[结论] 顶层候选全部不可达 —— 检查该图绳梯是否被合并掉，或改用 --allow-portal 看传送连通性")

    dst_id = args.dst or (reachable[0] if reachable else 0)
    if dst_id:
        route = graph.find_path_from_position(
            src_id, src_x, dst_id, allow_portal=args.allow_portal) or []
        print(f"\n=== 路径 #{src_id} → #{dst_id}（{'含传送' if args.allow_portal else '仅物理动作'}）===")
        if not route:
            print("  无解")
        else:
            print("  " + _route_line(graph, route, args.allow_portal))
            if args.detail:
                for i, e in enumerate(route, 1):
                    fn = graph.nodes.get(e.from_id)
                    tn = graph.nodes.get(e.to_id)
                    print(f"  {i:2d}. {str(e.action):22s} #{e.from_id}->#{e.to_id} "
                          f"y {fn.y}->{tn.y} (dy={tn.y - fn.y:+d}) "
                          f"trig={e.trigger_x} land={e.landing_x} rope={e.ladder_id} "
                          f"c={float(e.cost):.2f}")
            print(f"\n[建议] --home-pid {dst_id}（顶层，{len(route)} 步）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
