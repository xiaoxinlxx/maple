"""audit_down_jump.py - 离线审计地图的 DOWN_JUMP 边是否"物理可下跳"（C-169）

背景：#3→#1、#2→#1 在真机上连续报过 "DOWN_JUMP 连续 2 次未下落"，一度怀疑是伪边。
逐帧日志表明**不是**：那两次下跳其实都成功了（#3 起手 world y=112，1s 后实测 178 已落在 #1；
#2 起手 112，随后 177.96），失败来自"确认窗太短 + 补跳时机"，已在 path_fsm 修掉（C-169）。

但"伪边"这件事需要一把可复用的尺子，本脚本逐条打印 DOWN_JUMP 边的几何事实并给风险标记：

  1. `drop`        起止层高差（应 30~320px，超出建图阶段就不该成边）
  2. `overlap`     两平台 x 区间交集宽度（<50px 建图阶段已剔除；<80px 记为窄）
  3. `trigger_win` 触发窗宽度（<40px 记为窄，容易在量化误差下踩空）
  4. `blockers`    触发窗内、位于两层之间的中间平台（有 = 可能落不到目标）
  5. `land_ok`     在触发窗两端与中点分别检查"正下方确实是目标平台"
  6. `false_edge`  综合判定：drop/overlap/trigger 合法 且 落点检查通过 → 不是伪边

用法：
  .venv\\Scripts\\python.exe tools\\audit_down_jump.py                 # 默认 104040000
  .venv\\Scripts\\python.exe tools\\audit_down_jump.py --map 105040304 --only 2,3
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402
CLIENT_MAP_ROOT = first_map_root()  # C-194：不再写死客户端路径


def build_graph(map_id: int, map_root: str):
    sys.path.insert(0, ROOT)
    from src.vision.wz_map_reader import WzMapReader
    from src.engine.platform_graph import PlatformGraphBuilder

    reader = WzMapReader(map_root, iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    data = reader.load_map(int(map_id))
    return PlatformGraphBuilder.build_from_map_dict(
        data, merge_short_platforms=True, enable_teleport=False, teleport_distance_px=150)


def audit(graph, only_from=None):
    rows = []
    for src_id, edges in (graph.edges or {}).items():
        if only_from and int(src_id) not in only_from:
            continue
        for e in edges:
            if str(getattr(e, "action", "")) != "DOWN_JUMP":
                continue
            src = graph.nodes.get(int(e.from_id))
            dst = graph.nodes.get(int(e.to_id))
            if src is None or dst is None:
                continue
            drop = float(dst.y) - float(src.y)
            ov_lo = max(float(src.x_min), float(dst.x_min))
            ov_hi = min(float(src.x_max), float(dst.x_max))
            overlap = ov_hi - ov_lo
            rng = getattr(e, "trigger_x_range", None)
            if rng:
                lo, hi = sorted(float(x) for x in rng)
            else:
                lo = hi = float(getattr(e, "trigger_x", 0.0) or 0.0)
            win = hi - lo
            blockers = []
            for mid in graph.nodes.values():
                if int(mid.id) in (int(src.id), int(dst.id)):
                    continue
                if not (src.y + 5 < mid.y < dst.y - 5):
                    continue
                # 严格按"区间真重叠"判（留 10px 容差会把紧贴边界的台也算进来，
                # 例如 #6→#1 的触发窗 lo=1 与 #3 的 x_max=-9 差 1px，实测并不会挡）
                if float(mid.x_min) < hi and float(mid.x_max) > lo:
                    blockers.append(int(mid.id))
            # 落点检查：触发窗两端与中点正下方是否就是目标平台
            land = []
            for x in (lo, (lo + hi) / 2.0, hi):
                hit = [n for n in graph.nodes.values()
                       if n.x_min - 5 <= x <= n.x_max + 5
                       and src.y + 5 < n.y <= dst.y + 5]
                lowest = max(hit, key=lambda n: n.y) if hit else None
                land.append((round(x, 0), None if lowest is None else int(lowest.id)))
            land_ok = all((pid == int(dst.id)) for _x, pid in land)
            false_edge = (not (30.0 <= drop <= 320.0)) or overlap < 50.0 or win < 30.0 \
                or not land_ok
            rows.append({
                "from": int(src.id), "to": int(dst.id), "from_y": round(float(src.y), 1),
                "to_y": round(float(dst.y), 1), "drop": round(drop, 1),
                "overlap": round(overlap, 1),
                "trigger": [round(lo, 0), round(hi, 0)], "win": round(win, 1),
                "blockers": blockers, "land": land, "land_ok": land_ok,
                "false_edge": bool(false_edge),
            })
    rows.sort(key=lambda r: (r["from"], r["to"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--map-root", default=CLIENT_MAP_ROOT)
    ap.add_argument("--only", default="", help="只看这些 from 平台，例如 2,3")
    ap.add_argument("--quiet", action="store_true", help="只打印可疑边与汇总")
    args = ap.parse_args()

    only = {int(x) for x in args.only.split(",") if x.strip()} if args.only else None
    graph = build_graph(args.map, args.map_root)
    rows = audit(graph, only)
    print("=" * 88)
    print(f"  DOWN_JUMP 边审计  地图={args.map}  平台数={len(graph.nodes)}  下跳边={len(rows)}")
    print("=" * 88)
    if not args.quiet:
        print(f"\n{'from':>5} {'to':>4} {'drop':>6} {'overlap':>8} {'trigger':>16} "
              f"{'win':>5}  {'blockers':>9}  落点检查")
        for r in rows:
            land = " ".join(f"x{x:.0f}→#{'?' if p is None else p}" for x, p in r["land"])
            flag = "  ⚠" if r["false_edge"] else ""
            print(f"{r['from']:>5} {r['to']:>4} {r['drop']:>6.0f} {r['overlap']:>8.0f} "
                  f"{str(r['trigger']):>16} {r['win']:>5.0f}  {str(r['blockers']):>9}  {land}{flag}")
    bad = [r for r in rows if r["false_edge"]]
    print(f"\n可疑边 {len(bad)}/{len(rows)}" + ("" if not bad else "："))
    for r in bad:
        why = []
        if not (30.0 <= r["drop"] <= 320.0):
            why.append(f"drop={r['drop']:.0f} 越界")
        if r["overlap"] < 50.0:
            why.append(f"overlap={r['overlap']:.0f}<50")
        if r["win"] < 30.0:
            why.append(f"触发窗={r['win']:.0f}<30")
        if not r["land_ok"]:
            why.append(f"落点不符 {r['land']}")
        if r["blockers"]:
            why.append(f"中间平台 {r['blockers']}")
        print(f"    #{r['from']}→#{r['to']}：" + "；".join(why))
    if only:
        print("\n按 --only 过滤的边明细：")
        for r in rows:
            if r["from"] in only:
                print(f"    #{r['from']}→#{r['to']} drop={r['drop']:.0f} overlap={r['overlap']:.0f} "
                      f"trigger={r['trigger']} win={r['win']:.0f} land_ok={r['land_ok']} "
                      f"→ {'伪边' if r['false_edge'] else '可下跳'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
