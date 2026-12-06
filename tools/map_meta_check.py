"""map_meta_check.py - 小地图元数据 ↔ foothold 世界坐标 一致性复核（C-287，只读零注入）

用途：
  1. 打印地图 miniMap 元数据（centerX/width/centerTop/height）与 foothold 世界包围盒，
     给出"canvas→世界"线性映射的期望口径，核对 x_offset 标定是否自洽；
  2. 对给定的世界坐标点（默认 211040000 的 (1678,-209)，即实机掉层回位卡死点），
     逐平台列出覆盖情况与残差——复现/解释 `cands=[无候选]` 的根因
     （C-286 诊断：该点是下落中途的外推残留，y 残差 85px > accept 60）；
  3. 输出重标定 `x_offset` 的校准步骤提示。

用法：
  python tools/map_meta_check.py --map 211040000 --x 1678 --y -209
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPS_DIR = os.path.join(ROOT, "assets", "maps")


def load_map(map_id: str) -> dict:
    p = os.path.join(MAPS_DIR, f"{map_id}.json")
    if not os.path.exists(p):
        raise SystemExit(f"[失败] 找不到离线地图数据：{p}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="211040000")
    ap.add_argument("--x", type=float, default=None, help="待复核世界 X")
    ap.add_argument("--y", type=float, default=None, help="待复核世界 Y")
    ap.add_argument("--foot", type=float, default=None,
                    help="feet_offset（缺省读 config 口径 38）")
    args = ap.parse_args()

    m = load_map(args.map)
    mm = m.get("miniMap") or {}
    fh = m.get("footholds") or []
    print("=" * 68)
    print(f"地图 {args.map}  miniMap 元数据与 foothold 包围盒复核（只读）")
    print("=" * 68)
    if not mm:
        print("[!] 该图没有 miniMap 元数据（滚动视口图，full_thumb 不适用）")
    else:
        print(f"  centerX={mm.get('centerX')}  width={mm.get('width')}  "
              f"centerTop={mm.get('centerTop')}  height={mm.get('height')}")
    xs1 = [f["x1"] for f in fh]; xs2 = [f["x2"] for f in fh]
    ys1 = [f["y1"] for f in fh]; ys2 = [f["y2"] for f in fh]
    wx0, wx1 = min(xs1), max(xs2)
    wy0, wy1 = min(ys1), max(ys2)
    print(f"  foothold 世界包围盒：X [{wx0}, {wx1}]（宽 {wx1 - wx0}）  "
          f"Y [{wy0}, {wy1}]（高 {wy1 - wy0}）")
    if mm:
        w = float(mm.get("width") or 0)
        cx = float(mm.get("centerX") or 0)
        if w > 0:
            cover = w / (wx1 - wx0) * 100.0
            print(f"  canvas 宽 {w:.0f} / 世界宽 {wx1 - wx0} → 覆盖率 {cover:.1f}%"
                  f"（<100% 说明 canvas 只覆盖部分世界，边缘点要靠 x_offset 修正）")
            # centerX 是"世界 x=0 在 canvas 上的像素位置"口径的常见来源：
            print(f"  期望线性映射：world_x ≈ (canvas_px - centerX) / "
                  f"({w:.0f} / {wx1 - wx0:.0f})")
    # ---- 指定点复核 ----
    if args.x is None or args.y is None:
        return 0
    foot = args.foot
    if foot is None:
        try:
            cfgp = os.path.join(ROOT, "config.json")
            with open(cfgp, encoding="utf-8") as f:
                _c = json.load(f)
            foot = float(_c.get("minimap_feet_offset_world")
                         or _c.get("player_hat_to_feet") or 38.0)
        except Exception:
            foot = 38.0
    from src.engine.platform_graph import PlatformGraphBuilder
    g = PlatformGraphBuilder.build_from_map_dict(m, merge_short_platforms=True)
    print("-" * 68)
    print(f"待复核点 world=({args.x:.0f},{args.y:.0f})，feet_offset={foot:.0f}"
          f" → 期望脚底 y = {args.y + foot:.0f}")
    from src.engine.platform_resolve import resolve_platform, DEFAULT_ACCEPT_PX, DEFAULT_HOLD_PX
    hit = resolve_platform(g, args.x, args.y, foot_offset=foot)
    cov = []
    for node in (g.nodes or {}).values():
        try:
            if not (node.x_min - 5.0 <= args.x <= node.x_max + 5.0):
                continue
            sy = float(node.surface_y_at(args.x))
            r = abs(sy - (args.y + foot))
            tag = " ✓达标" if r <= DEFAULT_ACCEPT_PX else \
                  (f" 超 accept 但 ≤hold（沿用）" if r <= DEFAULT_HOLD_PX else " ✗残差超限")
            cov.append(f"  #{int(node.id)}: x[{node.x_min:.0f},{node.x_max:.0f}] "
                       f"surface_y@x={sy:.0f} resid={r:.0f}{tag}")
        except Exception:
            continue
    if cov:
        print("  覆盖该 x 的平台与残差：")
        for line in cov:
            print(line)
    else:
        print("  ✗ 没有任何平台覆盖该 x（真·超出所有平台）")
    if hit is None:
        print("  结论：resolve_platform → None。若上表存在'残差超限'的平台，说明该点")
        print("  是下落/外推中途的残留坐标（C-286 结论：y 比真实站立面高 ~85px），")
        print("  不是标定问题；若表为空，才需要重标定 x_offset。")
        print("  校准步骤：tools/calibrate_x.py --map <id>（走一段已知平台，")
        print("  逐帧对比黄点 canvas x 与 foothold 投影 x，导出 minimap_calibration）。")
    else:
        print(f"  结论：正常命中 #{hit.pid}（resid={hit.resid:.0f}，held={hit.held}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
