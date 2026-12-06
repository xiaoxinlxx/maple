"""对比「离线缓存」与「怀旧服 WZJS」同一张图的元数据差异（D-225 配套核对工具）。

用途：C-276 之后需要定期核对 `assets/maps_offline.json` 里哪些图还是测试客户端口径。
不写任何文件（纯只读），报告打到 stdout，可重定向成 `logs/map_diff_*.md`。

用法：
    python tools/diff_map_sources.py --maps 104040000,211040000
    python tools/diff_map_sources.py --all-cached
    python tools/diff_map_sources.py --maps 105040304 --json logs/_probe/diff_105040304.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OFFLINE_PATH = os.path.join(ROOT, "assets", "maps_offline.json")


def _load_offline(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def _fh_set(entry: Dict[str, Any]) -> set:
    return {(f["x1"], f["y1"], f["x2"], f["y2"]) for f in entry.get("footholds") or []}


def _rope_set(entry: Dict[str, Any]) -> set:
    return {(r["x"], r["y1"], r["y2"]) for r in entry.get("ladderRopes") or []}


def _portal_set(entry: Dict[str, Any]) -> set:
    return {(p["x"], p["y"], p.get("tm", 999999999)) for p in entry.get("portals") or []}


def _mini(entry: Dict[str, Any]) -> Dict[str, Any]:
    mm = entry.get("miniMap") or {}
    return {k: mm.get(k) for k in ("canvasWidth", "canvasHeight", "width", "height",
                                   "centerX", "centerY", "magnification")}


def diff_entries(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """逐类比对，返回结构化差异（集合口径；顺序不算差异）。"""
    ofh, nfh = _fh_set(old), _fh_set(new)
    orp, nrp = _rope_set(old), _rope_set(new)
    opt, npt = _portal_set(old), _portal_set(new)
    omm, nmm = _mini(old), _mini(new)
    mm_diff = {k: (omm.get(k), nmm.get(k)) for k in set(omm) | set(nmm)
               if omm.get(k) != nmm.get(k)}
    return {
        "footholds": {"old": len(ofh), "new": len(nfh),
                      "only_old": sorted(ofh - nfh)[:12], "only_new": sorted(nfh - ofh)[:12],
                      "same": ofh == nfh},
        "ladderRopes": {"old": len(orp), "new": len(nrp),
                        "only_old": sorted(orp - nrp)[:12], "only_new": sorted(nrp - orp)[:12],
                        "same": orp == nrp},
        "portals": {"old": len(opt), "new": len(npt),
                    "only_old": sorted(opt - npt)[:12], "only_new": sorted(npt - opt)[:12],
                    "same": opt == npt},
        "miniMap": {"diff": mm_diff, "same": not mm_diff},
        "canvas": {"old": bool((old.get("miniMap") or {}).get("canvas")),
                   "new": bool((new.get("miniMap") or {}).get("canvas"))},
    }


def _verdict(d: Dict[str, Any]) -> str:
    parts = []
    for key in ("footholds", "ladderRopes", "portals"):
        if not d[key]["same"]:
            parts.append(f"{key} 差异 {d[key]['old']}→{d[key]['new']}")
    if not d["miniMap"]["same"]:
        parts.append(f"miniMap {d['miniMap']['diff']}")
    return "一致" if not parts else "；".join(parts)


def render_report(rows: List[Tuple[int, Dict[str, Any]]]) -> str:
    out = ["# 地图元数据比对：离线缓存 vs 怀旧服 WZJS（D-225 / C-276）", ""]
    out.append("| 地图 | foothold 旧/新 | rope 旧/新 | portal 旧/新 | miniMap | 判定 |")
    out.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for mid, d in rows:
        mm = d["miniMap"]["diff"]
        mm_txt = "一致" if not mm else " / ".join(f"{k}:{v[0]}→{v[1]}" for k, v in mm.items())
        out.append(f"| {mid} | {d['footholds']['old']} / {d['footholds']['new']} "
                   f"| {d['ladderRopes']['old']} / {d['ladderRopes']['new']} "
                   f"| {d['portals']['old']} / {d['portals']['new']} | {mm_txt} "
                   f"| {_verdict(d)} |")
    out.append("")
    detail = []
    for mid, d in rows:
        if _verdict(d) == "一致":
            continue
        detail.append(f"## {mid}")
        for key in ("footholds", "ladderRopes", "portals"):
            if d[key]["same"]:
                continue
            detail.append(f"- **{key}**：旧 `{d[key]['old']}` 条 / 新 `{d[key]['new']}` 条")
            if d[key]["only_old"]:
                detail.append(f"  - 仅缓存有：`{d[key]['only_old']}`")
            if d[key]["only_new"]:
                detail.append(f"  - 仅怀旧服有：`{d[key]['only_new']}`")
        if d["miniMap"]["diff"]:
            detail.append(f"- **miniMap**：`{d['miniMap']['diff']}`")
        detail.append("")
    if detail:
        out.append("## 差异明细")
        out.append("")
        out.extend(detail)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="离线缓存 vs 怀旧服 WZJS 地图元数据比对")
    ap.add_argument("--maps", default="", help="逗号分隔的地图 id")
    ap.add_argument("--all-cached", action="store_true", help="比对缓存里的全部地图")
    ap.add_argument("--offline", default=OFFLINE_PATH)
    ap.add_argument("--unity-root", default="", help="怀旧服根目录（默认取 config.unity_client_root）")
    ap.add_argument("--json", default="", help="额外输出机器可读 JSON 到此路径")
    args = ap.parse_args()

    from src.vision.offline_maps import candidate_unity_roots, first_unity_root
    from src.vision.unity_map_reader import UnityMapReader

    root = first_unity_root({"unity_client_root": args.unity_root or
                             _load_cfg_value("unity_client_root")}) \
        or (candidate_unity_roots()[0] if candidate_unity_roots() else "")
    if not root:
        print("[失败] 找不到怀旧服客户端（config.unity_client_root 或 D:/MXD/冒险岛online）")
        return 2
    reader = UnityMapReader(root)
    ids = reader.list_map_ids()
    print(f"[怀旧服] {root} → {len(ids)} 张地图")

    data = _load_offline(args.offline)
    if args.all_cached:
        targets = sorted(int(k) for k in data if str(k).isdigit())
    elif args.maps:
        targets = [int(x) for x in args.maps.replace(" ", "").split(",") if x]
    else:
        print("[提示] 用 --maps 或 --all-cached")
        return 2

    rows: List[Tuple[int, Dict[str, Any]]] = []
    for mid in targets:
        old = data.get(str(mid))
        if not isinstance(old, dict):
            print(f"[跳过] {mid}: 缓存里没有")
            continue
        if mid not in ids:
            print(f"[跳过] {mid}: 怀旧服里没有这张图")
            continue
        new = reader.load_map(mid, with_canvas=True)
        d = diff_entries(old, new)
        rows.append((mid, d))
        print(f"[比对] {mid}: {_verdict(d)}")

    print()
    print(render_report(rows))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({str(m): d for m, d in rows}, fh, ensure_ascii=False, indent=1)
        print(f"\n[写入] {args.json}")
    return 0


def _load_cfg_value(key: str):
    try:
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
            return json.load(fh).get(key)
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
