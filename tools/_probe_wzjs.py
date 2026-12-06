"""临时取证脚本：从 Unity Addressables bundle 中 dump 指定地图的 wzjson 原始字节。

用法：
    python tools/_probe_wzjs.py --list
    python tools/_probe_wzjs.py 211040000 --out logs/_probe/211040000.wzjson
"""
from __future__ import annotations

import argparse
import os
import sys

import UnityPy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BUNDLE = (
    ROOT + r"\..\..\..\..\..\..\..\MXD\_nope"
)
BUNDLE = r"D:/MXD/冒险岛online/mxdclassic/Maplestory_Classic_Data/StreamingAssets/aa/w/json_573635e18aaf09bb1af0a8f165b71c75.bundle"


def iter_objects():
    env = UnityPy.load(BUNDLE)
    for obj in env.objects:
        if obj.type.name != "MonoBehaviour":
            continue
        try:
            name = obj.peek_name()
        except Exception:
            name = ""
        yield obj, name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("map_id", nargs="?", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.list:
        n = 0
        for obj, name in iter_objects():
            print(f"{obj.path_id}\t{name}")
            n += 1
            if n >= args.limit:
                break
        print(f"... shown {n}")
        return 0

    target = args.map_id.strip()
    hit = None
    for obj, name in iter_objects():
        base = os.path.basename(name)
        if base == target or base == f"{target}.wzjson":
            hit = (obj, name)
            break
    if hit is None:
        print(f"未找到 {want}")
        return 1
    obj, name = hit
    raw = obj.get_raw_data()
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "wb") as fh:
            fh.write(raw)
        print(f"wrote {len(raw)} bytes -> {args.out}  ({name})")
    else:
        print(f"{name}  {len(raw)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
