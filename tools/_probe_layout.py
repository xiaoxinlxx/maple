"""结构探测：在 wzjson 节点记录区里搜索最可能的定长记录布局。

【已过时，仅供追溯】D-225 定稿后的格式以 `src/vision/unity_map_reader.py` 为准：
`0xBC` 魔数 + `0xC0` 起 32 字节节点表 + 值区 + 短名池/偏移表。
本脚本是当时"反推记录长度"的取证过程，结论已被上面的实现覆盖，保留只为可回溯。
"""
from __future__ import annotations

import struct
import sys


def load(path):
    return open(path, "rb").read()


def score_layout(d, start, step, region_end, nstr, nnode, nfields):
    """检查 start 起按 step 步长、每记录 nfields 个 u32 的布局。"""
    recs = []
    p = start
    while p + step <= region_end:
        vals = struct.unpack_from("<%dI" % nfields, d, p)
        recs.append(vals)
        p += step
    if len(recs) != nnode:
        return None
    # 每一列：统计落在 [0,nstr) 的比例
    cols = []
    for c in range(nfields):
        col = [r[c] for r in recs]
        ok = sum(1 for v in col if v < nstr)
        cols.append((c, ok, sorted(set(col))[:8], len(set(col))))
    return cols


def main():
    path = sys.argv[1]
    d = load(path)
    nstr = int(sys.argv[2])   # 短名数
    nnode = int(sys.argv[3])  # 节点数
    region_start = 0xBC
    region_end = int(sys.argv[4], 0)  # 短名池起点
    print(f"nstr={nstr} nnode={nnode} region={hex(region_start)}..{hex(region_end)} len={region_end-region_start}")
    best = []
    for step in (8, 12, 16, 20, 24, 28, 32, 36, 40):
        need = step * nnode
        start = region_end - need
        if start < region_start:
            continue
        for nf in (step // 4,):
            cols = score_layout(d, start, step, region_end, nstr, nnode, nf)
            if not cols:
                continue
            best.append((step, start, cols))
    for step, start, cols in best:
        print(f"\n== step={step} start={hex(start)}")
        for c, ok, uniq, nuniq in cols:
            print(f"  f{c}: inRange={ok}/{nnode} uniq={nuniq} sample={uniq}")


if __name__ == "__main__":
    main()
