"""WZJS 区域探测：以「严格定长块」方式定位 foothold / ladderRope / portal / miniMap 值区。

仅取证用，不属于运行链路。
"""
from __future__ import annotations

import struct
import sys


def u32(d, o):
    return struct.unpack_from("<I", d, o)[0]


def best_block(d, start, end, size, nfields, valid):
    """对每个 4 字节对齐起点，按 size 步长统计连续合法条数，返回最优 (pos, count)。"""
    best = (0, 0)
    for s in range(start, end - size, 4):
        f = struct.unpack_from("<%di" % nfields, d, s)
        if not valid(f):
            continue
        n = 0
        p = s
        while p + size <= end:
            f = struct.unpack_from("<%di" % nfields, d, p)
            if not valid(f):
                break
            n += 1
            p += size
        if n > best[1]:
            best = (s, n)
        if best[1] >= 4:
            # 跳过已统计的块，避免重复劳动
            pass
    return best


def fh_ok(f):
    x1, y1, x2, y2, pr, nx = f
    if not (-40000 <= x1 <= 40000 and -40000 <= y1 <= 40000):
        return False
    if not (-40000 <= x2 <= 40000 and -40000 <= y2 <= 40000):
        return False
    return 1 <= pr <= 65535 and 1 <= nx <= 65535


def ld_ok(f):
    x, y1, y2, page, uf, isl = f
    if not (-40000 <= x <= 40000 and -40000 <= y1 <= 40000 and -40000 <= y2 <= 40000):
        return False
    return page in (1, 2, 3) and uf in (0, 1) and isl in (0, 1)


def pt_ok(f):
    x, y, tm, pt = f
    if not (-40000 <= x <= 40000 and -40000 <= y <= 40000):
        return False
    if not (0 <= pt <= 20):
        return False
    return tm == 999999999 or (100000000 < tm <= 999999999)


def main():
    for path in sys.argv[1:]:
        d = open(path, "rb").read()
        pool = u32(d, 152) + 0xBC
        nodes = u32(d, 44)
        print(f"\n=== {path} len={len(d)} nodes={nodes} pool={hex(pool)}")
        fp, fn = best_block(d, 0xBC, pool, 24, 6, fh_ok)
        print(f"  foothold: pos={hex(fp)} n={fn}")
        lp, ln = best_block(d, 0xBC, pool, 24, 6, ld_ok)
        print(f"  ladder  : pos={hex(lp)} n={ln}")
        pp, pn = best_block(d, 0xBC, pool, 16, 4, pt_ok)
        print(f"  portal  : pos={hex(pp)} n={pn}")
        if pp:
            print("   portal head:", [struct.unpack_from("<i", d, pp + 4 * i)[0] for i in range(12)])
        if fp:
            print("   fh head:", [struct.unpack_from("<i", d, fp + 4 * i)[0] for i in range(12)])
        if lp:
            print("   ld head:", [struct.unpack_from("<i", d, lp + 4 * i)[0] for i in range(12)])


if __name__ == "__main__":
    main()
