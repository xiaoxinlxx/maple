"""test_platform_resolve.py - 平台判定（滞回 / 沿用 / 层界）离屏回归（C-168）

真机现象（patrol_c166_h1）：`#6 (y=-85, x=[-129,1389])` 与 `#7 (y=-149, x=[1138,1337])`
在 x∈[1138,1337] 重叠、层高差 **64px**，而 locator 的接受阈值是 **60px**：
  - y 差 5px 就判 `平台=None` → 围栏保护整段失效；
  - 另一套实现 `RopeClimber.platform_of()` 干脆没有上限，跳到两层中间时会翻到 #7 → 假掉层。

本测试锁住统一后的规则：
  A. 站在某层且 y 抖动 ±5px：**不翻层、不判 None**（滞回）；
  B. 人在两层之间（残差 32px）：沿用上一平台，既不翻层也不 None；
  C. 真的落在 #7（残差 0，比 #6 好 64px）：必须翻到 #7（滞回不能粘死）；
  D. 偏离 90px（> accept 60，< hold 110）：返回 held=True 的沿用结果（围栏不失效）；
  E. 偏离 200px：返回 None（确实不在任何平台上）；
  F. x 超出所有平台：None；
  G. 残差几乎相同（≤12px）时取跨度更大的平台；
  H. RopeClimber.platform_of() 与 locator 判定一致（同一条规则）；
  I. 性能：23 个平台单次判定 < 1ms（40Hz 循环里每帧都要算）。

用法：python tools/test_platform_resolve.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.platform_resolve import (  # noqa: E402
    DEFAULT_ACCEPT_PX, DEFAULT_HOLD_PX, resolve_platform)

FOOT = 45.0          # 与 minimap_locator.FOOT_OFFSET_PX 一致
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


class Node:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y
        self.length = x_max - x_min

    def surface_y_at(self, x):
        return float(self.y)


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}


def scene_6_7():
    """真实几何：104040000 的 #6 / #7 / #1。"""
    return Graph([
        Node(1, -489, 1749, 215),
        Node(6, -129, 1389, -85),
        Node(7, 1138, 1337, -149),
    ])


def wy_on(surface_y, offset=FOOT):
    """站在某层时的小地图 world_y（world_y + offset = surface）。"""
    return float(surface_y) - offset


def main():
    g = scene_6_7()

    print("\n[A] 站在 #6（y=-85），world_y 抖动 ±5px → 不翻层、不 None")
    for dy in (-5, -2, 0, 2, 5):
        h = resolve_platform(g, 1200.0, wy_on(-85) + dy, foot_offset=FOOT, prefer_pid=6)
        check(f"  dy={dy:+d} → #6", h is not None and h.pid == 6 and not h.held,
              f"{None if h is None else (h.pid, round(h.resid, 1), h.held)}")

    print("\n[A2] 同一位置**不传** prefer_pid：也不该判 None")
    h = resolve_platform(g, 1200.0, wy_on(-85) + 5, foot_offset=FOOT)
    check("无 prefer 仍判 #6", h is not None and h.pid == 6,
          f"{None if h is None else (h.pid, round(h.resid, 1))}")

    print("\n[B] 人在两层之间（残差各 ~32px）→ 沿用 #6")
    mid = (-85 + -149) / 2.0
    h = resolve_platform(g, 1200.0, wy_on(mid), foot_offset=FOOT, prefer_pid=6)
    check("沿用 #6（不翻 #7 / 不 None）", h is not None and h.pid == 6 and not h.held,
          f"{None if h is None else (h.pid, round(h.resid, 1), h.held)}")
    h2 = resolve_platform(g, 1200.0, wy_on(mid), foot_offset=FOOT, prefer_pid=7)
    check("同一位置 prefer=#7 → 沿用 #7（滞回是双向的）",
          h2 is not None and h2.pid == 7, f"{None if h2 is None else h2.pid}")

    print("\n[C] 真的落在 #7（残差 0）→ 必须翻层")
    h = resolve_platform(g, 1200.0, wy_on(-149), foot_offset=FOOT, prefer_pid=6)
    check("pid 6→7（滞回不粘死）", h is not None and h.pid == 7,
          f"{None if h is None else (h.pid, round(h.resid, 1))}")

    print("\n[D] 偏离 90px 且没有更近的层（accept 60 < 90 < hold 110）→ held 沿用")
    # 注意要往上偏（+90）：往下偏 90px 会更靠近 #7（层距 64px），那是 C 的合法翻层，
    # 不是"沿用"场景 —— 这正是滞回必须双向、且 hold 只在"没有更好候选"时才生效的原因。
    h = resolve_platform(g, 1200.0, wy_on(-85) + 90, foot_offset=FOOT, prefer_pid=6)
    check("返回 #6 且 held=True", h is not None and h.pid == 6 and h.held,
          f"{None if h is None else (h.pid, round(h.resid, 1), h.held)}")
    check(f"残差 {abs(90):.0f} 在 accept({DEFAULT_ACCEPT_PX:.0f}) 与 hold({DEFAULT_HOLD_PX:.0f}) 之间",
          h is not None and DEFAULT_ACCEPT_PX < h.resid <= DEFAULT_HOLD_PX)

    print("\n[E] 偏离 200px → None（确实不在平台上，不能瞎沿用）")
    h = resolve_platform(g, 1200.0, wy_on(-85) - 200, foot_offset=FOOT, prefer_pid=6)
    check("返回 None", h is None, f"{None if h is None else h.pid}")

    print("\n[F] x 超出所有平台 → None")
    h = resolve_platform(g, 9000.0, wy_on(-85), foot_offset=FOOT, prefer_pid=6)
    check("返回 None", h is None, f"{None if h is None else h.pid}")

    print("\n[G] 残差几乎相同（≤12px）→ 取跨度更大的平台")
    g2 = Graph([Node(31, 0, 60, 100), Node(32, 0, 400, 104)])
    h = resolve_platform(g2, 30.0, wy_on(100), foot_offset=FOOT)
    check("选 #32（更宽）", h is not None and h.pid == 32,
          f"{None if h is None else h.pid}")

    print("\n[H] RopeClimber.platform_of 与 locator 规则一致")
    try:
        from src.engine.rope_climber import RopeClimber
        rc = RopeClimber.__new__(RopeClimber)
        rc.graph = g
        rc.feet_offset_world = FOOT
        p1 = rc.platform_of((1200.0, wy_on(-85) + 5), prefer_pid=6)
        p2 = rc.platform_of((1200.0, wy_on(-149)), prefer_pid=6)
        p3 = rc.platform_of((1200.0, wy_on(-85) - 200), prefer_pid=6)
        check("抖动 → #6", p1 == 6, f"{p1}")
        check("落在 #7 → #7", p2 == 7, f"{p2}")
        check("偏离 200px → None（旧实现会瞎返回一个）", p3 is None, f"{p3}")
    except Exception as exc:
        check("RopeClimber 集成", False, f"异常：{exc}")

    print("\n[I] 性能：23 个平台单次判定")
    nodes = [Node(i, -500 + i * 90, -300 + i * 90, -600 + i * 40) for i in range(1, 24)]
    g3 = Graph(nodes)
    t0 = time.perf_counter()
    n = 200
    for _ in range(n):
        resolve_platform(g3, 300.0, -400.0, foot_offset=FOOT, prefer_pid=6)
    ms = (time.perf_counter() - t0) / n * 1000
    check("单次 < 1.0ms", ms < 1.0, f"{ms:.3f}ms")

    ok = all(c for _n, c in RESULTS)
    print(f"\n总计 {len(RESULTS)} 项，" f"通过 {sum(1 for _n, c in RESULTS if c)}，" f"失败 {sum(1 for _n, c in RESULTS if not c)}")
    print("判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
