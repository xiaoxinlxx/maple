"""test_walk_domain.py - C-207：同层接缝平台 = 同一条可行走域（离线）

真机案发现场（`logs/_run_c205g.log` 15:37:07~15:37:24，80 秒里 9 次）：
    [pathfsm] WALK 偏离原平台 #1 -> #2（持续 0.20s，x=1151 目标=1100）→ 立即重规划
    [pathfsm] WALK 偏离原平台 #2 -> #1（持续 0.20s，x=1277 目标=1226）→ 立即重规划
    ……每 1~2 秒一次，20 秒里一次起跳都没发出去。

几何事实（地图 101000000）：`#1/#2` 的 foothold 端点只差 dx=1/dy=39px，
`#5/#11` 差 dx=9/dy=49px —— 这是**同一条可步行走廊的接缝**，角色正常走过去
就换了 id；而小地图黄点只有 1 canvas px = 16 世界 px 的量化，id 反复切换
完全在噪声范围内。旧的"id 不等就算偏离"判据把噪声当掉层。

本测试：
  A  构图侧：`seam_peers()` 认得出 #1↔#2、#5↔#11；不把真台阶（dy=92）认成接缝；
  B  `walk_siblings()`：接缝兄弟在任何 x 都算同一域；非兄弟（#1 vs #4）不算；
  C  PathFSM：pid 落在兄弟集合里 → **不判偏离**（连续 0.2s 也不触发重规划）；
  D  PathFSM：pid 是真·别层平台 → 照旧 0.20s 判偏离（不能把护栏做漏）；
  E  PathFSM：偏离日志仍会打一条"辨识抖动"便于排查。

用法：python tools/test_walk_domain.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.path_fsm import PathFSM
from src.vision.offline_maps import candidate_client_roots, load_map_dict

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


def load_graph():
    roots = candidate_client_roots(None, extra=[])
    md, _src = load_map_dict(101000000, roots)
    return PlatformGraphBuilder.build_from_map_dict(md, 101000000)


class Drv:
    def __init__(self):
        self.held = set()

    def key_down(self, k):
        self.held.add(k)

    def key_up(self, k):
        self.held.discard(k)


class ClimberStub:
    def __init__(self):
        self.drv = Drv()
        self.jump_key = "space"
        self.world_fn = lambda: (0.0, 0.0)


def make_fsm(graph):
    logs = []
    rc = ClimberStub()
    fsm = PathFSM(graph, rc, rc.world_fn, log=logs.append)
    fsm.start(87)
    return fsm, rc, logs


def group_a(graph):
    print("\n[组 A] 构图侧：接缝兄弟识别")
    check("#1 与 #2 是接缝兄弟", 2 in graph.seam_peers(1), f"{sorted(graph.seam_peers(1))}")
    check("#5 与 #11 是接缝兄弟", 11 in graph.seam_peers(5), f"{sorted(graph.seam_peers(5))}")
    check("#2 与 #3 是接缝兄弟", 3 in graph.seam_peers(2), f"{sorted(graph.seam_peers(2))}")
    check("真台阶 #1↔#3（dy=92px）不认成接缝", 3 not in graph.seam_peers(1),
          f"{sorted(graph.seam_peers(1))}")
    check("真台阶 #1↔#4（dy=92px）不认成接缝", 4 not in graph.seam_peers(1),
          f"{sorted(graph.seam_peers(1))}")


def group_b(graph):
    print("\n[组 B] walk_siblings：同一可行走域")
    sib = graph.walk_siblings(1, 1151.0)
    check("#1@x=1151 的步行域含 #2（真机抖动位置）", 2 in sib, f"{sorted(sib)}")
    check("#1@x=1151 的步行域含自身", 1 in sib)
    sib5 = graph.walk_siblings(5, -424.0)
    check("#5@x=-424 的步行域含 #11（真机抓绳位置）", 11 in sib5, f"{sorted(sib5)}")
    far = graph.walk_siblings(1, 1500.0)
    # 注意：接缝兄弟(x 无关的那部分)永远在集合里 —— 这是刻意的。真正的
    # 约束在调用侧：`find_player_platform` 只在 x∈[x_min-35, x_max+35] 内
    # 才会返回某平台，所以远处的 #2 不可能被"观测"成当前 pid。
    check("#1 的步行域不含无关平台 #87", 87 not in far, f"{sorted(far)}")
    check("x 远离接缝时仍不把别层平台算进来", 4 not in far, f"{sorted(far)}")
    check("步行域永远是纯 int 集合", all(isinstance(i, int) for i in sib))
    check("x 非有限值时安全返回空集", graph.walk_siblings(1, float("nan")) == set())


def group_c(graph):
    print("\n[组 C] PathFSM：兄弟平台切换不算偏离")
    fsm, rc, logs = make_fsm(graph)
    t = 1000.0
    hit = False
    for i in range(12):                      # 0.3s，远超 WALK_OFF_SEC=0.18
        t += 0.025
        if fsm._walk_off_hit(t, 2, 1, 1151.0):
            hit = True
    check("pid=#2 / from=#1 @x=1151 连续 0.3s → 不判偏离", not hit)
    check("只打一条'辨识抖动'日志（不刷屏）",
          sum(1 for x in logs if "辨识抖动" in x) == 1,
          str([x for x in logs if "辨识抖动" in x][:2]))
    check("日志写明是同一可行走域",
          any("可行走域" in x for x in logs),
          str([x for x in logs if "可行走域" in x][:1]))


def group_d(graph):
    print("\n[组 D] PathFSM：真·别层平台仍要判偏离")
    fsm, rc, logs = make_fsm(graph)
    t = 2000.0
    # #1 表面 320 左右、#4 表面 200 左右：差 92px，是真掉层/误登
    first = [fsm._walk_off_hit(t + i * 0.025, 4, 1, 371.0) for i in range(12)]
    check("pid=#4 / from=#1（dy=92px）→ 0.20s 后判偏离", first[-1] is True,
          f"{first}")
    check("第 1 帧不判（单帧毛刺不触发重规划）", first[0] is False)
    check("没有打'辨识抖动'日志", not any("辨识抖动" in x for x in logs))


def main():
    graph = load_graph()
    print(f"地图 101000000：平台 {len(graph.nodes)} 个")
    group_a(graph)
    group_b(graph)
    group_c(graph)
    group_d(graph)
    print(f"\n结果：PASS={PASS}  FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
