"""test_takeoff_clamp.py - C-205c：起跳点不得贴边（治"5→4 永远掉回 #1"）

真机案发现场（`logs/_run_c205d.log`）：
    15:15:45 [pathfsm] 边完成 1→5 (JUMP_CLIMB_ROPE_UP)
    15:15:51 [pathfsm] 已落到实体平台 #1 且站稳（0.33s）（wx=397 wy=212 …）
    15:15:51 [pathfsm] 边失败 (5, 4, 'JUMP_RIGHT')：落点不符（期望 #4，实际 #1）
    15:16:21 [pathfsm] WALK 偏离原平台 #5 -> #1（x=379 目标=334）

`#5` 的 x 区间是 [-475, 359]，而边给的 takeoff_x=334 —— 距右沿只剩 25px。
WALK 用"差量按键 + 惯性收尾"，到点后角色还要滑 ~45px（x=379 已出界），
于是先冲出边缘掉进 #5/#4 之间 17px 的缝，起跳键根本没机会生效。

本测试覆盖：
  A  贴边起跳点被夹进「边界内 WALK_EDGE_MARGIN」（#5: 334 → 309）；
  B  平台中部的起跳点原样保留（不干扰正常边）；
  C  窄台（宽度 < 2×margin，箱子/矮台）不夹，否则角色没地方站；
  D  `WALK_*_DROP` 仍要越界（走出边缘是对的），不被夹紧误伤；
  E  节点缺失 / 坐标异常时安全回退。

用法：python tools/test_takeoff_clamp.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.path_fsm import PathFSM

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


# ---------------------------------------------------------------- 桩
class FakeNode:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y

    def surface_y_at(self, x):
        return float(self.y)


class FakeEdge:
    def __init__(self, f, t, action, takeoff_x=0.0, trigger_x=0.0):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.takeoff_x = takeoff_x
        self.trigger_x = trigger_x
        self.ladder_id = None
        self.landing_x = None
        self.landing_x_range = None


class FakeDriver:
    def __init__(self):
        self.held = set()

    def key_down(self, k):
        self.held.add(k)

    def key_up(self, k):
        self.held.discard(k)


class FakeGraph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def find_path(self, a, b, edge_penalty_fn=None):
        return []


class FakeClimber:
    def __init__(self, drv, graph):
        self.drv = drv
        self.graph = graph
        self.jump_key = "space"
        self.world_fn = lambda: (0.0, 0.0)
        self.feet_offset_world = 45.0

    def platform_of(self, world, prefer_pid=None):
        return prefer_pid


def make_fsm(nodes, edge):
    graph = FakeGraph(nodes)
    drv = FakeDriver()
    rc = FakeClimber(drv, graph)
    fsm = PathFSM(graph, rc, rc.world_fn, log=lambda *a, **k: None)
    fsm.start(int(edge.to_id))       # 目标设成 to_id，避免 start 直接 DONE
    fsm.path = [edge]                # 再覆盖成本次要验证的那条边
    return fsm


# ---------------------------------------------------------------- 用例
def case_a_clamp():
    print("\n[组 A] 贴边起跳点被夹进边界内")
    # 真机 #5：x ∈ [-475, 359]，边给 334（距右沿 25px）
    fsm = make_fsm([FakeNode(5, -475, 359, 87), FakeNode(4, 376, 941, 116)],
                   FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=334.0))
    m = PathFSM.WALK_EDGE_MARGIN
    fsm._next_edge(time.perf_counter())
    check("takeoff_x=334 被夹到右沿内 50px",
          fsm._walk_target == 359.0 - m, f"target={fsm._walk_target:.1f}")

    # 反向：贴左沿
    fsm = make_fsm([FakeNode(9, 100, 900, 100), FakeNode(10, -200, 60, 100)],
                   FakeEdge(9, 10, "JUMP_LEFT", takeoff_x=110.0))
    fsm._next_edge(time.perf_counter())
    check("贴左沿的 takeoff_x 被夹到左沿内 50px",
          fsm._walk_target == 100.0 + m, f"target={fsm._walk_target:.1f}")


def case_b_keep():
    print("\n[组 B] 平台中部的起跳点原样保留")
    fsm = make_fsm([FakeNode(5, -475, 359, 87), FakeNode(4, 376, 941, 116)],
                   FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=0.0))
    fsm._next_edge(time.perf_counter())
    check("takeoff_x=0（平台中部）不被改动", fsm._walk_target == 0.0,
          f"target={fsm._walk_target:.1f}")

    fsm = make_fsm([FakeNode(5, -475, 359, 87), FakeNode(4, 376, 941, 116)],
                   FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=300.0))
    fsm._next_edge(time.perf_counter())
    check("takeoff_x=300（仍在安全区内）不被改动", fsm._walk_target == 300.0,
          f"target={fsm._walk_target:.1f}")


def case_c_narrow():
    print("\n[组 C] 窄台不夹（否则角色没地方站）")
    # 宽 60px 的箱子：2×margin=100 > 60 → 不夹
    fsm = make_fsm([FakeNode(7, 500, 560, 100), FakeNode(8, 700, 900, 100)],
                   FakeEdge(7, 8, "JUMP_RIGHT", takeoff_x=545.0))
    fsm._next_edge(time.perf_counter())
    check("60px 宽的矮台不夹紧", fsm._walk_target == 545.0,
          f"target={fsm._walk_target:.1f}")


def case_d_drop():
    print("\n[组 D] WALK_*_DROP 仍要越界（不被误伤）")
    fsm = make_fsm([FakeNode(5, -475, 359, 87), FakeNode(1, -1222, 1540, 297)],
                   FakeEdge(5, 1, "WALK_RIGHT_DROP", takeoff_x=334.0))
    fsm._next_edge(time.perf_counter())
    expect = 334.0 + PathFSM.WALK_DROP_PAST_PX
    check("DROP 边目标 = takeoff_x + 越边步长（不夹紧）",
          abs(fsm._walk_target - expect) < 0.01, f"target={fsm._walk_target:.1f}")

    fsm = make_fsm([FakeNode(5, -475, 359, 87), FakeNode(1, -1222, 1540, 297)],
                   FakeEdge(5, 1, "WALK_LEFT_DROP", takeoff_x=-460.0))
    fsm._next_edge(time.perf_counter())
    check("LEFT_DROP 目标 = takeoff_x - 越边步长",
          abs(fsm._walk_target - (-460.0 - PathFSM.WALK_DROP_PAST_PX)) < 0.01,
          f"target={fsm._walk_target:.1f}")


def case_e_missing():
    print("\n[组 E] 节点缺失 / 坐标异常时安全回退")
    fsm = make_fsm([FakeNode(4, 376, 941, 116)],
                   FakeEdge(99, 4, "JUMP_RIGHT", takeoff_x=334.0))
    fsm._next_edge(time.perf_counter())
    check("from 节点不在图里 → 不夹、原样用", fsm._walk_target == 334.0,
          f"target={fsm._walk_target:.1f}")

    class BadNode(FakeNode):
        def __init__(self):
            super().__init__(5, None, None, 87)

    fsm = make_fsm([BadNode(), FakeNode(4, 376, 941, 116)],
                   FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=334.0))
    fsm._next_edge(time.perf_counter())
    check("x_min/x_max 为 None → 不夹、不抛异常", fsm._walk_target == 334.0,
          f"target={fsm._walk_target:.1f}")


def main():
    print("=" * 66)
    print("C-205c 起跳点夹紧离线回归（不需要游戏窗口）")
    print("=" * 66)
    case_a_clamp()
    case_b_keep()
    case_c_narrow()
    case_d_drop()
    case_e_missing()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
