"""test_jump_reach_guard.py - C-205d：起跳前用真实 surface 复核高度可达性

真机案发现场（`logs/_run_c205e.log`）：
    15:25:11 [pathfsm] 边完成 1→5 (JUMP_CLIMB_ROPE_UP)
    15:25:18 [pathfsm] 边失败 (5, 4, 'JUMP_RIGHT')：落点不符（期望 #4，实际 #5）
    15:25:21 [pathfsm] 边失败 (5, 4, 'JUMP_RIGHT')：落点不符（期望 #4，实际 #5）

`#5` 在图里是 x∈[-475,359]、y=87 的一段，但 `surface_y_at(353)=268` ——
它是 834px 长、高差 181px 的**斜坡**。节点 y 把斜坡拍平，于是规划层算出
"下跳 29px"，实际却是"上跳 130px"，而跳跃顶点只有 77px：这条边永远跳不上去，
角色只是在 #5 上原地白跳（每次约 7s）。

本测试覆盖：
  A  斜坡：节点 y 看着只高 29px，真实 surface 高 130px → 起手取消、零按键、记失败；
  B  正常边（真实高差 < 顶点高）→ 照常起跳；
  C  落点用 `landing_x` 的 surface（不是节点 y）；
  D  取不到节点 / surface 异常 → 不拦（宁放行不误杀）；
  E  非跳跃动作（WALK / DOWN_JUMP / 爬绳）不受影响。

用法：python tools/test_jump_reach_guard.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.path_fsm import PathFSM
from src.engine.jump_model import peak_height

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
class SlopeNode:
    """线性斜坡：x_min 处 y0，x_max 处 y1（真机 #5 的形态）。"""

    def __init__(self, nid, x_min, x_max, y0, y1=None):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y0
        self._y1 = y0 if y1 is None else y1

    def surface_y_at(self, x):
        if self.x_max == self.x_min:
            return float(self.y)
        k = (float(x) - float(self.x_min)) / (float(self.x_max) - float(self.x_min))
        k = max(0.0, min(1.0, k))
        return float(self.y) + (float(self._y1) - float(self.y)) * k


class FakeEdge:
    def __init__(self, f, t, action, takeoff_x=0.0, landing_x=None):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.takeoff_x = takeoff_x
        self.trigger_x = takeoff_x
        self.landing_x = landing_x
        self.ladder_id = None
        self.landing_x_range = None


class FakeDriver:
    def __init__(self):
        self.held = set()
        self.events = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.events.append(("down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.events.append(("up", k))

    def presses(self, key):
        return [k for kind, k in self.events if kind == "down" and k == key]


class FakeGraph:
    def __init__(self, nodes, edges=None):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}
        self._edges = edges or {}

    def find_path(self, a, b, edge_penalty_fn=None):
        e = self._edges.get((a, b))
        return [] if e is None else [e]


class FakeClimber:
    def __init__(self, drv, graph, pos):
        self.drv = drv
        self.graph = graph
        self.jump_key = "space"
        self.feet_offset_world = 45.0
        self._pos = pos

    def platform_of(self, world, prefer_pid=None):
        if world is None:
            return None
        wx, wy = float(world[0]), float(world[1])
        best = None
        for n in self.graph.nodes.values():
            if not (n.x_min - 5 <= wx <= n.x_max + 5):
                continue
            resid = abs(n.surface_y_at(wx) - (wy + self.feet_offset_world))
            if best is None or resid < best[1]:
                best = (int(n.id), resid)
        if best is None or best[1] > 60.0:
            return None
        return best[0]


def make_fsm(nodes, edge, pos):
    graph = FakeGraph(nodes, {(edge.from_id, edge.to_id): edge})
    drv = FakeDriver()
    rc = FakeClimber(drv, graph, pos)
    fsm = PathFSM(graph, rc, lambda: (pos["x"], pos["y"]), log=lambda *a, **k: None)
    fsm.start(int(edge.to_id))
    fsm.path = [edge]
    fsm.edge = edge          # 直接挂上当前边（跳过 _next_edge 的走位准备）
    return fsm, drv


# ---------------------------------------------------------------- 用例
def case_a_slope():
    print("\n[组 A] 斜坡：节点 y 骗人，真实 surface 上跳 130px → 起手取消")
    # 真机 #5：x∈[-475,359]，节点 y=87；x=353 处面在 268（斜坡）
    nodes = [SlopeNode(5, -475, 359, 87, 268), SlopeNode(4, 376, 941, 116)]
    pos = {"x": 353.0, "y": 268.0 - 45.0}
    fsm, drv = make_fsm(nodes, FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=353.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("识别为不可达", ok is False, why)
    check("原因写清目标高 / 顶点高", "目标高" in why and "顶点" in why, why)
    check("顶点高按 77px 口径", abs(peak_height() - 77.0) < 1.0,
          f"peak={peak_height():.1f}")

    # 走一次完整 stage 0：应当取消、不按任何键、记 1 次失败
    fsm._goto("JUMP", time.perf_counter())
    fsm._jump_stage = 0
    fsm._tick_jump(time.perf_counter())
    check("起手取消后没有按跳键", drv.presses("space") == [], f"{drv.presses('space')}")
    # `stats.failures` 的 key 是 `_edge_key()` 的字符串形式
    check("记了 1 次边失败", sum(fsm.stats.failures.values()) == 1,
          f"{fsm.stats.failures}")


def case_b_ok():
    print("\n[组 B] 正常边（真实高差 < 顶点高）→ 照常起跳")
    # 平层或小幅上跳：#1 y=297 → #2 y=250，高差 47px < 77
    nodes = [SlopeNode(1, -1222, 1540, 297), SlopeNode(2, 200, 900, 250)]
    pos = {"x": 400.0, "y": 297.0 - 45.0}
    fsm, drv = make_fsm(nodes, FakeEdge(1, 2, "JUMP_UP", takeoff_x=400.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("可达（放行）", ok is True, why)

    # 下跳（目标更低）永远可达
    nodes = [SlopeNode(3, 0, 800, 100), SlopeNode(1, -1222, 1540, 297)]
    pos = {"x": 400.0, "y": 100.0 - 45.0}
    fsm, _ = make_fsm(nodes, FakeEdge(3, 1, "JUMP_RIGHT", takeoff_x=400.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("下跳放行", ok is True, why)


def case_c_landing_x():
    print("\n[组 C] 落点用 landing_x 的 surface（不是节点 y）")
    # #4 节点 y=116，但 landing_x=900 处面在 300 → 实际是下跳，可达
    nodes = [SlopeNode(5, -475, 359, 87, 268), SlopeNode(4, 376, 941, 116, 300)]
    pos = {"x": 353.0, "y": 268.0 - 45.0}
    fsm, _ = make_fsm(nodes,
                      FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=353.0, landing_x=900.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("用 landing_x=900 的面（300）→ 判可达", ok is True, why)

    # 同一对平台，landing_x=400（面 116）→ 上跳 152px，不可达
    nodes = [SlopeNode(5, -475, 359, 87, 268), SlopeNode(4, 376, 941, 116, 300)]
    fsm, _ = make_fsm(nodes,
                      FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=353.0, landing_x=400.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("landing_x=400 的面（116）→ 判不可达", ok is False, why)


def case_d_unknown():
    print("\n[组 D] 取不到节点 / surface 异常 → 不拦（宁放行不误杀）")
    nodes = [SlopeNode(5, -475, 359, 87, 268)]
    pos = {"x": 353.0, "y": 200.0}
    fsm, _ = make_fsm(nodes, FakeEdge(5, 44, "JUMP_RIGHT", takeoff_x=353.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("to 节点不在图里 → 放行", ok is True, why)

    class Boom(SlopeNode):
        def surface_y_at(self, x):
            raise RuntimeError("boom")

    nodes = [Boom(5, -475, 359, 87), SlopeNode(4, 376, 941, 116)]
    fsm, _ = make_fsm(nodes, FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=353.0), pos)
    ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
    check("surface_y_at 抛异常 → 退回节点 y，不崩", ok is True, why)

    fsm, _ = make_fsm(nodes, FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=353.0), pos)
    ok, why = fsm._jump_reach_ok(None)
    check("没有世界坐标也不崩", ok in (True, False), why)


def case_e_other_actions():
    print("\n[组 E] 非跳跃动作不受影响")
    nodes = [SlopeNode(5, -475, 359, 87, 268), SlopeNode(4, 376, 941, 116)]
    pos = {"x": 353.0, "y": 200.0}
    for act in ("DOWN_JUMP", "WALK_RIGHT", "JUMP_CLIMB_ROPE_UP", "PORTAL"):
        fsm, _ = make_fsm(nodes, FakeEdge(5, 4, act, takeoff_x=353.0), pos)
        ok, why = fsm._jump_reach_ok((pos["x"], pos["y"]))
        check(f"{act} 放行", ok is True, why)


def main():
    print("=" * 66)
    print("C-205d 起跳前高度复核离线回归（不需要游戏窗口）")
    print("=" * 66)
    case_a_slope()
    case_b_ok()
    case_c_landing_x()
    case_d_unknown()
    case_e_other_actions()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
