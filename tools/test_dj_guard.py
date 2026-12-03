"""test_dj_guard.py - C-205：DOWN_JUMP 起手二次确认 / 无下层止损（离线）

真机症状：底层在**原地反复按 down+jump**（下趴），因为平台归属靠
`DEFAULT_ACCEPT_PX=60` 判定 —— 角色站在 #1 上，但 #3/#4 的判定带也覆盖到，
`from_id` 被认成 #3/#4 → 规划出 DOWN_JUMP → 底下根本没东西可穿。

覆盖：
  A  角色实际站在 #1、边自称从 #3 出发 → **起手取消**，一个键都不按，记失败重规划；
  B  该 x 处已是最低平台（没有更低的层）→ 起手取消，一个键都不按；
  C  起手取消属于拓扑判定，**不能**被"定位冻结"回滚（否则永远学不到这条边不行）；
  D  正常下跳（站的层对、下面有层）不受影响，照常下穿；
  E  失败后 `down` 不残留。

用法：python tools/test_dj_guard.py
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


class FakeNode:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y

    def surface_y_at(self, x):
        return float(self.y)


class FakeEdge:
    def __init__(self, f, t, action, trigger_x=0.0, takeoff_x=None):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.trigger_x = trigger_x
        self.takeoff_x = takeoff_x
        self.ladder_id = None


class FakeDriver:
    def __init__(self):
        self.held = set()
        self.log = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.log.append(("down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.log.append(("up", k))


class FakeGraph:
    """#3(y=150) 窄台 → #1(y=215) 底层；可选"没有底层"。"""

    def __init__(self, with_bottom=True):
        self.nodes = {3: FakeNode(3, -109, -9, 150)}
        if with_bottom:
            self.nodes[1] = FakeNode(1, -400, 400, 215)
        self.ladder_ropes = {}

    def find_path(self, a, b, edge_penalty_fn=None):
        if a == b or b not in self.nodes or a not in self.nodes:
            return []
        return [FakeEdge(a, b, "DOWN_JUMP", trigger_x=-60.0)]


class FakeClimber:
    def __init__(self, drv, graph):
        self.drv = drv
        self.graph = graph
        self.jump_key = "space"
        self.world_fn = None
        self.feet_offset_world = 0.0

    def platform_of(self, world):
        if world is None:
            return None
        x, y = world
        cands = [n for n in self.graph.nodes.values() if n.x_min <= x <= n.x_max]
        if not cands:
            return None
        return min(cands, key=lambda n: abs(n.y - y)).id


def make_fsm(graph, pos, edge=None):
    drv = FakeDriver()
    rc = FakeClimber(drv, graph)
    rc.world_fn = lambda: (pos["x"], pos["y"])
    fsm = PathFSM(graph, rc, lambda: (pos["x"], pos["y"]), log=lambda *a, **k: None)
    fsm.start(1)
    fsm.path = [edge] if edge else []
    fsm.edge = edge
    fsm.state = "JUMP"
    fsm._dj_stage = 0
    return fsm, drv, rc


def tick_n(fsm, n, dt=0.025, hook=None):
    """用**真实时钟**推进（`PathFSM._world()` 的 TTL 用的是 perf_counter，
    喂伪时钟会让世界坐标缓存永不过期）。"""
    for _ in range(n):
        t0 = time.perf_counter()
        fsm.tick(t0)
        if hook is not None:
            hook()
        rest = dt - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)
    return time.perf_counter()


def group_a():
    print("\n[组 A] 站在 #1 却规划出『#3→#1』的下跳 → 起手取消")
    graph = FakeGraph(with_bottom=True)
    pos = {"x": 0.0, "y": 215.0}          # 实际就在底层 #1 上
    fsm, drv, rc = make_fsm(graph, pos, edge=FakeEdge(3, 1, "DOWN_JUMP", trigger_x=-60.0))
    tick_n(fsm, 40)
    pressed = {k for kind, k in drv.log if kind == "down"}
    check("没有任何按键被按下", pressed == set(), str(pressed))
    check("没按过 down", not any(k == "down" for _kind, k in drv.log),
          str(drv.log[:6]))
    check("记了一次边失败", sum(fsm._fails.values()) == 1, str(dict(fsm._fails)))
    check("离开 JUMP 相位（PLAN 重规划 / 已在目标即 DONE）",
          fsm.state in ("PLAN", "DONE"), fsm.state)


def group_b():
    print("\n[组 B] 该 x 处已是最低平台（底下没有层）→ 起手取消")
    graph = FakeGraph(with_bottom=False)
    pos = {"x": -60.0, "y": 150.0}        # 确实站在 #3 上
    fsm, drv, rc = make_fsm(graph, pos, edge=FakeEdge(3, 9, "DOWN_JUMP", trigger_x=-60.0))
    tick_n(fsm, 40)
    pressed = {k for kind, k in drv.log if kind == "down"}
    check("没有任何按键被按下", pressed == set(), str(pressed))
    check("只记一次失败就止损（不反复起手）",
          sum(fsm._fails.values()) == 1, str(dict(fsm._fails)))
    check("没有继续尝试下跳（PLAN=有别的路 / FAIL=无路可走）",
          fsm.state in ("PLAN", "FAIL"), fsm.state)


def group_c():
    print("\n[组 C] 起手取消不能被『定位冻结』回滚（拓扑 ≠ 定位问题）")
    graph = FakeGraph(with_bottom=True)
    pos = {"x": 0.0, "y": 215.0}
    fsm, drv, rc = make_fsm(graph, pos)
    for e in [FakeEdge(3, 1, "DOWN_JUMP"), FakeEdge(3, 2, "DOWN_JUMP"),
              FakeEdge(3, 4, "DOWN_JUMP")]:
        fsm.edge = e
        fsm.path = [e]
        fsm.state = "JUMP"
        fsm._dj_stage = 0
        tick_n(fsm, 3)
    check("3 条不同边的失败都被记下（没被回滚）",
          len(fsm._fails) == 3 and sum(fsm._fails.values()) == 3, str(dict(fsm._fails)))
    check("没误判成定位冻结", fsm.loc_freeze_hits == 0, str(fsm.loc_freeze_hits))


def group_d():
    print("\n[组 D] 正常下跳不受影响（站对层 + 下面有层 → 照常下穿）")
    graph = FakeGraph(with_bottom=True)
    pos = {"x": -60.0, "y": 150.0}
    fsm, drv, rc = make_fsm(graph, pos, edge=FakeEdge(3, 1, "DOWN_JUMP", trigger_x=-60.0))

    def _world_model():
        if pos["y"] == 150.0 and "space" in drv.held:
            pos["y"] = 215.0               # 世界模型：按下 down+jump 后落到 #1

    for _ in range(90):
        tick_n(fsm, 1, hook=_world_model)
        if fsm.state in ("DONE", "FAIL"):
            break
    hit_down = any(k == "down" for kind, k in drv.log)
    check("确实按下了 down（起手确认为真后才按）", hit_down)
    check("边完成 3→1", fsm.stats.edges_done == 1, f"{fsm.stats.edges_done} {fsm.state}")
    check("结束后 down 没残留", "down" not in drv.held, str(drv.held))


def main():
    print("=" * 66)
    print("C-205 DOWN_JUMP 起手护栏离线回归（不需要游戏窗口）")
    print("=" * 66)
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
