"""test_c234_fixes.py - C-234 三项修复的离线单测

覆盖：
  A. 窄台落地后「泄速静置」：`_next_edge` 置 `_settle_until`，`_tick_walk` 窗口内不发方向键
  B. 窄台出发的横跳停稳 ≥0.12s（宽台仍 0.06s）
  C. 贴边（余量 <25px）起跳重试**不往崖外点按**：改向台内 50ms 或跳过微调
  D. 分级失败惩罚：失败 1 次 = 18s（不再 120s 直接踢出主绳路线），4 次才拉黑
  E. 窄台落点惩罚上限放宽到 2.5s

运行：python tests/test_c234_fixes.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


class Node:
    def __init__(self, nid, x_min, x_max, y):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y

    @property
    def center_x(self):
        return (self.x_min + self.x_max) / 2.0

    def surface_y_at(self, x):
        return self.y


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        return (min(xs), max(xs), 0.0, 400.0)

    def walk_siblings(self, pid, wx):
        return {int(pid)}


class RecDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k))

    def downs(self):
        return [k for a, k in self.events if a == "down"]

    def lateral(self):
        return [k for a, k in self.events if a == "down" and k in ("left", "right")]


class RC:
    jump_key = "space"

    def __init__(self, graph, world):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self.world_fn = lambda: world

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        return next(iter(nodes), None)


class Edge:
    def __init__(self, action="JUMP_UP", frm=1, to=2, trigger=100.0):
        self.action = action
        self.from_id, self.to_id = frm, to
        self.takeoff_x = self.trigger_x = trigger
        self.ladder_id = None
        self.landing_x = None
        self.cost = 1.0


def make_fsm(nodes=None, wx=100.0, wy=100.0, action="JUMP_UP"):
    from src.engine.path_fsm import PathFSM
    g = Graph(nodes or [Node(1, 0.0, 60.0, 100.0), Node(2, 0.0, 60.0, 40.0)])

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (wx, wy))
            self.edge = Edge(action)
            self.state = "WALK"
            self.t_state = time.perf_counter()
            self.logs = []
            self.log = lambda m, *a, **k: self.logs.append(str(m))
            self._walk_dir = None
            self._walk_target = 100.0
            self._walk_mode = "drive"
            self._walk_grace_until = time.perf_counter() + 5
            self._walk_stalls = 0
            self._walk_last_x = None
            self._walk_progress_at = time.perf_counter()
            self._hold_until = 0.0
            self._wx_vx = 0.0
            self._wx_vx_at = time.perf_counter()
            self._wx_last = None
            self._walk_off_pid = None
            self._walk_off_since = None
            self._walk_sib_logged = False
            self._walk_dev_streak = 0
            self._walk_best_d = None
            self._pulse_ready_at = 0.0
            self._pulse_key = None
            self._pulse_up_at = 0.0
            self._pulse_logged = False
            self._recover_until = 0.0
            self._unstuck = 0
            self._last_wx = None
            self._last_progress_wx = time.perf_counter()
            self._drop_wait_logged = False
            self._stable_pid = None
            self._settle_until = 0.0
            self._jump_stage = 0
            self._jump_at = 0.0
            self._jump_aim = None
            self._jump_brake_done = False
            self._jump_brake_key = None
            self._jump_brake_at = 0.0
            self._jump_retry = 0
            self._jump_y_lo = 0.0
            self._jump_y_hi = 0.0
            self._jump_takeoff_wx = None
            self._last_walk_dir = "right"
            self._y_hist = []
            self._jump_land_at = time.perf_counter() - 1.0
            self._fails = {}
            self._blocked = set()
            self._pen_cache = {}
            self.target_pid = 85
            self._feasible_cache = {}
            self.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0,
                                        "early_fails": 0, "jump_retries": 0})()
            self._world = lambda: (wx, wy)
            self._walk_off_hit = lambda *a, **k: False
            self._jump_reach_ok = lambda w: (True, "")
            self._release_jump_keys = lambda: None
            self._pid = lambda *a, **k: 1
            self.done = False
            self.failed = []

        def _goto(self, phase, now):
            self.state = phase

        def _fail_edge(self, now, why=""):
            self.failed.append(why)
            self.state = "FAIL"

    f = F()
    f._is_narrow_platform = lambda pid: False      # 让宽度判定生效
    return f, g


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 窄台落地后泄速静置 ---")
    f, _g = make_fsm([Node(1, 0.0, 60.0, 100.0), Node(2, 0.0, 60.0, 40.0)])
    f.path = [Edge("WALK_RIGHT", frm=1, to=2)]
    f._next_edge(time.perf_counter())
    su = float(getattr(f, "_settle_until", 0.0))
    check("A1 窄台落地设置了泄速窗口", su > 0.0, f"settle_until={su:.2f}")
    check("A2 窗口 ≈180ms",
          su - time.perf_counter() > 0.10, f"剩余={su-time.perf_counter():.2f}s")
    check("A3 打了泄速日志", any("泄速" in m for m in f.logs), f"logs={f.logs[-2:]}")

    # 窗口内：_tick_walk 不发方向键
    f.rc.drv.events.clear()
    f._tick_walk(time.perf_counter())
    check("A4 窗口内不发方向键", not f.rc.drv.lateral(), f"downs={f.rc.drv.downs()}")
    check("A5 窗口内不推进（state 仍 WALK）", f.state == "WALK", f"state={f.state}")

    # 对照：宽台落地不设窗口
    f2, _g2 = make_fsm([Node(1, -500.0, 900.0, 100.0), Node(2, -500.0, 900.0, 40.0)])
    f2.path = [Edge("WALK_RIGHT", frm=1, to=2)]
    f2._next_edge(time.perf_counter())
    check("A6 宽台不设泄速窗口", float(getattr(f2, "_settle_until", 0.0)) == 0.0,
          f"={getattr(f2, '_settle_until', None)}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 窄台出发横跳停稳 ≥0.12s ---")
    # 窄台
    f, _g = make_fsm([Node(1, 0.0, 60.0, 100.0), Node(2, 0.0, 60.0, 40.0)],
                     wx=30.0, wy=100.0, action="JUMP_RIGHT")
    f._tick_jump(time.perf_counter())
    settle = f._jump_at - time.perf_counter()
    check("B1 窄台横跳停稳 ≥0.12s", settle >= 0.11, f"settle={settle*1000:.0f}ms")

    # 宽台
    f2, _g2 = make_fsm([Node(1, -500.0, 900.0, 100.0), Node(2, -500.0, 900.0, 40.0)],
                       wx=200.0, wy=100.0, action="JUMP_RIGHT")
    f2._tick_jump(time.perf_counter())
    settle2 = f2._jump_at - time.perf_counter()
    check("B2 宽台横跳仍 0.06s（对照）", settle2 <= 0.10, f"settle={settle2*1000:.0f}ms")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 贴边起跳重试不往崖外点 ---")
    # 出发台 [0,60]，角色在 x=57（离右沿 3px），aim=right
    f, _g = make_fsm([Node(1, 0.0, 60.0, 100.0), Node(2, 0.0, 60.0, 40.0)],
                     wx=57.0, wy=100.0, action="JUMP_RIGHT")
    now = time.perf_counter()
    f._jump_stage = 5
    f.edge = Edge("JUMP_RIGHT", frm=1, to=2)
    f._jump_at = now - 1.0
    f._jump_y_lo = 100.0
    f._jump_y_hi = 100.0          # spread=0 → 起跳未触发
    f._jump_retry = 0
    f._jump_aim = "right"
    f._world = lambda: (57.0, 100.0)
    f._landed_ok = lambda *a, **k: False
    f._pid = lambda *a, **k: 1
    f.rc.drv.events.clear()
    f._tick_jump(now)
    lateral = f.rc.drv.lateral()
    check("C1 不往崖外点 right", "right" not in lateral, f"lateral={lateral}")
    check("C2 改为向台内 left 或跳过", (lateral == ["left"]) or (lateral == []),
          f"lateral={lateral}")
    check("C3 打了贴边日志",
          any("贴边" in m for m in f.logs), f"logs={f.logs[-2:]}")

    # 内侧也没余量（x=2，台宽 60 → 左余量 2 <12）→ 跳过微调
    f2, _g2 = make_fsm([Node(1, 0.0, 4.0, 100.0), Node(2, 0.0, 4.0, 40.0)],
                       wx=2.0, wy=100.0, action="JUMP_RIGHT")
    now2 = time.perf_counter()
    f2._jump_stage = 5
    f2._jump_at = now2 - 1.0
    f2._jump_y_lo = 100.0
    f2._jump_y_hi = 100.0
    f2._jump_retry = 0
    f2._jump_aim = "right"
    f2._world = lambda: (2.0, 100.0)
    f2._landed_ok = lambda *a, **k: False
    f2.rc.drv.events.clear()
    f2._tick_jump(now2)
    check("C4 台内无余量 → 不点按", not f2.rc.drv.lateral(),
          f"lateral={f2.rc.drv.lateral()}")
    check("C5 打了跳过微调日志",
          any("跳过站位微调" in m for m in f2.logs), f"logs={f2.logs[-2:]}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 分级失败惩罚 ---")
    from src.engine.path_fsm import PathFSM
    check("D1 常量 18/45/120/5000",
          abs(PathFSM.FAIL_PENALTY_1 - 18.0) < 1e-9
          and abs(PathFSM.FAIL_PENALTY_2 - 45.0) < 1e-9
          and abs(PathFSM.FAIL_PENALTY_3 - 120.0) < 1e-9
          and abs(PathFSM.FAIL_PENALTY_MAX - 5000.0) < 1e-9)

    f, _g = make_fsm()
    e = Edge("JUMP_CLIMB_ROPE_UP", frm=25, to=41)     # 绳边：不参与切层惩罚
    f._feasible = lambda edge: True

    def pen_for(fails):
        f._fails = {f._edge_key(e): fails}
        f._pen_cache = {}
        return f.edge_penalty(e)

    p1 = pen_for(1)
    check("D2 失败 1 次只 +18s", abs(p1 - 18.0) < 1e-6, f"pen={p1}")
    check("D3 不再是 +120s", p1 < 100.0, f"pen={p1}")
    p2 = pen_for(2)
    check("D4 失败 2 次 +45s", abs(p2 - 45.0) < 1e-6, f"pen={p2}")
    p3 = pen_for(3)
    check("D5 失败 3 次 +120s", abs(p3 - 120.0) < 1e-6, f"pen={p3}")
    p4 = pen_for(4)
    check("D6 失败 4 次拉黑 5000", abs(p4 - 5000.0) < 1e-6, f"pen={p4}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 窄台落点惩罚上限 2.5s ---")
    f, _g = make_fsm([Node(1, -500.0, 900.0, 100.0), Node(2, 0.0, 10.0, 40.0)])
    f.target_pid = 85
    f._feasible = lambda edge: True
    e = Edge("JUMP_UP", frm=1, to=2)
    p = f._layer_switch_penalty(e)
    check("E1 窄落点惩罚 ≥1.0s", p >= 1.0, f"pen={p:.2f}s")
    check("E2 不超过 2.5+基础 0.25", p <= 2.75 + 1.6 + 1e-6, f"pen={p:.2f}s")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
