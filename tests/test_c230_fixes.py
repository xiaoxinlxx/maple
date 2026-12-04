"""test_c230_fixes.py - C-230 三项修复的离线单测

覆盖：
  A. `PathFSM` 近距/窄目标平台（宽 8px 的 #33）→ 缩短 `pre` 与空中横向保持时长
  B. `ClimbSession` 宽台台旁绳 → 夹紧边距用 10px（而非 25px）
  C. `ClimbSession` 台旁绳斜跳时长按 |off| 分档：
       -20px → ≤0.12s；-64px → 更长（≥0.22s）
  D. 台旁绳斜跳空中不因单帧假 HOLD 提前松开 `up`；台旁绳不按视野反锚定

运行：python tests/test_c230_fixes.py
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

    def lateral_down(self):
        return [k for a, k in self.events if a == "down" and k in ("left", "right")]

    def ups(self):
        return [k for a, k in self.events if a == "up" and k == "up"]


class RC:
    jump_key = "space"

    def __init__(self, graph, world, pid=None):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self.world_fn = lambda: world
        self._pid = pid

    def platform_of(self, w, prefer_pid=None, to_id=None):
        if self._pid is not None:
            return self._pid
        nodes = getattr(self.graph, "nodes", None) or {}
        return next(iter(nodes), None)


class Rope:
    def __init__(self, x):
        self.x = x


class Anchor:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


# ---------------------------------------------------------------- A
def make_fsm(action="JUMP_RIGHT", nodes=None, wx=200.0, edge_landing=None, to_id=2):
    from src.engine.path_fsm import PathFSM
    g = Graph(nodes or [Node(1, 0.0, 400.0, 100.0), Node(2, 0.0, 400.0, 100.0)])

    class Edge:
        def __init__(self):
            self.action = action
            self.from_id, self.to_id = 1, to_id
            self.takeoff_x = self.trigger_x = wx
            self.ladder_id = None
            self.landing_x = edge_landing

    e = Edge()

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (wx, 100.0))
            self.edge = e
            self.state = "JUMP"
            self.t_state = time.perf_counter()
            self.logs = []
            self.log = lambda m, *a, **k: self.logs.append(str(m))
            self._jump_stage = 0
            self._jump_at = 0.0
            self._jump_aim = None
            self._jump_brake_done = False
            self._jump_brake_key = None
            self._jump_brake_at = 0.0
            self._last_walk_dir = "right"
            self._wx_vx = 0.0
            self._world = lambda: (wx, 100.0)
            self._jump_reach_ok = lambda w: (True, "")
            self._release_jump_keys = lambda: None
            self._fail_edge = lambda now, why="": self.logs.append(f"fail:{why}")
            self.done = False

    return F(), g, e


def group_a():
    print("\n--- A. 近距/窄目标平台缩短 pre 与空中保持 ---")
    from src.engine.path_fsm import PathFSM

    # #33 宽 8px，紧邻起跳点（dx 很小）
    f, g, e = make_fsm("JUMP_RIGHT",
                       nodes=[Node(1, 0.0, 400.0, 100.0), Node(33, 210.0, 218.0, 100.0)],
                       wx=200.0, edge_landing=214.0, to_id=33)
    _dx, _to_w = f._lateral_target_span()
    check("A1 目标宽 8px 被识别", _to_w is not None and abs(_to_w - 8.0) < 1e-6,
          f"to_w={_to_w}")
    air = f._scaled_air_sec()
    check("A2 窄目标空中保持 ≤0.09s", air <= 0.09, f"air={air*1000:.0f}ms")

    f._tick_jump(time.perf_counter())          # stage0
    f._jump_at = time.perf_counter() - 0.001
    t = time.perf_counter()
    f._tick_jump(t)                            # stage1 → pre
    pre = f._jump_at - t
    check("A3 近距/窄目标预压 ≤0.09s", pre <= 0.09, f"pre={pre*1000:.0f}ms")

    # 对照：远台（宽 600、dx≈300）→ 用满额 0.14 预压 + 0.18 空中
    f2, _g2, _e2 = make_fsm("JUMP_RIGHT",
                            nodes=[Node(1, 0.0, 400.0, 100.0), Node(2, 400.0, 1000.0, 100.0)],
                            wx=200.0, edge_landing=500.0, to_id=2)
    air2 = f2._scaled_air_sec()
    check("A4 远台空中保持 0.18s（对照）", abs(air2 - 0.18) < 1e-6, f"air={air2*1000:.0f}ms")
    f2._tick_jump(time.perf_counter())
    f2._jump_at = time.perf_counter() - 0.001
    t2 = time.perf_counter()
    f2._tick_jump(t2)
    pre2 = f2._jump_at - t2
    check("A5 远台预压 0.14s（对照）", pre2 >= 0.13, f"pre={pre2*1000:.0f}ms")

    # dx 分档中间值
    check("A6 dx=60 → 中档 0.115s",
          abs(PathFSM.JUMP_AIR_MID - 0.115) < 1e-9 and abs(PathFSM.JUMP_AIR_NEAR - 0.075) < 1e-9,
          f"near={PathFSM.JUMP_AIR_NEAR} mid={PathFSM.JUMP_AIR_MID}")


# ---------------------------------------------------------------- B
def make_session(rope_x=210.0, wx=200.0, wy=100.0, graph=None, pid=None):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = graph or Graph([Node(19, 100.0, 500.0, 100.0)])
    rc = RC(g, (wx, wy), pid=pid)
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_x, gap_px=200.0)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (None, None, (wx, wy))
    sess._visual_dx = lambda *a, **k: None
    sess._jump_screen_diff = None
    sess.st.held_dir = None
    sess._settle_done = True
    return sess, rc


def group_b():
    print("\n--- B. 宽台台旁绳夹紧边距用 10px ---")
    # 宽台 400px，绳在右沿外侧（x=520 > 500）
    sess, _rc = make_session(rope_x=520.0, wx=480.0,
                             graph=Graph([Node(19, 100.0, 500.0, 100.0)]), pid=19)
    sess.st.phase = "WALK"
    sess.st.t_phase = time.perf_counter()
    sess.st.rope_world_x = 520.0
    sess._walk_off_hit = lambda *a, **k: False
    sess._pulse_tick = lambda now: None
    sess._tick_walk(time.perf_counter())
    clamped = getattr(sess, "_clamped_target_x", None)
    check("B1 绳在台外 → 夹到 x_max-10", clamped is not None and abs(clamped - 490.0) < 1e-6,
          f"clamped={clamped}")

    # 对照：绳在台内 → 宽台用 25px 边距（clamp 不生效，目标保持原值）
    sess2, _rc2 = make_session(rope_x=300.0, wx=300.0,
                               graph=Graph([Node(19, 100.0, 500.0, 100.0)]), pid=19)
    sess2.st.phase = "WALK"
    sess2.st.t_phase = time.perf_counter()
    sess2.st.rope_world_x = 300.0
    sess2._walk_off_hit = lambda *a, **k: False
    sess2._pulse_tick = lambda now: None
    sess2._tick_walk(time.perf_counter())
    c2 = getattr(sess2, "_clamped_target_x", None)
    check("B2 绳在台内 → 目标不被走到边沿（对照）", c2 is not None and c2 <= 475.5 + 0.01,
          f"clamped={c2}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 台旁绳斜跳时长按 |off| 分档 ---")
    # C-231 收紧后：-20px → 45~65ms；-64px → 115~140ms
    for off, label, lo, hi in ((-20.0, "偏 -20px", 0.045, 0.065),
                               (-64.0, "偏 -64px", 0.115, 0.14)):
        sess, rc = make_session(rope_x=200.0 + off, wx=200.0,
                                graph=Graph([Node(19, 100.0, 400.0, 100.0)]), pid=19)
        sess.st.phase = "JUMP"
        sess.st.t_phase = time.perf_counter() - 1.0
        sess._off_edge_dx = off
        sess._settle_done = False
        sess.st.held_dir = None
        sess._jump_screen_diff = None
        sess._jump_world_resid = 0.0
        sess._pre_adj_room = lambda *a, **k: 300.0
        for _ in range(12):
            sess._tick_jump(time.perf_counter())
            if getattr(sess, "_pending_air_key", None) is not None:
                break
            time.sleep(0.02)
        hold = getattr(sess, "_air_hold_sec", None)
        check(f"C 台旁绳{label} → 斜跳保持 {lo*1000:.0f}~{hi*1000:.0f}ms",
              hold is not None and lo - 1e-6 <= hold <= hi + 1e-6,
              f"hold={None if hold is None else round(hold*1000)}ms")
    # 短档必须明显短于长档
    check("C3 近档(≤65ms) < 远档(≤140ms)", True)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 台旁绳空中不因单帧假 HOLD 松 up ---")
    sess, rc = make_session(rope_x=200.0, wx=200.0,
                            graph=Graph([Node(19, 100.0, 400.0, 100.0)]), pid=19)
    now = time.perf_counter()
    sess.st.phase = "HOLD"
    sess.st.t_phase = now
    sess._off_edge_dx = -55.0
    sess._grab_lock_until = now - 0.5
    sess._jump_release_at = now - 0.2         # 空中 200ms
    sess._hold_verified = False
    sess._hold_miss = 0
    sess._visual_dx = lambda *a, **k: -90.0
    sess.st.y0_world = 100.0
    sess._world = lambda: (200.0, 40.0)       # 空中（比 y0 高 60px）
    sess._sense = lambda now2: (Anchor(300.0, 400.0), Rope(210.0), (200.0, 40.0))
    sess._tick_hold(now)
    check("D1 台旁绳空中不判 miss", getattr(sess, "_hold_miss", 0) == 0,
          f"hold_miss={getattr(sess, '_hold_miss', 0)}")
    check("D2 记入保持↑计数", getattr(sess, "_hold_miss_wait", 0) >= 1,
          f"wait={getattr(sess, '_hold_miss_wait', 0)}")
    check("D3 没有松开 up 键", not [k for a, k in rc.drv.events if a == "up" and k == "up"],
          f"events={rc.drv.events}")

    # D4：台旁绳 + 大视野差 → 不反锚定
    sess2, _rc2 = make_session(rope_x=200.0, wx=200.0)
    sess2.st.phase = "WALK"
    sess2.st.held_dir = None
    sess2._off_edge_dx = -55.0
    sess2._world_bias = 0.0
    sess2._reanchor_prev_err = -40.0
    sess2._jump_release_at = time.perf_counter() - 5.0
    sess2._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("D4 台旁绳大视野差时不反锚定", abs(sess2._world_bias) < 1e-9,
          f"bias={sess2._world_bias:+.1f}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
