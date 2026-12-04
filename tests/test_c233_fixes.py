"""test_c233_fixes.py - C-233 三项修复的离线单测

覆盖：
  A. `_tick_walk` 残差卡在 (WALK_TOL, pulse_gate] 且 wx 不动：
       - `WALK_STALL_SEC` 后触发停滞脱困（`_walk_mode` 变 pause）
       - 超过 `WALK_TIMEOUT` 后 `_fail_edge("走位超时")`，不再无限空转脉冲
  B. `_next_edge` 重置 `_pulse_logged` / `_pulse_key` / `_pulse_ready_at`（并释放残留键）
  C. 宽台→宽台不再走碎步脉冲（仅窄台启用）
  D. `_tick_inner` 的全局 `EDGE_TIMEOUT` 兜底
  E. `ClimbSession._tick_step_off` 真的按 `step_dir` 轻踏 0.22s 再进静置

运行：python tests/test_c233_fixes.py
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
    def __init__(self, action="JUMP_UP", frm=1, to=2, takeoff=500.0):
        self.action = action
        self.from_id, self.to_id = frm, to
        self.takeoff_x = self.trigger_x = takeoff
        self.ladder_id = None
        self.landing_x = None


NARROW = [Node(1, 0.0, 55.0, 100.0), Node(2, 0.0, 55.0, 40.0)]
WIDE = [Node(1, -1000.0, 1400.0, 100.0), Node(2, -1000.0, 1400.0, 40.0)]


def make_fsm(nodes=None, wx=500.0, target=520.0, action="JUMP_UP"):
    from src.engine.path_fsm import PathFSM
    g = Graph(nodes or NARROW)

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (wx, 100.0))
            self.edge = Edge(action)
            self.state = "WALK"
            self.t_state = time.perf_counter()
            self.logs = []
            self.log = lambda m, *a, **k: self.logs.append(str(m))
            self._walk_dir = None
            self._walk_target = target
            self._walk_mode = "drive"
            self._walk_grace_until = time.perf_counter() + 5
            self._walk_stalls = 0
            self._walk_last_x = None
            self._walk_progress_at = time.perf_counter()
            self._hold_until = 0.0
            self._wx_vx = None
            self._wx_vx_at = None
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
            self.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0})()
            self.rl = None
            self.map_probe = None
            self._map_now = None
            self._map_id0 = None
            self._world = lambda: (wx, 100.0)
            self._walk_off_hit = lambda *a, **k: False
            self.done = False
            self.failed = []
            self.calls = []

        def _goto(self, phase, now):
            self.calls.append(phase)
            self.state = phase

        def _fail_edge(self, now, why=""):
            self.failed.append(why)
            self.state = "FAIL"

        def _pid(self, world=None, prefer_pid=None, allow_to_id=False):
            return 1

    f = F()
    f._is_narrow_platform = lambda pid: (nodes or NARROW) is NARROW
    return f, g


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 脉冲档内卡死 → 停滞脱困 + 超时失败 ---")
    f, _g = make_fsm(NARROW, wx=500.0, target=520.0)      # d=+20 → 脉冲档
    from src.engine.path_fsm import PathFSM
    t0 = f.t_state
    # 模拟"wx 一直不动"的 13 秒，每 0.1s 一拍
    stall_hit = False
    i = 0
    for i in range(1, 140):
        now = t0 + i * 0.1
        f._tick_walk(now)
        if f._walk_stalls >= 1:
            stall_hit = True
        if f.failed:
            break
    check("A1 触发停滞脱困", stall_hit, f"stalls={f._walk_stalls}")
    check("A2 超时后判边失败", bool(f.failed) and "走位超时" in f.failed[0],
          f"failed={f.failed}")
    check("A3 失败发生在 12~13s 内", i * 0.1 <= 13.5, f"t={i*0.1:.1f}s")
    check("A4 没有无限空转（脉冲次数有限）",
          sum(1 for m in f.logs if "窄台脉冲逼近" in m) <= 4,
          f"pulses={sum(1 for m in f.logs if '窄台脉冲逼近' in m)}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. _next_edge 重置脉冲状态 ---")
    f, _g = make_fsm(NARROW)
    f._pulse_key = "right"
    f._pulse_up_at = 123.0
    f._pulse_ready_at = 456.0
    f._pulse_logged = True
    f.path = [Edge("JUMP_UP"), Edge("JUMP_LEFT")]
    f._next_edge(time.perf_counter())
    check("B1 _pulse_key 清空", f._pulse_key is None, f"={f._pulse_key}")
    check("B2 _pulse_up_at 归零", f._pulse_up_at == 0.0, f"={f._pulse_up_at}")
    check("B3 _pulse_ready_at 归零", f._pulse_ready_at == 0.0, f"={f._pulse_ready_at}")
    check("B4 _pulse_logged 复位", f._pulse_logged is False, f"={f._pulse_logged}")
    check("B5 残留脉冲键已释放",
          ("up", "right") in [(a, k) for a, k in f.rc.drv.events],
          f"events={f.rc.drv.events}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 宽台→宽台不再脉冲 ---")
    f, _g = make_fsm(WIDE, wx=500.0, target=520.0)
    f._tick_walk(time.perf_counter())
    check("C1 宽台不产生脉冲键", f._pulse_key is None, f"pulse_key={f._pulse_key}")
    check("C2 也不打脉冲日志", not any("窄台脉冲" in m for m in f.logs),
          f"logs={f.logs[:2]}")

    # 窄台仍会脉冲
    f2, _g2 = make_fsm(NARROW, wx=500.0, target=520.0)
    f2._tick_walk(time.perf_counter())
    check("C3 窄台仍会脉冲（对照）", f2._pulse_key is not None, f"pulse_key={f2._pulse_key}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 全局 EDGE_TIMEOUT 兜底 ---")
    from src.engine.path_fsm import PathFSM
    check("D1 EDGE_TIMEOUT = 32s", abs(PathFSM.EDGE_TIMEOUT - 32.0) < 1e-9,
          f"={PathFSM.EDGE_TIMEOUT}")

    f, _g = make_fsm(NARROW)
    f.state = "JUMP"
    f.t_state = time.perf_counter() - 40.0          # 已超 32s
    f._jump_stage = 0
    f._tick_inner(time.perf_counter())
    check("D2 超时直接判边失败", bool(f.failed), f"failed={f.failed}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. STEP_OFF 真按 step_dir 轻踏 ---")
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(11, 0.0, 400.0, -420.0), Node(21, 0.0, 400.0, -772.0)])
    rc = RC(g, (200.0, -772.0))
    logs = []
    sess = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    sess.start(200.0, gap_px=200.0)
    sess._world = lambda: (200.0, -772.0)
    sess.st.step_dir = "right"
    sess.st.phase = "STEP_OFF"
    sess.st.t_phase = time.perf_counter()
    sess._so_stage = None
    now = time.perf_counter()
    sess._tick_step_off(now)
    downs = [k for a, k in rc.drv.events if a == "down"]
    check("E1 stage0 真的按下了 step_dir", "right" in downs, f"downs={downs}")
    check("E2 进入轻踏阶段", getattr(sess, "_so_stage", None) == 0.5,
          f"stage={getattr(sess, '_so_stage', None)}")
    # 未到 0.22s 不松键
    sess._tick_step_off(now + 0.10)
    ups = [k for a, k in rc.drv.events if a == "up" and k == "right"]
    check("E3 0.10s 未松键", not ups, f"ups={ups}")
    # 到点松键并进静置
    sess._tick_step_off(now + 0.24)
    ups = [k for a, k in rc.drv.events if a == "up" and k == "right"]
    check("E4 0.22s 后松键", bool(ups), f"ups={ups}")
    check("E5 进入静置观察 (stage 1)", getattr(sess, "_so_stage", None) == 1,
          f"stage={getattr(sess, '_so_stage', None)}")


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
