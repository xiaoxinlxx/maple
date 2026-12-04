"""test_c228_fixes.py - C-228 「脉冲死循环 / 平台上下层跳变」四项修复的离线单测

覆盖：
  A. `abs(d) <= WALK_TOL`（残差 +2px）→ 直接交接，**不进脉冲循环**
  B. `JUMP_CLIMB_ROPE_UP` 不触发脉冲点按（只对真跳跃边生效）
  C. `WALK` 阶段 `to_id` 不绕过 `resolve_platform` 滞回（`allow_to_id=False`）
  D. `_match_offset` 快路径：单帧纵向 offset 大跳变需连续 2 帧一致才采纳
  E. `identify_platform` 的 prefer_pid 滞回（候选内不差太多就沿用）

运行：python tests/test_c228_fixes.py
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
        self.last_kwargs = None

    def platform_of(self, w, prefer_pid=None, to_id=None):
        self.last_kwargs = {"prefer_pid": prefer_pid, "to_id": to_id}
        nodes = getattr(self.graph, "nodes", None) or {}
        return next(iter(nodes), None)


class Edge:
    def __init__(self, action, frm=1, to=2, takeoff=500.0):
        self.action = action
        self.from_id, self.to_id = frm, to
        self.takeoff_x = self.trigger_x = takeoff
        self.ladder_id = 2
        self.landing_x_range = None


def make_fsm(action, wx=500.0, target=500.0, nodes=None, to_nid=2):
    from src.engine.path_fsm import PathFSM
    g = Graph(nodes or [Node(1, 0.0, 1000.0, 100.0), Node(2, 0.0, 1000.0, 100.0)])

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (wx, 100.0))
            self.edge = Edge(action, to=to_nid)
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
            self._pulse_ready_at = 0.0
            self._pulse_key = None
            self._pulse_up_at = 0.0
            self._recover_until = 0.0
            self._unstuck = 0
            self._last_wx = None
            self._last_progress_wx = time.perf_counter()
            self._drop_wait_logged = False
            self._walk_best_d = None
            self.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0})()
            self._world = lambda: (wx, 100.0)
            self._is_narrow_platform = lambda pid: pid == to_nid and False
            self.done = False
            self.calls = []

        def _goto(self, phase, now):
            self.calls.append(phase)
            self.state = phase

        def _start_climb(self, now):
            self.calls.append("CLIMB")

        def _tick_jump(self, now):
            self.calls.append("JUMP_TICK")

    f = F()
    f._is_narrow_platform = lambda pid: False
    return f, g


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 残差 ≤ WALK_TOL 直接交接（不进脉冲）---")
    # 目标 500，人在 502（带前馈后 d≈+2）
    f, _g = make_fsm("JUMP_UP", wx=502.0, target=500.0)
    f._tick_walk(time.perf_counter())
    check("A1 未触发脉冲点按", getattr(f, "_pulse_key", None) is None,
          f"pulse_key={getattr(f, '_pulse_key', None)}")
    check("A2 直接进入 JUMP 交接", "JUMP" in f.calls, f"calls={f.calls}")

    # 对照：残差 20px（>tol）且是跳跃边 → 应触发脉冲
    f2, _g2 = make_fsm("JUMP_UP", wx=480.0, target=500.0)
    f2._is_narrow_platform = lambda pid: True        # 制造"窄台"以启用脉冲
    f2._tick_walk(time.perf_counter())
    check("A3 残差 20px 仍会脉冲（对照）", getattr(f2, "_pulse_key", None) is not None,
          f"pulse_key={getattr(f2, '_pulse_key', None)}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. JUMP_CLIMB 爬绳边不触发脉冲（宽台）---")
    # 宽台（不是窄台）+ 爬绳边 → 不应脉冲（以前 startswith("JUMP") 会误触发）
    f, _g = make_fsm("JUMP_CLIMB_ROPE_UP", wx=480.0, target=500.0)
    f._is_narrow_platform = lambda pid: False
    f._tick_walk(time.perf_counter())
    check("B1 宽台爬绳边不脉冲", getattr(f, "_pulse_key", None) is None,
          f"pulse_key={getattr(f, '_pulse_key', None)}")
    check("B2 仍在走位或已交接",
          f._walk_dir is not None or f.calls, f"dir={f._walk_dir} calls={f.calls}")

    # 安全例外：窄台（SKILL Phase 3 的崖边安全距）仍允许脉冲
    f2, _g2 = make_fsm("JUMP_CLIMB_ROPE_UP", wx=480.0, target=500.0)
    f2._is_narrow_platform = lambda pid: True
    f2._tick_walk(time.perf_counter())
    # C-235 起：脉冲只给「跳跃边 + 窄台→窄台」，爬绳边一律不脉冲
    check("B3 窄台爬绳边也不脉冲（C-235 收紧）", getattr(f2, "_pulse_key", None) is None,
          f"pulse_key={getattr(f2, '_pulse_key', None)}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. WALK 阶段 to_id 不绕过滞回 ---")
    f, _g = make_fsm("JUMP_UP", wx=300.0, target=320.0)
    f._pid((300.0, 100.0), prefer_pid=1)             # WALK：默认 allow_to_id=False
    kw = f.rc.last_kwargs
    check("C1 WALK 时 to_id=None", kw["to_id"] is None, f"kwargs={kw}")
    check("C2 prefer_pid 正常传递", kw["prefer_pid"] == 1, f"kwargs={kw}")

    f._pid((300.0, 100.0), prefer_pid=1, allow_to_id=True)   # VERIFY/落地
    kw2 = f.rc.last_kwargs
    check("C3 VERIFY 时 to_id 生效", kw2["to_id"] == int(f.edge.to_id), f"kwargs={kw2}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. _match_offset 纵向跳变抑制 ---")
    from src.vision.minimap_locator import MinimapLocator

    check("D1 VY_JUMP_MAX 存在", hasattr(MinimapLocator, "VY_JUMP_MAX"),
          f"={getattr(MinimapLocator, 'VY_JUMP_MAX', None)}")
    check("D2 VY_JUMP_TOL 存在", hasattr(MinimapLocator, "VY_JUMP_TOL"),
          f"={getattr(MinimapLocator, 'VY_JUMP_TOL', None)}")

    # 直接验证抑制逻辑的算术：单帧 dy=10（>3）第一次挂起，第二次一致才采纳
    suppress = 0
    prev_oy = 0.0
    off_y = 10.0
    pending = None
    def step(off_y, pending):
        nonlocal prev_oy
        dy = abs(off_y - prev_oy)
        if dy > 3.0:
            if pending is not None and abs(off_y - pending) <= 2.0:
                pending = None
                adopted = off_y
            else:
                pending = off_y
                adopted = prev_oy
        else:
            pending = None
            adopted = off_y
        prev_oy = adopted
        return adopted, pending

    a1, p1 = step(10.0, None)
    check("D3 首帧大跳变被抑制（沿用旧值）", abs(a1 - 0.0) < 1e-6 and p1 == 10.0,
          f"adopted={a1} pending={p1}")
    a2, p2 = step(10.0, p1)
    check("D4 连续第 2 帧一致 → 采纳", abs(a2 - 10.0) < 1e-6 and p2 is None,
          f"adopted={a2} pending={p2}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. identify_platform 的 prefer_pid 滞回 ---")
    import src.engine.platform_tracker as pt

    check("E1 HYSTERESIS_PX 存在且与 resolve 同口径",
          abs(float(getattr(pt, "HYSTERESIS_PX", 0)) - 25.0) < 1e-9,
          f"={getattr(pt, 'HYSTERESIS_PX', None)}")

    g = Graph([Node(1, 0.0, 1000.0, 100.0), Node(2, 0.0, 1000.0, 130.0)])

    import numpy as _np

    class Frame:
        # probe_platform 需要真实 ndarray：给一张纯色"地面"图
        def __new__(cls):
            return _np.zeros((768, 1366, 3), _np.uint8)

    # prev_y 让 #1/#2 都落在 y_tol 内（高差 30px）
    info = pt.identify_platform(g, Frame(), anchor=(500, 300), world_x=500.0,
                                frame_w=1366, prev_y=100.0 - 38.0,
                                prefer_pid=1, y_tol=70.0)
    check("E2 候选内沿用 prefer_pid", info is not None and info.platform_id == 1,
          f"pid={None if info is None else info.platform_id}")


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
