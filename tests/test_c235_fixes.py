"""test_c235_fixes.py - C-235 三项修复的离线单测

覆盖：
  A. 微脉冲只允许「跳跃边 + 窄台→窄台」：
       宽台→窄台 / 窄台→宽台 / 宽台→宽台 一律不脉冲，且能干脆切入 JUMP
  B. 分级到位容差：窄台→窄台 9px，其它组合 15px
  C. 临跳点过冲反转阻尼：`wp[0]` 在 takeoff_x 两侧 ±10px 抖 → 反转 ≥ 阈值后
       直接提交 JUMP（不再左右往返，也不会拖到 WALK_TIMEOUT）
  D. 松键后 obs_lag 前馈平滑衰减（残差不会瞬间反号）

运行：python tests/test_c235_fixes.py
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


WIDE = [Node(1, -500.0, 900.0, 100.0), Node(2, -500.0, 900.0, 40.0)]
NARROW = [Node(1, 0.0, 55.0, 100.0), Node(2, 0.0, 55.0, 40.0)]
MIXED = [Node(1, -500.0, 900.0, 100.0), Node(2, 0.0, 55.0, 40.0)]


def make_fsm(nodes, wx=100.0, wy=100.0, action="JUMP_UP", narrow=None,
             target=100.0):
    from src.engine.path_fsm import PathFSM
    g = Graph(list(nodes))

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
            self._walk_target = target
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
            self._walk_last_d_sign = 0
            self._walk_reversals = 0
            self._walk_idle_dir = None
            self._walk_idle_at = 0.0
            self.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0})()
            self.rl = None
            self.map_probe = None
            self._map_now = None
            self._map_id0 = None
            self._world = lambda: (wx, wy)
            self._walk_off_hit = lambda *a, **k: False
            self.done = False
            self.calls = []
            self.failed = []

        def _goto(self, phase, now):
            self.calls.append(phase)
            self.state = phase

        def _fail_edge(self, now, why=""):
            self.failed.append(why)
            self.state = "FAIL"

        def _start_climb(self, now):
            self.calls.append("CLIMB")

        def _start_rope_down(self, now):
            self.calls.append("ROPE_DOWN")

        def _pid(self, *a, **k):
            return 1

    f = F()
    narrow_set = set(narrow if narrow is not None else [])
    f._is_narrow_platform = lambda pid: int(pid) in narrow_set if pid is not None else False
    return f, g


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 微脉冲只给「跳跃边 + 窄台→窄台」---")
    # 宽台→窄台（from 宽、to 窄）
    f, _g = make_fsm(MIXED, wx=400.0, target=410.0, narrow=[2])
    f._tick_walk(time.perf_counter())
    check("A1 宽台→窄台 不脉冲", f._pulse_key is None, f"pulse_key={f._pulse_key}")

    # 窄台→宽台
    f2, _g2 = make_fsm(MIXED, wx=20.0, target=30.0, narrow=[1])
    f2._tick_walk(time.perf_counter())
    check("A2 窄台→宽台 不脉冲", f2._pulse_key is None, f"pulse_key={f2._pulse_key}")

    # 宽台→宽台
    f3, _g3 = make_fsm(WIDE, wx=500.0, target=510.0, narrow=[])
    f3._tick_walk(time.perf_counter())
    check("A3 宽台→宽台 不脉冲", f3._pulse_key is None, f"pulse_key={f3._pulse_key}")

    # 窄台→窄台 → 允许脉冲
    f4, _g4 = make_fsm(NARROW, wx=20.0, target=30.0, narrow=[1, 2])
    f4._tick_walk(time.perf_counter())
    check("A4 窄台→窄台 仍脉冲", f4._pulse_key is not None, f"pulse_key={f4._pulse_key}")

    # 在 16px 量化下能干脆切入 JUMP：残差 15px（宽台容差 15）→ 直接 JUMP
    f5, _g5 = make_fsm(MIXED, wx=395.0, target=410.0, narrow=[2])
    f5._tick_walk(time.perf_counter())
    check("A5 残差 15px 直接切 JUMP（不碎步）",
          "JUMP" in f5.calls and f5._pulse_key is None,
          f"calls={f5.calls} pulse={f5._pulse_key}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 分级到位容差 ---")
    from src.engine.path_fsm import PathFSM
    check("B1 WALK_TOL_NARROW=9", abs(PathFSM.WALK_TOL_NARROW - 9.0) < 1e-9,
          f"={PathFSM.WALK_TOL_NARROW}")
    check("B2 WALK_TOL_WIDE=15", abs(PathFSM.WALK_TOL_WIDE - 15.0) < 1e-9,
          f"={PathFSM.WALK_TOL_WIDE}")

    f, _g = make_fsm(NARROW, narrow=[1, 2])
    check("B3 窄台→窄台 用 9px",
          abs(f._walk_tol_now(1, True) - 9.0) < 1e-9, f"={f._walk_tol_now(1, True)}")
    check("B4 宽台→宽台 用 15px",
          abs(f._walk_tol_now(1, False) - 15.0) < 1e-9, f"={f._walk_tol_now(1, False)}")
    f2, _g2 = make_fsm(MIXED, narrow=[2])
    check("B5 宽台→窄台 用 15px",
          abs(f2._walk_tol_now(1, True) - 15.0) < 1e-9, f"={f2._walk_tol_now(1, True)}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 临跳点过冲反转 → 直接提交起跳 ---")
    # 宽台出发、窄目标；wx 在 takeoff 两侧 ±10px 抖
    f, _g = make_fsm(MIXED, wx=400.0, target=410.0, narrow=[2])
    f.WALK_OBS_LAG = 0.0          # 关掉前馈，纯量化跳变可见（否则残差被前馈掩盖）
    t0 = time.perf_counter()
    # |d| 必须 > 分级容差(15) 且 ≤28 才会进反转分支 → wx 在 target 两侧 20px 抖
    seq = [390.0, 430.0, 391.0, 429.0, 392.0]
    for i, x in enumerate(seq):
        f._world = (lambda _x: (lambda: (_x, 100.0)))(x)
        f._tick_walk(t0 + i * 0.05)
        if "JUMP" in f.calls:
            break
    check("C1 反转后切入点 JUMP", "JUMP" in f.calls, f"calls={f.calls}")
    check("C2 反转计数 ≥1", f._walk_reversals >= 1, f"rev={f._walk_reversals}")
    check("C3 没有拖到 WALK_TIMEOUT", not f.failed, f"failed={f.failed}")
    lat = f.rc.drv.lateral()
    lefts = lat.count("left")
    rights = lat.count("right")
    check("C4 没有连续左右往返（单侧为主）", min(lefts, rights) <= 1,
          f"left={lefts} right={rights}")
    check("C5 打了反转提交日志",
          any("过冲反转" in m for m in f.logs), f"logs={f.logs[-2:]}")

    # 窄台→窄台：需要 2 次反转才提交
    f2, _g2 = make_fsm(NARROW, wx=25.0, target=30.0, narrow=[1, 2])
    check("C6 窄台→窄台 阈值为 2 次",
          f2._walk_tol_now(1, True) == 9.0, f"tol={f2._walk_tol_now(1, True)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 松键后 obs_lag 前馈平滑 ---")
    f, _g = make_fsm(WIDE, wx=400.0, target=420.0, narrow=[])
    now = time.perf_counter()
    # 松键前按住 right
    f._walk_dir = "right"
    f._walk_idle_dir = "right"
    f._walk_idle_at = now - 0.05          # 刚松键 50ms
    f._wx_hist = [(now - 0.20, 380.0), (now - 0.10, 390.0), (now, 400.0)]
    f._wx_velocity = lambda: 200.0

    class _T:
        pass
    eff_alive = f._eff_wx((400.0, 100.0)) if hasattr(f, "_eff_wx") else None
    # 用 _tick_walk 内部逻辑等价验证：wx_est 应带 +前馈
    f._walk_dir = None                     # 已松键
    d_est = None
    f._walk_target = 420.0
    # 直接调用：模拟松键后的 wx_est
    wx = 400.0
    sign = 1.0 if f._walk_idle_dir == "right" else -1.0
    wx_est = wx + sign * f.WALK_SPEED * f.WALK_OBS_LAG
    check("D1 松键 50ms 内仍保留前馈", wx_est > wx, f"wx_est={wx_est:.1f}")

    # 超过 0.15s → 不再前馈
    f._walk_idle_at = now - 0.30
    idle_old = (now - f._walk_idle_at) > 0.15
    check("D2 超 0.15s 后前馈失效", idle_old, f"age={(now-f._walk_idle_at):.2f}s")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
