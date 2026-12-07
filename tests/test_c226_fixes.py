"""test_c226_fixes.py - C-226 「假 HOLD 误杀斜跳 / 对准阈值 / 反锚定门控 / 横跳时序」的离线单测

覆盖：
  A. 起跳后 150ms 锁定窗内**不判**假 HOLD（斜跳空中 Δx=63px 也不误杀）
  B. 锁定窗过后若仍在空中（未落回起跳面）→ 不切 WALK，等落地
  C. 已落地且 |Δx| > 45 → 才判 miss 退回 WALK
  D. 对准阈值 12 → 6：|屏幕差|=8~12px 仍执行起跳前微调
  E. 反锚定门控：HOLD 初期/空中 不锚定；WALK/ALIGN 或已上绳(rise_now 达标) 才锚定
  F. 横跳时序：JUMP_LEFT/RIGHT 用 JUMP_LATERAL_SETTLE(0.06) 且同向充足时预压 0.14s；
     JUMP_UP 仍用 JUMP_SETTLE(0.22)

运行：python tests/test_c226_fixes.py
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


class Rope:
    def __init__(self, x):
        self.x = x


class Anchor:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


def make_session(rope_world_x=224.0, wx=260.0, wy=-666.6, off_edge=-55.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(19, 185.0, 260.0, -662.0)])
    rc = RC(g, (wx, wy))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_world_x, gap_px=200.0)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(300.0), (wx, wy))
    sess._off_edge_dx = off_edge
    sess._settle_done = True
    sess.st.held_dir = None
    sess._goto_called = None
    orig = sess._goto
    sess._goto = lambda phase, now: (setattr(sess, "_goto_called", phase), orig(phase, now))[1]
    return sess, rc


# ---------------------------------------------------------------- A / B / C
def group_abc():
    print("\n--- A/B/C. 假 HOLD 锁定窗与落地判定 ---")
    # A：锁定窗内（grab_lock 还有 0.10s）→ 不判
    sess, _rc = make_session()
    now = time.perf_counter()
    sess.st.phase = "HOLD"
    sess.st.t_phase = now
    sess._grab_lock_until = now + 0.10
    sess._hold_verified = False
    sess._hold_miss = 0
    sess._visual_dx = lambda *a, **k: 63.0          # 斜跳空中首帧
    sess.st.y0_world = -666.6
    sess._tick_hold(now)
    check("A1 锁定窗内不判假 HOLD", getattr(sess, "_hold_miss", 0) == 0,
          f"hold_miss={getattr(sess, '_hold_miss', 0)}")
    check("A2 锁定窗内不切 WALK", sess._goto_called is None, f"goto={sess._goto_called}")

    # B：锁定窗已过，但仍在空中（wy 比 y0 高 60px）→ 不切 WALK
    sess2, _rc2 = make_session()
    now2 = time.perf_counter()
    sess2.st.phase = "HOLD"
    sess2.st.t_phase = now2
    sess2._grab_lock_until = now2 - 0.5
    sess2._hold_verified = False
    sess2._hold_miss = 0
    sess2._visual_dx = lambda *a, **k: 63.0
    sess2.st.y0_world = -666.6
    # y 越小越高 → 空中 = wy 比 y0 更小 60px
    sess2._world = lambda: (260.0, -726.6)
    sess2._sense = lambda now: (Anchor(300.0, 400.0), Rope(300.0), (260.0, -726.6))
    sess2._tick_hold(now2)
    check("B1 空中不切 WALK", sess2._goto_called is None, f"goto={sess2._goto_called}")
    check("B2 记入等待计数", getattr(sess2, "_hold_miss_wait", 0) >= 1,
          f"wait={getattr(sess2, '_hold_miss_wait', 0)}")

    # C：已落地 + |Δx|>45 → 判 miss 退回 WALK
    sess3, _rc3 = make_session()
    now3 = time.perf_counter()
    sess3.st.phase = "HOLD"
    sess3.st.t_phase = now3
    sess3._grab_lock_until = now3 - 0.5
    sess3._hold_verified = False
    sess3._hold_miss = 0
    sess3._grab_retry = 0
    sess3._visual_dx = lambda *a, **k: 63.0
    sess3.st.y0_world = -666.6
    sess3._world = lambda: (260.0, -660.0)          # 已落回（差 6.6px）
    sess3._tick_hold(now3)
    check("C1 落地后 |Δx|>45 才判 miss", getattr(sess3, "_hold_miss", 0) == 1,
          f"hold_miss={getattr(sess3, '_hold_miss', 0)}")
    check("C2 切回 WALK", sess3._goto_called == "WALK", f"goto={sess3._goto_called}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 对准阈值 6px：8~12px 仍要微调 ---")
    sess, rc = make_session(rope_world_x=224.0, wx=230.0, off_edge=0.0)
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._settle_done = False
    sess.st.held_dir = None
    sess._jump_screen_diff = 10.0                   # 10px：旧阈值(12)会跳过，新阈值(6)要修
    sess._jump_world_resid = 0.0
    sess._visual_dx = lambda *a, **k: 10.0
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._tick_jump(time.perf_counter())
    lat = [k for a, k in rc.drv.events if a == "down" and k in ("left", "right")]
    check("D1 屏幕差 10px 仍执行微调", bool(lat), f"lateral={lat}")

    # 对照：5px → 跳过（在 6px 内）
    sess2, rc2 = make_session(rope_world_x=224.0, wx=230.0, off_edge=0.0)
    sess2.st.phase = "JUMP"
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._settle_done = False
    sess2.st.held_dir = None
    sess2._jump_screen_diff = 5.0
    sess2._jump_world_resid = 0.0
    sess2._visual_dx = lambda *a, **k: 5.0
    sess2._pre_adj_room = lambda *a, **k: 300.0
    sess2._tick_jump(time.perf_counter())
    lat2 = [k for a, k in rc2.drv.events if a == "down" and k in ("left", "right")]
    check("D2 屏幕差 5px 跳过微调（对照）", not lat2, f"lateral={lat2}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 反锚定门控 ---")
    # E1：HOLD 初期（未上绳）→ 不锚定
    sess, _rc = make_session()
    sess.st.phase = "HOLD"
    sess.st.held_dir = None
    sess._on_rope = False
    sess._world_bias = 0.0
    sess._reanchor_prev_err = -40.0
    sess._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("E1 HOLD 未上绳不锚定", abs(sess._world_bias) < 1e-9,
          f"bias={sess._world_bias:+.1f}")

    # E2：已上绳（_on_rope=True）→ 允许
    sess2, _rc2 = make_session()
    sess2.st.phase = "HOLD"
    sess2.st.held_dir = None
    sess2._on_rope = True
    sess2._off_edge_dx = 0.0
    sess2._world_bias = 0.0
    sess2._reanchor_prev_err = -40.0
    sess2._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("E2 已上绳允许锚定", abs(sess2._world_bias + 45.0) < 1e-6,
          f"bias={sess2._world_bias:+.1f}")

    # E3：WALK 阶段（站稳）→ 允许
    sess3, _rc3 = make_session()
    sess3.st.phase = "WALK"
    sess3.st.held_dir = None
    sess3._on_rope = False
    sess3._off_edge_dx = 0.0
    sess3._world_bias = 0.0
    sess3._reanchor_prev_err = -40.0
    sess3._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("E3 站稳(WALK)允许锚定", abs(sess3._world_bias + 45.0) < 1e-6,
          f"bias={sess3._world_bias:+.1f}")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 横跳时序 ---")
    from src.engine.path_fsm import PathFSM

    check("F1 JUMP_LATERAL_SETTLE=0.06", abs(PathFSM.JUMP_LATERAL_SETTLE - 0.06) < 1e-9,
          f"={PathFSM.JUMP_LATERAL_SETTLE}")
    check("F2 JUMP_RUNUP_PRE=0.14", abs(PathFSM.JUMP_RUNUP_PRE - 0.14) < 1e-9,
          f"={PathFSM.JUMP_RUNUP_PRE}")
    check("F3 JUMP_UP 仍用 0.22 停稳", abs(PathFSM.JUMP_SETTLE - 0.22) < 1e-9,
          f"={PathFSM.JUMP_SETTLE}")

    g = Graph([Node(1, 0.0, 400.0, 100.0), Node(2, 400.0, 1000.0, 100.0)])

    def run(action, wx=200.0):
        class Edge:
            from_id, to_id = 1, 2
            takeoff_x = trigger_x = 390.0
            ladder_id = None
            landing_x = 700.0        # C-230：远台（dx≈500）才走满额助跑

        Edge.action = action

        class F(PathFSM):
            def __init__(self):
                self.graph = g
                self.rc = RC(g, (wx, 100.0))
                self.edge = Edge()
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
                self._wx_vx = 0.0
                self._last_walk_dir = "right"        # 同向
                self._world = lambda: (wx, 100.0)
                self._jump_reach_ok = lambda w: (True, "")
                self._release_jump_keys = lambda: None
                self._fail_edge = lambda now, why="": None
                self.done = False

        f = F()
        f._tick_jump(time.perf_counter())          # stage0 → 设定 settle
        settle = f._jump_at - time.perf_counter()
        f._jump_at = time.perf_counter() - 0.001  # 直接到点
        t = time.perf_counter()
        f._tick_jump(t)                            # stage1 → 设定 pre
        pre = f._jump_at - t
        return settle, pre, f

    settle_lat, pre_lat, _f = run("JUMP_RIGHT", wx=200.0)
    check("F4 横跳停稳 ≈0.06s（而非 0.22）", settle_lat <= 0.10, f"settle={settle_lat*1000:.0f}ms")
    check("F5 同向充足台面 → 预压 ≈0.14s", pre_lat >= 0.12, f"pre={pre_lat*1000:.0f}ms")

    # C-290：横速已稳且不贴崖沿 → 停稳缩到 JUMP_SETTLE_FAST（0.08s），
    # 不再每条连跳都硬等 0.22s（实机看起来"机械一顿一顿"）
    settle_up, _pre_up, _fu = run("JUMP_UP", wx=200.0)
    check("F6 JUMP_UP 横速稳+不贴沿 → 停稳 0.08s（短停稳）",
          abs(settle_up - 0.08) < 0.01, f"settle={settle_up*1000:.0f}ms")
    # 贴崖沿（wx=390，右侧余量 10px < JUMP_TAP_EDGE_SAFE_PX 25）→ 仍走完整 0.22s
    settle_edge, _pre_edge, _fe = run("JUMP_UP", wx=390.0)
    check("F6b JUMP_UP 贴崖沿 → 停稳 0.22s", settle_edge >= 0.18,
          f"settle={settle_edge*1000:.0f}ms")




# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. 无坐标快速失败（C-226 补充）---")
    from src.engine.path_fsm import PathFSM

    check("G1 WALK_NO_COORD_SEC=2.5", abs(PathFSM.WALK_NO_COORD_SEC - 2.5) < 1e-9,
          f"={PathFSM.WALK_NO_COORD_SEC}")
    check("G2 远小于 WALK_TIMEOUT", PathFSM.WALK_NO_COORD_SEC < PathFSM.WALK_TIMEOUT,
          f"{PathFSM.WALK_NO_COORD_SEC} < {PathFSM.WALK_TIMEOUT}")

    g = Graph([Node(1, 0.0, 400.0, 100.0), Node(2, 0.0, 400.0, 100.0)])

    class Edge:
        action = "JUMP_LEFT"
        from_id, to_id = 1, 2
        takeoff_x = trigger_x = 200.0
        ladder_id = None

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (100.0, 100.0))
            self.edge = Edge()
            self.state = "WALK"
            self.t_state = time.perf_counter() - 3.0      # 已经 3s 没坐标
            self.logs = []
            self.log = lambda m, *a, **k: self.logs.append(str(m))
            self._world = lambda: None
            self._pulse_key = None
            self._walk_grace_until = time.perf_counter() + 5
            self.done = False
            self.failed = None
            self._fail_edge = lambda now, why="": setattr(self, "failed", why)

    f = F()
    f._tick_walk(time.perf_counter())
    check("G3 3s 无坐标 → 立刻判失败", f.failed == "走位期间无坐标", f"failed={f.failed}")

    f2 = F()
    f2.t_state = time.perf_counter() - 1.0                # 只 1s
    f2._tick_walk(time.perf_counter())
    check("G4 1s 无坐标 → 还不判失败", f2.failed is None, f"failed={f2.failed}")


if __name__ == "__main__":
    group_abc()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
