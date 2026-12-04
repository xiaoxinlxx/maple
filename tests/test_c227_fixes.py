"""test_c227_fixes.py - C-227 「绳下来回走动 / 小碎步过多」四项修复的离线单测

覆盖：
  A. 150ms 起跳锁定期内不误判假 HOLD（复用 C-226 语义，回归保护）
  B. 扫绳重抓轮次：与 `_scan_prev_dir` 反向的 `_pre_adj` 被跳过（不再拉回原地）
  C. `|Δx|` 8~12px 仍执行微修正；宽台 ≤8px 直接起跳；`_pre_adj` 上限 = 2
  D. 起跳/扫绳刚结束的停稳窗内 `_reanchor_world_x` 不更新 `_world_bias`

运行：python tests/test_c227_fixes.py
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


WIDE = Graph([Node(19, 100.0, 500.0, 100.0)])      # 宽台 400px
NARROW = Graph([Node(19, 185.0, 245.0, 100.0)])    # 窄台 60px


def make_session(graph=WIDE, rope_world_x=300.0, wx=300.0, wy=100.0, off_edge=0.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    rc = RC(graph, (wx, wy))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_world_x, gap_px=200.0)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(300.0), (wx, wy))
    sess._off_edge_dx = off_edge
    sess._settle_done = True
    sess.st.held_dir = None
    return sess, rc


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 150ms 锁定窗内不误判假 HOLD ---")
    sess, _rc = make_session()
    now = time.perf_counter()
    sess.st.phase = "HOLD"
    sess.st.t_phase = now
    sess._grab_lock_until = now + 0.12          # 仍在锁定窗内
    sess._hold_verified = False
    sess._hold_miss = 0
    sess._visual_dx = lambda *a, **k: 80.0
    sess.st.y0_world = 100.0
    sess._tick_hold(now)
    check("A1 锁定窗内不判假 HOLD", getattr(sess, "_hold_miss", 0) == 0,
          f"hold_miss={getattr(sess, '_hold_miss', 0)}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 扫绳后不做反向微修正 ---")
    # 扫绳方向 left，起跳前视野要求 right（相反）→ 必须跳过
    sess, rc = make_session(rope_world_x=300.0, wx=290.0)
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._settle_done = False
    sess._grab_retry = 1
    sess._scan_prev_dir = "left"
    sess._jump_screen_diff = None
    sess._jump_world_resid = 0.0
    sess._visual_dx = lambda *a, **k: +40.0      # 想往右修
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._tick_jump(time.perf_counter())
    lat = rc.drv.lateral_down()
    check("B1 反向微修正被跳过", "right" not in lat, f"lateral={lat}")

    # 对照：同向（left）→ 允许
    sess2, rc2 = make_session(rope_world_x=300.0, wx=310.0)
    sess2.st.phase = "JUMP"
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._settle_done = False
    sess2._grab_retry = 1
    sess2._scan_prev_dir = "left"
    sess2._jump_screen_diff = None
    sess2._jump_world_resid = 0.0
    sess2._visual_dx = lambda *a, **k: -40.0     # 想往左修 = 同向
    sess2._pre_adj_room = lambda *a, **k: 300.0
    sess2._tick_jump(time.perf_counter())
    lat2 = rc2.drv.lateral_down()
    check("B2 同向微修正仍允许（对照）", "left" in lat2, f"lateral={lat2}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 微调阈值与碎步上限 ---")
    # C1：|Δx|=10（8~12 区间）→ 仍要修
    sess, rc = make_session(rope_world_x=300.0, wx=295.0)
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._settle_done = False
    sess._jump_screen_diff = 10.0
    sess._jump_world_resid = 0.0
    sess._visual_dx = lambda *a, **k: 10.0
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._tick_jump(time.perf_counter())
    lat = rc.drv.lateral_down()
    check("C1 |Δx|=10 仍执行微修正", bool(lat), f"lateral={lat}")

    # C2：宽台 + |Δx|=7 → 直接起跳，不修
    sess2, rc2 = make_session(graph=WIDE, rope_world_x=300.0, wx=293.0)
    sess2.st.phase = "JUMP"
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._settle_done = False
    sess2._jump_screen_diff = 7.0
    sess2._jump_world_resid = 0.0
    sess2._visual_dx = lambda *a, **k: 7.0
    sess2._pre_adj_room = lambda *a, **k: 300.0
    sess2._tick_jump(time.perf_counter())
    lat2 = rc2.drv.lateral_down()
    check("C2 宽台 |Δx|=7 → 跳过微调直接起跳", not lat2, f"lateral={lat2}")

    # C3：窄台 |Δx|=7 → 仍修（窄台不放宽）
    sess3, rc3 = make_session(graph=NARROW, rope_world_x=215.0, wx=208.0)
    sess3.st.phase = "JUMP"
    sess3.st.t_phase = time.perf_counter() - 1.0
    sess3._settle_done = False
    sess3._jump_screen_diff = 7.0
    sess3._jump_world_resid = 0.0
    sess3._visual_dx = lambda *a, **k: 7.0
    sess3._pre_adj_room = lambda *a, **k: 300.0
    sess3._tick_jump(time.perf_counter())
    lat3 = rc3.drv.lateral_down()
    check("C3 窄台 |Δx|=7 → 仍微调", bool(lat3), f"lateral={lat3}")

    # C4：_pre_adj 上限 = 2（第 3 次不再修）
    sess4, rc4 = make_session(rope_world_x=300.0, wx=280.0)
    sess4.st.phase = "JUMP"
    sess4.st.t_phase = time.perf_counter() - 1.0
    sess4._settle_done = False
    sess4._jump_screen_diff = None
    sess4._jump_world_resid = 0.0
    sess4._visual_dx = lambda *a, **k: -45.0
    sess4._pre_adj_room = lambda *a, **k: 300.0
    sess4._pre_adj = 2                       # 已用满 2 次
    rc4.drv.events.clear()
    sess4._tick_jump(time.perf_counter())
    check("C4 微修正上限=2（用满后不再修）", not rc4.drv.lateral_down(),
          f"lateral={rc4.drv.lateral_down()}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 起跳/扫绳停稳窗内不反锚定 ---")
    # D1：刚起跳（_jump_release_at 刚过 0.1s）→ 不锚定
    sess, _rc = make_session()
    sess.st.phase = "WALK"
    sess.st.held_dir = None
    sess._on_rope = False
    sess._world_bias = 0.0
    sess._reanchor_prev_err = -40.0
    sess._jump_release_at = time.perf_counter() - 0.1     # 刚松跳键
    sess._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("D1 刚起跳 0.1s 内不锚定", abs(sess._world_bias) < 1e-9,
          f"bias={sess._world_bias:+.1f}")

    # D2：停稳窗已过（0.8s）→ 允许
    sess2, _rc2 = make_session()
    sess2.st.phase = "WALK"
    sess2.st.held_dir = None
    sess2._on_rope = False
    sess2._world_bias = 0.0
    sess2._reanchor_prev_err = -40.0
    sess2._jump_release_at = time.perf_counter() - 0.8
    sess2._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("D2 停稳 0.8s 后允许锚定", abs(sess2._world_bias + 45.0) < 1e-6,
          f"bias={sess2._world_bias:+.1f}")

    # D3：扫绳刚收尾 → 不锚定
    sess3, _rc3 = make_session()
    sess3.st.phase = "WALK"
    sess3.st.held_dir = None
    sess3._on_rope = False
    sess3._world_bias = 0.0
    sess3._reanchor_prev_err = -40.0
    sess3._recede_done_at = time.perf_counter() - 0.05
    sess3._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("D3 扫绳刚收尾不锚定", abs(sess3._world_bias) < 1e-9,
          f"bias={sess3._world_bias:+.1f}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
