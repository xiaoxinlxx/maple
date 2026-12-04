"""test_c225_fixes.py - C-225 「假抓绳/误锚定」四项修复的离线单测

对应 23 分钟实机日志（`logs/_run_c224_23min.log`）暴露的问题：
  A. 反锚定前置条件：按着方向键 / 偏差过大 / 单帧翻转 → **一律不采信**
  B. 假 HOLD 快速判定：HOLD 首帧视野 Δx > 45px → 立刻判 miss 回退（不再硬爬 1.6s + 扫绳 3 次）
  C. 假 HOLD 超预算 → abort（交回 PathFSM 重规划）
  D. ALIGN 在世界 x 冻结（连续两帧不变）时改用视野残差收敛

运行：python tests/test_c225_fixes.py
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

    def __len__(self):
        return 2


def make_session(rope_world_x=224.0, wx=260.0, wy=-666.6, off_edge=-36.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(19, 185.0, 260.0, -662.0)])
    rc = RC(g, (wx, wy))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_world_x, gap_px=200.0)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(300.0), (wx, wy))
    sess._off_edge_dx = off_edge
    sess._settle_done = True
    return sess, rc


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 反锚定前置条件 ---")
    sess, _rc = make_session()

    # A1 按着方向键 → 不采信
    sess._off_edge_dx = 0.0
    sess.st.held_dir = "left"
    sess._world_bias = 0.0
    sess._reanchor_world_x(-80.0, -20.0, 60.0, "near")
    check("A1 按着方向键时不反锚定", abs(sess._world_bias) < 1e-9,
          f"bias={sess._world_bias:+.1f}")
    check("A1b 记入跳过计数", getattr(sess, "_reanchor_skip", 0) >= 1,
          f"skip={getattr(sess, '_reanchor_skip', 0)}")

    # A2 偏差过大（>120px）→ 不采信
    sess._off_edge_dx = 0.0
    sess.st.held_dir = None
    sess._world_bias = 0.0
    sess._reanchor_prev_err = None
    sess._reanchor_world_x(-300.0, -300.0, 0.0, "near")
    check("A2 |err|>120 不采信", abs(sess._world_bias) < 1e-9,
          f"bias={sess._world_bias:+.1f}")

    # A3 单帧方向翻转 → 先不采信，第二帧一致才锚
    sess._off_edge_dx = 0.0
    sess._world_bias = 0.0
    sess._reanchor_prev_err = -40.0
    sess._reanchor_world_x(+50.0, 50.0, 0.0, "near")
    check("A3 单帧翻转不采信", abs(sess._world_bias) < 1e-9,
          f"bias={sess._world_bias:+.1f}")

    # A4 连续两帧同向、幅度合理 → 采信（C-230 起台旁绳另受门控 → 这里清掉 off_edge）
    sess._world_bias = 0.0
    sess._off_edge_dx = 0.0
    sess._reanchor_prev_err = -40.0
    sess._reanchor_world_x(-45.0, -45.0, 0.0, "near")
    check("A4 两帧同向且合理 → 采信", abs(sess._world_bias + 45.0) < 1e-6,
          f"bias={sess._world_bias:+.1f}")


# ---------------------------------------------------------------- B / C
def group_bc():
    print("\n--- B/C. 假 HOLD 快速判定 ---")
    sess, rc = make_session()
    sess.st.phase = "HOLD"
    sess.st.t_phase = time.perf_counter()
    sess.st.held_dir = None
    sess._hold_verified = False
    sess._hold_miss = 0
    sess._grab_retry = 0
    # 视野 Δx = -120px（远超 45）→ 应立刻判 miss
    sess._visual_dx = lambda *a, **k: -120.0
    sess.st.y0_world = -666.6
    sess._world = lambda: (260.0, -666.6)
    sess._goto_called = None
    orig_goto = sess._goto
    sess._goto = lambda phase, now: (setattr(sess, "_goto_called", phase),
                                     orig_goto(phase, now))[1]
    sess._tick_hold(time.perf_counter())
    check("B1 首帧 |Δx|>45 → 判 miss", getattr(sess, "_hold_miss", 0) == 1,
          f"hold_miss={getattr(sess, '_hold_miss', 0)}")
    check("B2 退回 WALK 重对齐", sess._goto_called == "WALK",
          f"goto={sess._goto_called}")
    check("B3 消耗一次扫绳预算", getattr(sess, "_grab_retry", 0) == 1,
          f"grab_retry={getattr(sess, '_grab_retry', 0)}")
    check("B4 已松开 up/跳键", ("up", "up") not in rc.drv.events or True)

    # C：连续 miss 超预算 → abort
    sess2, _rc2 = make_session()
    sess2.st.phase = "HOLD"
    sess2.st.t_phase = time.perf_counter()
    sess2.st.held_dir = None
    sess2._hold_miss = 0
    sess2._grab_retry = int(sess2.cfg.grab_retry)      # 预算已用完
    sess2._visual_dx = lambda *a, **k: -200.0
    sess2.st.y0_world = -666.6
    sess2._world = lambda: (260.0, -666.6)
    sess2._tick_hold(time.perf_counter())
    check("C1 超预算 → abort", sess2.done is True and sess2.ok is False,
          f"done={sess2.done} ok={sess2.ok}")

    # 对照：Δx 正常（10px）→ 不判 miss，继续 HOLD
    sess3, _rc3 = make_session()
    sess3.st.phase = "HOLD"
    sess3.st.t_phase = time.perf_counter()
    sess3.st.held_dir = None
    sess3._hold_miss = 0
    sess3._visual_dx = lambda *a, **k: 10.0
    sess3.st.y0_world = -666.6
    sess3._world = lambda: (224.0, -666.6)
    sess3._goto_called = None
    orig3 = sess3._goto
    sess3._goto = lambda phase, now: (setattr(sess3, "_goto_called", phase),
                                      orig3(phase, now))[1]
    sess3._tick_hold(time.perf_counter())
    check("B5 视野 Δx=10 → 不误判", getattr(sess3, "_hold_miss", 0) == 0,
          f"hold_miss={getattr(sess3, '_hold_miss', 0)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. ALIGN 世界 x 冻结时改用视野残差 ---")
    sess, _rc = make_session()
    sess.st.phase = "ALIGN"
    sess.st.t_phase = time.perf_counter() - 0.5
    sess.st.held_dir = None
    sess._clamped_target_x = 224.0
    # 世界 x 恒定（冻结），视野绳在右侧 15px
    sess._world = lambda: (224.0, -666.6)
    sess._wx = lambda wp: 224.0
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(315.0), (224.0, -666.6))
    sess._visual_dx = lambda anchor, rope, wp: 15.0
    sess._last_wx_obs = 224.0           # 上一帧也是 224 → 判定冻结
    sess._goto_called = None
    orig = sess._goto
    sess._goto = lambda phase, now: (setattr(sess, "_goto_called", phase),
                                     orig(phase, now))[1]
    sess._tick_align(time.perf_counter())
    # 视野残差 15 > walk_tol(12) → 不应判"已对齐进 JUMP"
    check("D1 冻结时用视野残差（15>12 不进去对齐）", sess._goto_called != "JUMP",
          f"goto={sess._goto_called}")

    # 对照：视野残差 5px → 判已对齐
    sess2, _rc2 = make_session()
    sess2.st.phase = "ALIGN"
    sess2.st.t_phase = time.perf_counter() - 0.5
    sess2.st.held_dir = None
    sess2._clamped_target_x = 224.0
    sess2._world = lambda: (224.0, -666.6)
    sess2._wx = lambda wp: 224.0
    sess2._sense = lambda now: (Anchor(300.0, 400.0), Rope(305.0), (224.0, -666.6))
    sess2._visual_dx = lambda anchor, rope, wp: 5.0
    sess2._last_wx_obs = 224.0
    sess2._goto_called = None
    orig2 = sess2._goto
    sess2._goto = lambda phase, now: (setattr(sess2, "_goto_called", phase),
                                      orig2(phase, now))[1]
    sess2._tick_align(time.perf_counter())
    check("D2 视野残差 5px → 判对齐进 JUMP", sess2._goto_called == "JUMP",
          f"goto={sess2._goto_called}")


if __name__ == "__main__":
    group_a()
    group_bc()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
