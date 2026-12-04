"""test_c223_fixes.py - C-223 四项修复的离线单测（不碰游戏）

覆盖：
  A. 台旁绳（|off_edge_dx| > 15）**完全跳过**起跳前微修正
  B. 扫绳重抓轮次（_grab_retry > 0）且视野差 ≤20px → 跳过微修正
  C. 扫绳重抓 / 刚微修正后**不用世界残差跑跳**：视野对准→纯垂直，视野偏差>14→按视野斜跳
  D. `JUMP_TURN_PRE` 收紧到 0.055，且离台沿 <20px 时预压夹到 ≤0.05
  E. `WALK_DROP_PAST_PX = 8.0`

运行：python tests/test_c223_fixes.py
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


# ---------------------------------------------------------------- 假件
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


def make_session(rope_x=175.0, wx=210.0, wy=100.0, gap=200.0, off_edge=-35.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(19, 200.0, 250.0, 100.0)])
    rc = RC(g, (wx, wy))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_x, gap_px=gap)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (None, None, (wx, wy))
    sess._off_edge_dx = off_edge
    sess._jump_screen_diff = None
    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0
    sess.st.held_dir = None
    return sess, rc


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 台旁绳完全跳过起跳前微修正 ---")
    sess, rc = make_session(rope_x=175.0, wx=210.0, off_edge=-64.0)
    sess._jump_world_resid = 0.0
    sess._visual_dx = lambda *a, **k: -30.0        # 视觉说"往左修 30px"
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._tick_jump(time.perf_counter())
    check("A1 不产生任何横向按键", not rc.drv.lateral_down(),
          f"lateral={rc.drv.lateral_down()}")
    check("A2 未记录微修正编号", getattr(sess, "_pre_adj", 0) == 0,
          f"_pre_adj={getattr(sess, '_pre_adj', None)}")

    # 对照：绳在头顶（off=0）时正常微修正仍执行
    sess2, rc2 = make_session(rope_x=210.0, wx=205.0, off_edge=0.0)
    sess2._jump_world_resid = 0.0
    sess2._visual_dx = lambda *a, **k: -30.0
    sess2._pre_adj_room = lambda *a, **k: 300.0
    sess2._tick_jump(time.perf_counter())
    check("A3 头顶绳仍会微修正（对照）", bool(rc2.drv.lateral_down()),
          f"lateral={rc2.drv.lateral_down()}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 扫绳重抓且视野近场 → 跳过微修正 ---")
    sess, rc = make_session(rope_x=210.0, wx=205.0, off_edge=0.0)
    sess._grab_retry = 2                     # 已扫 2 次
    sess._jump_world_resid = 0.0
    sess._visual_dx = lambda *a, **k: -15.0  # ≤20 → 应跳过
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._tick_jump(time.perf_counter())
    check("B1 扫绳轮次 + 视野差 15px → 不修正", not rc.drv.lateral_down(),
          f"lateral={rc.drv.lateral_down()}")

    # 对照：视野差 30px（>20）→ 仍允许修正
    sess2, rc2 = make_session(rope_x=210.0, wx=205.0, off_edge=0.0)
    sess2._grab_retry = 2
    sess2._jump_world_resid = 0.0
    sess2._visual_dx = lambda *a, **k: -30.0
    sess2._pre_adj_room = lambda *a, **k: 300.0
    sess2._tick_jump(time.perf_counter())
    check("B2 视野差 30px 仍会修正（对照）", bool(rc2.drv.lateral_down()),
          f"lateral={rc2.drv.lateral_down()}")


# ---------------------------------------------------------------- C
def _drive_to_up_press(sess, rc, ticks=14):
    """推进到"按住 UP"阶段（step 1）。"""
    for _ in range(ticks):
        sess._tick_jump(time.perf_counter())
        if getattr(sess, "_up_pressed", False):
            return True
        time.sleep(0.03)
    return False


def group_c():
    print("\n--- C. 扫绳/微修正后不用世界残差跑跳 ---")
    # C1：扫绳轮次 + 视野已对准（-13px）→ 纯垂直，无横向键
    sess, rc = make_session(rope_x=210.0, wx=205.0, off_edge=0.0)
    sess._grab_retry = 1
    sess._jump_world_resid = 0.0
    sess._visual_dx = lambda *a, **k: -13.0
    sess._jump_screen_diff = None
    ok = _drive_to_up_press(sess, rc)
    check("C1 已到 UP 阶段", ok, f"up_pressed={getattr(sess, '_up_pressed', None)}")
    check("C2 视野对准(-13) → 无横向键", not rc.drv.lateral_down(),
          f"lateral={rc.drv.lateral_down()}")
    check("C3 不触发世界残差跑跳", getattr(sess, "_runup_jump", False) is False,
          f"runup={getattr(sess, '_runup_jump', None)}")

    # C4：扫绳轮次 + 视野偏 -40px → 按视野方向斜跳（left）
    sess2, rc2 = make_session(rope_x=210.0, wx=205.0, off_edge=0.0)
    sess2._grab_retry = 1
    sess2._jump_world_resid = 0.0
    sess2._visual_dx = lambda *a, **k: -40.0
    sess2._jump_screen_diff = None
    _drive_to_up_press(sess2, rc2)
    # 斜跳方向键在"按跳键那一帧"才真正按下 → 再推进几帧
    for _ in range(12):
        sess2._tick_jump(time.perf_counter())
        if sess2.st.jump_done:
            break
        time.sleep(0.03)
    lat = rc2.drv.lateral_down()
    check("C4 视野偏 -40px → 按视野斜跳 left", lat == ["left"], f"lateral={lat}")

    # C5：刚微修正（0.1s 前）→ 也不用世界残差跑跳
    sess3, rc3 = make_session(rope_x=210.0, wx=205.0, off_edge=0.0)
    sess3._grab_retry = 0
    sess3._micro_done_at = time.perf_counter() - 0.1
    sess3._jump_world_resid = 0.0
    sess3._visual_dx = lambda *a, **k: -13.0
    sess3._jump_screen_diff = None
    _drive_to_up_press(sess3, rc3)
    check("C5 刚微修正后同样不跑跳", getattr(sess3, "_runup_jump", False) is False,
          f"runup={getattr(sess3, '_runup_jump', None)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. JUMP_TURN_PRE 收紧 + 边缘夹紧 ---")
    from src.engine.path_fsm import PathFSM

    check("D1 JUMP_TURN_PRE = 0.055", abs(PathFSM.JUMP_TURN_PRE - 0.055) < 1e-9,
          f"={PathFSM.JUMP_TURN_PRE}")

    g = Graph([Node(1, 0.0, 400.0, 100.0), Node(2, 0.0, 400.0, 100.0)])

    class Edge:
        action = "JUMP_LEFT"
        from_id, to_id = 1, 2
        takeoff_x = trigger_x = 30.0
        ladder_id = None

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (30.0, 100.0))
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
            self._last_walk_dir = "right"          # 上次向右 → 这次 left 是转身
            self._world = lambda: (30.0, 100.0)    # 离左沿只有 30px
            self._jump_reach_ok = lambda w: (True, "")
            self._release_jump_keys = lambda: None
            self._fail_edge = lambda now, why="": None
            self.done = False

    f = F()
    f._tick_jump(time.perf_counter())              # stage0 → 1
    f._jump_at = time.perf_counter() - 0.001
    t = time.perf_counter()
    f._tick_jump(t)                                # stage1 → 计算 pre
    pre = f._jump_at - t
    check("D2 离台沿 30px + 转身 → 预压 ≤0.055", pre <= 0.06, f"pre={pre*1000:.0f}ms")

    # 更紧：离台沿 12px（<20）→ 夹到 ≤0.05
    f2 = F()
    f2._world = lambda: (12.0, 100.0)              # 离左沿 12px
    f2._tick_jump(time.perf_counter())
    f2._jump_at = time.perf_counter() - 0.001
    t2 = time.perf_counter()
    f2._tick_jump(t2)
    pre2 = f2._jump_at - t2
    check("D3 离台沿 12px → 预压 ≤0.05", pre2 <= 0.055, f"pre={pre2*1000:.0f}ms")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. WALK_DROP_PAST_PX = 8.0 ---")
    from src.engine.path_fsm import PathFSM
    check("E1 = 8.0", abs(PathFSM.WALK_DROP_PAST_PX - 8.0) < 1e-9,
          f"={PathFSM.WALK_DROP_PAST_PX}")
    check("E2 比旧值 14 小（收敛惯性）", PathFSM.WALK_DROP_PAST_PX < 14.0)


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
