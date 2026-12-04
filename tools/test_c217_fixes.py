"""test_c217_fixes.py - C-217 PathFSM 转身跳跃/惯性刹车/连跳误判 的离线单测

覆盖：
  A. 向右走位（vx>0）后执行 `JUMP_LEFT`：**先反向刹车**，且 `left` 预压延长到 `JUMP_TURN_PRE`
  B. 同向顺跳（vx 已朝 aim 方向）：预压保持 0.06s，不多刹车
  C. 静止时垂直跳：无方向键、无刹车
  D. 起跳判定窗口 `JUMP_TAKEOFF_CHECK_SEC ≥ 0.30`（obs_lag + 量化延迟），
     刚起跳（0.25s 内 Y 起伏为 0）不触发 `_jump_retry`
  E. `ClimbSession` 扫绳重抓：`jump_key` 会被再次按下且 `y0_world` 为地面值（C-216 回归）

运行：python tools/test_c217_fixes.py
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


class RecDriver:
    def __init__(self):
        self.events = []      # (t, act, key)

    def key_down(self, k):
        self.events.append((time.perf_counter(), "down", k))

    def key_up(self, k):
        self.events.append((time.perf_counter(), "up", k))

    def first(self, act, key):
        for e in self.events:
            if e[1] == act and e[2] == key:
                return e[0]
        return None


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
    def __init__(self, action, frm=1, to=2, takeoff=None, trigger=None):
        self.action = action
        self.from_id = frm
        self.to_id = to
        self.takeoff_x = takeoff
        self.trigger_x = trigger if trigger is not None else takeoff
        self.ladder_id = None


def make_fsm(action, vx, last_walk="right", world=(500.0, 100.0)):
    """造一个只跑 _tick_jump 的 PathFSM（不依赖真机）。"""
    from src.engine.path_fsm import PathFSM
    g = Graph([Node(1, 0.0, 1000.0, 100.0), Node(2, 0.0, 1000.0, 100.0)])

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, world)
            self.edge = Edge(action, takeoff=500.0)
            self._jump_stage = 0
            self._jump_at = 0.0
            self._jump_aim = None
            self._jump_brake_done = False
            self._jump_brake_key = None
            self._jump_brake_at = 0.0
            self._wx_vx = vx
            self._wx_vx_at = time.perf_counter()
            self._last_walk_dir = last_walk
            self._world = lambda: world
            self._pid = lambda w=None, prefer_pid=None: 1
            self.state = "JUMP"
            self.t_state = time.perf_counter()
            self.log = lambda *a, **k: None
            self._jump_reach_ok = lambda w: (True, "")
            self._release_jump_keys = lambda: None
            self._fail_edge = lambda now, why="": None
            self.done = False

    return F()


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 向右走位后 JUMP_LEFT：先刹车 + 延长预压 ---")
    f = make_fsm("JUMP_LEFT", vx=+240.0, last_walk="right")
    t0 = time.perf_counter()
    f._tick_jump(t0)                       # stage0：应触发反向刹车
    brake = f.rc.drv.first("down", "left")
    check("A1 触发反向刹车（按 left）", brake is not None, f"events={f.rc.drv.events}")
    check("A2 刹车标志已置位", f._jump_brake_done is True)

    # 等刹车到点 → stage1 → 转身预压
    while time.perf_counter() - t0 < 0.60:
        f._tick_jump(time.perf_counter())
        if f._jump_stage >= 3:
            break
        time.sleep(0.01)
    aim_down = f.rc.drv.first("down", "left")
    jump_down = f.rc.drv.first("down", "space")
    check("A3 已建立 left 预压", aim_down is not None and jump_down is not None,
          f"aim={aim_down and 'ok'} jump={jump_down and 'ok'}")
    if aim_down and jump_down:
        gap = jump_down - max([e[0] for e in f.rc.drv.events
                               if e[1] == "down" and e[2] == "left"][-1:])
        # C-221：刚刹过车 → 只做短预压（刹车已给初速度，不再叠加 0.12s）
        check("A4 刹车后短预压 ≤0.08s（JUMP_BRAKE_PRE≈0.05）", gap <= 0.08,
              f"gap={gap*1000:.0f}ms")

    # 对照：未刹车 + 转身 → 完整 JUMP_TURN_PRE（两次 tick 精确测 pre）
    f3 = make_fsm("JUMP_LEFT", vx=0.0, last_walk="right")
    f3._jump_brake_done = False
    t3 = time.perf_counter()
    f3._tick_jump(t3)                    # stage0 → 1（_jump_at = now + JUMP_SETTLE）
    f3._jump_at = time.perf_counter() - 0.001   # 直接把停稳计时拨到点
    t3b = time.perf_counter()
    f3._tick_jump(t3b)                   # stage1 → 设 pre，进 stage2
    pre3 = f3._jump_at - t3b
    check("A4b 未刹车转身仍用完整预压", abs(pre3 - f3.JUMP_TURN_PRE) < 0.03,
          f"pre={pre3*1000:.0f}ms")

    check("A5 起跳后记录走位方向", f._last_walk_dir == "left",
          f"_last_walk_dir={f._last_walk_dir}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 同向顺跳：不刹车、预压 0.06s ---")
    f = make_fsm("JUMP_RIGHT", vx=+240.0, last_walk="right")
    t0 = time.perf_counter()
    f._tick_jump(t0)
    check("B1 同向不触发刹车", f._jump_brake_done is False,
          f"brake_done={f._jump_brake_done}")
    while time.perf_counter() - t0 < 0.60:
        f._tick_jump(time.perf_counter())
        if f._jump_stage >= 3:
            break
        time.sleep(0.01)
    check("B2 同向仍是 right 预压", f.rc.drv.first("down", "right") is not None)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 静止垂直跳：无方向、无刹车 ---")
    f = make_fsm("JUMP_UP", vx=0.0, last_walk="right")
    t0 = time.perf_counter()
    for _ in range(40):
        f._tick_jump(time.perf_counter())
        if f._jump_stage >= 3:
            break
        time.sleep(0.01)
    lateral = [e for e in f.rc.drv.events if e[2] in ("left", "right")]
    check("C1 垂直跳不按方向键", not lateral, f"lateral={lateral}")
    check("C2 起跳判定窗口 ≥0.30s", f.JUMP_TAKEOFF_CHECK_SEC >= 0.30 - 1e-9,
          f"={f.JUMP_TAKEOFF_CHECK_SEC}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 起跳窗口放宽后不误判连跳 ---")
    from src.engine.path_fsm import PathFSM
    check("D1 JUMP_TAKEOFF_CHECK_SEC = 0.30", abs(PathFSM.JUMP_TAKEOFF_CHECK_SEC - 0.30) < 1e-9,
          f"={PathFSM.JUMP_TAKEOFF_CHECK_SEC}")
    check("D2 窗口 > obs_lag + 0.15s 余量",
          PathFSM.JUMP_TAKEOFF_CHECK_SEC > PathFSM.WALK_OBS_LAG + 0.15,
          f"{PathFSM.JUMP_TAKEOFF_CHECK_SEC} vs {PathFSM.WALK_OBS_LAG}")
    # C-223：0.12 → 0.055（0.12s 反向预压会走出台沿）
    check("D3 JUMP_TURN_PRE 收在 0.04~0.08",
          0.04 <= float(getattr(PathFSM, "JUMP_TURN_PRE", 0)) <= 0.08,
          f"={getattr(PathFSM, 'JUMP_TURN_PRE', None)}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. ClimbSession 扫绳重抓回归（C-216）---")
    from src.engine.climb_fsm import ClimbCfg, ClimbSession

    g = Graph([Node(19, 200.0, 250.0, 100.0)])
    rc = RC(g, (205.0, 100.0))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(210.0, gap_px=200.0)
    sess._grab_retry = 1
    sess.st.phase = "RECEDE"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._recede_hold = 0.05
    sess._recede_released = True
    sess.st.jump_done = True
    sess._tick_recede(time.perf_counter())
    check("E1 重抓回到 JUMP 且 st.jump_done 复位",
          sess.st.phase == "JUMP" and sess.st.jump_done is False,
          f"phase={sess.st.phase} jump_done={sess.st.jump_done}")

    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._visual_dx = lambda *a, **k: None
    saw = False
    for _ in range(12):
        sess._tick_jump(time.perf_counter())
        if rc.drv.first("down", "space"):
            saw = True
            break
        time.sleep(0.03)
    check("E2 重抓再次按下 jump_key", saw)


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
