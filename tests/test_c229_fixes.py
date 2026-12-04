"""test_c229_fixes.py - C-229 三项修复的离线单测

覆盖：
  A. 75px 层差时 `resolve_platform` **不再被宽平台抢占**（同层高度约束）
  B. 刚爬完就踩空掉层 → 累加"爬升落点误判"计数，第 2 次记边失败改道（防无限重规划）
  C. 台旁绳 `_grab_retry > 0` 且视野残差指向反方向时，**不按 `_off_edge_dx` 跳反**

运行：python tests/test_c229_fixes.py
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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 75px 层差不再被宽平台抢占 ---")
    from src.engine.platform_resolve import resolve_platform, PLATFORM_TIE_LAYER_PX

    check("A1 PLATFORM_TIE_LAYER_PX=26", abs(PLATFORM_TIE_LAYER_PX - 26.0) < 1e-9,
          f"={PLATFORM_TIE_LAYER_PX}")

    # #21: y=-772 宽 389（窄）  #25: y=-697 宽 739（宽）→ 层差 75px
    g = Graph([Node(21, 557.0, 946.0, -772.0), Node(25, 47.0, 786.0, -697.0)])
    # 站在 #21 面上（wy + foot_offset = -772）
    hit = resolve_platform(g, 700.0, -772.0 - 38.0, foot_offset=38.0)
    check("A2 站在 #21 上不会被 #25 抢走", hit is not None and hit.pid == 21,
          f"pid={None if hit is None else hit.pid}")

    # 同层接缝（高差 10px）仍允许按跨度决胜
    g2 = Graph([Node(1, 0.0, 300.0, 100.0), Node(2, 0.0, 1200.0, 110.0)])
    hit2 = resolve_platform(g2, 100.0, 105.0 - 38.0, foot_offset=38.0)
    check("A3 同层接缝仍按跨度决胜（→ #2）", hit2 is not None and hit2.pid == 2,
          f"pid={None if hit2 is None else hit2.pid}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 刚爬完踩空掉层 → 累加惩罚并改道 ---")
    from src.engine.path_fsm import PathFSM

    g = Graph([Node(11, -484.0, 1015.0, -420.0), Node(21, 557.0, 946.0, -772.0),
               Node(25, 47.0, 786.0, -697.0)])

    class Edge:
        action = "WALK_RIGHT"
        from_id, to_id = 21, 25
        takeoff_x = trigger_x = 700.0
        ladder_id = 9

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (700.0, -420.0))
            self.edge = Edge()
            self.state = "WALK"
            self.t_state = time.perf_counter()
            self.logs = []
            self.log = lambda m, *a, **k: self.logs.append(str(m))
            self._walk_dir = None
            self._walk_target = 400.0        # 目标远一点，先走到 walk-off 分支
            self._walk_mode = "drive"
            self._walk_grace_until = 0.0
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
            self._stable_pid = None
            self._last_climb_edge_key = ("climb", 11, 21)   # 1s 前刚爬完这条
            self._last_climb_at = time.perf_counter() - 1.0     # 1 秒前刚爬完
            self._climb_land_fails = {}
            self._fails = {}
            self._pen_cache = {}
            self.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0})()
            self.rl = None
            self._world = lambda: (700.0, -420.0)   # 掉回 #11（比 #21 更低）
            self._is_narrow_platform = lambda pid: False
            self.done = False
            self.failed = []
            self._walk_off_hit = lambda *a, **k: True

        def _goto(self, phase, now):
            self.state = phase

        def _fail_edge(self, now, why=""):
            self.failed.append(why)

        def _pid(self, world=None, prefer_pid=None, allow_to_id=False):
            return 11          # 踩空后实际站在 #11（比 from #21 更低）

    f = F()
    # 第一次：只累加计数，不失败
    f._tick_walk(time.perf_counter())
    n1 = f._climb_land_fails.get(("climb", 11, 21), 0)
    check("B1 第一次记入爬升落点误判", n1 == 1, f"fails={f._climb_land_fails}")
    check("B2 第一次不判边失败", not f.failed, f"failed={f.failed}")

    # 第二次：达到阈值 → 记失败并加罚
    f._walk_off_since = None
    f._walk_off_pid = None
    f._tick_walk(time.perf_counter())
    check("B3 第二次记边失败（改道）", bool(f.failed), f"failed={f.failed}")
    check("B4 该边被加罚", f._fails.get(("climb", 11, 21), 0) >= 2, f"fails={f._fails}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 扫绳轮次按视野方向跳（不按 _off_edge_dx）---")
    from src.engine.climb_fsm import ClimbCfg, ClimbSession

    g = Graph([Node(19, 185.0, 245.0, 100.0)])
    rc = RC(g, (210.0, 100.0))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(210.0, gap_px=200.0)
    sess._world = lambda: (210.0, 100.0)
    # 台旁绳：初始 off_edge_dx = -55（想往左），但视野说绳在右侧 +40
    sess._off_edge_dx = -55.0
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(340.0), (210.0, 100.0))
    sess._visual_dx = lambda a, r, w: 40.0          # 视野：绳在右
    sess._grab_retry = 1                            # 扫绳重抓轮次
    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._jump_screen_diff = None
    sess._jump_world_resid = 0.0
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._micro_done_at = 0.0

    pressed = []
    for _ in range(16):
        sess._tick_jump(time.perf_counter())
        if sess.st.jump_done:
            break
        time.sleep(0.03)
    lat = rc.drv.lateral_down()
    check("C1 扫绳轮次按视野跳 right", "right" in lat, f"lateral={lat}")
    check("C2 没有按初始 off_edge_dx 跳 left", "left" not in lat, f"lateral={lat}")

    # 对照：首次起跳（_grab_retry=0）仍按 off_edge_dx（left）
    rc2 = RC(g, (210.0, 100.0))
    sess2 = ClimbSession(rc2, ClimbCfg(), log=lambda *a, **k: None)
    sess2.start(210.0, gap_px=200.0)
    sess2._world = lambda: (210.0, 100.0)
    sess2._off_edge_dx = -55.0
    sess2._sense = lambda now: (Anchor(300.0, 400.0), Rope(340.0), (210.0, 100.0))
    sess2._visual_dx = lambda a, r, w: None      # C-231：无视野 → 回退 off_edge_dx
    sess2._grab_retry = 0
    sess2._settle_done = False
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._jump_screen_diff = None
    sess2._jump_world_resid = 0.0
    sess2._pre_adj_room = lambda *a, **k: 300.0
    for _ in range(16):
        sess2._tick_jump(time.perf_counter())
        if sess2.st.jump_done:
            break
        time.sleep(0.03)
    lat2 = rc2.drv.lateral_down()
    check("C3 无视野时首次起跳回退 off_edge_dx 跳 left（对照）", "left" in lat2,
          f"lateral={lat2}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
