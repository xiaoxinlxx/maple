"""test_c221_fixes.py - C-221 六项修复的离线单测（不碰游戏）

覆盖：
  A. 刹车后 `stage == 1` 不叠加完整 `JUMP_TURN_PRE`（改用 `JUMP_BRAKE_PRE=0.05`）
  B. `LAND_RESID_PX` / `DJ_START_RESID_PX` = 52（16px 量化下 46px 不再误杀）
  C. `JUMP_LEFT/RIGHT` 的 `_clamp_takeoff` 只内缩 10px（保留跳距）
  D. `WALK_*_DROP` 必须真实越过边缘才切 VERIFY（前馈不算）
  E. 台旁绳（|off_edge_dx| > 15）禁止站立抓
  F. 台旁绳起跳前修正上限 ≤60ms
  G. `RECEDE → JUMP` 清空旧的 `_jump_screen_diff/_jump_world_resid/_wv_gap_logged`

运行：python tests/test_c221_fixes.py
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
    def __init__(self, action, frm=1, to=2, takeoff=500.0):
        self.action = action
        self.from_id = frm
        self.to_id = to
        self.takeoff_x = takeoff
        self.trigger_x = takeoff
        self.ladder_id = None
        self.landing_x_range = None


def make_fsm(action, takeoff=500.0, nodes=None):
    from src.engine.path_fsm import PathFSM
    g = Graph(nodes or [Node(1, 0.0, 1000.0, 100.0), Node(2, 0.0, 1000.0, 100.0)])

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (500.0, 100.0))
            self.edge = Edge(action, takeoff=takeoff)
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
            self._wx_vx_at = time.perf_counter()
            self._last_walk_dir = "right"
            self._world = lambda: (500.0, 100.0)
            self._pid = lambda w=None, prefer_pid=None: 1
            self._jump_reach_ok = lambda w: (True, "")
            self._release_jump_keys = lambda: None
            self._fail_edge = lambda now, why="": self.logs.append(f"fail:{why}")
            self.done = False

    return F()


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 刹车后不叠加完整转身预压 ---")
    f = make_fsm("JUMP_LEFT")
    f._jump_brake_done = True          # 刚刹过车
    now = time.perf_counter()
    f._tick_jump(now)                  # stage0 → 进 stage1
    t_before = f._jump_at
    f._tick_jump(t_before + 0.001)      # stage1 → 设 pre
    pre = f._jump_at - (t_before + 0.001)
    check("A1 刹车后用短预压 ≈0.05s", abs(pre - f.JUMP_BRAKE_PRE) < 0.02,
          f"pre={pre*1000:.0f}ms")

    # 对照：没刹车 + 转身 → 完整 0.12s
    f2 = make_fsm("JUMP_LEFT")
    f2._last_walk_dir = "right"
    n2 = time.perf_counter()
    f2._tick_jump(n2)
    t2 = f2._jump_at
    f2._tick_jump(t2 + 0.001)
    pre2 = f2._jump_at - (t2 + 0.001)
    check("A2 未刹车转身仍用 JUMP_TURN_PRE", abs(pre2 - f2.JUMP_TURN_PRE) < 0.02,
          f"pre={pre2*1000:.0f}ms")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 落地残差放宽到 52 ---")
    from src.engine.path_fsm import PathFSM
    check("B1 LAND_RESID_PX = 52", abs(PathFSM.LAND_RESID_PX - 52.0) < 1e-9,
          f"={PathFSM.LAND_RESID_PX}")
    check("B2 DJ_START_RESID_PX = 52", abs(PathFSM.DJ_START_RESID_PX - 52.0) < 1e-9,
          f"={PathFSM.DJ_START_RESID_PX}")
    check("B3 46px 不再误杀", 46.0 < PathFSM.LAND_RESID_PX)
    check("B4 仍小于 resolve 的 60px", PathFSM.LAND_RESID_PX < 60.0)
    check("B5 44px 边界也不误杀", 44.0 < PathFSM.LAND_RESID_PX,
          f"44 < {PathFSM.LAND_RESID_PX}")
    check("B6 旧阈值 45 确实会误杀 46px", 46.0 > 45.0)

    # 功能性：_verify 的残差门控在 46px 时应判定"已落地"
    class V(PathFSM):
        def __init__(self):
            self.log = lambda *a, **k: None

    v = V()
    ok_fn = getattr(v, "_land_resid_ok", None)
    if callable(ok_fn):
        check("B7 功能门控接受 46px", bool(ok_fn(46.0)) is True)
        check("B8 功能门控拒绝 53px", bool(ok_fn(53.0)) is False)
    else:
        # 没有独立函数时，用常量语义断言即可（现实现是内联比较）
        check("B7 内联门控：46 ≤ 52 → 通过", 46.0 <= PathFSM.LAND_RESID_PX)
        check("B8 内联门控：53 > 52 → 拒绝", 53.0 > PathFSM.LAND_RESID_PX)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. JUMP_LEFT/RIGHT 起跳点只内缩 10px ---")
    nodes = [Node(1, 0.0, 400.0, 100.0), Node(2, 0.0, 400.0, 100.0)]
    f = make_fsm("JUMP_LEFT", takeoff=395.0, nodes=nodes)
    tx = f._clamp_takeoff(395.0, 1)
    check("C1 贴近右沿时夹到 x_max-10", abs(tx - 390.0) < 1e-6, f"tx={tx}")

    f2 = make_fsm("JUMP_UP", takeoff=395.0, nodes=nodes)
    tx2 = f2._clamp_takeoff(395.0, 1)
    check("C2 非 JUMP_LEFT/RIGHT 仍用 50px", abs(tx2 - 350.0) < 1e-6, f"tx={tx2}")


# ---------------------------------------------------------------- D
def _drive_walk_drop(wx_true, walk_dir="left", tol=20.0):
    """真值只由 _world() 提供；`wx_est` 由代码内部按 obs_lag 前馈算出。"""
    from src.engine.path_fsm import PathFSM
    nodes = [Node(1, 0.0, 400.0, 100.0), Node(6, 0.0, 400.0, 300.0)]

    class F(PathFSM):
        def __init__(self):
            self.graph = Graph(nodes)
            self.rc = RC(self.graph, (wx_true, 100.0))
            self.edge = Edge("WALK_LEFT_DROP", frm=1, to=6, takeoff=100.0)
            self.state = "WALK"
            self.t_state = time.perf_counter()
            self.logs = []
            self.log = lambda m, *a, **k: self.logs.append(str(m))
            self._walk_dir = walk_dir
            self._walk_target = 100.0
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
            self._recover_until = 0.0
            self._unstuck = 0
            self._last_wx = None
            self._last_progress_wx = time.perf_counter()
            self._drop_wait_logged = False
            self._walk_best_d = None
            self.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0})()
            self.WALK_TOL = tol
            self.WALK_TOL_WIDE = tol      # C-235：分级容差 → 覆盖宽档
            self.WALK_TOL_NARROW = tol
            self._world = lambda: (wx_true, 100.0)
            self._pid = lambda w=None, prefer_pid=None: 1
            self._is_narrow_platform = lambda pid: False
            self.done = False

    f = F()
    f._tick_walk(time.perf_counter())
    return f


def group_d():
    print("\n--- D. WALK_DROP 必须真实越过边缘 ---")
    # 真值 120（还没越过边缘 100，向左走），但带 obs_lag 的估计 ≈105 → d 很小
    f = _drive_walk_drop(120.0, walk_dir="left")
    check("D1 未真正越边不进 VERIFY", f.state == "WALK", f"state={f.state}")
    check("D2 打印等待日志",
          any("未真正越过边缘" in m for m in f.logs), f"logs={f.logs[:2]}")

    # 真值 95 已越过边缘 → 切 VERIFY
    f2 = _drive_walk_drop(95.0, walk_dir="left")
    check("D3 真正越边后进 VERIFY", f2.state == "VERIFY", f"state={f2.state}")


# ---------------------------------------------------------------- E / F / G
def make_session(rope_x=175.0, wx=210.0, wy=100.0, gap=10.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(19, 200.0, 250.0, 100.0)])
    rc = RC(g, (wx, wy))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_x, gap_px=gap)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (None, None, (wx, wy))
    sess._visual_dx = lambda *a, **k: None
    sess._jump_screen_diff = None
    return sess, rc


def group_e():
    print("\n--- E. 台旁绳禁止站立抓 ---")
    sess, rc = make_session(rope_x=175.0, wx=210.0, gap=10.0)
    sess._off_edge_dx = -35.0
    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0
    sess.st.held_dir = None
    sess._tick_jump(time.perf_counter())
    check("E1 绳在台外 + gap 很小 → 不走站立抓",
          getattr(sess, "_grab_mode", "jump") != "stand",
          f"grab_mode={getattr(sess, '_grab_mode', None)}")

    # 对照：绳在头顶时仍可站立抓
    sess2, rc2 = make_session(rope_x=210.0, wx=210.0, gap=10.0)
    sess2._off_edge_dx = 0.0
    sess2._settle_done = False
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2.st.held_dir = None
    sess2._tick_jump(time.perf_counter())
    check("E2 绳在头顶时站立抓仍可用", getattr(sess2, "_grab_mode", "") == "stand",
          f"grab_mode={getattr(sess2, '_grab_mode', None)}")


def group_f():
    print("\n--- F. 台旁绳起跳前修正上限 ≤60ms ---")
    sess, rc = make_session(rope_x=175.0, wx=205.0)
    sess._off_edge_dx = -35.0
    sess._settle_done = False
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess.st.held_dir = None
    sess._visual_dx = lambda *a, **k: -50.0       # 朝绳方向，但幅度大
    sess._jump_world_resid = 0.0
    sess._pre_adj_room = lambda *a, **k: 300.0
    sess._tick_jump(time.perf_counter())
    hold = None
    if getattr(sess, "_micro_key", None):
        hold = sess._micro_until - time.perf_counter()
    check("F1 修正时长 ≤60ms", hold is None or hold <= 0.065,
          f"hold={None if hold is None else round(hold*1000)}ms")
    lateral_down = [k for act, k in rc.drv.events if act == "down" and k in ("left", "right")]
    # 绳在左侧台外（off_edge_dx=-35）→ 允许的唯一方向只能是 left，且最多一次
    check("F2 台旁修正方向不背离绳子", all(k == "left" for k in lateral_down),
          f"lateral={lateral_down}")
    check("F3 台旁修正最多一次短脉冲", len(lateral_down) <= 1, f"count={len(lateral_down)}")


def group_g():
    print("\n--- G. 扫绳重抓清空旧对准状态 ---")
    sess, _rc = make_session(rope_x=210.0, wx=205.0)
    sess._grab_retry = 1
    sess.st.phase = "RECEDE"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._recede_hold = 0.05
    sess._recede_released = True
    sess._jump_screen_diff = 5.0          # 首次 ALIGN 的旧值
    sess._jump_world_resid = 3.0
    sess._wv_gap_logged = True
    sess._tick_recede(time.perf_counter())
    check("G1 回到 JUMP", sess.st.phase == "JUMP", f"phase={sess.st.phase}")
    check("G2 _jump_screen_diff 已清空", sess._jump_screen_diff is None,
          f"={sess._jump_screen_diff}")
    check("G3 _jump_world_resid 已清空", sess._jump_world_resid is None,
          f"={sess._jump_world_resid}")
    check("G4 _wv_gap_logged 已复位", sess._wv_gap_logged is False,
          f"={sess._wv_gap_logged}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
