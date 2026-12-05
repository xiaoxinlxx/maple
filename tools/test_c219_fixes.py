"""test_c219_fixes.py - C-219 六项修复的离线单测（不碰游戏）

覆盖：
  A. `CLIMB_ROPE_UP` 走 `_start_climb()`，**不进** `_tick_jump`
  B. `CLIMB_ROPE_DOWN` 走"按住 ↓ 下绳"，也不进 `_tick_jump`
  C. `DJ_START_RESID_PX` 已放宽到 45（35px 残差不取消）
  D. `ClimbSession._wx_velocity` 限幅 ±200px/s，且微修正后不做速度补偿（不反向）
  E. 掉层（wy 比起点低 >72px）立刻 abort，不盲扫
  F. 有后台 sensor 时 `_rope_above` 不同步抓帧（耗时应 <5ms）
  G. 定位冻结第 2 次触发自愈（重新聚焦 + ESC）

运行：python tools/test_c219_fixes.py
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
        self.focus_calls = 0
        self.esc_calls = 0

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k))
        if k == "esc":
            self.esc_calls += 1

    def ensure_focus(self, *a, **k):
        self.focus_calls += 1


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
    def __init__(self, action, frm=1, to=2, trigger=500.0):
        self.action = action
        self.from_id = frm
        self.to_id = to
        self.takeoff_x = trigger
        self.trigger_x = trigger
        self.ladder_id = 2
        self.landing_x_range = None


def make_fsm(action):
    from src.engine.path_fsm import PathFSM
    g = Graph([Node(1, 0.0, 1000.0, 100.0), Node(2, 0.0, 1000.0, 100.0)])

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.rc = RC(g, (500.0, 100.0))
            self.edge = Edge(action)
            self.state = "WALK"
            self.t_state = time.perf_counter()
            self.log = lambda *a, **k: None
            self._walk_dir = None
            self._walk_target = 500.0
            self._pulse_ready_at = 0.0
            self._pulse_key = None
            self._jump_stage = 0
            self._dj_stage = 0
            self._rope_down_until = 0.0
            self.calls = []
            self.done = False

    f = F()
    # 打桩：记录被调到哪个分支
    f._start_climb = lambda now: f.calls.append("start_climb")
    f._goto = lambda phase, now: (f.calls.append(f"goto:{phase}"), setattr(f, "state", phase))
    f._tick_jump = lambda now: f.calls.append("tick_jump")
    return f


def drive_walk_to_arrival(f):
    """让 _tick_walk 走到"到位"分支（世界坐标正好在目标上）。"""
    f._world = lambda: (f._walk_target, 100.0)
    f._pid = lambda w=None, prefer_pid=None: 1
    f.WALK_TOL = 12.0
    f._is_narrow_platform = lambda pid: False
    f._release_walk_key = lambda: None
    f._walk_off_hit = lambda *a, **k: False
    f._pulse_tick = lambda now: None
    f._walk_grace_until = time.perf_counter() + 5
    # _tick_walk 会用到这些内部字段（真实 PathFSM 在 __init__ 里就有）
    f._wx_vx = None
    f._wx_vx_at = None
    f._wx_last = None
    f._walk_stalls = 0
    f._walk_last_x = None
    f._walk_progress_at = time.perf_counter()
    f._hold_until = 0.0
    f._walk_mode = "drive"
    f._recover_until = 0.0
    f._unstuck = 0
    f._last_wx = None
    f._last_progress_wx = time.perf_counter()
    f.WALK_SPEED = 125.0
    f.WALK_OBS_LAG = 0.115
    f.WALK_EDGE_MARGIN = 10.0
    f._jump_brake_at = 0.0
    f._jump_brake_done = False
    f._walk_off_since = None
    f._walk_off_pid = None
    f._walk_sib_logged = False
    f.stats = type("S", (), {"walk_deviations": 0, "stall_recoveries": 0})()
    f._walk_dev_streak = 0
    f._tick_walk(time.perf_counter())


# ---------------------------------------------------------------- A / B
def group_a_b():
    print("\n--- A. CLIMB_ROPE_UP 走 _start_climb，不进 _tick_jump ---")
    f = make_fsm("CLIMB_ROPE_UP")
    drive_walk_to_arrival(f)
    check("A1 调用 _start_climb", "start_climb" in f.calls, f"calls={f.calls}")
    check("A2 未误入 _tick_jump", "tick_jump" not in f.calls, f"calls={f.calls}")

    print("\n--- B. CLIMB_ROPE_DOWN 按住 ↓ 下绳，不进 _tick_jump ---")
    f2 = make_fsm("CLIMB_ROPE_DOWN")
    drive_walk_to_arrival(f2)
    check("B1 未误入 _tick_jump", "tick_jump" not in f2.calls, f"calls={f2.calls}")
    check("B2 按住 down", ("down", "down") in f2.rc.drv.events, f"events={f2.rc.drv.events}")
    check("B3 进入 CLIMB 相位", f2.state == "CLIMB", f"state={f2.state}")

    print("\n--- B'. 下绳到时自动松键并进 VERIFY ---")
    f2._tick_rope_down(time.perf_counter() + 3.0)
    check("B4 到时松 down", ("up", "down") in f2.rc.drv.events, f"events={f2.rc.drv.events[-3:]}")
    check("B5 转入 VERIFY", f2.state == "VERIFY", f"state={f2.state}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. DJ_START_RESID_PX 放宽到 45 ---")
    from src.engine.path_fsm import PathFSM
    # C-221 把 DJ_START_RESID_PX 从 45 放宽到 52（与 LAND_RESID_PX 对齐）
    check("C1 ≥45（C-221 起为 52）", PathFSM.DJ_START_RESID_PX >= 45.0,
          f"={PathFSM.DJ_START_RESID_PX}")
    check("C2 35px 残差不再取消", 35.0 <= PathFSM.DJ_START_RESID_PX,
          f"35 <= {PathFSM.DJ_START_RESID_PX}")
    check("C3 与 LAND_RESID_PX 同量级",
          abs(PathFSM.DJ_START_RESID_PX - PathFSM.LAND_RESID_PX) < 1e-9,
          f"{PathFSM.DJ_START_RESID_PX} vs {PathFSM.LAND_RESID_PX}")


# ---------------------------------------------------------------- D
def make_session(world_y=100.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(19, 200.0, 250.0, 100.0)])
    state = {"y": world_y, "x": 205.0}
    rc = RC(g, (205.0, world_y))
    rc.world_fn = lambda: (state["x"], state["y"])
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(210.0, gap_px=200.0)
    sess._world = lambda: (state["x"], state["y"])
    sess._sense = lambda now: (None, None, (state["x"], state["y"]))
    return sess, rc, state


def group_d():
    print("\n--- D. _wx_velocity 限幅 + 微修正后不反向 ---")
    sess, _rc, _st = make_session()
    now = time.perf_counter()
    # 单帧跳一格 16px / 0.02s = 800px/s 的假速度（3 个样本）
    sess._wx_hist = [(now - 0.20, 200.0), (now - 0.10, 216.0), (now, 232.0)]
    v = sess._wx_velocity()
    check("D1 假速度被限幅到 ≤200", v is not None and abs(v) <= 200.0 + 1e-6,
          f"vx={None if v is None else round(v)}")

    sess._wx_hist = [(now - 0.20, 200.0), (now - 0.10, 205.0), (now, 210.0)]   # 50px/s 真实速度
    v2 = sess._wx_velocity()
    check("D2 正常速度不被压平（≈50）", v2 is not None and 40 <= v2 <= 60,
          f"vx={None if v2 is None else round(v2)}")

    sess._wx_hist = [(now - 0.05, 200.0), (now, 216.0)]                       # 样本不足
    check("D3 样本不足返回 None", sess._wx_velocity() is None)

    # 微修正后：即使 hist 有负向假速度，也不做速度补偿
    sess._wx_hist = [(now - 0.30, 300.0), (now - 0.15, 250.0), (now, 200.0)]
    sess._micro_done_at = now - 0.05          # 刚完成微修正
    eff = sess._eff_wx((205.0, 100.0))
    check("D4 微修正后 _eff_wx 不做速度补偿", eff is not None and abs(eff - 205.0) < 1e-6,
          f"eff={eff}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 掉层后立刻 abort（不盲扫） ---")
    sess, _rc, st = make_session(world_y=100.0)
    sess._start_wy = 100.0
    check("E1 未掉层时不 abort", sess._dropped_layer() is False)
    st["y"] = 100.0 + 80.0                 # 掉下 80px > 72
    # C-256：首帧只标"疑似掉层"并进入 0.2s 复核（防单帧向上抖动误判）；
    # 复核窗过后仍成立才算真掉层。
    first = sess._dropped_layer()
    sess._drop_spike_until = time.perf_counter() - 0.01
    check("E2 掉层被识别（首帧疑似 → 复核后确认）",
          first is False and sess._dropped_layer() is True,
          f"first={first}")
    sess.st.phase = "HOLD"
    sess.st.t_phase = time.perf_counter() - 2.0
    sess.st.last_progress = time.perf_counter() - 2.0
    sess._tick_hold(time.perf_counter())
    check("E3 HOLD 阶段立刻中止", sess.done is True and sess.ok is False,
          f"done={sess.done} phase={sess.st.phase}")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 有 sensor 时 _rope_above 不同步抓帧 ---")
    sess, rc, _st = make_session()

    class Col:
        x = 210.0

    class Sensor:
        latest = (time.perf_counter(), None, None, None, [Col()])

    sess.sensor = Sensor()
    # 若走同步抓帧，这里会抛（说明被调用了）
    rc._rope_above_head = lambda x: (_ for _ in ()).throw(RuntimeError("同步抓帧被调用"))

    t0 = time.perf_counter()
    val = sess._rope_above(time.perf_counter(), 210.0)
    cost = (time.perf_counter() - t0) * 1000.0
    check("F1 不抛异常（未走同步抓帧）", True)
    check("F2 耗时 <5ms", cost < 5.0, f"{cost:.2f}ms")
    check("F3 有绳 → True", val is True, f"val={val}")

    class SensorStale:
        latest = (time.perf_counter() - 5.0, None, None, None, [])

    sess2, rc2, _ = make_session()
    sess2.sensor = SensorStale()
    rc2._rope_above_head = lambda x: (_ for _ in ()).throw(RuntimeError("同步抓帧被调用"))
    val2 = sess2._rope_above(time.perf_counter(), 210.0)
    check("F4 sensor 过期也不回退同步抓帧", val2 is None, f"val={val2}")


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. 定位冻结第 2 次触发自愈 ---")
    from src.engine.path_fsm import PathFSM

    class F(PathFSM):
        def __init__(self):
            self.graph = Graph([Node(1, 0.0, 1000.0, 100.0)])
            self.rc = RC(self.graph, (500.0, 100.0))
            self.logs = []
            self.log = lambda msg, *a, **k: self.logs.append(msg)
            self._release_all = lambda: None
            self._loc_freeze_hits = 0

    f = F()
    now = time.perf_counter()
    r1 = f._loc_freeze_heal(now, "test")
    check("G1 第 1 次不触发", r1 is False, f"hits={f._loc_freeze_hits}")
    r2 = f._loc_freeze_heal(now + 0.1, "test")
    check("G2 第 2 次触发自愈", r2 is True)
    check("G3 重新聚焦窗口", f.rc.drv.focus_calls >= 1, f"focus={f.rc.drv.focus_calls}")
    check("G4 点按 ESC", f.rc.drv.esc_calls >= 1, f"esc={f.rc.drv.esc_calls}")
    check("G5 日志明确提示", any("疑似窗口失焦" in m for m in f.logs), f"logs={f.logs[:2]}")


if __name__ == "__main__":
    group_a_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
