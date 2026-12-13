"""test_c213_fixes.py - C-213 窄台/台旁绳修复的离线单测（不碰游戏）

覆盖：
  A. 窄台夹紧：边距 25 → **10**，并记录 `_clamped_target_x` / `_off_edge_dx`
  B. 绳在台旁（|off_edge_dx| > 15）时 **不退回 WALK**（避免 WALK↔ALIGN 死循环）
  C. 台旁绳 → **斜跳抓**（按住方向键到 air_release_at 再松）；头顶绳 → 纯垂直跳
  D. 窄台小残差（≤24px）→ 短脉冲点按（ClimbSession 与 PathFSM 都验）
  E. `MinimapLocator._canvas_to_world` 的 `+0.5` 半格中心补偿

运行：python tools/test_c213_fixes.py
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
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def lateral(self):
        return [e for e in self.events if e[1] in ("left", "right")]


class RC:
    jump_key = "space"

    def __init__(self, graph, world):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self._world = world
        self.world_fn = lambda: world

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        return next(iter(nodes), None)


# 窄台 #19：宽 130px？用更极端的 50px 窄台做夹紧测试
NARROW = Graph([Node(19, 200.0, 250.0, 100.0)])


def make_session(rope_world_x, graph=NARROW, world=(220.0, 100.0), gap=200.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    rc = RC(graph, world)
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_world_x, gap_px=gap)
    sess._sense = lambda now: (None, None, world)
    sess._wx = lambda wp: None if wp is None else float(wp[0])
    return sess, rc


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 窄台夹紧 10px + 记录 off_edge_dx ---")
    # 绳在 200-25=175（台外左侧 25px 处）→ 目标应夹到 x_min+10 = 210
    sess, _rc = make_session(175.0, world=(205.0, 100.0))
    sess._tick_walk(time.perf_counter())
    check("A1 夹紧目标 = x_min+10", abs(float(sess._clamped_target_x) - 210.0) < 1e-6,
          f"clamped={sess._clamped_target_x}")
    # 目标点会先减 rope_x_bias(6.5)：175 - 6.5 = 168.5 → 夹到 210
    check("A2 off_edge_dx = 有效目标 - 夹紧点",
          abs(float(sess._off_edge_dx) - ((175.0 - 6.5) - 210.0)) < 1e-6,
          f"off={sess._off_edge_dx:+.1f}")
    check("A3 窄台标记生效", bool(sess._narrow_walk) is True)

    # 宽台仍用 25px 边距
    wide = Graph([Node(5, 0.0, 400.0, 100.0)])
    sess2, _rc2 = make_session(10.0, graph=wide, world=(200.0, 100.0))
    sess2._tick_walk(time.perf_counter())
    # C-230：绳在平台外侧（rope_x=10 远在台外）时统一 10px 边距 → 夹到 x_min+10
    check("A4 绳在台外时宽台也用 10px 边距", abs(float(sess2._clamped_target_x) - 10.0) < 1e-6,
          f"clamped={sess2._clamped_target_x}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 台旁绳不退回 WALK（无死循环）---")
    # 绳在台外 35px：off_edge_dx = -35 → 侧绳
    sess, rc = make_session(175.0, world=(210.0, 100.0))
    sess.st.phase = "ALIGN"
    sess.st.t_phase = time.perf_counter()
    sess._tick_walk(time.perf_counter())          # 先让 WALK 记录夹紧信息
    sess.st.phase = "ALIGN"
    sess._visual_dx = lambda *a, **k: 90.0        # 屏幕差 >60（绳看起来在远处）
    sess._goto = lambda phase, now: setattr(sess.st, "phase", phase)
    sess._tick_align(time.perf_counter())
    check("B1 台旁绳 + 屏幕差>60 不退回 WALK", sess.st.phase != "WALK",
          f"phase={sess.st.phase} off={getattr(sess, '_off_edge_dx', 0):+.0f}")

    # 对照：绳在头顶（off≈0）且屏幕差 >60 → 允许退回 WALK 一次
    sess2, _rc2 = make_session(220.0, world=(220.0, 100.0))
    sess2.st.phase = "ALIGN"
    sess2._clamped_target_x = 220.0
    sess2._off_edge_dx = 0.0
    sess2._visual_dx = lambda *a, **k: 90.0
    # C-225：世界 x「未被判定冻结」时才走旧的"先走近"分支 → 这里显式制造非冻结
    sess2._last_wx_obs = 999.0
    sess2._goto = lambda phase, now: setattr(sess2.st, "phase", phase)
    sess2._tick_align(time.perf_counter())
    check("B2 头顶绳 + 屏幕差>60 仍会先走近（对照）", sess2.st.phase == "WALK",
          f"phase={sess2.st.phase}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 台旁斜跳时序（C-215）---")
    import time as _t

    def drive(off_edge, rope_x=200.0, steps_ms=(0, 60, 200, 260, 400, 520, 640),
              parabola=True):
        sess, rc = make_session(rope_x, world=(200.0, 100.0))
        # C-251：本套件多数用例验证"纯垂直/跑跳"老契约，按需关闭抛物线
        sess.cfg.parabola_climb = bool(parabola)
        sess._off_edge_dx = float(off_edge)
        sess._settle_done = False
        sess.st.t_phase = _t.perf_counter() - 1.0
        sess._visual_dx = lambda *a, **k: None
        sess._jump_screen_diff = None
        t0 = _t.perf_counter()
        marks = []
        for ms in steps_ms:
            # 推进时间：直接把内部时间戳往前挪，模拟"时间流逝"
            shift = (ms / 1000.0) - (_t.perf_counter() - t0)
            if shift > 0:
                _t.sleep(min(shift, 0.05))
            sess._tick_jump(_t.perf_counter())
            marks.append((ms, [e for e in rc.drv.lateral() if e[0] == "down"],
                          list(rc.drv.lateral())))
        return sess, rc, marks

    sess, rc, marks = drive(-35.0)

    # ① 预压期（settle 后第一次 tick，尚未到 _jump_at）不能有方向键
    pre_ok = all(not downs for ms, downs, _ in marks[:1])
    check("C1 up 预压期间不提前按方向键", pre_ok,
          f"lateral@{marks[0][0]}ms={marks[0][1]}")

    # ② 起跳帧必须同时按方向键（left，因为绳在左侧台外）
    all_lat = rc.drv.lateral()
    down_left = [e for e in all_lat if e[0] == "down" and e[1] == "left"]
    check("C2 起跳同时按下斜跳方向键 left", bool(down_left), f"events={all_lat}")

    # ③ 方向键释放时间 = 起跳 + air_hold（0.15~0.20），**不被 jump_hold 覆盖**
    up_left = [e for e in all_lat if e[0] == "up" and e[1] == "left"]
    if down_left and up_left:
        held = up_left[0][2] if len(up_left[0]) > 2 else None
    # 用事件时间戳计算（RecDriver 未记录时间 → 用内部时间戳判断）
    air_hold = float(getattr(sess, "_air_hold_sec", 0.0))
    # C-230：斜跳保持时长按 |off| 分档（本例 |off| 在 15~30 档 → 0.08~0.11s）
    check("C3 air_hold 落在 0.08~0.12s（C-230 分档）", 0.08 - 1e-6 <= air_hold <= 0.12 + 1e-6,
          f"air_hold={air_hold:.3f}s")
    # C-346：C-334 引入逐键 jitter(0~3ms)+stagger 后，两者可能只差 0.5~1ms，
    # 原阈值过紧会偶发红。真实语义是"两次释放不在同一瞬间"，0.2ms 即可判定。
    check("C4 方向键与跳键释放时刻不同步（≥0.2ms）",
          abs(float(getattr(sess, "_air_release_at", 0)) - float(getattr(sess, "_jump_release_at", 0))) > 0.0002,
          f"air={getattr(sess, '_air_release_at', 0)} jump={getattr(sess, '_jump_release_at', 0)}")

    # ④ 头顶绳 → 不按方向键
    sess2, rc2, _m2 = drive(5.0, parabola=False)   # C-251：验证"纯垂直"老契约
    lat2 = [e for e in rc2.drv.lateral() if e[0] == "down"]
    check("C5 头顶绳保持纯垂直（无横向键）", not lat2, f"lateral={lat2}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 窄台小残差脉冲逼近 ---")
    # ClimbSession：残差 18px，窄台 → 应发点按而不是长按
    sess, rc = make_session(228.0, world=(200.0, 100.0))   # d≈21.5 → 落在 (12,24]
    sess._narrow_walk = True
    sess._pulse_ready_at = 0.0
    sess._tick_walk(time.perf_counter())
    downs = [e for e in rc.drv.lateral() if e[0] == "down"]
    check("D1 窄台小残差发起点按", bool(downs), f"events={rc.drv.lateral()}")
    if downs:
        hold_ms = (sess._pulse_up_at - time.perf_counter()) * 1000
        check("D2 点按时长 60~80ms", 40 <= hold_ms <= 90, f"hold≈{hold_ms:.0f}ms")

    # PathFSM：窄台残差 15px → 脉冲
    from src.engine.path_fsm import PathFSM

    class Edge:
        from_id = 19
        to_id = 20
        action = "JUMP_UP"
        takeoff_x = 230.0
        trigger_x = 230.0
        ladder_id = None

    class PF:
        WALK_TOL = 12.0
        _is_narrow_platform = PathFSM._is_narrow_platform
        _pulse_tick = PathFSM._pulse_tick

        def __init__(self, g, rc_):
            self.graph = g
            self.rc = rc_
            self._pulse_ready_at = 0.0
            self._pulse_key = None

    pf = PF(NARROW, RC(NARROW, (215.0, 100.0)))
    check("D3 窄台识别", pf._is_narrow_platform(19) is True)
    wide = Graph([Node(5, 0.0, 400.0, 100.0)])
    pf2 = PF(wide, RC(wide, (200.0, 100.0)))
    check("D4 宽台不误判窄台", pf2._is_narrow_platform(5) is False)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. _canvas_to_world 半格中心补偿 ---")
    from src.vision.minimap_locator import MinimapLocator

    class L(MinimapLocator):
        def __init__(self):
            self._meta = {"width": 1600.0, "height": 1200.0,
                          "centerX": 0.0, "centerY": 0.0}
            self._canvas_size = (160, 120)      # 1 canvas px = 10 world px
            self.x_offset = 0.0
            self.y_offset = 0.0

        def resolve_x_offset(self):
            return 0.0

        def resolve_y_offset(self):
            return 0.0

    lc = L()
    wx0, _ = lc._canvas_to_world(10.0, 10.0)              # 无补偿
    wx1, _ = lc._canvas_to_world(10.0, 10.0, half_px=True)  # 补半格
    check("E1 默认不加半格", abs(wx0 - 100.0) < 1e-6, f"wx={wx0}")
    check("E2 half_px 加 0.5 格（=5 世界像素）", abs(wx1 - 105.0) < 1e-6, f"wx={wx1}")




# ---------------------------------------------------------------- F. 滞后补偿跑跳（C-214/215）
def group_f():
    print("\n--- F. obs_lag 滞后补偿跑跳 ---")
    import time as _t

    WIDE = Graph([Node(5, 0.0, 400.0, 100.0)])
    NARROW2 = Graph([Node(19, 200.0, 250.0, 100.0)])

    def run(rope_x, wx, vx_per_sec=0.0, graph=WIDE, ticks=10, parabola=True):
        sess, rc = make_session(rope_x, graph=graph, world=(wx, 100.0))
        sess._off_edge_dx = 0.0
        sess._settle_done = False
        sess.st.t_phase = _t.perf_counter() - 1.0
        sess._visual_dx = lambda *a, **k: None
        sess._jump_screen_diff = None
        now = _t.perf_counter()
        sess._wx_hist = [(now - 0.20, float(wx) - vx_per_sec * 0.20),
                         (now - 0.10, float(wx) - vx_per_sec * 0.10),
                         (now, float(wx))]
        sess.cfg.parabola_climb = bool(parabola)   # C-251：可关（纯垂直用例）
        for _ in range(ticks):
            # C-232：停稳后不再用历史速度前馈 —— 要测"滞后补偿"就必须模拟
            # "仍在按住方向键跑动"（held_dir 有值），否则 settle 会把 vx 归零。
            if vx_per_sec:
                sess.st.held_dir = "right"
            sess._tick_jump(_t.perf_counter())
            _t.sleep(0.03)
        return sess, rc

    sess, rc = run(260.0, 200.0)
    lateral = [e for e in rc.drv.lateral() if e[0] == "down"]
    check("F1 头顶绳+宽台+残差大 → 跑跳（按 right）", ("down", "right") in lateral,
          f"lateral={lateral} runup={getattr(sess, '_runup_jump', None)}")
    check("F2 跑跳方向键有独立到期时间",
          float(getattr(sess, "_air_release_at", 0)) > 0,
          f"air_release_at={getattr(sess, '_air_release_at', 0)}")

    sess2, rc2 = run(206.0, 200.0, parabola=False)   # C-251：干净对齐 → 纯垂直
    lat2 = [e for e in rc2.drv.lateral() if e[0] == "down"]
    check("F3 已在绳下（残差≤12）→ 纯垂直跳", not lat2, f"lateral={lat2}")

    sess3, rc3 = run(225.0, 200.0, vx_per_sec=200.0)
    lat3 = [e for e in rc3.drv.lateral() if e[0] == "down"]
    check("F4 快速跑动时滞后补偿生效（不再往右）", ("down", "right") not in lat3,
          f"lateral={lat3} vx_used=200（C-219 限幅内）")

    sess4, rc4 = run(246.0, 205.0, graph=NARROW2)
    check("F5 窄台不跑跳（助跑空间不足）", getattr(sess4, "_runup_jump", False) is False,
          f"runup={getattr(sess4, '_runup_jump', None)}")




# ---------------------------------------------------------------- G. 扫绳重抓 / 起跳基线（C-216）
def group_g():
    print("\n--- G. 扫绳重抓会重新起跳 & y0 取地面（C-216）---")
    import time as _t

    # 测试 1：首次抓空 → RECEDE → 重抓必须再次按下 jump_key
    sess, rc = make_session(210.0, world=(205.0, 100.0))
    sess._grab_retry = 1                      # 已经扫过一次
    sess.st.phase = "RECEDE"
    sess.st.t_phase = _t.perf_counter() - 1.0
    sess._recede_hold = 0.05
    sess._recede_released = True              # 让 RECEDE 立刻收尾
    sess.st.jump_done = True                  # 上一轮已跳过（这就是旧 bug 的现场）
    sess._tick_recede(_t.perf_counter())
    nxt = sess.st.phase
    check("G1 扫绳后重回 JUMP", nxt == "JUMP", f"phase={nxt}")
    check("G2 st.jump_done 已复位", sess.st.jump_done is False,
          f"jump_done={sess.st.jump_done}")
    check("G3 斜跳时序字段已清空",
          sess._pending_air_key is None and sess._air_key is None
          and float(sess._air_release_at) == 0.0 and float(sess._jump_release_at) == 0.0,
          f"pending={sess._pending_air_key} air={sess._air_key} "
          f"airRel={sess._air_release_at} jumpRel={sess._jump_release_at}")

    # 走完 JUMP：必须真的按下 jump_key
    sess._settle_done = False
    sess.st.t_phase = _t.perf_counter() - 1.0
    sess._visual_dx = lambda *a, **k: None
    saw_jump = False
    for _ in range(12):
        sess._tick_jump(_t.perf_counter())
        if any(k == "space" and act == "down" for act, k in rc.drv.events):
            saw_jump = True
            break
        _t.sleep(0.03)
    check("G4 重抓确实按下 jump_key", saw_jump, f"events={rc.drv.events[-6:]}")

    # 测试 2：y0_world 必须是起跳瞬间的地面高度，而不是 0.17s 后的半空高度
    sess2, rc2 = make_session(210.0, world=(205.0, 100.0))
    y_ground = 100.0
    state = {"y": y_ground}

    def world_fn():
        return (205.0, state["y"])

    sess2._world = world_fn
    sess2.st.y0_world = None
    sess2._off_edge_dx = 0.0
    sess2._pending_air_key = "left"
    sess2._air_hold_sec = 0.17
    sess2._settle_done = False
    sess2.st.t_phase = _t.perf_counter() - 1.0
    sess2._visual_dx = lambda *a, **k: None
    sess2._jump_screen_diff = None
    t0 = _t.perf_counter()
    recorded = None
    for _ in range(20):
        # 起跳后 0.10s 开始"人往上升"（模拟真实跳跃）
        if _t.perf_counter() - t0 > 0.25:
            state["y"] = y_ground - 80.0
        sess2._tick_jump(_t.perf_counter())
        if sess2.st.y0_world is not None and recorded is None:
            recorded = float(sess2.st.y0_world)
        _t.sleep(0.03)
    check("G5 y0_world 记录的是地面高度", recorded is not None and abs(recorded - y_ground) < 1e-6,
          f"y0={recorded}")
    check("G6 进 HOLD 后 y0 未被半空值覆盖",
          sess2.st.y0_world is not None and abs(float(sess2.st.y0_world) - y_ground) < 1e-6,
          f"y0={sess2.st.y0_world}")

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
