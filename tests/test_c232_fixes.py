"""test_c232_fixes.py - C-232 四项修复的离线单测

覆盖：
  A. 窄台脉冲必须"按下 → 松键 → 停稳 100ms"闭环（不再连发推下台）
  B. 台旁绳 `_vis0` 与 `_off` **异号**时不反跳（方向服从几何侧）；30~50 档 85~115ms
  C. `settle` 停稳后 `_eff_wx` 不再用历史速度（不产生假残差甩飞）
  D. HOLD 冻结/停滞 3.5s：`rope_above=False` + `rise≥120` → TOP_HOLD；否则 abort

运行：python tests/test_c232_fixes.py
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
        self.t = 0.0

    def key_down(self, k):
        self.events.append(("down", k, time.perf_counter()))

    def key_up(self, k):
        self.events.append(("up", k, time.perf_counter()))

    def press_key(self, k, ms=60):
        self.events.append(("press", k, time.perf_counter()))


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


def make_session(off=0.0, vis=None, graph=None, wx=200.0, wy=100.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = graph or Graph([Node(19, 100.0, 400.0, 100.0)])
    rc = RC(g, (wx, wy))
    logs = []
    sess = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    sess.logs = logs
    sess.start(200.0, gap_px=200.0)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(300.0 + (vis or 0.0)), (wx, wy))
    sess._visual_dx = lambda a, r, w: vis
    sess._off_edge_dx = off
    sess.st.held_dir = None
    return sess, rc


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 窄台脉冲闭环（先松键停稳再发下一次）---")
    # 绳在台外（node 100..400 / 绳 460）→ 代码自己算出 _narrow_walk=True，
    # 角色站在 370 → d≈+20（≤24 走脉冲档）
    sess, rc = make_session(wx=370.0, wy=100.0)
    sess.st.phase = "WALK"
    sess.st.t_phase = time.perf_counter()
    sess.st.rope_world_x = 460.0
    sess._walk_off_hit = lambda *a, **k: False
    sess._pulse_key = None
    sess._pulse_ready_at = 0.0
    t0 = time.perf_counter()
    # 第一拍：按下
    sess._tick_walk(t0)
    k1 = getattr(sess, "_pulse_key", None)
    check("A1 第一拍按下方向键", k1 in ("left", "right"), f"key={k1}")
    downs = [e for e in rc.drv.events if e[0] == "down" and e[1] in ("left", "right")]
    check("A2 只按下一次（不连发）", len(downs) == 1, f"downs={len(downs)}")

    # 第二拍：未到点 → 不松不按
    sess._tick_walk(t0 + 0.01)
    ups = [e for e in rc.drv.events if e[0] == "up" and e[1] in ("left", "right")]
    check("A3 未按满不松键", not ups, f"ups={ups}")

    # 第三拍：到点 → 松键 + 停稳
    up_at = getattr(sess, "_pulse_up_at", 0.0)
    sess._tick_walk(up_at + 0.001)
    ups = [e for e in rc.drv.events if e[0] == "up" and e[1] in ("left", "right")]
    check("A4 到点松键", bool(ups), f"ups={ups}")
    check("A5 _pulse_key 已清空", getattr(sess, "_pulse_key", None) is None,
          f"key={getattr(sess, '_pulse_key', None)}")
    ready = float(getattr(sess, "_pulse_ready_at", 0.0))
    check("A6 停稳窗口 ≈100ms", ready - (up_at + 0.001) >= 0.09,
          f"ready_in={(ready-up_at)*1000:.0f}ms")

    # 第四拍：停稳窗内 → 不再按
    n_before = len([e for e in rc.drv.events if e[0] == "down" and e[1] in ("left", "right")])
    sess._tick_walk(ready - 0.01)
    n_after = len([e for e in rc.drv.events if e[0] == "down" and e[1] in ("left", "right")])
    check("A7 停稳窗内不连发", n_after == n_before, f"{n_before}→{n_after}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 台旁绳视野异号不反跳 + 30~50 档时长 ---")
    # off=-40（绳在左），vis=+30（视野说右）→ 异号 → 方向仍 left
    sess, rc = make_session(off=-40.0, vis=30.0)
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._settle_done = False
    sess._grab_retry = 0
    sess._jump_screen_diff = None
    sess._jump_world_resid = 0.0
    sess._pre_adj_room = lambda *a, **k: 300.0
    for _ in range(16):
        sess._tick_jump(time.perf_counter())
        if getattr(sess, "_pending_air_key", None) is not None:
            break
        time.sleep(0.02)
    key = getattr(sess, "_pending_air_key", None)
    check("B1 异号时方向按几何侧 left", key == "left", f"key={key}")
    hold = float(getattr(sess, "_air_hold_sec", 0.0))
    check("B2 -40px 用 85~115ms", 0.085 - 1e-9 <= hold <= 0.115 + 1e-9,
          f"hold={hold*1000:.0f}ms")

    # 同号：off=-40, vis=-20 → eff=20 → 45~65ms
    sess2, _rc2 = make_session(off=-40.0, vis=-20.0)
    sess2.st.phase = "JUMP"
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._settle_done = False
    sess2._jump_screen_diff = None
    sess2._jump_world_resid = 0.0
    sess2._pre_adj_room = lambda *a, **k: 300.0
    for _ in range(16):
        sess2._tick_jump(time.perf_counter())
        if getattr(sess2, "_pending_air_key", None) is not None:
            break
        time.sleep(0.02)
    hold2 = float(getattr(sess2, "_air_hold_sec", 0.0))
    check("B3 同号 eff=20 → 45~65ms", 0.045 - 1e-9 <= hold2 <= 0.065 + 1e-9,
          f"hold={hold2*1000:.0f}ms")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 停稳后 _eff_wx 不用历史速度 ---")
    sess, _rc = make_session()
    now = time.perf_counter()
    sess._wx_hist = [(now - 0.30, 300.0), (now - 0.15, 250.0), (now, 200.0)]
    sess.st.held_dir = None
    sess._settle_done = True
    sess._settle_started_at = now          # 时间戳"刚开"，旧逻辑会前馈
    eff = sess._eff_wx((200.0, 100.0))
    check("C1 停稳后 vx 视为 0", eff is not None and abs(eff - 200.0) < 1e-6, f"eff={eff}")

    sess2, _rc2 = make_session()
    sess2._wx_hist = [(now - 0.30, 300.0), (now - 0.15, 250.0), (now, 200.0)]
    sess2.st.held_dir = "left"             # 正在按方向 → 保留前馈
    sess2._settle_done = True
    eff2 = sess2._eff_wx((200.0, 100.0))
    check("C2 按住方向键仍前馈（对照）", eff2 is not None and abs(eff2 - 200.0) > 1.0,
          f"eff={eff2}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. HOLD 冻结/停滞止损 ---")
    def setup(rope_above, rise_y=-126.0):
        sess, _rc = make_session()
        now = time.perf_counter()
        sess.st.phase = "HOLD"
        sess.st.t_phase = now - 4.0
        sess.st.y0_world = 0.0
        sess.st.top_y = -400.0        # span=400 → 0.60*400=240 > rise，避开 C-231 分支
        sess.st.bottom_y = 0.0
        sess._start_wy = 0.0
        sess.st.last_progress = now - 4.0
        sess._hold_verified = True
        sess._visual_dx = lambda *a, **k: None
        sess._world = lambda: (200.0, rise_y)
        sess._sense = lambda n: (Anchor(300.0, 400.0), Rope(300.0), (200.0, rise_y))
        sess._rope_above = lambda *a, **k: rope_above
        # 锚点 y 已停滞 3s
        sess._anchor_y_prev = 400.0
        sess._anchor_y_since = now - 3.0
        sess._goto_called = None
        sess.aborted = None
        orig = sess._goto
        sess._goto = lambda ph, n: (setattr(sess, "_goto_called", ph), orig(ph, n))[1]
        sess.abort = lambda why="": setattr(sess, "aborted", why)
        return sess, now

    # D1：rise=150（≥120）+ rope_above=False → TOP_HOLD
    sess, now = setup(False, rise_y=-150.0)
    sess._tick_hold(now - 0.5)               # 第一拍：建立 best rise / 锚点基准
    sess.st.last_progress = now - 4.0        # 伪造"world_y 4s 无新高"
    sess._anchor_y_since = now - 3.0         # 伪造"锚点 3s 未动"
    sess._tick_hold(now)
    check("D1 rise≥120 + 无绳 → 转 TOP_HOLD", sess._goto_called == "TOP_HOLD",
          f"goto={sess._goto_called}")

    # D2：rise=80（<120）+ rope_above=False → abort 止损
    sess2, now2 = setup(False, rise_y=-80.0)
    sess2._tick_hold(now2 - 0.5)
    sess2.st.last_progress = now2 - 4.0
    sess2._anchor_y_since = now2 - 3.0
    sess2._tick_hold(now2)
    check("D2 rise<120 → 提前 abort 止损", sess2.aborted is not None,
          f"aborted={sess2.aborted}")

    # D3：rope_above=True → 不 abort 也不 TOP_HOLD（还在爬）
    sess3, now3 = setup(True, rise_y=-150.0)
    sess3._tick_hold(now3 - 0.5)
    sess3.st.last_progress = now3 - 4.0
    sess3._anchor_y_since = now3 - 3.0
    sess3._tick_hold(now3)
    check("D3 绳仍在头顶 → 不动", sess3._goto_called is None and sess3.aborted is None,
          f"goto={sess3._goto_called} aborted={sess3.aborted}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
