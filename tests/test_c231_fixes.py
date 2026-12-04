"""test_c231_fixes.py - C-231 三项修复的离线单测

覆盖：
  A. 台旁绳（`_off_edge_dx=-49`）但**近场视野差 -12px** → 跳过斜跳，走纯垂直 ↑+跳
  B. 同一边但视野差 -49px → 斜跳时长被夹在 **≤115ms**（不再是 220ms）
  C. HOLD 爬到 `span*0.65` 后坐标冻结停滞：
       - `rope_above=True` → 保持 HOLD，不切 TOP_HOLD
       - `rope_above=False` → 切 TOP_HOLD
  D. `_tick_top_hold` 的 cz(0.3, 0.6, ...) 上界修正

运行：python tests/test_c231_fixes.py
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

    def lateral(self):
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


def make_session(off=-49.0, vis=-12.0, rope_above_fn=None):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(19, 100.0, 400.0, 100.0)])
    rc = RC(g, (200.0, 100.0))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(200.0, gap_px=200.0)
    sess._world = lambda: (200.0, 100.0)
    sess._sense = lambda now: (Anchor(300.0, 400.0), Rope(300.0 + vis), (200.0, 100.0))
    sess._visual_dx = lambda a, r, w: vis
    sess._off_edge_dx = off
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess.st.held_dir = None
    sess._settle_done = False
    sess._grab_retry = 0
    sess._jump_screen_diff = None
    sess._jump_world_resid = 0.0
    sess._pre_adj_room = lambda *a, **k: 300.0
    if rope_above_fn is not None:
        sess._rope_above = rope_above_fn
    return sess, rc


# ---------------------------------------------------------------- A / B
def group_ab():
    print("\n--- A. 视野已在吸附框内（±12px）→ 不斜跳 ---")
    sess, rc = make_session(off=-49.0, vis=-12.0)
    for _ in range(16):
        sess._tick_jump(time.perf_counter())
        if sess.st.jump_done:
            break
        time.sleep(0.02)
    check("A1 没有按任何横向键", not rc.drv.lateral(), f"lateral={rc.drv.lateral()}")
    check("A2 已按跳键", ("down", "space") in rc.drv.events or sess.st.jump_done,
          f"events={rc.drv.events[-4:]}")
    check("A3 未设置 pending 方向", getattr(sess, "_pending_air_key", None) is None,
          f"pending={getattr(sess, '_pending_air_key', None)}")

    print("\n--- B. 视野差 -49px → 斜跳时长 ≤115ms ---")
    sess2, rc2 = make_session(off=-49.0, vis=-49.0)
    for _ in range(16):
        sess2._tick_jump(time.perf_counter())
        if getattr(sess2, "_pending_air_key", None) is not None:
            break
        time.sleep(0.02)
    hold = float(getattr(sess2, "_air_hold_sec", 0.0))
    check("B1 斜跳时长 ≤115ms", hold <= 0.115 + 1e-9, f"hold={hold*1000:.0f}ms")
    check("B2 方向按视野（left）", getattr(sess2, "_pending_air_key", None) == "left",
          f"key={getattr(sess2, '_pending_air_key', None)}")
    check("B3 不再是 220~280ms", hold < 0.20, f"hold={hold*1000:.0f}ms")

    # eff_off 取 min(|off|, |vis|)：off=-90 / vis=-20 → 用 20 → 45~65ms 档
    sess3, _rc3 = make_session(off=-90.0, vis=-20.0)
    for _ in range(16):
        sess3._tick_jump(time.perf_counter())
        if getattr(sess3, "_pending_air_key", None) is not None:
            break
        time.sleep(0.02)
    hold3 = float(getattr(sess3, "_air_hold_sec", 0.0))
    check("B4 eff_off=min(90,20)=20 → 45~65ms", 0.045 - 1e-9 <= hold3 <= 0.065 + 1e-9,
          f"hold={hold3*1000:.0f}ms")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 停滞兜底：绳还在头顶就不切 TOP_HOLD ---")
    # C1: rope_above=True → 保持 HOLD
    sess, _rc = make_session()
    now = time.perf_counter()
    sess.st.phase = "HOLD"
    sess.st.t_phase = now - 3.0
    sess.st.y0_world = 0.0
    sess.st.top_y = -194.0
    sess.st.bottom_y = 0.0
    sess._start_wy = 0.0
    sess.st.last_progress = now - 2.0
    sess._hold_verified = True
    sess._off_edge_dx = 0.0
    sess._visual_dx = lambda *a, **k: None
    # 世界 y 冻结在 -126（≈ 绳长 65%）
    sess._world = lambda: (200.0, -126.0)
    sess._sense = lambda n: (Anchor(300.0, 400.0), Rope(300.0), (200.0, -126.0))
    sess._rope_above = lambda *a, **k: True
    sess._goto_called = None
    orig = sess._goto
    sess._goto = lambda ph, n: (setattr(sess, "_goto_called", ph), orig(ph, n))[1]
    # 第一拍：让 best rise 建立（这一拍会把 last_progress 刷成 now）
    sess._tick_hold(now - time.perf_counter() + time.perf_counter())
    sess.st.last_progress = now - 2.0      # 再伪造"停滞 2s"
    sess._tick_hold(now)
    check("C1 rope_above=True → 不切 TOP_HOLD", sess._goto_called != "TOP_HOLD",
          f"goto={sess._goto_called}")
    check("C2 last_progress 被重置", abs(sess.st.last_progress - now) < 1e-6,
          f"last_progress={sess.st.last_progress}")

    # C3: rope_above=False → 切 TOP_HOLD
    sess2, _rc2 = make_session()
    now2 = time.perf_counter()
    sess2.st.phase = "HOLD"
    sess2.st.t_phase = now2 - 3.0
    sess2.st.y0_world = 0.0
    sess2.st.top_y = -194.0
    sess2.st.bottom_y = 0.0
    sess2._start_wy = 0.0
    sess2.st.last_progress = now2 - 2.0
    sess2._hold_verified = True
    sess2._off_edge_dx = 0.0
    sess2._visual_dx = lambda *a, **k: None
    sess2._world = lambda: (200.0, -126.0)
    sess2._sense = lambda n: (Anchor(300.0, 400.0), Rope(300.0), (200.0, -126.0))
    sess2._rope_above = lambda *a, **k: False
    sess2._goto_called = None
    orig2 = sess2._goto
    sess2._goto = lambda ph, n: (setattr(sess2, "_goto_called", ph), orig2(ph, n))[1]
    sess2._tick_hold(now2 - time.perf_counter() + time.perf_counter())
    sess2.st.last_progress = now2 - 2.0
    sess2._tick_hold(now2)
    check("C3 rope_above=False → 切 TOP_HOLD", sess2._goto_called == "TOP_HOLD",
          f"goto={sess2._goto_called}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. TOP_HOLD 延长时长 cz 上界修正 ---")
    import inspect
    from src.engine.climb_fsm import ClimbSession
    src = inspect.getsource(ClimbSession._tick_top_hold)
    check("D1 使用 cz(0.3, 0.6, ...)", "cz(0.3, 0.6" in src,
          [l.strip() for l in src.splitlines() if "cz(" in l][:2])
    check("D2 不再有 cz(0.3, 0.7, ...)", "cz(0.3, 0.7" not in src)


if __name__ == "__main__":
    group_ab()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
