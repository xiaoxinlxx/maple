"""test_c220_fixes.py - C-220 四项修复的离线单测（不碰游戏）

覆盖：
  A. 停稳后（settle≥0.18s、未按方向键）`_eff_wx` 不再用历史速度做 obs_lag 前馈
  B. ALIGN 已对准 + 绳在头顶 → 纯垂直跳（不触发"滞后补偿跑跳"）
  C. 台旁绳（|off_edge_dx| > 15）时**禁止反向微修正**
  D. 接缝兄弟平台允许 `DOWN_JUMP` 起手（不再误取消）
  E. 接缝兄弟（高差 ≤56px）不再触发"偏离→乒乓重规划"

运行：python tools/test_c220_fixes.py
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
    def __init__(self, nid, x_min, x_max, y, slope=0.0):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.slope = slope

    def surface_y_at(self, x):
        return self.y + self.slope * (x - self.x_min)


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        return (min(xs), max(xs), 0.0, 400.0)

    def walk_siblings(self, pid, wx):
        # 简化：把 x 范围内高差 ≤56 的相邻平台都当兄弟
        out = {int(pid)}
        cur = self.nodes.get(int(pid))
        if cur is None:
            return out
        for n in self.nodes.values():
            if n.id == pid:
                continue
            if float(n.x_min) - 12 <= wx <= float(n.x_max) + 12:
                try:
                    if abs(float(cur.surface_y_at(wx)) - float(n.surface_y_at(wx))) <= 56.0:
                        out.add(int(n.id))
                except Exception:
                    pass
        return out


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


def make_session(rope_x=210.0, wx=205.0, wy=100.0, graph=None):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = graph or Graph([Node(19, 200.0, 250.0, 100.0)])
    rc = RC(g, (wx, wy))
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    sess.start(rope_x, gap_px=200.0)
    sess._world = lambda: (wx, wy)
    sess._sense = lambda now: (None, None, (wx, wy))
    sess._visual_dx = lambda *a, **k: None
    sess._jump_screen_diff = None
    return sess, rc


def drive_jump(sess, ticks=12):
    for _ in range(ticks):
        sess._tick_jump(time.perf_counter())
        time.sleep(0.03)


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 停稳后 _eff_wx 不用历史速度 ---")
    sess, _rc = make_session()
    now = time.perf_counter()
    # 历史里有 -400px/s 级别的"走过来"位移
    sess._wx_hist = [(now - 0.30, 250.0), (now - 0.15, 230.0), (now, 210.0)]
    sess.st.held_dir = None
    sess._settle_started_at = now - 0.30        # 已停稳 0.3s
    eff = sess._eff_wx((205.0, 100.0))
    check("A1 停稳后 vx 视为 0（eff=wx）", eff is not None and abs(eff - 205.0) < 1e-6,
          f"eff={eff}")

    # 对照：按住方向键时仍应用前馈
    sess2, _rc2 = make_session()
    sess2._wx_hist = [(now - 0.30, 250.0), (now - 0.15, 230.0), (now, 210.0)]
    sess2.st.held_dir = "left"
    sess2._settle_started_at = now - 0.30
    eff2 = sess2._eff_wx((205.0, 100.0))
    check("A2 按住方向键时仍做前馈（eff≠wx）", eff2 is not None and abs(eff2 - 205.0) > 1.0,
          f"eff={eff2}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. ALIGN 已对准 + 绳在头顶 → 纯垂直跳 ---")
    sess, rc = make_session(rope_x=210.0, wx=205.0)
    sess._off_edge_dx = 0.0
    sess._jump_screen_diff = 5.0        # ALIGN 已对准
    sess._jump_world_resid = 3.0
    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0
    sess.st.held_dir = None
    now = time.perf_counter()
    sess._wx_hist = [(now - 0.30, 260.0), (now - 0.15, 230.0), (now, 205.0)]
    drive_jump(sess)
    lateral = [e for e in rc.drv.events if e[1] in ("left", "right")]
    check("B1 不触发跑跳（无横向键）", not lateral, f"lateral={lateral}")
    check("B2 确实按了跳键", ("down", "space") in rc.drv.events, f"events={rc.drv.events[-4:]}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 台旁绳禁止反向微修正 ---")
    sess, rc = make_session(rope_x=175.0, wx=210.0)      # 绳在左侧台外
    sess._off_edge_dx = -35.0
    sess._settle_done = False
    sess.st.phase = "JUMP"
    sess.st.t_phase = time.perf_counter() - 1.0
    sess.st.held_dir = None
    # 视觉说"要往右修 +30"，但绳在左边 → 反向，应被拒
    sess._visual_dx = lambda *a, **k: 30.0
    sess._jump_world_resid = 0.0
    sess._tick_jump(time.perf_counter())
    lateral = [e for e in rc.drv.events if e[1] in ("left", "right")]
    check("C1 反向修正被拒（不按 right）", ("down", "right") not in lateral,
          f"lateral={lateral}")

    # 对照：同向修正仍允许
    # C-223 起：台旁绳一律跳过微修正 → 这里改用"绳在头顶"验证同向修正仍允许
    sess2, rc2 = make_session(rope_x=195.0, wx=230.0)
    sess2._off_edge_dx = 0.0
    sess2._settle_done = False
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2.st.held_dir = None
    sess2._visual_dx = lambda *a, **k: -30.0     # 往左 = 朝绳（还有余量）
    sess2._jump_world_resid = 0.0
    sess2._settle_started_at = time.perf_counter() - 0.3
    sess2._tick_jump(time.perf_counter())
    lat2 = [e for e in rc2.drv.events if e[1] in ("left", "right")]
    check("C2 同向修正仍允许（按 left）", ("down", "left") in lat2, f"lateral={lat2}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 接缝兄弟允许 DOWN_JUMP 起手 ---")
    from src.engine.path_fsm import PathFSM

    # #59 (y=-100, x 0..300) 与 #60 (y=-140, x 0..300)：高差 40px，接缝兄弟
    g = Graph([Node(59, 0.0, 300.0, -100.0), Node(60, 0.0, 300.0, -140.0),
               Node(1, 0.0, 300.0, 100.0)])

    class Hit:
        def __init__(self, pid, resid):
            self.pid, self.resid = pid, resid

    class Edge:
        from_id = 59
        to_id = 1
        action = "DOWN_JUMP"
        ladder_id = None

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.edge = Edge()
            self.log = lambda *a, **k: None
            self._platform_hit = lambda wp: Hit(60, 7.0)      # 实测 #60，残差 7px
            self._lower_platform_exists = lambda wp: True

    f = F()
    ok, why = f._dj_start_ok((150.0, -140.0))
    check("D1 接缝兄弟 #59→实测#60 允许起跳", ok is True, f"{why}")
    check("D2 残差 ≤ DJ_START_RESID_PX", f.DJ_START_RESID_PX >= 7.0)

    # 对照：非兄弟平台仍拒绝
    class F2(F):
        def __init__(self):
            super().__init__()
            self._platform_hit = lambda wp: Hit(7, 7.0)       # #7 与 #59 无关

    f2 = F2()
    ok2, why2 = f2._dj_start_ok((150.0, -140.0))
    check("D3 非兄弟平台仍拒绝", ok2 is False, f"{why2}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 接缝兄弟不触发乒乓重规划 ---")
    from src.engine.path_fsm import PathFSM

    # #61 与 #56 高差 50px（旧容差 40 判不出 → 会被当偏离）
    g = Graph([Node(61, 0.0, 400.0, -100.0), Node(56, 0.0, 400.0, -150.0)])

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self._walk_off_pid = None
            self._walk_off_since = None
            self._walk_sib_logged = False
            self._walk_grace_until = 0.0

    f = F()
    siblings = F._walk_sibling_ids(f, 61, 200.0)
    check("E1 #56 被判为 #61 的同层兄弟", 56 in siblings, f"siblings={siblings}")
    now = time.perf_counter()
    hits = [f._walk_off_hit(now + i * 0.02, 56, 61, wx=200.0) for i in range(30)]
    check("E2 30 帧（0.6s）都不判偏离", not any(hits), f"触发 {sum(hits)} 次")

    # 对照：真掉层（高差 300px）仍触发
    g2 = Graph([Node(61, 0.0, 400.0, -100.0), Node(7, 0.0, 400.0, 200.0)])

    class F2(F):
        def __init__(self):
            super().__init__()
            self.graph = g2

    f2 = F2()
    t = time.perf_counter()
    f2._walk_off_hit(t, 7, 61, wx=200.0)
    check("E3 真掉层仍在 0.35s 后触发", f2._walk_off_hit(t + 0.40, 7, 61, wx=200.0) is True)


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
