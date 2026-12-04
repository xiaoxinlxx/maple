"""test_c209_fixes.py - C-209 四处寻路修复的离线单测（不碰游戏，纯 python 运行）

覆盖：
  A. 扫绳残差变号（-75 → +164）方向必须朝向绳子，不得反向；同号越扫越远才允许反向
  B. 窄台 `_clamp_takeoff` 必须保留 ≥10px 内缩（极窄台取中心；宽台仍用满 margin）
  C. 斜坡 WALK 瞬态抖动（同层高差 ≤40px 的相邻平台）不触发重规划；真掉层仍在 0.35s 后触发
  D. `resolve_platform` 斜坡滞回不来回跳，且到达 `to_id` 时优先切换
  E. 起跳前修正的方向安全护栏（不会把角色推出平台边界）

运行：python tools/test_c209_fixes.py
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


# ---------------- 假拓扑 ----------------
class Node:
    def __init__(self, nid, x_min, x_max, y, slope=0.0):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y
        self.slope = slope

    def surface_y_at(self, x):
        return self.y + self.slope * (x - self.x_min)


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def walk_siblings(self, pid, wx):
        return {pid}


# ---------------- A. 扫绳方向 ----------------
def _flip_decision(prev_resid, resid):
    """复刻 climb_fsm._tick_hold 的判定（修复后版本）。"""
    flipped = (prev_resid is not None and resid is not None
               and (float(prev_resid) * float(resid)) > 0.0
               and abs(resid) > abs(prev_resid) + 8.0)
    back = "right" if resid < 0 else "left"
    if flipped and abs(resid) > 40.0:
        back = "left" if back == "right" else "right"
    return back, flipped


def group_a():
    print("\n--- A. 扫绳方向（残差变号不再反向）---")
    back, flipped = _flip_decision(-75.0, 164.0)
    check("A1 -75→+164 朝绳走 left", back == "left", f"back={back}")
    check("A2 -75→+164 不判为越扫越远", flipped is False, f"flipped={flipped}")

    back, flipped = _flip_decision(57.0, 213.0)
    check("A3 同号越扫越远 +57→+213 反向 right", flipped is True and back == "right",
          f"back={back} flipped={flipped}")

    back, flipped = _flip_decision(213.0, 57.0)
    check("A4 同号越扫越近 +213→+57 保持 left", flipped is False and back == "left",
          f"back={back}")

    back, _ = _flip_decision(None, -180.0)
    check("A5 无上一帧时按残差走向 right", back == "right", f"back={back}")


# ---------------- B. 窄台夹取 ----------------
def group_b():
    print("\n--- B. 窄台 _clamp_takeoff 边界保护 ---")
    from src.engine.path_fsm import PathFSM

    class Dummy:
        WALK_EDGE_MARGIN = 50.0
        _clamp_takeoff = PathFSM._clamp_takeoff

        def __init__(self, graph):
            self.graph = graph

    d = Dummy(Graph([Node(9, 200.0, 260.0, 100.0)]))          # 宽 60px
    tx = d._clamp_takeoff(259.0, 9)
    check("B1 60px 窄台至少内缩 10px", 210.0 <= tx <= 250.0, f"tx={tx}")

    d2 = Dummy(Graph([Node(10, 300.0, 310.0, 100.0)]))        # 宽 10px
    tx2 = d2._clamp_takeoff(309.0, 10)
    check("B2 10px 极窄台取中心附近", 300.0 <= tx2 <= 310.0 and abs(tx2 - 305.0) < 3.0, f"tx={tx2}")

    d3 = Dummy(Graph([Node(1, 0.0, 1000.0, 100.0)]))          # 宽台
    check("B3 宽台左沿夹到 +50", d3._clamp_takeoff(-30.0, 1) == 50.0,
          f"tx={d3._clamp_takeoff(-30.0, 1)}")
    check("B4 宽台右沿夹到 -50", d3._clamp_takeoff(2000.0, 1) == 950.0,
          f"tx={d3._clamp_takeoff(2000.0, 1)}")


# ---------------- C. 斜坡 WALK 抖动 ----------------
class _StubFSM:
    from src.engine.path_fsm import PathFSM as _P
    WALK_OFF_SEC = _P.WALK_OFF_SEC
    _walk_sibling_ids = _P._walk_sibling_ids
    _walk_ramp_sibling = _P._walk_ramp_sibling
    _walk_off_hit = _P._walk_off_hit
    _walk_grace_left = _P._walk_grace_left
    WALK_LAND_GRACE = _P.WALK_LAND_GRACE
    SEAM_SIBLING_PX = _P.SEAM_SIBLING_PX

    def __init__(self, graph):
        self.graph = graph
        self._walk_off_pid = None
        self._walk_off_since = None
        self._walk_sib_logged = False
        self._walk_grace_until = 0.0


def group_c():
    print("\n--- C. 斜坡 WALK 不震荡重规划 ---")
    g = Graph([Node(1, 0.0, 1000.0, 100.0, slope=0.02),
               Node(2, 0.0, 1000.0, 118.0, slope=0.02),
               Node(3, 0.0, 1000.0, 138.0, slope=0.02)])
    fsm = _StubFSM(g)
    now = time.perf_counter()
    hits = [fsm._walk_off_hit(now + i * 0.02, 2, 1, wx=500.0) for i in range(30)]
    check("C1 斜坡兄弟 30 帧不触发重规划", not any(hits), f"触发 {sum(hits)} 次")

    g2 = Graph([Node(1, 0.0, 1000.0, 100.0), Node(7, 0.0, 1000.0, 400.0)])
    f2 = _StubFSM(g2)
    t = time.perf_counter()
    h1 = f2._walk_off_hit(t, 7, 1, wx=500.0)
    h2 = f2._walk_off_hit(t + 0.20, 7, 1, wx=500.0)
    h3 = f2._walk_off_hit(t + 0.40, 7, 1, wx=500.0)
    check("C2 真掉层首帧只计时", h1 is False)
    check("C3 真掉层 0.20s 未到窗口", h2 is False, "应为 False（窗口 0.35s）")
    check("C4 真掉层 0.40s 触发", h3 is True)


# ---------------- D. resolve_platform 滞回 ----------------
def group_d():
    print("\n--- D. resolve_platform 斜坡滞回 / to_id 优先 ---")
    from src.engine.platform_resolve import resolve_platform

    g = Graph([Node(1, 0.0, 1000.0, 100.0), Node(2, 0.0, 1000.0, 130.0)])
    hit = resolve_platform(g, 500.0, 100.0 - 45.0 + 20.0, foot_offset=45.0, prefer_pid=1)
    check("D1 斜坡上沿用 #1 不跳 #2", hit is not None and hit.pid == 1,
          f"pid={None if hit is None else hit.pid}")

    hit2 = resolve_platform(g, 500.0, 130.0 - 45.0, foot_offset=45.0, prefer_pid=1, to_id=2)
    check("D2 到达 to_id=#2 时切换", hit2 is not None and hit2.pid == 2,
          f"pid={None if hit2 is None else hit2.pid}")


# ---------------- E. 起跳前修正方向护栏 ----------------
def group_e():
    print("\n--- E. 起跳前修正方向安全护栏 ---")
    from src.engine.climb_fsm import ClimbSession

    class RC:
        graph = Graph([Node(19, 200.0, 260.0, 100.0)])
        feet_offset_world = 38.0

        def platform_of(self, w, prefer_pid=None, to_id=None):
            return 19

    class Dummy(ClimbSession):
        def __init__(self):
            self.rc = RC()

    d = Dummy()
    near_left_edge = (205.0, 100.0)
    check("E1 贴左沿往左修正被拒", d._pre_adj_dir_ok(-30.0, near_left_edge) is False)
    check("E2 贴左沿往右修正允许", d._pre_adj_dir_ok(30.0, near_left_edge) is True)

    mid = (230.0, 100.0)
    check("E3 平台中间两向都允许",
          d._pre_adj_dir_ok(-30.0, mid) and d._pre_adj_dir_ok(30.0, mid))

    check("E4 拿不到边界时不阻塞", d._pre_adj_dir_ok(-30.0, None) is True)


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
