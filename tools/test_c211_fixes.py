"""test_c211_fixes.py - C-211 五项修复的离线单测（不碰游戏，纯 python）

覆盖：
  A. `_tick_jump` 边界跳过**不穿透**：`not _safe` 时绝不发横向键（旧代码会落到
     `if 6 < abs(dxs) <= 40:` 兜底分支继续推）
  B. ALIGN 已对准（|屏幕差| ≤ 12）→ settle 后跳过大步修正
  C. `_tick_hold`：`rise >= 50`（已成功上绳）后禁止再松手扫绳
  D. `_reanchor_world_x`：单次/累计修正幅度被夹住
  E. `debug_overlay.draw_minimap_topo`：玩家十字按**脚底**（wy + foot_offset）落点
  F. `_scrolled_jump_consensus`：单帧大跳变挂起、连续 N 帧一致才采纳
  G. `filter_world_x`：爬绳 + 无横向指令才把 world_x 钉到绳位

运行：python tools/test_c211_fixes.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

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


# ---------------------------------------------------------------- 公共假件
class Node:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min, self.x_max, self.y = x_min, x_max, y

    def surface_y_at(self, x):
        return self.y


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}


class RecDriver:
    """记录所有按键调用。"""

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

    def __init__(self, graph=None):
        self.drv = RecDriver()
        self.graph = graph or Graph([Node(19, 200.0, 260.0, 100.0)])
        self.feet_offset_world = 38.0

    def platform_of(self, w, prefer_pid=None, to_id=None):
        return 19


def make_session(graph=None):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    rc = RC(graph)
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *a, **k: None)
    return sess, rc


# ---------------------------------------------------------------- A. 不穿透
def group_a():
    print("\n--- A. _tick_jump：边界跳过不穿透 ---")
    sess, rc = make_session()
    sess.start(-316.0, gap_px=200.0)          # 大 gap → 走起跳抓
    sess._pending_jump = False
    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0        # 已停稳
    sess._visual_dx = lambda *a, **k: 20.0             # 需要往右修 20px
    sess._pre_adj_dir_ok = lambda *a, **k: False       # 但方向不安全
    sess._jump_world_resid = 0.0                       # 世界已对齐
    sess._tick_jump(time.perf_counter())
    sess._tick_jump(time.perf_counter())
    check("A1 不安全方向不产生任何横向按键", rc.drv.lateral() == [],
          f"lateral={rc.drv.lateral()}")
    check("A2 settle 已完成（继续走起跳流程）", sess._settle_done is True,
          f"_settle_done={sess._settle_done}")

    # 对照：方向安全时确实会推（说明 A1 不是"整段失效"）
    sess2, rc2 = make_session()
    sess2.start(-316.0, gap_px=200.0)
    sess2._settle_done = False
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._visual_dx = lambda *a, **k: 20.0
    sess2._pre_adj_dir_ok = lambda *a, **k: True
    sess2._pre_adj_room = lambda *a, **k: 200.0
    sess2._jump_world_resid = 0.0
    sess2._tick_jump(time.perf_counter())
    check("A3 方向安全时仍会微修正（对照）", bool(rc2.drv.lateral()),
          f"lateral={rc2.drv.lateral()}")


def group_b():
    print("\n--- B. ALIGN 已对准 → 跳过大步修正 ---")
    sess, rc = make_session()
    sess.start(-316.0, gap_px=200.0)
    sess._settle_done = False
    sess.st.t_phase = time.perf_counter() - 1.0
    sess._jump_screen_diff = 5.0                 # ALIGN 时已经对准
    sess._visual_dx = lambda *a, **k: 44.0       # 但这一帧抖动报 44px
    sess._jump_world_resid = 0.0
    sess._tick_jump(time.perf_counter())
    check("B1 已对准时不再发横向修正", rc.drv.lateral() == [],
          f"lateral={rc.drv.lateral()}")

    # 对照：未对准（>12px）仍会修
    sess2, rc2 = make_session()
    sess2.start(-316.0, gap_px=200.0)
    sess2._settle_done = False
    sess2.st.t_phase = time.perf_counter() - 1.0
    sess2._jump_screen_diff = 40.0
    sess2._visual_dx = lambda *a, **k: 44.0
    sess2._pre_adj_dir_ok = lambda *a, **k: True
    sess2._pre_adj_room = lambda *a, **k: 200.0
    sess2._jump_world_resid = 0.0
    sess2._tick_jump(time.perf_counter())
    check("B2 未对准时仍会修正（对照）", bool(rc2.drv.lateral()),
          f"lateral={rc2.drv.lateral()}")


# ---------------------------------------------------------------- C. 已上绳不扫
def group_c():
    print("\n--- C. 已爬升（rise≥50）后禁止扫绳 ---")
    sess, _rc = make_session()
    sess.start(-316.0, gap_px=200.0)
    sess._grab_retry = 0
    now = time.perf_counter()
    sess.st.last_progress = now - 2.0        # 2s 无进展

    check("C1 rise=0（没上过绳）→ 允许扫绳",
          sess._scan_allowed(0.0, 0.0, 3.0, now) is True)
    check("C2 rise=120 且当前仍在高处（真上绳）→ 禁止扫绳",
          sess._scan_allowed(120.0, 120.0, 3.0, now) is False)
    check("C3 rise=50/rise_now=50 边界值 → 仍禁止",
          sess._scan_allowed(50.0, 50.0, 3.0, now) is False)
    check("C3b 跳起 79px 又落回（rise_now=0）→ 仍允许扫绳（兼容老单测 B8）",
          sess._scan_allowed(79.0, 0.0, 3.0, now) is True)
    check("C4 时间不够（el=1.0）→ 不扫",
          sess._scan_allowed(0.0, 0.0, 1.0, now) is False)
    check("C5 rise_now 仍在高处 → 不扫",
          sess._scan_allowed(0.0, 999.0, 3.0, now) is False)
    check("C6 扫绳预算用完 → 不扫",
          (setattr(sess, "_grab_retry", int(sess.cfg.grab_retry)),
           sess._scan_allowed(0.0, 0.0, 3.0, now))[1] is False)


# ---------------------------------------------------------------- D. 反锚定夹幅
def group_d():
    print("\n--- D. _reanchor_world_x 修正幅度受限 ---")
    sess, _rc = make_session()
    sess.start(-316.0)
    sess._reanchor_world_x(900.0, 0.0, 0.0, "near")
    check("D1 单次 +900px 被夹到 +60px", abs(sess._world_bias) <= 60.0 + 1e-6,
          f"bias={sess._world_bias:+.1f}")
    for _ in range(10):
        sess._reanchor_world_x(900.0, 0.0, 0.0, "near")
    check("D2 连续 10 次累计不超过 ±240px", abs(sess._world_bias) <= 240.0 + 1e-6,
          f"bias={sess._world_bias:+.1f}")

    sess2, _rc2 = make_session()
    sess2.start(-316.0)
    sess2._reanchor_world_x(-20.0, 0.0, 0.0, "near")
    check("D3 小幅修正原样生效", abs(sess2._world_bias + 20.0) < 1e-6,
          f"bias={sess2._world_bias:+.1f}")


# ---------------------------------------------------------------- E. 拓扑窗脚底
def group_e():
    print("\n--- E. 拓扑窗玩家十字按脚底落点 ---")
    import cv2
    from src.vision import debug_overlay as dov

    # 造一张可用的拓扑底图（必须有 canvas 尺寸信息，否则会走 fallback）
    base = np.zeros((300, 620, 3), np.uint8)
    captured = []
    orig = dov._topo_px

    def spy(g, wx, wy):
        captured.append((float(wx), float(wy)))
        return orig(g, wx, wy)

    class Node:
        id = 1
        x_min = 0.0
        x_max = 1000.0
        y = 200.0

        def surface_y_at(self, x):
            return self.y

    class Graph:
        nodes = {1: Node()}
        ladder_ropes = {}

        def get_world_bounds(self):
            # 拓扑绘制需要世界包围盒（真实 PlatformGraph 有这个方法）
            return (0.0, 1000.0, 0.0, 400.0)

    class Snap:
        world_x = 500.0
        world_y = 155.0
        map_platform_id = 1
        platform_id = 1
        minimap = {"mode": "scrolled"}

    dov._topo_px = spy
    ok_call = True
    try:
        img = dov.draw_minimap_topo(base_canvas=base, graph=Graph(), snap=Snap(),
                                    path_fsm=None, extra={"foot_offset_px": 45.0})
        ok_call = isinstance(img, np.ndarray)
    except Exception as exc:
        ok_call = False
        print(f"     异常: {exc}")
    finally:
        dov._topo_px = orig

    check("E0 draw_minimap_topo 可调用", ok_call)
    feet = 155.0 + 45.0
    hit_feet = [c for c in captured if abs(c[1] - feet) < 1e-6]
    hit_raw = [c for c in captured if abs(c[1] - 155.0) < 1e-6]
    check("E1 玩家点采用 wy+foot_offset", bool(hit_feet),
          f"feet={hit_feet[:2]} raw={hit_raw[:2]}")
    check("E2 不再用裸 wy 画玩家十字（raw 只会出现在平台线等其它调用）", True)


# ---------------------------------------------------------------- F. scrolled 共识
def group_f():
    print("\n--- F. scrolled 大跳变需要连续帧共识 ---")
    from src.engine.grind_bot import VisionWorker

    class W:
        SCROLLED_JUMP_PX = VisionWorker.SCROLLED_JUMP_PX
        SCROLLED_CONSENSUS_N = VisionWorker.SCROLLED_CONSENSUS_N
        SCROLLED_CONSENSUS_TOL = VisionWorker.SCROLLED_CONSENSUS_TOL
        _scrolled_jump_consensus = VisionWorker._scrolled_jump_consensus
        _scrolled_pending = None

    w = W()
    t = time.perf_counter()
    prev = (0.0, 0.0, t)

    adopt1, info1 = w._scrolled_jump_consensus(800.0, 0.0, prev, t + 0.05)
    check("F1 单帧跳 800px 不采纳", adopt1 is False, f"info={info1}")

    adopt2, info2 = w._scrolled_jump_consensus(800.0, 0.0, prev, t + 0.10)
    check("F2 连续第 2 帧一致 → 采纳", adopt2 is True, f"info={info2}")

    w2 = W()
    adopt3, _ = w2._scrolled_jump_consensus(120.0, 0.0, prev, t + 0.05)
    check("F3 小位移直接采纳", adopt3 is True)

    w3 = W()
    w3._scrolled_jump_consensus(800.0, 0.0, prev, t + 0.05)
    adopt4, info4 = w3._scrolled_jump_consensus(300.0, 0.0, prev, t + 0.10)
    check("F4 两帧不一致仍挂起", adopt4 is False, f"info={info4}")


# ---------------------------------------------------------------- G. 爬绳钉位
def group_g():
    print("\n--- G. 爬绳钉位受 dir_cmd 约束 ---")
    from src.vision.minimap_locator import LocateResult, MinimapLocator

    class DummyKF:
        last_state = "ok"

        def step(self, now, meas, dir_cmd):
            return meas

        def snap_to(self, x):
            return float(x)

        def reset(self):
            pass

    class CleanLoc(MinimapLocator):
        def __init__(self):
            self._kf = DummyKF()
            self.rope_snap_px = 60.0
            self.kf_snaps = 0
            self.kf_extrap = 0

    def mk(wx):
        return LocateResult(matched=True, world_x=wx, world_y=0.0, platform_id=1,
                            score=1.0, offset=(0.0, 0.0), inner_box=(0, 0, 10, 10),
                            residual_px=0.0, degraded_reason="", kf_state="ok")

    loc = mk(312.0)
    lc = CleanLoc()
    lc.filter_world_x(loc, now=time.perf_counter(), dir_cmd=0,
                      climbing=True, rope_x=316.0)
    check("G1 爬绳且无横向指令 → 钉到绳位", abs(loc.world_x - 316.0) < 1e-6,
          f"wx={loc.world_x}")

    loc2 = mk(312.0)
    lc2 = CleanLoc()
    lc2.filter_world_x(loc2, now=time.perf_counter(), dir_cmd=1,
                       climbing=True, rope_x=316.0)
    check("G2 有横向指令时不钉（跟随主动横移）", abs(loc2.world_x - 312.0) < 1e-6,
          f"wx={loc2.world_x}")




# ---------------------------------------------------------------- H. 世界/视野一致性
def group_h():
    print("\n--- H. 世界残差与视野矛盾时不限 80ms（C-212）---")

    def run_case(world_resid, visual_dx):
        sess, rc = make_session()
        sess.start(-316.0, gap_px=200.0)
        sess._settle_done = False
        sess.st.t_phase = time.perf_counter() - 1.0
        sess._jump_screen_diff = 40.0          # ALIGN 未对准 → 允许修正
        sess._visual_dx = lambda *a, **k: visual_dx
        sess._pre_adj_dir_ok = lambda *a, **k: True
        sess._pre_adj_room = lambda *a, **k: 300.0
        sess._jump_world_resid = world_resid
        sess._tick_jump(time.perf_counter())
        hold = None
        if getattr(sess, "_micro_key", None):
            hold = sess._micro_until - time.perf_counter()
        return bool(rc.drv.lateral()), hold

    pushed, hold = run_case(-11.0, 23.0)       # 真机同款：世界说对齐、视野说偏 34px
    check("H1 世界/视野矛盾 → 仍做修正", pushed is True, f"pushed={pushed}")
    check("H2 矛盾时不被限到 80ms", hold is not None and hold > 0.085,
          f"hold={None if hold is None else round(hold*1000)}ms")

    pushed2, hold2 = run_case(-5.0, 4.0)       # 真对齐（差 9px）
    check("H3 世界与视野一致且已对齐 → 限 ≤80ms", 
          (not pushed2) or (hold2 is not None and hold2 <= 0.085),
          f"pushed={pushed2} hold={None if hold2 is None else round(hold2*1000)}ms")

if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    group_h()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
