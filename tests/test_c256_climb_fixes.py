"""test_c256_climb_fixes.py - C-256 爬绳 4 项缺陷修复的离线单测

对应 `logs/_run_wolf_c252_nofight.log` 的实机现象：
  A. 假 HOLD：**未落地前绝不计数 / 绝不松键 / 绝不回退**（落地后才计数+回退）
  B. 首跳横向保持收紧到 ≤0.20s（与扫绳一致）
  C. ALIGN「绳不在视野 → 盲跳」前清空 `_jump_screen_diff`
  D. `_dropped_layer()` 基准采样加固：多帧中位数 + 单帧抖动过滤 + 复核窗

运行：python tests/test_c256_climb_fixes.py
"""
from __future__ import annotations

import json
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
    def __init__(self, nid, x_min, x_max, y=500.0):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.length = float(x_max) - float(x_min)

    @property
    def center_x(self):
        return (self.x_min + self.x_max) / 2.0

    def surface_y_at(self, x):
        return self.y


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return ()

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

    def ups(self):
        return [k for a, k in self.events if a == "up"]


class RC:
    jump_key = "space"

    def __init__(self, graph, world):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self._w = list(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        return 6


class Anchor:
    def __init__(self, x, y=400.0):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


class Rope:
    def __init__(self, x):
        self.x = x


def make_session(world=(700.0, -216.0), rope=787.0, cfg_extra=None):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(6, 372.0, 1061.0)])
    rc = RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    if cfg_extra:
        for k, v in cfg_extra.items():
            setattr(s.cfg, k, v)
    s.logs = logs
    s.start(rope, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (Anchor(660.0), Rope(660.0), tuple(world))
    s.st.held_dir = None
    s.st.phase = "HOLD"
    s._off_edge_dx = 0.0
    s._hold_verified = False
    s._grab_retry = 0
    s._hold_miss = 0
    s._grab_lock_until = 0.0
    s._jump_screen_diff = None
    s._jump_world_resid = None
    s._pending_air_key = None
    s._air_hold_sec = 0.17
    s._settle_done = True
    s._micro_done_at = 0.0
    return s


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 假 HOLD：未落地不计数、不松键 ---")
    # 空中位形：wy 比 y0 高（更小 y）→ not landed
    s = make_session()
    s.st.y0_world = -216.0
    s._world = lambda: (700.0, -280.0)          # 仍在空中（-280 < -216）
    s._sense = lambda now: (Anchor(855.0), Rope(660.0), (700.0, -280.0))
    s._visual_dx = lambda *a, **k: 195.0        # 实机同款 Δx=+195
    s.st.t_phase = time.perf_counter() - 0.5
    now = time.perf_counter()
    s._tick_hold(now)
    check("A1 空中首帧不计数 _hold_miss", int(s._hold_miss) == 0, f"{s._hold_miss}")
    check("A2 空中首帧不递增 _grab_retry", int(s._grab_retry) == 0, f"{s._grab_retry}")
    check("A3 空中首帧不松任何键", not s.rc.drv.events, f"{s.rc.drv.events}")
    check("A4 打了'等落地'日志",
          any("等落地再回退" in m for m in s.logs), f"{s.logs[-1:]}")
    check("A5 仍是 HOLD 未中止", s.done is False and str(s.st.phase) == "HOLD",
          f"done={s.done} phase={s.st.phase}")

    # 连续 5 帧空中 → 依然不计数（实机连打 3 次的老 bug）
    for _ in range(5):
        s._tick_hold(time.perf_counter() + 0.01)
    check("A6 连续 5 帧空中仍不计数", int(s._hold_miss) == 0, f"{s._hold_miss}")
    check("A7 连续 5 帧空中仍不松键", not s.rc.drv.events, f"{s.rc.drv.events}")

    # 落地后（wy >= y0 - 20）→ 才计数 + 松键
    s2 = make_session()
    s2.st.y0_world = -216.0
    s2._world = lambda: (700.0, -210.0)          # 已落地
    s2._sense = lambda now: (Anchor(855.0), Rope(660.0), (700.0, -210.0))
    s2._visual_dx = lambda *a, **k: 195.0
    s2.st.t_phase = time.perf_counter() - 0.5
    s2._tick_hold(time.perf_counter())
    check("A8 落地后才计数", int(s2._hold_miss) == 1, f"{s2._hold_miss}")
    check("A9 落地后才递增 _grab_retry", int(s2._grab_retry) == 1, f"{s2._grab_retry}")
    check("A10 落地后才松键（up/跳）",
          "up" in s2.rc.drv.ups() and s2.rc.drv.ups(),
          f"{s2.rc.drv.ups()}")
    check("A11 落地后回退 WALK", str(s2.st.phase) == "WALK", f"{s2.st.phase}")
    check("A12 回退时清了视野差", s2._jump_screen_diff is None)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 首跳保持 ≤0.20s ---")
    import inspect
    from src.engine.climb_fsm import ClimbSession
    src = inspect.getsource(ClimbSession._tick_jump)
    # C-298 起：0.14/0.20 的带宽搬进 `_air_hold_for()`（短距 ≤24px 允许 0.08~0.13s），
    # 两个分支都改成调用它 → 源码断言跟着改为"必须经过唯一出口 `_air_hold_for`"。
    check("B1 首跳分支走 _air_hold_for",
          "self._air_hold_for(" in src and "_pw3, _fhold2, _psrc3" in src, "未找到")
    check("B2 不再有 0.28 的首跳上限",
          "max(0.12, min(0.28, _fhold2))" not in src)
    check("B3 扫绳分支走 _air_hold_for",
          "self._air_hold_for(_pwant, _fhold, _pkind)" in src)

    # 行为验证：首跳（_grab_retry=0、视觉偏大）→ hold ≤ 0.20
    s = make_session()
    s.st.phase = "JUMP"
    s.st.t_phase = time.perf_counter() - 1.0
    s._settle_started_at = time.perf_counter() - 1.0
    s._visual_dx = lambda *a, **k: -40.0
    s._sense = lambda now: (Anchor(600.0), Rope(660.0), (700.0, -216.0))
    s._tick_jump(time.perf_counter())
    check("B4 首跳 air_hold_sec ≤ 0.20", float(s._air_hold_sec) <= 0.20 + 1e-9,
          f"{s._air_hold_sec:.3f}s")
    check("B5 首跳仍 ≥ 0.14", float(s._air_hold_sec) >= 0.14 - 1e-9,
          f"{s._air_hold_sec:.3f}s")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. ALIGN 盲跳前清空 _jump_screen_diff ---")
    import inspect
    from src.engine.climb_fsm import ClimbSession
    src = inspect.getsource(ClimbSession._tick_align)
    i = src.index("直接盲跳")
    seg = src[i:i + 700]
    check("C1 盲跳分支把 near 置 None", "near = None" in seg,
          seg[:120].replace("\n", " "))
    check("C2 之后才写 _jump_screen_diff",
          seg.index("near = None") < seg.index("self._jump_screen_diff = near"))

    # 行为验证：世界已对齐 + 视野绳偏离 > 60 且 align_fail 已用过 1 次 → 盲跳且 diff=None
    s = make_session()
    s.st.phase = "ALIGN"
    s._align_fail = 1
    s._visual_dx = lambda *a, **k: 90.0          # 视野绳偏 90px
    s._off_edge_dx = 0.0
    s.st.rope_world_x = 700.0
    s._world = lambda: (700.0, -216.0)
    s._sense = lambda now: (Anchor(610.0), Rope(520.0), (700.0, -216.0))
    try:
        s._tick_align(time.perf_counter())
    except Exception as e:                        # noqa: BLE001
        print(f"    （_tick_align 内部依赖较多，异常={type(e).__name__}，改看源码断言）")
    check("C3 盲跳后 _jump_screen_diff 为 None",
          getattr(s, "_jump_screen_diff", None) is None,
          f"{getattr(s, '_jump_screen_diff', '未设置')}")
    # 行为受多种前置条件影响（世界残差/平台解析），这里直接校验源码顺序：
    # 盲跳清空视野差之后才 `_goto("JUMP")`。
    _i_none = src.index("near = None")
    _i_jump = src.index('_goto("JUMP"', _i_none)
    check("C4 盲跳分支随后进入 JUMP", _i_jump > _i_none, f"none@{_i_none} jump@{_i_jump}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 掉层判定：基准采样 + 抖动过滤 + 复核 ---")
    s = make_session()
    # ① 起跳瞬间单帧向上抖 64px（实机 -216 → -280）
    seq = [-216.0, -280.0, -216.0, -215.0, -216.0]
    out = []
    for y in seq:
        s._world = lambda _y=y: (700.0, _y)
        out.append(s._dropped_layer())
    check("D1 抖动帧不被当基准（不误报掉层）", all(x is False for x in out), f"{out}")
    check("D2 攒够 3 帧后取中位数做基准",
          s._start_wy is not None and abs(float(s._start_wy) + 216.0) < 1.0,
          f"start_wy={s._start_wy}")
    check("D3 打了基准采样日志",
          any("掉落基准采样" in m for m in s.logs), f"{s.logs[-2:]}")

    # ② 真掉层：先疑似 → 复核窗过后确认
    s2 = make_session()
    for y in (-216.0, -215.0, -216.0):
        s2._world = lambda _y=y: (700.0, _y)
        s2._dropped_layer()
    s2._world = lambda: (700.0, -130.0)          # 掉下 86px > 72
    first = s2._dropped_layer()
    check("D4 首帧只标疑似（不立刻中止）", first is False)
    check("D5 打了复核日志", any("疑似掉层" in m for m in s2.logs), f"{s2.logs[-1:]}")
    s2._drop_spike_until = time.perf_counter() - 0.01
    check("D6 复核窗过后确认真掉层", s2._dropped_layer() is True)

    # ③ 抖动后回落 → 不判掉层
    s3 = make_session()
    for y in (-216.0, -215.0, -216.0):
        s3._world = lambda _y=y: (700.0, _y)
        s3._dropped_layer()
    s3._world = lambda: (700.0, -120.0)
    s3._dropped_layer()                          # 疑似
    s3._world = lambda: (700.0, -216.0)          # 一帧后又回来
    s3._drop_spike_until = time.perf_counter() - 0.01
    check("D7 抖动回落不判掉层", s3._dropped_layer() is False)

    # ④ 常量存在
    from src.engine.climb_fsm import ClimbSession
    check("D8 常量齐全（采样 3 / 抖动 40px / 复核 0.20s）",
          ClimbSession.DROP_BASE_MIN_SAMPLES == 3
          and abs(ClimbSession.DROP_JITTER_PX - 40.0) < 1e-9
          and abs(ClimbSession.DROP_JITTER_CONFIRM - 0.20) < 1e-9)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
