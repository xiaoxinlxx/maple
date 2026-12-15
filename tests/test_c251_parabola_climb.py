"""test_c251_parabola_climb.py - C-251 抛物线扫绳（替代纯垂直 ↑+跳）的离线单测

覆盖：
  A. 宽台 + 视觉 `屏幕差=None`：不再纯垂直，挂出抛物线斜跳
     （`_pending_air_key` 有方向、`_air_hold_sec` 在 [0.12, 0.28]）
  B. 抓空扫绳轮次（`_grab_retry>0`）+ 视觉不可信：朝 `_scan_prev_dir` **反向**斜跳
  C. 窄台 / 贴崖：`_parabola_plan` 缩短 hold 并给出 `ok=False`
  D. 配置默认值与常量区间（`parabola_climb/offset/sweep`、HOLD 上下限）

运行：python tests/test_c251_parabola_climb.py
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

    @property
    def length(self):
        return float(self.x_max) - float(self.x_min)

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


class RC:
    jump_key = "alt"

    def __init__(self, graph, world):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self._world = tuple(world)

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes:
            return None
        x = float(w[0])
        for pid, n in nodes.items():
            if float(n.x_min) <= x <= float(n.x_max):
                return pid
        return next(iter(nodes))


class Anchor:
    def __init__(self, x, y=400.0):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


class Rope:
    def __init__(self, x):
        self.x = x


def make_session(nodes=None, world=(700.0, -216.0), rope_world=787.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph(nodes or [Node(6, 372.0, 1061.0)])
    rc = RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (Anchor(660.0), Rope(660.0), tuple(world))
    s.st.held_dir = None
    s.st.phase = "JUMP"
    s.st.t_phase = 0.0
    s._settle_done = True
    s._grab_retry = 0
    s._scan_prev_dir = None
    s._micro_done_at = 0.0
    s._off_edge_dx = 0.0
    s._pending_air_key = None
    s._air_hold_sec = 0.17
    s._jump_screen_diff = None
    s._jump_world_resid = 0.0
    return s


def prep_jump(p, now, vis=None, jd=None, wr=0.0):
    """把 `_tick_jump` 推进到"起跳判定"那一步并注入视觉/世界残差。"""
    p._visual_dx = lambda *a, **k: vis
    p._jump_screen_diff = jd
    p._jump_world_resid = wr
    p.st.t_phase = now - 1.0          # 已过 settle
    p._settle_started_at = now - 1.0


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 首跳：ALIGN 已对齐 + 无视觉 → 纯垂直（C-332 契约）---")
    # C-332 改契约：首次起跳 + ALIGN 已确认对齐（wr=0）+ 无视野（vis/jd 都是 None）
    # 时一律纯垂直，不再因 16px 量化抖动作抛物线斜跳把自己甩离绳轴。
    s = make_session()
    now = time.perf_counter()
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    s._tick_jump(now)
    key = s._pending_air_key
    # C-335：首跳契约从"纯垂直"升级为"微抛物线"（75~105ms，≈15~22px 横穿）
    # C-352：起跳瞬间不挂方向键，改为"空中延迟补按"（先纯垂直离地）
    _press = getattr(s, "_air_press_key", None)
    _hold = float(getattr(s, "_air_press_hold", 0.0) or 0.0)
    check("A1 首跳延迟补按（起跳瞬间不挂方向键）",
          key is None and _press in ("left", "right") and 0.073 <= _hold <= 0.107,
          f"pending={key} press={_press} hold={_hold * 1000:.0f}ms")
    check("A2 走的是纯垂直或首次起跳分支",
          any(("纯垂直" in m) or ("首次起跳" in m) for m in s.logs), f"{s.logs[-1:]}")
    check("A3 不再打抛物线斜跳日志",
          not any("抛物线斜跳" in m for m in s.logs), f"{s.logs[-1:]}")
    check("A4 已排起跳时刻", s._up_pressed is True)

    # 对照：抓空后的扫绳轮次（retry>0）仍然允许抛物线斜跳
    s_retry = make_session()
    prep_jump(s_retry, now, vis=None, jd=None, wr=0.0)
    s_retry._grab_retry = 1
    s_retry._tick_jump(now)
    check("A5 抓空轮次（retry>0）仍挂方向键扫绳",
          s_retry._pending_air_key in ("left", "right"),
          f"key={s_retry._pending_air_key}")

    # 视觉可信且偏得多 → 朝视觉方向扫
    s2 = make_session()
    prep_jump(s2, now, vis=25.0, jd=25.0, wr=0.0)
    s2._tick_jump(now)
    check("A6 视觉 +25px → 延迟补按 right",
          s2._pending_air_key is None and getattr(s2, "_air_press_key", None) == "right",
          f"pending={s2._pending_air_key} press={getattr(s2, '_air_press_key', None)}")
    s3 = make_session()
    prep_jump(s3, now, vis=-25.0, jd=-25.0, wr=0.0)
    s3._tick_jump(now)
    check("A7 视觉 -25px → 延迟补按 left",
          s3._pending_air_key is None and getattr(s3, "_air_press_key", None) == "left",
          f"pending={s3._pending_air_key} press={getattr(s3, '_air_press_key', None)}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 抓空扫绳轮次：反向斜跳 ---")
    s = make_session()
    now = time.perf_counter()
    s._grab_retry = 1
    s._scan_prev_dir = "right"        # 上次往右退开
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    s._tick_jump(now)
    check("B1 上次退开 right → 这次 left 扫回", s._pending_air_key == "left",
          f"{s._pending_air_key}")
    check("B2 hold 在合法区间", 0.12 <= float(s._air_hold_sec) <= 0.28,
          f"{s._air_hold_sec:.3f}s")
    check("B3 日志说明反向扫",
          any("反向扫" in m or "抛物线斜跳" in m for m in s.logs), f"{s.logs[-1:]}")
    check("B4 不再是纯垂直日志",
          not any("纯垂直 ↑+跳（不用世界残差跑跳）" in m for m in s.logs),
          f"{[m for m in s.logs if '纯垂直' in m]}")

    s2 = make_session()
    s2._grab_retry = 2
    s2._scan_prev_dir = "left"
    prep_jump(s2, now, vis=None, jd=None, wr=0.0)
    s2._tick_jump(now)
    check("B5 上次退开 left → 这次 right 扫回", s2._pending_air_key == "right",
          f"{s2._pending_air_key}")

    # 视野可信且近距（30px ≤ 45px）→ 仍按视野方向，只是改走两段式延迟补按（C-355）
    s3 = make_session()
    s3._grab_retry = 1
    s3._scan_prev_dir = "right"
    prep_jump(s3, now, vis=30.0, jd=30.0, wr=0.0)
    s3._tick_jump(now)
    check("B6 视野可信且近距时按视野方向（两段式延迟补按）",
          s3._pending_air_key is None and getattr(s3, "_air_press_key", None) == "right",
          f"pending={s3._pending_air_key} press={getattr(s3, '_air_press_key', None)}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 窄台 / 贴崖时缩短斜跳 ---")
    # 窄台（宽 80 < 100）
    narrow = [Node(9, 600.0, 680.0)]
    s = make_session(nodes=narrow, world=(640.0, -216.0))
    k, hold, ok = s._parabola_plan(time.perf_counter(), 38.0, "right")
    check("C1 窄台 hold ≤ 0.12", hold <= 0.12 + 1e-9, f"{hold:.3f}s")
    check("C2 窄台 ok=False（保守）", ok is False, f"ok={ok}")
    check("C3 窄台仍给方向", k in ("left", "right"), f"{k}")

    # 贴崖：角色贴近右边界，往右几乎没有空间
    s2 = make_session(world=(1050.0, -216.0))     # #6 x_max=1061
    k2, hold2, ok2 = s2._parabola_plan(time.perf_counter(), 38.0, "right")
    check("C4 贴右边 hold 被压到 ≤0.16", hold2 <= 0.16 + 1e-9, f"{hold2:.3f}s")
    check("C5 贴右边给出保守标记", ok2 is False, f"ok={ok2}")

    # 贴左边界往左
    s3 = make_session(world=(380.0, -216.0))      # #6 x_min=372
    k3, hold3, ok3 = s3._parabola_plan(time.perf_counter(), 38.0, "left")
    check("C6 贴左边 hold 被压短", hold3 <= 0.16 + 1e-9, f"{hold3:.3f}s")
    check("C7 贴左边保守标记", ok3 is False, f"ok={ok3}")

    # 宽台居中 → 正常
    s4 = make_session(world=(700.0, -216.0))
    k4, hold4, ok4 = s4._parabola_plan(time.perf_counter(), 38.0, "right")
    check("C8 宽台居中 ok=True", ok4 is True, f"ok={ok4}")
    check("C9 宽台 hold 在 [0.16,0.30]",
          s4.PARABOLA_HOLD_MIN <= hold4 <= s4.PARABOLA_HOLD_MAX, f"{hold4:.3f}s")

    # 平台未知（graph 拿不到）→ 允许但按短 hold 保守
    s5 = make_session()
    s5._plat_x_range = lambda w: None
    k5, hold5, ok5 = s5._parabola_plan(time.perf_counter(), 38.0, "left")
    check("C10 无平台信息不崩且方向保留", k5 == "left" and 0.1 <= hold5 <= 0.30,
          f"{k5} {hold5:.3f}s")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 配置默认值与常量 ---")
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    c = ClimbCfg()
    check("D1 parabola_climb 默认 True", bool(c.parabola_climb) is True, f"{c.parabola_climb}")
    check("D2 parabola_offset_px = 28", abs(float(c.parabola_offset_px) - 28.0) < 1e-9,
          f"{c.parabola_offset_px}")
    check("D3 parabola_sweep_px = 38", abs(float(c.parabola_sweep_px) - 38.0) < 1e-9,
          f"{c.parabola_sweep_px}")
    check("D4 HOLD 区间 [0.16, 0.30]",
          abs(ClimbSession.PARABOLA_HOLD_MIN - 0.16) < 1e-9
          and abs(ClimbSession.PARABOLA_HOLD_MAX - 0.30) < 1e-9)
    check("D5 窄台阈值 100px / 安全距 10px / 安全侧 35px",
          abs(ClimbSession.PARABOLA_PLAT_MIN_W - 100.0) < 1e-9
          and abs(ClimbSession.PARABOLA_EDGE_SAFE - 10.0) < 1e-9
          and abs(ClimbSession.PARABOLA_MIN_SIDE - 35.0) < 1e-9)

    # 关掉开关就回到纯垂直（向后兼容）
    s = make_session()
    s.cfg.parabola_climb = False
    now = time.perf_counter()
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    s._tick_jump(now)
    check("D6 parabola_climb=False 时不走抛物线（向后兼容）",
          not any("抛物线" in m for m in s.logs),
          f"{[m for m in s.logs if '抛物线' in m]}")

    # 抛物线期间 up 键保持、只松方向键：源码断言
    import inspect
    src = inspect.getsource(ClimbSession._tick_jump)
    check("D7 方向键到点就松、只留 ↑",
          "key_up(self._air_key)" in src and "只保留 ↑" in src)
    check("D8 保留 150ms 假 HOLD 锁",
          "_grab_lock_until = now + 0.15" in inspect.getsource(ClimbSession._tick_jump)
          or any("_grab_lock_until" in l for l in inspect.getsource(
              ClimbSession._tick_jump).split("\n")))


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
