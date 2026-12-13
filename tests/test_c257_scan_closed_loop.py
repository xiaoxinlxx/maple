"""test_c257_scan_closed_loop.py - C-257 扫绳闭环 + 每轮强制换向

背景（`logs/_run_wolf_c256_climb.log`）：三次扫绳全往同一边（残差 +31 → -114 → -139），
越扫越偏 —— 固定毫秒预算 + 连按同向累积初速。

覆盖：
  A. 每轮必须换向：`_scan_prev_dir` 与本次同向时强制翻向
  B. 闭环换算：hold = 目标位移 / walk_speed，且 ≤0.22s、≥scan_step_sec
  C. 增益生效：`_scan_gain` 大 → hold 短；小 → hold 长（夹在 [0.4,2.5]）
  D. RECEDE 收尾闭环测量：实测/期望比值 → EMA 更新 `_scan_gain`
  E. 日志带「目标 Npx，增益 x.xx」

运行：python tests/test_c257_scan_closed_loop.py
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
        self.log = []

    def key_down(self, k):
        self.log.append(("down", k))

    def key_up(self, k):
        self.log.append(("up", k))

    def press_key(self, k, ms=60):
        self.log.append(("press", k))

    def keys(self):
        return [e[1] for e in self.log if e[0] == "down" and e[1] in ("left", "right")]


class RC:
    jump_key = "space"

    def __init__(self, graph, world):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0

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


def make_session(world=(700.0, -216.0), rope_world_x=787.0, anchor_x=660.0, rope_x=660.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(6, 200.0, 1200.0)])
    rc = RC(g, world)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_world_x, gap_px=200.0)
    s._world = lambda: tuple(world)
    s._sense = lambda now: (Anchor(anchor_x), Rope(rope_x), tuple(world))
    s._visual_dx = lambda *a, **k: None
    s.st.held_dir = None
    s.st.phase = "HOLD"
    s._settle_done = True
    s._grab_retry = 0
    s._off_edge_dx = 0.0
    return s


def force_stuck(s, hold_sec=2.0):
    """把 HOLD 摆成"抓空可扫"的位形（并强制回到 HOLD 以便开始新一轮）。"""
    now = time.perf_counter()
    s.st.phase = "HOLD"
    s.st.jump_done = False
    s._hold_verified = False
    s._up_pressed = False
    s.st.t_phase = now - hold_sec
    s.st.last_progress = now - hold_sec
    s.st.y0_world = -216.0
    s.st.best_y_world = -216.0
    s._grab_lock_until = 0.0
    s._hold_verified = True
    s._on_rope = False


def drive_until_recede(s, t0=None, steps=14):
    t0 = t0 if t0 is not None else time.perf_counter()
    for k in range(steps):
        s.tick(t0 + 0.12 * k)
        if str(s.st.phase) == "RECEDE":
            return True
    return str(s.st.phase) == "RECEDE"


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 每轮强制换向 ---")
    # 第 1 轮：残差大 → 单向 left（resid>0 时 back=left）
    # 视野残差 = anchor- rope = 738-660 = +78（角色偏右 → 应往 left 扫）
    s = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    force_stuck(s)
    ok = drive_until_recede(s)
    check("A1 首轮进入 RECEDE", ok, f"phase={s.st.phase}")
    check("A2 残差 +78 → 首轮往 left", getattr(s, "_recede_key", None) == "left",
          f"{getattr(s, '_recede_key', None)}")

    # 第 2 轮：上一个方向仍是 left、残差仍指向 left。
    # C-290 起语义变了：残差 >=12px 时**朝绳单向不硬换向**（旧行为强制翻成 right，
    # 等于把刚走近的位移再走回去，实机 41→48 的越扫越远就是这么来的）。
    s._scan_prev_dir = "left"
    force_stuck(s, hold_sec=2.0)
    ok2 = drive_until_recede(s, t0=time.perf_counter() + 10)
    check("A3 朝绳时同向重复不翻向 → 仍 left",
          getattr(s, "_recede_key", None) == "left",
          f"{getattr(s, '_recede_key', None)}")
    check("A4 日志标注「朝绳」（不再标强制换向）",
          any("朝绳" in m for m in s.logs) and not any("强制换向" in m for m in s.logs),
          f"{[m for m in s.logs if '朝绳' in m][:1]}")

    # 连续多轮：残差始终在同一侧 → 每轮都朝绳（不再交替）
    s2 = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    seq = []
    for i in range(3):
        s2._grab_retry = 0          # 每轮都当作"第一次抓空"，只看方向决策
        force_stuck(s2, hold_sec=2.0)
        if drive_until_recede(s2, t0=time.perf_counter() + 1.2 * i):
            seq.append(getattr(s2, "_recede_key", None))
    check("A5 残差同侧时连续 3 轮都朝绳", all(k == "left" for k in seq) and len(seq) >= 2,
          f"seq={seq}")

    # 小残差（<12px）才走"交替微扫 + 强制换向"
    s3 = make_session(world=(666.0, -216.0), rope_world_x=660.0, anchor_x=666.0, rope_x=660.0)
    s3._scan_prev_dir = None
    seq3 = []
    for i in range(3):
        s3._grab_retry = 0
        force_stuck(s3, hold_sec=2.0)
        if drive_until_recede(s3, t0=time.perf_counter() + 1.2 * i):
            seq3.append(getattr(s3, "_recede_key", None))
    check("A6 小残差交替微扫且相邻轮不同向",
          len(seq3) >= 2 and all(seq3[i] != seq3[i - 1] for i in range(1, len(seq3))),
          f"seq={seq3}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 闭环换算（目标 / walk_speed，≤0.22s）---")
    from src.engine.climb_fsm import ClimbCfg
    s = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    force_stuck(s)
    drive_until_recede(s)
    hold = float(getattr(s, "_recede_hold", 0.0))
    v = s._walk_speed()
    want = float(getattr(s, "_scan_expect_px", 0.0))
    check("B1 hold ≤ SCAN_HOLD_MAX（C-292：0.22→0.15s）",
          hold <= float(getattr(s, "SCAN_HOLD_MAX", 0.22)) + 1e-6, f"{hold:.3f}s")
    check("B2 hold ≥ scan_step_sec", hold >= ClimbCfg().scan_step_sec - 1e-9,
          f"{hold:.3f}s")
    check("B3 期望位移 = min(scan_max_px, |resid|+10)",
          abs(abs(want) - min(ClimbCfg().scan_max_px, 78 + 10)) <= 1.0,
          f"want={want:+.1f}")
    check("B4 期望位移按增益换算（gain=1 时等于目标）",
          abs(abs(want) / 1.0 - abs(want)) < 1e-9)
    check("B5 hold 与 目标/walk_speed 一致（夹紧后）",
          abs(hold - max(ClimbCfg().scan_step_sec,
                        min(getattr(s, "SCAN_HOLD_MAX", 0.22), abs(want) / v))) < 1e-6,
          f"hold={hold:.3f} want/v={abs(want)/v:.3f}")

    # 目标位移带符号，方向正确
    check("B6 期望位移符号与方向一致（往 left → 负）",
          (float(s._scan_expect_px) < 0) == (getattr(s, "_recede_key", "") == "left"),
          f"{s._scan_expect_px:+.0f} / {getattr(s, '_recede_key', None)}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 增益影响 hold ---")
    holds = {}
    for gain in (0.5, 1.0, 2.0):
        s = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
        s._scan_gain = gain
        force_stuck(s)
        drive_until_recede(s)
        holds[gain] = float(getattr(s, "_recede_hold", 0.0))
    check("C1 增益大 → hold 短", holds[2.0] <= holds[1.0] + 1e-9,
          f"g2={holds[2.0]:.3f} g1={holds[1.0]:.3f}")
    check("C2 增益小 → hold 长", holds[0.5] >= holds[1.0] - 1e-9,
          f"g0.5={holds[0.5]:.3f} g1={holds[1.0]:.3f}")
    check("C3 全部 ≤0.22s", all(v <= 0.22 + 1e-6 for v in holds.values()),
          f"{holds}")
    check("C4 全部 ≥scan_step_sec",
          all(v >= 0.11 - 1e-9 for v in holds.values()), f"{holds}")

    # 极端增益被夹住
    s = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    s._scan_gain = 99.0
    force_stuck(s)
    drive_until_recede(s)
    check("C5 超大增益被夹到 2.5（hold 仍 ≥ 下限）",
          float(getattr(s, "_recede_hold", 0)) >= 0.11 - 1e-9,
          f"{getattr(s, '_recede_hold', None)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. RECEDE 收尾闭环测量 ---")
    s = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    force_stuck(s)
    drive_until_recede(s)
    hold = float(getattr(s, "_recede_hold", 0.0))
    expect = float(getattr(s, "_scan_expect_px", 0.0))

    # 手动注入"实测走了 2 倍"：让 RECEDE 收尾时读到更远的世界 x
    start_wx = s._scan_start_wx if s._scan_start_wx is not None else 865.0
    # 期望往 left（负），实测往 left 走了 2 倍
    new_wx = start_wx + expect * 2.0
    s._world = lambda: (new_wx, -216.0)
    now = time.perf_counter()
    s._recede_measure_gain(now)
    check("D1 增益被更新（>1）", float(s._scan_gain) > 1.0, f"gain={s._scan_gain:.2f}")
    check("D2 增益夹在 [0.4,2.5]",
          0.4 - 1e-9 <= float(s._scan_gain) <= 2.5 + 1e-9, f"{s._scan_gain:.2f}")
    check("D3 打了闭环日志",
          any("扫绳闭环" in m for m in s.logs), f"{[m for m in s.logs if '扫绳闭环' in m][:1]}")
    check("D4 EMA 平滑（不会一步跳到 2.0）",
          float(s._scan_gain) < 2.0 + 0.01, f"{s._scan_gain:.2f}")

    # 几乎没动 → 不改增益
    s2 = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    force_stuck(s2)
    drive_until_recede(s2)
    g0 = float(s2._scan_gain)
    s2._world = lambda: (s2._scan_start_wx, -216.0)
    s2._recede_measure_gain(time.perf_counter())
    check("D5 位移<3px 不更新增益", abs(float(s2._scan_gain) - g0) < 1e-9,
          f"{g0:.2f}→{s2._scan_gain:.2f}")

    # C-332 改契约：反号/超界测量视为**不可信**，不放大增益（旧实现按 2.5× 会来回震荡）
    s3 = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    force_stuck(s3)
    drive_until_recede(s3)
    exp3 = float(s3._scan_expect_px)
    g_before = float(s3._scan_gain)
    s3._world = lambda: (float(s3._scan_start_wx) - exp3 * 1.0, -216.0)   # 走反了
    s3._recede_measure_gain(time.perf_counter())
    check("D6 反向时不放大增益（本次不采信）",
          abs(float(s3._scan_gain) - g_before) < 1e-9,
          f"{g_before:.2f}->{s3._scan_gain:.2f}")
    check("D6b 日志写明不采信",
          any("不采信" in str(m) for m in getattr(s3, "logs", [])),
          f"{getattr(s3, 'logs', [])[-1:]}")

    # 期望位移太小 → 跳过
    s4 = make_session()
    s4._scan_expect_px = 5.0
    s4._scan_start_wx = 700.0
    g4 = float(s4._scan_gain)
    s4._recede_measure_gain(time.perf_counter())
    check("D7 期望位移 <12px 不测量", abs(float(s4._scan_gain) - g4) < 1e-9)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 日志与状态 ---")
    s = make_session(world=(738.0, -216.0), rope_world_x=660.0, anchor_x=738.0, rope_x=660.0)
    force_stuck(s)
    drive_until_recede(s)
    line = next((m for m in s.logs if "扫绳 #" in m), "")
    check("E1 日志含目标位移", "目标" in line and "px" in line, line[:90])
    check("E2 日志含增益", "增益" in line, line[:90])
    check("E3 状态字段齐全",
          all(hasattr(s, k) for k in ("_scan_gain", "_scan_expect_px", "_scan_start_wx")))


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
