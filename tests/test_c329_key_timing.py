"""test_c329_key_timing.py —— C-329 拟人化 / 去特征重构

覆盖：
  A. `KeyScheduler`：幂等去重（dup）、最小脉宽、最小重按间隔、微交错、释放时刻不再
     对齐 25.5ms 网格（打散）、`release_all` 清待办、disabled 时纯透传
  B. `grind_bot`：
     · `_world_fence()` 同方向不再每 tick 发 up→down（40Hz 通断 bug）
     · `_turn_guard_span()` 是 25~75ms 的随机分布（不再是写死 30ms）
     · `_tap_async()` 优先走 `driver.tap()`（松开时刻交给 1ms 调度器）
  C. 接线：config `key_timing` / `control_jitter_ratio`、run_grind 包装调度器

运行：`.venv\\Scripts\\python.exe tests/test_c329_key_timing.py`
"""
from __future__ import annotations

import os
import statistics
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


# ---------------------------------------------------------------- 记事件的假 sink
class RecSink:
    def __init__(self):
        self.events = []            # (kind, key, t)

    def key_down(self, key, vk_code=None):
        self.events.append(("down", str(key), time.perf_counter()))

    def key_up(self, key, vk_code=None):
        self.events.append(("up", str(key), time.perf_counter()))

    def release_all_keys(self):
        self.events.append(("all", "", time.perf_counter()))

    def downs(self, key=None):
        return [e for e in self.events if e[0] == "down" and (key is None or e[1] == key)]

    def ups(self, key=None):
        return [e for e in self.events if e[0] == "up" and (key is None or e[1] == key)]


def _wait(pred, timeout=1.5, step=0.005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. KeyScheduler ---")
    from src.core.key_scheduler import KeyScheduler

    # A1 幂等：重复 key_down 只派发一次
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=35, min_repress_ms=35)
    try:
        a = sch.key_down("left")
        b = sch.key_down("left")
        time.sleep(0.05)
        st = sch.stats()
        check("A1 重复 key_down 被拦截", a is True and b is False and len(sink.downs("left")) == 1,
              f"{a},{b}, downs={len(sink.downs('left'))}")
        check("A2 dup_blocked 计数", st["dup_blocked"] == 1, str(st["dup_blocked"]))

        # A3 最小脉宽：立刻 key_up 必须被推迟到 ≥35ms
        d = sink.downs("left")[0][2]
        sch.key_up("left")
        ok = _wait(lambda: len(sink.ups("left")) == 1)
        u = sink.ups("left")[0][2] if ok else None
        held_ms = ((u - d) * 1000.0) if u else -1
        check("A3 最小脉宽保护（up 被推迟到 ≥35ms）", ok and held_ms >= 33.0,
              f"{held_ms:.1f}ms")
    finally:
        sch.close()

    # A4 最小重按间隔：up 之后立刻 down 必须被推迟
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=20, min_repress_ms=60)
    try:
        sch.key_down("q")
        time.sleep(0.03)
        sch.key_up("q")
        _wait(lambda: len(sink.ups("q")) == 1)
        up_t = sink.ups("q")[0][2]
        sch.key_down("q")          # 立刻重按 → 应被推迟 ≥60ms
        ok = _wait(lambda: len(sink.downs("q")) == 2)
        gap_ms = ((sink.downs("q")[1][2] - up_t) * 1000.0) if ok else -1
        check("A4 最小重按间隔（up→down ≥60ms）", ok and gap_ms >= 55.0, f"{gap_ms:.1f}ms")
        check("A5 repress_delayed 计数", sch.stats()["repress_delayed"] >= 1)
    finally:
        sch.close()

    # A6 微交错：同毫秒两键不同时派发
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=20, stagger_ms=(6, 12))
    try:
        sch.key_down("left")
        sch.key_down("up")
        _wait(lambda: len(sink.downs()) == 2)
        ev = sink.downs()
        gap_ms = abs(ev[1][2] - ev[0][2]) * 1000.0
        check("A6 同毫秒多键被错开（≥2ms）", len(ev) == 2 and gap_ms >= 2.0, f"{gap_ms:.1f}ms")
    finally:
        sch.close()

    # A7 释放不再对齐 25.5ms 网格：12 次 tap 的 hold 时长应有明显离散
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=35, jitter_ms=(0, 3))
    holds = []
    try:
        for i in range(12):
            ms = 40 + (i * 7) % 50
            sch.tap("alt", ms)
            time.sleep(0.15)
        _wait(lambda: len(sink.ups("alt")) == 12, timeout=2.0)
        for k in range(min(12, len(sink.downs("alt")), len(sink.ups("alt")))):
            holds.append((sink.ups("alt")[k][2] - sink.downs("alt")[k][2]) * 1000.0)
        grid = [h for h in holds if abs(h / 25.5 - round(h / 25.5)) < 0.02]
        check("A7 tap 全部兑现", len(holds) == 12, f"{len(holds)}")
        check("A8 hold 时长离散（std ≥1.5ms，不再全等）",
              len(holds) == 12 and statistics.pstdev(holds) >= 1.5,
              f"std={statistics.pstdev(holds) if holds else -1:.2f}")
        check("A9 落在 25.5ms 网格上的样本 ≤2/12", len(grid) <= 2, f"grid={len(grid)}")
    finally:
        sch.close()

    # A10 release_all 清待办并松开持仓
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=200)
    try:
        sch.key_down("right")
        time.sleep(0.02)
        sch.release_all_keys()
        check("A10 release_all 立刻松键（不等脉宽）", len(sink.ups("right")) == 1,
              f"ups={len(sink.ups('right'))}")
        check("A11 待办已清空", sch.stats()["pending"] == [], str(sch.stats()["pending"]))
    finally:
        sch.close()

    # A12 disabled → 纯透传
    sink = RecSink()
    sch = KeyScheduler(sink, enabled=False)
    try:
        sch.key_down("a")
        sch.key_up("a")
        sch.key_down("a")
        check("A12 disabled 时不拦截重复（纯透传）", len(sink.downs("a")) == 2,
              f"{len(sink.downs('a'))}")
    finally:
        sch.close()


# ---------------------------------------------------------------- B
class _Node:
    def __init__(self, nid, x_min, x_max, y=-26.0):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.length = float(x_max) - float(x_min)

    def surface_y_at(self, x):
        return float(self.y)


class _Graph:
    def __init__(self):
        self.nodes = {6: _Node(6, 372.0, 1061.0)}
        self.ladder_ropes = {}


class _Snap:
    def __init__(self, world_x, pid=6):
        self.world_x, self.platform_id, self.map_platform_id = world_x, pid, pid
        self.locate_ok = True
        self.player_anchor = (400, 500)
        self.monsters = []
        self.frame_hw = (768, 1366)
        self.dead = False
        self.dot_norm = (0.5, 0.5)
        self.ts = time.perf_counter()


class _Human:
    def turn_gap(self):
        return 0.03

    def gauss_range(self, lo, hi):
        import random
        return random.uniform(lo, hi)

    def dwell(self):
        return 0.08


def make_bot(driver=None):
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"fence_lag_lead_px": 20, "fence_release_extra_px": 70,
             "fence_margin_px": 65, "attack_interval_sec": 0.65,
             "attack_mode": "tap"}
    w.graph = _Graph()
    w.grind_mode = "patrol"
    w.patrol_range_mode = "platform"
    w.home_pid = 6
    w.map_id = "211040000"
    w.fence_margin = 65
    w.fence_left_margin = 0
    w.fence_right_margin = 0
    w._fence_jitter = 0
    w._fence_override = None
    w._fence_override_pid = None
    w._wfence_active = False
    w._wfence_pid = None
    w._wfence_dir = None
    w._fence_released_at = 0.0
    w._stuck_mark = None
    w._held_dir = None
    w._turn_pending_dir = None
    w._turn_pending_at = 0.0
    w._turn_blocked = 0
    w._turn_block_log_at = 0.0
    w._chase = None
    w.human = _Human()
    w.dbg = {}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.driver = driver or RecSink()
    w._platform_now = lambda snap: snap.platform_id
    w._focus_settle_active = lambda now: False
    w._publish_cmd_dir = lambda: None
    w._key_down = lambda k: w.driver.key_down(k)
    w._key_up = lambda k: w.driver.key_up(k)
    w._set_state = lambda st, why="": (setattr(w, "state", st), setattr(w, "state_why", why))
    w._anchor_center_x = None
    w.actions = 0
    w.dry_run = False
    w._pending_release = []
    w._skill_next_at = 0.0
    w._turn_guard_until = 0.0
    w._last_attack = 0.0
    w.vision = None
    return w


def group_b():
    print("\n--- B. grind_bot 行为 ---")
    # B1 FENCE 不重复通断
    w = make_bot()
    snap = _Snap(world_x=1020.0)       # 平台 [372,1061]，安全区 [626,807] → 越界
    hit1 = w._world_fence(snap)
    d1 = len(w.driver.downs("left")) + len(w.driver.downs("right"))
    hit2 = w._world_fence(snap)
    d2 = len(w.driver.downs("left")) + len(w.driver.downs("right"))
    u2 = len(w.driver.ups())
    check("B1 越界被接管", hit1 is True and hit2 is True)
    check("B2 同方向不重复发 down", d1 == 1 and d2 == 1, f"{d1}→{d2}")
    check("B3 同方向不发多余 up", u2 <= 1, f"ups={u2}")
    check("B4 方向键保持按住", w._held_dir in ("left", "right"), str(w._held_dir))

    # B5 反向时仍能正确切换
    w2 = make_bot()
    w2._world_fence(_Snap(world_x=1020.0))      # 右侧越界 → 朝左
    w2._wfence_active = True
    w2._world_fence(_Snap(world_x=400.0))       # 左侧越界 → 应改朝右
    check("B5 反向仍能切换（差量生效）", w2._held_dir in ("right", None), str(w2._held_dir))

    # B6 转向保护窗随机化
    w3 = make_bot()
    spans = [w3._turn_guard_span() for _ in range(60)]
    check("B6 转向窗落在 28~78ms（C-331 放宽下界）", all(0.027 <= s <= 0.079 for s in spans),
          f"min={min(spans)*1000:.1f} max={max(spans)*1000:.1f}")
    check("B7 转向窗是随机分布（std ≥ 5ms）",
          statistics.pstdev(spans) * 1000.0 >= 5.0,
          f"std={statistics.pstdev(spans)*1000:.1f}ms")

    # B8 _tap_async 优先走 driver.tap
    class TapSink(RecSink):
        def __init__(self):
            super().__init__()
            self.taps = []

        def tap(self, key, ms=None):
            self.taps.append((str(key), ms))

    ts = TapSink()
    w4 = make_bot(ts)
    w4._focus_if_needed = lambda: None
    w4.vision = None
    w4._tap_async("alt", 60)
    check("B8 _tap_async 走 driver.tap（1ms 调度）", ts.taps == [("alt", 60)], str(ts.taps))
    check("B9 走 tap 时不再塞 _pending_release", w4._pending_release == [],
          str(w4._pending_release))


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 接线 ---")
    import json
    cfg = json.loads(open(os.path.join(ROOT, "config.json"), encoding="utf-8").read())
    kt = (cfg.get("grind") or {}).get("key_timing") or {}
    check("C1 config 有 key_timing.enabled", kt.get("enabled") is True, str(kt.get("enabled")))
    check("C2 最小脉宽/重按下界 38ms（C-331）",
          float(kt.get("min_pulse_ms", 0)) == 38.0 and float(kt.get("min_repress_ms", 0)) == 38.0,
          f"{kt.get('min_pulse_ms')}/{kt.get('min_repress_ms')}")
    check("C3 控制环抖动比例已配置",
          float(cfg.get("grind", {}).get("control_jitter_ratio", 0) or 0) > 0.0,
          str((cfg.get("grind") or {}).get("control_jitter_ratio")))

    rg = open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8").read()
    check("C4 run_grind 包了 KeyScheduler", "from src.core.key_scheduler import KeyScheduler" in rg
          and "KeyScheduler(" in rg)
    gb = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    check("C5 FENCE 改为差量发键", "if self._held_dir != direction:" in gb)
    check("C6 转身窗已随机化", "_turn_guard_span()" in gb and "now + 0.03" not in gb)
    check("C7 技能连发下限已接入（C-331 改为 300~420ms 真实时间戳）",
          "_skill_gate_ok" in gb and "_skill_floor_sec" in gb
          and "SKILL_MIN_GAP_LO = 0.30" in gb)


def main():
    print("=" * 74)
    print("C-329 拟人化 / 去特征重构")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
