"""test_c331_micro_timing.py —— C-331 四项残留调度器痕迹的精细调优

基于 key_audit_20261213_095117.jsonl 的实测：
  ① 跨键 down gap=0ms 8 次、0<gap<4ms 12 次；
  ② 同键 up→down <38ms 17 次（left min 15ms）；hold 31~32ms 50 次（硬地板堆积）；
  ③ 转向→技能先导 421 次里 128 次 <28ms（min 0ms）；
  ④ 技能 w 连发 <300ms 16 次（min 93ms）。

覆盖：
  A. 调度器：跨键不再 0ms 并发；同键 up→down ≥38ms；hold 不再落 31/32ms；急停不延迟
  B. grind_bot：`_dir_tap_ms()` 50~95ms 钟形；`_turn_guard_span()` 28~78ms；
     `_skill_gate_ok()` 300~420ms（基于真实 down/up 时间戳）
  C. 接线：config 区间、run_grind 传参

运行：`.venv\\Scripts\\python.exe tests/test_c331_micro_timing.py`
"""
from __future__ import annotations

import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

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


def _wait(pred, timeout=2.0, step=0.004):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


class RecSink:
    def __init__(self):
        self.events = []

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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 调度器：跨键错峰 / 同键重按 / hold 地板 ---")
    from src.core.key_scheduler import KeyScheduler

    # A1 跨键 0ms 并发：快速交替按 20 个键
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=38, pulse_range_ms=(38, 58),
                       repress_range_ms=(38, 58), stagger_ms=(5, 22), stagger_keep_p=0.05)
    keys = ["left", "right", "up", "down", "alt", "q", "w", "e"]
    try:
        for i in range(20):
            sch.key_down(keys[i % len(keys)])
        _wait(lambda: len(sink.downs()) >= 20, timeout=3.0)
        ev = sink.downs()
        gaps = [(b[2] - a[2]) * 1000.0 for a, b in zip(ev, ev[1:])]
        zero = sum(1 for g in gaps if g < 0.5)
        lt4 = sum(1 for g in gaps if g < 4.0)
        check("A1 不再出现 0ms 跨键并发", zero == 0, f"zero={zero}")
        check("A2 <4ms 的并发比例 ≤10%（允许 5% 自然同步）",
              lt4 <= max(1, int(0.10 * len(gaps))), f"{lt4}/{len(gaps)}")
        check("A3 平均错峰 ≥3ms", statistics.fmean(gaps) >= 3.0 if gaps else False,
              f"mean={statistics.fmean(gaps):.1f}ms" if gaps else "n/a")
    finally:
        sch.close()

    # A4 同键 up→down 强制 ≥38ms（20 轮全部满足）
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=38, pulse_range_ms=(38, 58),
                       repress_range_ms=(38, 58), stagger_ms=(5, 22))
    bad = []
    try:
        for _ in range(20):
            sch.key_down("left")
            sch.key_up("left")
            time.sleep(0.02)
            sch.key_down("left")     # 立刻重按 → 必须被推迟
            time.sleep(0.09)
            sch.key_up("left")
            time.sleep(0.02)
        _wait(lambda: len(sink.downs("left")) >= 40, timeout=6.0)
        ups = [e[2] for e in sink.ups("left")]
        downs = [e[2] for e in sink.downs("left")]
        for u in ups:
            nxt = [d for d in downs if d > u]
            if nxt:
                bad.append((nxt[0] - u) * 1000.0)
        short = [g for g in bad if g < 37.0]
        check("A4 同键 up→down 全部 ≥38ms（无漏网）", not short,
              f"min={min(bad):.1f}ms short={len(short)}" if bad else "n/a")
    finally:
        sch.close()

    # A5 hold 不再落 31/32ms（按事件顺序配对，避免索引错位）
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=38, pulse_range_ms=(38, 58), jitter_ms=(0, 3))
    try:
        for _ in range(15):
            sch.tap("alt", 45)
            time.sleep(0.18)
        _wait(lambda: len(sink.ups("alt")) >= 15, timeout=5.0)
        holds = []
        _open_at = None
        for kind, key, t in sink.events:
            if key != "alt":
                continue
            if kind == "down" and _open_at is None:
                _open_at = t
            elif kind == "up" and _open_at is not None:
                holds.append((t - _open_at) * 1000.0)
                _open_at = None
        floor_hits = [h for h in holds if 30.0 <= h <= 33.0]
        check("A5 hold 不再堆在 31~32ms", not floor_hits,
              f"hits={len(floor_hits)} min={min(holds):.1f}ms" if holds else "n/a")
        check("A6 hold 下界 ≥38ms", all(h >= 37.0 for h in holds),
              f"min={min(holds):.1f}ms" if holds else "n/a")
    finally:
        sch.close()

    # A7 急停不延迟：release_all 立刻松键
    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=500)
    try:
        sch.key_down("right")
        time.sleep(0.01)
        t0 = time.perf_counter()
        sch.release_all_keys()
        ok = _wait(lambda: len(sink.ups("right")) == 1, timeout=0.2)
        cost = (time.perf_counter() - t0) * 1000.0
        check("A7 急停（release_all）不延迟", ok and cost < 50.0, f"{cost:.1f}ms")
    finally:
        sch.close()


# ---------------------------------------------------------------- B
class _Human:
    def turn_gap(self):
        return 0.03

    def gauss_range(self, lo, hi):
        import random
        return random.uniform(lo, hi)

    def dwell(self):
        return 0.08

    def dwell_ms(self, lo, hi):
        import random
        return random.randint(int(lo), int(hi))


def _bot():
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "w", "attack_mode": "hold", "attack_interval_sec": 0.65,
             "attack_hold_human": {"repress_interval_range": [0.8, 1.8],
                                   "release_ms_range": [45, 110],
                                   "tap_burst_prob": 0.0,
                                   "tap_interval_range": [0.45, 0.85]}}
    w.human = _Human()
    w._active_attack_key = "w"
    w._skill_next_at = 0.0
    w._skill_last_down_at = 0.0
    w._skill_last_up_at = 0.0
    w._turn_guard_until = 0.0
    w._holding_attack = False
    w._attack_repress_at = 0.0
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._last_attack = 0.0
    w._pending_release = []
    w.driver = RecSink()
    w.dry_run = False
    w._focus_if_needed = lambda: None
    w.actions = 0
    w.vision = None
    w._facing_guard = None
    return w


def group_b():
    print("\n--- B. grind_bot 参数分布 ---")
    w = _bot()
    taps = [w._dir_tap_ms() for _ in range(80)]
    check("B1 方向点按 50~95ms", all(48 <= t <= 97 for t in taps),
          f"min={min(taps)} max={max(taps)}")
    check("B2 方向点按是钟形连续分布（std ≥5ms）",
          statistics.pstdev(taps) >= 5.0, f"std={statistics.pstdev(taps):.1f}")
    check("B3 不再堆积在 31/32/46~48ms",
          not any(t in (31, 32) for t in taps)
          and sum(1 for t in taps if 46 <= t <= 48) <= 8,
          f"46~48ms={sum(1 for t in taps if 46 <= t <= 48)}/80")

    spans = [w._turn_guard_span() for _ in range(80)]
    check("B4 转身窗 28~78ms", all(0.027 <= s <= 0.079 for s in spans),
          f"min={min(spans)*1000:.1f} max={max(spans)*1000:.1f}")
    check("B5 转身窗独立随机（std ≥4ms）",
          statistics.pstdev(spans) * 1000.0 >= 4.0,
          f"std={statistics.pstdev(spans)*1000:.1f}ms")

    # 技能连发下限：真实 down/up 时间戳（先在第 0 段按下，再切到第 1 段 → 跨段）
    w2 = _bot()
    now = time.perf_counter()
    w2._note_skill("w", "down", now)
    w2._note_skill("w", "up", now + 0.06)
    w2._attack_episode = 1          # 切出再切回 ATTACK → 新一段
    check("B6 同一秒内不允许再发（<300ms）", w2._skill_gate_ok(now + 0.10) is False)
    check("B7 200ms 仍拦", w2._skill_gate_ok(now + 0.20) is False)
    check("B8 ≥420ms 放行", w2._skill_gate_ok(now + 0.45) is True)

    # 跨状态切回 ATTACK：清掉 _skill_next_at 也不能提前
    w3 = _bot()
    now3 = time.perf_counter()
    w3._skill_last_down_at = now3
    w3._skill_last_up_at = now3 + 0.06
    w3._skill_last_episode = 0
    w3._attack_episode = 2             # 跨段
    w3._skill_next_at = 0.0            # 模拟状态切换把窗口清零
    check("B9 跨状态切回仍受真实时间戳约束", w3._skill_gate_ok(now3 + 0.12) is False)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 接线 ---")
    import json
    cfg = json.loads(open(os.path.join(ROOT, "config.json"), encoding="utf-8").read())
    kt = (cfg.get("grind") or {}).get("key_timing") or {}
    check("C1 pulse_range_ms 已配置 38~58",
          [int(x) for x in (kt.get("pulse_range_ms") or [])] == [38, 58],
          str(kt.get("pulse_range_ms")))
    check("C2 repress_range_ms 已配置 38~58",
          [int(x) for x in (kt.get("repress_range_ms") or [])] == [38, 58],
          str(kt.get("repress_range_ms")))
    check("C3 stagger 5~22ms + keep_p 0.05",
          [int(x) for x in (kt.get("stagger_ms") or [])] == [5, 22]
          and abs(float(kt.get("stagger_keep_p", 0)) - 0.05) < 1e-9,
          f"{kt.get('stagger_ms')}/{kt.get('stagger_keep_p')}")

    rg = open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8").read()
    check("C4 run_grind 传入新区间",
          "pulse_range_ms=" in rg and "repress_range_ms=" in rg
          and "stagger_keep_p=" in rg)
    gb = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    check("C5 方向点按/转身窗/技能下限都已接入",
          "_dir_tap_ms" in gb and "0.028, 0.078" in gb and "_skill_gate_ok" in gb)
    sc = open(os.path.join(ROOT, "src", "core", "key_scheduler.py"), encoding="utf-8").read()
    check("C6 调度器有跨键错峰与动态采样",
          "_cross_key_delay" in sc and "pulse_range" in sc and "repress_range" in sc)


def main():
    print("=" * 74)
    print("C-331 精细拟人化（4 项残留痕迹）")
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
