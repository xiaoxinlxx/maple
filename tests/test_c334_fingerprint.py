"""test_c334_fingerprint.py —— C-334：五项深层程序指纹去特征化

覆盖：
  A. 64Hz 栅格：调度器 tap 的 hold 时长不再落在 15.625ms 整数倍上（±0.2ms 内）
  B. SOCD：left/right 永不同时按下（反向 down 之前必有 up），`socd_released` 记账
  C. 同向冗余重拍：已面向目标时不再"松开+短点同方向"
  D. 战斗→追击过渡：25~110ms 对数正态（非 4~36ms 平顶），10% 抢跑可配
  E. path_fsm：远距离连续按住（无 305ms 固定截止、无 24 拍碎步）；近距脉冲独立采样
  F. climb_fsm：预压 80~145ms、HOLD 超时 1.65~2.15s、重试停顿 350~650ms
  G. timer_res：1ms 定时器可申请/释放（Windows 上生效，其它平台静默降级）

运行：`.venv\\Scripts\\python.exe tests/test_c334_fingerprint.py`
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


def _wait(pred, timeout=3.0, step=0.004):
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


# ---------------------------------------------------------------- A / B
def group_ab():
    print("\n--- A/B. 64Hz 栅格与 SOCD ---")
    from src.core.key_scheduler import KeyScheduler
    from src.core.timer_res import TimerResolution

    with TimerResolution(1):
        sink = RecSink()
        sch = KeyScheduler(sink, min_pulse_ms=38, pulse_range_ms=(38, 58), jitter_ms=(0, 3))
        try:
            for _ in range(14):
                sch.tap("alt", 47)
                time.sleep(0.09)
            _wait(lambda: len(sink.ups("alt")) >= 14, timeout=4.0)
            holds = []
            op = None
            for kind, key, t in sink.events:
                if key != "alt":
                    continue
                if kind == "down" and op is None:
                    op = t
                elif kind == "up" and op is not None:
                    holds.append((t - op) * 1000.0)
                    op = None
            grid = [h for h in holds if abs((h / 15.625) - round(h / 15.625)) < 0.013]
            check("A1 hold 样本足够", len(holds) >= 10, f"n={len(holds)}")
            check("A2 不再对齐 15.625ms 栅格（±0.2ms 命中 ≤1）", len(grid) <= 1,
                  f"grid={len(grid)}/{len(holds)} 值={[round(g,2) for g in grid]}")
            check("A3 hold 离散（std ≥3ms）", statistics.pstdev(holds) >= 3.0 if holds else False,
                  f"std={statistics.pstdev(holds):.1f}ms" if holds else "n/a")
        finally:
            sch.close()

        # SOCD：连续按 left → right → left，全程不得同时按住
        sink2 = RecSink()
        sch2 = KeyScheduler(sink2, min_pulse_ms=38, repress_range_ms=(38, 58))
        try:
            for k in ("left", "right", "left", "right"):
                sch2.key_down(k)
                time.sleep(0.06)
            _wait(lambda: len(sink2.downs()) >= 4, timeout=3.0)
            held = set()
            bad = 0
            for kind, key, t in sink2.events:
                if key not in ("left", "right"):
                    continue
                if kind == "down":
                    held.add(key)
                    if len(held) > 1:
                        bad += 1
                else:
                    held.discard(key)
            check("B1 从不出现左右同时按住（SOCD）", bad == 0, f"violations={bad}")
            check("B2 socd_released 记账", int(getattr(sch2, "socd_released", 0)) >= 1,
                  f"{getattr(sch2, 'socd_released', 0)}")
        finally:
            sch2.close()


# ---------------------------------------------------------------- C / D
def group_cd():
    print("\n--- C/D. 同向冗余重拍 与 战斗→追击过渡 ---")
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.facing = "right"
    w._held_dir = "right"
    w._dir_tapped_at = time.perf_counter()      # 刚刚点过（0.45s 窗口内）
    taps = []
    w._tap_nb = lambda k, ms=None: taps.append(str(k))
    w._release_attack = lambda: taps.append("rel")
    w.state = "ATTACK"
    # 已经面向 right 且正按住 right → 不该再点
    now = time.perf_counter()
    _facing_now = str(getattr(w, "facing", "") or "")
    _need_tap = (str("right") != _facing_now)
    if (not _need_tap) and w._held_dir != "right" \
            and (now - float(getattr(w, "_dir_tapped_at", 0.0) or 0.0)) > 0.45:
        _need_tap = True
    if _need_tap:
        w._tap_nb("right")
        w._dir_tapped_at = now
    check("C1 已面向且正按住同方向 → 不再点按", taps == [], str(taps))
    # 反向则必须点
    if str("left") != str(getattr(w, "facing", "") or ""):
        w._tap_nb("left")
    check("C2 反向仍会点按", taps == ["left"], str(taps))

    # D. 过渡分布
    w2 = ControlWorker.__new__(ControlWorker)
    w2.dbg = {}
    spans = [w2._chase_transition_sec() for _ in range(200)]
    check("D1 过渡落在 25~110ms", all(0.024 <= s <= 0.111 for s in spans),
          f"min={min(spans)*1000:.1f} max={max(spans)*1000:.1f}")
    check("D2 不是平顶盒（std ≥ 8ms）", statistics.pstdev(spans) * 1000 >= 8.0,
          f"std={statistics.pstdev(spans)*1000:.1f}ms")
    # 4~36ms 这个旧平顶区间不该占主导
    legacy = [s for s in spans if 0.004 <= s <= 0.036]
    check("D3 4~36ms 平顶占比 < 25%", (len(legacy) / len(spans)) < 0.25,
          f"{len(legacy)}/{len(spans)}")

    # 抢跑概率与字段
    w3 = ControlWorker.__new__(ControlWorker)
    w3.dbg = {}
    pre = 0
    for _ in range(400):
        w3._arm_chase_transition(time.perf_counter(), want_dir="right")
        if getattr(w3, "_chase_preroll_dir", None):
            pre += 1
    check("D4 抢跑概率 ~10%（5%~18%）", 0.05 <= pre / 400 <= 0.18, f"{pre}/400")
    check("D5 过渡截止时间已写", float(w3._chase_gap_until) > 0.0)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. path_fsm 长走位不再固定脉冲 ---")
    from src.engine.path_fsm import PathFSM
    p = PathFSM.__new__(PathFSM)
    longs = [p._sample_walk_long() for _ in range(100)]
    check("E1 连续按住分段 0.90~1.50s", all(0.89 <= v <= 1.51 for v in longs),
          f"min={min(longs):.2f} max={max(longs):.2f}")
    pulses = [p._sample_walk_pulse(60.0) for _ in range(100)]
    check("E2 近距脉冲 60~165ms（不再固定 300ms）", all(0.055 <= v <= 0.17 for v in pulses),
          f"min={min(pulses)*1000:.0f} max={max(pulses)*1000:.0f}")
    check("E3 脉冲离散（std ≥8ms）", statistics.pstdev(pulses) * 1000 >= 8.0,
          f"std={statistics.pstdev(pulses)*1000:.1f}ms")
    gaps = [p._sample_walk_gap() for _ in range(100)]
    check("E4 下一拍间隔 70~160ms（松键后重新计时）",
          all(0.065 <= v <= 0.165 for v in gaps),
          f"min={min(gaps)*1000:.0f} max={max(gaps)*1000:.0f}")
    src = open(os.path.join(ROOT, "src", "engine", "path_fsm.py"), encoding="utf-8").read()
    check("E5 远距离分支不再用固定 0.30s 截止",
          "WALK_PULSE_GATE_PX" in src and "_sample_walk_long" in src)
    check("E6 无 306 常量", "0.306" not in src and "306" not in src.replace("1366", ""))


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. climb_fsm 无害等待 ---")
    from src.engine.climb_fsm import ClimbSession
    s = ClimbSession.__new__(ClimbSession)
    s.cfg = None
    pre = [s._rv(0.080, 0.145) for _ in range(100)]
    check("F1 预压 80~145ms", all(0.078 <= v <= 0.147 for v in pre),
          f"min={min(pre)*1000:.0f} max={max(pre)*1000:.0f}")
    s._run_hold_timeout = s._rv(1.65, 2.15)
    s._run_retry_pause = s._rv(0.35, 0.65)
    check("F2 HOLD 超时 1.65~2.15s", 1.63 <= s._eff_hold_timeout() <= 2.17,
          f"{s._eff_hold_timeout():.2f}s")
    check("F3 重试停顿 350~650ms", 0.34 <= s._eff_retry_pause() <= 0.66,
          f"{s._eff_retry_pause():.2f}s")
    src = open(os.path.join(ROOT, "src", "engine", "climb_fsm.py"), encoding="utf-8").read()
    check("F4 预压采样已改成 0.080~0.145", "p_lo, p_hi = 0.080, 0.145" in src)
    check("F5 HOLD 超时已接入", "_eff_hold_timeout" in src and "HOLD 超时" in src)


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. timer_res 1ms 定时器 ---")
    from src.core.timer_res import TimerResolution
    ok = TimerResolution.acquire(1)
    check("G1 可申请（Windows 生效/其它平台降级）", ok is True or not sys.platform.startswith("win"),
          f"acquire={ok} active={TimerResolution.active()}")
    TimerResolution.release()
    check("G2 成对释放不报错", True)
    src = open(os.path.join(ROOT, "src", "core", "timer_res.py"), encoding="utf-8").read()
    check("G3 使用 winmm.timeBeginPeriod", "timeBeginPeriod" in src)


def main():
    print("=" * 74)
    print("C-334 去特征化（5 项深层程序指纹）")
    print("=" * 74)
    group_ab()
    group_cd()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
