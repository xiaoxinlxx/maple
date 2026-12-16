"""test_c354_recover_direction.py —— C-354：反向狂奔 / 空中补按残留 / 头顶 ROI 检绳

覆盖：
  A. KeyScheduler：挂起移动键后 cancel_moves → 反方向键不会被旧方向"抢按"，不反向狂奔
  B. ClimbSession：切相位（_goto）后 `_air_press_key/_at/_hold/_release_at` 全部清零
  C. 211040000：头顶安全 ROI 内用 40px 实拍切片能稳定检出（score≥0.70），且 ROI 外的杆子不命中
  D. `_rope_above` 优先消费传感器头顶命中（score 达标 → True）

运行：`.venv\\Scripts\\python.exe tests/test_c354_recover_direction.py`
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import numpy as np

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


def _wait(pred, timeout=2.0, step=0.004):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. RECOVER 切向不反向狂奔 ---")
    from src.core.key_scheduler import KeyScheduler

    sink = RecSink()
    sch = KeyScheduler(sink, min_pulse_ms=38, pulse_range_ms=(38, 58),
                       repress_range_ms=(38, 58), stagger_ms=(5, 22))
    try:
        # 模拟：向左走（按 left），调度器里还有排队中的 left（补按/重按）
        sch.key_down("left")
        _wait(lambda: len(sink.downs("left")) == 1)
        sch.key_up("left")
        sch.key_down("left")                 # 排队（受最小重按间隔推迟）
        n_cancel = sch.cancel_moves()
        sch.key_down("right")                # RECOVER/爬绳开始朝右
        time.sleep(0.25)
        left_downs = sink.downs("left")
        right_downs = sink.downs("right")
        check("A1 cancel_moves 取消了挂起的 left", n_cancel >= 1, f"n={n_cancel}")
        check("A2 left 只按下过 1 次（挂起那次被丢弃）", len(left_downs) == 1,
              f"left_downs={len(left_downs)}")
        check("A3 right 正常按下（没被 SOCD 吞掉）", len(right_downs) == 1,
              f"right_downs={len(right_downs)}")
        # 关键：right 之后不得再出现 left down（否则就是反向狂奔）
        if right_downs and left_downs:
            bad = [d for d in left_downs if d[2] > right_downs[0][2]]
            check("A4 right 之后没有 left down（不反向狂奔）", not bad, str(bad[:2]))
    finally:
        sch.close()


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 切相位清零空中补按 ---")
    from test_c251_parabola_climb import make_session
    s = make_session()
    s._air_press_key = "right"
    s._air_press_at = time.perf_counter() + 0.3
    s._air_press_hold = 0.09
    s._air_release_at = time.perf_counter() + 0.4
    s._air_key = "right"
    for ph in ("WALK", "ALIGN", "JUMP", "HOLD"):
        s._air_press_key = "left" if ph == "WALK" else None
        s._air_press_at = 123.0
        s._goto(ph, time.perf_counter())
        ok = (getattr(s, "_air_press_key", None) is None
              and float(getattr(s, "_air_press_at", 0)) == 0.0
              and float(getattr(s, "_air_press_hold", 0)) == 0.0
              and float(getattr(s, "_air_release_at", 0)) == 0.0)
        check(f"B {ph} 切相位后补按状态清零", ok,
              f"key={getattr(s, '_air_press_key', None)} at={getattr(s, '_air_press_at', None)}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 211040000 头顶 ROI 检绳 ---")
    from src.vision.masked_template import (load_template_png, match_head_roi,
                                            templates_for, head_safe_roi)
    tpls = templates_for(211040000)
    names = [os.path.basename(t.path) for t in tpls]
    check("C1 运行期能加载到 211040000 实拍切片",
          any("shot_211040000_rope_40" in n for n in names), str(names))

    t = load_template_png(os.path.join(ROOT, "assets", "templates", "ropes", "imgs",
                                       "shot_211040000_rope_40.png"))
    if t is None:
        check("C2 切片文件存在", False, "缺失")
        return
    feet = (700.0, 600.0)
    f = np.full((768, 1366, 3), 235, np.uint8)
    th, tw = t.image.shape[:2]
    x, y = 690, 490
    a = (t.alpha.astype(np.float32) / 255.0)[:, :, None]
    roi = f[y:y + th, x:x + tw].astype(np.float32)
    f[y:y + th, x:x + tw] = (t.image.astype(np.float32) * a + roi * (1 - a)).astype(np.uint8)
    hit = match_head_roi(f, tpls, feet, expected_x=700, threshold=0.0)
    check("C2 头顶 ROI 命中（score≥0.70）", hit is not None and hit[0] >= 0.70,
          f"score={None if hit is None else round(hit[0], 3)}")
    check("C3 ΔX 误差 ≤2px", hit is not None and abs(hit[2] - (x + tw // 2 - feet[0])) <= 2.0,
          f"ΔX={None if hit is None else round(hit[2], 1)}")

    # ROI 外的远处杆子（x=150）不应命中
    f2 = np.full((768, 1366, 3), 235, np.uint8)
    x2 = 150
    roi2 = f2[y:y + th, x2:x2 + tw].astype(np.float32)
    f2[y:y + th, x2:x2 + tw] = (t.image.astype(np.float32) * a + roi2 * (1 - a)).astype(np.uint8)
    hit2 = match_head_roi(f2, tpls, feet, expected_x=700, threshold=0.70)
    check("C4 ROI 外 x=150 的杆子不再被误认", hit2 is None,
          f"hit={None if hit2 is None else (round(hit2[0], 3), round(hit2[1]))}")

    x0, x1, y0, y1 = head_safe_roi(*feet)
    check("C5 ROI 严格限定 [feet±85]×[feet-170,-50]",
          (x0, x1, y0, y1) == (615, 785, 430, 550), f"{(x0, x1, y0, y1)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. _rope_above 优先视觉命中 ---")
    from test_c251_parabola_climb import make_session
    s = make_session()

    class _Sens:
        HEAD_SCORE_OK = 0.70
        last_head = (0.80, 3.0, time.perf_counter())

    s.rc.sensor = _Sens()
    got = s._rope_above(time.perf_counter(), expect_x=700)
    check("D1 传感器 score=0.80 → rope_above=True", got is True, f"{got}")

    class _Sens2(_Sens):
        last_head = (0.40, 3.0, time.perf_counter())

    s.rc.sensor = _Sens2()
    got2 = s._sensor_head_ok(time.perf_counter())
    check("D2 低分 → 返回 False（走降级兜底）", got2 is False, f"{got2}")

    class _Sens3(_Sens):
        last_head = (0.90, 1.0, time.perf_counter() - 5.0)   # 过期

    s.rc.sensor = _Sens3()
    check("D3 过期命中不算", s._sensor_head_ok(time.perf_counter()) is None)


def main():
    print("=" * 74)
    print("C-354 RECOVER 反向 / 空中补按残留 / 头顶 ROI")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
