"""test_c332_climb_first_jump.py —— C-332：首跳不甩飞 / ALIGN 停稳 / 扫绳闭环

覆盖：
  A. ALIGN 已对齐 + 无视觉 + 现量残差被 16px 量化带成 13~28px → 首跳**纯垂直**，不挂方向键
  B. 抓空后离绳 > 45px → `_next_after_recede()` 回 WALK 走近，不再原地斜跳
  C. 扫绳闭环：反号/超界测量**不放大增益**；连续 2 次异常 → 增益重置 1.0
  D. ALIGN 停稳 220~280ms 随机 + 世界 X 连续 2 帧稳定才允许起跳

运行：`.venv\\Scripts\\python.exe tests/test_c332_climb_first_jump.py`
"""
from __future__ import annotations

import os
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


from test_c251_parabola_climb import make_session, prep_jump     # noqa: E402


def _force_live_resid(s, resid: float):
    """把现量世界残差固定成 `resid`（rope_world - eff_wx）。"""
    rope = float(s.st.rope_world_x)
    s._eff_wx = lambda wp=None, _r=rope, _d=resid: (_r - _d)


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 首跳：量化抖动不再甩飞 ---")
    for resid in (13.0, 20.0, 28.0):
        s = make_session()
        now = time.perf_counter()
        prep_jump(s, now, vis=None, jd=None, wr=0.0)      # ALIGN 已对齐（wr=0）
        _force_live_resid(s, resid)
        s._grab_retry = 0
        s._tick_jump(now)
        key = s._pending_air_key
        # C-352：起跳瞬间**不得**已挂方向键；改为"空中延迟补按"。
        press = getattr(s, "_air_press_key", None)
        hold = float(getattr(s, "_air_press_hold", 0.0) or 0.0)
        check(f"A1 残差 {resid:.0f}px → 起跳瞬间不挂方向键（C-352）",
              key is None, f"pending={key}")
        check(f"A2 残差 {resid:.0f}px → 已排'延迟补按 right 75~105ms'",
              press == "right" and 0.073 <= hold <= 0.107,
              f"press={press} hold={hold * 1000:.0f}ms")

    # A3 C-335：首跳从"强制纯垂直"升级为"**小跨度微抛物线**"
    #    16px 量化下纯垂直容错太窄（133037 日志频繁抓空），改为朝绳轴 75~105ms 小斜跳。
    for resid in (13.0, 20.0, 28.0, 35.0):
        s = make_session()
        now = time.perf_counter()
        prep_jump(s, now, vis=None, jd=None, wr=0.0)
        _force_live_resid(s, resid)
        s._grab_retry = 0
        s._tick_jump(now)
        key = s._pending_air_key
        hold = float(s._air_hold_sec or 0.0)
        _press = getattr(s, "_air_press_key", None)
        _hold = float(getattr(s, "_air_press_hold", 0.0) or 0.0)
        check(f"A3 残差 {resid:.0f}px → 延迟补按 right（起跳不挂方向键）",
              key is None and _press == "right" and 0.073 <= _hold <= 0.107,
              f"pending={key} press={_press} hold={_hold * 1000:.0f}ms")
        check(f"A3b 残差 {resid:.0f}px → 不触发 200ms 大斜跳", _hold < 0.12,
              f"hold={_hold * 1000:.0f}ms")

    # A3c 完全居中（≤6px）→ 仍然纯垂直
    s_c = make_session()
    now_c = time.perf_counter()
    prep_jump(s_c, now_c, vis=None, jd=None, wr=0.0)
    _force_live_resid(s_c, 3.0)
    s_c._grab_retry = 0
    s_c._tick_jump(now_c)
    check("A3c 残差 3px（≤12px）→ 纯垂直且不排补按",
          s_c._pending_air_key is None and getattr(s_c, "_air_press_key", None) is None,
          f"pending={s_c._pending_air_key} press={getattr(s_c, '_air_press_key', None)}")

    # A3d 左侧偏差 → 朝左微抛物线
    s_l = make_session()
    now_l = time.perf_counter()
    prep_jump(s_l, now_l, vis=None, jd=None, wr=0.0)
    _force_live_resid(s_l, -22.0)
    s_l._grab_retry = 0
    s_l._tick_jump(now_l)
    check("A3d 残差 -22px → 延迟补按 left",
          s_l._pending_air_key is None and getattr(s_l, "_air_press_key", None) == "left",
          f"pending={s_l._pending_air_key} press={getattr(s_l, '_air_press_key', None)}")

    # A3b 对照：ALIGN **没有**确认对齐（wr=40px）时，仍允许世界侧斜跳修正
    s2 = make_session()
    now2 = time.perf_counter()
    prep_jump(s2, now2, vis=None, jd=None, wr=40.0)
    _force_live_resid(s2, 40.0)
    s2._grab_retry = 0
    s2._tick_jump(now2)
    check("A3b ALIGN 未确认对齐时仍允许斜跳修正",
          s2._pending_air_key is not None or any("抛物线" in m for m in s2.logs),
          f"key={s2._pending_air_key}")

    # A4 已抓空过（retry>0）→ 仍允许斜跳扫绳
    s = make_session()
    now = time.perf_counter()
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    _force_live_resid(s, 20.0)
    s._grab_retry = 1
    s._tick_jump(now)
    check("A4 抓空后（retry>0）保留抛物线扫绳能力",
          s._pending_air_key in ("left", "right") or any("抛物线" in m for m in s.logs),
          f"key={s._pending_air_key}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 抓空后离绳太远 → 回 WALK ---")
    s = make_session(rope_world=787.0)
    now = time.perf_counter()
    s._grab_retry = 1
    s._scan_world_resid = 40.0           # 上一轮 40px → 本轮 60px：越扫越远
    _force_live_resid(s, -60.0)          # 离绳 60px > 45
    nxt = s._next_after_recede(now)
    check("B1 残差 60px → 回 WALK", nxt == "WALK", f"next={nxt}")
    check("B2 清掉了起跳残留",
          s._jump_screen_diff is None and s._jump_world_resid is None)
    check("B3 有明确日志",
          any("回 WALK 走近" in m for m in s.logs), str(s.logs[-1:]))

    s2 = make_session(rope_world=787.0)
    s2._grab_retry = 1
    s2._scan_world_resid = 40.0
    _force_live_resid(s2, -30.0)         # 30px（比上轮更近）→ 仍允许原地重抓
    nxt2 = s2._next_after_recede(now)
    check("B4 残差 30px → 允许原地重抓（不误回 WALK）", nxt2 != "WALK", f"next={nxt2}")

    # B5 C-335：**HOLD 抓空判定处**就要看残差（早于扫绳/原地斜跳）
    s3 = make_session(rope_world=787.0)
    now3 = time.perf_counter()
    s3.st.phase = "HOLD"
    s3.st.t_phase = now3 - 2.6          # 已过抓空判定期
    s3._grab_retry = 2                  # 已经抓空两次（被撞飞/卡住的典型形态）
    _force_live_resid(s3, 90.0)         # 被怪撞飞到 90px 外
    s3._world = lambda: (700.0, -216.0)
    s3._scan_allowed = lambda *a, **k: True
    s3._sense = lambda _n: (None, None, (700.0, -216.0))
    s3._grab_missed = lambda: False
    s3._tick_hold(now3)
    check("B5 HOLD 抓空 + 残差 90px → 直接回 WALK（不原地斜跳）",
          s3.st.phase == "WALK", f"phase={s3.st.phase}")
    # B7 C-353：**首次抓空（retry=0）** 但残差被撞飞突变 → 也直接回 WALK
    s4 = make_session(rope_world=787.0)
    now4 = time.perf_counter()
    s4.st.phase = "HOLD"
    s4.st.t_phase = now4 - 2.6
    s4._grab_retry = 0
    s4._jump_world_resid = 5.0          # 对齐时只有 5px
    _force_live_resid(s4, 80.0)         # 落地后被撞到 80px
    s4._world = lambda: (700.0, -216.0)
    s4._scan_allowed = lambda *a, **k: True
    s4._sense = lambda _n: (None, None, (700.0, -216.0))
    s4._grab_missed = lambda: False
    s4._tick_hold(now4)
    check("B7 首次抓空 + 残差突变 5→80px → 直接回 WALK（不在远处跳）",
          s4.st.phase == "WALK", f"phase={s4.st.phase}")

    check("B6 日志写明前置回退",
          any("跳过原地斜跳" in m for m in s3.logs), str(s3.logs[-1:]))


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 扫绳闭环：反号/超界不放大增益 ---")
    s = make_session(rope_world=787.0)
    now = time.perf_counter()
    s._scan_expect_px = 30.0             # 期望 +30（朝右）
    s._scan_start_wx = 700.0
    s._world = lambda: (680.0, -216.0)   # 实测 -20（反号）
    s._eff_wx = lambda wp=None: 680.0
    s._scan_gain = 1.0
    s._recede_measure_gain(now)
    check("C1 反号测量不改增益（不放大到 2.5）", abs(float(s._scan_gain) - 1.0) < 1e-6,
          f"gain={s._scan_gain}")
    check("C2 日志写明「不采信」",
          any("不采信" in m for m in s.logs), str(s.logs[-1:]))

    # 连续第二次异常 → 增益重置为 1.0
    s._scan_gain = 1.6
    s._recede_measure_gain(now)
    check("C3 连续 2 次异常 → 增益重置 1.00", abs(float(s._scan_gain) - 1.0) < 1e-6,
          f"gain={s._scan_gain}")

    # 超界（实测 4× 期望）同样不采信
    s2 = make_session(rope_world=787.0)
    s2._scan_expect_px = 10.0
    s2._scan_start_wx = 700.0
    s2._world = lambda: (745.0, -216.0)
    s2._eff_wx = lambda wp=None: 745.0
    s2._scan_gain = 1.0
    s2._recede_measure_gain(now)
    check("C4 实测 4× 期望 → 也不采信", abs(float(s2._scan_gain) - 1.0) < 1e-6,
          f"gain={s2._scan_gain}")

    # 正常测量仍要更新（不能因噎废食）
    s3 = make_session(rope_world=787.0)
    s3._scan_expect_px = 30.0
    s3._scan_start_wx = 700.0
    s3._world = lambda: (722.0, -216.0)
    s3._eff_wx = lambda wp=None: 722.0
    s3._scan_gain = 1.0
    s3._recede_measure_gain(now)
    check("C5 正常测量仍更新增益（0.73 左右）",
          0.5 < float(s3._scan_gain) < 1.0, f"gain={s3._scan_gain:.2f}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. ALIGN 停稳与稳定门控 ---")
    s = make_session(rope_world=787.0)
    samples = [s._align_settle_sec() for _ in range(60)]
    check("D1 停稳时长 220~280ms", all(0.21 <= x <= 0.29 for x in samples),
          f"min={min(samples) * 1000:.0f} max={max(samples) * 1000:.0f}")
    check("D2 停稳是随机分布（std ≥ 8ms）",
          (max(samples) - min(samples)) >= 0.008,
          f"span={(max(samples) - min(samples)) * 1000:.1f}ms")

    s2 = make_session(rope_world=787.0)
    s2._align_wx_prev = None
    s2._align_stable_n = 0
    ok1 = s2._align_wx_stable(1.0, 700.0)
    ok2 = s2._align_wx_stable(1.02, 700.5)
    ok3 = s2._align_wx_stable(1.04, 705.0)      # 漂移 4.5px → 重置
    check("D3 世界 X 连续 2 帧不动才算稳定", ok1 is False and ok2 is True, f"{ok1},{ok2}")
    check("D4 一帧漂移就重置", ok3 is False and int(s2._align_stable_n) == 0,
          f"n={s2._align_stable_n}")
    check("D5 扫绳采样预热 180~240ms",
          all(0.17 <= s._scan_measure_delay_sec() <= 0.25 for _ in range(40)))


def group_f():
    """C-355/C-359：用**显式时间戳**验证 —— 补按触发前 JUMP 不得切 HOLD。

    不依赖墙钟（满负载下也稳定）：全部用传入的 `now` 推进。
    """
    print("\n--- F. 补按窗口内不得切 HOLD（显式时间）---")
    s = make_session()
    now = time.perf_counter()
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    _force_live_resid(s, 20.0)
    s._grab_retry = 0
    s._tick_jump(now)
    press_at = float(getattr(s, "_air_press_at", 0.0))
    hold = float(getattr(s, "_air_press_hold", 0.0))
    check("F1 已排补按 right 且延迟 >=200ms",
          getattr(s, "_air_press_key", None) == "right" and (press_at - now) >= 0.20
          and 0.073 <= hold <= 0.107,
          f"key={getattr(s, '_air_press_key', None)} delay={(press_at - now) * 1000:.0f}ms "
          f"hold={hold * 1000:.0f}ms")

    # ① 补按触发前（每 20ms 一拍，直到 press_at-10ms）：相位必须一直是 JUMP
    early_bad = []
    k = 1
    while True:
        t_cur = now + 0.02 * k
        if t_cur >= press_at - 0.01:
            break
        s._tick_jump(t_cur)
        if s.st.phase != "JUMP":
            early_bad.append((round(t_cur - now, 3), s.st.phase))
            break
        k += 1
    check("F2 补按前一直是 JUMP（不提前切 HOLD）", not early_bad, str(early_bad[:2]))

    # ② 到点触发：按键被记录，且 release 时间 = now + hold
    s._tick_jump(press_at + 0.005)
    pressed = getattr(s, "_air_key", None)
    rel = float(getattr(s, "_air_release_at", 0.0))
    check("F3 到点补按真的按下了", pressed == "right", f"air_key={pressed}")
    check("F4 补按保持时长 >=70ms",
          (rel - (press_at + 0.005)) >= 0.07, f"{(rel - press_at) * 1000:.0f}ms")

    # ③ 仍在保持窗内：不得切 HOLD
    s._tick_jump(rel - 0.01)
    check("F5 补按保持期内仍是 JUMP", s.st.phase == "JUMP", f"phase={s.st.phase}")

    # ④ 松手之后：才允许进 HOLD
    s._tick_jump(rel + 0.02)
    check("F6 松手后才进 HOLD", s.st.phase == "HOLD", f"phase={s.st.phase}")
    check("F7 进 HOLD 后补按状态已清",
          getattr(s, "_air_press_key", None) is None,
          f"key={getattr(s, '_air_press_key', None)}")


def main():
    print("=" * 74)
    print("C-332 爬绳首跳 / 停稳 / 扫绳闭环")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    group_d()
    group_f()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
