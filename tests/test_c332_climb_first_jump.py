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
        hold = float(getattr(s, "_air_hold_sec", 0.0) or 0.0)
        # C-366：首跳偏差 >10px 改为真实起跳带方向微抛物线（85~140ms）
        check(f"A1 残差 {resid:.0f}px → 起跳带方向微抛物线 right（C-366）",
              key == "right", f"pending={key}")
        check(f"A2 残差 {resid:.0f}px → 微抛物线保持 85~140ms（不走 200ms 大斜跳）",
              0.085 <= hold <= 0.140 + 1e-9 and getattr(s, "_air_press_key", None) is None,
              f"hold={hold * 1000:.0f}ms press={getattr(s, '_air_press_key', None)}")

    for resid in (13.0, 20.0, 28.0, 35.0):
        s = make_session()
        now = time.perf_counter()
        prep_jump(s, now, vis=None, jd=None, wr=0.0)
        _force_live_resid(s, resid)
        s._grab_retry = 0
        s._tick_jump(now)
        key = s._pending_air_key
        hold = float(s._air_hold_sec or 0.0)
        check(f"A3 残差 {resid:.0f}px → 微抛物线 right（85~140ms）",
              key == "right" and 0.085 <= hold <= 0.140 + 1e-9,
              f"pending={key} hold={hold * 1000:.0f}ms")
        check(f"A3b 残差 {resid:.0f}px → 不触发 200ms 大斜跳", hold <= 0.140 + 1e-9,
              f"hold={hold * 1000:.0f}ms")

    # A3c 完全居中（≤10px）→ 仍然纯垂直
    s_c = make_session()
    now_c = time.perf_counter()
    prep_jump(s_c, now_c, vis=None, jd=None, wr=0.0)
    _force_live_resid(s_c, 3.0)
    s_c._grab_retry = 0
    s_c._tick_jump(now_c)
    check("A3c 残差 3px（≤10px）→ 纯垂直且不挂方向键",
          s_c._pending_air_key is None and getattr(s_c, "_air_press_key", None) is None,
          f"pending={s_c._pending_air_key} press={getattr(s_c, '_air_press_key', None)}")

    # A3d 左侧偏差 → 朝左微抛物线
    s_l = make_session()
    now_l = time.perf_counter()
    prep_jump(s_l, now_l, vis=None, jd=None, wr=0.0)
    _force_live_resid(s_l, -22.0)
    s_l._grab_retry = 0
    s_l._tick_jump(now_l)
    check("A3d 残差 -22px → 微抛物线 left（85~140ms）",
          s_l._pending_air_key == "left" and 0.085 <= float(s_l._air_hold_sec) <= 0.140 + 1e-9,
          f"pending={s_l._pending_air_key} hold={float(s_l._air_hold_sec) * 1000:.0f}ms")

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

    # A4 C-366：已抓空过（retry=1）且残差 20px → 走真实抛物线斜跳（_pending_air_key）
    s = make_session()
    now = time.perf_counter()
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    _force_live_resid(s, 20.0)
    s._grab_retry = 1
    s._tick_jump(now)
    check("A4 抓空后近距（retry=1, |残差|=20px）走真实抛物线斜跳 right",
          s._pending_air_key == "right" and getattr(s, "_air_press_key", None) is None
          and 0.08 <= float(s._air_hold_sec) <= 0.20 + 1e-9,
          f"pending={s._pending_air_key} hold={float(s._air_hold_sec) * 1000:.0f}ms")

    # A4b C-366：抓空后即使残差 8px，也绝不再原地纯垂直空跳，必须朝绳抛物线斜跳
    sb = make_session()
    prep_jump(sb, now, vis=None, jd=None, wr=0.0)
    _force_live_resid(sb, 8.0)
    sb._grab_retry = 1
    sb._tick_jump(now)
    check("A4b 抓空后残差 8px → 绝不原地纯垂直，改走真抛物线斜跳 right",
          sb._pending_air_key == "right" and getattr(sb, "_air_press_key", None) is None,
          f"pending={sb._pending_air_key} hold={float(sb._air_hold_sec) * 1000:.0f}ms")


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
    """C-355/C-359：用真实 `s.tick()` 主循环（显式时间，零 sleep）验证：
    首跳调度 `_air_press_key` 后，JUMP 不会在 85ms 提前切入 HOLD，而是真正在
    220~320ms 按下并按满 75~105ms 松开后才进 HOLD。
    """
    print("\n--- F. 真实 tick 循环验证补按与 HOLD 门禁（零 sleep）---")
    from unittest import mock

    s = make_session()
    now = 1000.0
    prep_jump(s, now, vis=None, jd=None, wr=0.0)
    _force_live_resid(s, 20.0)
    s._grab_retry = 0
    s.st.t_start = now - 1.0
    s.st.last_progress = now

    # 挂接事件带时间戳记录，验证真实 drv 按键序列
    timed_events = []
    orig_kd = s.rc.drv.key_down
    orig_ku = s.rc.drv.key_up
    cur_t = [now]

    def _kd(k):
        timed_events.append((round(cur_t[0] - now, 4), "down", str(k)))
        return orig_kd(k)

    def _ku(k):
        timed_events.append((round(cur_t[0] - now, 4), "up", str(k)))
        return orig_ku(k)

    s.rc.drv.key_down = _kd
    s.rc.drv.key_up = _ku

    phase_trace = []
    prehold = float(s._eff_prehold())
    # C-366：显式注入待触发的 _air_press_key，专项守护 C-355/C-361 的 HOLD 防提前切出门禁
    s._up_pressed = True
    s._jump_at = now + prehold
    s._pending_air_key = None
    s._air_press_key = "right"
    s._air_press_hold = 0.090
    s._air_press_at = now + prehold + 0.250
    sched_press_at = float(s._air_press_at)
    sched_hold = float(s._air_press_hold)
    with mock.patch("time.sleep", side_effect=AssertionError("禁止 time.sleep")):
        # 从 t=0 每 10ms 跑真实 tick(t) 直到进 HOLD（最多 0.85s）
        for step in range(85):
            t_cur = now + 0.010 * step
            cur_t[0] = t_cur
            s.tick(t_cur)
            phase_trace.append((round(t_cur - now, 3), s.st.phase))
            if s.st.phase == "HOLD":
                break

    air_delay = sched_press_at - (now + prehold)
    check("F1 已排补按 right：延迟 ∈ [220,320]ms 且保持 ∈ [75,105]ms",
          0.215 <= air_delay <= 0.325 and 0.073 <= sched_hold <= 0.107,
          f"delay={air_delay * 1000:.0f}ms hold={sched_hold * 1000:.0f}ms")

    # 在真实驱动事件中核对：jump 起跳与松开、补按 right 按下与松开、以及进 HOLD 时刻
    j_downs = [t for t, op, k in timed_events if op == "down" and k == "alt"]
    j_ups = [t for t, op, k in timed_events if op == "up" and k == "alt"]
    r_downs = [t for t, op, k in timed_events if op == "down" and k == "right"]
    # 过滤掉 _hold() 幂等 key_down 前同步发出的同刻 key_up，只看按下去之后的真正松键
    r_ups = [t for t, op, k in timed_events if op == "up" and k == "right" and r_downs and t > r_downs[0]]
    hold_ts = [t for t, ph in phase_trace if ph == "HOLD"]

    check("F2 跳键在 85ms 左右松开且无重复 key_up 刷包",
          len(j_downs) == 1 and len(j_ups) == 1 and 0.065 <= (j_ups[0] - j_downs[0]) <= 0.115,
          f"j_down={j_downs} j_up={j_ups}")
    check("F3 跳键松开后（~85ms）未提前切入 HOLD",
          bool(hold_ts) and bool(j_ups) and hold_ts[0] > j_ups[0] + 0.20,
          f"j_up={j_ups} hold_at={hold_ts}")
    check("F4 到 220~320ms 窗口时才真正按下 right，且保持满 75~105ms 才松开",
          len(r_downs) == 1 and len(r_ups) == 1
          and 0.215 <= (r_downs[0] - j_downs[0]) <= 0.335
          and 0.070 <= (r_ups[0] - r_downs[0]) <= 0.120,
          f"r_down={r_downs} r_up={r_ups} j_down={j_downs}")
    check("F5 松开补按横向键之后才进入 HOLD，且补按状态已清",
          bool(hold_ts) and bool(r_ups) and hold_ts[0] >= r_ups[0]
          and getattr(s, "_air_press_key", None) is None
          and getattr(s, "_air_key", None) is None,
          f"r_up={r_ups} hold_at={hold_ts}")


def group_g():
    """C-355：重抓近距两段式 + 211040000 40px 切片启用与头顶 ROI 端到端验证。"""
    print("\n--- G. retry>=1 近距两段式与 211040000 40px 切片启用 ---")
    import numpy as np
    from src.vision.masked_template import load_index, templates_for
    from src.engine.rope_sensor import RopeSensor, HeadRopeHit

    # G1 C-366: retry >= 1 近距重抓（+25px / -35px）走真实起跳带方向抛物线斜跳（先按方向再按跳键）
    for resid, exp_dir in ((25.0, "right"), (-35.0, "left")):
        s = make_session()
        now = 2000.0
        prep_jump(s, now, vis=None, jd=None, wr=0.0)
        _force_live_resid(s, resid)
        s._grab_retry = 1
        s.st.t_start = now - 1.0
        s.st.last_progress = now
        ev = []
        okd, oku = s.rc.drv.key_down, s.rc.drv.key_up
        cur_t = [now]
        s.rc.drv.key_down = lambda k, _f=okd, _ct=cur_t, _e=ev: (_e.append((round(_ct[0] - now, 4), "down", str(k))), _f(k))[-1]
        s.rc.drv.key_up = lambda k, _f=oku, _ct=cur_t, _e=ev: (_e.append((round(_ct[0] - now, 4), "up", str(k))), _f(k))[-1]
        for step in range(85):
            cur_t[0] = now + 0.010 * step
            s.tick(cur_t[0])
            if s.st.phase == "HOLD":
                break
        jd_idx = [i for i, (_t, op, k) in enumerate(ev) if op == "down" and k == "alt"]
        dd_idx = [i for i, (_t, op, k) in enumerate(ev) if op == "down" and k == exp_dir]
        dd_t = [ev[i][0] for i in dd_idx]
        du_t = [t for t, op, k in ev if op == "up" and k == exp_dir and dd_t and t > dd_t[0]]
        check(f"G1 retry=1 残差 {resid:+.0f}px → 真抛物线斜跳 {exp_dir}（先按方向再按跳键，保持 80~210ms 后进 HOLD）",
              s.st.phase == "HOLD" and len(jd_idx) == 1 and len(dd_idx) == 1 and len(du_t) == 1
              and dd_idx[0] < jd_idx[0]
              and 0.080 <= (du_t[0] - dd_t[0]) <= 0.215
              and any("起跳同时斜跳" in m for m in s.logs),
              f"phase={s.st.phase} dd_idx={dd_idx} jd_idx={jd_idx} hold={(du_t[0]-dd_t[0])*1000 if (du_t and dd_t) else -1:.0f}ms")

    # G2: 211040000 索引在 rope_id=None 及 rope_id=1..11 均稳定加载 shot_211040000_rope_40.png
    idx = load_index()
    m211 = (idx.get("maps") or {}).get("211040000") or {}
    tpls_none = templates_for(211040000, index=idx, limit=3, rope_id=None)
    tpls_11 = templates_for(211040000, index=idx, limit=3, rope_id="11")
    check("G2 maps['211040000'] 含 1..11 绑定且 limit=3 默认必载入 shot_211040000_rope_40.png",
          str((m211.get("ropes") or {}).get("11")) == "shot_211040000_rope_40"
          and any(os.path.basename(t.path) == "shot_211040000_rope_40.png" for t in tpls_none)
          and any(os.path.basename(t.path) == "shot_211040000_rope_40.png" for t in tpls_11),
          f"none={[os.path.basename(t.path) for t in tpls_none]}")

    # G3: 端到端头顶安全 ROI → rope_above=True 与主视口屏幕差
    shot_tpl = next(t for t in tpls_none if os.path.basename(t.path) == "shot_211040000_rope_40.png")
    for true_dx in (6, -8):
        frame = np.full((768, 1366, 3), 235, np.uint8)
        cx = 700 + true_dx
        x0 = cx - shot_tpl.w // 2
        if shot_tpl.alpha is not None:
            a = (shot_tpl.alpha.astype(np.float32) / 255.0)[..., None]
            roi = frame[490:490 + shot_tpl.h, x0:x0 + shot_tpl.w].astype(np.float32)
            fg = shot_tpl.image.astype(np.float32)
            frame[490:490 + shot_tpl.h, x0:x0 + shot_tpl.w] = np.clip(
                fg * a + roi * (1.0 - a), 0, 255
            ).astype(np.uint8)
        else:
            frame[490:490 + shot_tpl.h, x0:x0 + shot_tpl.w] = shot_tpl.image

        class _FakeRC:
            sensor = None
            world_fn = None
            jump_key = "alt"
            def _frame_anchor_rope(self, frame=None, use_prev=True):
                return frame, None, None

        rc = _FakeRC()
        sens = RopeSensor(rc, lambda: frame, hz=10.0, log=lambda *_: None,
                          map_id_fn=lambda: 211040000, rope_id_fn=lambda: "7")
        rc.sensor = sens
        sens._find_cols = lambda *a, **k: []
        rope_hit = sens._rope_near_anchor(frame, (700.0, 600.0))

        s_vis = make_session()
        s_vis.rc.sensor = sens
        s_vis.sensor = sens
        t_hit = time.perf_counter()
        sens.latest = (t_hit, (700.0, 600.0), rope_hit, (787.0, -216.0), [], sens.last_head)
        ra = s_vis._rope_above(t_hit, 700)
        vdx = s_vis._visual_dx((700.0, 600.0), rope_hit, (787.0, -216.0))
        check(f"G3 211040000 40px 头顶 ROI（真值 {true_dx:+d}px）→ rope_above=True 且屏幕差误差≤2px",
              isinstance(rope_hit, HeadRopeHit) and ra is True
              and vdx is not None and abs(vdx - true_dx) <= 2.0,
              f"hit={rope_hit} rope_above={ra} vdx={vdx}")


def main():
    print("=" * 74)
    print("C-332 爬绳首跳 / 停稳 / 扫绳闭环")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    group_d()
    group_f()
    group_g()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
