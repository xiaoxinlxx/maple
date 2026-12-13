"""test_c337_rope_sensor_anchor.py —— C-337：爬绳视觉对齐失效修复

覆盖：
  A. RopeSensor 复用 VisionWorker 的 `player_anchor`（CV 铭牌失败时也不失明）
     A1 快照新鲜 → anchor 来自快照；A2 快照过期 → 回退 CV；A3 统计计数
  B. 控制环不触发同步抓帧（`ClimbSession._sense()` 只读 sensor.latest）
  C. 雪地背景绳索识别兜底（纵向边缘投影，< 12ms）
  D. 首跳打通视觉：|屏幕差| ≤ 8px 纯垂直；> 8px 按视觉方向微抛物线

运行：`.venv\\Scripts\\python.exe tests/test_c337_rope_sensor_anchor.py`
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


class Snap:
    def __init__(self, anchor, ts=None):
        self.player_anchor = anchor
        self.ts = time.perf_counter() if ts is None else ts


class FakeRC:
    """CV 铭牌全程失败（模拟雪地/滚动视口下 anchor=None）。"""

    def __init__(self):
        self.cv_calls = 0
        self.world_fn = None
        self.frame_fn = lambda: np.zeros((768, 1366, 3), np.uint8)

    def _frame_anchor_rope(self, frame=None, use_prev=True):
        self.cv_calls += 1
        return frame, None, None


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. RopeSensor 复用 VisionWorker 锚点 ---")
    from src.engine.rope_sensor import RopeSensor

    rc = FakeRC()
    fresh = Snap((700.0, 300.0))
    sens = RopeSensor(rc, rc.frame_fn, hz=10.0, log=lambda *a, **k: None,
                      snapshot_fn=lambda: fresh)
    sens.start()
    time.sleep(0.35)
    sens.stop()
    latest = sens.latest
    check("A1 快照新鲜 → anchor 来自视觉快照",
          latest is not None and latest[1] == (700.0, 300.0),
          f"anchor={None if latest is None else latest[1]}")
    check("A2 复用到就不再跑 CV 铭牌", rc.cv_calls == 0, f"cv_calls={rc.cv_calls}")
    check("A3 统计计数正确", sens.hits_from_snapshot >= 1 and sens.hits_from_cv == 0,
          f"snap={sens.hits_from_snapshot} cv={sens.hits_from_cv}")
    check("A4 stats 显示锚点来源", "锚点来源=快照" in sens.stats(), sens.stats()[:60])

    # 快照过期 → 回退 CV
    rc2 = FakeRC()
    stale = Snap((700.0, 300.0), ts=time.perf_counter() - 5.0)
    sens2 = RopeSensor(rc2, rc2.frame_fn, hz=10.0, log=lambda *a, **k: None,
                       snapshot_fn=lambda: stale)
    sens2.start()
    time.sleep(0.35)
    sens2.stop()
    check("A5 快照过期 → 回退 CV 铭牌", rc2.cv_calls >= 1, f"cv_calls={rc2.cv_calls}")
    check("A6 没有快照可用时 anchor 仍为 None（诚实上报）",
          sens2.latest is not None and sens2.latest[1] is None,
          f"anchor={None if sens2.latest is None else sens2.latest[1]}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 控制环不触发同步抓帧 ---")
    src = open(os.path.join(ROOT, "src", "engine", "rope_sensor.py"), encoding="utf-8").read()
    # 只查**代码**（模块 docstring 里本来就写着"不自己抓屏"，不算违规）
    _code = src.split('"""', 2)[-1]
    check("B1 sensor 自己不抓屏（代码里无 capture_frame）",
          "capture_frame" not in _code, "found capture_frame in code")
    body = src.split("def run(self):")[1].split("def stats(")[0]
    check("B2 run() 里没有 time.sleep 之外的阻塞调用（无 cap.）", "cap." not in body)
    csrc = open(os.path.join(ROOT, "src", "engine", "climb_fsm.py"), encoding="utf-8").read()
    sense = csrc.split("def _sense(self, now")[1].split("def ")[0]
    check("B3 `_sense` 只读 sensor.latest，不同步抓帧",
          "latest" in sense and "capture_frame" not in sense)
    gsrc = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    # C-338：必须取自 VisionWorker.snapshot（ControlWorker 自己没这个属性）
    check("B4 grind_bot 用 self.vision.snapshot 接给 sensor",
          'getattr(getattr(self, "vision", None), "snapshot", None)' in gsrc
          and "snapshot_fn=_snap_fn" in gsrc
          and "snapshot_fn=self.snapshot" not in gsrc)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 雪地背景绳索识别兜底 ---")
    from src.vision.rope_vision import find_rope_columns
    f = np.full((768, 1366, 3), 235, np.uint8)      # 亮白"雪地"
    f[60:600, 690:712] = (60, 70, 90)               # 深色竖绳（颜色掩码抓不到）
    t0 = time.perf_counter()
    cols = find_rope_columns(f, y1=40, y2=600)
    cost = (time.perf_counter() - t0) * 1000.0
    check("C1 雪地背景仍能检出绳索列", len(cols) >= 1,
          f"cols={[(c.x, c.top_y) for c in cols[:2]]}")
    check("C2 检出位置贴着真实绳位（±20px）",
          any(abs(c.x - 701) <= 20 for c in cols), f"xs={[c.x for c in cols[:3]]}")
    check("C3 单次耗时 <12ms", cost < 12.0, f"{cost:.2f}ms")

    # expect_x 局部搜索更快
    t0 = time.perf_counter()
    find_rope_columns(f, y1=40, y2=600, expect_x=700)
    cost2 = (time.perf_counter() - t0) * 1000.0
    check("C4 expect_x 局部搜索 <12ms", cost2 < 12.0, f"{cost2:.2f}ms")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 首跳打通视觉 ---")
    from test_c251_parabola_climb import make_session, prep_jump

    def run(vis, resid=0.0):
        s = make_session()
        now = time.perf_counter()
        prep_jump(s, now, vis=vis, jd=vis, wr=0.0)
        if resid:
            rope = float(s.st.rope_world_x)
            s._eff_wx = lambda wp=None, _r=rope, _d=resid: (_r - _d)
        s._grab_retry = 0
        s._tick_jump(now)
        return s

    s1 = run(5.0)
    check("D1 屏幕差 +5px（≤8）→ 纯垂直", s1._pending_air_key is None,
          f"key={s1._pending_air_key}")
    s2 = run(25.0)
    _p2 = getattr(s2, "_air_press_key", None)
    _h2 = float(getattr(s2, "_air_press_hold", 0.0) or 0.0)
    check("D2 屏幕差 +25px → 延迟补按 right（起跳不挂方向键）",
          s2._pending_air_key is None and _p2 == "right" and 0.073 <= _h2 <= 0.107,
          f"pending={s2._pending_air_key} press={_p2} hold={_h2 * 1000:.0f}ms")
    s3 = run(-22.0)
    check("D3 屏幕差 -22px → 延迟补按 left",
          s3._pending_air_key is None and getattr(s3, "_air_press_key", None) == "left",
          f"pending={s3._pending_air_key} press={getattr(s3, '_air_press_key', None)}")
    check("D4 视觉路径也不触发 200ms 大斜跳", _h2 < 0.12, f"{_h2 * 1000:.0f}ms")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. _ensure_rope_sensor 实例化（C-338）---")
    from test_c321_map_switch_scheduler import _make_worker

    cw, _drv = _make_worker(mode="map")
    cw._focus_if_needed = lambda: None

    # 视觉桩：有 latest_frame / snapshot（VisionWorker 的形状），但 ControlWorker 自己没有 snapshot
    class _VisionStub:
        def __init__(self):
            self.calls = 0

        def latest_frame(self):
            return None

        def latest_frame_age(self):
            return 0.0

        def snapshot(self):
            self.calls += 1
            return Snap((640.0, 280.0))

    vis = _VisionStub()
    cw.vision = vis
    cw._world_fn = lambda: (100.0, 200.0)
    check("E0 ControlWorker 本身没有 snapshot（重现 C-337 的误用条件）",
          not hasattr(cw, "snapshot"), "has snapshot")

    class _RC:
        sensor = None
        jump_key = "alt"
        sensor = None

    rc = _RC()
    sens = cw._ensure_rope_sensor(rc)
    check("E1 成功创建 sensor（不再因 AttributeError 回退）", sens is not None, str(sens))
    check("E2 sensor 挂到了 rc.sensor", getattr(rc, "sensor", None) is sens)
    _fn = getattr(sens, "snapshot_fn", None)
    check("E3 快照回调确实是 VisionWorker.snapshot",
          _fn is not None and getattr(_fn, "__self__", None) is vis
          and getattr(_fn, "__func__", None) is type(vis).snapshot,
          f"fn={_fn}")
    # 回调能用：取一次快照
    snap = sens.snapshot_fn()
    check("E4 回调返回带 player_anchor 的快照", snap is not None and snap.player_anchor == (640.0, 280.0),
          f"{None if snap is None else snap.player_anchor}")
    check("E5 没有走'回退同步感知'日志",
          not any("回退同步感知" in str(m) for m in getattr(cw, "_log_buf", []) or []))

    # 复用：再次调用应返回同一个活着的 sensor
    sens2 = cw._ensure_rope_sensor(rc)
    sens.stop()
    check("E6 已存在且存活时复用同一实例", sens2 is sens, f"{sens2 is sens}")

    # 视觉对象没有 snapshot → 退回 None（但 sensor 仍能建，只是走 CV）
    cw2, _ = _make_worker(mode="map")
    cw2.vision = type("V", (), {"latest_frame": lambda self: None,
                                "latest_frame_age": lambda self: 0.0})()
    cw2._world_fn = lambda: None
    rc2 = _RC()
    sens3 = cw2._ensure_rope_sensor(rc2)
    check("E7 视觉无 snapshot 时仍能建 sensor（snapshot_fn=None）",
          sens3 is not None and getattr(sens3, "snapshot_fn", "x") is None,
          f"fn={getattr(sens3, 'snapshot_fn', 'missing')}")
    if sens3 is not None:
        sens3.stop()


def main():
    print("=" * 74)
    print("C-337 爬绳视觉对齐（anchor / rope_above / 首跳）")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
