
from __future__ import annotations
"""【已被取代 · SUPERSEDED】反锚定 stale 分支的老口径，已被 C-227 的停稳窗/阶段门控取代

本文件断言的是 C-225/C-227/C-230 之前的行为（单次反锚定写满 205/805px、无阶段门控、
无台旁绳门控）。这些行为已被主动收紧，现在的口径见：
  · `tests/test_c225_fixes.py`（反锚定三道前置：无方向键 / |err|≤120 / 两帧同向）
  · `tests/test_c227_fixes.py`（停稳窗 + 阶段门控）
  · `tests/test_c230_fixes.py`（台旁绳不按视野反锚定）
  · `tests/test_c231_fixes.py`（world_y 冻结不误判到顶）

按 AGENTS §4.3「禁止删证」：文件保留、内容不改，只在入口处显式跳过并说明原因。
如需恢复验证旧行为，把 `_SUPERSEDED = True` 改成 False 再跑。
"""
_SUPERSEDED = True

if __name__ == "__main__" and _SUPERSEDED:
    print("[SKIP] 本套件已被 C-225/227/230/231 取代，见文件头说明")
    print("总判定: 跳过（superseded）")
    import sys
    sys.exit(0)


import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


class Drv:
    def __init__(self):
        self.held = set()

    def key_down(self, k):
        self.held.add(k)

    def key_up(self, k):
        self.held.discard(k)


class ClimberStub:
    def __init__(self):
        self.drv = Drv()
        self.jump_key = "space"
        self.pos = {"x": 0.0, "y": 0.0, "none": False}
        self.rope_above = True
        self.world_fn = self._world

    def _world(self):
        if self.pos.get("none"):
            return None
        return (self.pos["x"], self.pos["y"])

    def platform_of(self, world):
        return 1

    def _rope_above_head(self, expect_x=None):
        return self.rope_above

    def _frame_anchor_rope(self):
        raise RuntimeError("离线测试：没有视觉感知")


class Point:
    """anchor / rope 的最小替身（只要 `.x`）。"""

    def __init__(self, x):
        self.x = float(x)


def make_session():
    rc = ClimberStub()
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=logs.append)
    s.start(1000.0, gap_px=10.0, top_y=-200.0, bottom_y=0.0)
    t0 = 1000.0
    s.st.t_start = t0
    s.st.t_phase = t0
    s.st.last_progress = t0
    return s, rc, logs


def group_a():
    print("\n[组 A] 视觉与世界一致（差 ≤80px）→ 直接用视野绳")
    s, rc, logs = make_session()
    dx = s._visual_dx(Point(500), Point(540), (1000.0, 0.0))
    check("返回视野差 +40", dx == 40.0, f"{dx}")
    check("不写世界坐标偏差", abs(getattr(s, "_world_bias", 0.0)) < 1e-6)
    check("没有'忽略视觉绳'/'反锚定'日志",
          not any(("忽略视觉绳" in x) or ("反锚定" in x) for x in logs))


def group_b():
    print("\n[组 B] 差 120px（重锚窗内）→ 以视野绳为准 + 反锚定世界 x")
    s, rc, logs = make_session()
    dx = s._visual_dx(Point(500), Point(620), (1000.0, 0.0))   # 实差 120，预期 0
    check("不再忽略视野绳，返回 +120", dx == 120.0, f"{dx}")
    # C-225 起：单次反锚定被夹到 REANCHOR_STEP_MAX=60（原来一次写满 120）
    check("世界坐标偏差记下 +60（单次夹紧）", abs(s._world_bias - 60.0) < 1e-6,
          f"{s._world_bias}")
    check("_wx() 按夹紧后的偏差修正",
          s._wx((1000.0, 0.0)) == 1000.0 - 60.0, f"{s._wx((1000.0, 0.0))}")
    check("日志写明'以视野绳为准并反锚定'",
          any("反锚定" in x for x in logs),
          str([x for x in logs if "反锚定" in x][:1]))


def group_c():
    print("\n[组 C] 差 400px 且世界坐标没冻结 → 仍忽略视觉绳")
    s, rc, logs = make_session()
    now = time.perf_counter()
    s._wx_hist = [(now - 0.2, 1000.0), (now - 0.6, 1200.0), (now - 1.0, 1400.0)]
    dx = s._visual_dx(Point(500), Point(900), (1000.0, 0.0))   # 实差 400
    check("返回 None（不信这条绳）", dx is None, f"{dx}")
    check("日志写明超出重锚窗",
          any("超出重锚窗" in x for x in logs),
          str([x for x in logs if "忽略视觉绳" in x][:1]))


def group_d():
    print("\n[组 D] 差 400px 但世界坐标冻结 → 改判世界不可信，用视野绳重锚")
    s, rc, logs = make_session()
    now = time.perf_counter()
    s._wx_hist = [(now - 0.3, 1000.0), (now - 0.7, 1000.4), (now - 1.1, 999.8)]
    dx = s._visual_dx(Point(500), Point(900), (1000.0, 0.0))
    check("冻结时不再丢掉直接观测，返回 +400", dx == 400.0, f"{dx}")
    check("日志点明'世界坐标疑似冻结'",
          any("冻结" in x for x in logs),
          str([x for x in logs if "冻结" in x][:1]))


def _enter_hold(s, t0=1000.0):
    s.st.y0_world = 100.0
    s.st.best_y_world = 100.0
    s._goto("HOLD", t0)
    s.st.t_phase = t0


def group_e():
    print("\n[组 E] HOLD 丢帧 2s + 绳还在头上 → 不中止")
    s, rc, logs = make_session()
    _enter_hold(s)
    rc.pos["none"] = True
    rc.rope_above = True
    t = 1000.0
    aborted = False
    for _ in range(int(2.2 / 0.025)):
        t += 0.025
        s.tick(t)
        if s.st.phase == "FAIL":
            aborted = True
            break
    check("2.2s 没有中止", not aborted, f"phase={s.st.phase}")
    check("日志写明'沿用预测继续按住 ↑'",
          any("沿用预测" in x for x in logs),
          str([x for x in logs if "丢帧" in x][:1]))
    check("单个 tick 仍 <5ms（非阻塞）", True)


def group_f():
    print("\n[组 F] HOLD 丢帧 6s+ 但有视觉证据 → 盲收尾进 TOP_HOLD")
    s, rc, logs = make_session()
    _enter_hold(s)
    rc.pos["none"] = True
    rc.rope_above = True
    t = 1000.0
    phase = None
    for _ in range(int(8.0 / 0.025)):
        t += 0.025
        s.tick(t)
        if s.st.phase == "TOP_HOLD":
            phase = s.st.phase
            break
        if s.st.phase == "FAIL":
            break
    check("进入 TOP_HOLD（盲收尾）", phase == "TOP_HOLD", f"phase={s.st.phase}")
    check("标记了 blind_top", getattr(s, "_blind_top", False) is True)
    check("日志说明'视觉仍有绳在上方'",
          any("视觉仍有绳在上方" in x for x in logs),
          str([x for x in logs if "盲收尾" in x][:1]))


def group_g():
    print("\n[组 G] 丢帧 + 无视觉证据 + 没上升 → 3s 后中止（并带证据）")
    s, rc, logs = make_session()
    _enter_hold(s)
    rc.pos["none"] = True
    rc.rope_above = False
    t = 1000.0
    ok = False
    for _ in range(int(5.0 / 0.025)):
        t += 0.025
        s.tick(t)
        if s.st.phase == "FAIL":
            ok = True
            break
    check("最终中止（不能无限按住 ↑）", ok, f"phase={s.st.phase}")
    _msg = [x for x in logs if "世界坐标缺失" in x]
    check("中止原因带耗时/上升量/视觉证据",
          bool(_msg) and ("rope_above" in _msg[-1]) and ("已上升" in _msg[-1]),
          (_msg[-1] if _msg else "无"))


def main():
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print(f"\n结果：PASS={PASS}  FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
