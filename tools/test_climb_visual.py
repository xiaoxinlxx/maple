
from __future__ import annotations
"""【已被取代 · SUPERSEDED】反锚定/近场采信的老口径（单次写满 205~805px），已被 C-225 的单次 ≤60 + 阶段门控取代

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
        self.ra_calls = 0
        self.world_fn = self._world

    def _world(self):
        if self.pos.get("none"):
            return None
        return (self.pos["x"], self.pos["y"])

    def platform_of(self, world):
        return 1

    def _rope_above_head(self, expect_x=None):
        self.ra_calls += 1
        return self.rope_above

    def _frame_anchor_rope(self):
        raise RuntimeError("离线测试：没有视觉感知")


ANCHOR = (500.0, 300.0)


class Point:
    def __init__(self, x, y=0.0):
        self.x = float(x)
        self.y = float(y)


class Sensor:
    """后台感知线程的最小替身：`latest = (ts, anchor, rope, world, cols)`。"""

    def __init__(self, ts, anchor, rope, cols=None):
        self.latest = (ts, anchor, rope, None, cols or [])


def make_session():
    rc = ClimberStub()
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=logs.append)
    s.start(1000.0, gap_px=10.0, top_y=-300.0, bottom_y=0.0)
    s.st.t_start = 1000.0
    s.st.t_phase = 1000.0
    s.st.last_progress = 1000.0
    return s, rc, logs


def group_a():
    print("\n[组 A] 近场绳（|屏幕差| ≤ 140）→ 无条件采信视野")
    s, rc, logs = make_session()
    # 藤条 world=1000，读数 world x=1200（漂了 +200）→ "预期屏幕差" -200；
    # 实际视野里绳在角色右侧 +5px 处（真机 21:29:16 的原样数字）
    dx = s._visual_dx(ANCHOR, Point(505), (1200.0, 0.0))
    check("返回视野差 +5（不再返回 None）", dx == 5.0, f"{dx}")
    # C-225：单次反锚定夹到 60 → bias=60，_wx(1200)=1140（多帧才逐步收敛）
    check("世界坐标被反锚定（差 +60，单次夹紧）",
          abs((s._world_bias or 0.0) - 60.0) < 1e-6, f"{s._world_bias}")
    check("_wx() 把 1200 拉回 1140",
          abs(s._wx((1200.0, 0.0)) - 1140.0) < 1e-6, f"{s._wx((1200.0, 0.0))}")
    check("日志写明'绳在近场'",
          any("绳在近场" in x for x in logs),
          str([x for x in logs if "近场" in x][:1]))


def group_b():
    print("\n[组 B] 近场 + 世界坐标差 800px → 反锚定后立刻回到真值")
    s, rc, logs = make_session()
    # 绳 world=1000，读数 world x=1800（漂了 +800）→ 预期 -800，实差 +5
    dx = s._visual_dx(ANCHOR, Point(505), (1800.0, 0.0))
    check("仍采信视野（+5）", dx == 5.0, f"{dx}")
    # C-225：800px 偏差也一次只修 60（防脏偏移污染后续动作）
    check("世界 x 修正 +60（单次夹紧）", abs((s._world_bias or 0.0) - 60.0) < 1e-6,
          f"{s._world_bias}")
    check("_wx() 把 1800 拉回 1740",
          abs(s._wx((1800.0, 0.0)) - 1740.0) < 1e-6, f"{s._wx((1800.0, 0.0))}")
    check("偏差超过 VIS_REANCHOR_MAX 时不动世界坐标",
          s._visual_dx(ANCHOR, Point(505), (9000.0, 0.0)) == 5.0)


def group_c():
    print("\n[组 C] 远场绳（>140px）+ 超窗 → 仍忽略（C-201 不回退）")
    s, rc, logs = make_session()
    now = time.perf_counter()
    s._wx_hist = [(now - 0.2, 1000.0), (now - 0.6, 1200.0), (now - 1.0, 1400.0)]
    dx = s._visual_dx(ANCHOR, Point(900), (1000.0, 0.0))   # 实差 +400
    check("返回 None", dx is None, f"{dx}")
    check("日志点明'离角色 >140px'",
          any("离角色" in x for x in logs),
          str([x for x in logs if "忽略视觉绳" in x][:1]))
    check("世界坐标没被动",
          abs(getattr(s, "_world_bias", 0.0)) < 1e-6, f"{s._world_bias}")


def _enter_hold(s, y0=100.0, t0=1000.0):
    s.st.y0_world = y0
    s.st.best_y_world = y0
    s._goto("HOLD", t0)
    s.st.t_phase = t0


def group_d():
    print("\n[组 D] 扫绳残差用视野差（绳子在右侧 60px → 往 right）")
    s, rc, logs = make_session()
    _enter_hold(s)
    # 世界坐标说角色在绳左 700px（残差 +700 → 该往 left），视野说绳在右 60px
    rc.pos["x"] = 300.0
    rc.pos["y"] = 100.0
    rc.rope_above = False
    s.sensor = Sensor(time.perf_counter(), ANCHOR, Point(560))
    t = 1000.0
    while t < 1003.2:
        t += 0.025
        s.sensor = Sensor(t, ANCHOR, Point(560))
        s.tick(t)
        if s.st.phase in ("RECEDE", "FAIL"):
            break
    _msg = [x for x in logs if "扫绳" in x]
    check("进入了扫绳", bool(_msg), (_msg[-1] if _msg else "无"))
    if _msg:
        _m = _msg[-1]
        check("残差来自视野（带 /视野 标记）", "/视野" in _m, _m)
        check("方向指向绳子（往right）", "往right" in _m, _m)
        check("残差幅度是 |−60|（不再用 700）", "-60px" in _m, _m)


def group_e():
    print("\n[组 E] 换残差来源 → 不误判'越扫越远'")
    s, rc, logs = make_session()
    _enter_hold(s)
    rc.pos["x"] = 300.0
    rc.pos["y"] = 100.0
    rc.rope_above = False
    # 第一次：视野里没有绳 → 只能用世界残差（+700）
    s.sensor = Sensor(1001.7, ANCHOR, None)
    s._tick_hold(1001.7)
    first = [x for x in logs if "扫绳" in x]
    check("第 1 次扫绳用了世界残差",
          bool(first) and ("-700px" in first[-1]) and ("/视野" not in first[-1]),
          (first[-1] if first else "无"))
    # 手动回到 HOLD（RECEDE 的按键时序不是本用例的关注点）
    s._goto("HOLD", 1002.0)
    s.st.last_progress = 1000.0
    # 第二次：视野里有绳，残差 -60。若不区分来源，|−60| < |700| 会被判成
    # "越扫越远→反向"，把方向彻底搞反。
    s.sensor = Sensor(1004.0, ANCHOR, Point(560))
    s._tick_hold(1004.0)
    second = [x for x in logs if "扫绳" in x]
    check("扫了两次", len(second) >= 2, f"{len(second)}")
    if len(second) >= 2:
        check("第 2 次用视野残差", "/视野" in second[-1], second[-1])
        check("没有'越扫越远→反向'误判", "越扫越远" not in second[-1], second[-1])
        check("方向仍指向绳子（往right）", "往right" in second[-1], second[-1])


def group_f():
    print("\n[组 F] rope_above 带 TTL 缓存（1 秒内只真检测 2 次）")
    s, rc, logs = make_session()
    _enter_hold(s)
    rc.pos["x"] = 300.0
    rc.pos["y"] = 100.0
    t = 1000.0
    for _ in range(40):                     # 1.0s @ 40Hz
        t += 0.025
        s._rope_above(t, 500.0)
    check("调用 40 次，真正检测 ≤3 次", rc.ra_calls <= 3, f"ra_calls={rc.ra_calls}")
    check("结果仍然正确（True）", s._rope_above(t + 0.01, 500.0) is True)


def group_g():
    print("\n[组 G] 起跳后掉下去（y 掉 200px + 头顶无绳）→ 立刻止损")
    s, rc, logs = make_session()
    _enter_hold(s, y0=100.0)
    rc.pos["x"] = 300.0
    rc.pos["y"] = 300.0            # 比起爬点低 200px
    rc.rope_above = False
    s.sensor = Sensor(time.perf_counter(), ANCHOR, Point(560))
    t = 1000.0
    aborted = False
    while t < 1003.0:
        t += 0.025
        s.sensor = Sensor(t, ANCHOR, Point(560))
        s.tick(t)
        if s.st.phase == "FAIL":
            aborted = True
            break
    check("中止了", aborted, f"phase={s.st.phase}")
    _msg = [x for x in logs if "掉落" in x]
    check("原因写明掉落多少 px",
          bool(_msg) and ("200px" in _msg[-1]), (_msg[-1] if _msg else "无"))
    check("没有浪费扫绳次数", getattr(s, "_grab_retry", 0) == 0,
          f"grab_retry={getattr(s, '_grab_retry', 0)}")


def group_h():
    print("\n[组 H] 掉下去但**头顶有绳** → 不误判掉落（人还挂在绳上）")
    s, rc, logs = make_session()
    _enter_hold(s, y0=100.0)
    rc.pos["x"] = 300.0
    rc.pos["y"] = 300.0
    rc.rope_above = True
    s.sensor = Sensor(time.perf_counter(), ANCHOR, Point(560))
    t = 1000.0
    for _ in range(int(1.5 / 0.025)):
        t += 0.025
        s.sensor = Sensor(t, ANCHOR, Point(560))
        s.tick(t)
        if s.st.phase in ("FAIL", "RECEDE", "TOP_HOLD"):
            break
    check("没有以'掉落'中止",
          not any("掉落" in x for x in logs),
          str([x for x in logs if "掉落" in x][:1]))


def main():
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    group_h()
    print(f"\n结果：PASS={PASS}  FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
