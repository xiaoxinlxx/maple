"""test_climb_grab_mode.py - C-205：站立抓门槛 + 抓空自适应切起跳抓（离线）

真机案发现场（`logs/_run_c204.log` 12:57~12:59）：`绳底差 34px ≤45 → 站立抓`
之后连续 6 次 `[climb] 抓空（1.6s 仅上升 0px）→ 扫绳 #1..#6`，24s 全耗在
同一种抓法上，角色始终没离地。

本测试（纯桩，不需要游戏窗口）：
  A  `gap=34px` 必须走**起跳抓**（按 ↑ 后又按了 jump），日志里不得出现"站立抓"；
  B  `gap=10px` 仍然走站立抓（门槛内的正常路径不回退），且不按 jump；
  C  站立抓抓空 → `_force_jump_grab` 置位，下一轮改成起跳抓（关键修复点）；
  D  起跳抓抓空时**不会**反向切回站立抓（避免来回横跳）；
  E  单次 tick 仍远低于 40Hz 预算（非阻塞）。

用法：python tools/test_climb_grab_mode.py
"""
from __future__ import annotations

import os
import sys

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
        self.log = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.log.append(("down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.log.append(("up", k))


class ClimberStub:
    """只提供 ClimbSession 需要的接口；世界坐标由测试脚本控制。"""

    def __init__(self, pos):
        self.drv = Drv()
        self.jump_key = "space"
        self.pos = pos
        self.world_fn = lambda: (self.pos["x"], self.pos["y"])
        self.rope_world_x = 0.0

    def platform_of(self, world):
        return 1

    def _rope_above_head(self, expect_x=None):
        return True

    def _frame_anchor_rope(self):
        raise RuntimeError("离线测试：没有视觉感知")


def make_session(gap, pos=None):
    pos = pos if pos is not None else {"x": -316.0, "y": 195.0}
    rc = ClimberStub(pos)
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=logs.append)
    s.start(-316.0, gap_px=gap, top_y=1.0, bottom_y=195.0)
    t0 = 1000.0
    s.st.t_start = t0
    s.st.t_phase = t0
    s.st.last_progress = t0
    s._goto("JUMP", t0)          # 跳过 WALK/ALIGN，直接测抓法选择
    s._settle_done = False
    return s, rc, logs, pos


def run_until(s, t, dt, cond, max_sec=6.0):
    """推进伪时钟直到 cond() 成立或超时，返回 (t, 命中, tick 最大耗时)。"""
    import time as _t
    t_end = t + max_sec
    tmax = 0.0
    while t < t_end:
        t += dt
        a = _t.perf_counter()
        s.tick(t)
        tmax = max(tmax, (_t.perf_counter() - a) * 1000.0)
        if cond():
            return t, True, tmax
        if s.st.phase in ("DONE", "FAIL"):
            break
    return t, False, tmax


def group_a():
    print("\n[组 A] gap=34px（真机卡死位形）→ 必须起跳抓")
    s, rc, logs, pos = make_session(34.0)
    t, hit, tmax = run_until(s, 1000.0, 0.025,
                             lambda: "space" in rc.drv.held, max_sec=3.0)
    check("按下了 jump 键（起跳抓）", hit, f"phase={s.st.phase}")
    check("日志里没有『站立抓』",
          not any("站立抓" in x and "抓空" not in x for x in logs),
          str([x for x in logs if "站立" in x]))
    check("抓法记为 jump", s._grab_mode == "jump", s._grab_mode)
    check("单 tick < 5ms（非阻塞）", tmax < 5.0, f"{tmax:.2f}ms")


def group_b():
    print("\n[组 B] gap=10px（判定框确实覆盖脚面）→ 仍走站立抓")
    s, rc, logs, pos = make_session(10.0)
    t, hit, tmax = run_until(s, 1000.0, 0.025,
                             lambda: "up" in rc.drv.held, max_sec=3.0)
    check("按下了 ↑", hit, f"phase={s.st.phase}")
    check("日志写明站立抓", any("站立抓" in x for x in logs),
          str([x for x in logs if "站立" in x]))
    check("没有按 jump", "space" not in rc.drv.held)
    check("抓法记为 stand", s._grab_mode == "stand", s._grab_mode)


def group_c():
    print("\n[组 C] 站立抓抓空 → 下一轮强制起跳抓（本次核心修复）")
    s, rc, logs, pos = make_session(10.0)
    # 先进入 HOLD（站立抓），世界 y 全程不动 → 1.6s 后必然判抓空
    t, ok, _ = run_until(s, 1000.0, 0.025,
                         lambda: s.st.phase == "HOLD", max_sec=3.0)
    check("已进入 HOLD（站立抓已发出）", ok, s.st.phase)
    t, hit, _ = run_until(s, t, 0.025,
                          lambda: getattr(s, "_force_jump_grab", False), max_sec=4.0)
    check("判定抓空后置位 _force_jump_grab", hit,
          f"phase={s.st.phase} retry={getattr(s, '_grab_retry', 0)}")
    check("日志写明切换起跳抓",
          any("改为起跳抓" in x for x in logs),
          str([x for x in logs if "起跳抓" in x]))
    # 扫绳后退回 JUMP，这一轮必须按 jump
    t, hit2, _ = run_until(s, t, 0.025,
                           lambda: "space" in rc.drv.held, max_sec=4.0)
    check("重抓时按下了 jump（不再是站立抓）", hit2, f"phase={s.st.phase}")
    check("重抓日志提示『强制起跳抓』",
          any("强制起跳抓" in x for x in logs),
          str([x for x in logs if "强制" in x]))


def group_d():
    print("\n[组 D] 起跳抓抓空不会反向切回站立抓")
    s, rc, logs, pos = make_session(10.0)
    run_until(s, 1000.0, 0.025, lambda: s.st.phase == "HOLD", max_sec=3.0)
    run_until(s, 1000.0, 0.025, lambda: getattr(s, "_force_jump_grab", False), max_sec=6.0)
    s._grab_retry = 2
    s._grab_mode = "jump"
    s.st.phase = "HOLD"
    s.st.t_phase = 2000.0
    s.st.last_progress = 2000.0
    s.st.y0_world = 195.0
    s.st.best_y_world = 195.0
    t, hit, _ = run_until(s, 2000.0, 0.025,
                          lambda: getattr(s, "_grab_retry", 0) > 2, max_sec=4.0)
    check("起跳抓再次抓空也只记 jump", s._grab_mode == "jump", s._grab_mode)
    check("_force_jump_grab 保持 True", getattr(s, "_force_jump_grab", False) is True)


def main():
    print("=" * 66)
    print("C-205 抓绳模式离线回归（不需要游戏窗口）")
    print("=" * 66)
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
