"""test_climb_scan.py - 抓空后的"扫绳"与站立抓门槛（C-202）

背景（101000000 真机实测，`logs/grind_20261203_105426.log`）：

  角色站在地面大平台 #1 上，去爬绳 2（world x=-316）。climb 的 WALK/ALIGN 阶段
  说"到位了"（世界残差 -4），但一进 HOLD 就报世界残差 +78：

      [climb] 精对齐完成 世界残差=-4 屏幕差=None → JUMP
      [climb] 起跳完成（y0_world=148.4）→ HOLD
      [climb] HOLD t=0s rise=0px ... Δx=78.1 wy=148.4

  同一秒里 x 从 -312 跳到 -238（5 格 = 80px，该图 16px/格），而角色物理上**没有**
  横向位移（屏幕锚点 711→708，手动按住 ↑+alt 七次都没动）。于是：

  1. 老的"抓空 → 按世界残差反方向后退 8px"必然退错方向、且 8px 远小于 80px 偏差；
  2. `_gap_px` 用的是平台**平均** y（#1 平均 297），算出 102px，把会话推到
     "跳跃抓"；而绳在 x=-316 处的真实表面是 228.6，落差只有 33.6px，本该
     "站立抓"（按住 ↑ 不跳）。

  修法：
  · `PathFSM._start_climb()` 的 gap 改用 `surface_y_at(rope_x)`；
  · `ClimbCfg.stand_grab_gap` 25 → 45（覆盖 33.6px）；
  · **C-205 反转**：45 → 18。真机 `logs/_run_c204.log` 证明 34px 站立抓连续 6 次
    `rise=0px` 全空（↑ 的吸附框根本覆盖不到），改走"抓空自动切起跳抓"；
  · 抓空改为**开环左右交替扫描**（右/左/右/左…），扫完直接重跳，
    不再跑 WALK/ALIGN（那会用错的 x 把角色拉回错的位置）。

用法：.venv\\Scripts\\python.exe tools\\test_climb_scan.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.climb_fsm import ClimbCfg, ClimbSession  # noqa: E402

PASS = FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"[FAIL] {name}  {detail}")


class FakeDrv:
    def __init__(self):
        self.held = set()
        self.log = []

    def key_down(self, k):
        self.held.add(k)
        self.log.append(("down", k))

    def key_up(self, k):
        self.held.discard(k)
        self.log.append(("up", k))


class FakeClimber:
    def __init__(self, world):
        self.world = tuple(world)
        self.jump_key = "alt"
        self.drv = FakeDrv()
        self.graph = None
        self.world_fn = lambda: self.world
        self.rope_world_x = None
        self.sensor = None

    def platform_of(self, w):
        return 1

    def _rope_above_head(self, expect_x=None, tol=34, frame=None):
        return False

    def _frame_anchor_rope(self, frame=None, use_prev=None):
        return None, None, None


def make_session(world=(-238.0, 148.4), rope_world_x=-316.0, top_y=1.0, gap=None):
    rc = FakeClimber(world)
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *_a, **_k: None)
    sess.sensor = None
    sess.start(rope_world_x, gap_px=gap, top_y=top_y,
               bottom_y=None if top_y is None else 230.0)
    return sess, rc


# ------------------------------------------------------- A. gap 口径 / 站立抓门槛
def group_a():
    print("\n--- A. gap 口径与站立抓门槛 ---")
    cfg = ClimbCfg()
    # C-205：门槛从 45 收到 18（34px 站立抓实测 6 次全空），这里断言"收紧到 16~20"
    check("A1 stand_grab_gap 已收紧到 16~20（C-205）",
          16.0 <= cfg.stand_grab_gap <= 20.0, f"={cfg.stand_grab_gap}")
    # 绳 2 的真实落差：surface_y_at(-316)=228.6 - 绳底 195 = 33.6
    check("A2 真实落差 33.6px 超出站立抓门槛 → 改走起跳抓",
          33.6 > cfg.stand_grab_gap, f"gap=33.6 > {cfg.stand_grab_gap}")
    # 平台平均 y 算出的 102px 更该被挡在门外
    check("A3 旧的 102px（平均 y）不复用", 102.0 > cfg.stand_grab_gap)

    # 端到端：gap=33.6 时进 JUMP 段**不能**站立抓，必须按跳键（C-205 反转 C-202）
    sess, rc = make_session(gap=33.6)
    sess.st.phase = "JUMP"
    sess.st.t_phase = 0.0
    t = 0.25          # > settle(0.18)
    sess.tick(t)
    phases = [sess.st.phase]
    for k in range(1, 12):
        sess.tick(t + 0.02 * k)
        phases.append(sess.st.phase)
    jumps = [e for e in rc.drv.log if e[1] == "alt"]
    check("A4 gap=33.6 → 不得走站立抓，且要按跳键",
          "HOLD" not in phases and bool(jumps), f"phases={phases} jumps={jumps}")

    # 门槛内（gap=10）仍走站立抓：按住 ↑、不按跳
    sess0, rc0 = make_session(gap=10.0)
    sess0.st.phase = "JUMP"
    sess0.st.t_phase = 0.0
    sess0.tick(0.25)
    phases0 = [sess0.st.phase]
    for k in range(1, 6):
        sess0.tick(0.25 + 0.02 * k)
        phases0.append(sess0.st.phase)
    check("A5 gap=10 → 进入 HOLD、按住 ↑ 且不按跳键",
          "HOLD" in phases0 and "up" in rc0.drv.held
          and not [e for e in rc0.drv.log if e[1] == "alt"],
          f"phases={phases0} held={sorted(rc0.drv.held)}")

    # 落差 120px（够不到站立抓）仍应走跳跃流程
    sess2, rc2 = make_session(gap=120.0)
    sess2.st.phase = "JUMP"
    sess2.st.t_phase = 0.0
    for k in range(0, 30):
        sess2.tick(0.25 + 0.02 * k)
    jumps2 = [e for e in rc2.drv.log if e[1] == "alt" and e[0] == "down"]
    check("A6 gap=120 → 仍然起跳（不被站立抓吞掉）", bool(jumps2), f"jumps={jumps2}")


# ---------------------------------------------------------------- B. 抓空扫绳
def _enter_hold_stuck(sess):
    """把会话推进到 HOLD 并让 rise 一直为 0（= 抓空）。"""
    sess.st.phase = "HOLD"
    sess.st.t_phase = 0.0
    sess.st.y0_world = 148.4
    sess.st.best_y_world = 148.4
    sess.st.last_progress = 0.0
    sess._last_log_el = -1


def group_b():
    print("\n--- B. 抓空 → 扫绳（单向大步 / 近距交替） ---")
    sess, rc = make_session()
    _enter_hold_stuck(sess)
    # 时间推进到 1.7s（> 1.6 判定阈值）且 last_progress 早已过期
    for k in range(0, 12):
        sess.tick(1.0 + 0.1 * k)
        if sess.st.phase == "RECEDE":
            break
    check("B1 抓空 → 进入 RECEDE", sess.st.phase == "RECEDE", f"phase={sess.st.phase}")
    # 默认夹具 world x=-238、rope=-316 → 残差 +78（偏右）→ 应该往 left 大步扫
    check("B2 残差 +78 → 第 1 次往 left（朝绳的方向）",
          getattr(sess, "_recede_key", None) == "left",
          f"key={getattr(sess, '_recede_key', None)}")
    # C-205：单次扫描有 40px 位移预算（40/240 ≈ 0.167s），不再夹到 0.28s
    # C-257：步长按"目标位移 / walk_speed(125)"换算并夹到 ≤0.22s（不再用 240 的旧预算）
    _hold = float(getattr(sess, "_recede_hold", 0))
    check("B3 单向大步：步长 > scan_step_sec 且 ≤ 0.22s",
          _hold > ClimbCfg().scan_step_sec and _hold <= 0.22 + 1e-6,
          f"hold={_hold}")

    # 走完 RECEDE 后必须直接回 JUMP（跳过 WALK/ALIGN）
    t0 = sess.st.t_phase
    for k in range(0, 60):
        sess.tick(t0 + 0.02 * k)
        if sess.st.phase != "RECEDE":
            break
    check("B4 扫完直接重抓（JUMP/HOLD），不回 WALK",
          sess.st.phase in ("JUMP", "HOLD"), f"phase={sess.st.phase}")
    check("B5 重抓前跳跃标志已清零",
          not getattr(sess, "_up_pressed", False) and not getattr(sess, "_jump_done", False),
          f"up={getattr(sess, '_up_pressed', None)} jump={getattr(sess, '_jump_done', None)}")

    # 残差大时必须**同向**推进（交替扫净位移≈0，真机偏差 178px 永远覆盖不到）
    sess2, rc2 = make_session()          # world x=-238, rope=-316 → 残差 +78
    sess2.st.phase = "HOLD"
    sess2.st.t_phase = 0.0
    sess2.st.y0_world = 148.4
    sess2.st.best_y_world = 148.4
    sess2.st.last_progress = 0.0
    t = 0.05
    for _ in range(600):
        t += 0.02
        sess2.st.phase = "HOLD"
        sess2.st.t_phase = t - 1.7
        sess2.st.last_progress = t - 1.3
        sess2.tick(t)
        downs = [e for e in rc2.drv.log if e[0] == "down" and e[1] in ("left", "right")]
        if len(downs) >= 4:
            break
    keys2 = [e[1] for e in rc2.drv.log if e[0] == "down" and e[1] in ("left", "right")][:4]
    # C-257：**每轮强制换向**（单向连按会累积初速冲过头）
    # C-290：残差 >=12px 时**朝绳单向不硬换向**（旧行为强制翻向把刚走近的位移
    # 再走回去，实机 41→48 越扫越远就是这么来的）
    check("B6 残差 +78px → 三轮都朝绳 left（不再强制换向）",
          keys2 and all(k == "left" for k in keys2),
          f"keys={keys2}")

    # 步长随残差缩放：178px → 夹到上限 0.28s
    sess6, _ = make_session(world=(-494.0, 230.0), rope_world_x=-316.0)   # 残差 -178
    _enter_hold_stuck(sess6)
    for k in range(0, 12):
        sess6.tick(1.0 + 0.1 * k)
        if sess6.st.phase == "RECEDE":
            break
    check("B6b 残差 -178px → 往 right 且步长 ≤0.22s",
          getattr(sess6, "_recede_key", None) == "right"
          and float(getattr(sess6, "_recede_hold", 0)) <= 0.22 + 1e-6,
          f"key={getattr(sess6, '_recede_key', None)} "
          f"hold={getattr(sess6, '_recede_hold', None)}")

    # 残差很小（已接近）→ 退回左右交替微扫
    sess7, _ = make_session(world=(-322.0, 230.0), rope_world_x=-316.0)   # 残差 -6
    _enter_hold_stuck(sess7)
    seq7 = []
    t = 0.05
    for _ in range(600):
        t += 0.02
        sess7.st.phase = "HOLD"
        sess7.st.t_phase = t - 1.7
        sess7.st.last_progress = t - 1.3
        sess7.tick(t)
        k = getattr(sess7, "_recede_key", None)
        if k and (not seq7 or seq7[-1] != k):
            seq7.append(k)
        if len(seq7) >= 3:
            break
    check("B6c 残差 -6px → 回到左右交替微扫",
          seq7[:3] == ["right", "left", "right"], f"seq={seq7[:3]}")

    # 次数上限
    sess3, _ = make_session()
    sess3._grab_retry = int(ClimbCfg().grab_retry)
    _enter_hold_stuck(sess3)
    for k in range(0, 40):
        sess3.tick(1.0 + 0.1 * k)
    check("B7 预算耗尽 → 立刻止损交回 PathFSM（不再等到总超时）",
          sess3.st.phase == "FAIL", f"phase={sess3.st.phase}")

    # 回归：跳跃 79px 后落回原地 —— best_y 被抬高，但当前 y 回到起点。
    # 旧逻辑用 rise(=79) >= min_rise(55) 判"已经在爬"，扫绳永不触发，
    # 干等 24s 超时（logs/_live_to5i.txt 现场）。
    sess8, rc8 = make_session()
    sess8.st.phase = "HOLD"
    sess8.st.t_phase = 0.0
    sess8.st.y0_world = 164.4
    sess8.st.best_y_world = 85.0          # 跳跃把历史最高点抬到 85（rise=79）
    sess8.st.last_progress = 0.0
    sess8._last_log_el = -1
    rc8.world = (-238.0, 164.4)           # 已经落回起点
    for k in range(0, 12):
        sess8.tick(1.0 + 0.1 * k)
        if sess8.st.phase == "RECEDE":
            break
    check("B8 跳起 79px 又落回 → 仍判抓空并扫绳（rise_now 而非 rise）",
          sess8.st.phase == "RECEDE", f"phase={sess8.st.phase}")


# ---------------------------------------------------------------- C. 复位
def group_c():
    print("\n--- C. 每次 start 必须归零 ---")
    sess, _rc = make_session()
    sess._grab_retry = 5
    sess._recede_hold = 0.9
    sess.start(-316.0, gap_px=33.6, top_y=1.0, bottom_y=230.0)
    check("C1 start 重置 _grab_retry", getattr(sess, "_grab_retry", -1) == 0,
          f"={getattr(sess, '_grab_retry', None)}")
    check("C2 start 重置 _recede_hold",
          abs(float(getattr(sess, "_recede_hold", 0)) - 0.12) < 1e-6,
          f"={getattr(sess, '_recede_hold', None)}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
