"""test_climb_visual_guard.py - ClimbSession 的"视觉绳 / 到顶"判定（C-201）

背景（101000000 真机实测，`logs/grind_20261203_1034*.log`）：

  1. 角色贴地图左边界时，目标绳 world x=-316 已经在屏幕外（屏幕 x≈-54），
     但 `_frame_anchor_rope()` 只返回"视野内离角色最近的那条绳"（x=346），
     于是"起跳前修正"按 Δ=+326px 把角色往右推 —— 越修越偏，跳 3 次全空。
  2. 同一次运行里 HOLD 阶段 `rope_above=False`（目标绳不在屏幕内），旧逻辑
     `vis is False and rise >= 30` 会在爬到 30px 时就判"绳索消失 → 到顶"，
     松手掉回原地。

修法：
  · `_visual_dx()` 用 `rope_world_x - world_x` 当"目标绳应有的屏幕差"，与实测
    差超过 80px 就判定"看到的不是目标绳"，返回 None（只信世界残差）；
  · `ClimbState.top_y/bottom_y` 由 `PathFSM._start_climb()` 从 `ladder_ropes`
    灌入，到顶首选"世界 y ≤ 绳顶 + 18px"；视觉消失只在没有 top_y 时兜底。

用法：.venv\\Scripts\\python.exe tools\\test_climb_visual_guard.py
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


class FakeRope:
    def __init__(self, x, above=False):
        self.x = float(x)
        self._above = above

    def __repr__(self):
        return f"Rope(x={self.x})"


class FakeClimber:
    """最小 climber：世界坐标由测试直接改 `world`，绳列由 `rope_above` 控制。"""

    def __init__(self, world, rope_above=False):
        self.world = tuple(world)
        self.jump_key = "alt"
        self.drv = FakeDrv()
        self.graph = None
        self.world_fn = lambda: self.world
        self.rope_world_x = None
        self.sensor = None
        self._rope_above = rope_above

    def platform_of(self, w):
        return 1

    def _rope_above_head(self, expect_x=None, tol=34, frame=None):
        return self._rope_above


def make_session(world, rope_world_x=-316.0, top_y=None, rope_above=False):
    rc = FakeClimber(world, rope_above=rope_above)
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *_a, **_k: None)
    sess.sensor = None
    sess.start(rope_world_x, gap_px=None, top_y=top_y,
               bottom_y=None if top_y is None else top_y + 278.0)
    return sess, rc


# ---------------------------------------------------------------- A. 视觉绳可信度
def group_a():
    print("\n--- A. _visual_dx：看到的这条绳是不是目标绳 ---")
    # 角色世界 x=-310，目标绳 -316 → 预期屏幕差 -6px
    sess, rc = make_session((-310.0, 148.0))
    anchor = (20.0, 604.0)
    # 1) 视野里那条绳在 346（Δ=+326），与预期 -6 矛盾 → 必须判为不可信
    got = sess._visual_dx(anchor, FakeRope(346.0), (-310.0, 148.0))
    check("A1 贴边时拿到隔壁绳 → 判不可信（None）", got is None, f"got={got}")
    # 2) 同一条绳但世界位置证明它就在角色右边 6px（真·目标绳）→ 采纳
    got = sess._visual_dx(anchor, FakeRope(14.0), (-310.0, 148.0))
    check("A2 与预期一致 → 采纳", got is not None and abs(got - (-6.0)) < 0.5, f"got={got}")
    # 3) 目标绳在角色右侧 30px（世界），视觉也 30px → 采纳
    got = sess._visual_dx((300.0, 600.0), FakeRope(330.0), (-290.0, 148.0))
    check("A3 右侧 30px 一致 → 采纳", got is not None and abs(got - 30.0) < 0.5, f"got={got}")
    # 4) 没有世界坐标时不能校验 → 保持旧行为（返回视觉差）
    got = sess._visual_dx(anchor, FakeRope(346.0), None)
    check("A4 无世界坐标 → 退回视觉差（不阻塞）",
          got is not None and abs(got - 326.0) < 0.5, f"got={got}")
    # 5) anchor 用对象（有 .x）也要能取
    class A:
        x = 100.0

    got = sess._visual_dx(A(), FakeRope(112.0), (-304.0, 148.0))
    check("A5 anchor 为对象（.x）也能算", got is not None and abs(got - 12.0) < 0.5, f"got={got}")


# ---------------------------------------------------------------- B. 到顶判定
def group_b():
    print("\n--- B. 到顶：世界 y 到绳顶才算，不看视觉消失 ---")
    # 绳 4：#7(-15) → #12(-293)，绳顶 -293
    sess, rc = make_session((-310.0, -15.0), rope_world_x=635.0, top_y=-293.0,
                            rope_above=False)
    sess.st.phase = "HOLD"
    sess.st.t_phase = 0.0
    sess.st.y0_world = -15.0
    sess.st.best_y_world = -15.0
    sess.st.last_progress = 0.0
    now = 3.0
    rc.world = (-310.0, -60.0)          # 才爬 45px，视觉"绳消失"（贴边）
    sess.tick(now)
    check("B1 视觉绳消失但只爬 45px → 不误判到顶", sess.st.phase == "HOLD",
          f"phase={sess.st.phase}")

    rc.world = (-310.0, -290.0)         # 接近绳顶
    sess.tick(now + 0.1)
    check("B2 世界 y 到绳顶 → TOP_HOLD", sess.st.phase == "TOP_HOLD",
          f"phase={sess.st.phase}")

    # 没有 top_y 时保留旧兜底：爬 ≥30px 且视觉消失 → 到顶
    sess2, rc2 = make_session((-310.0, -15.0), rope_world_x=635.0, top_y=None,
                              rope_above=False)
    sess2.st.phase = "HOLD"
    sess2.st.t_phase = 0.0
    sess2.st.y0_world = -15.0
    sess2.st.best_y_world = -15.0
    sess2.st.last_progress = 0.0
    rc2.world = (-310.0, -60.0)
    # 视觉判定每 0.4s 才跑一次（int(el*10)%4==0），且要求 el > warmup(1.2)
    sess2.tick(1.25)
    check("B3 无绳顶坐标 → 视觉兜底仍然生效", sess2.st.phase == "TOP_HOLD",
          f"phase={sess2.st.phase}")


# ---------------------------------------------------------------- C. 起跳前不再被隔壁绳推走
def group_c():
    print("\n--- C. JUMP 阶段：不可信视觉绳不得触发方向修正 ---")
    sess, rc = make_session((-310.0, 148.0), rope_world_x=-316.0, top_y=-293.0)
    sess.st.phase = "JUMP"
    sess.st.t_phase = 0.0
    sess._settle_done = False
    sess.rc.drv.log.clear()
    # 让 _sense 返回 (anchor=20, rope=346, world=-310)
    sess._cache = (0.0, (20.0, 604.0), FakeRope(346.0), (-310.0, 148.0))
    sess._sense_ttl = 99.0
    sess.tick(0.5)
    moved = [x for x in sess.rc.drv.log if x[0] == "down" and x[1] in ("left", "right")]
    check("C1 隔壁绳 Δ=+326 不产生方向键", not moved, f"keys={moved}")

    # 目标绳真在右侧 30px → 应该微修正
    sess2, rc2 = make_session((300.0, 148.0), rope_world_x=330.0, top_y=-293.0)
    sess2.st.phase = "JUMP"
    sess2.st.t_phase = 0.0
    sess2._settle_done = False
    sess2.rc.drv.log.clear()
    sess2._cache = (0.0, (300.0, 604.0), FakeRope(330.0), (300.0, 148.0))
    sess2._sense_ttl = 99.0
    sess2.tick(0.5)
    moved2 = [x for x in sess2.rc.drv.log if x[0] == "down" and x[1] == "right"]
    check("C2 可信的 +30px 仍然微修正", bool(moved2), f"keys={moved2}")


def main():
    group_a()
    group_b()
    group_c()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
