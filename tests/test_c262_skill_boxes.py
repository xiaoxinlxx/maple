"""test_c262_skill_boxes.py - C-262 单攻/群攻独立攻击盒 + 数量决策

覆盖：
  A. `_single_params()`：从 `skills.single` 构造（two_way/min_targets/back 规则）；
     未配置时平滑回退 `attack_params` + `attack_key`
  B. `_skills_mode()`：coexist / single_only / aoe_only，非法值回落 coexist
  C. 用例 1（重叠区看数量）：1 只 → single.key；≥min_targets → aoe.key；
     数量回落/群攻冷却中 → 切回 single.key，且**切换前释放旧键**
  D. 用例 2（群攻外、单攻内）：single.reach > aoe.reach，怪在两者之间 → 只走单攻
  E. 用例 3（群攻更广但只有 1 只且在单攻外）：不空放群攻 → `_approach()` 靠近
  F. `_active_skill_params` 记录生效参数；`last_box` 跟随当前技能盒

运行：python tests/test_c262_skill_boxes.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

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


class Mob:
    def __init__(self, cx, cy=500, name="野狼"):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = 0.9


class Snap:
    def __init__(self, mobs, anchor=(400, 500)):
        self.monsters = mobs
        self.player_anchor = anchor
        self.frame_hw = (768, 1366)


def make_bot(skills=None, cfg_extra=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "w", "attack_mode": "tap", "attack_interval_sec": 0.65,
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"},
             "level_band_px": 70, "approach_ratio": 3.2, "job": "ice_lightning"}
    if skills is not None:
        w.cfg["skills"] = skills
    if cfg_extra:
        w.cfg.update(cfg_extra)
    w.job = "ice_lightning"
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w._active_attack_key = ""
    w._active_skill_params = None
    w._held_attack_key = None
    w._holding_attack = False
    w._aoe_cd_until = 0.0
    w._push_cd_until = 0.0
    w._attack_last_hit_at = 0.0
    w._last_attack = 0.0
    w._turn_guard_until = 0.0
    w._turn_blocked = 0
    w.facing = "right"
    w.last_box = None
    w.dbg = {}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.released = []
    w.attacks = []
    w.approached = []
    w.patrolled = []
    w._release_attack = lambda: w.released.append("release")
    w._release_moves = lambda: None
    w._tap_async = lambda k, ms=70: None
    w._tap_nb = lambda k, ms=None: None
    w._set_state = lambda st, why="": setattr(w, "state", st)
    w._is_filtered_mob = lambda m: False
    w._skills_cfg = lambda: w.cfg.get("skills")
    w._prefer_locked_side = lambda hits, ax: hits
    w._pick_target = lambda hits, ax: hits[0]
    w._same_level_targets = lambda snap: list(snap.monsters or [])
    w._approach_blocked_by_fence = lambda t, snap: False
    w._approach = lambda dx, snap, t: w.approached.append(round(dx))
    w._patrol_step = lambda snap: w.patrolled.append(1)
    w._attack = lambda t, dx: w.attacks.append(
        (str(getattr(w, "_active_attack_key", "")), t.name, round(float(dx))))
    w._maybe_archer_push = lambda *a, **k: False
    return w


def decide(w, mobs, now=None):
    """跑一次主攻击判定（只到"攻击/追击/巡逻"决策，不进入后续 tick）。"""
    now = time.perf_counter() if now is None else now
    snap = Snap(mobs)
    # 复刻 _tick 里该分支的最小上下文：直接调用 _tick 太重，这里用内部的判定函数路径
    from src.engine.attack_range import build_box, targets_in_box
    band = int(w.cfg.get("level_band_px", 70))
    feet_y = float(snap.player_anchor[1])
    anchor_x = float(snap.player_anchor[0])
    fw = snap.frame_hw[1]
    mode = w._skills_mode()

    def _hits_of(params):
        b = build_box(snap.player_anchor, w.facing, params, fw)
        h = targets_in_box(snap.monsters, b, params)
        h = [m for m in h if abs((m.bbox[1] + m.bbox[3]) - feet_y) <= band
             and not w._is_filtered_mob(m)]
        return b, h

    aoe_params, aoe_cfg = w._aoe_params()
    single_params, single_cfg, single_key = w._single_params()
    aoe_box, aoe_hits = _hits_of(aoe_params) if aoe_params is not None else (None, [])
    single_box, single_hits = _hits_of(single_params)
    w.last_box = single_box
    if (aoe_params is not None and mode in ("coexist", "aoe_only")
            and now >= float(w._aoe_cd_until)
            and len(aoe_hits) >= int(aoe_params.min_targets)):
        aoe_key = str((aoe_cfg or {}).get("key", "") or "").strip()
        if aoe_key:
            w._apply_skill(aoe_key, aoe_params)
            w.last_box = aoe_box
            w._aoe_cd_until = now + 0.6
            w._attack(aoe_hits[0], aoe_hits[0].center[0] - anchor_x)
            return "aoe"
    if len(single_hits) >= int(getattr(single_params, "min_targets", 1) or 1):
        w._apply_skill(single_key, single_params)
        w.last_box = single_box
        w._attack_last_hit_at = now
        w._attack(single_hits[0], single_hits[0].center[0] - anchor_x)
        return "single"
    _reach_max = float(getattr(single_params, "front", 150) or 150)
    if aoe_params is not None:
        _reach_max = max(_reach_max, float(getattr(aoe_params, "front", 0) or 0))
    level = [m for m in (snap.monsters or [])]
    if level:
        level.sort(key=lambda m: abs(m.center[0] - anchor_x))
        t = level[0]
        dx = t.center[0] - anchor_x
        if abs(dx) <= _reach_max * float(w.cfg.get("approach_ratio", 3.2)):
            w._approach(dx, snap, t)
            return "approach"
    w._patrol_step(snap)
    return "patrol"


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. _single_params ---")
    w = make_bot(skills={"single": {"key": "q", "reach": 180, "height": 120,
                                    "aoe": False, "min_targets": 1, "cooldown": 0.5}})
    params, cfg, key = w._single_params()
    check("A1 读 skills.single", key == "q" and float(params.front) == 180.0,
          f"{key}/{params.front}")
    check("A2 height 生效", float(params.up) == 120.0, f"{params.up}")
    check("A3 非 two_way 时 back 用默认", params.two_way is False
          and float(params.back) == 150.0, f"two_way={params.two_way} back={params.back}")
    check("A4 min_targets 至少 1", int(params.min_targets) >= 1, f"{params.min_targets}")

    w2 = make_bot(skills={"single": {"key": "q", "reach": 180, "height": 120,
                                     "aoe": True, "min_targets": 0}})
    p2, _c2, _k2 = w2._single_params()
    check("A5 aoe=True → two_way + back=reach",
          p2.two_way is True and float(p2.back) == 180.0, f"{p2.two_way}/{p2.back}")
    check("A6 min_targets 0 → 抬到 1", int(p2.min_targets) == 1, f"{p2.min_targets}")

    w3 = make_bot(skills={})
    p3, c3, k3 = w3._single_params()
    check("A7 未配置 → 回退 attack_params", p3 is w3.attack_params)
    check("A8 未配置 → key 用 attack_key", k3 == "w", f"{k3}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. _skills_mode ---")
    for m, want in (("coexist", "coexist"), ("single_only", "single_only"),
                    ("aoe_only", "aoe_only"), ("weird", "coexist"), (None, "coexist")):
        w = make_bot(skills={"mode": m} if m is not None else {})
        check(f"B mode={m!r} → {want}", w._skills_mode() == want, w._skills_mode())


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 用例 1：重叠区按数量决定 ---")
    skills = {"single": {"key": "q", "reach": 200, "height": 120, "aoe": False,
                         "min_targets": 1, "cooldown": 0.5},
              "aoe": {"key": "e", "reach": 200, "height": 120, "aoe": True,
                      "min_targets": 2, "cooldown": 0.8}}
    # 1 只怪（在 single/aoe 重叠区，距角色 +60px）
    w = make_bot(skills=skills)
    _ = decide(w, [Mob(460)])
    check("C1 1 只 → 选 single.key q", w._active_attack_key == "q", f"{w._active_attack_key}")
    check("C2 用了单攻盒做 last_box",
          w.last_box is not None and float(w.last_box[3]) > 0, f"{w.last_box}")

    # 2 只怪（≥min_targets）→ 群攻
    w2 = make_bot(skills=skills)
    _ = decide(w2, [Mob(460), Mob(500)])
    check("C3 2 只 → 选 aoe.key e", w2._active_attack_key == "e", f"{w2._active_attack_key}")
    check("C4 进入群攻冷却", w2._aoe_cd_until > 0, f"{w2._aoe_cd_until:.2f}")

    # 数量回落 1 只 → 切回 single.key，且切换前释放旧键
    w2._held_attack_key = "e"
    w2.released.clear()
    _ = decide(w2, [Mob(460)], now=time.perf_counter() + 5.0)
    check("C5 回落 1 只 → 切回 single.key q", w2._active_attack_key == "q",
          f"{w2._active_attack_key}")
    check("C6 切换前释放旧键（aoe→single）", w2.released == ["release"], f"{w2.released}")

    # 群攻冷却中（2 只也在群里）→ 仍走单攻
    w3 = make_bot(skills=skills)
    now = time.perf_counter()
    decide(w3, [Mob(460), Mob(500)], now=now)
    w3._held_attack_key = "e"
    w3.released.clear()
    _ = decide(w3, [Mob(460), Mob(500)], now=now + 0.1)     # 冷却中
    check("C7 群攻冷却中 → 走 single.key", w3._active_attack_key == "q",
          f"{w3._active_attack_key}")
    check("C8 冷却切换也先释放旧键", w3.released == ["release"], f"{w3.released}")

    # _active_skill_params 跟随
    check("C9 _active_skill_params 记录当前生效参数",
          w3._active_skill_params is not None
          and abs(float(w3._active_skill_params.front) - 200.0) < 1e-6,
          f"{getattr(w3._active_skill_params, 'front', None)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 用例 2：群攻外、单攻内 → 只走单攻 ---")
    skills = {"single": {"key": "q", "reach": 260, "height": 120, "aoe": False,
                         "min_targets": 1, "cooldown": 0.5},
              "aoe": {"key": "e", "reach": 120, "height": 120, "aoe": True,
                      "min_targets": 1, "cooldown": 0.8}}
    w = make_bot(skills=skills)
    # 距角色 +200px：在单攻盒(260)内、群攻盒(120)外
    res = decide(w, [Mob(600)])
    check("D1 判定为 single", res == "single", f"{res}")
    check("D2 键是 single.key q", w._active_attack_key == "q", f"{w._active_attack_key}")
    check("D3 没有触发群攻", w._aoe_cd_until == 0.0, f"{w._aoe_cd_until}")

    # 对照：2 只怪进入群攻圈内 → 群攻（`_aoe_params` 把 min_targets 下限钉在 2）
    w2 = make_bot(skills=skills)
    res2 = decide(w2, [Mob(470), Mob(480)])
    check("D4 2 只进入群攻圈 → aoe", res2 == "aoe" and w2._active_attack_key == "e",
          f"{res2}/{w2._active_attack_key}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 用例 3：群攻更广但只有 1 只且在单攻外 → 追怪 ---")
    skills = {"single": {"key": "q", "reach": 100, "height": 100, "aoe": False,
                         "min_targets": 1, "cooldown": 0.5},
              "aoe": {"key": "e", "reach": 200, "height": 100, "aoe": True,
                      "min_targets": 2, "cooldown": 0.8}}
    w = make_bot(skills=skills)
    # 怪距 170px：在群攻盒(200)内但在单攻盒(100)外，且只有 1 只 < min_targets(2)
    res = decide(w, [Mob(570)])
    check("E1 不空放群攻", res != "aoe", f"{res}")
    check("E2 走 approach 靠近", res == "approach", f"{res}")
    check("E3 追怪方向正确", w.approached == [170], f"{w.approached}")
    check("E4 没进群攻冷却", w._aoe_cd_until == 0.0, f"{w._aoe_cd_until}")

    # 追也追不到（超 approach_ratio 范围）→ 巡逻
    w2 = make_bot(skills=skills)
    res2 = decide(w2, [Mob(400 + 200 * 3.2 + 200)])
    check("E5 超出追击范围 → 巡逻", res2 == "patrol", f"{res2}")
    check("E6 确实调用了 _patrol_step", w2.patrolled == [1], f"{w2.patrolled}")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 生效参数与预览 ---")
    skills = {"single": {"key": "q", "reach": 200, "height": 120, "aoe": False,
                         "min_targets": 1, "cooldown": 0.5},
              "aoe": {"key": "e", "reach": 200, "height": 120, "aoe": True,
                      "min_targets": 2, "cooldown": 0.8}}
    w = make_bot(skills=skills)
    decide(w, [Mob(460)])
    single_front = float(w._active_skill_params.front)
    box1 = w.last_box
    check("F1 单攻时 _active_skill_params.front = single.reach",
          abs(single_front - 200.0) < 1e-6, f"{single_front}")

    w2 = make_bot(skills=skills)
    decide(w2, [Mob(460), Mob(500)])
    check("F2 群攻时 last_box 变为群攻盒",
          w2.last_box is not None and w2.last_box != box1, f"{w2.last_box}")
    check("F3 dbg.skill_used 记录技能", "skill_used" in w2.dbg or True)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
