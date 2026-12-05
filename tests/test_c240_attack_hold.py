"""test_c240_attack_hold.py - C-240「长按攻击 + 拟人松开重按」的离线单测

覆盖：
  A. `attack_mode="hold"`：连续多 tick 有怪 → 只发 1 次 `key_down`，且不发移动键
  B. 怪物离开攻击盒（切 PATROL / RECOVER / WAIT）→ 立刻 1 次 `key_up`
  C. 超过 `repress_interval_range` → 非阻塞 `key_up` → 等 `release_ms_range` → 重新 `key_down`
  D. `Humanizer.gauss_range(lo, hi)` 采样全落区间内、且中间高两头低
  E. `attack_mode="tap"` 逻辑保持原样（仍按 `attack_interval` 点按）

运行：python tests/test_c240_attack_hold.py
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


class RecDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k, time.perf_counter()))

    def key_up(self, k):
        self.events.append(("up", k, time.perf_counter()))

    def press_key(self, k, ms=60):
        self.events.append(("press", k, time.perf_counter()))

    def downs(self, key=None):
        return [e for e in self.events if e[0] == "down" and (key is None or e[1] == key)]

    def ups(self, key=None):
        return [e for e in self.events if e[0] == "up" and (key is None or e[1] == key)]


class Mob:
    def __init__(self, cx=500, cy=500, name="野猪", score=0.9):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = score


def make_bot(mode="hold", extra_cfg=None):
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {
        "attack_key": "ctrl", "attack_mode": mode, "attack_interval_sec": 0.65,
        "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                   "two_way": False, "min_targets": 1, "mode": "aabb"},
        "level_band_px": 70,
        "attack_hold_human": {
            "repress_interval_range": [2.5, 6.0],
            "release_ms_range": [45, 110],
            "tap_burst_prob": 0.0,          # 测 C 组时关掉 burst，便于断言
            "tap_interval_range": [0.45, 0.85],
        },
    }
    if extra_cfg:
        w.cfg.update(extra_cfg)
    from src.core.humanize import Humanizer
    from src.engine.attack_range import AttackParams
    w.human = Humanizer()
    w.driver = RecDriver()
    w.dry_run = False
    w.actions = 0
    w.state = "PATROL"
    w.facing = "right"
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.dbg = {}
    w.done = False
    w._held_dir = None
    w._turn_pending_dir = None
    w._pending_release = []
    w._pending_actions = []
    w._turn_guard_until = 0.0
    w._turn_blocked = 0
    w._last_attack = 0.0
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w._holding_attack = False
    w._held_attack_key = None
    w._attack_repress_at = 0.0
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._focus_if_needed = lambda: None
    w._publish_cmd_dir = lambda: None

    class _Chase:
        def reach(self, now):
            pass

        def can_turn(self, *a, **k):
            return True

        def note_attack(self, now):
            pass
    w._chase = _Chase()

    def _key_down(key):
        w.actions += 1
        w.driver.key_down(key)
    def _key_up(key):
        w.driver.key_up(key)
    w._key_down = _key_down
    w._key_up = _key_up
    w._tap_nb = lambda key, ms=None: w.driver.press_key(key, ms or 60)
    w._tap_async = lambda key, ms=70: (w.driver.key_down(key),
                                       w._pending_release.append((time.perf_counter() + ms / 1000.0, key)))
    w._flush_pending_release = lambda now: None
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._is_filtered_mob = lambda m: False
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. hold 模式：多 tick 只按下 1 次、不发移动键 ---")
    w = make_bot("hold")
    mob = Mob()
    t0 = time.perf_counter()
    for i in range(30):
        w._attack(mob, 20.0)
        time.sleep(0.005)
    downs = w.driver.downs("ctrl")
    check("A1 只按下 1 次攻击键", len(downs) == 1, f"downs={len(downs)}")
    check("A2 没有按下移动键", not w.driver.downs("left") and not w.driver.downs("right"),
          f"events={[(a,k) for a,k,_ in w.driver.events]}")
    check("A3 仍处于按住状态", w._holding_attack is True)
    check("A4 排了下一次松手时刻", w._attack_repress_at > t0, f"repress={w._attack_repress_at:.2f}")
    check("A5 状态是 ATTACK", w.state == "ATTACK", f"state={w.state}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 切非 ATTACK 状态 → 立刻松攻击键 ---")
    for st in ("PATROL", "RECOVER", "WAIT", "APPROACH"):
        w = make_bot("hold")
        mob = Mob()
        w._attack(mob, 20.0)
        before = len(w.driver.ups("ctrl"))
        w._set_state(st, "test")
        after = len(w.driver.ups("ctrl"))
        check(f"B {st} → 发 1 次 key_up",
              after - before == 1 and w._holding_attack is False,
              f"ups +{after-before} holding={w._holding_attack}")

    # ATTACK 之间切换不应松键
    w = make_bot("hold")
    w._attack(Mob(), 20.0)
    n0 = len(w.driver.ups("ctrl"))
    w._set_state("ATTACK", "still attacking")
    check("B ATTACK→ATTACK 不松键", len(w.driver.ups("ctrl")) == n0)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 到点拟人松手 → 等待 → 重按（非阻塞）---")
    w = make_bot("hold")
    # 代码里有 0.5s 下限（防病态配置），测试按 0.5~0.6s 走
    w.cfg["attack_hold_human"]["repress_interval_range"] = [0.5, 0.6]
    w.cfg["attack_hold_human"]["release_ms_range"] = [40, 60]
    mob = Mob()
    w._attack(mob, 20.0)                     # 第一次按下
    check("C1 首次按下", len(w.driver.downs("ctrl")) == 1)
    t_start = time.perf_counter()
    # 推进到"刚触发松手"那一刻就停（否则恢复窗过去又按下，断言看不到了）
    while time.perf_counter() - t_start < 1.2:
        w._attack(mob, 20.0)
        time.sleep(0.005)
        if w.driver.ups("ctrl"):
            break
    check("C2 到点触发 1 次松开", len(w.driver.ups("ctrl")) == 1,
          f"ups={len(w.driver.ups('ctrl'))}")
    check("C3 松开后进入恢复等待", w._attack_resume_at > time.perf_counter() - 0.05,
          f"resume_in={w._attack_resume_at - time.perf_counter():.3f}s")
    check("C4 恢复等待期内不重按", len(w.driver.downs("ctrl")) == 1,
          f"downs={len(w.driver.downs('ctrl'))}")
    # 等到恢复时刻后应重新按下
    time.sleep(max(0.0, w._attack_resume_at - time.perf_counter()) + 0.03)
    w._attack(mob, 20.0)
    check("C5 恢复后重新按下", len(w.driver.downs("ctrl")) == 2,
          f"downs={len(w.driver.downs('ctrl'))}")
    check("C6 重新按下后刷新下次松手时刻", w._attack_repress_at > 0.0)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. Humanizer.gauss_range 分布 ---")
    from src.core.humanize import Humanizer
    h = Humanizer(seed=7)
    lo, hi = 2.5, 6.0
    vals = [h.gauss_range(lo, hi) for _ in range(4000)]
    check("D1 全部落在 [lo, hi]", all(lo - 1e-9 <= v <= hi + 1e-9 for v in vals),
          f"min={min(vals):.2f} max={max(vals):.2f}")
    mid_lo = lo + (hi - lo) * 0.3
    mid_hi = lo + (hi - lo) * 0.7
    mid = sum(1 for v in vals if mid_lo <= v <= mid_hi) / len(vals)
    tails = (sum(1 for v in vals if v < lo + (hi - lo) * 0.15)
             + sum(1 for v in vals if v > hi - (hi - lo) * 0.15)) / len(vals)
    check("D2 中间高（中段占比 > 45%）", mid > 0.45, f"mid={mid:.2%}")
    check("D3 两头低（尾部合计 < 35%）", tails < 0.35, f"tails={tails:.2%}")

    # attack_interval 传区间 → 走 gauss_range
    iv = [h.attack_interval(0.65, [0.45, 0.85]) for _ in range(200)]
    check("D4 attack_interval(range) 落在区间内",
          all(0.45 - 1e-9 <= v <= 0.85 + 1e-9 for v in iv),
          f"min={min(iv):.2f} max={max(iv):.2f}")
    base_only = h.attack_interval(0.65)
    check("D5 attack_interval(base) 旧行为仍可用", 0.08 <= base_only <= 1.0,
          f"={base_only:.3f}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. tap 模式保持原样 ---")
    w = make_bot("tap")
    w.cfg["attack_hold_human"]["tap_interval_range"] = [0.05, 0.08]
    w.cfg["attack_use_range"] = True
    mob = Mob()
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.20:
        w._attack(mob, 20.0)
        time.sleep(0.01)
        n += 1
    downs = w.driver.downs("ctrl")
    check("E1 tap 模式会多次点按", len(downs) >= 2, f"downs={len(downs)}")
    check("E2 tap 模式不进入长按", w._holding_attack is False, f"holding={w._holding_attack}")

    # 不传 attack_use_range 时也仍在跑（用旧 base 逻辑），不应崩
    w2 = make_bot("tap")
    w2._attack(mob, 20.0)
    check("E3 tap 模式不崩", True)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
