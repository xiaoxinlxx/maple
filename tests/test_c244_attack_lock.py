"""test_c244_attack_lock.py - C-244「施法锁无限续期 / 空窗宽限 / 防卡键」离线单测

覆盖：
  A. hold 模式：保持按住期间**不再无限续期** `ChaseLock.cast_until`；只有真正发键的
     tick 才续期（`_attack_hold_tick` 返回 acted）
  B. `attack_empty_grace_ms=100` 空窗宽限：宽限内不松键、超时后立即松开
  C. F7 急停 / `_release_attack()` 能清掉 `_holding_attack` 与 `_pending_release` 里的攻击键
  D. 配置默认值：`attack_empty_grace_ms=100`、`attack_hold_human.repress_interval_range=[0.8,1.8]`

运行：python tests/test_c244_attack_lock.py
"""
from __future__ import annotations

import json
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
    def __init__(self, cx=500, cy=500, name="野狼", score=0.9):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = score


class Snap:
    def __init__(self, mobs=None, anchor=(400, 500)):
        self.monsters = mobs or []
        self.player_anchor = anchor
        self.frame_hw = (768, 1366)
        self.platform_bounds = (100, 900, "map")
        self.dead = False
        self.locate_ok = True
        self.platform_id = 1
        self.map_platform_id = 1
        self.world_x = 400.0
        self.world_y = 500.0
        self.dot_norm = (0.5, 0.5)
        self.ts = time.perf_counter()


def make_bot(mode="hold", cfg_extra=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    from src.core.humanize import Humanizer
    from src.engine.combat_lock import ChaseLock
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {
        "attack_key": "ctrl", "attack_mode": mode, "attack_interval_sec": 0.65,
        "attack_empty_grace_ms": 100,
        "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                   "two_way": False, "min_targets": 1, "mode": "aabb"},
        "level_band_px": 70,
        "attack_hold_human": {"repress_interval_range": [0.8, 1.8],
                              "release_ms_range": [45, 110],
                              "tap_burst_prob": 0.0,
                              "tap_interval_range": [0.45, 0.85]},
    }
    if cfg_extra:
        w.cfg.update(cfg_extra)
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.human = Humanizer()
    w.driver = RecDriver()
    w.dry_run = False
    w.actions = 0
    w.state = "PATROL"
    w.facing = "right"
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.dbg = {}
    w._held_dir = None
    w._turn_pending_dir = None
    w._pending_release = []
    w._pending_actions = []
    w._turn_guard_until = 0.0
    w._turn_blocked = 0
    w._last_attack = 0.0
    w._holding_attack = False
    w._held_attack_key = None
    w._attack_repress_at = 0.0
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._attack_last_hit_at = 0.0
    w._chase = ChaseLock(ttl=3.0, budget=2.5, cast_ms=350.0)
    w._focus_if_needed = lambda: None
    w._publish_cmd_dir = lambda: None
    w._key_down = lambda k: (setattr(w, "actions", w.actions + 1), w.driver.key_down(k))
    w._key_up = lambda k: w.driver.key_up(k)
    w._tap_nb = lambda k, ms=None: w.driver.press_key(k, ms or 60)
    w._tap_async = lambda k, ms=70: (w.driver.key_down(k),
                                     w._pending_release.append(
                                         (time.perf_counter() + ms / 1000.0, k)))
    w._flush_pending_release = lambda now: None
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._is_filtered_mob = lambda m: False
    w._same_level_targets = lambda snap: list(snap.monsters or [])
    w._prefer_locked_side = lambda hits, ax: hits
    w.vision = type("V", (), {"_dialog_need_esc": False})()
    w.path_fsm = None
    w.climb_sess = None
    w.home_pid = None
    w._recover_active = False
    w._world_fence = lambda snap: False
    w._fence_guard = lambda snap: False
    w._platform_now = lambda snap: None
    w._recover_step = lambda snap: False
    w._set_state = lambda st, why="": setattr(w, "state", st)
    w.potions = {"enabled": False}
    w._maybe_drink = lambda snap: None
    w._handle_death = lambda: None
    w._set_vision_climb = lambda *a, **k: None
    w._last_target_at = time.perf_counter()
    w.stats = type("S", (), {"early_fails": 0, "jump_retries": 0,
                             "walk_deviations": 0, "stall_recoveries": 0})()
    w._prof = {}
    w._check_stuck = lambda *a, **k: None
    w._patrol_target = None
    w.fence_margin = 40
    w._fence_jitter = 0
    def _fake_set_state(st, why=""):
        prev = w.state
        w.state = st
        if st != "ATTACK":
            w._release_attack()      # 与真实 _set_state 一致：非 ATTACK 立即松攻击键
        return prev
    w._set_state = _fake_set_state
    w._patrol_step = lambda snap: w._set_state("PATROL", "no target")
    w._approach_step = lambda *a, **k: w._set_state("APPROACH", "chase")
    w._pick_target = lambda hits, ax: hits[0]
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. hold 空转 tick 不再续施法锁 ---")
    w = make_bot("hold")
    mob = Mob()
    now = time.perf_counter()
    # 第一 tick：真正按下 → acted=True → 续期
    w._attack(mob, 20.0)
    cast1 = float(w._chase.cast_until)
    check("A1 首次按下 → 续了施法锁", cast1 > now, f"cast_until-now={cast1-now:.2f}s")

    # 后续 20 个空转 tick（已按住、未到重按时刻）
    for _ in range(20):
        time.sleep(0.005)
        w._attack(mob, 20.0)
    cast2 = float(w._chase.cast_until)
    check("A2 空转 tick 不续期（cast_until 不变）", abs(cast2 - cast1) < 1e-9,
          f"cast1={cast1:.3f} cast2={cast2:.3f}")
    check("A3 仍只按下 1 次", len(w.driver.downs("ctrl")) == 1,
          f"downs={len(w.driver.downs('ctrl'))}")

    # acted 语义直测
    w2 = make_bot("hold")
    w2._attack(mob, 20.0)                 # 首次按下
    acted_idle = w2._attack_hold_tick(time.perf_counter())
    check("A4 空转 tick 返回 acted=False", acted_idle is False, f"acted={acted_idle}")

    # 到点松手那一 tick → acted=True
    w2._attack_repress_at = time.perf_counter() - 0.01
    acted_rel = w2._attack_hold_tick(time.perf_counter())
    check("A5 松手 tick 返回 acted=True", acted_rel is True, f"acted={acted_rel}")

    # 恢复等待期 → acted=False
    w2._attack_resume_at = time.perf_counter() + 1.0
    acted_wait = w2._attack_hold_tick(time.perf_counter())
    check("A6 恢复等待期 acted=False", acted_wait is False, f"acted={acted_wait}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 100ms 空窗宽限 ---")
    w = make_bot("hold")
    now = time.perf_counter()
    w.state = "ATTACK"
    w._attack_last_hit_at = now            # 刚命中
    w._attack(Mob(), 20.0)                 # 起长按
    n_up0 = len(w.driver.ups("ctrl"))
    # 宽限内（50ms 后）没有怪 → 应保持 ATTACK、不松键
    w._tick(Snap(mobs=[]))
    check("B1 宽限内保持 ATTACK", w.state == "ATTACK", f"state={w.state}")
    check("B2 宽限内不松攻击键", len(w.driver.ups("ctrl")) == n_up0,
          f"ups+={len(w.driver.ups('ctrl'))-n_up0}")
    check("B3 记了宽限剩余时间", "attack_grace" in w.dbg, f"dbg={w.dbg.get('attack_grace')}")

    # 超过宽限（200ms 前命中 → 已过期）→ 应切走并松键
    w2 = make_bot("hold")
    w2.state = "ATTACK"
    w2._attack_last_hit_at = time.perf_counter() - 0.2
    w2._attack(Mob(), 20.0)
    w2._tick(Snap(mobs=[]))
    check("B4 超时后不维持 ATTACK", w2.state != "ATTACK", f"state={w2.state}")
    check("B5 超时后攻击键已松", w2._holding_attack is False,
          f"holding={w2._holding_attack}")

    # tap 模式不享受宽限（保持原逻辑）
    w3 = make_bot("tap")
    w3.state = "ATTACK"
    w3._attack_last_hit_at = time.perf_counter()
    w3._tick(Snap(mobs=[]))
    check("B6 tap 模式不走宽限维持", w3.state != "ATTACK", f"state={w3.state}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 防卡键：F7 / release 清攻击键与待释放队列 ---")
    w = make_bot("hold")
    w._attack(Mob(), 20.0)
    w._pending_release.append((time.perf_counter() + 0.5, "ctrl"))
    w._pending_release.append((time.perf_counter() + 0.5, "left"))
    check("C1 前置：已按住 + 待释放含 ctrl",
          w._holding_attack is True and any(k == "ctrl" for _, k in w._pending_release))
    w._release_attack()
    check("C2 _holding_attack 清零", w._holding_attack is False)
    check("C3 _held_attack_key 清零", w._held_attack_key is None)
    check("C4 待释放队列里的 ctrl 被清掉",
          not any(k == "ctrl" for _, k in w._pending_release),
          f"pend={w._pending_release}")
    check("C5 其它键保留", any(k == "left" for _, k in w._pending_release),
          f"pend={w._pending_release}")
    check("C6 发了 key_up", bool(w.driver.ups("ctrl")), f"ups={w.driver.ups('ctrl')}")

    # F7 分支源码里有 _release_attack
    import inspect
    from src.engine.grind_bot import ControlWorker
    src = inspect.getsource(ControlWorker.run)
    check("C7 F7 分支调用 _release_attack", "_release_attack()" in src, "未找到")
    # path_fsm / climb_sess 接管前松键
    src_tick = inspect.getsource(ControlWorker._tick)
    # C-250 改了实现：先问清场，不清场才松键 —— 断言"交权前会松键"这件事仍在
    check("C8 path_fsm 接管前松攻击键",
          ("不由清场接管时" in src_tick and "_release_attack()" in src_tick)
          or "PathFSM 接管前必须先松开攻击键" in src_tick)
    check("C9 climb_sess 接管前松攻击键",
          "爬绳会话接管前先松攻击键" in src_tick)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 配置默认值 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    check("D1 attack_empty_grace_ms = 100",
          float(g.get("attack_empty_grace_ms", 0)) == 100.0,
          f"={g.get('attack_empty_grace_ms')}")
    rr = ((g.get("attack_hold_human") or {}).get("repress_interval_range"))
    # D2（C-323）：不再写死 [0.8, 1.8] —— 该区间是可调参数，写死会在所有者调参后变假红。
    # 只校验结构与合法域：长度 2、0.2s ≤ lo < hi ≤ 10s。
    try:
        _rr_ok = (isinstance(rr, (list, tuple)) and len(rr) == 2
                  and 0.2 <= float(rr[0]) < float(rr[1]) <= 10.0)
    except (TypeError, ValueError):
        _rr_ok = False
    check("D2 repress_interval_range 合法（0.2 ≤ lo < hi ≤ 10 秒）", _rr_ok, f"={rr}")
    check("D3 attack_mode 仍是 hold", g.get("attack_mode") == "hold",
          f"={g.get('attack_mode')}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
