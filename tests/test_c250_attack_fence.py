"""test_c250_attack_fence.py - C-250 攻击卡键 + 跨平台追怪拦截的离线单测

覆盖：
  A. `_release_attack()` 漏松键修复：`tap_burst` 排了待释放但尚未到点时切状态，
     必须**真的**发 `key_up(attack_key)`，并清掉 `_pending_release` 里的攻击键
  B. 贴崖保护触发时同步释放攻击键；`stop()` 兜底松攻击键 + 方向键 + 清空待释放队列
  C. `_recover_clear_attack` 提前退出（离开地面 / 超绳半径 / 无锚点）都会松攻击键
  D. `_approach_blocked_by_fence` 世界坐标版：目标在隔壁台子 → 拦；贴围栏 → 拦并放弃
     ChaseLock；围栏内 → 放行
  E. `_edge_guard` 与统一围栏边界一致（不再用 safe_margin=25）
  F. `_world_fence` 方向滞后前瞻只在"入栏判定"生效，不污染滞回解除

运行：python tests/test_c250_attack_fence.py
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


class Node:
    def __init__(self, nid, x_min, x_max, y=500.0):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.length = float(x_max) - float(x_min)

    @property
    def center_x(self):
        return (self.x_min + self.x_max) / 2.0

    def surface_y_at(self, x):
        return self.y


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return ()

    def walk_siblings(self, pid, wx):
        return {int(pid)}


class RecDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k))

    def downs(self, key=None):
        return [k for a, k in self.events if a == "down" and (key is None or k == key)]

    def ups(self, key=None):
        return [k for a, k in self.events if a == "up" and (key is None or k == key)]


class Snap:
    def __init__(self, world_x=500.0, pid=6, locate_ok=True, anchor=(400, 500), mobs=None):
        self.world_x = world_x
        self.world_y = 0.0
        self.platform_id = pid
        self.map_platform_id = pid
        self.locate_ok = locate_ok
        self.player_anchor = anchor
        self.monsters = mobs or []
        self.frame_hw = (768, 1366)
        self.platform_bounds = (100, 900, "map")
        self.dead = False
        self.dot_norm = (0.5, 0.5)
        self.ts = time.perf_counter()


class Mob:
    def __init__(self, cx=380, cy=500, name="野狼"):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = 0.9


class CK:
    def __init__(self):
        self.cast_until = 0.0
        self.side = None
        self.notes = 0

    def note_attack(self, now):
        self.notes += 1
        self.cast_until = float(now) + 0.35

    def idle_clear(self, *a, **k):
        return False


def make_bot(cfg_extra=None, nodes=None, margin=80):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    from src.core.humanize import Humanizer
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "ctrl", "attack_mode": "hold",
             "attack_interval_sec": 0.65,
             "fence_margin_px": margin, "fence_release_extra_px": 70,
             "fence_lag_lead_px": 20,
             "fence_left_margin_px": None, "fence_right_margin_px": None,
             "custom_fence_bounds": {},
             "recover_clear_mobs": True, "recover_clear_mode": "clear_all",
             "recover_clear_max_sec": 4.5, "recover_clear_confirm_sec": 0.25,
             "recover_clear_cooldown_sec": 1.8, "recover_clear_rope_radius_px": 110,
             "level_band_px": 70, "attack_empty_grace_ms": 100, "safe_margin": 25,
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"},
             "attack_hold_human": {"repress_interval_range": [0.8, 1.8],
                                   "release_ms_range": [45, 110],
                                   "tap_burst_prob": 1.0,
                                   "tap_interval_range": [0.45, 0.85]}}
    if cfg_extra:
        w.cfg.update(cfg_extra)
    w.graph = Graph(nodes or [Node(6, 372.0, 1061.0), Node(1, -1345.0, 1794.0)])
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.fence_margin = margin
    w._fence_jitter = 0
    w.fence_left_margin = int(w.cfg.get("fence_left_margin_px") or 0)
    w.fence_right_margin = int(w.cfg.get("fence_right_margin_px") or 0)
    w._fence_override = None
    w._fence_override_pid = None
    w._wfence_active = False
    w._wfence_pid = None
    w._wfence_dir = None
    w._fence_released_at = 0.0
    w._stuck_mark = None
    w.facing = "right"
    w.driver = RecDriver()
    w.dry_run = False
    w.actions = 0
    w.state = "PATROL"
    w.home_pid = 6
    w.map_id = "211040000"
    w.dbg = {}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._held_dir = None
    w._turn_pending_dir = None
    w._holding_attack = False
    w._held_attack_key = None
    w._pending_release = []
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._attack_repress_at = 0.0
    w._attack_last_hit_at = 0.0
    w._recover_active = True
    w._recover_clear_cd = 0.0
    w._recover_clear_last_at = 0.0
    w._recover_clear_total = 0
    w._recover_clearing = False
    w._recover_clear_started_at = 0.0
    w._recover_clear_until = 0.0
    w._recover_clear_idle_since = 0.0
    w._recover_clear_next_tap = 0.0
    w._chase = CK()
    w.human = Humanizer()
    w.last_box = None
    w._prof = {}
    w._platform_now = lambda snap: snap.platform_id
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._hold_dir = lambda d: setattr(w, "_held_dir", d)
    w._set_state = lambda st, why="": setattr(w, "state", st)
    w._key_down = lambda k: w.driver.key_down(k)
    w._key_up = lambda k: w.driver.key_up(k)
    w._tap_async = lambda k, ms=70: w.driver.press_key(k, ms)
    w._is_filtered_mob = lambda m: False
    w._same_level_targets = lambda snap: list(snap.monsters or [])
    w._focus_if_needed = lambda: None
    w._world_bounds_ok = lambda snap: bool(getattr(snap, "locate_ok", False))
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. _release_attack 不再漏松键 ---")
    # A1: tap_burst 排了定时松开但还没到点（_holding_attack 仍是 False）
    w = make_bot()
    k = str(w.cfg["attack_key"])
    w._pending_release = [(time.perf_counter() + 0.5, k)]
    w._holding_attack = False
    w._held_attack_key = None
    w._release_attack()
    check("A1 待释放队列里有攻击键 → 仍发 key_up",
          bool(w.driver.ups(k)), f"ups={w.driver.ups(k)}")
    check("A2 待释放队列里已清掉攻击键",
          not any(kk == k for _t, kk in w._pending_release), f"{w._pending_release}")

    # A3: _held_attack_key 非空但 _holding_attack=False（半状态）
    w2 = make_bot()
    w2._held_attack_key = k
    w2._holding_attack = False
    w2._release_attack()
    check("A3 _held_attack_key 非空也会松", bool(w2.driver.ups(k)), f"{w2.driver.ups(k)}")

    # A4: 正常长按态
    w3 = make_bot()
    w3._holding_attack = True
    w3._held_attack_key = k
    w3._release_attack()
    check("A4 长按态松键", bool(w3.driver.ups(k)))
    check("A5 松后状态清空",
          w3._holding_attack is False and w3._held_attack_key is None
          and w3._attack_resume_at == 0.0 and w3._attack_burst_left == 0)

    # A6: 完全没按着时不应该乱发 key_up
    w4 = make_bot()
    w4._release_attack()
    check("A6 没按着时不发多余 key_up", not w4.driver.ups(k), f"{w4.driver.events}")

    # A7: tap_burst 真实流程 —— 按下后立刻切状态
    w5 = make_bot()
    t = time.perf_counter()
    w5._attack_hold_tick(t)          # 首次按下 + 可能排 burst
    held = w5._holding_attack or bool(w5._pending_release)
    check("A7 前置：按下或有待释放", held, f"hold={w5._holding_attack} pend={w5._pending_release}")
    n_up0 = len(w5.driver.ups(k))
    w5._release_attack()
    check("A8 立刻切状态也真松键", len(w5.driver.ups(k)) > n_up0,
          f"{n_up0}→{len(w5.driver.ups(k))}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 贴崖保护 / stop() 兜底 ---")
    import inspect
    from src.engine.grind_bot import ControlWorker
    src_tick = inspect.getsource(ControlWorker._tick)
    i = src_tick.index("[fence] 贴崖")
    seg = src_tick[i:i + 600]
    check("B1 贴崖分支调用了 _release_attack",
          "_release_attack()" in seg, seg[:100].replace("\n", " "))
    check("B2 贴崖分支也松方向键", "_release_moves()" in seg)

    src_stop = inspect.getsource(ControlWorker.stop)
    check("B3 stop() 调 _release_attack", "_release_attack()" in src_stop)
    check("B4 stop() 调 _release_moves", "_release_moves()" in src_stop)
    check("B5 stop() 清空待释放队列", "_pending_release" in src_stop)

    # stop() 行为验证（用桩驱动）
    w = make_bot()
    k = str(w.cfg["attack_key"])
    w._holding_attack = True
    w._held_attack_key = k
    w._held_dir = "right"
    w._pending_release = [(time.perf_counter() + 1.0, k),
                          (time.perf_counter() + 1.0, "left")]
    w._stopped = type("E", (), {"set": lambda self: setattr(self, "v", True)})()
    w.stop()
    check("B6 stop() 松了攻击键", bool(w.driver.ups(k)), f"{w.driver.ups(k)}")
    check("B7 stop() 松了方向键", bool(w.driver.ups("left")), f"{w.driver.ups('left')}")
    check("B8 stop() 清空待释放", w._pending_release == [], f"{w._pending_release}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 清场提前退出会松键 ---")

    class Edge:
        action = "JUMP_CLIMB_ROPE_UP"
        rope_world_x = 300.0

    class PF:
        def __init__(self, state="CLIMB", phase="WALK"):
            self.state = state
            self.edge = Edge()
            self.st = type("S", (), {"rope_world_x": 300.0})()
            self.climb = type("C", (), {
                "st": type("S", (), {"phase": phase, "rope_world_x": 300.0})(),
                "_grab_retry": 0})()

    k = "ctrl"
    # 进入清场 → 离开地面阶段 → 必须松键
    w = make_bot()
    w.path_fsm = PF(state="CLIMB", phase="WALK")
    t = time.perf_counter()
    w._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob()]), t)
    check("C1 进入清场后按着攻击键", w._holding_attack is True or w._pending_release,
          f"hold={w._holding_attack} pend={w._pending_release}")
    w.path_fsm = PF(state="JUMP", phase="HOLD")
    r = w._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob()]), t + 0.1)
    check("C2 离开地面阶段返回 False", r is False)
    check("C3 离开地面阶段松了攻击键", w._holding_attack is False
          and bool(w.driver.ups(k)), f"ups={w.driver.ups(k)}")

    # 超出绳半径 → 松键
    w2 = make_bot()
    w2.path_fsm = PF()
    w2._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob()]), t)
    r2 = w2._recover_clear_attack(Snap(world_x=800.0, mobs=[Mob()]), t + 0.1)
    check("C4 超绳半径返回 False", r2 is False)
    check("C5 超绳半径松了攻击键", w2._holding_attack is False and bool(w2.driver.ups(k)))

    # 无锚点 → 松键
    w3 = make_bot()
    w3.path_fsm = PF()
    w3._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob()]), t)
    s_none = Snap(world_x=320.0, mobs=[Mob()])
    s_none.player_anchor = None
    r3 = w3._recover_clear_attack(s_none, t + 0.1)
    check("C6 无锚点返回 False", r3 is False)
    check("C7 无锚点也松了攻击键", w3._holding_attack is False and bool(w3.driver.ups(k)))


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 跨平台 / 贴边追怪拦截 ---")
    w = make_bot()
    # 角色在 #6 (372~1061)，围栏 lo=452 hi=981（margin 80）
    # 目标在隔壁台子：屏幕 +250px，世界 x = 700+250 = 950 → 仍在台内
    snap = Snap(world_x=700.0, anchor=(400, 500))
    inside = Mob(cx=650, cy=500)
    check("D1 台内目标放行", w._approach_blocked_by_fence(inside, snap) is False)

    # 目标跨到右隔壁台子：屏幕 +700 → 世界 1400 > 1061+15
    far_right = Mob(cx=1100, cy=500)
    blocked = w._approach_blocked_by_fence(far_right, snap)
    check("D2 跨台（右）目标被拦", blocked is True, f"{blocked}")
    check("D3 打了跨台日志",
          any("跨台" in m for m in w.logs), f"{w.logs[-1:]}")
    check("D4 清掉了 ChaseLock 方向", w._chase.side is None)

    # 目标跨到左隔壁：屏幕 -700 → 世界 0 < 372-15
    w2 = make_bot()
    far_left = Mob(cx=-300, cy=500)
    check("D5 跨台（左）目标被拦",
          w2._approach_blocked_by_fence(far_left, snap) is True)

    # 贴右围栏 + 目标在围栏外但仍在台内 → 拦（防反复横跳）
    w3 = make_bot()
    snap_edge = Snap(world_x=980.0, anchor=(400, 500))     # hi=981，已贴边
    outside_fence = Mob(cx=470, cy=500)                    # 世界 1050 > hi=981，< 1061
    check("D6 贴右围栏 + 目标在围栏外 → 拦",
          w3._approach_blocked_by_fence(outside_fence, snap_edge) is True)
    check("D7 贴右围栏拦下后清了 ChaseLock", w3._chase.side is None)

    # 同样目标但角色不在贴边位置 → 放行
    w4 = make_bot()
    snap_mid = Snap(world_x=600.0, anchor=(400, 500))
    check("D8 未贴边时同目标放行",
          w4._approach_blocked_by_fence(outside_fence, snap_mid) is False)

    # 无 graph 时不误拦
    w5 = make_bot()
    w5.graph = None
    check("D9 无 graph 时走旧逻辑不误拦",
          w5._approach_blocked_by_fence(far_right, snap) is False)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. _edge_guard 与围栏边界一致 ---")
    w = make_bot()          # margin 80 → #6 围栏 [452, 981]
    s = Snap(world_x=985.0)
    s.locate_ok = True
    s.platform_id = 6
    check("E1 世界 x=985 已越右围栏(981) → 拦住",
          w._edge_guard(s, "right") is True)
    s2 = Snap(world_x=975.0)
    s2.locate_ok = True
    s2.platform_id = 6
    check("E2 世界 x=975 在围栏内 → 放行",
          w._edge_guard(s2, "right") is False)
    # 旧逻辑用 safe_margin=25 → 边界 1036，会在 985 放行；新逻辑必须拦
    check("E3 不再用 safe_margin=25（985 < 1036 但已拦）",
          w._edge_guard(s, "right") is True and 985.0 < 1061 - 25)


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 方向滞后前瞻只用于入栏 ---")
    w = make_bot()
    # 按住 right、世界 x=985（未越 981? 985>981 已越，用 970 测）
    s = Snap(world_x=968.0)
    w._held_dir = "right"
    # 970+20 = 988 > 981 → 应提前判越界
    fired = w._world_fence(s)
    check("F1 提前 20px 判越界", fired is True, f"fired={fired}")
    check("F2 记录平台 #6", w._wfence_pid == 6, f"{w._wfence_pid}")

    # 进入围栏后不再加 lead（滞回用原始 wx）
    w2 = make_bot()
    w2._world_fence(Snap(world_x=1000.0))          # 触发
    check("F3 已进入围栏", w2._wfence_active is True)
    # 滞回带 [452+70, 981-70] = [522, 911]
    r = w2._world_fence(Snap(world_x=900.0))       # 900 < 911 → 应解除（不被 lead 干扰）
    check("F4 900 落在滞回带内 → 解除（lead 不干扰滞回）", r is False, f"r={r}")

    # lead=0 时行为不变
    w3 = make_bot(cfg_extra={"fence_lag_lead_px": 0})
    w3._held_dir = "right"
    check("F5 lead=0 时 968 不越界", w3._world_fence(Snap(world_x=968.0)) is False)


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. 配置默认值 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    # C-286：margin 由操作员在网页「虚拟围栏」卡片调整（钳位下限 20），不锁死数值
    _m = int(g.get("fence_margin_px", 0))
    check("G1 fence_margin_px ≥ 20（网页可调，钳位下限 20）", _m >= 20, f"={_m}")
    check("G2 fence_lag_lead_px = 20", float(g.get("fence_lag_lead_px", -1)) == 20.0,
          f"={g.get('fence_lag_lead_px')}")
    check("G3 recover_clear_mode 合法（C-252 默认 off）",
          str(g.get("recover_clear_mode")) in ("off", "clear_all"),
          f"={g.get('recover_clear_mode')}")
    check("G4 approach_ratio 保留", g.get("approach_ratio") is not None,
          f"={g.get('approach_ratio')}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
