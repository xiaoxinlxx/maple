"""test_c252_recover_nofight.py - C-252 回位期间完全不打怪 + 扫绳保持收紧

覆盖：
  A. `grind.recover_clear_mobs=False` / `recover_clear_mode="off"`：
     `_recover_clear_attack()` 一律返回 False（不打断 PathFSM 走位与跳绳）
  B. 进入 RECOVER 前 `_recover_reset_combat()`：松攻击键（含待释放队列）、松方向键、
     清 ChaseLock（abort/idle_clear/cast_until/side）、清目标锁与 ChaseLock 计数器
  C. `_tick` 中 `path_fsm` 分支早于打怪/追击判定（源码顺序断言）
  D. `ClimbSession` 扫绳重抓分支（`_grab_retry > 0`）`air_hold_sec` ≤ 0.20 且 ≥ 0.14，
     正常首次起跳分支仍保留 [0.12, 0.28]

运行：python tests/test_c252_recover_nofight.py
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

    def find_path(self, a, b):
        return [(a, b, "JUMP_CLIMB_ROPE_UP", 1)] if int(a) != int(b) else []


class RecDriver:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=60):
        self.events.append(("press", k))

    def ups(self, key=None):
        return [k for a, k in self.events if a == "up" and (key is None or k == key)]


class Snap:
    def __init__(self, world_x=500.0, pid=1, locate_ok=True, anchor=(400, 500), mobs=None):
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
        self.cast_until = 999.0
        self.side = "right"
        self.aborted = 0
        self.idled = 0

    def note_attack(self, now):
        self.cast_until = float(now) + 0.35

    def abort(self, now):
        self.aborted += 1
        self.side = None
        return True

    def idle_clear(self, *a, **k):
        self.idled += 1
        self.side = None
        return True


def make_bot(cfg_extra=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    from src.core.humanize import Humanizer
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "ctrl", "attack_mode": "hold",
             "attack_interval_sec": 0.65,
             "fence_margin_px": 80, "fence_release_extra_px": 70, "fence_lag_lead_px": 20,
             "custom_fence_bounds": {},
             "recover_clear_mobs": False, "recover_clear_mode": "off",
             "recover_clear_max_sec": 4.5, "recover_clear_confirm_sec": 0.25,
             "recover_clear_cooldown_sec": 1.8, "recover_clear_rope_radius_px": 110,
             "level_band_px": 70, "attack_empty_grace_ms": 100, "safe_margin": 25,
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"}}
    if cfg_extra:
        w.cfg.update(cfg_extra)
    w.graph = Graph([Node(6, 372.0, 1061.0), Node(1, -1345.0, 1794.0)])
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.fence_margin = 80
    w._fence_jitter = 0
    w.fence_left_margin = 0
    w.fence_right_margin = 0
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
    w._held_dir = "right"
    w._turn_pending_dir = "left"
    w._holding_attack = True
    w._held_attack_key = "ctrl"
    w._pending_release = [(time.perf_counter() + 3.0, "ctrl"),
                          (time.perf_counter() + 3.0, "left")]
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._attack_repress_at = 0.0
    w._attack_last_hit_at = time.perf_counter()
    w._recover_active = False
    w._recover_fail = 0
    w._recover_since = None
    w._recover_cooldown_until = 0.0
    w.path_fsm = None
    w._target_lock = "野狼@(400,500)"
    w._last_target = "野狼"
    w._chase_side_empty_n = 5
    w._chase_cd_skips = 3
    w._chase = CK()
    w.human = Humanizer()
    w.last_box = None
    w._recover_clear_cd = 0.0
    w._recover_clear_last_at = 0.0
    w._recover_clear_total = 0
    w._recover_clearing = False
    w._recover_clear_started_at = 0.0
    w._recover_clear_until = 0.0
    w._recover_clear_idle_since = 0.0
    w._recover_clear_next_tap = 0.0
    w._platform_now = lambda snap: snap.platform_id
    w._world_fn = lambda: (700.0, -216.0)
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._hold_dir = lambda d: setattr(w, "_held_dir", d)
    w._set_state = lambda st, why="": setattr(w, "state", st)
    w._key_down = lambda k: w.driver.key_down(k)
    w._key_up = lambda k: w.driver.key_up(k)
    w._tap_async = lambda k, ms=70: w.driver.press_key(k, ms)
    w._is_filtered_mob = lambda m: False
    w._same_level_targets = lambda snap: list(snap.monsters or [])
    w._focus_if_needed = lambda: None
    w._platform_cands = lambda x, y: "#1"
    w.start_path = lambda pid: True          # 不让真 PathFSM 启动
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. mode=off / recover_clear_mobs=False → 不清场 ---")

    class Edge:
        action = "JUMP_CLIMB_ROPE_UP"
        rope_world_x = 300.0

    class PF:
        def __init__(self):
            self.state = "CLIMB"
            self.edge = Edge()
            self.st = type("S", (), {"rope_world_x": 300.0})()
            self.climb = type("C", (), {
                "st": type("S", (), {"phase": "WALK", "rope_world_x": 300.0})(),
                "_grab_retry": 0})()

    for label, extra in (("mode=off", {"recover_clear_mode": "off",
                                        "recover_clear_mobs": True}),
                         ("recover_clear_mobs=False", {"recover_clear_mode": "clear_all",
                                                       "recover_clear_mobs": False})):
        w = make_bot(extra)
        w.path_fsm = PF()
        w._recover_active = True
        snap = Snap(world_x=320.0, mobs=[Mob()])
        r = w._recover_clear_attack(snap, time.perf_counter())
        check(f"A {label} → 返回 False（不打断 PathFSM）", r is False, f"r={r}")
        check(f"A {label} → 没进入清场", w._recover_clearing is False)
        # 允许"兜底松键"的 key_up，但**不允许**任何新的按下/点按（= 不打怪）
        _downs = [e for e in w.driver.events if e[0] in ("down", "press")]
        check(f"A {label} → 没有任何攻击按下/点按（不打怪）",
              not _downs, f"{w.driver.events}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 进入 RECOVER 前清干净战斗状态 ---")
    w = make_bot()
    snap = Snap(world_x=700.0, pid=1)         # 当前 #1 ≠ home #6 → 触发回位
    w._recover_since = time.perf_counter() - 1.0   # 过防抖
    handled = w._recover_step(snap)
    check("B1 触发 RECOVER", handled is True, f"{handled}")
    check("B2 _recover_active 置位", w._recover_active is True)
    check("B3 松了攻击键（key_up ctrl）", bool(w.driver.ups("ctrl")),
          f"{w.driver.ups('ctrl')}")
    check("B4 _holding_attack 清零", w._holding_attack is False)
    check("B5 待释放队列里的攻击键被清",
          not any(k == "ctrl" for _t, k in w._pending_release), f"{w._pending_release}")
    check("B6 方向键被松（_held_dir=None）", w._held_dir is None, f"{w._held_dir}")
    check("B7 ChaseLock.abort 被调用", w._chase.aborted >= 1, f"{w._chase.aborted}")
    check("B8 ChaseLock.idle_clear 被调用", w._chase.idled >= 1, f"{w._chase.idled}")
    check("B9 cast_until 归零", float(w._chase.cast_until) == 0.0,
          f"{w._chase.cast_until}")
    check("B10 ChaseLock.side 清空", w._chase.side is None, f"{w._chase.side}")
    check("B11 _target_lock 清空", w._target_lock is None, f"{w._target_lock}")
    check("B12 _last_target 清空", w._last_target is None, f"{w._last_target}")
    check("B13 _chase_side_empty_n 归零", w._chase_side_empty_n == 0,
          f"{w._chase_side_empty_n}")
    check("B14 打了'回位期间不打怪'日志",
          any("回位期间不打怪" in m for m in w.logs), f"{w.logs[-1:]}")
    check("B15 状态切 RECOVER", w.state == "RECOVER", w.state)

    # 已有 path_fsm 时不重复 reset（走"交给它"分支）
    w2 = make_bot()
    w2._recover_active = True
    w2.path_fsm = object()
    w2._recover_since = time.perf_counter() - 1.0
    handled2 = w2._recover_step(Snap(world_x=700.0, pid=1))
    check("B16 PathFSM 已在跑 → 本 tick 交给它", handled2 is True)
    check("B17 该分支不重复 reset（_holding_attack 保持原样）",
          w2._holding_attack is True)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. _tick 顺序：path_fsm 早于打怪/追击 ---")
    import inspect
    from src.engine.grind_bot import ControlWorker
    src = inspect.getsource(ControlWorker._tick)
    i_pf = src.index("if self.path_fsm is not None:")
    i_atk = src.index("# —— 攻击范围判定")
    i_appr = src.index("_approach_step") if "_approach_step" in src else i_atk
    check("C1 path_fsm 分支早于攻击判定", i_pf < i_atk, f"pf@{i_pf} atk@{i_atk}")
    check("C2 path_fsm 分支早于追击", i_pf < i_appr, f"pf@{i_pf} appr@{i_appr}")
    check("C3 path_fsm 分支里先问清场再交权",
          "_recover_clear_attack(snap, now)" in src[i_pf:i_pf + 900],
          src[i_pf:i_pf + 120].replace("\n", " "))


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 扫绳重抓 air_hold_sec ≤ 0.20 ---")
    from src.engine.climb_fsm import ClimbCfg, ClimbSession

    class N:
        def __init__(self, nid, x_min, x_max, y=500.0):
            self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
            self.length = float(x_max) - float(x_min)

        @property
        def center_x(self):
            return (self.x_min + self.x_max) / 2.0

        def surface_y_at(self, x):
            return self.y

    class G:
        def __init__(self, ns):
            self.nodes = {n.id: n for n in ns}
            self.ladder_ropes = {}

        def get_edges_from(self, pid):
            return ()

        def walk_siblings(self, pid, wx):
            return {int(pid)}

    class RC2:
        jump_key = "alt"

        def __init__(self, g, world):
            self.drv = RecDriver()
            self.graph = g
            self.feet_offset_world = 38.0

        def platform_of(self, w, prefer_pid=None, to_id=None):
            return 6

    def mk(world=(700.0, -216.0), rope=787.0):
        g = G([N(6, 372.0, 1061.0)])
        rc = RC2(g, world)
        logs = []
        s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
        s.logs = logs
        s.start(rope, gap_px=200.0)
        s._world = lambda: tuple(world)
        s._sense = lambda now: (type("A", (), {"x": 660.0, "y": 400.0,
                                              "__getitem__": lambda self, i: (660.0, 400.0)[i]})(),
                                type("R", (), {"x": 660.0})(), tuple(world))
        s.st.held_dir = None
        s.st.phase = "JUMP"
        s.st.t_phase = 0.0
        s._settle_done = True
        s._micro_done_at = 0.0
        s._off_edge_dx = 0.0
        s._pending_air_key = None
        s._air_hold_sec = 0.17
        s._jump_screen_diff = None
        s._jump_world_resid = 0.0
        return s

    now = time.perf_counter()
    for retry, prev in ((1, "right"), (2, "left"), (3, "right")):
        s = mk()
        s._grab_retry = retry
        s._scan_prev_dir = prev
        s._visual_dx = lambda *a, **k: None
        s.st.t_phase = now - 1.0
        s._settle_started_at = now - 1.0
        s._tick_jump(now)
        check(f"D retry={retry} air_hold_sec ≤ 0.20",
              float(s._air_hold_sec) <= 0.20 + 1e-9, f"{s._air_hold_sec:.3f}s")
        check(f"D retry={retry} air_hold_sec ≥ 0.14",
              float(s._air_hold_sec) >= 0.14 - 1e-9, f"{s._air_hold_sec:.3f}s")

    # 首次起跳分支（C-256 起也收紧）
    s2 = mk()
    s2._grab_retry = 0
    s2._visual_dx = lambda *a, **k: -30.0
    s2.st.t_phase = now - 1.0
    s2._settle_started_at = now - 1.0
    s2._tick_jump(now)
    check("D 首次起跳 air_hold_sec 已收紧到 ≤0.20",
          float(s2._air_hold_sec) <= 0.20 + 1e-9, f"{s2._air_hold_sec:.3f}s")

    # 源码断言：扫绳分支走 `_air_hold_for()`（C-298 起时长由"目标横移"收口，
    # 0.14/0.20 的带宽搬进了 `_air_hold_for` 本体；短距 ≤24px 允许下探到 0.08~0.13s）
    import inspect
    src = inspect.getsource(ClimbSession._tick_jump)
    check("D 源码扫绳分支走 _air_hold_for",
          "self._air_hold_for(_pwant, _fhold, _pkind)" in src, "未找到")
    # C-256：首跳也收紧到 ≤0.20（与扫绳对齐，避免 280ms 飞越绳轴）
    check("D 首跳分支走 _air_hold_for(_pw3, _fhold2, _psrc3)",
          "self._air_hold_for(\n                                        _pw3, _fhold2, _psrc3)"
          in src or "_air_hold_for(" in src and "_pw3, _fhold2, _psrc3" in src)
    check("D 受击无敌帧快抓仍在（settle 0.04 / prehold 0.06）",
          "settle = 0.04 if _in_iframe else 0.18" in src
          and "prehold = 0.06 if _in_iframe else" in src)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. config.json 生效 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    check("E1 recover_clear_mobs = False", g.get("recover_clear_mobs") is False,
          f"={g.get('recover_clear_mobs')}")
    check("E2 recover_clear_mode = off", str(g.get("recover_clear_mode")) == "off",
          f"={g.get('recover_clear_mode')}")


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
