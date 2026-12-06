"""test_c245_fence_route.py - C-245 三项优化的离线单测

覆盖：
  A. `_world_fence()` 回撤滞回：越界后必须在 `margin + fence_release_extra_px` 内
     才解除；只退回 1px 仍然拦截
  B. `lock_direct_route=True` 时主爬绳边失败 2 次也不会被重罚成绕路；
     关闭时会被重罚（对照）
  C. `_recover_clear_attack()`：离目标绳 > `recover_clear_rope_radius_px` 不攻击；
     进入范围内且地面阶段才触发

运行：python tests/test_c245_fence_route.py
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
    def __init__(self, nid, x_min, x_max, y):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.length = float(x_max) - float(x_min)

    @property
    def center_x(self):
        return (self.x_min + self.x_max) / 2.0

    def surface_y_at(self, x):
        return self.y


class Graph:
    def __init__(self, nodes, edges=None):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}
        self._edges = edges or {}

    def get_edges_from(self, pid):
        return self._edges.get(int(pid), ())

    def walk_siblings(self, pid, wx):
        return {int(pid)}

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        ys = [n.y for n in self.nodes.values()]
        return (min(xs), max(xs), min(ys), max(ys))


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


class Snap:
    def __init__(self, world_x=0.0, world_y=0.0, pid=1, locate_ok=True,
                 anchor=(400, 500), mobs=None):
        self.world_x = world_x
        self.world_y = world_y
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
    def __init__(self, cx=500, cy=500, name="野狼"):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = 0.9


def make_bot(pid=1, nodes=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "ctrl", "attack_mode": "hold",
             "fence_margin_px": 65, "fence_release_extra_px": 70,
             "recover_clear_mobs": True, "recover_clear_cooldown_sec": 1.8,
             "recover_clear_rope_radius_px": 180,
             "level_band_px": 70,
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"}}
    w.graph = Graph(nodes or [Node(1, 0.0, 1000.0, 500.0)])
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.fence_margin = 65
    w._fence_jitter = 0
    w._wfence_active = False
    w._wfence_dir = None
    w.facing = "right"
    w.driver = RecDriver()
    w.dry_run = False
    w.actions = 0
    w.state = "PATROL"
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._held_dir = None
    w._held_attack_key = None
    w._holding_attack = False
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._recover_clear_cd = 0.0
    w._recover_clear_total = 0
    w._platform_now = lambda snap: snap.platform_id
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._hold_dir = lambda d: setattr(w, "_held_dir", d)
    w._set_state = lambda st, why="": setattr(w, "state", st)
    w._key_down = lambda k: w.driver.key_down(k)
    w._key_up = lambda k: w.driver.key_up(k)
    w._tap_async = lambda k, ms=70: w.driver.press_key(k, ms)
    w._release_attack = lambda: None
    w._is_filtered_mob = lambda m: False
    w._same_level_targets = lambda snap: list(snap.monsters or [])
    w._focus_if_needed = lambda: None
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 世界围栏回撤滞回 ---")
    w = make_bot()
    # 平台 [0,1000]，margin=65 → 安全区 [65,935]；滞回需退回 [135,865]
    s_in = Snap(world_x=500.0)
    check("A1 中心区不拦截", w._world_fence(s_in) is False)

    s_edge = Snap(world_x=20.0)             # 越界
    check("A2 越界被拦截", w._world_fence(s_edge) is True)
    check("A3 进入锁定态", w._wfence_active is True)
    check("A4 状态切 FENCE", w.state == "FENCE", f"state={w.state}")

    # 只退回 1px（x=66，在安全区 [65,935] 内但不在滞回区 [135,865]）
    s_back1 = Snap(world_x=66.0)
    check("A5 只退回 1px 仍拦截", w._world_fence(s_back1) is True,
          f"active={w._wfence_active}")
    check("A6 仍处锁定态", w._wfence_active is True)

    # 退到 140（≥135）→ 解除
    s_ok = Snap(world_x=140.0)
    check("A7 退到 margin+extra 内 → 解除", w._world_fence(s_ok) is False)
    check("A8 锁定态清空", w._wfence_active is False)
    check("A9 打了解除日志", any("解除围栏" in m for m in w.logs), f"{w.logs[-1:]}")

    # 平台中心附近也算安全（x=500，距中心 0）
    w2 = make_bot()
    w2._world_fence(Snap(world_x=990.0))
    check("A10 右越界拦截", w2._world_fence(Snap(world_x=990.0)) is True)
    check("A11 回到中心附近解除", w2._world_fence(Snap(world_x=500.0)) is False)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. lock_direct_route 不让主爬绳边被重罚 ---")
    from src.engine.path_fsm import PathFSM

    def hop(act, f, t, rope=None):
        e = type("E", (), {"action": act, "from_id": f, "to_id": t,
                           "trigger_x": 200.0, "cost": 1.0, "ladder_id": None})()
        if rope is not None:
            e.rope_world_x = rope
        return e

    g = Graph([Node(1, 0.0, 900.0, 500.0), Node(6, 0.0, 900.0, 100.0),
               Node(9, 500.0, 900.0, -200.0), Node(10, 0.0, 400.0, 90.0),
               Node(11, 0.0, 400.0, 80.0)],
              edges={1: [hop("JUMP_CLIMB_ROPE_UP", 1, 6, rope=300.0),
                         hop("JUMP_CLIMB_ROPE_UP", 1, 10, rope=320.0),
                         hop("JUMP_CLIMB_ROPE_UP", 1, 11, rope=340.0)]})

    class F(PathFSM):
        def __init__(self, lock=False):
            self.graph = g
            self.target_pid = 6
            self._fails = {}
            self._blocked = set()
            self._pen_cache = {}
            self.lock_direct_route = lock

        def _feasible(self, edge):
            return True

        def _layer_switch_penalty(self, edge):
            return 0.0

    e = hop("JUMP_CLIMB_ROPE_UP", 1, 6, rope=300.0)
    f_on = F(lock=True)
    key = f_on._edge_key(e)
    f_on._fails[key] = 2
    pen_on = f_on.edge_penalty(e)
    check("B1 锁定模式下失败 2 次惩罚很小", pen_on <= 18.0 + 1e-6, f"pen={pen_on}")
    check("B2 不会被拉到 120/5000", pen_on < 120.0, f"pen={pen_on}")

    f_off = F(lock=False)
    f_off._fails[key] = 2
    pen_off = f_off.edge_penalty(e)
    check("B3 关闭时按正常分级 +45", abs(pen_off - 45.0) < 1e-6, f"pen={pen_off}")
    check("B4 锁定比不锁定便宜得多", pen_on < pen_off, f"{pen_on} vs {pen_off}")

    # 主绳识别
    check("B5 _is_main_rope 命中爬绳边", f_on._is_main_rope(e) is True)
    walk_e = hop("WALK_RIGHT", 1, 6)
    check("B6 _is_main_rope 不认走路边", f_on._is_main_rope(walk_e) is False)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 清路攻击只在目标绳附近 ---")
    # 造一个 ground WALK 的 PathFSM 桩，边是爬绳，绳在 x=300
    class Edge:
        action = "JUMP_CLIMB_ROPE_UP"
        rope_world_x = 300.0

    class PF:
        def __init__(self):
            self.state = "WALK"
            self.edge = Edge()
            self.st = type("S", (), {"rope_world_x": 300.0})()
            self.climb = None

    w = make_bot()
    w.path_fsm = PF()
    w.climb_sess = None
    w._recover_active = True
    now = time.perf_counter()

    far = Snap(world_x=800.0, mobs=[Mob(460, 500)])     # 距绳 500px
    check("C1 离绳 500px 不清路", w._recover_clear_attack(far, now) is False)

    near = Snap(world_x=350.0, mobs=[Mob(460, 500)])    # 距绳 50px
    check("C2 离绳 50px 触发清路", w._recover_clear_attack(near, now + 2.0) is True)

    # 空中阶段绝不触发
    w2 = make_bot()
    pf2 = PF()
    pf2.state = "JUMP"
    w2.path_fsm = pf2
    w2._recover_active = True
    check("C3 JUMP 阶段不触发",
          w2._recover_clear_attack(Snap(world_x=350.0, mobs=[Mob(460, 500)]), now) is False)

    # CLIMB + HOLD 不触发；CLIMB + WALK 且近绳 → 触发
    w3 = make_bot()
    pf3 = PF()
    pf3.state = "CLIMB"
    pf3.climb = type("C", (), {"st": type("S", (), {"phase": "HOLD", "rope_world_x": 300.0})()})()
    w3.path_fsm = pf3
    w3._recover_active = True
    check("C4 CLIMB/HOLD 不触发",
          w3._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(460, 500)]), now) is False)

    w4 = make_bot()
    pf4 = PF()
    pf4.state = "CLIMB"
    pf4.climb = type("C", (), {"st": type("S", (), {"phase": "WALK", "rope_world_x": 300.0})()})()
    w4.path_fsm = pf4
    w4._recover_active = True
    check("C5 CLIMB/WALK 且近绳 → 触发",
          w4._recover_clear_attack(Snap(world_x=330.0, mobs=[Mob(460, 500)]), now) is True)
    # 同一场景但离绳远 → 不触发
    w5 = make_bot()
    w5.path_fsm = pf4
    w5._recover_active = True
    check("C6 CLIMB/WALK 但离绳 500px → 不触发",
          w5._recover_clear_attack(Snap(world_x=800.0, mobs=[Mob(460, 500)]), now) is False)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 配置默认值 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    # C-250：margin 从 65 提到 80；C-286 起该值由操作员在网页「虚拟围栏」卡片
    # 自行调整（后端钳位下限 20），这里只做 sanity 检查不再锁死 75~85。
    _m = int(g.get("fence_margin_px", 0))
    check("D1 fence_margin_px ≥ 20（网页可调，钳位下限 20）", _m >= 20, f"={_m}")
    check("D2 fence_release_extra_px = 70", float(g.get("fence_release_extra_px", 0)) == 70.0,
          f"={g.get('fence_release_extra_px')}")
    # C-246 把默认半径从 180 收到 110（只在紧邻目标绳时清路）
    check("D3 recover_clear_rope_radius_px = 110",
          float(g.get("recover_clear_rope_radius_px", 0)) == 110.0,
          f"={g.get('recover_clear_rope_radius_px')}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
