"""test_c246_fence_bounds.py - C-246 三项改造的离线单测

覆盖：
  A. `custom_fence_bounds` 生效 + 超出真实平台时**安全钳位**
  B. 左右不对称 `fence_left_margin_px` / `fence_right_margin_px` + `fence_release_extra_px` 滞回
  C. `recover_clear_rope_radius_px=110`：边界外不清路、边界内清路；
     刚抓空重规划（`_grab_retry>0`）且冷却未过 → 不清路
  D. 围栏解除瞬间不触发 `_check_stuck()` 误判；`ChaseLock` 施法锁内也不判卡

运行：python tests/test_c246_fence_bounds.py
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


class Snap:
    def __init__(self, world_x=0.0, pid=6, locate_ok=True, anchor=(400, 500),
                 mobs=None, dot_norm=(0.5, 0.5)):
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
        self.dot_norm = dot_norm
        self.ts = time.perf_counter()


class Mob:
    def __init__(self, cx=500, cy=500, name="野狼"):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = 0.9


def make_bot(cfg_extra=None, nodes=None, map_id="211040000"):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "ctrl", "attack_mode": "hold",
             "fence_margin_px": 65, "fence_release_extra_px": 70,
             "fence_left_margin_px": None, "fence_right_margin_px": None,
             "custom_fence_bounds": {},
             "recover_clear_mobs": True, "recover_clear_cooldown_sec": 1.8,
             "recover_clear_rope_radius_px": 110,
             "level_band_px": 70, "stuck_check_sec": 1.2,
             "stuck_min_norm": 0.004,
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"}}
    if cfg_extra:
        w.cfg.update(cfg_extra)
    w.graph = Graph(nodes or [Node(6, 0.0, 1000.0)])
    w.map_id = map_id
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.fence_margin = 65
    w._fence_jitter = 0
    w.fence_left_margin = int(w.cfg.get("fence_left_margin_px") or 0)
    w.fence_right_margin = int(w.cfg.get("fence_right_margin_px") or 0)
    w._fence_override = w.cfg.get("_fence_override_pending")
    w._fence_override_pid = None
    w._wfence_active = False
    w._wfence_dir = None
    w._fence_released_at = 0.0
    w._stuck_mark = None
    w._stuck_hits = 0
    w.no_move_events = 0
    w._last_attack = 0.0
    w.facing = "right"
    w.driver = RecDriver()
    w.dry_run = False
    w.actions = 0
    w.state = "PATROL"
    w.dbg = {}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._held_dir = None
    w._holding_attack = False
    w._recover_clear_cd = 0.0
    w._recover_clear_last_at = 0.0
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
    w._check_stuck_impl = None
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. custom_fence_bounds 生效与安全钳位 ---")
    # 平台 [0,1000]，margin=65 → 默认 [65,935]
    w = make_bot()
    pid = 6
    lo, hi, src = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A1 默认用 fence_margin_px", abs(lo - 65) < 1e-6 and abs(hi - 935) < 1e-6,
          f"[{lo},{hi}] src={src}")

    # 合法自定义 [460,960] → 生效（960 < 980 安全上界）
    w.cfg["custom_fence_bounds"] = {"211040000": {"6": [460, 960]}}
    lo2, hi2, src2 = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A2 自定义区间生效", abs(lo2 - 460) < 1e-6 and abs(hi2 - 960) < 1e-6,
          f"[{lo2},{hi2}] src={src2}")
    check("A3 src=custom", src2 == "custom", f"src={src2}")

    # 超界自定义 [-500, 5000] → 与真实安全边界 [20, 980] 取交集
    w.cfg["custom_fence_bounds"] = {"211040000": {"6": [-500, 5000]}}
    lo3, hi3, src3 = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A4 超界被钳到 [20,980]", abs(lo3 - 20) < 1e-6 and abs(hi3 - 980) < 1e-6,
          f"[{lo3},{hi3}]")
    check("A5 不会放出悬崖（lo≥x_min+20）", lo3 >= w.graph.nodes[pid].x_min + 20)
    check("A6 不会放出悬崖（hi≤x_max-20）", hi3 <= w.graph.nodes[pid].x_max - 20)

    # 交集无效（宽度 <40）→ 回退默认
    w.cfg["custom_fence_bounds"] = {"211040000": {"6": [900, 905]}}
    lo4, hi4, src4 = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A7 交集过窄回退默认", abs(lo4 - 65) < 1e-6 and abs(hi4 - 935) < 1e-6,
          f"[{lo4},{hi4}] src={src4}")

    # 平台 id 不匹配 → 不影响
    w.cfg["custom_fence_bounds"] = {"211040000": {"99": [100, 200]}}
    lo5, hi5, _ = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A8 其它平台的自定义不影响本平台", abs(lo5 - 65) < 1e-6, f"lo={lo5}")

    # 地图不匹配 → 不生效
    w.map_id = "101040001"
    w.cfg["custom_fence_bounds"] = {"211040000": {"6": [460, 960]}}
    lo6, _hi6, _ = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A9 其它地图的自定义不生效", abs(lo6 - 65) < 1e-6, f"lo={lo6}")

    # CLI 覆盖
    w.map_id = "211040000"
    w._fence_override = [300.0, 700.0]
    w._fence_override_pid = pid
    lo7, hi7, src7 = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("A10 CLI 覆盖生效", abs(lo7 - 300) < 1e-6 and abs(hi7 - 700) < 1e-6,
          f"[{lo7},{hi7}]")
    check("A11 CLI 覆盖记 src=custom", src7 == "custom", f"src={src7}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 左右不对称 margin + 回撤滞回 ---")
    w = make_bot(cfg_extra={"fence_left_margin_px": 100, "fence_right_margin_px": 40})
    w.fence_left_margin = 100
    w.fence_right_margin = 40
    pid = 6
    lo, hi, src = w._resolve_world_fence_bounds(w.graph.nodes[pid], pid)
    check("B1 左边距 100", abs(lo - 100) < 1e-6, f"lo={lo}")
    check("B2 右边距 40", abs(hi - 960) < 1e-6, f"hi={hi}")
    check("B3 src=asym", src == "asym", f"src={src}")

    # 越界 → 锁定；退回不够 → 仍拦
    check("B4 左侧越界拦截", w._world_fence(Snap(world_x=50.0, pid=pid)) is True)
    check("B5 进入锁定", w._wfence_active is True)
    # 滞回区 = [100+70, 960-70] = [170, 890]，x=150 仍在带内
    check("B6 退回 50px 仍拦截（滞回带内）",
          w._world_fence(Snap(world_x=150.0, pid=pid)) is True)
    # x=200 在 [170,890] 内 → 解除
    check("B7 退到滞回区内解除", w._world_fence(Snap(world_x=200.0, pid=pid)) is False)
    check("B8 锁定清空", w._wfence_active is False)
    check("B9 记了解除时刻", w._fence_released_at > 0.0)

    # 右侧（margin 40 → 安全 hi=960，滞回 hi-70=890）
    w2 = make_bot(cfg_extra={"fence_left_margin_px": 100, "fence_right_margin_px": 40})
    w2.fence_left_margin = 100
    w2.fence_right_margin = 40
    check("B10 右侧越界拦截", w2._world_fence(Snap(world_x=970.0, pid=pid)) is True)
    check("B11 退到 900 仍拦（>890）",
          w2._world_fence(Snap(world_x=900.0, pid=pid)) is True)
    check("B12 退到 880 解除",
          w2._world_fence(Snap(world_x=880.0, pid=pid)) is False)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 清路半径 110 + 抓空后优先起跳 ---")

    class Edge:
        action = "JUMP_CLIMB_ROPE_UP"
        rope_world_x = 300.0

    class PF:
        def __init__(self, phase="WALK", retry=0):
            self.state = "CLIMB" if phase else "WALK"
            self.edge = Edge()
            self.st = type("S", (), {"rope_world_x": 300.0})()
            self.climb = type("C", (), {
                "st": type("S", (), {"phase": phase or "WALK",
                                     "rope_world_x": 300.0})(),
                "_grab_retry": retry})()

    w = make_bot()
    w._recover_active = True
    now = time.perf_counter()

    w.path_fsm = PF(phase="WALK", retry=0)
    check("C1 离绳 120px（>110）不清路",
          w._recover_clear_attack(Snap(world_x=180.0, mobs=[Mob(380, 500)]), now) is False)
    check("C2 离绳 100px（≤110）清路",
          w._recover_clear_attack(Snap(world_x=200.0, mobs=[Mob(380, 500)]), now) is True)

    # 刚抓空重规划 + 冷却未过 → 不清路
    w2 = make_bot()
    w2._recover_active = True
    w2.path_fsm = PF(phase="WALK", retry=2)
    w2._recover_clear_last_at = now - 0.3      # 0.3s 前刚清过（<1.2s）
    check("C3 刚抓空+刚清过 → 不清路",
          w2._recover_clear_attack(Snap(world_x=200.0, mobs=[Mob(380, 500)]), now) is False)
    # 冷却已过 → 允许
    w2._recover_clear_last_at = now - 3.0
    w2._recover_clear_cd = now - 0.1
    check("C4 抓空但冷却已过 → 允许清路",
          w2._recover_clear_attack(Snap(world_x=200.0, mobs=[Mob(380, 500)]), now + 0.1) is True)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 围栏解除后不误判 stuck ---")
    w = make_bot()
    pid = 6
    w._world_fence(Snap(world_x=20.0, pid=pid))          # 越界
    w._world_fence(Snap(world_x=500.0, pid=pid))         # 中心 → 解除
    check("D1 已解除围栏", w._wfence_active is False)
    check("D2 解除时清了 _stuck_mark", w._stuck_mark is None, f"mark={w._stuck_mark}")

    # 解除后 0.2s 内即使按着方向也不累计静止
    w._held_dir = "right"
    w._last_attack = 0.0
    snap = Snap(world_x=500.0, pid=pid, dot_norm=(0.5, 0.5))
    w._check_stuck(snap)
    check("D3 解除 0.2s 内重置计时（mark 被刷新）", w._stuck_mark is not None)
    t0 = w._stuck_mark[0]
    check("D4 起点时间被刷新为 now",
          abs(t0 - time.perf_counter()) < 0.5, f"age={time.perf_counter()-t0:.2f}s")

    # ChaseLock 施法锁内也不累计
    class _CK:
        cast_until = time.perf_counter() + 1.0
    w2 = make_bot()
    w2._chase = _CK()
    w2._held_dir = "right"
    w2._stuck_mark = (time.perf_counter() - 5.0, 0.5)     # 假装已静止 5s
    w2._check_stuck(Snap(dot_norm=(0.5, 0.5)))
    check("D5 施法锁内不判卡（hits 未增加）", w2._stuck_hits == 0, f"hits={w2._stuck_hits}")

    # 对照：没有锁、没刚解围栏 → 会判卡
    w3 = make_bot()
    w3._held_dir = "right"
    w3._stuck_mark = (time.perf_counter() - 5.0, 0.5)
    w3._fence_released_at = 0.0
    try:
        w3._check_stuck(Snap(dot_norm=(0.5, 0.5)))
    except Exception:
        pass       # 后续自救代码依赖真实 driver，这里只关心 hits
    check("D6 对照：无锁会判卡", w3._stuck_hits >= 1, f"hits={w3._stuck_hits}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 配置默认值 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    check("E1 recover_clear_rope_radius_px = 110",
          float(g.get("recover_clear_rope_radius_px", 0)) == 110.0,
          f"={g.get('recover_clear_rope_radius_px')}")
    check("E2 fence_left_margin_px 存在（可为 null）", "fence_left_margin_px" in g,
          f"={g.get('fence_left_margin_px')}")
    check("E3 fence_right_margin_px 存在", "fence_right_margin_px" in g,
          f"={g.get('fence_right_margin_px')}")
    check("E4 custom_fence_bounds 存在", isinstance(g.get("custom_fence_bounds"), dict),
          f"={type(g.get('custom_fence_bounds')).__name__}")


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
