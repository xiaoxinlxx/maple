"""test_c249_fence_clear.py - C-249 两项实机问题的离线单测

覆盖：
  A. 围栏平台锁定：`_wfence_active` 期间 `_platform_now` 瞬时跳到别的平台（#6→#1）
     **不得误解除**；只有真退回触发平台的缓冲带/中心才解除。
  B. 进 FENCE 立即停打：`_holding_attack`/`_pending_release` 攻击键、`ChaseLock.cast_until`、
     `_turn_pending_dir`、`_attack_last_hit_at` 全部被清。
  C. `_tick` 优先级：围栏激活时先跑 `_world_fence`，且平台抖动不触发 RECOVER。
  D. `_recover_clear_attack` 清场：目标未清空前持续返回 True 拦截 PathFSM；
     清空并满足 `recover_clear_confirm_sec` 后松键放行；
     超过 `recover_clear_max_sec` 安全退出；`mode="off"` / `recover_clear_mobs=false` 一键关闭。

运行：python tests/test_c249_fence_clear.py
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
    def __init__(self, cx=460, cy=500, name="野狼"):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = 0.9


class CK:
    """ChaseLock 桩：只保留 cast_until 与 note_attack。"""

    def __init__(self):
        self.cast_until = 0.0
        self.notes = 0

    def note_attack(self, now):
        self.notes += 1
        self.cast_until = float(now) + 0.35

    def idle_clear(self, *a, **k):
        return False


def make_bot(cfg_extra=None, nodes=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "ctrl", "attack_mode": "hold",
             "attack_interval_sec": 0.65,
             "fence_margin_px": 65, "fence_release_extra_px": 70,
             "fence_left_margin_px": None, "fence_right_margin_px": None,
             "custom_fence_bounds": {},
             "recover_clear_mobs": True, "recover_clear_mode": "clear_all",
             "recover_clear_max_sec": 4.5, "recover_clear_confirm_sec": 0.25,
             "recover_clear_cooldown_sec": 1.8, "recover_clear_rope_radius_px": 110,
             "level_band_px": 70, "stuck_check_sec": 1.2, "stuck_min_norm": 0.004,
             "attack_empty_grace_ms": 100,
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"},
             "attack_hold_human": {"repress_interval_range": [0.8, 1.8],
                                   "release_ms_range": [45, 110],
                                   "tap_burst_prob": 0.0,
                                   "tap_interval_range": [0.45, 0.85]}}
    if cfg_extra:
        w.cfg.update(cfg_extra)
    # #6 中等平台 + #1 超长平台（模拟实机跳变）
    w.graph = Graph(nodes or [Node(6, 372.0, 1061.0), Node(1, -1345.0, 1794.0)])
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.fence_margin = 65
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
    w._stuck_hits = 0
    w.no_move_events = 0
    w._last_attack = 0.0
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
    w._turn_pending_dir = "left"
    w._holding_attack = True
    w._held_attack_key = "ctrl"
    w._pending_release = [(time.perf_counter() + 5.0, "ctrl"),
                          (time.perf_counter() + 5.0, "left")]
    w._attack_resume_at = 0.0
    w._attack_burst_left = 0
    w._attack_burst_at = 0.0
    w._attack_last_hit_at = time.perf_counter()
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
    w.last_box = None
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
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 围栏平台锁定（瞬时跳变不解除）---")
    w = make_bot()
    # #6 安全区 [437, 996]；滞回带 [507, 926]
    check("A1 #6 内不拦", w._world_fence(Snap(world_x=700.0, pid=6)) is False)
    check("A2 #6 右缘越界拦截", w._world_fence(Snap(world_x=1020.0, pid=6)) is True)
    check("A3 进入围栏锁定态", w._wfence_active is True)
    check("A4 记录了触发平台 pid=6", w._wfence_pid == 6, f"{w._wfence_pid}")

    # 平台瞬时跳成 #1，且 #1 的边界里 x=1020 是"安全区内部" → 旧代码会误解除
    jumped = Snap(world_x=1020.0, pid=1)
    still = w._world_fence(jumped)
    check("A5 #1 跳变帧仍拦截（不误解除）", still is True, f"active={w._wfence_active}")
    check("A6 仍是锁定态", w._wfence_active is True)
    check("A7 锁定 pid 未变", w._wfence_pid == 6, f"{w._wfence_pid}")
    check("A8 状态仍是 FENCE", w.state == "FENCE", w.state)

    # 用 #6 的滞回带判定：退到 600（≥507）才解除
    check("A9 退到 #6 滞回带内才解除",
          w._world_fence(Snap(world_x=600.0, pid=1)) is False)
    check("A10 解除后清空锁定 pid", w._wfence_pid is None, f"{w._wfence_pid}")

    # 未退回缓冲带（x=950 >926，在 #6 安全区但在滞回带外）仍拦
    w2 = make_bot()
    w2._world_fence(Snap(world_x=1020.0, pid=6))
    check("A11 只退回 #6 安全区但未到缓冲带 → 仍拦",
          w2._world_fence(Snap(world_x=950.0, pid=1)) is True, f"active={w2._wfence_active}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 进 FENCE 立即停打 + 清锁 ---")
    w = make_bot()
    now = time.perf_counter()
    w._world_fence(Snap(world_x=1020.0, pid=6))
    check("B1 _holding_attack 被清", w._holding_attack is False, f"{w._holding_attack}")
    check("B2 _held_attack_key 被清", w._held_attack_key is None)
    check("B3 待释放队列里的 ctrl 被清掉",
          not any(k == "ctrl" for _t, k in w._pending_release),
          f"{w._pending_release}")
    check("B4 其它键（方向键）保留",
          any(k == "left" for _t, k in w._pending_release), f"{w._pending_release}")
    check("B5 cast_until 归零", float(w._chase.cast_until) == 0.0,
          f"{w._chase.cast_until}")
    check("B6 _turn_pending_dir 归零", w._turn_pending_dir is None,
          f"{w._turn_pending_dir}")
    check("B7 _attack_last_hit_at 归零", float(w._attack_last_hit_at) == 0.0,
          f"{w._attack_last_hit_at}")
    check("B8 发了 key_up(ctrl)", bool(w.driver.ups("ctrl")), f"{w.driver.ups('ctrl')}")
    check("B9 dbg 记录围栏平台", w.dbg.get("fence_enter_pid") == 6,
          f"{w.dbg.get('fence_enter_pid')}")
    check("B10 时间戳仍有效（没阻塞）", time.perf_counter() - now < 1.0)

    # _fence_guard 路径同样清
    w2 = make_bot()
    w2._world_bounds_ok = lambda snap: False
    w2._safe_band = lambda snap: (100, 300)
    w2._safe_target = lambda snap: 200
    w2.arrive_tolerance = 10
    w2.player_anchor = None
    w2.snap_px = None
    w2._fence_target = None
    ok = w2._fence_guard(Snap(world_x=900.0, pid=6, anchor=(900, 500)))
    check("B11 _fence_guard 接管", ok is True)
    check("B12 _fence_guard 也清了 holding", w2._holding_attack is False)
    check("B13 _fence_guard 也清了 cast_until", float(w2._chase.cast_until) == 0.0)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. _tick 优先级：围栏优先 & 抖动不触发 RECOVER ---")
    import inspect
    from src.engine.grind_bot import ControlWorker
    src = inspect.getsource(ControlWorker._tick)
    i_fence = src.index("if getattr(self, \"_wfence_active\", False):")
    i_recover = src.index("snap.map_platform_id != self.home_pid")
    check("C1 围栏早于 RECOVER 判定", i_fence < i_recover,
          f"fence@{i_fence} recover@{i_recover}")
    check("C2 围栏激活时跳过 RECOVER",
          "if not getattr(self, \"_wfence_active\", False):" in src)
    check("C3 围栏块内先跑 _world_fence",
          "_world_fence(snap)" in src[i_fence:i_fence + 260],
          src[i_fence:i_fence + 160].replace("\n", " ")[:120])


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 清场：清完再爬 ---")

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

    w = make_bot()
    w.path_fsm = PF()
    now = time.perf_counter()
    mob = Mob(380, 500)
    snap = Snap(world_x=320.0, mobs=[mob])
    check("D1 有怪时开始清场并拦截", w._recover_clear_attack(snap, now) is True)
    check("D2 进入 clearing 状态", w._recover_clearing is True)
    check("D3 记了上限", w._recover_clear_until > now, f"{w._recover_clear_until - now:.1f}s")
    check("D4 日志有'开始清场'", any("开始清场" in m for m in w.logs), f"{w.logs[-1:]}")

    # 连续几帧都有怪 → 一直 True
    oks = [w._recover_clear_attack(snap, now + 0.1 * k) for k in range(1, 6)]
    check("D5 目标未清空前持续拦截", all(oks), f"{oks}")
    check("D6 期间发过攻击（hold 模式按下）", len(w.driver.downs("ctrl")) >= 1,
          f"downs={len(w.driver.downs('ctrl'))}")

    # 怪清空 → 确认期内仍 True，不立刻放行
    empty = Snap(world_x=320.0, mobs=[])
    t_clear = now + 0.8
    first = w._recover_clear_attack(empty, t_clear)
    check("D7 刚清空仍在确认期（保持拦截）", first is True)
    mid = w._recover_clear_attack(empty, t_clear + 0.1)
    check("D8 确认期内继续拦截", mid is True)
    done = w._recover_clear_attack(empty, t_clear + 0.3)
    check("D9 确认满 0.25s 后放行", done is False)
    check("D10 放行后 clearing 关闭", w._recover_clearing is False)
    check("D11 记录了结束日志", any("清场结束" in m for m in w.logs), f"{w.logs[-1:]}")
    check("D12 进入冷却", w._recover_clear_cd > t_clear, f"{w._recover_clear_cd - t_clear:.1f}s")
    check("D13 攻击键已松", w._holding_attack is False)

    # 超时安全退出
    w2 = make_bot(cfg_extra={"recover_clear_max_sec": 0.5})
    w2.path_fsm = PF()
    t0 = time.perf_counter()
    w2._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]), t0)
    still = w2._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]), t0 + 0.3)
    over = w2._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]), t0 + 0.6)
    check("D14 超时前仍拦截", still is True)
    check("D15 超过 max_sec 后放行", over is False)
    check("D16 超时日志含'超时'", any("超时" in m for m in w2.logs), f"{w2.logs[-1:]}")
    check("D17 超时后也进冷却", w2._recover_clear_cd > t0)

    # 一键关闭
    w3 = make_bot(cfg_extra={"recover_clear_mode": "off"})
    w3.path_fsm = PF()
    check("D18 mode=off 不清场",
          w3._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]),
                                   time.perf_counter()) is False)
    w4 = make_bot(cfg_extra={"recover_clear_mobs": False})
    w4.path_fsm = PF()
    check("D19 recover_clear_mobs=false 不清场",
          w4._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]),
                                   time.perf_counter()) is False)

    # 空中阶段绝不触发
    w5 = make_bot()
    w5.path_fsm = PF(state="JUMP", phase="HOLD")
    check("D20 JUMP 阶段不清场",
          w5._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]),
                                   time.perf_counter()) is False)
    w6 = make_bot()
    w6.path_fsm = PF(state="CLIMB", phase="HOLD")
    check("D21 CLIMB/HOLD 不清场",
          w6._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]),
                                   time.perf_counter()) is False)

    # 离绳太远不清场
    w7 = make_bot()
    w7.path_fsm = PF()
    check("D22 离绳 500px 不清场",
          w7._recover_clear_attack(Snap(world_x=800.0, mobs=[Mob(380, 500)]),
                                   time.perf_counter()) is False)

    # tap 模式也清场
    w8 = make_bot(cfg_extra={"attack_mode": "tap", "attack_interval_sec": 0.3})
    w8.path_fsm = PF()
    t8 = time.perf_counter()
    w8._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]), t8)
    w8._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]), t8 + 0.35)
    check("D23 tap 模式连续点按", len(w8.driver.events) >= 2, f"{len(w8.driver.events)} 事件")

    # 抓空重规划 + 刚清过 → 不重复清
    w9 = make_bot()
    pf = PF()
    pf.climb._grab_retry = 2
    w9.path_fsm = pf
    w9._recover_clear_last_at = time.perf_counter() - 0.3
    check("D24 刚抓空+刚清过不重复清",
          w9._recover_clear_attack(Snap(world_x=320.0, mobs=[Mob(380, 500)]),
                                   time.perf_counter()) is False)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 配置默认值 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    # C-252：默认改为 off（掉层回位期间完全不打怪）；clear_all 仍可手动开
    check("E1 recover_clear_mode ∈ {off, clear_all}",
          str(g.get("recover_clear_mode")) in ("off", "clear_all"),
          f"={g.get('recover_clear_mode')}")
    check("E2 recover_clear_max_sec = 4.5",
          float(g.get("recover_clear_max_sec", 0)) == 4.5, f"={g.get('recover_clear_max_sec')}")
    check("E3 recover_clear_confirm_sec = 0.25",
          float(g.get("recover_clear_confirm_sec", 0)) == 0.25,
          f"={g.get('recover_clear_confirm_sec')}")
    check("E4 recover_clear_mobs 仍在（可一键关闭）",
          "recover_clear_mobs" in g, f"={g.get('recover_clear_mobs')}")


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
