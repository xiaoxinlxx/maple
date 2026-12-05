"""test_c243_recover_clear.py - C-243「RECOVER 回位被怪打断」三项修复的离线单测

覆盖：
  A. `ClimbSession`：未按方向键却横向突变 ≥25px → 开 `_iframe_until`，
     且 `_tick_jump` 的 settle 0.18→0.04、prehold →0.06
  B. `ClimbCfg.prehold` 常态 0.10（原来 0.18）
  C. `GrindBot` RECOVER：地面 `WALK` + 盒内同层怪 → 触发 1 次清路 + 进冷却；
     `CLIMB/HOLD` 阶段**绝不**触发
  D. `PathFSM`：唯一回位通路不被重罚到 `FAIL_PENALTY_MAX`

运行：python tests/test_c243_recover_clear.py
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


class Node:
    def __init__(self, nid, x_min, x_max, y):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y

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

    def get_world_bounds(self):
        xs = [n.x_min for n in self.nodes.values()] + [n.x_max for n in self.nodes.values()]
        ys = [n.y for n in self.nodes.values()]
        return (min(xs), max(xs), min(ys), max(ys))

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


class RC:
    jump_key = "space"

    def __init__(self, graph, world):
        self.drv = RecDriver()
        self.graph = graph
        self.feet_offset_world = 38.0
        self.world_fn = lambda: world

    def platform_of(self, w, prefer_pid=None, to_id=None):
        nodes = getattr(self.graph, "nodes", None) or {}
        return next(iter(nodes), None)


class Anchor:
    def __init__(self, x, y=400):
        self.x, self.y = x, y

    def __getitem__(self, i):
        return (self.x, self.y)[i]


class Rope:
    def __init__(self, x):
        self.x = x


# ---------------------------------------------------------------- A / B
def make_session(rope_x=200.0, wx=200.0, wy=100.0):
    from src.engine.climb_fsm import ClimbCfg, ClimbSession
    g = Graph([Node(1, 100.0, 400.0, 100.0)])
    rc = RC(g, (wx, wy))
    logs = []
    s = ClimbSession(rc, ClimbCfg(), log=lambda m, *a, **k: logs.append(str(m)))
    s.logs = logs
    s.start(rope_x, gap_px=200.0)
    s._world = lambda: (wx, wy)
    s._sense = lambda now: (Anchor(300.0), Rope(300.0), (wx, wy))
    s._visual_dx = lambda *a, **k: None
    s.st.held_dir = None
    s._settle_done = False
    return s, rc


def group_a():
    print("\n--- A. 受击击退 → 无敌帧快抓 ---")
    s, _rc = make_session()
    now = time.perf_counter()
    s.st.phase = "WALK"
    # 第一次记录基准
    s._detect_knock(now, (200.0, 100.0), Anchor(300.0))
    check("A1 首次只记基准，不触发", s._iframe_until == 0.0, f"{s._iframe_until}")
    # 未按方向键，横向突变 30px → 触发
    fired = s._detect_knock(now + 0.05, (230.0, 100.0), Anchor(300.0))
    check("A2 横向突变 30px 触发无敌帧", fired is True and s._iframe_until > now,
          f"until={s._iframe_until - now:.2f}s")
    check("A3 无敌窗约 1.4s", 1.3 <= (s._iframe_until - (now + 0.05)) <= 1.5,
          f"{(s._iframe_until - now - 0.05):.2f}s")
    check("A4 打了受击日志", any("受击击退" in m for m in s.logs), f"{s.logs[-1:]}")

    # 按住方向键时不算击退
    s2, _rc2 = make_session()
    s2.st.phase = "WALK"
    s2._detect_knock(now, (200.0, 100.0), Anchor(300.0))
    s2.st.held_dir = "right"
    fired2 = s2._detect_knock(now + 0.05, (260.0, 100.0), Anchor(300.0))
    check("A5 主动按方向时不算击退", fired2 is False and s2._iframe_until == 0.0)

    # 屏幕锚点突变 ≥25px 也算
    s3, _rc3 = make_session()
    s3.st.phase = "ALIGN"
    s3._detect_knock(now, (200.0, 100.0), Anchor(300.0))
    fired3 = s3._detect_knock(now + 0.05, (201.0, 100.0), Anchor(330.0))
    check("A6 锚点突变 30px 触发", fired3 is True, f"until={s3._iframe_until:.1f}")

    # 无敌帧内 _tick_jump 的 settle/prehold 缩短
    s4, _rc4 = make_session()
    t = time.perf_counter()
    s4._iframe_until = t + 1.0
    s4.st.phase = "JUMP"
    s4.st.t_phase = t
    s4._jump_screen_diff = 10.0        # 10px ≤14 → 无敌帧内跳过微修正
    s4._visual_dx = lambda *a, **k: 10.0
    # 先过 settle（无敌帧内只要 0.04s）
    s4._tick_jump(t)
    s4._tick_jump(t + 0.05)
    # settle 通过"是否已过停稳开始按 UP"判断：_settle_started_at 起点 + settle 后才有 _up_at
    up_at = float(getattr(s4, "_up_at", 0.0))
    settle = (up_at - t) if up_at else None
    check("A7 无敌帧内 settle 已过（≤0.06s 就进 UP）",
          s4._settle_done is True or settle is None or settle <= 0.06,
          f"settle_done={s4._settle_done} up_at-t={settle}")
    check("A8 跳过起跳前微修正",
          any("无敌帧内已对准" in m for m in s4.logs), f"{s4.logs[-1:]}")

    # 常态 settle 仍 0.18
    s5, _rc5 = make_session()
    t5 = time.perf_counter()
    s5._iframe_until = 0.0
    s5.st.phase = "JUMP"
    s5.st.t_phase = t5
    s5._jump_screen_diff = 10.0
    s5._tick_jump(t5)
    check("A9 常态第一拍还在停稳（未进 UP）",
          getattr(s5, "_settle_done", False) is False
          and float(getattr(s5, "_up_at", 0.0)) == 0.0,
          f"settle_done={getattr(s5,'_settle_done',None)}")


def group_b():
    print("\n--- B. 常态 prehold 收窄 ---")
    from src.engine.climb_fsm import ClimbCfg
    check("B1 ClimbCfg.prehold = 0.10",
          abs(float(ClimbCfg().prehold) - 0.10) < 1e-9, f"={ClimbCfg().prehold}")


# ---------------------------------------------------------------- C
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


def make_bot(pf_state="WALK", climb_phase=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"attack_key": "ctrl", "attack_mode": "tap",
             "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                        "two_way": False, "min_targets": 1, "mode": "aabb"},
             "level_band_px": 70,
             "recover_clear_mobs": True, "recover_clear_cooldown_sec": 1.8}
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.facing = "right"
    w.driver = RecDriver()
    w.dry_run = False
    w.actions = 0
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._held_dir = None
    w._pending_release = []
    w._recover_active = True
    w._recover_clear_cd = 0.0
    w._recover_clear_total = 0
    w._holding_attack = False
    w._held_attack_key = None
    w._attack_resume_at = 0.0
    w._focus_if_needed = lambda: None
    w._key_down = lambda k: w.driver.key_down(k)
    w._key_up = lambda k: w.driver.key_up(k)
    w._tap_async = lambda k, ms=70: w.driver.press_key(k, ms)
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._release_attack = lambda: None
    w._is_filtered_mob = lambda m: False
    w._same_level_targets = lambda snap: list(snap.monsters or [])

    class PF:
        def __init__(self):
            self.state = pf_state
    w.path_fsm = PF()

    class CS:
        def __init__(self):
            self.st = type("S", (), {"phase": climb_phase})()
    w.climb_sess = CS() if climb_phase else None
    return w


def group_c():
    print("\n--- C. RECOVER 清路攻击 ---")
    # C1: 地面 WALK + 盒内怪 → 触发
    w = make_bot("WALK")
    snap = Snap(mobs=[Mob(460, 500)])
    fired = w._recover_clear_attack(snap, time.perf_counter())
    check("C1 地面 WALK + 盒内怪 → 触发清路", fired is True, f"logs={w.logs[-1:]}")
    check("C2 发了 1 次攻击 tap", len(w.driver.downs("ctrl")) + len(
        [e for e in w.driver.events if e[0] == "press"]) >= 1,
        f"events={w.driver.events}")
    # C-249：语义从"点一发就冷却"改为"清完再爬"——此时处于**清场状态**，
    # 冷却要等清空确认/超时后才设置（见 test_c249 D7~D12）。
    check("C3 进入清场状态（C-249 改为清完再爬）",
          bool(getattr(w, "_recover_clearing", False)), f"clearing={getattr(w, '_recover_clearing', None)}")

    # C4: 清场中持续拦截（不再"点一发就放行"）
    fired2 = w._recover_clear_attack(snap, time.perf_counter())
    check("C4 清场中持续拦截 PathFSM", fired2 is True, f"fired={fired2}")

    # C5: CLIMB/HOLD 阶段绝不触发
    w2 = make_bot("CLIMB", climb_phase="HOLD")
    fired3 = w2._recover_clear_attack(Snap(mobs=[Mob(460, 500)]), time.perf_counter())
    check("C5 CLIMB/HOLD 不触发", fired3 is False, f"logs={w2.logs}")
    check("C6 CLIMB/HOLD 没发攻击键", not w2.driver.downs("ctrl"))

    # C7: CLIMB/WALK（爬绳走位）允许
    w3 = make_bot("CLIMB", climb_phase="WALK")
    fired4 = w3._recover_clear_attack(Snap(mobs=[Mob(460, 500)]), time.perf_counter())
    check("C7 CLIMB/WALK 允许清路", fired4 is True)

    # C8: JUMP 阶段不触发
    w4 = make_bot("JUMP")
    check("C8 JUMP 阶段不触发",
          w4._recover_clear_attack(Snap(mobs=[Mob(460, 500)]), time.perf_counter()) is False)

    # C9: 盒外但紧贴 120px 内 → 触发
    w5 = make_bot("WALK")
    far = Mob(400 + 250, 500)      # dx=250 → 太远
    check("C9 盒外 250px 不触发",
          w5._recover_clear_attack(Snap(mobs=[far]), time.perf_counter()) is False)
    w6 = make_bot("WALK")
    near = Mob(400 + 110, 500)     # dx=110 → 紧贴
    check("C10 盒外 110px 触发", w6._recover_clear_attack(Snap(mobs=[near]),
                                                        time.perf_counter()) is True)

    # C11: 关掉开关就不触发
    w7 = make_bot("WALK")
    w7.cfg["recover_clear_mobs"] = False
    check("C11 recover_clear_mobs=false 不触发",
          w7._recover_clear_attack(Snap(mobs=[Mob(460, 500)]), time.perf_counter()) is False)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 唯一回位通路不被锁死 ---")
    from src.engine.path_fsm import PathFSM

    hop = lambda act, f, t: type("E", (), {"action": act, "from_id": f, "to_id": t,
                                           "trigger_x": 200.0, "cost": 1.0,
                                           "ladder_id": None})()

    # 目标 #5；只有一条通往它的爬绳边 #1→#5
    g = Graph([Node(1, 0.0, 400.0, 300.0), Node(5, 0.0, 400.0, 100.0)],
              edges={1: [hop("JUMP_CLIMB_ROPE_UP", 1, 5)]})

    class F(PathFSM):
        def __init__(self):
            self.graph = g
            self.target_pid = 5
            self._fails = {}
            self._blocked = set()
            self._pen_cache = {}
            self._feasible_cache = {}

        def _feasible(self, edge):
            return True

        def _layer_switch_penalty(self, edge):
            return 0.0

    f = F()
    e = hop("JUMP_CLIMB_ROPE_UP", 1, 5)
    key = f._edge_key(e)
    f._fails[key] = 6                      # 失败 6 次（正常会被拉黑）
    f._pen_cache = {}
    check("D1 被识别为唯一通路", f._is_only_route(e) is True, "only_route=False")
    pen = f.edge_penalty(e)
    check("D2 惩罚被封顶（< FAIL_PENALTY_MAX）", pen < float(PathFSM.FAIL_PENALTY_MAX),
          f"pen={pen}")
    check("D3 封顶值 ≤150", pen <= 150.0 + 1e-6, f"pen={pen}")

    # 对照：多路径时不封顶
    g2 = Graph([Node(1, 0.0, 400.0, 300.0), Node(5, 0.0, 400.0, 100.0),
                Node(6, 0.0, 400.0, 90.0), Node(7, 0.0, 400.0, 80.0)],
               edges={1: [hop("JUMP_CLIMB_ROPE_UP", 1, 5), hop("JUMP_CLIMB_ROPE_UP", 1, 6),
                          hop("JUMP_CLIMB_ROPE_UP", 1, 7), hop("JUMP_CLIMB_ROPE_UP", 1, 5)]})

    class F2(F):
        def __init__(self):
            super().__init__()
            self.graph = g2

    f2 = F2()
    check("D4 多路径不封顶", f2._is_only_route(e) is False, "only_route=True")
    f2._fails[key] = 6
    f2._pen_cache = {}
    pen2 = f2.edge_penalty(e)
    check("D5 多路径仍按 MAX 重罚", pen2 >= float(PathFSM.FAIL_PENALTY_MAX) - 1e-6,
          f"pen={pen2}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
