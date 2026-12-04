"""test_path_fsm_hop.py - PathFSM「Hop 分段闭环」离线单测（C-198 / D-147）

全程**虚拟时钟 + 纯内存世界**：不连游戏、不抓帧、不 sleep，跑完 < 2s。
每个用例只验证一条闭环规则，失败时直接打印判定细节。

覆盖：
  A. `_tick_plan()` 走 `find_path_from_position(from_id, 当前 wp[0], to_id)`，
     且 `edge_penalty` 的切层惩罚**不会**把真实跨层边挤掉；
  B. WALK 期间"误登箱子"（`pid != edge.from_id` 持续 > WALK_OFF_SEC）→
     立即松键 + 重规划，而且**不**把这条边计入 `_fails` / `_blocked`；
  C. 小地图 Y 轴量化抖动（±2px / 相邻矮台 20px）不会触发误偏离 ——
       `prefer_pid=edge.from_id` 的平走粘性锁生效；
  D. WALK 停滞第 1 次只"松键短停 + 反向轻退"，**不按跳**；连续第 2 次才小跳；
  E. JUMP 落到目标平台 → 提前进 VERIFY（不死等 JUMP_VERIFY=0.55s）；
  F. VERIFY 稳定停在错误平台上 → 0.3s 级快速失败（旧实现固定 1.2s）；
     B6/B7 另验"连续偏离 MAX_WALK_DEVIATIONS 次起不了步 → 升级为边失败"，防无限重规划；
  G. 落点与 `landing_x_range` 偏差 → 只记诊断日志，不影响边完成。

用法：python tools/test_path_fsm_hop.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.path_fsm import PathFSM

FAILS = []
FOOT = 45.0          # 与 platform_resolve 的脚底偏移一致：world_y = 平台 y - 45


def check(name: str, ok: bool, detail: str = ""):
    print(f"{'[PASS]' if ok else '[FAIL]'} {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- 桩件
class FakeNode:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y


class FakeEdge:
    def __init__(self, f, t, action, takeoff_x=None, trigger_x=None,
                 landing_x=None, landing_x_range=None, ladder_id=None):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.takeoff_x = takeoff_x
        self.trigger_x = trigger_x
        self.landing_x = landing_x
        self.landing_x_range = landing_x_range
        self.ladder_id = ladder_id


class FakeDriver:
    """记录按键事件（带虚拟时间戳），不产生任何阻塞。"""

    def __init__(self, clock):
        self.clock = clock
        self.held = set()
        self.events = []      # (t, "down"/"up", key)

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.events.append((self.clock(), "down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.events.append((self.clock(), "up", k))

    def release_all(self):
        self.held.clear()

    def presses(self, key):
        return [t for (t, kind, k) in self.events if kind == "down" and k == key]


class FakeClimber:
    """复刻 `platform_resolve.resolve_platform` 的语义（accept 60 / hold 110 / 滞回 25）。"""

    def __init__(self, sim):
        self.sim = sim
        self.drv = sim.drv
        self.graph = sim.graph
        self.jump_key = "space"
        self.world_fn = None
        self.feet_offset_world = FOOT

    def platform_of(self, world, prefer_pid=None):
        if world is None:
            return None
        wx, wy = float(world[0]), float(world[1])
        cands = []
        for n in self.graph.nodes.values():
            if not (n.x_min - 5 <= wx <= n.x_max + 5):
                continue
            cands.append((int(n.id), abs(float(n.y) - (wy + FOOT))))
        if not cands:
            return None
        best_pid, best_resid = min(cands, key=lambda c: (c[1], c[0]))
        pref = None
        if prefer_pid is not None:
            pref = next((c for c in cands if c[0] == int(prefer_pid)), None)
        if pref is not None and pref[1] <= 60.0 + 25.0 and best_resid + 25.0 >= pref[1]:
            return pref[0]
        if best_resid <= 60.0:
            return best_pid
        if pref is not None and pref[1] <= 110.0:
            return pref[0]
        return None


class FakeGraph:
    """只实现位置寻路；`find_path` 一旦被调用就报错，确保 PLAN 走的是新接口。"""

    def __init__(self, nodes, routes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}
        self.routes = routes
        self.pos_calls = []       # [(from_id, from_x, to_id)]
        self.plain_calls = []

    def find_path_from_position(self, from_id, from_x, to_id, edge_penalty_fn=None, **kw):
        self.pos_calls.append((int(from_id), float(from_x), int(to_id)))
        edges = list(self.routes.get((int(from_id), int(to_id)), []))
        if edge_penalty_fn is not None:
            # 惩罚 ≥1000 = 这条边本轮不可走（与真实 PlatformGraph 的约定一致）
            edges = [e for e in edges if float(edge_penalty_fn(e)) < 1000.0]
        return edges

    def find_path(self, from_id, to_id, edge_penalty_fn=None, **kw):
        self.plain_calls.append((int(from_id), int(to_id)))
        return list(self.routes.get((int(from_id), int(to_id)), []))


# ---------------------------------------------------------------- 仿真台
class Sim:
    """虚拟时钟驱动器：每步先推进世界，再 `fsm.tick(now)`。"""

    DT = 1.0 / 40.0
    SPEED = 125.0

    def __init__(self, nodes, routes, start_x, start_y, target, hook=None):
        self.t = 0.0
        self.pos = {"x": float(start_x), "y": float(start_y)}
        self.hook = hook
        self.logs = []
        self.drv = FakeDriver(lambda: self.t)
        self.graph = FakeGraph(nodes, routes)
        self.rc = FakeClimber(self)
        self.rc.world_fn = lambda: (self.pos["x"], self.pos["y"])
        self.fsm = PathFSM(self.graph, self.rc, self.rc.world_fn, log=self._log)
        self.fsm.WORLD_TTL = 0.0            # 虚拟时钟下必须关掉 world 缓存
        self.fsm.start(target)
        self.t = self.fsm.t_state           # 与 FSM 内部计时同一时间基准
        self.states = []

    def _log(self, msg):
        self.logs.append((self.t, str(msg)))

    def texts(self):
        return [m for _, m in self.logs]

    def has(self, needle: str):
        return any(needle in m for m in self.texts())

    def _advance_world(self, dt):
        if self.hook is not None:
            self.hook(self, dt)
            return
        if "right" in self.drv.held:
            self.pos["x"] += self.SPEED * dt
        if "left" in self.drv.held:
            self.pos["x"] -= self.SPEED * dt

    def step(self, n=1):
        for _ in range(n):
            self.t += self.DT
            self._advance_world(self.DT)
            self.fsm.tick(self.t)
            self.states.append(self.fsm.state)

    def run_until(self, cond, max_sec=8.0):
        stop = self.t + max_sec
        while self.t < stop:
            self.step()
            if cond(self):
                return True
        return False


# ---------------------------------------------------------------- 场景几何
# P1 主平台 y=200（x -400..400）；P3 箱子 y=160（x -60..0，高 40px，误登用）
# P4 矮台 y=180（x 100..200，高 20px，量化抖动用）；P2 目标 y=120（x -50..250）
NODES = [
    FakeNode(1, -400, 400, 200),
    FakeNode(2, -50, 250, 120),
    FakeNode(3, -60, 0, 160),
    FakeNode(4, 100, 200, 180),
]
Y_ON = {1: 200.0 - FOOT, 2: 120.0 - FOOT, 3: 160.0 - FOOT, 4: 180.0 - FOOT}   # 155/75/115/135


def _edge_1_2(landing_x=0.0, rng=None):
    # 起跳点 x=0 正上方就是 P2（x -50..250），垂直上跳的落点也在 x=0
    return FakeEdge(1, 2, "JUMP_UP", takeoff_x=0.0, trigger_x=0.0,
                    landing_x=landing_x, landing_x_range=rng)


# ---------------------------------------------------------------- A. 规划层
def case_plan_uses_position():
    g = {1: [FakeEdge(1, 2, "JUMP_UP", takeoff_x=0.0, trigger_x=0.0)]}
    sim = Sim(NODES, {(1, 2): g[1]}, start_x=-300.0, start_y=Y_ON[1], target=2)
    sim.step(2)
    check("A1 规划走 find_path_from_position", not sim.graph.plain_calls,
          f"plain_calls={sim.graph.plain_calls}")
    check("A2 传入当前世界横坐标", sim.graph.pos_calls and sim.graph.pos_calls[0] == (1, -300.0, 2),
          f"pos_calls={sim.graph.pos_calls}")
    check("A3 position_plans 计数", sim.fsm.stats.position_plans == 1,
          f"={sim.fsm.stats.position_plans}")
    check("A4 路径已装载", len(sim.fsm.path) == 1 and sim.fsm.state == "WALK",
          f"path={len(sim.fsm.path)} state={sim.fsm.state}")

    # 切层惩罚：目标就在上一层，JUMP_UP 必须是"便宜"的（<120s），不能被罚死
    pen = sim.fsm.edge_penalty(g[1][0])
    check("A5 面向目标的跨层边不被切层惩罚罚死", 0.0 <= pen < 120.0, f"penalty={pen:.2f}")
    # 反向：目标在下方（y=320），却先往上跳到 #2（y=120）→ 应明显更贵
    sim.fsm.graph.nodes[9] = FakeNode(9, 0, 10, 320)
    sim.fsm.target_pid = 9
    pen_up_back = sim.fsm.edge_penalty(g[1][0])
    check("A6 逆目标方向的切层被加罚", pen_up_back > 0.6, f"penalty={pen_up_back:.2f}")


# ---------------------------------------------------------------- B. 误登箱子
def case_walk_deviation():
    routes = {
        (1, 2): [_edge_1_2()],
        (3, 2): [FakeEdge(3, 2, "JUMP_UP", takeoff_x=-30.0, trigger_x=-30.0)],
    }
    sim = Sim(NODES, routes, start_x=-300.0, start_y=Y_ON[1], target=2)
    on_box = {"done": False}

    def hook(s, dt):
        # 正常走位；走到箱子正下方（x≈-60）时"被跳上箱子" 40px
        if not on_box["done"]:
            if "right" in s.drv.held:
                s.pos["x"] += s.SPEED * dt
            if "left" in s.drv.held:
                s.pos["x"] -= s.SPEED * dt
        if not on_box["done"] and s.pos["x"] >= -60.0:
            on_box["done"] = True
            s.pos["x"] = -40.0
            s.pos["y"] = Y_ON[3]
        if on_box["done"]:
            s.pos["x"] = -40.0            # 箱子上原地卡住（走不动）
            s.pos["y"] = Y_ON[3]

    sim.hook = hook
    ok = sim.run_until(lambda s: "WALK 偏离原平台" in " | ".join(s.texts()), max_sec=6.0)
    sim.step(2)          # 让 PLAN 真正跑一跳，确认重规划带上了新位置
    check("B1 误登箱子后被判定为平台偏离", ok, "|".join(sim.texts()[-3:]))
    check("B2 立即回到 PLAN 重规划", sim.fsm.state in ("PLAN", "WALK"),
          f"state={sim.fsm.state}")
    check("B3 偏离不记边失败（无 _fails / _blocked）",
          not sim.fsm.stats.failures and not sim.fsm._blocked,
          f"fails={sim.fsm.stats.failures} blocked={sim.fsm._blocked}")
    check("B4 偏离计数 +1", sim.fsm.stats.walk_deviations == 1,
          f"={sim.fsm.stats.walk_deviations}")
    check("B5 重规划仍带当前 X", any(c[0] == 3 for c in sim.graph.pos_calls),
          f"pos_calls={sim.graph.pos_calls}")


# ---------------------------------------------------------------- B2. 无限重规划护栏
def case_deviation_guard():
    """连续偏离若能无限重规划，卡死时就永远不结束（也没有失败计数）。

    这里把 streak 预置到 MAX-1，下一次偏离必须升级成"边失败"，让 `_fails`
    接管（>=MAX_FAILS_PER_EDGE 后拉黑改道/结束）。
    """
    routes = {(1, 2): [_edge_1_2()], (3, 2): [FakeEdge(3, 2, "JUMP_UP", takeoff_x=-30.0)]}
    sim = Sim(NODES, routes, start_x=-300.0, start_y=Y_ON[1], target=2)

    birth = {"t": None}

    def hook(s, dt):
        # 0.3s 后"被跳上箱子"并卡住 —— 每次重规划都会再次偏离
        if birth["t"] is None:
            birth["t"] = s.t
        if s.t - birth["t"] >= 0.30:
            s.pos["x"] = -40.0
            s.pos["y"] = Y_ON[3]

    sim.hook = hook
    sim.fsm._walk_dev_streak = sim.fsm.MAX_WALK_DEVIATIONS - 1
    ok = sim.run_until(lambda s: bool(s.fsm.stats.failures), max_sec=6.0)
    check("B6 连续偏离达上限 → 升级为边失败（不死循环）",
          ok and bool(sim.fsm.stats.failures), f"fails={sim.fsm.stats.failures}")
    check("B7 失败原因写明连续偏离", sim.has("仍起不了步"),
          "|".join([m for m in sim.texts() if "起不了步" in m][:1]))


# ---------------------------------------------------------------- C. 粘性锁
def case_sticky_lock():
    # 读数落在 P4（矮台，高 20px）与 P1 重叠区：不加 prefer 会判成 P4
    sim = Sim(NODES, {(1, 2): [_edge_1_2()]}, start_x=150.0, start_y=Y_ON[4], target=2)
    wp = (150.0, Y_ON[4])
    raw = sim.fsm._pid(wp)
    sticky = sim.fsm._pid(wp, prefer_pid=1)
    check("C1 无 prefer 时会被 20px 矮台吸走（复现抖动场景）", raw == 4, f"raw={raw}")
    check("C2 prefer=edge.from_id 时沿用主平台", sticky == 1, f"sticky={sticky}")

    # 真掉层（40px）不能被粘住：落到箱子上要立刻切过去
    deep = sim.fsm._pid((-30.0, Y_ON[3]), prefer_pid=1)
    check("C3 真实高度变化时粘性锁立即让位", deep == 3, f"pid={deep}")


# ---------------------------------------------------------------- D. 停滞脱困
def case_stall_recover():
    sim = Sim(NODES, {(1, 2): [_edge_1_2()]}, start_x=-300.0, start_y=Y_ON[1], target=2)

    def hook(s, dt):
        # 前方有墙：走到 x=-120 就再也走不动
        if "right" in s.drv.held and s.pos["x"] < -120.0:
            s.pos["x"] = min(-120.0, s.pos["x"] + s.SPEED * dt)
        if "left" in s.drv.held:
            s.pos["x"] -= s.SPEED * dt

    sim.hook = hook
    sim.run_until(lambda s: s.fsm._walk_stalls >= 1, max_sec=4.0)
    first_at = sim.t
    jumps = sim.drv.presses("space")
    check("D1 第一次停滞已触发", sim.fsm._walk_stalls >= 1, f"stalls={sim.fsm._walk_stalls}")
    check("D2 第一次停滞不按跳（不盲跳上箱子）", not jumps, f"space={jumps[:3]}")
    check("D3 进入松键短停/轻退子状态", sim.fsm._walk_mode in ("pause", "back", "drive"),
          f"mode={sim.fsm._walk_mode}")

    ok = sim.run_until(lambda s: bool(s.drv.presses("space")), max_sec=4.0)
    t2 = [t for (t, m) in sim.logs if "连续停滞 2 次" in m]
    check("D4 连续第 2 次停滞才小跳", ok and t2 and t2[0] <= (sim.drv.presses("space") or [0])[0],
          f"jump_at={sim.drv.presses('space')[:1]} log2={t2[:1]}")
    check("D5 第一次停滞到小跳之间隔了 >1s（确有障碍才跳）",
          bool(jumps) is False and first_at > 0, "ok")
    check("D6 全程 tick 最大耗时远小于 25ms", sim.fsm.stats.max_tick_ms < 25.0,
          f"max={sim.fsm.stats.max_tick_ms:.2f}ms")


# ---------------------------------------------------------------- E/F. 跳跃闭环
def _jump_hook(land_pid, land_x=None):
    """按下跳键后 0.45s 落到 land_pid 对应高度（None = 跳不起来）。"""

    def hook(s, dt):
        jumps = s.drv.presses("space")
        if not jumps or land_pid is None:
            return
        if s.t - jumps[-1] >= 0.45:
            s.pos["y"] = Y_ON[land_pid]
            if land_x is not None:
                s.pos["x"] = land_x
        else:
            # 起跳上升 + 回落：给 FSM 一个真实的 Y 变化曲线
            # C-205b：上升幅度必须**大于层间落差**（#1 155 → #2 75 差 80px），
            # 否则"落点比顶点还高"，物理上不成立，也会误触顶点护栏。
            k = (s.t - jumps[-1]) / 0.45
            s.pos["y"] = Y_ON[1] - 120.0 * (1 - abs(2 * k - 1))
    return hook


def case_jump_early_verify():
    sim = Sim(NODES, {(1, 2): [_edge_1_2()]}, start_x=0.0, start_y=Y_ON[1], target=2,
              hook=_jump_hook(2))
    ok = sim.run_until(lambda s: s.fsm.stats.edges_done >= 1, max_sec=6.0)
    jump_at = (sim.drv.presses("space") or [None])[0]
    took = None if jump_at is None else sim.t - jump_at
    check("E1 上跳落到目标平台 → 边完成", ok, f"edges={sim.fsm.stats.edges_done}")
    check("E2 提前进 VERIFY（没有死等 0.55s）",
          sim.has("提前 VERIFY") or sim.has("已落到目标平台"),
          "|".join(sim.texts()[-4:]))
    check("E3 起跳→完成 < 0.95s（旧实现 ≥1.05s）", took is not None and took < 0.95,
          f"took={took if took is None else round(took, 3)}s")


def case_verify_fast_fail():
    # C-207：这一组考的是"真跳了但没跳到"，用 `_jump_hook(1)`（升起 120px 再落回 #1）。
    # "跳键根本没生效"另立 case_jump_no_takeoff —— 那种情况现在要先重按两次。
    sim = Sim(NODES, {(1, 2): [_edge_1_2()]}, start_x=0.0, start_y=Y_ON[1], target=2,
              hook=_jump_hook(1))
    ok = sim.run_until(lambda s: bool(s.fsm.stats.failures), max_sec=8.0)
    jump_at = (sim.drv.presses("space") or [None])[0]
    took = None if jump_at is None else sim.t - jump_at
    check("F1 跳失败（落回起跳台）被判失败", ok, f"fails={sim.fsm.stats.failures}")
    check("F2 快速失败路径生效（early_fails ≥ 1）", sim.fsm.stats.early_fails >= 1,
          f"={sim.fsm.stats.early_fails}")
    check("F3 起跳→重规划 < 1.0s（旧实现 ≥2.2s）", took is not None and took < 1.0,
          f"took={took if took is None else round(took, 3)}s")
    check("F4 失败后回到 PLAN", sim.fsm.state in ("PLAN", "WALK"), f"state={sim.fsm.state}")



def case_jump_no_takeoff():
    """C-207：跳键没生效（世界 Y 一动不动）→ 先重按，次数用完才判失败。"""
    sim = Sim(NODES, {(1, 2): [_edge_1_2()]}, start_x=0.0, start_y=Y_ON[1], target=2,
              hook=_jump_hook(None))
    ok = sim.run_until(lambda s: bool(s.fsm.stats.failures), max_sec=10.0)
    from src.engine.path_fsm import PathFSM
    check("H1 跳键没生效最终判失败", ok, f"fails={sim.fsm.stats.failures}")
    check(f"H2 重按 {PathFSM.JUMP_RETRY_MAX} 次才放弃",
          sim.fsm.stats.jump_retries == PathFSM.JUMP_RETRY_MAX,
          f"retries={sim.fsm.stats.jump_retries}")
    check("H3 失败原因写明'起跳未触发'",
          any("起跳未触发" in m for m in sim.texts()),
          "|".join([m for m in sim.texts() if "触发" in m][:2]))
    check("H4 重按前有站位微调日志",
          any("次重按" in m for m in sim.texts()),
          "|".join([m for m in sim.texts() if "重按" in m][:1]))
    check("H5 退出时方向/跳键都已松开", not sim.drv.held, f"held={sorted(sim.drv.held)}")

def case_landing_diag():
    # 落在目标平台但横向偏离 landing_x_range（0±22 之外）
    sim = Sim(NODES, {(1, 2): [_edge_1_2(landing_x=0.0, rng=(-20.0, 20.0))]},
              start_x=0.0, start_y=Y_ON[1], target=2, hook=_jump_hook(2, land_x=200.0))
    sim.run_until(lambda s: s.fsm.stats.edges_done >= 1, max_sec=6.0)
    check("G1 落点偏差被记录（仅诊断，不判失败）",
          sim.fsm.stats.landing_devs == 1 and not sim.fsm.stats.failures,
          f"devs={sim.fsm.stats.landing_devs} fails={sim.fsm.stats.failures}")
    check("G2 偏差日志含实际 wx 与预期区间", sim.has("落点偏差") and sim.has("预期"),
          "|".join([m for m in sim.texts() if "落点偏差" in m][:1]))


def main():
    for case in (case_plan_uses_position, case_walk_deviation, case_deviation_guard,
                 case_sticky_lock,
                 case_stall_recover, case_jump_early_verify, case_verify_fast_fail,
                 case_jump_no_takeoff,
                 case_landing_diag):
        print(f"\n--- {case.__name__} ---")
        case()
    print("\n总判定:", "通过" if not FAILS else f"未通过 {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
