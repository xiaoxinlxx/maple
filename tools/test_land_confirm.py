"""test_land_confirm.py - C-205：落地确认（治"空中误判落地"）离线回归

真机案发现场（`logs/_run_c204.log`）：
    13:29:11 [pathfsm] 已落到目标平台 #4（0.15s）→ 提前 VERIFY
    13:29:11 [pathfsm] 边完成 5→4 (JUMP_RIGHT)
    13:29:12 [pathfsm] WALK 偏离原平台 #4 -> #1 ...
人其实还在空中，只是**穿过**了 #4 的判定带（`resolve_platform` 的
`DEFAULT_ACCEPT_PX=60` 会收），且 magnification=4 ⇒ 1 canvas px = 16 世界 px，
量化后世界 Y 会长时间同值，`_y_stable(0.12s)` 于是成立 → 提前宣布落地 →
下一条 WALK 把空中的人带出平台边缘，掉回底层。

本测试覆盖：
  A  `_landed_ok` 直判：残差（离支撑面）> `LAND_RESID_PX`（45px，实测正常
     落地残差 30~40px）判"没落地"；Y 窗口不足 0.30s 判"没落地"；贴面 +
     站稳 0.30s 才判落地；
  B  抛物线跳跃整链路：世界 Y 按 16px 量化喂 40Hz，**空中经过目标层判定带时
     绝不能完成边**，落地满 `LAND_CONFIRM_SEC` 后才允许 `边完成`；
  C  量化平台的"假站稳"：顶点附近 / 穿过目标层时的 0.12~0.20s 平台期不能算落地。

用法：python tools/test_land_confirm.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.path_fsm import PathFSM

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


# ---------------------------------------------------------------- 桩
class FakeNode:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y

    def surface_y_at(self, x):
        return float(self.y)


class FakeEdge:
    def __init__(self, f, t, action, takeoff_x=0.0, trigger_x=0.0):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.takeoff_x = takeoff_x
        self.trigger_x = trigger_x
        self.ladder_id = None
        self.landing_x = None
        self.landing_x_range = None


class FakeDriver:
    def __init__(self):
        self.held = set()
        self.log = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.log.append((time.perf_counter(), "down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.log.append((time.perf_counter(), "up", k))


class FakeGraph:
    """#5 (y=100, 长台) → #4 (y=52)：落差 48px 的平跳（真机 5→4 的形态）。"""

    def __init__(self):
        self.nodes = {
            5: FakeNode(5, -200, 400, 100),
            4: FakeNode(4, 120, 600, 52),   # 左沿要满足 reach_test 的可行域
        }
        self.ladder_ropes = {}

    def find_path(self, a, b, edge_penalty_fn=None):
        if a == b:
            return []
        e = FakeEdge(5, 4, "JUMP_RIGHT", takeoff_x=100.0)
        pen = edge_penalty_fn(e) if edge_penalty_fn else 0.0
        return [] if pen >= 1000 else [e]


class FakeClimber:
    def __init__(self, drv, graph):
        self.drv = drv
        self.graph = graph
        self.jump_key = "space"
        self.world_fn = None
        self.feet_offset_world = 0.0

    def platform_of(self, world):
        if world is None:
            return None
        x, y = world
        cands = [n for n in self.graph.nodes.values() if n.x_min <= x <= n.x_max]
        if not cands:
            return None
        return min(cands, key=lambda n: abs(n.y - y)).id


def make_fsm(graph=None, pos=None):
    graph = graph or FakeGraph()
    drv = FakeDriver()
    rc = FakeClimber(drv, graph)
    pos = pos if pos is not None else {"x": 0.0, "y": 100.0}

    def world_fn():
        return (pos["x"], pos["y"])

    rc.world_fn = world_fn
    fsm = PathFSM(graph, rc, world_fn, log=lambda *a, **k: None)
    return fsm, rc, drv, pos


# ---------------------------------------------------------------- 组 A
def group_a():
    print("\n[组 A] _landed_ok 直判：贴面 + 0.30s 稳定窗才算落地")
    fsm, rc, drv, pos = make_fsm()
    fsm.start(5)
    fsm.edge = FakeEdge(5, 4, "JUMP_RIGHT")

    def feed(y, span, step=0.02):
        """在 [-span, 0] 内喂一串 y 样本（步长 step），末样本时间 = now。"""
        fsm._y_hist.clear()
        t = 1.0
        n = max(3, int(round(span / step)) + 1)
        for i in range(n):
            fsm._track_y(t - (n - 1 - i) * step, y)
        return t

    # 1) 空中：残差 48px > 20 → 不判落地（哪怕 Y 完全不动）
    now = feed(0.0, 0.40)          # wy=0 → 离 #4(y=52) 残差 52px
    check("空中（残差 52px）Y 静止 0.40s → 不算落地",
          fsm._landed_ok(now, (0.0, 0.0), 4, 4) is False)

    # 2) 贴面但窗口只有 0.12s → 不判落地（这就是旧 JUMP_EARLY_MIN 的坑）
    now = feed(52.0, 0.12)
    check("贴面但只稳定 0.12s → 不算落地（旧 0.12s 门槛的坑）",
          fsm._landed_ok(now, (200.0, 52.0), 4, 4) is False)

    # 3) 贴面 + 稳定 0.30s → 判落地
    now = feed(52.0, 0.34)
    check("贴面且稳定 0.34s → 判落地",
          fsm._landed_ok(now, (200.0, 52.0), 4, 4) is True)

    # 4) 贴面 + 0.34s，但 pid 不是目标 → 不判
    check("pid 不是目标 → 不判落地",
          fsm._landed_ok(now, (200.0, 52.0), 4, 5) is False)

    # 5) 量化抖动 ±16px 仍算稳定（16px/px 口径）
    fsm._y_hist.clear()
    for i, y in enumerate([52.0, 68.0, 52.0, 68.0, 52.0, 68.0, 52.0, 68.0]):
        fsm._track_y(2.0 - (7 - i) * 0.05, y)
    check("±16px 量化抖动仍算站稳（容差按 1 canvas px 给）",
          fsm._landed_ok(2.0, (200.0, 52.0), 4, 4) is True)

    # 6) 离面 30px（实测正常落地残差 30~40px）→ 放宽到 45 后应判落地
    now = feed(82.0, 0.40)
    check("落进 60px 判定带、离面 30px（实测正常落地残差）→ 判落地",
          fsm._landed_ok(now, (200.0, 82.0), 4, 4) is True)

    # 7) 离面 50px > LAND_RESID_PX=45 → 仍不判落地（判定带内但要防擦边）
    now = feed(102.0, 0.40)
    check("离面 50px（判定带内但超 45px 阈值）→ 不算落地",
          fsm._landed_ok(now, (200.0, 102.0), 4, 4) is False)


# ---------------------------------------------------------------- 组 B
def run_jump_arc(quantize=True):
    """模拟 5→4 的一次跳跃：起跳后按抛物线走 0.9s，落地后停住。

    返回 (完成边数, 完成时刻相对落地时刻的偏移, 是否在空中就完成)。
    """
    fsm, rc, drv, pos = make_fsm()
    pos["x"] = 100.0
    pos["y"] = 100.0
    fsm.start(4)                        # 目标 #4 → 规划 5→4 的 JUMP_RIGHT

    v0, g = -555.0, 2000.0
    period = 1.0 / 40.0
    t_jump = None
    t_land = None
    done_at = None
    done_early = False
    t0 = time.perf_counter()
    last_tick = t0
    while not fsm.done and (time.perf_counter() - t0) < 6.0:
        now = time.perf_counter()
        # 世界模型：看到 jump 键按下就开始抛物线；落到 y=52 就停住
        if t_jump is None:
            js = [t for (t, kind, k) in drv.log if kind == "down" and k == "space"]
            if js:
                t_jump = js[0]
        if t_jump is not None:
            el = now - t_jump
            apex_t = -v0 / g                     # 0.2775s
            y_raw = 100.0 + v0 * el + 0.5 * g * el * el
            if el > apex_t and y_raw >= 52.0:
                y_raw = 52.0
                if t_land is None:
                    t_land = now
            pos["y"] = float(int(round(y_raw / 16.0)) * 16) if quantize else y_raw
            if el > 0.02:
                pos["x"] = 100.0 + min(1.0, el * 2.0) * 120.0
        if fsm.state == "WALK":
            pos["x"] = 100.0                     # 先站到起跳点
        fsm.tick(now)
        if fsm.stats.edges_done and done_at is None:
            done_at = now
        if (fsm.stats.edges_done and t_land is not None
                and done_at is not None and done_at - t_land < 0.15):
            done_early = True
        rest = period - (time.perf_counter() - now)
        if rest > 0:
            time.sleep(rest)
        last_tick = now
    return fsm, {
        "edges_done": fsm.stats.edges_done,
        "done_rel": (None if (done_at is None or t_land is None) else done_at - t_land),
        "done_early": done_early,
        "t_land": t_land,
        "down_held": "down" in drv.held,
        "state": fsm.state,
        "failures": dict(fsm.stats.failures),
        "jump_log": [x for x in drv.log if x[2] == "space"][:3],
    }


def group_b():
    print("\n[组 B] 抛物线跳跃（16px 量化）：空中穿过目标层不得完成边")
    fsm, r = run_jump_arc(quantize=True)
    check("边最终完成", r["edges_done"] == 1, str(r))
    check("不是在空中完成的（落地后 ≥0.15s 才完成）",
          not r["done_early"], f"done_rel={r['done_rel']}")
    check("完成后没残留下趴键", r["down_held"] is False)

    print("\n[组 C] 同一跳，不量化（连续 y）：行为一致")
    fsm, r2 = run_jump_arc(quantize=False)
    check("边最终完成", r2["edges_done"] == 1, str(r2))
    check("不是在空中完成", not r2["done_early"], f"done_rel={r2['done_rel']}")


def main():
    print("=" * 66)
    print("C-205 落地确认离线回归（不需要游戏窗口）")
    print("=" * 66)
    group_a()
    group_b()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    print("=" * 66)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
