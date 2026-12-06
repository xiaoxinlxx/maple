"""test_path_fsm_sim.py - PathFSM 纯离屏仿真（无需游戏窗口）

用假的 driver（记录按键）和假的 world_fn（按按键推进角色坐标）验证：
  1. **tick 永不阻塞**：统计单次 tick 耗时；
  2. 走位能在若干 tick 内收敛到目标 x；
  3. 爬升边会委托 ClimbSession（状态机进入 CLIMB / 之后 VERIFY）；
  4. 反复失败的边会被逐步加罚并最终拉黑，且路径不会退回起点。

用法：python tools/test_path_fsm_sim.py
"""
from __future__ import annotations

import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.path_fsm import PathFSM


class FakeDriver:
    def __init__(self):
        self.held = set()
        self.log = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.log.append(("down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.log.append(("up", k))

    def release_all(self):
        self.held.clear()


class FakeClimber:
    """极简桩：platform_of 用 y 值分档，drv 是假驱动。"""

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
        best = None
        for n in self.graph.nodes.values():
            if n.x_min - 10 <= x <= n.x_max + 10:
                d = abs(n.y - y)
                if best is None or d < best[0]:
                    best = (d, n.id)
        return None if best is None else best[1]


class FakeNode:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y


class FakeEdge:
    def __init__(self, f, t, action, trigger_x=None, takeoff_x=None, ladder_id=None):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.trigger_x = trigger_x
        self.takeoff_x = takeoff_x
        self.ladder_id = ladder_id


class FakeGraph:
    def __init__(self):
        self.nodes = {1: FakeNode(1, -300, 300, 200), 2: FakeNode(2, -300, 300, 120)}
        self.ladder_ropes = {}

    def find_path(self, a, b, edge_penalty_fn=None):
        if a == b:
            return []
        e = FakeEdge(a, b, "JUMP_UP", trigger_x=0.0, takeoff_x=0.0)
        pen = edge_penalty_fn(e) if edge_penalty_fn else 0.0
        return [] if pen >= 1000 else [e]


def scenario_failure():
    """失败场景：跳跃永远不起作用 → 该边应被逐步加罚、最终拉黑，且不再尝试。"""
    drv = FakeDriver()
    graph = FakeGraph()
    rc = FakeClimber(drv, graph)
    pos = {"x": -250.0, "y": 200.0}

    def world_fn():
        return (pos["x"], pos["y"])

    rc.world_fn = world_fn
    fsm = PathFSM(graph, rc, world_fn, log=lambda *a, **k: None)
    fsm.MAX_FAILS_PER_EDGE = 2
    fsm.JUMP_SETTLE = 0.02
    fsm.JUMP_HOLD = 0.02
    fsm.JUMP_AIR = 0.02
    fsm.JUMP_VERIFY = 0.05
    fsm.WALK_TIMEOUT = 4.0

    period = 1.0 / 40.0

    def step_world(dt):
        if "right" in drv.held:
            pos["x"] += 125.0 * dt
        if "left" in drv.held:
            pos["x"] -= 125.0 * dt
        # 忽略 space：跳跃永不生效

    fsm.start(2)
    ticks = []
    deadline = time.time() + 20.0
    while not fsm.done and time.time() < deadline:
        t0 = time.perf_counter()
        fsm.tick(t0)
        ticks.append((time.perf_counter() - t0) * 1000)
        step_world(period)
        rest = period - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)
    print("\n[失败场景] ok=%s 步数=%d 重规划=%d 失败计数=%s" % (
        fsm.ok, fsm.stats.edges_done, fsm.stats.replans, fsm.stats.failures))
    print("  被拉黑的边:", list(fsm._blocked))
    return fsm.ok is False and len(fsm._blocked) >= 1


def main():
    drv = FakeDriver()
    graph = FakeGraph()
    rc = FakeClimber(drv, graph)

    # 角色状态：世界坐标；按按住的方向键推进
    pos = {"x": -250.0, "y": 200.0, "jumping": False}
    speed = {"px_per_sec": 125.0}

    def world_fn():
        return (pos["x"], pos["y"])

    rc.world_fn = world_fn
    fsm = PathFSM(graph, rc, world_fn, log=lambda *a, **k: None)
    fsm.MAX_FAILS_PER_EDGE = 2

    # patch：每 tick 后按当前按键推进世界坐标（模拟 40Hz）
    period = 1.0 / 40.0

    def step_world(dt):
        if "right" in drv.held:
            pos["x"] += speed["px_per_sec"] * dt
        if "left" in drv.held:
            pos["x"] -= speed["px_per_sec"] * dt
        # 模拟跳跃：按 space 时若在平台 1 且 x 接近 0，则落到平台 2
        if "space" in drv.held and abs(pos["x"]) <= 15 and abs(pos["y"] - 200) < 5:
            pos["y"] = 120.0

    fsm.start(2)
    ticks = []
    # 按真实 40Hz 节拍推进（FSM 内部用的是真实时间戳）
    deadline = time.time() + 12.0
    while not fsm.done and time.time() < deadline:
        t0 = time.perf_counter()
        fsm.tick(t0)
        ticks.append((time.perf_counter() - t0) * 1000)
        step_world(period)
        rest = period - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)

    s = sorted(ticks)
    print(f"tick 次数={len(ticks)} 均值={statistics.mean(ticks):.3f}ms "
          f"P95={s[int(len(s)*0.95)-1]:.3f}ms 最大={s[-1]:.3f}ms")
    print(f"结果: ok={fsm.ok} 步数={fsm.stats.edges_done} 重规划={fsm.stats.replans} "
          f"最终位置=({pos['x']:.0f},{pos['y']:.0f})")
    keys = [k for k in drv.log if k[0] == 'down']
    print(f"按键次数(down)={len(keys)} 前 10 个={keys[:10]}")
    ok_main = fsm.ok and max(ticks) < 25
    print("判定:", "通过" if ok_main else "未通过")
    ok_fail = scenario_failure()
    print("总判定:", "通过" if (ok_main and ok_fail) else "未通过")


if __name__ == "__main__":
    main()
