"""test_down_jump_sim.py - DOWN_JUMP 非阻塞时序的离屏仿真（无需游戏）

验证三件事：
  1. `PathFSM._release_all()` 会释放 `down` 与 `jump_key`（不再粘键）；
  2. 首次"只趴下没跳下去"时，会在确认窗口后**自动补跳**（非阻塞、时间戳驱动）；
  3. 补跳成功后进入 VERIFY 并完成该边。

假世界模型：
  - 只有"先按住 down ≥ 预压时长，再按 jump ≥ 跳跃时长"才会真的下落；
  - `--fail-first N` 让前 N 次尝试故意失败（模拟漏键/被吞键）。
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.engine.path_fsm import PathFSM


class FakeNode:
    def __init__(self, nid, x_min, x_max, y):
        self.id = nid
        self.x_min = x_min
        self.x_max = x_max
        self.y = y


class FakeEdge:
    def __init__(self, f, t, action, trigger_x, takeoff_x=None, ladder_id=None):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.trigger_x = trigger_x
        self.takeoff_x = takeoff_x
        self.ladder_id = ladder_id


class FakeGraph:
    def __init__(self):
        self.nodes = {1: FakeNode(1, -300, 300, -85), 2: FakeNode(2, -300, 300, 215)}
        self.ladder_ropes = {}

    def find_path(self, a, b, edge_penalty_fn=None):
        if a == b:
            return []
        return [FakeEdge(a, b, "DOWN_JUMP", trigger_x=0.0, takeoff_x=0.0)]


class FakeDriver:
    def __init__(self):
        self.held = set()
        self.down_since = None
        self.log = []
        self.released = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.log.append((time.perf_counter(), "down", k))
            if k == "down":
                self.down_since = time.perf_counter()

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.log.append((time.perf_counter(), "up", k))
            self.released.append(k)
            if k == "down":
                self.down_since = None


class FakeClimber:
    def __init__(self, drv, graph, fail_first=1):
        self.drv = drv
        self.graph = graph
        self.jump_key = "space"
        self.world_fn = None
        self.feet_offset_world = 0.0
        self.fail_first = fail_first
        self.attempts = 0
        self.fell = False
        self.y = -85.0

    def platform_of(self, world):
        if world is None:
            return None
        return 2 if world[1] > 100 else 1

    # 世界的"物理"：满足时序才下落
    def make_world(self):
        def world():
            now = time.perf_counter()
            if not self.fell:
                # 检查是否刚刚发生了一次合格的 down+jump
                downs = [t for (t, kind, k) in self.drv.log if k == "down" and kind == "down"]
                jumps = [t for (t, kind, k) in self.drv.log if k == "space" and kind == "down"]
                if downs and jumps:
                    dj = max(jumps)
                    prior_down = [d for d in downs if d < dj]
                    if prior_down and (dj - max(prior_down)) >= 0.10 and (now - dj) >= 0.12:
                        self.attempts += 1
                        if self.attempts > self.fail_first:
                            self.fell = True
                            self.y = 215.0
            return (0.0, self.y)
        return world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail-first", type=int, default=1, help="前 N 次尝试故意不落地")
    args = ap.parse_args()

    drv = FakeDriver()
    graph = FakeGraph()
    rc = FakeClimber(drv, graph, fail_first=args.fail_first)
    rc.world_fn = rc.make_world()
    fsm = PathFSM(graph, rc, rc.world_fn, log=lambda *a, **k: None)
    fsm.MAX_FAILS_PER_EDGE = 4

    ticks, states = [], []
    fsm.start(2)
    period = 1 / 40
    deadline = time.time() + 12.0
    while not fsm.done and time.time() < deadline:
        t0 = time.perf_counter()
        fsm.tick(t0)
        ticks.append((time.perf_counter() - t0) * 1000)
        states.append(fsm.state)
        rest = period - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)

    s = sorted(ticks)
    released_down = "down" in drv.released
    released_jump = "space" in drv.released
    print(f"结果: ok={fsm.ok} 边完成={fsm.stats.edges_done} 尝试次数={rc.attempts} 落地={rc.fell}")
    print(f"tick: 次数={len(ticks)} 均值={statistics.mean(ticks):.3f}ms "
          f"P95={s[int(len(s)*0.95)-1]:.3f}ms 最大={s[-1]:.3f}ms")
    print(f"_release_all 释放 down={released_down} jump_key={released_jump}")
    print("判定:", "通过" if (fsm.ok and released_down and released_jump and max(ticks) < 25) else "未通过")


if __name__ == "__main__":
    main()
