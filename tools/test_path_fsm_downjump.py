"""test_path_fsm_downjump.py - DOWN_JUMP 失败分流 / 穿层快判 的离屏回归（无需游戏）

覆盖 D-124 的两条改动：
  A. **连续未下落 → 直接判失败**：`DJ_MAX_RETRY` 次补跳仍没掉下去时，必须走
     `_fail_edge`（进 PLAN 重规划 + 记失败计数），**不能**进 VERIFY 空等 1.2s，
     否则 VERIFY 会把"没掉下去"的边当成完成（edges_done 虚高）。
  B. **穿过目标层 → 快速判失败**：长落差下跳（#12→#6，落差 240px）掉到更低的
     #1 时，VERIFY 应在 ~0.25s 内判失败，而不是等满 1.2s，并记失败计数。

判据：
  - 两种场景的失败计数都出现在 `stats.failures`，且 `edges_done == 0`；
  - 场景 A 全程不进 VERIFY；
  - 场景 B 从进入 VERIFY 到判失败 < 0.9s（旧实现固定等 1.2s）；
  - 结束时 `down` / `jump_key` 均未按住（不粘键）；
  - 单次 tick < 25ms（40Hz 不阻塞）。

用法：python tools/test_path_fsm_downjump.py
"""
from __future__ import annotations

import os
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
    def __init__(self, f, t, action, trigger_x=0.0, takeoff_x=0.0, ladder_id=None):
        self.from_id = f
        self.to_id = t
        self.action = action
        self.trigger_x = trigger_x
        self.takeoff_x = takeoff_x
        self.ladder_id = ladder_id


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
    """#12 y=-325 / #6 y=-85 / #1 y=215：104040000 的三层真实高度。"""

    def __init__(self):
        self.nodes = {
            1: FakeNode(1, -400, 400, 215),
            6: FakeNode(6, -400, 400, -85),
            12: FakeNode(12, -400, 400, -325),
        }
        self.ladder_ropes = {}

    def find_path(self, a, b, edge_penalty_fn=None):
        if a == b:
            return []
        if a == 12 and b == 6:
            e = FakeEdge(12, 6, "DOWN_JUMP")
            pen = edge_penalty_fn(e) if edge_penalty_fn else 0.0
            return [] if pen >= 1000 else [e]
        return []                       # 掉到别层后无路可走 → 结束，便于断言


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


def run_scenario(fall_to):
    """fall_to=None → 永远跳不下去；fall_to=215 → 一路穿到 #1。"""
    drv = FakeDriver()
    graph = FakeGraph()
    rc = FakeClimber(drv, graph)
    pos = {"x": 0.0, "y": -325.0}

    def world_fn():
        return (pos["x"], pos["y"])

    rc.world_fn = world_fn
    fsm = PathFSM(graph, rc, world_fn, log=lambda *a, **k: None)
    fsm.MAX_FAILS_PER_EDGE = 2

    period = 1.0 / 40.0
    fsm.start(6)
    t_verify_at = None
    verify_ms = None
    verify_entered = False
    ticks = []
    t_end = time.time() + 12.0
    while not fsm.done and time.time() < t_end:
        t0 = time.perf_counter()
        fsm.tick(t0)
        ticks.append((time.perf_counter() - t0) * 1000)
        now = time.perf_counter()
        if fsm.state == "VERIFY":
            verify_entered = True
            if t_verify_at is None:
                t_verify_at = now
        elif t_verify_at is not None and verify_ms is None:
            verify_ms = (now - t_verify_at) * 1000

        # 世界模型：按下 down + jump 后 0.12s 开始下落（一次性落到目标层）
        if fall_to is not None and pos["y"] == -325.0:
            downs = [t for (t, kind, k) in drv.log if kind == "down" and k == "down"]
            jumps = [t for (t, kind, k) in drv.log if kind == "down" and k == "space"]
            if downs and jumps:
                dj = max(jumps)
                if any(d < dj for d in downs) and (now - dj) >= 0.12:
                    pos["y"] = float(fall_to)
        rest = period - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)

    return fsm, {
        "state": fsm.state,
        "edges_done": fsm.stats.edges_done,
        "failures": dict(fsm.stats.failures),
        "verify_entered": verify_entered,
        "verify_ms": verify_ms,
        "down_held": "down" in drv.held,
        "jump_held": rc.jump_key in drv.held,
        "ticks_max_ms": max(ticks) if ticks else 0.0,
        "ticks_p95_ms": sorted(ticks)[int(len(ticks) * 0.95) - 1] if ticks else 0.0,
        "pos_y": pos["y"],
    }


def main():
    ok_all = True

    # ---- A：连续未下落 → 直接判失败（不得进 VERIFY 空等）----
    fsm, info = run_scenario(None)
    print("\n[A 连续未下落]")
    print(f"  结束状态={info['state']} 边完成={info['edges_done']} 失败计数={info['failures']}")
    print(f"  是否进过 VERIFY={info['verify_entered']}（期望 False）")
    print(f"  结束时 down 按住={info['down_held']} jump 按住={info['jump_held']}")
    print(f"  tick P95={info['ticks_p95_ms']:.3f}ms 最大={info['ticks_max_ms']:.3f}ms")
    ok_a = (info["edges_done"] == 0 and len(info["failures"]) >= 1
            and not info["verify_entered"]
            and not info["down_held"] and not info["jump_held"]
            and info["ticks_max_ms"] < 25.0)
    print("  判定:", "通过" if ok_a else "未通过")

    # ---- B：穿过目标层 → VERIFY 快速判失败 ----
    fsm, info = run_scenario(215)
    print("\n[B 穿过目标层 #12→#1]")
    print(f"  结束状态={info['state']} 边完成={info['edges_done']} 失败计数={info['failures']}")
    print(f"  进 VERIFY 后到判失败={None if info['verify_ms'] is None else round(info['verify_ms'])}ms"
          f"（期望 < 900ms，旧实现固定 1200ms）")
    print(f"  结束时 down 按住={info['down_held']} jump 按住={info['jump_held']}")
    ok_b = (info["edges_done"] == 0 and len(info["failures"]) >= 1
            and info["verify_ms"] is not None and info["verify_ms"] < 900.0
            and not info["down_held"] and not info["jump_held"]
            and info["ticks_max_ms"] < 25.0)
    print("  判定:", "通过" if ok_b else "未通过")

    ok_all = ok_a and ok_b
    print("\n总判定:", "通过" if ok_all else "未通过")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
