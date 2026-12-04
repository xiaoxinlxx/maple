"""test_plan_perf.py - C-207：寻路耗时（控制环 40Hz 只有 25ms 预算）（离线）

真机 `logs/_run_c205g.log`：
    [control] tick 均值=3.52ms P95=0.93ms 最大=415.50ms >30ms=5/300
    [control] tick 均值=4.68ms P95=22.41ms 最大=167.46ms >30ms=9/300

`PathFSM` 每次重规划都调 `find_path_from_position`，而它对**每一次边展开**
都要跑一遍"落点是否被上层平台遮挡"的判定 —— 该判定要遍历全部 87 个平台，
但结论只取决于 `(from_id, to_id, action)`，是静态的。实测单次寻路 14~18ms
（40Hz 预算 25ms 的 60%+），重规划一密集就把按键时序打歪。

本测试：
  A  缓存不改变结论：所有 JUMP 边的"缓存值"与"重算值"逐条一致；
  B  缓存真的省时间：清缓存 vs 不清缓存，后者平均耗时明显更低（相对比较，
     不依赖机器绝对性能）；
  C  PathFSM 的寻路埋点：plan_calls / plan_ms_total 会累计，慢规划会打日志。

用法：python tools/test_plan_perf.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.path_fsm import PathFSM
from src.vision.offline_maps import candidate_client_roots, load_map_dict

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


def load_graph():
    roots = candidate_client_roots(None, extra=[])
    md, _src = load_map_dict(101000000, roots)
    return PlatformGraphBuilder.build_from_map_dict(md, 101000000)


def group_a(graph):
    print("\n[组 A] 缓存不改变遮挡判定结论")
    edges = [e for lst in graph.edges.values() for e in lst
             if str(e.action).startswith("JUMP")]
    bad = []
    for e in edges:
        cached = graph._jump_landing_shadowed_by_overhead(e)
        fresh = graph._compute_shadowed(e)
        if bool(cached) != bool(fresh):
            bad.append((e.from_id, e.to_id, e.action, cached, fresh))
    check(f"{len(edges)} 条 JUMP 边结论一致", not bad, f"{bad[:3]}")
    cache = graph.__dict__.get("_shadow_cache", {})
    check("遮挡判定已写入缓存（不是空跑）", len(cache) > 0, f"{len(cache)} 条")


def _time_plans(graph, n=8):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        graph.find_path_from_position(1, 1346.0, 87)
        ts.append((time.perf_counter() - t) * 1000.0)
    return ts


def group_b(graph):
    print("\n[组 B] 边代价/可达性缓存后的寻路耗时")
    logs = []
    rc = ClimberStub()
    fsm = PathFSM(graph, rc, rc.world_fn, log=logs.append)
    fsm.target_pid = 87

    def cold():
        fsm._pen_cache.clear()
        fsm._feasible_cache.clear()
        graph.__dict__.pop("_shadow_cache", None)
        t = time.perf_counter()
        fsm._plan_path(1, (1500.0, 244.0))
        return (time.perf_counter() - t) * 1000.0

    def warm():
        t = time.perf_counter()
        fsm._plan_path(1, (1500.0, 244.0))
        return (time.perf_counter() - t) * 1000.0

    cold_ms = cold()
    warm_ms = [warm() for _ in range(8)]
    w_avg = sum(warm_ms) / len(warm_ms)
    print(f"    冷启动={cold_ms:.1f}ms  缓存后均值={w_avg:.1f}ms  最慢={max(warm_ms):.1f}ms")
    check("缓存后均值 < 冷启动的 60%", w_avg < cold_ms * 0.6,
          f"warm={w_avg:.1f} cold={cold_ms:.1f}")
    check("缓存后单次 < 12ms（40Hz 预算 25ms 的一半以内）", w_avg < 12.0, f"{w_avg:.1f}ms")
    check("缓存后最慢也不超 25ms 预算", max(warm_ms) < 25.0, f"{max(warm_ms):.1f}ms")


class Drv:
    def __init__(self):
        self.held = set()

    def key_down(self, k):
        self.held.add(k)

    def key_up(self, k):
        self.held.discard(k)


class ClimberStub:
    def __init__(self):
        self.drv = Drv()
        self.jump_key = "space"
        self.world_fn = lambda: (1500.0, 244.0)


def group_c(graph):
    print("\n[组 C] PathFSM 寻路埋点")
    logs = []
    rc = ClimberStub()
    fsm = PathFSM(graph, rc, rc.world_fn, log=logs.append)
    fsm.target_pid = 87
    route = fsm._plan_path(1, (1500.0, 244.0))
    check("规划返回非空路径", bool(route), f"{len(route)} 步")
    check("plan_calls 累计 1 次", fsm.stats.plan_calls == 1, f"{fsm.stats.plan_calls}")
    check("plan_ms_total > 0", fsm.stats.plan_ms_total > 0.0,
          f"{fsm.stats.plan_ms_total:.2f}ms")

    # 制造一次"慢规划"：把内部实现换成 sleep 12ms，验证告警确实会打出来
    real = fsm._plan_path_inner

    def slow(cur, wp):
        time.sleep(0.012)
        return real(cur, wp)

    fsm._plan_path_inner = slow
    logs.clear()
    _before = fsm.stats.plan_slow
    fsm._plan_path(1, (1500.0, 244.0))
    check("慢规划会打'寻路耗时'日志",
          any("寻路耗时" in x for x in logs),
          str([x for x in logs if "寻路耗时" in x][:1]))
    check("plan_slow 计数 +1", fsm.stats.plan_slow == _before + 1,
          f"{_before}→{fsm.stats.plan_slow}")
    fsm._plan_path_inner = real


def main():
    graph = load_graph()
    print(f"地图 101000000：平台 {len(graph.nodes)} 个 边 {len(graph.edges)} 条")
    group_a(graph)
    group_b(graph)
    group_c(graph)
    print(f"\n结果：PASS={PASS}  FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
