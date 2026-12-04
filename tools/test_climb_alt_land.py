"""test_climb_alt_land.py - C-208：爬升落点"同一绳道另一层"的辨识（离线）

真机案发现场（`logs/_run_c207.log` 21:29:31）：
    [climb] 静置检查：平台 11→25 ok=True
    [climb] 结束 ok=True
    [pathfsm] 边失败 (11, 21, 'JUMP_CLIMB_ROPE_UP', 9)：落点不符（期望 #21，实际 #25，
              已确认落地 0.30s）→ 重规划

爬绳本身**成功了**（climb 报 ok=True、人站在 #25 上），但拓扑把这条边的 to_id
标成 #21。查图可知：那条绳的绳顶 world y=-971，在 #25（y=-930）之上、#21（y=-772）
之下 —— 爬到顶必然站上 #25。#21/#25 在 x=557~786 区间重叠、表面差 47~157px，
就是"同一根绳穿过两层"。按 id 严格判就等于把每次成功的爬升都记成失败。

本测试：
  A  #21→#25（同一绳道，落点更高 86px）→ 认得出来，返回负高差；
  B  落到 #11（低了 517px）→ 认不出来（爬升落低是真失败）；
  C  落到 #19（高 82px 但 x 区间不重叠）→ 认不出来（不同走廊）；
  D  非爬升边（JUMP_UP）→ 不适用；
  E  端到端：VERIFY 时落在 #25 → 不记边失败，`edges_done` +1，改回 PLAN 重算；
  F  PathFSM 相位分段：`prof` 里能看到当前相位名与 total。

用法：python tools/test_climb_alt_land.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.path_fsm import PathFSM
from src.vision.offline_maps import candidate_client_roots, load_map_dict

PASS = 0
FAIL = 0
FOOT = 45.0
WX = 698.0          # 真机 21:29:31 的落点 wx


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


class Drv:
    def __init__(self):
        self.held = set()

    def key_down(self, k):
        self.held.add(k)

    def key_up(self, k):
        self.held.discard(k)


class ClimberStub:
    def __init__(self, graph):
        self.drv = Drv()
        self.jump_key = "space"
        self.graph = graph
        self.pos = (WX, -900.0)
        self.pid = 25
        self.feet_offset_world = FOOT
        self.world_fn = lambda: self.pos

    def platform_of(self, world):
        return self.pid


def make_fsm(graph):
    logs = []
    rc = ClimberStub(graph)
    fsm = PathFSM(graph, rc, rc.world_fn, log=logs.append)
    fsm.start(87)
    return fsm, rc, logs


def _edge(graph, frm, to, action):
    for e in graph.edges.get(frm, []):
        if int(getattr(e, "to_id", -1)) == int(to) and str(e.action) == action:
            return e
    return None


def group_a(graph):
    print("\n[组 A] 同一绳道另一层（#21 期望 / #25 实际）→ 认得出来")
    fsm, rc, _logs = make_fsm(graph)
    fsm.edge = _edge(graph, 11, 21, "JUMP_CLIMB_ROPE_UP")
    check("边存在（11→21 JUMP_CLIMB_ROPE_UP）", fsm.edge is not None)
    dy = fsm._climb_alt_landing(21, 25, (WX, -900.0))
    check("返回高差（不是 None）", dy is not None, f"{dy}")
    check("高差为负（落点更高）", dy is not None and dy < 0, f"{dy}")
    check("高差在 ±170px 内", dy is not None and abs(dy) <= fsm.CLIMB_ALT_DY, f"{dy}")


def group_b(graph):
    print("\n[组 B] 落到更低处（#11，-517px）→ 不认")
    fsm, rc, _logs = make_fsm(graph)
    fsm.edge = _edge(graph, 11, 21, "JUMP_CLIMB_ROPE_UP")
    check("返回 None", fsm._climb_alt_landing(21, 11, (WX, -400.0)) is None)


def group_c(graph):
    print("\n[组 C] x 区间不重叠（#19）→ 不认")
    fsm, rc, _logs = make_fsm(graph)
    fsm.edge = _edge(graph, 11, 21, "JUMP_CLIMB_ROPE_UP")
    a, b = graph.nodes[21], graph.nodes[19]
    lo = max(float(a.x_min), float(b.x_min))
    hi = min(float(a.x_max), float(b.x_max))
    check("前提：两平台 x 区间确实不重叠", hi - lo < fsm.CLIMB_ALT_OVERLAP, f"overlap={hi - lo:.0f}")
    check("返回 None", fsm._climb_alt_landing(21, 19, (WX, -900.0)) is None)


def group_d(graph):
    print("\n[组 D] 非爬升边 → 不适用")
    fsm, rc, _logs = make_fsm(graph)
    fsm.edge = _edge(graph, 21, 25, "JUMP_UP")
    check("边存在（21→25 JUMP_UP）", fsm.edge is not None)
    check("返回 None", fsm._climb_alt_landing(21, 25, (WX, -900.0)) is None)


def group_e(graph):
    print("\n[组 E] 端到端：VERIFY 落在 #25 → 不记边失败，改回 PLAN")
    fsm, rc, logs = make_fsm(graph)
    edge = _edge(graph, 11, 21, "JUMP_CLIMB_ROPE_UP")
    fsm.edge = edge
    fsm.path = [edge]
    rc.pid = 25
    wy = float(graph.nodes[25].surface_y_at(WX)) - FOOT
    rc.pos = (WX, wy)
    now = 1000.0
    fsm._goto("VERIFY", now)
    ok = False
    for _ in range(120):                      # ≤3s @40Hz
        now += 0.025
        fsm.tick(now)
        if fsm.state in ("PLAN", "DONE", "FAIL"):
            ok = (fsm.state == "PLAN")
            break
    check("改回 PLAN（不是 FAIL）", ok, f"state={fsm.state}")
    check("edges_done=1（这次爬升算数）", fsm.stats.edges_done == 1, f"{fsm.stats.edges_done}")
    check("没有记边失败", fsm.stats.early_fails == 0 and not fsm._fails,
          f"early_fails={fsm.stats.early_fails} fails={fsm._fails}")
    check("日志写明'爬升落点辨识'",
          any("爬升落点辨识" in x for x in logs),
          str([x for x in logs if "爬升落点辨识" in x][:1]))
    check("没有出现'落点不符'失败日志",
          not any("边失败" in x for x in logs),
          str([x for x in logs if "边失败" in x][:1]))


def group_f(graph):
    print("\n[组 F] 相位分段 prof")
    fsm, rc, _logs = make_fsm(graph)
    fsm.edge = _edge(graph, 11, 21, "JUMP_CLIMB_ROPE_UP")
    fsm.path = [fsm.edge]
    rc.pid = 25
    rc.pos = (WX, -900.0)
    fsm._goto("VERIFY", 1000.0)
    fsm.tick(1000.025)
    prof = getattr(fsm, "prof", {})
    check("prof 里有 total", "total" in prof, f"{sorted(prof)}")
    check("prof 里有相位名 VERIFY", "VERIFY" in prof, f"{sorted(prof)}")
    check("total ≥ 相位耗时", prof.get("total", 0) >= prof.get("VERIFY", 0) - 1e-9,
          f"{prof}")


def main():
    graph = load_graph()
    group_a(graph)
    group_b(graph)
    group_c(graph)
    group_d(graph)
    group_e(graph)
    group_f(graph)
    print(f"\n结果：PASS={PASS}  FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
