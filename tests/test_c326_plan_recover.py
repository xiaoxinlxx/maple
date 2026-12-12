"""test_c326_plan_recover.py —— C-326 掉层后 PathFSM 反复卡死 PLAN

实机根因（logs/grind_20261212_145933.log，15:11:22~15:17:43）：
  29 次回位里 28 次死在 `中止 规划阶段拿不到世界坐标`；同期 `[locate] 世界坐标冻结`
  证据长期是 `锚点位移=2px 画面滚动帧=3 冻结=4.7s y固=1` —— 角色**原地站着**，
  画面差分来自怪物/技能特效，却被当成"人在走但坐标冻结"，于是清 `_loc_cache`
  → 进滚动匹配 → `locate_ok=False` → `_snapshot_world()` 超 2s 宽限返回 None
  → PLAN 干等 6s 后 abort → 2s/8s 冷却循环。

覆盖：
  A. 看门狗：原地（锚点净位移 <10px）时画面差分不得单独定罪；无移动指令时同样不定罪；
     锚点真位移 / 锚点缺失（旧的降级路径）仍能正常触发
  B. 跨层跳变二次确认 `jump_needs_confirm`（#1/#2/#9/#13 同 X 不同 Y）
  C. `_snapshot_world()` 在 PLAN 阶段用 `world_stale_grace_plan_sec`（默认 6s）；
     非 PLAN 仍严格返回 None（WALK/VERIFY 口径不变）
  D. `start_path()` 启动前把当前有效坐标刷进 `_last_matched_world`
  E. 把宽限后的坐标喂给真 PathFSM，能规划出边并离开 PLAN（不再卡 6s abort）
  F. 接线与配置项

运行：`.venv\\Scripts\\python.exe tests/test_c326_plan_recover.py`
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 看门狗：原地差分不得单独定罪 ---")
    from src.vision.minimap_locator import LocateFreezeWatchdog

    def feed(wd, n=12, anchor_x=500.0, anchor_y=300.0, scene=12.0, step=0.2,
             actively_moving=True, world_x=100.0, world_y=0.0):
        t0 = 1000.0
        hits = 0
        for i in range(n):
            if wd.update(t0 + i * step, world_x, anchor_x, scene, world_y=world_y,
                         anchor_y=anchor_y, actively_moving=actively_moving):
                hits += 1
        return hits

    # A1：锚点只动 2px、画面差分一直 12（≥8）、耗时 2.2s>hold 1.5s → 不得触发
    wd = LocateFreezeWatchdog()
    hits = feed(wd, anchor_x=500.0)
    # 让锚点始终只动 2px：单独喂"先 500 再 502"
    wd2 = LocateFreezeWatchdog()
    t0 = 1000.0
    h2 = 0
    for i in range(12):
        ax = 500.0 if i == 0 else 502.0
        if wd2.update(t0 + i * 0.2, 100.0, ax, 12.0, world_y=0.0, anchor_y=300.0,
                      actively_moving=True):
            h2 += 1
    check("A1 原地（锚点净位移 2px）+ 画面差分 → 不触发", h2 == 0, f"hits={h2}")
    check("A2 记录被拒原因", "原地差分被拒" in str(wd2.last_block_reason),
          wd2.last_block_reason)

    # A3：同一场景但"没有主动移动指令" → 仍不触发
    wd3 = LocateFreezeWatchdog()
    h3 = 0
    for i in range(12):
        ax = 500.0 if i == 0 else 502.0
        if wd3.update(1000.0 + i * 0.2, 100.0, ax, 12.0, world_y=0.0, anchor_y=300.0,
                      actively_moving=False):
            h3 += 1
    check("A3 无移动指令 + 原地差分 → 不触发", h3 == 0, f"hits={h3}")

    # A4：锚点真的横移 60px 且 world_x 冻结 → 必须触发（真冻结检测保留）
    wd4 = LocateFreezeWatchdog()
    h4 = 0
    for i in range(12):
        ax = 500.0 + i * 6.0           # 累计 66px
        if wd4.update(1000.0 + i * 0.2, 100.0, ax, 4.0, world_y=0.0, anchor_y=300.0,
                      actively_moving=True):
            h4 += 1
    check("A4 锚点真位移 + world_x 冻结 → 触发", h4 == 1, f"hits={h4}")
    check("A5 触发证据含锚点/指令标记",
          "锚点=有" in str(wd4.last_evidence) and "指令=有" in str(wd4.last_evidence),
          wd4.last_evidence)

    # A6：锚点缺失（旧的降级路径）仍允许用画面差分判定
    wd6 = LocateFreezeWatchdog()
    h6 = 0
    for i in range(12):
        if wd6.update(1000.0 + i * 0.2, 100.0, None, 12.0, world_y=0.0, anchor_y=None,
                      actively_moving=True):
            h6 += 1
    check("A6 锚点缺失时仍可凭画面差分触发（旧行为保留）", h6 == 1, f"hits={h6}")

    # A7：垂直移动豁免仍有效（world_y 变化 ≥20px 不算冻结）
    wd7 = LocateFreezeWatchdog()
    h7 = 0
    for i in range(12):
        if wd7.update(1000.0 + i * 0.2, 100.0, 500.0 + i * 6.0, 12.0,
                      world_y=0.0 + i * 30.0, anchor_y=300.0, actively_moving=True):
            h7 += 1
    check("A7 爬绳/上下移动豁免保持", h7 == 0, f"hits={h7}")

    # A8：反事实对照 —— 把新门控关掉（min_scene_anchor_px=0）时应恢复"误触发"，
    # 证明 A1/A3 的不触发确实是门控起的作用，而不是数据凑巧没到阈值。
    wd8 = LocateFreezeWatchdog(min_scene_anchor_px=0.0)
    h8 = 0
    for i in range(12):
        ax = 500.0 if i == 0 else 502.0
        if wd8.update(1000.0 + i * 0.2, 100.0, ax, 12.0, world_y=0.0, anchor_y=300.0,
                      actively_moving=True):
            h8 += 1
    check("A8 关掉门控后同样的原地数据会误触发（对照组）", h8 == 1, f"hits={h8}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 跨层跳变二次确认 ---")
    from src.vision.minimap_locator import jump_needs_confirm as J

    prev, pts = (1000.0, -26.0), 100.0
    # 同层小跳（Δy<600）→ 不拦
    need, pend = J(prev, pts, (1010.0, -30.0), 100.5)
    check("B1 同层小跳不拦", need is False and pend is None, f"{need},{pend}")
    # 跨层大跳（Δy=700, Δx=1500）→ 第一帧挂起
    need, pend = J(prev, pts, (2500.0, -726.0), 100.5)
    check("B2 跨层大跳第一帧挂起", need is True and pend is not None, f"{need},{pend}")
    # 第二帧落在 pending ±120px → 接受
    need2, pend2 = J(prev, pts, (2510.0, -730.0), 100.9, pending=pend)
    check("B3 第二帧一致 → 接受", need2 is False and pend2 is None, f"{need2},{pend2}")
    # 第二帧跳到别处 → 继续挂起
    need3, pend3 = J(prev, pts, (900.0, -1500.0), 100.9, pending=pend)
    check("B4 第二帧不一致 → 仍挂起", need3 is True and pend3 is not None, f"{need3},{pend3}")
    # 旧值太老（>3s）→ 不做连续性判断
    need4, pend4 = J(prev, pts, (2500.0, -726.0), 120.0)
    check("B5 旧值过期不拦", need4 is False, f"{need4}")
    # 同层小横移（300px/0.5s ≈ 600px/s，物理可达）→ 不拦。
    # 注：C-327 起 X 方向"物理不可能"的瞬移（>500px 且 ≤0.5s）会被拦，见 test_c327 B4。
    need5, _ = J((1000.0, -26.0), pts, (1300.0, -26.0), 100.5)
    check("B6 同层横移 300px 不拦", need5 is False, f"{need5}")


# ---------------------------------------------------------------- C/D
class _Snap:
    def __init__(self, wx, wy, ok=True):
        self.world_x, self.world_y, self.locate_ok = wx, wy, ok


class _Vision:
    def __init__(self, snap):
        self._s = snap

    def snapshot(self):
        return self._s


class _PF:
    def __init__(self, state="PLAN", done=False):
        self.state, self.done = state, done


def _bot(cfg=None, pf_state="PLAN", snap=None):
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = dict(cfg or {})
    w.vision = _Vision(snap if snap is not None else _Snap(0.0, 0.0, ok=False))
    w.path_fsm = _PF(pf_state)
    w._last_matched_world = ((777.0, -26.0), time.perf_counter() - 4.5)
    w._world_stale_logged = False
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._ensure_climber = lambda: None
    return w


def group_c():
    print("\n--- C. _snapshot_world 的 PLAN 宽限 ---")
    w = _bot({"world_stale_grace_plan_sec": 6.0})
    got = w._snapshot_world()
    check("C1 PLAN 下 4.5s 旧坐标仍在宽限内（旧实现返回 None）", got == (777.0, -26.0), f"{got}")
    check("C2 有宽限说明日志", any("PLAN 宽限" in m for m in w.logs), str(w.logs[:1]))

    w2 = _bot({"world_stale_grace_plan_sec": 6.0}, pf_state="WALK")
    check("C3 WALK 阶段不吃旧坐标（严格口径）", w2._snapshot_world() is None)

    w3 = _bot({"world_stale_grace_plan_sec": 6.0})
    w3._last_matched_world = ((777.0, -26.0), time.perf_counter() - 7.0)
    check("C4 超宽限仍返回 None", w3._snapshot_world() is None)

    w4 = _bot({})
    check("C5 未配置时回落 world_stale_grace_sec 语义（默认 2s → 4.5s 超限）",
          w4._snapshot_world() is None)


def group_d():
    print("\n--- D. start_path 刷新最近坐标 ---")
    w = _bot({"world_stale_grace_plan_sec": 6.0},
             snap=_Snap(1234.0, -300.0, ok=True))
    w._last_matched_world = None
    w.start_path(6)                       # _ensure_climber 被 stub 成 None → 提前 return
    ok = bool(w._last_matched_world and abs(w._last_matched_world[0][0] - 1234.0) < 1e-6)
    check("D1 start_path 前把 live 坐标刷进 _last_matched_world", ok,
          f"{w._last_matched_world}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 真 PathFSM：拿到宽限坐标后能离开 PLAN ---")
    from src.engine.path_fsm import PathFSM
    from src.engine.platform_graph import PlatformGraph, PlatformEdge

    class _Node:
        def __init__(self, nid, x0, x1, y):
            self.id, self.x_min, self.x_max, self.y = nid, x0, x1, y
            self.center_x, self.center_y = (x0 + x1) / 2.0, y
            self.length = x1 - x0

        def surface_y_at(self, x):
            return float(self.y)

    class _Drv:
        def __init__(self):
            self.events = []

        def key_down(self, k):
            self.events.append(("down", k))

        def key_up(self, k):
            self.events.append(("up", k))

    class _RC:
        def __init__(self, g):
            self.drv, self.graph, self.jump_key = _Drv(), g, "space"
            self.feet_offset_world = 38.0
            self.world_fn = lambda: (500.0, 0.0)

        def platform_of(self, w, prefer_pid=None, to_id=None):
            if w is None:
                return prefer_pid
            try:
                x, y = float(w[0]), float(w[1])
            except (TypeError, ValueError, IndexError):
                return prefer_pid
            for nid, (x0, x1) in ((1, (0.0, 1000.0)), (2, (1000.0, 2000.0))):
                if (x0 - 20.0) <= x <= (x1 + 20.0) and abs(y) <= 200.0:
                    return nid
            return None

    g = PlatformGraph(map_id=1)
    for nid, (x0, x1) in ((1, (0.0, 1000.0)), (2, (1000.0, 2000.0))):
        g.add_node(_Node(nid, x0, x1, 0.0))
    g.add_edge(PlatformEdge(from_id=1, to_id=2, action="JUMP_RIGHT", cost=0.5,
                            trigger_x=980, landing_x=1020))

    logs = []
    fsm = PathFSM(g, _RC(g), lambda: (980.0, 0.0), log=logs.append)
    fsm.start(2)
    t0 = time.perf_counter()
    for i in range(4):
        fsm.tick(now=t0 + 0.2 * (i + 1))
    check("E1 有世界坐标 → 离开 PLAN（规划出边）",
          str(fsm.state) != "PLAN", f"state={fsm.state}")
    check("E2 没有出现「拿不到世界坐标」中止",
          not any("拿不到世界坐标" in m for m in logs),
          str([m for m in logs if "拿不到世界坐标" in m][:1]))

    # 反例：world_fn 恒 None → 仍会按设计中止（保留原有的失败可视性）
    logs2 = []
    fsm2 = PathFSM(g, _RC(g), lambda: None, log=logs2.append)
    fsm2.start(2)
    t1 = time.perf_counter()
    fsm2.tick(now=t1 + 0.2)
    fsm2.tick(now=t1 + 1.4)      # 触发"PLAN 等待世界坐标…"播报
    fsm2.tick(now=t1 + 7.0)      # 超 6s → 中止
    check("E3 world_fn=None 时仍按原设计走等待/中止路径",
          any("等待世界坐标" in m for m in logs2) or any("拿不到世界坐标" in m for m in logs2),
          str(logs2[:2]))
    check("E4 等待日志能区分 wp=None",
          any("wp=None" in m for m in logs2), str([m for m in logs2 if "PLAN" in m][:1]))


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 接线与配置 ---")
    import json
    cfg = json.loads(open(os.path.join(ROOT, "config.json"), encoding="utf-8").read())
    g = cfg.get("grind") or {}
    check("F1 config 有 world_stale_grace_plan_sec 且 ≥6",
          float(g.get("world_stale_grace_plan_sec", 0)) >= 6.0,
          str(g.get("world_stale_grace_plan_sec")))
    check("F2 config 有 locate_jump_guard_y_px",
          float(g.get("locate_jump_guard_y_px", 0)) >= 300.0,
          str(g.get("locate_jump_guard_y_px")))

    src = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    check("F3 看门狗调用传 actively_moving",
          "actively_moving=bool(_moving_now)" in src)
    check("F4 _hold_dir 给视觉打移动时间戳",
          "last_move_cmd_at = now" in src and "last_move_cmd_at" in src)
    check("F5 start_path 刷新 _last_matched_world",
          "C-326：启动前**先把当前有效世界坐标刷进" in src or
          "先把当前有效世界坐标刷进" in src)
    check("F6 发布侧跳变确认调用 jump_needs_confirm",
          "jump_needs_confirm(" in src and "抑制跨层跳变" in src)
    pf = open(os.path.join(ROOT, "src", "engine", "path_fsm.py"), encoding="utf-8").read()
    check("F7 PLAN 日志区分 wp=None / 未匹配平台",
          "wp=None（视觉未提供世界坐标）" in pf and "但未匹配到平台" in pf)


def main():
    print("=" * 74)
    print("C-326 掉层后 PathFSM 卡死 PLAN 的修复")
    print("=" * 74)
    group_a(); group_b(); group_c(); group_d(); group_e(); group_f()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
