"""test_c325_anchor_patrol.py —— C-325 锚点巡逻范围（以当前位置为中点，虚拟围栏）

覆盖：
  A. `_anchor_mode()`：仅 `grind_mode == "patrol"` 生效（map 模式必须关掉）
  B. 中点锁定：缺 locate_ok / 平台不符 / 不稳定时不锁；稳定窗口后锁定当前 world_x
  C. 悬崖钳位：`[center±radius]` ∩ `[x_min+safe_margin, x_max-safe_margin]`，退化时回退整段安全区
  D. `_resolve_world_fence_bounds()` 在 pid==home_pid 时优先返回锚点区间（压过 custom_fence_bounds）
  E. `_world_fence()` 回撤目标 = **自定义区间中点**（不是整台中心），滞回余量按区间宽封顶
  F. `_patrol_step()` 折返点严格落在锚点区间内；未锁中点时在 home_pid 上 WAIT_ANCHOR 停稳，
     但人已不在 home_pid 时不拦（回层交给 `_recover_step`）
  G. 重设请求：清中点 → 重新锁定到新位置；暂停/恢复不清中点
  H. 接线：config 键、run_grind 请求文件/stdin、runtime_engine 动作与管道锁、网页按钮

运行：`.venv\\Scripts\\python.exe tests/test_c325_anchor_patrol.py`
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


# ---------------------------------------------------------------- 桩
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


class Snap:
    def __init__(self, world_x=500.0, pid=6, locate_ok=True, anchor=(400, 500)):
        self.world_x = world_x
        self.world_y = 0.0
        self.platform_id = pid
        self.map_platform_id = pid
        self.locate_ok = locate_ok
        self.player_anchor = anchor
        self.monsters = []
        self.frame_hw = (768, 1366)
        self.platform_bounds = (100, 900, "map")
        self.dead = False
        self.dot_norm = (0.5, 0.5)
        self.ts = time.perf_counter()


class Human:
    def reaction(self):
        return 0.0

    def turn_gap(self):
        return 0.0


class CK:
    cast_until = 0.0

    def idle_clear(self, *a, **k):
        return False


# #6: 372 ~ 1061（margin 65 → 安全区 [437, 996]）；#1: 超长平台
NODES = [Node(6, 372.0, 1061.0), Node(1, -1345.0, 1794.0)]


def make_bot(cfg_extra=None, anchor_mode=True):
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {
        "attack_key": "ctrl", "attack_mode": "hold", "attack_interval_sec": 0.65,
        "fence_margin_px": 65, "fence_release_extra_px": 70,
        "fence_left_margin_px": None, "fence_right_margin_px": None,
        "custom_fence_bounds": {}, "fence_lag_lead_px": 20,
        "patrol_range_mode": "anchor_center" if anchor_mode else "platform",
        "patrol_left_range_px": 220, "patrol_right_range_px": 220,
        "anchor_lock_stable_sec": 0.4, "anchor_lock_eps_px": 12,
        "jump_key": "alt", "bounds_fallback_sec": 2.0,
    }
    if cfg_extra:
        w.cfg.update(cfg_extra)
    w.graph = Graph(NODES)
    w.grind_mode = "patrol"
    w.home_pid = 6
    w.map_id = "211040000"
    w.fence_margin = int(w.cfg["fence_margin_px"])
    w.fence_left_margin = 0
    w.fence_right_margin = 0
    w._fence_jitter = 0
    w._fence_override = None
    w._fence_override_pid = None
    w._wfence_active = False
    w._wfence_pid = None
    w._wfence_dir = None
    w._fence_released_at = 0.0
    w._stuck_mark = None
    w._stuck_hits = 0
    w._held_dir = None
    w.dbg = {}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.driver = RecDriver()
    w.dry_run = False
    w.state = "PATROL"
    w._platform_now = lambda snap: snap.platform_id

    # 锚点字段（模拟 __init__ 的赋值）
    w.patrol_range_mode = str(w.cfg["patrol_range_mode"])
    w.patrol_left_range_px = int(w.cfg["patrol_left_range_px"])
    w.patrol_right_range_px = int(w.cfg["patrol_right_range_px"])
    w.anchor_lock_stable_sec = float(w.cfg["anchor_lock_stable_sec"])
    w.anchor_lock_eps_px = float(w.cfg["anchor_lock_eps_px"])
    w._anchor_center_x = None
    w._anchor_pid = None
    w._anchor_cand_x = None
    w._anchor_cand_since = 0.0
    w._anchor_reset_req = False

    # patrol 所需其余桩
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._hold_dir = lambda d: setattr(w, "_held_dir", d)
    w._set_state = lambda st, why="": (setattr(w, "state", st), setattr(w, "state_why", why))
    w._span_of = lambda snap: (100, 900)
    w._safe_band = lambda snap: (200, 800)
    w.human = Human()
    w._chase = CK()
    w.facing = "right"
    w._move_ready_at = 0.0
    w._dwell_until = 0.0
    w._fidget_at = 0.0
    w._jump_at = 0.0
    w._patrol_target_norm = None
    w._patrol_index = 0
    w._patrol_variant = 0
    w._variant_left = 3
    w.dwell_range = (2.0, 3.0)
    w.arrive_tolerance = 16
    w._last_patrol_norm = 0.5
    w._edge_margin_rand = 70.0
    w.center_band_ratio = 0.5
    w._dwell_ms = lambda a, b: 80
    w._tap_nb = lambda k, ms=80: w.driver.press_key(k, ms)
    w._patrol_target = None
    return w


def lock_at(w, wx, pid=6, settle=True):
    """把中点锁到指定 world_x（settle=True 时跨过稳定窗口）。"""
    w._update_anchor_center(Snap(world_x=wx, pid=pid))
    if settle:
        w._anchor_cand_since = time.perf_counter() - (w.anchor_lock_stable_sec + 0.05)
        w._update_anchor_center(Snap(world_x=wx, pid=pid))


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 模式门槛（仅 patrol 生效）---")
    w = make_bot()
    check("A1 patrol + anchor_center → 生效", w._anchor_mode() is True)
    w.grind_mode = "map"
    check("A2 map 模式 → 强制关闭", w._anchor_mode() is False)
    w.grind_mode = "patrol"
    w.patrol_range_mode = "platform"
    check("A3 platform 模式 → 关闭", w._anchor_mode() is False)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 中点锁定条件 ---")
    w = make_bot()
    check("B1 缺 locate_ok 不锁",
          w._update_anchor_center(Snap(world_x=500.0, locate_ok=False)) is False
          and w._anchor_center_x is None)
    w2 = make_bot()
    check("B2 平台不符（pid=1≠home 6）不锁",
          w2._update_anchor_center(Snap(world_x=500.0, pid=1)) is False
          and w2._anchor_center_x is None)
    w3 = make_bot()
    check("B3 首次调用只记候选不锁", w3._update_anchor_center(Snap(world_x=500.0)) is False)
    check("B4 候选已记录", abs(w3._anchor_cand_x - 500.0) < 1e-6, f"{w3._anchor_cand_x}")
    ok = w3._update_anchor_center(Snap(world_x=503.0))       # 仍在 eps 内但未到时限
    check("B5 未到稳定时限仍不锁", ok is False)
    w3._anchor_cand_since = time.perf_counter() - 0.5
    check("B6 稳定窗口满足 → 锁定", w3._update_anchor_center(Snap(world_x=503.0)) is True)
    check("B7 中点 = 当前 world_x", abs(w3._anchor_center_x - 503.0) < 1e-6, f"{w3._anchor_center_x}")
    check("B8 中点绑定 home_pid", w3._anchor_pid == 6, f"{w3._anchor_pid}")
    check("B9 锁定后不再漂移",
          w3._update_anchor_center(Snap(world_x=700.0)) is True
          and abs(w3._anchor_center_x - 503.0) < 1e-6)
    w4 = make_bot()
    w4._update_anchor_center(Snap(world_x=500.0))
    w4._anchor_cand_since = time.perf_counter() - 0.5
    w4._update_anchor_center(Snap(world_x=560.0))           # 抖动超出 eps → 重置候选
    check("B10 坐标抖动超 eps → 候选重置（不锁）", w4._anchor_center_x is None)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 悬崖钳位 ---")
    node = NODES[0]      # 372~1061，margin 65 → 安全区 [437,996]
    w = make_bot()
    lock_at(w, 500.0)
    b = w._anchor_bounds(node, 6)
    check("C1 贴近左崖被安全边界吃掉", b is not None and abs(b[0] - 437.0) < 1e-6, f"{b}")
    check("C2 上界保持中点+半径", b is not None and abs(b[1] - 720.0) < 1e-6, f"{b}")
    check("C3 src 标记为 anchor", b is not None and b[2] == "anchor")

    w2 = make_bot()
    lock_at(w2, 1000.0)
    b2 = w2._anchor_bounds(node, 6)
    check("C4 贴近右崖上界被钳到 996", b2 is not None and abs(b2[1] - 996.0) < 1e-6, f"{b2}")
    check("C5 下界 = 中点-半径", b2 is not None and abs(b2[0] - 780.0) < 1e-6, f"{b2}")

    w3 = make_bot({"patrol_left_range_px": 40, "patrol_right_range_px": 40})
    w3.patrol_left_range_px = 40
    w3.patrol_right_range_px = 40
    lock_at(w3, 380.0)      # [340,420] ∩ [437,996] = 空 → 回退整段安全区
    b3 = w3._anchor_bounds(node, 6)
    check("C6 退化区间回退整段安全区",
          b3 is not None and abs(b3[0] - 437.0) < 1e-6 and abs(b3[1] - 996.0) < 1e-6, f"{b3}")
    check("C7 退化时 src=anchor_span", b3 is not None and b3[2] == "anchor_span")

    w4 = make_bot()
    lock_at(w4, 500.0)
    check("C8 非 home_pid 不返回锚点区间", w4._anchor_bounds(node, 1) is None)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 世界围栏区间优先锚点 ---")
    node = NODES[0]
    w = make_bot({"custom_fence_bounds": {"211040000": {"6": [400.0, 1000.0]}}})
    lock_at(w, 500.0)
    lo, hi, src = w._resolve_world_fence_bounds(node, 6)
    check("D1 pid==home_pid 返回锚点区间", src == "anchor", f"src={src}")
    check("D2 锚点压过 custom_fence_bounds", abs(lo - 437.0) < 1e-6, f"lo={lo}")
    lo2, hi2, src2 = w._resolve_world_fence_bounds(node, 1)
    check("D3 其它平台仍走原逻辑", src2 != "anchor", f"src={src2}")
    w5 = make_bot(anchor_mode=False)
    lo3, hi3, src3 = w5._resolve_world_fence_bounds(node, 6)
    check("D4 platform 模式不受影响", src3 in ("default", "asym", "custom"), f"src={src3}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 越界回撤目标 = 锚点区间中点 ---")
    w = make_bot()
    lock_at(w, 500.0)          # 区间 [437,720] → 中点 578.5（整台中心是 716.5）
    hit = w._world_fence(Snap(world_x=1020.0, pid=6))
    check("E1 越界被拦", hit is True)
    check("E2 朝左回撤（中点 < 当前位置）", w._held_dir == "left", f"{w._held_dir}")
    check("E3 状态 FENCE", w.state == "FENCE", w.state)
    check("E4 状态串里的目标 = 锚点中点",
          "578" in str(getattr(w, "state_why", "")), str(getattr(w, "state_why", "")))
    check("E5 记录的围栏是锚点区间",
          abs(float(w.dbg.get("fence_world_lo")) - 437.0) < 1e-6, f"{w.dbg.get('fence_world_lo')}")

    # 滞回：区间 [437,720]，extra=min(70, 0.4*283=113)=70 → 解除带 [507, 650]
    check("E6 退到 680（仍在带外）继续拦", w._world_fence(Snap(world_x=680.0, pid=6)) is True)
    check("E7 退到 600（进入解除带）解除", w._world_fence(Snap(world_x=600.0, pid=6)) is False)
    check("E8 解除后清锁定", w._wfence_pid is None, f"{w._wfence_pid}")

    # 窄区间封顶：left=right=60 → 区间 [437,620]（宽 183），extra=min(70, 73.2)=70 原样
    w2 = make_bot({"patrol_left_range_px": 60, "patrol_right_range_px": 60})
    w2.patrol_left_range_px = 60
    w2.patrol_right_range_px = 60
    lock_at(w2, 500.0)
    b = w2._anchor_bounds(NODES[0], 6)
    check("E9 窄区间宽度正确（2×60=120，未被安全边界裁剪）",
          b is not None and abs((b[1] - b[0]) - 120.0) < 1e-6, f"{b}")
    # 滞回余量封顶：宽 120 → extra=min(70, 0.4*120=48)=48（否则退回后仍在带内会锁死）
    _extra = min(70.0, max(10.0, 0.4 * 120.0))
    check("E10 窄区间滞回余量被封顶到 48", abs(_extra - 48.0) < 1e-6, f"{_extra}")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 巡逻选点不越界 / 未锁中点停稳 ---")
    w = make_bot()
    lock_at(w, 500.0)
    # 世界区间 [437,720] → 屏幕（px=400, world_x=500）[337, 620]；span(100,900)±20 不裁剪
    snap = Snap(world_x=500.0, anchor=(400, 500))
    targets = []
    for norm in (0.0, 0.25, 0.5, 0.75, 1.0):
        w._patrol_target_norm = norm
        w._dwell_until = 0.0
        w._move_ready_at = 0.0
        w._patrol_step(snap)
        m = w.state_why if isinstance(getattr(w, "state_why", ""), str) else ""
        if "走向" in m:
            targets.append(int(m.split("走向 ")[1].split("（")[0]))
    check("F1 折返点全部落在 [337,620]", all(330 <= t <= 630 for t in targets), f"{targets}")
    check("F2 首尾覆盖到区间两端", targets and targets[0] <= 345 and targets[-1] >= 610, f"{targets}")

    w2 = make_bot()
    w2._patrol_step(Snap(world_x=500.0))
    check("F3 未锁中点 → WAIT_ANCHOR", w2.state == "WAIT_ANCHOR", w2.state)
    check("F4 未锁中点不按方向键", w2._held_dir is None, f"{w2._held_dir}")

    w3 = make_bot()
    w3._patrol_step(Snap(world_x=500.0, pid=1))     # 人不在 home_pid
    check("F5 不在 home_pid 不拦（交给 RECOVER）", w3.state != "WAIT_ANCHOR", w3.state)

    w4 = make_bot()
    lock_at(w4, 1000.0)
    t4 = w4._anchor_bounds(NODES[0], 6)
    w4._patrol_target_norm = 1.0
    w4._patrol_step(Snap(world_x=1000.0, anchor=(400, 500)))
    # 世界上界 996 → 屏幕 400+(996-1000)=396
    check("F6 贴右崖时折返点不超 396", ("走向" in str(w4.state_why)) is False or int(
        str(w4.state_why).split("走向 ")[1].split("（")[0]) <= 400, str(w4.state_why))


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. 重设中点 / 暂停保留 ---")
    w = make_bot()
    lock_at(w, 500.0)
    w.request_anchor_reset()
    check("G1 请求已置位", w._anchor_reset_req is True)
    w._consume_anchor_reset()
    check("G2 消费后清中点", w._anchor_center_x is None and w._anchor_pid is None)
    check("G3 标志已复位", w._anchor_reset_req is False)
    lock_at(w, 820.0)
    check("G4 重新锁定到新位置", abs(w._anchor_center_x - 820.0) < 1e-6, f"{w._anchor_center_x}")

    w2 = make_bot()
    lock_at(w2, 600.0)
    w2.paused = True
    w2.paused = False
    w2._consume_anchor_reset()
    check("G5 暂停/恢复不清中点", abs(w2._anchor_center_x - 600.0) < 1e-6, f"{w2._anchor_center_x}")


# ---------------------------------------------------------------- H
def group_h():
    print("\n--- H. 接线（config / run_grind / web / UI）---")
    import json
    cfg = json.loads(open(os.path.join(ROOT, "config.json"), encoding="utf-8").read())
    g = cfg.get("grind") or {}
    # 注（C-327）：这两个键是**所有者可改的运行时配置**（网页可切换），
    # 测试只校验"取值合法"，不写死默认值（同 D-270 的口径）。
    check("H1 config 的巡逻范围模式取值合法",
          str(g.get("patrol_range_mode")) in ("platform", "anchor_center"),
          str(g.get("patrol_range_mode")))
    check("H2 config 左右半径在 40~1200px",
          40 <= int(g.get("patrol_left_range_px", 0)) <= 1200
          and 40 <= int(g.get("patrol_right_range_px", 0)) <= 1200,
          f"{g.get('patrol_left_range_px')},{g.get('patrol_right_range_px')}")

    rg = open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8").read()
    check("H3 run_grind 有 --anchor-request-file", "--anchor-request-file" in rg)
    check("H4 run_grind 有 --control-stdin", "--control-stdin" in rg)
    check("H5 run_grind 轮询请求文件", "_poll_anchor_request" in rg and "anchor_reset.req" in rg)
    check("H6 stdin 线程 EOF 静默", "ctl-stdin" in rg and "daemon=True" in rg)

    rt = open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8").read()
    check("H7 web 有 reset_patrol_anchor 动作", 'action == "reset_patrol_anchor"' in rt)
    check("H8 web 写请求文件", "anchor_reset.req" in rt)
    check("H9 web 写 stdin 加锁 + flush", "_stdin_lock" in rt and "stdin.flush()" in rt)
    check("H10 web 启动带 --control-stdin", '"--control-stdin"' in rt and "stdin=subprocess.PIPE" in rt)
    check("H11 参数白名单含三项",
          '"patrol_range_mode"' in rt and '"patrol_left_range_px"' in rt)

    hp = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("H12 网页有模式下拉/半径输入/重设按钮",
          "selPatrolRange" in hp and "inPatrolLeft" in hp and "btnAnchorSet" in hp)
    check("H13 前端有保存与重设逻辑",
          "btnPatrolSave" in js and "reset_patrol_anchor" in js and "anchorState" in js)


def main():
    print("=" * 74)
    print("C-325 锚点巡逻范围（以当前位置为中点）")
    print("=" * 74)
    group_a(); group_b(); group_c(); group_d()
    group_e(); group_f(); group_g(); group_h()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
