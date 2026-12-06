"""test_bounds_fence_sim.py - D-121/D-122 三项修复的离屏回归测试（不需要游戏窗口）

覆盖：
  1. **禁止整屏兜底**：当帧没有可信平台边界、也没有缓存 → `_span_of()` 返回 None，
     `_patrol_step()` 原地停稳（不按任何方向键），绝不回退 `[60, w-60]`；
  2. **缓存回退**：上一帧有通过 sanity 的边界 → 当帧丢了也能沿用（且不上整屏）；
  3. **平台误认**：视觉量不到平台时，`identify_platform()` 不再选最宽平台，
     而是优先 `prefer_pid` / 最接近 `prev_y` 的候选；
  4. **回位不死锁**：`_recover_step()` 连续失败 3 次 → 8s 长冷却 + 计数清零，
     冷却结束后仍然回到 PathFSM（不再永久退到视口兜底）。

用法：python tools/test_bounds_fence_sim.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.engine.grind_bot as gb
from src.engine.grind_bot import ControlWorker, Snapshot
from src.engine.platform_graph import PlatformNode
from src.engine.platform_tracker import identify_platform

FAILS = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"{'[PASS]' if ok else '[FAIL]'} {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


class FakeDriver:
    def __init__(self):
        self.held = set()
        self.events = []

    def key_down(self, k):
        if k not in self.held:
            self.held.add(k)
            self.events.append(("down", k))

    def key_up(self, k):
        if k in self.held:
            self.held.discard(k)
            self.events.append(("up", k))

    def press_key(self, k, duration_ms=80):
        self.events.append(("press", k))


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def perf_counter(self):
        return self.t

    def monotonic(self):
        return self.t

    def time(self):
        return self.t


def make_worker(driver, clock=None):
    w = ControlWorker.__new__(ControlWorker)
    w.vision = None
    w.driver = driver
    w.cfg = {"jump_key": "space", "attack_key": "w"}
    w.dry_run = True
    w.stop_hotkey = 0x7B
    w.log = lambda *a, **k: None
    w.state = "IDLE"
    w.facing = "right"
    w.patrol_dir = "right"
    w._held_dir = None
    w._turn_pending_dir = None
    w._turn_pending_at = 0.0
    w._last_turn_gap = None
    w._move_ready_at = 0.0
    w._patrol_index = 0
    w._patrol_target = None
    w._patrol_target_norm = None
    w._last_patrol_norm = 0.5
    w._patrol_variant = 0
    w._variant_left = 0
    w._fence_jitter = 0
    w._edge_margin_rand = 70.0
    w._dwell_until = 0.0
    w._fidget_at = 0.0
    w._jump_at = 0.0
    w._fence_target = None
    w.arrive_tolerance = 16
    w.dwell_range = (0.3, 0.6)
    w.fence_margin = 40
    w.center_band_ratio = 0.5
    w.human = gb.Humanizer() if hasattr(gb, "Humanizer") else None
    from src.core.humanize import Humanizer
    w.human = Humanizer()
    w._last_good_bounds = None
    w._last_good_bounds_at = 0.0
    w._bounds_fallback_sec = 2.0
    w._no_bounds_logged_at = 0.0
    w.home_pid = None
    w._home_bounds = None
    w._home_bounds_at = 0.0
    w._recover_since = None
    w._recover_cooldown_until = 0.0
    w._recover_fail = 0
    w._recover_active = False
    w._recover_path_started = False
    w._last_recover_at = 0.0
    w._recover_tries = 0
    w.path_fsm = None
    w.climb_sess = None
    w.graph = None
    w._world_fn = lambda: (0.0, 200.0)
    w._map_probe = None
    w._climber = None
    w._focus_if_needed = lambda: None
    w._key_down = lambda k: driver.key_down(k)
    w._key_up = lambda k: driver.key_up(k)
    w._tap = lambda k, ms=None: driver.press_key(k, ms or 80)
    # `_patrol_step` → `_tap_nb` → `_tap_async` 会累加 `self.actions`；
    # `__new__` 造的桩没有 `__init__`，缺这个计数会 AttributeError。
    w.actions = 0
    w._tap_nb = lambda k, ms=None: driver.press_key(k, ms or 80)
    return w


def snap(px, pid=1, bounds=None, span=None, y=460):
    return Snapshot(ts=time.perf_counter(), world_x=0.0, world_y=0.0, platform_id=pid,
                    map_platform_id=pid, player_anchor=(px, y),
                    platform_span=span, platform_bounds=bounds,
                    frame_hw=(768, 1366), dot_norm=(0.5, 0.5), locate_ok=True)


# ---------------- 1) 禁止整屏兜底 ----------------
def test_no_viewport_fallback():
    drv = FakeDriver()
    w = make_worker(drv)
    s = snap(500, bounds=None, span=None)
    check("无边界时 _span_of 返回 None", w._span_of(s) is None)
    check("无边界时 _safe_band 返回 None", w._safe_band(s) is None)
    drv.events.clear()
    w._patrol_step(s)
    moved = [e for e in drv.events if e[1] in ("left", "right")]
    check("无边界时巡逻原地停稳（不发方向键）", not moved, f"events={drv.events[:4]}")
    check("无边界时状态为 IDLE", w.state == "IDLE", f"state={w.state}")

    # 越界不该触发围栏回撤（因为没有可信围栏）
    far = snap(1300, bounds=None, span=None)
    check("无边界时 _fence_guard 不接管", w._fence_guard(far) is False)


# ---------------- 2) 缓存回退 ----------------
def test_cached_bounds():
    drv = FakeDriver()
    w = make_worker(drv)
    good = snap(500, bounds=(400, 1000, "map"))
    check("有效边界被记录", w._span_of(good) == (400, 1000))
    lost = snap(520, bounds=None, span=None)
    got = w._span_of(lost)
    check("丢帧时回退到缓存边界", got == (400, 1000), f"got={got}")
    check("回退不是整屏宽度", got is not None and (got[1] - got[0]) < 1200, f"got={got}")
    # 缓存过期后必须停稳
    w._last_good_bounds_at -= 5.0
    check("缓存过期后返回 None", w._span_of(lost) is None)


# ---------------- 3) 平台误认（高台不要跳成底层宽度） ----------------
def test_platform_pick():
    nodes = {
        1: PlatformNode(id=1, x_min=-400, x_max=1300, y=200, length=1700, layer=1),
        6: PlatformNode(id=6, x_min=300, x_max=700, y=-129, length=400, layer=3),
    }

    class G:
        pass

    g = G()
    g.nodes = nodes
    # 噪声帧 → probe_platform 量不到脚下平台（模拟"视觉失败、只剩世界坐标"的兜底分支）
    frame = np.random.RandomState(0).randint(0, 256, (768, 1366, 3), dtype=np.uint8)
    info = identify_platform(g, frame, (680, 460), world_x=500.0, frame_w=1366, prev_y=-120.0)
    check("prev_y 靠近高台 → 选高台 #6", info is not None and info.platform_id == 6,
          f"got={getattr(info, 'platform_id', None)}")
    info2 = identify_platform(g, frame, (680, 460), world_x=500.0, frame_w=1366, prev_y=210.0)
    check("prev_y 靠近底层 → 选底层 #1", info2 is not None and info2.platform_id == 1,
          f"got={getattr(info2, 'platform_id', None)}")
    info3 = identify_platform(g, frame, (680, 460), world_x=500.0, frame_w=1366,
                              prev_y=-120.0, prefer_pid=6)
    check("prefer_pid 命中且高度吻合 → 沿用 #6", info3 is not None and info3.platform_id == 6,
          f"got={getattr(info3, 'platform_id', None)}")
    info4 = identify_platform(g, frame, (680, 460), world_x=500.0, frame_w=1366,
                              prev_y=-120.0, prefer_pid=1)
    check("prefer_pid 高度差过大 → 不沿用（回落到 #6）",
          info4 is not None and info4.platform_id == 6, f"got={getattr(info4, 'platform_id', None)}")

    # 边界宽度：高台区间约 400px，绝不能被撑成 1700px
    if info is not None:
        width = info.right_screen - info.left_screen
        check("高台围栏宽度未被撑成底层宽度", width <= 600, f"width={width}")


# ---------------- 4) 回位失败不死锁 ----------------
def test_recover_cooldown():
    drv = FakeDriver()
    clock = Clock()
    real_time = gb.time
    gb.time = clock                      # 只影响 grind_bot 内部取时间
    try:
        w = make_worker(drv)
        w.home_pid = 6
        w._platform_now = lambda s: 1    # 永远掉在 #1
        calls = {"n": 0}

        def _start_path(pid):
            calls["n"] += 1
            return True                  # 启动成功，但 path_fsm 立即结束（会话无进展）

        w.start_path = _start_path

        class G:
            def find_path(self, a, b):
                return []

        w.graph = G()

        # 驱动：每 0.5s 一次 tick，跑 30 秒
        t_end = clock.t + 30.0
        max_cd = 0.0
        while clock.t < t_end:
            clock.t += 0.5
            w._recover_step(snap(500))
            max_cd = max(max_cd, w._recover_cooldown_until - clock.t)
        check("出现过 8s 长冷却（而不是永久退回视口）", 7.0 <= max_cd <= 8.5, f"max={max_cd:.1f}s")
        check("30s 内仍在用 PathFSM 重试（未永久退视口兜底）", calls["n"] >= 3, f"start_path={calls['n']} 次")

        # 冷却必须是 8s，而不是永久
        clock.t += 0.1
        w._recover_cooldown_until = clock.t + 0.0
        before = calls["n"]
        w._recover_since = clock.t - 1.0
        w._recover_step(snap(500))
        check("冷却结束后能重新启动 PathFSM", calls["n"] > before, f"{before} → {calls['n']}")

        # 世界坐标丢失 → 不计失败
        w._world_fn = lambda: None
        fail_before = w._recover_fail
        w._recover_active = False
        w.path_fsm = None
        w._recover_since = clock.t - 1.0
        clock.t += 0.5
        w._recover_step(snap(500))
        check("世界坐标丢失不消耗失败次数", w._recover_fail == fail_before,
              f"{fail_before} → {w._recover_fail}")
        check("世界坐标丢失时状态为 RECOVER 等待", w.state == "RECOVER", f"state={w.state}")
    finally:
        gb.time = real_time


# ---------------- 2b) 长平台：超屏边界按端点裁剪（C-181） ----------------
def test_long_platform():
    """#1 世界长 2238px > 1.25 屏宽 → 旧实现整段拒绝，导致全程原地停稳。"""
    drv = FakeDriver()
    w = make_worker(drv)
    # 角色在屏幕中央，平台两端都出屏：投影 [-138, 2100]
    s = snap(683, bounds=(-138, 2100, "map"))
    got = w._span_of(s)
    check("长平台边界不再返回 None", got is not None, f"got={got}")
    check("长平台裁剪为可见范围", got == (0, 1366), f"got={got}")
    check("裁剪后仍包含角色", got is not None and got[0] <= 683 <= got[1], f"got={got}")
    check("裁剪结果已进缓存", w._last_good_bounds == (0, 1366),
          f"{w._last_good_bounds}")

    # 只有右侧出屏（左端点在屏内 260）→ 左侧必须保留，不能被拉到 0
    s2 = snap(683, bounds=(260, 2100, "map"))
    got2 = w._span_of(s2)
    check("仅右侧出屏时保留左端点", got2 == (260, 1366), f"got={got2}")

    # 裁剪后巡逻应该能走（不再原地停稳）。巡逻带随机 dwell/驻留，多推几次避免抖动。
    # C-280：原来靠真实墙钟推进 —— 满载跑全量单测时 40 次循环全落在同一毫秒内，
    # `_move_ready_at`（反应延迟 0.15~0.35s）永远没走完 → 假红一次。改成假时钟，
    # 每次 +0.6s 跨过反应延迟与停留窗口，结果与机器负载无关。
    real_time = gb.time
    clock = Clock(time.perf_counter())
    gb.time = clock
    try:
        drv.events.clear()
        for _ in range(40):
            clock.t += 0.6
            w.state = "IDLE"
            w._move_ready_at = 0.0
            w._dwell_until = 0.0
            w._fidget_at = 0.0
            w._patrol_step(s)
    finally:
        gb.time = real_time
    moved = [e for e in drv.events if e[1] in ("left", "right")]
    check("长平台上巡逻会移动（不再 IDLE 停稳）", bool(moved), f"events={drv.events[:6]}")

    # 坏数据：宽到 4 屏以上 → 拒绝（防止别的平台的整段投影被当成脚下）
    # 注意必须换新 worker，否则会命中上面刚写好的缓存（那是设计行为，不算拒绝）
    w2 = make_worker(FakeDriver())
    s3 = snap(683, bounds=(-3000, 5000, "map"))
    check("退化宽区间（8000px）仍被拒绝", w2._span_of(s3) is None, f"{w2._span_of(s3)}")

    # 裁剪后不包含角色 → 拒绝
    w3 = make_worker(FakeDriver())
    s4 = snap(100, bounds=(600, 2800, "map"))
    check("裁剪后不含角色 → 拒绝", w3._span_of(s4) is None, f"{w3._span_of(s4)}")

    # 恰好卡在 1.25 屏宽以内 → 原样返回，不触发裁剪
    w4 = make_worker(FakeDriver())
    s5 = snap(683, bounds=(100, 1700, "map"))
    check("未超宽时原样返回", w4._span_of(s5) == (100, 1700), f"{w4._span_of(s5)}")


def main():
    print("=" * 60)
    test_no_viewport_fallback()
    print("-" * 60)
    test_cached_bounds()
    print("-" * 60)
    test_long_platform()
    print("-" * 60)
    test_platform_pick()
    print("-" * 60)
    test_recover_cooldown()
    print("=" * 60)
    if FAILS:
        print(f"❌ 失败 {len(FAILS)} 项: {FAILS}")
        return 1
    print("✅ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
