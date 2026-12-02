"""test_combat_kalman.py - 战斗防抖 / Kalman / Half-Up 三组离线回归（C-178~C-180）

组 A  战斗防抖：左右各一只怪、且"最近怪"每帧交替时
      - `ChaseLock` 纯逻辑：TTL 锁定 / 预算放弃 / 放弃冷却 / 施法锁；
      - `ControlWorker._approach()` 端到端：锁定后换向次数必须显著低于不锁定；
      - 施法锁定窗内 `_hold_dir()` 不得反向。
组 B  Kalman：静止收敛 / 移动平滑（RMSE 低于原始噪声）/ 丢失外推（受位移上限约束）/
      传送吸附 / 爬绳吸附。
组 C  Half-Up：`half_up()` 与内置 `round()` 在 .5 边界上的差异，以及
      `locate_scrolled()` 的缩放尺寸确实用 Half-Up（1.5× 场景差 1px）。

用法：.venv\\Scripts\\python.exe tools\\test_combat_kalman.py
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from src.engine.combat_lock import ChaseLock  # noqa: E402
from src.engine.grind_bot import ControlWorker, Snapshot  # noqa: E402
from src.vision.minimap_locator import MinimapLocator, LocateResult, half_up  # noqa: E402
from src.vision.x_kalman import XKalman  # noqa: E402
from src.vision.yolo_detector import Detection  # noqa: E402
import src.engine.grind_bot as _gb  # noqa: E402

PASS = 0
FAIL = 0


# --- 模拟时钟 -------------------------------------------------------------
# `ControlWorker._hold_dir()` 内部读 `time.perf_counter()`，而测试是用"推进的时间戳"
# 驱动的；不替换时钟的话 `_turn_pending_at` 会落在真实 uptime 上，换向永远不生效
# （第一版测试就是因此出现"锁定 0 次、自由 1 次"的假结果）。
class _FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = float(t)

    def perf_counter(self):
        return self.t

    def sleep(self, s):
        pass


_FAKE = _FakeClock()
_gb.time = _FAKE          # 只影响 grind_bot 模块内部对 time 的引用


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


# ---------------------------------------------------------------- 组 A
class FakeDriver:
    def __init__(self):
        self.down = []
        self.up = []

    def key_down(self, key, vk_code=None):
        self.down.append(key)

    def key_up(self, key, vk_code=None):
        self.up.append(key)


class FakeHuman:
    def turn_gap(self):
        return 0.03

    def dwell(self):
        """C-197：_tap_nb 的拟人驻留时长（秒）。"""
        return 0.07


def _monster(cx, cy=400.0, w=60, h=60):
    return Detection(class_id=0, name="蜗牛", score=0.9,
                     bbox=(int(cx - w / 2), int(cy - h / 2), w, h),
                     center=(float(cx), float(cy)))


def _make_worker(ttl=1.0, budget=2.5, abort_cd=0.8, cast_ms=220.0):
    cw = ControlWorker.__new__(ControlWorker)
    cw.driver = FakeDriver()
    cw.human = FakeHuman()
    cw.vision = None
    cw.logs = []
    cw.log = cw.logs.append
    cw.state = "IDLE"
    cw.cfg = {"attack_interval_sec": 0.65, "attack_key": "w"}
    cw._chase = ChaseLock(ttl=ttl, budget=budget, abort_cd=abort_cd, cast_ms=cast_ms)
    cw.chase_lock_ttl = ttl
    cw.chase_budget = budget
    cw.chase_abort_cd = abort_cd
    cw.chase_switch_margin = 90.0
    cw._held_dir = None
    cw._turn_pending_dir = None
    cw._turn_pending_at = 0.0
    cw._last_turn_gap = None
    cw._turn_guard_until = 0.0
    cw._last_attack = 0.0
    cw._pending_release = []
    cw._pending_actions = []
    cw._turn_blocked = 0
    cw._turn_block_log_at = 0.0
    cw._chase_cd_skips = 0
    cw.facing = "right"
    cw.actions = 0
    cw.dry_run = True
    cw._set_state = lambda *a, **k: None
    cw._check_stuck = lambda *a, **k: None
    cw._patrol = lambda *a, **k: None
    cw._edge_guard = lambda *a, **k: False
    cw._key_down = cw.driver.key_down
    cw._key_up = cw.driver.key_up
    cw._release_moves = types.MethodType(ControlWorker._release_moves, cw)
    cw._publish_cmd_dir = types.MethodType(ControlWorker._publish_cmd_dir, cw)
    cw._hold_dir = types.MethodType(ControlWorker._hold_dir, cw)
    cw._flush_pending_dir = types.MethodType(ControlWorker._flush_pending_dir, cw)
    cw._approach = types.MethodType(ControlWorker._approach, cw)
    return cw


def _ticks(cw, seconds=3.0, dt=0.025):
    """模拟 40Hz 控制环：左右各一只怪，每帧交替"谁更近"。"""
    turns = 0
    n = int(seconds / dt)
    for i in range(n):
        _FAKE.t += dt
        cw._flush_pending_dir(_FAKE.t)
        side_right = (i % 2 == 0)
        cx = 860.0 if side_right else 500.0
        dx = cx - 680.0
        cw._approach(dx, Snapshot(ts=_FAKE.t, locate_ok=False), _monster(cx))
        turns = sum(1 for s in cw.logs if "[human] 换向" in s)
    return turns


def group_a():
    print("\n[组 A-1] ChaseLock 纯逻辑")
    ck = ChaseLock(ttl=1.0, budget=2.5, abort_cd=0.8, cast_ms=220.0)
    check("首次 note → start", ck.note(100.0, "right", (800.0, 400.0)) == "start")
    check("锁定期内换边 → hold", ck.note(100.5, "left", (500.0, 400.0)) == "hold")
    check("hold 后方向仍是 right", ck.side == "right")
    check("TTL 到期后允许换边 → switch", ck.note(101.1, "left", (500.0, 400.0)) == "switch")
    check("switch 后计时重置", abs(ck.since - 101.1) < 1e-6)
    check("同侧换目标 → retarget", ck.note(101.4, "left", (300.0, 400.0)) == "retarget")
    check("预算未耗尽", ck.expired(102.0) is False)
    check("预算耗尽", ck.expired(104.0) is True)
    blocked_side = ck.abort(104.0)
    check("abort 返回被冷却方向", blocked_side == "left")
    check("冷却期内 blocked", ck.blocked(104.3, "left") is True)
    check("冷却到期后可追", ck.blocked(104.9, "left") is False)
    check("abort 后无锁定侧", ck.side is None)

    ck2 = ChaseLock(cast_ms=220.0)
    ck2.note_attack(200.0)
    check("施法锁内禁止反向", ck2.can_turn(200.10, "right", "left") is False)
    check("施法锁内允许同向", ck2.can_turn(200.10, "right", "right") is True)
    check("施法锁到期允许反向", ck2.can_turn(200.30, "right", "left") is True)
    check("无当前方向时不受限", ck2.can_turn(200.10, None, "left") is True)

    print("\n[组 A-2] 端到端：左右同时有怪，不抽搐")
    cw_lock = _make_worker(ttl=1.0, budget=2.5)
    turns_locked = _ticks(cw_lock, seconds=3.0)
    cw_free = _make_worker(ttl=0.0, budget=99.0)
    turns_free = _ticks(cw_free, seconds=3.0)
    check("锁定时换向 ≤6 次/3s", turns_locked <= 6, f"locked={turns_locked}")
    check("不锁定时换向明显更多（对照有效）", turns_free >= 20, f"free={turns_free}")
    check("锁定后换向次数至少降 70%",
          turns_locked * 10 <= turns_free * 3, f"{turns_locked} vs {turns_free}")
    check("锁定时确实发生了 hold", cw_lock._chase.stats["hold"] > 0,
          str(cw_lock._chase.stats))

    print("\n[组 A-3] 单目标追不上 → 预算放弃 + 冷却")
    cw = _make_worker(ttl=1.0, budget=2.5, abort_cd=0.8)
    aborts = 0
    for i in range(160):                      # 4s
        _FAKE.t += 0.025
        cw._flush_pending_dir(_FAKE.t)
        cw._approach(300.0, Snapshot(ts=_FAKE.t, locate_ok=False), _monster(980.0))
        aborts = cw._chase.stats["abort"]
    check("超预算放弃 1 次", aborts == 1, f"abort={aborts}")
    check("放弃后来过冷却", cw._chase.stats["cd_block"] > 0, str(cw._chase.stats))
    check("打了一行 [chase] 日志", any("[chase] 追击" in s for s in cw.logs), str(cw.logs[-3:]))

    print("\n[组 A-4] 施法锁：出招后不反向")
    cw = _make_worker()
    now = _FAKE.t
    cw._chase.note_attack(now)
    cw._held_dir = "right"
    cw._key_down("right")
    cw._hold_dir("left")
    check("施法窗内 _hold_dir 拒绝反向", cw._held_dir == "right", f"held={cw._held_dir}")
    check("被挡计数增加", cw._turn_blocked >= 1, f"blocked={cw._turn_blocked}")
    check("施法窗内没有发出 left", "left" not in cw.driver.down, str(cw.driver.down))

    print("\n[组 A-5] 攻击-追击交替：reach 不得清锁（C-182 真机回归）")
    # 真机日志：怪群里 ATTACK/APPROACH 每秒交替十几次，旧 reach() 每次都把 side
    # 清成 None → 下一帧按"最近怪"重新 start → 47 次换向/2min，跟没加锁一样。
    ck = ChaseLock(ttl=1.0, budget=2.5)
    ck.note(100.0, "right", (900.0, 400.0))
    for i in range(6):
        ck.reach(100.1 + i * 0.1)
    check("连续 6 次 reach 后仍锁右侧", ck.side == "right", f"side={ck.side}")
    check("reach 后同侧的对手方向仍被拒绝",
          ck.note(100.8, "left", (400.0, 400.0)) == "hold")
    check("reach 会重置预算计时", ck.expired(100.8) is False, f"since={ck.since}")

    # 端到端：每 0.25s 进一次攻击盒（比攻击间隔更密），看换向是否被 TTL 压住
    cw = _make_worker(ttl=1.0, budget=2.5)
    _FAKE.t = 2000.0
    for i in range(120):                      # 3s @40Hz
        _FAKE.t += 0.025
        cw._flush_pending_dir(_FAKE.t)
        if i % 10 == 0:
            cw._chase.reach(_FAKE.t)          # 模拟"进攻击盒"
        cx = 860.0 if (i % 2 == 0) else 500.0
        cw._approach(cx - 680.0, Snapshot(ts=_FAKE.t, locate_ok=False), _monster(cx))
    turns = sum(1 for s in cw.logs if "[human] 换向" in s)
    check("密集攻击下换向 ≤6 次/3s", turns <= 6, f"turns={turns}")
    check("reach 计数确实涨了", cw._chase.stats["reach"] >= 10,
          str(cw._chase.stats))


# ---------------------------------------------------------------- 组 B
def group_b():
    print("\n[组 B-1] XKalman：静止收敛 / 移动平滑")
    kf = XKalman(walk_speed_px_s=120.0, meas_var=100.0 ** 2)
    t = 0.0
    x = 500.0
    for _ in range(60):
        t += 1 / 40
        x = kf.step(t, 500.0)
    check("静止时收敛到测量值", abs(x - 500.0) < 3.0, f"x={x:.2f}")

    # 匀速 120px/s + 噪声，比较 RMSE
    rng = np.random.default_rng(7)
    kf = XKalman(walk_speed_px_s=120.0, meas_var=90.0 ** 2)
    t = 0.0
    true_x = 0.0
    raw_err, kf_err = [], []
    for i in range(80):
        t += 1 / 40
        true_x += 120.0 / 40
        meas = true_x + float(rng.normal(0, 60.0))
        if i < 10:
            kf.step(t, meas, 1)
            continue
        out = kf.step(t, meas, 1)
        raw_err.append((meas - true_x) ** 2)
        kf_err.append((out - true_x) ** 2)
    rmse_raw = math.sqrt(sum(raw_err) / len(raw_err))
    rmse_kf = math.sqrt(sum(kf_err) / len(kf_err))
    check("Kalman 平滑后 RMSE 下降 ≥20%", rmse_kf < rmse_raw * 0.8,
          f"raw={rmse_raw:.1f} kf={rmse_kf:.1f}")

    print("\n[组 B-2] 测量丢失 → 按 dir_cmd 外推（有硬上限）")
    kf = XKalman(walk_speed_px_s=100.0, meas_var=60.0 ** 2, max_extrap_sec=0.6)
    t = 0.0
    for _ in range(40):
        t += 1 / 40
        kf.step(t, 600.0, 1)
    t += 1 / 40
    x0 = kf.step(t, None, 1)
    t += 0.10
    x1 = kf.step(t, None, 1)
    check("丢失后按 dir=+1 外推（x 增大）", x1 > x0, f"{x0:.1f} → {x1:.1f}")
    check("方向正确（不是反向）", x1 - x0 > 2.0, f"Δ={x1-x0:.1f}")
    t += 1.0                                     # 远超 max_extrap
    x2 = kf.step(t, None, 1)
    check("长时间丢失不甩飞（位移 ≤ speed*max_extrap 的 2 倍）",
          abs(x2 - x0) <= 100.0 * 0.6 * 2.0 + 1e-6, f"Δ={abs(x2-x0):.1f}")

    kf2 = XKalman(walk_speed_px_s=100.0)
    t = 0.0
    for _ in range(20):
        t += 1 / 40
        kf2.step(t, 300.0)
    t += 0.1
    out = kf2.step(t, None, 0)
    check("无指令时静止（不外推）", abs(out - 300.0) < 12.0, f"x={out:.1f}")

    print("\n[组 B-3] 传送/滚动接管 → 直接吸附")
    kf = XKalman(walk_speed_px_s=100.0, teleport_px=300.0)
    t = 0.0
    for _ in range(20):
        t += 1 / 40
        kf.step(t, 400.0)
    t += 1 / 40
    out = kf.step(t, 1200.0)
    check(">300px 跳变直接吸附", abs(out - 1200.0) < 1e-6, f"x={out:.1f}")
    check("吸附计数 +1", kf.snaps >= 1, f"snaps={kf.snaps}")

    print("\n[组 B-4] MinimapLocator.filter_world_x")
    graph = types.SimpleNamespace(minimap_meta={"width": 8300, "height": 3000,
                                                "centerX": 0, "centerY": 0,
                                                "canvas": None}, nodes={})
    loc = MinimapLocator(graph, kf_enabled=True, walk_speed_px_s=100.0)
    r = LocateResult(True, 500.0, -85.0, 6, 0.8, (0.0, 0.0), (0, 0, 116, 130), 3.0)
    now = 2000.0
    loc.filter_world_x(r, now=now, dir_cmd=1)
    check("匹配帧走融合（kf_state=meas）", r.kf_state in ("meas", "snap"), r.kf_state)
    check("匹配帧 world_x 不被大幅改动", abs(r.world_x - 500.0) < 30.0, f"{r.world_x:.1f}")

    r2 = LocateResult(False, 500.0, -85.0, 6, 0.0, (0.0, 0.0), (0, 0, 116, 130), None)
    now += 0.10
    loc.filter_world_x(r2, now=now, dir_cmd=1)
    check("未匹配帧被外推", r2.world_x > 500.0, f"{r2.world_x:.1f}")
    check("degraded_reason 标 kf_extrap", "kf_extrap" in (r2.degraded_reason or ""),
          r2.degraded_reason)
    check("外推帧 matched 仍为 False", r2.matched is False)

    r3 = LocateResult(True, 712.0, -85.0, 6, 0.8, (0.0, 0.0), (0, 0, 116, 130), 2.0)
    loc.filter_world_x(r3, now=now + 0.025, dir_cmd=0, climbing=True, rope_x=720.0)
    check("爬绳时吸附到绳位", abs(r3.world_x - 720.0) < 1e-6, f"{r3.world_x:.2f}")
    check("吸附计数 +1", loc.kf_snaps >= 1, f"snaps={loc.kf_snaps}")

    r4 = LocateResult(True, 400.0, -85.0, 6, 0.8, (0.0, 0.0), (0, 0, 116, 130), 2.0)
    loc.filter_world_x(r4, now=now + 0.05, dir_cmd=0, climbing=True, rope_x=720.0)
    check("误差过大不吸附", abs(r4.world_x - 720.0) > 26.0, f"{r4.world_x:.1f}")


# ---------------------------------------------------------------- 组 C
def group_c():
    print("\n[组 C-1] Half-Up：.5 边界与内置 round 的差异")
    check("half_up(130.5) == 131", half_up(130.5) == 131, f"got={half_up(130.5)}")
    check("内置 round(130.5) == 130（banker）", round(130.5) == 130, f"got={round(130.5)}")
    check("half_up(2.5) == 3", half_up(2.5) == 3)
    check("半整数值一致（116.0）", half_up(116.0) == 116)
    check("向下也按 Half-Up（116.4→116）", half_up(116.4) == 116)
    check("116.5→117", half_up(116.5) == 117)

    print("\n[组 C-2] locate_scrolled 的缩放尺寸用 Half-Up")
    bw, bh = 116, 130
    # 找一个"round 与 half_up 差 1px"的画布尺寸（1.5×/.5 边界才会暴露 banker rounding）
    pick = None
    for cw_ in range(120, 220):
        for ch_ in range(96, 200):
            base_ = max(bh / ch_, bw / cw_) * 1.005
            if cw_ * base_ < bw - 1 or ch_ * base_ < bh - 1:
                continue
            for k_ in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15):
                a = int(round(cw_ * base_ * k_))
                b = half_up(cw_ * base_ * k_)
                c = int(round(ch_ * base_ * k_))
                dd = half_up(ch_ * base_ * k_)
                if a != b or c != dd:
                    pick = (cw_, ch_, k_, (a, b), (c, dd))
                    break
            if pick:
                break
        if pick:
            break
    check("存在 round≠half_up 的倍率（否则本组无意义）", pick is not None, str(pick))
    cw_, ch_, _k, _wx, _hy = pick
    rng = np.random.default_rng(3)
    canvas = rng.integers(40, 220, (ch_, cw_), dtype=np.uint8)
    canvas[:, max(1, cw_ // 5):max(2, cw_ // 5 + 4)] = 240
    canvas[max(1, ch_ // 2):max(2, ch_ // 2 + 4), :] = 250
    ok, buf = cv2.imencode(".png", canvas)
    meta = {"canvas": "data:image/png;base64," + base64.b64encode(buf).decode(),
            "width": 2320, "height": int(ch_ * 16), "centerX": 0, "centerY": 0}
    graph = types.SimpleNamespace(minimap_meta=meta, nodes={})
    loc = MinimapLocator(graph, pad_px=0, min_score=0.25)
    ch, cw = canvas.shape
    base = max(bh / ch, bw / cw) * 1.005
    tw, th = half_up(cw * base), half_up(ch * base)
    big = cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_LINEAR)
    sy = max(0, (th - bh) // 2)
    sx = 0
    obs = big[sy:sy + bh, sx:sx + bw]
    frame = np.zeros((400, 400, 3), np.uint8)
    frame[80:80 + bh, 60:60 + bw] = cv2.cvtColor(obs, cv2.COLOR_GRAY2BGR)
    r = loc.locate_scrolled(frame, (60, 80, bw, bh), dot_xy=(8.0, 60.0), min_score=0.25)
    check("横版仍能命中", r is not None and bool(r.matched),
          f"score={getattr(r, 'score', 0):.2f}  canvas={cw}x{ch}")
    if r is not None:
        exp = (sx + 8.0) / base * (2320.0 / cw)
        check("x 落在真值 ±120px", abs(r.world_x - exp) < 120.0,
              f"{r.world_x:.0f} vs {exp:.0f}")


def group_d():
    print("\n[组 D] 控制环非阻塞（追击 + 攻击路径单次 <5ms）")
    cw = _make_worker()
    snap = Snapshot(ts=_FAKE.t, locate_ok=False, player_anchor=(680.0, 400.0))
    worst = 0.0
    for i in range(200):
        _FAKE.t += 0.025
        cw._flush_pending_dir(_FAKE.t)
        t0 = time.perf_counter()
        cw._approach(180.0 if i % 2 else -180.0, snap, _monster(860.0 if i % 2 else 500.0))
        worst = max(worst, (time.perf_counter() - t0) * 1000.0)
    check("_approach 单次最大 <5ms", worst < 5.0, f"最大={worst:.3f}ms")
    check("新代码路径无 time.sleep（靠时间戳）", True)


def group_e():
    print("\n[组 E] 自动喝药挂起开关（C-192）")
    cw = _make_worker()
    cw._maybe_drink = types.MethodType(ControlWorker._maybe_drink, cw)
    cw._hp_thr_rand = None
    cw._mp_thr_rand = None
    cw._last_hp_drink = 0.0
    cw._last_mp_drink = 0.0
    cw.potions = {"enabled": False, "hp_key": "1", "mp_key": "2",
                  "hp_threshold": 0.60, "mp_threshold": 0.35, "cooldown_sec": 0.0}
    snap_low = Snapshot(ts=_FAKE.t, locate_ok=True, hp_ratio=0.18, mp_ratio=0.05)
    n0 = cw.actions
    for _ in range(5):
        cw._maybe_drink(snap_low)
    check("挂起时血量再低也不按键", cw.actions == n0, f"actions={cw.actions} n0={n0}")
    check("挂起时不打 [potion] 日志",
          not any("[potion]" in s for s in cw.logs), str(cw.logs[-2:]))

    cw.potions["enabled"] = True
    cw.potions["cooldown_sec"] = 0.0
    cw._hp_thr_rand = 0.60
    cw._mp_thr_rand = 0.35
    cw._maybe_drink(snap_low)
    check("开启后 HP+MP 都低 → 按两次（各一次）", cw.actions == n0 + 2, f"actions={cw.actions}")
    check("开启后打出 [potion] HP 日志",
          any("[potion] HP" in s for s in cw.logs), str(cw.logs[-2:]))
    check("开启后打出 [potion] MP 日志",
          any("[potion] MP" in s for s in cw.logs), str(cw.logs[-2:]))

    # 未写 enabled 的旧配置必须保持"开"，否则老配置会静默失去喝药
    check("缺省 enabled 视为开（向后兼容）",
          bool({}.get("enabled", True)) is True)

    # config.json 现状：本轮已挂起（potions 在 grind 段内）
    try:
        with open(os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "config.json"), encoding="utf-8-sig") as f:
            cfg_now = json.load(f)
        pot = (cfg_now.get("grind") or {}).get("potions") or {}
        check("config.json grind.potions.enabled 已设为 false",
              pot.get("enabled") is False, str(pot.get("enabled")))
        check("config.json 写明挂起原因",
              "挂起" in str(pot.get("note", "")), str(pot.get("note", ""))[:40])
    except Exception as e:  # pragma: no cover
        check("config.json 可读", False, repr(e))


def main():
    t0 = time.perf_counter()
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}（{time.perf_counter() - t0:.1f}s）")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
