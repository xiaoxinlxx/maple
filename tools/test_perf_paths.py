"""test_perf_paths.py - 控制环性能 / 竖版小地图 / 全图切层 三组离线回归（C-173~C-175）

组 1  控制环不抓帧：CLIMB 相位挂着后台 sensor 时，`cap.capture_frame()` 必须 0 次，
      单次 tick 最大 <30ms；对照组（无 sensor）会显著变慢，证明测试本身有效。
组 2  竖版小地图：canvas 83×177 比观测框 116×130 还窄时，`locate_scrolled()` 不能
      静默返回 None / 抛异常 / 输出越界坐标（C-174 改成按宽度定标 + 纵向滑动）。
组 3  全图切层：`grind.mode=map` + `auto_switch` 在久无目标时触发 PathFSM，
      且不重复触发、不选到自己、能在平台间轮转（C-175）。

用法：.venv\\Scripts\\python.exe tools\\test_perf_paths.py
"""
from __future__ import annotations

import base64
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

from src.engine.climb_fsm import ClimbCfg, ClimbSession  # noqa: E402
from src.engine.grind_bot import ControlWorker, Snapshot  # noqa: E402
from src.engine.rope_sensor import RopeSensor  # noqa: E402
from src.vision.minimap_locator import MinimapLocator  # noqa: E402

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


# ---------------------------------------------------------------- 组 1
class FakeCap:
    """模拟"和视觉线程抢锁"的采集器：一次抓帧卡 delay 秒。"""

    def __init__(self, delay: float = 0.30):
        self.calls = 0
        self.delay = delay

    def capture_frame(self):
        self.calls += 1
        time.sleep(self.delay)
        return np.zeros((130, 116, 3), np.uint8)


class FakeDriver:
    def __init__(self):
        self.down = []
        self.up = []

    def key_down(self, key, vk_code=None):
        self.down.append(key)

    def key_up(self, key, vk_code=None):
        self.up.append(key)


class FakeGraph:
    def __init__(self):
        self.nodes = {6: types.SimpleNamespace(id=6, length=900.0,
                                               x_min=0.0, x_max=900.0, y=-85.0)}

    def find_path(self, a, b, edge_penalty_fn=None):
        return []


class FakeRC:
    jump_key = "space"
    feet_offset_world = 38.0

    def __init__(self, cap, frame_fn=None):
        self.cap = cap
        self.frame_fn = frame_fn
        self.sensor = None
        self.drv = FakeDriver()
        self.graph = FakeGraph()
        self.rope_world_x = 0.0
        self.world_fn = lambda: (500.0, -85.0)
        self.anchor_calls = 0

    def _frame_anchor_rope(self, frame=None, use_prev=None):
        # C-201：`RopeSensor` 会显式传 `use_prev`（锁死时强制全局重定位），
        # 桩必须跟真实现签名一致，否则 sensor 线程会 TypeError 静默 miss。
        self.anchor_calls += 1
        f = frame if frame is not None else (self.frame_fn() if self.frame_fn else None)
        if f is None and self.cap is not None:
            f = self.cap.capture_frame()
        if f is None:
            return None, None, None
        return f, (600.0, 400.0), None

    def platform_of(self, world, prefer_pid=None):
        return 6

    def _rope_above_head(self, expect_x=None, tol=34, frame=None):
        return True


def run_ticks(sess, n, dt=0.025):
    worst = 0.0
    t = time.perf_counter()
    for _ in range(n):
        t += dt
        t0 = time.perf_counter()
        sess.tick(t)
        worst = max(worst, (time.perf_counter() - t0) * 1000.0)
        if sess.done:
            break
    return worst


def group1():
    print("\n[组 1] 控制环不抓帧（有 sensor）")
    frame = np.zeros((130, 116, 3), np.uint8)
    cap = FakeCap(0.30)
    rc = FakeRC(cap, frame_fn=lambda: frame)
    sens = RopeSensor(rc, rc.frame_fn, hz=20.0, log=lambda *_: None)
    sens.start()
    for _ in range(40):
        if sens.latest is not None:
            break
        time.sleep(0.01)
    check("sensor 已产出 latest", sens.latest is not None)

    rc.sensor = sens
    sess = ClimbSession(rc, ClimbCfg(), log=lambda *_: None)
    sess.sensor = sens
    sess.start(800.0)
    worst = run_ticks(sess, 200)
    check("挂 sensor 时 cap.capture_frame 调用 0 次", cap.calls == 0, f"calls={cap.calls}")
    check("单次 tick 最大 <30ms", worst < 30.0, f"最大={worst:.2f}ms")

    print("\n[组 1-对照] 无 sensor 时（证明同步路径确实会卡）")
    cap2 = FakeCap(0.30)
    rc2 = FakeRC(cap2, frame_fn=None)
    sess2 = ClimbSession(rc2, ClimbCfg(), log=lambda *_: None)
    sess2.start(800.0)
    worst2 = run_ticks(sess2, 40)
    check("无 sensor 时确实发生了同步抓帧", cap2.calls > 0, f"calls={cap2.calls}")
    check("无 sensor 时出现 >200ms 尖峰（对照组有效）", worst2 > 200.0, f"最大={worst2:.1f}ms")

    sens.stop()
    check("sensor 统计可读", "次" in sens.stats(), sens.stats())


# ---------------------------------------------------------------- 组 2
def _make_vertical_locator():
    rng = np.random.default_rng(11)
    canvas = rng.integers(40, 220, (177, 83), dtype=np.uint8)
    # 加两条竖直亮带，模拟绳索/平台边缘（纯噪声的梯度太碎，容易干扰融合）
    canvas[:, 20:24] = 235
    canvas[:, 58:62] = 235
    canvas[70:74, :] = 250
    canvas[120:124, :] = 250
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    meta = {"canvas": "data:image/png;base64," + base64.b64encode(buf).decode(),
            "width": 8300, "height": 17700, "centerX": 0, "centerY": 0}
    graph = types.SimpleNamespace(minimap_meta=meta, nodes={})
    return MinimapLocator(graph, pad_px=0, min_score=0.30), canvas


def group2():
    print("\n[组 2] 竖版小地图（canvas 83×177 < 观测框 116×130）")
    loc, canvas = _make_vertical_locator()
    ch, cw = canvas.shape
    bw, bh = 116, 130
    base = max(bh / ch, bw / cw) * 1.005
    tw, th = int(round(cw * base)), int(round(ch * base))
    check("按宽度定标后画布宽度 ≥ 观测框", tw >= bw, f"tw={tw} th={th} base={base:.3f}")
    big = cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_LINEAR)
    sy, sx = 60, 0
    obs = big[sy:sy + bh, sx:sx + bw]
    frame = np.zeros((320, 320, 3), np.uint8)
    frame[50:50 + bh, 40:40 + bw] = cv2.cvtColor(obs, cv2.COLOR_GRAY2BGR)

    dot = (10.0, 65.0)
    try:
        r = loc.locate_scrolled(frame, (40, 50, bw, bh), dot_xy=dot, min_score=0.30)
        err = None
    except Exception as exc:                      # noqa: BLE001
        r, err = None, exc
    check("locate_scrolled 不抛异常", err is None, "" if err is None else str(err))
    check("竖版能返回结果（不再静默 None）", r is not None)
    if r is not None:
        check("matched=True", bool(r.matched), f"score={r.score:.2f}")
        check("定标轴切到 y", getattr(loc, "_scrolled_axis", "") == "y",
              f"axis={getattr(loc, '_scrolled_axis', '?')}")
        exp_x = (sx + dot[0]) / base * (8300.0 / cw)
        check("world_x 落在真值 ±120px", abs(r.world_x - exp_x) < 120.0,
              f"{r.world_x:.0f} vs {exp_x:.0f}")
        check("offset 带纵向分量（sy≠0 说明纵向滑窗生效）",
              r.offset is not None and abs(float(r.offset[1]) - sy) <= 8,
              f"offset={r.offset} 期望sy≈{sy}")
        check("world_y 未越界", -20000.0 < r.world_y < 20000.0, f"wy={r.world_y:.0f}")
        # 越界坐标检查：世界 x 必须落在地图宽度内
        check("world_x 未越界", -500.0 <= r.world_x <= 8800.0, f"wx={r.world_x:.0f}")

    print("\n[组 2-边界] 极端窄画布（比观测框窄很多）")
    graph = types.SimpleNamespace(minimap_meta={"width": 8300, "height": 17700,
                                                "centerX": 0, "centerY": 0,
                                                "canvas": None}, nodes={})
    loc2 = MinimapLocator(graph, pad_px=0)
    try:
        r2 = loc2.locate_scrolled(frame, (40, 50, bw, bh), dot_xy=dot)
        ok2 = r2 is None
        err2 = None
    except Exception as exc:                      # noqa: BLE001
        ok2, err2 = False, exc
    check("无 canvas 时返回 None 且不抛异常", ok2, "" if err2 is None else str(err2))


# ---------------------------------------------------------------- 组 3
def _fake_worker(platforms, idle=5.0):
    cw = ControlWorker.__new__(ControlWorker)
    cw.auto_switch_enabled = True
    cw.auto_switch_idle = idle
    cw.auto_switch_platforms = list(platforms)
    cw._sw_index = 0
    cw.path_fsm = None
    cw.climb_sess = None
    cw.graph = FakeGraph()
    cw._last_target_at = 0.0
    cw._pid_prev = 6
    cw._switch_warned = False
    cw.logs = []
    cw.log = cw.logs.append
    cw.paths = []

    def _start(pid):
        cw.paths.append(int(pid))
        return True

    cw.start_path = _start
    cw._platform_now = lambda snap: 6
    cw._release_moves = lambda: None
    cw._set_state = lambda *a, **k: None
    cw.state = "IDLE"
    return cw


def _snap(ts, monsters=()):
    return Snapshot(ts=ts, world_x=500.0, world_y=-85.0, platform_id=6,
                    dot_norm=(0.5, 0.5), locate_ok=True, monsters=list(monsters))


def group3():
    print("\n[组 3] 全图模式自动切层（auto_switch）")
    now = 1000.0
    cw = _fake_worker([7, 8], idle=5.0)
    cw._last_target_at = now - 1.0
    check("未到静默阈值不触发", cw._maybe_auto_switch(_snap(now), now) is False)
    check("未触发时没有启动 PathFSM", cw.paths == [])

    cw._last_target_at = now - 9.0
    fired = cw._maybe_auto_switch(_snap(now), now)
    check("超时无目标 → 触发切层", fired is True)
    check("目标平台来自候选池且不等于当前平台", cw.paths and cw.paths[0] in (7, 8),
          f"paths={cw.paths}")

    # 已在切层途中：不得重复触发
    cw.path_fsm = object()
    cw._last_target_at = now - 9.0
    check("PathFSM 在跑时不重复触发", cw._maybe_auto_switch(_snap(now), now) is False)
    cw.path_fsm = None

    # 有目标时刷新静默计时
    cw._last_target_at = now - 30.0
    fake_target = types.SimpleNamespace(center=(680, 400))
    hit = cw._maybe_auto_switch(_snap(now, monsters=[fake_target]), now)
    check("有目标时不切层", hit is False)
    check("有目标时刷新 _last_target_at", abs(cw._last_target_at - now) < 1e-6)

    # 轮转：连续三次不应重复同一平台
    cw2 = _fake_worker([7, 8], idle=0.1)
    seq = []
    for _ in range(4):
        cw2._last_target_at = 0.0
        cw2._maybe_auto_switch(_snap(1000.0), 1000.0)
    seq = list(cw2.paths)
    check("多平台轮转不重复当前平台", all(p != 6 for p in seq), f"seq={seq}")
    check("轮转覆盖多个平台", len(set(seq)) >= 2, f"seq={seq}")

    # 只有当前平台 → 不触发、只警告一次
    cw3 = _fake_worker([6], idle=0.1)
    cw3._last_target_at = 0.0
    check("候选池只有当前平台时不触发", cw3._maybe_auto_switch(_snap(1000.0), 1000.0) is False)
    check("给出一次降级提示", any("[switch] 无可切换平台" in s for s in cw3.logs), str(cw3.logs))

    # 模式开关：patrol 模式必须完全不动
    cw4 = _fake_worker([7], idle=0.1)
    cw4.auto_switch_enabled = False
    cw4._last_target_at = 0.0
    check("patrol 模式不触发切层", cw4._maybe_auto_switch(_snap(1000.0), 1000.0) is False)

    print("\n[组 3-轮转] _next_switch_platform 纯逻辑")
    cw5 = _fake_worker([], idle=1.0)
    cw5.auto_switch_platforms = []
    got = [cw5._next_switch_platform(6) for _ in range(1)]
    check("空配置时从地图节点兜底", got[0] is None or got[0] != 6, f"got={got}")


def group4():
    print("\n[组 4] 卡住自救改为时间戳驱动（不阻塞控制环）")
    cw = ControlWorker.__new__(ControlWorker)
    cw.dry_run = False
    cw.cfg = {"stuck_check_sec": 1.2, "stuck_min_norm": 0.004, "jump_key": "space"}
    cw.driver = FakeDriver()
    cw.logs = []
    cw.log = cw.logs.append
    cw.patrol_dir = "right"
    cw._stuck_hits = 0
    cw.no_move_events = 0
    cw._stuck_mark = None
    cw._pending_actions = []
    cw._pending_release = []
    cw._held_dir = "right"          # C-182：必须真的按着方向才算"按着不走"
    cw._last_attack = 0.0           # 不在攻击期
    cw._release_moves = lambda: None
    cw._key_down = lambda k: cw.driver.key_down(k)
    cw._key_up = lambda k: cw.driver.key_up(k)
    cw._hold_dir = lambda d: None
    cw._click_game_view = lambda *a, **k: None
    cw._maybe_switch_input_mode = lambda: None
    cw._tap_async = lambda k, ms=70: (cw.driver.key_down(k),
                                      cw._pending_release.append((0.0, k)))

    snap = Snapshot(ts=time.perf_counter(), dot_norm=(0.5, 0.5))
    # 第一次：建立基线
    cw._check_stuck(snap)
    check("首次只记基线，不动作", cw._pending_actions == [] and not cw.driver.down)

    # 伪造 1.3s 前建立的基线，黄点完全没动 → 触发自救 #1
    cw._stuck_mark = (time.perf_counter() - 1.3, 0.5)
    t0 = time.perf_counter()
    cw._check_stuck(snap)
    cost = (time.perf_counter() - t0) * 1000.0
    check("自救 #1 单次调用 <5ms（不再 sleep 0.35s）", cost < 5.0, f"{cost:.2f}ms")
    check("自救 #1 产生了延迟动作（松 down）", len(cw._pending_actions) == 1,
          f"pending={cw._pending_actions}")
    check("自救 #1 立刻按住 down", "down" in cw.driver.down)

    # 自救 #2：起跳改非阻塞
    cw._stuck_mark = (time.perf_counter() - 1.3, 0.5)
    t0 = time.perf_counter()
    cw._check_stuck(snap)
    cost2 = (time.perf_counter() - t0) * 1000.0
    check("自救 #2 单次调用 <5ms", cost2 < 5.0, f"{cost2:.2f}ms")
    check("自救 #2 排了 2 个延迟动作（起跳 + 松手）",
          len(cw._pending_actions) >= 3, f"pending={len(cw._pending_actions)}")

    # 延迟动作能按时兑现
    cw._flush_pending_actions(time.perf_counter() + 10.0)
    check("延迟动作到点后清空队列", cw._pending_actions == [], f"pending={cw._pending_actions}")
    check("down 已被松开", "down" in cw.driver.up, f"up={cw.driver.up}")


def main():
    t0 = time.perf_counter()
    group1()
    group2()
    group3()
    group4()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}（{time.perf_counter() - t0:.1f}s）")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
