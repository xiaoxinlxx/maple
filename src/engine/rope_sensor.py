"""rope_sensor.py - 后台绳索感知线程（C-173）

问题：`ClimbFSM._sense()` / `RopeClimber._rope_above_head()` 原来直接在控制环
（40Hz）里 `cap.capture_frame()`，与 VisionWorker 抢同一把采集锁，实测一次
阻塞到 344.51ms（`logs/grind_20261130_192740.log` 的 `tick 最大`）。

做法：把这个"抓帧 → 铭牌定位 → 绳索列扫描"搬到独立线程（默认 10Hz），
控制环只读 `.latest` 这个不可变元组（赋值是原子的，无需加锁）。

注意：本模块**不自己抓屏**，帧来自 VisionWorker 的最新帧（`vision.latest_frame()`），
避免起第二个采集器把采集锁竞争放大。

latest = (ts, anchor, rope, world, cols_head)
    anchor    : 铭牌中心（视口像素）或 None
    rope      : 目标绳索列（有 .x）或 None
    world     : (world_x, world_y) 或 None（来自快照，非阻塞）
    cols_head : 头顶绳索列列表（供 _rope_above_head 直接比较），None 表示未算
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional


class RopeSensor(threading.Thread):
    def __init__(self, rc, frame_fn: Callable, world_fn: Optional[Callable] = None,
                 hz: float = 10.0, log=print):
        super().__init__(daemon=True, name="rope-sensor")
        self.rc = rc
        self.frame_fn = frame_fn
        self.world_fn = world_fn or getattr(rc, "world_fn", None)
        self.interval = 1.0 / max(2.0, float(hz))
        self.log = log
        self.latest = None
        self.samples = 0
        self.misses = 0
        self.cost_ms = 0.0
        self._stopped = threading.Event()

    def stop(self):
        self._stopped.set()

    def run(self):
        from src.vision.rope_vision import find_rope_columns
        self._prev_anchor = None
        self._prev_world = None
        self._force_global = False
        self._last_global_at = 0.0
        locked = 0                          # 连续"世界在动、锚点不动"的次数
        while not self._stopped.is_set():
            t0 = time.perf_counter()
            try:
                f = self.frame_fn()
                if f is not None:
                    world = None
                    if self.world_fn is not None:
                        try:
                            world = self.world_fn()
                        except Exception:
                            world = None
                    # C-201：每 3s 强制一次全局重定位，防止 prev 窗口长期粘在
                    # 一个"像铭牌"的静态物体上（真机表现：anchor 恒为 (119,750)，
                    # 而角色实际在 (730,554)，导致抓绳视觉对齐全错）。
                    if t0 - self._last_global_at > 3.0:
                        self._force_global = True
                    use_prev = not self._force_global
                    _f, anchor, rope = self.rc._frame_anchor_rope(frame=f, use_prev=use_prev)
                    if use_prev:
                        # 锁死检测：世界坐标在动（角色在走/在爬），锚点却像素级不动
                        # → 这次命中的是静态假目标，下一帧强制全局。
                        if (anchor is not None and self._prev_anchor is not None
                                and world is not None and self._prev_world is not None):
                            dw = max(abs(float(world[0]) - float(self._prev_world[0])),
                                     abs(float(world[1]) - float(self._prev_world[1])))
                            da = max(abs(float(anchor[0]) - float(self._prev_anchor[0])),
                                     abs(float(anchor[1]) - float(self._prev_anchor[1])))
                            if dw > 40.0 and da < 3.0:
                                locked += 1
                                if locked >= 2:
                                    self._force_global = True
                                    locked = 0
                                    self.log("[sensor] 世界在动但锚点不动 → 下一帧强制全局重定位")
                            else:
                                locked = 0
                    else:
                        self._force_global = False
                        self._last_global_at = t0
                        locked = 0
                    cols_head = None
                    if anchor is not None:
                        try:
                            cols_head = list(find_rope_columns(
                                f, y1=40, y2=max(120, int(anchor[1]) - 40), min_ratio=0.25))
                        except Exception:
                            cols_head = None
                        if cols_head is None:
                            cols_head = []
                    self.latest = (time.perf_counter(), anchor, rope, world, cols_head)
                    self._prev_anchor = anchor
                    self._prev_world = world
                    self.samples += 1
                    if anchor is None:
                        self.misses += 1
                else:
                    self.misses += 1
            except Exception:
                self.misses += 1
            self.cost_ms = (time.perf_counter() - t0) * 1000.0
            rest = self.interval - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)

    def stats(self) -> str:
        hit = 0.0 if not self.samples else (1.0 - self.misses / max(1, self.samples)) * 100.0
        return (f"[sensor] 绳索感知 {self.samples} 次 命中={hit:.0f}% "
                f"本帧耗时={self.cost_ms:.1f}ms 周期={self.interval * 1000:.0f}ms")
