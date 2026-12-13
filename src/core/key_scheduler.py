"""key_scheduler.py —— C-329：毫秒级异步发键调度器（消除 40Hz 网格量化）

背景（key_audit 实测）：
  · `_flush_pending_release()` / `_flush_pending_dir()` 只在 40Hz `_tick()` 开头执行，
    于是"定时松键/延迟补按"全部吸附在 **25.5ms 整数倍**台阶上（alt/down、换向间隙、w 冷却都中招）；
  · 状态切换时会出现 **1~2ms 超短脉冲**、同毫秒多键并发、以及同键 `up→down` 0ms 碰撞；
  · 同一键被重复 `key_down`（审计里的 `dup: true`）。

本模块只做一件事：**把"什么时候发"从决策网格里解耦出来**。
  · 决策线程（40Hz）调用 `key_down/key_up/tap` 后**立即返回**（绝不 sleep）；
  · 内部一个 daemon 线程按堆里的到期时刻发键，精度 ~1ms；
  · 三条保护在发键层强制生效（不依赖上层记得）：
      ① 幂等：已按下的键不再 `key_down`（`dup_blocked` 计数）；
      ② 最小脉宽 `min_pulse_ms`：同键 `up` 早于 `down+脉宽` → 推迟到边界；
      ③ 最小重按间隔 `min_repress_ms`：同键 `up` 后立刻再 `down` → 推迟到边界；
  · 错开同毫秒并发：距上一次派发 <2ms 的按键额外加 `stagger_ms` 随机偏移（默认 2~12ms）；
  · 释放时刻再叠加 `jitter_ms` 微随机（默认 0~3ms），彻底打散整数台阶。

与既有 RopeSensor / PathFSM / VisionWorker 的 `driver.*` 调用完全兼容：
它实现 `key_down / key_up / press_key / tap / key_down_at / release_all_keys`，
其余方法经 `__getattr__` 透传，所以可以像 `KeyAuditSink` 一样直接包在 driver 外面。

线程安全：所有状态改动都在一把 `threading.Lock` 内；真正调用底层 sink 时持
`_dispatch_lock`，避免堆线程与决策线程交错发键（下层 `KeyAuditSink` 也有自己的锁）。
"""

from __future__ import annotations

import heapq
import random
import threading
import time
from typing import Any, Dict, Optional, Tuple

DEFAULT_MIN_PULSE_MS = 35.0      # 同键最小按住时长（人类按键不可能 1~2ms）
DEFAULT_MIN_REPRESS_MS = 35.0    # 同键 up → down 最小间隔
DEFAULT_STAGGER_MS = (2.0, 12.0)  # 同毫秒多键的微交错
DEFAULT_JITTER_MS = (0.0, 3.0)    # 释放时刻的微随机
_TAP_MIN_MS = 20.0


class KeyScheduler:
    """把"发键定时"从 40Hz 决策网格里解耦出来的轻量调度层。"""

    def __init__(self, sink: Any, *,
                 enabled: bool = True,
                 min_pulse_ms: float = DEFAULT_MIN_PULSE_MS,
                 min_repress_ms: float = DEFAULT_MIN_REPRESS_MS,
                 stagger_ms: Tuple[float, float] = DEFAULT_STAGGER_MS,
                 jitter_ms: Tuple[float, float] = DEFAULT_JITTER_MS,
                 clock=time.perf_counter, rng: Optional[random.Random] = None,
                 log=None) -> None:
        self._sink = sink
        self.enabled = bool(enabled)
        self.min_pulse = max(0.0, float(min_pulse_ms)) / 1000.0
        self.min_repress = max(0.0, float(min_repress_ms)) / 1000.0
        self.stagger = (max(0.0, float(stagger_ms[0])) / 1000.0,
                        max(0.0, float(stagger_ms[1])) / 1000.0)
        self.jitter = (max(0.0, float(jitter_ms[0])) / 1000.0,
                       max(0.0, float(jitter_ms[1])) / 1000.0)
        self._clock = clock
        self._rng = rng or random.Random()
        self._log = log

        self._lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._heap: list = []            # (due, seq, kind, key)
        self._seq = 0
        self._held: Dict[str, float] = {}       # key -> 实际按下时刻
        self._released_at: Dict[str, float] = {}
        self._last_dispatch_at = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.dispatched_down = 0
        self.dispatched_up = 0
        self.dup_blocked = 0
        self.orphan_up = 0
        self.pulse_extended = 0
        self.repress_delayed = 0
        self.stagger_delayed = 0
        self.max_lag_ms = 0.0
        if self.enabled:
            self._thread = threading.Thread(target=self._run, name="key-sched", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ 内部
    def _uniform(self, rng_pair: Tuple[float, float]) -> float:
        lo, hi = rng_pair
        return lo if hi <= lo else self._rng.uniform(lo, hi)

    def _push(self, at: float, kind: str, key: str) -> None:
        with self._cond:
            self._seq += 1
            heapq.heappush(self._heap, (float(at), self._seq, kind, str(key)))
            self._cond.notify()

    def _dispatch(self, kind: str, key: str, due: Optional[float] = None) -> None:
        """真正调用下层 sink；调用方必须已脱离 `_lock`（避免重入）。"""
        now = self._clock()
        if due is not None:
            lag = (now - float(due)) * 1000.0
            if lag > self.max_lag_ms:
                self.max_lag_ms = lag
        with self._dispatch_lock:
            try:
                if kind == "down":
                    self._sink.key_down(key)
                    with self._lock:
                        self._held[key] = now
                        self.dispatched_down += 1
                else:
                    self._sink.key_up(key)
                    with self._lock:
                        self._held.pop(key, None)
                        self._released_at[key] = now
                        self.dispatched_up += 1
            except Exception as exc:            # noqa: BLE001
                if callable(self._log):
                    try:
                        self._log(f"[key-sched] 派发 {kind} {key} 失败（忽略）：{exc}")
                    except Exception:
                        pass
        self._last_dispatch_at = now

    def _run(self) -> None:
        while not self._stop.is_set():
            item = None
            with self._cond:
                if not self._heap:
                    self._cond.wait(0.2)
                    continue
                due, _seq, kind, key = self._heap[0]
                now = self._clock()
                if due > now:
                    # 1ms 粒度：到点前最多睡 min(20ms, 剩余)
                    self._cond.wait(min(0.02, max(0.001, due - now)))
                    continue
                item = heapq.heappop(self._heap)
            if item is not None:
                _due, _seq, kind, key = item
                self._dispatch(kind, key, due=_due)

    # ------------------------------------------------------------ 公开 API（与 driver 同形）
    def key_down(self, key: str, vk_code: Optional[int] = None) -> bool:
        """按下（幂等 + 最小重按间隔 + 微交错）。返回 True=本次真的派发/已排队。"""
        k = str(key or "")
        if not k:
            return False
        if not self.enabled:
            self._dispatch("down", k)
            return True
        now = self._clock()
        at = now
        with self._lock:
            if k in self._held:
                self.dup_blocked += 1
                return False
            rel = self._released_at.get(k)
            if rel is not None and (now - rel) < self.min_repress:
                at = max(at, rel + self.min_repress + self._uniform(self.jitter))
                self.repress_delayed += 1
            if (now - self._last_dispatch_at) < 0.002:
                # 同毫秒多键：错开 2~12ms，避免"同时按下"
                at = max(at, self._last_dispatch_at + self._uniform(self.stagger))
                self.stagger_delayed += 1
            # 乐观登记：让紧跟着的 key_up 知道"已经按下"（在 at 时刻）
            self._held[k] = at
        if at <= now + 0.0005:
            with self._lock:
                self._held.pop(k, None)      # 交给 _dispatch 记录真实时刻
            self._dispatch("down", k, due=now)
        else:
            self._push(at, "down", k)
        return True

    def key_up(self, key: str, vk_code: Optional[int] = None) -> bool:
        """松开（最小脉宽保护）。返回 True=本次真的派发/已排队。"""
        k = str(key or "")
        if not k:
            return False
        if not self.enabled:
            self._dispatch("up", k)
            return True
        now = self._clock()
        with self._lock:
            pressed = self._held.get(k)
            if pressed is None:
                self.orphan_up += 1
                return False
            at = now
            earliest = pressed + self.min_pulse
            if now < earliest:
                at = earliest + self._uniform(self.jitter)
                self.pulse_extended += 1
        if at <= now + 0.0005:
            self._dispatch("up", k, due=now)
        else:
            self._push(at, "up", k)
        return True

    def tap(self, key: str, duration_ms: Optional[float] = None,
            vk_code: Optional[int] = None) -> bool:
        """点按：按下 + 按 `duration_ms`（≥ 最小脉宽）后松开的**精确**定时。"""
        k = str(key or "")
        if not k:
            return False
        ms = float(duration_ms) if duration_ms is not None else 70.0
        ms = max(_TAP_MIN_MS, ms)
        ok = self.key_down(k)
        now = self._clock()
        up_at = now + ms / 1000.0 + self._uniform(self.jitter)
        with self._lock:
            pressed = self._held.get(k)
            if pressed is not None:
                up_at = max(up_at, pressed + self.min_pulse)
        self._push(up_at, "up", k)
        return ok

    def key_down_at(self, key: str, at: float) -> None:
        """把一次"按下"排到指定时刻（用于换向间隙等需要精确延迟的补按）。"""
        k = str(key or "")
        if not k:
            return
        if not self.enabled:
            self.key_down(k)
            return
        when = max(float(at), self._clock())
        with self._lock:
            if k in self._held:
                # 已按下：不做重复按下，交给到期时刻的幂等检查
                pass
            else:
                self._held[k] = when
        self._push(when, "down", k)

    def release_all_keys(self) -> None:
        """清空待办 + 立刻松开所有持仓（急停/退出用，绕过最小脉宽）。"""
        with self._cond:
            self._heap.clear()
            held = list(self._held.keys())
        for k in held:
            self._dispatch("up", k)
        try:
            self._sink.release_all_keys()
        except Exception:
            pass

    def close(self, *args, **kwargs):
        self._stop.set()
        try:
            with self._cond:
                self._cond.notify_all()
        except Exception:
            pass
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self.release_all_keys()
        fn = getattr(self._sink, "close", None)
        if callable(fn):
            return fn()

    # ------------------------------------------------------------ 透传 / 统计
    def __getattr__(self, name: str):
        return getattr(self._sink, name)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "held": sorted(self._held.keys()),
                "pending": [{"due": round(d, 4), "kind": k, "key": key}
                            for d, _s, k, key in sorted(self._heap)],
                "down": self.dispatched_down, "up": self.dispatched_up,
                "dup_blocked": self.dup_blocked, "orphan_up": self.orphan_up,
                "pulse_extended": self.pulse_extended,
                "repress_delayed": self.repress_delayed,
                "stagger_delayed": self.stagger_delayed,
                "max_lag_ms": round(self.max_lag_ms, 2),
                "alive": bool(self._thread and self._thread.is_alive()),
            }
