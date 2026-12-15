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

DEFAULT_MIN_PULSE_MS = 38.0      # 同键最小按住时长的**采样下界**（人类不可能 1~2ms）
DEFAULT_MIN_REPRESS_MS = 38.0    # 同键 up → down 最小间隔的**采样下界**
DEFAULT_PULSE_RANGE_MS = (38.0, 58.0)    # 每次按键动态采样（C-331：不再固定 35ms 硬地板）
DEFAULT_REPRESS_RANGE_MS = (38.0, 58.0)  # 每次重按动态采样
DEFAULT_STAGGER_MS = (5.0, 22.0)  # 跨键微错峰（C-331：<4ms 并发 → 5~22ms）
DEFAULT_STAGGER_KEEP_P = 0.05     # 约 5% 保留 1~3ms 的自然同步
DEFAULT_STAGGER_KEEP_MS = (1.0, 3.0)
CROSS_KEY_MIN_GAP_MS = 4.0        # 小于这个间隔就算"并发碰撞"
# C-334：唤醒精度 —— Windows 默认 64Hz（15.625ms）栅格会把定时松键抬到整数倍。
# 改为"长段短睡 + 末段自旋"，配合 `timer_res.timeBeginPeriod(1)` 让派发时刻连续。
WAKE_SLEEP_MARGIN_SEC = 0.0018    # 提前醒来的余量
WAKE_SPIN_MAX_SEC = 0.0025        # 末段自旋上限（超过就再睡一轮，避免长忙等）
SOCD_KEYS = ("left", "right")     # 必须互斥的方向键（禁止同时按下）
DEFAULT_JITTER_MS = (0.0, 3.0)    # 释放时刻的微随机
_TAP_MIN_MS = 20.0


class KeyScheduler:
    """把"发键定时"从 40Hz 决策网格里解耦出来的轻量调度层。"""

    def __init__(self, sink: Any, *,
                 enabled: bool = True,
                 min_pulse_ms: float = DEFAULT_MIN_PULSE_MS,
                 min_repress_ms: float = DEFAULT_MIN_REPRESS_MS,
                 pulse_range_ms: Tuple[float, float] = DEFAULT_PULSE_RANGE_MS,
                 repress_range_ms: Tuple[float, float] = DEFAULT_REPRESS_RANGE_MS,
                 stagger_ms: Tuple[float, float] = DEFAULT_STAGGER_MS,
                 stagger_keep_p: float = DEFAULT_STAGGER_KEEP_P,
                 jitter_ms: Tuple[float, float] = DEFAULT_JITTER_MS,
                 clock=time.perf_counter, rng: Optional[random.Random] = None,
                 log=None) -> None:
        self._sink = sink
        self.enabled = bool(enabled)
        self.min_pulse = max(0.0, float(min_pulse_ms)) / 1000.0
        self.min_repress = max(0.0, float(min_repress_ms)) / 1000.0
        # C-331：每次按键动态采样的阈值区间（下界不小于 min_pulse/min_repress）
        _lp = max(self.min_pulse, float(pulse_range_ms[0]) / 1000.0)
        _hp = max(_lp, float(pulse_range_ms[1]) / 1000.0)
        self.pulse_range = (_lp, _hp)
        _lr = max(self.min_repress, float(repress_range_ms[0]) / 1000.0)
        _hr = max(_lr, float(repress_range_ms[1]) / 1000.0)
        self.repress_range = (_lr, _hr)
        self.stagger = (max(0.0, float(stagger_ms[0])) / 1000.0,
                        max(0.0, float(stagger_ms[1])) / 1000.0)
        self.stagger_keep_p = max(0.0, min(1.0, float(stagger_keep_p)))
        self.stagger_keep = (DEFAULT_STAGGER_KEEP_MS[0] / 1000.0,
                             DEFAULT_STAGGER_KEEP_MS[1] / 1000.0)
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
        self._disp_held: set = set()   # C-334：已派发按住的键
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

    def _sample_pulse(self) -> float:
        """本次按键的"最小按住时长"阈值（38~58ms 连续采样）。"""
        return self._uniform(self.pulse_range)

    def _sample_repress(self) -> float:
        """本次重按的"up→down 最小间隔"阈值（38~58ms 连续采样）。"""
        return self._uniform(self.repress_range)

    def _cross_key_delay(self) -> float:
        """跨键微错峰：约 5% 保留 1~3ms 自然同步，其余 5~22ms。"""
        if self._rng.random() < float(self.stagger_keep_p):
            return self._uniform(self.stagger_keep)
        return self._uniform(self.stagger)

    def _strip_heap_locked(self, keys, kinds=None) -> int:
        """在已持 `_cond`/`_lock` 的前提下从堆中移除匹配项，避免死锁。"""
        _ks = {str(k) for k in keys}
        _kds = None if kinds is None else {str(x) for x in kinds}
        n = 0
        keep = []
        for item in self._heap:
            if str(item[3]) in _ks and (_kds is None or str(item[2]) in _kds):
                n += 1
                continue
            keep.append(item)
        if n:
            self._heap[:] = keep
            heapq.heapify(self._heap)
        return n

    def _push(self, at: float, kind: str, key: str) -> None:
        with self._cond:
            self._seq += 1
            heapq.heappush(self._heap, (float(at), self._seq, kind, str(key)))
            self._cond.notify()

    def _dispatch(self, kind: str, key: str, due: Optional[float] = None) -> None:
        """真正调用下层 sink；调用方必须已脱离 `_lock`（避免重入）。

        C-331：同键 `down` 在**最终派发前**再校验一次 `last_up_ts`（防止排队期间
        被别的路径抢先松/按造成的短间隔漏网）；不满足就把本次重新推回队列。
        """
        now = self._clock()
        if not self.enabled:
            # disabled = 纯透传：没有调度线程，任何 re-push 都会丢键
            with self._dispatch_lock:
                try:
                    if kind == "down":
                        self._sink.key_down(key)
                        self._disp_held.add(str(key))
                        with self._lock:
                            self._held[key] = now
                            self.dispatched_down += 1
                    else:
                        self._sink.key_up(key)
                        self._disp_held.discard(str(key))
                        with self._lock:
                            self._held.pop(key, None)
                            self._released_at[key] = now
                            self.dispatched_up += 1
                except Exception:
                    pass
            self._last_dispatch_at = now
            return
        # C-331：**派发前**统一做跨键微错峰 —— 出队路径（`_run`）和直发路径都经过这里，
        # 保证任意两个普通按键事件的间隔不小于 4ms（约 5% 保留 1~3ms 自然同步）。
        if (now - float(self._last_dispatch_at)) < (CROSS_KEY_MIN_GAP_MS / 1000.0):
            at = float(self._last_dispatch_at) + self._cross_key_delay()
            self.stagger_delayed += 1
            self._push(at, kind, key)
            return
        if kind == "down":
            # C-334：SOCD 的**最后一道收口** —— 派发前若反向键仍在按住，
            # 就地先发它的 up（不排队），确保 sink 侧永不同时按住左右。
            if str(key) in SOCD_KEYS:
                for _opp in SOCD_KEYS:
                    if _opp == str(key):
                        continue
                    if _opp not in self._disp_held:
                        continue
                    with self._dispatch_lock:
                        try:
                            self._sink.key_up(_opp)
                        except Exception:
                            pass
                    self._disp_held.discard(_opp)
                    with self._lock:
                        self._held.pop(_opp, None)
                        self._released_at[_opp] = now
                    self.socd_released = int(getattr(self, "socd_released", 0)) + 1
            with self._lock:
                rel = self._released_at.get(str(key))
                need = self._sample_repress()
            if rel is not None and (now - float(rel)) < need:
                at = float(rel) + need + self._uniform(self.jitter)
                self.repress_delayed += 1
                self._push(at, "down", key)
                return
        if due is not None:
            lag = (now - float(due)) * 1000.0
            if lag > self.max_lag_ms:
                self.max_lag_ms = lag
        with self._dispatch_lock:
            try:
                if kind == "down":
                    self._sink.key_down(key)
                    self._disp_held.add(str(key))      # C-334：SOCD 记账
                    with self._lock:
                        self._held[key] = now
                        self.dispatched_down += 1
                else:
                    self._sink.key_up(key)
                    self._disp_held.discard(str(key))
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
            spin_to = 0.0
            with self._cond:
                if not self._heap:
                    self._cond.wait(0.2)
                    continue
                due, _seq, kind, key = self._heap[0]
                now = self._clock()
                if due > now:
                    remain = float(due) - float(now)
                    # C-334：长段短睡；最后几毫秒交给**锁外**自旋，避免被 64Hz 栅格抬走
                    if remain > (WAKE_SLEEP_MARGIN_SEC + 0.002):
                        self._cond.wait(min(0.02, max(0.001,
                                                     remain - WAKE_SLEEP_MARGIN_SEC)))
                        continue
                    if remain > WAKE_SPIN_MAX_SEC:
                        self._cond.wait(max(0.0, remain - WAKE_SPIN_MAX_SEC))
                        continue
                    spin_to = float(due)          # 出锁后自旋到 due
                else:
                    item = heapq.heappop(self._heap)
            if spin_to > 0.0:
                # **必须已经脱离 `_cond`**：持锁自旋会把所有 key_down/key_up 挡在门外
                while self._clock() < spin_to and not self._stop.is_set():
                    pass
                continue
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
        _socd_up: list = []
        with self._lock:
            if k in self._held:
                _has_up = any(str(it[3]) == k and str(it[2]) == "up"
                              for it in self._heap)
                if _has_up:
                    if k in self._disp_held:
                        # 硬件仍在按着、只是队列里排着延迟 up → 撤销该 up 保持按下
                        self._strip_heap_locked((k,), kinds=("up",))
                        self._held[k] = min(float(self._held.get(k, now)), now)
                        return True
                    # 仅乐观登记但硬件尚未按下 → 清掉旧挂起事件，走正常按下
                    self._strip_heap_locked((k,), kinds=("down", "up"))
                    self._held.pop(k, None)
                else:
                    self.dup_blocked += 1
                    return False
            # C-334：SOCD 互斥 —— left/right 绝不允许同时处于按下状态。
            # **记录**待松的反向键，出锁后再入队（`_push` 用的就是这把 Condition 锁，
            # 在锁内调用会自锁）。同时清理反向键未派发的 down，避免后续反杀。
            if k in SOCD_KEYS:
                for _opp in SOCD_KEYS:
                    if _opp == k:
                        continue
                    if _opp in self._held or _opp in self._disp_held:
                        self._strip_heap_locked((_opp,), kinds=("down",))
                        _has_opp_up = any(str(it[3]) == _opp and str(it[2]) == "up"
                                          for it in self._heap)
                        if _opp in self._disp_held and not _has_opp_up:
                            _socd_up.append((float(at), _opp))
                        self._held.pop(_opp, None)
                        self._released_at[_opp] = float(at)
                        self.socd_released = int(getattr(self, "socd_released", 0)) + 1
            rel = self._released_at.get(k)
            _need = self._sample_repress()      # C-331：每次动态采样（≥38ms）
            if rel is not None and (now - rel) < _need:
                at = max(at, rel + _need + self._uniform(self.jitter))
                self.repress_delayed += 1
            if (now - self._last_dispatch_at) < CROSS_KEY_MIN_GAP_MS / 1000.0:
                # C-331：跨键并发（<4ms）→ 5~22ms 微错峰（约 5% 保留 1~3ms）
                at = max(at, self._last_dispatch_at + self._cross_key_delay())
                self.stagger_delayed += 1
            # 乐观登记：让紧跟着的 key_up 知道"已经按下"（在 at 时刻）
            self._held[k] = at
        for _t, _opp in _socd_up:
            self._push(_t, "up", _opp)          # 锁外入队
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
        _force_disp_up = False
        with self._lock:
            pressed = self._held.get(k)
            if pressed is None:
                if k in self._disp_held:
                    # 硬件仍在按下态（例如被 SOCD 从 _held 移出但挂起 up 被取消）→ 绝不当 orphan 丢弃
                    self._strip_heap_locked((k,), kinds=("up", "down"))
                    _force_disp_up = True
                else:
                    self.orphan_up += 1
                    return False
            else:
                at = now
                earliest = pressed + self._sample_pulse()   # C-331：38~58ms 连续采样
                if now < earliest:
                    at = earliest + self._uniform(self.jitter)
                    self.pulse_extended += 1
        if _force_disp_up:
            self._dispatch("up", k, due=now)
            return True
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
                up_at = max(up_at, pressed + self._sample_pulse())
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
        with self._cond:
            self._strip_heap_locked((k,), kinds=("down", "up"))
            if k in SOCD_KEYS:
                for _opp in SOCD_KEYS:
                    if _opp == k:
                        continue
                    if _opp in self._held or _opp in self._disp_held:
                        self._strip_heap_locked((_opp,), kinds=("down",))
                        _has_opp_up = any(str(it[3]) == _opp and str(it[2]) == "up"
                                          for it in self._heap)
                        if _opp in self._disp_held and not _has_opp_up:
                            self._seq += 1
                            heapq.heappush(self._heap, (float(when), self._seq, "up", str(_opp)))
                        self._held.pop(_opp, None)
                        self._released_at[_opp] = float(when)
                        self.socd_released = int(getattr(self, "socd_released", 0)) + 1
            if k not in self._held:
                self._held[k] = when
            self._seq += 1
            heapq.heappush(self._heap, (float(when), self._seq, "down", k))
            self._cond.notify()

    def cancel_moves(self, keys=("left", "right"), *, force_sink_up: bool = False) -> int:
        """C-354/C-367：**取消挂起的移动键**，并确保不因 SOCD pop `_held` 而漏松硬件按键。

        进入 RECOVER/FENCE/切向时：
        - 清除队列中尚未派发的 down/up；
        - 若 `force_sink_up=True`，对所有 `keys` 无条件向底层 sink 派发 `key_up`（绕过脉宽/orphan 过滤）；
        - 否则对 `_disp_held`（实际已按下）的键补发 `key_up`，对仅乐观登记在 `_held` 且未下发硬件的键直接清账。
        返回被取消的挂起事件数。
        """
        _ks = {str(k) for k in keys if k}
        if not _ks:
            return 0
        if not self.enabled:
            if force_sink_up:
                now = self._clock()
                for k in sorted(_ks):
                    with self._dispatch_lock:
                        try:
                            self._sink.key_up(k)
                        except Exception:
                            pass
                        self._disp_held.discard(k)
                    with self._lock:
                        self._held.pop(k, None)
                        self._released_at[k] = now
                        self.dispatched_up += 1
            return 0
        force_up_keys = []
        need_up_keys = []
        with self._cond:
            n = self._strip_heap_locked(_ks)
            for k in sorted(_ks):
                in_held = k in self._held
                in_disp = k in self._disp_held
                if force_sink_up:
                    self._held.pop(k, None)
                    force_up_keys.append(k)
                elif in_disp:
                    if not in_held:
                        self._held[k] = self._clock()
                    need_up_keys.append(k)
                elif in_held:
                    self._held.pop(k, None)
        now = self._clock()
        for k in force_up_keys:
            with self._dispatch_lock:
                try:
                    self._sink.key_up(k)
                except Exception:
                    pass
                self._disp_held.discard(k)
                with self._lock:
                    self._held.pop(k, None)
                    self._released_at[k] = now
                    self.dispatched_up += 1
        for k in need_up_keys:
            try:
                self.key_up(k)
            except Exception:
                pass
        total = n + len(force_up_keys) + len(need_up_keys)
        self.cancelled_moves = int(getattr(self, "cancelled_moves", 0)) + total
        return total

    def release_all_keys(self) -> None:
        """清空待办 + 立刻松开所有持仓（急停/退出用，绕过最小脉宽）。"""
        with self._cond:
            self._heap.clear()
            held = list(dict.fromkeys(list(self._held.keys()) + list(self._disp_held)))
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
