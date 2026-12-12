"""key_audit.py —— 按键事件审计（C-324 / D-271）

用途：把「实际发给游戏的按键序列」原样落成 JSONL，供外部工具/AI 评估拟人度。
两个零件：

1. `KeyAuditWriter`：**绝不阻塞调用方**。控制环/视觉线程/退出路径都可能发键，
   所以这里用 `queue.Queue(maxsize=N)` + `put_nowait`（满则计数丢弃），
   后台 daemon 线程按 `flush_ms`（默认 200ms）或攒够 `batch` 条批量写盘 + flush。
   不复用 `RunLogger` —— 它每行 `flush()`（`src/core/run_logger.py:51`），
   正是热路径上要避免的写法。

2. `KeyAuditSink`：**透明包装**任意驱动（本地 Win32 / Interception / `SerialHidSink` /
   `TcpHidSink`）。选包装而不是复用驱动的 `key_event_callback`，原因：
   `SerialHidSink` 根本没有这个回调，而所有按键出口都穿过 `driver.key_*`
   （`ControlWorker.self.driver`、`PathFSM`/`ClimbSession` 的 `rc.drv`、
   `vision._tap_driver` 都是同一个对象），包一层即可全覆盖且零驱动改动。

线程安全（多处并发调 driver：控制线程、`vision._tap_driver` 子帧点按、退出/急停的
`release_all_keys`）：`seq`、持仓表 `_held`、`_last_down`/`_last_same` 全部由**一把**
`threading.Lock()` 保护；`put_nowait` 也在锁内做，保证 JSONL 里的 `seq` 顺序与写盘顺序一致。

字段（一行一事件）：
    ts_ms            相对开局毫秒
    seq              自增序号
    key              键名（小写）
    action           down / up / release_all
    hold_ms          仅 up：本次按住时长
    gap_ms           仅 down：距上一次 down（任意键）
    same_key_gap_ms  仅 down：距同键上一次 down
    state            当前状态标签（PATROL/ATTACK/CLIMB/…），由 state_fn 提供
    reason           仅 release_all 补的 up：release_all
    press            仅 press_key 合成的一对：true
    dup              仅重复 down（键已按下）：true
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, Optional

DEFAULT_QUEUE_MAX = 8192
DEFAULT_FLUSH_MS = 200
DEFAULT_BATCH = 256
DEFAULT_PRESS_MS = 60.0        # 驱动侧 `duration_ms=None` 时的兜底（Serial/Tcp 都是 60ms）
_SENTINEL = object()


class KeyAuditWriter:
    """批量写 JSONL 的后台线程；调用侧只有 `put_nowait`，永不阻塞。"""

    def __init__(self, path: str, *, queue_max: int = DEFAULT_QUEUE_MAX,
                 flush_ms: int = DEFAULT_FLUSH_MS, batch: int = DEFAULT_BATCH,
                 log: Optional[Callable[[str], None]] = None) -> None:
        self.path = str(path)
        self._flush_s = max(0.02, float(flush_ms) / 1000.0)
        self._batch = max(1, int(batch))
        self._log = log
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=max(64, int(queue_max)))
        self._stop = threading.Event()
        self._fh = None
        self._lock = threading.Lock()
        self.written = 0
        self.dropped = 0
        self.write_errors = 0
        self._thread = threading.Thread(target=self._run, name="key-audit-writer", daemon=True)
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")
        except Exception as exc:            # noqa: BLE001  — 开不了文件就退化成一个"只计数"的 writer
            self._fh = None
            self.write_errors += 1
            if callable(self._log):
                try:
                    self._log(f"[按键审计] 打不开文件 {self.path}：{exc}")
                except Exception:
                    pass
        self._thread.start()

    # ------------------------------------------------------------------ 调用侧
    def put(self, rec: Dict[str, Any]) -> bool:
        """非阻塞入队；队列满时计数丢弃并返回 False（绝不阻塞控制环）。"""
        try:
            self._q.put_nowait(rec)
            return True
        except queue.Full:
            with self._lock:
                self.dropped += 1
            return False

    def close(self, timeout: float = 2.0) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(_SENTINEL)
        except queue.Full:
            pass
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=max(0.1, float(timeout)))
        try:
            if self._fh is not None:
                self._fh.flush()
                self._fh.close()
        except Exception:
            self.write_errors += 1
        self._fh = None

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"path": self.path, "written": self.written,
                    "dropped": self.dropped, "write_errors": self.write_errors,
                    "queued": self._q.qsize(), "alive": bool(self._thread and self._thread.is_alive())}

    # ------------------------------------------------------------------ 写线程
    def _run(self) -> None:
        buf = []
        last_flush = time.monotonic()
        while True:
            timeout = max(0.01, self._flush_s - (time.monotonic() - last_flush))
            try:
                item = self._q.get(timeout=timeout)
            except queue.Empty:
                item = None
            if item is _SENTINEL:
                # 关键：本地 buf 里还压着上一批没到 flush 点的记录，必须一起写掉，
                # 否则 close() 会静默丢掉最后一批（C-324 首版就踩了这个坑）。
                if buf:
                    self._write(buf)
                    buf = []
                self._drain_all()
                return
            if item is not None:
                buf.append(item)
            now = time.monotonic()
            if buf and (len(buf) >= self._batch or (now - last_flush) >= self._flush_s):
                self._write(buf)
                buf = []
                last_flush = now
            if self._stop.is_set() and self._q.empty():
                if buf:
                    self._write(buf)
                return
            if not buf and timeout <= 0:
                last_flush = now

    def _drain_all(self) -> None:
        buf = []
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is _SENTINEL:
                continue
            buf.append(item)
        if buf:
            self._write(buf)

    def _write(self, recs: list) -> None:
        if self._fh is None:
            with self._lock:
                self.write_errors += 1
            return
        try:
            self._fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
            self._fh.flush()
            with self._lock:
                self.written += len(recs)
        except Exception:                    # noqa: BLE001
            with self._lock:
                self.write_errors += 1


class KeyAuditSink:
    """透明包装 driver：记录每条 key_down/key_up/press_key/release_all 后再转发。"""

    def __init__(self, driver: Any, path: Optional[str] = None, *,
                 state_fn: Optional[Callable[[], str]] = None,
                 default_press_ms: float = DEFAULT_PRESS_MS,
                 queue_max: int = DEFAULT_QUEUE_MAX, flush_ms: int = DEFAULT_FLUSH_MS,
                 log: Optional[Callable[[str], None]] = None) -> None:
        self._driver = driver
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self._seq = 0
        self._held: Dict[str, float] = {}          # key -> down 的 perf_counter
        self._last_down: Optional[float] = None    # 任意键上一次 down
        self._last_same: Dict[str, float] = {}
        self._orphan_up = 0
        self._default_press_ms = max(0.0, float(default_press_ms))
        self.state_fn: Optional[Callable[[], str]] = state_fn
        self._writer = KeyAuditWriter(path or os.path.join("logs", "key_audit_fallback.jsonl"),
                                      queue_max=queue_max, flush_ms=flush_ms, log=log)

    # ------------------------------------------------------------------ 内部
    def _now(self) -> float:
        return time.perf_counter()

    def _state(self) -> str:
        fn = self.state_fn
        if not callable(fn):
            return ""
        try:
            return str(fn() or "")
        except Exception:
            return ""

    def _emit_locked(self, ev: Dict[str, Any]) -> None:
        """必须在持锁时调用：分配 seq 并立刻入队，保证 seq 顺序 = 写盘顺序。"""
        self._seq += 1
        ev["seq"] = self._seq
        self._writer.put(ev)

    def _mk(self, t: float, key: str, action: str) -> Dict[str, Any]:
        return {"ts_ms": int(round((t - self._t0) * 1000.0)),
                "key": key, "action": action, "state": self._state()}

    # ------------------------------------------------------------------ KeySink 接口
    def key_down(self, key: str, vk_code: Optional[int] = None):
        k = str(key or "").lower()
        r = None
        now = self._now()
        with self._lock:
            if k:
                ev = self._mk(now, k, "down")
                if self._last_down is not None:
                    ev["gap_ms"] = int(round((now - self._last_down) * 1000.0))
                same = self._last_same.get(k)
                if same is not None:
                    ev["same_key_gap_ms"] = int(round((now - same) * 1000.0))
                if k in self._held:
                    ev["dup"] = True               # 已按下又按一次：不覆盖原始 down 时间
                else:
                    self._held[k] = now
                self._last_down = now
                self._last_same[k] = now
                self._emit_locked(ev)
        return self._driver.key_down(key, vk_code=vk_code)

    def key_up(self, key: str, vk_code: Optional[int] = None):
        k = str(key or "").lower()
        now = self._now()
        with self._lock:
            if k:
                down_at = self._held.pop(k, None)
                if down_at is None:
                    self._orphan_up += 1           # 没按下就抬起（如 release_all 之后再补 up）
                else:
                    ev = self._mk(now, k, "up")
                    ev["hold_ms"] = int(round((now - down_at) * 1000.0))
                    self._emit_locked(ev)
        return self._driver.key_up(key, vk_code=vk_code)

    def press_key(self, key: str, duration_ms: Optional[int] = None,
                  vk_code: Optional[int] = None):
        """点按：记录一对 down/up。

        `duration_ms=None` 的兼容：各驱动语义不同 —— 本地 Win32 会随机 45~75ms 且**阻塞**，
        Serial/Tcp 则是 60ms 的非阻塞到期释放。这里先转发（不带 duration，保持驱动默认），
        再按「实际阻塞时长」或「兜底 60ms」补一条合成 up，绝不因为 None 抛 TypeError。
        """
        k = str(key or "").lower()
        t_start = self._now()
        try:
            return self._driver.press_key(key)
        finally:
            held_ms = None
            if duration_ms is not None:
                try:
                    held_ms = float(duration_ms)
                except (TypeError, ValueError):
                    held_ms = None
            if held_ms is None:
                blocked_ms = (self._now() - t_start) * 1000.0
                held_ms = blocked_ms if blocked_ms >= 20.0 else self._default_press_ms
            t_up = t_start + held_ms / 1000.0
            with self._lock:
                if k:
                    down = self._mk(t_start, k, "down")
                    down["press"] = True
                    if self._last_down is not None:
                        down["gap_ms"] = int(round((t_start - self._last_down) * 1000.0))
                    same = self._last_same.get(k)
                    if same is not None:
                        down["same_key_gap_ms"] = int(round((t_start - same) * 1000.0))
                    self._emit_locked(down)
                    up = self._mk(t_up, k, "up")
                    up["hold_ms"] = int(round(held_ms))
                    up["press"] = True
                    self._emit_locked(up)
                    self._last_down = t_start
                    self._last_same[k] = t_start

    def release_all_keys(self):
        now = self._now()
        with self._lock:
            if self._held:                 # 空表不发 release_all（否则每个文件尾巴都多一条噪声）
                ev = self._mk(now, "", "release_all")
                ev["held_count"] = len(self._held)
                self._emit_locked(ev)
            for k, down_at in list(self._held.items()):
                up = self._mk(now, k, "up")
                up["hold_ms"] = int(round((now - down_at) * 1000.0))
                up["reason"] = "release_all"
                self._emit_locked(up)
            self._held.clear()
        return self._driver.release_all_keys()

    def release_tracked_keys(self):
        fn = getattr(self._driver, "release_tracked_keys", None)
        if callable(fn):
            self.release_all_keys()

    # ------------------------------------------------------------------ 透传 / 收尾
    def __getattr__(self, name: str):
        return getattr(self._driver, name)

    def close(self, *args, **kwargs):
        try:
            self.release_all_keys()
        except Exception:
            pass
        try:
            self._writer.close()
        finally:
            fn = getattr(self._driver, "close", None)
            if callable(fn):
                return fn()

    def stats(self) -> Dict[str, Any]:
        """透传驱动自身的 stats()（保持包装透明）；驱动没有就回退到审计统计。"""
        fn = getattr(self._driver, "stats", None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                return {}
        return self.audit_stats()

    def audit_stats(self) -> Dict[str, Any]:
        """审计自身统计：写盘/丢弃/写失败 + seq/持仓/孤儿 up。"""
        st = dict(self._writer.stats())
        with self._lock:
            st.update({"seq": self._seq, "held": sorted(self._held), "orphan_up": self._orphan_up})
        return st
