"""键鼠输出抽象：本地驱动 / 双机 TCP HID 网关。

设计要点（对应 AGENTS §5「控制线程永不等待」）：
  - ``TcpHidSink`` 的五个方法全部**立即返回**：按键只是入队，由一个发送线程写 socket；
    ``press_key`` 的"按住时长"由队列里的到期时间实现，控制线程不会被网络来回时间拖慢。
  - 断线/重连后**先发 RELEASE_ALL**：网络丢包最危险的后果是键卡在按下状态，
    宁可漏一次移动也不能让角色一直朝一个方向跑。
  - 积压超时（默认 1.0s）→ 丢弃陈旧指令 + RELEASE_ALL：过期方向键比不按更糟。
  - 断线期间``release_all_keys()`` 仍会记下"待释放"，重连成功后立即补发。

游戏机端零业务逻辑：本机只发"逻辑键名 + 按下/松开"，扫描码与注入方式由游戏机 agent 决定。
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.net import protocol as P


class KeySink:
    """键鼠输出基类，接口刻意与 ``InputDriver`` 对齐（可互换传入 ControlWorker）。"""

    input_mode = "unknown"

    def key_down(self, key: str, vk_code: Optional[int] = None): raise NotImplementedError
    def key_up(self, key: str, vk_code: Optional[int] = None): raise NotImplementedError
    def press_key(self, key: str, duration_ms: Optional[int] = None,
                  vk_code: Optional[int] = None): raise NotImplementedError

    def click_client(self, x: int, y: int) -> bool:
        return False

    def mouse_move(self, dx: int, dy: int) -> None:
        """相对鼠标位移（串口 HID 对应 `MM <dx> <dy>`）。"""
        pass

    def mouse_button(self, button: str, down: bool) -> None:
        """鼠标按键按下/松开（串口 HID 对应 `MB`/`MU <button>`）。"""
        pass

    def release_tracked_keys(self) -> None:
        self.release_all_keys()

    def release_all_keys(self) -> None:
        pass

    def set_mode(self, mode: str) -> None:
        pass

    def close(self) -> None:
        pass

    def stats(self) -> Dict[str, Any]:
        return {}

    # -------- SKILL.md Phase 1/2：子帧横向点按脉冲（喂给 1D Kalman）--------
    def _ensure_tap_state(self) -> None:
        if not hasattr(self, "_tap_lock"):
            self._tap_lock = threading.Lock()
            self._tap_impulse_sec = 0.0

    def record_tap_impulse(self, key: str, duration_ms: float) -> None:
        """记录横向短点按（≤250ms）的有符号时长（右正左负）。"""
        k = str(key or "").strip().lower()
        if k not in ("left", "right"):
            return
        try:
            ms = float(duration_ms)
        except (TypeError, ValueError):
            return
        if ms <= 0.0 or ms > 250.0:
            return
        self._ensure_tap_state()
        sign = 1.0 if k == "right" else -1.0
        with self._tap_lock:
            self._tap_impulse_sec += sign * (ms / 1000.0)

    def consume_tap_impulse(self, walk_speed_px_s: float = 125.0) -> float:
        """原子取出并清零累计横向点按脉冲（返回像素位移 dx_px）。"""
        self._ensure_tap_state()
        with self._tap_lock:
            sec = float(self._tap_impulse_sec)
            self._tap_impulse_sec = 0.0
        return sec * float(walk_speed_px_s)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LocalKeySink(KeySink):
    """本地驱动（SendInput / PostMessage / Interception）的薄包装，行为完全沿用旧路径。"""

    def __init__(self, driver: Any):
        self._d = driver
        self.input_mode = str(getattr(driver, "input_mode", "unknown") or "unknown")

    def key_down(self, key, vk_code=None):
        return self._d.key_down(key, vk_code=vk_code)

    def key_up(self, key, vk_code=None):
        return self._d.key_up(key, vk_code=vk_code)

    def press_key(self, key, duration_ms=None, vk_code=None):
        return self._d.press_key(key, duration_ms=duration_ms, vk_code=vk_code)

    def click_client(self, x, y):
        fn = getattr(self._d, "click_client", None)
        return bool(fn(x, y)) if fn else False

    def release_tracked_keys(self):
        fn = getattr(self._d, "release_tracked_keys", None)
        if fn:
            fn()
        else:
            self._d.release_all_keys()

    def release_all_keys(self):
        return self._d.release_all_keys()

    def set_mode(self, mode):
        fn = getattr(self._d, "set_mode", None)
        if fn:
            fn(mode)
            self.input_mode = str(mode)

    def close(self):
        try:
            self._d.release_all_keys()
        except Exception:
            pass


class TcpHidSink(KeySink):
    """把按键事件转发给游戏机 agent 的 HID 网关。"""

    def __init__(self, host: str, port: int, token: str = "",
                 connect_timeout: float = 2.0, reconnect_sec: float = 0.5,
                 max_backlog_sec: float = 1.0, queue_max: int = 512,
                 log: Callable[[str], None] = print):
        self.host = str(host)
        self.port = int(port)
        self.token = str(token or "")
        self.connect_timeout = float(connect_timeout)
        self.reconnect_sec = float(reconnect_sec)
        self.max_backlog_sec = float(max_backlog_sec)
        self.queue_max = int(queue_max)
        self.log = log
        self.input_mode = "tcp"
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: List[tuple] = []          # [(due_monotonic, bytes)]
        self._stop = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._held: set = set()
        self._need_release = False
        self.connected = False
        self.sent = 0
        self.dropped = 0
        self.reconnects = 0
        self.last_error = ""

    # -------- 生命周期 --------
    def start(self) -> "TcpHidSink":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="tcp-hid", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        # 先排一个"全松"，再给发送线程 300ms 冲出去，最后才断
        try:
            self._enqueue(P.pack_cmd(P.OP_RELEASE_ALL, key="*", dur_ms=0), due=0.0)
        except Exception:
            pass
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            with self._lock:
                if not self._q:
                    break
            time.sleep(0.01)
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except OSError:
                pass
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)

    # -------- 入队 --------
    def _enqueue(self, packet: bytes, due: float = 0.0) -> None:
        now = time.monotonic()
        with self._cv:
            # 积压超时：丢弃陈旧指令并请求全松（绝不把过期方向键发出去）
            if self._q:
                oldest = self._q[0][0]
                if now - oldest > self.max_backlog_sec or len(self._q) >= self.queue_max:
                    self.dropped += len(self._q)
                    self._q.clear()
                    self._held.clear()
                    self._need_release = True
            self._q.append((now + max(0.0, due), bytes(packet)))
            self._cv.notify()

    def key_down(self, key: str, vk_code: Optional[int] = None):
        k = str(key or "").lower()
        if not k:
            return
        with self._lock:
            self._held.add(k)
        self._enqueue(P.pack_cmd(P.OP_KEY_DOWN, k))

    def key_up(self, key: str, vk_code: Optional[int] = None):
        k = str(key or "").lower()
        if not k:
            return
        with self._lock:
            self._held.discard(k)
        self._enqueue(P.pack_cmd(P.OP_KEY_UP, k))

    def press_key(self, key: str, duration_ms: Optional[int] = None,
                  vk_code: Optional[int] = None):
        """非阻塞：按下立即发，松开按 duration 到期发。"""
        k = str(key or "").lower()
        if not k:
            return
        ms = 60 if duration_ms is None else max(0, int(duration_ms))
        self.record_tap_impulse(k, ms)
        self._enqueue(P.pack_cmd(P.OP_KEY_DOWN, k))
        self._enqueue(P.pack_cmd(P.OP_KEY_UP, k), due=ms / 1000.0)

    def click_client(self, x: int, y: int) -> bool:
        self._enqueue(P.pack_cmd(P.OP_CLICK, "", 0, int(x), int(y)))
        return True

    def release_all_keys(self) -> None:
        with self._lock:
            self._held.clear()
            self._need_release = True
        self._enqueue(P.pack_cmd(P.OP_RELEASE_ALL, key="*"))

    def release_tracked_keys(self) -> None:
        self.release_all_keys()

    def set_mode(self, mode: str) -> None:
        m = str(mode or "").strip().lower()
        if not m:
            return
        self.input_mode = m
        self._enqueue(P.pack_cmd(P.OP_SET_MODE, m))

    # -------- 统计 --------
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            qlen = len(self._q)
            held = sorted(self._held)
        return {"connected": self.connected, "sent": self.sent, "queued": qlen,
                "dropped": self.dropped, "reconnects": self.reconnects,
                "held": held, "last_error": self.last_error, "input_mode": self.input_mode}

    # -------- 发送线程 --------
    def _connect(self) -> Optional[socket.socket]:
        s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        s.settimeout(self.connect_timeout)
        s.sendall(P.pack_hello(self.token))
        kind, payload = P.read_packet(s)
        if kind != P.MSG_ACK or not P.unpack_ack(payload)[0]:
            note = P.unpack_ack(payload)[1] if kind == P.MSG_ACK else "handshake"
            raise ConnectionError(f"握手被拒：{note}")
        s.settimeout(2.0)
        return s

    def _run(self) -> None:
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                try:
                    sock = self._connect()
                except Exception as exc:      # noqa: BLE001
                    self.last_error = f"connect: {exc}"
                    self.connected = False
                    self._stop.wait(self.reconnect_sec)
                    continue
                self._sock = sock
                self.connected = True
                if self.reconnects:
                    self.log(f"[HID] 已重连 {self.host}:{self.port}")
                # 重连先全松：丢包可能导致游戏机侧还按着某个键
                self._need_release = True

            if self._need_release:
                self._need_release = False
                try:
                    sock.sendall(P.pack_cmd(P.OP_RELEASE_ALL, key="*"))
                    self.sent += 1
                except OSError as exc:
                    self.last_error = f"release_all: {exc}"
                    self._close_sock(sock)
                    self.reconnects += 1
                    continue

            with self._cv:
                if not self._q:
                    self._cv.wait(timeout=0.2)
                    continue
                due, pkt = self._q[0]
                wait = due - time.monotonic()
                if wait > 0:
                    self._cv.wait(timeout=min(wait, 0.2))
                    continue
                self._q.pop(0)
            try:
                sock.sendall(pkt)
                self.sent += 1
            except OSError as exc:
                self.last_error = f"send: {exc}"
                with self._lock:
                    self._q.insert(0, (due, pkt))   # 保留这条，重连后重发
                self._close_sock(sock)
                self.reconnects += 1

    def _close_sock(self, sock: socket.socket) -> None:
        if self._sock is sock:
            self._sock = None
        self.connected = False
        try:
            sock.close()
        except OSError:
            pass
        self._stop.wait(self.reconnect_sec)
