"""帧来源抽象：本地窗口抓帧 / 双机 TCP 远程帧。

语义（与 AGENTS §5 一致）：
  - 视觉线程只取"最新一帧"，**永不因为网络慢而阻塞控制线程**；
  - 慢消费者丢旧帧（只保留最新），并在统计里计 ``dropped``；
  - 断线自动重连，重连期间 ``read()`` 返回 ``None``，视觉线程沿用上一帧决策。

跨机提醒：共享内存（SHM）只在同一台机器内有效，两机之间必须走网络或采集卡。
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from src.net import protocol as P


class LatestFrame:
    """只保留最新一帧的线程安全槽位（生产者覆盖，消费者无锁读取引用）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._recv_ts = 0.0
        self._seq = 0
        self._dropped = 0

    def put(self, frame: np.ndarray, ts: float) -> None:
        with self._lock:
            if self._frame is not None:
                self._dropped += 1
            self._frame = frame
            self._recv_ts = ts
            self._seq += 1

    def get(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame

    def snapshot(self):
        with self._lock:
            return self._frame, self._recv_ts, self._seq, self._dropped


class FrameSource:
    """帧来源基类：子类实现 read() / close()。"""

    def read(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def stats(self) -> Dict[str, Any]:
        return {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TcpFrameSource(FrameSource):
    """从游戏机拉帧（长度前缀 + JPEG，契约见 ``src.net.protocol``）。

    参数
    ----
    host/port : 游戏机地址
    token     : 握手口令（与游戏机 agent 的 ``--token`` 一致）
    decode    : ``bytes -> BGR ndarray`` 解码器，默认 cv2.imdecode；
                单测注入假解码器即可脱离 OpenCV。
    stale_sec : 超过该时长没有新帧就在 ``stats()["stale"]`` 里标 True。
    """

    def __init__(self, host: str, port: int, token: str = "",
                 connect_timeout: float = 2.0, reconnect_sec: float = 1.0,
                 decode: Optional[Callable[[Dict[str, Any]], Optional[np.ndarray]]] = None,
                 log: Callable[[str], None] = print, stale_sec: float = 1.0):
        self.host = str(host)
        self.port = int(port)
        self.token = str(token or "")
        self.connect_timeout = float(connect_timeout)
        self.reconnect_sec = float(reconnect_sec)
        self.stale_sec = float(stale_sec)
        self.log = log
        self._decode = decode or _default_decode
        self._buf = LatestFrame()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None
        self.reconnects = 0
        self.decode_fail = 0
        self.frames = 0
        self.last_error = ""

    # -------- 生命周期 --------
    def start(self) -> "TcpFrameSource":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="tcp-frame", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)

    # -------- 消费端 --------
    def read(self) -> Optional[np.ndarray]:
        """非阻塞：返回最新帧（可能为 None）。"""
        return self._buf.get()

    def read_wait(self, timeout: float = 5.0) -> Optional[np.ndarray]:
        """阻塞到有帧或超时（只给启动首帧/自检用，控制线程不得调用）。"""
        end = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < end:
            f = self._buf.get()
            if f is not None:
                return f
            if self._stop.is_set():
                return None
            time.sleep(0.01)
        return self._buf.get()

    def stats(self) -> Dict[str, Any]:
        frame, ts, seq, dropped = self._buf.snapshot()
        now = time.monotonic()
        age = (now - ts) if ts else -1.0
        return {"frames": self.frames, "seq": seq, "dropped": dropped,
                "reconnects": self.reconnects, "decode_fail": self.decode_fail,
                "age_sec": round(age, 3) if age >= 0 else -1.0,
                "stale": (age > self.stale_sec) if ts else True,
                "has_frame": frame is not None, "last_error": self.last_error,
                "size": (int(frame.shape[1]), int(frame.shape[0]))
                if frame is not None else None}

    # -------- 读取线程 --------
    def _connect(self) -> Optional[socket.socket]:
        s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        s.settimeout(self.connect_timeout)
        s.sendall(P.pack_hello(self.token))
        kind, payload = P.read_packet(s)
        if kind != P.MSG_ACK or not P.unpack_ack(payload)[0]:
            note = P.unpack_ack(payload)[1] if kind == P.MSG_ACK else "handshake"
            raise ConnectionError(f"握手被拒：{note}")
        s.settimeout(None)      # 之后按包边界阻塞读；stop 用 shutdown 打断
        return s

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = self._connect()
            except Exception as exc:      # noqa: BLE001
                self.last_error = f"connect: {exc}"
                self._stop.wait(self.reconnect_sec)
                continue
            self._sock = sock
            if self.reconnects:
                self.log(f"[帧源] 已重连 {self.host}:{self.port}")
            try:
                while not self._stop.is_set():
                    pkt = P.read_packet(sock)
                    if pkt is None:
                        self.last_error = "peer closed / bad packet"
                        break
                    kind, payload = pkt
                    if kind != P.MSG_FRAME:
                        continue          # ACK/BYE 之类忽略
                    try:
                        info = P.unpack_frame(payload)
                        img = self._decode(info)
                    except Exception as exc:      # noqa: BLE001
                        self.decode_fail += 1
                        self.last_error = f"decode: {exc}"
                        continue
                    if img is None:
                        self.decode_fail += 1
                        continue
                    self.frames += 1
                    self._buf.put(img, time.monotonic())
            except Exception as exc:      # noqa: BLE001
                self.last_error = f"read: {exc}"
            finally:
                if self._sock is sock:
                    self._sock = None
                try:
                    sock.close()
                except OSError:
                    pass
            if not self._stop.is_set():
                self.reconnects += 1
                self._stop.wait(self.reconnect_sec)


def _default_decode(info: Dict[str, Any]) -> Optional[np.ndarray]:
    """默认解码：JPEG/PNG 走 cv2.imdecode；BGRA 按包头宽高 reshape（主机没装编码器时的兜底）。"""
    data, fmt = info["data"], info["fmt"]
    if fmt == P.FMT_BGRA:
        w, h = int(info["width"]), int(info["height"])
        if len(data) < w * h * 4:
            return None
        arr = np.frombuffer(data[:w * h * 4], dtype=np.uint8).reshape(h, w, 4)
        return np.ascontiguousarray(arr[:, :, :3])
    import cv2
    buf = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


class RemoteScreenCapture:
    """把 ``TcpFrameSource`` 伪装成 ``ScreenCapture`` 的最小适配器。

    只实现主链路实际用到的面（``capture_frame`` / ``release`` / ``frame_seq`` /
    ``capture_visible_client`` / ``rebind_window`` / ``set_timing_callback`` /
    ``set_foreground_login_capture``），让 VisionWorker / RopeClimber 不必区分本地与远程。
    """

    def __init__(self, source: TcpFrameSource, log: Callable[[str], None] = print):
        self.source = source
        self.log = log
        self.frame_seq = 0
        self.use_async_thread = True
        self._timing_cb = None

    def capture_frame(self, roi_box=None, copy: bool = True, include_overlay: bool = True):
        f = self.source.read()
        if f is None:
            return None
        self.frame_seq += 1
        if roi_box:
            x, y, w, h = [int(v) for v in roi_box]
            f = f[max(0, y):y + h, max(0, x):x + w]
        return f.copy() if copy else f

    def capture_visible_client(self):
        return None

    def set_timing_callback(self, cb):
        self._timing_cb = cb

    def set_foreground_login_capture(self, enabled: bool):
        return None

    def rebind_window(self, hwnd: int) -> bool:
        return True

    def release(self) -> None:
        self.source.close()
