"""帧来源抽象：本地窗口抓帧 / 双机 TCP 远程帧 / USB HDMI 采集卡（UVC DirectShow）。

语义（与 AGENTS §5 一致）：
  - 视觉线程只取"最新一帧"，**永不因为网络或采集卡慢而阻塞控制线程**；
  - 慢消费者丢旧帧（只保留最新），并在统计里计 ``dropped``；
  - 断线自动重连，重连期间 ``read()`` 返回 ``None``，视觉线程沿用上一帧决策。

跨机提醒：共享内存（SHM）只在同一台机器内有效，两机之间必须走网络或采集卡。
"""

from __future__ import annotations

from collections import deque
import socket
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional, Tuple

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

    def clear(self) -> None:
        """清空当前帧引用（断线/无信号重连期间让 read() 返回 None，不丢累计计数）。"""
        with self._lock:
            self._frame = None
            self._recv_ts = 0.0


class FrameSource:
    """帧来源基类：子类实现 read() / close()。"""

    def read(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    @property
    def shm_active(self) -> bool:
        return False

    @property
    def keeps_capture_alive_on_pause(self) -> bool:
        """C-309：挂有共享内存供图（如 LocalKVM_Frame_v1）时，接管期间需继续供帧防 SHM_STALL。"""
        return bool(self.shm_active)

    def set_paused(self, paused: bool) -> None:
        """SKILL.md Phase 1/6：小游戏高优接管时暂停拉帧/解码（不关闭底层设备）。"""
        pass

    def is_paused(self) -> bool:
        return False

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
                 log: Callable[[str], None] = print, stale_sec: float = 1.0,
                 shm_writer: Any = None):
        self.host = str(host)
        self.port = int(port)
        self.token = str(token or "")
        self.connect_timeout = float(connect_timeout)
        self.reconnect_sec = float(reconnect_sec)
        self.stale_sec = float(stale_sec)
        self.log = log
        self._decode = decode or _default_decode
        self._shm_writer = shm_writer
        self._buf = LatestFrame()
        self._stop = threading.Event()
        self._paused_evt = threading.Event()
        self._resume_evt = threading.Event()
        self._resume_evt.set()
        self._frame_ts: Deque[float] = deque(maxlen=120)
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

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused_evt.set()
            self._resume_evt.clear()
            self._frame_ts.clear()
        else:
            self._paused_evt.clear()
            self._resume_evt.set()

    @property
    def shm_active(self) -> bool:
        w = self._shm_writer
        return w is not None and bool(getattr(w, "is_open", True))

    def is_paused(self) -> bool:
        return bool(self._paused_evt.is_set())

    def close(self) -> None:
        self._stop.set()
        self._resume_evt.set()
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

    def _calc_fps(self, now: float) -> float:
        if self._paused_evt.is_set():
            return 0.0
        cutoff = now - 1.0
        while self._frame_ts and self._frame_ts[0] < cutoff:
            self._frame_ts.popleft()
        return round(float(len(self._frame_ts)), 1)

    def stats(self) -> Dict[str, Any]:
        frame, ts, seq, dropped = self._buf.snapshot()
        now = time.monotonic()
        paused = bool(self._paused_evt.is_set())
        age = (now - ts) if ts else -1.0
        stale = False if paused else ((age > self.stale_sec) if ts else True)
        return {"frames": self.frames, "seq": seq, "dropped": dropped,
                "reconnects": self.reconnects, "decode_fail": self.decode_fail,
                "age_sec": round(age, 3) if age >= 0 else -1.0,
                "stale": stale, "stalled": stale, "paused": paused,
                "capture_fps": self._calc_fps(now),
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
                    if self._paused_evt.is_set():
                        continue          # 接管休眠：不断 socket，跳过解码与写槽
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
                    now_ts = time.monotonic()
                    self.frames += 1
                    self._frame_ts.append(now_ts)
                    self._buf.put(img, now_ts)
                    if self._shm_writer is not None:
                        try:
                            self._shm_writer.publish_bgr(img)
                        except Exception as exc:      # noqa: BLE001
                            self.last_error = f"shm: {exc}"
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


def parse_crop(crop: Any) -> Optional[Tuple[int, int, int, int]]:
    """把 ``None`` / ``""`` / ``"x,y,w,h"`` / ``[x,y,w,h]`` 规范成 ``(x, y, w, h)``。"""
    if crop is None:
        return None
    if isinstance(crop, str):
        s = crop.strip()
        if not s:
            return None
        parts = [p.strip() for p in s.replace("，", ",").split(",") if p.strip()]
    elif isinstance(crop, (list, tuple)):
        if len(crop) == 0:
            return None
        parts = list(crop)
    else:
        raise ValueError(f"非法 crop 类型：{type(crop).__name__}")
    if len(parts) != 4:
        raise ValueError(f"crop 必须为 4 个整数 x,y,w,h（收到 {crop!r}）")
    try:
        x, y, w, h = (int(float(v)) for v in parts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"crop 含非数值项：{crop!r}") from exc
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"crop 需满足 x>=0, y>=0, w>0, h>0（收到 {(x, y, w, h)}）")
    return (x, y, w, h)


def _apply_crop(frame: np.ndarray, crop: Optional[Tuple[int, int, int, int]]) -> Optional[np.ndarray]:
    """按 ``(x, y, w, h)`` 裁剪游戏客户区并保证返回连续 BGR 数组。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    if crop is None:
        return frame
    x, y, w, h = crop
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    x0 = max(0, min(fw, int(x)))
    y0 = max(0, min(fh, int(y)))
    x1 = max(x0, min(fw, int(x) + int(w)))
    y1 = max(y0, min(fh, int(y) + int(h)))
    if x1 <= x0 or y1 <= y0:
        return None
    return np.ascontiguousarray(frame[y0:y1, x0:x1])


def detect_game_client_rect(frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """C-306：首帧自动定位采集卡画面中的「冒险岛怀旧服」游戏客户区 ``(x, y, w, h)``。

    纯 OpenCV/NumPy 实现（零 Win32 API、零本地抓屏），免疫窗口位置移动、16:10 缩放黑边、
    彩色桌面壁纸与旁侧重叠窗口。识别失败（如锁屏/黑屏）返回 ``None``。

    核心不变特征：
      1. 底部 HUD 状态栏（左~中深灰条 + 右侧红/绿/蓝青 4 枚高饱和按钮按左→右顺序排列）；
      2. 客户区上方 Windows 白色标题栏底边（或全屏无标题栏时有效画面顶边）。
    """
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
        return None
    H, W = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if W < 640 or H < 400:
        return None
    try:
        import cv2
    except Exception:
        return None

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 匹配底部 HUD 特征色（排除紫/品红壁纸 H∈[130,168] 与纯白窗口）
    dark_bar = (s_ch <= 62) & (v_ch >= 38) & (v_ch <= 115)
    btn_red = ((h_ch <= 12) | (h_ch >= 168)) & (s_ch >= 140) & (v_ch >= 90)
    btn_green = (h_ch >= 30) & (h_ch <= 85) & (s_ch >= 110) & (v_ch >= 80)
    btn_blue = (h_ch >= 90) & (h_ch <= 122) & (s_ch >= 110) & (v_ch >= 80)
    btn_gold = (h_ch >= 12) & (h_ch <= 34) & (s_ch >= 80) & (v_ch >= 120)
    light_bar = (s_ch <= 35) & (v_ch >= 145) & (v_ch <= 230)
    hud_any = dark_bar | btn_red | btn_green | btn_blue | btn_gold | light_bar

    row_dark = dark_bar.sum(axis=1)
    row_r = btn_red.sum(axis=1)
    row_g = btn_green.sum(axis=1)
    row_b = btn_blue.sum(axis=1)
    cand_rows = np.where((row_dark >= 180) & (row_r >= 25) & (row_g >= 25) & (row_b >= 45))[0]
    if len(cand_rows) < 10:
        return None

    bands = []
    s0 = int(cand_rows[0])
    p0 = s0
    for r in cand_rows[1:]:
        r = int(r)
        if r - p0 > 3:
            bands.append((s0, p0))
            s0 = r
        p0 = r
    bands.append((s0, p0))

    best = None
    for by0, by1 in bands:
        bh = by1 - by0 + 1
        if bh < 12 or bh > 56:
            continue
        col_mask = (hud_any[by0:by1 + 1, :].mean(axis=0) > 0.35).astype(np.uint8)
        k = np.ones((1, 31), np.uint8)
        closed = cv2.morphologyEx(col_mask[None, :], cv2.MORPH_CLOSE, k)[0] > 0
        idx = np.where(closed)[0]
        if len(idx) == 0:
            continue
        segs = []
        xs0 = int(idx[0])
        xp0 = xs0
        for x in idx[1:]:
            x = int(x)
            if x - xp0 > 1:
                segs.append((xs0, xp0))
                xs0 = x
            xp0 = x
        segs.append((xs0, xp0))
        x0, x1 = max(segs, key=lambda ab: ab[1] - ab[0])
        w_est = x1 - x0 + 1
        if w_est < 650:
            continue
        # 右侧 [0.71w..1.00w] 必含按左→右排布的 红(商城) < 绿(拍卖) < 蓝青(菜单/快捷) 按钮
        rx0 = x0 + int(w_est * 0.71)
        xs_r = np.where(btn_red[by0:by1 + 1, rx0:x1 + 1].mean(axis=0) > 0.25)[0]
        xs_g = np.where(btn_green[by0:by1 + 1, rx0:x1 + 1].mean(axis=0) > 0.25)[0]
        xs_b = np.where(btn_blue[by0:by1 + 1, rx0:x1 + 1].mean(axis=0) > 0.25)[0]
        if len(xs_r) < 15 or len(xs_g) < 15 or len(xs_b) < 25:
            continue
        if not (float(xs_r.mean()) < float(xs_g.mean()) < float(xs_b.mean())):
            continue

        # 精修底边 y_bot
        y_bot = by1
        mid_x0 = x0 + int(w_est * 0.08)
        mid_x1 = x0 + int(w_est * 0.35)
        for y in range(by1, min(H - 1, by1 + 20)):
            rs = float(s_ch[y, mid_x0:mid_x1].mean())
            rv = float(v_ch[y, mid_x0:mid_x1].mean())
            if rs < 45.0 and 25.0 <= rv <= 155.0:
                y_bot = y
            else:
                break
        client_bot = y_bot + 1

        # 精修左右边界
        chat_y0 = max(0, by0 - 28)
        chat_y1 = max(chat_y0 + 1, by0 - 8)
        hud_left = x0
        for x in range(x0, max(-1, x0 - 18), -1):
            if float(s_ch[by0:client_bot, x].mean()) < 45.0 and 30.0 <= float(v_ch[by0:client_bot, x].mean()) <= 175.0:
                hud_left = x
            else:
                break
        hud_right = x1
        for x in range(x1, min(W, x1 + 18)):
            if (float(s_ch[chat_y0:chat_y1, x].mean()) < 75.0 and float(v_ch[chat_y0:chat_y1, x].mean()) >= 145.0) or \
               (float(s_ch[by0:client_bot, x].mean()) < 45.0 and 35.0 <= float(v_ch[by0:client_bot, x].mean()) <= 180.0):
                hud_right = x
            else:
                break

        w_cur = hud_right - hud_left + 1
        y_search_lo = max(0, client_bot - int(w_cur * 0.72) - 40)
        y_search_hi = max(y_search_lo + 1, client_bot - int(w_cur * 0.50) + 40)
        b_c, g_c, r_c = frame_bgr[:, :, 0], frame_bgr[:, :, 1], frame_bgr[:, :, 2]
        white = (b_c > 232) & (g_c > 232) & (r_c > 232)
        w_row = white[y_search_lo:y_search_hi, hud_left + 40:hud_right - 40].mean(axis=1) > 0.75
        w_ys = np.where(w_row)[0] + y_search_lo
        y_top = None
        if len(w_ys) >= 14:
            w_end = int(w_ys[-1])
            w_start = w_end
            for y in reversed(w_ys[:-1]):
                if w_start - int(y) <= 2:
                    w_start = int(y)
                else:
                    break
            y_top = w_end + 1
            tb_mid = (w_start + w_end) // 2
            for rx in range(min(W - 1, hud_right + 10), max(hud_left + 100, hud_right - 15), -1):
                if white[tb_mid, rx]:
                    hud_right = rx
                    break
        else:
            non_blk_y = np.where(frame_bgr[:, hud_left + 40:hud_right - 40].max(axis=(1, 2)) > 12)[0]
            if len(non_blk_y) > 0:
                y_top = int(non_blk_y[0])
        if y_top is None or client_bot - y_top < 400:
            continue
        score = int(min(len(xs_r), len(xs_g), len(xs_b))) * bh
        cand = (score, (int(hud_left), int(y_top), int(hud_right - hud_left + 1), int(client_bot - y_top)))
        if best is None or cand[0] > best[0]:
            best = cand
    return best[1] if best else None


def parse_output_size(size: Any) -> Optional[Tuple[int, int]]:
    """解析 UVC 裁后目标输出尺寸 ``(w, h)``（用于 16:10/非 1:1 缩放采集还原到标准客户区 1366x768）。"""
    if size is None:
        return None
    if isinstance(size, str):
        s = size.strip().lower().replace("×", "x").replace("*", "x").replace("，", ",").replace(",", "x")
        if not s or s in ("none", "null", "off", "0"):
            return None
        parts = [p.strip() for p in s.split("x") if p.strip()]
    elif isinstance(size, (list, tuple)):
        if len(size) == 0:
            return None
        parts = list(size)
    else:
        raise ValueError(f"非法 output_size 类型：{type(size).__name__}")
    if len(parts) != 2:
        raise ValueError(f"output_size 必须为 WxH（收到 {size!r}）")
    try:
        w, h = int(float(parts[0])), int(float(parts[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"output_size 含非数值项：{size!r}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"output_size 宽高必须大于 0（收到 {(w, h)}）")
    return (w, h)


class UvcFrameSource(FrameSource):
    """USB HDMI 采集卡帧源（Route 1：``cv2.VideoCapture(device_index, cv2.CAP_DSHOW)``）。

    设计要点（SKILL.md Step 1 & AGENTS §5）：
      - 独立守护线程持续拉帧，写入 ``LatestFrame``（慢消费者丢旧留新）；
      - ``read()`` 永不阻塞视觉/控制线程；
      - 入口显式调用 ``cv2.setNumThreads(1)`` 防止 OpenCV 线程池与 ONNX Runtime 抢核；
      - 断线/无信号自动释放设备并重连，重连期间清空最新帧使 ``read()`` 返回 ``None``；
      - 支持 ``crop=(x, y, w, h)`` 裁剪客户区，严禁任何本地抓屏 API。
    """

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 60,
        fourcc: str = "MJPG",
        crop: Any = None,
        output_size: Any = None,
        auto_crop: bool = False,
        buffersize: int = 1,
        backend: Optional[int] = None,
        reconnect_sec: float = 1.0,
        stale_sec: float = 1.0,
        fail_reconnect_threshold: int = 3,
        open_fn: Optional[Callable[[int, int], Any]] = None,
        shm_writer: Any = None,
        log: Callable[[str], None] = print,
    ):
        self.device_index = int(device_index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = str(fourcc or "").strip().upper()
        self.crop: Optional[Tuple[int, int, int, int]] = parse_crop(crop)
        self.output_size: Optional[Tuple[int, int]] = parse_output_size(output_size)
        self.auto_crop: bool = bool(auto_crop)
        self._auto_crop_done: bool = not self.auto_crop
        self._auto_crop_attempts: int = 0
        self._auto_crop_rect: Optional[Tuple[int, int, int, int]] = None
        self.buffersize = max(0, int(buffersize))
        self.backend = backend
        self.reconnect_sec = max(0.05, float(reconnect_sec))
        self.stale_sec = max(0.05, float(stale_sec))
        self.fail_reconnect_threshold = max(1, int(fail_reconnect_threshold))
        self._open_fn = open_fn
        self._shm_writer = shm_writer
        self.log = log

        self._buf = LatestFrame()
        self._stop = threading.Event()
        self._paused_evt = threading.Event()
        self._resume_evt = threading.Event()
        self._resume_evt.set()
        self._frame_ts: Deque[float] = deque(maxlen=120)
        self._thread: Optional[threading.Thread] = None
        self._cap_lock = threading.Lock()
        self._cap: Any = None
        self._connected = False

        self.reconnects = 0
        self.frames = 0
        self.last_error = ""

    # -------- 生命周期 --------
    def start(self) -> "UvcFrameSource":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="uvc-frame", daemon=True)
            self._thread.start()
        return self

    def set_paused(self, paused: bool) -> None:
        """SKILL.md Phase 1/6：暂停轮询采集卡，不关闭设备，stalled=False 且 capture_fps=0.0。"""
        if paused:
            self._paused_evt.set()
            self._resume_evt.clear()
            self._frame_ts.clear()
        else:
            self._paused_evt.clear()
            self._resume_evt.set()

    @property
    def shm_active(self) -> bool:
        w = self._shm_writer
        return w is not None and bool(getattr(w, "is_open", True))

    def is_paused(self) -> bool:
        return bool(self._paused_evt.is_set())

    def _release_cap(self, cap: Any = None) -> None:
        with self._cap_lock:
            target = cap if cap is not None else self._cap
            if target is None:
                return
            if self._cap is target:
                self._cap = None
        try:
            target.release()
        except Exception:
            pass

    def close(self) -> None:
        self._stop.set()
        self._resume_evt.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        # 若后台线程在阻塞读中未能及时退出，兜底释放底层采集句柄
        self._release_cap()
        self._connected = False

    # -------- 消费端 --------
    def read(self) -> Optional[np.ndarray]:
        """非阻塞：返回最新一帧（断线重连期间返回 None）。"""
        return self._buf.get()

    def read_wait(self, timeout: float = 5.0) -> Optional[np.ndarray]:
        """阻塞等待首帧或超时（仅用于启动首帧校验，控制线程不得调用）。"""
        end = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < end:
            f = self._buf.get()
            if f is not None:
                return f
            if self._stop.is_set():
                return None
            time.sleep(0.01)
        return self._buf.get()

    def _calc_fps(self, now: float) -> float:
        if self._paused_evt.is_set():
            return 0.0
        cutoff = now - 1.0
        while self._frame_ts and self._frame_ts[0] < cutoff:
            self._frame_ts.popleft()
        return round(float(len(self._frame_ts)), 1)

    def stats(self) -> Dict[str, Any]:
        frame, ts, seq, dropped = self._buf.snapshot()
        now = time.monotonic()
        paused = bool(self._paused_evt.is_set())
        age = (now - ts) if ts else -1.0
        stale = False if paused else ((age > self.stale_sec) if ts else True)
        return {
            "frames": self.frames,
            "seq": seq,
            "dropped": dropped,
            "reconnects": self.reconnects,
            "age_sec": round(age, 3) if age >= 0 else -1.0,
            "stale": stale,
            "stalled": stale,
            "paused": paused,
            "capture_fps": self._calc_fps(now),
            "has_frame": frame is not None,
            "connected": bool(self._connected),
            "last_error": self.last_error,
            "device_index": self.device_index,
            "crop": self.crop,
            "output_size": self.output_size,
            "auto_crop": self.auto_crop,
            "auto_crop_detected": self._auto_crop_rect,
            "size": (int(frame.shape[1]), int(frame.shape[0]))
            if frame is not None else None,
        }

    # -------- 采集线程 --------
    def _open_capture(self) -> Any:
        import cv2
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        backend = cv2.CAP_DSHOW if self.backend is None else int(self.backend)
        if self._open_fn is not None:
            cap = self._open_fn(self.device_index, backend)
        else:
            cap = cv2.VideoCapture(self.device_index, backend)
        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            raise RuntimeError(f"无法打开采集卡 device={self.device_index} backend={backend}")
        # DirectShow 下先设 FOURCC（如 MJPG）再设宽高/帧率，确保高带宽模式生效
        try:
            if self.fourcc and len(self.fourcc) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            if self.width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
            if self.height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
            if self.fps > 0:
                cap.set(cv2.CAP_PROP_FPS, float(self.fps))
            if self.buffersize > 0 and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, int(self.buffersize))
        except Exception as exc:      # noqa: BLE001
            self.last_error = f"prop: {exc}"
        return cap

    def _run(self) -> None:
        had_session = False
        while not self._stop.is_set():
            try:
                cap = self._open_capture()
            except Exception as exc:      # noqa: BLE001
                self.last_error = f"open: {exc}"
                self._connected = False
                self._buf.clear()
                if not self._stop.is_set():
                    self.reconnects += 1
                    self._stop.wait(self.reconnect_sec)
                continue
            with self._cap_lock:
                self._cap = cap
            self._connected = True
            if had_session or self.reconnects:
                self.log(f"[帧源] 采集卡已重连 device={self.device_index}")
            had_session = True
            consec_fail = 0
            try:
                while not self._stop.is_set():
                    if self._paused_evt.is_set():
                        # SKILL.md Phase 1/6：接管休眠时停止轮询但不释放设备句柄
                        self._resume_evt.wait(0.05)
                        continue
                    if not cap.isOpened():
                        self.last_error = "device closed"
                        break
                    ok, img = cap.read()
                    if not ok or img is None or getattr(img, "size", 0) == 0:
                        consec_fail += 1
                        self.last_error = "read failed / no signal"
                        if consec_fail >= self.fail_reconnect_threshold:
                            break
                        self._stop.wait(0.01)
                        continue
                    consec_fail = 0
                    if self.auto_crop and not self._auto_crop_done:
                        self._auto_crop_attempts += 1
                        det = detect_game_client_rect(img)
                        if det is not None:
                            self.crop = det
                            self._auto_crop_rect = det
                            self._auto_crop_done = True
                            self.log(f"[帧源] 首帧自动定位游戏框 crop={det}"
                                     + (f" → 还原 {self.output_size[0]}x{self.output_size[1]}"
                                        if self.output_size else ""))
                        elif self._auto_crop_attempts >= 5:
                            self._auto_crop_done = True
                            self.log(f"[帧源] 首帧自动找游戏框未命中（尝试 {self._auto_crop_attempts} 帧），"
                                     f"回退 crop={self.crop}")
                    if self.crop is not None:
                        img = _apply_crop(img, self.crop)
                        if img is None:
                            self.last_error = f"crop {self.crop} out of frame bounds"
                            continue
                    if self.output_size is not None:
                        tw, th = self.output_size
                        if int(img.shape[1]) != tw or int(img.shape[0]) != th:
                            import cv2
                            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)
                    now_ts = time.monotonic()
                    self.frames += 1
                    self._frame_ts.append(now_ts)
                    self._buf.put(img, now_ts)
                    if self._shm_writer is not None:
                        try:
                            self._shm_writer.publish_bgr(img)
                        except Exception as exc:      # noqa: BLE001
                            self.last_error = f"shm: {exc}"
            except Exception as exc:      # noqa: BLE001
                self.last_error = f"read: {exc}"
            finally:
                self._connected = False
                if not self._stop.is_set():
                    # 断线重连期间清空槽位，确保 read() 返回 None
                    self._buf.clear()
                self._release_cap(cap)
            if not self._stop.is_set():
                self.reconnects += 1
                self._stop.wait(self.reconnect_sec)


class RemoteScreenCapture:
    """把任意 ``FrameSource``（``TcpFrameSource`` / ``UvcFrameSource``）伪装成 ``ScreenCapture`` 的最小适配器。

    只实现主链路实际用到的面（``capture_frame`` / ``release`` / ``frame_seq`` /
    ``capture_visible_client`` / ``rebind_window`` / ``set_timing_callback`` /
    ``set_foreground_login_capture``），让 VisionWorker / RopeClimber 不必区分本地与远程/采集卡。
    """

    def __init__(self, source: FrameSource, log: Callable[[str], None] = print):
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

    @property
    def shm_active(self) -> bool:
        return bool(getattr(self.source, "shm_active", False))

    @property
    def keeps_capture_alive_on_pause(self) -> bool:
        """C-309：挂有共享内存供图（如 LocalKVM_Frame_v1）时，接管期间需继续供帧防 SHM_STALL。"""
        return bool(self.shm_active)

    def set_paused(self, paused: bool) -> None:
        fn = getattr(self.source, "set_paused", None)
        if callable(fn):
            fn(bool(paused))

    def is_paused(self) -> bool:
        fn = getattr(self.source, "is_paused", None)
        return bool(fn()) if callable(fn) else False

    def release(self) -> None:
        self.source.close()
