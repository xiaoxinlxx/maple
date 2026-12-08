"""serial_hid.py —— 串口透传的硬件 HID 桥（ESP32-S3，`firmware/esp32s3_hid/`）。

拓扑（与 `TcpHidSink` 并列，二者互斥）：

    [控制机 run_grind] --USB-UART(CH343, COMx)--> [ESP32-S3] --USB OTG HID--> [游戏机]

为什么不用 pyserial：
  * 项目 venv 里没有 pyserial，PyPI / 清华镜像在本机都被 TLS 拦截（实测
    `SSL: UNEXPECTED_EOF_WHILE_READING`），装不上；
  * 本模块只用 `kernel32` 的串口 API（`CreateFileW` / `SetCommState` /
    `WriteFile`），**不涉及任何 Win32 合成输入**（没有 SendInput / PostMessage /
    SetCursorPos / keybd_event），因此仍然满足 `tools/scan_boundaries.py` 的
    双机边界（A/B/C 三类检查）。
  * 依赖为零：不新增第三方包（AGENTS §3.7 改动最小化）。

线程模型（对齐 `TcpHidSink`，AGENTS §5「控制线程永不等待」）：
  * `key_down/key_up/press_key/click_client` 只入队，**立即返回**；
  * 单写线程串行化所有帧（键盘/鼠标/心跳不交错，帧不会被撕裂）；
  * 心跳线程并入写线程：队列空且距上次心跳 ≥ `heartbeat_sec` 就补一条 `HB`，
    让固件的 1500ms 看门狗永不误触发；
  * 断线/写入失败/积压超限 → 先 `RA`（RELEASE_ALL）再继续，绝不把方向键留在
    按下状态（那会让角色一直撞墙）。

协议（行文本，`\\n` 结尾，详见 `firmware/esp32s3_hid/README.md`）：
    HB / KD <key> / KU <key> / KP <key> / RA / MM <dx> <dy> / MX <x> <y>
    MB <left|right|middle> / MU <...> / MW <n> / ST / ID / BAUD <n>
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.net.hid_sink import KeySink

# ---------------------------------------------------------------------------
#  Win32 串口（最小实现，仅本文件使用）
# ---------------------------------------------------------------------------
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x80
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
MAXDWORD = 0xFFFFFFFF

try:                                     # 非 Windows 平台只用于离线单测
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
except Exception:                        # pragma: no cover - 仅开发机为 Windows
    _kernel32 = None


class _DCB(ctypes.Structure):
    """winbase.h 的 DCB（位域按 LSB→MSB 展开成一个 DWORD）。"""

    _fields_ = [
        ("DCBlength", wintypes.DWORD),
        ("BaudRate", wintypes.DWORD),
        ("fFlags", wintypes.DWORD),
        ("wReserved", wintypes.WORD),
        ("XonLim", wintypes.WORD),
        ("XoffLim", wintypes.WORD),
        ("ByteSize", wintypes.BYTE),
        ("Parity", wintypes.BYTE),
        ("StopBits", wintypes.BYTE),
        ("XonChar", ctypes.c_char),
        ("XoffChar", ctypes.c_char),
        ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char),
        ("EvtChar", ctypes.c_char),
        ("wReserved1", wintypes.WORD),
    ]


class _COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wintypes.DWORD),
        ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD),
        ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
        ("WriteTotalTimeoutConstant", wintypes.DWORD),
    ]


class SerialError(RuntimeError):
    """串口打开/读写出错（带 Win32 错误码，便于区分"被占用"和"没插线"）。"""


# DCB 位域：只置 fBinary=1；DTR / RTS 一律 **disable（保持释放状态）**。
# 这条很关键：ESP32-S3 开发板普遍用"两管自动复位"电路（RTS→EN、DTR→IO0），
# 打开串口时若把 DTR/RTS 拉成 asserted，芯片会被按在复位或下载模式里 ——
# 表现就是"固件明明烧进去了，却一插上就没反应"。esptool 只在烧录瞬间动这两根线。
_F_FLAGS = (1 << 0)


class SerialTransport:
    """真正碰硬件的串口；单测里用 `FakeTransport` 替换同名接口。"""

    def __init__(self, port: str = "COM3", baud: int = 921600, read_timeout_ms: int = 0):
        self.port = str(port)
        self.baud = int(baud)
        self.read_timeout_ms = int(read_timeout_ms)
        self._h = None
        self.written = 0
        self.read_bytes_total = 0

    # ---- 生命周期 ----
    def open(self) -> "SerialTransport":
        if _kernel32 is None:
            raise SerialError("当前平台没有 kernel32（只能在 Windows 上打开串口）")
        path = "\\\\.\\" + self.port if not self.port.startswith("\\\\.\\") else self.port
        h = _kernel32.CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, None,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
        if h is None or h == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            raise SerialError(f"打开 {self.port} 失败（Win32 {err}）："
                              f"检查是否被串口助手/监视器占用，或换 COM 号")
        self._h = h
        try:
            self._configure()
        except Exception:
            self.close()
            raise
        return self

    def _configure(self) -> None:
        dcb = _DCB()
        dcb.DCBlength = ctypes.sizeof(_DCB)
        if not _kernel32.GetCommState(self._h, ctypes.byref(dcb)):
            raise SerialError(f"GetCommState 失败（Win32 {ctypes.get_last_error()}）")
        dcb.BaudRate = self.baud
        dcb.ByteSize = 8
        dcb.Parity = 0          # NOPARITY
        dcb.StopBits = 0        # ONESTOPBIT
        dcb.fFlags = _F_FLAGS
        if not _kernel32.SetCommState(self._h, ctypes.byref(dcb)):
            raise SerialError(f"SetCommState 失败（Win32 {ctypes.get_last_error()}），"
                              f"波特率 {self.baud} 可能不被该串口支持")
        tmo = _COMMTIMEOUTS(MAXDWORD, 0, 0, 0, 0)   # 读：立即返回已到达的字节
        _kernel32.SetCommTimeouts(self._h, ctypes.byref(tmo))
        _kernel32.SetupComm(self._h, 4096, 4096)
        _kernel32.PurgeComm(self._h, 0x0001 | 0x0002 | 0x0004 | 0x0008)

    def close(self) -> None:
        h, self._h = self._h, None
        if h:
            try:
                _kernel32.CloseHandle(h)
            except Exception:
                pass

    def is_open(self) -> bool:
        return self._h is not None

    # ---- 读写 ----
    def write(self, data: bytes) -> int:
        if self._h is None:
            raise SerialError("串口未打开")
        buf = bytes(data)
        n = wintypes.DWORD(0)
        ok = _kernel32.WriteFile(self._h, buf, len(buf), ctypes.byref(n), None)
        if not ok:
            raise SerialError(f"WriteFile 失败（Win32 {ctypes.get_last_error()}）")
        self.written += int(n.value)
        return int(n.value)

    def read(self, max_bytes: int = 256) -> bytes:
        if self._h is None:
            return b""
        buf = ctypes.create_string_buffer(int(max_bytes))
        n = wintypes.DWORD(0)
        ok = _kernel32.ReadFile(self._h, buf, int(max_bytes), ctypes.byref(n), None)
        if not ok:
            err = ctypes.get_last_error()
            if err == 0:
                return b""
            raise SerialError(f"ReadFile 失败（Win32 {err}）")
        data = buf.raw[: int(n.value)]
        self.read_bytes_total += len(data)
        return data


# ---------------------------------------------------------------------------
#  键名规范化（与固件 keymap.c 的口径一致）
# ---------------------------------------------------------------------------
_KEY_ALIAS = {
    "escape": "esc", "return": "enter", "spacebar": "space", "bksp": "backspace",
    "control": "ctrl", "leftctrl": "ctrl", "lctrl": "ctrl",
    "rightctrl": "rctrl", "leftshift": "shift", "lshift": "shift",
    "rightshift": "rshift", "leftalt": "alt", "lalt": "alt",
    "rightalt": "ralt", "altgr": "ralt", "gui": "win", "lwin": "win",
    "lgui": "win", "rwin": "rwin", "rgui": "rwin", "ins": "insert", "del": "delete",
    "pgup": "pageup", "pgdn": "pagedown", "caps": "capslock", "prtsc": "printscreen",
    "apps": "menu", "mid": "middle",
}


def normalize_key(key: str) -> str:
    k = str(key or "").strip().lower()
    return _KEY_ALIAS.get(k, k)


_BUTTONS = {"left": "left", "l": "left", "1": "left",
            "right": "right", "r": "right", "2": "right",
            "middle": "middle", "mid": "middle", "3": "middle"}


class SerialHidSink(KeySink):
    """把键鼠事件按行协议写进串口；接口与 `TcpHidSink` 完全一致。"""

    def __init__(self, port: str = "COM3", baud: int = 921600,
                 transport: Any = None,
                 heartbeat_sec: float = 0.30,
                 max_backlog_sec: float = 1.0,
                 queue_max: int = 512,
                 absolute_click: bool = False,
                 log: Callable[[str], None] = print):
        self.port = str(port or "COM3")
        self.baud = int(baud or 921600)
        self.heartbeat_sec = max(0.05, float(heartbeat_sec))
        self.max_backlog_sec = float(max_backlog_sec)
        self.queue_max = int(queue_max)
        self.absolute_click = bool(absolute_click)
        self.log = log
        self.input_mode = "serial-hid"
        self._transport = transport if transport is not None else SerialTransport(self.port, self.baud)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._q: List[tuple] = []            # [(due_monotonic, payload bytes)]
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._held: set = set()
        self._need_release = False
        self._last_hb = 0.0
        self.connected = False
        self.sent = 0
        self.dropped = 0
        self.reconnects = 0
        self.last_error = ""
        self.pongs = 0
        self._reader: Optional[threading.Thread] = None
        self._rx = bytearray()
        self._warned_abs = False

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> "SerialHidSink":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="serial-hid", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        try:
            self._enqueue(b"RA\n", due=0.0)
        except Exception:
            pass
        end = time.monotonic() + 0.25
        while time.monotonic() < end:
            with self._lock:
                if not self._q:
                    break
            time.sleep(0.01)
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        try:
            self._transport.close()
        except Exception:
            pass
        self.connected = False

    # ------------------------------------------------------------------ 入队
    def _enqueue(self, payload: bytes, due: float = 0.0) -> None:
        now = time.monotonic()
        with self._cv:
            if self._q:
                oldest = self._q[0][0]
                if now - oldest > self.max_backlog_sec or len(self._q) >= self.queue_max:
                    self.dropped += len(self._q)
                    self._q.clear()
                    self._held.clear()
                    self._need_release = True
            self._q.append((now + max(0.0, due), bytes(payload)))
            self._cv.notify()

    # ------------------------------------------------------------------ KeySink 接口
    def key_down(self, key: str, vk_code: Optional[int] = None):
        k = normalize_key(key)
        if not k:
            return
        with self._lock:
            self._held.add(k)
        self._enqueue(f"KD {k}\n".encode("ascii", "ignore"))

    def key_up(self, key: str, vk_code: Optional[int] = None):
        k = normalize_key(key)
        if not k:
            return
        with self._lock:
            self._held.discard(k)
        self._enqueue(f"KU {k}\n".encode("ascii", "ignore"))

    def press_key(self, key: str, duration_ms: Optional[int] = None,
                  vk_code: Optional[int] = None):
        k = normalize_key(key)
        if not k:
            return
        ms = 60 if duration_ms is None else max(0, int(duration_ms))
        self.record_tap_impulse(k, ms)
        self._enqueue(f"KD {k}\n".encode("ascii", "ignore"))
        self._enqueue(f"KU {k}\n".encode("ascii", "ignore"), due=ms / 1000.0)

    def click_client(self, x: int, y: int) -> bool:
        """点击游戏机侧画面。

        相对鼠标无法"移动到某坐标"：默认只在当前位置点一下（`MB/MU left`），
        并把第一次调用记一条提示。若固件用 `HID_MOUSE_ABSOLUTE=1` 编译，则
        发 `MX <x*32> <y*32>`（0..32767 归一化，由调用方给出客户区尺寸时才有意义）。
        """
        if self.absolute_click:
            ax = max(0, min(32767, int(x) * 32))
            ay = max(0, min(32767, int(y) * 32))
            self._enqueue(f"MX {ax} {ay}\n".encode("ascii", "ignore"))
        elif not self._warned_abs:
            self._warned_abs = True
            self.log("[HID] 串口 HID 为相对鼠标：click_client 只能在光标当前位置点击"
                     "（要精确点某处请用 HID_MOUSE_ABSOLUTE=1 重编固件）")
        self._enqueue(b"MB left\n")
        self._enqueue(b"MU left\n", due=0.05)
        return True

    def mouse_move(self, dx: int, dy: int) -> None:
        self._enqueue(f"MM {int(dx)} {int(dy)}\n".encode("ascii", "ignore"))

    def mouse_button(self, button: str, down: bool) -> None:
        b = _BUTTONS.get(str(button or "").lower())
        if not b:
            return
        self._enqueue((f"MB {b}\n" if down else f"MU {b}\n").encode("ascii", "ignore"))

    def mouse_wheel(self, steps: int) -> None:
        self._enqueue(f"MW {int(steps)}\n".encode("ascii", "ignore"))

    def release_all_keys(self) -> None:
        with self._lock:
            self._held.clear()
            self._need_release = True
        self._enqueue(b"RA\n")

    def release_tracked_keys(self) -> None:
        self.release_all_keys()

    def set_mode(self, mode: str) -> None:
        if mode:
            self.input_mode = str(mode)

    # ------------------------------------------------------------------ 统计
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            qlen = len(self._q)
            held = sorted(self._held)
        return {"port": self.port, "baud": self.baud, "connected": self.connected,
                "sent": self.sent, "queued": qlen, "dropped": self.dropped,
                "reconnects": self.reconnects, "held": held, "pongs": self.pongs,
                "last_error": self.last_error, "input_mode": self.input_mode}

    # ------------------------------------------------------------------ 写线程
    def _open(self) -> bool:
        try:
            self._transport.open()
            self.connected = True
            self.last_error = ""
            try:
                self._transport.write(b"RA\n")     # 上电先全松，清掉固件侧残留
                self._transport.write(b"HB\n")
            except Exception:
                pass
            self._start_reader()
            return True
        except Exception as exc:                   # noqa: BLE001
            self.last_error = f"open: {exc}"
            self.connected = False
            return False

    def _start_reader(self) -> None:
        if self._reader is not None and self._reader.is_alive():
            return
        self._reader = threading.Thread(target=self._read_loop, name="serial-hid-rx", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        """只做"读回应"（PONG/ST/ID），读失败不打断写链路。"""
        while not self._stop.is_set():
            if not self._transport.is_open():
                time.sleep(0.05)
                continue
            try:
                chunk = self._transport.read(256)
            except Exception as exc:               # noqa: BLE001
                self.last_error = f"read: {exc}"
                time.sleep(0.05)
                continue
            if not chunk:
                time.sleep(0.01)
                continue
            self._rx.extend(chunk)
            while b"\n" in self._rx:
                line, _, rest = bytes(self._rx).partition(b"\n")
                self._rx = bytearray(rest)
                if line.startswith(b"PONG"):
                    self.pongs += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self.connected:
                if not self._open():
                    self._stop.wait(0.5)
                    continue
                if self.reconnects:
                    self.log(f"[HID] 串口已重连 {self.port}")
                self._need_release = True

            if self._need_release:
                self._need_release = False
                try:
                    self._transport.write(b"RA\n")
                    self.sent += 1
                except Exception as exc:          # noqa: BLE001
                    self.last_error = f"release_all: {exc}"
                    self._drop_link()
                    continue

            item = None
            with self._cv:
                if not self._q:
                    # 队列空 → 到点补心跳（固件看门狗 1500ms，这里 300ms 一条）
                    idle = time.monotonic() - self._last_hb
                    if idle >= self.heartbeat_sec:
                        item = (0.0, b"HB\n")
                    else:
                        self._cv.wait(timeout=min(0.05, self.heartbeat_sec))
                        continue
                else:
                    due, pkt = self._q[0]
                    wait = due - time.monotonic()
                    if wait > 0:
                        self._cv.wait(timeout=min(wait, 0.1))
                        continue
                    self._q.pop(0)
                    item = (due, pkt)
            try:
                self._transport.write(item[1])
                self.sent += 1
                if item[1].startswith(b"HB"):
                    self._last_hb = time.monotonic()
            except Exception as exc:              # noqa: BLE001
                self.last_error = f"send: {exc}"
                with self._lock:
                    self._q.insert(0, item)       # 保留这条，重连后重发
                self._drop_link()

    def _drop_link(self) -> None:
        self.connected = False
        self.reconnects += 1
        try:
            self._transport.close()
        except Exception:
            pass
        self._stop.wait(0.3)
