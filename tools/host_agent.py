"""游戏机端（旧电脑）唯一需要的文件：抓帧 + 注入的极简网关。

设计目标
--------
1. **零业务逻辑**：不认识地图、不知道状态机，只做「抓一帧发出去」和「收到键名就按」。
   把本文件拷到游戏机单跑即可，游戏机上**不需要**本项目其它任何代码、也不需要控制台。
2. **零第三方依赖也能起**：只依赖 Python 标准库；装了 Pillow 就发 JPEG（约 60KB/帧），
   没装就发原始 BGRA（约 4MB/帧，仅建议千兆直连时用）。
3. 注入方式可切换：`sendinput`（默认，需管理员+游戏前台）/ `interception`（需已装驱动）/
   `log`（只打印不注入，链路自检用）/ `none`（只发帧不回键）。

用法（游戏机上，管理员终端）::

    python maple_host_agent.py --token 换成你的口令
    python maple_host_agent.py --token xxx --fps 30 --quality 75 --inject interception
    python maple_host_agent.py --token xxx --source pattern --inject log   # 无游戏时自检

协议见项目内 `src/net/protocol.py`（magic MPL1）。
"""

from __future__ import annotations

import argparse
import ctypes
import io
import os
import socket
import struct
import sys
import threading
import time
from typing import Optional, Tuple

MAGIC = b"MPL1"
PROTO_VERSION = 1
HEADER = struct.Struct("!4sBBL")
MSG_HELLO, MSG_FRAME, MSG_CMD, MSG_ACK, MSG_BYE = 0x01, 0x02, 0x03, 0x04, 0x05
FMT_JPEG, FMT_BGRA = 1, 2
OP_KEY_DOWN, OP_KEY_UP, OP_PRESS, OP_RELEASE_ALL, OP_CLICK, OP_SET_MODE, OP_MOVE = 1, 2, 3, 4, 5, 6, 7
MAX_PAYLOAD = 32 * 1024 * 1024

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
try:
    import ctypes.wintypes as wt
except Exception:      # 非 Windows 只做协议单测时允许缺失
    wt = None

ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong), ("time", ctypes.c_ulong),
                ("dwExtraInfo", ULONG_PTR)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_ulong), ("u", _INPUTUNION)]

# ---------------- 极简键表（逻辑键名 → VK, 扫描码, 是否扩展键） ----------------
_KEY_TABLE = {
    "esc": (0x1B, 0x01, False), "enter": (0x0D, 0x1C, False), "space": (0x20, 0x39, False),
    "tab": (0x09, 0x0F, False), "backspace": (0x08, 0x0E, False),
    "shift": (0x10, 0x2A, False), "ctrl": (0x11, 0x1D, False), "alt": (0x12, 0x38, False),
    "up": (0x26, 0x48, True), "down": (0x28, 0x50, True),
    "left": (0x25, 0x4B, True), "right": (0x27, 0x4D, True),
    "insert": (0x2D, 0x52, True), "delete": (0x2E, 0x53, True),
    "home": (0x24, 0x47, True), "end": (0x23, 0x4F, True),
    "pageup": (0x21, 0x49, True), "pagedown": (0x22, 0x51, True),
}
for _i in range(1, 13):
    _KEY_TABLE[f"f{_i}"] = (0x6F + _i, 0x3A + _i - 1, False)
_SCAN_LETTERS = dict(zip(
    "qwertyuiopasdfghjklzxcvbnm",
    (0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19,
     0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x2C,
     0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32)))
_SCAN_DIGITS = {"0": 0x0B, "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05,
                "5": 0x06, "6": 0x07, "7": 0x08, "8": 0x09, "9": 0x0A}
for _c, _sc in _SCAN_LETTERS.items():
    _KEY_TABLE[_c] = (ord(_c.upper()), _sc, False)
for _d, _sc in _SCAN_DIGITS.items():
    _KEY_TABLE[_d] = (ord(_d), _sc, False)


def _key_info(name: str) -> Optional[Tuple[int, int, bool]]:
    n = (name or "").strip().lower()
    if n in _KEY_TABLE:
        return _KEY_TABLE[n]
    if len(n) == 1:
        ch = n.upper()
        if "A" <= ch <= "Z" or "0" <= ch <= "9":
            vk = ord(ch)
            sc = user32.VkKeyScanW(ord(ch)) & 0xFF if hasattr(user32, "VkKeyScanW") else 0
            return (vk, int(sc or 0), False)
    return None


# ---------------- 注入后端 ----------------
class Injector:
    name = "base"

    def key(self, name: str, is_up: bool) -> bool:
        raise NotImplementedError

    def click(self, x: int, y: int) -> bool:
        return False

    def release_all(self) -> None:
        for k in ("up", "down", "left", "right", "alt", "ctrl", "shift", "space", "esc"):
            try:
                self.key(k, True)
            except Exception:
                pass


class NullInjector(Injector):
    name = "none"

    def key(self, name, is_up):
        return False


class LogInjector(Injector):
    name = "log"

    def key(self, name, is_up):
        print(f"[inject] {name} {'UP' if is_up else 'DOWN'}", flush=True)
        return True


class SendInputInjector(Injector):
    """SendInput：游戏在前台时最通用，需管理员权限才能穿透 UIPI。"""

    name = "sendinput"
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008
    KEYEVENTF_EXTENDEDKEY = 0x0001

    def key(self, name, is_up):
        info = _key_info(name)
        if info is None:
            print(f"[inject] 未知键名 {name!r}", flush=True)
            return False
        vk, sc, ext = info
        flags = 0
        if sc:
            flags |= self.KEYEVENTF_SCANCODE
        if ext:
            flags |= self.KEYEVENTF_EXTENDEDKEY
        if is_up:
            flags |= self.KEYEVENTF_KEYUP
        inp = _INPUT()
        inp.type = 1
        inp.ki = _KEYBDINPUT(vk if not sc else 0, sc, flags, 0, None)
        n = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        return bool(n)


class InterceptionInjector(Injector):
    """Interception 内核级注入：需要 `keyboard` 驱动已装（本项目 drivers/ 里有安装器）。"""

    name = "interception"

    def __init__(self, dll_path: str = ""):
        self.ctx = None
        self.dev = None
        self._dll = None
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            cand = [dll_path] if dll_path else []
            cand += [os.path.join(here, "drivers", "interception.dll"),
                     os.path.join(here, "..", "drivers", "interception.dll")]
            found = next((p for p in cand if p and os.path.isfile(p)), None)
            if not found:
                print("[inject] 未找到 interception.dll，回退 sendinput", flush=True)
                return
            self._dll = ctypes.CDLL(found)
            self._dll.interception_create_context.restype = ctypes.c_void_p
            self.ctx = self._dll.interception_create_context()
            if not self.ctx:
                print("[inject] interception context 创建失败（驱动未装/未重启）", flush=True)
                return
            # 找一个可写键盘设备
            for dev in range(1, 11):
                if self._dll.interception_is_keyboard(dev):
                    if self._dll.interception_send(self.ctx, dev, None, 0) is not None:
                        self.dev = dev
                        break
            print(f"[inject] interception 就绪 device={self.dev}", flush=True)
        except Exception as exc:      # noqa: BLE001
            print(f"[inject] interception 初始化失败：{exc}", flush=True)

    def key(self, name, is_up):
        if not self.ctx or not self.dev:
            return False
        info = _key_info(name)
        if info is None:
            return False
        vk, sc, ext = info
        stroke = (ctypes.c_ushort * 2)(0xE0 if ext else sc, 0x00 if is_up else 0x01)
        self._dll.interception_send(self.ctx, self.dev, stroke, 1)
        return True


def make_injector(kind: str, dll_path: str = "") -> Injector:
    kind = (kind or "sendinput").lower()
    if kind == "none":
        return NullInjector()
    if kind == "log":
        return LogInjector()
    if kind == "interception":
        inj = InterceptionInjector(dll_path)
        if inj.ctx:
            return inj
        print("[inject] interception 不可用 → 回退 sendinput", flush=True)
    return SendInputInjector()


# ---------------- 抓帧 ----------------
class WindowCapture:
    """BitBlt 客户区抓帧（不依赖 DWM/PrintWindow，兼容老客户端）。"""

    def __init__(self):
        self.hwnd = 0
        self.w = 0
        self.h = 0
        self._bmi = None
        self._dc = None
        self._mem = None
        self._bmp = None
        self._old = None
        self._buf = None
        self._pil = None
        try:
            from PIL import Image  # noqa: F401
            self._pil = True
        except Exception:
            self._pil = False

    class _BMIH(ctypes.Structure):
        _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                    ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                    ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                    ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                    ("biClrImportant", ctypes.c_uint32)]

    def bind(self, title: str, process: str) -> bool:
        hwnd = 0
        if title:
            hwnd = user32.FindWindowW(None, ctypes.c_wchar_p(title))
        if not hwnd and process:
            hwnd = self._find_by_process(process)
        if not hwnd:
            return False
        rect = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        self.hwnd, self.w, self.h = hwnd, rect.right - rect.left, rect.bottom - rect.top
        if self.w <= 0 or self.h <= 0:
            return False
        bmi = self._BMIH()
        bmi.biSize = ctypes.sizeof(self._BMIH)
        bmi.biWidth, bmi.biHeight = self.w, -self.h
        bmi.biPlanes, bmi.biBitCount, bmi.biCompression = 1, 32, 0
        self._bmi = bmi
        self._dc = user32.GetDC(self.hwnd)
        self._mem = gdi32.CreateCompatibleDC(self._dc)
        self._bmp = gdi32.CreateDIBSection(self._dc, ctypes.byref(bmi), 0, None, None, 0)
        self._old = gdi32.SelectObject(self._mem, self._bmp)
        return True

    @staticmethod
    def _find_by_process(name: str) -> int:
        """按进程名找可见窗口（QueryFullProcessImageName，比 tasklist 快且无子进程）。"""
        target = os.path.basename(name).lower()
        found = []
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
        def _cb(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            pid = wt.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if not h:
                return True
            try:
                buf = ctypes.create_unicode_buffer(512)
                size = wt.DWORD(512)
                if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                    if os.path.basename(buf.value).lower() == target:
                        found.append(hwnd)
            finally:
                kernel32.CloseHandle(h)
            return True
        user32.EnumWindows(_cb, 0)
        return found[0] if found else 0

    def grab(self) -> Optional[bytes]:
        if not self.hwnd:
            return None
        if not gdi32.BitBlt(self._mem, 0, 0, self.w, self.h, self._dc, 0, 0, 0x00CC0020):
            return None
        info = self._BMIH()
        info.biSize = ctypes.sizeof(self._BMIH)
        info.biWidth, info.biHeight = self.w, -self.h
        info.biPlanes, info.biBitCount, info.biCompression = 1, 32, 0
        raw = ctypes.create_string_buffer(self.w * self.h * 4)
        gdi32.GetDIBits(self._mem, self._bmp, 0, self.h, raw, ctypes.byref(info), 0)
        return raw.raw

    def encode(self, raw: bytes, quality: int) -> Tuple[int, bytes]:
        if self._pil:
            try:
                from PIL import Image
                img = Image.frombuffer("RGB", (self.w, self.h), raw, "raw", "BGRX", 0, 1)
                bio = io.BytesIO()
                img.save(bio, "JPEG", quality=int(quality))
                return FMT_JPEG, bio.getvalue()
            except Exception as exc:      # noqa: BLE001
                print(f"[capture] JPEG 编码失败，改用 BGRA：{exc}", flush=True)
                self._pil = False
        return FMT_BGRA, raw


class PatternCapture:
    """无游戏时的自检源：画一条随时间移动的竖条，验证链路与延迟。"""

    def __init__(self, w: int = 320, h: int = 240):
        self.hwnd, self.w, self.h = 1, w, h
        self._pil = True
        try:
            from PIL import Image
        except Exception:
            self._pil = False
        self._n = 0

    def bind(self, title: str, process: str) -> bool:
        return True

    def grab(self) -> Optional[bytes]:
        self._n += 1
        w, h = self.w, self.h
        row = bytearray(w * 4)
        buf = bytearray()
        x0 = (self._n * 4) % w
        for y in range(h):
            row[:] = bytes(w * 4)
            for x in range(x0, min(w, x0 + 12)):
                i = x * 4
                row[i:i + 4] = (40, 200, 60, 255)
            buf += row
        return bytes(buf)

    def encode(self, raw: bytes, quality: int) -> Tuple[int, bytes]:
        if self._pil:
            try:
                from PIL import Image
                img = Image.frombytes("RGB", (self.w, self.h), raw, "raw", "BGRX")
                bio = io.BytesIO()
                img.save(bio, "JPEG", quality=int(quality))
                return FMT_JPEG, bio.getvalue()
            except Exception:
                pass
        return FMT_BGRA, raw


# ---------------- 协议 ----------------
def pack_packet(kind: int, payload: bytes = b"") -> bytes:
    return HEADER.pack(MAGIC, PROTO_VERSION, int(kind) & 0xFF, len(payload)) + payload


def recv_exact(sock, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except (TimeoutError, OSError):
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def read_packet(sock):
    head = recv_exact(sock, HEADER.size)
    if head is None:
        return None
    magic, ver, kind, plen = HEADER.unpack(head)
    if magic != MAGIC or ver != PROTO_VERSION or plen > MAX_PAYLOAD:
        return None
    payload = recv_exact(sock, plen) if plen else b""
    return (kind, payload) if payload is not None else None


def unpack_cmd(payload: bytes):
    op, klen = struct.unpack_from("!BH", payload, 0)
    off = 3
    key = payload[off:off + klen].decode("utf-8", "replace")
    dur_ms, x, y = struct.unpack_from("!III", payload, off + klen)
    return op, key, dur_ms, x, y


# ---------------- 连接处理 ----------------
class Session(threading.Thread):
    def __init__(self, conn, addr, cfg, injector, capture, stop_evt):
        super().__init__(daemon=True, name=f"session-{addr[0]}")
        self.conn, self.addr, self.cfg = conn, addr, cfg
        self.injector, self.capture = injector, capture
        self.stop_evt = stop_evt                  # 服务级停止（--seconds / Ctrl+C）
        self.sess_stop = threading.Event()        # 会话级停止（本连接断开只杀自己）
        self.frames = 0
        self.cmds = 0

    def run(self):
        conn = self.conn
        try:
            conn.settimeout(5.0)
            pkt = read_packet(conn)
            if pkt is None or pkt[0] != MSG_HELLO:
                conn.sendall(pack_packet(MSG_ACK, b"\x00bad hello"))
                return
            token = pkt[1].decode("utf-8", "replace")
            if self.cfg.token and token != self.cfg.token:
                conn.sendall(pack_packet(MSG_ACK, b"\x00bad token"))
                print(f"[agent] 拒绝 {self.addr}：token 不符", flush=True)
                return
            conn.sendall(pack_packet(MSG_ACK, b"\x01ok"))
            conn.settimeout(None)
            print(f"[agent] 接入 {self.addr} inject={self.injector.name} "
                  f"source={'pattern' if isinstance(self.capture, PatternCapture) else 'window'}", flush=True)
            t = threading.Thread(target=self._recv_loop, daemon=True)
            t.start()
            self._send_loop()
        except Exception as exc:      # noqa: BLE001
            print(f"[agent] 会话异常：{exc}", flush=True)
        finally:
            try:
                self.injector.release_all()
            except Exception:
                pass
            try:
                conn.close()
            except OSError:
                pass
            print(f"[agent] 断开 {self.addr} 帧={self.frames} 命令={self.cmds}", flush=True)

    def _alive(self) -> bool:
        return not (self.stop_evt.is_set() or self.sess_stop.is_set())

    def _send_loop(self):
        interval = 1.0 / max(1.0, float(self.cfg.fps))
        next_at = time.monotonic()
        while self._alive():
            raw = self.capture.grab()
            if raw is None:
                self.stop_evt.wait(0.2)
                continue
            fmt, data = self.capture.encode(raw, self.cfg.quality)
            ts_us = int(time.time() * 1e6) & 0xFFFFFFFFFFFFFFFF
            payload = struct.pack("!QIIB", ts_us, self.capture.w, self.capture.h, fmt) + data
            try:
                self.conn.sendall(pack_packet(MSG_FRAME, payload))
            except OSError:
                return
            self.frames += 1
            next_at += interval
            sleep = next_at - time.monotonic()
            if sleep > 0:
                self.stop_evt.wait(sleep)
            else:
                next_at = time.monotonic()      # 落后就重置节奏，不补帧

    def _recv_loop(self):
        while self._alive():
            pkt = read_packet(self.conn)
            if pkt is None:
                self.sess_stop.set()      # 只结束本会话，不影响服务继续接新连接
                return
            kind, payload = pkt
            if kind != MSG_CMD:
                continue
            try:
                op, key, dur_ms, x, y = unpack_cmd(payload)
            except Exception:
                continue
            self.cmds += 1
            if op == OP_KEY_DOWN:
                self.injector.key(key, False)
            elif op == OP_KEY_UP:
                self.injector.key(key, True)
            elif op == OP_PRESS:
                self.injector.key(key, False)
                time.sleep(max(0, dur_ms) / 1000.0)
                self.injector.key(key, True)
            elif op == OP_RELEASE_ALL:
                self.injector.release_all()
            elif op == OP_CLICK:
                self.injector.click(int(x), int(y))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="游戏机端：抓帧 + 注入网关（零业务逻辑）")
    ap.add_argument("--bind", default="0.0.0.0", help="监听地址（默认全部网卡）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("MAPLE_HOST_TOKEN", ""),
                    help="握手口令；为空则接受任何连接（仅限本机回环调试）")
    ap.add_argument("--title", default="", help="游戏窗口标题（精匹配），如 北斗")
    ap.add_argument("--process", default="", help="进程名，如 Maplestory.exe")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--quality", type=int, default=75, help="JPEG 质量（1~95）")
    ap.add_argument("--inject", default="sendinput", choices=("sendinput", "interception", "log", "none"))
    ap.add_argument("--interception-dll", default="")
    ap.add_argument("--source", default="window", choices=("window", "pattern"),
                    help="pattern = 无游戏时自检用的合成画面")
    ap.add_argument("--seconds", type=float, default=0, help=">0 则到时自动退出（自检用）")
    args = ap.parse_args(argv)

    capture = PatternCapture() if args.source == "pattern" else WindowCapture()
    if args.source == "window":
        if not capture.bind(args.title, args.process):
            print(f"[agent] 找不到窗口（title={args.title!r} process={args.process!r}）", flush=True)
            return 2
        print(f"[agent] 已绑定 hwnd={capture.hwnd} 客户区={capture.w}x{capture.h}", flush=True)

    injector = make_injector(args.inject, args.interception_dll)
    print(f"[agent] 监听 {args.bind}:{args.port} fps={args.fps} q={args.quality} "
          f"inject={injector.name}", flush=True)

    stop = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.bind, args.port))
    srv.listen(4)
    srv.settimeout(0.5)
    t0 = time.monotonic()
    if args.seconds > 0:
        threading.Timer(float(args.seconds), stop.set).start()
    try:
        while not stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            Session(conn, addr, args, injector, capture, stop).start()
    except KeyboardInterrupt:
        print("[agent] Ctrl+C 退出", flush=True)
    finally:
        stop.set()
        try:
            srv.close()
        except OSError:
            pass
        try:
            injector.release_all()
        except Exception:
            pass
        print(f"[agent] 结束 运行 {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
