"""interception_driver.py - 驱动级键盘注入（Interception）

目的：绕开 Windows UIPI（低权限进程无法向管理员窗口发送模拟输入）以及部分
      客户端只认 DirectInput/原始输入的问题。Interception 在内核驱动层注入
      键盘扫描码，对游戏而言等同于真实键盘。

依赖：
  1. 驱动已安装：`drivers\\install-interception.exe /install`（管理员，装完建议重启）
  2. `interception.dll`（x64）：优先项目 `drivers\\interception.dll`，其次 System32

接口与 `src/core/input_driver.InputDriver` 保持一致：
  key_down(key) / key_up(key) / press_key(key, duration_ms) / release_all_keys()

若驱动或 DLL 不可用，构造时抛 RuntimeError，调用方应回退到 Win32 实现。
"""
from __future__ import annotations

import atexit
import ctypes
import math
import os
import random
import threading
import time
from ctypes import wintypes
from typing import Dict, List, Optional, Tuple

# ---- interception.h 常量 ----
KEY_DOWN = 0x00
KEY_UP = 0x01
KEY_E0 = 0x02
KEY_E1 = 0x04
FILTER_KEY_ALL = 0xFFFF
MAX_KEYBOARD_DEVICES = 20


class InterceptionKeyStroke(ctypes.Structure):
    _fields_ = [
        ("code", wintypes.USHORT),
        ("state", wintypes.USHORT),
        ("information", wintypes.ULONG),
    ]


class InterceptionMouseStroke(ctypes.Structure):
    _fields_ = [
        ("state", wintypes.USHORT),
        ("flags", wintypes.USHORT),
        ("rolling", ctypes.c_short),
        ("x", wintypes.LONG),
        ("y", wintypes.LONG),
        ("information", wintypes.ULONG),
    ]


MOUSE_MOVE_RELATIVE = 0x000
MOUSE_MOVE_ABSOLUTE = 0x001
MOUSE_VIRTUAL_DESKTOP = 0x002
MOUSE_LEFT_DOWN = 0x001
MOUSE_LEFT_UP = 0x002
MAX_MOUSE_DEVICES = 10


def _candidate_dlls() -> List[str]:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [
        os.path.join(here, "drivers", "interception.dll"),
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "interception.dll"),
    ]


def driver_dll_path() -> Optional[str]:
    for p in _candidate_dlls():
        if os.path.isfile(p):
            return p
    return None


class InterceptionDriver:
    """与 InputDriver 同接口的驱动级键盘实现。"""

    # ---- C-293：拟人化相对移动点击参数（全部只影响本地鼠标注入，不碰游戏内存）----
    CLICK_JITTER_PX = 6.0         # 目标点随机抖动半径（最终夹在客户区内）
    MOVE_TOTAL_MIN = 0.18         # 整段移动耗时下限（秒）
    MOVE_TOTAL_MAX = 0.35         # 整段移动耗时上限（拟人化波动区间）
    MOVE_STEP_MIN = 8             # 分段数下限（太少了像瞬移）
    MOVE_STEP_MAX = 13            # 分段数上限（太多了单段位移 <1px，无意义）
    MOVE_ARC_PX = 2.4             # 横向弧线扰动幅度（垂直方向的最大偏移）
    CLICK_PAUSE_MIN = 0.040       # 到位后停顿再按下左键
    CLICK_PAUSE_MAX = 0.090
    CLICK_HOLD_MIN = 0.050        # 左键按住时长
    CLICK_HOLD_MAX = 0.090
    FOCUS_LIGHT_SEC = 0.30        # 前台窗口在此窗口内视为"已激活"→ 走轻量分支

    def __init__(self, target_hwnd: Optional[int] = None, input_mode: str = "interception",
                 window_mgr=None, humanize_click: bool = True):
        dll = driver_dll_path()
        if not dll:
            raise RuntimeError("找不到 interception.dll（drivers\\interception.dll 或 System32）")
        try:
            self.lib = ctypes.WinDLL(dll)
        except OSError as exc:
            raise RuntimeError(f"加载 interception.dll 失败：{exc}") from exc

        self.lib.interception_create_context.restype = ctypes.c_void_p
        self.lib.interception_create_context.argtypes = []
        self.lib.interception_destroy_context.restype = None
        self.lib.interception_destroy_context.argtypes = [ctypes.c_void_p]
        self.lib.interception_is_keyboard.restype = ctypes.c_int
        self.lib.interception_is_keyboard.argtypes = [ctypes.c_int]
        self.lib.interception_send.restype = ctypes.c_int
        self.lib.interception_send.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]

        self.context = self.lib.interception_create_context()
        if not self.context:
            raise RuntimeError("interception_create_context 失败：驱动未安装或没有权限")

        self.keyboards: List[int] = [i for i in range(1, MAX_KEYBOARD_DEVICES + 1)
                                     if self.lib.interception_is_keyboard(i)]
        if not self.keyboards:
            self.lib.interception_destroy_context(self.context)
            self.context = None
            raise RuntimeError("没有找到键盘设备（驱动可能未正确安装）")
        # 不再用真实按键（旧实现用 Shift 探测，而 Shift 在客户端里是"坐椅子"，
        # 每次初始化都会让角色坐下）。改为**首次真实发送时惰性确定可用设备**。
        self._live: Optional[List[int]] = None



        # 鼠标设备编号 = 10 + i + 1（见 interception.h 的 INTERCEPTION_MOUSE 宏）
        self.lib.interception_is_mouse.restype = ctypes.c_int
        self.lib.interception_is_mouse.argtypes = [ctypes.c_int]
        self.mice: List[int] = [10 + i + 1 for i in range(1, MAX_MOUSE_DEVICES + 1)
                                if self.lib.interception_is_mouse(10 + i + 1)]

        self.target_hwnd = target_hwnd
        self.window_mgr = window_mgr
        self.humanize_click = bool(humanize_click)
        self.input_mode = "interception"
        self._last_focus = 0.0
        self.active_keys: Dict[str, int] = {}
        self.current_facing = "right"
        self.key_event_callback = None
        self._lock = threading.RLock()
        self._scan_cache: Dict[str, int] = {}

        # C-172：进程无论正常退出、异常抛出还是 sys.exit，都保证补发 KEYUP 并销毁
        # Interception 上下文。否则最后一个 KEY_DOWN 会留在系统输入状态里，被
        # Windows 自动重复（~31 次/秒），表现为"某个键被不停按"。
        try:
            atexit.register(self.close)
        except Exception:
            pass

    # ---- 键名 → 扫描码 ----
    @staticmethod
    def _scancode_of(key: str):
        """返回 (扫描码, 是否扩展键)。

        方向键/Home/小键盘等是扩展键，必须带 E0 前缀（state |= KEY_E0）；
        漏掉 E0 时系统会把它当另一个键（例如"右方向键"变成小键盘 6），
        游戏里表现为按键完全无效。
        """
        from src.core.input_driver import SCAN_CODES
        clean = str(key).strip().lower()
        if clean in SCAN_CODES:
            code, extended = SCAN_CODES[clean][0], bool(SCAN_CODES[clean][1])
            return int(code), extended
        raise KeyError(f"未知键名: {key}")

    def _scan(self, key: str):
        if key not in self._scan_cache:
            self._scan_cache[key] = self._scancode_of(key)
        return self._scan_cache[key]

    # ---- 注入 ----
    def _resolve_live_devices(self, arr) -> List[int]:
        """首次发送时找出真正能吃下注入的设备槽（不发任何额外按键）。"""
        live = []
        for dev in self.keyboards:
            if self.lib.interception_send(self.context, dev, ctypes.cast(arr, ctypes.c_void_p), 1) > 0:
                live.append(dev)
        self._live = live or list(self.keyboards)
        self.log(f"[input] 可用注入设备={self._live}（惰性探测，无额外按键）") if hasattr(self, "log") else None
        return self._live

    def _send(self, key: str, up: bool):
        code, extended = self._scan(key)
        state = KEY_UP if up else KEY_DOWN
        if extended:
            state |= KEY_E0
        stroke = InterceptionKeyStroke(code=code, state=state, information=0)
        arr = (InterceptionKeyStroke * 1)(stroke)
        with self._lock:
            devices = self._live if self._live is not None else self._resolve_live_devices(arr)
            if self._live is not None:
                for dev in list(devices):
                    if self.lib.interception_send(self.context, dev, ctypes.cast(arr, ctypes.c_void_p), 1) == 0:
                        self._live.remove(dev)

    def key_down(self, key: str, vk_code: Optional[int] = None):
        if key in self.active_keys:      # 参考实现：已按下就不重复发，避免重复 KEYDOWN
            return
        self._send(key, up=False)
        self.active_keys[key] = self._scan(key)
        if key == "left":
            self.current_facing = "left"
        elif key == "right":
            self.current_facing = "right"
        cb = self.key_event_callback
        if cb:
            try:
                cb(key, True, time.perf_counter())
            except Exception:
                pass

    def key_up(self, key: str, vk_code: Optional[int] = None):
        self._send(key, up=True)
        self.active_keys.pop(key, None)
        cb = self.key_event_callback
        if cb:
            try:
                cb(key, False, time.perf_counter())
            except Exception:
                pass

    def press_key(self, key: str, duration_ms: Optional[int] = 60, vk_code: Optional[int] = None):
        self.key_down(key)
        time.sleep(max(1, int(duration_ms or 60)) / 1000.0)
        self.key_up(key)

    # 参考 `05_战斗状态机` §7：release_all 是全局急停边界，
    # **即使 active_keys 记录不完整，也要对已知方向/动作键补发 KEYUP**，防止粘键。
    # C-172：旧的固定清单漏掉了字母/数字/功能键（例如喝药的 1/2、任何被改成
    # 攻击键的字母），一旦退出时那个键正好处于 KEY_DOWN 就会永久粘住。只发
    # KEYUP 没有任何副作用，因此改为对 SCAN_CODES 全表兜底。
    SAFETY_KEYS = ("left", "right", "up", "down", "space", "alt", "ctrl", "w", "shift")

    def _safety_keys(self):
        try:
            from src.core.input_driver import SCAN_CODES
            return tuple(sorted(set(SCAN_CODES)) | set(self.SAFETY_KEYS))
        except Exception:
            return self.SAFETY_KEYS

    def release_all_keys(self):
        for key in list(self.active_keys):
            try:
                self._send(key, up=True)
            except Exception:
                pass
        self.active_keys.clear()
        for key in self._safety_keys():
            try:
                self._send(key, up=True)
            except Exception:
                pass

    # ---- 鼠标（驱动级，用于点确定/拾取/对话）----
    def _mouse_send(self, strokes):
        arr = (InterceptionMouseStroke * len(strokes))(*strokes)
        ok = 0
        for dev in self.mice:
            r = self.lib.interception_send(self.context, dev, ctypes.cast(arr, ctypes.c_void_p), len(strokes))
            ok = max(ok, int(r))
        return ok

    def move_to_screen(self, sx: int, sy: int) -> bool:
        """绝对移屏（0~65535 归一化，覆盖虚拟桌面）。"""
        u = ctypes.windll.user32
        vx = u.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
        vy = u.GetSystemMetrics(77)
        vw = u.GetSystemMetrics(78)
        vh = u.GetSystemMetrics(79)
        if vw <= 0 or vh <= 0:
            return False
        ax = int((sx - vx) * 65535 / max(1, vw - 1))
        ay = int((sy - vy) * 65535 / max(1, vh - 1))
        st = InterceptionMouseStroke(state=0, flags=(MOUSE_MOVE_ABSOLUTE | MOUSE_VIRTUAL_DESKTOP),
                                    rolling=0, x=ax, y=ay, information=0)
        return self._mouse_send([st]) > 0

    @staticmethod
    def _ease_in_out(t: float) -> float:
        """平滑缓动 0→1（smoothstep）：起步慢 → 中段快 → 临尾减速。"""
        try:
            t = float(t)
        except (TypeError, ValueError):
            return 0.0
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return t * t * (3.0 - 2.0 * t)

    @classmethod
    def plan_relative_moves(cls, dx: int, dy: int, rng=None
                            ) -> List[Tuple[int, int, float]]:
        """把总位移 `(dx, dy)` 拆成多段相对移动 `[(ddx, ddy, delay), ...]`。

        C-293：旧实现用 `move_to_screen()` 一步绝对瞬移，光标"闪现"到目标点，
        点弹窗/确定这类动作在行为上完全不像人。这里改为：
          1. 按 `_ease_in_out` 的累积比例切段（起步慢/中段快/临尾减速）；
          2. 沿位移法线加一段正弦弧线（端点为 0，中段最大 `MOVE_ARC_PX`）；
          3. 末段强制等于总位移，保证落点精确、不累积取整误差。

        纯几何计算，**不碰任何系统 API** —— 离线单测可直接调它。
        """
        import random as _random
        r = rng or _random
        try:
            dx, dy = int(dx), int(dy)
        except (TypeError, ValueError):
            return []
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return []
        steps = int(max(cls.MOVE_STEP_MIN, min(cls.MOVE_STEP_MAX, dist / 24.0)))
        try:
            total = float(r.uniform(cls.MOVE_TOTAL_MIN, cls.MOVE_TOTAL_MAX))
        except Exception:
            total = 0.24
        delay = total / float(max(1, steps))
        nx, ny = (-dy / dist, dx / dist)          # 位移法线（弧线方向）
        try:
            arc = float(r.uniform(-cls.MOVE_ARC_PX, cls.MOVE_ARC_PX))
        except Exception:
            arc = 0.0
        out: List[Tuple[int, int, float]] = []
        prev_x = prev_y = 0
        for i in range(1, steps + 1):
            t = i / float(steps)
            e = cls._ease_in_out(t)
            # 累积目标（含弧线）→ 段内增量（驱动只吃相对位移）
            sx = int(round(dx * e))
            sy = int(round(dy * e))
            off = arc * math.sin(math.pi * t)     # 端点 0、中段最大
            sx += int(round(nx * off))
            sy += int(round(ny * off))
            if i == steps:                        # 末段精确闭合
                sx, sy = dx, dy
            out.append((sx - prev_x, sy - prev_y, delay))
            prev_x, prev_y = sx, sy
        return out

    def _cursor_screen_pos(self) -> Optional[Tuple[int, int]]:
        """只读 `GetCursorPos`：拿到当前光标的屏幕坐标（不设置、不注入）。"""
        try:
            pt = wintypes.POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return (int(pt.x), int(pt.y))
        except Exception:
            pass
        return None

    def _click_relative(self, sx: int, sy: int, humanize: bool = True) -> bool:
        """从当前光标位置**分段相对移动**到 `(sx, sy)`（屏幕坐标）。

        拿不到光标位置时返回 False，由调用方退回绝对移屏（保持老路径可用）。
        """
        cur = self._cursor_screen_pos()
        if cur is None:
            return False
        dx, dy = int(sx) - int(cur[0]), int(sy) - int(cur[1])
        if humanize:
            plan = self.plan_relative_moves(dx, dy)
        else:
            plan = [(dx, dy, 0.0)] if (dx or dy) else []
        for ddx, ddy, delay in plan:
            st = InterceptionMouseStroke(state=0, flags=MOUSE_MOVE_RELATIVE,
                                         rolling=0, x=int(ddx), y=int(ddy),
                                         information=0)
            if self._mouse_send([st]) <= 0:
                return False
            if delay > 0.0:
                time.sleep(delay)
        return True

    def click_client(self, x: int, y: int, window_rect=None,
                     humanize: Optional[bool] = None) -> bool:
        """在游戏客户区坐标 (x, y) 点击左键。window_rect 形如 {'left','top',...}。

        C-293：改为**拟人化相对移动**——目标点带 ±6px 抖动、分段缓动走位、
        到位后随机停顿 40~90ms 再按下左键（按住 50~90ms）。旧实现用
        `move_to_screen()` 一步绝对瞬移，光标闪现，点弹窗/确定的动作完全不像人。
        `humanize=False`（或构造参数 `humanize_click=False`）可退回单段快速移动。
        """
        if not window_rect and self.window_mgr is not None:
            window_rect = self.window_mgr.get_client_rect()
        if not window_rect:
            return False
        human = self.humanize_click if humanize is None else bool(humanize)
        # 目标点 + 抖动，并夹在客户区内（贴边点也不会抖到窗口外）
        try:
            cw = int(window_rect.get("width") or 0)
            ch = int(window_rect.get("height") or 0)
        except (TypeError, ValueError):
            cw = ch = 0
        jx = random.uniform(-self.CLICK_JITTER_PX, self.CLICK_JITTER_PX) if human else 0.0
        jy = random.uniform(-self.CLICK_JITTER_PX, self.CLICK_JITTER_PX) if human else 0.0
        cx = float(x) + jx
        cy = float(y) + jy
        if cw > 0:
            cx = max(0.0, min(float(cw - 1), cx))
        if ch > 0:
            cy = max(0.0, min(float(ch - 1), cy))
        sx = int(window_rect["left"] + cx)
        sy = int(window_rect["top"] + cy)

        # 轻量分支：已经在目标窗口前台且刚激活过 → 不再强制抢焦点（省 60ms + 一次 SetForeground）
        now = time.perf_counter()
        try:
            _fg = bool(self.target_hwnd) and (
                ctypes.windll.user32.GetForegroundWindow() == self.target_hwnd)
        except Exception:
            _fg = False
        if not (_fg and (now - float(getattr(self, "_last_focus", 0.0))) < self.FOCUS_LIGHT_SEC):
            self.ensure_focus(force=True)
            time.sleep(0.06)

        if not self._click_relative(sx, sy, humanize=human):
            # 拿不到光标位置（远程桌面/权限异常）→ 退回绝对移屏，保证功能不丢
            if not self.move_to_screen(sx, sy):
                return False
            if human:
                time.sleep(random.uniform(self.CLICK_PAUSE_MIN, self.CLICK_PAUSE_MAX))
        elif human:
            time.sleep(random.uniform(self.CLICK_PAUSE_MIN, self.CLICK_PAUSE_MAX))
        else:
            time.sleep(0.05)

        down = InterceptionMouseStroke(state=MOUSE_LEFT_DOWN, flags=MOUSE_MOVE_ABSOLUTE,
                                       rolling=0, x=0, y=0, information=0)
        up = InterceptionMouseStroke(state=MOUSE_LEFT_UP, flags=MOUSE_MOVE_ABSOLUTE,
                                     rolling=0, x=0, y=0, information=0)
        self._mouse_send([down])
        time.sleep(random.uniform(self.CLICK_HOLD_MIN, self.CLICK_HOLD_MAX)
                   if human else 0.05)
        self._mouse_send([up])
        return True

    # ---- 兼容接口 ----
    def set_mode(self, mode: str):
        self.input_mode = "interception"

    def check_input_readiness(self):
        return True, f"Interception 就绪（键盘设备 {self.keyboards}）"

    def ensure_focus(self, force: bool = False) -> bool:
        """驱动注入是全局的：游戏必须在前台才收得到按键。

        复用 WindowManager.focus()（AttachThreadInput 方式，不模拟 Alt）。
        """
        now = time.perf_counter()
        # 关键：先看真实前台窗口，而不是"上次focus过"的时间戳缓存。
        # 终端/其它窗口随时可能把焦点抢走，缓存会让注入的按键全部打进别的窗口。
        try:
            if self.target_hwnd and ctypes.windll.user32.GetForegroundWindow() == self.target_hwnd:
                self._last_focus = now
                return True
        except Exception:
            pass
        if not force and now - self._last_focus < 0.2:
            return True
        self._last_focus = now
        try:
            if self.window_mgr is not None:
                return bool(self.window_mgr.focus())
            if not self.target_hwnd:
                return False
            u = ctypes.windll.user32
            if u.GetForegroundWindow() == self.target_hwnd:
                return True
            u.SetForegroundWindow(self.target_hwnd)
            return u.GetForegroundWindow() == self.target_hwnd
        except Exception:
            return False

    def close(self):
        """幂等收尾：先补发全部 KEYUP（需要活着的 context），再销毁上下文。"""
        lock = getattr(self, "_lock", None)
        if lock is None or getattr(self, "context", None) is None:
            return
        with lock:
            if getattr(self, "context", None) is None:
                return
            try:
                self.release_all_keys()
            except Exception:
                pass
            ctx, self.context = self.context, None
            try:
                self.lib.interception_destroy_context(ctx)
            except Exception:
                pass


def available() -> bool:
    """不构造实例，只探测 DLL 与驱动是否存在。"""
    if not driver_dll_path():
        return False
    try:
        lib = ctypes.WinDLL(driver_dll_path())
        lib.interception_create_context.restype = ctypes.c_void_p
        ctx = lib.interception_create_context()
        if not ctx:
            return False
        lib.interception_destroy_context.argtypes = [ctypes.c_void_p]
        lib.interception_destroy_context(ctx)
        return True
    except Exception:
        return False
