"""release_stuck_keys.py - 卡键事故一键止血（不依赖项目依赖，随时可跑）

背景（C-172）：
    驱动级注入 / SendInput 如果在按键处于 KEY_DOWN 时进程被强杀、异常退出、
    或 keyup 帧丢了，Windows 会认为该键一直"按住"，于是以 ~31 次/秒自动重复，
    游戏里表现为"某个键被不停按"。鼠标左键同理会变成"不停点/一直按住"。

用法：
    .venv\\Scripts\\python.exe tools\\release_stuck_keys.py            # 释放全部常用键 + 鼠标
    .venv\\Scripts\\python.exe tools\\release_stuck_keys.py --check    # 只读：打印当前哪些键仍处于 down
    .venv\\Scripts\\python.exe tools\\release_stuck_keys.py --keys p,w,space --no-mouse

说明：
    * 只发 KEYUP，不发 KEYDOWN，不会触发任何游戏动作。
    * 走 SendInput + 扫描码，和游戏（DirectInput）看到的是同一条输入栈。
    * 若释放后 --check 仍显示某键 down，说明有进程在持续按下它，需查注入源。
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_XUP = 0x0100


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("_raw", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("union",)
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]


VK_NAMES = {
    0x08: "backspace", 0x09: "tab", 0x0D: "enter", 0x10: "shift", 0x11: "ctrl",
    0x12: "alt", 0x13: "pause", 0x14: "capslock", 0x1B: "esc", 0x20: "space",
    0x21: "pageup", 0x22: "pagedown", 0x23: "end", 0x24: "home",
    0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down",
    0x2C: "printscreen", 0x2D: "insert", 0x2E: "delete",
    0x5B: "lwin", 0x5C: "rwin", 0x5D: "apps", 0x90: "numlock", 0x91: "scrolllock",
}
# 扩展键（E0 前缀），单独发，避免把普通键的 up 发成别的键
VK_EXTENDED = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2C, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D, 0x90,
}
for _c in range(0x41, 0x5B):          # A-Z
    VK_NAMES[_c] = chr(_c).lower()
for _c in range(0x30, 0x3A):          # 0-9
    VK_NAMES[_c] = chr(_c)
for _i in range(1, 13):               # F1-F12
    VK_NAMES[0x6F + _i] = "f{}".format(_i)
for _i in range(10):                  # 小键盘 0-9
    VK_NAMES[0x60 + _i] = "num{}".format(_i)

NAME_TO_VK = {v: k for k, v in VK_NAMES.items()}
NAME_TO_VK.update({"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "space": 0x20, "enter": 0x0D})


def send_key_up(vk: int) -> bool:
    scan = int(user32.MapVirtualKeyW(int(vk), 0)) or 0
    flags = KEYEVENTF_KEYUP | KEYEVENTF_SCANCODE
    if int(vk) in VK_EXTENDED:
        flags |= KEYEVENTF_EXTENDEDKEY
    # 扫描码优先；扫描码为 0（罕见）时退回 VK
    ki = KEYBDINPUT(0 if scan else int(vk), scan, flags if scan else KEYEVENTF_KEYUP, 0, 0)
    inp = INPUT(type=INPUT_KEYBOARD, ki=ki)
    return bool(user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)))


def send_mouse_up() -> int:
    sent = 0
    for flag, data in (
        (MOUSEEVENTF_LEFTUP, 0), (MOUSEEVENTF_RIGHTUP, 0), (MOUSEEVENTF_MIDDLEUP, 0),
        (MOUSEEVENTF_XUP, 1), (MOUSEEVENTF_XUP, 2),
    ):
        mi = MOUSEINPUT(0, 0, data, flag, 0, 0)
        inp = INPUT(type=INPUT_MOUSE, mi=mi)
        if user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)):
            sent += 1
    return sent


def down_keys(vks):
    return [vk for vk in vks if user32.GetAsyncKeyState(int(vk)) & 0x8000]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="释放卡住的按键/鼠标（只发 KEYUP）")
    ap.add_argument("--check", action="store_true", help="只打印当前仍处于按下状态的键，不做任何注入")
    ap.add_argument("--keys", default="", help="只释放指定键，逗号分隔（如 p,w,space,1,2）；默认全部靠用键")
    ap.add_argument("--no-mouse", action="store_true", help="不释放鼠标键")
    ap.add_argument("--quiet", action="store_true", help="只输出摘要")
    args = ap.parse_args(argv)

    if args.keys.strip():
        vks = []
        for token in args.keys.split(","):
            name = token.strip().lower()
            if not name:
                continue
            if name in NAME_TO_VK:
                vks.append(NAME_TO_VK[name])
            elif name.startswith("0x"):
                vks.append(int(name, 16))
            elif name.isdigit():
                vks.append(int(name))
            else:
                print("未知键名：{}".format(token), file=sys.stderr)
    else:
        vks = sorted(VK_NAMES)

    stuck = down_keys(vks)
    if args.check:
        if not stuck:
            print("[check] 无卡键：{} 个键全部处于 up 状态".format(len(vks)))
        else:
            print("[check] 仍处于 down：{}".format(
                ", ".join("{}(0x{:02X})".format(VK_NAMES.get(v, "?"), v) for v in stuck)))
        lmb = bool(user32.GetAsyncKeyState(0x01) & 0x8000)
        rmb = bool(user32.GetAsyncKeyState(0x02) & 0x8000)
        mmb = bool(user32.GetAsyncKeyState(0x04) & 0x8000)
        print("[check] 鼠标：左={} 右={} 中={}".format(lmb, rmb, mmb))
        return 0

    ok = 0
    for vk in vks:
        try:
            if send_key_up(vk):
                ok += 1
        except Exception as exc:                        # noqa: BLE001 - 单键失败不影响其余
            print("发送失败 {}: {}".format(vk, exc), file=sys.stderr)
    mouse_sent = 0 if args.no_mouse else send_mouse_up()

    residual = down_keys(vks)
    msg = "[release] 键盘 {}/{} 已发 KEYUP，鼠标 {} 帧".format(ok, len(vks), mouse_sent)
    if residual:
        msg += "；仍有 {} 个键为 down（{}）→ 有进程在持续按下它们".format(
            len(residual), ", ".join(VK_NAMES.get(v, hex(v)) for v in residual))
    else:
        msg += "；复检全部为 up"
    print(msg if not args.quiet else msg)
    return 1 if residual else 0


if __name__ == "__main__":
    raise SystemExit(main())
