"""window_info.py - 打印当前游戏窗口的 hwnd / PID / 客户区尺寸（只读，不发按键）

为什么需要它：
  `FindWindowW(None, "北斗")` 会命中一个**隐藏的 124x0 辅助窗口**（同一进程树里的
  其它窗口也带"北斗"标题），拿它去 `--hwnd` 只会抓到空帧。北斗重启后 PID/HWND
  一定变，标定/对账前必须先现查一遍，别复用上一轮的常量。

用法：
    .venv\\Scripts\\python.exe tools\\window_info.py
    .venv\\Scripts\\python.exe tools\\window_info.py --json

输出里 `[推荐]` 那一行就是 `MapleStoryClass` 且客户区最大的窗口，其余（服务管理器、
帮助窗口等）只是候选列表。`config.json` 的 `client_size` 应当等于这里的 `client`。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from ctypes import wintypes as w

# 与 src/core/window.py 一致：Per-Monitor DPI aware，否则拿到的客户区是被 DPI 虚拟化过的
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:                                   # noqa: BLE001  Win7/无 shcore 时降级
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:                               # noqa: BLE001
        pass

GAME_CLASS = "MapleStoryClass"
TITLE_HINT = "北斗"


def _text(hwnd: int) -> str:
    n = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _client(hwnd: int):
    rc = w.RECT()
    if not ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    return rc.right - rc.left, rc.bottom - rc.top


def list_windows(include_hidden: bool = False) -> list[dict]:
    """枚举顶层窗口里"像游戏"的那些（类名或标题命中）。"""
    u = ctypes.windll.user32
    out: list[dict] = []

    @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
    def _cb(hwnd, _lparam):
        try:
            hwnd = int(hwnd)
            cls, title = _class(hwnd), _text(hwnd)
            visible = bool(u.IsWindowVisible(hwnd))
            hit = (cls == GAME_CLASS) or (TITLE_HINT in title)
            if not hit or (not visible and not include_hidden):
                return True
            pid = w.DWORD()
            u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            size = _client(hwnd) or (0, 0)
            out.append({
                "hwnd": hwnd,
                "pid": int(pid.value),
                "class": cls,
                "title": title,
                "visible": visible,
                "iconic": bool(u.IsIconic(hwnd)),
                "client": [int(size[0]), int(size[1])],
                "is_game_class": cls == GAME_CLASS,
            })
        except Exception:                           # noqa: BLE001  枚举期间窗口销毁是常态
            return True
        return True

    u.EnumWindows(_cb, 0)
    return out


def pick_game(windows: list[dict]) -> dict | None:
    """类名 == MapleStoryClass 且客户区面积最大者；没有类名命中就退化成面积最大。"""
    def area(win: dict) -> int:
        w_, h_ = win.get("client") or (0, 0)
        return int(w_) * int(h_) if int(h_) > 0 else 0

    pool = [x for x in windows if x.get("is_game_class") and area(x) > 0]
    if not pool:
        pool = [x for x in windows if area(x) > 0]
    if not pool:
        return None
    return max(pool, key=area)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="查游戏窗口 hwnd / PID / 客户区（只读）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--all", action="store_true", help="把不可见窗口也列出来")
    args = ap.parse_args(argv)

    wins = list_windows(include_hidden=args.all)
    game = pick_game(wins)
    if args.json:
        print(json.dumps({"windows": wins, "game": game}, ensure_ascii=False, indent=2))
        return 0 if game else 1

    if not wins:
        print("[失败] 没找到类名为 MapleStoryClass 或标题含『北斗』的窗口")
        print("       请确认客户端已启动、窗口未最小化")
        return 1
    for win in sorted(wins, key=lambda x: -int(x["client"][0]) * int(x["client"][1])):
        w_, h_ = win["client"]
        tag = "游戏" if win is game else "  - "
        print(f"[{tag}] hwnd={win['hwnd']} pid={win['pid']} class={win['class']} "
              f"client={w_}x{h_} title={win['title']!r}"
              + ("  (最小化)" if win["iconic"] else ""))

    if not game:
        print("[失败] 候选里没有客户区 > 0 的窗口（可能最小化/还没进入游戏画面）")
        return 1
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "config.json")
    try:
        with open(cfg_path, encoding="utf-8-sig") as fh:
            cfg = json.load(fh)
        cs = cfg.get("client_size") or []
    except Exception:                               # noqa: BLE001
        cs = []
    w_, h_ = game["client"]
    print()
    print(f"[推荐] hwnd={game['hwnd']} pid={game['pid']} client={w_}x{h_}")
    if len(cs) >= 2 and (int(cs[0]) != w_ or int(cs[1]) != h_):
        print(f"[提示] config.json client_size={list(cs)[:2]} 与实际客户区 {w_}x{h_} 不一致"
              f" → 标定/实跑前建议同步（屏蔽区基准是 "
              f"{cfg.get('recognition_exclusion_base_size') or [1366, 768]}，会自动缩放）")
    else:
        print(f"[一致] config.json client_size={list(cs)[:2]} 与实际客户区一致")
    print()
    print("复制用：")
    print(f"  .venv\\Scripts\\python.exe tools\\beidou_mem_reader.py --pid {game['pid']} --seconds 3 --hz 2")
    print(f"  .venv\\Scripts\\python.exe tools\\verify_vision_with_memory.py --hwnd {game['hwnd']} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
