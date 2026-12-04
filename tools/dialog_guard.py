#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C-208：NPC 传话弹窗守护（测试辅助）。

背景（真机 2026-12-04 07:48~08:02，魔法密林 101000000）：
游戏内"冒险岛上有人要转告你传话"对话框**每约 2 分钟自动弹出一次**，
挡住角色铭牌（锚点定位连续失败）且打开期间锁定移动输入（走位零位移、
跳跃无效），把整条挂机链路卡死。手动 ESC 来不及（80s 实测必中招）。

用法：
    .venv/Scripts/python.exe tools/dialog_guard.py            # 前台守护，Ctrl+C 退出
    .venv/Scripts/python.exe tools/dialog_guard.py --once     # 只关一次就退出（测前清理）

实现：周期截帧，检查屏幕中央区域白色像素占比（对话框是纯白大框），
超过阈值就按 ESC。检测窗口/阈值/周期均可调，防误判（雪地等白色
背景地图请调高 --thr 或缩窗）。
"""
import argparse
import sys
import time

sys.path.insert(0, ".")  # 项目根

import cv2
import numpy as np


def grab(hwnd: int):
    from src.vision.capture import capture_hwnd
    return capture_hwnd(hwnd)


def dialog_present(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                   thr: int, ratio: float) -> bool:
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float((gray >= thr).mean()) >= ratio


def press_esc():
    from src.core.interception_driver import InterceptionDriver
    d = InterceptionDriver()
    d.press_key("esc", 60)


def main():
    ap = argparse.ArgumentParser(description="NPC 弹窗守护")
    ap.add_argument("--hwnd", type=int, default=11666988, help="游戏窗口句柄")
    ap.add_argument("--period", type=float, default=2.0, help="检测周期（秒）")
    ap.add_argument("--thr", type=int, default=225, help="白色灰度阈值")
    ap.add_argument("--ratio", type=float, default=0.42, help="白色像素占比阈值")
    ap.add_argument("--x1", type=int, default=380, help="检测窗左")
    ap.add_argument("--y1", type=int, default=240, help="检测窗上")
    ap.add_argument("--x2", type=int, default=705, help="检测窗右")
    ap.add_argument("--y2", type=int, default=375, help="检测窗下")
    ap.add_argument("--cooldown", type=float, default=3.0, help="两次 ESC 最小间隔")
    ap.add_argument("--once", action="store_true", help="只处理一次就退出")
    args = ap.parse_args()

    last_esc = 0.0
    hits = 0
    print(f"[dialog_guard] 启动 hwnd={args.hwnd} 周期={args.period}s "
          f"检测窗=({args.x1},{args.y1})-({args.x2},{args.y2}) "
          f"thr={args.thr} ratio={args.ratio}")
    while True:
        t0 = time.perf_counter()
        try:
            frame = grab(args.hwnd)
            if frame is not None and dialog_present(
                    frame, args.x1, args.y1, args.x2, args.y2,
                    args.thr, args.ratio):
                now = time.perf_counter()
                if now - last_esc >= args.cooldown:
                    press_esc()
                    last_esc = now
                    hits += 1
                    print(f"[dialog_guard] {time.strftime('%H:%M:%S')} "
                          f"检测到弹窗 → ESC（第 {hits} 次）")
                    time.sleep(0.6)
                    if args.once:
                        print("[dialog_guard] --once 完成，退出")
                        return 0
        except KeyboardInterrupt:
            print(f"[dialog_guard] 退出，共处理 {hits} 次")
            return 0
        except Exception as exc:
            print(f"[dialog_guard] 异常（忽略继续）: {exc}")
        if args.once:
            print("[dialog_guard] 未检测到弹窗，--once 退出")
            return 0
        rest = args.period - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)


if __name__ == "__main__":
    sys.exit(main())
