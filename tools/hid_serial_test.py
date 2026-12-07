"""hid_serial_test.py —— ESP32-S3 HID 桥的串口自检 / 手动测试工具。

不需要启动 run_grind，单独验证"控制机 → 板子 → 游戏机"这条链路。

常用：
    # 1) 基本连通：ID/ST/PONG（板子没插游戏机也能测）
    .venv\\Scripts\\python.exe tools\\hid_serial_test.py --port COM3

    # 2) 敲一下 a / q，再按 down+alt（观察游戏机侧是否有反应）
    .venv\\Scripts\\python.exe tools\\hid_serial_test.py --port COM3 --keys

    # 3) 看门狗验证：按下 left 后停手，1.5s 后板子必须自己全松
    .venv\\Scripts\\python.exe tools\\hid_serial_test.py --port COM3 --watchdog

    # 4) 只听不敲：把板子回包原样打出来（排查波特率不对/线序错）
    .venv\\Scripts\\python.exe tools\\hid_serial_test.py --port COM3 --listen 5

注意：
    * 本工具与 run_grind 会抢同一个 COM 口，测的时候先把 run_grind 停掉。
    * 打开串口时 DTR/RTS 保持释放（见 `src/net/serial_hid.py` 注释），
      不会把 ESP32 按进复位/下载模式。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.net.serial_hid import SerialError, SerialTransport   # noqa: E402


def _pump(t: SerialTransport, sec: float, quiet: bool = False) -> str:
    """读 `sec` 秒，返回解码后的文本（同时打印）。"""
    end = time.time() + sec
    buf = bytearray()
    while time.time() < end:
        chunk = t.read(256)
        if not chunk:
            time.sleep(0.01)
            continue
        buf.extend(chunk)
    text = buf.decode("utf-8", "replace")
    if text and not quiet:
        for line in text.replace("\r", "").split("\n"):
            if line.strip():
                print(f"  < {line.strip()}")
    return text


def cmd_basic(t: SerialTransport) -> int:
    print("[1] 握手：ID / ST / HB")
    t.write(b"ID\n")
    text = _pump(t, 0.4)
    t.write(b"ST\n")
    text += _pump(t, 0.4)
    t.write(b"HB\n")
    text += _pump(t, 0.4)
    ok_id = "MAPLEHID" in text
    ok_st = "ST mounted=" in text
    ok_pong = "PONG" in text
    print(f"  ID={'OK' if ok_id else '缺'}  ST={'OK' if ok_st else '缺'}  PONG={'OK' if ok_pong else '缺'}")
    if not ok_id:
        print("  [x] 没收到 ID 回应：确认波特率（默认 921600）、COM 号、板子是否在跑固件")
        return 2
    return 0


def cmd_keys(t: SerialTransport) -> int:
    print("[2] 按键：a / q / down+alt（游戏机侧应能看到按键）")
    seq = [b"KD a\n", b"KU a\n", b"KD q\n", b"KU q\n",
           b"KD down\n", b"KD alt\n", b"KU alt\n", b"KU down\n", b"RA\n"]
    for pkt in seq:
        t.write(pkt)
        print(f"  > {pkt.decode().strip()}")
        _pump(t, 0.12)
    t.write(b"ST\n")
    text = _pump(t, 0.4)
    if "held=0" not in text:
        print("  [!] 结束后仍有键处于按下（ST held≠0），检查固件看门狗")
        return 3
    print("  [ok] 结束后 held=0")
    return 0


def cmd_watchdog(t: SerialTransport) -> int:
    print("[3] 看门狗：按下 left 后停手，1.5s 后固件应自动全松")
    t.write(b"KD left\n")
    _pump(t, 0.2)
    t.write(b"ST\n")
    first = _pump(t, 0.4)
    held_before = "held=0" not in first
    print(f"  按下后 held≠0：{'是' if held_before else '否（异常，按键没生效？）'}")
    print("  停手 1.8s …")
    time.sleep(1.8)
    t.write(b"ST\n")
    second = _pump(t, 0.6)
    released = "held=0" in second
    print(f"  停手后 held=0：{'是' if released else '否（看门狗没生效）'}")
    if not held_before:
        return 2
    return 0 if released else 3


def cmd_listen(t: SerialTransport, sec: float) -> int:
    print(f"[4] 纯监听 {sec:.1f}s（Ctrl+C 结束）")
    _pump(t, sec)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ESP32-S3 HID 桥 串口自检")
    ap.add_argument("--port", default=os.environ.get("MAPLE_HID_PORT", "COM3"))
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--keys", action="store_true", help="发一组按键（a/q/down+alt）")
    ap.add_argument("--watchdog", action="store_true", help="验证 1.5s 看门狗自动全松")
    ap.add_argument("--listen", type=float, default=0.0, help="只听 N 秒，不发指令")
    args = ap.parse_args()

    t = SerialTransport(args.port, args.baud)
    try:
        t.open()
    except SerialError as exc:
        print(f"[x] {exc}")
        return 1
    print(f"[ok] 已打开 {args.port} @ {args.baud}")
    rc = 0
    try:
        t.write(b"RA\n")            # 先把固件侧清干净
        _pump(t, 0.2, quiet=True)
        if args.listen > 0:
            rc = cmd_listen(t, args.listen)
        else:
            rc = cmd_basic(t)
            if args.keys and rc == 0:
                rc = cmd_keys(t)
            if args.watchdog and rc == 0:
                rc = cmd_watchdog(t)
    finally:
        try:
            t.write(b"RA\n")
            _pump(t, 0.15, quiet=True)
        except Exception:
            pass
        t.close()
        print("[ok] 已关闭串口")
    return rc


if __name__ == "__main__":
    sys.exit(main())
