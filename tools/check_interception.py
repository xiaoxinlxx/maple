"""check_interception.py - Interception 驱动状态自检

Interception v1.0.1 安装的服务名是 `keyboard` / `mouse`（驱动文件 keyboard.sys / mouse.sys），
不是 `keyboard_filter`——早期版本自检写错名字会误报"未安装"。

用法：
  .venv\\Scripts\\python.exe tools\\check_interception.py
  .venv\\Scripts\\python.exe tools\\check_interception.py --test-key w
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.interception_driver import (InterceptionDriver, available,
                                          driver_dll_path, InterceptionKeyStroke,
                                          KEY_DOWN, KEY_UP)


def sc_query(name: str) -> str:
    try:
        out = subprocess.run(["sc", "query", name], capture_output=True, text=True,
                             encoding="gbk", errors="replace")
        text = (out.stdout or "") + (out.stderr or "")
        if "RUNNING" in text:
            return "RUNNING"
        if "STOPPED" in text:
            return "STOPPED"
        if "1060" in text or "不存在" in text:
            return "未安装"
        return "未知"
    except Exception as exc:
        return f"查询失败({exc})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-key", default="", help="注入一次该键（如 w）验证链路")
    args = ap.parse_args()

    print(f"dll            : {driver_dll_path() or '(未找到)'}")
    print(f"服务 keyboard  : {sc_query('keyboard')}")
    print(f"服务 mouse     : {sc_query('mouse')}")
    ok = available()
    print(f"驱动可用       : {ok}")
    if not ok:
        print("\n驱动不可用。请：")
        print("  1) 右键「安装Interception驱动.cmd」-> 以管理员身份运行")
        print("  2) 重启电脑")
        print("  3) 重新运行本脚本")
        return 2

    drv = InterceptionDriver()
    lib = drv.lib
    lib.interception_get_hardware_id.restype = ctypes.c_uint
    lib.interception_get_hardware_id.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]

    print("\n设备表（1~10）：")
    usable = []
    for d in range(1, 11):
        is_kb = lib.interception_is_keyboard(d)
        buf = ctypes.create_string_buffer(512)
        n = lib.interception_get_hardware_id(d, buf, 512)
        hid = buf.raw[:max(0, n - 2)].decode("utf-16-le", errors="ignore").strip("\x00") if n > 2 else ""
        tag = "键盘" if is_kb else "非键盘"
        print(f"  device {d:>2}: {tag}  hwid_len={n}  {hid[:48]}")
        if is_kb:
            usable.append(d)
    print(f"可用于注入的设备: {usable}")

    # 发送能力自检：向每个键盘槽发一次 Shift 的按下/抬起（无害），看返回值
    print("\n发送自检（Shift 按下+抬起，返回值=成功投递的 stroke 数）：")
    for d in usable:
        down = (InterceptionKeyStroke * 1)(InterceptionKeyStroke(code=0x2A, state=KEY_DOWN, information=0))
        up = (InterceptionKeyStroke * 1)(InterceptionKeyStroke(code=0x2A, state=KEY_UP, information=0))
        r1 = lib.interception_send(drv.context, d, down, 1)
        r2 = lib.interception_send(drv.context, d, up, 1)
        print(f"  device {d}: down->{r1}  up->{r2}   ({'OK' if r1 == 1 and r2 == 1 else '失败'})")

    if args.test_key:
        print(f"\n注入测试键 {args.test_key!r}（按下 100ms 后松开）…")
        drv.press_key(args.test_key, duration_ms=100)
        time.sleep(0.3)
        print("已发送。游戏里若有反应（角色移动/挥刀），说明整条链路通了。")

    drv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
