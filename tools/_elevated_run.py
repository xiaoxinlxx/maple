"""提权入口：以管理员身份依次跑内存读取与视觉对账，结果全部落盘。

只读：本脚本不修改游戏进程，只 OpenProcess(VM_READ) + ReadProcessMemory。
用 Start-Process -Verb RunAs 启动本文件即可（一次性，不影响主挂机链路）。
"""
from __future__ import annotations

import io
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def _run(tag: str, args: list[str], out_path: str) -> int:
    # 直接用文件句柄重定向：子进程一崩也能留下最后一屏输出（capture_output 会全丢）
    with open(out_path, "w", encoding="utf-8", errors="replace", buffering=1) as fh:
        fh.write(f"=== {tag} ===\n")
        fh.write("cmd: " + " ".join([PY] + args) + "\n")
        fh.write(f"admin: {_is_admin()}\n\n")
        fh.flush()
        try:
            p = subprocess.run([PY, "-u"] + args, cwd=ROOT, stdout=fh,
                               stderr=subprocess.STDOUT, timeout=300)
            code = p.returncode
        except Exception as exc:  # noqa: BLE001
            fh.write(f"\n[异常] {type(exc).__name__}: {exc}\n")
            code = -1
        fh.write(f"\nEXITCODE={code}\n")
        fh.flush()
    return code


def _is_admin() -> bool:
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    pid = sys.argv[1] if len(sys.argv) > 1 else "18356"
    hwnd = sys.argv[2] if len(sys.argv) > 2 else "4524322"
    secs = sys.argv[3] if len(sys.argv) > 3 else "30"
    only = sys.argv[4] if len(sys.argv) > 4 else ""

    if only == "mem-loop":
        # 反作弊/安全软件大约每 5 秒清理一次持有游戏句柄的进程：实测单进程跑到
        # 4.8~5.5 秒必被杀（0 条报错、无 traceback）。这里改成"短段 + 每段新进程"，
        # 每段 4 秒，被杀了也不影响下一段，总覆盖时长由段数决定。
        seg = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
        rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 8
        out = os.path.join(ROOT, "logs", "mem_truth.jsonl")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(f"# mem-loop admin={_is_admin()} seg={seg}s rounds={rounds}\n")
            fh.flush()
        for i in range(rounds):
            _run(
                f"内存真值 第{i + 1}/{rounds} 段",
                [
                    os.path.join(ROOT, "tools", "beidou_mem_reader.py"),
                    "--pid", pid, "--seconds", str(seg), "--hz", "10", "--json",
                ],
                os.path.join(ROOT, "logs", f"_mem_seg{i}.txt"),
            )
            # 汇入总文件（去掉段头与统计行，只留 JSON 行）
            try:
                with open(os.path.join(ROOT, "logs", f"_mem_seg{i}.txt"),
                          encoding="utf-8", errors="replace") as src, \
                        open(out, "a", encoding="utf-8") as dst:
                    for line in src:
                        s = line.strip()
                        if s.startswith("{") and s.endswith("}"):
                            dst.write(s + "\n")
            except Exception as exc:  # noqa: BLE001
                with open(out, "a", encoding="utf-8") as dst:
                    dst.write(f"# seg{i} merge error: {exc}\n")
        with open(os.path.join(ROOT, "logs", "_elevated_done.flag"), "w", encoding="utf-8") as fh:
            fh.write("mem-loop done")
        return 0

    if only == "mem-only":
        # 两段式第一段：只读内存，输出 JSONL 供普通权限侧按 ts 对齐
        _run(
            "离线内存真值",
            [
                os.path.join(ROOT, "tools", "beidou_mem_reader.py"),
                "--pid", pid, "--seconds", secs, "--hz", "10", "--json",
            ],
            os.path.join(ROOT, "logs", "mem_live.jsonl"),
        )
        with open(os.path.join(ROOT, "logs", "_elevated_done.flag"), "w", encoding="utf-8") as fh:
            fh.write("mem-only done")
        return 0

    if only != "verify-only":
        _run(
            "内存读取探针",
            [
                os.path.join(ROOT, "tools", "beidou_mem_reader.py"),
                "--pid", pid, "--seconds", "5", "--hz", "2", "--json", "--mobs",
            ],
            os.path.join(ROOT, "logs", "mem_probe.txt"),
        )
    _run(
        "视觉↔内存对账",
        [
            os.path.join(ROOT, "tools", "verify_vision_with_memory.py"),
            "--duration", secs, "--hz", "10", "--hwnd", hwnd,
            "--out", os.path.join(ROOT, "logs", "verify_mem_test.jsonl"),
            "--summary-out", os.path.join(ROOT, "logs", "verify_mem_summary.json"),
        ],
        os.path.join(ROOT, "logs", "verify_mem_report.txt"),
    )
    with open(os.path.join(ROOT, "logs", "_elevated_done.flag"), "w", encoding="utf-8") as fh:
        fh.write("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
