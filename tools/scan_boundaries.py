"""双机架构边界静态扫描（SKILL.md Step 1 / Step 8 验证门禁）。

检查项（按 SKILL.md 硬约束逐条落地，并标注本项目实际的适用性）：
  A. 生产包（`src/`、`web/`）**零内存读取**：不得出现 `ReadProcessMemory` / `OpenProcess`
     —— 内存真值工具只允许在 `tools/` 下，且不得被生产包 import。
  B. 生产包**零本地合成输入**：`SendInput` / `PostMessage` / `SetCursorPos` / `keybd_event`
     只允许出现在「本地模式适配器」白名单里（其余一律失败）。
  C. 生产包**零本地抓屏**：`BitBlt` / `mss` / `ImageGrab` / `PrintWindow` 只允许出现在
     `src/core/window.py`、`src/vision/capture.py`（本地采集适配器）里。
  D. **零 SHM 创建/写/unlink**：`SharedMemory(create=True)`、`shm.unlink()` 一律失败。
     （本项目帧走 TCP，当前没有 SHM 代码；此规则为将来接入 SHM 预留。）
  E. 视觉/采集入口已 `cv2.setNumThreads(1)`（防止 OpenCV 线程池抢核）。
  F. 键鼠收尾在 `finally` 里 release（粘键红线）。
  G. 双机模式确实短路了本地驱动：`capture_source=uvc|tcp` / `input_sink=serial|tcp` 分支存在且先于本地构造。
  H. `tools/` 下的内存/标定工具没有被生产包 import（静态隔离）。

只读扫描，不修改任何文件。退出码 0 = 全部通过，1 = 有违规。

用法：
    python tools/scan_boundaries.py
    python tools/scan_boundaries.py -v        # 打印每条命中的 file:line
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import tokenize
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROD_DIRS = ("src", "web")
TOOL_DIR = "tools"

# 允许出现本地 Win32 合成输入的「本地模式适配器」（只在 local 模式被构造）
LOCAL_INPUT_ALLOW = {
    "src/core/input_driver.py",
    "src/core/interception_driver.py",
    "src/minigame/bridge.py",
    "src/gui/app.py",
    "src/gui/system_tray.py",
    "src/engine/ladder_grab_test_runner.py",
}
# 允许出现本地抓屏的「本地采集适配器」
LOCAL_GRAB_ALLOW = {
    "src/core/window.py",
    "src/vision/capture.py",
}
# tools/ 下允许读内存的取证/QA 工具（不得被生产包 import）
MEM_TOOLS = ("beidou_mem_reader", "verify_vision_with_memory", "_elevated_run", "test_mem_verify")

PAT_INPUT = {
    "SendInput": r"\bSendInput\b",
    "PostMessage": r"\bPostMessage[AW]?\b",
    "SetCursorPos": r"\bSetCursorPos\b",
    "keybd_event": r"\bkeybd_event\b",
    "mouse_event": r"\bmouse_event\b",
}
PAT_GRAB = {
    "BitBlt": r"\bBitBlt\b",
    "PrintWindow": r"\bPrintWindow\b",
    "mss": r"\bimport\s+mss\b|\bmss\.\w+\(",
    "ImageGrab": r"\bImageGrab\b",
}
# A 类：真正的「读游戏内存」。OpenProcess 单独出现不算 ——
# 本项目用 `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` 只为查提权状态
# （UIPI 决定 SendInput/PostMessage 能不能打到客户端），不碰内存。
PAT_MEM = {
    "ReadProcessMemory": r"\bReadProcessMemory\b",
    "PROCESS_VM_READ": r"\bPROCESS_VM_READ\b",
    "ToolhelpSnapshot": r"\bCreateToolhelp32Snapshot\b",
}
PAT_SHM = {
    "SharedMemory(create=True)": r"SharedMemory\s*\([^)]*create\s*=\s*True",
    "shm.unlink()": r"\.unlink\s*\(\s*\)",
}


def _blank_spans(lines: List[str], spans: List[Tuple[int, int, int, int]]) -> List[str]:
    """把 (start_row, start_col, end_row, end_col) 覆盖的字符替换成空格，保留行号/列号。"""
    out = [list(x) for x in lines]
    for r1, c1, r2, c2 in spans:
        for r in range(r1, r2 + 1):
            i = r - 1
            if not (0 <= i < len(out)):
                continue
            a = c1 if r == r1 else 0
            b = (c2 - 1) if r == r2 else len(out[i])
            for c in range(a, min(b + 1, len(out[i]))):
                out[i][c] = " "
    return ["".join(x) for x in out]


def mask(path: str, blank_strings: bool) -> List[str]:
    """按 tokenizer 的精确位置把注释（及可选字符串）抹成空格。

    保留每行的原始长度与换行 —— 这样报出来的行号能直接对到源文件，
    也避免文档/报错文案里的关键字造成误报。
    """
    try:
        with open(path, "rb") as fh:
            src = fh.read()
    except OSError:
        return []
    text = src.decode("utf-8", "ignore")
    lines = text.splitlines()
    spans: List[Tuple[int, int, int, int]] = []
    try:
        for tok in tokenize.tokenize(io.BytesIO(src).readline):
            if tok.type == tokenize.COMMENT or (blank_strings and tok.type == tokenize.STRING):
                spans.append((tok.start[0], tok.start[1], tok.end[0], tok.end[1]))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        # 兜底：至少把整行 # 注释去掉
        return [re.sub(r"#.*$", "", ln) for ln in lines]
    return _blank_spans(lines, spans)


def iter_py(dirs) -> List[str]:
    files = []
    for root in dirs:
        base = os.path.join(ROOT, root)
        for dp, _, fns in os.walk(base):
            if "__pycache__" in dp:
                continue
            for fn in fns:
                if fn.endswith(".py"):
                    files.append(os.path.join(dp, fn))
    return files


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace("\\", "/")


def scan_patterns(files, patterns, blank_strings: bool = True
                  ) -> Dict[str, List[Tuple[str, int, str]]]:
    hits: Dict[str, List[Tuple[str, int, str]]] = {}
    for path in files:
        lines = mask(path, blank_strings)
        if not lines:
            continue
        for name, pat in patterns.items():
            rx = re.compile(pat)
            for i, line in enumerate(lines, 1):
                if rx.search(line):
                    hits.setdefault(name, []).append((rel(path), i, line.strip()[:90]))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="双机架构边界静态扫描")
    ap.add_argument("-v", "--verbose", action="store_true", help="打印每条命中的 file:line")
    args = ap.parse_args()

    prod_files = iter_py(PROD_DIRS)
    tool_files = iter_py([TOOL_DIR])
    failures: List[str] = []
    print(f"[扫描] 生产文件 {len(prod_files)} 个（{'/'.join(PROD_DIRS)}），tools/ {len(tool_files)} 个")
    print("=" * 72)

    def block(title: str, ok: bool, detail: str) -> None:
        print(f"{'[通过]' if ok else '[失败]'} {title}")
        for line in detail.splitlines():
            if line.strip():
                print(f"        {line}")
        if not ok:
            failures.append(title)

    # ---------- A. 生产包零内存读取 ----------
    mem_prod = scan_patterns(prod_files, PAT_MEM)
    mem_tool = scan_patterns(tool_files, PAT_MEM)
    prod_mem_cnt = sum(len(v) for v in mem_prod.values())
    leak = [f"{f}:{i}" for v in mem_prod.values() for f, i, _ in v]
    detail = []
    if mem_tool:
        loc = sorted({f for v in mem_tool.values() for f, _, _ in v})
        detail.append("tools/ 下允许的取证工具：" + ", ".join(loc))
    block("A 生产包零内存读取（无 ReadProcessMemory / PROCESS_VM_READ / Toolhelp 快照）",
          prod_mem_cnt == 0, "\n".join(detail) or "（生产包 0 命中）")
    if leak:
        print("        违规位置：" + ", ".join(leak[:10]))

    # ---------- B. 生产包零本地合成输入（白名单外） ----------
    inp = scan_patterns(prod_files, PAT_INPUT)
    bad_in = [(f, i, n, s) for n, v in inp.items() for f, i, s in v if f not in LOCAL_INPUT_ALLOW]
    allowed_in = sorted({f for n, v in inp.items() for f, _, _ in v if f in LOCAL_INPUT_ALLOW})
    detail = ["本地模式适配器（白名单）：" + (", ".join(allowed_in) or "无")]
    block("B 生产包零本地合成输入（白名单外不得出现 SendInput/PostMessage/SetCursorPos/keybd_event）",
          not bad_in, "\n".join(detail))
    if args.verbose or bad_in:
        for f, i, n, s in bad_in:
            print(f"        违规 {f}:{i} [{n}] {s}")
    else:
        cnt = sum(len(v) for v in inp.values())
        print(f"        白名单内命中 {cnt} 处（本地驱动实现，属预期）")

    # ---------- C. 生产包零本地抓屏（白名单外） ----------
    grab = scan_patterns(prod_files, PAT_GRAB)
    bad_grab = [(f, i, n, s) for n, v in grab.items() for f, i, s in v if f not in LOCAL_GRAB_ALLOW]
    allowed_grab = sorted({f for n, v in grab.items() for f, _, _ in v if f in LOCAL_GRAB_ALLOW})
    block("C 生产包零本地抓屏（白名单外不得出现 BitBlt/mss/ImageGrab/PrintWindow）",
          not bad_grab, "本地采集适配器（白名单）：" + (", ".join(allowed_grab) or "无"))
    if args.verbose or bad_grab:
        for f, i, n, s in bad_grab:
            print(f"        违规 {f}:{i} [{n}] {s}")

    # ---------- D. 零 SHM 创建/写/unlink ----------
    shm_prod = scan_patterns(prod_files, PAT_SHM)
    shm_tool = scan_patterns(tool_files, PAT_SHM)
    shm_cnt = sum(len(v) for v in shm_prod.values()) + sum(len(v) for v in shm_tool.values())
    block("D 零 SharedMemory(create=True) / shm.unlink()", shm_cnt == 0,
          "（本项目帧走 TCP，未使用 SHM；规则为将来预留）" if shm_cnt == 0 else "")
    if shm_cnt:
        for n, v in {**shm_prod, **shm_tool}.items():
            for f, i, s in v:
                print(f"        违规 {f}:{i} [{n}] {s}")

    # ---------- E. cv2.setNumThreads(1) 入口 ----------
    need_threads = ["src/vision/capture.py", "src/engine/grind_bot.py", "src/net/frame_source.py"]
    missing = []
    for rp in need_threads:
        p = os.path.join(ROOT, rp)
        if not os.path.isfile(p) or "setNumThreads" not in "\n".join(mask(p, False)):
            missing.append(rp)
    block("E 视觉/采集入口已 cv2.setNumThreads(1)", not missing,
          f"已设置：{', '.join(x for x in need_threads if x not in missing)}"
          + (f"；缺失：{', '.join(missing)}" if missing else ""))

    # ---------- F. 键鼠收尾在 finally 里 release ----------
    rg = os.path.join(ROOT, "tools", "run_grind.py")
    # 结构检查必须保留字符串字面量（分支条件里有 "tcp"），只剥注释
    code = "\n".join(mask(rg, False)) if os.path.isfile(rg) else ""
    has_finally = "finally:" in code
    has_release = "release_all_keys" in code
    # 要求 release_all_keys 出现在 finally 之后
    ok_f = False
    if has_finally and has_release:
        try:
            fi = code.index("finally:")
            ok_f = code.find("release_all_keys", fi) > 0
        except ValueError:
            ok_f = False
    block("F 键鼠收尾在 finally 中 release_all（防粘键）", ok_f,
          "run_grind.py: finally 内含 driver.release_all_keys" if ok_f
          else "未在 finally 中找到 release_all_keys")

    # ---------- G. 双机模式短路本地驱动 ----------
    reasons = []
    ok_g = True
    pos_wm = code.find("wm = WindowManager(")
    pos_local_drv = code.find("driver = InputDriver(")
    for mode_var, ctor, local_pos, local_name in (
        ('_cap_mode == "uvc"', "UvcFrameSource", pos_wm, "WindowManager"),
        ('_cap_mode == "tcp"', "RemoteScreenCapture", pos_wm, "WindowManager"),
        ('_sink_mode == "serial"', "SerialHidSink", pos_local_drv, "InputDriver"),
        ('_sink_mode == "tcp"', "TcpHidSink", pos_local_drv, "InputDriver"),
    ):
        pos_if = code.find(mode_var)
        pos_ctor = code.find(ctor)
        if pos_if < 0 or pos_ctor < 0:
            ok_g = False
            reasons.append(f"缺少 {mode_var} 分支或 {ctor}")
        elif local_pos < 0 or local_pos < pos_if:
            ok_g = False
            reasons.append(f"本地 {local_name} 构造点不在 {mode_var} 分支之后")
        else:
            reasons.append(f"{mode_var} → {ctor}（分支先于本地 {local_name} 构造）")
    block("G 双机模式确实短路本地驱动", ok_g, "\n".join(reasons))

    # ---------- H. 内存工具未被生产包 import ----------
    leaked = []
    for path in prod_files:
        raw = open(path, encoding="utf-8", errors="ignore").read()
        for mod in MEM_TOOLS:
            if re.search(rf"(import|from)\s+[\w.]*{mod}\b", raw):
                leaked.append(f"{rel(path)} → {mod}")
    block("H 内存/标定工具未被生产包 import", not leaked,
          "\n".join(leaked) if leaked else "生产包未 import tools/ 下的内存工具")

    # ---------- I. tools/ 侧取证工具清单（说明性） ----------
    tool_grab = scan_patterns(tool_files, PAT_GRAB)
    tool_in = scan_patterns(tool_files, PAT_INPUT)
    loc_g = sorted({f for v in tool_grab.values() for f, _, _ in v})
    loc_i = sorted({f for v in tool_in.values() for f, _, _ in v})
    print("[说明] tools/ 下取证/标定工具（允许，不进生产链路）")
    print(f"        抓屏：{', '.join(loc_g) or '无'}")
    print(f"        输入：{', '.join(loc_i) or '无'}")

    print("=" * 72)
    if failures:
        print(f"结论：未通过（{len(failures)} 项）→ {failures}")
        return 1
    print("结论：全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
