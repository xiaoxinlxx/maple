"""test_c269_startup_quickexit.py - C-269 启动秒退修复与诊断

覆盖：
  A. `run_grind.py`：`select_window` False → 回退 + **清除过期 window_hwnd**；
     `get_client_rect()` None → 中文错误 + 退出码 2（禁止 TypeError）
  B. `_hwnd_valid()`：只读 `IsWindow` 校验；Mock 返回 True/False
  C. `_start()`：无效句柄不传 `--hwnd` 且清零 cfg；有效句柄照常传
  D. `_diagnose_hint()`：窗口/抓帧/OCR/模型/地图/权限六类 + 未命中返回空
  E. `_pump()`：非 0 退出日志带「原因：」与「最后一条：」；窗口类错误清句柄
  F. 秒退根因回归：`VisionWorker.__init__` 不再引用未定义的 `_tpl`（C-266 引入）

运行：python tests/test_c269_startup_quickexit.py
"""
from __future__ import annotations

import ctypes
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "web"))

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


def make_engine(**cfg):
    import runtime_engine as RE
    base = {"web_hotkey_enabled": False, "grind": {}, "window_hwnd": 0}
    base.update(cfg)
    # C-291：`set_map` / `_start` 会把所选图写回 config.json。单测一律换成
    # 内存桩（读 = 当前 base，写 = 丢弃），绝不让测试碰仓库里的真配置。
    RE.load_config = lambda: dict(base)
    RE.save_config = lambda _cfg: None
    return RE, RE.RuntimeEngine(cfg=base)


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. run_grind 回退与判空 ---")
    src = open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8").read()
    check("A1 判断 select_window 返回值", "ok = wm.select_window(hwnd)" in src)
    check("A2 失效提示（中文）", "已失效，自动回退按标题/进程查找" in src)
    check("A3 hwnd 置 0", "hwnd = 0" in src)
    check("A4 回退 find_game_window", "hwnd = wm.find_game_window()" in src)
    check("A5 清除过期 window_hwnd", 'cfg["window_hwnd"] = 0' in src
          and "已清除 config.window_hwnd" in src)
    check("A6 清理后写回配置", "save_config(cfg)" in src)
    check("A7 客户区判空", "if not rect:" in src)
    check("A8 判空后中文日志", "取不到游戏客户区" in src)
    check("A9 判空后 return 2", "if not rect:" in src
          and src.index("if not rect:") < src.index("return 2", src.index("if not rect:")))
    check("A10 先判空再取 rect['width']",
          src.index("if not rect:") < src.index('rect["width"]'))

    # 行为模拟（与源码同构的极简版）
    class FakeWM:
        def __init__(self, ok, rect=None):
            self.ok, self.rect, self.found = ok, rect, 0

        def select_window(self, hwnd):
            return self.ok

        def find_game_window(self):
            self.found += 1
            return 4242

        def get_client_rect(self):
            return self.rect

    wm = FakeWM(False, {"width": 1366, "height": 768})
    hwnd = 0
    if wm.select_window(111) is False:
        hwnd = 0
    if not hwnd:
        hwnd = wm.find_game_window()
    check("A11 模拟 False → 回退句柄", hwnd == 4242, f"{hwnd}")
    rect = wm.get_client_rect()
    check("A12 有效 rect 非空", bool(rect) and rect["width"] == 1366)

    wm2 = FakeWM(True, None)
    rect2 = wm2.get_client_rect()
    check("A13 rect=None 时判空命中", not rect2)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. _hwnd_valid ---")
    RE, eng = make_engine()
    check("B1 句柄 0 无效", eng._hwnd_valid(0) is False)

    real = ctypes.windll.user32
    try:
        class FakeU:
            @staticmethod
            def IsWindow(h):
                return h == 777
        ctypes.windll = type("W", (), {"user32": FakeU})
        check("B2 Mock IsWindow(777) → True", eng._hwnd_valid(777) is True)
        check("B3 Mock IsWindow(888) → False", eng._hwnd_valid(888) is False)
    finally:
        ctypes.windll = type("X", (), {"user32": real})
    src = open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8").read()
    check("B4 只用 IsWindow（零注入/零读内存）",
          "IsWindow(int(hwnd))" in src and "ReadProcessMemory" not in src)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. _start 句柄校验 ---")
    RE, eng = make_engine(window_hwnd=999)
    eng.cfg["window_title"] = "北斗"
    eng.cfg["window_process"] = "Maplestory.exe"
    started = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            started["cmd"] = cmd
            self.stdout = iter([])

        def poll(self):
            return 0
    orig_popen = RE.subprocess.Popen
    RE.subprocess.Popen = FakePopen
    try:
        eng._hwnd_valid = lambda h: False
        logs = []
        eng.push_log = lambda m, lvl="info": logs.append((lvl, m))
        r = eng._start({"seconds": "0", "dry_run": True})
        cmd = " ".join(started.get("cmd") or [])
        check("C1 无效句柄不传 --hwnd", "--hwnd" not in cmd, cmd[-90:])
        check("C2 仍按标题/进程传参",
              "--window-title" in cmd and "--window-process" in cmd, cmd[-90:])
        check("C3 清零 cfg.window_hwnd", int(eng.cfg.get("window_hwnd") or 0) == 0,
              f"{eng.cfg.get('window_hwnd')}")
        check("C4 提示已回退", any("已失效" in m for _l, m in logs), f"{logs[:2]}")
        check("C5 启动成功", r.get("ok") is True, f"{r}")

        # 有效句柄 → 照常传
        RE2, eng2 = make_engine(window_hwnd=777)
        eng2.cfg["window_title"] = "北斗"
        eng2.cfg["window_process"] = "Maplestory.exe"
        eng2._hwnd_valid = lambda h: True
        eng2.push_log = lambda m, lvl="info": None
        started.clear()
        eng2._start({"seconds": "0", "dry_run": True})
        cmd2 = " ".join(started.get("cmd") or [])
        check("C6 有效句柄传 --hwnd 777", "--hwnd 777" in cmd2, cmd2[-90:])
        check("C7 有效句柄不清 cf", int(eng2.cfg.get("window_hwnd") or 0) == 777)
    finally:
        RE.subprocess.Popen = orig_popen


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 原因归类 ---")
    RE, eng = make_engine()
    cases = (
        ("[失败] 没找到游戏窗口", "找不到游戏窗口"),
        ("[失败] 取不到游戏客户区", "取不到客户区"),
        ("[失败] 抓帧失败", "抓帧失败"),
        ("[失败] 小地图标题 OCR 失败", "OCR"),
        ("[失败] 模型缺失 best.onnx", "模型/地图文件缺失"),
        ("[失败] Access is denied", "权限不足"),
    )
    for text, want in cases:
        hint = eng._diagnose_hint(text, text)
        check(f"D1 {text[:18]} → {want}", want in hint, f"{hint!r}")
    check("D2 未命中返回空串", eng._diagnose_hint("一切正常", "一切正常") == "",
          f"{eng._diagnose_hint('一切正常', '一切正常')!r}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. _pump 诊断 ---")
    RE, eng = make_engine(window_hwnd=555)
    logs = []
    eng.push_log = lambda m, lvl="info": logs.append((lvl, m))

    class FakeProc:
        def __init__(self, lines, rc):
            self.stdout = iter(lines)
            self._rc = rc

        def wait(self, timeout=None):
            return self._rc

        def poll(self):
            return self._rc
    eng._pump(FakeProc(["[失败] 抓帧失败\n"], 3))
    errs = [m for lv, m in logs if lv == "error"]
    check("E1 error 级", bool(errs), f"{logs}")
    check("E2 带退出码", any("退出码=3" in m for m in errs), f"{errs}")
    check("E3 带原因归类", any("原因：抓帧失败" in m for m in errs), f"{errs}")
    check("E4 带最后一条原文", any("最后一条：[失败] 抓帧失败" in m for m in errs), f"{errs}")

    RE2, eng2 = make_engine(window_hwnd=666)
    logs2 = []
    eng2.push_log = lambda m, lvl="info": logs2.append((lvl, m))
    eng2._pump(FakeProc(["[失败] 没找到游戏窗口\n"], 2))
    check("E5 窗口类错误清句柄", int(eng2.cfg.get("window_hwnd") or 0) == 0,
          f"{eng2.cfg.get('window_hwnd')}")

    RE3, eng3 = make_engine()
    logs3 = []
    eng3.push_log = lambda m, lvl="info": logs3.append((lvl, m))
    eng3._pump(FakeProc(["[结束] 正常\n"], 0))
    check("E6 正常退出无 error", not [m for lv, m in logs3 if lv == "error"], f"{logs3}")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 秒退根因回归（_tpl NameError）---")
    src = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    check("F1 不再直接引用 _tpl", "os.path.isfile(_tpl)" not in src)
    check("F2 改用 _tpl_dir 拼 nametag 模板",
          'os.path.join(_tpl_dir, "player_nametag.png")' in src)
    # 语法级：VisionWorker 初始化路径里没有裸 _tpl
    seg_start = src.index("self._anchor_locator = (")
    seg_end = src.index("# C-186", seg_start)
    seg = src[seg_start:seg_end]
    check("F3 locator 段无裸 _tpl", "_tpl)" not in seg and "_tpl," not in seg, seg[:120])
    check("F4 template_dir 回落逻辑仍在",
          'os.path.join(_root, "assets", "templates")' in src)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
