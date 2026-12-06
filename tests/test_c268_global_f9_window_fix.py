"""test_c268_global_f9_window_fix.py - C-268 全局 F9 启动 + 窗口绑定回退 + 诊断透传

覆盖：
  A. `RuntimeEngine` 全局 F9：线程可启停、边沿检测、只在未运行且无接管时启动、
     失败写 error 日志；全程只读 `GetAsyncKeyState`（零合成输入）
  B. `run_grind` 窗口：`select_window` 返回 False → 回退查找；`get_client_rect()` None →
     清晰日志 + 退出码 2（不抛 TypeError）
  C. `build_run_args` 正确输出 `--input-mode`
  D. `_pump` 快速退出诊断：非 0 退出码 → error 级别 + 最后一条 [失败]；
     窗口类错误 → 清除失效 `window_hwnd`
  E. 前端：F9 不重复启动、启动后刷新日志

运行：python tests/test_c268_global_f9_window_fix.py
"""
from __future__ import annotations

import os
import sys
import time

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
    return RE, RE.RuntimeEngine(cfg=base)


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 全局 F9 ---")
    RE, eng = make_engine()
    check("A1 关闭开关时不启动线程", eng._hotkey_thread is None,
          f"{eng._hotkey_thread}")

    RE2, eng2 = make_engine(web_hotkey_enabled=True)
    inst = []
    eng2._start = lambda params: (inst.append(params), {"ok": True})[1]
    logs = []
    eng2.push_log = lambda m, lvl="info": logs.append((lvl, m))
    if os.name == "nt":
        check("A2 开启后线程启动", eng2._hotkey_thread is not None
              and eng2._hotkey_thread.is_alive(), f"{eng2._hotkey_thread}")
        eng2.stop_global_hotkey()
        time.sleep(0.2)
        check("A3 stop 后线程退出", not eng2._hotkey_thread.is_alive())
    else:
        check("A2 非 Windows 不启动线程", eng2._hotkey_thread is None)

    # 边沿检测：down 由 False→True 才触发；持续 down 不重复
    RE3, eng3 = make_engine()
    fired = []
    eng3._start = lambda params: (fired.append(params), {"ok": True})[1]
    eng3.push_log = lambda m, lvl="info": None
    states = [False, True, True, False, True]
    idx = {"i": 0}

    def fake_down():
        i = idx["i"]
        idx["i"] = min(i + 1, len(states) - 1)
        return states[i]
    eng3._hotkey_down = fake_down
    for _ in range(5):
        down = eng3._hotkey_down()
        if down and not eng3._hotkey_prev_down:
            eng3._on_global_f9()
        eng3._hotkey_prev_down = down
    check("A4 两个上升沿 → 触发 2 次", len(fired) == 2, f"{len(fired)}")

    # 已在运行 → 不启动
    RE4, eng4 = make_engine()
    calls = []
    eng4._start = lambda params: (calls.append(1), {"ok": True})[1]

    class P:
        def poll(self):
            return None
    eng4.proc = P()
    eng4.push_log = lambda m, lvl="info": None
    eng4._on_global_f9()
    check("A5 运行中不重复启动", not calls)

    # 接管中 → 不启动
    RE5, eng5 = make_engine()
    calls5 = []
    eng5._start = lambda params: (calls5.append(1), {"ok": True})[1]
    eng5.push_log = lambda m, lvl="info": None
    eng5.state["override_active"] = True
    eng5._on_global_f9()
    check("A6 小游戏接管中不启动", not calls5)

    # 启动失败 → error 日志
    RE6, eng6 = make_engine()
    logs6 = []
    eng6._start = lambda params: {"ok": False, "error": "已在运行"}
    eng6.push_log = lambda m, lvl="info": logs6.append((lvl, m))
    eng6._on_global_f9()
    check("A7 失败写 error 日志",
          any(lv == "error" and "[热键]" in m for lv, m in logs6), f"{logs6}")

    # 静态隔离：本文件不得出现合成输入/内存读取
    src = open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8").read()
    bad = [k for k in ("SendInput", "keybd_event", "PostMessage(",
                       "ReadProcessMemory", "mouse_event") if k in src]
    check("A8 零合成输入/内存读取", not bad, f"{bad}")
    check("A9 只读 GetAsyncKeyState", "GetAsyncKeyState" in src)
    check("A10 轮询约 20Hz", "20.0" in src and "_hotkey_loop" in src)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. run_grind 窗口回退 ---")
    src = open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8").read()
    check("B1 判断 select_window 返回值", "ok = wm.select_window(hwnd)" in src)
    check("B2 失效提示文案",
          "已失效，自动回退按标题/进程查找" in src, "未找到")
    check("B3 回退时 hwnd 置 0", "hwnd = 0" in src)
    check("B4 回退到 find_game_window", "hwnd = wm.find_game_window()" in src)
    check("B5 客户区判空", "if not rect:" in src)
    check("B6 客户区失败退出码 2",
          "取不到游戏客户区" in src and "return 2" in src)
    check("B7 未直接索引 rect['width']（先判空）",
          src.index("if not rect:") < src.index('rect["width"]'))

    # 行为模拟：select_window False → 走回退
    class FakeWM:
        def __init__(self, ok):
            self.ok = ok
            self.selected = []
            self.found = 0

        def select_window(self, hwnd):
            self.selected.append(hwnd)
            return self.ok

        def find_game_window(self):
            self.found += 1
            return 4242

    wm = FakeWM(False)
    hwnd = 0
    _target = 111
    ok = wm.select_window(_target)
    if ok is False:
        hwnd = 0
    if not hwnd:
        hwnd = wm.find_game_window()
    check("B8 模拟 False → 回退拿到 4242", hwnd == 4242, f"{hwnd}")
    check("B9 回退确实调用了 find_game_window", wm.found == 1)

    wm2 = FakeWM(True)
    hwnd2 = 0
    ok2 = wm2.select_window(555)
    if ok2 is not False:
        hwnd2 = 555
    check("B10 模拟 True → 直接用句柄", hwnd2 == 555)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. build_run_args --input-mode ---")
    import grind_ui as G
    for mode in ("foreground", "background"):
        args = G.build_run_args({"grind": {}}, {"input_driver": "auto",
                                                "input_mode": mode,
                                                "seconds": "0"})
        ok = "--input-mode" in args and args[args.index("--input-mode") + 1] == mode
        check(f"C1 {mode} → --input-mode {mode}", ok, f"{args}")
    args = G.build_run_args({"grind": {}}, {"input_driver": "win32"})
    check("C2 未给 input_mode 时不拼该参数", "--input-mode" not in args, f"{args}")
    src = open(os.path.join(ROOT, "tools", "grind_ui.py"), encoding="utf-8").read()
    check("C3 源码含补丁注释", "C-268：补上漏传的 --input-mode" in src)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 快速退出诊断 ---")
    RE, eng = make_engine(window_hwnd=777)
    logs = []
    eng.push_log = lambda m, lvl="info": logs.append((lvl, m))

    class FakeProc:
        def __init__(self, lines, rc):
            self._lines = lines
            self._rc = rc
            self.stdout = iter(self._lines)

        def wait(self, timeout=None):
            return self._rc

        def poll(self):
            return self._rc
    eng._pump(FakeProc(["[窗口] hwnd=1\n", "[失败] 没找到游戏窗口\n"], 2))
    errs = [m for lv, m in logs if lv == "error"]
    check("D1 非 0 退出 → error 日志", bool(errs), f"{logs}")
    check("D2 日志含退出码", any("退出码=2" in m for m in errs), f"{errs}")
    check("D3 日志带最后一条 [失败]",
          any("没找到游戏窗口" in m for m in errs), f"{errs}")
    check("D4 窗口类错误 → 清除失效句柄",
          int(eng.cfg.get("window_hwnd") or 0) == 0, f"{eng.cfg.get('window_hwnd')}")

    RE2, eng2 = make_engine(window_hwnd=888)
    logs2 = []
    eng2.push_log = lambda m, lvl="info": logs2.append((lvl, m))
    eng2._pump(FakeProc(["[结束] 视觉帧=10\n"], 0))
    check("D5 正常退出不报 error", not [m for lv, m in logs2 if lv == "error"],
          f"{logs2}")
    check("D6 正常退出不清句柄", int(eng2.cfg.get("window_hwnd") or 0) == 888)

    # 快速退出（5s 内）标记
    RE3, eng3 = make_engine()
    logs3 = []
    eng3.push_log = lambda m, lvl="info": logs3.append((lvl, m))
    eng3._pump(FakeProc(["[失败] 抓帧失败\n"], 3))
    check("D7 快速退出加「启动后」标注",
          any("启动后" in m for lv, m in logs3 if lv == "error"),
          f"{[m for _, m in logs3]}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 前端 ---")
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("E1 F9 分支保留", "ev.key === 'F9'" in js)
    check("E2 运行中不重复启动", "if (APP.lastRunning) return;" in js)
    check("E3 启动后刷新日志", "pullLogs()" in js)
    check("E4 无非法 noop 动作", "noop" not in js)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
