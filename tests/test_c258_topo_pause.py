"""test_c258_topo_pause.py - C-258 拓扑折线 / 暂停 / 日志节流 离线单测

覆盖：
  A. `build_topology` 用 `PlatformGraphBuilder` 建图：平台不拆散、带 `lines`、斜坡段保留
  B. `app.js` 的 `topoBounds/drawTopo` 优先用 `p.lines`（渲染真实斜坡）
  C. `grind_bot.ControlWorker`：`paused` 状态、F9 边沿触发、暂停时松键、日志
  D. Web：`pause/resume/toggle_pause` 白名单 + `snapshot()["paused"]` + 前端按钮/快捷键
  E. `climb_fsm`：扫绳 + 视野不可信 → 禁止大步起跳前修正；`start_wy` 单帧跳变不采纳
  F. `grind_bot`：跨台拦截日志 1.5s 节流
  G. 安全：web/ 生产模块零本地合成输入 / 抓屏 / 读内存

运行：python tests/test_c258_topo_pause.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. build_topology 用 PlatformGraphBuilder ---")
    import runtime_engine as RE
    entry = RE.load_map_entry("211040000")
    check("A1 拿到地图条目", isinstance(entry, dict) and bool(entry.get("footholds")))
    topo = RE.build_topology(entry)
    plats = topo["platforms"]
    check("A2 有平台", len(plats) > 0, f"{len(plats)}")
    p0 = plats[0]
    for k in ("id", "x_min", "x_max", "y", "center_x", "center_y", "length", "lines"):
        check(f"A3 平台含 {k}", k in p0, f"{sorted(p0)[:8]}")
    check("A4 lines 是折线段列表",
          isinstance(p0["lines"], list) and all(
              set(("x1", "y1", "x2", "y2")) <= set(l) for l in p0["lines"]),
          f"{len(p0['lines'])} 段")
    sloped = sum(1 for p in plats for l in p["lines"] if l["y1"] != l["y2"])
    check("A5 斜坡段被保留（y1≠y2）", sloped > 0, f"斜坡段 {sloped}")
    lines_total = sum(len(p["lines"]) for p in plats)
    fh_total = len(entry.get("footholds") or [])
    from src.engine.platform_graph import PlatformGraphBuilder as _PGB
    _g = _PGB.build_from_map_dict(entry, merge_short_platforms=True)
    _graph_lines = sum(len(getattr(n, "raw_lines", None) or []) for n in _g.nodes.values())
    check("A6 折线段与建图结果一一对账（不丢段）",
          lines_total == _graph_lines and lines_total > 0,
          f"lines={lines_total} graph={_graph_lines} footholds={fh_total}")
    # 与 PlatformGraph 的节点数一致（说明真的走了建图入口）
    from src.engine.platform_graph import PlatformGraphBuilder
    g = PlatformGraphBuilder.build_from_map_dict(entry, merge_short_platforms=True)
    check("A7 平台数 == PlatformGraph 节点数", len(plats) == len(g.nodes),
          f"{len(plats)} vs {len(g.nodes)}")
    # 不再是"每个 foothold 一段"的旧实现（旧实现平台数≈foothold 数）
    check("A8 平台已合并且远少于 foothold 数",
          len(plats) < fh_total, f"{len(plats)} < {fh_total}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. app.js 优先用 lines 绘制 ---")
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("B1 topoBounds 遍历 p.lines", "p.lines" in js and "l.x1" in js)
    check("B2 drawTopo 用 <line> 画折线", "'<line x1=\"' + px(l.x1)" in js or "px(l.x1)" in js)
    check("B3 圆角端点 stroke-linecap=round", 'stroke-linecap="round"' in js)
    check("B4 标签用 center_x/center_y", "p.center_x" in js and "p.center_y" in js)
    check("B5 无 lines 时回退 rect", "<rect x=" in js and "hasLines" in js)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. ControlWorker 暂停（F9）---")
    import inspect
    from src.engine.grind_bot import ControlWorker
    src = inspect.getsource(ControlWorker)
    check("C1 有 paused 字段", "self.paused" in src)
    check("C2 支持 cfg['pause_hotkey_vk']", 'pause_hotkey_vk' in src)
    # C-264：暂停热键统一为 F10（0x79），F9 归控制台做"启动"
    check("C3 默认 0x79（F10）", "0x79" in src, "未找到 0x79")
    check("C4 边沿触发（prev/down 比较）",
          "_pause_key_prev" in src and "if down and not prev" in src)
    check("C5 暂停时松方向键与攻击键",
          "_release_moves()" in src and "_release_attack()" in src)
    check("C6 日志文案 [pause] 检测到 F10",
          "[pause] 检测到 F10" in src and "已暂停" in src and "已恢复" in src)
    src_run = inspect.getsource(ControlWorker.run)
    check("C7 主循环里暂停跳过 _tick", "if getattr(self, \"paused\", False)" in src_run)
    check("C8 仍保留 F7/F12 分支",
          "_emergency_pressed()" in src_run and "_hotkey_pressed()" in src_run)

    # 行为：手动翻转 paused + 模拟热键边沿
    w = ControlWorker.__new__(ControlWorker)
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.paused = False
    w._pause_key_prev = False
    w._pause_log_at = 0.0
    w._pause_hotkey_vk = 0x78
    w._chase = None
    w._released = []
    w._release_moves = lambda: w._released.append("moves")
    w._release_attack = lambda: w._released.append("attack")
    seq = [False, True, True, False, True]      # 边沿：0→1 触发一次，2→3 不触发，4 再触发
    it = iter(seq)
    w._pause_hotkey_down = lambda: next(it, False)
    t0 = time.perf_counter()
    for i in range(len(seq)):
        w._poll_pause_hotkey(t0 + 0.5 * i)      # 递增时间戳，避开 0.3s 日志节流
    check("C9 两次上升沿 → 暂停后又恢复", w.paused is False, f"paused={w.paused}")
    check("C10 每次暂停都松键（1 次暂停 → 2 个释放）",
          w._released.count("moves") >= 1 and w._released.count("attack") >= 1,
          f"{w._released}")
    check("C11 日志两条（暂停/恢复各一）",
          sum(1 for m in w.logs if "[pause] 检测到 F10" in m) == 2, f"{w.logs}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. Web 暂停接口与前端 ---")
    import server as S
    import runtime_engine as RE
    for act in ("pause", "resume", "toggle_pause"):
        check(f"D1 白名单含 {act}", S.action_ok(act))
    eng = RE.RuntimeEngine()
    check("D2 snapshot 含 paused", "paused" in eng.snapshot(), f"{sorted(eng.snapshot())[:8]}")
    r1 = eng.command("pause")
    check("D3 pause → paused=True", r1.get("ok") and r1.get("paused") is True, f"{r1}")
    check("D4 snapshot 反映 paused", eng.snapshot()["paused"] is True)
    r2 = eng.command("toggle_pause")
    check("D5 toggle → 回到 False", r2.get("paused") is False, f"{r2}")
    r3 = eng.command("resume")
    check("D6 resume → False", r3.get("paused") is False)
    check("D7 写了 pause_request 文件（与主程序通信，非注入）",
          os.path.isfile(os.path.join(ROOT, "logs", "pause_request.txt")))

    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("D8 总览有暂停按钮", 'id="btnPause"' in html and "暂停" in html)
    # C-260：Esc 已移除，改为 F9 暂停/恢复 + F10 停止运行
    check("D9 快捷键提示 F9/F10（Esc 已移除）",
          "F9" in html and "F10" in html and "Esc" not in html)
    check("D10 app.js 绑定 keydown", "addEventListener('keydown'" in js)
    check("D11 输入框内不抢键",
          "INPUT" in js and "SELECT" in js and "TEXTAREA" in js and "isContentEditable" in js)
    check("D12 接管中不响应快捷键", "if (APP.override) return;" in js)
    # C-260：F9 暂停/恢复、F10 停止；全局快捷键里 Escape 分支已删
    # C-288：地图下拉框内部允许 Escape 关面板（只关列表、不 preventDefault），
    #        所以这里只看 window 的 keydown 处理器，不再全文件搜 'Escape'
    _kb = js[js.index("window.addEventListener('keydown'"):]
    if "$('#btnTopoLoad')" in _kb:
        _kb = _kb[:_kb.index("$('#btnTopoLoad')")]
    check("D13 F9 暂停、F10 停止（全局快捷键无 Escape）",
          "'F9'" in _kb and "'F10'" in _kb and "'Escape'" not in _kb)
    check("D14 按钮文案随状态切换", "恢复运行（F9）" in js)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. climb_fsm 护栏 ---")
    import inspect
    from src.engine.climb_fsm import ClimbSession
    src = inspect.getsource(ClimbSession._tick_jump)
    check("E1 扫绳+视野不可信 → 禁止大步修正",
          "禁止大步起跳前修正" in src and "_vis_untrust" in src, "未找到")
    check("E2 视野差 >45 视为不可信", "_vis_untrust = (abs(float(dxs)) > 45.0" in src)
    check("E3 只在扫绳轮次生效", "_grab_retry\", 0) or 0) > 0" in src)
    check("E4 忽略视觉绳会打标记",
          "_vis_rope_ignored" in inspect.getsource(ClimbSession))

    src_drop = inspect.getsource(ClimbSession._dropped_layer)
    check("E5 start_wy 有 ≥32px 单帧跳变过滤", ">= 32.0" in src_drop)
    check("E6 需要连续 2 帧才认账", "_start_wy_streak" in src_drop)
    check("E7 抖动时不采纳并打日志",
          "疑似观测抖动" in src_drop and "暂不采纳为基准" in src_drop)


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 跨台日志节流 ---")
    import inspect
    from src.engine.grind_bot import ControlWorker
    src = inspect.getsource(ControlWorker._approach_blocked_by_fence)
    check("F1 有 1.5s 节流", "_xfence_log_at" in src and "1.5" in src)
    check("F2 节流时累计省略次数", "_xfence_skip" in src)
    check("F3 日志说明省略条数", "同类拦截已省略" in src)


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. 安全边界（SKILL Step 1）---")
    banned = [r"SendInput", r"SetCursorPos", r"keybd_event", r"\bmss\b",
              r"ReadProcessMemory", r"create\s*=\s*True", r"\.unlink\("]
    hits = []
    for base, _d, files in os.walk(os.path.join(ROOT, "web")):
        for fn in files:
            if not fn.endswith((".py", ".js", ".html", ".css")):
                continue
            path = os.path.join(base, fn)
            for i, line in enumerate(open(path, encoding="utf-8", errors="replace")
                                    .read().splitlines(), 1):
                if line.strip().startswith(("#", "//", "*", "/*")):
                    continue
                # C-267：UI 说明文案（前台(SendInput)/后台(PostMessage)/Interception）不是 API 调用
                if any(m in line for m in ("前台(SendInput)", "后台(PostMessage)",
                                           "Interception 驱动")):
                    continue
                for pat in banned:
                    if re.search(pat, line):
                        hits.append(f"{fn}:{i} {pat}")
    check("G1 web/ 零禁用 API", not hits, f"{hits[:5]}")
    # 暂停通信只用文件，不使用信号注入/内存/输入
    eng_src = open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8").read()
    check("G2 暂停通信只写文件（零注入）",
          "pause_request.txt" in eng_src and "SendMessage" not in eng_src
          and "PostMessage" not in eng_src)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
