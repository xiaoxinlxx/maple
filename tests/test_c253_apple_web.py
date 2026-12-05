"""test_c253_apple_web.py - C-253 Web 控制台（Apple Glass 单主题）离线单测

覆盖：
  A. 单主题：页面对 Apple Glass 的关键 CSS 特征齐备（弥散径向渐变、backdrop-filter、
     细白描边、大圆角、胶囊按钮、苹果字体栈、深炭灰文字）
  B. **没有**旧双主题残留：无 localStorage、无主题切换按钮/变量、无 ios/cyberpunk 字样
  C. 三个页面 + 关键卡片/弹窗结构（Overview、Vision & Keys、Platform Topology、测谎提示、小地图 dialog）
  D. HTTP API：`/`、`/api/status`、`/api/topology`、`/api/topology/live`、`/api/dialog`、
     `/api/minimap`；拓扑聚合与 UI 所需字段（platforms/ropes/edges/names）
  E. 控制台（tkinter）也已收敛为单主题 apple

运行：python tests/test_c253_apple_web.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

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


# ---------------------------------------------------------------- A / B
def group_ab(html: str):
    print("\n--- A. Apple Glass 关键样式 ---")
    check("A1 有 radial-gradient", "radial-gradient(" in html)
    check("A2 弥散光斑 ≥4 层", html.count("radial-gradient(") >= 4,
          f"{html.count('radial-gradient(')}")
    check("A3 background-attachment: fixed", "background-attachment:fixed" in html.replace(" ", ""))
    check("A4 毛玻璃 backdrop-filter blur", "backdrop-filter:blur(20px) saturate(160%)" in html)
    check("A5 -webkit-backdrop-filter 兼容", "-webkit-backdrop-filter" in html)
    check("A6 半透明白卡片 rgba(255,255,255,.56", "rgba(255,255,255,.56)" in html
          or "rgba(255, 255, 255, 0.56)" in html)
    check("A7 细白描边 rgba(255,255,255,.75)", "rgba(255,255,255,.75)" in html)
    check("A8 大圆角 20~24px", "--radius:22px" in html and "--radius-sm:14px" in html)
    check("A9 胶囊圆角 9999px", "9999px" in html)
    check("A10 轻阴影 0 8px 24px rgba(30,41,59,.04)",
          "0 8px 24px rgba(30,41,59,.04)" in html)
    check("A10b 按钮蓝底白字（C-254）",
          "background:var(--blue);color:#fff" in html.replace("\n", "")
          or "button.act{\n  font:inherit;font-weight:600;cursor:pointer;border:0;padding:11px 24px;"
             "border-radius:9999px;\n  background:var(--blue);color:#fff;" in html)
    check("A10c Tab 也是蓝底白字", "color:#fff; background:rgba(0,122,255,.55)" in html
          or "background:rgba(0,122,255,.55)" in html)
    check("A11 字体栈含黑体（C-254）", '"SimHei"' in html and '"黑体"' in html)
    check("A11b 仍保留系统字体回退", "-apple-system" in html and "PingFang SC" in html)
    check("A12 深炭灰 #1D1D1F", "#1D1D1F" in html)
    check("A13 次级灰 #6E6E73", "#6E6E73" in html)
    check("A14 苹果蓝 #007AFF", "#007AFF" in html)
    check("A15 过渡动画 transition:all .2s", "transition:all .2s ease" in html.replace("  ", " "))
    check("A16 暖杏/柔绿/淡粉/灰蓝四色都在", all(
        c in html.lower() for c in ("255,208,160", "176,226,190", "255,190,214", "178,214,255")),
        "缺色")

    print("\n--- B. 无旧双主题残留 ---")
    check("B1 无 localStorage", "localStorage" not in html)
    check("B2 无 sessionStorage", "sessionStorage" not in html)
    check("B3 无主题切换按钮/变量", "theme-toggle" not in html and "setTheme" not in html)
    check("B4 无 ios/cyberpunk 字样", "cyberpunk" not in html.lower()
          and "ios 浅色" not in html)
    check("B5 无 data-theme 属性", "data-theme" not in html)


# ---------------------------------------------------------------- C
def group_c(html: str):
    print("\n--- C. 页面与结构 ---")
    for name, kw in (("Overview", 'id="page-overview"'),
                     ("Vision & Keys", 'id="page-vision"'),
                     ("Platform Topology", 'id="page-topology"')):
        check(f"C {name} 存在", kw in html)
    check("C4 顶部三个 Tab", html.count('class="tab') >= 3, f"{html.count('class=\"tab')}")
    check("C5 测谎/弹窗提示卡片", 'id="hint"' in html and "测谎" in html)
    check("C6 小地图放大 dialog", "dlg-mini" in html and "<dialog" in html)
    check("C7 拓扑 SVG 容器", 'id="topo"' in html and "<svg" in html)
    check("C8 角色标识（已汉化为「角色」）", ">角色</text>" in html or "角色位置" in html)
    check("C9 寻路路径色（琥珀）", "#FF9F0A" in html)
    check("C10 轮询 /api/topology/live", "/api/topology/live" in html)
    check("C11 调用 /api/topology", "/api/topology?map=" in html)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. HTTP API ---")
    import grind_web as W
    port = 8793
    httpd = W.serve("127.0.0.1", port)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    time.sleep(0.35)

    def get(path, timeout=90):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.status, r.read()

    try:
        st, body = get("/")
        html = body.decode("utf-8")
        check("D1 GET / 200", st == 200, f"{st}")
        check("D2 返回 HTML", html.lstrip().startswith("<!doctype html"))
        check("D3 中文文案（无 Apple Glass 英文）",
              "打怪控制台" in html and "Apple Glass" not in html)

        st2, b2 = get("/api/status")
        d2 = json.loads(b2)
        check("D4 /api/status 200 且含 running",
              st2 == 200 and "running" in d2, f"{d2}")

        st3, b3 = get("/api/topology?map=211040000")
        d3 = json.loads(b3)
        check("D5 /api/topology 可用", st3 == 200 and d3.get("ok") is True,
              f"ok={d3.get('ok')}")
        check("D6 有平台数据", len(d3.get("platforms") or []) > 0,
              f"{len(d3.get('platforms') or [])}")
        check("D7 平台字段完整",
              all(k in (d3["platforms"][0]) for k in ("id", "x_min", "x_max", "y", "length")))
        check("D8 有绳数据", len(d3.get("ropes") or []) > 0, f"{len(d3.get('ropes') or [])}")
        check("D9 有连边数据", "edges" in d3)

        st4, b4 = get("/api/topology/live")
        d4 = json.loads(b4)
        check("D10 /api/topology/live 200 且含 ok", st4 == 200 and "ok" in d4, f"{d4}")

        st5, b5 = get("/api/dialog")
        d5 = json.loads(b5)
        check("D11 /api/dialog 200 且含 active", st5 == 200 and "active" in d5, f"{d5}")

        st6, b6 = get("/api/minimap?map=211040000")
        check("D12 /api/minimap 返回 PNG",
              st6 == 200 and b6[:8] == b"\x89PNG\r\n\x1a\n", f"{st6} {len(b6)}B")

        try:
            get("/api/nope")
            _code = 200
        except Exception as e:      # noqa: BLE001
            _code = getattr(e, "code", 0) or 0
        check("D13 未知路径 404", _code == 404, f"{_code}")
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. tkinter 控制台也收敛为单主题 ---")
    import grind_ui as G
    check("E1 只有 apple 一套主题", len(G.THEMES) == 1 and "apple" in G.THEMES,
          f"{list(G.THEMES)}")
    check("E2 DEFAULT_THEME=apple", G.DEFAULT_THEME == "apple", G.DEFAULT_THEME)
    check("E3 没有 theme_names() 双主题列表", len(G.theme_names()) == 1,
          f"{G.theme_names()}")
    src = open(os.path.join(ROOT, "tools", "grind_ui.py"), encoding="utf-8").read()
    _code_lines = [ln for ln in src.split("\n") if not ln.strip().startswith("#")]
    check("E4 不再持久化 ui_theme",
          not any('cfg["ui_theme"]' in ln for ln in _code_lines),
          f"{[ln.strip() for ln in _code_lines if 'ui_theme' in ln][:2]}")
    check("E5 不再有主题下拉 cmb_theme", "cmb_theme" not in src)


if __name__ == "__main__":
    import grind_web as W
    page = W.PAGE
    group_ab(page)
    group_c(page)
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
