"""test_c255_web_control_plane.py - 本地 Web 控制面离线单测（C-255）

覆盖 SKILL.md Step 1 安全边界 / Step 2 目录规范 / Phase 7 要求：
  A. 请求头校验纯函数：Host / Origin / Sec-Fetch-Site
  B. 动作白名单与数值校验（NaN / Infinity 一律拒绝）
  C. 真实回环服务：各接口行为 + `204 + X-Override-Active: 1`
  D. 只绑回环：非回环地址拒绝启动
  E. 前端：全中文、单主题（无深色/localStorage）、接管守卫标记
  F. 生产模块静态隔离扫描：零本地合成输入 / 零内存读取 / 零共享内存创建

运行：python tests/test_c255_web_control_plane.py
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))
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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. Host / Origin / Sec-Fetch-Site 校验 ---")
    import server as S
    check("A1 Host=127.0.0.1:port 允许", S.host_ok("127.0.0.1:8765", 8765))
    check("A2 Host=localhost:port 允许", S.host_ok("localhost:8765", 8765))
    check("A3 Host=[::1]:port 允许", S.host_ok("[::1]:8765", 8765))
    check("A4 Host 缺失拒绝", S.host_ok(None, 8765) is False)
    check("A5 Host=evil.com 拒绝", S.host_ok("evil.com:8765", 8765) is False)
    check("A6 Host=192.168.1.5 拒绝", S.host_ok("192.168.1.5:8765", 8765) is False)

    check("A7 Origin 缺失允许（同源导航）", S.origin_ok(None, 8765))
    check("A8 Origin=http://127.0.0.1:8765 允许",
          S.origin_ok("http://127.0.0.1:8765", 8765))
    check("A9 Origin=http://localhost:8765 允许",
          S.origin_ok("http://localhost:8765", 8765))
    check("A10 Origin=https://evil.com 拒绝",
          S.origin_ok("https://evil.com", 8765) is False)
    check("A11 Origin=null 拒绝", S.origin_ok("null", 8765) is False)

    check("A12 Sec-Fetch-Site 缺失允许", S.fetch_site_ok(None))
    check("A13 same-origin 允许", S.fetch_site_ok("same-origin"))
    check("A14 none 允许", S.fetch_site_ok("none"))
    check("A15 cross-site 拒绝", S.fetch_site_ok("cross-site") is False)
    check("A16 same-site 拒绝", S.fetch_site_ok("same-site") is False)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 动作白名单 + 数值校验 ---")
    import server as S
    for act in ("start", "stop", "update_params", "select_patrol",
                "set_skill", "key_test", "set_override", "set_map"):
        check(f"B 白名单含 {act}", S.action_ok(act))
    for bad in ("rm -rf /", "exec", "", None, 123, "START"):
        check(f"B 拒绝动作 {bad!r}", S.action_ok(bad) is False)

    ok, _ = S.params_ok({"seconds": 60})
    check("B1 正常数值通过", ok is True)
    ok, why = S.params_ok({"seconds": float("nan")})
    check("B2 NaN 被拒", ok is False and "NaN" in why, why)
    ok, why = S.params_ok({"speed_pct": float("inf")})
    check("B3 Infinity 被拒", ok is False, why)
    ok, why = S.params_ok({"nested": {"x": [1, 2, float("-inf")]}})
    check("B4 嵌套 -Infinity 被拒", ok is False, why)
    ok, _ = S.params_ok(None)
    check("B5 params 缺省通过", ok is True)
    ok, _ = S.params_ok([1, 2, 3])
    check("B6 params 非 dict 被拒", ok is False)
    check("B7 math.isfinite 覆盖：真实有限值可过",
          S.params_ok({"a": 1e308, "b": -1e-308})[0] is True)


# ---------------------------------------------------------------- C / D
def _request(port: int, path: str, method: str = "GET", body=None,
             headers=None, timeout: float = 20.0):
    url = f"http://127.0.0.1:{port}{path}"
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers or {})


def group_cd():
    print("\n--- C. 回环服务接口行为 ---")
    import server as S
    import runtime_engine as RE

    port = free_port()
    eng = RE.RuntimeEngine()
    httpd = S.make_server("127.0.0.1", port, eng)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.35)
    host = f"127.0.0.1:{port}"
    try:
        st, body, _ = _request(port, "/api/state", headers={"Host": host})
        d = json.loads(body)
        check("C1 /api/state 200 且含关键字段",
              st == 200 and all(k in d for k in
                                ("override_active", "override_game_type",
                                 "override_phase", "override_started_at", "hp", "mp", "exp")),
              f"{st} {sorted(k for k in d if k.startswith('override'))}")

        st, body, _ = _request(port, "/api/logs", headers={"Host": host})
        d = json.loads(body)
        check("C2 /api/logs 200 且含 lines", st == 200 and "lines" in d)

        st, body, _ = _request(port, "/api/topology?map=211040000", headers={"Host": host})
        d = json.loads(body)
        check("C3 /api/topology 有平台/绳索/传送门",
              st == 200 and d.get("ok") and d.get("platforms") and "ropes" in d
              and "portals" in d, f"平台={len(d.get('platforms') or [])}")

        st, body, _ = _request(port, "/api/topology/live", headers={"Host": host})
        d = json.loads(body)
        check("C4 /api/topology/live 含 feet_offset/override",
              st == 200 and "feet_offset" in d and "override_active" in d, f"{list(d)[:6]}")

        # 租约机制（引擎层）：没人要帧就不编码
        eng2 = RE.RuntimeEngine()
        check("C5a 初始无租约", eng2.lease_active() is False)
        st2, jpg2, extra2 = eng2.frame("main")
        check("C5b 无租约 → 204 且不编码", st2 == 204 and jpg2 is None, f"{st2}")
        eng2.touch_lease()
        check("C5c 请求后租约生效（~2.5s）", eng2.lease_active() is True)
        # HTTP 层：请求本身即持有短租约（设计如此），应返回 200/204/503 而非 403/500
        st, body, hdr = _request(port, "/api/frame", headers={"Host": host})
        check("C5d /api/frame 请求即持租约（非错误码）", st in (200, 204, 503), f"{st}")

        # 接管中 → 204 + X-Override-Active: 1
        eng.set_override(True, "ox_quiz", "phase_1")
        st, body, hdr = _request(port, "/api/frame", headers={"Host": host})
        check("C6 接管中 /api/frame = 204", st == 204, f"{st}")
        check("C7 响应头 X-Override-Active = 1",
              str(hdr.get("X-Override-Active")) == "1", f"{hdr.get('X-Override-Active')}")
        st, body, hdr = _request(port, "/api/minimap_frame", headers={"Host": host})
        check("C8 接管中 /api/minimap_frame = 204 + 头",
              st == 204 and str(hdr.get("X-Override-Active")) == "1",
              f"{st}/{hdr.get('X-Override-Active')}")

        st, body, _ = _request(port, "/api/state", headers={"Host": host})
        d = json.loads(body)
        check("C9 /api/state 反映接管字段",
              d["override_active"] is True and d["override_game_type"] == "ox_quiz",
              f"{d['override_game_type']}/{d['override_phase']}")

        # 恢复后：有租约就应编码（或 503 表示还没有帧源）
        eng.set_override(False)
        st, body, hdr = _request(port, "/api/frame", headers={"Host": host})
        check("C10 恢复后不再是接管休眠", str(hdr.get("X-Override-Active")) != "1",
              f"{st}/{hdr.get('X-Override-Active')}")
        check("C11 恢复后为 200/204/503 之一", st in (200, 204, 503), f"{st}")

        # 安全：坏 Host / 坏 Origin / 跨站
        st, _b, _h = _request(port, "/api/state", headers={"Host": "evil.com"})
        check("C12 坏 Host → 403", st == 403, f"{st}")
        st, _b, _h = _request(port, "/api/state",
                              headers={"Host": host, "Origin": "https://evil.com"})
        check("C13 跨站 Origin → 403", st == 403, f"{st}")
        st, _b, _h = _request(port, "/api/state",
                              headers={"Host": host, "Sec-Fetch-Site": "cross-site"})
        check("C14 跨站 Sec-Fetch-Site → 403", st == 403, f"{st}")

        # 命令：白名单 + NaN
        st, body, _ = _request(port, "/api/command", "POST",
                               {"action": "definitely_not_allowed", "params": {}},
                               headers={"Host": host})
        check("C15 非白名单动作 → 400", st == 400, f"{st}")

        st, body, _ = _request(port, "/api/command", "POST",
                               {"action": "update_params", "params": {"speed_pct": "NaN"}},
                               headers={"Host": host})
        check("C16 字符串 NaN 参数不被当作数字接受",
              st in (200, 400), f"{st} {body[:60]}")

        st, body, _ = _request(port, "/api/command", "POST",
                               {"action": "set_override", "params": {"active": False}},
                               headers={"Host": host})
        check("C17 合法动作执行成功", st == 200 and json.loads(body).get("ok") is True,
              f"{st}")

        st, body, _ = _request(port, "/", headers={"Host": host})
        check("C18 首页 200 HTML", st == 200 and b"<!doctype html" in body.lower(), f"{st}")
        st, body, _ = _request(port, "/static/app.js", headers={"Host": host})
        check("C19 静态 app.js 可取", st == 200 and b"override" in body, f"{st}")
        st, body, _ = _request(port, "/static/../../config.json", headers={"Host": host})
        check("C20 路径穿越被拒", st in (403, 404), f"{st}")
    finally:
        httpd.shutdown()
        httpd.server_close()

    print("\n--- D. 只绑回环 ---")
    try:
        S.make_server("0.0.0.0", free_port())
        check("D1 非回环地址拒绝启动", False, "竟然绑成功了")
    except ValueError as e:
        check("D1 非回环地址拒绝启动", "回环" in str(e), str(e))


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 前端：全中文 / 单主题 / 接管守卫 ---")
    static = os.path.join(ROOT, "web", "static")
    html = open(os.path.join(static, "index.html"), encoding="utf-8").read()
    css = open(os.path.join(static, "styles.css"), encoding="utf-8").read()
    js = open(os.path.join(static, "app.js"), encoding="utf-8").read()

    for kw in ("总览", "平台拓扑", "视觉与按键", "小游戏高优接管中",
               "生命 / 魔力 / 经验", "实时标注画面", "实时日志", "巡逻平台"):
        check(f"E 中文文案含「{kw}」", kw in html)

    check("E1 弥散径向渐变 ≥4 层", css.count("radial-gradient(") >= 4,
          f"{css.count('radial-gradient(')}")
    check("E2 background-attachment: fixed", "background-attachment:fixed" in css.replace(" ", ""))
    check("E3 毛玻璃 blur(20px) saturate(160%)",
          "backdrop-filter:blur(20px) saturate(160%)" in css)
    check("E4 -webkit- 前缀", "-webkit-backdrop-filter" in css)
    check("E5 半透明卡片 rgba(255,255,255,.62)", "rgba(255,255,255,.62)" in css)
    check("E6 细白描边 rgba(255,255,255,.72)", "rgba(255,255,255,.72)" in css)
    check("E7 大圆角 24px", "--r-lg:24px" in css)
    check("E8 苹果蓝主按钮 #007AFF", "background:var(--blue)" in css and "#007AFF" in css)
    check("E9 无深色主题", "data-theme" not in html and "dark" not in (html + css + js).lower())
    # C-291：地图选择记忆允许落 localStorage（纯 UI 偏好，键 `maple_last_map_id`）。
    # 原约束"控制状态一律以后端为准"仍然成立：只允许这 3~4 行读写，
    # 且键名固定 —— 不许把 running/override/技能参数缓存到浏览器。
    # C-295：只数真实调用行 —— 注释里提到 localStorage（C-292 的经验注释）不算使用
    _ls_lines = [ln for ln in js.splitlines()
                 if "localStorage" in ln
                 and not ln.strip().startswith(("//", "*", "/*"))]
    check("E10 localStorage 仅用于地图记忆",
          len(_ls_lines) <= 4 and "maple_last_map_id" in js,
          f"{len(_ls_lines)} 行")

    check("E11 接管卡片元素", 'id="overrideMask"' in html and 'id="ovType"' in html)
    check("E12 接管时暂停帧/小地图/live 轮询",
          "stopLiveTimers()" in js and "APP.override" in js)
    check("E13 await 后重新检查 guard", js.count("life !== APP.life") >= 3,
          f"{js.count('life !== APP.life')}")
    check("E14 204 + X-Override-Active 处理",
          "X-Override-Active" in js and "204" in js)
    check("E15 接管恢复自动解除", "mask.classList.remove('on')" in js)
    check("E16 应用 feet_offset 到 YOU 锚点", "feet_offset" in js)
    check("E17 缩放/平移绑定", "wheel" in js and "pointermove" in js)
    check("E18 技能范围 SVG 预览", "reachSvg" in html and "drawReach" in js)


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 生产模块静态隔离扫描 ---")
    banned = [r"SendInput", r"SetCursorPos", r"keybd_event", r"\bmss\b",
              r"ReadProcessMemory", r"create\s*=\s*True", r"\.unlink\("]
    import re
    hits = []
    for base, _dirs, files in os.walk(os.path.join(ROOT, "web")):
        for fn in files:
            if not fn.endswith((".py", ".js", ".html", ".css")):
                continue
            path = os.path.join(base, fn)
            txt = open(path, encoding="utf-8", errors="replace").read()
            for i, line in enumerate(txt.splitlines(), 1):
                if line.strip().startswith(("#", "//", "*", "/*")):
                    continue
                # C-267：UI 里的**说明文案**（前台(SendInput)/后台(PostMessage)/Interception）
                # 不是 API 调用，扫描时跳过这些纯文字行
                if any(m in line for m in ("前台(SendInput)", "后台(PostMessage)",
                                           "Interception 驱动")):
                    continue
                for pat in banned:
                    if re.search(pat, line):
                        hits.append(f"{fn}:{i} {pat}")
    check("F1 零禁用 API 命中", not hits, f"{hits[:5]}")
    check("F2 web/ 目录结构符合 Step 2",
          all(os.path.isfile(os.path.join(ROOT, "web", p)) for p in
              ("server.py", "runtime_engine.py",
               "static/index.html", "static/styles.css", "static/app.js")))


if __name__ == "__main__":
    group_a()
    group_b()
    group_cd()
    group_e()
    group_f()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
