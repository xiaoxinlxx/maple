"""web/server.py - 本地 Web 控制台服务端（C-255）

安全边界（SKILL.md Step 1 / Phase 7）
-------------------------------------
1. **只绑回环**：默认 `127.0.0.1`，非回环地址直接拒绝启动；
2. **请求头校验**：`Host` 必须是 `127.0.0.1[:port]` / `localhost[:port]`；
   `Origin`（若有）必须是同源回环；`Sec-Fetch-Site` 只允许 `same-origin` / `none`；
3. **动作白名单**：`/api/command` 只接受固定动作名；
4. **数值校验**：所有数值参数必须 `math.isfinite()`，`NaN` / `Infinity` 一律 400；
5. 生产模块**零**本地合成输入、零屏幕抓取库、零进程内存读取、零共享内存创建/删除
   （由 tests 的静态隔离扫描守住）。

启动：
    python web/server.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import runtime_engine as RE      # noqa: E402

STATIC_DIR = os.path.join(HERE, "static")

# ---- 动作白名单（严格） ----
ALLOWED_ACTIONS = {
    "start", "stop",
    "update_params", "select_patrol", "set_skill", "key_test",
    "set_override", "set_map",
    "pause", "resume", "toggle_pause",       # C-258
    "list_windows",                          # C-266：只读枚举窗口
}
# 允许逐字段传数值的动作（其余动作里的数值也要过 isfinite）
NUMERIC_KEYS = {
    "seconds", "home_pid", "attack_interval_sec", "level_band_px",
    "speed_pct", "teleport_distance", "feet_offset", "reach", "height", "cooldown",
}
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


# ================================================================
#  安全校验（纯函数，便于单测）
# ================================================================
def host_ok(host_header: Optional[str], port: int) -> bool:
    """`Host` 必须是回环（允许带端口）。"""
    if not host_header:
        return False
    h = host_header.strip().lower()
    if h.startswith("["):                       # [::1]:port
        h = h.split("]", 1)[0].lstrip("[")
    elif ":" in h:
        h = h.rsplit(":", 1)[0]
    return h in LOOPBACK_HOSTS


def origin_ok(origin: Optional[str], port: int) -> bool:
    """`Origin` 缺省（同源导航）或必须是回环同源。"""
    if not origin:
        return True
    o = origin.strip().lower()
    if o == "null":
        return False
    try:
        u = urllib.parse.urlparse(o)
    except ValueError:
        return False
    hostname = (u.hostname or "").lower()
    if hostname not in LOOPBACK_HOSTS:
        return False
    return True


def fetch_site_ok(value: Optional[str]) -> bool:
    """`Sec-Fetch-Site`：允许 same-origin / none（缺省视为同源回环访问）。"""
    if not value:
        return True
    return value.strip().lower() in ("same-origin", "none")


def action_ok(action: Any) -> bool:
    return isinstance(action, str) and action in ALLOWED_ACTIONS


def _walk_finite(obj: Any) -> bool:
    """递归检查所有数值都是有限值。"""
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(_walk_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_walk_finite(v) for v in obj)
    return True


def params_ok(params: Any) -> Tuple[bool, str]:
    """参数校验：必须是 dict，且所有数值有限。"""
    if params is None:
        return True, ""
    if not isinstance(params, dict):
        return False, "params 必须是对象"
    if not _walk_finite(params):
        return False, "参数含 NaN/Infinity，已拒绝"
    return True, ""


def build_engine(cfg: Optional[dict] = None) -> RE.RuntimeEngine:
    return RE.RuntimeEngine(cfg)


# ================================================================
#  HTTP
# ================================================================
class Handler(BaseHTTPRequestHandler):
    server_version = "MapleWeb/1.0"
    engine: RE.RuntimeEngine = None          # 由 make_server 注入
    port: int = 0

    # ---- 基础 ----
    def log_message(self, fmt: str, *args) -> None:      # 静默
        pass

    def _common_ok(self) -> bool:
        if not host_ok(self.headers.get("Host"), self.port):
            self._json({"ok": False, "error": "Host 未被允许（只接受回环）"}, 403)
            return False
        if not origin_ok(self.headers.get("Origin"), self.port):
            self._json({"ok": False, "error": "Origin 未被允许（只接受回环同源）"}, 403)
            return False
        if not fetch_site_ok(self.headers.get("Sec-Fetch-Site")):
            self._json({"ok": False, "error": "Sec-Fetch-Site 非法（疑似跨站）"}, 403)
            return False
        return True

    def _send(self, code: int, body: bytes, ctype: str, extra: Optional[dict] = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, obj: dict, code: int = 200, extra: Optional[dict] = None):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", extra)

    def _no_content(self, extra: Optional[dict] = None):
        self._send(204, b"", "text/plain; charset=utf-8", extra)

    # ---- GET ----
    def do_GET(self) -> None:       # noqa: N802
        if not self._common_ok():
            return
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path
        if p in ("/", "/index.html"):
            return self._static("index.html")
        if p.startswith("/static/"):
            return self._static(p[len("/static/"):])

        eng = self.engine
        if p == "/api/state":
            return self._json({"ok": True, **eng.snapshot()})
        if p == "/api/logs":
            n = 200
            try:
                n = max(1, min(400, int((q.get("limit") or ["200"])[0])))
            except ValueError:
                n = 200
            return self._json({"ok": True, "lines": eng.logs(n),
                               "tail": eng.tail_run_log(n)})
        if p == "/api/topology":
            return self._json(eng.topology((q.get("map") or [None])[0]))
        if p == "/api/maps":
            # C-288：只读地图清单（离线轻量索引；refresh=1 强制重建）
            flag = str((q.get("refresh") or ["0"])[0]).strip().lower()
            return self._json(eng.map_list(refresh=flag in ("1", "true", "yes")))
        if p == "/api/topology/live":
            return self._json(eng.live())
        if p in ("/api/frame", "/api/minimap_frame"):
            eng.touch_lease()
            stream = "minimap" if p.endswith("minimap_frame") else "main"
            status, jpeg, extra = eng.frame(stream)
            if status == 200 and jpeg:
                return self._send(200, jpeg, "image/jpeg", extra)
            if status == 503:
                return self._json({"ok": False, "error": "等待首帧"}, 503)
            return self._no_content(extra)
        return self._json({"ok": False, "error": "接口不存在"}, 404)

    # ---- POST ----
    def do_POST(self) -> None:      # noqa: N802
        if not self._common_ok():
            return
        u = urllib.parse.urlparse(self.path)
        if u.path != "/api/command":
            return self._json({"ok": False, "error": "接口不存在"}, 404)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            return self._json({"ok": False, "error": "请求体不是合法 JSON"}, 400)
        if not isinstance(body, dict):
            return self._json({"ok": False, "error": "请求体必须是对象"}, 400)
        action = body.get("action")
        if not action_ok(action):
            return self._json({"ok": False,
                               "error": f"动作不在白名单：{action!r}",
                               "allowed": sorted(ALLOWED_ACTIONS)}, 400)
        params = body.get("params")
        ok, why = params_ok(params)
        if not ok:
            return self._json({"ok": False, "error": why}, 400)
        try:
            res = self.engine.command(action, params or {})
        except Exception as e:                              # noqa: BLE001
            return self._json({"ok": False, "error": f"执行失败：{e}"}, 500)
        return self._json(res if isinstance(res, dict) else {"ok": True, "result": res})

    # ---- 静态 ----
    def _static(self, rel: str):
        rel = rel.split("?", 1)[0].lstrip("/")
        if not rel:
            rel = "index.html"
        target = os.path.normpath(os.path.join(STATIC_DIR, rel))
        if not target.startswith(STATIC_DIR + os.sep) and target != STATIC_DIR:
            return self._json({"ok": False, "error": "非法路径"}, 403)
        if not os.path.isfile(target):
            return self._json({"ok": False, "error": "文件不存在"}, 404)
        ext = os.path.splitext(target)[1].lower()
        ctype = STATIC_TYPES.get(ext, "application/octet-stream")
        try:
            with open(target, "rb") as f:
                data = f.read()
        except OSError:
            return self._json({"ok": False, "error": "读取失败"}, 500)
        return self._send(200, data, ctype)


def make_server(host: str = "127.0.0.1", port: int = 8765,
                engine: Optional[RE.RuntimeEngine] = None) -> ThreadingHTTPServer:
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"只允许绑定回环地址，收到 {host!r}")
    eng = engine if engine is not None else build_engine()

    class _H(Handler):
        pass
    _H.engine = eng
    _H.port = port
    httpd = ThreadingHTTPServer((host, port), _H)
    httpd.daemon_threads = True
    httpd.engine = eng                       # 便于测试取用
    return httpd


def main() -> int:
    ap = argparse.ArgumentParser(description="打怪控制台 Web（本地只读控制面）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    try:
        httpd = make_server(args.host, args.port)
    except ValueError as e:
        print(f"[失败] {e}")
        return 2
    print(f"[web] 控制台已启动：http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] 退出")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
