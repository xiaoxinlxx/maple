"""grind_web.py - 本地 Web 控制台（Apple Glassmorphism 单一主题，零第三方依赖）

C-253：把控制台前端统一成「苹果风毛玻璃」单主题（取消 iOS/赛博朋克双主题切换），
页面结构与后端 API：

    GET  /                        ← 单页（Overview / Vision & Keys / Platform Topology）
    GET  /api/status              运行状态（是否在跑、已运行秒数、最后状态）
    GET  /api/topology?map=ID     地图拓扑（平台 + 连边，来自 assets/maps_offline.json）
    GET  /api/topology/live       实时位置（来自 logs/last_run.json，缺失返回 ok=false）
    GET  /api/dialog              测谎/弹窗接管状态（来自最近一次运行日志）
    POST /api/start               启动 run_grind.py（参数同控制台）
    POST /api/stop                停止（terminate → 兜底 kill）

启动：
    python tools/grind_web.py --port 8756
浏览器打开 http://127.0.0.1:8756

设计约束（与 tkinter 控制台一致）：
- 只有一套主题（`APPLE`），**没有** localStorage / 主题切换按钮；
- 所有取数都是只读的，不起第二个控制环；启停走 `subprocess.Popen`。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

OFFLINE_PATH = os.path.join(ROOT, "assets", "maps_offline.json")
LAST_RUN = os.path.join(ROOT, "logs", "last_run.json")
RUN_GRIND = os.path.join(ROOT, "tools", "run_grind.py")

# ---------------------------------------------------------------- 单主题色板
APPLE: Dict[str, str] = {
    "name": "Apple Glass",
    "text": "#1D1D1F",
    "text_dim": "#6E6E73",
    "blue": "#007AFF",
    "green": "#34C759",
    "red": "#FF3B30",
    "amber": "#FF9F0A",
    "stroke": "rgba(255, 255, 255, 0.75)",
    "card": "rgba(255, 255, 255, 0.58)",
    "card_hi": "rgba(255, 255, 255, 0.68)",
    "shadow": "0 8px 24px rgba(30, 41, 59, 0.04)",
}


# ================================================================
#  拓扑数据（只读，供 /api/topology 用）
# ================================================================
def load_offline_map(map_id: str, path: str = OFFLINE_PATH) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    entry = data.get(str(map_id))
    return entry if isinstance(entry, dict) else None


def build_platforms(entry: dict) -> List[dict]:
    """把 footholds 聚成「平台」（按 piece/prev/next 链 + 同 y 相邻合并）。

    这只是**可视化用**的轻量聚合，不参与寻路；寻路仍由 PlatformGraph 负责。
    """
    fhs = entry.get("footholds") or []
    used = set()
    plats: List[dict] = []
    by_id = {f.get("id"): f for f in fhs}
    for f in fhs:
        fid = f.get("id")
        if fid in used:
            continue
        # 顺着 next 串起来
        chain, cur = [], f
        seen = set()
        while cur is not None and cur.get("id") not in seen:
            seen.add(cur.get("id"))
            used.add(cur.get("id"))
            chain.append(cur)
            nxt = cur.get("next")
            cur = by_id.get(nxt) if nxt else None
            if cur is not None and abs(int(cur.get("y1", 0)) - int(f.get("y1", 0))) > 24:
                break          # 高度突变视为另一段
        xs = [int(c.get("x1", 0)) for c in chain] + [int(c.get("x2", 0)) for c in chain]
        ys = [int(c.get("y1", 0)) for c in chain] + [int(c.get("y2", 0)) for c in chain]
        if not xs:
            continue
        plats.append({
            "id": len(plats) + 1,
            "x_min": min(xs), "x_max": max(xs),
            "y": min(ys),
            "length": max(xs) - min(xs),
            "pieces": [c.get("id") for c in chain],
        })
    ropes = [{"x": int(r.get("x", 0)), "y1": int(r.get("y1", 0)), "y2": int(r.get("y2", 0)),
              "id": r.get("id")} for r in (entry.get("ladderRopes") or [])]
    return [{"platforms": plats, "ropes": ropes,
             "name": entry.get("name") or "", "id": entry.get("id")}]


_ENTRY_CACHE: Dict[str, Optional[dict]] = {}


def _client_root() -> str:
    try:
        import grind_ui as G
        return str(G.load_config().get("client_root") or "")
    except Exception:
        return ""


def map_entry(map_id: str) -> Optional[dict]:
    """离线库优先；没有就走客户端 `.img` 提取（C-248 的模块），结果进程内缓存。"""
    key = str(map_id)
    if key in _ENTRY_CACHE:
        return _ENTRY_CACHE[key]
    entry = load_offline_map(key)
    if entry is None:
        root = _client_root()
        if root and os.path.isdir(root):
            try:
                import extract_retro_maps as X
                raw = X.load_wz_map(root, int(key))
                entry = X.normalize_map(raw, map_id=int(key))
            except Exception:
                entry = None
    _ENTRY_CACHE[key] = entry
    return entry


def topology_payload(map_id: str) -> dict:
    entry = map_entry(map_id)
    if entry is None:
        return {"ok": False, "map": map_id, "error": "地图不在 assets/maps_offline.json"}
    agg = build_platforms(entry)[0]
    plats = agg["platforms"]
    # 连边：同平台段之间按爬绳跨 y 关联（可视化用）
    edges = []
    for r in agg["ropes"]:
        lo = [p for p in plats if abs(p["y"] - r["y2"]) <= 120]
        hi = [p for p in plats if abs(p["y"] - r["y1"]) <= 120]
        lo.sort(key=lambda p: abs(p["x_min"] + p["x_max"] - 2 * r["x"]))
        hi.sort(key=lambda p: abs(p["x_min"] + p["x_max"] - 2 * r["x"]))
        if lo and hi and lo[0]["id"] != hi[0]["id"]:
            edges.append({"from": lo[0]["id"], "to": hi[0]["id"], "rope_x": r["x"]})
    vr = entry.get("vrBounds") or {}
    return {"ok": True, "map": map_id, "name": agg["name"],
            "platforms": plats, "ropes": agg["ropes"], "edges": edges,
            "bounds": {"left": vr.get("left"), "right": vr.get("right"),
                       "top": vr.get("top"), "bottom": vr.get("bottom")}}


def live_payload() -> dict:
    if not os.path.isfile(LAST_RUN):
        return {"ok": False}
    try:
        with open(LAST_RUN, encoding="utf-8-sig") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {"ok": False}
    return {"ok": True,
            "world_x": d.get("world_x"), "world_y": d.get("world_y"),
            "platform_id": d.get("platform_id"), "state": d.get("state"),
            "ts": d.get("ts") or d.get("time") or ""}


def dialog_payload() -> dict:
    """测谎小游戏/弹窗接管提示：扫最近一次 grind 日志尾部。"""
    try:
        logs = [os.path.join(ROOT, "logs", n) for n in os.listdir(os.path.join(ROOT, "logs"))
                if n.startswith("grind_") and n.endswith(".log")]
        logs.sort(key=os.path.getmtime, reverse=True)
        if not logs:
            return {"active": False}
        with open(logs[0], encoding="utf-8", errors="replace") as f:
            tail = f.readlines()[-400:]
        hits = [l.strip() for l in tail if "测谎" in l or "[dialog]" in l]
        return {"active": bool(hits), "last": hits[-1] if hits else "",
                "log": os.path.basename(logs[0])}
    except OSError:
        return {"active": False}


# ================================================================
#  运行控制（复用控制台的纯函数）
# ================================================================
class Runner:
    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.started_at = 0.0
        self.last_state = "-"
        self._lock = threading.Lock()

    def status(self) -> dict:
        running = self.proc is not None and self.proc.poll() is None
        if not running and self.proc is not None:
            self.proc = None
        return {"running": running,
                "elapsed": int(time.time() - self.started_at) if running else 0,
                "state": self.last_state,
                "pid": getattr(self.proc, "pid", None) if running else None}

    def start(self, opts: dict) -> dict:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": "已有进程在运行"}
            try:
                import grind_ui as G
                cfg = G.load_config()
                ui = {
                    "dry_run": bool(opts.get("dry_run", True)),
                    "preview": bool(opts.get("preview", False)),
                    "seconds": str(opts.get("seconds") or "60"),
                    "map_id": str(opts.get("map_id") or ""),
                    "home_pid": str(opts.get("home_pid") or ""),
                    "grind_mode": str(opts.get("grind_mode") or cfg.get("grind", {}).get("mode") or "patrol"),
                    "input_driver": "interception",
                }
                G.apply_ui_config(cfg, ui)
                args = G.build_run_args(cfg, ui)
            except Exception as e:      # noqa: BLE001
                return {"ok": False, "error": f"参数错误：{e}"}
            py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
            if not os.path.isfile(py):
                py = sys.executable
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                self.proc = subprocess.Popen(
                    [py, RUN_GRIND] + args, cwd=ROOT,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env=env, creationflags=flags)
            except Exception as e:      # noqa: BLE001
                return {"ok": False, "error": f"启动失败：{e}"}
            self.started_at = time.time()
            if not ui["dry_run"]:
                self.last_state = "实跑中"
            else:
                self.last_state = "干跑中"
            return {"ok": True, "cmd": " ".join([py, RUN_GRIND] + args)}

    def stop(self) -> dict:
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = None
                return {"ok": True, "note": "没有在跑的进程"}
            try:
                self.proc.terminate()
            except Exception:
                pass
            for _ in range(60):
                if self.proc.poll() is not None:
                    break
                time.sleep(0.1)
            else:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
            self.last_state = "空闲"
            return {"ok": True}


RUNNER = Runner()


# ================================================================
#  前端（单主题 · Apple Glassmorphism）
# ================================================================
PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>打怪控制台</title>
<style>
:root{
  --text:#1D1D1F; --dim:#6E6E73; --blue:#007AFF; --green:#34C759; --red:#FF3B30; --amber:#FF9F0A;
  --stroke:rgba(255,255,255,.75);
  --card:rgba(255,255,255,.56); --card-hi:rgba(255,255,255,.68);
  --shadow:0 8px 24px rgba(30,41,59,.04);
  --radius:22px; --radius-sm:14px;
}
*{box-sizing:border-box}
html,body{height:100%}
body{
  margin:0; color:var(--text);
  font-family:"SimHei","黑体","Heiti SC",-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
  font-size:14px; line-height:1.5; -webkit-font-smoothing:antialiased;
  background-color:#F4F3EF;
  background-image:
    radial-gradient(760px 620px at 6% 4%, rgba(255,208,160,.55), rgba(255,208,160,0) 62%),
    radial-gradient(820px 660px at 96% 10%, rgba(178,214,255,.52), rgba(178,214,255,0) 64%),
    radial-gradient(900px 720px at 12% 96%, rgba(176,226,190,.50), rgba(176,226,190,0) 66%),
    radial-gradient(880px 700px at 88% 92%, rgba(255,190,214,.50), rgba(255,190,214,0) 66%),
    radial-gradient(1200px 900px at 52% 48%, rgba(226,232,240,.55), rgba(226,232,240,0) 70%),
    linear-gradient(160deg,#F7F6F2 0%,#F2F4F7 55%,#F6F3F1 100%);
  background-attachment:fixed; background-repeat:no-repeat;
}
.wrap{max-width:1240px;margin:0 auto;padding:26px 22px 60px}
header.bar{
  position:sticky; top:14px; z-index:20; display:flex; align-items:center; gap:14px;
  padding:12px 18px; border-radius:9999px;
  background:var(--card-hi); border:1px solid var(--stroke); box-shadow:var(--shadow);
  backdrop-filter:blur(20px) saturate(160%); -webkit-backdrop-filter:blur(20px) saturate(160%);
}
.brand{font-weight:600;font-size:15px;letter-spacing:.2px}
.brand span{color:var(--dim);font-weight:500;margin-left:8px;font-size:12px}
.tabs{display:flex;gap:8px;margin-left:auto}
.tab{
  border:0;cursor:pointer;padding:9px 20px;border-radius:9999px;font:inherit;font-weight:600;
  color:#fff; background:rgba(0,122,255,.55); transition:all .2s ease;
}
.tab:hover{background:var(--blue);transform:translateY(-1px)}
.tab.on{background:var(--blue);color:#fff;box-shadow:0 6px 18px rgba(0,122,255,.28)}
.pill{
  padding:6px 14px;border-radius:9999px;font-size:12px;font-weight:600;
  background:rgba(52,199,89,.16);color:#1B7F3B;border:1px solid rgba(52,199,89,.28);
}
.pill.idle{background:rgba(110,110,115,.14);color:var(--dim);border-color:rgba(110,110,115,.22)}
.pill.run{background:rgba(0,122,255,.14);color:#0057C2;border-color:rgba(0,122,255,.28)}
.grid{display:grid;gap:18px;margin-top:20px}
.card{
  padding:20px 22px;border-radius:var(--radius);
  background:var(--card); border:1px solid var(--stroke); box-shadow:var(--shadow);
  backdrop-filter:blur(20px) saturate(160%); -webkit-backdrop-filter:blur(20px) saturate(160%);
  transition:all .2s ease;
}
.card:hover{background:var(--card-hi)}
.card h2{margin:0 0 12px;font-size:14px;font-weight:600;letter-spacing:.2px}
.card h2 small{color:var(--dim);font-weight:500;margin-left:8px}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
label.f{display:flex;flex-direction:column;gap:6px;font-size:12px;color:var(--dim)}
input,select{
  font:inherit;color:var(--text);padding:10px 14px;border-radius:12px;
  border:1px solid rgba(255,255,255,.9); background:rgba(255,255,255,.62);
  outline:none;transition:all .2s ease;min-width:120px;
  backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);
}
input:focus,select:focus{border-color:rgba(0,122,255,.55);background:#fff;
  box-shadow:0 0 0 4px rgba(0,122,255,.12)}
button.act{
  font:inherit;font-weight:600;cursor:pointer;border:0;padding:11px 24px;border-radius:9999px;
  background:var(--blue);color:#fff;box-shadow:0 8px 20px rgba(0,122,255,.20);
  transition:all .2s ease;
}
button.act:hover{background:#0A84FF;transform:translateY(-1px)}
button.act.primary{background:var(--blue);color:#fff;box-shadow:0 8px 20px rgba(0,122,255,.24)}
button.act.primary:hover{background:#0A84FF}
button.act.danger{background:var(--blue);color:#fff}
button.act.danger:hover{background:#0A84FF}
button.act:disabled{opacity:.42;cursor:not-allowed;transform:none;box-shadow:none}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.kv .cell{padding:14px 16px;border-radius:var(--radius-sm);background:rgba(255,255,255,.55);
  border:1px solid rgba(255,255,255,.8)}
.kv .k{font-size:12px;color:var(--dim)}
.kv .v{font-size:19px;font-weight:600;margin-top:4px;font-variant-numeric:tabular-nums}
.badge{display:inline-flex;align-items:center;gap:6px;padding:4px 12px;border-radius:9999px;
  font-size:12px;font-weight:600;background:rgba(255,255,255,.66);border:1px solid var(--stroke)}
.badge.b{color:#0057C2;background:rgba(0,122,255,.12)}
.badge.g{color:#1B7F3B;background:rgba(52,199,89,.14)}
.badge.r{color:#B42318;background:rgba(255,59,48,.12)}
#topo{width:100%;height:440px;border-radius:18px;overflow:hidden;
  background:rgba(255,255,255,.42);border:1px solid rgba(255,255,255,.8)}
#topo svg{display:block;width:100%;height:100%}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:10px;font-size:12px;color:var(--dim)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
dialog.glass{
  border:1px solid var(--stroke);border-radius:24px;padding:0;max-width:min(92vw,880px);
  background:rgba(255,255,255,.72);box-shadow:0 20px 60px rgba(30,41,59,.12);
  backdrop-filter:blur(24px) saturate(170%);-webkit-backdrop-filter:blur(24px) saturate(170%);
}
dialog.glass::backdrop{background:rgba(24,28,36,.18);backdrop-filter:blur(2px)}
dialog.glass .dh{display:flex;align-items:center;gap:10px;padding:16px 20px;
  border-bottom:1px solid rgba(255,255,255,.7)}
dialog.glass .db{padding:16px 20px}
dialog.glass img{width:100%;border-radius:14px;image-rendering:pixelated;background:#fff}
.hint{
  margin-top:14px;padding:14px 18px;border-radius:18px;display:none;
  background:rgba(255,159,10,.12);border:1px solid rgba(255,159,10,.32);color:#8A4B00;
}
.hint.on{display:block}
.hint b{color:#6E3A00}
.hide{display:none !important}
footer{margin-top:26px;color:var(--dim);font-size:12px;text-align:center}
</style></head>
<body>
<div class="wrap">
  <header class="bar">
    <div class="brand">打怪控制台 <span>本地控制台</span></div>
    <div class="tabs">
      <button class="tab on" data-page="overview">总览</button>
      <button class="tab" data-page="vision">视觉与按键</button>
      <button class="tab" data-page="topology">平台拓扑</button>
    </div>
    <span id="state" class="pill idle">空闲</span>
  </header>

  <div id="hint" class="hint"></div>

  <!-- Overview -->
  <section id="page-overview" class="grid">
    <div class="card">
      <h2>运行控制 <small>启动 / 停止 打怪主程序</small></h2>
      <div class="row">
        <label class="f">运行时长（秒）<input id="seconds" value="60" size="6"/></label>
        <label class="f">地图编号<input id="map_id" placeholder="例如 211040000"/></label>
        <label class="f">回位平台<input id="home_pid" placeholder="例如 6"/></label>
        <label class="f">挂机模式
          <select id="grind_mode"><option value="patrol">单台巡逻</option>
          <option value="full">全图扫荡</option></select></label>
        <label class="f">试运行
          <select id="dry_run"><option value="1" selected>是（不发按键）</option><option value="0">否（真实操作）</option></select></label>
        <button class="act primary" id="btn-start">开始运行</button>
        <button class="act danger" id="btn-stop" disabled>停止运行</button>
      </div>
    </div>
    <div class="card">
      <h2>运行状态 <small>只读</small></h2>
      <div class="kv">
        <div class="cell"><div class="k">运行进程</div><div class="v" id="st-run">空闲</div></div>
        <div class="cell"><div class="k">已运行时长</div><div class="v" id="st-el">00:00</div></div>
        <div class="cell"><div class="k">最后状态</div><div class="v" id="st-fsm">-</div></div>
        <div class="cell"><div class="k">实时坐标</div><div class="v" id="st-pos">-</div></div>
      </div>
    </div>
  </section>

  <!-- Vision & Keys -->
  <section id="page-vision" class="grid hide">
    <div class="card">
      <h2>视觉与按键 <small>只读观测</small></h2>
      <div class="row">
        <span class="badge b" id="v-locate">定位：-</span>
        <span class="badge g" id="v-plat">平台：-</span>
        <span class="badge" id="v-state">状态：-</span>
        <button class="act" id="btn-refresh">刷新</button>
      </div>
      <p style="color:var(--dim);margin:12px 0 0;font-size:12px">
        热键：F12 急停 / F7 松开全部方向键（由打怪主程序处理）。本页不发送任何按键。
      </p>
    </div>
  </section>

  <!-- Platform Topology -->
  <section id="page-topology" class="grid hide">
    <div class="card">
      <h2>平台拓扑 <small>来自本地地图数据</small></h2>
      <div class="row" style="margin-bottom:12px">
        <label class="f">地图编号<input id="topo-map" value="211040000" size="10"/></label>
        <button class="act primary" id="btn-topo">载入地图</button>
        <button class="act" id="btn-mini">查看小地图</button>
        <span class="badge" id="topo-info">-</span>
      </div>
      <div id="topo"></div>
      <div class="legend">
        <span><i style="background:#007AFF"></i>平台</span>
        <span><i style="background:#34C759"></i>绳梯</span>
        <span><i style="background:#FF3B30"></i>角色位置</span>
        <span><i style="background:#FF9F0A"></i>寻路路径</span>
      </div>
    </div>
  </section>

  <footer>本地只读控制台 · 数据来自运行日志与地图资产</footer>
</div>

<dialog class="glass" id="dlg-mini">
  <div class="dh"><b>小地图</b>
    <button class="act" style="margin-left:auto" onclick="document.getElementById('dlg-mini').close()">关闭</button>
  </div>
  <div class="db"><img id="mini-img" alt="小地图"/></div>
</dialog>

<script>
const $ = (s) => document.querySelector(s);
const fmt = (s) => String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0');

function page(name){
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('on', t.dataset.page===name));
  ['overview','vision','topology'].forEach(p=>{
    document.getElementById('page-'+p).classList.toggle('hide', p!==name);
  });
  if(name==='topology') loadTopo();
}
document.querySelectorAll('.tab').forEach(t=>t.onclick=()=>page(t.dataset.page));

async function j(url, opt){
  const r = await fetch(url, opt||{});
  if(!r.ok) throw new Error(url+' → '+r.status);
  return await r.json();
}

async function tick(){
  try{
    const s = await j('/api/status');
    const pill = $('#state');
    pill.textContent = s.running ? ('运行中 · ' + (s.state||'')) : '空闲';
    pill.className = 'pill ' + (s.running ? 'run' : 'idle');
    $('#st-run').textContent = s.running ? '运行中' : '空闲';
    $('#st-el').textContent = fmt(s.elapsed||0);
    $('#st-fsm').textContent = s.state || '-';
    $('#btn-start').disabled = !!s.running;
    $('#btn-stop').disabled = !s.running;
    const lv = await j('/api/topology/live');
    if(lv.ok){
      $('#st-pos').textContent = `(${Math.round(lv.world_x)}, ${Math.round(lv.world_y)})`;
      $('#v-locate').textContent = '定位：' + (lv.ok ? '正常' : '无数据');
      $('#v-plat').textContent = '所在平台：' + (lv.platform_id == null ? '-' : '#'+lv.platform_id);
      $('#v-state').textContent = '当前状态：' + (lv.state ?? '-');
      window.__live = lv;
      if(!$('#page-topology').classList.contains('hide')) drawLive();
    } else {
      $('#st-pos').textContent = '-';
    }
    const dg = await j('/api/dialog');
    const hint = $('#hint');
    if(dg.active){
      hint.classList.add('on');
      hint.innerHTML = '<b>测谎 / 弹窗接管</b>　' + (dg.last||'');
    } else { hint.classList.remove('on'); }
    const nm = $('#st-fsm').textContent;
    if(nm && nm !== window.__lastState){ window.__lastState = nm; }
  }catch(e){ /* 静默：服务未起时页面仍可看 */ }
}
setInterval(tick, 1200); tick();

$('#btn-start').onclick = async () => {
  const body = {seconds: $('#seconds').value, map_id: $('#map_id').value,
    home_pid: $('#home_pid').value, grind_mode: $('#grind_mode').value,
    dry_run: $('#dry_run').value === '1'};
  const r = await j('/api/start', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify(body)});
  if(!r.ok) alert(r.error||'启动失败');
  tick();
};
$('#btn-stop').onclick = async () => { await j('/api/stop', {method:'POST'}); tick(); };
$('#btn-refresh').onclick = tick;

let TOPO = null;
async function loadTopo(){
  const mid = $('#topo-map').value.trim() || '211040000';
  try{
    TOPO = await j('/api/topology?map='+encodeURIComponent(mid));
  }catch(e){ TOPO = {ok:false}; }
  const info = $('#topo-info');
  if(!TOPO.ok){ info.textContent = '该地图没有可用数据'; $('#topo').innerHTML=''; return; }
  info.textContent = `${TOPO.name||'未命名地图'} · 平台 ${TOPO.platforms.length} 个 · 绳梯 ${TOPO.ropes.length} 条`;
  draw();
}

function draw(){
  if(!TOPO || !TOPO.ok) return;
  const box = $('#topo');
  const W = box.clientWidth || 900, H = box.clientHeight || 440, PAD = 26;
  const plats = TOPO.platforms.slice();
  const xs = plats.flatMap(p=>[p.x_min,p.x_max]);
  const ys = plats.map(p=>p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x)=> PAD + (x - x0) / Math.max(1,(x1-x0)) * (W - 2*PAD);
  const sy = (y)=> PAD + (y - y0) / Math.max(1,(y1-y0)) * (H - 2*PAD);
  let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  s += `<rect width="${W}" height="${H}" fill="rgba(255,255,255,0.001)"/>`;
  // 连边
  (TOPO.edges||[]).forEach(e=>{
    const a = plats.find(p=>p.id===e.from), b = plats.find(p=>p.id===e.to);
    if(!a||!b) return;
    s += `<line x1="${sx((a.x_min+a.x_max)/2)}" y1="${sy(a.y)}"
            x2="${sx((b.x_min+b.x_max)/2)}" y2="${sy(b.y)}"
            stroke="rgba(120,140,170,.35)" stroke-width="2" stroke-dasharray="5 5"/>`;
  });
  // 平台
  plats.forEach(p=>{
    const x = sx(p.x_min), w = Math.max(6, sx(p.x_max)-sx(p.x_min)), y = sy(p.y);
    s += `<rect x="${x}" y="${y-3}" width="${w}" height="6" rx="3"
            fill="rgba(0,122,255,.55)" stroke="rgba(255,255,255,.9)" stroke-width="1"/>`;
    if(w > 54) s += `<text x="${x+4}" y="${y-8}" font-size="10" fill="#6E6E73">#${p.id}</text>`;
  });
  // 绳
  (TOPO.ropes||[]).forEach(r=>{
    s += `<line x1="${sx(r.x)}" y1="${sy(r.y1)}" x2="${sx(r.x)}" y2="${sy(r.y2)}"
            stroke="rgba(52,199,89,.85)" stroke-width="2.5" stroke-linecap="round"/>`;
  });
  window.__map = {sx, sy, plats};
  drawLiveInto(s, W, H);
}

function drawLive(){
  if(!TOPO || !TOPO.ok) return;
  const box = $('#topo');
  const W = box.clientWidth || 900, H = box.clientHeight || 440;
  draw();
}

function drawLiveInto(s, W, H){
  const lv = window.__live;
  if(lv && lv.ok && window.__map && lv.world_x != null){
    const {sx, sy} = window.__map;
    const x = sx(lv.world_x), y = sy(lv.world_y);
    s += `<circle cx="${x}" cy="${y}" r="7" fill="rgba(255,59,48,.92)" stroke="#fff" stroke-width="2"/>`;
    s += `<text x="${x+11}" y="${y+4}" font-size="11" font-weight="700" fill="#FF3B30">角色</text>`;
  }
  s += `</svg>`;
  $('#topo').innerHTML = s;
}

$('#btn-topo').onclick = loadTopo;
$('#btn-mini').onclick = () => {
  const d = $('#dlg-mini');
  $('#mini-img').src = '/api/minimap?map=' + encodeURIComponent($('#topo-map').value.trim()||'211040000');
  d.showModal();
};
window.addEventListener('resize', ()=>{ if(!$('#page-topology').classList.contains('hide')) draw(); });
</script>
</body></html>
"""


# ================================================================
#  HTTP
# ================================================================
class Handler(BaseHTTPRequestHandler):
    server_version = "GrindWeb/1.0"

    def log_message(self, fmt: str, *args) -> None:      # 静默
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj: dict, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self) -> None:      # noqa: N802
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/api/status":
            return self._json(RUNNER.status())
        if u.path == "/api/topology":
            return self._json(topology_payload((q.get("map") or ["211040000"])[0]))
        if u.path == "/api/topology/live":
            return self._json(live_payload())
        if u.path == "/api/dialog":
            return self._json(dialog_payload())
        if u.path == "/api/minimap":
            return self._minimap((q.get("map") or ["211040000"])[0])
        return self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self) -> None:      # noqa: N802
        u = urllib.parse.urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            body = {}
        if u.path == "/api/start":
            return self._json(RUNNER.start(body or {}))
        if u.path == "/api/stop":
            return self._json(RUNNER.stop())
        return self._json({"ok": False, "error": "not found"}, 404)

    def _minimap(self, map_id: str):
        import base64
        entry = map_entry(map_id)
        canvas = ((entry or {}).get("miniMap") or {}).get("canvas")
        if not canvas:
            return self._json({"ok": False, "error": "该地图没有 miniMap.canvas"}, 404)
        try:
            raw = base64.b64decode(canvas)
        except Exception:
            return self._json({"ok": False, "error": "canvas 解码失败"}, 500)
        return self._send(200, raw, "image/png")


def serve(host: str = "127.0.0.1", port: int = 8756) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), Handler)
    return httpd


def main() -> int:
    ap = argparse.ArgumentParser(description="打怪控制台 Web（Apple Glass 单主题）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8756)
    args = ap.parse_args()
    httpd = serve(args.host, args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"[web] 控制台已启动：{url}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] 退出")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
