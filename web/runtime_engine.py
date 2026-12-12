"""web/runtime_engine.py - 本地 Web 控制台的运行时引擎（C-255）

职责（对应 SKILL.md Phase 7）
------------------------------
- 维护一份**只读快照**（`state`），供 `/api/state` 用；
- 维护环形日志缓冲（`/api/logs`）；
- 提供静态拓扑（`/api/topology`）与高频轻量动态负载（`/api/topology/live`）；
- **预览短租约**：只有最近 ~2.5s 内调用过 `/api/frame` 的客户端才会让编码发生
  （`lease_active()`），没有客户端就零编码（SKILL Step 1 的 "zero idle waste"）；
- **小游戏高优接管**：`override_active=True` 时不抓帧、不推理、不编码，
  `/api/frame` 与 `/api/minimap_frame` 直接返回 `204 + X-Override-Active: 1`。

本模块**不读游戏内存**、不发送任何合成输入（SKILL Step 1 的硬约束）。
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

# C-278：多角色预设（config ∪ assets/players/）——只读扫描，不碰游戏进程
from src.core.player_profiles import (merge_profiles, persist_profile,  # noqa: E402
                                     sanitize_name, scan_player_dirs)
# C-280：实时遥测/标注帧的只读交换（run_grind 写，网页读；全部原子文件）
from src.core import live_telemetry as LT  # noqa: E402

OFFLINE_PATH = os.path.join(ROOT, "assets", "maps_offline.json")
CONFIG_PATH = os.path.join(ROOT, "config.json")
LOGS_DIR = os.path.join(ROOT, "logs")
RUN_GRIND = os.path.join(ROOT, "tools", "run_grind.py")

FRAME_LEASE_SEC = 2.5          # 预览短租约
FRAME_MIN_INTERVAL = 1.0 / 15  # 15Hz 上限，避免把热循环拖慢
JPEG_QUALITY = 70


# ================================================================
#  配置读写
# ================================================================
def load_config() -> Dict[str, Any]:
    try:
        with open(CONFIG_PATH, encoding="utf-8-sig") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(cfg: Dict[str, Any]) -> None:
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


# ================================================================
#  拓扑
# ================================================================
def _client_root(cfg: Dict[str, Any]) -> str:
    return str(cfg.get("client_root") or "")


def load_map_entry(map_id: str, cfg: Optional[Dict[str, Any]] = None) -> Optional[dict]:
    """离线资产优先；缺了就回退读客户端（怀旧服 WZJS → 散装 .img，只读，不碰游戏内存）。

    D-225：怀旧服是实际在跑的那个端，新图应当优先从它出数据；离线缓存命中时仍然走缓存
    （避免每次打开页面都读 640MB bundle）。
    """
    cfg = cfg if cfg is not None else load_config()
    # C-278：分图缓存 `assets/maps/<id>.json` 优先，回退聚合 `maps_offline.json`
    try:
        from src.vision.offline_maps import load_offline_entry  # noqa: PLC0415
        entry = load_offline_entry(int(map_id), OFFLINE_PATH)
        if isinstance(entry, dict) and entry:
            return entry
    except Exception:                      # noqa: BLE001 - 缓存损坏不该阻断回退
        pass
    try:
        import extract_retro_maps as X     # noqa: PLC0415
        from src.vision.offline_maps import first_unity_root
        unity_root = first_unity_root(cfg)
        if unity_root:
            reader = X.unity_reader(unity_root)
            if reader.has_map(int(map_id)):
                return reader.load_map(int(map_id), with_canvas=True)
    except Exception:
        pass
    root = _client_root(cfg)
    if root and os.path.isdir(root):
        try:
            import extract_retro_maps as X     # noqa: PLC0415
            raw = X.load_wz_map(root, int(map_id))
            return X.normalize_map(raw, map_id=int(map_id))
        except Exception:
            return None
    return None


def build_topology(entry: dict) -> dict:
    """返回前端画布需要的静态层：平台 / 绳索 / 传送门 / 小地图元数据。

    C-258：**改用 `PlatformGraphBuilder.build_from_map_dict()` 建图**，
    不再用 `abs(y1 - f.y1) > 24` 手动串 foothold（那样会把长平台拆成多段、
    斜坡/台阶也会丢）。每个平台带 `lines`（取自 `node.raw_lines`）以完整保留折线段。
    """
    if not isinstance(entry, dict):
        # 离线缓存没有这张图、本机也没有客户端可回退 → 返回空拓扑，
        # 不要让 /api/topology 直接 500（C-270）
        return {"map_id": None, "name": "", "street": "", "platforms": [],
                "ropes": [], "portals": [], "minimap": {}}
    plats: List[dict] = []
    try:
        from src.engine.platform_graph import PlatformGraphBuilder   # noqa: PLC0415
        graph = PlatformGraphBuilder.build_from_map_dict(
            entry, merge_short_platforms=True)
        for node in (getattr(graph, "nodes", None) or {}).values():
            lines = []
            for raw in (getattr(node, "raw_lines", None) or []):
                try:
                    lines.append({"x1": int(raw.get("x1", 0)), "y1": int(raw.get("y1", 0)),
                                  "x2": int(raw.get("x2", 0)), "y2": int(raw.get("y2", 0))})
                except (TypeError, ValueError):
                    continue
            plats.append({
                "id": int(getattr(node, "id", len(plats) + 1)),
                "x_min": int(getattr(node, "x_min", 0)),
                "x_max": int(getattr(node, "x_max", 0)),
                "y": int(getattr(node, "y", 0)),
                "center_x": float(getattr(node, "center_x", 0.0)),
                "center_y": float(getattr(node, "center_y", getattr(node, "y", 0))),
                "length": float(getattr(node, "length", 0.0)),
                "layer": int(getattr(node, "layer", 0) or 0),
                "lines": lines,
                "foothold_ids": list(getattr(node, "foothold_ids", None) or []),
            })
        plats.sort(key=lambda p: (p["y"], p["x_min"]))
    except Exception as e:      # noqa: BLE001
        # 建图失败就退回"每个 foothold 一段"的最小实现（至少不空）
        for f in (entry.get("footholds") or []):
            plats.append({"id": len(plats) + 1,
                          "x_min": int(f.get("x1", 0)), "x_max": int(f.get("x2", 0)),
                          "y": int(f.get("y1", 0)),
                          "center_x": (int(f.get("x1", 0)) + int(f.get("x2", 0))) / 2.0,
                          "center_y": float(f.get("y1", 0)),
                          "length": abs(int(f.get("x2", 0)) - int(f.get("x1", 0))),
                          "layer": 0,
                          "lines": [{"x1": int(f.get("x1", 0)), "y1": int(f.get("y1", 0)),
                                     "x2": int(f.get("x2", 0)), "y2": int(f.get("y2", 0))}],
                          "foothold_ids": [f.get("id")]})
        print(f"[topology] PlatformGraphBuilder 失败：{e}，已退回逐 foothold 视图")

    ropes = [{"id": r.get("id"), "x": int(r.get("x", 0)),
              "y1": int(r.get("y1", 0)), "y2": int(r.get("y2", 0)),
              "is_ladder": bool(r.get("isLadder", True))}
             for r in (entry.get("ladderRopes") or [])]
    portals = [{"id": p.get("id"), "name": p.get("pn") or p.get("portalName") or "",
                "type": p.get("pt") or p.get("type") or 0,
                "x": int(p.get("x", 0)), "y": int(p.get("y", 0)),
                "to_map": p.get("tm") or p.get("toMap"),
                "to_name": p.get("tn") or p.get("toName") or ""}
               for p in (entry.get("portals") or [])]
    mm = entry.get("miniMap") or {}
    return {"map_id": entry.get("id"), "name": entry.get("name") or "",
            "street": entry.get("streetName") or "",
            "platforms": plats, "ropes": ropes, "portals": portals,
            "minimap": {k: mm.get(k) for k in
                        ("width", "height", "centerX", "centerY", "magnification",
                         "canvasWidth", "canvasHeight")}}


def build_dual_machine_args(cfg: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> List[str]:
    """C-300：提取双机/采集卡/串口 HID 启动参数（供 Web 启动 ``run_grind.py`` 透传）。

    优先级：``params`` > ``cfg``；未配置或本地默认不强行附加多余参数。
    """
    p = params or {}
    out: List[str] = []
    cap_src = str(p.get("capture_source") or cfg.get("capture_source") or "").strip().lower()
    if cap_src in ("local", "tcp", "uvc"):
        out += ["--capture-source", cap_src]
    if cap_src == "uvc":
        uvc = dict(cfg.get("uvc") or {})
        if isinstance(p.get("uvc"), dict):
            uvc.update(p["uvc"])
        uidx = p.get("uvc_index", uvc.get("device_index"))
        if uidx is not None and str(uidx).strip() != "":
            out += ["--uvc-index", str(int(uidx))]
        usize = str(p.get("uvc_size") or "").strip()
        if not usize and uvc.get("width") and uvc.get("height"):
            usize = f"{int(uvc['width'])}x{int(uvc['height'])}"
        if usize:
            out += ["--uvc-size", usize]
        ufps = p.get("uvc_fps", uvc.get("fps"))
        if ufps is not None and str(ufps).strip() != "" and int(ufps) > 0:
            out += ["--uvc-fps", str(int(ufps))]
        ufcc = str(p.get("uvc_fourcc") or uvc.get("fourcc") or "").strip()
        if ufcc:
            out += ["--uvc-fourcc", ufcc]
        ucrop = p.get("capture_crop", uvc.get("crop"))
        if uvc.get("auto_crop") and not p.get("capture_crop"):
            out += ["--capture-crop", "auto"]
        elif isinstance(ucrop, (list, tuple)) and len(ucrop) == 4:
            out += ["--capture-crop", ",".join(str(int(v)) for v in ucrop)]
        elif isinstance(ucrop, str) and ucrop.strip():
            _cs = ucrop.strip()
            if _cs.lower() != "auto" or p.get("capture_crop"):
                out += ["--capture-crop", _cs]
        uout = p.get("uvc_output_size", uvc.get("output_size"))
        if isinstance(uout, (list, tuple)) and len(uout) == 2:
            out += ["--uvc-output-size", f"{int(uout[0])}x{int(uout[1])}"]
        elif isinstance(uout, str) and uout.strip():
            out += ["--uvc-output-size", uout.strip()]
    sink = str(p.get("input_sink") or cfg.get("input_sink") or "").strip().lower()
    if sink in ("local", "tcp", "serial"):
        out += ["--input-sink", sink]
    if sink == "serial":
        ser = dict(cfg.get("serial") or {})
        sport = str(p.get("serial_port") or ser.get("port") or "").strip()
        sbaud = p.get("serial_baud", ser.get("baud"))
        if sport:
            out += ["--serial-port", sport]
        if sbaud is not None and str(sbaud).strip() != "" and int(sbaud) > 0:
            out += ["--serial-baud", str(int(sbaud))]
    if cap_src == "tcp" or sink == "tcp":
        net = dict(cfg.get("net") or {})
        nh = str(p.get("net_host") or net.get("host") or "").strip()
        np_ = p.get("net_port", net.get("port"))
        nt = str(p.get("net_token") or net.get("token") or "")
        if nh:
            out += ["--net-host", nh]
        if np_ is not None and str(np_).strip() != "" and int(np_) > 0:
            out += ["--net-port", str(int(np_))]
        if nt:
            out += ["--net-token", nt]
    return out


# ================================================================
#  引擎
# ================================================================
class RuntimeEngine:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        self._lock = threading.RLock()
        self.cfg = cfg if cfg is not None else load_config()
        self.started_at = time.time()
        self.proc: Optional[subprocess.Popen] = None
        self._stdin_lock = threading.Lock()      # C-325：写 proc.stdin 必须串行 + flush
        self._logs: Deque[dict] = deque(maxlen=400)
        self._map_id = str(self.cfg.get("last_map_id") or "211040000")
        self._topology_cache: Dict[str, dict] = {}
        # C-288：地图清单缓存（Web 地图选择器 /api/maps）——30s TTL，按需重建
        self._maps_cache: Optional[List[dict]] = None
        self._maps_cache_at = 0.0
        self._maps_index: Dict[str, dict] = {}
        self._map_name_id = ""          # 当前 map_name 对应的 map_id（换图作废旧名）

        # 角色/地图状态（由外层采集线程更新；无采集时保持默认值）
        self.state = {
            "running": False, "hunt_enabled": False, "kvm_connected": False,
            "map_id": self._map_id, "map_name": "", "map_street": "", "platform_id": None,
            "world_x": None, "world_y": None, "facing": "right",
            "hp": 1.0, "mp": 1.0, "exp": 0.0, "exp_per_hour": 0.0,
            # C-280：经验三指标 + OCR/遥测健康度（由 live_telemetry 合并进来）
            "exp_percent": None, "exp_current": None, "total_exp_gain": 0,
            "realtime_exp_per_hour": None, "avg_exp_per_hour": None,
            "telemetry": {"ok": False, "age": None},
            "fps": 0.0, "elapsed": 0.0, "fsm_state": "-", "paused": False,
            "override_active": False, "override_game_type": "", "override_phase": "",
            "override_started_at": 0.0,
        }
        self._lease_until = 0.0
        self._last_frame_at = 0.0
        self._last_frame_sig = None
        self._last_jpeg: Optional[bytes] = None
        self._last_minimap_jpeg: Optional[bytes] = None
        self._first_frame_at = 0.0
        # C-268：全局 F9 启动热键（只读 GetAsyncKeyState，零合成输入）
        self._hotkey_stop_evt = threading.Event()
        self._hotkey_thread: Optional[threading.Thread] = None
        self._hotkey_prev_down = False
        self._hotkey_enabled = bool(self.cfg.get("web_hotkey_enabled", True))
        self._last_start_error = ""
        self.start_global_hotkey()

    # ---------------- C-268：全局 F9 启动热键 ----------------
    def start_global_hotkey(self) -> None:
        """启动全局 F9 轮询线程（仅 Windows；测试可置 `web_hotkey_enabled=False`）。

        **只读** `user32.GetAsyncKeyState(0x78)` 做上升沿检测 —— 不抓屏、不注入、不读内存。
        """
        if os.name != "nt" or not self._hotkey_enabled:
            return
        if self._hotkey_thread is not None and self._hotkey_thread.is_alive():
            return
        self._hotkey_stop_evt.clear()
        self._hotkey_thread = threading.Thread(target=self._hotkey_loop,
                                               daemon=True, name="f9-hotkey")
        self._hotkey_thread.start()

    def _hwnd_valid(self, hwnd: int) -> bool:
        """C-269：只读校验句柄是否仍是有效窗口（`IsWindow`，零注入/零读内存）。"""
        try:
            if os.name != "nt":
                return bool(hwnd)
            import ctypes                                  # noqa: PLC0415
            return bool(ctypes.windll.user32.IsWindow(int(hwnd)))
        except Exception:
            return False

    def clear_stale_hwnd(self, reason: str = "") -> bool:
        """C-268：子进程报窗口类错误时清除过期 `window_hwnd`，避免每次都失败。"""
        try:
            if not int(self.cfg.get("window_hwnd") or 0):
                return False
            self.cfg["window_hwnd"] = 0
            if reason:
                self.push_log(f"[窗口] 已清除失效句柄（{reason}），下次按标题/进程查找", "warn")
            return True
        except Exception:
            return False

    def stop_global_hotkey(self) -> None:
        """停止热键线程（引擎退出 / 测试清理）。"""
        self._hotkey_stop_evt.set()

    def _hotkey_down(self) -> bool:
        """只读查询 F9 物理按键状态。"""
        try:
            import ctypes                                  # noqa: PLC0415
            return bool(ctypes.windll.user32.GetAsyncKeyState(0x78) & 0x8000)
        except Exception:
            return False

    def _hotkey_loop(self, hz: float = 20.0) -> None:
        interval = 1.0 / max(5.0, float(hz))
        while not self._hotkey_stop_evt.is_set():
            try:
                down = self._hotkey_down()
                if down and not self._hotkey_prev_down:
                    self._on_global_f9()
                self._hotkey_prev_down = down
            except Exception:
                pass
            if self._hotkey_stop_evt.wait(interval):
                break

    def _on_global_f9(self) -> None:
        """F9 上升沿：主程序未运行且无接管时，按当前配置启动。"""
        try:
            if self.override_active():
                return
            if self.proc is not None and self.proc.poll() is None:
                return
            self.push_log("[热键] 检测到全局 F9 → 启动打怪主程序")
            res = self._start({"map_id": self._map_id})
            if not res.get("ok"):
                self.push_log(f"[热键] 启动失败：{res.get('error')}", "error")
        except Exception as e:      # noqa: BLE001
            self.push_log(f"[热键] 启动异常：{e}", "error")

    # ---------------- 状态 ----------------
    def snapshot(self) -> dict:
        with self._lock:
            st = dict(self.state)
            st["elapsed"] = (round(time.time() - self.started_at, 1)
                             if self.proc is not None and self.proc.poll() is None else st["elapsed"])
            st["running"] = self.proc is not None and self.proc.poll() is None
            st["pid"] = getattr(self.proc, "pid", None) if st["running"] else None
            st["uptime"] = round(time.time() - self.started_at, 1)
            # C-280：把主程序遥测合并进快照（文件读 + mtime 判活，不做任何 IPC）
            self._merge_telemetry(st)
        # C-288：map_name/map_street 为空时按离线元数据（退而拓扑缓存）回填，
        # 让顶部 pill 不再只显示一串编号；查不到就保持空（前端显示编号）。
        mid_now = str(st.get("map_id") or self._map_id or "")
        if mid_now != self._map_name_id:
            self._map_name_id = mid_now       # 换图 → 上一张的名字/地区作废
            st["map_name"] = ""
            st["map_street"] = ""
        if not st.get("map_name") or not st.get("map_street"):
            meta = self.map_meta(mid_now)
            if not meta:
                topo_cached = self._topology_cache.get(mid_now) or {}
                if topo_cached:
                    meta = {"name": topo_cached.get("name") or "",
                            "street": topo_cached.get("street") or "",
                            "street_src": "street"}
            if meta:
                if not st.get("map_name"):
                    st["map_name"] = str(meta.get("name") or "")
                if not st.get("map_street"):
                    st["map_street"] = str(meta.get("street") or "")
                    st["map_street_src"] = str(meta.get("street_src") or "")
                # 回写 state，下一次快照直接命中，不必再查（同一把 RLock）
                self.state["map_name"] = str(st.get("map_name") or "")
                self.state["map_street"] = str(st.get("map_street") or "")
        # C-259：YOLO 推理设备（顶层 compute_device）
        st["compute_device"] = str(self.cfg.get("compute_device") or "auto")
        # C-260：单攻 / 群攻技能槽（只读回显；缺省由 grind.attack 推导 single）
        st["skills"] = self._skills_snapshot()
        # C-261：职业（冰雷 / 弓手）
        st["job"] = str((self.cfg.get("grind") or {}).get("job") or "ice_lightning")
        # C-263：与桌面端对齐的挂机/技能/攻击模式回显
        _g = self.cfg.get("grind") or {}
        st["grind_mode"] = str(_g.get("mode") or "patrol")
        st["attack_mode"] = str(_g.get("attack_mode") or "tap")
        st["attack_hold_human"] = dict(_g.get("attack_hold_human") or {})
        st["skills_mode"] = str((self.cfg.get("skills") or {}).get("mode") or "coexist")
        # C-264：把整段 grind / physics / vision / 巡逻平台回显给前端初始化
        st["auto_switch"] = bool((_g.get("auto_switch") or {}).get("enabled", False))
        st["potions"] = bool((_g.get("potions") or {}).get("enabled", False))
        _ph = self.cfg.get("physics") or {}
        st["physics"] = {"speed_pct": _ph.get("speed_pct", 100),
                         "teleport_distance": _ph.get("teleport_distance", 0),
                         "feet_offset": _ph.get("feet_offset", 45)}
        _vi = self.cfg.get("vision") or {}
        st["vision"] = {"model": _vi.get("model", "best"),
                        "stride": _vi.get("stride", 1),
                        "facing_detect": bool(_vi.get("facing_detect", True))}
        st["patrol_platforms"] = list(_g.get("patrol_platforms") or [])
        # C-285：虚拟围栏设置回显（通用/左右独立边距、滞回释放余量、
        # 按图按平台的自定义区间；左右为 null = 跟随通用边距）
        st["fence_cfg"] = {
            "fence_margin_px": int(_g.get("fence_margin_px", 80) or 80),
            "fence_left_margin_px": _g.get("fence_left_margin_px"),
            "fence_right_margin_px": _g.get("fence_right_margin_px"),
            "fence_release_extra_px": int(_g.get("fence_release_extra_px", 70) or 70),
            "custom_fence_bounds": dict(_g.get("custom_fence_bounds") or {}),
        "patrol_range_mode": str(_g.get("patrol_range_mode") or "platform"),
        "patrol_left_range_px": int(_g.get("patrol_left_range_px", 220) or 220),
        "patrol_right_range_px": int(_g.get("patrol_right_range_px", 220) or 220),
            "map_id": str(self.cfg.get("last_map_id") or ""),
        }
        # C-265：统一键位 + 瞬移参数
        st["jump_key"] = str(_g.get("jump_key") or "alt")
        # C-290：瞬移统一开关（false → 无论键位如何都不生成/不执行瞬移边）
        st["teleport_enabled"] = bool(_g.get("teleport_enabled", True))
        st["teleport_key"] = str(_g.get("teleport_key") or "")
        st["teleport_trigger_dist"] = float(_g.get("teleport_trigger_dist", 260) or 260)
        st["teleport_cooldown_sec"] = float(_g.get("teleport_cooldown_sec", 0.55) or 0.55)
        st["teleport_distance"] = float(_ph.get("teleport_distance", 0) or 0)
        # C-266：窗口绑定 / 人物识别 / 输入驱动 / 药水 / 角色预设
        st["window_title"] = str(self.cfg.get("window_title") or "冒险岛怀旧服")
        st["window_process"] = str(self.cfg.get("window_process")
                                   or "Maplestory_Classic.exe")
        st["window_hwnd"] = int(self.cfg.get("window_hwnd") or 0)
        st["player_detector_mode"] = str(self.cfg.get("player_detector_mode") or "fusion")
        st["player_hat_to_feet"] = float(self.cfg.get("player_hat_to_feet", 62.0) or 62.0)
        st["player_yolo_confidence"] = float(self.cfg.get("player_yolo_confidence", 0.5) or 0.5)
        st["player_nametag_masked"] = bool(self.cfg.get("player_nametag_masked", True))
        st["player_profile"] = str(self.cfg.get("player_profile") or "default")
        # C-278：角色下拉框 = config.player_profiles ∪ assets/players/ 目录扫描结果
        try:
            _dirs = scan_player_dirs()
            _merged = merge_profiles(self.cfg.get("player_profiles") or {}, _dirs)
        except Exception as _exc:            # noqa: BLE001 - 扫描失败不能拖垮状态接口
            self.push_log(f"[人物] 角色目录扫描失败：{_exc}", "warn")
            _dirs, _merged = {}, {n: {} for n in (self.cfg.get("player_profiles") or {})}
        st["player_profiles"] = list(_merged.keys())
        st["player_profile_meta"] = {
            str(n): {"template_dir": str(e.get("template_dir") or ""),
                     "template_dir_exists": bool(e.get("template_dir_exists", False)),
                     "model": str(e.get("model") or ""),
                     "job": str(e.get("job") or ""),
                     "player_hat_to_feet": e.get("player_hat_to_feet"),
                     "source": str(e.get("source") or "")}
            for n, e in _merged.items()}
        if st["player_profile"] not in _merged and _merged:
            st["player_profile"] = next(iter(_merged))
        st["input_driver"] = str(self.cfg.get("input_driver") or "auto")
        st["input_mode"] = str(self.cfg.get("input_mode") or "foreground")
        _pot = _g.get("potions") or {}
        st["potions_cfg"] = {"enabled": bool(_pot.get("enabled", False)),
                             "hp_key": str(_pot.get("hp_key", "1")),
                             "mp_key": str(_pot.get("mp_key", "2")),
                             "hp_threshold": _pot.get("hp_threshold", 0.55),
                             "mp_threshold": _pot.get("mp_threshold", 0.30),
                             # C-280：冷却与 10Hz 评估节拍也走配置/控件
                             "cooldown_sec": _pot.get("cooldown_sec", 0.6),
                             "eval_hz": _pot.get("eval_hz", 10.0)}
        # C-314：定期休息（Rest Mode）配置回显
        _rst = _g.get("rest") or {}
        st["rest_cfg"] = {
            "enabled": bool(_rst.get("enabled", False)),
            "grind_minutes_range": list(_rst.get("grind_minutes_range") or [25.0, 45.0]),
            "exp_gain_target_pct": float(_rst.get("exp_gain_target_pct", 30.0) or 0.0),
            "rest_minutes_range": list(_rst.get("rest_minutes_range") or [3.0, 8.0]),
            "spot_preference": str(_rst.get("spot_preference") or "auto"),
            "seek_timeout_sec": float(_rst.get("seek_timeout_sec", 15.0) or 15.0),
        }
        # C-280：EXP OCR 配置回显（网页只读展示，改 ROI 请走 config）
        _ocr = self.cfg.get("status_bar_ocr") or {}
        st["status_bar_ocr"] = {"enabled": bool(_ocr.get("enabled", True)),
                                "hz": _ocr.get("hz", 1.0),
                                "roi": bool(_ocr.get("roi")),
                                "window_sec": _ocr.get("window_sec", 300.0)}
        # C-300：双机帧源/输出配置只读回显（含 UVC 采集卡与串口 HID）
        st["capture_source"] = str(self.cfg.get("capture_source") or "local")
        st["input_sink"] = str(self.cfg.get("input_sink") or "local")
        _uvc_st = dict(self.cfg.get("uvc") or {})
        _uvc_st["auto_crop"] = bool(_uvc_st.get("auto_crop", False))
        st["uvc"] = _uvc_st
        st["serial"] = dict(self.cfg.get("serial") or {})
        # C-328：按键审计开关 + 最近一份文件（5s TTL 扫目录，不每秒 glob）
        try:
            _ka = dict(self.cfg.get("key_audit") or {})
            _now_ka = time.time()
            if (_now_ka - float(getattr(self, "_ka_scan_at", 0.0)) >= 5.0):
                self._ka_scan_at = _now_ka
                _fp = sorted(glob.glob(os.path.join(ROOT, "logs", "key_audit_*.jsonl")))
                self._ka_last = os.path.basename(_fp[-1]) if _fp else ""
                try:
                    self._ka_last_kb = (round(os.path.getsize(_fp[-1]) / 1024.0, 1)
                                        if _fp else 0.0)
                except OSError:
                    self._ka_last_kb = 0.0
            st["key_audit"] = {"enabled": bool(_ka.get("enabled", False)),
                               "dir": str(_ka.get("dir") or "logs"),
                               "last_file": str(getattr(self, "_ka_last", "") or ""),
                               "last_size_kb": float(getattr(self, "_ka_last_kb", 0.0) or 0.0)}
        except Exception:
            st["key_audit"] = {"enabled": False, "dir": "logs", "last_file": "", "last_size_kb": 0.0}
        return st

    # ---------------- C-280：实时遥测 ----------------
    def telemetry(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """读主程序写的 `logs/live_telemetry.json`；过期/不存在 → None。"""
        try:
            return LT.read_telemetry(self.cfg.get("live_telemetry"), now=now)
        except Exception:
            return None

    def _merge_telemetry(self, st: Dict[str, Any]) -> None:
        """把遥测里**只可能来自主程序**的字段合并进快照（网页自身状态优先保留）。

        合并原则：数值/状态类字段以主程序为准（它才看得见游戏），网页自己维护的
        接管/窗口/配置回显字段不动；遥测过期则清空 `telemetry.ok`，前端据此显示
        "主程序未运行"，而不是把上一轮的死数据当实时值。
        """
        tm = self.telemetry()
        if not tm:
            st["telemetry"] = {"ok": False, "age": None}
            return
        for src, dst in (("world_x", "world_x"), ("world_y", "world_y"),
                         ("platform_id", "platform_id"), ("facing", "facing"),
                         ("fsm_state", "fsm_state"), ("fps", "fps"),
                         ("elapsed", "elapsed")):
            if tm.get(src) is not None:
                st[dst] = tm[src]
        for key in ("hp", "mp"):
            if tm.get(key) is not None:
                st[key] = tm[key]
        exp_pct = tm.get("exp_percent")
        if exp_pct is not None:
            st["exp_percent"] = exp_pct
            st["exp"] = max(0.0, min(1.0, float(exp_pct) / 100.0))
        for src, dst in (("exp_current", "exp_current"),
                         ("total_gain", "total_exp_gain"),
                         ("avg_exp_per_hour", "avg_exp_per_hour"),
                         ("realtime_exp_per_hour", "realtime_exp_per_hour")):
            if tm.get(src) is not None:
                st[dst] = tm[src]
        # 兼容旧前端：`exp_per_hour` = 平均经验/时
        if tm.get("avg_exp_per_hour") is not None:
            st["exp_per_hour"] = tm.get("avg_exp_per_hour")
        st["map_id"] = str(tm.get("map_id") or st.get("map_id") or "")
        st["attack_box"] = tm.get("attack_box")
        # C-325：锚点巡逻状态（中点 / 是否已锁 / 模式）
        st["anchor_center_x"] = tm.get("anchor_center_x")
        st["anchor_locked"] = bool(tm.get("anchor_locked"))
        st["patrol_range_mode"] = str(tm.get("patrol_range_mode") or
                                      (st.get("fence_cfg") or {}).get("patrol_range_mode") or "platform")
        st["fence_lo"] = tm.get("fence_lo")
        st["fence_hi"] = tm.get("fence_hi")
        st["targets_seen"] = tm.get("targets")
        st["anchor_source"] = tm.get("anchor_source")
        if isinstance(tm.get("potions"), dict):
            st["potions_guard"] = tm["potions"]
        if isinstance(tm.get("rest"), dict):
            st["rest"] = tm["rest"]
        # C-313：把回环 24910 OverrideServer 接管态透传到 Web 控制面（SKILL.md Phase 6/7）
        if tm.get("override_active"):
            st["override_active"] = True
            if tm.get("override_game_type"):
                st["override_game_type"] = str(tm.get("override_game_type"))
            if tm.get("override_phase"):
                st["override_phase"] = str(tm.get("override_phase"))
            if tm.get("override_started_at"):
                st["override_started_at"] = float(tm.get("override_started_at") or 0.0)
        age = None
        try:
            tb = LT.telemetry_path(self.cfg.get("live_telemetry"))
            if os.path.isfile(tb):
                age = round(max(0.0, time.time() - os.path.getmtime(tb)), 2)
        except Exception:
            age = None
        st["telemetry"] = {"ok": True, "age": age,
                           "ocr": tm.get("ocr") or {},
                           "preview": tm.get("preview") or {},
                           "pid": tm.get("pid")}

    def push_log(self, line: str, level: str = "info") -> None:
        with self._lock:
            self._logs.append({"ts": time.strftime("%H:%M:%S"), "level": level,
                               "text": str(line)[:2000]})

    def logs(self, limit: int = 200) -> List[dict]:
        with self._lock:
            return list(self._logs)[-limit:]

    def tail_run_log(self, limit: int = 200) -> List[dict]:
        """把最近一次 run_grind 的日志尾部并进来，方便总览页看实时。"""
        try:
            names = [n for n in os.listdir(LOGS_DIR)
                     if n.startswith("grind_") and n.endswith(".log")]
            if not names:
                return []
            names.sort(key=lambda n: os.path.getmtime(os.path.join(LOGS_DIR, n)),
                       reverse=True)
            path = os.path.join(LOGS_DIR, names[0])
            with open(path, encoding="utf-8", errors="replace") as f:
                tail = f.readlines()[-limit:]
            out = []
            for ln in tail:
                ln = ln.rstrip("\n")
                if not ln:
                    continue
                level = "error" if ("ERROR" in ln or "Traceback" in ln or "[失败]" in ln) else "info"
                out.append({"ts": ln[1:9] if ln.startswith("[") else "", "level": level,
                            "text": ln[11:] if len(ln) > 11 else ln})
            return out
        except OSError:
            return []

    # ---------------- 拓扑 ----------------
    def _skills_snapshot(self) -> dict:
        """C-260：`skills` 只读快照；未配置时用 `grind.attack` / `attack_key` 构造 single。"""
        try:
            sk = self.cfg.get("skills")
            if isinstance(sk, dict) and sk.get("single"):
                return {"single": dict(sk.get("single") or {}),
                        "aoe": dict(sk.get("aoe") or {}) if sk.get("aoe") else None,
                        "melee_push": (dict(sk.get("melee_push") or {})
                                       if sk.get("melee_push") else None)}
        except Exception:
            pass
        g = self.cfg.get("grind") or {}
        atk = g.get("attack") or {}
        single = {"key": str(g.get("attack_key") or "ctrl"),
                  "reach": float(atk.get("front", 150) or 150),
                  "height": float(atk.get("up", 100) or 100),
                  "aoe": False,
                  "cooldown": float(g.get("attack_interval_sec", 0.65) or 0.65),
                  "min_targets": int(atk.get("min_targets", 1) or 1)}
        return {"single": single, "aoe": None,
                "melee_push": {"key": "ctrl", "reach": 80.0, "height": 90.0,
                               "aoe": True, "cooldown": 0.5, "min_targets": 1}}

    def list_windows(self) -> list:
        """C-266：只读枚举可见窗口（`WindowManager.list_visible_windows()`）。

        仅读取 Win32 窗口元数据（标题/进程/尺寸），**不抓屏、不读游戏内存、不注入输入**。
        """
        try:
            from src.core.window import WindowManager      # noqa: PLC0415
            wm = WindowManager(
                target_process_name=str(self.cfg.get("window_process") or "Maplestory_Classic.exe"),
                target_window_title=str(self.cfg.get("window_title") or "冒险岛怀旧服"))
            raw = wm.list_visible_windows() or []
        except Exception as e:      # noqa: BLE001
            self.push_log(f"[窗口] 枚举失败：{e}", "warn")
            return []
        out = []
        for w in raw:
            try:
                if isinstance(w, dict):
                    out.append({"hwnd": int(w.get("hwnd") or 0),
                                "title": str(w.get("title") or ""),
                                "process": str(w.get("process") or ""),
                                "width": int(w.get("width") or 0),
                                "height": int(w.get("height") or 0)})
                else:
                    out.append({"hwnd": int(getattr(w, "hwnd", 0) or 0),
                                "title": str(getattr(w, "title", "") or ""),
                                "process": str(getattr(w, "process", "") or ""),
                                "width": int(getattr(w, "width", 0) or 0),
                                "height": int(getattr(w, "height", 0) or 0)})
            except (TypeError, ValueError):
                continue
        return out

    def topology(self, map_id: Optional[str] = None) -> dict:
        mid = str(map_id or self.state.get("map_id") or self._map_id)
        with self._lock:
            if mid in self._topology_cache:
                return {"ok": True, **self._topology_cache[mid]}
        entry = load_map_entry(mid, self.cfg)
        if not entry:
            return {"ok": False, "error": "该地图暂无离线数据", "map_id": mid}
        topo = build_topology(entry)
        with self._lock:
            self._topology_cache[mid] = topo
        return {"ok": True, **topo}

    # ---------------- C-288：地图清单（Web 选择器） ----------------
    MAP_LIST_TTL_SEC = 30.0

    def _model_ids(self) -> List[str]:
        """`config.monster_models` 的 map_id 集合（决定 `has_model` 标记）。"""
        mm = self.cfg.get("monster_models") or {}
        if not isinstance(mm, dict):
            return []
        return [str(k) for k in mm if str(k).strip()]

    def map_list(self, refresh: bool = False) -> dict:
        """离线地图清单（轻量）：`{"ok", "maps", "count", "cached"}`。

        C-288：给网页下拉框用。走 `offline_maps.list_offline_maps()`——只读
        `assets/maps/*.json` 的文件名 / `name` / `streetName` 与聚合 JSON 的键，
        **不构造 UnityMapReader、不解码 canvas**（首载 640MB bundle 会卡死页面）。
        缓存 30s（`refresh=True` 强制重建），失败也不抛给 HTTP 层。
        """
        now = time.time()
        with self._lock:
            cached, at = self._maps_cache, self._maps_cache_at
        if (not refresh and cached is not None
                and now - at < max(1.0, self.MAP_LIST_TTL_SEC)):
            return {"ok": True, "maps": [dict(m) for m in cached],
                    "count": len(cached), "cached": True}
        try:
            from src.vision.offline_maps import list_offline_maps  # noqa: PLC0415
            maps = list_offline_maps(OFFLINE_PATH, model_ids=self._model_ids(),
                                     refresh=refresh)
        except Exception as exc:                     # noqa: BLE001 - 清单失败不拖垮控制台
            self.push_log(f"[地图] 清单扫描失败：{exc}", "warn")
            return {"ok": False, "error": f"地图清单扫描失败：{exc}",
                    "maps": [], "count": 0, "cached": False}
        index = {str(m.get("id")): m for m in maps}
        with self._lock:
            self._maps_cache, self._maps_cache_at, self._maps_index = maps, now, index
        return {"ok": True, "maps": [dict(m) for m in maps],
                "count": len(maps), "cached": False}

    def map_meta(self, map_id: Any) -> dict:
        """单张地图元数据（id → `{id,name,street,street_src,has_model}`；查不到 `{}`）。"""
        mid = str(map_id or "").strip()
        if not mid:
            return {}
        with self._lock:
            hit = self._maps_index.get(mid)
        if hit:
            return dict(hit)
        try:
            from src.vision.offline_maps import map_meta as _offline_meta  # noqa: PLC0415
            info = _offline_meta(mid, OFFLINE_PATH, model_ids=self._model_ids())
        except Exception:                            # noqa: BLE001 - 元数据缺失不影响运行
            info = {}
        if info:
            with self._lock:
                self._maps_index[str(info.get("id") or mid)] = dict(info)
        return dict(info) if info else {}

    def live(self) -> dict:
        """高频轻量负载：只回角色坐标/朝向/路径/接管，不做任何编码。

        C-280：优先取主程序遥测（它才是真实来源）；遥测过期才回落到本地 state。
        """
        tm = self.telemetry()
        with self._lock:
            st = self.state
            # C-286：拓扑红点对齐脚底的位移量改用**定位同源口径**——黄点世界 y 是
            # "帽顶/黄点中心"，往下平移 player_hat_to_feet（=minimap_feet_offset_world，
            # 实配 38）才是脚。旧代码用 physics.feet_offset（缺省 45），与定位差 7px，
            # 是"红点相对平台偏高"的现象之一。
            _c = self.cfg if isinstance(self.cfg, dict) else {}
            feet = float(_c.get("player_hat_to_feet")
                         or _c.get("minimap_feet_offset_world")
                         or (_c.get("physics") or {}).get("feet_offset")
                         or 45.0)
            body = {
                "ok": True, "ts": round(time.time(), 3),
                "map_id": st["map_id"], "platform_id": st["platform_id"],
                "world_x": st["world_x"], "world_y": st["world_y"],
                "feet_offset": feet, "facing": st["facing"],
                "path": st.get("path") or [], "target": st.get("target"),
                "fsm_state": st["fsm_state"],
                "override_active": bool(st["override_active"]),
            }
            if tm:
                for k in ("map_id", "platform_id", "world_x", "world_y", "facing",
                          "fsm_state"):
                    if tm.get(k) is not None:
                        body[k] = tm[k]
                body["telemetry_age"] = None
                body["attack_box"] = tm.get("attack_box")
                body["fence_lo"], body["fence_hi"] = tm.get("fence_lo"), tm.get("fence_hi")
                # C-286：世界坐标围栏单独透传（拓扑图专用口径）；fence_lo/hi 保留
                # 屏幕 band（视频叠加层兼容）。拓扑前端只许用 fence_world_*。
                body["fence_world_lo"] = tm.get("fence_world_lo")
                body["fence_world_hi"] = tm.get("fence_world_hi")
                body["fence_pid"] = tm.get("fence_pid")
                body["fence_world_age"] = tm.get("fence_world_age")
                body["fence_src"] = tm.get("fence_src")
                body["fps"] = tm.get("fps")
                body["hp"], body["mp"] = tm.get("hp"), tm.get("mp")
                body["exp_percent"] = tm.get("exp_percent")
                body["total_gain"] = tm.get("total_gain")
                body["avg_exp_per_hour"] = tm.get("avg_exp_per_hour")
                body["realtime_exp_per_hour"] = tm.get("realtime_exp_per_hour")
            return body

    # ---------------- 接管（小游戏高优） ----------------
    def set_override(self, active: bool, game_type: str = "", phase: str = "") -> dict:
        with self._lock:
            was = bool(self.state["override_active"])
            self.state["override_active"] = bool(active)
            if active:
                self.state["override_game_type"] = str(game_type or "")
                self.state["override_phase"] = str(phase or "")
                self.state["override_started_at"] = time.time()
                self._last_frame_sig = None
                self._last_jpeg = None
                self._last_minimap_jpeg = None
            else:
                self.state["override_game_type"] = ""
                self.state["override_phase"] = ""
                self.state["override_started_at"] = 0.0
            if was != bool(active):
                self.push_log("小游戏高优接管：" + ("开始，已暂停画面与推理" if active else "结束，恢复实时"), "warn")
            _ret = {"ok": True, "override_active": self.state["override_active"]}
        try:
            LT.touch_lease(self.cfg.get("live_telemetry"), override=bool(active))
        except Exception:
            pass
        return _ret

    def override_active(self) -> bool:
        with self._lock:
            return bool(self.state["override_active"])

    # ---------------- 预览租约 ----------------
    def touch_lease(self) -> None:
        """续本地租约**并**通知主程序（C-280：写 `logs/live_preview.lease`）。

        主程序读到租约才画标注帧；没有网页访问时它一个像素都不画、一帧都不编码。
        """
        with self._lock:
            self._lease_until = time.time() + FRAME_LEASE_SEC
            _ov = bool(self.state.get("override_active"))
        try:
            LT.touch_lease(self.cfg.get("live_telemetry"), override=_ov)
        except Exception:
            pass

    def lease_active(self) -> bool:
        with self._lock:
            return time.time() < self._lease_until

    # ---------------- 画面 ----------------
    def frame(self, stream: str = "main") -> tuple:
        """返回 `(http_status, jpeg_bytes, extra_headers)`。

        - 接管中 → `(204, None, {"X-Override-Active": "1"})`
        - 还没有首帧 → `(503, None, {})`
        - 画面未变化 → `(204, None, {})`
        - 否则 → `(200, jpeg, {})`
        """
        if self.override_active():
            return 204, None, {"X-Override-Active": "1"}
        if not self.lease_active():
            return 204, None, {"X-Override-Active": "0"}
        now = time.time()
        # C-280：主程序在跑且已产出标注帧 → 直接转发它画好的那一张（零重复绘制）
        if stream == "main":
            live = self.live_preview_jpeg(now)
            if live is not None:
                with self._lock:
                    self._last_frame_at = now
                    self._last_jpeg = live
                return 200, live, {"X-Live-Preview": "1"}
        with self._lock:
            if now - self._last_frame_at < FRAME_MIN_INTERVAL:
                cached = self._last_jpeg if stream == "main" else self._last_minimap_jpeg
                if cached:
                    return 200, cached, {}
            self._last_frame_at = now
        jpeg = self._encode_now(stream)
        if jpeg is None:
            return 503, None, {}
        with self._lock:
            if stream == "main":
                self._last_jpeg = jpeg
            else:
                self._last_minimap_jpeg = jpeg
            if not self._first_frame_at:
                self._first_frame_at = now
        return 200, jpeg, {}

    def live_preview_jpeg(self, now: Optional[float] = None) -> Optional[bytes]:
        """主程序产出的实时标注帧（C-280）。

        两个条件同时满足才用：① 遥测还没过期（说明 run_grind 活着）；② JPEG 的
        mtime 在 `2/preview.hz` 以内（说明它真的在按节拍刷新）。任一不满足都回落
        到原来的抓屏/小地图逻辑——"主程序没跑"时页面行为和以前完全一致。
        """
        try:
            now = time.time() if now is None else float(now)
            if not self.telemetry(now):
                return None
            jpeg = LT.read_preview_jpeg(self.cfg.get("live_telemetry"), now=now)
            if not jpeg:
                return None
            path = LT.preview_path(self.cfg.get("live_telemetry"))
            hz = float(((LT.resolve_config(self.cfg.get("live_telemetry")).get("preview") or {})
                        .get("hz") or 6.0))
            max_age = max(0.35, 2.0 / max(0.2, hz))
            if os.path.isfile(path) and (now - os.path.getmtime(path)) > max_age:
                return None
            return jpeg
        except Exception:
            return None

    def _encode_now(self, stream: str) -> Optional[bytes]:
        """真机有窗口就抓一帧；没有就退化成"小地图 canvas"（仍是真实资产）。"""
        try:
            import cv2                                    # noqa: PLC0415
            cv2.setNumThreads(1)                          # SKILL Step 1
        except Exception:
            cv2 = None
        if cv2 is not None and stream == "main":
            frame = self._grab_screen(cv2)
            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok:
                    return buf.tobytes()
        # 回退：小地图 canvas（base64 PNG）→ 转 JPEG，保证前端有东西看
        entry = load_map_entry(str(self.state.get("map_id") or self._map_id), self.cfg)
        canvas = ((entry or {}).get("miniMap") or {}).get("canvas")
        if not canvas or cv2 is None:
            return None
        try:
            raw = base64.b64decode(canvas)
            img = cv2.imdecode(__import__("numpy").frombuffer(raw, dtype="uint8"), cv2.IMREAD_COLOR)
            if img is None:
                return None
            scale = 3 if stream == "minimap" else 1
            if scale != 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return buf.tobytes() if ok else None
        except Exception:
            return None

    def _grab_screen(self, cv2):
        """只读抓屏（`src/vision/capture.py` 既有链路）；失败返回 None。"""
        try:
            from src.core.window import WindowManager          # noqa: PLC0415
            from src.vision.capture import ScreenCapture       # noqa: PLC0415
            wm = WindowManager(
                target_process_name=str(self.cfg.get("window_process") or "Maplestory_Classic.exe"),
                target_window_title=str(self.cfg.get("window_title") or "冒险岛怀旧服"))
            hwnd = 0
            _h = int(self.cfg.get("window_hwnd") or 0)
            if _h:
                try:
                    wm.select_window(_h)
                    hwnd = _h
                except Exception:
                    hwnd = 0
            if not hwnd:
                hwnd = wm.find_game_window()
            if not hwnd:
                return None
            cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=15)
            try:
                return cap.capture_frame()
            finally:
                try:
                    cap.release()
                except Exception:
                    pass
        except Exception:
            return None

    # ---------------- 进程控制 ----------------
    def command(self, action: str, params: Optional[dict] = None) -> dict:
        """动作白名单在 server 层做；这里只执行。"""
        params = params or {}
        if action == "start":
            return self._start(params)
        if action == "stop":
            return self._stop()
        if action == "update_params":
            return self._update_params(params)
        if action == "select_patrol":
            return self._select_patrol(params)
        if action == "set_skill":
            return self._set_skill(params)
        if action == "key_test":
            return self._key_test(params)
        if action == "set_override":
            return self.set_override(bool(params.get("active")),
                                     params.get("game_type", ""), params.get("phase", ""))
        if action == "list_windows":          # C-266：只读枚举可见窗口
            return {"ok": True, "windows": self.list_windows()}
        if action in ("pause", "resume", "toggle_pause"):
            return self._set_paused(action)
        if action == "reset_patrol_anchor":     # C-325：以当前位置重设锚点巡逻中点
            return self._reset_patrol_anchor()
        if action == "set_map":
            # C-288：切换地图时同步 map_name / map_street（顶部 pill 与下拉框回显）
            mid = str(params.get("map_id") or self._map_id).strip()
            self._map_id = mid
            meta = self.map_meta(mid)
            with self._lock:
                self.state["map_id"] = mid
                self.state["map_name"] = str(meta.get("name") or "")
                self.state["map_street"] = str(meta.get("street") or "")
                self._map_name_id = mid
            # C-291：**把所选的图持久化**（`config.json: last_map_id`）——
            # 重启服务端 / 重开浏览器后仍能回到上次选的图。
            self._remember_map(mid)
            return {"ok": True, "map_id": mid,
                    "map_name": self.state["map_name"],
                    "map_street": self.state["map_street"]}
        return {"ok": False, "error": f"未知动作：{action}"}

    def _remember_map(self, mid: Any, cfg: Optional[Dict[str, Any]] = None) -> bool:
        """C-291：把 `mid` 写入 `config.json: last_map_id`，并同步 `self.cfg`。

        只认纯数字编号（下拉/手输的编号一律是数字），避免把中文名/空串写进去。
        `cfg` 传了就用它（`_start` 已经 load 过一次，不必重复读盘）；否则现读整份
        配置再写 —— **绝不能拿 `self.cfg` 直接落盘**，那可能只是构造时传进来的
        几个字段（会把 config.json 写残）。读/写失败都不影响本次操作，但要同步
        内存值，否则同一进程里 `_start()` 还会用旧图。
        """
        mid = str(mid or "").strip()
        if not mid or not mid.isdigit():
            return False
        # 内存口径先对齐（`snapshot()` 的 map_id 就是读 `self.cfg`），
        # 但**不把 self.cfg 换成整份新配置** —— 构造时传进来的可能只是几个字段。
        try:
            if isinstance(self.cfg, dict):
                self.cfg["last_map_id"] = mid
        except Exception:
            pass
        try:
            conf = cfg if isinstance(cfg, dict) else load_config()
            if str(conf.get("last_map_id") or "") != mid:
                conf["last_map_id"] = mid
                save_config(conf)
            return True
        except Exception:                                  # noqa: BLE001
            return False

    def _set_paused(self, action: str) -> dict:
        """C-258：暂停/恢复。主程序在跑时优先写"暂停请求"文件给它读；
        否则只改本地状态（前端按钮仍可用，便于试运行阶段演示）。"""
        with self._lock:
            cur = bool(self.state.get("paused", False))
            want = {"pause": True, "resume": False}.get(action, not cur)
            self.state["paused"] = want
            running = self.proc is not None and self.proc.poll() is None
        # 与主程序通信：写一个请求文件（主程序只读，不涉及任何注入/内存读取）
        try:
            os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
            with open(os.path.join(ROOT, "logs", "pause_request.txt"), "w",
                      encoding="utf-8") as f:
                f.write("pause" if want else "resume")
        except OSError:
            pass
        self.push_log("[pause] " + ("已暂停" if want else "已恢复")
                      + ("（已同步给主程序）" if running else "（主程序未运行，仅记录状态）"))
        return {"ok": True, "paused": want, "running": running}

    def _start(self, params: dict) -> dict:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": False, "error": "已在运行"}
            try:
                import grind_ui as G                        # noqa: PLC0415
                cfg = load_config()
                _sec = params.get("seconds")
                if _sec is None or str(_sec).strip() == "":
                    _sec = "0"                     # C-261：空 = 一直运行
                ui = {"dry_run": bool(params.get("dry_run", False)),
                      "preview": bool(params.get("preview", False)),
            # C-328：按键审计（UI 显式给了就听 UI，否则跟 config.key_audit.enabled）
            "record_keys": bool(params.get("record_keys")
                                if params.get("record_keys") is not None
                                else ((cfg.get("key_audit") or {}).get("enabled", False))),
                      "seconds": str(_sec),
                      "map_id": str(params.get("map_id") or self._map_id),
                      "home_pid": str(params.get("home_pid") or ""),
                      "grind_mode": str(params.get("grind_mode")
                                        or (cfg.get("grind") or {}).get("mode") or "patrol"),
                      "input_driver": str(params.get("input_driver")
                                          or cfg.get("input_driver") or "auto"),
                      "input_mode": str(params.get("input_mode")
                                        or cfg.get("input_mode") or "foreground")}
                G.apply_ui_config(cfg, ui)
                args = G.build_run_args(cfg, ui)
                # C-291：启动即记住目标图（重启服务端后自动恢复上一次所选地图）
                self._remember_map(ui.get("map_id"), cfg)
            except Exception as e:                          # noqa: BLE001
                return {"ok": False, "error": f"参数错误：{e}"}
            py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
            if not os.path.isfile(py):
                py = sys.executable
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                _wt = str((self.cfg or {}).get("window_title") or "")
                _wp = str((self.cfg or {}).get("window_process") or "")
                _wh = int((self.cfg or {}).get("window_hwnd") or 0)
                if _wh and not self._hwnd_valid(_wh):
                    # C-269：句柄已失效 → 清掉并继续按标题/进程探测（不传 --hwnd）
                    self.push_log(f"[窗口] 句柄 {_wh} 已失效，自动回退按标题/进程查找", "warn")
                    self.cfg["window_hwnd"] = 0
                    _wh = 0
                if _wt:
                    args += ["--window-title", _wt]
                if _wp:
                    args += ["--window-process", _wp]
                if _wh:
                    args += ["--hwnd", str(_wh)]
                _prof = str((self.cfg or {}).get("player_profile") or "")
                if _prof:
                    args += ["--player-profile", _prof]
                # C-300：透传双机参数（capture_source / uvc / input_sink / serial / net）
                _dual_cfg = dict(cfg)
                if isinstance(self.cfg, dict):
                    for _dk in ("capture_source", "input_sink", "uvc", "serial", "net"):
                        if _dk in self.cfg and self.cfg[_dk] not in (None, ""):
                            _dual_cfg[_dk] = self.cfg[_dk]
                args += build_dual_machine_args(_dual_cfg, params)
                args += ["--control-stdin"]    # C-325：stdin NDJSON 控制通道（EOF 静默退出）
                self.proc = subprocess.Popen(
                    [py, RUN_GRIND] + args, cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace", env=env, creationflags=flags)
            except Exception as e:                          # noqa: BLE001
                return {"ok": False, "error": f"启动失败：{e}"}
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
            self.push_log("已启动打怪主程序：" + " ".join(args))
            # C-288：启动即把目标图写进状态（顶部 pill 与下拉框立刻一致）
            _mid = str(params.get("map_id") or self._map_id).strip()
            if _mid:
                _meta = self.map_meta(_mid)
                self._map_id = _mid
                self.state["map_id"] = _mid
                self.state["map_name"] = str(_meta.get("name") or "")
                self.state["map_street"] = str(_meta.get("street") or "")
                self._map_name_id = _mid
            return {"ok": True}

    # ---------------- C-269：快速退出原因归类 ----------------
    _EXIT_HINTS = (
        (("没找到游戏窗口", "窗口没找到", "title="), "找不到游戏窗口（标题/进程名对不上，或游戏未启动）"),
        (("取不到游戏客户区", "客户区"), "取不到客户区（窗口最小化/已关闭/权限级不同被 UIPI 拦）"),
        (("抓帧", "capture", "截图失败", "BitBlt", "WGC"), "抓帧失败（窗口不可见或被遮挡/驱动异常）"),
        (("采集卡", "uvc"), "采集卡打开失败（采集卡被占用/无信号或设备索引不对）"),
        (("小地图", "OCR", "标题"), "小地图标题 OCR 失败（可能未传 --map 且自动识别不出地图）"),
        (("模型", "onnx", "best.onnx", "NoSuchFile"), "模型/地图文件缺失（检查 models/ 与 assets/）"),
        (("地图", "map_id", "map.json", "拓扑"), "地图数据缺失或地图 ID 无法解析"),
        (("Access is denied", "拒绝访问", "admin", "管理员", "UIPI"), "权限不足（需以管理员运行以加载 Interception）"),
    )

    def _diagnose_hint(self, tail: str, alltext: str) -> str:
        """把最后一条失败/全部失败文本归类成一句人话原因。"""
        hay = f"{tail}\n{alltext}"
        for keys, hint in self._EXIT_HINTS:
            if any(k.lower() in hay.lower() for k in keys):
                return hint
        return ""

    def _pump(self, proc: subprocess.Popen) -> None:
        t0 = time.time()
        fails: list = []
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.strip():
                    txt = line.rstrip()
                    self.push_log(txt)
                    if ("[失败]" in txt) or ("ERROR" in txt) or ("Traceback" in txt):
                        fails.append(txt)
        except Exception:
            pass
        rc = None
        try:
            rc = proc.wait(timeout=3)
        except Exception:
            try:
                rc = proc.poll()
            except Exception:
                rc = None
        _elapsed = time.time() - t0
        if rc not in (0, None):
            # C-268：非 0 退出 → error 级别透传，快速退出（≤5s）额外标红
            _quick = _elapsed <= 5.0
            _tail = fails[-1] if fails else ""
            self._last_start_error = _tail or f"exit={rc}"
            if any(k in (_tail or "") for k in ("已失效", "没找到游戏窗口",
                                               "取不到游戏客户区", "客户区")):
                self.clear_stale_hwnd(_tail[:60])
            _hint = self._diagnose_hint(_tail, "".join(fails))
            msg = (f"[失败] 打怪主程序退出码={rc}"
                   + ("（启动后 %.1fs 内退出）" % _elapsed if _quick else "")
                   + (f"｜原因：{_hint}" if _hint else "")
                   + (f"｜最后一条：{_tail}" if _tail else ""))
            self.push_log(msg, "error")
        else:
            self.push_log("打怪主程序已退出")

    def _stop(self) -> dict:
        with self._lock:
            p = self.proc
        if p is None or p.poll() is not None:
            return {"ok": True, "note": "没有在跑的进程"}
        try:
            p.terminate()
        except Exception:
            pass
        for _ in range(60):
            if p.poll() is not None:
                break
            time.sleep(0.1)
        else:
            try:
                p.kill()
            except Exception:
                pass
        self.push_log("已停止打怪主程序", "warn")
        return {"ok": True}

    def _reset_patrol_anchor(self) -> dict:
        """C-325：请求挂机进程「以当前位置重设巡逻中点」。

        双通道（互为兜底，都只置标志位，不重启进程）：
          1. 请求文件 `logs/anchor_reset.req`（与 `logs/pause_request.txt` 同机制，挂机侧 5Hz 轮询消费后删除）；
          2. stdin NDJSON `{"cmd":"anchor_reset"}`（进程以 `--control-stdin` 启动时；加锁 + flush + 异常兜底）。
        """
        wrote_file = False
        try:
            os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
            with open(os.path.join(ROOT, "logs", "anchor_reset.req"), "w",
                      encoding="utf-8") as fp:
                fp.write("anchor_reset\n")
            wrote_file = True
        except Exception as e:              # noqa: BLE001
            self.push_log(f"[锚点] 写请求文件失败：{e}", "warn")
        sent_stdin = False
        proc = self.proc
        if proc is not None and getattr(proc, "stdin", None) is not None:
            with self._stdin_lock:
                try:
                    proc.stdin.write(json.dumps({"cmd": "anchor_reset"}) + "\n")
                    proc.stdin.flush()
                    sent_stdin = True
                except Exception as e:      # noqa: BLE001  — 管道断开/进程已退出：不抛，靠文件兜底
                    self.push_log(f"[锚点] stdin 通道不可用（靠请求文件兜底）：{e}", "warn")
        if not wrote_file and not sent_stdin:
            return {"ok": False, "error": "两条通道都不可用"}
        self.push_log("[锚点] 已请求以当前位置重设巡逻中点", "info")
        return {"ok": True, "via_file": wrote_file, "via_stdin": sent_stdin}

    def _update_params(self, params: dict) -> dict:
        cfg = load_config()
        grind = cfg.setdefault("grind", {})
        changed = []
        for k, v in params.items():
            # C-263：`mode` / `attack_mode` 有专门的白名单分支，不再走这条通用通道
            if k in ("attack_interval_sec", "level_band_px"):
                grind[k] = v
                changed.append(k)
            elif k in ("speed_pct", "teleport_distance", "feet_offset"):
                # C-264：数值字段强制 isfinite（字符串 "NaN"/"Infinity" 同样拒绝）
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    continue
                phys = cfg.setdefault("physics", {})
                phys[k] = fv
                changed.append("physics." + k)
            elif k == "key_audit_enabled":   # C-328：按键审计开关（网页勾选即持久化）
                ka = cfg.setdefault("key_audit", {})
                ka["enabled"] = bool(v)
                changed.append("key_audit.enabled")
            elif k == "patrol_range_mode":       # C-325：锚点巡逻范围模式
                mv = str(v or "").strip().lower()
                if mv in ("platform", "anchor_center"):
                    grind["patrol_range_mode"] = mv
                    changed.append("patrol_range_mode")
            elif k in ("patrol_left_range_px", "patrol_right_range_px"):   # C-325：左右半径
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and 40.0 <= fv <= 1200.0:
                    grind[k] = int(round(fv))
                    changed.append(k)
            elif k == "map_id":
                cfg["last_map_id"] = v
                changed.append("last_map_id")
            elif k == "mode":         # C-263：挂机模式（map / patrol，兼容旧值 full）
                mv = str(v).strip().lower()
                if mv == "full":
                    mv = "map"
                if mv in ("patrol", "map"):
                    grind["mode"] = mv
                    cfg["mode"] = mv
                    changed.append("mode")
            elif k in ("window_title", "window_process"):   # C-266：窗口绑定
                sv = str(v or "").strip()
                if sv:
                    cfg[k] = sv
                    changed.append(k)
            elif k == "window_hwnd":                        # C-266：句柄（0=清除）
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv) or fv < 0:
                    continue
                cfg["window_hwnd"] = int(fv)
                changed.append("window_hwnd")
            elif k == "player_detector_mode":               # C-266：人物识别方式
                pm = str(v or "").strip().lower()
                if pm in ("fusion", "opencv", "yolo"):
                    cfg["player_detector_mode"] = pm
                    changed.append("player_detector_mode")
            elif k in ("player_hat_to_feet", "player_yolo_confidence"):
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    continue
                cfg[k] = fv
                changed.append(k)
            elif k == "player_nametag_masked":
                cfg[k] = bool(v)
                changed.append(k)
            elif k == "player_profile":                     # C-266 / C-278：角色预设
                pv = sanitize_name(str(v or "").strip())
                if not pv:
                    continue
                try:
                    known = merge_profiles(cfg.get("player_profiles") or {},
                                           scan_player_dirs())
                except Exception:                           # noqa: BLE001
                    known = {n: {} for n in (cfg.get("player_profiles") or {})}
                if pv not in known:
                    # 既不在 config 也不在 assets/players/ → 不静默新建，交给前端提示
                    self.push_log(f"[人物] 未知角色预设「{pv}」（可用：{', '.join(known) or '无'}）",
                                  "warn")
                    continue
                # C-278：把目录发现到的 template_dir / model / job / hat_to_feet **补缺**写进 config，
                # 这样下次 run_grind 不必依赖扫描也能拿到同一套资产（持久化）。
                _persist = persist_profile(cfg, pv)
                _entry = (cfg.get("player_profiles") or {}).get(pv) or {}
                if _entry.get("job"):
                    cfg.setdefault("grind", {})["job"] = str(_entry["job"]).strip().lower()
                if _entry.get("player_hat_to_feet") is not None:
                    cfg["player_hat_to_feet"] = float(_entry["player_hat_to_feet"])
                self.push_log(f"[人物] 切换角色预设 → {pv}"
                              f"（模板={_persist.get('template_dir') or 'assets/templates'}，"
                              f"目录{'已找到' if _persist.get('found') else '未找到'}）")
                changed.append("player_profile")
            elif k in ("input_driver", "input_mode"):        # C-266：输入驱动/模式
                iv = str(v or "").strip().lower()
                if (k == "input_driver" and iv in ("auto", "interception", "win32")) or \
                        (k == "input_mode" and iv in ("foreground", "background")):
                    cfg[k] = iv
                    changed.append(k)
            elif k == "potions":                             # C-266：药水开关/按键/阈值
                if isinstance(v, dict):
                    pot = grind.setdefault("potions", {})
                    for pk, pv2 in v.items():
                        if pk in ("hp_key", "mp_key"):
                            pot[pk] = str(pv2 or "").strip()[:16]
                        elif pk == "enabled":
                            pot[pk] = bool(pv2)
                        elif pk in ("hp_threshold", "mp_threshold"):
                            try:
                                fv = float(pv2)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv):
                                continue
                            pot[pk] = fv if fv <= 1.0 else fv / 100.0
                        elif pk == "cooldown_sec":          # C-280：冷却时间
                            try:
                                fv = float(pv2)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv) or fv < 0 or fv > 30:
                                continue
                            pot[pk] = fv
                        elif pk == "eval_hz":               # C-280：评估频率（1~30Hz）
                            try:
                                fv = float(pv2)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv) or fv < 1.0 or fv > 30.0:
                                continue
                            pot[pk] = fv
                    changed.append("potions")
            elif k == "jump_key":     # C-265：跳跃键
                jk = str(v or "").strip().lower()
                if jk:
                    grind["jump_key"] = jk
                    changed.append("jump_key")
            elif k == "teleport_key":  # C-265：瞬移键（允许置空=关闭）
                tk = str(v or "").strip().lower()
                grind["teleport_key"] = tk
                changed.append("teleport_key")
            elif k in ("teleport_trigger_dist", "teleport_cooldown_sec"):  # C-265
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv) or fv < 0:
                    continue
                grind[k] = fv
                changed.append(k)
            elif k == "attack_key":    # C-265：单攻键与 skills.single.key 同步
                ak = str(v or "").strip().lower()
                if ak:
                    grind["attack_key"] = ak
                    cfgs = cfg.setdefault("skills", {})
                    sg = dict(cfgs.get("single") or {})
                    sg["key"] = ak
                    cfgs["single"] = sg
                    changed.append("attack_key")
            elif k == "attack_mode":  # C-263：攻击方式 hold / tap
                av = str(v).strip().lower()
                if av in ("hold", "tap"):
                    grind["attack_mode"] = av
                    changed.append("attack_mode")
            elif k == "attack_hold_human":     # C-263：拟人参数（部分合并）
                if isinstance(v, dict):
                    hh = dict(grind.get("attack_hold_human") or {})
                    _ok = True
                    for _rk, _rv in v.items():
                        if _rk in ("repress_interval_range", "release_ms_range",
                                   "tap_interval_range"):
                            if (isinstance(_rv, (list, tuple)) and len(_rv) >= 2
                                    and all(isinstance(x, (int, float)) for x in _rv[:2])):
                                hh[_rk] = [float(_rv[0]), float(_rv[1])]
                            else:
                                _ok = False
                        elif _rk == "tap_burst_prob":
                            if isinstance(_rv, (int, float)):
                                hh[_rk] = max(0.0, min(1.0, float(_rv)))
                            else:
                                _ok = False
                    if _ok:
                        grind["attack_hold_human"] = hh
                        changed.append("attack_hold_human")
            elif k == "auto_switch":      # C-264：自动切层开关
                grind.setdefault("auto_switch", {})["enabled"] = bool(v)
                changed.append("auto_switch")
            elif k == "fence":            # C-285：围栏边距/滞回释放余量
                if isinstance(v, dict):
                    for fk, fv in v.items():
                        if fk == "custom_fence_bounds":
                            continue      # 走下面的专用分支
                        if fk in ("fence_left_margin_px", "fence_right_margin_px"):
                            if fv is None or str(fv).strip() == "":
                                grind[fk] = None       # 留空 = 跟随通用边距
                                changed.append(fk)
                                continue
                        try:
                            fn = int(float(fv))
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(float(fv)):
                            continue
                        if fk in ("fence_margin_px", "fence_left_margin_px",
                                  "fence_right_margin_px"):
                            grind[fk] = max(20, fn)    # 与 _resolve_world_fence_bounds 同下限
                        elif fk == "fence_release_extra_px":
                            grind[fk] = max(0, min(300, fn))
                        else:
                            continue
                        changed.append(fk)
            elif k == "custom_fence_bounds":   # C-285：按图按平台自定义区间
                if isinstance(v, dict):
                    cb = dict(grind.get("custom_fence_bounds") or {})
                    for mid, per in v.items():
                        _mkey = str(mid)
                        if per is None:
                            cb.pop(_mkey, None)          # 整图恢复默认
                            changed.append(f"fence:{_mkey}")
                            continue
                        if not isinstance(per, dict):
                            continue
                        slot = dict(cb.get(_mkey) or {})
                        for pid, bounds in per.items():
                            _pkey = str(int(pid))
                            if bounds is None:
                                slot.pop(_pkey, None)    # 单平台恢复默认
                                changed.append(f"fence:{_mkey}#{_pkey}")
                                continue
                            try:
                                lo, hi = float(bounds[0]), float(bounds[1])
                            except (TypeError, ValueError, IndexError):
                                self.push_log(f"[围栏] 平台#{_pkey} 区间非法"
                                              f"（应为 [lo, hi]）", "warn")
                                continue
                            if not (math.isfinite(lo) and math.isfinite(hi)):
                                continue
                            if not lo < hi:
                                self.push_log(f"[围栏] 平台#{_pkey} 区间需 lo < hi"
                                              f"（收到 {lo:g}, {hi:g}）→ 拒绝", "warn")
                                continue
                            slot[_pkey] = [int(lo), int(hi)]
                            changed.append(f"fence:{_mkey}#{_pkey}")
                        if slot:
                            cb[_mkey] = slot
                        else:
                            cb.pop(_mkey, None)
                    grind["custom_fence_bounds"] = cb
            elif k == "potions":          # C-264：自动喝药开关
                grind.setdefault("potions", {})["enabled"] = bool(v)
                changed.append("potions")
            elif k == "patrol_platforms":  # C-264：巡逻平台列表
                if isinstance(v, (list, tuple)):
                    try:
                        grind["patrol_platforms"] = [int(x) for x in v]
                        changed.append("patrol_platforms")
                    except (TypeError, ValueError):
                        pass
            elif k in ("model", "stride", "facing_detect"):   # C-264：视觉设置
                vis = cfg.setdefault("vision", {})
                if k == "stride":
                    try:
                        vis["stride"] = max(1, int(float(v)))
                    except (TypeError, ValueError):
                        continue
                else:
                    vis[k] = v
                changed.append("vision." + k)
            elif k == "skills_mode":  # C-263：技能释放模式
                sm = str(v).strip().lower()
                if sm in ("coexist", "single_only", "aoe_only"):
                    cfg.setdefault("skills", {})["mode"] = sm
                    changed.append("skills_mode")
            elif k == "job":          # C-261：职业白名单
                jv = str(v).strip().lower()
                if jv in ("ice_lightning", "archer"):
                    cfg.setdefault("grind", {})["job"] = jv
                    changed.append("job")
            elif k == "teleport":         # C-290：瞬移统一开关 + 键位/距离联动
                if isinstance(v, dict):
                    for tk, tv in v.items():
                        if tk == "teleport_enabled":
                            grind["teleport_enabled"] = bool(tv)
                            changed.append("teleport_enabled")
                        elif tk == "teleport_key":
                            # 空串 = 不配置（PathFSM 会过滤全部瞬移边）
                            tkv = str(tv or "").strip().lower()
                            if len(tkv) > 12:      # 明显不是键名 → 拒绝
                                continue
                            grind["teleport_key"] = tkv
                            changed.append("teleport_key")
                        elif tk == "teleport_distance":
                            try:
                                fv = float(tv)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv):
                                continue
                            # 与 PathFSM `_teleport_geom_ok` 的合理区间一致（60~600px）
                            fv = max(60.0, min(600.0, fv))
                            cfg.setdefault("physics", {})["teleport_distance"] = fv
                            changed.append("teleport_distance")
                        elif tk in ("teleport_cooldown_sec", "teleport_settle_sec"):
                            try:
                                fv = float(tv)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv):
                                continue
                            lo, hi = (0.1, 3.0) if tk == "teleport_cooldown_sec" else (0.0, 1.5)
                            grind[tk] = max(lo, min(hi, fv))
                            changed.append(tk)
            elif k == "compute_device":       # C-259：顶层推理设备（白名单过滤）
                dev = str(v).strip().lower()
                if dev in ("auto", "dml", "directml", "cuda", "cpu"):
                    cfg["compute_device"] = dev
                    changed.append("compute_device")
            elif k == "capture_source":       # C-301：帧来源白名单（local / tcp / uvc）
                cs = str(v or "").strip().lower()
                if cs in ("local", "tcp", "uvc"):
                    cfg["capture_source"] = cs
                    changed.append("capture_source")
            elif k == "input_sink":           # C-301：键鼠输出白名单（local / tcp / serial）
                sk = str(v or "").strip().lower()
                if sk in ("local", "tcp", "serial"):
                    cfg["input_sink"] = sk
                    changed.append("input_sink")
            elif k == "uvc":                  # C-301：USB HDMI 采集卡参数
                if isinstance(v, dict):
                    from src.net.frame_source import parse_crop  # noqa: PLC0415
                    uvc = dict(cfg.get("uvc") or {})
                    uvc_changed = False
                    for uk, uv in v.items():
                        if uk == "device_index":
                            try:
                                fv = float(uv)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv) or fv < 0 or fv > 64:
                                continue
                            uvc["device_index"] = int(fv)
                            uvc_changed = True
                        elif uk in ("width", "height", "fps", "buffersize"):
                            try:
                                fv = float(uv)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv):
                                continue
                            bounds = {"width": (64, 7680), "height": (64, 4320),
                                      "fps": (1, 240), "buffersize": (0, 16)}[uk]
                            iv = int(fv)
                            if bounds[0] <= iv <= bounds[1]:
                                uvc[uk] = iv
                                uvc_changed = True
                        elif uk == "fourcc":
                            fc = str(uv or "").strip().upper()
                            if fc == "" or (len(fc) == 4 and fc.isalnum()):
                                uvc["fourcc"] = fc
                                uvc_changed = True
                        elif uk == "auto_crop":
                            uvc["auto_crop"] = bool(uv)
                            uvc_changed = True
                        elif uk == "crop":
                            try:
                                parsed = parse_crop(uv)
                            except ValueError:
                                continue
                            uvc["crop"] = list(parsed) if parsed is not None else None
                            uvc_changed = True
                        elif uk in ("reconnect_sec", "stale_sec"):
                            try:
                                fv = float(uv)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(fv) or not (0.05 <= fv <= 30.0):
                                continue
                            uvc[uk] = round(fv, 3)
                            uvc_changed = True
                    if uvc_changed:
                        cfg["uvc"] = uvc
                        changed.append("uvc")
            elif k == "serial":               # C-301：串口硬件 HID 桥参数
                if isinstance(v, dict):
                    ser = dict(cfg.get("serial") or {})
                    ser_changed = False
                    if "port" in v:
                        sp = str(v.get("port") or "").strip()[:32]
                        if sp:
                            ser["port"] = sp
                            ser_changed = True
                    if "baud" in v:
                        try:
                            fv = float(v.get("baud"))
                        except (TypeError, ValueError):
                            fv = float("nan")
                        if math.isfinite(fv) and 9600 <= int(fv) <= 4000000:
                            ser["baud"] = int(fv)
                            ser_changed = True
                    if ser_changed:
                        cfg["serial"] = ser
                        changed.append("serial")
            elif k == "rest":                 # C-314：定期休息（Rest Mode）参数
                if isinstance(v, dict):
                    rst = dict(grind.get("rest") or {})
                    rst_changed = False
                    if "enabled" in v:
                        rst["enabled"] = bool(v.get("enabled"))
                        rst_changed = True
                    for rk, lo_min in (("grind_minutes_range", 0.1), ("rest_minutes_range", 0.05)):
                        if rk in v and isinstance(v.get(rk), (list, tuple)) and len(v.get(rk)) >= 2:
                            try:
                                a, b = float(v[rk][0]), float(v[rk][1])
                            except (TypeError, ValueError):
                                continue
                            if math.isfinite(a) and math.isfinite(b):
                                a, b = max(lo_min, a), max(lo_min, b)
                                if b < a:
                                    a, b = b, a
                                rst[rk] = [round(a, 2), round(b, 2)]
                                rst_changed = True
                    if "exp_gain_target_pct" in v:
                        try:
                            fv = float(v.get("exp_gain_target_pct"))
                        except (TypeError, ValueError):
                            fv = float("nan")
                        if math.isfinite(fv) and 0.0 <= fv <= 1000.0:
                            rst["exp_gain_target_pct"] = round(fv, 2)
                            rst_changed = True
                    if "spot_preference" in v:
                        sp = str(v.get("spot_preference") or "auto").strip().lower()
                        if sp in ("auto", "rope", "platform"):
                            rst["spot_preference"] = sp
                            rst_changed = True
                    if "seek_timeout_sec" in v:
                        try:
                            fv = float(v.get("seek_timeout_sec"))
                        except (TypeError, ValueError):
                            fv = float("nan")
                        if math.isfinite(fv) and 1.0 <= fv <= 600.0:
                            rst["seek_timeout_sec"] = round(fv, 1)
                            rst_changed = True
                    if rst_changed:
                        grind["rest"] = rst
                        changed.append("rest")
        if changed:
            save_config(cfg)
            self.cfg = cfg
        return {"ok": True, "changed": changed}

    def _select_patrol(self, params: dict) -> dict:
        plats = params.get("platforms") or []
        cfg = load_config()
        grind = cfg.setdefault("grind", {})
        grind["patrol_platforms"] = [int(x) for x in plats]
        save_config(cfg)
        self.cfg = cfg
        return {"ok": True, "patrol_platforms": grind["patrol_platforms"]}

    def _set_skill(self, params: dict) -> dict:
        """C-267：保存技能槽。**未传 key 时保留原 key**（绝不回退 ctrl/alt 覆盖键位设置）。"""
        cfg = load_config()
        skills = cfg.setdefault("skills", {})
        _mode = str(params.get("mode") or "").strip().lower()
        if _mode in ("coexist", "single_only", "aoe_only"):
            skills["mode"] = _mode
        sid = str(params.get("id") or "")
        if not sid and _mode:
            save_config(cfg)
            self.cfg = cfg
            return {"ok": True, "skills": skills}
        if sid not in ("single", "aoe", "melee_push"):
            sid = "single"
        is_aoe = sid in ("aoe", "melee_push")
        is_push = sid == "melee_push"
        _old = dict(skills.get(sid) or {})
        _dflt = {"single": "ctrl", "aoe": "alt", "melee_push": "ctrl"}[sid]
        # key：显式传入（含空串=清空）才动；未传或 None → 保留原值
        _raw_key = params.get("key", None)
        if _raw_key is None and "key" not in params:
            key = str(_old.get("key") or (_dflt if not _old else ""))
            _key_given = False
        else:
            key = str(_raw_key or "").strip().lower()
            _key_given = True     # 显式空串 = 用户要清空该槽位按键
        try:
            entry = {
                "key": key,
                "reach": float(params.get("reach") or _old.get("reach")
                               or (80 if is_push else 150)),
                "height": float(params.get("height") or _old.get("height")
                                or (90 if is_push else 100)),
                "aoe": bool(params.get("aoe", _old.get("aoe", is_aoe))),
                "cooldown": float(params.get("cooldown") or _old.get("cooldown")
                                  or (0.5 if is_push else (0.6 if is_aoe else 0.65))),
                "min_targets": int(params.get("min_targets")
                                   or _old.get("min_targets")
                                   or (1 if is_push else (2 if is_aoe else 1))),
            }
        except (TypeError, ValueError):
            return {"ok": False, "error": "技能参数非法"}
        if is_push:
            entry["min_targets"] = max(1, entry["min_targets"])
        elif is_aoe:
            entry["min_targets"] = max(2, entry["min_targets"])
        else:
            entry["min_targets"] = max(1, entry["min_targets"])
        skills[sid] = entry
        # 只有「显式传入非空 key」且是单攻槽，才同步 grind.attack_key
        if sid == "single" and _key_given and key:
            g = cfg.setdefault("grind", {})
            g["attack_key"] = entry["key"]
            atk = g.setdefault("attack", {})
            atk["front"] = int(entry["reach"])
            atk["back"] = int(entry["reach"])
            atk["up"] = int(entry["height"])
            atk["down"] = int(entry["height"])
            atk["min_targets"] = int(entry["min_targets"])
        save_config(cfg)
        self.cfg = cfg
        return {"ok": True, "skills": skills}

    def _key_test(self, params: dict) -> dict:
        """按键测试：只报"要不要发"，不在这里合成输入（SKILL Step 1 硬约束）。"""
        key = str(params.get("key") or "")
        return {"ok": True, "key": key,
                "note": "键位测试已记录；实际注入由打怪主程序经由既有驱动完成"}
