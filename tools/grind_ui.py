"""grind_ui.py - 本地测试控制台（tkinter，暗黑主题，零第三方依赖）

设计要点（C-241）
----------------
1. **不把 40Hz 控制环塞进 tkinter 主线程**：UI 只负责用 `subprocess.Popen` 起
   `run_grind.py`，在独立读线程里把 stdout/stderr 刷到日志区。
2. **纯函数抽出来便于离线单测**：
   - `build_run_args(cfg, ui)` → 命令行参数列表
   - `apply_ui_config(cfg, ui)` → 就地改 config dict（不丢其它字段）
   - `merge_hold_human(...)` / `parse_range(...)` 等小工具
3. **停止时优先优雅终止**：先 `terminate()`，给 `run_grind.py` 的 `finally`
   留时间全松键；超时才 `kill()`。

启动：双击根目录 `启动控制台.cmd`，或
    .venv/Scripts/python.exe tools/grind_ui.py
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "config.json")
LOG_DIR = os.path.join(ROOT, "logs")
RUN_GRIND = os.path.join(ROOT, "tools", "run_grind.py")

# ---------------------------------------------------------------- 字体
def pick_font(size: int = 10, bold: bool = False, root=None):
    """C-254：全局统一黑体。找不到就回退（微软雅黑 → 宋体 → Tk 默认）。

    返回 tkinter 字体元组，可直接给 `font=` 用。
    """
    fams = ("SimHei", "黑体", "Heiti SC", "微软雅黑", "Microsoft YaHei",
            "SimSun", "宋体", "TkDefaultFont")
    fam = "TkDefaultFont"
    try:
        import tkinter.font as tkfont  # noqa: F401
        _r = root if root is not None else _probe_root()
        avail = set(_r.tk.call("font", "families"))
        for f in fams:
            if f in avail:
                fam = f
                break
    except Exception:
        fam = fams[0]
    if fam == "TkDefaultFont":
        return ("TkDefaultFont", size + 1, "bold") if bold else ("TkDefaultFont", size + 1)
    return (fam, size, "bold") if bold else (fam, size)


_ROOT_CACHE = {"root": None}


def _probe_root():
    """拿一个 Tk 实例用于查询字体族（Tk 必须在主线程创建）。"""
    if _ROOT_CACHE["root"] is None:
        _ROOT_CACHE["root"] = tk.Tk()
        _ROOT_CACHE["root"].withdraw()
    return _ROOT_CACHE["root"]


# ---------------------------------------------------------------- 主题
THEMES = {
    "apple": {
        "name": "Apple Glass",
        # 浅色毛玻璃：底色走"弥散渐变"的近似（tkinter 无 blur，用多层柔和色阶等效）
        "bg": "#F4F3EF", "card": "#FFFFFF", "border": "#E6E4DF",
        "fg": "#1D1D1F", "fg_dim": "#6E6E73",
        "accent": "#007AFF", "accent_fg": "#FFFFFF",
        "danger": "#FF3B30", "danger_fg": "#FFFFFF",
        "ok": "#34C759", "warn": "#FF9F0A", "hold": "#AF52DE",
        "entry_bg": "#FBFAF8", "log_bg": "#FFFFFF", "log_fg": "#1D1D1F",
        "hl": {"[human]": "#AF52DE", "[stuck]": "#FF9F0A", "[recover]": "#007AFF",
               "[rear]": "#32ADE6", "[climb]": "#1B7F3B", "[pathfsm]": "#0057C2",
               "[到达]": "#34C759", "[stop]": "#FF3B30", "ERROR": "#FF3B30",
               "Traceback": "#FF3B30", "[检测]": "#8E8E93", "[ui]": "#6E6E73"},
    },
}
DEFAULT_THEME = "apple"
TH = dict(THEMES[DEFAULT_THEME])   # 当前生效色板（供旧代码直接引用）


def theme_names():
    """给 UI 下拉用的显示名列表 → [(key, label)]。"""
    return [(k, v["name"]) for k, v in THEMES.items()]




# ---------------------------------------------------------------- 显示名映射（C-254）
# C-263：全图模式值与 ControlWorker 对齐为 "map"（旧配置里的 "full" 仍能读）
MODE_LABELS = {"单台巡逻": "patrol", "全图扫荡": "map"}
MODE_ALIASES = {"full": "map"}
SKILL_MODE_LABELS = {"单群共存": "coexist", "仅单攻": "single_only", "仅群攻": "aoe_only"}
SKILL_SLOTS = ("single", "aoe", "melee_push")
SKILL_SLOT_LABELS = {"单攻": "single", "群攻": "aoe", "近战推怪": "melee_push"}
SKILL_DEFAULTS = {
    "single": {"key": "ctrl", "reach": 150.0, "height": 100.0, "aoe": False,
               "min_targets": 1, "cooldown": 0.65},
    "aoe": {"key": "alt", "reach": 200.0, "height": 120.0, "aoe": True,
            "min_targets": 2, "cooldown": 1.2},
    "melee_push": {"key": "ctrl", "reach": 80.0, "height": 90.0, "aoe": True,
                   "min_targets": 1, "cooldown": 0.5},
}
ATTACK_MODE_LABELS = {"长按攻击": "hold", "逐次点按": "tap"}
# C-259：YOLO 推理设备（对应 config.json 顶层 compute_device）
COMPUTE_DEVICE_LABELS = {
    "自动 (CUDA→DML→CPU)": "auto",
    "DirectML (Win独显/核显)": "dml",
    "CUDA (N卡)": "cuda",
    "CPU": "cpu",
}
COMPUTE_DEVICE_VALID = ("auto", "dml", "directml", "cuda", "cpu")
# C-261：职业（冰雷 / 弓手）
JOB_LABELS = {"冰雷": "ice_lightning", "弓手": "archer"}
JOB_VALID = ("ice_lightning", "archer")
# C-266：人物识别方式 / 输入驱动 / 输入模式
PLAYER_MODE_LABELS = {"融合模式 (fusion)": "fusion", "纯模板 (opencv)": "opencv",
                      "纯 YOLO (yolo)": "yolo"}
INPUT_DRIVER_LABELS = {"自动": "auto", "Interception": "interception", "Win32": "win32"}
INPUT_MODE_LABELS = {"前台": "foreground", "后台": "background"}

# ================================================================
#  纯函数区（离线单测直接调）
# ================================================================
def parse_range(text: str, default: Tuple[float, float]) -> List[float]:
    """把 "2.5, 6" / "[2.5,6]" / "2.5 6" 解析成 `[lo, hi]`；解析失败用默认值。"""
    try:
        cleaned = str(text).replace("[", " ").replace("]", " ").replace(",", " ")
        parts = [p for p in cleaned.split() if p]
        if len(parts) < 2:
            return [float(default[0]), float(default[1])]
        lo, hi = float(parts[0]), float(parts[1])
        if hi < lo:
            lo, hi = hi, lo
        return [lo, hi]
    except (TypeError, ValueError):
        return [float(default[0]), float(default[1])]


def fmt_range(rng) -> str:
    """`[2.5, 6.0]` → `"2.5, 6.0"`（UI 显示用）。"""
    try:
        return f"{float(rng[0]):g}, {float(rng[1]):g}"
    except (TypeError, ValueError, IndexError):
        return ""


def apply_ui_config(cfg: Dict[str, Any], ui: Dict[str, Any]) -> Dict[str, Any]:
    """把 UI 上的值**就地**写进 config dict，返回同一个 dict。

    只动 UI 覆盖到的字段，其余键原样保留（避免把 `monster_models`、
    `recognition_exclusion_regions` 等大对象写丢）。
    """
    # C-259：推理设备写在**顶层**（yolo_detector 从 config 顶层读）
    _dev = ui.get("compute_device")
    _d = str(_dev).strip().lower() if _dev is not None else ""
    if _d in COMPUTE_DEVICE_VALID:
        cfg["compute_device"] = _d
    elif not str(cfg.get("compute_device") or "").strip():
        cfg["compute_device"] = "auto"        # 缺省或空值才补默认，非法值保持原值

    g = cfg.setdefault("grind", {})

    # 按键 / 模式
    if ui.get("attack_key"):
        g["attack_key"] = str(ui["attack_key"]).strip().lower()
    if ui.get("jump_key"):
        g["jump_key"] = str(ui["jump_key"]).strip().lower()
    if "teleport_key" in ui:
        g["teleport_key"] = str(ui.get("teleport_key") or "").strip().lower()
    _tt = ui.get("teleport_trigger_dist")
    if _tt is not None and str(_tt).strip() != "":
        try:
            _tv = float(_tt)
            if _tv == _tv and abs(_tv) != float("inf"):
                g["teleport_trigger_dist"] = _tv
        except (TypeError, ValueError):
            pass
    if ui.get("grind_mode"):
        g["mode"] = str(ui["grind_mode"]).strip()
        cfg["mode"] = g["mode"]
    # C-263：技能释放模式 + 分槽参数
    _sm = ui.get("skills_mode")
    if _sm:
        _smv = str(_sm).strip().lower()
        if _smv in ("coexist", "single_only", "aoe_only"):
            cfg.setdefault("skills", {})["mode"] = _smv
    _slot = str(ui.get("skill_slot") or "").strip()
    # C-267：**只改射程/冷却时不得覆盖已设置的按键** —— 不传/空 key 一律保留原值
    if _slot in SKILL_SLOTS:
        _sk = cfg.setdefault("skills", {})
        _entry = dict(_sk.get(_slot) or SKILL_DEFAULTS.get(_slot) or {})
        _ui_key = str(ui.get("skill_key") or "").strip().lower()
        if _ui_key:
            _entry["key"] = _ui_key
        for _f, _t in (("skill_reach", float), ("skill_height", float),
                       ("skill_min", int), ("skill_cooldown", float)):
            _v = ui.get(_f)
            if _v is not None and str(_v).strip() != "":
                try:
                    _entry[{"skill_reach": "reach", "skill_height": "height",
                            "skill_min": "min_targets", "skill_cooldown": "cooldown"}[_f]] = _t(_v)
                except (TypeError, ValueError):
                    pass
        if ui.get("skill_aoe") is not None:
            _entry["aoe"] = bool(ui["skill_aoe"])
        _sk[_slot] = _entry
        cfg["_skill_slot_edited"] = _slot      # C-267：本次以槽位为准
        if _slot == "single":
            # 向后兼容：single 同步到 grind.attack_key / grind.attack（C-265 双向）
            # C-267：只有键盘意图明确（非空 key）时才改 attack_key，避免"改射程把键改了"
            # C-267：只有显式给出 key 时才连带改 grind.attack*，
            # 否则"改射程/冷却"会顺手把攻击键与攻击盒一起覆盖掉。
            if _ui_key:
                g["attack_key"] = _entry["key"]
                _atk = g.setdefault("attack", {})
                _atk["front"] = int(_entry.get("reach", 150))
                _atk["back"] = int(_entry.get("reach", 150))
                _atk["up"] = int(_entry.get("height", 100))
                _atk["down"] = int(_entry.get("height", 100))
                _atk["min_targets"] = int(_entry.get("min_targets", 1))

    # C-266：窗口绑定 / 人物识别 / 输入驱动 / 药水
    if ui.get("window_title"):
        cfg["window_title"] = str(ui["window_title"]).strip()
    if ui.get("window_process"):
        cfg["window_process"] = str(ui["window_process"]).strip()
    if ui.get("window_hwnd") not in (None, ""):
        try:
            cfg["window_hwnd"] = int(float(ui["window_hwnd"]))
        except (TypeError, ValueError):
            pass
    if ui.get("player_detector_mode"):
        _pmv = str(ui["player_detector_mode"]).strip().lower()
        if _pmv in ("fusion", "opencv", "yolo"):
            cfg["player_detector_mode"] = _pmv
    for _k in ("player_hat_to_feet", "player_yolo_confidence"):
        _vv = ui.get(_k)
        if _vv not in (None, ""):
            try:
                cfg[_k] = float(_vv)
            except (TypeError, ValueError):
                pass
    if ui.get("player_nametag_masked") is not None:
        cfg["player_nametag_masked"] = bool(ui["player_nametag_masked"])
    if ui.get("player_profile"):
        cfg["player_profile"] = str(ui["player_profile"]).strip()
    if ui.get("input_driver"):
        _idv = str(ui["input_driver"]).strip().lower()
        if _idv in ("auto", "interception", "win32"):
            cfg["input_driver"] = _idv
    if ui.get("input_mode"):
        _imv = str(ui["input_mode"]).strip().lower()
        if _imv in ("foreground", "background"):
            cfg["input_mode"] = _imv
    if ui.get("potions_enabled") is not None:
        _pot = g.setdefault("potions", {})
        _pot["enabled"] = bool(ui["potions_enabled"])
        if ui.get("hp_key"):
            _pot["hp_key"] = str(ui["hp_key"]).strip()
        if ui.get("mp_key"):
            _pot["mp_key"] = str(ui["mp_key"]).strip()
        for _pk, _uk in (("hp_threshold", "hp_threshold"), ("mp_threshold", "mp_threshold")):
            _pv = ui.get(_uk)
            if _pv not in (None, ""):
                try:
                    _pf = float(_pv)
                    _pot[_pk] = _pf if _pf <= 1.0 else _pf / 100.0
                except (TypeError, ValueError):
                    pass
    if ui.get("job"):
        _j = str(ui["job"]).strip().lower()
        if _j in JOB_VALID:
            g["job"] = _j
    if "auto_switch" in ui:
        g.setdefault("auto_switch", {})["enabled"] = bool(ui["auto_switch"])
    if "potions" in ui:
        g.setdefault("potions", {})["enabled"] = bool(ui["potions"])

    # 攻击模式
    if ui.get("attack_mode"):
        g["attack_mode"] = str(ui["attack_mode"]).strip().lower()
    if ui.get("attack_interval_sec") is not None:
        try:
            g["attack_interval_sec"] = float(ui["attack_interval_sec"])
        except (TypeError, ValueError):
            pass

    # 长按拟人参数
    hh = dict(g.get("attack_hold_human") or {})
    if ui.get("repress_range") is not None:
        hh["repress_interval_range"] = parse_range(ui["repress_range"], (2.5, 6.0))
    if ui.get("release_range") is not None:
        hh["release_ms_range"] = parse_range(ui["release_range"], (45.0, 110.0))
    if ui.get("tap_burst_prob") is not None:
        try:
            p = float(ui["tap_burst_prob"])
            hh["tap_burst_prob"] = max(0.0, min(1.0, p))
        except (TypeError, ValueError):
            pass
    if ui.get("tap_range") is not None:
        hh["tap_interval_range"] = parse_range(ui["tap_range"], (0.45, 0.85))
    if hh:
        g["attack_hold_human"] = hh

    # 攻击盒
    ab = dict(g.get("attack") or {})
    for k in ("front", "back", "up", "down"):
        v = ui.get(f"box_{k}")
        if v is None:
            continue
        try:
            ab[k] = int(float(v))
        except (TypeError, ValueError):
            pass
    if "box_two_way" in ui:
        ab["two_way"] = bool(ui["box_two_way"])
    if ab:
        g["attack"] = ab
    # C-264：**攻击盒 ↔ skills.single 双向同步**。`ControlWorker._single_params()`
    # 优先读 `skills.single`，只改 `grind.attack*` 会被它忽略 → 表现为"保存后跳回原参数"。
    try:
        _sk = cfg.setdefault("skills", {})
        _single = dict(_sk.get("single") or {})
        # C-267：本次若显式编辑过技能槽（尤其 single），**不要再被 grind.attack 覆盖**
        _edited = cfg.pop("_skill_slot_edited", "")
        if _edited == "single":
            _single.update(dict(_sk.get("single") or {}))
            _sk["single"] = _single
            return cfg
        _single.setdefault("aoe", False)
        _single.setdefault("min_targets", int((g.get("attack") or {}).get("min_targets", 1) or 1))
        _single.setdefault("cooldown", float(g.get("attack_interval_sec", 0.65) or 0.65))
        if "attack_key" in g:
            _single["key"] = str(g["attack_key"])
        _atk = g.get("attack") or {}
        if "front" in _atk:
            _single["reach"] = float(_atk["front"])
        if "up" in _atk:
            _single["height"] = float(_atk["up"])
        if "min_targets" in _atk:
            _single["min_targets"] = int(_atk["min_targets"])
        _sk["single"] = _single
    except (TypeError, ValueError):
        pass
    return cfg


def build_run_args(cfg: Dict[str, Any], ui: Dict[str, Any]) -> List[str]:
    """按 UI 值拼 `run_grind.py` 的命令行参数（不含 python 与脚本路径）。"""
    g = cfg.get("grind") or {}
    args: List[str] = []

    map_id = str(ui.get("map_id") or "").strip()
    if map_id:
        args += ["--map", map_id]

    home = str(ui.get("home_pid") or "").strip()
    if home:
        args += ["--home-pid", home]

    seconds = ui.get("seconds")
    if seconds is None or str(seconds).strip() == "":
        # C-261：不填 = 一直运行。必须显式传 0，否则会落回 run_grind 的 default=30
        args += ["--seconds", "0"]
    else:
        try:
            args += ["--seconds", str(float(seconds)).rstrip("0").rstrip(".")]
        except (TypeError, ValueError):
            args += ["--seconds", "0"]

    mode = str(ui.get("grind_mode") or g.get("mode") or "").strip()
    if mode:
        args += ["--grind-mode", mode]

    if ui.get("dry_run"):
        args.append("--dry-run")
    # 预览：三态（None=沿用 config），UI 勾了就显式传
    if "preview" in ui and ui["preview"] is not None:
        args.append("--preview" if ui["preview"] else "--no-preview")

    # C-328：按键审计（UI 勾了或 config.key_audit.enabled=true → 本次运行记录）
    if ui.get("record_keys") or bool((cfg.get("key_audit") or {}).get("enabled", False)):
        args.append("--record-keys")
        _ka_dir = str((cfg.get("key_audit") or {}).get("dir") or "").strip()
        if _ka_dir and _ka_dir != "logs":
            args += ["--key-audit-dir", _ka_dir]

    if ui.get("no_yolo"):
        args.append("--no-yolo")
    if ui.get("input_driver"):
        args += ["--input-driver", str(ui["input_driver"])]
    if ui.get("input_mode"):          # C-268：补上漏传的 --input-mode
        args += ["--input-mode", str(ui["input_mode"])]

    # 攻击盒命令行覆盖（与 config 同值也发，保证"UI 上改了就一定生效"）
    ab = (cfg.get("grind") or {}).get("attack") or {}
    for k in ("front", "back", "up", "down"):
        v = ui.get(f"box_{k}", ab.get(k))
        if v is None:
            continue
        try:
            args += [f"--attack-{k}", str(int(float(v)))]
        except (TypeError, ValueError):
            pass
    return args


def load_config(path: str = CONFIG_PATH) -> Dict[str, Any]:
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def save_config(cfg: Dict[str, Any], path: str = CONFIG_PATH) -> None:
    """写回 config.json（先备份一份 .bak_ui，避免写坏无退路）。"""
    try:
        if os.path.isfile(path):
            shutil.copyfile(path, path + ".bak_ui")
    except Exception:
        pass
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_map_choices(offline_path: str = "", index_path: str = "") -> list:
    """C-248：汇总"已有离线地图 + 名称索引"→ `[(map_id, 显示名)]`（按 id 升序）。"""
    off = offline_path or os.path.join(ROOT, "assets", "maps_offline.json")
    idx = index_path or os.path.join(ROOT, "assets", "map_name_index.json")
    names = {}
    try:
        with open(off, encoding="utf-8-sig") as f:
            d = json.load(f)
        for k, v in d.items():
            if not str(k).isdigit():
                continue
            nm = (v or {}).get("name") if isinstance(v, dict) else None
            names[int(k)] = str(nm or f"Map_{k}")
    except (OSError, ValueError):
        pass
    try:
        with open(idx, encoding="utf-8-sig") as f:
            d = json.load(f)
        for nm, mid in d.items():
            if str(nm).startswith("_") or not str(mid).isdigit():
                continue
            names.setdefault(int(mid), str(nm))
    except (OSError, ValueError):
        pass
    return sorted(names.items())


def is_admin() -> bool:
    """Windows 管理员判定（非 Windows 一律按 True，便于跨平台跑单测）。"""
    if os.name != "nt":
        return True
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# ================================================================
#  UI
# ================================================================
class GrindConsole(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("冒险岛打怪控制台")
        self.geometry("1200x860")
        self.minsize(1000, 720)

        self.cfg = load_config()
        self.proc: Optional[subprocess.Popen] = None
        self.reader: Optional[threading.Thread] = None
        self.q: "queue.Queue[str]" = queue.Queue()
        self.started_at = 0.0
        self.last_state = "-"
        # C-247：主题（从 config.json 读，默认 ios）+ 全局字体
        # C-253：只有一套主题（Apple Glass），不再读/存 ui_theme
        self.theme_key = DEFAULT_THEME
        self.th = dict(THEMES[self.theme_key])
        self._themed: list = []          # [(widget, role)] 供 apply_theme 重新上色
        self.f_ui = pick_font(10, root=self)
        self.f_title = pick_font(11, bold=True, root=self)
        self.f_mono = pick_font(9, root=self)

        self._init_style()
        self._build()
        self._load_into_ui()
        self._bind_hotkeys()                     # C-264：F9 启动 / F10 暂停恢复
        self.apply_theme(self.theme_key, persist=False)
        self.after(120, self._pump)

    # ---------- 主题工具 ----------
    def _reg(self, w, role: str):
        """登记控件及其配色角色，主题切换时统一刷新。"""
        self._themed.append((w, role))
        return w

    def _c(self, role: str) -> str:
        t = self.th
        return {
            "bg": t["bg"], "card": t["card"], "border": t["border"],
            "fg": t["fg"], "fg_dim": t["fg_dim"],
            "accent": t["accent"], "danger": t["danger"],
            "ok": t["ok"], "warn": t["warn"], "hold": t["hold"],
            "entry": t["entry_bg"], "log": t["log_bg"],
        }.get(role, t["bg"])

    def _init_style(self) -> None:
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        self._style = st

    def _restyle_ttk(self) -> None:
        t, st = self.th, self._style
        st.configure(".", background=t["bg"], foreground=t["fg"],
                     fieldbackground=t["entry_bg"], font=self.f_ui)
        for name, bg in (("TFrame", t["bg"]), ("Card.TFrame", t["card"]),
                         ("Head.TFrame", t["card"])):
            st.configure(name, background=bg, borderwidth=0)
        st.configure("TLabel", background=t["bg"], foreground=t["fg"], font=self.f_ui)
        st.configure("Card.TLabel", background=t["card"], foreground=t["fg"], font=self.f_ui)
        st.configure("Dim.TLabel", background=t["card"], foreground=t["fg_dim"], font=self.f_ui)
        st.configure("Title.TLabel", background=t["card"], foreground=t["accent"],
                     font=self.f_title)
        st.configure("TButton", background=t["card"], foreground=t["fg"],
                     borderwidth=0, focusthickness=0, padding=(8, 4), font=self.f_ui)
        st.map("TButton", background=[("active", t["border"])],
               foreground=[("active", t["fg"])])
        st.configure("Accent.TButton", background=t["accent"], foreground=t["accent_fg"],
                     borderwidth=0, padding=(10, 5), font=self.f_title)
        st.map("Accent.TButton", background=[("active", t["accent"])])
        st.configure("Danger.TButton", background=t["danger"], foreground=t["danger_fg"],
                     borderwidth=0, padding=(10, 5), font=self.f_title)
        st.map("Danger.TButton", background=[("active", t["danger"])])
        st.configure("TCheckbutton", background=t["card"], foreground=t["fg"], font=self.f_ui)
        st.map("TCheckbutton", background=[("active", t["card"])])
        st.configure("TEntry", fieldbackground=t["entry_bg"], foreground=t["fg"],
                     insertcolor=t["fg"], bordercolor=t["border"], font=self.f_ui)
        st.configure("TCombobox", fieldbackground=t["entry_bg"], background=t["card"],
                     foreground=t["fg"], arrowcolor=t["fg"], font=self.f_ui)
        st.map("TCombobox", fieldbackground=[("readonly", t["entry_bg"])],
               foreground=[("readonly", t["fg"])])
        st.configure("TLabelframe", background=t["card"], foreground=t["fg"],
                     bordercolor=t["border"], font=self.f_ui)
        st.configure("TLabelframe.Label", background=t["card"], foreground=t["accent"],
                     font=self.f_title)
        st.configure("Vertical.TScrollbar", background=t["card"],
                     troughcolor=t["bg"], arrowcolor=t["fg"])

    def apply_theme(self, theme_key: str, persist: bool = True) -> None:
        """C-247：切换主题 —— 刷新窗口/ttk 样式/原生控件/日志配色，无需重启。"""
        if theme_key not in THEMES:
            theme_key = DEFAULT_THEME
        self.theme_key = theme_key
        self.th = dict(THEMES[theme_key])
        # 让模块级 TH 跟着变（其它地方若引用 TH/BG 也能拿到新值）
        try:
            TH.clear()
            TH.update(self.th)
        except Exception:
            pass

        self.configure(bg=self.th["bg"])
        self._restyle_ttk()
        for w, role in list(self._themed):
            try:
                self._paint(w, role)
            except Exception:
                continue
        # 日志区高亮标签重配
        try:
            for kw, color in self.th["hl"].items():
                self.txt.tag_configure(f"hl_{kw}", foreground=color)
        except Exception:
            pass

        # C-253：单主题，不再持久化

    def _theme_label(self, key: str) -> str:
        return THEMES.get(key, THEMES[DEFAULT_THEME])["name"]

    def _paint(self, w, role: str) -> None:
        """给单个原生控件上色。"""
        t = self.th
        bg, fg = self._c(role), t["fg"]
        if role in ("accent_btn", "danger_btn"):
            bg, fg = t["accent"], t["accent_fg"]        # C-254：统一蓝底白字
        elif role == "ok_btn":
            bg, fg = t["ok"], t["accent_fg"]
        elif role == "log":
            w.configure(bg=t["log_bg"], fg=t["log_fg"], insertbackground=t["log_fg"])
            return
        elif role == "fg_dim":
            fg = t["fg_dim"]
        elif role == "title":
            fg = t["accent"]
        elif role == "state":
            fg = t.get("ok", t["fg"])
        kw = {"bg": bg}
        if not isinstance(w, (tk.Frame, tk.Toplevel)):
            kw["fg"] = fg
        try:
            w.configure(**kw)
        except tk.TclError:
            pass
        # Entry / Text 的插入光标与选中色
        if isinstance(w, (tk.Entry, tk.Text)):
            try:
                w.configure(insertbackground=fg, highlightbackground=self.th["border"],
                            highlightcolor=self.th["accent"],
                            selectbackground=self.th["accent"],
                            selectforeground=self.th["accent_fg"])
            except tk.TclError:
                pass
        elif isinstance(w, tk.Checkbutton):
            try:
                w.configure(selectcolor=self.th["entry_bg"],
                            activebackground=bg, activeforeground=fg)
            except tk.TclError:
                pass

    # ---------- 布局 ----------
    def _mk_label(self, parent, text: str, role="card", font=None, **kw):
        lb = tk.Label(parent, text=text, bg=self._c(role), fg=self.th["fg"],
                      font=font or self.f_ui, **kw)
        return self._reg(lb, role)

    def _mk_frame(self, parent, role="bg", **kw):
        f = tk.Frame(parent, bg=self._c(role), **kw)
        return self._reg(f, role)

    def _mk_button(self, parent, text, cmd, role="card", font=None, **kw):
        """C-254：所有按钮统一**蓝底白字**（tk 无圆角，用扁平淡蓝 + 内留白近似胶囊）。"""
        t = self.th
        bg = t["accent"] if role != "ok_btn" else t["ok"]
        fg = t["accent_fg"]
        kw.setdefault("padx", 12)
        kw.setdefault("pady", 3)
        b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, relief="flat",
                      bd=0, activebackground="#0A84FF", activeforeground=fg,
                      font=font or self.f_ui, **kw)
        return self._reg(b, role)

    def _mk_entry(self, parent, width=16):
        e = tk.Entry(parent, width=width, bg=self.th["entry_bg"], fg=self.th["fg"],
                     insertbackground=self.th["fg"], relief="flat",
                     highlightthickness=1,
                     highlightbackground=self.th["border"],
                     highlightcolor=self.th["accent"], font=self.f_ui)
        return self._reg(e, "entry")

    def _build(self) -> None:
        # 顶部工具栏（含主题切换）
        top = self._mk_frame(self, "card", height=46)
        top.pack(fill="x", side="top")
        top.pack_propagate(False)
        self.lbl_state = self._mk_label(top, "空闲", "card", self.f_title)
        self.lbl_state.pack(side="left", padx=12)
        self.lbl_elapsed = self._mk_label(top, "00:00", "card", self.f_ui)
        self.lbl_elapsed.pack(side="left", padx=8)
        self.lbl_fsm = self._mk_label(top, "状态: -", "card", self.f_ui)
        self.lbl_fsm.pack(side="left", padx=8)

        # C-253：单主题（Apple Glass），不再提供主题切换控件
        self._mk_label(top, "本地控制台", "card", pick_font(9, root=self)).pack(
            side="right", padx=(0, 4))

        body = self._mk_frame(self, "bg")
        body.pack(fill="both", expand=True, padx=8, pady=6)

        left = self._mk_frame(body, "bg")
        left.pack(side="left", fill="y")
        self._build_run_card(left)
        self._build_extract_card(left)
        self._build_keys_card(left)
        self._build_win_card(left)
        self._build_skill_card(left)
        self._build_box_card(left)

        right = self._mk_frame(body, "bg")
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self._build_log_card(right)

    def _card(self, parent, title: str):
        outer = tk.Frame(parent, bg=self.th["card"], bd=0, highlightthickness=1,
                         highlightbackground=self.th["border"])
        self._reg(outer, "card")
        head = self._mk_label(outer, title, "card", self.f_title, anchor="w")
        head.pack(anchor="w", padx=10, pady=(8, 2))
        inner = self._mk_frame(outer, "card")
        inner.pack(fill="x", padx=10, pady=(0, 10))
        outer.pack(fill="x", pady=(0, 8))
        return inner

    def _row(self, parent, label: str, width: int = 16):
        r = self._mk_frame(parent, "card")
        r.pack(fill="x", pady=2)
        self._mk_label(r, label, "card", self.f_ui, width=17, anchor="w").pack(side="left")
        e = self._mk_entry(r, width)
        e.pack(side="left", fill="x", expand=True)
        return e

    def _mk_check(self, parent, text, var):
        c = tk.Checkbutton(parent, text=text, variable=var, bg=self.th["card"],
                           fg=self.th["fg"], selectcolor=self.th["entry_bg"],
                           activebackground=self.th["card"], activeforeground=self.th["fg"],
                           bd=0, highlightthickness=0, font=self.f_ui)
        return self._reg(c, "card")

    def _mk_option(self, parent, var, values):
        """C-254：`values` 可以是 `{显示名: 配置值}` 映射（界面中文、config 存英文）。"""
        if isinstance(values, dict):
            inv = {v: k for k, v in values.items()}
            var.set(inv.get(var.get(), next(iter(values))))
            values = tuple(values.keys())
        return self._mk_option_raw(parent, var, values)

    def _mk_option_raw(self, parent, var, values):
        om = tk.OptionMenu(parent, var, *values)
        om.configure(bg=self.th["entry_bg"], fg=self.th["fg"], relief="flat",
                     activebackground=self.th["card"], activeforeground=self.th["fg"],
                     highlightthickness=0, font=self.f_ui)
        try:
            om["menu"].configure(bg=self.th["card"], fg=self.th["fg"], font=self.f_ui)
        except tk.TclError:
            pass
        return self._reg(om, "entry")

    # ---------- 卡片：运行 ----------
    def _build_run_card(self, parent) -> None:
        c = self._card(parent, "① 运行控制")
        row = self._mk_frame(c, "card")
        row.pack(fill="x", pady=2)
        self.var_dry = tk.BooleanVar(value=False)   # C-261：默认不勾试运行
        self.var_prev = tk.BooleanVar(value=True)
        self._mk_check(row, "试运行（不发按键）", self.var_dry).pack(side="left")
        self._mk_check(row, "预览窗口", self.var_prev).pack(side="left", padx=8)

        self.e_seconds = self._row(c, "运行时长（秒）")
        self.e_map = self._row(c, "地图编号（空=自动）")
        self.e_home = self._row(c, "回位平台编号")

        r2 = self._mk_frame(c, "card")
        r2.pack(fill="x", pady=2)
        self._mk_label(r2, "挂机模式", "card", self.f_ui, width=17, anchor="w").pack(side="left")
        self.var_mode = tk.StringVar(value="patrol")
        self._mk_option(r2, self.var_mode, MODE_LABELS).pack(side="left", fill="x", expand=True)

        r_job = self._mk_frame(c, "card")
        r_job.pack(fill="x", pady=2)
        self._mk_label(r_job, "职业", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.var_job = tk.StringVar(value="冰雷")
        self._mk_option(r_job, self.var_job, JOB_LABELS).pack(side="left", fill="x", expand=True)

        r_sm = self._mk_frame(c, "card")
        r_sm.pack(fill="x", pady=2)
        self._mk_label(r_sm, "技能释放模式", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.var_skill_mode = tk.StringVar(value="单群共存")
        self._mk_option(r_sm, self.var_skill_mode,
                        SKILL_MODE_LABELS).pack(side="left", fill="x", expand=True)

        r_dev = self._mk_frame(c, "card")
        r_dev.pack(fill="x", pady=2)
        self._mk_label(r_dev, "推理设备", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.var_compute_device = tk.StringVar(value="auto")
        self._mk_option(r_dev, self.var_compute_device,
                        COMPUTE_DEVICE_LABELS).pack(side="left", fill="x", expand=True)
        _tip = self._mk_label(
            c, "自动(auto)按 CUDA→DirectML→CPU 探测；DirectML 需在 .venv 安装 "
               "onnxruntime-directml；CUDA 需安装 onnxruntime-gpu 并匹配本机 CUDA/cuDNN"
               "（请勿与 cpu 版 onnxruntime 混装，缺依赖会自动回退 CPU）。",
            "card", pick_font(8, root=self), justify="left", anchor="w", wraplength=380)
        _tip.pack(fill="x", pady=(2, 2))

        r3 = self._mk_frame(c, "card")
        r3.pack(fill="x", pady=2)
        self.var_autosw = tk.BooleanVar(value=False)
        self.var_potion = tk.BooleanVar(value=False)
        self._mk_check(r3, "自动切层", self.var_autosw).pack(side="left")
        self._mk_check(r3, "自动喝药", self.var_potion).pack(side="left", padx=8)

        r4 = self._mk_frame(c, "card")
        r4.pack(fill="x", pady=(8, 0))
        self.btn_start = self._mk_button(r4, "开始运行", self.on_start, "accent_btn",
                                         self.f_title, width=9)
        self.btn_start.pack(side="left")
        self.btn_stop = self._mk_button(r4, "停止运行", self.on_stop, "danger_btn",
                                        self.f_title, width=9, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        self._mk_button(r4, "保存配置", self.on_save, "card", self.f_ui).pack(side="left", padx=6)
        self._mk_button(r4, "保存并启动", self.on_save_start, "accent_btn",
                        self.f_title).pack(side="left")

    # ---------- 卡片：怀旧服地图提取（C-248） ----------
    def _build_extract_card(self, parent) -> None:
        c = self._card(parent, "⑤ 地图数据提取")
        r0 = self._mk_frame(c, "card")
        r0.pack(fill="x", pady=2)
        self._mk_label(r0, "客户端目录", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.e_client = self._mk_entry(r0, 12)
        self.e_client.insert(0, str(self.cfg.get("retro_client_root") or ""))
        self.e_client.pack(side="left", fill="x", expand=True)
        self._mk_button(r0, "浏览", self.on_pick_client_dir, "card",
                        self.f_ui, width=4).pack(side="left", padx=(4, 0))

        r1 = self._mk_frame(c, "card")
        r1.pack(fill="x", pady=2)
        self._mk_label(r1, "地图编号/关键字", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.e_extract = self._mk_entry(r1, 12)
        self.e_extract.pack(side="left", fill="x", expand=True)
        self._mk_button(r1, "提取地图", self.on_extract_maps, "accent_btn",
                        self.f_ui, width=4).pack(side="left", padx=(4, 0))

        r2 = self._mk_frame(c, "card")
        r2.pack(fill="x", pady=2)
        self.var_merge = tk.BooleanVar(value=True)
        self._mk_check(r2, "增量合并（保留已标定偏移）", self.var_merge).pack(side="left")

        r3 = self._mk_frame(c, "card")
        r3.pack(fill="x", pady=(4, 0))
        self.var_map_pick = tk.StringVar(value="")
        self.cmb_maps = ttk.Combobox(r3, textvariable=self.var_map_pick, state="readonly",
                                     width=24, font=self.f_ui, values=[])
        self.cmb_maps.pack(side="left", fill="x", expand=True)
        self.cmb_maps.bind("<<ComboboxSelected>>", self._on_map_pick)
        self._mk_button(r3, "刷新列表", self.refresh_map_list, "card",
                        self.f_ui, width=4).pack(side="left", padx=(4, 0))
        self.refresh_map_list()

    def _on_map_pick(self, _evt=None) -> None:
        txt = str(self.var_map_pick.get() or "")
        mid = txt.split(" ", 1)[0].strip()
        if not mid:
            return
        self.e_extract.delete(0, "end")
        self.e_extract.insert(0, mid)
        if hasattr(self, "e_map"):
            self.e_map.delete(0, "end")
            self.e_map.insert(0, mid)

    def refresh_map_list(self) -> None:
        """C-248：刷新可选地图列表（已有 offline + 名称索引）。"""
        try:
            items = load_map_choices()
            vals = [f"{mid} {nm}" for mid, nm in items]
            self.cmb_maps.configure(values=vals)
            self._append(f"[ui] 地图列表已刷新：{len(vals)} 张\n", "[ui]")
        except Exception as e:      # noqa: BLE001
            self._append(f"[ui] 刷新地图列表失败：{e}\n", "[ui]")

    def on_pick_client_dir(self) -> None:
        try:
            from tkinter import filedialog
            d = filedialog.askdirectory(title="选择怀旧服客户端根目录（含 Data/Map）")
            if not d:
                return
            self.e_client.delete(0, "end")
            self.e_client.insert(0, d)
            self._remember_client_root(d)
            self._append(f"[ui] 怀旧服客户端目录：{d}\n", "[ui]")
        except Exception as e:      # noqa: BLE001
            self._append(f"[ui] 选择目录失败：{e}\n", "[ui]")

    def _remember_client_root(self, path: str) -> None:
        try:
            cfg = self.cfg if self.cfg else load_config()
            cfg["retro_client_root"] = str(path)
            save_config(cfg)
            self.cfg = cfg
        except Exception:
            pass

    def on_extract_maps(self) -> None:
        """C-248：后台线程提取，日志实时回到日志区。"""
        if getattr(self, "_extract_running", False):
            self._append("[地图提取] 已有任务在跑，等待完成…\n", "[ui]")
            return
        client = self.e_client.get().strip()
        target = self.e_extract.get().strip()
        if not client or not os.path.isdir(client):
            messagebox.showwarning("需要目录", "先选择怀旧服客户端根目录（含 Data/Map）。")
            return
        if not target:
            messagebox.showinfo("需要目标", "填地图 ID（如 211040000）或名称关键字（如 冰原）。")
            return
        merge = bool(self.var_merge.get())
        self._remember_client_root(client)
        self._extract_running = True
        self._append(f"[地图提取] 开始：dir={client} target={target} merge={merge}\n", "[ui]")

        def _work():
            try:
                import extract_retro_maps as X   # noqa: PLC0415
                found = X.discover_map_files(client, "auto")
                self.q.put(f"[地图提取] 扫描到 {len(found)} 张地图\n")
                if str(target).isdigit():
                    mids = [int(target)]
                else:
                    names = {}
                    try:
                        idx = X._read_json(X.NAME_INDEX_PATH)
                        names = {int(v): k for k, v in idx.items()
                                 if str(v).isdigit() and not str(k).startswith("_")}
                    except Exception:
                        names = {}
                    mids = sorted([m for m, nm in names.items() if str(target) in str(nm)])
                    if not mids:
                        mids = sorted([m for m in found if str(target) in str(m)])
                    self.q.put(f"[地图提取] 关键字「{target}」匹配 {len(mids)} 张\n")
                if not mids:
                    self.q.put("[地图提取] 没有匹配的地图\n")
                    return
                for mid in mids[:20]:
                    info = found.get(mid) or {}
                    try:
                        entry = X.extract_one(mid, info, client)
                    except Exception as e:      # noqa: BLE001
                        self.q.put(f"[地图提取] #{mid} 失败：{e}\n")
                        continue
                    bad = X.validate_entry(entry)
                    mm = entry.get("miniMap") or {}
                    self.q.put(f"[地图提取] #{mid} {entry.get('name')} "
                               f"foot={len(entry['footholds'])} rope={len(entry['ladderRopes'])} "
                               f"portal={len(entry['portals'])} mob={len(entry['mobs'])} "
                               f"canvas={'有' if mm.get('canvas') else '无'}\n")
                    if bad:
                        self.q.put(f"[地图提取] #{mid} 校验：{bad}\n")
                    res = X.merge_offline_entry(X.OFFLINE_PATH, entry, overwrite=not merge)
                    if entry.get("name"):
                        X.merge_name_index(X.NAME_INDEX_PATH,
                                           {str(entry["name"]): mid}, overwrite=not merge)
                    self.q.put(f"[地图提取] 已写入 #{mid}"
                               + (f"（保留 {len(res['kept_manual'])} 项手动参数）"
                                  if res["kept_manual"] else "")
                               + "\n")
            except Exception as e:      # noqa: BLE001
                self.q.put(f"[地图提取] 异常：{e}\n")
            finally:
                self._extract_running = False
                self.q.put("__REFRESH_MAPS__\n")

        threading.Thread(target=_work, daemon=True).start()

    # ---------- 卡片：按键/攻击 ----------
    def _build_keys_card(self, parent) -> None:
        c = self._card(parent, "② 按键与攻击")
        self.e_attack_key = self._row(c, "攻击键")
        self.e_jump_key = self._row(c, "跳跃键")
        self.e_tp_key = self._row(c, "瞬移键（冰雷）")
        self.e_tp_trig = self._row(c, "瞬移触发距离")

        r = self._mk_frame(c, "card")
        r.pack(fill="x", pady=2)
        self._mk_label(r, "攻击方式", "card", self.f_ui, width=17, anchor="w").pack(side="left")
        self.var_attack_mode = tk.StringVar(value="hold")
        self._mk_option(r, self.var_attack_mode, ATTACK_MODE_LABELS).pack(side="left", fill="x", expand=True)

        self.e_attack_iv = self._row(c, "攻击间隔（秒）")
        self.e_repress = self._row(c, "重按间隔（秒）")
        self.e_release = self._row(c, "松手时长（毫秒）")
        self.e_burst = self._row(c, "连点概率")
        self.e_tap_iv = self._row(c, "连点间隔（秒）")

    # ---------- 卡片：窗口与识别（C-266） ----------
    def _build_win_card(self, parent) -> None:
        c = self._card(parent, "③ 窗口与人物识别")
        self.e_win_title = self._row(c, "窗口标题")
        self.e_win_proc = self._row(c, "进程名")
        self.e_win_hwnd = self._row(c, "句柄 hwnd(0=自动)")
        r = self._mk_frame(c, "card")
        r.pack(fill="x", pady=2)
        self.var_win_pick = tk.StringVar(value="")
        self.om_win = self._mk_option(r, self.var_win_pick,
                                      {"（先点刷新窗口）": ""})
        self.om_win.pack(side="left", fill="x", expand=True)
        self._mk_button(r, "刷新窗口", self.on_refresh_windows, "card",
                        self.f_ui).pack(side="left", padx=6)

        r2 = self._mk_frame(c, "card")
        r2.pack(fill="x", pady=2)
        self._mk_label(r2, "人物识别方式", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.var_player_mode = tk.StringVar(value="融合模式 (fusion)")
        self._mk_option(r2, self.var_player_mode,
                        PLAYER_MODE_LABELS).pack(side="left", fill="x", expand=True)
        self.e_hat_feet = self._row(c, "帽底到脚底(px)")
        self.e_player_conf = self._row(c, "YOLO 置信度")

        r3 = self._mk_frame(c, "card")
        r3.pack(fill="x", pady=2)
        self.var_nametag = tk.BooleanVar(value=True)
        self._mk_check(r3, "铭牌文字级验证", self.var_nametag).pack(side="left")
        self._mk_label(r3, "角色预设", "card", self.f_ui, width=10,
                       anchor="w").pack(side="left", padx=(12, 2))
        self.var_profile = tk.StringVar(value="default")
        try:
            _profs = list((self.cfg.get("player_profiles") or {}).keys()) or ["default"]
        except Exception:
            _profs = ["default"]
        self.om_profile = self._mk_option(
            r3, self.var_profile, {p: p for p in _profs})
        self.om_profile.pack(side="left", fill="x", expand=True)

        r4 = self._mk_frame(c, "card")
        r4.pack(fill="x", pady=2)
        self._mk_label(r4, "输入驱动", "card", self.f_ui, width=17,
                       anchor="w").pack(side="left")
        self.var_input_driver = tk.StringVar(value="自动")
        self._mk_option(r4, self.var_input_driver,
                        INPUT_DRIVER_LABELS).pack(side="left", fill="x", expand=True)
        self._mk_label(r4, "输入模式", "card", self.f_ui, width=10,
                       anchor="w").pack(side="left", padx=(12, 2))
        self.var_input_mode = tk.StringVar(value="前台")
        self._mk_option(r4, self.var_input_mode,
                        INPUT_MODE_LABELS).pack(side="left", fill="x", expand=True)

        r5 = self._mk_frame(c, "card")
        r5.pack(fill="x", pady=2)
        self.var_potions = tk.BooleanVar(value=False)
        self._mk_check(r5, "自动喝药（需先标定血蓝条 ROI）", self.var_potions).pack(side="left")
        self.e_hp_key = self._row(c, "HP 键")
        self.e_mp_key = self._row(c, "MP 键")
        self.e_hp_thr = self._row(c, "HP 阈值(0~1)")
        self.e_mp_thr = self._row(c, "MP 阈值(0~1)")

    def on_refresh_windows(self) -> None:
        """只读枚举可见窗口（不抓屏、不注入、不读游戏内存）。"""
        try:
            from src.core.window import WindowManager
            wm = WindowManager(
                target_process_name=str(self.cfg.get("window_process")
                                        or "Maplestory_Classic.exe"),
                target_window_title=str(self.cfg.get("window_title")
                                        or "冒险岛怀旧服"))
            wins = wm.list_visible_windows() or []
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("枚举窗口失败", str(e))
            return
        mapping = {}
        for w in wins:
            try:
                if isinstance(w, dict):
                    hwnd, title = int(w.get("hwnd") or 0), str(w.get("title") or "")
                    proc = str(w.get("process") or "")
                    wh = f"{int(w.get('width') or 0)}x{int(w.get('height') or 0)}"
                else:
                    hwnd, title = int(getattr(w, "hwnd", 0) or 0), str(getattr(w, "title", "") or "")
                    proc = str(getattr(w, "process", "") or "")
                    wh = f"{int(getattr(w, 'width', 0) or 0)}x{int(getattr(w, 'height', 0) or 0)}"
            except (TypeError, ValueError):
                continue
            mapping[f"{hwnd} · {proc} · {title[:24]} · {wh}"] = str(hwnd)
        try:
            self.om_win.configure(values=list(mapping.keys()))
            self._win_map = mapping
            self._append(f"[ui] 枚举到 {len(mapping)} 个窗口\n", "[ui]")
        except Exception:
            pass

    # ---------- 卡片：技能分槽 ----------
    def _build_skill_card(self, parent) -> None:
        c = self._card(parent, "④ 技能分槽（单攻 / 群攻 / 近战推怪）")
        r0 = self._mk_frame(c, "card")
        r0.pack(fill="x", pady=2)
        self._mk_label(r0, "槽位", "card", self.f_ui, width=17, anchor="w").pack(side="left")
        self.var_skill_slot = tk.StringVar(value="单攻")
        om = self._mk_option(r0, self.var_skill_slot, SKILL_SLOT_LABELS)
        om.pack(side="left", fill="x", expand=True)
        try:
            om.configure(command=lambda _v=None: self._load_skill_slot())
        except Exception:
            pass

        self.e_sk_key = self._row(c, "按键 key")
        self.e_sk_reach = self._row(c, "射程 reach")
        self.e_sk_height = self._row(c, "高度 height")
        self.e_sk_min = self._row(c, "最少目标数 min_targets")
        self.e_sk_cd = self._row(c, "冷却 cooldown")
        r = self._mk_frame(c, "card")
        r.pack(fill="x", pady=2)
        self.var_sk_aoe = tk.BooleanVar(value=False)
        self._mk_check(r, "群体判定 aoe", self.var_sk_aoe).pack(side="left")
        self._mk_button(r, "保存本槽", self._save_skill_slot, "card",
                        self.f_ui).pack(side="left", padx=8)

    def _cur_slot(self) -> str:
        v = str(self.var_skill_slot.get() or "单攻")
        return SKILL_SLOT_LABELS.get(v, "single")

    def _load_skill_slot(self) -> None:
        """把当前槽位的配置填进表单（缺省用 SKILL_DEFAULTS）。"""
        slot = self._cur_slot()
        entry = dict((self.cfg.get("skills") or {}).get(slot)
                     or SKILL_DEFAULTS.get(slot) or {})
        for e, k, dflt in ((self.e_sk_key, "key", "ctrl"),
                           (self.e_sk_reach, "reach", 150),
                           (self.e_sk_height, "height", 100),
                           (self.e_sk_min, "min_targets", 1),
                           (self.e_sk_cd, "cooldown", 0.6)):
            e.delete(0, "end")
            e.insert(0, str(entry.get(k, dflt)))
        self.var_sk_aoe.set(bool(entry.get("aoe", False)))

    def _save_skill_slot(self) -> None:
        """把表单写回 cfg["skills"][slot]，single 顺带同步 grind.*。"""
        try:
            apply_ui_config(self.cfg, self._ui_values())
            save_config(self.cfg)
            self._append("[ui] 技能槽已保存\n", "[ui]")
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("保存失败", str(e))

    # ---------- 卡片：攻击盒 ----------
    def _build_box_card(self, parent) -> None:
        c = self._card(parent, "⑤ 攻击范围微调")
        self.e_front = self._row(c, "前方")
        self.e_back = self._row(c, "后方")
        self.e_up = self._row(c, "上方")
        self.e_down = self._row(c, "下方")
        r = self._mk_frame(c, "card")
        r.pack(fill="x", pady=2)
        self.var_two_way = tk.BooleanVar(value=False)
        self._mk_check(r, "双向攻击", self.var_two_way).pack(side="left")

    # ---------- 卡片：日志 ----------
    def _build_log_card(self, parent) -> None:
        f = tk.Frame(parent, bg=self.th["card"], highlightthickness=1,
                     highlightbackground=self.th["border"])
        self._reg(f, "card")
        f.pack(fill="both", expand=True)
        head = self._mk_frame(f, "card")
        head.pack(fill="x", padx=10, pady=(8, 4))
        self._mk_label(head, "④ 实时日志", "card", self.f_title).pack(side="left")
        self._mk_button(head, "打开日志目录", self.on_open_logs, "card", self.f_ui).pack(side="right")
        self._mk_button(head, "清空日志", self.on_clear_log, "card", self.f_ui).pack(side="right", padx=6)

        wrap = self._mk_frame(f, "card")
        wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.txt = tk.Text(wrap, bg=self.th["log_bg"], fg=self.th["log_fg"],
                           insertbackground=self.th["log_fg"], relief="flat",
                           wrap="none", font=self.f_mono, highlightthickness=0, bd=0)
        self._reg(self.txt, "log")
        sb = ttk.Scrollbar(wrap, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        for kw in THEMES[DEFAULT_THEME]["hl"]:
            self.txt.tag_configure(f"hl_{kw}", foreground=self.th["log_fg"])
        for _t, _tg in getattr(self, "_early_log", []):
            self._append(_t, _tg)
        self._early_log = []
        self._mk_label(f, "热键：F12 急停 / F7 松开全部方向键（由 run_grind 处理）",
                       "card", pick_font(8, root=self)).pack(anchor="w", padx=10, pady=(0, 6))

    # ---------- config ↔ UI ----------
    # ---------- C-264：窗口热键 F9 启动 / F10 暂停恢复 ----------
    def _bind_hotkeys(self) -> None:
        try:
            self.bind_all("<F9>", lambda _e: self.on_start())
            self.bind_all("<F10>", lambda _e: self.on_toggle_pause())
        except Exception:
            pass

    def on_toggle_pause(self) -> None:
        """写 `logs/pause_request.txt` 让主程序消费（不注入任何按键）。"""
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            path = os.path.join(LOG_DIR, "pause_request.txt")
            cmd = "pause"
            try:
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as f:
                        cmd = "resume" if f.read().strip().lower() == "pause" else "pause"
            except OSError:
                cmd = "pause"
            with open(path, "w", encoding="utf-8") as f:
                f.write(cmd)
            self._append(f"[ui] 已写入暂停请求：{cmd}\n", "[ui]")
        except Exception as e:      # noqa: BLE001
            self._append(f"[ui] 写入暂停请求失败：{e}\n", "[ui]")

    def _load_into_ui(self) -> None:
        g = self.cfg.get("grind") or {}
        hh = g.get("attack_hold_human") or {}
        ab = g.get("attack") or {}
        # C-261：运行时长默认留空 = 一直运行
        self.e_map.insert(0, str((self.cfg.get("last_map_id") or "")))
        self.e_home.insert(0, str((g.get("home_pid") or "")))
        _m = MODE_ALIASES.get(str(g.get("mode") or "patrol").lower(),
                               str(g.get("mode") or "patrol").lower())
        self.var_mode.set({v: k for k, v in MODE_LABELS.items()}.get(_m, _m))
        _dev = str(self.cfg.get("compute_device") or "auto").lower()
        self.var_compute_device.set(
            {v: k for k, v in COMPUTE_DEVICE_LABELS.items()}.get(_dev, "自动 (CUDA→DML→CPU)"))
        _sm = str((self.cfg.get("skills") or {}).get("mode") or "coexist").lower()
        self.var_skill_mode.set({v: k for k, v in SKILL_MODE_LABELS.items()}
                                .get(_sm, "单群共存"))
        self._load_skill_slot()
        # C-266：窗口 / 人物 / 输入 / 药水
        for _e, _v in ((self.e_win_title, self.cfg.get("window_title") or "冒险岛怀旧服"),
                       (self.e_win_proc, self.cfg.get("window_process")
                        or "Maplestory_Classic.exe"),
                       (self.e_win_hwnd, self.cfg.get("window_hwnd") or 0),
                       (self.e_hat_feet, self.cfg.get("player_hat_to_feet", 62.0)),
                       (self.e_player_conf, self.cfg.get("player_yolo_confidence", 0.5)),
                       (self.e_hp_key, (g.get("potions") or {}).get("hp_key", "1")),
                       (self.e_mp_key, (g.get("potions") or {}).get("mp_key", "2")),
                       (self.e_hp_thr, (g.get("potions") or {}).get("hp_threshold", 0.55)),
                       (self.e_mp_thr, (g.get("potions") or {}).get("mp_threshold", 0.30))):
            try:
                _e.delete(0, "end")
                _e.insert(0, str(_v))
            except Exception:
                pass
        _pm = str(self.cfg.get("player_detector_mode") or "fusion").lower()
        self.var_player_mode.set({v: k for k, v in PLAYER_MODE_LABELS.items()}.get(_pm, "融合模式 (fusion)"))
        self.var_nametag.set(bool(self.cfg.get("player_nametag_masked", True)))
        self.var_profile.set(str(self.cfg.get("player_profile") or "default"))
        _idv = str(self.cfg.get("input_driver") or "auto").lower()
        self.var_input_driver.set({v: k for k, v in INPUT_DRIVER_LABELS.items()}.get(_idv, "自动"))
        _imv = str(self.cfg.get("input_mode") or "foreground").lower()
        self.var_input_mode.set({v: k for k, v in INPUT_MODE_LABELS.items()}.get(_imv, "前台"))
        self.var_potions.set(bool((g.get("potions") or {}).get("enabled", False)))
        _job = str(g.get("job") or "ice_lightning").lower()
        self.var_job.set({v: k for k, v in JOB_LABELS.items()}.get(_job, "冰雷"))
        self.var_autosw.set(bool((g.get("auto_switch") or {}).get("enabled", False)))
        self.var_potion.set(bool((g.get("potions") or {}).get("enabled", False)))
        self.e_attack_key.insert(0, str(g.get("attack_key") or "w"))
        self.e_jump_key.insert(0, str(g.get("jump_key") or "alt"))
        self.e_tp_key.insert(0, str(g.get("teleport_key") or ""))
        self.e_tp_trig.insert(0, str(g.get("teleport_trigger_dist", 260)))
        _am = str(g.get("attack_mode") or "tap")
        self.var_attack_mode.set({v: k for k, v in ATTACK_MODE_LABELS.items()}.get(_am, _am))
        self.e_attack_iv.insert(0, str(g.get("attack_interval_sec") or 0.65))
        self.e_repress.insert(0, fmt_range(hh.get("repress_interval_range", [2.5, 6.0])))
        self.e_release.insert(0, fmt_range(hh.get("release_ms_range", [45, 110])))
        self.e_burst.insert(0, str(hh.get("tap_burst_prob", 0.25)))
        self.e_tap_iv.insert(0, fmt_range(hh.get("tap_interval_range", [0.45, 0.85])))
        # C-264：优先 skills.single（它是 ControlWorker 的真相源），缺失回退 grind.attack
        _sg = dict((self.cfg.get("skills") or {}).get("single") or {})
        _front = _sg.get("reach", ab.get("front", 150))
        _up = _sg.get("height", ab.get("up", 100))
        self.e_front.insert(0, str(_front))
        self.e_back.insert(0, str(_sg.get("reach", ab.get("back", 150))))
        self.e_up.insert(0, str(_up))
        self.e_down.insert(0, str(ab.get("down", 100)))
        self.var_two_way.set(bool(ab.get("two_way", False)))

    def _ui_values(self) -> Dict[str, Any]:
        return {
            "dry_run": bool(self.var_dry.get()),
            "preview": bool(self.var_prev.get()),
            "seconds": self.e_seconds.get().strip(),
            "map_id": self.e_map.get().strip(),
            "home_pid": self.e_home.get().strip(),
            "grind_mode": MODE_LABELS.get(self.var_mode.get(), self.var_mode.get()),
            "compute_device": COMPUTE_DEVICE_LABELS.get(self.var_compute_device.get(), "auto"),
            "job": JOB_LABELS.get(self.var_job.get(), "ice_lightning"),
            "window_title": self.e_win_title.get().strip(),
            "window_process": self.e_win_proc.get().strip(),
            "window_hwnd": self.e_win_hwnd.get().strip(),
            "player_detector_mode": PLAYER_MODE_LABELS.get(
                self.var_player_mode.get(), "fusion"),
            "player_hat_to_feet": self.e_hat_feet.get().strip(),
            "player_yolo_confidence": self.e_player_conf.get().strip(),
            "player_nametag_masked": bool(self.var_nametag.get()),
            "player_profile": self.var_profile.get(),
            "input_driver": INPUT_DRIVER_LABELS.get(self.var_input_driver.get(), "auto"),
            "input_mode": INPUT_MODE_LABELS.get(self.var_input_mode.get(), "foreground"),
            "potions_enabled": bool(self.var_potions.get()),
            "hp_key": self.e_hp_key.get().strip(),
            "mp_key": self.e_mp_key.get().strip(),
            "hp_threshold": self.e_hp_thr.get().strip(),
            "mp_threshold": self.e_mp_thr.get().strip(),
            "skills_mode": SKILL_MODE_LABELS.get(self.var_skill_mode.get(), "coexist"),
            "skill_slot": self._cur_slot(),
            "skill_key": self.e_sk_key.get().strip(),
            "skill_reach": self.e_sk_reach.get().strip(),
            "skill_height": self.e_sk_height.get().strip(),
            "skill_min": self.e_sk_min.get().strip(),
            "skill_cooldown": self.e_sk_cd.get().strip(),
            "skill_aoe": bool(self.var_sk_aoe.get()),
            "auto_switch": bool(self.var_autosw.get()),
            "potions": bool(self.var_potion.get()),
            "attack_key": self.e_attack_key.get().strip(),
            "jump_key": self.e_jump_key.get().strip(),
            "teleport_key": self.e_tp_key.get().strip(),
            "teleport_trigger_dist": self.e_tp_trig.get().strip(),
            "attack_mode": ATTACK_MODE_LABELS.get(self.var_attack_mode.get(),
                                                   self.var_attack_mode.get()),
            "attack_interval_sec": self.e_attack_iv.get().strip(),
            "repress_range": self.e_repress.get().strip(),
            "release_range": self.e_release.get().strip(),
            "tap_burst_prob": self.e_burst.get().strip(),
            "tap_range": self.e_tap_iv.get().strip(),
            "box_front": self.e_front.get().strip(),
            "box_back": self.e_back.get().strip(),
            "box_up": self.e_up.get().strip(),
            "box_down": self.e_down.get().strip(),
            "box_two_way": bool(self.var_two_way.get()),
        }

    # ---------- 动作 ----------
    def on_save(self) -> None:
        try:
            cfg = self.cfg if self.cfg else load_config()
            apply_ui_config(cfg, self._ui_values())
            save_config(cfg)
            self.cfg = cfg
            self._append("[ui] 配置已写回 config.json（旧文件备份 config.json.bak_ui）\n", "[ui]")
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("保存失败", str(e))

    def on_save_start(self) -> None:
        self.on_save()
        self.on_start()

    def on_start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showinfo("正在运行", "已有进程在跑，先停止。")
            return
        ui = self._ui_values()
        real_run = not ui["dry_run"]
        if real_run and not is_admin():
            messagebox.showwarning(
                "需要管理员",
                "实跑需要管理员权限（Interception 驱动 / UIPI 限制）。\n"
                "请用管理员身份双击 `启动控制台.cmd`，或先勾选「干跑」。")
            return
        try:
            cfg = self.cfg if self.cfg else load_config()
            apply_ui_config(cfg, ui)
            self.cfg = cfg
            args = build_run_args(cfg, ui)
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("参数错误", str(e))
            return

        py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
        if not os.path.isfile(py):
            py = sys.executable
        cmd = [py, RUN_GRIND] + args
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                bufsize=1, env=env, creationflags=creationflags)
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("启动失败", str(e))
            return

        self.started_at = time.time()
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self._paint(self.lbl_state, "state")
        self.lbl_state.configure(text=("干跑中" if ui["dry_run"] else "实跑中"),
                                 fg=(self.th["warn"] if ui["dry_run"] else self.th["ok"]))
        self._append("[ui] $ " + " ".join(cmd) + "\n", "[ui]")
        self.reader = threading.Thread(target=self._read_loop, args=(self.proc,), daemon=True)
        self.reader.start()

    def on_stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.terminate()      # 让 run_grind 的 finally 全松键
        except Exception:
            pass
        self._append("[ui] 已请求停止（terminate → 等待 finally 松键）\n", "[ui]")

        def _watchdog():
            for _ in range(60):        # 最多等 6s
                if self.proc is None or self.proc.poll() is not None:
                    return
                time.sleep(0.1)
            try:
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.kill()
                    self.q.put("[ui] 超时未退出 → 已强杀\n")
            except Exception:
                pass
        threading.Thread(target=_watchdog, daemon=True).start()

    def on_clear_log(self) -> None:
        self.txt.delete("1.0", "end")

    def on_open_logs(self) -> None:
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            if os.name == "nt":
                os.startfile(LOG_DIR)      # noqa: S606
            else:
                subprocess.Popen(["xdg-open", LOG_DIR])
        except Exception as e:      # noqa: BLE001
            messagebox.showerror("打开失败", str(e))

    # ---------- 日志 ----------
    def _read_loop(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.q.put(line)
        except Exception:
            pass

    def _append(self, text: str, tag: Optional[str] = None) -> None:
        if getattr(self, "txt", None) is None:
            self._early_log = getattr(self, "_early_log", []) + [(text, tag)]
            return
        self.txt.insert("end", text)
        if tag and f"hl_{tag}" in self.txt.tag_names():
            line_start = self.txt.index("end-2l linestart")
            self.txt.tag_add(f"hl_{tag}", line_start, "end-1c")
        for kw in self.th["hl"]:
            idx = "1.0"
            while True:
                pos = self.txt.search(kw, idx, stopindex="end")
                if not pos:
                    break
                self.txt.tag_add(f"hl_{kw}", pos, f"{pos}+{len(kw)}c")
                idx = f"{pos}+{len(kw)}c"
        self.txt.see("end")

    def _pump(self) -> None:
        try:
            for _ in range(200):
                line = self.q.get_nowait()
                if line.strip() == "__REFRESH_MAPS__":
                    self.refresh_map_list()      # C-248：提取完成 → 刷新可选地图
                    continue
                self._append(line)
                self._sniff_state(line)
        except queue.Empty:
            pass
        if self.proc is not None and self.proc.poll() is not None:
            code = self.proc.returncode
            self.proc = None
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            self.lbl_state.configure(text="空闲", fg=self.th["fg_dim"])
            self._append(f"[ui] 进程结束（退出码 {code}）\n", "[ui]")
        if self.started_at and self.proc is not None:
            el = int(time.time() - self.started_at)
            self.lbl_elapsed.configure(text=f"{el // 60:02d}:{el % 60:02d}")
        self.after(150, self._pump)

    def _sniff_state(self, line: str) -> None:
        for st in ("PATROL", "APPROACH", "ATTACK", "RECOVER", "FENCE", "DWELL",
                   "WAIT", "POSITION", "IDLE", "STUCK", "DIALOG", "CHASE"):
            if f"[state] {st}" in line:
                self.last_state = st
                color = self.th["ok"] if st in ("ATTACK", "PATROL") else self.th["warn"]
                self.lbl_fsm.configure(text=f"状态: {st}", fg=color)
                return


def main() -> int:
    app = GrindConsole()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
