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

# ---------------------------------------------------------------- 主题
BG = "#1e1f22"
BG2 = "#26282c"
FG = "#d7d9dd"
FG_DIM = "#8b8f96"
ACCENT = "#4ea1ff"
OK = "#3fb950"
WARN = "#d29922"
ERR = "#f85149"
HOLD = "#c678dd"

# 日志高亮关键字 → 颜色
HIGHLIGHTS: List[Tuple[str, str]] = [
    ("[human]", HOLD),
    ("[stuck]", WARN),
    ("[recover]", "#58a6ff"),
    ("[rear]", "#39c5cf"),
    ("[climb]", "#39c5cf"),
    ("[pathfsm]", "#39c5cf"),
    ("[到达]", OK),
    ("[stop]", ERR),
    ("ERROR", ERR),
    ("Traceback", ERR),
    ("[检测]", FG_DIM),
]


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
    g = cfg.setdefault("grind", {})

    # 按键 / 模式
    if ui.get("attack_key"):
        g["attack_key"] = str(ui["attack_key"]).strip().lower()
    if ui.get("jump_key"):
        g["jump_key"] = str(ui["jump_key"]).strip().lower()
    if ui.get("grind_mode"):
        g["mode"] = str(ui["grind_mode"]).strip()
        cfg["mode"] = g["mode"]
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
    if seconds is not None and str(seconds).strip() != "":
        try:
            args += ["--seconds", str(float(seconds)).rstrip("0").rstrip(".")]
        except (TypeError, ValueError):
            pass

    mode = str(ui.get("grind_mode") or g.get("mode") or "").strip()
    if mode:
        args += ["--grind-mode", mode]

    if ui.get("dry_run"):
        args.append("--dry-run")
    # 预览：三态（None=沿用 config），UI 勾了就显式传
    if "preview" in ui and ui["preview"] is not None:
        args.append("--preview" if ui["preview"] else "--no-preview")

    if ui.get("no_yolo"):
        args.append("--no-yolo")
    if ui.get("input_driver"):
        args += ["--input-driver", str(ui["input_driver"])]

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
        self.title("冒险岛打怪控制台 · grind console")
        self.geometry("1180x820")
        self.configure(bg=BG)
        self.minsize(980, 700)

        self.cfg = load_config()
        self.proc: Optional[subprocess.Popen] = None
        self.reader: Optional[threading.Thread] = None
        self.q: "queue.Queue[str]" = queue.Queue()
        self.started_at = 0.0
        self.last_state = "-"

        self._init_style()
        self._build()
        self._load_into_ui()
        self.after(120, self._pump)

    # ---------- 样式 ----------
    def _init_style(self) -> None:
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", background=BG, foreground=FG, fieldbackground=BG2)
        st.configure("TFrame", background=BG)
        st.configure("Card.TFrame", background=BG2)
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Card.TLabel", background=BG2, foreground=FG)
        st.configure("Dim.TLabel", background=BG2, foreground=FG_DIM)
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.configure("Card.TCheckbutton", background=BG2, foreground=FG)
        st.configure("TButton", background=BG2, foreground=FG, borderwidth=0)
        st.map("TButton", background=[("active", "#33363b")])
        st.configure("Accent.TButton", background=ACCENT, foreground="#0b0c0e")
        st.map("Accent.TButton", background=[("active", "#76b6ff")])
        st.configure("TEntry", fieldbackground=BG2, foreground=FG, insertcolor=FG)
        st.configure("TCombobox", fieldbackground=BG2, foreground=FG)

    # ---------- 布局 ----------
    def _build(self) -> None:
        top = tk.Frame(self, bg=BG2, height=44)
        top.pack(fill="x", side="top")
        top.pack_propagate(False)
        self.lbl_state = tk.Label(top, text="空闲", bg=BG2, fg=FG_DIM,
                                  font=("Consolas", 11, "bold"))
        self.lbl_state.pack(side="left", padx=12)
        self.lbl_elapsed = tk.Label(top, text="00:00", bg=BG2, fg=FG_DIM,
                                    font=("Consolas", 11))
        self.lbl_elapsed.pack(side="left", padx=8)
        self.lbl_fsm = tk.Label(top, text="fsm: -", bg=BG2, fg=FG_DIM,
                                font=("Consolas", 11))
        self.lbl_fsm.pack(side="left", padx=8)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=6)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="y")
        self._build_run_card(left)
        self._build_keys_card(left)
        self._build_box_card(left)

        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self._build_log_card(right)

    # ---------- 卡片：运行 ----------
    def _card(self, parent, title: str):
        f = tk.Frame(parent, bg=BG2, bd=0, highlightthickness=1,
                     highlightbackground="#33363b")
        tk.Label(f, text=title, bg=BG2, fg=ACCENT,
                 font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w", padx=10, pady=(8, 2))
        inner = tk.Frame(f, bg=BG2)
        inner.pack(fill="x", padx=10, pady=(0, 10))
        f.pack(fill="x", pady=(0, 8))
        return inner

    def _row(self, parent, label: str, width: int = 16):
        r = tk.Frame(parent, bg=BG2)
        r.pack(fill="x", pady=2)
        tk.Label(r, text=label, bg=BG2, fg=FG_DIM, width=17, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        e = tk.Entry(r, width=width, bg="#1a1b1e", fg=FG, insertbackground=FG,
                     relief="flat", highlightthickness=1,
                     highlightbackground="#3a3d42", highlightcolor=ACCENT)
        e.pack(side="left", fill="x", expand=True)
        return e

    def _build_run_card(self, parent) -> None:
        c = self._card(parent, "① 运行")
        row = tk.Frame(c, bg=BG2)
        row.pack(fill="x", pady=2)
        self.var_dry = tk.BooleanVar(value=True)
        self.var_prev = tk.BooleanVar(value=True)
        tk.Checkbutton(row, text="干跑 (Dry-Run)", variable=self.var_dry, bg=BG2, fg=FG,
                       selectcolor="#1a1b1e", activebackground=BG2,
                       activeforeground=FG, font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Checkbutton(row, text="预览双窗", variable=self.var_prev, bg=BG2, fg=FG,
                       selectcolor="#1a1b1e", activebackground=BG2,
                       activeforeground=FG, font=("Microsoft YaHei UI", 9)).pack(side="left", padx=8)

        self.e_seconds = self._row(c, "运行时长(秒)")
        self.e_map = self._row(c, "地图 ID(空=OCR)")
        self.e_home = self._row(c, "home_pid(目标台)")

        r2 = tk.Frame(c, bg=BG2)
        r2.pack(fill="x", pady=2)
        tk.Label(r2, text="挂机模式", bg=BG2, fg=FG_DIM, width=17, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.var_mode = tk.StringVar(value="patrol")
        tk.OptionMenu(r2, self.var_mode, "patrol", "full").pack(side="left", fill="x", expand=True)

        r3 = tk.Frame(c, bg=BG2)
        r3.pack(fill="x", pady=2)
        self.var_autosw = tk.BooleanVar(value=False)
        self.var_potion = tk.BooleanVar(value=False)
        tk.Checkbutton(r3, text="auto_switch", variable=self.var_autosw, bg=BG2, fg=FG,
                       selectcolor="#1a1b1e", activebackground=BG2,
                       activeforeground=FG, font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Checkbutton(r3, text="potions(喝药)", variable=self.var_potion, bg=BG2, fg=FG,
                       selectcolor="#1a1b1e", activebackground=BG2,
                       activeforeground=FG, font=("Microsoft YaHei UI", 9)).pack(side="left", padx=8)

        r4 = tk.Frame(c, bg=BG2)
        r4.pack(fill="x", pady=(8, 0))
        self.btn_start = tk.Button(r4, text="▶ 启动", command=self.on_start,
                                   bg=OK, fg="#0b0c0e", relief="flat",
                                   font=("Microsoft YaHei UI", 10, "bold"), width=10)
        self.btn_start.pack(side="left")
        self.btn_stop = tk.Button(r4, text="■ 停止", command=self.on_stop,
                                  bg=ERR, fg="#0b0c0e", relief="flat",
                                  font=("Microsoft YaHei UI", 10, "bold"), width=10,
                                  state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        tk.Button(r4, text="保存配置", command=self.on_save,
                  bg=BG2, fg=FG, relief="flat",
                  font=("Microsoft YaHei UI", 10)).pack(side="left", padx=6)
        tk.Button(r4, text="保存并启动", command=self.on_save_start,
                  bg=ACCENT, fg="#0b0c0e", relief="flat",
                  font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")

    # ---------- 卡片：按键/攻击 ----------
    def _build_keys_card(self, parent) -> None:
        c = self._card(parent, "② 按键与攻击")
        self.e_attack_key = self._row(c, "attack_key")
        self.e_jump_key = self._row(c, "jump_key")

        r = tk.Frame(c, bg=BG2)
        r.pack(fill="x", pady=2)
        tk.Label(r, text="attack_mode", bg=BG2, fg=FG_DIM, width=17, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.var_attack_mode = tk.StringVar(value="hold")
        tk.OptionMenu(r, self.var_attack_mode, "hold", "tap").pack(side="left", fill="x", expand=True)

        self.e_attack_iv = self._row(c, "attack_interval_sec")
        self.e_repress = self._row(c, "repress_range(秒)")
        self.e_release = self._row(c, "release_ms(毫秒)")
        self.e_burst = self._row(c, "tap_burst_prob")
        self.e_tap_iv = self._row(c, "tap_interval(秒)")

    # ---------- 卡片：攻击盒 ----------
    def _build_box_card(self, parent) -> None:
        c = self._card(parent, "③ 攻击盒微调")
        self.e_front = self._row(c, "front")
        self.e_back = self._row(c, "back")
        self.e_up = self._row(c, "up")
        self.e_down = self._row(c, "down")
        r = tk.Frame(c, bg=BG2)
        r.pack(fill="x", pady=2)
        self.var_two_way = tk.BooleanVar(value=False)
        tk.Checkbutton(r, text="two_way", variable=self.var_two_way, bg=BG2, fg=FG,
                       selectcolor="#1a1b1e", activebackground=BG2,
                       activeforeground=FG, font=("Microsoft YaHei UI", 9)).pack(side="left")

    # ---------- 卡片：日志 ----------
    def _build_log_card(self, parent) -> None:
        f = tk.Frame(parent, bg=BG2, highlightthickness=1, highlightbackground="#33363b")
        f.pack(fill="both", expand=True)
        head = tk.Frame(f, bg=BG2)
        head.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(head, text="④ 实时日志", bg=BG2, fg=ACCENT,
                 font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
        tk.Button(head, text="打开 logs 目录", command=self.on_open_logs,
                  bg=BG2, fg=FG, relief="flat",
                  font=("Microsoft YaHei UI", 9)).pack(side="right")
        tk.Button(head, text="清空", command=self.on_clear_log,
                  bg=BG2, fg=FG, relief="flat",
                  font=("Microsoft YaHei UI", 9)).pack(side="right", padx=6)

        wrap = tk.Frame(f, bg=BG2)
        wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.txt = tk.Text(wrap, bg="#141517", fg=FG, insertbackground=FG,
                           relief="flat", wrap="none", font=("Consolas", 9),
                           highlightthickness=0)
        sb = tk.Scrollbar(wrap, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        for kw, color in HIGHLIGHTS:
            self.txt.tag_configure(f"hl_{kw}", foreground=color)
        tk.Label(f, text="热键：F12 急停 / F7 松开全部方向键（由 run_grind 处理）",
                 bg=BG2, fg=FG_DIM, font=("Microsoft YaHei UI", 8)).pack(anchor="w", padx=10, pady=(0, 6))

    # ---------- config ↔ UI ----------
    def _load_into_ui(self) -> None:
        g = self.cfg.get("grind") or {}
        hh = g.get("attack_hold_human") or {}
        ab = g.get("attack") or {}
        self.e_seconds.insert(0, "60")
        self.e_map.insert(0, str((self.cfg.get("last_map_id") or "")))
        self.e_home.insert(0, str((g.get("home_pid") or "")))
        self.var_mode.set(str(g.get("mode") or "patrol"))
        self.var_autosw.set(bool((g.get("auto_switch") or {}).get("enabled", False)))
        self.var_potion.set(bool((g.get("potions") or {}).get("enabled", False)))
        self.e_attack_key.insert(0, str(g.get("attack_key") or "w"))
        self.e_jump_key.insert(0, str(g.get("jump_key") or "alt"))
        self.var_attack_mode.set(str(g.get("attack_mode") or "tap"))
        self.e_attack_iv.insert(0, str(g.get("attack_interval_sec") or 0.65))
        self.e_repress.insert(0, fmt_range(hh.get("repress_interval_range", [2.5, 6.0])))
        self.e_release.insert(0, fmt_range(hh.get("release_ms_range", [45, 110])))
        self.e_burst.insert(0, str(hh.get("tap_burst_prob", 0.25)))
        self.e_tap_iv.insert(0, fmt_range(hh.get("tap_interval_range", [0.45, 0.85])))
        self.e_front.insert(0, str(ab.get("front", 150)))
        self.e_back.insert(0, str(ab.get("back", 150)))
        self.e_up.insert(0, str(ab.get("up", 100)))
        self.e_down.insert(0, str(ab.get("down", 100)))
        self.var_two_way.set(bool(ab.get("two_way", False)))

    def _ui_values(self) -> Dict[str, Any]:
        return {
            "dry_run": bool(self.var_dry.get()),
            "preview": bool(self.var_prev.get()),
            "seconds": self.e_seconds.get().strip(),
            "map_id": self.e_map.get().strip(),
            "home_pid": self.e_home.get().strip(),
            "grind_mode": self.var_mode.get(),
            "auto_switch": bool(self.var_autosw.get()),
            "potions": bool(self.var_potion.get()),
            "attack_key": self.e_attack_key.get().strip(),
            "jump_key": self.e_jump_key.get().strip(),
            "attack_mode": self.var_attack_mode.get(),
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
            "input_driver": "interception",
        }

    # ---------- 动作 ----------
    def on_save(self) -> None:
        try:
            cfg = self.cfg if self.cfg else load_config()
            apply_ui_config(cfg, self._ui_values())
            save_config(cfg)
            self.cfg = cfg
            self._append(f"[ui] 配置已写回 config.json（旧文件备份 config.json.bak_ui）\n", "[ui]")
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
        self.lbl_state.configure(
            text=("干跑中" if ui["dry_run"] else "实跑中"),
            fg=(WARN if ui["dry_run"] else OK))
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
        self.txt.insert("end", text)
        if tag:
            # 给最后一行上色
            line_start = self.txt.index("end-2l linestart")
            self.txt.tag_add(f"hl_{tag}", line_start, "end-1c")
        for kw, _c in HIGHLIGHTS:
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
                self._append(line)
                self._sniff_state(line)
        except queue.Empty:
            pass
        # 退出检测
        if self.proc is not None and self.proc.poll() is not None:
            code = self.proc.returncode
            self.proc = None
            self.btn_start.configure(state="normal")
            self.btn_stop.configure(state="disabled")
            self.lbl_state.configure(text="空闲", fg=FG_DIM)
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
                self.lbl_fsm.configure(text=f"fsm: {st}")
                return


def main() -> int:
    app = GrindConsole()
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
