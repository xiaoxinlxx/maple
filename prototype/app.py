"""Screen capture, YOLO preview, and opt-in keyboard actions."""
from __future__ import annotations

import threading
import tkinter as tk
import os
import random
import time
import json
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2
import mss
import numpy as np
from PIL import Image, ImageDraw, ImageTk

# Keep Ultralytics settings inside this prototype instead of writing to the
# user's global AppData directory.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))
from ultralytics import YOLO
from controller import KeyboardController, normalize_key
from player_locator import NameplateHatLocator
from minimap_locator import MinimapDotLocator, MinimapRegionDetector
from map_calibration import MinimapMapTransform, PanoramaRegistrar
from map_route import FootholdRoute
from hit_reaction import HitReactionDetector, read_hp_percent
from proto_diary import RunDiary


# Main-view feature registration can latch onto repeated terrain textures.
# Only trust its map point when the independent minimap projection agrees.
MAP_SOURCE_AGREEMENT_PX = 100.0


def player_screen_hint(map_transform: MinimapMapTransform | None,
                       registration: tuple[np.ndarray, int] | None,
                       dot_x: float, dot_y: float,
                       region_x: float, region_y: float) -> tuple[int, int] | None:
    """Project the minimap player dot back into screen coordinates.

    The minimap dot marks our own character on the map; mapping it through
    the calibrated minimap→panorama affine and the inverse of the current
    screen→panorama registration yields where our character should appear
    in the captured frame. It disambiguates our nameplate from other
    players' look-alike plates, so the locator cannot lock the wrong actor.
    """
    if map_transform is None or registration is None:
        return None
    map_x, map_y = map_transform.to_image(dot_x - region_x, dot_y - region_y)
    matrix, _count = registration
    inverse = cv2.invertAffineTransform(matrix)
    point = inverse @ np.array([map_x, map_y, 1.0], dtype=np.float64)
    return int(round(float(point[0]))), int(round(float(point[1])))


def minimap_dot_in_reference_frame(dot_x: float, dot_y: float,
                                   ref_region: tuple[int, int, int, int],
                                   margin: int = 8) -> bool:
    """True when the dot lies inside the locked reference minimap frame."""
    rx, ry, rw, rh = ref_region
    return (-margin <= dot_x - rx <= rw + margin
            and -margin <= dot_y - ry <= rh + margin)


def project_minimap_to_panorama(map_transform: MinimapMapTransform,
                                minimap_coords: tuple[float, float]
                                ) -> tuple[int, int] | None:
    """Map minimap-local coords to panorama pixels; None when out of range.

    The affine amplifies minimap pixels ~16x, so a bogus local frame lands far
    outside the panorama. Returning None (position lost) is safer than the
    clamped corner coordinate the old to_image_pixel would have produced.
    """
    raw_x, raw_y = map_transform.to_image(*minimap_coords)
    pw, ph = map_transform.image_size
    if -40 <= raw_x <= pw + 40 and -40 <= raw_y <= ph + 40:
        return int(round(raw_x)), int(round(raw_y))
    return None


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("护肝宝复刻原型 — 识别与动作")
        root.geometry("1100x900")
        cold_field_model = (Path(__file__).resolve().parents[2]
                            / "护肝宝_GPU_完整功能_20261121_215330_180718"
                            / "runs" / "monster_Cold_Field_II" / "weights" / "best.pt")
        self.model_path = tk.StringVar(
            value=str(cold_field_model) if cold_field_model.is_file() else ""
        )
        self.player_template_dir = tk.StringVar(
            value=str(Path(__file__).resolve().parent.parent / "nametag" / "这次不玩牧师")
        )
        self.x = tk.StringVar(value="0")
        self.y = tk.StringVar(value="0")
        self.width = tk.StringVar(value="1366")
        self.height = tk.StringVar(value="768")
        self._settings_path = Path(os.environ.get(
            "LOCALAPPDATA", str(Path.home() / "AppData" / "Local")
        )) / "MapleStoryPrototype" / "settings.json"
        saved_settings = self._load_user_settings()
        self._settings_save_after = None
        self.window_title = tk.StringVar(value=saved_settings.get("window_title", ""))
        self.window_title.trace_add("write", self._schedule_user_settings_save)
        self._map_point_state: tuple[float, float] | None = None
        self._map_point_last_at: float | None = None
        self._map_point_source: str | None = None
        self._map_point_outlier: tuple[float, float] | None = None
        self._map_point_outlier_count = 0
        # Supplied 1366x768 screenshot: minimap terrain sits at upper left.
        self.minimap_x = tk.StringVar(value="0")
        self.minimap_y = tk.StringVar(value="70")
        # Cold Field II's minimap playfield is about 220x105 px at the
        # reference 1366x768 client size. Keep the full playfield covered
        # when auto-frame detection falls back to manual coordinates.
        self.minimap_width = tk.StringVar(value="230")
        self.minimap_height = tk.StringVar(value="110")
        self.minimap_enabled = tk.BooleanVar(value=True)
        self.minimap_auto = tk.BooleanVar(value=True)
        self.map_calibration_path = tk.StringVar(
            value=str(Path(__file__).resolve().parent / "maps" / "Cold_Field_II" / "calibration.json")
        )
        self.confidence = tk.DoubleVar(value=0.35)
        self.action_mode = tk.StringVar(value="关闭")
        self.jump_key = tk.StringVar(value="alt")
        self.attack_key = tk.StringVar(value="ctrl")
        self.aoe_attack_key = tk.StringVar(value="shift")
        self.attack_style = tk.StringVar(value="通用（按数量选择）")
        self.attack_mob_threshold = tk.IntVar(value=2)
        self.attack_interval_min = tk.DoubleVar(value=0.8)
        self.attack_interval_max = tk.DoubleVar(value=1.0)
        self.aoe_release_min = tk.DoubleVar(value=0.5)
        self.aoe_release_max = tk.DoubleVar(value=0.5)
        self._attack_mob_threshold_live = 2
        self._attack_interval_min_live = 0.8
        self._attack_interval_max_live = 1.0
        self._aoe_release_min_live = 0.5
        self._aoe_release_max_live = 0.5
        self._attack_next_at = 0.0
        self._attack_pulse_until = 0.0
        self._attack_pulse_key: str | None = None
        self._aoe_hold_active = False
        self._aoe_release_at: float | None = None
        self._attack_style_live = self.attack_style.get()
        self._attack_style_state = self._attack_style_live
        self.attack_style.trace_add("write", self._sync_live_attack_settings)
        for _var in (self.attack_mob_threshold, self.attack_interval_min,
                     self.attack_interval_max, self.aoe_release_min, self.aoe_release_max):
            _var.trace_add("write", self._sync_live_attack_settings)
        self.search_left = tk.IntVar(value=470)
        self.search_right = tk.IntVar(value=470)
        self.search_up = tk.IntVar(value=300)
        self.search_down = tk.IntVar(value=240)
        self.attack_left = tk.IntVar(value=90)
        self.attack_right = tk.IntVar(value=90)
        self.attack_up = tk.IntVar(value=150)
        self.attack_down = tk.IntVar(value=80)
        self.attack_center_offset = tk.IntVar(value=0)
        self.discovery_expand = tk.IntVar(value=50)
        self.attack_overlap_min = tk.IntVar(value=1500)
        self.anchor_dy = tk.IntVar(value=10)
        self._anchor_dy_live = 10
        self.anchor_dy.trace_add("write", self._sync_live_anchor_dy)
        self._sync_live_anchor_dy()
        self._search_bounds_live = (470, 470, 300, 240)
        self._attack_bounds_live = (90, 90, 150, 80)
        self._attack_center_offset_live = 0
        self._discovery_expand_live = 50
        self._attack_overlap_min_live = 1500
        for _var in (self.search_left, self.search_right, self.search_up, self.search_down,
                     self.attack_left, self.attack_right, self.attack_up, self.attack_down,
                     self.attack_center_offset,
                     self.discovery_expand, self.attack_overlap_min):
            _var.trace_add("write", self._sync_live_target_ranges)
        self.patrol_radius = tk.IntVar(value=100)
        self.patrol_edge_margin = tk.IntVar(value=12)
        self._patrol_edge_margin_live = 12
        self.patrol_edge_margin.trace_add("write", self._sync_live_patrol_edge_margin)
        self.patrol_turn_pause_min = tk.DoubleVar(value=0.2)
        self.patrol_turn_pause_max = tk.DoubleVar(value=0.6)
        self._patrol_turn_pause_min_live = 0.2
        self._patrol_turn_pause_max_live = 0.6
        self.patrol_turn_pause_min.trace_add("write", self._sync_live_patrol_turn_pause)
        self.patrol_turn_pause_max.trace_add("write", self._sync_live_patrol_turn_pause)
        self.force_return_to_center = tk.BooleanVar(value=True)
        self.no_monster_trigger = tk.DoubleVar(value=10.0)
        self.no_monster_pause = tk.DoubleVar(value=6.0)
        self._no_monster_trigger_live = 10.0
        self._no_monster_pause_live = 6.0
        self.no_monster_trigger.trace_add("write", self._sync_live_no_monster_settings)
        self.no_monster_pause.trace_add("write", self._sync_live_no_monster_settings)
        self.counterattack_enabled = tk.BooleanVar(value=False)
        self.search_when_player_lost = tk.BooleanVar(value=True)
        self.player_search_delay = tk.DoubleVar(value=3.0)
        self._counterattack_enabled_live = False
        self._search_when_player_lost_live = True
        self._player_search_delay_live = 3.0
        self.counterattack_enabled.trace_add("write", self._sync_live_hit_settings)
        self.search_when_player_lost.trace_add("write", self._sync_live_hit_settings)
        self.player_search_delay.trace_add("write", self._sync_live_hit_settings)
        self.status = tk.StringVar(value="Select a YOLO .pt model to begin.")
        self._manual_takeover_active = False
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.map_preview_window: tk.Toplevel | None = None
        self.map_preview_label: ttk.Label | None = None
        self.map_preview_photo: ImageTk.PhotoImage | None = None
        self.map_background: Image.Image | None = None
        self.last_map_coords: tuple[int, int] | None = None
        self.last_map_monsters: list[tuple[int, int, str, float]] = []
        self.foothold_route: FootholdRoute | None = None
        self.map_preview_route: dict | None = None
        self.map_preview_target: tuple[float, float] | None = None
        self.map_preview_route_status = (
            "点击平台目标预览路线；蓝虚线=直接下落，橙虚线=推测跳跃。"
            "绿线=平台，青线=步行，紫线+黄点=地图绳索端点。"
        )
        self.map_rendered_size = (0, 0)
        self.map_preview_status: ttk.Label | None = None
        self._build()
        root.bind("<Escape>", lambda _event: self.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self) -> None:
        # Two tabs keep the tall settings form from squeezing the detection
        # preview to half a screen; the preview gets a page of its own.
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True)
        panel = ttk.Frame(self.notebook, padding=8)
        ttk.Label(panel, text="YOLO model").grid(row=0, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.model_path, width=75).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(panel, text="Browse…", command=self.browse).grid(row=0, column=2)
        ttk.Label(panel, text="角色模板目录（名牌 + 左右帽子）").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(panel, textvariable=self.player_template_dir, width=75).grid(row=1, column=1, sticky="ew", padx=5, pady=(6, 0))
        ttk.Button(panel, text="选择目录…", command=self.browse_player_templates).grid(row=1, column=2, pady=(6, 0))
        ttk.Label(panel, text="游戏窗口标题（可输入部分文字，自动记忆）").grid(row=2, column=0, sticky="w", pady=(8, 2))
        ttk.Entry(panel, textvariable=self.window_title, width=75).grid(row=2, column=1, sticky="ew", padx=5, pady=(8, 2))
        ttk.Button(panel, text="读取窗口位置", command=self.read_window_region).grid(row=2, column=2, pady=(8, 2))
        ttk.Label(panel, text="采集区域（屏幕坐标）：X、Y、宽、高；留空窗口标题则手动输入").grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 2))
        for col, var in enumerate((self.x, self.y, self.width, self.height)):
            ttk.Entry(panel, textvariable=var, width=9).grid(row=4, column=col, sticky="w", padx=(0, 5))
        ttk.Label(panel, text="YOLO置信度(越高越严格)").grid(row=4, column=4, padx=(8, 2))
        ttk.Scale(panel, from_=0.1, to=0.9, variable=self.confidence, length=130).grid(row=4, column=5)
        self.start_button = ttk.Button(panel, text="Start detection", command=self.start)
        ttk.Label(panel, text="小地图区域（相对采集画面）：X、Y、宽、高").grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 2))
        for col, var in enumerate((self.minimap_x, self.minimap_y, self.minimap_width, self.minimap_height)):
            ttk.Entry(panel, textvariable=var, width=9).grid(row=6, column=col, sticky="w", padx=(0, 5))
        ttk.Checkbutton(panel, text="自动识别区域", variable=self.minimap_auto).grid(row=6, column=4, sticky="w")
        ttk.Checkbutton(panel, text="检测黄色角色点", variable=self.minimap_enabled).grid(row=6, column=5, sticky="w")
        self.start_button.grid(row=7, column=0, pady=8, sticky="w")
        ttk.Button(panel, text="Emergency stop (Esc)", command=self.stop).grid(row=7, column=1, sticky="w", padx=5)
        ttk.Label(panel, textvariable=self.status).grid(row=7, column=2, columnspan=4, sticky="w")
        ttk.Label(panel, text="行动模式").grid(row=8, column=0, sticky="w")
        ttk.Combobox(panel, textvariable=self.action_mode, state="readonly", width=22,
                     values=("关闭", "自动追击攻击", "路线模式", "平台巡逻打怪")).grid(
                         row=8, column=1, sticky="w", padx=5)
        ttk.Label(panel, text="攻击键").grid(row=8, column=2, sticky="e")
        ttk.Entry(panel, textvariable=self.attack_key, width=9).grid(row=8, column=3, sticky="w")
        ttk.Label(panel, text="群攻键").grid(row=8, column=4, sticky="e")
        ttk.Entry(panel, textvariable=self.aoe_attack_key, width=9).grid(row=8, column=5, sticky="w")
        ttk.Label(panel, text="全景图校准文件").grid(row=9, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.map_calibration_path, width=75).grid(row=9, column=1, sticky="ew", padx=5)
        ttk.Button(panel, text="选择…", command=self.browse_map_calibration).grid(row=9, column=2, sticky="w")
        ttk.Button(panel, text="查看全景定位", command=self.open_map_preview).grid(row=9, column=3, sticky="w", padx=5)
        ttk.Label(panel, text="跳跃键").grid(row=10, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.jump_key, width=9).grid(row=10, column=1, sticky="w", padx=5)
        ttk.Label(panel, text="巡逻半径(px)").grid(row=10, column=2, sticky="e")
        ttk.Spinbox(panel, from_=20, to=500, textvariable=self.patrol_radius, width=7).grid(row=10, column=3, sticky="w")
        ttk.Label(panel, text="边缘预留(地图px)").grid(row=10, column=4, sticky="e")
        ttk.Spinbox(panel, from_=0, to=500, increment=5,
                    textvariable=self.patrol_edge_margin, width=7).grid(row=10, column=5, sticky="w")
        ttk.Label(panel, text="边缘预留可在运行时调整；巡逻从启动平台开始，跌落后尝试步行/爬绳返回。Esc 急停。",
                  foreground="#8a3b12").grid(row=11, column=0, columnspan=6, sticky="w")
        ttk.Label(panel, text="转向停顿范围(秒)").grid(row=12, column=0, sticky="w")
        ttk.Spinbox(panel, from_=0, to=3, increment=0.1,
                    textvariable=self.patrol_turn_pause_min, width=6).grid(
                        row=12, column=1, sticky="w", padx=5)
        ttk.Label(panel, text="至").grid(row=12, column=2, sticky="e")
        ttk.Spinbox(panel, from_=0, to=3, increment=0.1,
                    textvariable=self.patrol_turn_pause_max, width=6).grid(
                        row=12, column=3, sticky="w")
        ttk.Label(panel, text="到达巡逻边界时在此范围内抽取停顿时长；可运行时调整。",
                  foreground="#666666").grid(row=12, column=4, columnspan=2, sticky="w")
        ttk.Checkbutton(panel, text="强制回线：越出巡逻区立即停止攻击并返回巡逻区中点",
                        variable=self.force_return_to_center).grid(
                            row=13, column=0, columnspan=6, sticky="w")
        ttk.Label(panel, text="连续无怪判定(秒)").grid(row=14, column=0, sticky="w")
        ttk.Spinbox(panel, from_=0, to=120, increment=1,
                    textvariable=self.no_monster_trigger, width=7).grid(
                        row=14, column=1, sticky="w", padx=5)
        ttk.Label(panel, text="无怪后暂停(秒)").grid(row=14, column=2, sticky="e")
        ttk.Spinbox(panel, from_=0, to=120, increment=1,
                    textvariable=self.no_monster_pause, width=7).grid(
                        row=14, column=3, sticky="w")
        ttk.Label(panel, text="只统计与角色高度接近的YOLO目标；发现怪物会立即取消暂停并朝怪物方向调整。",
                  foreground="#666666").grid(row=15, column=0, columnspan=6, sticky="w")
        ttk.Checkbutton(panel, text="受击确认后朝攻击侧反击（默认关闭）",
                        variable=self.counterattack_enabled).grid(
                            row=16, column=0, columnspan=6, sticky="w")
        ttk.Checkbutton(panel, text="角色丢失后左右搜索", variable=self.search_when_player_lost).grid(
            row=17, column=0, sticky="w")
        ttk.Label(panel, text="丢失等待(秒)").grid(row=17, column=1, sticky="e")
        ttk.Spinbox(panel, from_=1, to=15, increment=0.5,
                    textvariable=self.player_search_delay, width=7).grid(
                        row=17, column=2, sticky="w", padx=5)
        ttk.Label(panel, text="搜索范围 左/右/上/下(px)").grid(row=18, column=0, sticky="w")
        for col, variable in enumerate(
                (self.search_left, self.search_right, self.search_up, self.search_down), start=1):
            ttk.Spinbox(panel, from_=0, to=2000, increment=10,
                        textvariable=variable, width=6).grid(row=18, column=col, sticky="w", padx=2)
        ttk.Label(panel, text="默认 470 / 470 / 300 / 240").grid(row=18, column=5, sticky="w")
        ttk.Label(panel, text="攻击范围 左/右/上/下(px)").grid(row=19, column=0, sticky="w")
        for col, variable in enumerate(
                (self.attack_left, self.attack_right, self.attack_up, self.attack_down), start=1):
            ttk.Spinbox(panel, from_=0, to=2000, increment=10,
                        textvariable=variable, width=6).grid(row=19, column=col, sticky="w", padx=2)
        ttk.Label(panel, text="只有框内目标触发攻击").grid(row=19, column=5, sticky="w")
        ttk.Label(panel, text="左右攻击框中线外移(px)").grid(row=20, column=0, sticky="w")
        ttk.Spinbox(panel, from_=0, to=1000, increment=5,
                    textvariable=self.attack_center_offset, width=6).grid(
                        row=20, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="从人物中线向左右留出间距；默认 0",
                  foreground="#666666").grid(row=20, column=2, columnspan=4, sticky="w")
        ttk.Label(panel, text="攻击框外扩发现(px)").grid(row=21, column=0, sticky="w")
        ttk.Spinbox(panel, from_=0, to=2000, increment=10,
                    textvariable=self.discovery_expand, width=6).grid(
                        row=21, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="仅按攻击框逐边外扩；仅发现并靠近，不攻击",
                  foreground="#666666").grid(row=21, column=2, columnspan=4, sticky="w")
        ttk.Label(panel, text="最小攻击重叠面积(px²)").grid(row=22, column=0, sticky="w")
        ttk.Spinbox(panel, from_=1, to=10000, increment=100,
                    textvariable=self.attack_overlap_min, width=7).grid(
                        row=22, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="参考 monster_detect：目标框与攻击框需有足够交叠才攻击",
                  foreground="#666666").grid(row=22, column=2, columnspan=4, sticky="w")
        ttk.Label(panel, text="攻击模式").grid(row=23, column=0, sticky="w")
        ttk.Combobox(panel, textvariable=self.attack_style, state="readonly", width=31,
                     values=("通用（按数量选择）", "群攻持续（无怪延迟松开）")).grid(
                         row=23, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="通用模式：攻击框内怪物达到阈值用群攻，否则用单体；持续模式：有怪按住群攻键。",
                  foreground="#666666").grid(row=23, column=2, columnspan=4, sticky="w")
        ttk.Label(panel, text="群攻人数阈值(至少)").grid(row=24, column=0, sticky="w")
        ttk.Spinbox(panel, from_=1, to=20, increment=1,
                    textvariable=self.attack_mob_threshold, width=6).grid(
                        row=24, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="攻击间隔范围(秒)").grid(row=24, column=2, sticky="e")
        ttk.Spinbox(panel, from_=0.1, to=10, increment=0.05,
                    textvariable=self.attack_interval_min, width=6).grid(
                        row=24, column=3, sticky="w", padx=2)
        ttk.Label(panel, text="至").grid(row=24, column=4, sticky="e")
        ttk.Spinbox(panel, from_=0.1, to=10, increment=0.05,
                    textvariable=self.attack_interval_max, width=6).grid(
                        row=24, column=5, sticky="w", padx=2)
        ttk.Label(panel, text="群攻松开延迟范围(秒)").grid(row=25, column=0, sticky="w")
        ttk.Spinbox(panel, from_=0, to=5, increment=0.05,
                    textvariable=self.aoe_release_min, width=6).grid(
                        row=25, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="至").grid(row=25, column=2, sticky="e")
        ttk.Spinbox(panel, from_=0, to=5, increment=0.05,
                    textvariable=self.aoe_release_max, width=6).grid(
                        row=25, column=3, sticky="w", padx=2)
        ttk.Label(panel, text="最后一只怪离开攻击框后，持续按住群攻键到延迟结束；默认 0.5 秒。",
                  foreground="#666666").grid(row=25, column=4, columnspan=2, sticky="w")
        ttk.Label(panel, text="定位锚点Y偏移(px)").grid(row=26, column=0, sticky="w")
        ttk.Spinbox(panel, from_=-50, to=50, increment=1,
                    textvariable=self.anchor_dy, width=6).grid(
                        row=26, column=1, sticky="w", padx=2)
        ttk.Label(panel, text="锁定点=名牌顶-3+此偏移；1366×768 实测默认 10；运行时生效。",
                  foreground="#666666").grid(row=26, column=2, columnspan=4, sticky="w")
        panel.columnconfigure(1, weight=1)
        preview_tab = ttk.Frame(self.notebook, padding=8)
        self.preview = ttk.Label(preview_tab, anchor="center", text="Detection preview")
        self.preview.pack(fill="both", expand=True)
        # Mirror the running status here so lock quality stays visible while
        # watching the feed (nameplate/hat scores, source, panorama coords).
        ttk.Label(preview_tab, textvariable=self.status, wraplength=900).pack(anchor="w", pady=(6, 2))
        ttk.Label(preview_tab, text="预览框：绿=搜索区，红=攻击区，黄=远处发现区；蓝=小地图，青=角色点；白十字=小地图投影的角色参考位置（应与角色脚重合，白线=参考与锁定差距）。攻击范围外只靠近不攻击。自动动作默认关闭，Esc 急停。", foreground="#8a3b12", wraplength=900).pack(anchor="w", pady=(2, 0))
        self.notebook.add(panel, text="设置")
        self.notebook.add(preview_tab, text="识别画面")

    def browse(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("YOLO weights", "*.pt"), ("All files", "*.*")])
        if path:
            self.model_path.set(path)

    def _sync_live_patrol_edge_margin(self, *_args) -> None:
        try:
            self._patrol_edge_margin_live = max(0, min(500, int(self.patrol_edge_margin.get())))
        except (tk.TclError, ValueError):
            pass

    def _load_user_settings(self) -> dict:
        try:
            data = json.loads(self._settings_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _schedule_user_settings_save(self, *_args) -> None:
        if self._settings_save_after is not None:
            try:
                self.root.after_cancel(self._settings_save_after)
            except tk.TclError:
                pass
        try:
            self._settings_save_after = self.root.after(400, self._save_user_settings)
        except tk.TclError:
            self._settings_save_after = None

    def _save_user_settings(self) -> None:
        self._settings_save_after = None
        try:
            self._settings_path.parent.mkdir(parents=True, exist_ok=True)
            self._settings_path.write_text(
                json.dumps({"window_title": self.window_title.get().strip()},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # A read-only profile should not prevent capture or recognition.
            pass

    def _stabilize_map_point(self, point: tuple[int, int] | None, source: str,
                             now: float) -> tuple[tuple[int, int] | None, str]:
        """Smooth small registration jitter and reject isolated map-coordinate jumps."""
        if point is None:
            if (self._map_point_last_at is not None
                    and now - self._map_point_last_at > 1.2):
                self._map_point_state = None
                self._map_point_source = None
                self._map_point_outlier = None
                self._map_point_outlier_count = 0
            return None, "lost"

        candidate = (float(point[0]), float(point[1]))
        if (self._map_point_state is None or self._map_point_last_at is None
                or now - self._map_point_last_at > 1.2):
            self._map_point_state = candidate
            self._map_point_last_at = now
            self._map_point_source = source
            self._map_point_outlier = None
            self._map_point_outlier_count = 0
            return point, "init"

        old_x, old_y = self._map_point_state
        elapsed = max(0.02, now - self._map_point_last_at)
        distance = float(np.hypot(candidate[0] - old_x, candidate[1] - old_y))
        # The threshold allows fast jump motion but rejects a one-frame affine
        # registration mismatch. Repeated, consistent observations can still
        # establish a genuine platform/camera transition.
        max_step = max(55.0, 650.0 * elapsed)
        if distance > max_step:
            if (self._map_point_outlier is not None
                    and np.hypot(candidate[0] - self._map_point_outlier[0],
                                 candidate[1] - self._map_point_outlier[1]) <= 45.0):
                self._map_point_outlier_count += 1
            else:
                self._map_point_outlier = candidate
                self._map_point_outlier_count = 1
            if self._map_point_outlier_count < 2:
                self._map_point_last_at = now
                return (int(round(old_x)), int(round(old_y))), "jump_rejected"
            self._map_point_state = candidate
            self._map_point_last_at = now
            self._map_point_source = source
            self._map_point_outlier = None
            self._map_point_outlier_count = 0
            return point, "jump_confirmed"

        alpha = 0.55 if source == self._map_point_source else 0.7
        filtered = (old_x + alpha * (candidate[0] - old_x),
                    old_y + alpha * (candidate[1] - old_y))
        self._map_point_state = filtered
        self._map_point_last_at = now
        self._map_point_source = source
        self._map_point_outlier = None
        self._map_point_outlier_count = 0
        return (int(round(filtered[0])), int(round(filtered[1]))), "smooth"

    def _sync_live_anchor_dy(self, *_args) -> None:
        try:
            self._anchor_dy_live = max(-50, min(50, int(self.anchor_dy.get())))
        except (tk.TclError, ValueError):
            pass

    def _sync_live_patrol_turn_pause(self, *_args) -> None:
        try:
            self._patrol_turn_pause_min_live = max(
                0.0, min(3.0, float(self.patrol_turn_pause_min.get()))
            )
            self._patrol_turn_pause_max_live = max(
                0.0, min(3.0, float(self.patrol_turn_pause_max.get()))
            )
        except (tk.TclError, ValueError):
            pass

    def _sample_patrol_turn_pause(self) -> float:
        low = min(self._patrol_turn_pause_min_live, self._patrol_turn_pause_max_live)
        high = max(self._patrol_turn_pause_min_live, self._patrol_turn_pause_max_live)
        return random.uniform(low, high)

    @staticmethod
    def _sample_range(low: float, high: float) -> float:
        return random.uniform(min(low, high), max(low, high))

    def _combat_action_keys(self, attackable_count: int, now: float) -> set[str]:
        """Return attack keys using cooldown pulses or a true held-key state."""
        style = self._attack_style_live
        if style != self._attack_style_state:
            self._attack_style_state = style
            self._attack_next_at = 0.0
            self._attack_pulse_until = 0.0
            self._attack_pulse_key = None
            self._aoe_hold_active = False
            self._aoe_release_at = None

        if style == "群攻持续（无怪延迟松开）":
            self._attack_pulse_until = 0.0
            self._attack_pulse_key = None
            if attackable_count > 0:
                self._aoe_hold_active = True
                self._aoe_release_at = None
                return {self.aoe_attack_key_value}
            if not self._aoe_hold_active:
                return set()
            if self._aoe_release_at is None:
                self._aoe_release_at = now + self._sample_range(
                    self._aoe_release_min_live, self._aoe_release_max_live
                )
            if now < self._aoe_release_at:
                return {self.aoe_attack_key_value}
            self._aoe_hold_active = False
            self._aoe_release_at = None
            return set()

        self._aoe_hold_active = False
        self._aoe_release_at = None
        if self._attack_pulse_key and now < self._attack_pulse_until:
            return {self._attack_pulse_key}
        self._attack_pulse_key = None
        if attackable_count <= 0 or now < self._attack_next_at:
            return set()

        key = (self.aoe_attack_key_value
               if attackable_count >= self._attack_mob_threshold_live
               else self.action_key_value)
        self._attack_pulse_key = key
        self._attack_pulse_until = now + 0.08
        self._attack_next_at = now + self._sample_range(
            self._attack_interval_min_live, self._attack_interval_max_live
        )
        return {key}

    def _reset_combat_action(self) -> None:
        self._attack_next_at = 0.0
        self._attack_pulse_until = 0.0
        self._attack_pulse_key = None
        self._aoe_hold_active = False
        self._aoe_release_at = None

    def _pause_action_output(self, controller: KeyboardController, release_all: bool = False,
                             hit_detector: HitReactionDetector | None = None) -> None:
        """Stop physical output and discard transient automation state."""
        self._reset_combat_action()
        if self.foothold_route is not None:
            self.foothold_route.reset_execution()
        if hit_detector is not None:
            hit_detector.reset()
        if release_all:
            controller.release_all()
        else:
            controller.update(set())

    def _sync_live_no_monster_settings(self, *_args) -> None:
        try:
            self._no_monster_trigger_live = max(0.0, min(120.0, float(self.no_monster_trigger.get())))
            self._no_monster_pause_live = max(0.0, min(120.0, float(self.no_monster_pause.get())))
        except (tk.TclError, ValueError):
            pass

    def _sync_live_hit_settings(self, *_args) -> None:
        self._counterattack_enabled_live = bool(self.counterattack_enabled.get())
        self._search_when_player_lost_live = bool(self.search_when_player_lost.get())
        try:
            self._player_search_delay_live = max(1.0, min(15.0, float(self.player_search_delay.get())))
        except (tk.TclError, ValueError):
            pass

    def _sync_live_attack_settings(self, *_args) -> None:
        self._attack_style_live = self.attack_style.get()
        try:
            self._attack_mob_threshold_live = max(1, min(20, int(self.attack_mob_threshold.get())))
            self._attack_interval_min_live = max(0.1, min(10.0, float(self.attack_interval_min.get())))
            self._attack_interval_max_live = max(0.1, min(10.0, float(self.attack_interval_max.get())))
            self._aoe_release_min_live = max(0.0, min(5.0, float(self.aoe_release_min.get())))
            self._aoe_release_max_live = max(0.0, min(5.0, float(self.aoe_release_max.get())))
        except (tk.TclError, ValueError):
            pass

    def _sync_live_target_ranges(self, *_args) -> None:
        try:
            self._search_bounds_live = tuple(max(0, min(2000, int(var.get()))) for var in (
                self.search_left, self.search_right, self.search_up, self.search_down
            ))
            self._attack_bounds_live = tuple(max(0, min(2000, int(var.get()))) for var in (
                self.attack_left, self.attack_right, self.attack_up, self.attack_down
            ))
            self._attack_center_offset_live = max(0, min(1000, int(self.attack_center_offset.get())))
            self._discovery_expand_live = max(0, min(2000, int(self.discovery_expand.get())))
            self._attack_overlap_min_live = max(1, min(10000, int(self.attack_overlap_min.get())))
        except (tk.TclError, ValueError):
            pass

    def browse_player_templates(self) -> None:
        path = filedialog.askdirectory(initialdir=str(Path(__file__).resolve().parent.parent / "nametag"))
        if path:
            self.player_template_dir.set(path)

    def browse_map_calibration(self) -> None:
        path = filedialog.askopenfilename(
            initialdir=str(Path(__file__).resolve().parent / "maps"),
            filetypes=[("Map calibration", "calibration.json"), ("JSON files", "*.json")],
        )
        if path:
            self.map_calibration_path.set(path)

    def open_map_preview(self) -> None:
        if self.map_transform is None or self.map_background is None:
            messagebox.showinfo("全景定位", "先启动识别预览并加载地图校准文件。")
            return
        if self.map_preview_window is not None and self.map_preview_window.winfo_exists():
            self.map_preview_window.lift()
            self._update_map_preview(self.last_map_coords, self.last_map_monsters)
            return
        window = tk.Toplevel(self.root)
        window.title("全景地图定位与路线预览（点击目标平台）")
        window.geometry("1050x700")
        window.protocol("WM_DELETE_WINDOW", self.close_map_preview)
        self.map_preview_window = window
        self.map_preview_label = ttk.Label(window, anchor="center")
        self.map_preview_label.pack(fill="both", expand=True, padx=8, pady=8)
        self.map_preview_label.bind("<Button-1>", self._map_preview_click)
        controls = ttk.Frame(window)
        controls.pack(fill="x", padx=8, pady=(0, 8))
        self.map_preview_status = ttk.Label(
            controls, text=self.map_preview_route_status, wraplength=850,
            justify="left", anchor="w"
        )
        self.map_preview_status.pack(side="left", fill="x", expand=True)
        ttk.Button(controls, text="清除路线", command=self._clear_map_preview_route).pack(side="right")
        self._update_map_preview(self.last_map_coords, self.last_map_monsters)

    def close_map_preview(self) -> None:
        if self.map_preview_window is not None and self.map_preview_window.winfo_exists():
            self.map_preview_window.destroy()
        self.map_preview_window = None
        self.map_preview_label = None
        self.map_preview_photo = None
        self.map_preview_status = None

    def _clear_map_preview_route(self) -> None:
        self.map_preview_route = None
        self.map_preview_target = None
        self.map_preview_route_status = "路线已清除。点击全景图上的平台重新规划。"
        if self.map_preview_status is not None:
            self.map_preview_status.configure(text=self.map_preview_route_status)
        self._update_map_preview(self.last_map_coords, self.last_map_monsters)

    def _map_preview_click(self, event) -> None:
        if self.foothold_route is None or self.last_map_coords is None:
            self.map_preview_route_status = "请先启动识别并确认已经找到角色位置。"
        else:
            rendered_w, rendered_h = self.map_rendered_size
            label_w, label_h = self.map_preview_label.winfo_width(), self.map_preview_label.winfo_height()
            offset_x, offset_y = (label_w - rendered_w) / 2, (label_h - rendered_h) / 2
            px, py = event.x - offset_x, event.y - offset_y
            if rendered_w <= 0 or rendered_h <= 0 or not (0 <= px < rendered_w and 0 <= py < rendered_h):
                return
            width, height = self.map_transform.image_size
            target = (px * width / rendered_w, py * height / rendered_h)
            self.map_preview_target = target
            self._plan_map_preview_route(self.last_map_coords, target)
        if self.map_preview_status is not None:
            self.map_preview_status.configure(text=self.map_preview_route_status)
        self._update_map_preview(self.last_map_coords, self.last_map_monsters)

    def _plan_map_preview_route(self, start: tuple[int, int], target: tuple[float, float]) -> None:
        if self.foothold_route is None:
            return
        path, start_point, goal_point, start_error, goal_error = self.foothold_route.plan(start, target)
        self.map_preview_route = None
        if start_error > 75:
            self.map_preview_route_status = f"角色点离最近平台 {start_error:.0f}px；暂不生成路线，请先检查定位。"
        elif goal_error > 65:
            self.map_preview_route_status = f"点击位置离平台 {goal_error:.0f}px；请点在平台表面。"
        elif not path:
            self.map_preview_route_status = "当前平台与目标平台之间没有可预览路线。"
        else:
            self.map_preview_route = self.foothold_route.path_draw_data(path, start_point, goal_point)
            actions = [action for _key, action in path[1:]]
            counts = {name: actions.count(name) for name in
                      ("walk", "climb", "drop", "jump_left", "jump_right")}
            summary_parts = [f"步行{counts['walk']}段"] if counts["walk"] else []
            if counts["climb"]:
                summary_parts.append(f"爬绳{counts['climb']}段")
            if counts["drop"]:
                summary_parts.append(f"下落{counts['drop']}段")
            jump_count = counts["jump_left"] + counts["jump_right"]
            if jump_count:
                summary_parts.append(f"推测跳跃{jump_count}段")
            summary = "、".join(summary_parts)
            next_action = self.foothold_route.next_action_text(path)
            self.map_preview_route_status = (
                f"路线预览：{summary or '同一平台'}\n下一步：{next_action}。"
                "\n蓝虚线下落使用“下 + 跳跃”；直落底层为地图推测。橙虚线跳跃按地图几何推测。"
            )
        if self.map_preview_status is not None:
            self.map_preview_status.configure(text=self.map_preview_route_status)

    def _update_map_preview(self, point: tuple[int, int] | None,
                            monsters: list[tuple[int, int, str, float]] | None = None) -> None:
        if (self.map_preview_window is None or not self.map_preview_window.winfo_exists()
                or self.map_preview_label is None or self.map_background is None):
            return
        canvas = Image.new("RGBA", self.map_background.size, (35, 45, 60, 255))
        canvas.alpha_composite(self.map_background)
        draw = ImageDraw.Draw(canvas)
        if self.foothold_route is not None:
            for foothold in self.foothold_route.footholds.values():
                draw.line((foothold.image_x1, foothold.image_y1,
                           foothold.image_x2, foothold.image_y2),
                          fill=(70, 255, 105, 210), width=3)
            for rope in self.foothold_route.ropes:
                image = rope.get("image", {})
                if not all(key in image for key in ("x", "y1", "y2")):
                    continue
                x, y1, y2 = int(image["x"]), int(image["y1"]), int(image["y2"])
                draw.line((x, y1, x, y2), fill=(255, 35, 220, 255), width=6)
                for y in (y1, y2):
                    draw.ellipse((x - 5, y - 5, x + 5, y + 5),
                                 fill=(255, 235, 40, 255), outline=(20, 20, 20, 255), width=2)
                draw.text((x + 7, min(y1, y2)), f"R{rope['id']}",
                          fill=(255, 255, 255, 255), stroke_width=2,
                          stroke_fill=(20, 20, 20, 255))
        if self.map_preview_route:
            for x1, y1, x2, y2 in self.map_preview_route["surfaces"]:
                draw.line((x1, y1, x2, y2), fill=(0, 235, 255, 255), width=7)
            for transition in self.map_preview_route["transitions"]:
                points = transition["points"]
                action = transition["action"]
                color = ({"climb": (220, 90, 255, 255),
                          "drop": (70, 160, 255, 255),
                          "jump_left": (255, 175, 20, 255),
                          "jump_right": (255, 175, 20, 255)}
                         .get(action, (255, 255, 255, 255)))
                if action == "drop" and len(points) >= 2:
                    (x1, y1), (x2, y2) = points[0], points[-1]
                    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
                    # White halo plus saturated blue dash makes drops readable on
                    # both the dark panorama background and bright terrain.
                    for dash_start in range(0, int(length), 24):
                        dash_end = min(dash_start + 16, int(length))
                        p1 = (x1 + (x2 - x1) * dash_start / length,
                              y1 + (y2 - y1) * dash_start / length)
                        p2 = (x1 + (x2 - x1) * dash_end / length,
                              y1 + (y2 - y1) * dash_end / length)
                        draw.line((*p1, *p2), fill=(255, 255, 255, 255), width=14)
                        draw.line((*p1, *p2), fill=(20, 105, 255, 255), width=9)
                    for px, py in ((x1, y1), (x2, y2)):
                        draw.ellipse((px - 7, py - 7, px + 7, py + 7),
                                     fill=(20, 105, 255, 255),
                                     outline=(255, 255, 255, 255), width=3)
                    label_x, label_y = (x1 + x2) / 2, (y1 + y2) / 2
                    draw.text((label_x + 8, label_y), "下+跳",
                              fill=(255, 255, 255, 255), stroke_width=3,
                              stroke_fill=(0, 35, 110, 255))
                elif action.startswith("jump_") and len(points) >= 2:
                    (x1, y1), (x2, y2) = points[0], points[-1]
                    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
                    for dash_start in range(0, int(length), 22):
                        dash_end = min(dash_start + 11, int(length))
                        p1 = (x1 + (x2 - x1) * dash_start / length,
                              y1 + (y2 - y1) * dash_start / length)
                        p2 = (x1 + (x2 - x1) * dash_end / length,
                              y1 + (y2 - y1) * dash_end / length)
                        draw.line((*p1, *p2), fill=color, width=7)
                elif len(points) >= 2:
                    if action == "climb":
                        draw.line(points, fill=(255, 255, 255, 255), width=11)
                        draw.line(points, fill=color, width=6)
                    else:
                        draw.line(points, fill=color, width=7)
            sx, sy = self.map_preview_route["start"]
            gx, gy = self.map_preview_route["goal"]
            draw.ellipse((sx - 10, sy - 10, sx + 10, sy + 10), fill=(20, 240, 255, 255))
            draw.ellipse((gx - 10, gy - 10, gx + 10, gy + 10), fill=(255, 190, 20, 255))
        if point is not None:
            x, y = point
            radius = 22
            draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                         outline=(0, 255, 255, 255), width=7)
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 40, 190, 255))
            draw.line((x - 32, y, x + 32, y), fill=(0, 255, 255, 220), width=3)
            draw.line((x, y - 32, x, y + 32), fill=(0, 255, 255, 220), width=3)
            draw.text((x + 28, y - 20), f"Player ({x}, {y})", fill=(255, 255, 255, 255),
                      stroke_width=2, stroke_fill=(0, 0, 0, 255))
        if monsters:
            for x, y, label, confidence in monsters:
                radius = 13
                draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                             outline=(255, 90, 30, 255), width=5)
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 90, 30, 255))
                draw.text((x + 15, y - 12), f"{label} {confidence:.2f}",
                          fill=(255, 255, 255, 255), stroke_width=2,
                          stroke_fill=(0, 0, 0, 255))
        rendered = canvas.convert("RGB")
        rendered.thumbnail((1020, 650), Image.Resampling.LANCZOS)
        self.map_rendered_size = rendered.size
        self.map_preview_photo = ImageTk.PhotoImage(rendered)
        self.map_preview_label.configure(image=self.map_preview_photo)

    @staticmethod
    def _client_region(window) -> dict[str, int]:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        rect = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        hwnd = wintypes.HWND(window._hWnd)
        user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        user32.GetClientRect.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
        user32.ClientToScreen.restype = wintypes.BOOL
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"left": int(origin.x), "top": int(origin.y),
                "width": int(rect.right - rect.left),
                "height": int(rect.bottom - rect.top)}

    @classmethod
    def _find_window_region(cls, title_part: str) -> tuple[dict[str, int], str]:
        import pygetwindow

        matches = [window for window in pygetwindow.getWindowsWithTitle(title_part)
                   if window.width >= 100 and window.height >= 100 and not window.isMinimized]
        if not matches:
            raise LookupError(f"没有找到标题包含“{title_part}”的可见窗口。请确认游戏已打开，并检查标题关键词。")
        # If several windows match, prefer the largest visible game window.
        window = max(matches, key=lambda item: item.width * item.height)
        region = cls._client_region(window)
        if region["width"] < 100 or region["height"] < 100:
            raise LookupError("找到窗口，但它的客户区太小；请确认游戏窗口没有最小化。")
        return region, window.title

    def read_window_region(self) -> None:
        title_part = self.window_title.get().strip()
        if not title_part:
            messagebox.showinfo("窗口标题", "请输入游戏窗口标题中的一段文字。")
            return
        try:
            region, matched_title = self._find_window_region(title_part)
        except Exception as exc:
            messagebox.showerror("读取窗口失败", str(exc))
            return
        self._set_region_fields(region)
        self.status.set(f"已匹配窗口：{matched_title}")

    def _set_region_fields(self, region: dict[str, int]) -> None:
        self.x.set(str(region["left"]))
        self.y.set(str(region["top"]))
        self.width.set(str(region["width"]))
        self.height.set(str(region["height"]))

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        selected_mode = self.action_mode.get()
        if selected_mode != "关闭" and not self._is_process_elevated():
            messagebox.showerror(
                "需要管理员权限",
                "Interception 输入需要管理员权限。请关闭当前窗口后，用 prototype\\launch_admin.bat 启动。",
            )
            return
        path = Path(self.model_path.get())
        if not path.is_file():
            messagebox.showerror("Model required", "Choose an existing YOLO .pt model first.")
            return
        window_title = self.window_title.get().strip()
        if window_title:
            try:
                region, matched_title = self._find_window_region(window_title)
                self._set_region_fields(region)
                self.status.set(f"已匹配窗口：{matched_title}")
            except Exception as exc:
                messagebox.showerror("读取窗口失败", str(exc))
                return
        else:
            try:
                region = {"left": int(self.x.get()), "top": int(self.y.get()), "width": int(self.width.get()), "height": int(self.height.get())}
                if region["width"] <= 0 or region["height"] <= 0:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Invalid region", "Capture coordinates and dimensions must be valid integers; dimensions must be positive.")
                return
        template_dir = Path(self.player_template_dir.get().strip())
        if (not template_dir.is_dir() or not list(template_dir.glob("nameplate*.png"))
                or not (template_dir / "hat_left.png").is_file()
                or not (template_dir / "hat_right.png").is_file()):
            messagebox.showerror("角色模板不完整", "请选择一个同时包含 nameplate*.png、hat_left.png 和 hat_right.png 的角色目录。")
            return
        try:
            minimap_region = tuple(int(var.get()) for var in
                                   (self.minimap_x, self.minimap_y, self.minimap_width, self.minimap_height))
            mx, my, mw, mh = minimap_region
            if self.minimap_enabled.get() and not self.minimap_auto.get() and (mx < 0 or my < 0 or mw <= 0 or mh <= 0
                                                or mx + mw > region["width"] or my + mh > region["height"]):
                raise ValueError
        except ValueError:
            messagebox.showerror("小地图区域无效", "请输入采集画面内有效的小地图 X、Y、宽、高。")
            return
        self.region = region
        self.minimap_region = minimap_region
        self.minimap_enabled_value = bool(self.minimap_enabled.get())
        self.minimap_auto_value = bool(self.minimap_auto.get())
        calibration_path = Path(self.map_calibration_path.get().strip())
        try:
            self.map_transform = (MinimapMapTransform.load(calibration_path)
                                 if calibration_path.is_file() else None)
            if self.map_transform:
                if not self.map_transform.image_path.is_file():
                    raise FileNotFoundError(f"找不到全景图：{self.map_transform.image_path}")
                self.map_background = Image.open(self.map_transform.image_path).convert("RGBA")
                if self.map_background.size != self.map_transform.image_size:
                    raise ValueError("全景图尺寸与校准文件记录不一致。")
                foothold_path = calibration_path.parent / "footholds.json"
                self.foothold_route = (FootholdRoute.load(foothold_path)
                                       if foothold_path.is_file() else None)
                if self.foothold_route and self.foothold_route.image_size != self.map_transform.image_size:
                    raise ValueError("平台数据尺寸与全景图校准尺寸不一致。")
                self.map_preview_route = None
                self.map_preview_target = None
        except Exception as exc:
            messagebox.showerror("全景图校准文件无效", str(exc))
            return
        selected_mode = self.action_mode.get()
        self.action_enabled = selected_mode == "自动追击攻击"
        self.route_action_enabled = selected_mode == "路线模式"
        self.platform_patrol_enabled = selected_mode == "平台巡逻打怪"
        self.action_key_value = normalize_key(self.attack_key.get())
        self.aoe_attack_key_value = normalize_key(self.aoe_attack_key.get())
        self.attack_style_value = self.attack_style.get()
        self.jump_key_value = normalize_key(self.jump_key.get())
        self.patrol_radius_value = int(self.patrol_radius.get())
        self.force_return_to_center_value = bool(self.force_return_to_center.get())
        try:
            self.search_bounds_value = tuple(int(var.get()) for var in (
                self.search_left, self.search_right, self.search_up, self.search_down
            ))
            self.attack_bounds_value = tuple(int(var.get()) for var in (
                self.attack_left, self.attack_right, self.attack_up, self.attack_down
            ))
            self.attack_center_offset_value = int(self.attack_center_offset.get())
            self.discovery_expand_value = max(0, int(self.discovery_expand.get()))
            self.attack_overlap_min_value = int(self.attack_overlap_min.get())
            self.attack_mob_threshold_value = int(self.attack_mob_threshold.get())
            self.attack_interval_min_value = float(self.attack_interval_min.get())
            self.attack_interval_max_value = float(self.attack_interval_max.get())
            self.aoe_release_min_value = float(self.aoe_release_min.get())
            self.aoe_release_max_value = float(self.aoe_release_max.get())
            if (any(value < 0 or value > 2000
                    for value in (*self.search_bounds_value, *self.attack_bounds_value,
                                  self.discovery_expand_value))
                    or not 0 <= self.attack_center_offset_value <= 1000
                    or not 1 <= self.attack_overlap_min_value <= 10000
                    or not 1 <= self.attack_mob_threshold_value <= 20
                    or not 0.1 <= self.attack_interval_min_value <= 10
                    or not 0.1 <= self.attack_interval_max_value <= 10
                    or not 0 <= self.aoe_release_min_value <= 5
                    or not 0 <= self.aoe_release_max_value <= 5):
                raise ValueError
        except (tk.TclError, ValueError):
            messagebox.showerror("攻击/搜索设置", "请检查范围、阈值和时间参数是否在允许区间内。")
            return
        self._sync_live_target_ranges()
        self._sync_live_attack_settings()
        self._reset_combat_action()
        if (self.action_enabled or self.platform_patrol_enabled) and (
                not self.action_key_value or len(self.action_key_value) > 12
                or not self.aoe_attack_key_value or len(self.aoe_attack_key_value) > 12
                or self.action_key_value == self.aoe_attack_key_value):
            messagebox.showerror("按键设置", "请输入不同且有效的单体攻击键与群攻键名称。")
            return
        if selected_mode != "关闭" and not window_title:
            messagebox.showerror("行动模式", "为避免按键发到其他程序，请填写游戏窗口标题后再启用自动模式。")
            return
        if self.route_action_enabled or self.platform_patrol_enabled:
            if not self.map_transform or not self.foothold_route or not self.minimap_enabled_value:
                messagebox.showerror("行动模式", "路线和平台巡逻模式都需要有效的全景校准、平台数据和小地图角色定位。")
                return
        if self.route_action_enabled:
            if not self.jump_key_value or len(self.jump_key_value) > 12:
                messagebox.showerror("跳跃键设置", "请输入有效的跳跃键名称，例如 alt、space 或 x。")
                return
        self.stop_event.clear()
        self.status.set("Loading model…")
        self.start_button.configure(state="disabled")
        self.window_title_value = window_title
        self.worker = threading.Thread(target=self._capture_loop, args=(str(path), str(template_dir), window_title), daemon=True)
        self.worker.start()
        # Show the live feed page as soon as detection starts.
        if getattr(self, "notebook", None) is not None:
            try:
                self.notebook.select(1)
            except tk.TclError:
                pass

    def _capture_loop(self, model_path: str, template_dir: str, window_title: str = "") -> None:
        controller = KeyboardController()
        diary = RunDiary("route" if self.route_action_enabled else "run")
        self._diary = diary
        self.root.after(0, self.status.set, f"诊断日记：{diary.path}")
        diary.log("会话开始", window=window_title or "(全屏)",
                  mode=("route" if self.route_action_enabled else
                        "patrol" if self.platform_patrol_enabled else "preview"),
                  jump_key=self.jump_key_value)
        try:
            model = YOLO(model_path)
            # Match the CPU-only behavior of 护肝宝; do not auto-select CUDA.
            model.to("cpu")
            # Either cue can locate the player when the other is occluded.
            player_locator = NameplateHatLocator(template_dir)
            minimap_locator = MinimapDotLocator()
            minimap_region_detector = MinimapRegionDetector()
            # The calibration affine maps minimap-LOCAL pixels to panorama
            # pixels, amplified ~16x. Local coordinates must always be measured
            # against one locked reference frame; re-deriving the frame per
            # frame from the auto-detector shifts/clamps the projection.
            self._minimap_ref_region: tuple[int, int, int, int] | None = None
            panorama_registrar = (PanoramaRegistrar(self.map_transform.image_path)
                                  if self.map_transform else None)
            with mss.mss() as sct:
                next_window_refresh = 0.0
                waiting_for_window = False
                patrol_origin = None
                patrol_anchor: tuple[float, float] | None = None
                patrol_left = patrol_right = None
                patrol_direction = 1
                patrol_recovery_candidate = None
                patrol_recovery_frames = 0
                patrol_turn_pause_until = 0.0
                no_monster_since: float | None = None
                no_monster_wait_until = 0.0
                player_lost_since: float | None = None
                retaliation_direction: str | None = None
                retaliation_until = 0.0
                hit_detector = HitReactionDetector()
                manual_takeover_active = False
                self._map_point_state = None
                self._map_point_last_at = None
                self._map_point_source = None
                self._map_point_outlier = None
                self._map_point_outlier_count = 0
                while not self.stop_event.is_set():
                    now = time.monotonic()
                    if window_title and now >= next_window_refresh:
                        try:
                            self.region, _matched_title = self._find_window_region(window_title)
                            next_window_refresh = now + 0.5
                            waiting_for_window = False
                        except LookupError:
                            self._pause_action_output(
                                controller, release_all=True, hit_detector=hit_detector
                            )
                            retaliation_direction = None
                            retaliation_until = 0.0
                            if not waiting_for_window:
                                diary.log("游戏窗口丢失，等待恢复")
                                self.root.after(0, self.status.set, "等待游戏窗口恢复或出现…")
                            waiting_for_window = True
                            next_window_refresh = now + 0.5
                            self.stop_event.wait(0.1)
                            continue
                    region = self.region.copy()
                    _t0 = time.perf_counter()
                    frame = cv2.cvtColor(np.asarray(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                    _t1 = time.perf_counter()
                    panorama_registration = (panorama_registrar.register(frame)
                                             if panorama_registrar else None)
                    _t2 = time.perf_counter()
                    result = model.predict(
                        frame, conf=float(self.confidence.get()), device="cpu", verbose=False
                    )[0]
                    _t3 = time.perf_counter()
                    active_minimap_region = self.minimap_region
                    minimap_auto_found = False
                    if self.minimap_enabled_value and self.minimap_auto_value:
                        detected_region = minimap_region_detector.detect(frame)
                        if detected_region:
                            active_minimap_region = detected_region
                            minimap_auto_found = True
                    _t4 = time.perf_counter()
                    if self._minimap_ref_region is None:
                        self._minimap_ref_region = active_minimap_region
                    else:
                        rx, ry, rw, rh = self._minimap_ref_region
                        ax, ay, aw, ah = active_minimap_region
                        if (abs(ax - rx) > 14 or abs(ay - ry) > 14
                                or abs(aw - rw) > 20 or abs(ah - rh) > 20):
                            # HUD layout genuinely changed (e.g. window moved):
                            # re-anchor instead of accumulating frame error.
                            self._minimap_ref_region = active_minimap_region
                    ref_x, ref_y = self._minimap_ref_region[:2]
                    minimap_dot = (minimap_locator.locate(frame, active_minimap_region)
                                   if self.minimap_enabled_value else None)
                    if (minimap_dot is not None
                            and not minimap_dot_in_reference_frame(
                                minimap_dot.x, minimap_dot.y,
                                self._minimap_ref_region)):
                        # Dot outside the reference frame: it was found in a
                        # different panel/region and would clamp to a
                        # panorama corner. Discard instead of trusting it.
                        minimap_dot = None
                    player_hint = None
                    if minimap_dot is not None:
                        player_hint = player_screen_hint(
                            self.map_transform, panorama_registration,
                            minimap_dot.x, minimap_dot.y, ref_x, ref_y,
                        )
                    if player_locator is not None:
                        player_locator.anchor_dy = self._anchor_dy_live
                    player = (player_locator.locate(frame, hint=player_hint)
                              if player_locator else None)
                    _t5 = time.perf_counter()
                    player_scene_map = None
                    if (player is not None and player.nameplate_box is not None
                            and panorama_registration is not None and self.map_transform):
                        scene_x, scene_y = PanoramaRegistrar.map_point(
                            panorama_registration, player.x, player.y
                        )
                        map_width, map_height = self.map_transform.image_size
                        if 0 <= scene_x < map_width and 0 <= scene_y < map_height:
                            player_scene_map = (int(round(scene_x)), int(round(scene_y)))
                    minimap_map = None
                    if minimap_dot is not None and self.map_transform is not None:
                        minimap_map = project_minimap_to_panorama(
                            self.map_transform,
                            (minimap_dot.x - ref_x, minimap_dot.y - ref_y),
                        )
                    source_disagreement = None
                    if player_scene_map is not None and minimap_map is not None:
                        source_disagreement = float(np.hypot(
                            player_scene_map[0] - minimap_map[0],
                            player_scene_map[1] - minimap_map[1],
                        ))
                    if (player_scene_map is not None and minimap_map is not None
                            and source_disagreement <= MAP_SOURCE_AGREEMENT_PX):
                        # The nameplate provides the sharper foot anchor, while
                        # the minimap independently validates its global map position.
                        raw_map_coords = player_scene_map
                        map_position_source = "nameplate_scene"
                    elif minimap_map is not None:
                        # A large disagreement means at least one localization
                        # transform/candidate is wrong. Prefer the minimap global
                        # measurement; retain both candidates in the diary for review.
                        raw_map_coords = minimap_map
                        map_position_source = (
                            "minimap_disagreement" if player_scene_map is not None
                            else "minimap"
                        )
                    elif player_scene_map is not None:
                        raw_map_coords = player_scene_map
                        map_position_source = "nameplate_scene_unchecked"
                    else:
                        raw_map_coords = None
                        map_position_source = "none"
                    map_coords, map_filter = self._stabilize_map_point(
                        raw_map_coords, map_position_source, now
                    )
                    display_map_coords = map_coords
                    display_snap_dy = 0
                    # The minimap marker is near the character center, while
                    # the panorama marker should sit on the foothold surface.
                    # Apply the reference's Y-only standing snap for display;
                    # keep route/control measurements and X untouched.
                    if map_coords is not None and self.foothold_route is not None:
                        foothold_key, _projection, surface_distance = (
                            self.foothold_route.nearest_foothold(*map_coords)
                        )
                        foothold = self.foothold_route.footholds[foothold_key]
                        left_x, right_x = sorted((foothold.image_x1, foothold.image_x2))
                        if (surface_distance <= 45.0
                                and left_x <= map_coords[0] <= right_x):
                            span_x = foothold.image_x2 - foothold.image_x1
                            ratio = ((map_coords[0] - foothold.image_x1) / span_x
                                     if abs(span_x) > 1e-6 else 0.0)
                            surface_y = foothold.image_y1 + ratio * (
                                foothold.image_y2 - foothold.image_y1
                            )
                            display_snap_dy = int(round(surface_y - map_coords[1]))
                            display_map_coords = (map_coords[0], int(round(surface_y)))
                    diary.log(
                        "frame",
                        cap_ms=round((_t1 - _t0) * 1000, 1),
                        reg_ms=round((_t2 - _t1) * 1000, 1),
                        reg_inliers=(int(panorama_registration[1])
                                     if panorama_registration is not None else 0),
                        yolo_ms=round((_t3 - _t2) * 1000, 1),
                        minimap_ms=round((_t4 - _t3) * 1000, 1),
                        player_ms=round((_t5 - _t4) * 1000, 1),
                        iter_ms=round((time.perf_counter() - _t0) * 1000, 1),
                        minimap_auto=int(minimap_auto_found),
                        minimap_region=",".join(map(str, active_minimap_region)),
                        dot=(f"{minimap_dot.x},{minimap_dot.y}" if minimap_dot else "lost"),
                        map=(f"{minimap_map[0]},{minimap_map[1]}"
                             if minimap_map else "none"),
                        minimap_map=(f"{minimap_map[0]},{minimap_map[1]}"
                                     if minimap_map else "none"),
                        player_scene_map=(f"{player_scene_map[0]},{player_scene_map[1]}"
                                          if player_scene_map else "none"),
                        source_disagreement_px=(round(source_disagreement, 1)
                                                if source_disagreement is not None else "none"),
                        player_map_raw=(f"{raw_map_coords[0]},{raw_map_coords[1]}"
                                        if raw_map_coords else "none"),
                        player_map=(f"{map_coords[0]},{map_coords[1]}"
                                    if map_coords else "none"),
                        player_map_display=(f"{display_map_coords[0]},{display_map_coords[1]}"
                                            if display_map_coords else "none"),
                        display_snap_dy=display_snap_dy,
                        map_filter=map_filter,
                        player_hint=(f"{player_hint[0]},{player_hint[1]}"
                                     if player_hint else "none"),
                        player=(f"{player.x},{player.y}" if player else "lost"),
                        hint_error_px=(round(float(np.hypot(
                            player.x - player_hint[0], player.y - player_hint[1])), 1)
                            if player and player_hint else "none"),
                        player_source=(player.source if player else "none"),
                        name_score=(round(player.nameplate_score, 3)
                                    if player and player.nameplate_score is not None else "none"),
                        hat_score=(round(player.hat_score, 3)
                                   if player and player.hat_score is not None else "none"),
                        map_position_source=map_position_source,
                    )
                    annotated = result.plot()
                    minimap_coords = None
                    map_monsters: list[tuple[int, int, str, float]] = []
                    if self.minimap_enabled_value:
                        mx, my, mw, mh = active_minimap_region
                        cv2.rectangle(annotated, (mx, my), (mx + mw, my + mh), (255, 255, 0), 1)
                        if minimap_dot:
                            cv2.rectangle(annotated, minimap_dot.box[:2], minimap_dot.box[2:], (255, 255, 0), 2)
                            cv2.circle(annotated, (minimap_dot.x, minimap_dot.y), 4, (255, 255, 0), -1)
                            minimap_coords = (minimap_dot.x - ref_x, minimap_dot.y - ref_y)
                    # Nameplate+hat identifies the player in the viewport. Its
                    # panorama projection is used only when the minimap agrees;
                    # the minimap remains the global-position fallback/truth.
                    has_auto_mode = (self.action_enabled or self.route_action_enabled
                                     or self.platform_patrol_enabled)
                    game_active = self._game_window_is_active() if has_auto_mode else False
                    hp_percent = read_hp_percent(frame)
                    hit_event = None
                    if self.platform_patrol_enabled and game_active:
                        nearest_monster_x = self._nearest_platform_monster_x(result, player)
                        nearby_monster_x = (
                            nearest_monster_x
                            if (player is not None and nearest_monster_x is not None
                                and abs(nearest_monster_x - player.x) <= 220)
                            else None
                        )
                        movement_direction = (
                            "right" if "right" in controller.held else
                            "left" if "left" in controller.held else None
                        )
                        hit_event = hit_detector.update(
                            hp_percent=hp_percent,
                            player_screen=(player.x, player.y) if player else None,
                            minimap_position=map_coords,
                            monster_screen_x=nearby_monster_x,
                            movement_direction=movement_direction,
                            now=now,
                        )
                        if hit_event and self._counterattack_enabled_live:
                            retaliation_direction = hit_event.direction
                            retaliation_until = now + 0.55
                    manual_takeover_active = bool(
                        game_active and self._manual_keyboard_input_active(controller.held)
                    )
                    if manual_takeover_active:
                        self._pause_action_output(
                            controller, release_all=True, hit_detector=hit_detector
                        )
                        retaliation_direction = None
                        retaliation_until = 0.0
                    if manual_takeover_active != self._manual_takeover_active:
                        self._manual_takeover_active = manual_takeover_active
                        message = ("真人按键接管中：已松开自动按键，松开键盘后恢复自动控制"
                                   if manual_takeover_active else "真人按键已松开：恢复自动控制")
                        self.root.after(0, self.status.set, message)
                    if manual_takeover_active:
                        pass
                    elif self.route_action_enabled and not self.stop_event.is_set():
                        if (map_coords is not None and self.map_preview_target is not None
                                and self.foothold_route and game_active):
                            route_keys, route_step = self.foothold_route.next_control_keys(
                                map_coords, self.map_preview_target, self.jump_key_value,
                                player_screen_xy=((player.x, player.y)
                                                  if player is not None else None),
                                screen_to_image=(panorama_registration[0]
                                                 if panorama_registration is not None else None),
                            )
                            self._last_route_step = route_step
                            if route_step == "align to rope" and route_keys:
                                controller.tap_key(
                                    next(iter(route_keys)),
                                    int(self.foothold_route.rope_align_pulse_sec * 1000),
                                )
                            else:
                                controller.update(route_keys)
                            route_edge = getattr(self.foothold_route, "_execution_edge", None)
                            route_context = {
                                "edge": "→".join(route_edge) if route_edge else "-",
                                "route_stage": getattr(self.foothold_route, "_execution_stage", None) or "-",
                                "edge_age_s": round(
                                    now - self.foothold_route._execution_edge_started_at, 2
                                ) if getattr(self.foothold_route, "_execution_edge_started_at", None)
                                is not None else None,
                            }
                            if route_step == "no route step":
                                route_context.update(self.foothold_route.last_route_debug)
                            rope_steps = {
                                "approach rope", "align to rope", "settle at rope",
                                "not at rope entrance", "jump toward rope", "grab rope", "climb up",
                                "climb down", "dismount rope", "jump cooldown",
                                "grab missed, re-approach", "rope mount failed",
                            }
                            if route_step in rope_steps:
                                route_context.update(self.foothold_route.last_climb_debug)
                            diary.log(
                                "route", step=route_step,
                                keys="+".join(sorted(route_keys)) or "-",
                                pos=f"{map_coords[0]:.0f},{map_coords[1]:.0f}",
                                target=f"{self.map_preview_target[0]:.0f},"
                                       f"{self.map_preview_target[1]:.0f}",
                                **route_context,
                            )
                            diary.note_rope_stage(route_step, annotated)
                        else:
                            if game_active:
                                diary.log("route paused",
                                          reason=("no position" if map_coords is None
                                                  else "no target" if self.map_preview_target is None
                                                  else "no route"))
                            self._pause_action_output(controller, hit_detector=hit_detector)
                    elif self.platform_patrol_enabled and not self.stop_event.is_set():
                        if (map_coords is not None and self.foothold_route
                                and game_active):
                            platform_id, safe_left, safe_right, snapped, platform_error = (
                                self.foothold_route.platform_patrol_geometry(
                                    map_coords[0], map_coords[1], self._patrol_edge_margin_live
                                )
                            )
                            if platform_error > 45:
                                self._pause_action_output(
                                    controller, hit_detector=hit_detector
                                )
                                retaliation_direction = None
                                retaliation_until = 0.0
                                patrol_recovery_candidate = None
                                patrol_recovery_frames = 0
                                player_lost_since = None
                                no_monster_since = None
                                no_monster_wait_until = 0.0
                            elif patrol_origin is None:
                                patrol_origin = platform_id
                                patrol_anchor = (float(snapped[0]), float(snapped[1]))
                                player_lost_since = None if player else now
                                patrol_left = max(safe_left, patrol_anchor[0] - self.patrol_radius_value)
                                patrol_right = min(safe_right, patrol_anchor[0] + self.patrol_radius_value)
                                patrol_direction = 1 if patrol_anchor[0] < (patrol_left + patrol_right) / 2 else -1
                                controller.update(set())
                            elif platform_id != patrol_origin:
                                self._reset_combat_action()
                                player_lost_since = None
                                no_monster_since = None
                                no_monster_wait_until = 0.0
                                if patrol_recovery_candidate == platform_id:
                                    patrol_recovery_frames += 1
                                else:
                                    patrol_recovery_candidate = platform_id
                                    patrol_recovery_frames = 1
                                if patrol_recovery_frames >= 3 and patrol_anchor is not None:
                                    recovery_keys, _step = self.foothold_route.next_control_keys(
                                        map_coords, patrol_anchor, self.jump_key_value,
                                        allowed_actions={"walk", "climb"},
                                        player_screen_xy=((player.x, player.y)
                                                          if player is not None else None),
                                        screen_to_image=(panorama_registration[0]
                                                         if panorama_registration is not None else None),
                                    )
                                    controller.update(recovery_keys)
                                else:
                                    controller.update(set())
                            else:
                                patrol_recovery_candidate = None
                                patrol_recovery_frames = 0
                                if patrol_anchor is not None:
                                    patrol_left = max(
                                        safe_left, patrol_anchor[0] - self.patrol_radius_value
                                    )
                                    patrol_right = min(
                                        safe_right, patrol_anchor[0] + self.patrol_radius_value
                                    )
                                current_x = float(map_coords[0])
                                patrol_center = (patrol_left + patrol_right) / 2
                                out_of_zone = current_x < patrol_left or current_x > patrol_right
                                if out_of_zone and self.force_return_to_center_value:
                                    # Returning to the patrol zone takes priority over attacks.
                                    self._reset_combat_action()
                                    no_monster_since = None
                                    no_monster_wait_until = 0.0
                                    patrol_direction = 1 if current_x < patrol_center else -1
                                    controller.update({"right" if patrol_direction > 0 else "left"})
                                elif (self._counterattack_enabled_live and retaliation_direction
                                      and now < retaliation_until):
                                    no_monster_since = None
                                    no_monster_wait_until = 0.0
                                    retaliation_target = self._select_monster_target(
                                        result, player, self._search_bounds_live,
                                        self._attack_bounds_live, self._attack_center_offset_live,
                                        self._discovery_expand_live,
                                        self._attack_overlap_min_live,
                                    ) if player is not None else None
                                    if retaliation_target and retaliation_target[2]:
                                        controller.update(self._combat_action_keys(
                                            retaliation_target[3], now
                                        ))
                                    elif retaliation_target:
                                        controller.update(self._combat_action_keys(0, now) |
                                                          {retaliation_direction})
                                    else:
                                        controller.update(self._combat_action_keys(0, now))
                                elif player is None:
                                    self._reset_combat_action()
                                    if player_lost_since is None:
                                        player_lost_since = now
                                    no_monster_since = None
                                    no_monster_wait_until = 0.0
                                    if (self._search_when_player_lost_live
                                            and now - player_lost_since >= self._player_search_delay_live):
                                        if current_x <= patrol_left + 8:
                                            patrol_direction = 1
                                        elif current_x >= patrol_right - 8:
                                            patrol_direction = -1
                                        controller.update({"right" if patrol_direction > 0 else "left"})
                                    else:
                                        controller.update(set())
                                else:
                                    player_lost_since = None
                                    target = self._select_monster_target(
                                        result, player, self._search_bounds_live,
                                        self._attack_bounds_live, self._attack_center_offset_live,
                                        self._discovery_expand_live,
                                        self._attack_overlap_min_live,
                                    )
                                    if target is not None:
                                        no_monster_since = now
                                        no_monster_wait_until = 0.0
                                        target_x, _target_y, can_attack, _attackable_count = target
                                        delta = target_x - player.x
                                        if can_attack:
                                            controller.update(self._combat_action_keys(target[3], now))
                                        else:
                                            target_direction = 1 if delta > 0 else -1 if delta < 0 else 0
                                            # A monster detected behind the patrol direction turns us back immediately.
                                            if target_direction and target_direction != patrol_direction:
                                                patrol_direction = target_direction
                                                patrol_turn_pause_until = 0.0
                                            move_keys = ({"right" if target_direction > 0 else "left"}
                                                         if target_direction else set())
                                            controller.update(self._combat_action_keys(0, now) | move_keys)
                                    else:
                                        if no_monster_since is None:
                                            no_monster_since = now
                                        trigger_after = self._no_monster_trigger_live
                                        pause_for = self._no_monster_pause_live
                                        if (pause_for > 0 and trigger_after > 0
                                                and now - no_monster_since >= trigger_after
                                                and now >= no_monster_wait_until):
                                            no_monster_wait_until = now + pause_for
                                            no_monster_since = now
                                        if now < no_monster_wait_until:
                                            controller.update(self._combat_action_keys(0, now))
                                        else:
                                            if current_x < patrol_left:
                                                patrol_direction = 1
                                            elif current_x > patrol_right:
                                                patrol_direction = -1
                                            elif current_x <= patrol_left + 5 and patrol_direction < 0:
                                                patrol_direction = 1
                                                patrol_turn_pause_until = now + self._sample_patrol_turn_pause()
                                            elif current_x >= patrol_right - 5 and patrol_direction > 0:
                                                patrol_direction = -1
                                                patrol_turn_pause_until = now + self._sample_patrol_turn_pause()
                                            if (now < patrol_turn_pause_until
                                                    or patrol_right - patrol_left < 16):
                                                controller.update(self._combat_action_keys(0, now))
                                            else:
                                                controller.update(
                                                    self._combat_action_keys(0, now) |
                                                    {"right" if patrol_direction > 0 else "left"}
                                                )
                        else:
                            no_monster_since = None
                            no_monster_wait_until = 0.0
                            self._pause_action_output(controller, hit_detector=hit_detector)
                            retaliation_direction = None
                            retaliation_until = 0.0
                    elif self.action_enabled and not self.stop_event.is_set():
                        if game_active:
                            controller.update(self._choose_action(result, player, now))
                        else:
                            self._pause_action_output(controller, hit_detector=hit_detector)
                    if panorama_registration is not None and self.map_transform:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        classes = result.boxes.cls.cpu().numpy().astype(int)
                        confidences = result.boxes.conf.cpu().numpy()
                        map_width, map_height = self.map_transform.image_size
                        for box, class_id, score in zip(boxes, classes, confidences):
                            screen_x = float((box[0] + box[2]) / 2)
                            screen_y = float(box[3])
                            mapped_x, mapped_y = PanoramaRegistrar.map_point(
                                panorama_registration, screen_x, screen_y
                            )
                            map_x, map_y = int(round(mapped_x)), int(round(mapped_y))
                            if 0 <= map_x < map_width and 0 <= map_y < map_height:
                                label = str(result.names.get(int(class_id), class_id))
                                map_monsters.append((map_x, map_y, label, float(score)))
                    if player_hint is not None:
                        cv2.drawMarker(annotated, player_hint, (255, 255, 255),
                                       cv2.MARKER_TILTED_CROSS, 14, 1)
                        if player:
                            cv2.line(annotated, player_hint, (player.x, player.y),
                                     (255, 255, 255), 1)
                    if player:
                        cv2.circle(annotated, (player.x, player.y), 7, (255, 0, 255), -1)
                        if player.nameplate_box:
                            cv2.rectangle(annotated, player.nameplate_box[:2], player.nameplate_box[2:], (255, 0, 255), 2)
                        if player.hat_box:
                            cv2.rectangle(annotated, player.hat_box[:2], player.hat_box[2:], (0, 255, 255), 2)
                        self._draw_target_regions(annotated, player)
                    self.root.after(0, self._show, annotated, len(result.boxes),
                                    player.nameplate_score if player else None,
                                    player.hat_score if player else None,
                                    f"{player.source} ({player.x},{player.y})" if player else None,
                                    minimap_coords, minimap_auto_found,
                                    display_map_coords, map_monsters,
                                    panorama_registration[1] if panorama_registration else None,
                                    hp_percent, hit_detector.last_score,
                                    map_position_source)
        except Exception as exc:
            diary.log("异常", error=str(exc))
            self.root.after(0, self._error, str(exc))
        finally:
            diary.log("会话结束")
            diary.close()
            self._diary = None
            controller.release_all()
            self._reset_combat_action()
            self._manual_takeover_active = False
            self.root.after(0, lambda: self.start_button.configure(state="normal"))

    def _choose_action(self, result, player, now: float | None = None) -> set[str]:
        """Pursue targets in the configured envelope; attack only inside attack bounds."""
        now = time.monotonic() if now is None else now
        target = self._select_monster_target(
            result, player, self._search_bounds_live,
            self._attack_bounds_live, self._attack_center_offset_live,
            self._discovery_expand_live,
            self._attack_overlap_min_live,
        )
        if target is None:
            return self._combat_action_keys(0, now)
        target_x, _target_y, can_attack, _attackable_count = target
        if can_attack:
            return self._combat_action_keys(target[3], now)
        delta_x = target_x - player.x
        keys = self._combat_action_keys(0, now)
        if abs(delta_x) < 8:
            return keys
        keys.add("right" if delta_x > 0 else "left")
        return keys

    @staticmethod
    def _select_monster_target(result, player,
                               search_bounds: tuple[int, int, int, int],
                               attack_bounds: tuple[int, int, int, int],
                               attack_center_offset: int,
                               discovery_expand: int,
                               attack_overlap_min: int = 1500
                               ) -> tuple[float, float, bool, int] | None:
        """Choose an attackable or approach-only YOLO target around the player.

        Bounds are left/right/up/down from the player's foot anchor. The base
        detection envelope is the per-side maximum of search and attack bounds.
        The approach-only discovery box is independent: attack bounds plus margin.
        """
        if player is None or len(result.boxes) == 0:
            return None
        search_left, search_right, search_up, search_down = search_bounds
        attack_left, attack_right, attack_up, attack_down = attack_bounds
        center_offset = max(0, attack_center_offset)
        envelope = (
            max(search_left, attack_left), max(search_right, attack_right),
            max(search_up, attack_up), max(search_down, attack_down),
        )
        discovery = tuple(bound + max(0, discovery_expand) for bound in (
            attack_left, attack_right, attack_up, attack_down
        ))
        boxes = result.boxes.xyxy.cpu().numpy()
        candidates = []
        attackable_count = 0
        for x1, y1, x2, y2 in boxes:
            target_x = float((x1 + x2) / 2.0)
            target_y = float((y1 + y2) / 2.0)
            dx, dy = target_x - player.x, target_y - player.y
            base_left, base_right, base_up, base_down = envelope
            in_base = (-base_left <= dx <= base_right and
                       -base_up <= dy <= base_down)
            far_left, far_right, far_up, far_down = discovery
            in_discovery = (-far_left <= dx <= far_right and
                            -far_up <= dy <= far_down)
            box_w, box_h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            box_area = box_w * box_h
            left_x0 = player.x - attack_left
            left_x1 = player.x - min(center_offset, attack_left)
            right_x0 = player.x + min(center_offset, attack_right)
            right_x1 = player.x + attack_right
            attack_y0, attack_y1 = player.y - attack_up, player.y + attack_down
            overlap_h = max(0.0, min(float(y2), attack_y1) - max(float(y1), attack_y0))
            left_overlap_w = max(0.0, min(float(x2), left_x1) - max(float(x1), left_x0))
            right_overlap_w = max(0.0, min(float(x2), right_x1) - max(float(x1), right_x0))
            overlap_area = (left_overlap_w + right_overlap_w) * overlap_h
            required_overlap = min(box_area, max(1, attack_overlap_min))
            if box_area <= 0:
                continue
            can_attack = overlap_area >= required_overlap
            if can_attack:
                attackable_count += 1
            # Detections in the base envelope alone are not approach targets.
            # Only attackable targets or targets in the independent discovery
            # box may affect movement.
            if not (in_base or in_discovery):
                continue
            if not can_attack and not in_discovery:
                continue
            # Prefer an in-range monster over a closer approach-only target.
            priority = 0 if can_attack else 1
            distance = (dx * dx + dy * dy) ** 0.5
            candidates.append((priority, distance, target_x, target_y, can_attack))
        if not candidates:
            return None
        _priority, _distance, target_x, target_y, can_attack = min(candidates)
        return target_x, target_y, can_attack, attackable_count

    def _draw_target_regions(self, frame: np.ndarray, player) -> None:
        """Overlay base search, attack, and independent discovery bounds."""
        search_left, search_right, search_up, search_down = self._search_bounds_live
        attack_left, attack_right, attack_up, attack_down = self._attack_bounds_live
        envelope = (
            max(search_left, attack_left), max(search_right, attack_right),
            max(search_up, attack_up), max(search_down, attack_down),
        )
        discovery = tuple(bound + self._discovery_expand_live for bound in (
            attack_left, attack_right, attack_up, attack_down
        ))

        def rect(bounds):
            left, right, up, down = bounds
            return ((max(0, player.x - left), max(0, player.y - up)),
                    (min(frame.shape[1] - 1, player.x + right),
                     min(frame.shape[0] - 1, player.y + down)))

        cv2.rectangle(frame, *rect(discovery), (0, 255, 255), 1)  # attack + margin
        cv2.rectangle(frame, *rect(envelope), (0, 200, 0), 1)     # search envelope
        y0, y1 = max(0, player.y - attack_up), min(frame.shape[0] - 1, player.y + attack_down)
        left_x0 = max(0, player.x - attack_left)
        left_x1 = max(0, player.x - min(self._attack_center_offset_live, attack_left))
        right_x0 = min(frame.shape[1] - 1, player.x + min(self._attack_center_offset_live, attack_right))
        right_x1 = min(frame.shape[1] - 1, player.x + attack_right)
        cv2.rectangle(frame, (left_x0, y0), (left_x1, y1), (0, 0, 255), 2)
        cv2.rectangle(frame, (right_x0, y0), (right_x1, y1), (0, 0, 255), 2)

    @staticmethod
    def _nearest_platform_monster_x(result, player) -> float | None:
        """Return the screen X of the closest YOLO target near the player's height."""
        if player is None or len(result.boxes) == 0:
            return None
        boxes = result.boxes.xyxy.cpu().numpy()
        candidates = []
        for x1, _y1, x2, y2 in boxes:
            monster_x = float((x1 + x2) / 2.0)
            monster_feet_y = float(y2)
            if abs(monster_feet_y - player.y) <= 150:
                candidates.append((abs(monster_x - player.x), monster_x))
        return min(candidates)[1] if candidates else None

    @staticmethod
    def _manual_keyboard_input_active(automated_keys: set[str]) -> bool:
        """Detect a held physical key other than keys currently emitted by this app."""
        try:
            import ctypes

            aliases = {"control": "ctrl", "pgdown": "pgdn", " ": "space"}
            special = {
                "backspace": 0x08, "tab": 0x09, "enter": 0x0D, "shift": 0x10,
                "ctrl": 0x11, "alt": 0x12, "pause": 0x13, "caps_lock": 0x14,
                "esc": 0x1B, "space": 0x20, "page_up": 0x21, "pgup": 0x21,
                "page_down": 0x22, "pgdn": 0x22, "end": 0x23, "home": 0x24,
                "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
                "insert": 0x2D, "delete": 0x2E, "win": 0x5B,
            }
            automated_vk = set()
            for key in automated_keys:
                key = aliases.get(key.lower(), key.lower())
                if len(key) == 1 and key.isascii() and key.isalnum():
                    automated_vk.add(ord(key.upper()))
                elif key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 12:
                    automated_vk.add(0x70 + int(key[1:]) - 1)
                elif key in special:
                    automated_vk.add(special[key])
            get_key_state = ctypes.windll.user32.GetAsyncKeyState
            return any(
                vk not in automated_vk and (get_key_state(vk) & 0x8000)
                for vk in range(1, 256)
            )
        except Exception:
            return False

    def _game_window_is_active(self) -> bool:
        """Only route-control when the configured game window is foreground."""
        try:
            import pygetwindow
            active = pygetwindow.getActiveWindow()
            return bool(active and self.window_title_value.lower() in active.title.lower())
        except Exception:
            return False

    @staticmethod
    def _is_process_elevated() -> bool:
        try:
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return False

    def _show(self, frame, count: int, nameplate_score: float | None = None,
              hat_score: float | None = None, player_source: str | None = None,
              minimap_coords: tuple[int, int] | None = None,
              minimap_auto_found: bool = False,
              map_coords: tuple[int, int] | None = None,
              map_monsters: list[tuple[int, int, str, float]] | None = None,
              scene_match_count: int | None = None,
              hp_percent: float | None = None,
              hit_score: int = 0,
              map_position_source: str | None = None) -> None:
        if self.stop_event.is_set():
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        # Fit the preview page instead of a fixed cap, so the feed is never
        # clipped by a small window; fall back until the label is mapped.
        label_w, label_h = self.preview.winfo_width(), self.preview.winfo_height()
        if label_w > 50 and label_h > 50:
            image.thumbnail((max(label_w - 8, 320), max(label_h - 8, 240)))
        else:
            image.thumbnail((1400, 900))
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo, text="")
        name_score = f"nameplate {nameplate_score:.2f}" if nameplate_score is not None else "nameplate hidden"
        hat_score_text = f"hat {hat_score:.2f}" if hat_score is not None else "hat hidden"
        player = (f" | {player_source}: {name_score}, {hat_score_text}"
                  if player_source else " | player not locked")
        minimap = (f" | minimap dot ({minimap_coords[0]}, {minimap_coords[1]})"
                   if minimap_coords else " | minimap dot not found")
        if self.minimap_enabled_value and self.minimap_auto_value:
            minimap += " | region auto" if minimap_auto_found else " | region manual fallback"
        if map_coords is not None:
            minimap += f" | panorama px ({map_coords[0]}, {map_coords[1]})"
            if map_position_source:
                minimap += f" | map source {map_position_source}"
        elif minimap_coords is not None and self.map_transform:
            minimap += " | panorama out of range"
        if self.map_transform:
            minimap += (f" | scene match {scene_match_count}" if scene_match_count is not None
                        else " | scene match unavailable")
        self.last_map_coords = map_coords
        self.last_map_monsters = map_monsters or []
        if map_coords is not None and self.map_preview_target is not None:
            self._plan_map_preview_route(map_coords, self.map_preview_target)
        self._update_map_preview(map_coords, self.last_map_monsters)
        if self._manual_takeover_active:
            route_hint = " | 真人按键接管中：自动按键已释放，松开后恢复"
        elif self.route_action_enabled:
            step = getattr(self, "_last_route_step", None)
            route_hint = f" | 路线模式：{step}" if step else " | 路线模式已开（设置目标后切回游戏窗口）"
        elif self.platform_patrol_enabled:
            route_hint = " | 平台巡逻打怪已开；跌落后尝试走/爬绳返回"
        else:
            route_hint = ""
        hp_text = f" | HP {hp_percent:.1f}%" if hp_percent is not None else " | HP unreadable"
        hit_text = (f" | hit score {hit_score}/6" if self._counterattack_enabled_live else "")
        self.status.set(
            f"Running — {count} YOLO detections{player}{minimap}{hp_text}{hit_text}{route_hint} (Esc to stop)"
        )

    def _error(self, text: str) -> None:
        self.status.set("Stopped due to an error.")
        messagebox.showerror("Detection error", text)

    def stop(self) -> None:
        self.stop_event.set()
        self.status.set("Stopping capture…")

    def close(self) -> None:
        self.stop_event.set()
        self._save_user_settings()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
