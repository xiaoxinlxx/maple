"""grind_bot.py - 自动打怪主循环（本项目自研，遵守 AGENTS §5 性能红线）

结构（双线程解耦）：
    视觉线程  : 抓图 → 小地图定位 → YOLO 检测（每 N 帧）→ 发布带时间戳快照
    控制线程  : 30~60Hz 只读最新快照 → 决策 → 发键（永不等待推理）

决策优先级：射程内攻击 > 同平台靠近 > 平台巡逻 > 卡死脱困

已知限制（v1）：
  - 玩家屏幕横坐标用 `screen_center_x`（默认视口中心）近似；镜头在地图边缘会偏移，
    等主视角人物识别接入后可替换为真实 `player_screen_x`。
  - 垂直方向用"同层判定带"过滤，不做逐平台配对。
"""
from __future__ import annotations

import math
import os
import random
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator, jump_needs_confirm, LocateFreezeWatchdog, LocateResult
from src.vision.player_dot import find_player_dot, StaticBgFilter
from src.vision.yolo_detector import YoloDetector, Detection
from src.vision.player_locator import (PlayerLocator, AnchorTracker, AnchorResult,
                                       regions_as_rects)
from src.vision.exclusion import needs_rescale, scale_regions
from src.engine.attack_range import AttackParams, build_box, targets_in_box
from src.engine.skill_select import (choose_skill, collect as collect_hits,
                                     pool_min_targets, SkillChoice)
from src.vision.status_bars import read_bars, BarsConfig
from src.vision.motion_fill import fill_detections, estimate_bg_cam_dx, DEFAULTS as _FILL_DEFAULTS
from src.core.humanize import Humanizer, trunc_gauss, lognormal
from src.engine.climb_fsm import ClimbSession, ClimbCfg
from src.engine.path_fsm import PathFSM
from src.engine.combat_lock import ChaseLock
from src.vision.platform_probe import probe_platform, choose_patrol_direction
from src.engine.platform_tracker import (identify_platform, world_x_from_norm,
                                         find_ladder_back)


# ---------------- 快照 ----------------
@dataclass
class Snapshot:
    ts: float
    world_x: float = 0.0
    world_y: float = 0.0
    platform_id: Optional[int] = None
    monsters: List[Detection] = field(default_factory=list)
    infer_ms: float = 0.0
    frame_hw: tuple = (0, 0)
    dot_norm: tuple = (0.0, 0.0)      # 黄点在内框内的归一化坐标（无画布匹配时也能用）
    locate_ok: bool = False
    dead: bool = False                # 检测到死亡/复活弹窗
    player_anchor: Optional[tuple] = None   # 角色脚底中心（视口像素）
    anchor_score: float = 0.0
    anchor_source: str = ""                 # C-186：nametag_fast / nametag_hat / hat / yolo ...
    hp_ratio: Optional[float] = None
    mp_ratio: Optional[float] = None
    exp_ratio: Optional[float] = None       # C-314：EXP 条比例 0~1（未标定/无效帧 = None）
    platform_span: Optional[tuple] = None   # 脚下平台屏幕区间 (left, right, y)
    map_platform_id: Optional[int] = None   # 地图文件认定的平台 id
    platform_bounds: Optional[tuple] = None # (left_screen, right_screen, source)
    minimap: Optional[dict] = None          # C-193：调试预览用的小地图快照（见 _mini_dbg）
    fill_dx: Optional[int] = None           # C-282：帧间补帧的相机位移（px，None=无）
    filled_count: int = 0                   # C-282：本帧被补帧更新的怪物框数
    visual_facing: Optional[str] = None     # C-282：视觉朝向（帽子判向，None=不确定）
    visual_facing_conf: float = 0.0         # C-282：朝向置信度（帽子分差）
    yolo_ts: float = 0.0                    # C-363：最近一次 YOLO 关键帧时间戳（perf_counter）
    world_vx: float = 0.0                   # C-364：高低频融合横速估计（px/s）
    nav_confidence: float = 0.0             # C-364：统一导航状态置信度（0~1）
    nav_regime: str = "minimap_only"        # C-364：镜头状态 single_screen/left_deadzone/right_deadzone/follow/minimap_only


# ---------------- 视觉线程 ----------------
class VisionWorker(threading.Thread):
    def __init__(self, window: WindowManager, locator: MinimapLocator, detector: YoloDetector,
                 tracker: MinimapTracker, yolo_every_n: int = 3, capture_fps: float = 60.0,
                 log=print, frame_source=None, death_check_every: int = 10, graph=None,
                 hat_to_feet: float = 62.0,
                 player_mode: str = "fusion",
                 player_class_names=None,
                 player_conf: float = 0.50,
                 exclusion_regions=None,
                 regions_base_size=None,
                 nametag_masked: bool = True,
                 nametag_masked_thr: float = 0.60,
                 template_dir: str = "",
                 status_bars=None,
                 fill_cfg: Optional[dict] = None,
                 facing_cfg: Optional[dict] = None):
        super().__init__(daemon=True, name="vision")
        # C-180：OpenCV 默认会开满所有核（matchTemplate 内部并行），与 ONNX Runtime
        # 的 YOLO CPU 推理抢核，实测视觉线程 P95 从 40ms 掉到 60ms+。
        # 入口处显式单线程：我们靠"多帧流水"而不是单帧并行来提吞吐。
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        self.window = window
        self.locator = locator
        self.detector = detector
        self.tracker = tracker
        self.yolo_every_n = max(1, int(yolo_every_n))
        self.interval = 1.0 / max(5.0, capture_fps)
        self.log = log
        self.frame_source = frame_source      # 可选：() -> BGR frame（录像回放/测试用）
        self.cap: Optional[ScreenCapture] = None
        self._stopped = threading.Event()
        # C-301（SKILL.md Phase 1/6）：小游戏接管期间暂停抓帧与推理（不关闭采集卡）
        self._paused_evt = threading.Event()
        self._resume_evt = threading.Event()
        self._resume_evt.set()
        # C-301（SKILL.md Phase 1/2）：子帧横向点按脉冲累积，喂给 MinimapLocator.apply_tap_impulse
        self._tap_impulse_lock = threading.Lock()
        self._tap_impulse_px: float = 0.0
        self._tap_driver: Any = None
        self._walk_speed_px_s: float = 125.0
        self._snapshot = Snapshot(0.0)
        self._lock = threading.Lock()
        self.frames = 0
        self.locate_fail = 0
        self._last_yolo_ts: float = 0.0
        self._nav_prev_gray = None
        self._death = None
        # C-335：**启动阶段**预热死亡检测 OCR（把 1.8~2.5s 模型加载挡在线程起转之前）。
        # 运行期 `detect()` 只跑廉价门 + 异步 OCR，实测 p50 1.7ms / max 2.8ms。
        # C-336：这段在 `VisionWorker.__init__` 里 —— 该类**没有** `cfg` 参数（配置由
        # run_grind 自己持有），所以整段必须自取配置且全包在 try 里（否则启动即 NameError）。
        try:
            _cfg0 = getattr(self, "cfg", None)
            _cfg0 = _cfg0 if isinstance(_cfg0, dict) else {}
            if bool(_cfg0.get("death_warmup", True)):
                from src.vision.death_dialog_detector import DeathDialogDetector
                self._death = DeathDialogDetector()
                _t_w = time.perf_counter()
                self._death.warmup(float(_cfg0.get("death_warmup_timeout_sec", 10.0) or 10.0))
                self.log(f"[vision] 死亡检测 OCR 预热完成 "
                         f"{(time.perf_counter() - _t_w) * 1000:.0f}ms")
        except Exception as exc:                # noqa: BLE001
            self._death = None
            try:
                self.log(f"[vision] 死亡检测预热跳过：{exc}")
            except Exception:
                pass
        # C-287：静态背景黄块过滤（任务灯泡/黄砖长期驻留的同色块）。
        # confirm=60 次 @5Hz ≈ 12s 驻留才判背景；观测框尺寸突变（换图）走 reset()。
        self._static_bg = StaticBgFilter(confirm_frames=60, ttl_sec=120.0)
        self._static_bg_box = None
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        # C-266：支持自定义模板目录（玩家角色预设），空则回落 assets/templates
        _tdir = str(template_dir or "").strip()
        if _tdir and os.path.isdir(_tdir):
            _tpl_dir = _tdir
        else:
            _tpl_dir = os.path.join(_root, "assets", "templates")
        self.template_dir = _tpl_dir
        self._anchor_locator = (
            PlayerLocator(_tpl_dir, hat_to_feet=float(hat_to_feet),
                          exclusion_regions=exclusion_regions,
                          regions_base_size=regions_base_size,
                          nametag_masked=bool(nametag_masked),
                          nametag_masked_thr=float(nametag_masked_thr))
            if os.path.isfile(os.path.join(_tpl_dir, "player_nametag.png"))
            else None)
        # C-282：帧间补帧（YOLO 间隔帧的小 ROI 模板匹配）+ 独立视觉朝向估计（~1s 节流）
        _fc = dict(fill_cfg or {})
        self._fill_pad = int(_fc.get("pad", _FILL_DEFAULTS["pad"]))
        self._fill_accept = float(_fc.get("accept", _FILL_DEFAULTS["accept"]))
        self._fill_max = int(_fc.get("max_dets", _FILL_DEFAULTS["max_dets"]))
        self._fill_enabled = bool(_fc.get("enabled", True))
        self._prev_gray = None
        self._fill_cam_dx: Optional[int] = None
        self._fill_count = 0
        _fcc = dict(facing_cfg or {})
        self._facing_enabled = bool(_fcc.get("enabled", True))
        self._facing_period = max(0.4, float(_fcc.get("period_sec", 1.0) or 1.0))
        self._facing_min_conf = float(_fcc.get("min_conf", 0.08) or 0.08)
        self._visual_facing: Optional[str] = None
        self._visual_facing_conf = 0.0
        self._facing_next_at = 0.0
        self._hero_locator = None
        if self._facing_enabled:
            try:
                from src.vision.hero_locator import HeroLocator
                self._hero_locator = HeroLocator(_tpl_dir, hat_to_feet=int(float(hat_to_feet)))
            except Exception:
                self._hero_locator = None
        # C-186：人物识别三模式调度（opencv / yolo / fusion）
        #   "fusion" 在模型不含 player 类别时自动退化到 "opencv"，不报错。
        _m = str(player_mode or "fusion").strip().lower()
        self.player_mode = _m if _m in ("fusion", "opencv", "yolo") else "fusion"
        self.player_class_names = [str(n) for n in (player_class_names or ["player", "hero"])]
        self.player_conf = float(player_conf if player_conf is not None else 0.50)
        self._player_regions = tuple(regions_as_rects(exclusion_regions, "player"))
        # C-281：怪物侧屏蔽区（`monster=True`）。视觉侧推理前已裁过一遍，这里再兜一次：
        # 模型偶尔会把底栏/小地图里的贴图当怪吐出来，计进 `aoe_hits` 会凭空凑出"2 只"。
        self._monster_regions = tuple(regions_as_rects(exclusion_regions, "monster"))
        # C-187：屏蔽区按帧尺寸自适应（配置按 1366×768 标的，客户端常是 1280×720）
        self.regions_base_size = (tuple(int(v) for v in regions_base_size[:2])
                                  if isinstance(regions_base_size, (list, tuple))
                                  and len(regions_base_size) >= 2 else None)
        self._player_regions_raw = tuple(dict(r) for r in (exclusion_regions or [])
                                         if isinstance(r, dict))
        self._regions_key: Optional[tuple] = None
        self._last_players: List[Detection] = []
        self._last_players_ts = 0.0
        self._anchor_src: Dict[str, int] = {}
        self._mode_degraded_logged = False
        # 锚点连续性看门狗（C-166）：连续 6 次 miss 清空锚点强制全局重定位；
        # 大跳变（>260px）要求高分或连续 2 帧一致才切换，防锁到其他玩家。
        self._anchor_guard = AnchorTracker(miss_reset=6, jump_px=260.0,
                                           jump_min_score=0.78)
        self._anchor_log_n = 0
        self._anchor_hold_n = 0
        # D-226：血/蓝条 ROI 走配置（config.status_bars），代码只保留测试端旧几何作默认值。
        # 换客户端必须重标 —— 旧测试端几何在怀旧服上读出来是恒定伪值（D-140）。
        self._bars_cfg = BarsConfig.from_dict(status_bars)
        self.graph = graph
        self.map_x_range = None
        # 移动-坐标一致性看门狗（C-163）：锚点在动但 world_x 不动 ≥1.5s → 重置小地图缓存
        self._loc_watchdog = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0)
        # C-203：动态"黄点冻结"黑名单。城镇里 NPC 黄点与玩家黄点同色同尺寸，
        # 黄点检测一旦咬上去，`prev` 连续性会让它永远"成立"（world_x 卡死）。
        # 判据：**发了移动/跳跃指令**却连续多帧黄点零位移 → 该坐标是假点。
        # 记录 (x, y, expire_ts)，TTL 到点自动清（角色走出该区域后仍可能回来）。
        self._frozen_dots: List[Tuple[float, float, float]] = []
        self._dot_frozen_ttl = 8.0
        self._dot_still_since = 0.0
        self._dot_still_ref: Optional[Tuple[float, float]] = None
        self._frozen_adds = 0
        self._cmd_active_ts = 0.0             # 最近一次"有移动/跳跃指令"的时刻
        # C-203：外部（PathFSM）请求"重置定位" —— 控制线程与视觉线程之间只传一个
        # 递增计数，run() 在定位分支里消费一次：拉黑当前咬住的点 + 清先验 + 清偏移。
        self._relocate_req = 0
        self._relocate_seen = 0
        self._relocate_reason = ""
        self._relocate_log_n = 0
        self._prefer_scrolled_until = 0.0     # 冻结后的一段时间内优先用"滚动视口匹配"
        # C-326：控制层最近一次真正按住方向/爬绳的时刻（看门狗判"是否在主动移动"）
        self.last_move_cmd_at = 0.0
        # C-326：跨层跳变二次确认（世界 px；0=关闭）
        self.jump_guard_y_px = float(getattr(self, "jump_guard_y_px", 600.0) or 0.0)
        # C-327：X 方向"物理不可能"跳变阈值（角色 110~180px/s，0.5s 横移 500px 只能是匹配跳图）
        self.jump_guard_x_px = float(getattr(self, "jump_guard_x_px", 500.0) or 0.0)
        self._pending_jump = None
        self._last_pub_world = None
        self._jump_log_at = 0.0
        self._scrolled_hits = 0
        self._scrolled_y_logged = False       # C-189：纵向可滚动提示只打一次
        self._last_frame = None               # C-173：给 RopeSensor 复用的最新帧
        self._last_frame_ts = 0.0
        # C-193：预览画中画用的最小定位快照 dict（每 5Hz 定位帧更新一次，
        # 其余帧复用同一引用 —— 不在 40Hz 主循环里重复构造，避免给调试功能加开销）
        self._mini_dbg: Optional[dict] = None
        # C-177：快/慢路径一致性计数（连续 N 帧快路径已与滚动匹配一致 → 提前退出慢路径）
        self._scrolled_agree_n = 0
        self._fastslow_snapshot = None
        # C-181：platform_span 的刷新时刻（probe 失败时保留上一帧区间，超 1.0s 才作废）
        self._span_ts = 0.0
        # C-179：控制线程 → 视觉线程的单向"意图"通道（只写 int/float，原子）
        #   cmd_dir   +1 右 / -1 左 / 0 停
        #   climb_rope_x  当前目标绳的世界 X（非爬绳时 None）
        self.cmd_dir = 0
        self.climb_rope_x = None
        self.climbing = False
        self._kf_only = 0            # 纯外推帧计数（黄点整帧丢失）
        if graph is not None and getattr(graph, "nodes", None):
            xs = [(n.x_min, n.x_max) for n in graph.nodes.values()]
            self.map_x_range = (float(min(a for a, _ in xs)), float(max(b for _, b in xs)))

    @staticmethod
    def _micro_anchor_usable(anchor, source: str, score: float) -> bool:
        """C-369：纯 hat 模板自带 15~30px 横向抖动，仅高可信 YOLO/铭牌才进 1px 微观融合。"""
        if anchor is None:
            return False
        if str(source or "") not in ("yolo", "nametag", "nametag_hat"):
            return False
        try:
            return float(score or 0.0) >= 0.65
        except (TypeError, ValueError):
            return False

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    def latest_frame(self):
        """最新一帧（只读引用，供 RopeSensor 复用；不要在别的线程修改它）。"""
        return getattr(self, "_last_frame", None)

    def latest_frame_age(self) -> float:
        ts = getattr(self, "_last_frame_ts", 0.0)
        return float("inf") if not ts else (time.perf_counter() - ts)

    # ---------- C-186：人物识别三模式调度 ----------
    def effective_player_mode(self) -> str:
        """实际生效的模式：模型不含 `player_class_names` 时 fusion/yolo 自动退化到 opencv。"""
        if self.player_mode == "opencv":
            return "opencv"
        det = self.detector
        if det is None or not bool(getattr(det, "has_player_class", False)):
            if not self._mode_degraded_logged:
                self._mode_degraded_logged = True
                self.log(f"[anchor] player_detector_mode={self.player_mode} 但模型不含 "
                         f"{self.player_class_names} 类别 → 降级为 opencv 链路"
                         f"（怪物检测不受影响）")
            return "opencv"
        return self.player_mode

    def _fresh_players(self, max_age: float = 0.35) -> List[Detection]:
        """最近一次 YOLO 推理里置信度达标、且足够新鲜的人物框（按置信度降序）。"""
        if not self._last_players:
            return []
        if time.perf_counter() - float(self._last_players_ts or 0.0) > max_age:
            return []
        out = [d for d in self._last_players
               if float(d.score) >= self.player_conf
               and not self._bbox_in_region(d.bbox)]
        out.sort(key=lambda d: -float(d.score))
        return out

    # ---------- C-189：滚动接管的横/纵轴取舍 ----------
    def _scrolled_vertical_free(self, _rs, inner_box) -> bool:
        """滚动匹配是否有**纵向自由度**（观测框比"缩放后的 canvas 高"矮）。

        三个相互独立的证据，任一成立就允许采用 `_rs.world_y`：
          · 几何：`canvas_h × scale > inner_h`（纵向还有可滑的余量）；
          · 定标轴：`_scrolled_axis == "y"`（竖版/超高图按宽度定标，纵向滑窗）；
          · 实测：本次匹配的 `offset[1]` 非 0（真的发生纵向滑动）。
        都不成立时纵向位移恒为 0，`world_y` 只是横向匹配的副产品，
        必须沿用当前读数（否则会被重复纹理带偏，平台直接判 None）。
        """
        try:
            _bw, bh = int(inner_box[2]), int(inner_box[3])
        except (TypeError, IndexError, ValueError):
            return False
        try:
            _cw, ch = self.locator.canvas_size
        except Exception:
            ch = 0.0
        sc = float(getattr(_rs, "scale", 0.0) or 0.0)
        if ch > 0 and sc > 0 and (float(ch) * sc - float(bh)) > 2.0:
            return True
        if str(getattr(self.locator, "_scrolled_axis", "") or "") == "y":
            return True
        off = getattr(_rs, "offset", None)
        try:
            return off is not None and abs(float(off[1])) > 0.5
        except (TypeError, IndexError, ValueError):
            return False

    # C-211：scrolled 模式下的大跳变必须有**连续帧共识**才采纳
    SCROLLED_JUMP_PX = 260.0        # 单帧跳变超过此值 → 可疑
    SCROLLED_CONSENSUS_N = 2        # 连续 N 帧一致才采纳
    SCROLLED_CONSENSUS_TOL = 60.0   # 连续帧之间允许的偏差

    def _scrolled_jump_consensus(self, x, y, prev, ts: float):
        """C-211：scrolled 视口的"周期纹理"会让单帧位置乱跳几十~几百像素。

        返回 `(adopt, info)`：
          · `adopt=True`  → 这次读数可信（没跳变 / 已连续 N 帧一致 / 已换平台）
          · `adopt=False` → 只是第一帧大跳变，先挂起，调用方应沿用上一帧坐标
        """
        prev_x = prev_y = None
        if isinstance(prev, (tuple, list)) and len(prev) >= 2:
            try:
                prev_x, prev_y = float(prev[0]), float(prev[1])
            except (TypeError, ValueError):
                prev_x = prev_y = None
        if prev_x is None:
            self._scrolled_pending = None
            return True, {"reason": "no_prev"}
        dx = abs(float(x) - prev_x)
        dy = abs(float(y) - prev_y)
        # 只对**横向**做共识：纵向另有 `>600px / 1.5s` 的专用护栏（C-189），
        # 在这里重复拦截会把"先验过期后正常采纳"的场景一起挡掉。
        if dx <= self.SCROLLED_JUMP_PX:
            self._scrolled_pending = None
            return True, {"reason": "small", "dx": dx, "dy": dy}
        pend = getattr(self, "_scrolled_pending", None)
        if (pend is not None
                and abs(float(x) - float(pend[0])) <= self.SCROLLED_CONSENSUS_TOL
                and (ts - float(pend[2])) < 1.5):
            n = int(pend[3]) + 1
        else:
            n = 1
        self._scrolled_pending = (float(x), float(y), float(ts), n)
        if n >= int(self.SCROLLED_CONSENSUS_N):
            self._scrolled_pending = None
            return True, {"reason": "consensus", "n": n, "dx": dx, "dy": dy}
        return False, {"reason": "pending", "n": n, "dx": dx, "dy": dy}

    def _adopt_scrolled(self, loc, _rs, inner_box, prev_scrolled=None, now=None) -> dict:
        """把一次滚动匹配结果合进当前读数（C-189）。

        旧实现无条件 `_rs.world_y = loc.world_y`，只在"纵向无自由度"时成立
        （观测框比 canvas 高，sy 恒 0，y 是横向匹配的副产品）。超高地图
        （inner 高 < canvas 高，如魔法密林）里 y 才是被真正匹配出来的量，
        覆盖掉会让角色在层间移动时 y 永远停在上层 → 平台/围栏全错。

        规则：
          · 纵向可滑 → 采用 `_rs.world_y`（匹配观测值），并用 `_scrolled_prev`
            校验连续性（1.5s 内跳 >600px 视为命中纵向重复纹理，只取横向）；
          · 纵向不可滑 → 沿用 `loc.world_y`；
          · 无论哪条路，都用最终 `(world_x, world_y)` 重新 `_resolve_platform_hit()`，
            并带接管前 pid 做滞回。

        返回 info dict（allow_y / y_source / y_rejected / prev_pid / new_pid / hit），
        由调用方负责日志与后续赋值 —— 这样这段逻辑可以脱离 `run()` 单测。
        """
        info = {"allow_y": False, "y_source": "kept", "y_rejected": False,
                "prev_pid": None, "new_pid": None, "hit": None, "error": ""}
        try:
            ts = float(now) if now is not None else time.perf_counter()
        except (TypeError, ValueError):
            ts = time.perf_counter()
        allow_y = self._scrolled_vertical_free(_rs, inner_box)
        if allow_y:
            prev = prev_scrolled if prev_scrolled is not None else getattr(
                self, "_scrolled_prev", None)
            try:
                ts = float(now if now is not None else time.perf_counter())
            except (TypeError, ValueError):
                ts = time.perf_counter()
            prev_y = None
            if isinstance(prev, (tuple, list)) and len(prev) >= 3:
                try:
                    if ts - float(prev[2]) < 1.5:
                        prev_y = float(prev[1])
                except (TypeError, ValueError):
                    prev_y = None
            if prev_y is not None and abs(float(_rs.world_y) - prev_y) > 600.0:
                # 1.5s 内纵向跳 >600px：不可能是一段正常跑动（爬绳约 100px/s），
                # 基本是命中了纵向重复纹理的另一个拷贝 → 本次只采纳横向。
                info["y_rejected"] = True
                allow_y = False
        info["allow_y"] = bool(allow_y)
        if allow_y:
            info["y_source"] = "observed"
        elif loc is not None and getattr(loc, "matched", False):
            _rs.world_y = float(loc.world_y)

        # ---- C-211：大跳变要连续帧共识（scrolled 周期纹理会造成单帧乱跳）----
        _prev = prev_scrolled if prev_scrolled is not None else getattr(
            self, "_scrolled_prev", None)
        _ts2 = ts
        try:
            _adopt, _jinfo = self._scrolled_jump_consensus(
                float(_rs.world_x), float(_rs.world_y), _prev, float(_ts2))
        except Exception as _je:
            _adopt, _jinfo = True, {"reason": f"err:{_je}"}
        info["jump"] = _jinfo
        if not _adopt:
            info["jump_pending"] = True
            if isinstance(_prev, (tuple, list)) and len(_prev) >= 2:
                # 先沿用上一帧：宁可用旧坐标，也不让角色跟着乱跳的读数走
                _rs.world_x = float(_prev[0])
                _rs.world_y = float(_prev[1])
            return info

        prev_pid = getattr(loc, "platform_id", None) if loc is not None else None
        if prev_pid is None:
            prev_pid = getattr(self._snapshot, "map_platform_id", None)
        if prev_pid is None:
            prev_pid = getattr(self._snapshot, "platform_id", None)
        info["prev_pid"] = prev_pid
        try:
            hit = self.locator._resolve_platform_hit(
                float(_rs.world_x), float(_rs.world_y), prefer_pid=prev_pid)
        except Exception as exc:                  # 平台解析不可用：不清空原结果
            info["error"] = str(exc)
            hit = None
        if hit is not None:
            _rs.platform_id = int(hit.pid)
            _rs.residual_px = float(hit.resid)
        else:
            _rs.platform_id = None
            _rs.residual_px = None
        info["hit"] = hit
        info["new_pid"] = getattr(_rs, "platform_id", None)
        return info

    def _sync_regions(self, shape) -> None:
        """按帧尺寸重算屏蔽区（C-187 player 侧 / C-281 monster 侧）：只在首帧/换分辨率时算一次。"""
        raw = getattr(self, "_player_regions_raw", ())
        if not raw:
            return
        try:
            key = (int(shape[1]), int(shape[0]))
        except (IndexError, TypeError, ValueError):
            return
        if key == getattr(self, "_regions_key", None):
            return
        self._regions_key = key
        base = getattr(self, "regions_base_size", None)
        if not needs_rescale(key[0], key[1], base):
            self._player_regions = tuple(regions_as_rects(raw, "player"))
            self._monster_regions = tuple(regions_as_rects(raw, "monster"))
            return
        _scaled = scale_regions(raw, key[0], key[1], base)
        self._player_regions = tuple(regions_as_rects(_scaled, "player"))
        self._monster_regions = tuple(regions_as_rects(_scaled, "monster"))
        if key != getattr(self, "_regions_logged", None):
            self._regions_logged = key
            _log = getattr(self, "log", None)
            if callable(_log):
                _log(f"[vision] 屏蔽区按 {key[0]}x{key[1]} 重算"
                     f"（基准 {base[0]}x{base[1]}，防止底栏只盖住最底下一条）")

    @staticmethod
    def _bbox_in_regions(bbox, regions) -> bool:
        """框是否落在给定屏蔽区（框中心命中或交集面积 ≥50%）。"""
        if not regions:
            return False
        try:
            x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        except (TypeError, ValueError, IndexError):
            return False
        cx, cy = x + w / 2.0, y + h / 2.0
        area = max(1.0, w * h)
        for rx, ry, rw, rh in regions:
            if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                return True
            ix1, iy1 = max(x, rx), max(y, ry)
            ix2, iy2 = min(x + w, rx + rw), min(y + h, ry + rh)
            if ix2 > ix1 and iy2 > iy1 and (ix2 - ix1) * (iy2 - iy1) / area >= 0.5:
                return True
        return False

    def _bbox_in_region(self, bbox) -> bool:
        """人物框是否落在 `player=True` 的 UI 屏蔽区（框中心或 ≥50% 面积）。"""
        return self._bbox_in_regions(bbox, getattr(self, "_player_regions", ()))

    def _bbox_in_monster_region(self, bbox) -> bool:
        """怪物框是否落在 `monster=True` 的 UI 屏蔽区（C-281 计数兜底）。"""
        return self._bbox_in_regions(bbox, getattr(self, "_monster_regions", ()))

    @staticmethod
    def _expand_bbox(bbox, shape, pad_x: float = 0.45,
                     pad_up: float = 0.95, pad_down: float = 0.35):
        """人物框扩边成 `guide_roi`：**向上多留**（铭牌在头顶，YOLO 框通常只框住身体）。"""
        x, y, w, h = bbox
        H, W = shape[0], shape[1]
        x1 = int(max(0, x - w * pad_x))
        x2 = int(min(W, x + w * (1.0 + pad_x)))
        y1 = int(max(0, y - h * pad_up))
        y2 = int(min(H, y + h * (1.0 + pad_down)))
        if x2 - x1 < 40:
            x1 = max(0, (x + w // 2) - 20)
            x2 = min(W, x1 + 40)
        if y2 - y1 < 40:
            y1 = max(0, (y + h // 2) - 20)
            y2 = min(H, y1 + 40)
        return (x1, y1, x2 - x1, y2 - y1)

    def _yolo_anchor(self, det: Detection) -> AnchorResult:
        """YOLO 人物框 → 锚点（bbox 底边中心，score 取检测置信度）。"""
        x, y, w, h = det.bbox
        return AnchorResult((int(round(x + w / 2.0)), int(round(y + h))),
                            float(det.score), True, "yolo")

    def _locate_player(self, frame, prev=None) -> AnchorResult:
        """按 `player_detector_mode` 选择锚点来源（C-186）。

        opencv : 只走铭牌 + 帽子（+ 屏蔽区 / 引导 ROI 优化）
        yolo   : 只取最高置信度人物框底边中心
        fusion : ① 铭牌/铭牌+帽子高分 → 直接用；
                 ② 铭牌丢了 → 用 YOLO 框扩边当 `guide_roi` 快速找回；
                 ③ 都没命中 → 全图重建（节流 1s）→ 仍失败用 YOLO 框底边中心
                    （防重度遮挡断档）
        """
        loc = self._anchor_locator
        if loc is None:
            return AnchorResult(None, 0.0, False)
        mode = self.effective_player_mode()
        if mode == "opencv":
            return loc.find(frame, prev=prev)

        players = self._fresh_players()
        best = players[0] if players else None
        if mode == "yolo":
            return self._yolo_anchor(best) if best is not None \
                else AnchorResult(None, 0.0, False)

        # ---- fusion ----
        # C-196：手里有新鲜 YOLO 人物框且 prev 还在时，第一跳 find 禁用内部
        # 全图重建（prev 窗口失配 + 遮挡场景下，原来每个锚点 tick 都白付
        # ~90ms 全图搜索，实跑 anchor 均值 92ms / P95 288ms）。顺序改为：
        #   窗口（快） → YOLO 引导 ROI（快） → 全图重建（节流兜底） → bbox 兜底
        # prev 为 None（锚点丢失）时保留旧行为：第一跳就允许全图重建一次，
        # 此时后面不再重复跑兜底全局。
        if best is not None:
            did_global = False
            if prev is not None:
                ar = loc.find(frame, prev=prev, allow_global=False)
            else:
                ar = loc.find(frame, prev=None)
                did_global = True
            if ar.matched and str(ar.source).startswith("nametag"):
                return ar                              # ① 铭牌（含铭牌+帽子联合）
            roi = self._expand_bbox(best.bbox, frame.shape)
            guided = loc.find(frame, guide_roi=roi, guide_source="yolo_guided",
                              allow_global=False)
            if guided.matched:
                return guided                          # ② YOLO 引导找回铭牌/帽子/贴边
            if ar.matched:
                return ar                              # 引导失败但帽子还有位置，先用它
            # ③ 全图重建兜底：引导也失败才跑，且失败后节流 1s（防持续遮挡时
            #    每 tick 都付 ~90ms）；期间用 YOLO bbox 底边中心顶住
            now = time.perf_counter()
            if not did_global and now >= getattr(self, "_anchor_global_block_until", 0.0):
                g = loc.find(frame, prev=None)
                if g.matched:
                    return g
                self._anchor_global_block_until = now + 1.0
            return self._yolo_anchor(best)
        return loc.find(frame, prev=prev)              # 无 YOLO：维持旧行为

    def anchor_source_stats(self) -> Dict[str, int]:
        return dict(self._anchor_src)

    @property
    def last_players(self) -> List[Detection]:
        return list(self._last_players)

    def set_paused(self, paused: bool) -> None:
        """C-301（SKILL.md Step 1/Phase 6）：小游戏高优接管期间暂停采集/推理。"""
        if paused:
            self._paused_evt.set()
            self._resume_evt.clear()
        else:
            self._paused_evt.clear()
            self._resume_evt.set()
        # C-309：采集端若正在向共享内存（LocalKVM_Frame_v1）供图，接管休眠只停 YOLO/识别，
        # 保留底层采集继续推帧给测谎消费端（避免消费端报 SHM_STALL）。
        if not (paused and getattr(self.cap, "keeps_capture_alive_on_pause", False)):
            fn = getattr(self.cap, "set_paused", None)
            if callable(fn):
                try:
                    fn(bool(paused))
                except Exception:
                    pass

    def is_paused(self) -> bool:
        return bool(self._paused_evt.is_set())

    def record_tap_impulse(self, dx_px: float) -> None:
        """记录横向子帧点按位移（正=右、负=左），供 Kalman 滤波前原子注入。"""
        try:
            v = float(dx_px)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v) or abs(v) <= 1e-6:
            return
        with self._tap_impulse_lock:
            self._tap_impulse_px += v

    def consume_tap_impulse(self) -> float:
        """原子取出并清零累计点按位移（合并视觉侧与 HID 驱动侧）。"""
        with self._tap_impulse_lock:
            dx = float(self._tap_impulse_px)
            self._tap_impulse_px = 0.0
        drv = getattr(self, "_tap_driver", None)
        fn = getattr(drv, "consume_tap_impulse", None) if drv is not None else None
        if callable(fn):
            try:
                dx += float(fn(float(getattr(self, "_walk_speed_px_s", 125.0) or 125.0)))
            except Exception:
                pass
        return dx

    def stop(self):
        # C-240/C-250：退出前先松**全部**键（攻击 + 方向），防长按残留
        try:
            self._release_attack()
        except Exception:
            pass
        try:
            self._release_moves()
        except Exception:
            pass
        try:
            if getattr(self, "_rest", None) is not None:
                self._rest.release()
        except Exception:
            pass
        try:
            _pend = getattr(self, "_pending_release", None)
            if _pend:
                for _at, _k in list(_pend):
                    try:
                        self._key_up(str(_k))
                    except Exception:
                        pass
                self._pending_release = []
        except Exception:
            pass
        try:
            self._tp_reset("急停/退出")      # C-265：清零瞬移冷却与 settle
        except Exception:
            pass
        self._stopped.set()
        try:
            self._resume_evt.set()
        except Exception:
            pass

    # ---- C-218：NPC 弹窗守护（真机实测：弹窗一出，所有按键都被吃掉）----
    DIALOG_ROI = (460, 270, 960, 480)      # 对话框区域（C-218 实测标定：白占比 0.30→0.53）
    DIALOG_THR = 225                       # 白色灰度阈值
    DIALOG_RATIO = 0.42                    # 白色占比

    def _dialog_guard_once(self, frame, now: float) -> bool:
        """检测到 NPC 弹窗 → 发 ESC。返回是否处于弹窗态。"""
        if frame is None:
            return False
        try:
            x1, y1, x2, y2 = self.DIALOG_ROI
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return False
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            ratio = float((gray >= self.DIALOG_THR).mean())
            if ratio < self.DIALOG_RATIO:
                self._dialog_hits = 0
                return False
            # 连续 2 次命中才算（防雪地/白光/测谎前导提示单帧误判）
            self._dialog_hits = getattr(self, "_dialog_hits", 0) + 1
            if self._dialog_hits >= 2 and now >= getattr(self, "_dialog_next_esc", 0.0):
                # 视觉线程没有 driver（属 ControlWorker）→ 只置标记，由控制线程按 ESC
                self._dialog_need_esc = True
                self._dialog_next_esc = now + 1.5
                self._dialog_total = getattr(self, "_dialog_total", 0) + 1
                self.log(f"[dialog] 检测到 NPC 弹窗（白占比 {ratio:.2f}）→ 请求 ESC "
                         f"×{self._dialog_total}")
            return True
        except Exception:
            return False

    def _vision_stage(self, name: str, dt_ms: float):
        """分项耗时统计（每 300 帧打印均值/P95），用于定位下一块瓶颈。"""
        import collections
        buf = getattr(self, "_stage_buf", None)
        if buf is None:
            buf = collections.defaultdict(list)
            self._stage_buf = buf
            self._stage_n = 0
        buf[name].append(dt_ms)
        if name == "capture":
            self._stage_n += 1
            if self._stage_n % 300 == 0:
                parts = []
                for k, v in buf.items():
                    s2 = sorted(v)
                    parts.append(f"{k}={sum(v)/len(v):.1f}/{s2[int(len(s2)*0.95)-1]:.1f}ms")
                loc = getattr(self, "locator", None)
                extra = ""
                if loc is not None:
                    _f = getattr(loc, "fast_hits", 0)
                    _s = getattr(loc, "slow_hits", 0)
                    _tot = max(1, _f + _s)
                    extra = ("  fast=%d slow=%d 慢路径占比=%.0f%%"
                             % (_f, _s, 100.0 * _s / _tot))
                    _ee = getattr(self, "_scrolled_early_exit", 0)
                    if _ee:
                        extra += " 提前退窗=%d" % _ee
                # C-190：铭牌文字验证被自动关掉时，必须让操作者看见（否则
                # 会以为"识别变差了"，其实是模板名与当前角色不符）
                _al = getattr(self, "_anchor_locator", None)
                _why = getattr(_al, "nt_disabled_reason", "") if _al is not None else ""
                if _why and not getattr(self, "_nt_off_logged", False):
                    self._nt_off_logged = True
                    self.log(f"[人物] {_why}")
                # C-186：锚点来源分布（排查"到底是谁在供坐标"）
                _as = getattr(self, "_anchor_src", None)
                if _as:
                    _top = sorted(_as.items(), key=lambda kv: -kv[1])[:4]
                    extra += "  锚点源=" + ",".join(f"{k}:{v}" for k, v in _top)
                    self._anchor_src = {}
                if getattr(self, "_players_seen", 0):
                    extra += f" 人物框={self._players_seen}"
                    self._players_seen = 0
                # C-197：按需触发状态机统计（player 模型实际触发频度）
                _od = getattr(self.detector, "od_stats", None)
                if _od is not None:
                    extra += (f"  od锁={int(_od['locked'])}"
                              f" miss={int(_od['miss'])}"
                              f" 兜底段={int(_od['fallback_count'])}"
                              f" 兜底tick={int(_od['fallback_ticks'])}")
                    _od["fallback_count"] = 0
                    _od["fallback_ticks"] = 0
                # C-187：小地图形态与慢路径跳过次数（缩略图模式下应恒为 0 慢匹配）
                _mm = str(getattr(self.locator, "minimap_mode", "") or "")
                if _mm:
                    _sk = int(getattr(self.locator, "scrolled_skipped", 0))
                    _dsk = _sk - int(getattr(self, "_scrolled_skip_seen", 0))
                    self._scrolled_skip_seen = _sk
                    extra += f" 小地图={_mm}"
                    if _dsk:
                        extra += f"(跳过慢匹配{_dsk})"
                self.log("[vision] 均值/P95 " + "  ".join(parts) + extra)
                buf.clear()

    # ---------------- C-203：黄点排斥（静态 NPC + 动态冻结） ----------------
    def request_relocate(self, reason: str = "") -> None:
        """外部（PathFSM / 上层恢复逻辑）请求"重置定位"。只递增计数，线程安全。"""
        self._relocate_req = int(getattr(self, "_relocate_req", 0)) + 1
        self._relocate_reason = str(reason or "")

    def _consume_relocate(self, now: float, prev_dot):
        """在定位分支里消费一次重置请求：拉黑当前点 + 清先验/偏移缓存。

        返回新的 `prev_dot`（重置后恒为 None）。
        """
        if int(getattr(self, "_relocate_req", 0)) == int(getattr(self, "_relocate_seen", 0)):
            return prev_dot, False
        self._relocate_seen = int(self._relocate_req)
        if prev_dot is not None:
            self._frozen_dots = [(x, y, e) for x, y, e in self._frozen_dots
                                 if abs(x - prev_dot[0]) > 3.0 or abs(y - prev_dot[1]) > 3.0]
            self._frozen_dots.append((float(prev_dot[0]), float(prev_dot[1]),
                                      now + self._dot_frozen_ttl))
        self._frozen_adds += 1
        try:
            self.locator.invalidate_offset_cache()
        except Exception:
            pass
        self._loc_cache = None
        self._prefer_scrolled_until = now + 2.0
        self._dot_still_ref = None
        self._dot_still_since = 0.0
        self._relocate_log_n += 1
        if self._relocate_log_n <= 8 or self._relocate_log_n % 20 == 0:
            self.log(f"[locate] 收到重置定位请求（{getattr(self, '_relocate_reason', '')}）"
                     f"→ 拉黑当前黄点 {prev_dot} 并强制全局重匹配"
                     f"（第 {self._relocate_log_n} 次）")
        return None, True

    def _dot_exclude_pts(self, now: float, box) -> Tuple[List[tuple], List[tuple]]:
        """返回 `(静态NPC点, 动态冻结点)`，坐标都在**当前观测框**像素系里。

        静态点由 `MinimapLocator.npc_exclude_points()` 从地图 `life` 节点投影；
        冻结点的 TTL 在这里顺带回收（调用频率 = 定位频率 5Hz，够用）。
        """
        statics: List[tuple] = []
        try:
            statics = list(self.locator.npc_exclude_points(box) or [])
        except Exception:
            statics = []
        frozens: List[tuple] = []
        if self._frozen_dots:
            alive = []
            for x, y, exp in self._frozen_dots:
                if exp > now:
                    alive.append((x, y, exp))
                    frozens.append((x, y))
            self._frozen_dots = alive
        return statics, frozens

    def _track_dot_freeze(self, now: float, dot: Optional[tuple]) -> bool:
        """黄点冻结检测：**发了移动/跳跃指令**却连续 ~1.0s 零位移 → 判为假点。

        返回 True 表示调用方应清 `prev_dot` 并重建定位缓存。为什么必须看指令：
        角色真站着不动时黄点当然不动，那是正常静止，不是冻结。

        C-204 两道护栏（真机 `logs/_run_101000000_c203.log` 暴露的问题）：
          1. **候选数 < 2 一律不判**。整帧只有一个黄点时，拉黑它不可能"换到更好的
             点"，只会让 `prev` 松手后又挑回同一个点、甚至白丢一帧定位；而"零位移"
             此时更可能是角色真的没动（撞墙、爬绳抓空——实测 5 次判定全部发生在
             `[climb] HOLD rise=0px` 与 `[pathfsm] 走位停滞` 期间），拉黑等于把
             唯一正确的黄点踢掉，反而让 world_x 在 ~63 / ~100 两个像素位来回跳。
          2. 判定理由里带上候选数，便于下次抓图复核。
        """
        cmd = (int(getattr(self, "cmd_dir", 0) or 0) != 0
               or bool(getattr(self, "climbing", False)))
        if not cmd or dot is None:
            self._dot_still_since = 0.0
            self._dot_still_ref = None
            return False
        _ncand = int(getattr(find_player_dot, "last_candidate_count", 0) or 0)
        if _ncand < 2:
            # 独苗：拉黑没有收益、只有风险。顺带把静止计时复位，避免下一个
            # 多候选帧被上一帧的计时连坐。
            self._dot_still_ref = None
            self._dot_still_since = 0.0
            return False
        if self._dot_still_ref is None:
            self._dot_still_ref = (float(dot[0]), float(dot[1]))
            self._dot_still_since = now
            return False
        dx = float(dot[0]) - self._dot_still_ref[0]
        dy = float(dot[1]) - self._dot_still_ref[1]
        if dx * dx + dy * dy > 1.5 * 1.5:
            self._dot_still_ref = (float(dot[0]), float(dot[1]))
            self._dot_still_since = now
            return False
        if (now - self._dot_still_since) < 1.0:
            return False
        # 命中：这是 NPC/静态斑点的假黄点。登记进 TTL 黑名单（同点 3px 内不重复加）。
        cx, cy = float(dot[0]), float(dot[1])
        self._frozen_dots = [(x, y, e) for x, y, e in self._frozen_dots
                             if abs(x - cx) > 3.0 or abs(y - cy) > 3.0]
        self._frozen_dots.append((cx, cy, now + self._dot_frozen_ttl))
        self._frozen_adds += 1
        self._dot_still_ref = None
        self._dot_still_since = 0.0
        if self._frozen_adds <= 5 or self._frozen_adds % 10 == 0:
            self.log(f"[locate] 黄点冻结判定：有移动指令但 1.0s 零位移 "
                     f"dot=({cx:.1f},{cy:.1f}) 候选={_ncand} → 加入排斥黑名单 TTL "
                     f"{self._dot_frozen_ttl:.0f}s（累计 {self._frozen_adds} 次，"
                     f"当前黑名单 {len(self._frozen_dots)} 个）")
        return True

    def run(self):
        if self.frame_source is None:
            self.cap = ScreenCapture(self.window, use_async_thread=False, prefer_wgc=True, max_fps=60)
        last_dets: List[Detection] = []
        n = 0
        prev_dot: Optional[tuple] = None
        while not self._stopped.is_set():
            if self._paused_evt.is_set():
                # C-301（SKILL.md Step 1/Phase 6）：接管休眠，零抓帧零 YOLO 推理
                self._resume_evt.wait(0.05)
                continue
            t0 = time.perf_counter()
            _loop_t0 = t0
            _t0 = time.perf_counter()
            frame = self.cap.capture_frame() if self.cap else self.frame_source()
            self._vision_stage("capture", (time.perf_counter() - _t0) * 1000)
            if frame is None:
                time.sleep(0.05)
                continue
            # C-173：给控制层（RopeSensor）复用本帧，避免它在 40Hz 里另起一次抓屏
            # 抢采集锁（实测能让一次 tick 阻塞 300ms+）。
            self._last_frame = frame
            self._last_frame_ts = time.perf_counter()
            self._sync_regions(frame.shape)     # C-187：屏蔽区随分辨率自适应
            n += 1
            self.frames = n
            # 小地图定位限频（canvas 匹配很贵）：最多 5Hz，其余帧复用
            _now = time.perf_counter()
            _do_locate = (_now - getattr(self, "_loc_cache_ts", 0.0)) >= 0.20
            # C-203：PathFSM 判出"定位冻结"时会请求重置 —— 让它当帧生效（不等 5Hz）。
            _reloc_pending = (int(getattr(self, "_relocate_req", 0))
                              != int(getattr(self, "_relocate_seen", 0)))
            if _reloc_pending:
                _do_locate = True
            dot_norm = (self._snapshot.dot_norm[0], self._snapshot.dot_norm[1])
            if _do_locate or getattr(self, "_loc_cache", None) is None:
                self._loc_cache_ts = _now
                _t1 = time.perf_counter()
                # 画面滚动量（1/8 灰度相邻帧平均绝对差，实测：镜头滚动 15~23 / 静止 ~4）
                # 用于"定位冻结看门狗"：镜头跟随时铭牌几乎不动，光看锚点会漏判。
                try:
                    _small = cv2.cvtColor(cv2.resize(frame, (170, 96)), cv2.COLOR_BGR2GRAY)
                    _prev_small = getattr(self, "_scene_prev", None)
                    self._scene_diff = (0.0 if _prev_small is None
                                        else float(cv2.absdiff(_small, _prev_small).mean()))
                    self._scene_prev = _small
                    self._scene_fresh = True          # 本帧的差分是新算的（5Hz）
                except Exception:
                    self._scene_diff = 0.0
                # C-203：消费 PathFSM 的重置请求（拉黑当前点 + 清先验 + 清偏移缓存），
                # 保证本帧就走"无先验 + 无偏移缓存"的全局重匹配。
                prev_dot, _did_relocate = self._consume_relocate(_now, prev_dot)
                res = self.tracker.detect(frame)
                box = getattr(res, "inner_box", None)
                loc = None
                if box:
                    bx, by, bw, bh = box
                    inner = frame[by:by + bh, bx:bx + bw]
                    # C-287：观测框尺寸突变（>25%）≈ 换图 → 静态背景证据全部作废
                    _prev_box = getattr(self, "_static_bg_box", None)
                    if (_prev_box is not None
                            and (abs(bw - _prev_box[0]) > 0.25 * max(1, _prev_box[0])
                                 or abs(bh - _prev_box[1]) > 0.25 * max(1, _prev_box[1]))):
                        self._static_bg.reset()
                    self._static_bg_box = (bw, bh)
                    # C-203：把"静态 NPC 点 + 动态冻结点"喂给黄点检测器，
                    # 从源头挡掉城镇里与玩家同色的 NPC 图标。
                    _exc, _frz = self._dot_exclude_pts(_now, box)
                    # C-287：静态背景黄块（任务灯泡/黄砖）并入排斥集——
                    # 时间维度证据（同一格驻留 ≥12s 且从未被采纳）单独取证。
                    _exc = _exc + [tuple(p) for p in self._static_bg.banned_pts(_now)]
                    dot = (find_player_dot(
                        inner, prev=prev_dot,
                        exclude_pts=_exc,
                        exclude_radius=float(getattr(self.locator,
                                                     "npc_exclude_radius", 4.0) or 0.0),
                        frozen_pts=_frz) if inner.size else None)
                    # C-287：喂时间维度证据——全部候选都参与计数；
                    # 被采纳的点及其 6px 邻域豁免（玩家站桩不会把自己ban掉）。
                    try:
                        self._static_bg.observe(
                            getattr(find_player_dot, "last_candidates", []) or [],
                            _now, accepted_xy=dot)
                    except Exception:
                        pass
                    _froze = self._track_dot_freeze(_now, dot)
                    if _froze:
                        # 咬住的假点已被拉黑 → 松掉先验，逼下一帧重新做全局挑选。
                        # 注意：本帧**不能**再走 `res.pixel_pos` 兜底 —— 那正是刚被
                        # 判死的同一个点，兜底会把结论原地推翻（黑名单就白加了）。
                        prev_dot = None
                        dot = None
                        self.locator.invalidate_offset_cache()
                        self._loc_cache = None
                        self._prefer_scrolled_until = _now + 2.0
                    if (not _froze and dot is None
                            and getattr(res, "is_detected", False) and res.pixel_pos):
                        dot = (float(res.pixel_pos[0]), float(res.pixel_pos[1]))
                    if dot is not None:
                        prev_dot = dot
                        _dn = (dot[0] / max(1, bw), dot[1] / max(1, bh))
                        loc = self.locator.locate_from_dot(frame, box, dot)
                        # C-187：整图缩略图（inner == canvas）下"滚动视口匹配"没有意义，
                        # 下面的慢路径接管与偏移缓存护栏全部跳过（否则只会白烧 20~40ms
                        # 并把世界坐标来回改）。
                        _mini_mode = str(getattr(self.locator, "minimap_mode", "") or "")
                        if _mini_mode and _mini_mode != getattr(self, "_mini_mode_logged", ""):
                            self._mini_mode_logged = _mini_mode
                            try:
                                _cw, _ch = self.locator.canvas_size
                                _xo = self.locator.resolve_x_offset()
                                _entry = self.locator.calibration_entry()
                            except Exception:
                                _cw = _ch = 0.0
                                _xo = 0.0
                                _entry = {}
                            _uncal = (_mini_mode == "full_thumb"
                                      and (not isinstance(_entry, dict)
                                           or _entry.get("x_offset") is None))
                            self.log(f"[locate] 小地图形态={_mini_mode} inner={bw}x{bh} "
                                     f"canvas={_cw:.0f}x{_ch:.0f} x_offset={_xo:.1f}"
                                     + ("（整图缩略图：跳过滑窗匹配，走线性换算）"
                                        if _mini_mode == "full_thumb" else "")
                                     + ("（该图未标定 x_offset：世界 X 只能同图内相对比较，"
                                        "跑 tools/calibrate_minimap.py 标定）" if _uncal else ""))
                        # 冻结善后：上一轮被判"世界坐标冻结"后的 3s 内，优先用**滚动视口匹配**
                        # （全局沿 x 滑动 + 多倍率，不会锁在旧偏移上）。只有与当前读数差 >80px
                        # 才接管，避免把正常读数换成低分结果。
                        if (_mini_mode != "full_thumb"
                                and time.perf_counter() < getattr(self, "_prefer_scrolled_until", 0.0)):
                            # C-166：带上"上一个滚动匹配结果"当位移先验（±450px 内优先），
                            # 重复纹理场景下可以把最佳峰从歧义拷贝拉回真实位置。
                            _sp = getattr(self, "_scrolled_prev", None)
                            _now_ts = time.perf_counter()
                            _fresh = (_sp if (_sp is not None and _now_ts - _sp[2] < 1.5)
                                      else None)
                            _hint = _fresh[0] if _fresh is not None else None
                            # C-189：纵向先验。超高地图各层 X 几乎一样，只给 X 先验
                            # 会把接管拉到"同一列的另一层"。
                            _hint_y = _fresh[1] if _fresh is not None else None
                            _prefer = None
                            if loc is not None and getattr(loc, "matched", False):
                                _prefer = getattr(loc, "platform_id", None)
                            if _prefer is None:
                                _prefer = self._snapshot.map_platform_id
                            try:
                                _rs = self.locator.locate_scrolled(
                                    frame, box, dot, min_score=0.45,
                                    hint_world_x=_hint, hint_world_y=_hint_y,
                                    prefer_pid=_prefer)
                            except Exception:
                                _rs = None
                            # 试探日志（每 1s 一条，只在冻结后的 3s 窗口内）：把"没接管"的
                            # 原因也记下来（matched/score/margin/与当前读数差多少），
                            # 否则现场只能看到"0 次接管"，不知道是分低还是被门控挡了。
                            if _now_ts - getattr(self, "_scrolled_dbg_ts", 0.0) >= 1.0:
                                self._scrolled_dbg_ts = _now_ts
                                if _rs is None:
                                    _d = "None"
                                else:
                                    _dw = (abs(float(_rs.world_x) - float(loc.world_x))
                                           if (loc is not None and getattr(loc, "matched", False))
                                           else -1.0)
                                    _d = (f"matched={int(bool(_rs.matched))} "
                                          f"score={_rs.score:.2f} margin={_rs.margin:.2f} "
                                          f"hint={int(bool(_rs.hint_used))} "
                                          f"wx={_rs.world_x:.0f} Δ={_dw:.0f}px")
                                self.log(f"[locate] 滚动匹配试探 {_d}")
                            if _rs is not None and getattr(_rs, "matched", False):
                                _m = float(getattr(_rs, "margin", 0.0))
                                _hint_used = bool(getattr(_rs, "hint_used", False))
                                # 安全门控：滚动匹配的分数普遍偏低（实测 0.46~0.55），
                                # 单帧接管可能把好坐标换成坏坐标。要求
                                #   ① 分数 ≥0.55，或 ≥0.48 且区分度 margin ≥0.10；
                                #   ② 与上一次滚动匹配结果差 <80px（连续一致），
                                #      或区分度够大（≥0.15，说明歧义峰已经拉开）。
                                _stable = (_sp is not None and _now_ts - _sp[2] < 1.5
                                           and abs(float(_rs.world_x) - _sp[0]) < 80.0)
                                _score_ok = (float(_rs.score) >= 0.55
                                             or (float(_rs.score) >= 0.48 and _m >= 0.10))
                                # 只有"够可信"的结果才更新位移先验：否则错误结果会
                                # 通过 hint 自我强化，把下一帧也拉到同一个歧义峰上。
                                if _score_ok:
                                    self._scrolled_prev = (float(_rs.world_x),
                                                           float(_rs.world_y), _now_ts)
                                _confirmed = _stable or _m >= 0.15
                                # 与"当前（已冻结的）读数"差多少：>0 表示确实换了位置
                                _dw = (abs(float(_rs.world_x) - float(loc.world_x))
                                       if (loc is not None and getattr(loc, "matched", False))
                                       else -1.0)
                                # 接管条件（C-166 真机修正）：**不再要求 Δ>80px**。
                                # 实测冻结时滚动匹配与冻结读数只差 40~76px（冻结刚开始，
                                # 旧偏移还没飘远），旧门槛直接把每一次都挡掉了 → 0 次接管。
                                # 这里的读数本来就已判定"不可信"，只要滚动匹配分数/区分度
                                # 过关就应当采用；Δ 只用于决定要不要记一次"接管"。
                                if _score_ok and _confirmed:
                                    # C-189：横/纵轴分开取舍 —— 纵向有自由度（超高地图）
                                    # 才采用 `_rs.world_y`，否则沿用当前 y。平台判定与
                                    # 连续性校验都在 `_adopt_scrolled()` 里统一做。
                                    _info = self._adopt_scrolled(loc, _rs, box, _sp, _now_ts)
                                    _prev_pid = _info.get("prev_pid")
                                    _new_pid = _info.get("new_pid")
                                    _hit = _info.get("hit")
                                    if _info.get("error"):
                                        self.log(f"[locate] 接管平台判定异常：{_info['error']}")
                                    if _info.get("y_rejected"):
                                        self.log(
                                            f"[locate] 滚动匹配纵向跳变 >600px"
                                            f"（疑似纵向重复纹理/刚传送）→ 本次只采纳横向修正，"
                                            f"y 沿用 {float(_rs.world_y):.0f}")
                                    elif (_info.get("allow_y")
                                          and not getattr(self, "_scrolled_y_logged", False)):
                                        self._scrolled_y_logged = True
                                        _ch = float(self.locator.canvas_size[1])
                                        self.log(
                                            f"[locate] 小地图纵向可滚动（canvas {_ch:.0f}px"
                                            f" × {float(getattr(_rs, 'scale', 1.0)):.2f}"
                                            f" > 视口 {bh}px）→ 接管时采用匹配出来的 world_y")
                                    # 平台身份变了（或没判出来）才记一行，避免刷屏；
                                    # 带上接管前后世界坐标 + 候选列表，现场可直接复盘。
                                    if _new_pid != _prev_pid or _new_pid is None:
                                        _cand = (_hit.cand_text() if _hit is not None
                                                 else "无候选（x 超出所有平台）")
                                        self.log(
                                            f"[locate] 接管平台 pid {_prev_pid}→{_new_pid}"
                                            f"{'（held 沿用）' if (_hit is not None and _hit.held) else ''}"
                                            f" world=({(float(loc.world_x) if loc is not None else 0):.0f},"
                                            f"{(float(loc.world_y) if loc is not None else 0):.0f})→"
                                            f"({float(_rs.world_x):.0f},"
                                            f"{float(_rs.world_y):.0f}) "
                                            f"resid={(None if _hit is None else round(float(_hit.resid)))} "
                                            f"cands=[{_cand}]")
                                    loc = _rs
                                    # 只有"真的改了位置"（Δ>20px）才续期 1s：让冻结没解除前
                                    # 滚动匹配继续提供真值；单纯"两张读数一致"不续期，
                                    # 3s 窗口到点就退回常规定位（否则会永久挂在慢路径上，
                                    # 实测 150s 内触发 91 次接管，其中大半没有实际修正）。
                                    if _dw < 0 or _dw > 20.0:
                                        self._prefer_scrolled_until = max(
                                            getattr(self, "_prefer_scrolled_until", 0.0),
                                            _now_ts + 1.0)
                                    # 把滚动匹配的 (offset, scale) 回灌成小地图快路径的起点：
                                    # 下一次 `locate_from_dot()` 直接在正确位置 ±20px 内搜索，
                                    # 不会又掉回"全局匹配 → 同一个歧义拷贝"的死循环
                                    # （实测：不回灌时 150s 内冻结 13 次，回灌后应显著下降）。
                                    try:
                                        _sc = float(getattr(_rs, "scale", 0.0) or 0.0)
                                        _off = getattr(_rs, "offset", None)
                                        if _sc > 0 and _off is not None:
                                            self.locator._last_offset = (float(_off[0]),
                                                                         float(_off[1]))
                                            self.locator._last_scale = _sc
                                            self.locator._last_scale_used = _sc
                                    except Exception:
                                        pass
                                    if _dw < 0 or _dw > 20.0:
                                        self._scrolled_hits += 1
                                        self._scrolled_agree_n = 0
                                        if self._scrolled_hits % 5 == 1:
                                            self.log(f"[locate] 滚动视口匹配接管 "
                                                     f"world=({_rs.world_x:.0f},{_rs.world_y:.0f}) "
                                                     f"pid={_rs.platform_id} "
                                                     f"score={_rs.score:.2f} margin={_m:.2f} "
                                                     f"hint={'Y' if _hint_used else 'N'} "
                                                     f"stable={'Y' if _stable else 'N'} "
                                                     f"Δ={_dw:.0f}px")
                                    else:
                                        # C-177：快路径已与滚动匹配一致（≤20px）→ 说明冻结
                                        # 实际已经解除，没必要继续每帧跑慢匹配（384×N 的模板
                                        # 匹配，占视觉线程 20~40ms）。连续 3 次一致就提前关窗，
                                        # 比等 3s 自然到期少烧 2~3s 的慢路径配额。
                                        self._scrolled_agree_n += 1
                                        if self._scrolled_agree_n >= 3:
                                            self._scrolled_agree_n = 0
                                            self._scrolled_early_exit = getattr(
                                                self, "_scrolled_early_exit", 0) + 1
                                            self._prefer_scrolled_until = 0.0
                                            self.log(
                                                f"[locate] 快/慢路径连续 3 次一致"
                                                f"（Δ={_dw:.0f}px≤20）→ 提前退出滚动匹配窗口"
                                                f"（第 {self._scrolled_early_exit} 次）")
                        # 一致性护栏：黄点几乎没动、世界坐标却跳了几百像素 → 说明小地图
                        # 匹配的快路径挂在了错的偏移上。清掉缓存偏移，强制走一次全局搜索。
                        _pw = getattr(self, "_prev_world", None)
                        if (_mini_mode != "full_thumb"
                                and loc is not None and getattr(loc, "matched", False) and _pw is not None
                                and abs(_dn[0] - dot_norm[0]) < 0.05
                                and abs(_dn[1] - dot_norm[1]) < 0.05
                                and (abs(loc.world_x - _pw[0]) > 500 or abs(loc.world_y - _pw[1]) > 500)):
                            self.locator._last_offset = None
                            loc2 = self.locator.locate_from_dot(frame, box, dot)
                            if loc2 is not None and getattr(loc2, "matched", False):
                                loc = loc2
                            self._world_reset = getattr(self, "_world_reset", 0) + 1
                        if loc is not None and getattr(loc, "matched", False):
                            self._prev_world = (float(loc.world_x), float(loc.world_y))
                            # 反向护栏（C-163）：小地图是滚动视口，角色横向移动时黄点在
                            # 框内几乎不动，快路径容易把"旧偏移"一路当成有效匹配，于是
                            # 世界坐标长期卡在同一个值（实测卡在 x=-192 达 150s，PathFSM
                            # 一直判"走位停滞"）。连续 8 次定位结果完全一样就清偏移缓存，
                            # 逼下一次走全局匹配（角色真站着不动时只多花一次慢匹配）。
                            _wkey = (round(float(loc.world_x)), round(float(loc.world_y)))
                            if _mini_mode == "full_thumb":
                                # 缩略图模式下"世界坐标不动"就是真的站着不动：
                                # 没有偏移缓存可清，清它只会白跑一次全局搜索。
                                self._world_key = _wkey
                                self._same_world_n = 0
                            elif _wkey == getattr(self, "_world_key", None):
                                self._same_world_n = getattr(self, "_same_world_n", 0) + 1
                                # C-204：加"画面确实在动"的前置条件。镜头跟随下角色横向
                                # 移动时背景会滚（`_scene_diff` 15~23），撞墙/爬绳抓空时
                                # 画面几乎静止（~4）。只在**画面在动**时把"世界坐标不动"
                                # 当成匹配挂死；否则就是把"角色真的没动"误判成黄点冻死，
                                # 清掉 prev 后反而跳到旁边的假点上（实测 nx 在 0.35↔0.56
                                # 之间来回跳）。
                                if self._same_world_n >= 8 and float(
                                        getattr(self, "_scene_diff", 0.0) or 0.0) >= 8.0:
                                    self._same_world_n = 0
                                    self.locator._last_offset = None
                                    # C-202：只清 locator 的 offset 不够 —— 本图小地图
                                    # 横向不滚动（inner 宽 == canvas 宽），world_x 全靠
                                    # 黄点位置表达。黄点检测一旦咬在静态斑点/NPC 上，
                                    # 会靠 `prev` 一路"连续"跟下去，world_x 恒定不变
                                    # （真机 -152 卡了 40s+，角色屏幕上却在走）。
                                    # 所以这里连 `prev_dot` 一起清，逼下一帧走
                                    # "离画面中心最近"的全局挑选。
                                    # C-204：独苗（只有 1 个黄点）时不清 `prev` ——
                                    # 没有第二个点可换，清了只会丢掉连续性窗口
                                    # 与 `max_jump` 约束，白让下一帧跳到别处。
                                    if int(getattr(find_player_dot,
                                                   "last_candidate_count", 0) or 0) >= 2:
                                        prev_dot = None
                                    self._world_revalidate = getattr(self, "_world_revalidate", 0) + 1
                                    if self._world_revalidate <= 3:
                                        self.log("[vision] 世界坐标连续 8 次完全相同 → "
                                                 "清偏移缓存 + 黄点先验，强制全局重匹配"
                                                 f"（候选={getattr(find_player_dot, 'last_candidate_count', 0)} "
                                                 f"全部={getattr(find_player_dot, 'last_candidates', [])} "
                                                 f"当前点=({_dn[0] * bw:.1f},{_dn[1] * bh:.1f}) "
                                                 f"scene_diff={float(getattr(self, '_scene_diff', 0.0) or 0.0):.1f}）")
                            else:
                                self._world_key = _wkey
                                self._same_world_n = 0
                        # C-179：1D 输入感知 Kalman —— 只平滑 world_x：
                        #   · 有测量：融合（>300px 跳变按传送直接吸附）；
                        #   · 黄点整帧丢失（loc=None）：按 cmd_dir 外推，别让上层
                        #     以为"人没动"而误触发卡住自救/回位；
                        #   · 爬绳：横向误差 ≤26px 直接钉在绳位上。
                        # 注意：外推结果的 matched 恒为 False，`locate_ok` 仍为 False，
                        # 所以 `_world_fence()` / `_edge_guard()` 不会被外推坐标驱动。
                        if getattr(self.locator, "_kf", None) is not None:
                            try:
                                _know = time.perf_counter()
                                _kdir = int(getattr(self, "cmd_dir", 0) or 0)
                                # C-301（SKILL.md Phase 1/2）：原子注入子帧横向点按脉冲
                                _tap_dx = self.consume_tap_impulse()
                                if abs(_tap_dx) > 1e-6:
                                    _apply_imp = getattr(self.locator, "apply_tap_impulse", None)
                                    if callable(_apply_imp):
                                        _apply_imp(_tap_dx)
                                if loc is None:
                                    _ex = self.locator.extrapolate_x(_know, _kdir)
                                    if _ex is not None:
                                        loc = LocateResult(
                                            matched=False, world_x=float(_ex),
                                            world_y=float(self._snapshot.world_y),
                                            platform_id=self._snapshot.platform_id,
                                            score=0.0, offset=(0.0, 0.0), inner_box=box,
                                            residual_px=None,
                                            degraded_reason="kf_extrap_only",
                                            kf_state="extrap")
                                        self._kf_only += 1
                                        self.locate_fail += 1
                                self.locator.filter_world_x(
                                    loc, now=_know,
                                    dir_cmd=_kdir,
                                    climbing=bool(getattr(self, "climbing", False)),
                                    rope_x=getattr(self, "climb_rope_x", None))
                            except Exception as _kfe:
                                if not getattr(self, "_kf_err_logged", False):
                                    self._kf_err_logged = True
                                    self.log(f"[locate] Kalman 滤波异常（已忽略）：{_kfe}")
                        dot_norm = _dn
                        # C-193：给 --preview 的画中画留一份最小定位快照。
                        # 只在这个 5Hz 定位分支里构造一次，其余帧复用同一引用，
                        # 40Hz 主循环零额外开销；字段全部是标量/小元组，不需要加锁。
                        try:
                            _cw, _ch = self.locator.canvas_size
                            self._mini_dbg = {
                                "mode": str(getattr(loc, "mode", "") or _mini_mode),
                                "inner_box": tuple(int(v) for v in box),
                                "dot": (float(dot[0]), float(dot[1])),
                                "dot_norm": (float(_dn[0]), float(_dn[1])),
                                "score": float(getattr(loc, "score", 0.0) or 0.0),
                                "matched": bool(getattr(loc, "matched", False)),
                                "offset": tuple(float(v) for v in
                                                (getattr(loc, "offset", None) or (0.0, 0.0))),
                                "scale": float(getattr(loc, "scale", 1.0) or 1.0),
                                "residual": getattr(loc, "residual_px", None),
                                "degraded": str(getattr(loc, "degraded_reason", "") or ""),
                                "kf": str(getattr(loc, "kf_state", "") or ""),
                                "world": (float(getattr(loc, "world_x", 0.0) or 0.0),
                                          float(getattr(loc, "world_y", 0.0) or 0.0)),
                                "canvas": (float(_cw), float(_ch)),
                                "inner": (float(bw), float(bh)),
                            }
                        except Exception:
                            self._mini_dbg = None
                self._vision_stage("tracker", (time.perf_counter() - _t1) * 1000)
                self._loc_cache = (box, loc, dot_norm)
            else:
                box, loc, dot_norm = self._loc_cache
                res = None
            h, w = frame.shape[:2]
            if self.detector is not None and n % self.yolo_every_n == 0:
                _t2 = time.perf_counter()
                # C-186：一次推理同时拿怪物 + 人物候选（人物不入 monsters 列表）
                _mons, _pls = self.detector.detect_split(frame)
                last_dets = _mons
                self._last_yolo_ts = time.perf_counter()
                if _pls or self._last_players:
                    self._last_players = _pls
                    self._last_players_ts = time.perf_counter()
                    if _pls:
                        self._players_seen = getattr(self, "_players_seen", 0) + len(_pls)
                self._vision_stage("yolo", (time.perf_counter() - _t2) * 1000)
            # C-282：YOLO 间隔帧的小 ROI 模板补帧
            self._fill_count = 0
            self._fill_cam_dx = None
            _cur_gray_nav = None
            if (self._fill_enabled and self.detector is not None and last_dets
                    and n % self.yolo_every_n != 0):
                try:
                    _tf = time.perf_counter()
                    cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    _cur_gray_nav = cur_gray
                    if self._prev_gray is not None:
                        last_dets, cam_dx = fill_detections(
                            cur_gray, self._prev_gray, last_dets,
                            pad=self._fill_pad, accept=self._fill_accept,
                            max_dets=self._fill_max)
                        self._fill_cam_dx = cam_dx
                        self._fill_count = len(last_dets)
                    self._prev_gray = cur_gray
                    self._vision_stage("fill", (time.perf_counter() - _tf) * 1000)
                except Exception:
                    self._prev_gray = None
            if n % 10 == 0:
                self._dialog_guard_once(frame, time.perf_counter())
            _tb = time.perf_counter()
            hp_ratio, mp_ratio, exp_ratio = read_bars(frame, self._bars_cfg, with_exp=True)
            self._vision_stage("bars", (time.perf_counter() - _tb) * 1000)
            anchor = self._snapshot.player_anchor
            ascore = self._snapshot.anchor_score
            _src_now = self._snapshot.anchor_source
            if self._anchor_locator is not None and n % 4 == 1:
                _t3 = time.perf_counter()
                ar = self._locate_player(frame, prev=anchor)
                _src = str(getattr(ar, "source", "") or "none")
                self._anchor_src[_src] = self._anchor_src.get(_src, 0) + 1
                # C-197：把锚点源回喂给 DualDetector 按需状态机——nametag* 稳定
                # 锚定期间不跑 player 模型（YOLO 槽位全让给怪物），连续 miss 达
                # 阈值才触发 player 兜底。非 DualDetector（单模型）无此方法，跳过。
                _notify = getattr(self.detector, "notify_anchor", None)
                if _notify is not None:
                    try:
                        _notify(_src if ar.matched else "")
                    except Exception:
                        pass
                _src_now = _src if ar.matched else _src_now
                # 防误锁 + 防跳变（C-166）：见 AnchorTracker 文档
                anchor, ascore, _aev = self._anchor_guard.update(ar, time.perf_counter())
                if _aev == "reset_miss":
                    self.log("[anchor] 连续 6 次定位失败 → 清空锚点，"
                             "下一轮重新全局定位（多峰值+中心偏好）")
                elif _aev.startswith("hold_jump"):
                    self._anchor_hold_n += 1
                    if self._anchor_hold_n <= 5 or self._anchor_hold_n % 20 == 0:
                        self.log(f"[anchor] 拒绝低分跳变 {_aev}（保持旧锚点）")
                elif _aev in ("jump_forced", "confirm", "accept_jump"):
                    self._anchor_log_n += 1
                    if self._anchor_log_n <= 5 or self._anchor_log_n % 20 == 0:
                        _p = getattr(ar, "peaks", 0)
                        self.log(f"[anchor] {_aev} anchor={anchor} score={ascore:.2f}"
                                 f" peaks={_p}")
                self._vision_stage("anchor", (time.perf_counter() - _t3) * 1000)
            # ---- 移动-坐标一致性看门狗（C-163 / D-124）----
            # 锚点在横向移动（累计 ≥40px）但世界 X 连续 1.5s 一点没变 → 说明快路径
            # 把旧滚动偏移当成了有效匹配。这里清偏移 + 清定位缓存，逼下一次走全局匹配。
            _loc_now = self._loc_cache[1] if getattr(self, "_loc_cache", None) else None
            # 只在"画面差分刚刷新"的那一帧判定（≈5Hz）：否则同一个差分值会被 40Hz 主循环
            # 重复计数，3 帧就能凑够 scene_hits，造成误触发（实机 17:54 已复现）。
            _fresh_now = bool(getattr(self, "_scene_fresh", False))
            self._scene_fresh = False
            # C-203：不再强依赖 `anchor is not None` —— 城镇里锚点很容易锁到 NPC/UI
            # 上而整段 miss，可"世界坐标冻结"依然成立（黄点咬住 NPC）。看门狗内部
            # 对 `anchor_x=None` 有降级路径（改看画面滚动帧数），不会误判。
            _has_evidence = (anchor is not None
                             or float(getattr(self, "_scene_diff", 0.0) or 0.0) > 0.0)
            if (_fresh_now and _has_evidence
                    and _loc_now is not None and getattr(_loc_now, "matched", False)):
                # C-326：控制层最近 1.2s 有没有真的按着方向/在爬绳 → 决定"画面差分"能不能当证据
                _now_wd = time.perf_counter()
                _moving_now = ((_now_wd - float(getattr(self, "last_move_cmd_at", 0.0))) <= 1.2
                               or getattr(self, "_vision_climb", None) is not None)
                if self._loc_watchdog.update(_now_wd,
                                             float(_loc_now.world_x),
                                             (float(anchor[0]) if anchor is not None else None),
                                             scene_diff=getattr(self, "_scene_diff", 0.0),
                                             world_y=float(_loc_now.world_y),
                                             anchor_y=(float(anchor[1]) if anchor is not None
                                                       else None),
                                             actively_moving=bool(_moving_now)):
                    self.locator.invalidate_offset_cache()
                    self._loc_cache = None
                    self._loc_cache_ts = 0.0          # 下一帧立刻重新定位（慢路径）
                    prev_dot = None                   # 黄点提示也一并重置，避免咬住同一个错点
                    self._loc_force_global = getattr(self, "_loc_force_global", 0) + 1
                    # 实机发现：只清偏移不够（全局匹配可能又落回同一个歧义位置），
                    # 因此随后 3s 改用"滚动视口匹配"做交叉验证（D-124）。
                    self._prefer_scrolled_until = time.perf_counter() + 3.0
                    self.log(f"[locate] 检测到世界坐标冻结，重置小地图缓存"
                             f"（{self._loc_watchdog.last_evidence}"
                             f"，第 {self._loc_force_global} 次）")
            span = self._snapshot.platform_span
            if anchor is not None and n % 12 == 0:
                _tp = time.perf_counter()
                ps = probe_platform(frame, anchor)
                self._vision_stage("probe", (time.perf_counter() - _tp) * 1000)
                if ps is not None:
                    span = (ps.left, ps.right, ps.surface_y)
                    self._span_ts = time.perf_counter()
                elif self._span_ts and time.perf_counter() - self._span_ts > 1.0:
                    # C-181：probe 偶发失败不要立刻把 span 清成 None（旧实现每 12 帧一次
                    # 无条件覆盖，只要连续失败就永久丢区间）；角色会移动，所以最多留 1.0s。
                    span = None
                    self._span_ts = 0.0
            _t_mid = time.perf_counter()
            cur_pid = self._snapshot.map_platform_id
            bounds = self._snapshot.platform_bounds
            dead = self._snapshot.dead
            _hp_now = hp_ratio
            _need_death = (_hp_now is None) or (_hp_now < 0.15)
            if n % 30 == 0 and _need_death:
                try:
                    if self._death is None:
                        from src.vision.death_dialog_detector import DeathDialogDetector
                        self._death = DeathDialogDetector()
                    _td = time.perf_counter()
                    dead = bool(self._death.detect(frame))
                    self._vision_stage("death", (time.perf_counter() - _td) * 1000)
                except Exception:
                    _t_mid = time.perf_counter()
            cur_pid = self._snapshot.map_platform_id
            bounds = self._snapshot.platform_bounds
            if anchor is not None and n % 6 == 0 and self.graph is not None:
                wx_est = (loc.world_x if (loc is not None and loc.matched)
                          else (world_x_from_norm(dot_norm[0], *self.map_x_range)
                                if self.map_x_range else None))
                wy_est = (float(loc.world_y) if (loc is not None and loc.matched)
                          else (float(self._snapshot.world_y)
                                if getattr(self._snapshot, "locate_ok", False) else None))
                _t4 = time.perf_counter()
                info = identify_platform(self.graph, frame, anchor, wx_est, w,
                                         prev_y=wy_est, prefer_pid=cur_pid)
                self._vision_stage("platform", (time.perf_counter() - _t4) * 1000)
                if info is not None:
                    cur_pid = info.platform_id
                    bounds = (info.left_screen, info.right_screen, info.source)
            # C-282：独立视觉朝向估计（~1s 节流）。击退/被撞/转身被外力改变时，
            # 指令记忆的 facing 会背身空打 —— 帽子左右模板分数是独立于移动指令
            # 的第二信源。挥刀帧可能遮挡帽子（main_view_detector 教训），所以
            # 只在分数足够且控制层连续确认后才翻转，不单帧采信。
            if (self._facing_enabled and self._hero_locator is not None
                    and self._hero_locator.available and _now >= self._facing_next_at):
                self._facing_next_at = _now + self._facing_period
                try:
                    _pose = self._hero_locator.find(frame, prev=anchor)
                    _hat_max = max(float(getattr(_pose, "hl_s", 0.0) or 0.0),
                                   float(getattr(_pose, "hr_s", 0.0) or 0.0))
                    if getattr(_pose, "facing", None) and _hat_max >= 0.55:
                        self._visual_facing = str(_pose.facing)
                        self._visual_facing_conf = _hat_max
                    else:
                        self._visual_facing = None
                        self._visual_facing_conf = 0.0
                except Exception:
                    self._visual_facing = None
            dead = self._snapshot.dead
            self._vision_stage("loop", (time.perf_counter() - _loop_t0) * 1000)
            # C-326：跨层跳变二次确认（#1/#2/#9/#13 的 X 几乎一样，单帧跳层会让
            # PathFSM 规划出"从别的层出发"的无效路线）。第一帧挂起、第二帧一致才采信。
            _pub_ok = bool(loc is not None and getattr(loc, "matched", False))
            _pub_wx = float(loc.world_x) if _pub_ok else None
            _pub_wy = float(loc.world_y) if _pub_ok else None
            if _pub_ok:
                try:
                    _jy = float(getattr(self, "jump_guard_y_px", 0.0) or 0.0)
                    _pv = getattr(self, "_last_pub_world", None)
                    if _jy > 0.0 and _pv is not None:
                        _need, _pend = jump_needs_confirm(
                            _pv[0], _pv[1], (_pub_wx, _pub_wy), time.perf_counter(),
                            y_px=_jy, x_px=float(getattr(self, "jump_guard_x_px", 500.0) or 0.0),
                            pending=getattr(self, "_pending_jump", None))
                        self._pending_jump = _pend
                        if _need:
                            _pub_ok = False          # 本帧不采信（沿用旧坐标）
                            _nowj = time.perf_counter()
                            if _nowj - float(getattr(self, "_jump_log_at", 0.0)) >= 1.0:
                                self._jump_log_at = _nowj
                                self.log(f"[locate] 抑制跨层跳变 → ({_pub_wx:.0f},{_pub_wy:.0f})"
                                         f"（旧 ({_pv[0][0]:.0f},{_pv[0][1]:.0f})）等下一帧确认")
                except Exception:
                    pass
            if _pub_ok:
                self._last_pub_world = ((_pub_wx, _pub_wy), time.perf_counter())

            # C-364：高低频微观融合（Zero extra YOLO：复用当帧 player_anchor + 补帧/背景相机位移）
            _nav_vx = 0.0
            _nav_conf = 0.55 if _pub_ok else 0.0
            _nav_reg = "minimap_only" if _pub_ok else "stale"
            _upd_micro = getattr(self.locator, "update_micro_nav", None)
            if callable(_upd_micro):
                try:
                    _micro_anchor_ok = self._micro_anchor_usable(
                        anchor, _src_now, float(ascore or 0.0)
                    )
                    _cam_dx_nav: Optional[float] = (
                        float(self._fill_cam_dx) if self._fill_cam_dx is not None else None
                    )
                    if getattr(self.locator, "nav", None) is not None and _micro_anchor_ok:
                        if _cur_gray_nav is None:
                            _cur_gray_nav = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        if _cam_dx_nav is None and self._nav_prev_gray is not None:
                            _cam_dx_nav = estimate_bg_cam_dx(
                                _cur_gray_nav, self._nav_prev_gray, exclude_anchor=anchor)
                        self._nav_prev_gray = _cur_gray_nav
                    _ns_now = _upd_micro(
                        time.perf_counter(),
                        anchor_x=(float(anchor[0]) if _micro_anchor_ok else None),
                        anchor_score=(float(ascore or 0.0) if _micro_anchor_ok else 0.0),
                        cam_dx_screen=_cam_dx_nav,
                        frame_w=float(w),
                        world_y=_pub_wy,
                        dir_cmd=int(getattr(self, "cmd_dir", 0) or 0),
                    )
                    if _ns_now is not None:
                        if (
                            _pub_ok
                            and _ns_now.micro_active
                            and getattr(loc, "kf_state", "") != "snap"
                            and abs(float(_ns_now.world_x) - float(_pub_wx)) <= 24.0
                        ):
                            _pub_wx = float(_ns_now.world_x)
                        _nav_vx = float(_ns_now.vx)
                        _nav_conf = float(_ns_now.confidence)
                        _nav_reg = str(_ns_now.regime)
                except Exception:
                    pass

            with self._lock:
                self._snapshot = Snapshot(
                    ts=time.perf_counter(),
                    world_x=_pub_wx if _pub_ok else self._snapshot.world_x,
                    world_y=_pub_wy if _pub_ok else self._snapshot.world_y,
                    platform_id=(loc.platform_id if (loc and loc.matched) else self._snapshot.platform_id),
                    monsters=list(last_dets),
                    infer_ms=float(self.detector.last_infer_ms) if self.detector is not None else 0.0,
                    frame_hw=(h, w),
                    dot_norm=dot_norm,
                    locate_ok=bool(_pub_ok),
                    dead=dead,
                    player_anchor=anchor,
                    anchor_score=ascore,
                    anchor_source=_src_now,
                    hp_ratio=hp_ratio,
                    mp_ratio=mp_ratio,
                    exp_ratio=exp_ratio,
                    platform_span=span,
                    map_platform_id=cur_pid,
                    platform_bounds=bounds,
                    minimap=self._mini_dbg,
                    fill_dx=self._fill_cam_dx,
                    filled_count=int(self._fill_count),
                    visual_facing=self._visual_facing,
                    visual_facing_conf=float(self._visual_facing_conf),
                    yolo_ts=float(getattr(self, "_last_yolo_ts", 0.0) or 0.0),
                    world_vx=float(_nav_vx),
                    nav_confidence=float(_nav_conf),
                    nav_regime=str(_nav_reg),
                )
                if loc is None:
                    self.locate_fail += 1
            sleep = self.interval - (time.perf_counter() - t0)
            if sleep > 0:
                time.sleep(sleep)
        if self.cap:
            self.cap.release()


# ---------------- 控制线程 ----------------
class ControlWorker(threading.Thread):
    # C-289：RECOVER 期间**世界坐标长时间丢失**的受控脱困（`SKILL.md` Phase 8 死锁兜底）。
    # 实机 `grind_20261207_125002.log` 12:53:05 起：贴边掉出平台 → 黄点匹配分低于阈值
    # → `world_fn` 恒 None → RECOVER 原地罚站；画面静止又让匹配分永远上不去（死锁）。
    WORLD_LOST_ESCAPE_SEC = 4.0      # 丢坐标超过这么久才动手（正常丢帧不打扰）
    WORLD_ESCAPE_PULSE_SEC = 0.15    # 脱困位移脉冲时长
    WORLD_ESCAPE_SETTLE_SEC = 0.4    # 脉冲后停稳（等定位收敛）
    WORLD_ESCAPE_MAX_TRIES = 5       # 最多 5 轮（C-290：3 轮不够，挂绳时横向脉冲完全无效）
    # C-290：脱困动作**按轮次升级**。实机 `grind_20261207_134033.log` 连发 15 次
    # `脱困脉冲 right 150ms` 一次都没把坐标救回来 —— 因为角色挂在绳/梯上时
    # 纯横向键被吸附吃掉，画面根本不动。必须能"跳一下"或"上下绳"。
    WORLD_ESCAPE_PLAN = ("move", "move_jump", "up", "move_jump", "down_jump")
    # C-294：点画面恢复键盘焦点（`_click_game_view`）改为**非阻塞 + 冷却**。
    # 实机 `logs/grind_20261207_172043.log`：`_check_stuck` 每 1.2s 调一次，
    # 每次 `time.sleep(0.25)` + 拟人分段移动（长距离现在要 1.5s）→
    # `[control] tick` 峰值 813/840ms，而 40Hz 主环的预算是 25ms。
    FOCUS_CLICK_COOLDOWN_SEC = 9.0   # 同一次自救里不重复点画面（cfg: focus_click_cooldown_sec）
    FOCUS_CLICK_SETTLE_SEC = 0.25    # 点完再等客户端切回游戏内输入上下文（cfg: focus_click_settle_sec）
    # C-295：自动鼠标点击总开关（cfg: grind.focus_click_mode）。默认 **off**：
    # 驱动级注入是全局的，点击会把用户正在操作的鼠标抢走（刷网页/聊 QQ 时尤其烦），
    # 且旧实现点完光标还留在 `(0,0)`（见 `interception_driver.click_client` C-295）。
    #   off     —— 从不点。主环一行不碰鼠标，窗口焦点交给人工（推荐）
    #   startup —— 只在启动首次恢复键盘焦点时点一次，`_check_stuck` 不再点
    #   auto    —— 保留 C-294 的冷却 + 后台线程节流（老行为）
    FOCUS_CLICK_MODE = "off"
    FOCUS_CLICK_MODES = ("off", "startup", "auto")

    def __init__(self, vision: VisionWorker, driver: Any, graph: Any, cfg: Dict[str, Any],
                 dry_run: bool = False, stop_hotkey: int = 0x7B, log=print):
        super().__init__(daemon=True, name="control")
        self.vision = vision
        self.driver = driver
        self.graph = graph
        self.cfg = cfg
        self.dry_run = dry_run
        self.stop_hotkey = stop_hotkey      # VK_F12 = 0x7B
        self.log = log
        self._stopped = threading.Event()
        self.last_exception: Optional[BaseException] = None
        self.last_traceback: str = ""
        self.state = "IDLE"
        self.facing = "right"
        self.patrol_dir = "right"
        self._last_attack = 0.0
        self._last_walk_log = 0.0
        self._stuck_mark: Optional[tuple] = None
        self._stuck_hits = 0
        self.no_move_events = 0
        self._mode_switched = False
        self._focus_click_done = False
        # C-295：自动鼠标点击模式（off/startup/auto），默认 off —— 不抢用户鼠标
        self.focus_click_mode = self._norm_focus_click_mode(cfg.get("focus_click_mode"))
        self._focus_click_boot_done = False   # startup 模式：启动那次是否已用掉
        # C-294：`_click_game_view` 非阻塞化 —— 主环只做时间戳记账，点击交后台线程
        self._focus_click_at = 0.0        # 上次真正排入点击的时刻（冷却基准）
        self._focus_click_busy = False    # 后台正在点：这段时间内不发移动键
        self._focus_settle_until = 0.0    # 点完后等客户端切回输入上下文的窗口
        self._focus_click_count = 0       # 实际排入次数（诊断用）
        self._focus_click_skip = 0        # 被冷却/占用挡掉的次数
        self._focus_click_q = None        # 懒创建的容量 1 队列（请求会合并）
        self._focus_click_thread = None
        self._focus_click_dispatch = None  # 测试注入：fn(reason)，不走线程
        self._held_dir = None
        self._pending_release = []      # C-173：非阻塞点按的"待松开"队列 [(at, key)]
        self._pending_actions = []      # C-173：延迟动作队列 [(at, fn)]（卡住自救用）
        self._turn_guard_until = 0.0
        self.actions = 0
        acfg = (cfg.get("attack") or {})
        self.attack_params = AttackParams(
            front=int(acfg.get("front", 200)), back=int(acfg.get("back", 40)),
            up=int(acfg.get("up", 150)), down=int(acfg.get("down", 40)),
            two_way=bool(acfg.get("two_way", False)),
            min_targets=int(acfg.get("min_targets", 1)),
            mode=str(acfg.get("mode", "aabb")))
        self.last_box = None
        # C-240：攻击键长按模式状态（"hold"=有怪按住不放 + 偶尔拟人松开重按）
        self._holding_attack: bool = False
        self._held_attack_key = None
        # C-261：职业（冰雷走原逻辑；弓手 = 近战推怪优先，无近战怪再远程）
        self.job: str = str(cfg.get("job") or "ice_lightning").strip().lower()
        self._push_cd_until: float = 0.0
        # C-265 / C-363：冰雷远距与落点预演瞬移
        self._tp_cd_until: float = 0.0
        self._tp_settle_until: float = 0.0
        self._tp_sent_at: float = 0.0
        self._tp_sent_snap_ts: float = 0.0
        self._tp_sent_yolo_ts: float = 0.0
        self._tp_origin_wx: Optional[float] = None
        self._tp_expected_dir: str = ""
        self._tp_expected_dist: float = 0.0
        self._tp_total: int = 0
        # C-363：L3 宽屏折返冷却 + L4 在线出怪热力
        self._l3_turnback_cd_until: float = 0.0
        self._heatmap = None
        # C-262：当前生效技能的 AttackParams（空窗宽限/last_box 用）
        self._active_skill_params = None
        # C-260：单攻/群攻技能槽（缺省完全退回 attack_key + attack 老逻辑）
        self._active_attack_key: str = ""      # 当前生效的技能键（空=用 attack_key）
        # C-281：当前生效技能的种类（aoe / single / rear_single / push / ""），
        # 用于"单体打到一半，群攻条件达成 → 等 CAST_LOCK 结束再切"。
        self._active_skill_kind: str = ""
        self._aoe_cd_until: float = 0.0        # 群攻冷却到期时刻
        self._attack_repress_at: float = 0.0     # 下一次拟人松手时刻
        self._attack_resume_at: float = 0.0      # 松手后等待重新按下的时刻
        self._attack_burst_left: int = 0         # 本次松手后还要补几次短点按
        self._attack_burst_at: float = 0.0
        self._recover_clear_cd: float = 0.0      # C-243：回位清路冷却
        self._recover_clear_total: int = 0
        self._attack_last_hit_at: float = 0.0    # C-244：最后一次盒内命中（空窗宽限用）
        # C-246：左右不对称 margin（缺省回退 fence_margin_px）+ map_id + CLI 覆盖
        try:
            self.fence_left_margin = int(cfg.get("fence_left_margin_px") or 0)
            self.fence_right_margin = int(cfg.get("fence_right_margin_px") or 0)
        except (TypeError, ValueError):
            self.fence_left_margin = 0
            self.fence_right_margin = 0
        try:
            self._fence_override = cfg.get("_fence_override_pending")
            self._fence_override_pid = None      # 首帧用当前平台
        except Exception:
            self._fence_override = None
        self._wfence_active: bool = False        # C-245：世界围栏回撤滞回
        self._wfence_pid = None                  # C-249：锁定触发围栏的平台
        # C-330：围栏看门狗（掉层确认 / 最长持续时间）
        self._wfence_started_at = 0.0            # 本次 FENCE 进入时刻
        self._fence_off_since = None             # 稳定落在非锁定平台的起始时刻
        self._fence_fell_why = ""                # 判定理由（写日志用）
        # C-334：战斗→追击过渡 + 同向点按去重
        self._chase_gap_until: float = 0.0
        self._chase_preroll_dir: Optional[str] = None
        self._chase_preroll_at: float = 0.0
        self._chase_preroll_done: bool = False
        self._dir_tapped_at: float = 0.0
        self._fence_y_bias = None                # C-330：自校准"平台面-脚底"偏差
        self._fence_y_bias_n = 0                 # 基线样本数
        # C-331：ATTACK "段"计数 —— 300~420ms 连发下限只拦跨段补发，同段内尊重配置间隔
        self._attack_episode = 0
        self._skill_last_episode = -1
        # C-258：暂停（F9 边沿切换，可配置 VK）
        self.paused: bool = False
        # C-264：暂停/恢复热键统一为 F10（0x79）；F9 交给控制台做"启动"
        self._pause_hotkey_vk = int(cfg.get("pause_hotkey_vk", 0x79) or 0x79)
        self._pause_key_prev: bool = False
        self._pause_log_at: float = 0.0
        # C-286 修复：这里原来有一段"重复初始化"把上面 1459-1469 行刚从 cfg 读出的
        # fence_left_margin / fence_right_margin / _fence_override 全部清回 0/None，
        # 导致 config.json 的左右独立边距与 CLI --fence-bounds **永远不生效**。
        # 已删除——保留下面这些真正需要初始化的字段。
        self._fence_released_at = 0.0
        self._recover_clear_last_at = 0.0
        self._recover_clearing: bool = False      # C-249：正在绳旁清场
        self._recover_clear_started_at: float = 0.0
        self._recover_clear_until: float = 0.0
        self._recover_clear_idle_since: float = 0.0
        self._recover_clear_next_tap: float = 0.0
        # C-246 / C-382：map_id 用于 custom_fence_bounds 与 RopeSensor 专属绳梯模板加载
        try:
            _mid = cfg.get("map_id")
            if _mid in (None, "", 0, "0") and self.graph is not None:
                _gmid = getattr(self.graph, "map_id", None)
                if _gmid not in (None, "", 0, "0"):
                    _mid = _gmid
            self.map_id = None if _mid in (None, "", 0, "0") else str(_mid)
        except Exception:
            self.map_id = None
        # C-238：需要从攻击目标里排除的类别（模型里有 dying/drop 等时自动生效）。
        # 关键词命中即排除：dead/dying/die/drop/尸体/掉落/特效/effect
        try:
            _names = []
            for _src in (self.cfg.get("_detector_names"), self.cfg.get("_dual_names")):
                if isinstance(_src, dict):
                    _names.extend(str(v) for v in _src.values())
            _kw = ("dead", "dying", "die", "drop", "corpse", "尸体", "掉落", "特效", "effect")
            self._filter_class_names = sorted(
                {n for n in _names if any(k in n.lower() for k in _kw)})
            self.dbg["filter_classes"] = list(self._filter_class_names)
        except Exception:
            self._filter_class_names = []
            try:
                self.dbg["filter_classes"] = []
            except Exception:
                pass
        # C-281：可选——死怪/掉落类的 **class_id** 黑名单（类别名不带 dying 关键词时兜底）。
        try:
            self._filter_class_ids = tuple(int(x) for x in (cfg.get("death_class_ids") or []))
        except (TypeError, ValueError):
            self._filter_class_ids = ()
        # C-281：技能选择结果缓存 + "等待施法锁后切群攻"日志节流
        self._last_choice: Optional[SkillChoice] = None
        self._defer_log_at: float = 0.0
        # C-282：视觉朝向纠偏 + 接管冻结状态
        self._vf_streak: int = 0
        self._override_active: bool = False
        # C-193：--preview 用的控制快照。只放标量/小元组，控制线程每 tick 直接赋值，
        # 读侧（DebugViewer 线程）只读不写 —— GIL 下 dict 赋值是原子的，不需要锁。
        self.dbg: Dict[str, Any] = {}
        # C-207：控制 tick 分段耗时（只统计当 tick，超预算时留证）
        self._prof: Dict[str, float] = {}
        self._worst_prof: Any = None
        self.human = Humanizer()          # 拟人化节奏
        self.climb_sess = None            # 非阻塞爬绳会话（P0）
        self.path_fsm = None              # 非阻塞跨层路径状态机（P0）
        # ---- 跨层 / 巡逻依赖（P0/P1）----
        self._map_probe = None
        self._world_fn = self._snapshot_world
        # 模式：patrol（单平台巡逻，默认） / map（全图寻怪）
        self.grind_mode = str(cfg.get("mode") or "patrol").lower()
        _sw = (cfg.get("auto_switch") or {})
        self.auto_switch_enabled = bool(_sw.get("enabled", False)) and self.grind_mode == "map"
        self.auto_switch_idle = float(_sw.get("idle_sec", 12.0) or 12.0)
        self.auto_switch_fast_leave = float(
            _sw["fast_leave_sec"] if _sw.get("fast_leave_sec") is not None else 3.0)
        self.auto_switch_revisit_cd = max(0.0, float(
            _sw["revisit_cooldown_sec"] if _sw.get("revisit_cooldown_sec") is not None else 6.0))
        self.auto_switch_fail_backoff = max(0.0, float(
            _sw["fail_backoff_sec"] if _sw.get("fail_backoff_sec") is not None else 20.0))
        self.auto_switch_starve_cap = max(1.0, float(
            _sw["starve_cap_sec"] if _sw.get("starve_cap_sec") is not None else 30.0))
        self.auto_switch_w_mob = float(
            _sw["w_mob"] if _sw.get("w_mob") is not None else 2.0)
        self.auto_switch_w_starve = float(
            _sw["w_starve"] if _sw.get("w_starve") is not None else 0.25)
        self.auto_switch_w_cost = float(
            _sw["w_cost"] if _sw.get("w_cost") is not None else 1.0)
        # C-333：单台最长驻留（超过就强制换台，即使本台还在刷怪）
        self.auto_switch_max_stay = max(0.0, float(
            _sw["max_stay_sec"] if _sw.get("max_stay_sec") is not None else 30.0))
        # C-333：评分里的"反往返"与"最近去过"惩罚权重
        self.auto_switch_w_pingpong = max(0.0, float(
            _sw["w_pingpong"] if _sw.get("w_pingpong") is not None else 2.5))
        self.auto_switch_w_recency = max(0.0, float(
            _sw["w_recency"] if _sw.get("w_recency") is not None else 1.5))
        self.auto_switch_platforms = [int(x) for x in (_sw.get("platforms") or [])]
        self._sw_index = 0
        self._sw_init_ts: float = time.perf_counter() - self.auto_switch_starve_cap
        self._sw_last_visited_ts: Dict[int, float] = {}
        self._sw_cooldown_until: Dict[int, float] = {}
        self._sw_fail_backoff_until: Dict[int, float] = {}
        self._sw_fail_counts: Dict[int, int] = {}
        self._sw_target_pid: Optional[int] = None
        self._last_target_at = time.perf_counter()
        # C-333：单台驻留计时（平台变化即刷新）+ 换台公平性历史
        self._stay_pid: Optional[int] = None
        self._stay_since: float = 0.0
        self._sw_prev_pid: Optional[int] = None
        self._sw_history: List[int] = []
        # 参考 03：最优目标锁定 + 防抖保持（Hold Latch）
        self._target_lock = None
        self._target_hold = float(cfg.get("target_hold_sec", 0.8) or 0.8)
        self._target_switch_margin = float(cfg.get("target_switch_margin_px", 90) or 90)
        # ---- C-178：抗震荡战斗锁（真机 47 次换向 / 2min 的根因）----
        # 目标选择只有"位置粘性"没有"时间粘性"：左右各一只怪时最近怪每帧换边，
        # dx 变号 → _hold_dir 折返；出招后立刻被反向移动打断。
        # ChaseLock 给"追击方向"加上 TTL 锁定 / 预算 / 放弃冷却 / 施法锁。
        _cb = (cfg.get("combat") or {})
        self.chase_lock_ttl = float(_cb.get("chase_lock_ttl_sec", 1.0) or 1.0)
        self.chase_budget = float(_cb.get("chase_budget_sec", 2.5) or 2.5)
        self.chase_abort_cd = float(_cb.get("chase_abort_cooldown_sec", 0.8) or 0.8)
        self.cast_lock_ms = float(_cb.get("cast_lock_ms", 220) or 220)
        self.chase_switch_margin = float(_cb.get("switch_margin_px", 90) or 90)
        self._chase = ChaseLock(ttl=self.chase_lock_ttl, budget=self.chase_budget,
                                abort_cd=self.chase_abort_cd, cast_ms=self.cast_lock_ms,
                                log=log)
        self._turn_blocked = 0            # 被施法锁/追击锁挡下的换向次数
        self._turn_block_log_at = 0.0
        self._chase_cd_skips = 0
        self._chase_side_empty_n = 0      # C-182：锁定侧连续空帧计数（≥5 才解锁）
        pcfg = (cfg.get("patrol") or {})
        self.use_random_patrol = bool(pcfg.get("use_random", True))
        self._patrol_index = 0
        self._patrol_target = None
        self._patrol_variant = 0
        self._variant_left = 0
        # —— C-325：锚点巡逻范围（以当前位置为中点 / 虚拟围栏）——
        # 只在 grind.mode == "patrol" 生效（见 `_anchor_mode()`），避免与 map 模式切层改 home_pid 冲突。
        self.patrol_range_mode = str(cfg.get("patrol_range_mode") or "platform").strip().lower()
        self.patrol_left_range_px = max(40, int(cfg.get("patrol_left_range_px", 220) or 220))
        self.patrol_right_range_px = max(40, int(cfg.get("patrol_right_range_px", 220) or 220))
        self.anchor_lock_stable_sec = max(0.1, float(cfg.get("anchor_lock_stable_sec", 0.4) or 0.4))
        self.anchor_lock_eps_px = max(2.0, float(cfg.get("anchor_lock_eps_px", 12) or 12.0))
        self._anchor_center_x: Optional[float] = None   # 锁定的中点（world x）
        self._anchor_pid: Optional[int] = None          # 中点绑定平台（= home_pid）
        self._anchor_cand_x: Optional[float] = None     # 稳定判定的候选坐标
        self._anchor_cand_since = 0.0
        self._anchor_reset_req = False                  # 网页/CLI「以当前位置设为中点」请求
        self._fence_jitter = 0
        self._edge_margin_rand = 70.0
        self._dwell_until = 0.0
        self._patrol_target_norm = None
        self._last_patrol_norm = 0.5
        self._fidget_at = 0.0
        self._jump_at = 0.0
        self._move_ready_at = 0.0
        self._turn_pending_dir = None
        self._turn_pending_at = 0.0
        self._last_turn_gap = None
        self._home_candidate = None
        self._home_candidate_since = 0.0
        self._recover_since = None
        self._recover_cooldown_until = 0.0
        self._recover_fail = 0
        # C-289：RECOVER 期间"世界坐标长时间丢失"的受控脱困状态
        self._world_lost_since: Optional[float] = None
        self._world_escape_tries = 0
        self._world_escape_release_at = 0.0
        self._world_escape_until = 0.0
        self._world_escape_warned = False
        self._world_escape_keys: List[str] = []   # C-290：本轮脱困按住中的键
        # C-168：平台身份的"上一帧"记忆。重叠平台（本图 #6/#7 层高差 64px、接受阈值 60px）
        # 上必须靠它做滞回，否则 y 抖 5px 就会在两层之间来回翻，误触 RECOVER。
        self._pid_prev = None
        self._pid_hold_logged = 0
        self._recover_active = False
        self._recover_path_started = False
        # 换向挂起（Humanizer.turn_gap）与回位状态机字段
        self._turn_pending_at = 0.0
        self._last_turn_gap = None
        self._home_candidate = None
        self._turn_pending_dir = None
        self._home_candidate_since = 0.0
        self._recover_cooldown_until = 0.0
        try:
            from src.engine.rope_climber import RopeClimber
            self._climber = RopeClimber(driver, getattr(vision, "cap", None),
                                        locator=self._climb_locator(),
                                        jump_key=str(cfg.get("jump_key", "space")))
            self._climber.graph = graph
            self._climber.feet_offset_world = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)
        except Exception as _exc:
            self._climber = None
            log(f"[path] climber 初始化失败：{_exc}")
        # 药线随机化：C-310 改为每 10~20 分钟周期漂移 + 冷却微抖动（时间戳驱动）
        self._hp_thr_rand = None
        self._mp_thr_rand = None
        self._pot_thr_refresh_at: float = 0.0
        self._pot_cd_rand: Optional[float] = None
        # C-310：非阻塞摸鱼、战斗收手惯性、长距追怪短跳时间戳状态
        self._fidget_until: float = 0.0
        self._attack_grace_extra_ms: float = 0.0
        self._attack_finish_swung: bool = False
        self._approach_jump_cd_until: float = 0.0
        self._approach_jump_check_at: float = 0.0
        # —— 平台巡逻 / 虚拟围栏参数（参考 PlatformPatrolFSM 的 POSITIONING+DWELLING）——
        self.fence_margin = int(cfg.get("fence_margin_px", 40))
        # 拟人：围栏宽度与折返点每轮都带随机容差，不在同一像素折返
        self._fence_jitter = 0
        self._edge_margin_rand = float(cfg.get("patrol_edge_margin", 70))
        self.patrol_positions = [float(p) for p in (cfg.get("patrol_positions") or [0.5])]
        dwell = cfg.get("dwell_sec") or [3, 8]
        self.dwell_range = (float(dwell[0]), float(dwell[1]))
        self.arrive_tolerance = int(cfg.get("arrive_tolerance_px", 30))
        self.center_band_ratio = float(cfg.get("center_band_ratio", 0.5))
        self._fence_target = None
        self.home_pid: Optional[int] = None
        self._last_recover_at = 0.0
        self._home_bounds = None
        self._home_bounds_at = 0.0
        # 平台边界缓存：只接受通过 sanity check 的区间；拿不到新值时用它兜底，
        # 拿不到任何可信值就**原地停稳**，禁止回退到整屏 [60, w-60]（会走下平台，D-121）
        self._last_good_bounds = None
        self._last_good_bounds_at = 0.0
        self._wfence_dir = None
        self._wfence_at = None
        self._bounds_fallback_sec = float(cfg.get("bounds_fallback_sec", 2.0) or 2.0)
        self._no_bounds_logged_at = 0.0
        self._recover_tries = 0
        self._dwell_until = 0.0
        self._patrol_target_norm = None
        self._last_patrol_norm = 0.5
        self._fidget_at = 0.0
        self._jump_at = 0.0
        self._move_ready_at = 0.0
        self._patrol_target = None
        self._patrol_index = 0
        self._patrol_variant = 0
        self._variant_left = 0
        pc = (cfg.get("potions") or {})
        self.potions = {
            # C-192 / D-140：自动喝药改为可挂起。当前测试端（北斗）与实际运行端的
            # 血/蓝条几何不同，`read_bars` 的固定矩形读出来是伪值（实测恒 16%），
            # 按药键只会白刷 1/2 键，故 config 里默认 enabled=false；
            # 默认值仍取 True 以保持旧配置与离线单测行为不变。
            "enabled": bool(pc.get("enabled", True)),
            "hp_key": str(pc.get("hp_key", "1")),
            "mp_key": str(pc.get("mp_key", "2")),
            "hp_threshold": float(pc.get("hp_threshold", 60)),
            "mp_threshold": float(pc.get("mp_threshold", 30)),
            "cooldown_sec": float(pc.get("cooldown_sec", 0.8)),
        }
        self._last_hp_drink = 0.0
        self._last_mp_drink = 0.0
        # C-280：读数保护/节流（10Hz 评估、异常悬挂、上下文拦截），纯逻辑层
        from src.engine.potion_guard import PotionGuard          # noqa: PLC0415
        self._potion_guard = PotionGuard(self.potions)
        self.override_check = None      # 由 run_grind 注入：小游戏接管时返回 True
        # 阈值允许写成百分比（75）或小数（0.75）
        for key in ("hp_threshold", "mp_threshold"):
            v = float(self.potions[key])
            self.potions[key] = v / 100.0 if v > 1.0 else v
        # C-314：模拟真人定期休息（非阻塞时间戳状态机）
        from src.engine.rest_mode import RestMode                # noqa: PLC0415
        self._rest = RestMode(self, cfg.get("rest"), log=self.log)

    # ---- 工具 ----
    def stop(self):
        # C-250：退出前松**全部**键（攻击 + 方向 + 待释放队列），防长按残留
        try:
            self._release_attack()
        except Exception:
            pass
        try:
            self._release_moves()
        except Exception:
            pass
        try:
            if getattr(self, "_rest", None) is not None:
                self._rest.release()
        except Exception:
            pass
        try:
            _pend = getattr(self, "_pending_release", None)
            if _pend:
                for _at, _k in list(_pend):
                    try:
                        self._key_up(str(_k))
                    except Exception:
                        pass
                self._pending_release = []
        except Exception:
            pass
        try:
            self._tp_reset("急停/退出")      # C-265：清零瞬移冷却与 settle
        except Exception:
            pass
        self._stopped.set()
        sens = getattr(self, "_rope_sensor", None)
        if sens is not None:
            try:
                sens.stop()
            except Exception:
                pass

    def _key_down(self, key: str):
        self.actions += 1
        if self.dry_run:
            return
        self._focus_if_needed()
        self.driver.key_down(key)

    def _focus_if_needed(self):
        """驱动级注入是全局的：发键前确保游戏在前台，且客户端内部有键盘焦点。

        实测（2026-11-28）：游戏在弹窗/对话后会把键盘焦点收走，此时注入的扫描码
        游戏完全不处理；用鼠标在画面空白处点一下即可恢复。所以这里除了窗口前台，
        还要在必要时点一下画面。
        """
        fn = getattr(self.driver, "ensure_focus", None)
        if fn is not None:
            try:
                fn()
            except TypeError:
                try:
                    fn(False)
                except Exception:
                    pass
            except Exception:
                pass
        if not self._focus_click_done:
            self._focus_click_done = True
            mode = getattr(self, "focus_click_mode", self.FOCUS_CLICK_MODE)
            if mode == "off":
                # C-295：只打一条提示，之后全程不再碰鼠标
                self.log("[focus] 自动鼠标点击已关闭（grind.focus_click_mode=off）"
                         "→ 请人工确保游戏窗口在前台并已点进画面；本进程不再抢鼠标")
                return
            if mode == "startup":
                self.log("[focus] 自动鼠标点击=startup：仅本次启动点一次画面，"
                         "卡死自救不再点")
            self._click_game_view("启动")

    @classmethod
    def _norm_focus_click_mode(cls, raw) -> str:
        """把配置值归一化成 `off`/`startup`/`auto`；任何非法值一律当 `off`（更安全）。"""
        try:
            m = str(raw if raw is not None else cls.FOCUS_CLICK_MODE).strip().lower()
        except Exception:
            return cls.FOCUS_CLICK_MODE
        return m if m in cls.FOCUS_CLICK_MODES else cls.FOCUS_CLICK_MODE

    def _focus_click_allowed(self) -> bool:
        """C-295：当前模式是否允许再点一次画面（`off` 永远 False）。"""
        mode = getattr(self, "focus_click_mode", self.FOCUS_CLICK_MODE)
        if mode == "auto":
            return True
        if mode == "startup":
            return not bool(getattr(self, "_focus_click_boot_done", False))
        return False

    def _click_client_humanized(self, clicker, x, y):
        """C-293：驱动支持拟人化相对移动时把开关传下去，老驱动退回两参调用。

        `InterceptionDriver.click_client(x, y, humanize=...)` 会做分段缓动 + 抖动；
        Win32 实现的 `click_client(x, y)` 不接受该关键字，`TypeError` 时按原样调用。
        `config.click_humanize` 可全局关掉（默认 True）。
        """
        want = bool(self.cfg.get("click_humanize", True))
        try:
            return clicker(int(x), int(y), humanize=want)
        except TypeError:
            return clicker(int(x), int(y))

    # ---- C-294：点画面恢复键盘焦点（非阻塞 + 冷却）----
    def _focus_settle_active(self, now: Optional[float] = None) -> bool:
        """焦点恢复窗口内游戏收不到键 → 移动键先不发（意图由调用方保留）。"""
        if bool(getattr(self, "_focus_click_busy", False)):
            return True
        t = float(now if now is not None else time.perf_counter())
        return t < float(getattr(self, "_focus_settle_until", 0.0) or 0.0)

    def _focus_click_worker(self):
        """懒启动后台点击线程（daemon，容量 1 队列 → 连续请求自动合并）。"""
        if getattr(self, "_focus_click_q", None) is not None:
            return self._focus_click_q
        try:
            import queue
            q = queue.Queue(maxsize=1)
            th = threading.Thread(target=self._focus_click_loop, name="focus-click",
                                  daemon=True)
            self._focus_click_q = q
            self._focus_click_thread = th
            th.start()
            return q
        except Exception as exc:                       # 极端情况：起线程失败
            self.log(f"[focus] 后台点击线程启动失败：{exc}")
            return None

    def _focus_click_loop(self):
        q = getattr(self, "_focus_click_q", None)
        while q is not None:
            stop = getattr(self, "_stopped", None)
            if stop is not None and stop.is_set():
                break
            try:
                reason = q.get(timeout=0.5)
            except Exception:
                continue
            try:
                self._do_click_game_view(reason)
            finally:
                self._focus_click_busy = False
                settle = float(self.cfg.get("focus_click_settle_sec",
                                            self.FOCUS_CLICK_SETTLE_SEC) or 0.0)
                self._focus_settle_until = max(
                    float(getattr(self, "_focus_settle_until", 0.0) or 0.0),
                    time.perf_counter() + settle)

    def _do_click_game_view(self, reason: str) -> bool:
        """真正点一次画面（只由后台线程或测试注入调用，不占用控制环）。"""
        clicker = getattr(self.driver, "click_client", None)
        if clicker is None:
            return False
        spot = self.cfg.get("focus_click", [700, 300])
        try:
            ok = self._click_client_humanized(clicker, spot[0], spot[1])
            self.log(f"[focus] 点击游戏画面恢复键盘焦点（{reason}）: {ok}")
            return bool(ok)
        except Exception as exc:
            self.log(f"[focus] 点击失败：{exc}")
            return False

    def _click_game_view(self, reason: str) -> bool:
        """排一次"点画面恢复键盘焦点"：**主环只记账，立即返回**（C-294）。

        实机 `logs/grind_20261207_172043.log` 的两个问题都由它引起：
          1. `_check_stuck` 每 1.2s 触发一次 → 每 9s 内连点 7~8 次，把鼠标强行
             拖回 `focus_click` 点（本机日志里 17:20:46–17:21:10 共 13 次）。
             现在用 `focus_click_cooldown_sec`（默认 9s）节流，冷却内只记账不点。
          2. 原来在控制环里同步 `time.sleep(0.25)` + 拟人分段移动 →
             `[control] tick` 出现 813/840ms 尖刺。现在点击交后台线程，主环只把
             `focus_settle_until` 往后推，期间 `_hold_dir` 不发移动键。

        返回 True = 本次排入（或已在后台执行中）；False = 被模式/冷却/占用挡掉。
        """
        # C-295：模式闸门放在最前面 —— `off` 时**连 driver 都不看**，立即返回，
        # 不起后台线程、不推 `_focus_settle_until`（那会白阻 0.25s 的方向键）。
        if not self._focus_click_allowed():
            self._focus_click_skip = int(getattr(self, "_focus_click_skip", 0)) + 1
            return False
        if getattr(self, "focus_click_mode", self.FOCUS_CLICK_MODE) == "startup":
            self._focus_click_boot_done = True    # 启动那次用掉了，后面不再点
        clicker = getattr(self.driver, "click_client", None)
        if clicker is None:
            return False
        now = time.perf_counter()
        cd = float(self.cfg.get("focus_click_cooldown_sec",
                                self.FOCUS_CLICK_COOLDOWN_SEC) or 0.0)
        if cd > 0.0 and (now - float(getattr(self, "_focus_click_at", 0.0) or 0.0)) < cd:
            self._focus_click_skip = int(getattr(self, "_focus_click_skip", 0)) + 1
            return False
        if bool(getattr(self, "_focus_click_busy", False)):
            self._focus_click_skip = int(getattr(self, "_focus_click_skip", 0)) + 1
            return False
        settle = float(self.cfg.get("focus_click_settle_sec",
                                    self.FOCUS_CLICK_SETTLE_SEC) or 0.0)
        self._focus_click_at = now
        self._focus_click_busy = True
        self._focus_click_count = int(getattr(self, "_focus_click_count", 0)) + 1
        self._focus_settle_until = max(
            float(getattr(self, "_focus_settle_until", 0.0) or 0.0), now + settle)

        dispatch = getattr(self, "_focus_click_dispatch", None)
        if callable(dispatch):
            # 测试注入：同步执行但语义与后台一致（完成后清 busy、延 settle）
            try:
                dispatch(reason)
            finally:
                self._focus_click_busy = False
                self._focus_settle_until = max(
                    self._focus_settle_until, time.perf_counter() + settle)
            return True

        q = self._focus_click_worker()
        if q is None:
            # 线程起不来：宁可同步点一次，也不能让键盘焦点一直丢着
            try:
                self._do_click_game_view(reason)
            finally:
                self._focus_click_busy = False
                self._focus_settle_until = max(
                    self._focus_settle_until, time.perf_counter() + settle)
            return True
        try:
            q.put_nowait(reason)          # 队列满 = 已有请求在等，合并即可
        except Exception:
            pass
        return True

    def _key_up(self, key: str):
        if self.dry_run:
            return
        self.driver.key_up(key)

    def _tap(self, key: str, ms=None):
        """点一下按键；ms=None 时用拟人驻留时长（50~120ms 截断正态）。

        注意：这是**同步**实现（内部 press_key 会 sleep 驻留时长）。只用于低频动作
        （转身 / 跳跃 / 喝药）；高频攻击请用 `_tap_async()`（C-173）。
        """
        self.actions += 1
        if self.dry_run:
            return
        self._focus_if_needed()
        if ms is None:
            ms = int(self.human.dwell() * 1000)
        self.driver.press_key(key, duration_ms=ms)

    # C-331：技能最短连发下限（300~420ms，截断高斯），基于**真实**的上次 down/up 时间戳
    SKILL_MIN_GAP_LO = 0.30
    SKILL_MIN_GAP_HI = 0.42

    def _skill_floor_sec(self) -> float:
        """本次技能连发下限（300~420ms 连续采样）。"""
        h = getattr(self, "human", None)
        fn = getattr(h, "gauss_range", None) if h is not None else None
        if callable(fn):
            try:
                return max(self.SKILL_MIN_GAP_LO,
                           min(self.SKILL_MIN_GAP_HI,
                               float(fn(self.SKILL_MIN_GAP_LO, self.SKILL_MIN_GAP_HI))))
            except Exception:
                pass
        return float(trunc_gauss(0.36, 0.02, self.SKILL_MIN_GAP_LO, self.SKILL_MIN_GAP_HI))

    def _note_skill(self, key: str, kind: str, now: float) -> None:
        """记录技能键的真实按下/松开时刻（供连发下限判定）。"""
        try:
            if str(key) != self._attack_key_now():
                return
        except Exception:
            return
        self._skill_last_episode = int(getattr(self, "_attack_episode", 0))
        if kind == "down":
            self._skill_last_down_at = float(now)
        else:
            self._skill_last_up_at = float(now)

    def _skill_gate_ok(self, now: float) -> bool:
        """技能是否允许再次触发。

        C-331：**同一段 ATTACK 内**只受配置的 `attack_interval_sec` / 技能冷却约束
        （长按循环和 tap 循环的既有节奏不能被 300ms 下限打断）；
        **跨段**（切出再切回 ATTACK）才施加 300~420ms 的真实时间戳下限，
        杜绝审计里 90~250ms 的异常短重触发。
        """
        if int(getattr(self, "_skill_last_episode", -1)) == int(getattr(self, "_attack_episode", 0)):
            return True
        floor = self._skill_floor_sec()
        _ld = float(getattr(self, "_skill_last_down_at", 0.0) or 0.0)
        _lu = float(getattr(self, "_skill_last_up_at", 0.0) or 0.0)
        if _ld > 0.0 and (now - _ld) < floor:
            return False
        if _lu > 0.0 and (now - _lu) < 0.6 * floor:
            return False
        return now >= float(getattr(self, "_skill_next_at", 0.0) or 0.0)

    def _turn_guard_span(self) -> float:
        """C-329：转向后的"先别出招"保护窗（秒）。截断正态 25~75ms，均值 50ms。

        旧实现写死 30ms，且与换向点按绑定成一个固定模板（审计里 48~52ms 的
        "转身→攻击"节拍就是这么来的）。
        """
        # C-331：28~78ms（均值 53ms）—— 旧 25~75ms 的低端仍会产出 3~12ms 的
        # "转身→出招"超人类先导（审计 ⑤：421 次里 128 次 <28ms）。
        h = getattr(self, "human", None)
        fn = getattr(h, "gauss_range", None) if h is not None else None
        if callable(fn):
            try:
                return max(0.028, min(0.078, float(fn(0.028, 0.078))))
            except Exception:
                pass
        return float(trunc_gauss(0.053, 0.0085, 0.028, 0.078))

    def _cd_extra(self) -> float:
        """C-310：技能/瞬移冷却额外拟人容差（50~200ms 对数正态，测试桩缺 human 时退回 0）。"""
        h = getattr(self, "human", None)
        fn = getattr(h, "cd_extra", None) if h is not None else None
        if callable(fn):
            try:
                return max(0.0, float(fn()))
            except Exception:
                pass
        return 0.0

    def _dwell_ms(self, lo_ms: int = 50, hi_ms: int = 120) -> int:
        """C-310：统一非阻塞单键驻留时长（ms，截断正态，替代局部写死 60/70/85/90ms）。"""
        lo = max(20, int(lo_ms))
        hi = max(lo, int(hi_ms))
        h = getattr(self, "human", None)
        if h is not None:
            fn = getattr(h, "dwell_ms", None)
            if callable(fn):
                try:
                    return max(lo, min(hi, int(fn(lo, hi))))
                except Exception:
                    pass
            fn_d = getattr(h, "dwell", None)
            if callable(fn_d):
                try:
                    return max(lo, min(hi, int(round(float(fn_d()) * 1000.0))))
                except Exception:
                    pass
        return int(round(trunc_gauss((lo + hi) * 0.5, max(1.0, (hi - lo) / 6.0), float(lo), float(hi))))

    # C-331：方向点按的目标按住时长（连续钟形 50~95ms）。
    # 旧实现走 `_dwell_ms()`（50~120 偏斜分布）＋调度器 35ms 硬地板，
    # 审计里堆积出 31/32ms 与 46~48ms 两个尖峰。
    DIR_TAP_LO_MS = 50.0
    DIR_TAP_HI_MS = 95.0

    def _dir_tap_ms(self) -> int:
        """方向键点按的驻留时长（50~95ms 截断高斯，均值 68ms）。"""
        h = getattr(self, "human", None)
        fn = getattr(h, "gauss_range", None) if h is not None else None
        if callable(fn):
            try:
                return int(round(max(self.DIR_TAP_LO_MS,
                                     min(self.DIR_TAP_HI_MS,
                                         float(fn(self.DIR_TAP_LO_MS, self.DIR_TAP_HI_MS))))))
            except Exception:
                pass
        return int(round(trunc_gauss(0.0 + (self.DIR_TAP_LO_MS + self.DIR_TAP_HI_MS) / 2.0,
                                     (self.DIR_TAP_HI_MS - self.DIR_TAP_LO_MS) / 6.0,
                                     self.DIR_TAP_LO_MS, self.DIR_TAP_HI_MS)))

    def _tap_nb(self, key: str, ms: Optional[int] = None):
        """非阻塞点按（C-197）：与 `_tap` 同语义（拟人驻留），但不 sleep。

        按下后把"松开时刻"排进待办，由 40Hz 循环自然兑现（误差 ≤1 tick）。
        原 `_tap`（同步 sleep 50~120ms）是 [control] tick 71~116ms 尖刺的直接
        来源——C-173 只异步化了高频攻击，转身观望/短跳/起跳自救/喝药这五个
        低频点每 300 tick 窗口仍各贡献 1~2 次 >30ms 尖刺。全部改走本方法。
        若该键在驻留期内被 `_hold_dir` 重新持有，`_flush_pending_release`
        会跳过松开（见下），不会误杀持有中的方向键。
        """
        if ms is None:
            _k = str(key or "").strip().lower()
            ms = self._dir_tap_ms() if _k in ("left", "right") else self._dwell_ms()
        self._tap_async(key, max(20, int(ms)))

    def _tap_async(self, key: str, ms: Optional[int] = None):
        """非阻塞点按：先按下，把"松开的时刻"排进待办，由下一个 tick 松开（C-173）。

        原来的 `press_key` 会在控制环里 sleep 50~120ms。攻击间隔才 0.65s，等于每
        两秒就有一次超过 100ms 的 tick。改成时间戳驱动后，驻留由 40Hz 循环自然
        兑现（误差 ≤1 个 tick ≈ 25ms），对出招判定没有影响。
        """
        self.actions += 1
        if self.dry_run:
            return
        self._focus_if_needed()
        if ms is None:
            ms = self._dwell_ms()
        now = time.perf_counter()
        # C-329：调度器在位时用 `driver.tap()` —— 松开时刻由 1ms 精度的调度线程兑现，
        # 不再排到 `_pending_release` 等下一个 40Hz tick（那正是 25.5ms 量化的来源）。
        _tap_fn = getattr(self.driver, "tap", None)
        _used_sched = False
        if callable(_tap_fn):
            try:
                _tap_fn(key, int(ms))
                _used_sched = True
            except Exception:
                _used_sched = False
        if not _used_sched:
            try:
                self.driver.key_down(key)
            except Exception:
                return
            self._pending_release.append((now + max(0.02, float(ms) / 1000.0), key))
        # C-301（SKILL.md Phase 1/2）：记录短横向微调点按（≤250ms）喂给 Kalman
        _kl = str(key or "").strip().lower()
        if _kl in ("left", "right") and 0 < int(ms) <= 250:
            _rec = getattr(self.vision, "record_tap_impulse", None)
            if callable(_rec):
                _ws = float(getattr(self.vision, "_walk_speed_px_s", 125.0) or 125.0)
                _sign = 1.0 if _kl == "right" else -1.0
                _rec(_sign * (float(ms) / 1000.0) * _ws)

    def _flush_pending_release(self, now: float):
        """按时间戳松开 `_tap_async` 排队的按键（幂等、O(k)，k 通常 ≤2）。"""
        pend = getattr(self, "_pending_release", None)
        if not pend:
            return
        keep = []
        for at, key in pend:
            if now >= at:
                # C-197：驻留期内该键被 _hold_dir 重新持有（如转身后同向追击）
                # → 跳过松开，否则会把持有中的方向键误杀（角色急停）。
                if key == getattr(self, "_held_dir", None):
                    continue
                try:
                    self.driver.key_up(key)
                except Exception:
                    pass
            else:
                keep.append((at, key))
        self._pending_release = keep

    def _at(self, when: float, fn):
        """把一个动作排到 `when` 时刻执行（下一个 tick 兑现），不阻塞控制环。"""
        self._pending_actions.append((float(when), fn))

    def _flush_pending_actions(self, now: float):
        """执行到点的延迟动作（卡住自救的"按住 0.35s 再松"等）。"""
        acts = getattr(self, "_pending_actions", None)
        if not acts:
            return
        keep = []
        for at, fn in acts:
            if now >= at:
                try:
                    fn()
                except Exception:
                    pass
            else:
                keep.append((at, fn))
        self._pending_actions = keep

    # ---- C-260：单攻 / 群攻技能槽 ----
    def _skills_cfg(self):
        sk = self.cfg.get("skills")
        return sk if isinstance(sk, dict) and sk else None

    def _attack_key_now(self) -> str:
        """当前应使用的攻击键：优先技能槽，未配置则回落 `attack_key`。"""
        k = str(getattr(self, "_active_attack_key", "") or "").strip()
        return k or str(self.cfg.get("attack_key", "ctrl"))

    def _switch_attack_key(self, key: str) -> None:
        """C-260：切换技能键前**先松旧的**，防止长按卡键。"""
        key = str(key or "").strip()
        if not key:
            return
        cur = str(getattr(self, "_held_attack_key", "") or "")
        if cur and cur != key:
            self._release_attack()
        self._active_attack_key = key

    def _skills_mode(self) -> str:
        """C-262：技能模式 `coexist`（默认）/ `single_only` / `aoe_only`。"""
        sk = self._skills_cfg() or {}
        m = str(sk.get("mode") or "coexist").strip().lower()
        return m if m in ("coexist", "single_only", "aoe_only") else "coexist"

    def _single_params(self):
        """C-262：单攻攻击盒 —— `(params, cfg_dict, key)`。

        优先 `skills.single`；未配置时**平滑回退**到 `self.attack_params` +
        `cfg["attack_key"]`（行为与 C-260 之前完全一致）。
        """
        sk = self._skills_cfg() or {}
        sg = sk.get("single")
        if isinstance(sg, dict) and sg:
            try:
                reach = float(sg.get("reach", 150) or 150)
                height = float(sg.get("height", 100) or 100)
                two_way = bool(sg.get("aoe", False))
                back_default = float(getattr(self.attack_params, "back", reach) or reach)
                params = AttackParams(
                    front=reach,
                    back=reach if two_way else back_default,
                    up=height, down=height,
                    two_way=two_way,
                    min_targets=max(1, int(sg.get("min_targets", 1) or 1)))
                key = str(sg.get("key") or self.cfg.get("attack_key", "ctrl")).strip()
                return params, sg, key
            except (TypeError, ValueError):
                pass
        return self.attack_params, {}, str(self.cfg.get("attack_key", "ctrl"))

    def _apply_skill(self, key: str, params, kind: str = "") -> None:
        """C-262/C-281：切技能键 + 记录当前生效参数与种类（供空窗宽限/预览/切轨判定用）。"""
        self._switch_attack_key(key)
        self._active_skill_params = params
        if kind:
            self._active_skill_kind = str(kind)

    def _aoe_params(self):
        """群攻攻击盒参数（未配置 aoe 返回 None）。"""
        sk = self._skills_cfg()
        if not sk:
            return None, None
        aoe = sk.get("aoe")
        if not isinstance(aoe, dict) or not aoe:
            return None, None
        try:
            reach = float(aoe.get("reach", 150) or 150)
            height = float(aoe.get("height", 100) or 100)
            params = AttackParams(front=reach, back=reach, up=height, down=height,
                                  two_way=bool(aoe.get("aoe", True)),
                                  min_targets=max(2, int(aoe.get("min_targets", 2) or 2)))
        except (TypeError, ValueError):
            return None, None
        return params, aoe

    # ---- C-261：弓手近战推怪 ----
    def _melee_push_cfg(self):
        sk = self._skills_cfg()
        if not sk:
            return None, None
        push = sk.get("melee_push")
        if not isinstance(push, dict) or not push:
            return None, None
        try:
            reach = float(push.get("reach", 80) or 80)
            height = float(push.get("height", 90) or 90)
            params = AttackParams(front=reach, back=reach, up=height, down=height,
                                  two_way=True, min_targets=1)
        except (TypeError, ValueError):
            return None, None
        return params, push

    def _maybe_archer_push(self, snap, now: float, feet_y: float, band: int) -> bool:
        """C-261：弓手近战范围内有怪 → 推怪技能优先，返回 True 结束本 tick。"""
        params, push = self._melee_push_cfg()
        if params is None or snap.player_anchor is None:
            return False
        key = str(push.get("key", "") or "").strip()
        if not key:
            return False
        try:
            box = build_box(snap.player_anchor, self.facing, params,
                            snap.frame_hw[1] if snap.frame_hw else 1366)
            melee_hits = [m for m in targets_in_box(snap.monsters, box, params)
                          if abs((m.bbox[1] + m.bbox[3]) - feet_y) <= band
                          and not self._is_filtered_mob(m)]
        except Exception:
            return False
        if not melee_hits:
            return False

        anchor_x = float(snap.player_anchor[0])
        melee_hits.sort(key=lambda m: abs(m.center[0] - anchor_x))
        t = melee_hits[0]
        dx = float(t.center[0]) - anchor_x
        # 切到推怪键（换键前先松远程键，防粘键）
        self._switch_attack_key(key)
        self._active_skill_kind = "push"
        self._release_moves()
        self._set_state("ATTACK", f"推怪 {getattr(t, 'name', '?')} dx={dx:.0f}")
        # 需要转身就转（复用非阻塞保护窗）
        want = "right" if dx >= 0 else "left"
        if want != self.facing:
            _ck = getattr(self, "_chase", None)
            if _ck is None or _ck.can_turn(now, self.facing, want):
                self._release_attack()
                # C-334：**同向冗余重拍**拦截 —— 已面向/正朝该方向动过，就不要再
                # "松开方向键 + 短点同方向"（取证报告里的 up→down 同秒对指纹）。
                _now_turn = time.perf_counter()
                _facing_now = str(getattr(self, "facing", "") or "")
                _need_tap = (str(want) != _facing_now)          # 需要转身 → 必点
                if (not _need_tap) and self._held_dir != want \
                        and (_now_turn - float(getattr(self, "_dir_tapped_at", 0.0) or 0.0)) > 0.45:
                    _need_tap = True                            # 面向可能过期 → 隔久了补一次
                if _need_tap:
                    self._tap_nb(want)
                    self._dir_tapped_at = _now_turn
                self.facing = want
                self._turn_guard_until = now + self._turn_guard_span()
            else:
                self._turn_blocked += 1
        # 冷却到了就放一发推怪（非阻塞 tap）
        if now >= float(getattr(self, "_push_cd_until", 0.0)):
            try:
                cd = float(push.get("cooldown", 0.5) or 0.5)
            except (TypeError, ValueError):
                cd = 0.5
            self._tap_async(key)
            self._push_cd_until = now + max(0.15, cd)
            self._last_attack = now
            self._attack_last_hit_at = now
            self.dbg["skill_used"] = f"push({len(melee_hits)}只, {key})"
            self.log(f"[skill] 近战推怪 {key}：范围内 {len(melee_hits)} 只"
                     f"→ 冷却 {max(0.15, cd):.2f}s")
        return True

    def _maybe_aoe_attack(self, snap, now: float, feet_y: float, band: int) -> bool:
        """C-260：满足条件就用群攻技能发一击，返回 True 表示本 tick 已接管。"""
        params, aoe = self._aoe_params()
        if params is None:
            return False
        if now < float(getattr(self, "_aoe_cd_until", 0.0)):
            return False
        # C-329/C-331：切状态/重进 ATTACK 后的异常短间隔 → 统一加下限
        if not self._skill_gate_ok(now):
            return False
        key = str(aoe.get("key", "") or "").strip()
        if not key:
            return False
        # C-281：与主判定共用同一套命中口径（`skill_select.collect`），
        # 别再让这条老入口自成一套（死怪/屏蔽区漏算会让它多放群攻）。
        try:
            box, cand = collect_hits(snap.monsters, snap.player_anchor, self.facing,
                                     params, snap.frame_hw[1] if snap.frame_hw else 1366,
                                     band, feet_y, is_dead=self._is_dead_mob,
                                     in_region=self._monster_in_ui)
        except Exception:
            return False
        _thr = max(int(params.min_targets), int(self._aoe_min_targets()))
        if len(cand) < _thr:
            return False
        anchor_x = float(snap.player_anchor[0])
        cand.sort(key=lambda m: abs(m.center[0] - anchor_x))
        t = cand[0]
        # 切技能键：换键前先松旧的，防长按卡键
        self._apply_skill(key, params, "aoe")
        _saved = self.attack_params
        self.attack_params = params
        try:
            self._attack(t, t.center[0] - anchor_x)
        finally:
            self.attack_params = _saved
        try:
            cd = float(aoe.get("cooldown", 0.6) or 0.6)
        except (TypeError, ValueError):
            cd = 0.6
        cd_total = max(0.15, cd) + self._cd_extra()
        self._aoe_cd_until = now + cd_total
        # C-331：最短连发下限 300~420ms（基于真实 down/up 时间戳）
        self._skill_next_at = now + self._skill_floor_sec()
        self._note_skill(key, "down", now)
        self._note_skill(key, "up", now + 0.06)
        self.dbg["skill_used"] = f"aoe({len(cand)}只, {key})"
        self.log(f"[skill] 群攻 {key}：盒内 {len(cand)} 只（≥{_thr}）"
                 f"→ 冷却 {cd_total:.2f}s")
        return True

    def _release_attack(self):
        """C-240/C-250：幂等松开攻击键（切状态/急停/退出时兜底，防卡键）。

        C-250：**只要有任何"键可能仍按着"的迹象就必须真发一次 `key_up`** ——
        `tap_burst` 排了定时松开但还没到点时切状态，旧代码只看 `_holding_attack`
        就会漏松，游戏里攻击键一直按着（实机表现为"打不出招但一直在挥"）。
        三个判据任一成立就松：`_holding_attack` / `_held_attack_key` / 待释放队列里有它。
        """
        _akey = self._attack_key_now()
        _pend_keys = []
        try:
            _pend_keys = [k for _at, k in (getattr(self, "_pending_release", None) or [])]
        except Exception:
            _pend_keys = []
        _need_up = (bool(getattr(self, "_holding_attack", False))
                    or bool(getattr(self, "_held_attack_key", None))
                    or (_akey in _pend_keys))
        if _need_up:
            for _k in {self._held_attack_key or _akey, _akey}:
                try:
                    self._key_up(str(_k))
                except Exception:
                    pass
        self._holding_attack = False
        self._held_attack_key = None
        self._attack_resume_at = 0.0
        self._attack_burst_left = 0
        self._attack_burst_at = 0.0
        # C-244：**清掉待释放队列里的攻击键**。`tap_burst` 排的定时松开若残留，
        # 会在后续 `key_down` 之后突然 `key_up`，把长按打断成"闪一下"。
        try:
            _akey = self._attack_key_now()
            _pend = getattr(self, "_pending_release", None)
            if _pend:
                self._pending_release = [(at, k) for (at, k) in _pend if k != _akey]
        except Exception:
            pass

    def _attack_hold_cfg(self):
        """读 `grind.attack_hold_human`（缺项用默认值）。"""
        h = dict((self.cfg.get("attack_hold_human") or {}))
        def _rng(key, dflt):
            v = h.get(key, dflt)
            try:
                return float(v[0]), float(v[1])
            except (TypeError, ValueError, IndexError):
                return float(dflt[0]), float(dflt[1])
        return {
            "repress": _rng("repress_interval_range", (2.5, 6.0)),
            "release_ms": _rng("release_ms_range", (45.0, 110.0)),
            "burst_p": float(h.get("tap_burst_prob", 0.25) or 0.0),
            "tap_iv": _rng("tap_interval_range", (0.45, 0.85)),
        }

    def _attack_hold_tick(self, now: float) -> bool:
        """C-240/C-244：长按攻击的每 tick 推进（非阻塞，全部时间戳驱动）。

        返回 **acted**：本 tick 是否真的发出了按键动作
        （`key_down` / `key_up` / `tap_async`）。空转 tick 返回 False —— 调用方据此
        决定要不要续 `ChaseLock.cast_until`（C-244：空转不许续期）。
        """
        key = self._attack_key_now()
        hc = self._attack_hold_cfg()
        guard = float(getattr(self, "_turn_guard_until", 0.0))
        if now < guard:
            # 转身保护期内不按攻击键（避免掐掉转身）
            self._release_attack()
            return True
        # ① 拟人松手后的等待恢复期（空转，不发键）
        if now < float(self._attack_resume_at or 0.0):
            return False
        # ② 松手后补点按（burst）
        if int(getattr(self, "_attack_burst_left", 0)) > 0:
            if now >= float(getattr(self, "_attack_burst_at", 0.0)):
                self._tap_async(key, int(self.human.gauss_range(55.0, 105.0) * 1.0))
                self._attack_burst_left -= 1
                iv = self.human.gauss_range(*hc["tap_iv"])
                self._attack_burst_at = now + max(0.15, iv)
                return True
            return False
        # ③ 尚未按住 → 按下并排下一次松手
        #    注：长按循环自身的"松手→补按"是**同一次连续攻击**，不受 300ms 连发下限约束
        #    （那条下限只拦"跨状态切回 ATTACK 后的补一发"，见 `_attack()`/`_maybe_aoe_attack()`）。
        if not getattr(self, "_holding_attack", False):
            self._key_down(key)
            self._note_skill(key, "down", now)
            self._holding_attack = True
            self._held_attack_key = key
            _lo, _hi = hc["repress"]
            self._attack_repress_at = now + max(0.3, self.human.gauss_range(float(_lo), float(_hi)))
            return True
        # ④ 正在按住且到点 → 拟人松手（非阻塞，不 sleep）
        if now >= float(getattr(self, "_attack_repress_at", 0.0)):
            self._note_skill(key, "up", now)          # C-331：记真实松开时刻
            self._release_attack()
            rel = max(0.02, self.human.gauss_range(*hc["release_ms"]) / 1000.0)
            self._attack_resume_at = now + rel
            if hc["burst_p"] > 0.0 and random.random() < hc["burst_p"]:
                self._attack_burst_left = random.randint(1, 2)
                self._attack_burst_at = self._attack_resume_at
            return True
        # ⑤ 已在按住且未到点 → **空转，不发任何键**（也就不能续施法锁）
        return False

    def _release_moves(self):
        # C-354：进入 RECOVER/切向时**必须连调度器里的挂起移动键一起取消**，
        # 否则上一方向排队中的 down 会在新方向之后补上 → 反向狂奔（18:22:40 wx 765→206）。
        try:
            _cm = getattr(self.driver, "cancel_moves", None)
            if callable(_cm):
                _cm()
        except Exception:
            pass
        for k in ("left", "right"):
            if self._held_dir == k:
                self._key_up(k)
        if self._held_dir:
            self._key_up(self._held_dir)
        self._held_dir = None
        self._turn_pending_dir = None
        self._publish_cmd_dir()
        # C-173：待释放的**方向类**按键一并松开（急停/切状态时不能挂着）。
        # 注意不能把攻击键也在这里松 —— `_attack()` 每 tick 都会调本方法，会把
        # 还没到驻留时间的攻击键立刻放开，出招判定就没了。攻击键交给
        # `_flush_pending_release()` 按时间戳释放，或最终由 release_all_keys 兜底。
        pend = getattr(self, "_pending_release", None)
        if pend:
            keep = []
            for at, k in pend:
                if k in ("left", "right"):
                    try:
                        self._key_up(k)
                    except Exception:
                        pass
                else:
                    keep.append((at, k))
            self._pending_release = keep

    def _force_release_moves(self, *, release_all: bool = False) -> None:
        """C-367：围栏卡死/反向漂移脱困的硬件强松（绕过 _held / orphan_up 拦截）。"""
        if not getattr(self, "dry_run", False):
            drv = getattr(self, "driver", None)
            if drv is not None:
                _cm = getattr(drv, "cancel_moves", None)
                _used_force = False
                if callable(_cm):
                    try:
                        _cm(("left", "right"), force_sink_up=True)
                        _used_force = True
                    except TypeError:
                        try:
                            _cm()
                        except Exception:
                            pass
                    except Exception:
                        pass
                if not _used_force:
                    for _k in ("left", "right"):
                        try:
                            drv.key_up(_k)
                        except Exception:
                            pass
                if release_all:
                    _ra = getattr(drv, "release_all_keys", None)
                    if callable(_ra):
                        try:
                            _ra()
                        except Exception:
                            pass
        self._held_dir = None
        self._turn_pending_dir = None
        self._publish_cmd_dir()
        pend = getattr(self, "_pending_release", None)
        if pend:
            self._pending_release = [
                (at, k) for at, k in pend if k not in ("left", "right")
            ]

    def _hold_dir(self, direction: str):
        """保持方向键按下（差量发送）。换向时留 `human.turn_gap()` 微间隙，**不阻塞**。

        C-326：同时把"我正在主动移动"记到视觉线程（`last_move_cmd_at`），
        供 `_loc_watchdog` 区分"人在走但坐标冻结"与"原地站着被怪/特效刷差分"。
        

        C-178：换向额外受 `ChaseLock.can_turn()` 约束 —— 出招后的施法锁定窗内
        不允许反向移动（否则刚按出的攻击会被下一 tick 的方向翻转打断，
        技能前摇直接丢失，游戏里表现为"手在抖但打不出伤害"）。
        """
        now = time.perf_counter()
        try:
            _v = getattr(self, "vision", None)
            if _v is not None and direction in ("left", "right"):
                _v.last_move_cmd_at = now
        except Exception:
            pass
        # C-294：点画面/恢复焦点期间游戏收不到键 → 先不发（保留意图，下个 tick 再按）。
        # 只挡"按下"，不挡 `_release_moves` 的松开：急停/切状态时该松的必须松。
        if self._focus_settle_active(now):
            return
        # 有挂起的换向：到点再按
        if self._turn_pending_dir is not None:
            if now >= self._turn_pending_at:
                self._key_down(self._turn_pending_dir)
                self._held_dir = self._turn_pending_dir
                self._turn_pending_dir = None
                self._publish_cmd_dir()
            else:
                return
        if self._held_dir == direction:
            return
        if self._held_dir and self._held_dir != direction:
            _ck = getattr(self, "_chase", None)
            if _ck is not None and not _ck.can_turn(now, self._held_dir, direction):
                self._turn_blocked += 1
                if now - self._turn_block_log_at >= 2.0:
                    self._turn_block_log_at = now
                    self.log(f"[chase] 施法锁定中 → 拒绝反向 {self._held_dir}→{direction}"
                             f"（累计 {self._turn_blocked} 次，{self._chase.stats_text()}）")
                return
            self._key_up(self._held_dir)
            self._held_dir = None
            gap = float(self.human.turn_gap())
            self._last_turn_gap = gap
            # C-329：调度器在位时把"补按"排给 1ms 精度线程（gap 不再被抬到 25.5ms 台阶）；
            # 没有调度器则退回旧的 tick 兑现路径。
            _at_fn = getattr(self.driver, "key_down_at", None)
            if callable(_at_fn):
                try:
                    _at_fn(direction, now + gap)
                    self._held_dir = direction
                    self._turn_pending_dir = None
                    self._publish_cmd_dir()
                    self.log(f"[human] 换向 {direction}（间隙 {gap*1000:.0f}ms）")
                    return
                except Exception:
                    pass
            self._turn_pending_dir = direction
            self._turn_pending_at = now + gap
            self.log(f"[human] 换向 {direction}（间隙 {gap*1000:.0f}ms）")
            return
        self._key_down(direction)
        self._held_dir = direction
        self._publish_cmd_dir()

    def _publish_cmd_dir(self):
        """把当前方向意图告诉视觉线程（C-179 Kalman 的外推先验）。只写 int，原子。"""
        v = getattr(self, "vision", None)
        if v is None:
            return
        d = self._held_dir
        try:
            v.cmd_dir = 1 if d == "right" else (-1 if d == "left" else 0)
        except Exception:
            pass

    def _flush_pending_dir(self, now: float):
        """把到点的换向按键补上（在 _tick 开头调用）。"""
        # C-294：焦点恢复窗口内不发移动键（挂起保留，窗口过去再补，不丢意图）
        if self._focus_settle_active(now):
            return
        if self._turn_pending_dir is not None and now >= self._turn_pending_at:
            if self._held_dir and self._held_dir != self._turn_pending_dir:
                self._key_up(self._held_dir)
            self._key_down(self._turn_pending_dir)
            self._held_dir = self._turn_pending_dir
            self._turn_pending_dir = None
            self._publish_cmd_dir()

    # C-238：这些状态**不该画"锚点→目标"连线**（否则预览上留一条指向空气/墙的青线）
    _NO_TARGET_STATES = ("RECOVER", "PATH", "WAIT", "FENCE", "DWELL", "PATROL",
                         "IDLE", "POSITION", "STUCK",
                         "REST_SEEK", "REST", "REST_EXIT", "REST_RETURN")

    def _set_state(self, state: str, why: str = ""):
        if state != self.state:
            self.state = state
            self.log(f"[state] {state} {why}")
            # C-240：**只要不是 ATTACK 状态就立刻松开攻击键**（防卡键）
            try:
                if str(state) == "ATTACK":
                    self._attack_episode = int(getattr(self, "_attack_episode", 0)) + 1
                if str(state) != "ATTACK":
                    self._release_attack()
            except Exception:
                pass
            # C-238：切到非攻击/非追击状态 → 清掉残留的目标连线与目标盒
            try:
                if str(state) in self._NO_TARGET_STATES:
                    self.dbg.pop("target_center", None)
                    self.dbg.pop("rear_box", None)
                    self.dbg.pop("attack_targets", None)
                    if str(state) in ("RECOVER", "PATH"):
                        # PathFSM 接管：旧攻击盒与巡逻目标点都已失效
                        self.last_box = None
                        self.dbg.pop("patrol_target", None)
            except Exception:
                pass

    def _pause_hotkey_down(self) -> bool:
        """C-264：读 **F10**（默认 0x79）的物理按键状态（只读，不注入）。"""
        try:
            import ctypes                                  # noqa: PLC0415
            vk = int(getattr(self, "_pause_hotkey_vk", 0x79) or 0x79)
            return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
        except Exception:
            return False

    def _poll_pause_request(self, now: float) -> None:
        """C-264：读 `logs/pause_request.txt`（pause / resume）并同步本地暂停态。

        前端点「暂停」时写这个文件；主程序消费后**立即删除**，避免重复生效。
        与 F10 全局热键互不干扰：文件内容只在状态不同时才切换。
        """
        _r = globals().get("_root") or os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(_r, "logs", "pause_request.txt")
        try:
            if not os.path.isfile(path):
                return
            with open(path, encoding="utf-8") as f:
                cmd = f.read().strip().lower()
            try:
                os.remove(path)
            except OSError:
                pass
            if cmd not in ("pause", "resume"):
                return
            want = cmd == "pause"
            if want == bool(getattr(self, "paused", False)):
                return
            self.paused = want
            if want:
                # C-282：暂停沿 → 松键 + 清施法锁/瞬移 settle（与 F10 路径同口径）
                self._reset_transient("控制台暂停")
            else:
                # C-282：恢复沿 → 全量清残留（hold-attack/技能种类/队列）
                self._reset_transient("控制台恢复")
            if now - float(getattr(self, "_pause_log_at", 0.0)) > 0.3:
                self._pause_log_at = now
                self.log(f"[pause] 控制台请求：{'已暂停' if want else '已恢复'}")
        except Exception:
            pass

    def _poll_pause_hotkey(self, now: float) -> None:
        """C-258：**边沿触发**切换暂停/恢复；暂停期间立刻松全部键。"""
        down = self._pause_hotkey_down()
        prev = bool(getattr(self, "_pause_key_prev", False))
        self._pause_key_prev = down
        if down and not prev:
            self.paused = not bool(getattr(self, "paused", False))
            if self.paused:
                try:
                    self._release_moves()
                except Exception:
                    pass
                try:
                    self._release_attack()
                except Exception:
                    pass
                try:
                    _ck = getattr(self, "_chase", None)
                    if _ck is not None:
                        _ck.cast_until = 0.0
                except Exception:
                    pass
                try:
                    self._tp_reset("暂停")     # C-265
                except Exception:
                    pass
            else:
                # C-282：F10 恢复沿 → 全量清残留（与控制台路径同口径）
                self._reset_transient("F10 恢复")
            if now - float(getattr(self, "_pause_log_at", 0.0)) > 0.3:
                self._pause_log_at = now
                self.log(f"[pause] 检测到 F10：{'已暂停' if self.paused else '已恢复'}")

    def _emergency_pressed(self) -> bool:
        """F7：立即松开所有键（不退出程序），用于人工干预。"""
        try:
            import ctypes
            vk = int(self.cfg.get("emergency_hotkey_vk", 0x76))
            return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
        except Exception:
            return False

    def _hotkey_pressed(self) -> bool:
        """C-264：**急停热键只保留 F12**（`stop_hotkey`，默认 0x7B）。

        F10（0x79）已归"暂停/恢复"（`_poll_pause_hotkey`），两者不再冲突；
        触发后把键名写进 `self._stop_hotkey_hit`，日志里标明是哪个键。
        """
        try:
            import ctypes                                  # noqa: PLC0415
            u = ctypes.windll.user32
            if bool(u.GetAsyncKeyState(int(self.stop_hotkey)) & 0x8000):
                self._stop_hotkey_hit = "F12" if int(self.stop_hotkey) == 0x7B else hex(int(self.stop_hotkey))
                return True
            # C-264：**F10 归暂停/恢复**，急停只留 F12（stop_hotkey），两者不再冲突
            return False
        except Exception:
            return False

    # ---- 主循环 ----
    def run(self):
        _base_tick = 1.0 / max(20.0, float(self.cfg.get("control_hz", 40)))
        # C-329：控制环加 ±6% 抖动（40Hz → 23.5~26.5ms），避免决策/发键永远踩同一网格
        _jit = max(0.0, float(self.cfg.get("control_jitter_ratio", 0.06) or 0.0))
        tick = _base_tick
        _buf = []
        try:
            while not self._stopped.is_set():
                t0 = time.perf_counter()
                _loop_t0 = t0
                if self._emergency_pressed():
                    self._release_moves()
                    self._release_attack()      # C-244：F7 也要松攻击键（含待释放队列）
                    if time.perf_counter() - getattr(self, "_last_emerg", 0) > 1.5:
                        self._last_emerg = time.perf_counter()
                        self.log("[stop] 检测到 F7：已松开全部方向键与攻击键（程序继续运行）")
                if self._hotkey_pressed():
                    self.log(f"[stop] 检测到 {getattr(self, '_stop_hotkey_hit', 'F12')}，急停")
                    self._stopped.set()
                    break
                # C-264：F10 暂停/恢复（边沿触发）。暂停时**不跑决策**，只维持松键。
                try:
                    self._poll_pause_hotkey(time.perf_counter())
                except Exception:
                    pass
                # C-264：控制台按钮 / Web 端的暂停请求文件（只读，不涉及任何注入）
                try:
                    self._poll_pause_request(time.perf_counter())
                except Exception:
                    pass
                if getattr(self, "paused", False):
                    try:
                        self._release_moves()
                        self._release_attack()
                    except Exception:
                        pass
                    time.sleep(0.02)          # 暂停态不占 CPU；这是唯一允许的睡眠点
                    continue
                # C-282：小游戏接管 → 冻结控制循环（恢复沿做全量残留清理）
                try:
                    if self._poll_override(time.perf_counter()):
                        continue
                except Exception:
                    pass
                snap = self.vision.snapshot()
                self._prof = {}
                self._tick(snap)
                # C-173：控制环 tick 耗时观测（每 300 tick 一行均值/P95/最大）。
                # 目标 <30ms；以前 CLIMB 相位会同步抓帧，实测出现 344.51ms 尖峰。
                _tick_ms = (time.perf_counter() - t0) * 1000.0
                # C-207：超预算的那一 tick 把"时间花在哪个阶段"留下来
                if _tick_ms > 30.0:
                    self._worst_prof = (_tick_ms, dict(self._prof))
                _buf.append(_tick_ms)
                if len(_buf) >= 300:
                    self._log_tick_stats(_buf)
                    _buf = []
                if _jit > 0.0:
                    tick = _base_tick * (1.0 + random.uniform(-_jit, _jit))
                sleep = tick - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
        except Exception as exc:
            self.last_exception = exc
            tb = traceback.format_exc()
            self.last_traceback = tb
            msg = f"[ctrl][FATAL] 控制线程未捕获异常退出：{type(exc).__name__}: {exc}\n{tb}"
            try:
                self.log(msg)
            except Exception:
                print(msg, file=sys.stderr, flush=True)
            self._stopped.set()
        finally:
            try:
                if _buf:
                    self._log_tick_stats(_buf)
            except Exception:
                pass
            try:
                self._release_moves()
            except Exception:
                pass
            try:
                self._release_attack()
            except Exception:
                pass
            try:
                if not self.dry_run:
                    self.driver.release_all_keys()
            except Exception:
                pass

    def _log_tick_stats(self, buf):
        try:
            s = sorted(buf)
            n = len(s)
            p95 = s[min(n - 1, int(n * 0.95))]
            over = sum(1 for v in buf if v > 30.0)
            sens = getattr(self, "_rope_sensor", None)
            extra = ""
            if sens is not None:
                extra = (f"  sensor={getattr(sens, 'cost_ms', 0.0):.1f}ms"
                         f"/{getattr(sens, 'samples', 0)}次")
            _ch = getattr(self, "_chase", None)
            _cs = ""
            if _ch is not None:
                _cs = (f"  换向被挡={self._turn_blocked}"
                       f"  {_ch.stats_text()}")
            _wp = self._worst_prof
            _w = ""
            if _wp is not None:
                _ms, _pr = _wp
                if _pr:
                    _items = sorted(_pr.items(), key=lambda kv: -kv[1])
                    _parts = [f"{k}={v:.0f}ms" for k, v in _items[:3] if v >= 1.0]
                    # C-208：PathFSM 的内部相位单独点出来（`pf/CLIMB` 之类），
                    # 否则只能看到"pathfsm=136ms"，仍然要回代码里找是谁在阻塞。
                    _sub = [(k[3:], v) for k, v in _items
                            if k.startswith("pf/") and v >= 3.0 and k != "pf/total"]
                    if _sub:
                        _pn, _pv = max(_sub, key=lambda kv: kv[1])
                        _parts.append(f"相位={_pn}({_pv:.0f}ms)")
                    _w = f"  最慢tick={_ms:.0f}ms[{' '.join(_parts)}]"
                else:
                    _w = f"  最慢tick={_ms:.0f}ms[无可分段]"
            self.log(f"[control] tick 均值={sum(buf) / n:.2f}ms P95={p95:.2f}ms "
                     f"最大={s[-1]:.2f}ms >30ms={over}/{n}{extra}{_cs}{_w}")
            self._worst_prof = None
        except Exception:
            pass

    # ---------------- 平台巡逻：虚拟围栏 + 定位停留 ----------------
    def _bounds_sane(self, left: int, right: int, snap: Snapshot) -> bool:
        """边界合理性校验：宽度 ≤1.25 屏宽，且包含角色（允许 60px 容差）。"""
        w = snap.frame_hw[1] if snap.frame_hw else 1366
        if not (0 < right - left <= int(w * 1.25)):
            return False
        px = int(snap.player_anchor[0]) if snap.player_anchor else None
        if px is not None and not (left - 60 <= px <= right + 60):
            return False
        return True

    def _remember_bounds(self, left: int, right: int):
        self._last_good_bounds = (int(left), int(right))
        self._last_good_bounds_at = time.perf_counter()

    def _fit_span(self, left: int, right: int, snap: Snapshot):
        """把超出屏幕的区间裁到可见范围（长平台专用），裁不动返回 None。

        C-181 真机复现：`#1` 世界长度 2238px > 1.25 屏宽(1707)，整段投影必然过不了
        `_bounds_sane`，于是围栏整段失效 → 全程 `[bounds] 无任何可信平台边界` → 原地
        停稳（120s 只走了 230px，动作 94 次）。

        端点落在屏幕外的那一侧用屏幕边界代替是**安全**的：相机跟随角色，屏幕边界距
        角色恒定半个屏宽，比真实端点更远，所以不会因为裁剪而提前掉下去。
        """
        w = snap.frame_hw[1] if snap.frame_hw else 1366
        if right - left <= int(w * 1.25):
            return None                       # 本来就没超宽 → 交给调用方原样处理
        if right - left > int(w * 4):
            return None                       # 明显不是"脚下这一段"，是坏数据
        l2, r2 = max(int(left), 0), min(int(right), int(w))
        if r2 - l2 < 40:
            return None
        ax = int(snap.player_anchor[0]) if snap.player_anchor else None
        if ax is not None and not (l2 - 2 <= ax <= r2 + 2):
            return None
        return l2, r2

    def _span_of(self, snap: Snapshot):
        """脚下平台屏幕区间；拿不到可信区间返回 None（调用方必须原地停稳）。

        取值顺序：当帧 platform_bounds → 当帧 platform_span → `_last_good_bounds`
        → `_home_bounds`（后两者都有时效窗口，过期即作废）→ 地图边界投影。
        **不再回退整屏宽度**（固定 [0,W] 那种），只在"地图平台确实比屏幕宽"时按
        端点裁剪，见 `_fit_span`。
        """
        now = time.perf_counter()
        bounds = getattr(snap, "platform_bounds", None)
        if bounds:
            left, right = int(bounds[0]), int(bounds[1])
            if self._bounds_sane(left, right, snap):
                self._remember_bounds(left, right)
                return left, right
            fit = self._fit_span(left, right, snap)
            if fit is not None:
                self._remember_bounds(*fit)
                if now - self._no_bounds_logged_at > 2.0:
                    self._no_bounds_logged_at = now
                    self.log(f"[bounds] 长平台 {right - left}px 超屏 → 裁到可见范围 "
                             f"[{fit[0]},{fit[1]}]（原 [{left},{right}]）")
                return fit
        span = getattr(snap, "platform_span", None)
        if span:
            left, right = int(span[0]), int(span[1])
            if self._bounds_sane(left, right, snap):
                self._remember_bounds(left, right)
                return left, right
            fit = self._fit_span(left, right, snap)
            if fit is not None:
                self._remember_bounds(*fit)
                return fit
        for cand, at in ((self._last_good_bounds, self._last_good_bounds_at),
                         (self._home_bounds, self._home_bounds_at)):
            if not cand or not at:
                continue
            if now - at > self._bounds_fallback_sec:
                continue
            left, right = int(cand[0]), int(cand[1])
            if self._bounds_sane(left, right, snap):
                if now - self._no_bounds_logged_at > 2.0:
                    self._no_bounds_logged_at = now
                    self.log(f"[bounds] 当帧无有效平台边界 → 回退缓存 [{left},{right}]"
                             f"（{now - at:.2f}s 前）")
                return left, right
        # 最后一档：用"上一帧平台的地图边界"投影到屏幕（C-168）。
        # 平台判定在跳跃/层界瞬间可能短暂拿不到 id（或滚动接管后 x 微调导致残差超限），
        # 这时若直接放弃边界，围栏保护会整段丢失。相机会跟随角色，屏幕 x 与世界 x
        # 基本是 1:1 平移（实测假设，仅用于兜底），所以
        #   screen_x = anchor_x + (地图边界 world_x - 当前 world_x)
        # 就能把地图边界搬回屏幕坐标系，比"原地停稳"更接近可用。
        if (getattr(snap, "player_anchor", None) is not None
                and getattr(snap, "locate_ok", False) and self.graph is not None):
            nodes = getattr(self.graph, "nodes", None) or {}
            pid = getattr(self, "_pid_prev", None)
            if pid is None:
                pid = getattr(snap, "map_platform_id", None)
            node = nodes.get(int(pid)) if pid is not None else None
            if node is not None and float(node.length) >= 120.0:
                ax = float(snap.player_anchor[0])
                wx_now = float(snap.world_x)
                left = int(round(ax + (float(node.x_min) - wx_now)))
                right = int(round(ax + (float(node.x_max) - wx_now)))
                if self._bounds_sane(left, right, snap):
                    self._remember_bounds(left, right)
                    if now - self._no_bounds_logged_at > 2.0:
                        self._no_bounds_logged_at = now
                        self.log(f"[bounds] 当帧无边界 → 用 #{node.id} 地图边界投影 "
                                 f"[{left},{right}]（world_x={wx_now:.0f} anchor_x={ax:.0f}）")
                    return left, right
                fit = self._fit_span(left, right, snap)
                if fit is not None:
                    self._remember_bounds(*fit)
                    if now - self._no_bounds_logged_at > 2.0:
                        self._no_bounds_logged_at = now
                        self.log(f"[bounds] 当帧无边界 → #{node.id} 投影 {right - left}px 超屏 "
                                 f"→ 裁到 [{fit[0]},{fit[1]}]"
                                 f"（world_x={wx_now:.0f} anchor_x={ax:.0f}）")
                    return fit
        if now - self._no_bounds_logged_at > 2.0:
            self._no_bounds_logged_at = now
            self.log("[bounds] 无任何可信平台边界 → 原地停稳（禁止回退整屏）")
        return None

    def _safe_band(self, snap: Snapshot):
        """安全行走带；平台边界不可信时返回 None。"""
        span = self._span_of(snap)
        if span is None:
            return None
        left, right = span
        margin = max(12, self.fence_margin + int(self._fence_jitter))
        lo, hi = left + margin, right - margin
        if hi - lo < 60:                      # 平台太窄，缩小围栏而不是放弃
            mid = (left + right) // 2
            lo, hi = mid - 30, mid + 30
        return lo, hi

    def _safe_target(self, snap: Snapshot):
        """以平台中心为基准、在中心带内随机取一个安全驻留点；无边界时返回 None。"""
        span = self._span_of(snap)
        band = self._safe_band(snap)
        if span is None or band is None:
            return None
        left, right = span
        lo, hi = band
        center = (left + right) // 2
        half = int((right - left) * max(0.05, self.center_band_ratio) / 2.0)
        block_lo = max(lo, center - half)
        block_hi = min(hi, center + half)
        if block_hi <= block_lo:
            return max(lo, min(hi, center))
        return random.randint(block_lo, block_hi)

    def _ensure_climber(self):
        """惰性构造 climber：视觉线程的 cap 在 run() 里才创建，__init__ 时可能还不存在。"""
        rc = getattr(self, "_climber", None)
        cap = getattr(self.vision, "cap", None)
        # __init__ 时视觉线程还没起好，climber 可能拿到 cap=None；这里必须补绑，
        # 否则爬绳 FSM 走到 HOLD 相位会 AttributeError 把控制线程打死（C-163）。
        if rc is not None:
            if getattr(rc, "cap", None) is not None:
                self._bind_climb_sensing(rc)
                return rc
            if cap is None:
                try:
                    from src.vision.capture import ScreenCapture
                    win = getattr(self.vision, "window", None)
                    if win is not None:
                        cap = ScreenCapture(win, use_async_thread=False,
                                            prefer_wgc=True, max_fps=30)
                        self._own_cap = cap
                        self.log("[path] climber 使用自建采集器")
                except Exception as exc:
                    self.log(f"[path] 自建采集器失败：{exc}")
            if cap is not None:
                rc.cap = cap
                self.log("[path] climber 补绑采集器（__init__ 时 cap 为空）")
                self._bind_climb_sensing(rc)
                return rc
            self._bind_climb_sensing(rc)
            return rc          # 仍无采集器：让 rope_climber 内部降级，不再崩溃
        cap = getattr(self.vision, "cap", None)
        if cap is None:
            # 视觉线程还没起好 → 自己建一个采集器（同一个游戏窗口）
            try:
                from src.vision.capture import ScreenCapture
                win = getattr(self.vision, "window", None)
                if win is None:
                    return None
                cap = ScreenCapture(win, use_async_thread=False, prefer_wgc=True, max_fps=30)
                self._own_cap = cap
                self.log("[path] climber 使用自建采集器")
            except Exception as exc:
                self.log(f"[path] 自建采集器失败：{exc}")
                return None
        try:
            from src.engine.rope_climber import RopeClimber
            rc = RopeClimber(self.driver, cap, locator=self._climb_locator(),
                             jump_key=str(self.cfg.get("jump_key", "space")))
            rc.graph = self.graph
            rc.feet_offset_world = float(self.cfg.get("minimap_feet_offset_world", 38.0) or 38.0)
            # C-173：控制环禁止同步抓帧 —— 帧一律复用视觉线程的最新帧；
            # 铭牌/绳索检测交给 RopeSensor 后台线程（10Hz）。
            rc.frame_fn = self.vision.latest_frame
            self._ensure_rope_sensor(rc)
            self._sync_climber_x_offset(rc)
            self._climber = rc
            self.log("[path] climber 惰性初始化完成（感知走后台 sensor，控制环不抓帧）")
            return rc
        except Exception as exc:
            self.log(f"[path] climber 初始化失败：{exc}")
            return None

    _climb_locator_cache = None

    def _climb_locator(self):
        """给 RopeClimber / ClimbSession 单独建一个 PlayerLocator（C-202）。

        原来 `RopeClimber.__init__` 在没传 locator 时默认用 `HeroLocator`
        （只有铭牌 + 左右帽子两路模板，**没有 UI 禁区**）。真机实测
        （`logs/grind_20261203_105426.log`，地图 101000000）：它锁死在左下角
        状态栏的 `(119,750) src=nameplate`，而角色实际在 `(711,592)`。于是
        `find_rope_columns` 在屏幕下半部找"绳列"（找到的全是树干/吊桥缆绳）、
        视觉差恒为 +78~+95、`rope_above` 恒 False，对角微修正和起跳前修正确
        全被带错方向。

        同一帧用 `PlayerLocator`（带 `recognition_exclusion_regions` 的
        player 禁区 + 铭牌文字级验证 + 多帧投票）直接给出正确的 `(711,592)`。

        单独建实例而**不复用** `VisionWorker._anchor_locator`：视觉线程和绳索
        感知线程会并发调 `find()`，共用一个实例会让内部计数器/缓存互相踩。
        模板缺失时返回 None，让 RopeClimber 自己回退（保持旧行为不崩）。
        """
        if self._climb_locator_cache is not None:
            return self._climb_locator_cache
        try:
            import os
            from src.vision.player_locator import PlayerLocator
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            tdir = os.path.join(root, "assets", "templates")
            if not os.path.isfile(os.path.join(tdir, "player_nametag.png")):
                return None
            ctx = self.cfg if isinstance(self.cfg, dict) else {}
            loc = PlayerLocator(
                tdir,
                hat_to_feet=float(ctx.get("player_hat_to_feet", 62.0) or 62.0),
                exclusion_regions=ctx.get("recognition_exclusion_regions"),
                regions_base_size=ctx.get("recognition_exclusion_base_size"),
                nametag_masked=bool(ctx.get("player_nametag_masked", True)),
                nametag_masked_thr=float(ctx.get("player_nametag_masked_thr", 0.60)))
            self._climb_locator_cache = loc
            self.log("[path] 爬绳定位器=PlayerLocator（带 UI 禁区 + 铭牌文字验证）")
            return loc
        except Exception as exc:
            self.log(f"[path] 爬绳定位器构造失败，回退 HeroLocator：{exc}")
            return None

    def _bind_climb_sensing(self, rc):
        """C-208：给**已存在**的 climber 补挂后台感知（幂等，可在每次取用时调）。

        真机 `logs/_run_c207.log` 的根因就在这里：climber 在视觉线程起好之前
        就建好了，于是 `_ensure_climber()` 一直走"补绑采集器"的早返回分支，
        **从未执行到 `_ensure_rope_sensor()`**。连锁后果：

          * `rc.sensor is None` → `ClimbSession._sense()` 退回同步抓帧；
          * `RopeClimber._rope_above_head()` 没有 sensor 数据，回退到
            "抓帧 → 铭牌定位 → 绳列扫描"，而 HOLD 相位**每秒**、丢帧分支
            **每 tick** 都要问它一次。

        实测 `[control] 最慢tick=100~141ms[pathfsm=…]`、`>30ms=11/300`，
        全部落在 CLIMB/HOLD 段，把 40Hz 打成 7Hz。挂上 sensor 后
        `_rope_above_head` 变成纯内存比较（微秒级）。

        必须在早返回之前调用：`_ensure_climber` 有三个出口，漏掉任何一个
        都会让这条老路径继续同步抓帧。
        """
        try:
            fn = getattr(self.vision, "latest_frame", None)
            if callable(fn) and getattr(rc, "frame_fn", None) is None:
                rc.frame_fn = fn
        except Exception:
            pass
        try:
            self._ensure_rope_sensor(rc)
        except Exception as exc:
            self.log(f"[path] 补挂绳索感知失败（忽略）：{exc}")
        self._sync_climber_x_offset(rc)

    def _sync_climber_x_offset(self, rc) -> None:
        """C-369：同步当前地图定位器 x_offset 到 climber，供 ClimbSession 判断是否已做水平标定。"""
        try:
            _loc_v = getattr(getattr(self, "vision", None), "locator", None)
            if _loc_v is not None and rc is not None:
                _rxo = (
                    _loc_v.resolve_x_offset()
                    if callable(getattr(_loc_v, "resolve_x_offset", None))
                    else getattr(_loc_v, "x_offset", 0.0)
                )
                rc.minimap_x_offset = float(_rxo or 0.0)
        except Exception:
            pass

    def _active_rope_id(self):
        """C-382：动态返回 PathFSM 当前正在执行爬绳边的 ladder_id，供 RopeSensor 精确选模板。"""
        pf = getattr(self, "path_fsm", None)
        if pf is not None:
            edge = getattr(pf, "edge", None)
            lid = getattr(edge, "ladder_id", None)
            if lid is not None:
                return lid
        cs = getattr(self, "climb_sess", None)
        if cs is not None:
            lid = getattr(cs, "ladder_id", None)
            if lid is not None:
                return lid
        return None

    def _ensure_rope_sensor(self, rc):
        """惰性创建后台绳索感知线程，并把结果同时挂到 rc 与后续 ClimbSession。"""
        sens = getattr(self, "_rope_sensor", None)
        if sens is not None and sens.is_alive():
            rc.sensor = sens
            return sens
        frame_fn = self.vision.latest_frame
        # 视觉线程还没产出首帧时 latest_frame() 返回 None → sensor 空转几个周期即可，
        # 不需要在这里阻塞等待（控制环更不能等）。
        try:
            age_fn = getattr(self.vision, "latest_frame_age", None)
            hz = float(self.cfg.get("rope_sensor_hz", 10.0) or 10.0)
            from src.engine.rope_sensor import RopeSensor
            # C-338：快照回调必须取 **VisionWorker** 的 `snapshot` ——
            # `ControlWorker` 自己**没有** `snapshot` 属性（C-337 误写成 self.snapshot，
            # 直接 AttributeError → 被下面的 except 兜成"回退同步感知"，爬绳期又失明）。
            _snap_fn = getattr(getattr(self, "vision", None), "snapshot", None)
            if not callable(_snap_fn):
                _snap_fn = None
                self.log("[path] VisionWorker 无 snapshot 可复用 → 绳索感知退回 CV 铭牌")
            # C-339 / C-382：把当前地图 ID 与当前爬绳 ladder_id 传给 sensor（加载该图/该绳专属短切片）
            _map_fn = getattr(self, "_current_map_id", None)
            if not callable(_map_fn):
                def _map_fn():
                    _m = getattr(self, "map_id", None)
                    if _m not in (None, "", 0, "0"):
                        return _m
                    _gm = getattr(getattr(self, "graph", None), "map_id", None)
                    return None if _gm in (None, "", 0, "0") else _gm
            sens = RopeSensor(
                rc, frame_fn, world_fn=self._world_fn, hz=hz, log=self.log,
                snapshot_fn=_snap_fn, map_id_fn=_map_fn,
                rope_id_fn=self._active_rope_id,
            )   # C-337/339/382
            # 首帧未就绪时 sensor 会连续 miss；等视觉线程起来后自动转正常，无需重试逻辑。
            _ = age_fn
            sens.start()
            self._rope_sensor = sens
            rc.sensor = sens
            self.log(f"[path] 绳索感知线程启动（{hz:.0f}Hz，复用视觉帧，map_id={_map_fn()}）")
            return sens
        except Exception as exc:
            self.log(f"[path] 绳索感知线程启动失败，回退同步感知：{exc}")
            rc.sensor = None
            return None

    def _platform_now(self, snap: Snapshot):
        """当前平台：优先 world+graph（可靠），退回视觉快照的 map_platform_id。

        C-168：走统一的 `platform_resolve.resolve_platform()`（同一套滞回规则），
        并带上上一帧平台作为 `prefer_pid`。以前这里用 `RopeClimber.platform_of()`，
        它没有残差上限 —— 跳跃/下落途中 y 落在两层之间时会直接翻到相邻层，
        制造"平台 #7 ≠ #6"的假掉层（真机 19:22:07 就是这样）。
        """
        try:
            w = self._world_fn() if self._world_fn is not None else None
            rc = self._ensure_climber()
            if w is not None and rc is not None and self.graph is not None:
                from src.engine.platform_resolve import resolve_platform
                hit = resolve_platform(
                    self.graph, float(w[0]), float(w[1]),
                    foot_offset=float(getattr(rc, "feet_offset_world", 38.0)),
                    prefer_pid=self._pid_prev)
                if hit is not None:
                    if (self._pid_prev is not None and int(hit.pid) != int(self._pid_prev)):
                        self.log(f"[platform] pid {self._pid_prev}→{hit.pid} "
                                 f"held={'Y' if hit.held else 'N'} "
                                 f"world=({float(w[0]):.0f},{float(w[1]):.0f}) "
                                 f"resid={hit.resid:.0f} cands=[{hit.cand_text()}]")
                    self._pid_prev = int(hit.pid)
                    return int(hit.pid)
            if w is not None and rc is not None:
                pid = rc.platform_of(w, prefer_pid=self._pid_prev)
                if pid is not None:
                    self._pid_prev = int(pid)
                    return int(pid)
        except Exception:
            pass
        _fb = getattr(snap, "map_platform_id", None)
        if not getattr(self, "_pid_fallback_logged", False):
            self._pid_fallback_logged = True
            self.log(f"[path] 世界坐标不可用 → 平台回退视觉值 #{_fb}")
        return _fb

    def _platform_cands(self, wx: float, wy: float, limit: int = 4) -> str:
        """当时 x 处所有候选平台（含残差），用于 RECOVER / 接管日志复盘（C-168）。"""
        if self.graph is None:
            return "无 graph"
        try:
            from src.engine.platform_resolve import resolve_platform
            rc = self._ensure_climber()
            foot = float(getattr(rc, "feet_offset_world", 38.0)) if rc is not None else 38.0
            hit = resolve_platform(self.graph, float(wx), float(wy), foot_offset=foot,
                                   prefer_pid=self._pid_prev)
            if hit is None:
                # C-286：把"判不出"拆成两种根因，日志一眼可复盘——
                # ① x 不在任何平台范围内；② 有平台覆盖但残差全部超限（accept 60 / hold 110）。
                _cov = []
                for _node in (getattr(self.graph, "nodes", None) or {}).values():
                    try:
                        if not (_node.x_min - 5.0 <= wx <= _node.x_max + 5.0):
                            continue
                        _sy = float(_node.surface_y_at(wx))
                        _cov.append(f"#{int(_node.id)}(y={_sy:.0f},"
                                    f"r={abs(_sy - (wy + foot)):.0f})")
                    except Exception:
                        continue
                return ("无候选（x 超出所有平台）" if not _cov
                        else f"残差全部超限（accept=60/hold=110）：{' '.join(_cov[:limit])}")
            return hit.cand_text(limit)
        except Exception as exc:
            return f"候选计算异常:{exc}"

    def _recover_clear_attack(self, snap: Snapshot, now: float) -> bool:
        """C-243/C-249：RECOVER 回位途中的**清场**（默认"清完再爬"）。

        - 只在**地面阶段**（`WALK` 或 `CLIMB.WALK/ALIGN`）且离目标绳
          ≤ `recover_clear_rope_radius_px` 时生效；
        - 触发后**持续返回 True** 拦截 `path_fsm.tick()`，边打边等；
        - 绳周同层活怪清空并稳定 `recover_clear_confirm_sec`，或总耗时超
          `recover_clear_max_sec` → `_release_attack()` + 冷却 + 放行 PathFSM；
        - `recover_clear_mode == "off"` 或 `recover_clear_mobs is False` 一键关闭；
        - `_grab_retry > 0` 且刚清过 → 不重复清，优先让 ClimbSession 起跳。

        **绝不在 JUMP/HOLD/TOP_HOLD 打断**（会直接掉层）。
        """
        def _rc_abort(reason=""):
            """C-250：清场中止 —— 必须松攻击键，否则键会一直按着。"""
            if getattr(self, "_recover_clearing", False):
                if reason:
                    self.log(f"[recover] 清场中止（{reason}）→ 松开攻击键")
            self._recover_clearing = False
            self._recover_clear_idle_since = 0.0
            self._recover_clear_until = 0.0
            self._recover_clear_next_tap = 0.0
            try:
                self._release_attack()
            except Exception:
                pass
            return False

        mode = str(self.cfg.get("recover_clear_mode", "clear_all") or "clear_all").lower()
        if mode == "off" or not bool(self.cfg.get("recover_clear_mobs", True)):
            return _rc_abort()
        pf = self.path_fsm
        if pf is None:
            return _rc_abort()
        st = str(getattr(pf, "state", "") or "")
        _cs = getattr(pf, "climb", None) or getattr(self, "climb_sess", None)
        _ground = st == "WALK"
        if not _ground and st == "CLIMB":
            _ph = str(getattr(getattr(_cs, "st", None), "phase", "") or "")
            _ground = _ph in ("WALK", "ALIGN")
        if not _ground:
            return _rc_abort("离开地面阶段")
        if snap is None or snap.player_anchor is None:
            return _rc_abort("无角色锚点")

        # —— 目标绳距离门控 ——
        _rope_x = None
        for _src in (getattr(getattr(pf, "edge", None), "rope_world_x", None),
                     getattr(getattr(_cs, "st", None), "rope_world_x", None),
                     getattr(getattr(pf, "st", None), "rope_world_x", None)):
            try:
                if _src is not None:
                    _rope_x = float(_src)
                    break
            except (TypeError, ValueError):
                continue
        _radius = float(self.cfg.get("recover_clear_rope_radius_px", 110) or 0.0)
        if _rope_x is not None and getattr(snap, "locate_ok", True):
            if abs(float(getattr(snap, "world_x", 0.0)) - _rope_x) > _radius:
                return _rc_abort("超出绳半径 %.0fpx" % _radius)

        # —— 找绳周 / 攻击盒内的同层活怪 ——
        try:
            cands = self._same_level_targets(snap)
        except Exception:
            cands = list(getattr(snap, "monsters", None) or [])
        _rope_r = max(float(_radius), 60.0)
        near = []
        for m in cands or []:
            try:
                if self._is_filtered_mob(m):
                    continue
                if _rope_x is not None and getattr(snap, "locate_ok", True):
                    if abs(float(m.center[0]) - _rope_x) > _rope_r:
                        continue
            except Exception:
                continue
            near.append(m)
        try:
            box = build_box(snap.player_anchor, self.facing, self.attack_params,
                            snap.frame_hw[1] if snap.frame_hw else 1366)
            self.last_box = box
            hits = targets_in_box(near, box, self.attack_params)
        except Exception:
            box, hits = None, []
        if not hits:
            # 盒外但紧贴朝向 120px 内也算堵路
            ax = float(snap.player_anchor[0])
            for m in near:
                dx = float(m.center[0]) - ax
                if (dx >= 0) if self.facing == "right" else (dx <= 0):
                    if abs(dx) <= 120.0:
                        hits.append(m)
                        break

        _cd = float(getattr(self, "_recover_clear_cd", 0.0) or 0.0)
        _confirm = float(self.cfg.get("recover_clear_confirm_sec", 0.25) or 0.0)
        _max_sec = float(self.cfg.get("recover_clear_max_sec", 4.5) or 0.0)
        _cool = float(self.cfg.get("recover_clear_cooldown_sec", 1.8) or 0.0)

        # —— 已进入清场状态：继续打，直到清空确认 / 超时 ——
        if getattr(self, "_recover_clearing", False):
            if now >= float(getattr(self, "_recover_clear_until", 0.0) or 0.0) and _max_sec > 0:
                self._recover_clear_finish(now, _cool, "超时 %.1fs" % _max_sec)
                return False
            if hits:
                self._recover_clear_idle_since = 0.0
                self._recover_clear_engage(snap, hits, now)
                return True
            _since = float(getattr(self, "_recover_clear_idle_since", 0.0) or 0.0)
            if not _since:
                self._recover_clear_idle_since = now
                self._recover_clear_engage(snap, [], now)   # 松手但继续观望
                return True
            if now - _since >= _confirm:
                self._recover_clear_finish(now, _cool, "清空确认 %.2fs" % _confirm)
                return False
            self._recover_clear_engage(snap, [], now)       # 确认期内不松手
            return True

        # —— 未在清场：满足条件才启动 ——
        if now < _cd:
            return False
        if not hits:
            return False
        # 刚抓空重规划 + 刚清过 → 优先起跳
        try:
            if _cs is not None and int(getattr(_cs, "_grab_retry", 0) or 0) > 0:
                if (now - float(getattr(self, "_recover_clear_last_at", 0.0) or 0.0)) < 1.2:
                    return False
        except Exception:
            pass
        self._recover_clearing = True
        self._recover_clear_started_at = now
        self._recover_clear_until = now + _max_sec if _max_sec > 0 else 0.0
        self._recover_clear_idle_since = 0.0
        self._recover_clear_total = getattr(self, "_recover_clear_total", 0) + 1
        self.log(f"[recover] 开始清场：绳周 {len(near)} 只活怪（上限 {_max_sec:.1f}s，"
                 f"确认 {_confirm:.2f}s，累计 {self._recover_clear_total} 次）")
        self._recover_clear_engage(snap, hits, now)
        return True

    def _recover_clear_engage(self, snap: Snapshot, hits, now: float) -> None:
        """清场中的单帧动作：转向目标 + 按攻击模式出招（全程非阻塞）。"""
        try:
            if hits:
                ax = float(snap.player_anchor[0])
                t = hits[0]
                dx = float(t.center[0]) - ax
                if dx > 6 and str(self.facing) != "right":
                    self.facing = "right"
                elif dx < -6 and str(self.facing) != "left":
                    self.facing = "left"
                try:
                    self.dbg["recover_clear_target"] = (round(dx, 1), getattr(t, "name", "?"))
                    self.dbg["attack_targets"] = list(hits)
                except Exception:
                    pass
            self._release_moves()
            key = self._attack_key_now()
            if str(self.cfg.get("attack_mode", "tap")).lower() == "hold":
                acted = self._attack_hold_tick(now)
                _ck = getattr(self, "_chase", None)
                if acted and _ck is not None:
                    _ck.note_attack(now)
            else:
                iv = float(self.cfg.get("attack_interval_sec", 0.65) or 0.65)
                if now >= float(getattr(self, "_recover_clear_next_tap", 0.0) or 0.0):
                    self._tap_async(key, self._dwell_ms())
                    self._recover_clear_next_tap = now + max(0.2, iv)
        except Exception:
            pass

    def _recover_clear_finish(self, now: float, cooldown: float, why: str) -> None:
        """清场结束：松键 + 进冷却 + 放行 PathFSM。"""
        self._recover_clearing = False
        self._recover_clear_idle_since = 0.0
        self._recover_clear_until = 0.0
        self._recover_clear_next_tap = 0.0
        try:
            self._release_attack()
        except Exception:
            pass
        self._recover_clear_cd = now + cooldown
        self._recover_clear_last_at = now
        _el = now - float(getattr(self, "_recover_clear_started_at", now) or now)
        self.log(f"[recover] 清场结束（{why}，耗时 {_el:.1f}s）→ 冷却 {cooldown:.1f}s 后继续抓绳")

    def _recover_reset_combat(self, why: str = "") -> None:
        """C-252：进入 RECOVER 前**彻底清战斗状态**（掉层回位期间完全不打怪）。

        实机问题：回位途中还挂着长按攻击/待释放队列/追击锁/目标锁，一进 PathFSM
        就干扰走位与跳绳读键；`recover_clear_mobs=false` 时更不该有任何攻击动作。
        """
        try:
            self._release_attack()          # 含清 `_pending_release` 里的攻击键
        except Exception:
            pass
        try:
            self._release_moves()
        except Exception:
            pass
        try:
            if getattr(self, "_rest", None) is not None:
                self._rest.release()
        except Exception:
            pass
        try:
            _ck = getattr(self, "_chase", None)
            if _ck is not None:
                _ab = getattr(_ck, "abort", None)
                if callable(_ab):
                    _ab(time.perf_counter())
                _ic = getattr(_ck, "idle_clear", None)
                if callable(_ic):
                    _ic()
                _ck.cast_until = 0.0        # 施法锁也清掉，允许立刻转身
                if hasattr(_ck, "side"):
                    _ck.side = None
        except Exception:
            pass
        self._target_lock = None
        self._last_target = None
        self._chase_side_empty_n = 0
        self._chase_cd_skips = 0
        self._recover_clearing = False
        self._recover_clear_idle_since = 0.0
        self._recover_clear_until = 0.0
        self._attack_grace_extra_ms = 0.0
        self._attack_finish_swung = False
        self._fidget_until = 0.0
        if why:
            self.log(f"[recover] {why} → 已松攻击/方向键、清追击锁与目标锁（回位期间不打怪）")

    def _recover_step(self, snap: Snapshot) -> bool:
        """掉到别的平台 → 用**非阻塞** PathFSM 自动跨层走回原平台。

        规则（全部时间戳驱动，禁止 time.sleep）：
          0. C-321：`grind.mode == "map"`（全图寻怪）禁止按初始 `home_pid` 强制拉回；
          1. 平台不一致需持续 0.35s 才认为是"真掉层"（防抖）；
          2. 有 graph + 可信 world → `start_path(home_pid)`，由 40Hz 主循环推进；
          3. 失败冷却 2s；**连续失败 3 次 → 8s 长冷却并清零计数，之后仍用 PathFSM**
             （旧实现达到 3 次后永久退到视口兜底，会一直按方向撞墙 → D-121 卡死）；
          4. 世界坐标暂时丢失 → 原地等待恢复，**不消耗失败次数**；
          5. 只有完全没有拓扑（graph is None）时才用视口兜底。
        """
        if str(getattr(self, "grind_mode", "patrol") or "patrol").lower() == "map":
            self._recover_active = False
            self._recover_since = None
            return False
        now = time.perf_counter()
        cur = self._platform_now(snap)
        _on_ladder_start = False
        if cur is None:
            # C-305：若角色正挂在梯绳上（有世界坐标但不在平台面）且已设定 home_pid，
            # 直接放进 PathFSM，由 PLAN 的挂绳自脱困按住 ↑/↓ 爬离并继续寻路。
            if (self.home_pid is not None and self.graph is not None
                    and getattr(snap, "locate_ok", False)):
                try:
                    _wx, _wy = float(snap.world_x), float(snap.world_y)
                    _lrs = getattr(self.graph, "ladder_ropes", None) or ()
                    if isinstance(_lrs, dict):
                        _lrs = _lrs.values()
                    for _lr in _lrs:
                        _lx = float(getattr(_lr, "x", 0.0))
                        _ly1 = float(getattr(_lr, "y1", 0.0))
                        _ly2 = float(getattr(_lr, "y2", 0.0))
                        _lo, _hi = (_ly1, _ly2) if _ly1 <= _ly2 else (_ly2, _ly1)
                        if abs(_wx - _lx) <= 32.0 and (_lo - 35.0) <= _wy <= (_hi + 35.0):
                            _on_ladder_start = True
                            break
                except Exception:
                    _on_ladder_start = False
            if not _on_ladder_start:
                return False
        if not _on_ladder_start and cur == self.home_pid:
            if self._recover_active:
                self._recover_active = False
                self._recover_since = None
                self._recover_fail = 0
                # C-236：**回位后必须清干净残留状态**。否则带着上一轮的追击方向键
                # / ChaseLock / 目标锁继续冲，会把刚站上的平台又冲下去。
                self._release_moves()
                try:
                    _ck = getattr(self, "_chase", None)
                    if _ck is not None:
                        # ChaseLock 没有 reset()：先 abort 当前追击，再清锁定
                        _ab = getattr(_ck, "abort", None)
                        if callable(_ab):
                            _ab(time.perf_counter())
                        _ic = getattr(_ck, "idle_clear", None)
                        if callable(_ic):
                            _ic()
                except Exception:
                    pass
                self._chase_side_empty_n = 0
                self._chase_cd_skips = 0
                self._target_lock = None
                self._last_target = None
                self.log(f"[recover] 已回到原平台 #{self.home_pid}，清理方向键/追击锁/目标锁 → 恢复巡逻")
            return False

        # --- 防抖：持续不一致 0.35s 才动手 ---
        if self._recover_since is None:
            self._recover_since = now
        if now - self._recover_since < 0.35:
            return False

        # --- PathFSM 正在跑：本 tick 交给它 ---
        if self._recover_active:
            if self.path_fsm is not None:
                self._set_state("RECOVER", f"PathFSM 回 #{self.home_pid}")
                return True
            self._recover_active = False
            self._recover_fail += 1
            self._recover_since = now
            if self._recover_fail >= 3:
                self._recover_cooldown_until = now + 8.0
                self._recover_fail = 0
                self.log("[recover] PathFSM 连续失败 3 次 → 长冷却 8s（之后仍用 PathFSM 回位）")
            else:
                self._recover_cooldown_until = now + 2.0
                self.log(f"[recover] PathFSM 回位失败（第 {self._recover_fail} 次），冷却 2s")
            return True

        # --- 世界坐标暂时丢失：先等，超过 4s 走受控脱困（C-289） ---
        world = self._world_fn() if self._world_fn is not None else None
        if world is None:
            # C-290：**脱困脉冲期间不能每 tick 都释放方向键**。
            # 旧代码在这里无条件 `_release_moves()`，于是日志写着"按住 150ms"，
            # 实际脉冲只存在 1 个 tick（≈20ms）就被松开 —— 数量（15 次）看着
            # 很多、位移却等于零，实机 `grind_20261207_134033.log` 正是如此。
            _escaping = float(getattr(self, "_world_escape_release_at", 0.0) or 0.0) > 0.0
            if not _escaping:
                self._release_moves()
            if not self._recover_world_escape(now):
                _lost = now - float(self._world_lost_since or now)
                self._set_state("RECOVER",
                                f"世界坐标丢失 {_lost:.1f}s，等待恢复（不计失败）")
            return True
        # 拿到坐标 → 脱困计时归零
        self._world_lost_since = None
        self._world_escape_tries = 0
        self._world_escape_release_at = 0.0
        self._world_escape_until = 0.0
        self._world_escape_warned = False
        if getattr(self, "_world_escape_keys", None):
            self._release_escape_keys()

        # --- 冷却期：原地不动，不消耗失败次数 ---
        if now < self._recover_cooldown_until:
            self._release_moves()
            self._set_state("RECOVER", f"回位冷却 {self._recover_cooldown_until - now:.1f}s")
            return True

        # --- 有拓扑：PathFSM 回位 ---
        if self.graph is not None and self.path_fsm is None:
            try:
                has_path = True if _on_ladder_start else bool(self.graph.find_path(int(cur), int(self.home_pid)))
            except Exception:
                has_path = False
            _cur_lbl = "梯绳" if _on_ladder_start else f"#{cur}"
            self.log(f"[recover] 平台 {_cur_lbl} ≠ #{self.home_pid} → PathFSM 回位（第 {self._recover_fail + 1} 次）"
                     f" cur_pid={cur} home_pid={self.home_pid}"
                     f" world=({float(world[0]):.0f},{float(world[1]):.0f}) path={has_path}"
                     f" cands=[{self._platform_cands(float(world[0]), float(world[1]))}]")
            if not has_path:
                self.log(f"[recover] graph.find_path({_cur_lbl}, #{self.home_pid}) 无路径"
                         f" → 拓扑断边或平台孤立，PathFSM 仍会尝试")
            self._recover_active = True
            # C-252：**回位期间完全不打怪** —— 起 PathFSM 之前先把战斗状态清干净
            self._recover_reset_combat(f"开始回位 {_cur_lbl}→#{self.home_pid}")
            self._set_state("RECOVER", f"PathFSM 回 #{self.home_pid}")
            if self.start_path(self.home_pid):
                return True
            self._recover_active = False
            self._recover_fail += 1
            self._recover_cooldown_until = now + 2.0
            self.log("[recover] PathFSM 启动失败（climber/FSM 未就绪），冷却 2s")
            return True

        # --- 完全没有拓扑：保留视口兜底（朝原平台中心走，到点跳一下） ---
        anchor = snap.player_anchor
        if anchor is None:
            return False
        if self._home_bounds:
            home_center = (self._home_bounds[0] + self._home_bounds[1]) // 2
            if abs(home_center - anchor[0]) > 24:
                self._hold_dir("right" if home_center > anchor[0] else "left")
                self._set_state("RECOVER", f"视口兜底：走向原平台中心 {home_center}")
                return True
        if now - self._last_recover_at > 1.2:
            self._last_recover_at = now
            self._hold_dir(self.patrol_dir)
            self._tap_nb(str(self.cfg.get("jump_key", "space")), self._dwell_ms(70, 115))
            self._recover_tries += 1
            self.log(f"[recover] 视口兜底：起跳尝试（第 {self._recover_tries} 次）")
            self._set_state("RECOVER", "起跳尝试")
            return True
        return True

    # ---------------- C-289：无世界坐标自愈脱困 ----------------
    def _recover_world_escape(self, now: float) -> bool:
        """RECOVER 期间世界坐标持续丢失 → 受控脱困（返回 True 表示本 tick 已接管）。

        死锁成因（实机 `grind_20261207_125002.log`）：贴边掉出平台后小地图匹配分
        低于阈值，`world_fn` 恒返回 None → RECOVER 原地罚站；画面完全静止又让
        匹配分永远上不去，形成"越等越丢"的死锁（日志里连等 6s→中止→再等）。

        对策分三段，都**不改变战斗/巡逻语义**，只打破静止：
          ① 丢坐标超过 `WORLD_LOST_ESCAPE_SEC` 且是第 1 轮 → 清 locator 快路径
             缓存（`_last_offset/_last_scale/_vy_pending_seq`），强制全图重匹配；
          ② 仍无坐标 → 按 `WORLD_ESCAPE_PLAN` 逐轮升级动作：
             横向轻点 `WORLD_ESCAPE_PULSE_SEC`（150ms）→ **方向+跳 90ms** →
             `up 250ms`（下绳/上绳脱挂）→ 再 方向+跳 → `down+跳`；
             每轮后停稳 `WORLD_ESCAPE_SETTLE_SEC`（0.4s）并重置快路径缓存；
          ③ 最多 `WORLD_ESCAPE_MAX_TRIES` 轮，仍失败 → 5s 长冷却 + 告警一次。
        """
        if getattr(self, "_world_lost_since", None) is None:
            self._world_lost_since = now
        lost = now - float(getattr(self, "_world_lost_since", None) or now)
        if lost < self.WORLD_LOST_ESCAPE_SEC:
            return False
        tries = int(getattr(self, "_world_escape_tries", 0) or 0)
        if tries >= self.WORLD_ESCAPE_MAX_TRIES:
            if not getattr(self, "_world_escape_warned", False):
                self._world_escape_warned = True
                self.log(f"[recover] 无世界坐标 {lost:.1f}s，脱困 {tries} 轮仍失败"
                         f" → 冷却 5s（之后继续重试，不计失败次数）")
            self._recover_cooldown_until = now + 5.0
            self._world_lost_since = now
            self._world_escape_tries = 0
            return False
        # ① 第一轮先清定位快路径缓存（零风险，不动角色）
        if tries == 0 and not getattr(self, "_world_escape_warned", False):
            self._reset_locator_fast_path("无世界坐标")
        # ② 脉冲进行中：让它按住到点
        _rel = float(self._world_escape_release_at or 0.0)
        if _rel > 0.0:
            if now < _rel:
                self._set_state("RECOVER", f"脱困移动 {_rel - now:.2f}s")
                return True
            self._release_escape_keys()
            self._world_escape_release_at = 0.0
            self._world_escape_until = now + self.WORLD_ESCAPE_SETTLE_SEC
            # C-290：每轮结束都重清一次（挂绳挪动后旧 offset 更不能信）
            self._reset_locator_fast_path("脱困脉冲结束", quiet=True)
            self._set_state("RECOVER", f"脱困停稳 {self.WORLD_ESCAPE_SETTLE_SEC:.1f}s")
            return True
        # 停稳期：不动，等定位收敛
        if now < float(self._world_escape_until or 0.0):
            self._set_state("RECOVER", f"脱困停稳 {self._world_escape_until - now:.1f}s")
            return True
        # ③ 发下一轮脱困动作（按 PLAN 升级）
        _dir = self._escape_dir()
        self._world_escape_tries = tries + 1
        _kind = self._escape_kind(tries)
        _hold, _label = self._do_escape_kind(_kind, _dir)
        self._world_escape_release_at = now + _hold
        self.log(f"[recover] 世界坐标丢失 {lost:.1f}s → 脱困 {_label} "
                 f"{_hold * 1000:.0f}ms"
                 f"（第 {self._world_escape_tries}/{self.WORLD_ESCAPE_MAX_TRIES} 轮）")
        self._set_state("RECOVER", f"脱困 {_label}")
        return True

    def _reset_locator_fast_path(self, why: str, quiet: bool = False) -> None:
        """清小地图快路径缓存 → 下一次匹配强制全图多倍率搜索。"""
        loc = getattr(getattr(self, "vision", None), "locator", None)
        fn = (getattr(loc, "reset_fast_path", None)
              or getattr(loc, "invalidate_offset_cache", None))
        if not callable(fn):
            return
        try:
            fn()
            if not quiet:
                self._world_escape_warned = True
                self.log(f"[recover] {why} → 清小地图快路径缓存，强制全图重匹配")
        except Exception:
            pass

    def _escape_kind(self, idx: int) -> str:
        plan = self.WORLD_ESCAPE_PLAN or ("move",)
        return str(plan[min(max(0, int(idx)), len(plan) - 1)])

    def _do_escape_kind(self, kind: str, direction: str):
        """执行一轮脱困动作，返回 `(按住时长, 日志标签)`。**非阻塞**，到点由
        `_release_escape_keys()` 统一松开（复用 `_world_escape_release_at`）。"""
        _dir = direction if direction in ("left", "right") else "right"
        self._release_escape_keys()
        # 测试桩（`ControlWorker.__new__`）没有 cfg → 防御，缺省 space
        _cfg = getattr(self, "cfg", None) or {}
        jump = str(_cfg.get("jump_key", "space") or "space")
        if kind == "move_jump":
            # 挂绳/挂梯时纯横向无效 → 必须"方向+跳"（同 `_unstuck` 的老经验）
            self._press_escape_keys([_dir])
            self._escape_tap(jump)
            return max(self.WORLD_ESCAPE_PULSE_SEC, 0.24), f"{_dir}+跳"
        if kind == "up":
            self._press_escape_keys(["up"])
            return 0.25, "up（脱挂）"
        if kind == "down_jump":
            self._press_escape_keys(["down"])
            self._escape_tap(jump)
            return max(self.WORLD_ESCAPE_PULSE_SEC, 0.24), "down+跳"
        self._press_escape_keys([_dir])
        return self.WORLD_ESCAPE_PULSE_SEC, _dir

    def _escape_tap(self, key: str) -> None:
        """点一次跳键（拟人驻留 70~115ms）。遥测/计数器缺失也不能让脱困崩（测试桩常见）。"""
        try:
            self._tap_nb(key, self._dwell_ms(70, 115))
        except Exception:
            pass

    def _press_escape_keys(self, keys) -> None:
        """按下脱困键并记账（`_release_escape_keys` 负责松开）。

        横向键走 `_hold_dir()`（沿用换向间隙与 `_publish_cmd_dir` 遥测），
        `up`/`down` 这类纵向键直接 `_key_down` 记账 —— `_release_moves()`
        只管 left/right，纵向键必须自己松。
        """
        for k in keys:
            try:
                if k in ("left", "right"):
                    self._hold_dir(k)
                else:
                    self._key_down(k)
                    self._world_escape_keys.append(k)
            except Exception:
                pass

    def _release_escape_keys(self) -> None:
        for k in list(getattr(self, "_world_escape_keys", []) or []):
            try:
                self._key_up(k)
            except Exception:
                pass
        self._world_escape_keys = []
        self._release_moves()

    def _escape_dir(self) -> str:
        """脱困方向：朝原平台（home）中心；拿不到就退回巡逻方向。"""
        try:
            g = getattr(self, "_last_matched_world", None)
            home: Optional[float] = None
            if getattr(self, "_home_bounds", None):
                home = (float(self._home_bounds[0]) + float(self._home_bounds[1])) / 2.0
            elif getattr(self, "graph", None) is not None and self.home_pid is not None:
                nd = self.graph.get_node(int(self.home_pid))
                if nd is not None:
                    home = float(getattr(nd, "center_x", 0.0) or 0.0)
            if g is not None and home is not None:
                return "right" if float(home) > float(g[0][0]) else "left"
        except Exception:
            pass
        return str(getattr(self, "patrol_dir", "right") or "right")


    def _world_bounds_ok(self, snap: Snapshot) -> bool:
        """当前平台是否有可靠的地图边界（世界坐标硬围栏可用）。

        C-182 真机：屏幕围栏在长平台上会缩到 [40,982]，把屏幕右侧的怪判成"围栏外"
        而不追 → 角色原地不动 → `[stuck]` 误判 → 下移掉到 #2 → recover。
        有地图边界时就应该以地图为准（D-052），屏幕围栏只作兜底。
        """
        if self.graph is None or not getattr(snap, "locate_ok", False):
            return False
        fn = getattr(self, "_platform_now", None)
        pid = fn(snap) if callable(fn) else getattr(snap, "map_platform_id", None)
        if pid is None:
            pid = getattr(snap, "platform_id", None)
        if pid is None:
            return False
        node = (getattr(self.graph, "nodes", None) or {}).get(int(pid))
        return node is not None and float(node.length) >= 120.0

    def _fence_guard(self, snap: Snapshot) -> bool:
        """角色进入虚拟围栏 → 停止攻击，先走回安全区。返回 True 表示已接管本 tick。"""
        if snap.player_anchor is None:
            return False
        if self._world_bounds_ok(snap):
            # 有地图边界 → `_world_fence()` 已在上一行用世界坐标做了硬闸，
            # 这里再叠一个屏幕围栏只会更紧、把正常巡逻判成越界。
            return False
        band = self._safe_band(snap)
        if band is None:                  # 边界不可信：不围栏、也不乱走（由巡逻停稳）
            return False
        lo, hi = band
        px = int(snap.player_anchor[0])
        now = time.perf_counter()
        if lo <= px <= hi:
            return False
        if self._fence_target is None:
            self._fence_target = self._safe_target(snap)
            self.log(f"[fence] x={px} 越过围栏[{lo},{hi}] -> 撤向 {self._fence_target}")
            self._fence_enter_reset(getattr(snap, "map_platform_id", None))
        tx = self._fence_target
        if tx is None:                    # 取不到安全点：停稳，别继续往外走
            self._release_moves()
            self._set_state("FENCE", f"x={px} 越界但无安全点 → 停稳")
            return True
        if abs(px - tx) <= self.arrive_tolerance:
            self._release_moves()
            self._fence_target = None
            # C-246：解除屏幕围栏时清 stuck 计时 + 记解围栏时刻
            self._stuck_mark = None
            self._fence_released_at = now
            self._set_state("FENCE", f"已回到安全区 x={px}")
            return False
        self._release_moves()
        self._hold_dir("right" if tx > px else "left")
        self._set_state("FENCE", f"回撤中 {px} -> {tx}")
        return True

    def _fence_enter_reset(self, pid=None) -> None:
        """C-249：进入 FENCE 必须**立即停打**并清掉所有"想继续攻击"的状态。

        否则围栏只是挪了位置，解除瞬间 `attack_empty_grace_ms`/`cast_until` 还会
        把控制权抢回 ATTACK（实机 `_run_wolf_c249_calib.log` 90~91 行）。
        """
        try:
            self._release_attack()                 # 含清 `_pending_release` 里的攻击键
        except Exception:
            pass
        try:
            _ck = getattr(self, "_chase", None)
            if _ck is not None:
                _ck.cast_until = 0.0               # 清施法锁定，允许立刻转身
        except Exception:
            pass
        self._turn_pending_dir = None
        self._attack_last_hit_at = 0.0             # 关掉 attack_empty_grace 抢控制权
        self._attack_grace_extra_ms = 0.0
        self._attack_finish_swung = False
        self._fidget_until = 0.0
        self._holding_attack = False
        self._attack_burst_left = 0
        self._attack_burst_at = 0.0
        self._attack_resume_at = 0.0
        try:
            self.dbg["fence_enter_pid"] = pid
        except Exception:
            pass

    # ---------------- C-325：锚点巡逻范围（以当前位置为中点，虚拟围栏） ----------------
    def _anchor_mode(self) -> bool:
        """锚点模式是否生效：必须是 patrol 模式（map 模式会切层改 home_pid，语义冲突）。"""
        return (str(getattr(self, "patrol_range_mode", "platform") or "platform").strip().lower()
                == "anchor_center" and str(getattr(self, "grind_mode", "")).strip().lower() == "patrol")

    def request_anchor_reset(self) -> None:
        """线程安全地请求「以当前位置重设中点」（网页文件请求 / stdin 指令共用）。"""
        self._anchor_reset_req = True

    def _consume_anchor_reset(self) -> None:
        """消费重设请求：清中点 → 下一帧重新锁定当前 world_x。"""
        if not getattr(self, "_anchor_reset_req", False):
            return
        self._anchor_reset_req = False
        self._anchor_center_x = None
        self._anchor_pid = None
        self._anchor_cand_x = None
        self._anchor_cand_since = 0.0

    def _update_anchor_center(self, snap) -> bool:
        """锁定中点。返回 True 表示已锁定。

        条件：home_pid 已锁定 + `locate_ok` + 当前平台 == home_pid + 有角色锚点，
        且 `world_x` 在 `anchor_lock_eps_px` 内稳定 `anchor_lock_stable_sec` 秒。
        未满足时**绝不**写中点，调用方负责原地停稳（WAIT_ANCHOR）。
        """
        if self._anchor_center_x is not None:
            return True
        if self.home_pid is None or not getattr(snap, "locate_ok", False):
            return False
        if getattr(snap, "player_anchor", None) is None:
            return False
        cur = self._platform_now(snap)
        if cur is None or int(cur) != int(self.home_pid):
            return False
        wx = float(snap.world_x)
        eps = float(getattr(self, "anchor_lock_eps_px", 12.0))
        now = time.perf_counter()
        if self._anchor_cand_x is None or abs(wx - float(self._anchor_cand_x)) > eps:
            self._anchor_cand_x = wx
            self._anchor_cand_since = now
            return False
        if now - float(self._anchor_cand_since) < float(getattr(self, "anchor_lock_stable_sec", 0.4)):
            return False
        self._anchor_center_x = wx
        self._anchor_pid = int(self.home_pid)
        self._anchor_cand_x = None
        self.log(f"[锚点] 巡逻中点已锁定 x={wx:.0f}（平台 #{self._anchor_pid}，"
                 f"半径 左{int(self.patrol_left_range_px)}/右{int(self.patrol_right_range_px)}px）")
        return True

    def _anchor_bounds(self, node, pid):
        """锚点区间 `[center-left, center+right]` ∩ 平台安全边界。

        返回 `(lo, hi, src)`（src = `anchor` / `anchor_span`），不适用时返回 None。
        **不加 `_fence_jitter`**：中点语义要求区间稳定，抖动会让锚点漂移。
        """
        try:
            if not self._anchor_mode() or self._anchor_center_x is None or node is None:
                return None
            if self.home_pid is None or int(pid) != int(self.home_pid):
                return None
            c = float(self._anchor_center_x)
            lo = c - float(getattr(self, "patrol_left_range_px", 220))
            hi = c + float(getattr(self, "patrol_right_range_px", 220))
            margin = max(20.0, float(getattr(self, "fence_margin", 65) or 65))
            s_lo = float(node.x_min) + margin
            s_hi = float(node.x_max) - margin
            if s_hi < s_lo:                       # 窄台：退到 20px 安全距
                s_lo = float(node.x_min) + 20.0
                s_hi = float(node.x_max) - 20.0
            n_lo, n_hi = max(lo, s_lo), min(hi, s_hi)
            if n_hi - n_lo >= 40.0:
                return n_lo, n_hi, "anchor"
            if s_hi - s_lo >= 40.0:
                # 中点贴近崖边（或被安全边界吃掉）→ 用整段安全区，保证区间非退化
                self.log(f"[锚点] 锚点区间 [{lo:.0f},{hi:.0f}] 与安全边界相交过窄 "
                         f"({n_hi - n_lo:.0f}px) → 回退整段安全区 [{s_lo:.0f},{s_hi:.0f}]")
                return s_lo, s_hi, "anchor_span"
        except Exception:
            return None
        return None

    def _fence_center_x(self, pid, node) -> float:
        """回撤目标：锚点模式用锚点区间中点，否则用整条平台中点（C-325）。"""
        _b = self._anchor_bounds(node, pid)
        if _b is not None:
            return 0.5 * (float(_b[0]) + float(_b[1]))
        return 0.5 * (float(node.x_min) + float(node.x_max))

    def _resolve_world_fence_bounds(self, node, pid):
        """C-246：统一解析世界围栏的 `[lo, hi]`（世界坐标）。

        优先级：`custom_fence_bounds[map_id][pid]` > 左右不对称 margin > `fence_margin_px`。
        自定义区间会先与"真实平台安全边界"（`x_min+20, x_max-20`）取交集钳位，
        手填越界也不会把角色放出去走下悬崖。

        返回 `(lo, hi, src)`，`src` 用于预览标注（`custom` / `asym` / `default`）。
        """
        # C-325：锚点模式优先（「pid == home_pid 时优先返回钳位后的自定义 [lo, hi]」）
        _ab = self._anchor_bounds(node, pid)
        if _ab is not None:
            return _ab
        margin = max(20, int(getattr(self, "fence_margin", 65) or 65))
        _j = int(getattr(self, "_fence_jitter", 0) or 0)
        m_l = int(getattr(self, "fence_left_margin", 0) or 0) or (margin + _j)
        m_r = int(getattr(self, "fence_right_margin", 0) or 0) or (margin + _j)
        m_l = max(20, m_l) + _j
        m_r = max(20, m_r) + _j
        lo = float(node.x_min) + m_l
        hi = float(node.x_max) - m_r
        # C-303：窄台（宽 <= m_l + m_r）防倒置 [lo > hi] 导致双向永久越界死锁
        if hi <= lo:
            _span = max(0.0, float(node.x_max) - float(node.x_min))
            _m_eff = min(float(margin), max(20.0, _span * 0.25))
            lo = float(node.x_min) + _m_eff
            hi = float(node.x_max) - _m_eff
            if hi < lo:
                _mid = 0.5 * (float(node.x_min) + float(node.x_max))
                lo = hi = _mid
        src = "asym" if (m_l != m_r) else "default"

        # 自定义区间（按 map_id → pid）
        try:
            mid = str(getattr(self, "map_id", "") or "")
            cb = (self.cfg.get("custom_fence_bounds") or {})
            per_map = cb.get(mid) or cb.get(int(mid)) if mid else None
            entry = None
            if isinstance(per_map, dict):
                entry = per_map.get(str(pid)) or per_map.get(int(pid))
            # CLI 覆盖（只对当前平台生效）
            _ov = getattr(self, "_fence_override", None)
            if _ov and getattr(self, "_fence_override_pid", None) == int(pid):
                entry = list(_ov)
            if entry is not None and len(entry) >= 2:
                c_lo, c_hi = float(entry[0]), float(entry[1])
                if c_hi < c_lo:
                    c_lo, c_hi = c_hi, c_lo
                # 与真实平台安全边界取交集（留 20px 安全距）
                s_lo = float(node.x_min) + 20.0
                s_hi = float(node.x_max) - 20.0
                n_lo, n_hi = max(lo * 0 + c_lo, s_lo), min(c_hi, s_hi)
                if n_hi - n_lo >= 40.0:
                    lo, hi = n_lo, n_hi
                    src = "custom"
        except Exception:
            pass
        return lo, hi, src

    # ---------------- C-330：围栏锁定期间的掉层 / 卡死看门狗 ----------------
    # 阈值依据（见 D-277）：
    #   · `FENCE_FELL_Y_PX = 90`：本图最小层距 64px（#6/#7），层内斜坡与 16~20px 的
    #     小地图量化抖动加起来 ≤40px；90 = 64 + 26，既不会把"站在斜坡上"误判成掉层，
    #     又能保证真掉一层必定越过；
    #   · `FENCE_FELL_CONFIRM_SEC = 0.35`：小地图 5Hz（200ms/帧），0.35s ≈ 2 帧，
    #     足以滤掉 C-249 记录过的"#6→#1 单帧跳变"，又不会在崖边磨蹭；
    #   · `FENCE_MAX_SEC = 4.5`：正常一次回撤实测 1.2~2.8s（100~300px @ ~120px/s 加换向间隙），
    #     4.5s ≈ 1.6× 上限，超过只可能是被地形/击退顶死。
    FENCE_FELL_Y_PX = 90.0
    # Y 判据只在「本图 y 标定可信」时启用：先在锁定平台上自校准 `_fence_y_bias`
    # （= 平台面 - 脚底高度），只有 |bias| ≤ 60px（说明 world_y 与地图 y 同口径）
    # 且样本 ≥2 帧，才允许用 Y 差判掉层。否则（如 101000000 这种未标定纵向的图）
    # 只用"稳定切层 + 超时"两条判据，避免整张图都判成掉层。
    FENCE_Y_BIAS_MAX_PX = 60.0
    FENCE_FELL_CONFIRM_SEC = 0.35
    FENCE_MAX_SEC = 4.5
    FENCE_WRONG_WAY_PX = 35.0
    FENCE_WRONG_WAY_SEC = 0.8

    def _fence_foot_offset(self) -> float:
        """取"黄点→脚底"偏移（与 `platform_resolve` 同口径）。"""
        v = getattr(self, "feet_offset_world", None)
        if v is None:
            v = self.cfg.get("minimap_feet_offset_world", 38.0)
        try:
            return float(v if v is not None else 38.0)
        except (TypeError, ValueError):
            return 38.0

    def _fence_update_y_bias(self, snap, node) -> None:
        """C-330：在锁定平台上自校准「平台面 - 脚底」偏差（EMA，防止把标定误差当掉层）。"""
        try:
            cur = self._platform_now(snap)
            if cur is None or int(cur) != int(self._wfence_pid or -1):
                return
            raw_dy = (float(node.surface_y_at(float(snap.world_x)))
                      - (float(snap.world_y) + self._fence_foot_offset()))
        except Exception:
            return
        b = getattr(self, "_fence_y_bias", None)
        # 已经明显偏离基线的那一帧不许污染基线（真掉层时 bias 会被带偏 → 判据失效）
        if b is not None and abs(raw_dy - float(b)) > float(self.FENCE_FELL_Y_PX):
            return
        self._fence_y_bias = raw_dy if b is None else (0.85 * float(b) + 0.15 * raw_dy)
        self._fence_y_bias_n = int(getattr(self, "_fence_y_bias_n", 0)) + 1

    def _fence_fell(self, snap, pid: int, node, now: float) -> bool:
        """C-330：围栏锁定期间判断"是否真的掉离了锁定平台"。

        两条独立判据（任一成立即判定掉层，均带 1~2 帧抖动保护）：
          ① **Y 高度差**：`|(world_y + foot_offset) - surface_y_at(world_x)| > 90px`；
          ② **稳定切层**：`_platform_now()` 连续 ≥0.35s 都不是锁定平台。
        单帧跳到别的平台**不算**（C-249 的 #6→#1 抖动），所以 ② 必须连续满足。
        """
        _bn = int(getattr(self, "_fence_y_bias_n", 0) or 0)
        _bias = getattr(self, "_fence_y_bias", None)
        _y_trusted = (_bn >= 2 and _bias is not None
                      and abs(float(_bias)) <= float(self.FENCE_Y_BIAS_MAX_PX))
        if _y_trusted:
            try:
                wx = float(snap.world_x)
                wy = float(snap.world_y)
                sy = float(node.surface_y_at(wx))
                # 用自校准后的偏差比较：`raw_dy` 与基线之差才是"真的高低变化"
                _dy = abs(((sy - (wy + self._fence_foot_offset())) - float(_bias)))
                if _dy > float(self.FENCE_FELL_Y_PX):
                    self._fence_fell_why = (f"Y 差 {_dy:.0f}px > "
                                            f"{self.FENCE_FELL_Y_PX:.0f}px"
                                            f"（bias {float(_bias):.0f}px）")
                    return True
            except Exception:
                pass
        cur = self._platform_now(snap)
        if cur is None or int(cur) == int(pid):
            self._fence_off_since = None
            return False
        since = getattr(self, "_fence_off_since", None)
        if since is None:
            self._fence_off_since = float(now)
            self._fence_fell_why = f"单帧切到 #{int(cur)}（等确认）"
            return False
        if (float(now) - float(since)) >= float(self.FENCE_FELL_CONFIRM_SEC):
            self._fence_fell_why = (f"稳定在 #{int(cur)} {float(now) - float(since):.2f}s "
                                    f"≠ 锁定 #{int(pid)}")
            return True
        return False

    def _fence_force_exit(self, reason: str, now: float) -> None:
        """C-330/C-367：强制解除围栏 —— 硬件强松 + 清锁定 + 告警，交回上层让 RECOVER 接管。"""
        why = str(getattr(self, "_fence_fell_why", "") or "")
        _prev_dir = getattr(self, "_wfence_dir", None)
        if "掉离" in str(reason):
            self._wfence_consec_timeouts = 0
        else:
            self._wfence_consec_timeouts = int(getattr(self, "_wfence_consec_timeouts", 0) or 0) + 1
        self._wfence_active = False
        self._wfence_pid = None
        self._wfence_dir = None
        self._wfence_started_at = 0.0
        self._fence_off_since = None
        self._fence_y_bias = None
        self._fence_y_bias_n = 0
        self._wfence_min_dist = None
        self._wfence_wrong_since = 0.0
        self._stuck_mark = None
        self._fence_released_at = float(now)
        try:
            self._force_release_moves(release_all=(int(self._wfence_consec_timeouts) >= 2))
        except Exception:
            pass
        if int(self._wfence_consec_timeouts) >= 3 and _prev_dir in ("left", "right"):
            _opp = "left" if _prev_dir == "right" else "right"
            if not getattr(self, "dry_run", False):
                _tap_fn = getattr(getattr(self, "driver", None), "tap", None)
                if callable(_tap_fn):
                    try:
                        _tap_fn(_opp, 40)
                    except Exception:
                        pass
            self.log(f"[wfence] 连续 {self._wfence_consec_timeouts} 次超时未回安全区"
                     f" → 硬件全松 + 轻点释放反方向 {_opp}")
        self.log(f"[wfence] 强制解除围栏：{reason}"
                 + (f"（{why}）" if why else "")
                 + " → 松键交回上层（RECOVER 可接管）")
        self._fence_fell_why = ""

    def _world_fence(self, snap: Snapshot) -> bool:
        """世界坐标硬围栏：直接拿地图文件的平台边界 [x_min, x_max] 跟 world_x 比。

        屏幕坐标围栏在两种情况下会失灵 —— 相机在地图边缘被钳制、铭牌锚点识别跑偏，
        此时 `platform_bounds` 的整段投影会横向偏移，角色被放行走出平台（C-163 实测：
        在 #6 追怪到 world x=1441 > 1389，围栏没拦住，掉到 #1）。世界坐标不受这两者影响，
        且 D-052 已定「平台边界以地图文件为准」，所以这里作为最后一道硬闸。

        返回 True 表示本 tick 已被接管。
        """
        now = time.perf_counter()
        if self.graph is None or not getattr(snap, "locate_ok", False):
            return False
        nodes = getattr(self.graph, "nodes", None)
        if nodes is None:
            return False
        pid = self._platform_now(snap)
        if pid is None:
            return False
        # C-249：**围栏期间锁定触发平台**。实机 #6 右边缘越界后，`_platform_now` 一帧跳到
        # #1（大平台），旧代码拿 #1 的边界判定"已回安全区"直接解围栏 → 立刻 ATTACK 掉层。
        # 一旦 `_wfence_active`，只用 `_wfence_pid` 的边界解除。
        _locked = bool(getattr(self, "_wfence_active", False)) and \
            getattr(self, "_wfence_pid", None) is not None
        if _locked:
            pid = int(self._wfence_pid)
        node = nodes.get(int(pid))
        if node is None or float(node.length) < 120.0:
            return False                      # 短台阶/小平台不设闸（跳上跳下会误判）
        if getattr(self, "_fence_override", None) and getattr(self, "_fence_override_pid", None) is None:
            self._fence_override_pid = int(pid)      # C-246：CLI 覆盖绑定首个平台
        lo, hi, _fsrc = self._resolve_world_fence_bounds(node, pid)
        margin = max(20, int(self.fence_margin)) + int(self._fence_jitter)
        try:
            self.dbg["fence_world_lo"] = round(lo, 1)
            self.dbg["fence_world_hi"] = round(hi, 1)
            self.dbg["fence_src"] = _fsrc
            # C-286：拓扑图可视化需要"围栏属于哪个平台 + 多新鲜"——
            # 世界围栏与屏幕 band（dbg["band"]，画面像素）严格解耦。
            self.dbg["fence_pid"] = int(pid)
            self.dbg["fence_world_at"] = time.perf_counter()
            # C-325：锚点中点状态（网页/拓扑展示）
            self.dbg["anchor_center_x"] = (round(float(self._anchor_center_x), 1)
                                           if self._anchor_center_x is not None else None)
            self.dbg["anchor_locked"] = bool(self._anchor_center_x is not None)
            self.dbg["patrol_range_mode"] = str(getattr(self, "patrol_range_mode", "platform"))
        except Exception:
            pass
        wx = float(snap.world_x)
        # C-250：**方向滞后前瞻**（对应 SKILL Phase3 的 `obs_lag_sec`）。小地图 5Hz +
        # 传输延迟会让角色"已经出界 30~40px 才被看到"，等真越界再撤常常来不及。
        # 按住方向时按 `fence_lag_lead_px`（默认 20px）提前判越界。
        try:
            _lead = float(self.cfg.get("fence_lag_lead_px", 20) or 0.0)
            _hd = str(getattr(self, "_held_dir", "") or "")
            if _lead > 0.0 and _hd in ("left", "right") \
                    and not getattr(self, "_wfence_active", False):
                wx = wx + _lead if _hd == "right" else wx - _lead
        except Exception:
            pass
        # C-245：**回撤滞回**。越界后必须退回 `margin + fence_release_extra_px` 才算安全，
        # 否则"刚退回 1px 就解围栏 → 又在崖边吃击退/obs_lag 掉下去"（真机 #1 边缘反复掉层）。
        _extra = float(self.cfg.get("fence_release_extra_px", 70) or 0.0)
        # C-325：窄锚点区间不能让滞回带宽超过区间本身，否则“退回后仍在带内”会永久锁死。
        try:
            _band_w = float(hi) - float(lo)
            if _band_w > 0:
                _extra = min(_extra, max(10.0, 0.4 * _band_w))
        except Exception:
            pass
        # C-246：滞回带必须基于**解析后的真实围栏 lo/hi**（含左右不对称 margin 与自定义区间），
        # 否则不对称配置下滞回带会算错（实测 B6/B12 用例）。
        _lo2 = float(lo) + _extra
        _hi2 = float(hi) - _extra
        if getattr(self, "_wfence_active", False):
            # C-330：① 最长持续时间兜底（4.5s 还没回安全区 = 被顶死，不是还在走）
            _fstart = float(getattr(self, "_wfence_started_at", 0.0) or 0.0)
            if _fstart > 0.0 and (now - _fstart) > float(self.FENCE_MAX_SEC):
                self._fence_force_exit(
                    f"FENCE 持续 {now - _fstart:.1f}s 未回安全区", now)
                return False
            # C-330：② 先自校准 Y 基线（只在仍判在锁定平台上时），再判掉层
            self._fence_update_y_bias(snap, node)
            if self._fence_fell(snap, pid, node, now):
                self._fence_force_exit("已掉离锁定平台", now)
                return False
            _center = self._fence_center_x(pid, node)
            _safe = (_lo2 <= wx <= _hi2) or (abs(wx - _center) <= max(1.0, _extra))
            if _safe:
                self._wfence_active = False
                self._wfence_dir = None
                self._wfence_pid = None
                # C-330：正常回撤成功也要清看门狗状态（下次重新计时）
                self._wfence_started_at = 0.0
                self._fence_off_since = None
                self._fence_fell_why = ""
                self._fence_y_bias = None
                self._fence_y_bias_n = 0
                self._wfence_consec_timeouts = 0
                self._wfence_min_dist = None
                self._wfence_wrong_since = 0.0
                # C-246：刚出围栏要清 stuck 计时，否则"换向那 1.2s 没位移"会被误判下移自救
                self._stuck_mark = None
                self._fence_released_at = time.perf_counter()
                self.log(f"[wfence] 已退回安全区（x={wx:.0f}，需 ≤{_lo2:.0f} 或 ≥{_hi2:.0f}，"
                         f"或距中心 ≤{_extra:.0f}px）→ 解除围栏")
                return False
            # C-367：反向漂移检查 —— 围栏期间距离中点不降反增（超过最优距离 + 35px 持续 ≥0.8s）
            # 说明硬件/游戏侧仍卡在反方向按住状态 → 立刻硬件全松并重发方向键
            _dist_now = abs(wx - _center)
            _min_d = getattr(self, "_wfence_min_dist", None)
            if _min_d is None or _dist_now < float(_min_d):
                self._wfence_min_dist = float(_dist_now)
                self._wfence_wrong_since = 0.0
            elif _dist_now > float(_min_d) + float(self.FENCE_WRONG_WAY_PX):
                _wsince = float(getattr(self, "_wfence_wrong_since", 0.0) or 0.0)
                if _wsince <= 0.0:
                    self._wfence_wrong_since = float(now)
                elif (float(now) - _wsince) >= float(self.FENCE_WRONG_WAY_SEC):
                    self._wfence_wrong_since = float(now)
                    self._wfence_min_dist = float(_dist_now)
                    _want_dir = "right" if _center > wx else "left"
                    self.log(f"[wfence] 反向漂移自救（x={wx:.0f} 远离中点 {_center:.0f}，"
                             f"距={_dist_now:.0f} > min={float(_min_d):.0f}+{self.FENCE_WRONG_WAY_PX:.0f}）"
                             f"→ 硬件全松并重发 {_want_dir}")
                    self._force_release_moves(release_all=True)
                    self._hold_dir(_want_dir)
            # 仍在滞回带内：继续往中心撤
            pass
        elif lo <= wx <= hi:
            self._wfence_dir = None
            return False
        else:
            _enter_center = self._fence_center_x(pid, node)
            self._wfence_active = True
            self._wfence_pid = int(pid)      # C-249：锁定本次围栏的平台
            # C-330：进入时刻 + 清掉上一轮的掉层判定状态
            self._wfence_started_at = float(now)
            self._fence_off_since = None
            self._fence_fell_why = ""
            self._fence_y_bias = None
            self._fence_y_bias_n = 0
            self._wfence_min_dist = abs(wx - _enter_center)
            self._wfence_wrong_since = 0.0
            _extra_v = float(self.cfg.get("fence_release_extra_px", 70) or 0.0)
            self.log(f"[wfence] 越过硬边界需退回 {_extra_v:.0f}px 缓冲才解除"
                     f"（x={wx:.0f}，平台 #{pid}，安全区 [{_lo2:.0f},{_hi2:.0f}]）")
            self._fence_enter_reset(pid)
            _enter_dir = "right" if _enter_center > wx else "left"
            _opp_enter = "left" if _enter_dir == "right" else "right"
            if getattr(self, "_held_dir", None) == _enter_dir:
                try:
                    _cm = getattr(getattr(self, "driver", None), "cancel_moves", None)
                    if callable(_cm):
                        _cm((_opp_enter,))
                except Exception:
                    pass
        center = self._fence_center_x(pid, node)      # C-325：锚点模式朝自定义区间中点回撤
        direction = "right" if center > wx else "left"
        if self._wfence_dir != direction:
            self._wfence_dir = direction
            self.log(f"[wfence] world x={wx:.0f} 越过 #{pid} 围栏 [{lo:.0f},{hi:.0f}] → 朝中点 {center:.0f} 走")
        # C-329：**只在方向真的变了才动键**。旧实现每 tick 先 `_release_moves()` 再
        # `_hold_dir()`，等于以 40Hz 反复发 up→down（审计里 24~27ms 周期、间隔 0~1ms）。
        if self._held_dir != direction:
            self._hold_dir(direction)
        self._set_state("FENCE", f"世界围栏 #{pid} {wx:.0f}→{center:.0f}")
        return True

    def _smart_cfg(self) -> dict:
        """C-363：合并 `grind.smart_grind` 配置与默认参数（纯查表，零 IO）。"""
        raw = getattr(self, "cfg", None) or {}
        sg = raw.get("smart_grind") if isinstance(raw, dict) else None
        sg = sg if isinstance(sg, dict) else {}
        return {
            "center_bias_enabled": bool(sg.get("center_bias_enabled", True)),
            "center_bias": max(0.0, min(1.0, float(sg.get("center_bias", 0.85) or 0.85))),
            "aoe_only_reposition": bool(sg.get("aoe_only_reposition", True)),
            "aoe_reposition_max_dx": max(40.0, float(sg.get("aoe_reposition_max_dx", 240.0) or 240.0)),
            "teleport_preview_enabled": bool(sg.get("teleport_preview_enabled", True)),
            "teleport_preview_min_gain": max(1, int(sg.get("teleport_preview_min_gain", 1) or 1)),
            "teleport_fresh_unlock": bool(sg.get("teleport_fresh_unlock", True)),
            "teleport_max_settle_sec": max(0.15, float(sg.get("teleport_max_settle_sec", 0.40) or 0.40)),
            "widescreen_turnback_enabled": bool(sg.get("widescreen_turnback_enabled", True)),
            "widescreen_edge_pad_px": max(0.0, float(sg.get("widescreen_edge_pad_px", 45.0) or 45.0)),
            "widescreen_turnback_cd_sec": max(0.2, float(sg.get("widescreen_turnback_cd_sec", 1.2) or 1.2)),
            "heatmap_camp_enabled": bool(sg.get("heatmap_camp_enabled", True)),
            "heatmap_window_sec": max(15.0, float(sg.get("heatmap_window_sec", 240.0) or 240.0)),
            "heatmap_grid_px": max(5.0, float(sg.get("heatmap_grid_px", 40.0) or 40.0)),
            "heatmap_min_samples": max(1, int(sg.get("heatmap_min_samples", 3) or 3)),
            "heatmap_camp_prob": max(0.0, min(1.0, float(sg.get("heatmap_camp_prob", 0.75) or 0.75))),
        }

    def _ensure_heatmap(self):
        """惰性初始化/获取 L4 出怪热力滑窗（兼容 __new__ 测试桩）。"""
        hm = getattr(self, "_heatmap", None)
        if hm is None:
            from src.engine.skill_select import MobHeatmap
            sc = self._smart_cfg()
            hm = MobHeatmap(
                window_sec=sc["heatmap_window_sec"],
                grid_px=sc["heatmap_grid_px"],
                min_samples=sc["heatmap_min_samples"],
            )
            self._heatmap = hm
        return hm

    def _platform_safe_world_bounds(self, snap: Snapshot) -> Optional[Tuple[int, float, float]]:
        """返回当前平台安全巡逻世界区间 `(pid, lo, hi)`。"""
        if self.graph is None or not getattr(snap, "locate_ok", False):
            return None
        pid = self._platform_now(snap)
        if pid is None:
            return None
        node = (getattr(self.graph, "nodes", None) or {}).get(int(pid))
        if node is None:
            return None
        if self._anchor_mode():
            ab = self._anchor_bounds(node, int(pid))
            if ab is not None:
                return (int(pid), float(ab[0]), float(ab[1]))
        lo, hi, _src = self._resolve_world_fence_bounds(node, int(pid))
        return (int(pid), float(lo), float(hi))

    def _record_mob_heatmap(self, snap: Snapshot, now: float) -> int:
        """L4：轻量记录同平台活怪的世界 X（0.5s 节流，严格不混算坐标系）。"""
        sc = self._smart_cfg()
        if not sc["heatmap_camp_enabled"]:
            return 0
        if not getattr(snap, "locate_ok", False) or snap.player_anchor is None:
            return 0
        bounds = self._platform_safe_world_bounds(snap)
        if bounds is None:
            return 0
        pid, safe_lo, safe_hi = bounds
        level = self._same_level_targets(snap)
        if not level:
            return 0
        ax = float(snap.player_anchor[0])
        wx = float(snap.world_x)
        wxs: List[float] = []
        for m in level:
            try:
                m_wx = wx + (float(m.center[0]) - ax)
                if safe_lo - 120.0 <= m_wx <= safe_hi + 120.0:
                    wxs.append(m_wx)
            except (TypeError, ValueError, IndexError, AttributeError):
                continue
        if not wxs:
            return 0
        hm = self._ensure_heatmap()
        return hm.record(pid, wxs, now)

    def _heatmap_camp_screen_x(self, snap: Snapshot, lo: int, hi: int, now: float) -> Optional[float]:
        """L4：求解热力黄金蹲点并转换回屏幕 X（夹在围栏安全带内）。"""
        sc = self._smart_cfg()
        if not sc["heatmap_camp_enabled"] or snap.player_anchor is None:
            return None
        bounds = self._platform_safe_world_bounds(snap)
        if bounds is None:
            return None
        pid, safe_lo, safe_hi = bounds
        aoe_params, _ = self._aoe_params()
        if aoe_params is None:
            aoe_params = getattr(self, "attack_params", None)
        hw = getattr(snap, "frame_hw", None) or (768, 1366)
        fw = int(hw[1]) if len(hw) >= 2 and hw[1] else 1366
        hm = self._ensure_heatmap()
        cb = sc["center_bias"] if sc["center_bias_enabled"] else 0.0
        camp = hm.golden_camp_x(
            pid,
            aoe_params,
            now=now,
            anchor_x=float(snap.world_x),
            x_min=safe_lo,
            x_max=safe_hi,
            facing=str(getattr(self, "facing", "right") or "right"),
            frame_w=fw,
            center_bias=cb,
        )
        if camp is None:
            return None
        camp_wx, camp_w = camp
        scr_x = float(snap.player_anchor[0]) + (float(camp_wx) - float(snap.world_x))
        scr_x = max(float(lo), min(float(hi), scr_x))
        try:
            self.dbg["heatmap_camp_x"] = round(float(camp_wx), 1)
            self.dbg["heatmap_camp_weight"] = round(float(camp_w), 1)
        except Exception:
            pass
        return scr_x

    def _maybe_widescreen_turnback(
        self,
        snap: Snapshot,
        now: float,
        px: int,
        target: int,
        base_lo: float,
        base_len: float,
        lo: int,
        hi: int,
        sc: dict,
    ) -> Optional[int]:
        """L3：宽屏可见半侧安全区已全部入镜且无怪 → 提前掉头折返，避免撞墙傻跑。"""
        if not sc.get("widescreen_turnback_enabled", True):
            return None
        if now < float(getattr(self, "_l3_turnback_cd_until", 0.0) or 0.0):
            return None
        if not getattr(snap, "locate_ok", False):
            return None
        tol = int(getattr(self, "arrive_tolerance", 16) or 16)
        if abs(px - target) <= tol:
            return None
        if self._same_level_targets(snap):
            return None
        bounds = self._platform_safe_world_bounds(snap)
        if bounds is None:
            return None
        _pid, safe_wlo, safe_whi = bounds
        hw = getattr(snap, "frame_hw", None) or (768, 1366)
        fw = float(hw[1]) if len(hw) >= 2 and hw[1] else 1366.0
        wx = float(snap.world_x)
        edge_pad = float(sc.get("widescreen_edge_pad_px", 45.0) or 45.0)
        turn_jitter = float(trunc_gauss(0.0, 12.0, -24.0, 24.0))
        vis_lo = wx - float(px) + edge_pad
        vis_hi = wx + (fw - float(px)) - edge_pad

        going_right = target > px
        if going_right:
            # 右半侧尽头已在视野内且左侧仍有未见平台区，避免短台原地反复掉头
            if not (vis_hi >= safe_whi - turn_jitter and vis_lo > safe_wlo + 40.0):
                return None
            new_dir = "left"
        else:
            if not (vis_lo <= safe_wlo + turn_jitter and vis_hi < safe_whi - 40.0):
                return None
            new_dir = "right"

        # 对侧目标优先切向热力黄金蹲点（若在对侧），否则切向对侧巡逻点
        camp_scr = self._heatmap_camp_screen_x(snap, lo, hi, now)
        if camp_scr is not None and ((new_dir == "left" and camp_scr < px - tol) or (new_dir == "right" and camp_scr > px + tol)):
            new_norm = (camp_scr - base_lo) / max(1.0, base_len)
        elif new_dir == "left":
            new_norm = float(trunc_gauss(0.18, 0.08, 0.08, 0.38))
        else:
            new_norm = float(trunc_gauss(0.82, 0.08, 0.62, 0.92))
        self._patrol_target_norm = max(0.02, min(0.98, new_norm))
        self._last_patrol_norm = self._patrol_target_norm
        new_target = max(lo, min(hi, int(base_lo + base_len * self._patrol_target_norm)))
        self._l3_turnback_cd_until = now + float(sc.get("widescreen_turnback_cd_sec", 1.2) or 1.2)
        try:
            self.dbg["l3_turnback_dir"] = new_dir
        except Exception:
            pass
        self.log(f"[patrol] 宽屏空场提前折返 → {new_dir}（vis=[{vis_lo:.0f},{vis_hi:.0f}] safe=[{safe_wlo:.0f},{safe_whi:.0f}] target={new_target}）")
        return new_target

    def _patrol_step(self, snap: Snapshot):
        """拟人化单平台巡逻（全程时间戳驱动，不阻塞）。

        - 目标点用**归一化比例**（0~1）生成，再按当前平台跨度映射成像素，避免镜头漂移导致折返点漂移；
        - 换向走 `human.turn_gap()`（在 `_hold_dir` 里）、起步走 `human.reaction()`；
        - 目标点 / 围栏偏移 / 到达容差 / 停留时长全部用偏态随机（trunc_gauss / lognormal）；
        - DWELL 期间偶发"转身观望"或 fidget 停顿；长距离 POSITION 偶发一次短跳（远离边缘才跳）。
        """
        now = time.perf_counter()
        if snap.player_anchor is None:
            return
        _ck = getattr(self, "_chase", None)
        if _ck is not None:
            _ck.idle_clear(now, after=getattr(self, "chase_lock_ttl", 1.0))
        px = int(snap.player_anchor[0])
        # C-325：锚点模式但中点还没锁 → 在 home_pid 上原地停稳等待（禁止盲目乱走）；
        # 人已不在 home_pid 时这里**不拦**（回层由前面的 `_recover_step()` 负责）。
        if self._anchor_mode() and self._anchor_center_x is None:
            _cur_pid = self._platform_now(snap)
            if self.home_pid is None or _cur_pid is None or int(_cur_pid) == int(self.home_pid):
                self._release_moves()
                self._patrol_target_norm = None
                self._set_state("WAIT_ANCHOR", "等待有效坐标锁定巡逻中点（原地停稳）")
                return
        span = self._span_of(snap)
        if span is None:
            # 平台边界不可信（当帧没量到、缓存也过期）→ 原地停稳，绝不按整屏宽度乱走
            self._release_moves()
            self._patrol_target_norm = None
            self._set_state("IDLE", "平台边界不可信 → 原地停稳")
            return
        left, right = span
        span_len = max(1.0, float(right - left))
        band = self._safe_band(snap)
        lo, hi = band if band is not None else (left, right)
        # C-325：锚点模式下折返点必须落在自定义世界区间内（与实际围栏对齐）。
        # 换算走「相机 1:1 平移假设」：screen_x = player_anchor_x + (world_x - snap.world_x)。
        # **不与 `_safe_band()` 叠加**（那会再吃一次 `_edge_margin_rand`，贴边区间会被二次压缩甚至倒置）；
        # 只与平台 span 留 20px 安全距求交。
        _anchor_band = None
        _target_base_lo, _target_base_len = float(left), span_len
        if self._anchor_mode():
            _nd = None
            try:
                _nodes = getattr(self.graph, "nodes", None) or {}
                _pid = self._platform_now(snap)
                _nd = _nodes.get(int(_pid)) if _pid is not None else None
            except Exception:
                _nd = None
            if _nd is not None:
                _ab = self._anchor_bounds(_nd, int(_pid))
                if _ab is not None:
                    _wx = float(snap.world_x)
                    _scr_lo = float(px) + (float(_ab[0]) - _wx)
                    _scr_hi = float(px) + (float(_ab[1]) - _wx)
                    _alo = max(_scr_lo, float(left) + 20.0)
                    _ahi = min(_scr_hi, float(right) - 20.0)
                    if _ahi - _alo >= 40.0:
                        _anchor_band = (_alo, _ahi)
                    elif _scr_hi - _scr_lo >= 40.0:
                        # 与 span 求交过窄（相机贴边/长平台被裁）→ 用锚点区间本身，别把折返点压成一条线
                        _anchor_band = (_scr_lo, _scr_hi)
        if _anchor_band is not None:
            lo, hi = int(round(_anchor_band[0])), int(round(_anchor_band[1]))
            _target_base_lo, _target_base_len = float(lo), max(1.0, float(hi - lo))

        # ---- 反应延迟未到：原地不动（非阻塞） ----
        if now < self._move_ready_at:
            self._release_moves()
            self._set_state("IDLE", f"反应延迟 {self._move_ready_at - now:.2f}s")
            return

        # ---- 停留中 ----
        if now < self._dwell_until:
            self._release_moves()
            self._set_state("DWELL", f"停留至 {self._dwell_until - now:.1f}s")
            # DWELL 内偶发自然小动作：轻点反方向转身观望
            if now >= self._fidget_at and random.random() < 0.35:
                side = "left" if self.facing == "right" else "right"
                self._tap_nb(side, self._dwell_ms(60, 130))
                self.log(f"[human] 停留中转身观望（{side}）")
                self._fidget_at = now + float(trunc_gauss(2.2, 0.8, 0.8, 4.5))
            return

        # ---- 选目标点（归一化比例 → 像素） ----
        _smart = self._smart_cfg()
        if self._patrol_target_norm is None:
            self._patrol_index += 1
            if self._variant_left <= 0:
                self._patrol_variant = random.choices([0, 1, 2], weights=[6, 3, 2])[0]
                self._variant_left = random.randint(1, 3)
                # 围栏抖动与到达容差：偏态随机（不再均匀 / 固定像素）
                self._fence_jitter = int(trunc_gauss(0, 6, -14, 14))
                self._edge_margin_rand = float(lognormal(math.log(70), 0.18, 45, 120))
                self.arrive_tolerance = int(trunc_gauss(16, 5, 8, 30))
            self._variant_left -= 1
            _camp_scr = self._heatmap_camp_screen_x(snap, lo, hi, now)
            if _camp_scr is not None and (self._patrol_variant == 2 or random.random() < _smart["heatmap_camp_prob"]):
                _cscr = max(float(lo), min(float(hi), _camp_scr + float(trunc_gauss(0.0, 12.0, -25.0, 25.0))))
                self._patrol_target_norm = max(0.02, min(0.98, (_cscr - _target_base_lo) / max(1.0, _target_base_len)))
            elif self._patrol_variant == 1:
                self._patrol_target_norm = random.choice([0.08, 0.92])
            elif self._patrol_variant == 2:
                self._patrol_target_norm = float(trunc_gauss(0.5, 0.08, 0.3, 0.7))
            else:
                prev_norm = getattr(self, "_last_patrol_norm", 0.5)
                nm = float(trunc_gauss(1.0 - prev_norm, 0.18, 0.08, 0.92))
                self._patrol_target_norm = nm
            self._last_patrol_norm = self._patrol_target_norm
            # 起步反应延迟
            self._move_ready_at = now + float(self.human.reaction())

        target = int(_target_base_lo + _target_base_len * self._patrol_target_norm)
        target = max(lo, min(hi, target))
        _turn_target = self._maybe_widescreen_turnback(
            snap, now, px, target, _target_base_lo, _target_base_len, lo, hi, _smart)
        if _turn_target is not None:
            target = _turn_target

        # ---- 到位 ----
        if abs(px - target) <= self.arrive_tolerance:
            self._release_moves()
            self._patrol_target_norm = None
            base = float(trunc_gauss((self.dwell_range[0] + self.dwell_range[1]) / 2.0,
                                     (self.dwell_range[1] - self.dwell_range[0]) / 5.0,
                                     self.dwell_range[0], self.dwell_range[1]))
            if self._patrol_variant == 2:
                base *= float(lognormal(math.log(1.35), 0.15, 1.05, 1.9))
            self._dwell_until = now + base
            self._fidget_at = now + float(trunc_gauss(base * 0.5, 0.6, 0.4, base))
            self._set_state("DWELL", f"到达 x={px}，停留 {base:.1f}s")
            return

        # ---- 移动中：偶发短跳（远离边缘） ----
        dist = abs(px - target)
        if (dist > 120 and now >= self._jump_at
                and (px - lo) > 60 and (hi - px) > 60 and random.random() < 0.12):
            self._hold_dir("right" if target > px else "left")
            self._tap_nb(str(self.cfg.get("jump_key", "space")), self._dwell_ms(65, 115))
            self._jump_at = now + float(trunc_gauss(4.0, 1.5, 1.5, 8.0))
            self.log("[human] 长距离走动中短跳一次")

        self._hold_dir("right" if target > px else "left")
        self._set_state("POSITION", f"走向 {target}（当前 {px}）")


    # ---------------- 全图模式：多因子评分切层调度（C-175 / C-321） ----------------
    def _switch_platforms(self):
        """可切换平台列表：显式配置优先，否则取图里够长的平台（按 id 升序）。"""
        plats = [int(x) for x in (self.auto_switch_platforms or [])]
        if plats:
            return plats
        nodes = getattr(self.graph, "nodes", None) or {}
        try:
            return sorted(int(n.id) for n in nodes.values()
                          if float(getattr(n, "length", 0) or 0) >= 120.0)
        except Exception:
            return []

    def _visible_mobs_by_platform(self, snap: Snapshot, cand_pids: List[int],
                                  fence_lo: Optional[float] = None,
                                  fence_hi: Optional[float] = None) -> Dict[int, int]:
        """按当前帧角色锚点差分将视野内活怪归属到候选平台（严格世界坐标差分，不混算视口坐标）。

        C-333：可选 `fence_lo/fence_hi`（**世界坐标**）—— 只统计围栏内的怪，
        避免把"能看见但走不到"的围栏外怪算成"本台有怪"。
        """
        counts: Dict[int, int] = {int(pid): 0 for pid in cand_pids}
        anchor = getattr(snap, "player_anchor", None)
        if anchor is None or not getattr(snap, "locate_ok", False):
            return counts
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes:
            return counts
        try:
            ax, ay = float(anchor[0]), float(anchor[1])
            pwx = float(snap.world_x)
            cur = self._platform_now(snap)
            cur_nd = nodes.get(int(cur)) if cur is not None else None
            p_surface = (float(cur_nd.surface_y_at(pwx)) if cur_nd is not None
                         else float(snap.world_y))
        except Exception:
            return counts

        cand_nodes = [(int(pid), nodes[int(pid)]) for pid in cand_pids if int(pid) in nodes]
        if not cand_nodes:
            return counts

        for m in (getattr(snap, "monsters", None) or []):
            try:
                if self._is_dead_mob(m) or self._is_filtered_mob(m):
                    continue
                if self._monster_in_ui(m.bbox):
                    continue
                bx, by, bw, bh = m.bbox
                mwx = pwx + (float(m.center[0]) - ax)
                mwy = p_surface + (float(by) + float(bh) - ay)
                if fence_lo is not None and fence_hi is not None \
                        and not (float(fence_lo) <= mwx <= float(fence_hi)):
                    continue
            except Exception:
                continue
            best_pid, best_dy = None, None
            for pid, nd in cand_nodes:
                try:
                    if not (float(nd.x_min) - 20.0 <= mwx <= float(nd.x_max) + 20.0):
                        continue
                    sy = float(nd.surface_y_at(mwx))
                except Exception:
                    sy = float(getattr(nd, "y", 0.0))
                dy = abs(sy - mwy)
                if dy <= 55.0 and (best_dy is None or dy < best_dy):
                    best_pid, best_dy = pid, dy
            if best_pid is not None:
                counts[best_pid] = counts.get(best_pid, 0) + 1
        return counts

    def _switch_path_cost(self, cur: Optional[int], target_pid: int) -> Optional[float]:
        """调用 `graph.find_path(cur, p)` 估算 A* 切层代价；无可行路径返回 None。"""
        if cur is None or self.graph is None:
            return 0.0
        find_fn = getattr(self.graph, "find_path", None)
        if not callable(find_fn):
            return 0.0
        try:
            edges = find_fn(
                int(cur), int(target_pid),
                allow_portal=bool(self.cfg.get("path_allow_portal", False)),
            )
        except TypeError:
            try:
                edges = find_fn(int(cur), int(target_pid))
            except Exception:
                return None
        except Exception:
            return None
        if not edges:
            return None
        total = 0.0
        for e in edges:
            try:
                total += float(getattr(e, "cost", 1.0) or 1.0)
            except (TypeError, ValueError):
                total += 1.0
        return total

    def _record_switch_failure(self, pid: Optional[int], now: float, why: str = "") -> None:
        """切层 PathFSM 失败/超时 → 对该平台施加失败退避并递增失败计数。"""
        if pid is None:
            return
        pid = int(pid)
        cnt = int(self._sw_fail_counts.get(pid, 0)) + 1
        self._sw_fail_counts[pid] = cnt
        backoff = float(getattr(self, "auto_switch_fail_backoff", 20.0) or 20.0)
        self._sw_fail_backoff_until[pid] = float(now) + backoff
        self.log(f"[switch] 前往平台 #{pid} 失败（第 {cnt} 次，{why or 'PathFSM 失败'}）"
                 f"→ 退避 {backoff:.1f}s")

    def _touch_stay(self, pid: Optional[int], now: float) -> None:
        """C-333：平台变化 → 刷新驻留计时（`max_stay_sec` 的地基）。"""
        if pid is None:
            return
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return
        if getattr(self, "_stay_pid", None) != pid:
            self._stay_pid = pid
            self._stay_since = float(now)

    def _stay_sec(self, cur: Optional[int], now: float) -> float:
        """当前平台已连续驻留多少秒（平台变了返回 0）。"""
        if cur is None or getattr(self, "_stay_pid", None) != int(cur):
            return 0.0
        return max(0.0, float(now) - float(getattr(self, "_stay_since", 0.0) or 0.0))

    def _in_cast_lock(self, now: float) -> bool:
        """C-333：是否在施法锁（CAST_LOCK）内 —— 纯时间戳，不阻塞。"""
        lk = getattr(self, "_chase", None)
        if lk is None:
            return False
        try:
            return float(now) < float(getattr(lk, "cast_until", 0.0) or 0.0)
        except (TypeError, ValueError):
            return False

    def _fence_world_span(self, cur: Optional[int]):
        """取当前平台最近一次的**世界坐标**围栏区间（没有就返回 (None, None)）。"""
        if cur is None:
            return None, None
        try:
            if self.dbg.get("fence_pid") != int(cur):
                return None, None
            lo = self.dbg.get("fence_world_lo")
            hi = self.dbg.get("fence_world_hi")
            if lo is None or hi is None:
                return None, None
            return float(lo), float(hi)
        except Exception:
            return None, None

    def _cur_platform_has_targets(self, snap: Snapshot) -> Optional[bool]:
        """C-333：本台是否**真的**有可打目标。

        返回三态：
          True  —— 本台（且围栏内）有活怪；
          False —— 确认本台没有；
          None  —— 观测不可用（未定位/无锚点/无图），调用方应保持原判据不动。

        与旧实现的区别：**不再用 `_same_level_targets()` 的全屏兜底**
        （`if not keep: keep = list(snap.monsters)`）—— 那会把上下层的怪、
        围栏外走不到的怪也算成"本台有怪"，于是永远不换台。
        """
        cur = self._platform_now(snap)
        if cur is None:
            return None
        # 视野里一只怪都没有 → 无论能否定位，都确定"本台无怪"（空列表是硬结论）
        _mobs = list(getattr(snap, "monsters", None) or [])
        if not _mobs:
            try:
                self.dbg["cur_platform_mobs"] = 0
            except Exception:
                pass
            return False
        if not getattr(snap, "locate_ok", False) or getattr(snap, "player_anchor", None) is None:
            return None
        lo, hi = self._fence_world_span(cur)
        try:
            counts = self._visible_mobs_by_platform(snap, [int(cur)], lo, hi)
        except TypeError:
            counts = self._visible_mobs_by_platform(snap, [int(cur)])
        except Exception:
            return None
        try:
            self.dbg["cur_platform_mobs"] = int(counts.get(int(cur), 0))
        except Exception:
            pass
        return int(counts.get(int(cur), 0)) > 0

    def _score_switch_candidates(self, cur: Optional[int], snap: Optional[Snapshot],
                                 now: float) -> List[Tuple[float, int, Dict[str, float]]]:
        """对候选平台按 `w_mob*mobs + w_starve*min(now-last, cap) - w_cost*cost` 评分并降序返回。"""
        pool = [p for p in self._switch_platforms() if p != cur]
        if not pool:
            return []
        cd_map = getattr(self, "_sw_cooldown_until", {})
        fb_map = getattr(self, "_sw_fail_backoff_until", {})
        last_map = getattr(self, "_sw_last_visited_ts", {})
        init_ts = float(getattr(self, "_sw_init_ts", now - float(self.auto_switch_starve_cap)))

        # 1) 优先取既不在短期冷却也不在失败退避中的平台；
        # 2) 若全在冷却中，优先取不在失败退避中的（仅短期防回头）；
        # 3) 若全在失败退避中，取退避最早结束的平台（不死等）。
        cands = [p for p in pool if now >= float(cd_map.get(p, 0.0)) and now >= float(fb_map.get(p, 0.0))]
        if not cands:
            cands = [p for p in pool if now >= float(fb_map.get(p, 0.0))]
        if not cands:
            earliest = min(float(fb_map.get(p, 0.0)) for p in pool)
            cands = [p for p in pool if float(fb_map.get(p, 0.0)) <= earliest + 1e-6]

        mob_map = self._visible_mobs_by_platform(snap, cands) if snap is not None else {}
        cap = float(getattr(self, "auto_switch_starve_cap", 30.0) or 30.0)
        w_mob = float(getattr(self, "auto_switch_w_mob", 2.0))
        w_starve = float(getattr(self, "auto_switch_w_starve", 0.25))
        w_cost = float(getattr(self, "auto_switch_w_cost", 1.0))

        scored: List[Tuple[float, int, Dict[str, float]]] = []
        w_ping = float(getattr(self, "auto_switch_w_pingpong", 2.5) or 0.0)
        w_rec = float(getattr(self, "auto_switch_w_recency", 1.5) or 0.0)
        prev_pid = getattr(self, "_sw_prev_pid", None)
        hist = list(getattr(self, "_sw_history", []) or [])
        rev_cd = max(1e-6, float(getattr(self, "auto_switch_revisit_cd", 6.0) or 6.0))
        for p in cands:
            cost = self._switch_path_cost(cur, p)
            if cost is None:
                continue                        # 无可行路径 → 跳过
            mobs = int(mob_map.get(p, 0))
            last_ts = float(last_map.get(p, init_ts))
            starve = min(max(0.0, float(now) - last_ts), cap)
            starve_n = (starve / cap) if cap > 0.0 else 1.0
            # C-333：饥饿度归一化后作为满额奖励（w_starve 从"每秒"改成"满额分数"），
            # 避免 starve 在 30s 尺度上压过其它一切（旧实现 0.25*30=7.5 分）。
            bonus_starve = w_starve * starve_n * 10.0
            # 反往返：刚从 prev 过来且它还不够饿 → 明显降权（防 A↔B 两点往返）
            pen_ping = (w_ping * (1.0 - starve_n)
                        if (prev_pid is not None and int(p) == int(prev_pid)) else 0.0)
            # 最近去过（最多记 3 个）：按"还要等多久冷却"线性降权
            pen_rec = 0.0
            if int(p) in hist:
                _left = max(0.0, float(cd_map.get(int(p), 0.0)) - float(now))
                pen_rec = w_rec * (1.0 - min(1.0, _left / rev_cd))
            score = w_mob * mobs + bonus_starve - w_cost * cost - pen_ping - pen_rec
            scored.append((score, int(p), {"mobs": float(mobs), "starve": starve,
                                           "starve_n": starve_n, "cost": cost,
                                           "pen_ping": pen_ping, "pen_rec": pen_rec}))
        scored.sort(key=lambda it: (-it[0], it[2]["cost"], it[1]))
        return scored

    def _next_switch_platform(self, cur, snap: Optional[Snapshot] = None,
                              now: Optional[float] = None):
        """多因子评分选下一目标平台；无可切候选返回 None（兼容旧签名 `_next_switch_platform(cur)`）。"""
        t_now = time.perf_counter() if now is None else float(now)
        scored = self._score_switch_candidates(cur, snap, t_now)
        if not scored:
            return None
        return scored[0][1]

    def _maybe_auto_switch(self, snap: Snapshot, now: float):
        """map 模式下同层无怪达 `fast_leave_sec` → 评分选层并启动 PathFSM（非阻塞）。

        返回 True 表示本 tick 已经切走了，调用方必须直接 return，不要再走打怪逻辑。
        """
        if not getattr(self, "auto_switch_enabled", False):
            return False
        if self.path_fsm is not None or self.climb_sess is not None:
            return False                       # 已在切层途中
        if getattr(snap, "dead", False):
            return False
        cur = self._platform_now(snap)
        # C-333：看到"平台变了"就刷新驻留计时
        self._touch_stay(cur, now)
        # C-333：本台真判 —— 不再用 `_same_level_targets()` 的全屏兜底
        # （上下层的怪 / 围栏外走不到的怪不该阻止换台）
        has_tgt = self._cur_platform_has_targets(snap)
        stay = self._stay_sec(cur, now)
        _max_stay = float(getattr(self, "auto_switch_max_stay", 30.0) or 0.0)
        _forced = bool(has_tgt is True and _max_stay > 0.0 and stay >= _max_stay
                       and not self._in_cast_lock(now))
        if has_tgt is True and not _forced:
            self._last_target_at = now
            return False
        if has_tgt is None:
            return False                    # 观测不可用：不动计时、不换台
        # 注意：不能用 `x or now` —— 初始值 0.0 是 falsy，会算成 idle=0 永不触发
        last = getattr(self, "_last_target_at", None)
        if last is None:
            last = now
        idle = now - float(last)
        _fast = float(getattr(self, "auto_switch_fast_leave", 3.0) or 0.0)
        _idle = float(getattr(self, "auto_switch_idle", 12.0) or 12.0)
        leave_thr = min(_idle, _fast) if _fast > 0.0 else _idle
        if not _forced and idle < leave_thr:
            return False
        scored = self._score_switch_candidates(cur, snap, now)
        if not scored:
            if not getattr(self, "_switch_warned", False):
                self._switch_warned = True
                self.log(f"[switch] 无可切换平台（当前 #{cur}，候选 "
                         f"{self._switch_platforms()}）→ 保持巡逻")
            return False
        best_score, nxt, detail = scored[0]
        if nxt == cur:
            return False
        self._last_target_at = now
        self._release_moves()
        if _forced:
            # C-333：强制换台必须同时松攻击键（长按技能会跟着过图/落地吃键）
            try:
                self._release_attack()
            except Exception:
                pass
        if cur is not None:
            self._sw_last_visited_ts[int(cur)] = float(now)
            self._sw_cooldown_until[int(cur)] = float(now) + float(self.auto_switch_revisit_cd)
            if stay > 0.0:
                self._sw_prev_pid = int(cur)
            try:
                self._sw_history = ([int(cur)] + [p for p in self._sw_history
                                                  if int(p) != int(cur)])[:3]
            except Exception:
                self._sw_history = [int(cur)]
        _why = (f"本台驻留 {stay:.1f}s ≥ max_stay {_max_stay:.1f}s（强制）"
                if _forced else f"{idle:.1f}s 本台无目标")
        self.log(f"[switch] {_why}（平台 #{cur}）→ 评分最高 #{nxt}"
                 f"（score={best_score:.2f} mob={int(detail['mobs'])} "
                 f"starve={detail['starve']:.1f}s cost={detail['cost']:.1f} "
                 f"pen=({detail.get('pen_ping', 0.0):.1f}/"
                 f"{detail.get('pen_rec', 0.0):.1f})）")
        if self.start_path(int(nxt)):
            self._sw_target_pid = int(nxt)
            self._set_state("SWITCH", f"#{cur} → #{nxt} ({best_score:.1f})")
            # C-333：换台后驻留计时归零，到达时由 `_touch_stay` 重新起算
            self._stay_pid = None
            self._stay_since = 0.0
            return True
        self._record_switch_failure(int(nxt), now, "start_path 返回 False")
        return False

    def _refresh_potion_human(self, now: float, pot: dict) -> bool:
        """C-310：每 10~20 分钟重新小幅漂移喝药阈值（纯时间戳驱动，不阻塞）。"""
        refresh_at = float(getattr(self, "_pot_thr_refresh_at", 0.0) or 0.0)
        if self._hp_thr_rand is None or self._mp_thr_rand is None or now >= refresh_at:
            hp_base = float(pot.get("hp_threshold", 0.35))
            mp_base = float(pot.get("mp_threshold", 0.15))
            self._hp_thr_rand = max(
                0.25, min(0.90, trunc_gauss(hp_base, 0.04, hp_base - 0.08, hp_base + 0.08)))
            self._mp_thr_rand = max(
                0.10, min(0.80, trunc_gauss(mp_base, 0.035, mp_base - 0.07, mp_base + 0.07)))
            # 下次漂移间隔：10~20 分钟（600~1200s 截断正态）
            self._pot_thr_refresh_at = now + float(trunc_gauss(900.0, 150.0, 600.0, 1200.0))
            return True
        return False

    def _potion_cooldown_sec(self, base_cd: float) -> float:
        """C-310：喝药冷却叠加轻微截断正态抖动（±18%），避免固定 0.600s 机械间隔。"""
        base = max(0.20, float(base_cd or 0.6))
        lo = max(0.20, base * 0.82)
        hi = max(lo, base * 1.22)
        return float(trunc_gauss(base, max(0.01, base * 0.07), lo, hi))

    def _maybe_drink(self, snap: Snapshot):
        """血/蓝低于阈值就按药水键（10Hz 评估 + 冷却 + 读数保护，C-280 / C-310）。

        保护规则见 `src/engine/potion_guard.py`：读数为 None / 低于可信下限 / 单次
        大跌 / 快照过期 / 死亡 / 小游戏接管 → 一律不按键。`dry_run` 时只记日志不注入。
        """
        pot = self.potions
        if not pot.get("enabled", True):
            return
        guard = getattr(self, "_potion_guard", None)
        if guard is None:
            return
        now = time.perf_counter()
        self._refresh_potion_human(now, pot)
        if getattr(self, "_pot_cd_rand", None) is None:
            self._pot_cd_rand = self._potion_cooldown_sec(pot["cooldown_sec"])
        _ov = None
        _chk = getattr(self, "override_check", None)
        if callable(_chk):
            try:
                _ov = bool(_chk())
            except Exception:
                _ov = None
        d = guard.tick(
            hp=snap.hp_ratio, mp=snap.mp_ratio, now=now,
            hp_threshold=self._hp_thr_rand, mp_threshold=self._mp_thr_rand,
            hp_last_drink=self._last_hp_drink, mp_last_drink=self._last_mp_drink,
            cooldown_sec=float(self._pot_cd_rand),
            snap_age=max(0.0, now - float(getattr(snap, "ts", now) or now)),
            dead=bool(getattr(snap, "dead", False)),
            override=bool(_ov),
        )
        if d.get("hp"):
            self._last_hp_drink = now
            self._pot_cd_rand = self._potion_cooldown_sec(pot["cooldown_sec"])
            if self.dry_run:
                self.log("[potion][dry] HP {:.0f}% -> 按 {}".format(
                    float(snap.hp_ratio) * 100, pot["hp_key"]))
            else:
                self._tap_nb(pot["hp_key"])
                self.log("[potion] HP {:.0f}% -> 按 {}".format(
                    float(snap.hp_ratio) * 100, pot["hp_key"]))
        if d.get("mp"):
            self._last_mp_drink = now
            self._pot_cd_rand = self._potion_cooldown_sec(pot["cooldown_sec"])
            if self.dry_run:
                self.log("[potion][dry] MP {:.0f}% -> 按 {}".format(
                    float(snap.mp_ratio) * 100, pot["mp_key"]))
            else:
                self._tap_nb(pot["mp_key"])
                self.log("[potion] MP {:.0f}% -> 按 {}".format(
                    float(snap.mp_ratio) * 100, pot["mp_key"]))

    def _handle_death(self):
        """死亡弹窗处理：松开方向键，点一次「确定」复活，然后等待场景切换。"""
        self._release_moves()
        self._set_state("DEAD", "检测到复活弹窗")
        now = time.perf_counter()
        if now - self._last_death_click < 3.0:
            return
        self._last_death_click = now
        spot = self.cfg.get("death_confirm_xy", [683, 305])
        clicker = getattr(self.driver, "click_client", None)
        if clicker is not None:
            try:
                ok = self._click_client_humanized(clicker, spot[0], spot[1])
                self.log(f"[death] 点击确定复活: {ok}")
            except Exception as exc:
                self.log(f"[death] 点击失败：{exc}")
        else:
            self.log("[death] 当前输入驱动不支持鼠标点击，需人工复活")

    def start_climb(self, rope_world_x: float):
        """由路由触发：启动非阻塞爬绳会话（不会阻塞控制循环）。"""
        from src.engine.climb_fsm import ClimbCfg
        rc = self._ensure_climber()
        if rc is None:
            self.log("[climb] 未配置 climber，忽略")
            return False
        self.climb_sess = ClimbSession(rc, ClimbCfg(), log=self.log,
                                       nav_state_fn=self._snapshot_nav_state)
        # C-173：感知走后台 sensor，控制环不再同步抓帧
        self.climb_sess.sensor = getattr(rc, "sensor", None)
        self.climb_sess.start(rope_world_x)
        # C-179：把"目标绳位"告诉视觉线程 → Kalman 在爬绳时把 world_x 钉在绳上
        self._set_vision_climb(rope_world_x)
        return True

    def _set_vision_climb(self, rope_world_x=None):
        """把爬绳状态单向传给视觉线程（只写 float/bool，无锁）。"""
        v = getattr(self, "vision", None)
        if v is None:
            return
        try:
            v.climbing = rope_world_x is not None
            v.climb_rope_x = None if rope_world_x is None else float(rope_world_x)
        except Exception:
            pass

    def _snapshot_nav_state(self):
        """C-364：返回最新统一导航状态 `(world_x, world_y, vx, confidence, regime)`（无额外耗时）。"""
        try:
            snap = self.vision.snapshot()
        except Exception:
            snap = None
        if snap is None:
            return None
        if not getattr(snap, "locate_ok", False):
            return None
        from src.vision.x_kalman import NavState
        return NavState(
            world_x=float(getattr(snap, "world_x", 0.0) or 0.0),
            world_y=float(getattr(snap, "world_y", 0.0) or 0.0),
            vx=float(getattr(snap, "world_vx", 0.0) or 0.0),
            confidence=float(getattr(snap, "nav_confidence", 0.0) or 0.0),
            regime=str(getattr(snap, "nav_regime", "minimap_only") or "minimap_only"),
            micro_active=str(getattr(snap, "nav_regime", "")) in (
                "single_screen", "left_deadzone", "right_deadzone", "follow"
            ),
            ts=float(getattr(snap, "ts", 0.0) or 0.0),
        )

    def _snapshot_world(self):
        """从最新视觉快照取世界坐标（不额外截图）。

        C-286：**PLAN 阶段瞬时定位丢失宽限**。实机 `grind_20261206_194205.log`
        92~122 行：角色掉到 #1 底部后黄点持续 matched=False，PathFSM PLAN 连续
        6s 拿不到世界坐标 → 中止 → 2s 冷却 → 无限循环回不了 #14。这里在
        **仅 PathFSM 处于 PLAN**（还没开始走，不会拿旧坐标去转向）时，沿用
        最近一次 matched 世界坐标（≤ `world_stale_grace_sec`，默认 2.0s），
        让 `platform_of` 的宽松口径先解析出平台身份把路线规划出来；
        WALK/VERIFY/围栏不受影响（仍旧口径，杜绝旧坐标误导转向）。
        """
        try:
            snap = self.vision.snapshot()
        except Exception:
            snap = None
        now = time.perf_counter()
        if snap is not None and getattr(snap, "locate_ok", False):
            try:
                w = (float(snap.world_x), float(snap.world_y))
            except (TypeError, ValueError):
                w = None
            if w is not None:
                self._last_matched_world = (w, now)
                self._world_stale_logged = False
                return w
        if snap is None:
            return None
        _pf = getattr(self, "path_fsm", None)
        _in_plan = (_pf is not None and not getattr(_pf, "done", True)
                    and str(getattr(_pf, "state", "")) == "PLAN")
        if not _in_plan:
            return None
        _g = getattr(self, "_last_matched_world", None)
        if _g is None:
            return None
        # C-326：PLAN 阶段单独给更宽的宽限（默认 6s）——"规划"只需要知道大概在哪一层，
        # 不需要像素级实时；WALK/VERIFY/_world_fence 仍走实时口径（上面已 `return None`）。
        try:
            _grace = float(self.cfg.get("world_stale_grace_plan_sec",
                                        self.cfg.get("world_stale_grace_sec", 2.0)) or 0.0)
        except Exception:
            _grace = 6.0
        if _grace <= 0.0 or now - _g[1] > _grace:
            return None
        if not getattr(self, "_world_stale_logged", False):
            self._world_stale_logged = True
            self.log(f"[locate] PLAN 宽限：黄点丢失 {now - _g[1]:.1f}s，沿用最近 "
                     f"matched 坐标 ({_g[0][0]:.0f},{_g[0][1]:.0f})（宽限 ≤{_grace:.1f}s）")
        return _g[0]


    def _on_path_loc_freeze(self, reason: str = "") -> None:
        """PathFSM 判出"定位冻结"时的回调：让视觉线程换一个黄点，别拉黑好边。"""
        v = getattr(self, "vision", None)
        if v is None:
            return
        try:
            v.request_relocate(reason)
        except Exception as exc:
            self.log(f"[locate] 请求重置定位失败（忽略）：{exc}")

    def start_path(self, target_pid: int):
        """由上层触发：启动非阻塞跨层路径（不会阻塞控制循环）。

        C-326：启动前**先把当前有效世界坐标刷进 `_last_matched_world`**。
        掉层瞬间 `_recover_step()` 往往拿到的正是刚算出来的新坐标，但视觉线程下一次
        发布可能已经是 `locate_ok=False`；不刷的话 PathFSM 的 PLAN 首帧只能吃到
        2s 宽限里的旧值（或直接 None）→ 6s 后 `中止 规划阶段拿不到世界坐标`。
        """
        try:
            _snap = self.vision.snapshot()
            if _snap is not None and getattr(_snap, "locate_ok", False):
                self._last_matched_world = ((float(_snap.world_x), float(_snap.world_y)),
                                            time.perf_counter())
                self._world_stale_logged = False
        except Exception:
            pass
        rc = self._ensure_climber()
        if rc is None:
            self.log("[pathfsm] 未配置 climber，忽略")
            return False
        # C-287：瞬移边（TELEPORT_*）执行配置 —— 从 grind/physics 聚合给 PathFSM。
        # teleport_key 为空时 PathFSM 自动过滤全部瞬移边（A* 不会规划出来）。
        # C-290：改用 `_cfg_section()` 兼容扁平 cfg，并带上统一开关 `enabled`。
        _g_cfg = self._cfg_section("grind")
        _ph_cfg = self._cfg_section("physics")
        _tp_cfg = {
            "enabled": bool(_g_cfg.get("teleport_enabled", True)),
            "key": str(_g_cfg.get("teleport_key") or ""),
            "settle_sec": float(_g_cfg.get("teleport_settle_sec", 0.39) or 0.39),
            "cooldown_sec": float(_g_cfg.get("teleport_cooldown_sec", 0.55) or 0.55),
            "distance_px": float(_ph_cfg.get("teleport_distance", 180.0) or 180.0),
        }
        self.path_fsm = PathFSM(getattr(rc, "graph", None), rc, self._world_fn,
                                log=self.log, run_log=getattr(self, "run_log", None),
                                map_probe=getattr(self, "_map_probe", None),
                                blocked_edges=set(self.cfg.get("blocked_ladder_ids", []) or []),
                                # C-200：PathFSM 不实现"走进传送点按上"，默认排掉 PORTAL 边
                                allow_portal=bool(self.cfg.get("path_allow_portal", False)),
                                # C-203：同一世界坐标上多条边连续失败 → 是定位冻结
                                # 而不是拓扑不可行，这里让视觉线程换一个黄点。
                                on_loc_freeze=self._on_path_loc_freeze,
                                teleport=_tp_cfg,
                                nav_state_fn=self._snapshot_nav_state)
        # C-245：patrol 模式**锁直达路线** —— 回位绳失败几次也不要换横跨全图的绕路
        # C-289：把瞬移执行配置打进日志一次（避免"以为开了其实全过滤"）
        if not getattr(self, "_tp_cfg_logged", False):
            self._tp_cfg_logged = True
            try:
                _tk = str(_tp_cfg.get("key") or "") if _tp_cfg.get("enabled") else ""
                _why = ("" if _tk else
                        "（开关=关 → 全部瞬移边过滤）" if not _tp_cfg.get("enabled")
                        else "（未配置 grind.teleport_key → 全部瞬移边过滤）")
                self.log("[pathfsm] 瞬移执行：" +
                         ("启用" if _tk else "关闭") + _why +
                         f"（键 {_tk or '-'}，距离 {_tp_cfg['distance_px']:.0f}px，"
                         f"冷却 {_tp_cfg['cooldown_sec']:.2f}s，"
                         f"settle {_tp_cfg['settle_sec']:.2f}s）")
            except Exception:
                pass
        try:
            if str(self.cfg.get("mode", "")).lower() == "patrol":
                self.path_fsm.lock_direct_route = True
                self.log("[pathfsm] patrol 模式 → 锁定直达回位路线（主爬绳不因失败被绕开）")
        except Exception:
            pass

        # C-198：现场可调的四个阈值（不配则用 PathFSM 的默认值）
        for key, attr, cast in (
            ("path_layer_switch_penalty", "LAYER_SWITCH_PENALTY", float),
            ("path_walk_off_sec", "WALK_OFF_SEC", float),
            ("path_verify_wrong_sec", "VERIFY_WRONG_SEC", float),
            ("path_landing_x_tol", "LANDING_X_TOL", float),
        ):
            try:
                if self.cfg.get(key) is not None:
                    setattr(self.path_fsm, attr, cast(self.cfg.get(key)))
            except Exception:
                pass
        self.path_fsm.start(int(target_pid))
        return True

    def _tick(self, snap: Snapshot):
        now = time.perf_counter()
        # C-173：先兑现上一 tick 排队的"非阻塞点按"松开与延迟动作，再走正常逻辑
        self._flush_pending_release(now)
        self._flush_pending_actions(now)
        self._flush_pending_dir(now)
        # C-282：视觉朝向纠偏（独立信源，连续确认后才翻转）
        try:
            self._adopt_visual_facing(snap, now)
        except Exception:
            pass
        # C-218：NPC 弹窗会吃掉所有按键（真机实测整局卡死：世界坐标纹丝不动、
        # 跳键按 3 次 Y 起伏 0px）→ 视觉线程置标记，这里立刻发 ESC 并让出本 tick。
        if getattr(self.vision, "_dialog_need_esc", False):
            try:
                self.vision._dialog_need_esc = False
                self._release_moves()
                self._flush_pending_release(now)
                self.driver.press_key("esc", 60)
                self._dialog_esc_total = getattr(self, "_dialog_esc_total", 0) + 1
                self.log(f"[dialog] 已发送 ESC 关闭弹窗 ×{self._dialog_esc_total}")
            except Exception:
                pass
            self._set_state("DIALOG", "NPC 弹窗 → ESC")
            return
        if self.path_fsm is not None:
            if getattr(self, "_rest", None) is not None and self._rest.intercept_path(now):
                return
            # C-250：**先问清场**。清场自己管着攻击键，若先统一松键再让清场按下，
            # 每 tick 都会"松→按→松→按"，攻击等于没打（实机"打不出招"的根因）。
            _clearing = False
            try:
                if self._recover_active:
                    _clearing = bool(self._recover_clear_attack(snap, now))
            except Exception:
                _clearing = False
            if _clearing:
                self._flush_pending_release(now)
                return
            # 不由清场接管时，交权给 PathFSM 前松攻击键（长按会占住按键、干扰跳绳读键）
            try:
                if getattr(self, "_holding_attack", False) or getattr(self, "_held_attack_key", None):
                    self._release_attack()
            except Exception:
                pass
            _t_seg = time.perf_counter()
            self.path_fsm.tick(now)
            self._prof["pathfsm"] = self._prof.get("pathfsm", 0.0) + (time.perf_counter() - _t_seg) * 1000.0
            try:
                _v = getattr(self, "vision", None)
                if _v is not None:
                    _pf = self.path_fsm
                    _cl = getattr(_pf, "climb", None) if _pf is not None else None
                    _hd = (
                        getattr(getattr(_cl, "st", None), "held_dir", None)
                        if _cl is not None
                        else getattr(_pf, "_walk_dir", None)
                    )
                    _v.cmd_dir = 1 if _hd == "right" else (-1 if _hd == "left" else 0)
            except Exception:
                pass
            # C-208：PathFSM 自己的相位分段（PLAN/WALK/JUMP/CLIMB/VERIFY + 寻路 + 爬绳）
            # 直接并进来，这样"最慢tick"能一路归因到具体相位，不用再靠猜。
            for _pk, _pv in (getattr(self.path_fsm, "prof", None) or {}).items():
                if _pv:
                    _key = "pf/" + str(_pk)
                    self._prof[_key] = self._prof.get(_key, 0.0) + float(_pv)
            if self.path_fsm.done:
                _pf_ok = bool(self.path_fsm.ok)
                _pf_tgt = getattr(self.path_fsm, "target_pid", None)
                _sw_tgt = getattr(self, "_sw_target_pid", None)
                self.log(f"[pathfsm] 结束 ok={_pf_ok}")
                self.path_fsm = None
                self._sw_target_pid = None
                # C-321：map 模式切层到达后同步更新 home_pid（防被 _recover_step 拉回初始平台）；
                # 切层失败则记录失败退避，避免死磕同一根绳梯。
                if _sw_tgt is not None:
                    if _pf_ok:
                        self._sw_fail_counts.pop(int(_sw_tgt), None)
                        self._sw_fail_backoff_until.pop(int(_sw_tgt), None)
                        if self.grind_mode == "map":
                            self.home_pid = int(_sw_tgt)
                            self._touch_stay(int(_sw_tgt), now)   # C-333：新平台起算
                            self._home_bounds = None
                            self._recover_active = False
                            self._recover_since = None
                    else:
                        self._record_switch_failure(int(_sw_tgt), now, "PathFSM 未到达/超时")
                elif _pf_ok and self.grind_mode == "map" and _pf_tgt is not None:
                    self.home_pid = int(_pf_tgt)
                    self._touch_stay(int(_pf_tgt), now)           # C-333
                    self._home_bounds = None
                    self._recover_active = False
                    self._recover_since = None
                # 切层刚结束：重置静默计时，避免立刻又判定"无目标"再触发一次
                self._last_target_at = now
            return
        if self.climb_sess is not None:
            # C-244：爬绳会话接管前先松攻击键（长按会在 HOLD 期吃键）
            try:
                if getattr(self, "_holding_attack", False):
                    self._release_attack()
            except Exception:
                pass
            _t_seg = time.perf_counter()
            ph = self.climb_sess.tick(now)
            self._prof["climb"] = self._prof.get("climb", 0.0) + (time.perf_counter() - _t_seg) * 1000.0
            if self.climb_sess.done:
                self.log(f"[climb] 会话结束 ok={self.climb_sess.ok} {self.climb_sess.result}")
                self.climb_sess = None
                self._set_vision_climb(None)     # C-179：退出爬绳，停止 rope 吸附
            return
        if snap.dead:
            self._handle_death()
            return
        self._maybe_drink(snap)
        if getattr(self, "_rest", None) is not None:
            self._rest.observe(snap, now)
            if self._rest.active and self._rest.tick(snap, now):
                return
        stale_sec = float(self.cfg.get("snapshot_stale_sec", 0.75))
        age = now - snap.ts
        stale = age > stale_sec
        no_dot = snap.dot_norm == (0.0, 0.0)
        if stale:
            self._wait_stale = getattr(self, "_wait_stale", 0) + 1
        if no_dot:
            self._wait_nodot = getattr(self, "_wait_nodot", 0) + 1
        if stale and no_dot:
            self._wait_both = getattr(self, "_wait_both", 0) + 1
        if stale or no_dot:
            self._release_moves()
            why = ("快照过期 %.2fs(>%.2f)" % (age, stale_sec)) if stale else "黄点丢失"
            self._set_state("WAIT", why)
            return

        # C-314：定期休息触发检查（时长 / 经验双阈值，仅在安全正常打怪态触发）
        if getattr(self, "_rest", None) is not None and self._rest.tick(snap, now):
            return

        # C-175：全图模式（grind.mode=map）的自动切层 —— 长时间没目标就换平台。
        # 必须放在快照校验之后：坐标不可信时切层只会把角色带沟里。
        if self._maybe_auto_switch(snap, now):
            return

        # ---------------- C-325：锚点巡逻中点（虚拟围栏）----------------
        # 先消费"重设中点"请求，再尝试锁定；必须排在 `_world_fence` 之前，
        # 这样重设后的第一帧就用新的 [lo,hi] 判定（否则会拿旧区间白撤一次）。
        self._consume_anchor_reset()
        if self._anchor_mode():
            self._update_anchor_center(snap)

        # C-249：**围栏激活期间最高优先级**。实机 `_run_wolf_c249_calib.log` 84~93 行：
        # #6 右边缘触发围栏后 `_platform_now` 一帧跳到 #1，先被"平台≠home → RECOVER"抢走，
        # 围栏还没撤完就掉层。这里在平台锁定/RECOVER 判定之前先跑 world_fence。
        if getattr(self, "_wfence_active", False):
            if self._world_fence(snap):
                return

        # —— 巡逻平台锁定（连续稳定 0.5s 才锁；要求视觉世界坐标可用，避免锁定到垃圾值）——
        _pid_now = self._platform_now(snap)
        _world_ok = bool(getattr(snap, "locate_ok", False))
        # C-193：调试预览的控制快照（安全带走 `_safe_band()`，纯计算，无 IO）
        try:
            self.dbg["band"] = self._safe_band(snap)
            self.dbg["patrol_target"] = self._patrol_target
        except Exception:
            pass
        if _pid_now is not None and (_world_ok or self._world_fn is not None):
            if self.grind_mode == "map":
                # C-321：全图巡怪模式跟随当前平台，禁用基于初始 home_pid 的强制拉回
                if self.home_pid != int(_pid_now):
                    self.home_pid = int(_pid_now)
                    self._touch_stay(int(_pid_now), time.perf_counter())   # C-333
                    self._home_bounds = None
                self._recover_active = False
                self._recover_since = None
                _hb = getattr(snap, "platform_bounds", None)
                if _hb and self._bounds_sane(int(_hb[0]), int(_hb[1]), snap):
                    self._home_bounds = (int(_hb[0]), int(_hb[1]))
                    self._home_bounds_at = time.perf_counter()
            elif self.home_pid is None:
                # 连续稳定 0.5s 才锁定，避免出生帧/跳跃瞬间误锁
                if self._home_candidate != _pid_now:
                    self._home_candidate = _pid_now
                    self._home_candidate_since = time.perf_counter()
                elif time.perf_counter() - self._home_candidate_since >= 0.5:
                    self.home_pid = _pid_now
                    self._home_bounds = getattr(snap, "platform_bounds", None)
                    self._home_bounds_at = time.perf_counter()
                    self.log(f"[recover] 巡逻平台锁定 = #{self.home_pid}"
                             f"（pid_now={_pid_now} vision={snap.map_platform_id} "
                             f"world=({snap.world_x:.0f},{snap.world_y:.0f}) locate_ok={_world_ok}）")
            elif snap.map_platform_id != self.home_pid:
                # C-249：围栏激活期间平台 id 会抖动（#6→#1），此时不许触发 RECOVER
                if not getattr(self, "_wfence_active", False):
                    if self._recover_step(snap):
                        return
            else:
                # 在原平台上：顺手刷新 home 边界（镜头滚动后旧屏幕坐标会失效）
                _hb = getattr(snap, "platform_bounds", None)
                if _hb:
                    if self._bounds_sane(int(_hb[0]), int(_hb[1]), snap):
                        self._home_bounds = (int(_hb[0]), int(_hb[1]))
                        self._home_bounds_at = time.perf_counter()

        # —— 世界坐标硬围栏：以地图文件边界为准，屏幕投影失灵时也不会走下平台 ——
        try:
            self.dbg["fence_src"] = "world" if self._world_bounds_ok(snap) else "screen"
        except Exception:
            pass
        if self._world_fence(snap):
            return

        # —— 虚拟围栏优先：进了边缘安全区就停止打怪、先走回安全区 ——
        if snap.player_anchor is not None and self._fence_guard(snap):
            return

        # —— 掉层回位（含挂绳自脱困）：优先级高于打怪/巡逻（非阻塞 PathFSM） ——
        if self.home_pid is not None and (
                self._platform_now(snap) is not None or getattr(snap, "locate_ok", False)):
            if self._recover_step(snap):
                return

        # C-310：非阻塞摸鱼停顿生效期间（已通过死亡/围栏/跨层/回位安全检查），
        # 全松移动与攻击键，纯时间戳等待 `_fidget_until` 到期（绝不 time.sleep）。
        _fidget_until = float(getattr(self, "_fidget_until", 0.0) or 0.0)
        if _fidget_until > 0.0:
            if now < _fidget_until and self._fidget_safe(snap):
                self._release_moves()
                self._release_attack()
                self._set_state("IDLE", f"摸鱼停顿 {_fidget_until - now:.2f}s")
                return
            self._fidget_until = 0.0

        # C-244：**空窗宽限**（C-310 叠加战斗收手惯性）。
        # 在 `attack_empty_grace_ms` 基础上叠加命中时采样的 50~200ms 截断正态反应余量
        # (`_attack_grace_extra_ms`)，纯时间戳非阻塞，避免怪物死亡瞬间零惯性切走位；
        # 有新目标进入攻击盒或触发围栏/回位时立刻打断。
        _grace_ms = float(self.cfg.get("attack_empty_grace_ms", 100) or 0.0)
        _extra_ms = float(getattr(self, "_attack_grace_extra_ms", 0.0) or 0.0)
        _atk_mode = str(self.cfg.get("attack_mode", "tap")).lower()
        if (str(getattr(self, "state", "")) == "ATTACK"
                and snap.player_anchor is not None):
            _last_hit = float(getattr(self, "_attack_last_hit_at", 0.0) or 0.0)
            _win_ms = (_grace_ms + _extra_ms) if _atk_mode == "hold" else _extra_ms
            if _last_hit > 0.0 and _win_ms > 0.0 and (now - _last_hit) * 1000.0 <= _win_ms:
                _ch_g = None
                try:
                    _ch_g = self._choose_skill(snap, now)
                except Exception:
                    _ch_g = None
                _can_act = bool(_ch_g is not None and _ch_g.is_attack)
                if _can_act:
                    # 有目标可打（含群攻条件刚刚达成）→ 不吃宽限，交给决策块立即执行
                    try:
                        self.dbg["attack_grace"] = 0.0
                        self.dbg["attack_grace_skip"] = "有目标可打"
                    except Exception:
                        pass
                else:
                    try:
                        self.last_box = _ch_g.box if _ch_g is not None else None
                        self.dbg["attack_targets"] = []
                        self.dbg["attack_grace"] = round(_win_ms - (now - _last_hit) * 1000.0, 1)
                    except Exception:
                        pass
                    if _atk_mode == "hold":
                        acted = self._attack_hold_tick(now)
                        _ck0 = getattr(self, "_chase", None)
                        if acted and _ck0 is not None:
                            _ck0.note_attack(now)
                    else:
                        self._release_moves()
                        # tap 模式极低概率（~5%）收手前补 1 下余波空挥，非阻塞
                        if (not getattr(self, "_attack_finish_swung", False)
                                and random.random() < 0.05
                                and now >= float(getattr(self, "_turn_guard_until", 0.0) or 0.0)):
                            self._attack_finish_swung = True
                            self._tap_async(self._attack_key_now())
                    return
            elif _last_hit > 0.0 and _extra_ms > 0.0:
                self._attack_grace_extra_ms = 0.0
                self._attack_finish_swung = False

        # C-245：**贴崖保护** —— 若已在地图边界 margin 内且朝向崖外，本 tick 不追击，
        # 先交给围栏把角色拉回安全区（否则追一步就掉下去）。
        try:
            if self.graph is not None and getattr(snap, "locate_ok", False):
                _pid0 = self._platform_now(snap)
                _node0 = (getattr(self.graph, "nodes", None) or {}).get(int(_pid0)) if _pid0 is not None else None
                if _node0 is not None:
                    _span0 = max(0.0, float(_node0.x_max) - float(_node0.x_min))
                    _m0 = float(max(20, int(self.fence_margin)))
                    if _span0 <= 2.0 * _m0:
                        _m0 = min(_m0, max(20.0, _span0 * 0.25))
                    _l0 = float(_node0.x_min) + _m0
                    _h0 = float(_node0.x_max) - _m0
                    _wx0 = float(snap.world_x)
                    _out_dir = None
                    if _h0 > _l0:
                        if _wx0 < _l0 and str(self.facing) == "left":
                            _out_dir = "left"
                        elif _wx0 > _h0 and str(self.facing) == "right":
                            _out_dir = "right"
                    if _out_dir is not None:
                        self.log(f"[fence] 贴崖（x={_wx0:.0f} 越界于 [{_l0:.0f},{_h0:.0f}]）"
                                 f"且朝向崖外 {_out_dir} → 本 tick 不追击")
                        self._release_moves()
                        self._release_attack()      # C-250：贴崖时同步松攻击键
                        return
        except Exception:
            pass

        # C-363：瞬移新鲜视觉关键帧提前解锁（在技能判定前执行，解锁当 tick 即可出手）
        try:
            self._update_tp_settle(snap, now)
        except Exception:
            pass
        # C-363：L4 轻量记录同台活怪世界 X 热力（0.5s 节流）
        try:
            self._record_mob_heatmap(snap, now)
        except Exception:
            pass

        # —— 攻击范围判定：coexist 单群共存（C-281 / D-230）——
        # 规则全部在 `src/engine/skill_select.py`（纯逻辑、可单测）：
        #   ① 群攻可用且当前朝向活怪 >= max(2, aoe_min_targets) → 必放群攻；
        #   ② 非 two_way 群攻时，"转身即可覆盖"也算数（CAST_LOCK 内先 defer，锁结束立刻切）；
        #   ③ 群攻不可用/不足 → 单体（先当前朝向，再回身单攻盒）；
        #   ④ 死亡动画与 monster=True 屏蔽区不计入任何计数。
        _ch0 = None
        if snap.player_anchor is not None:
            try:
                _ch0 = self._choose_skill(snap, now)
            except Exception as _exc:
                # 选择器异常不能吃掉整个攻击/追怪分支：退化成"空选择"，照常追怪/巡逻
                _ch0 = SkillChoice(reason=f"选择器异常：{_exc}")
        if snap.player_anchor is not None:
            band = int(self.cfg.get("level_band_px", 70))
            feet_y = float(snap.player_anchor[1])
            anchor_x = float(snap.player_anchor[0])
            fw = snap.frame_hw[1] if snap.frame_hw else 1366
            aoe_params, aoe_cfg = self._aoe_params()
            single_params, single_cfg, single_key = self._single_params()

            # 预览：以当前生效盒为准（先给单攻，命中群攻时再覆盖）
            try:
                if not bool(getattr(single_params, "two_way", False)):
                    self.dbg["rear_box"] = tuple(build_box(
                        snap.player_anchor,
                        "left" if self.facing == "right" else "right",
                        single_params, fw))
                self.last_box = _ch0.box
                self.dbg["attack_targets"] = list(_ch0.hits)
            except Exception:
                pass

            # C-261：弓手先推怪（近战范围有怪就不续远程）
            _job = str(getattr(self, "job", "ice_lightning") or "ice_lightning")
            if _job == "archer" and self._maybe_archer_push(snap, now, feet_y, band):
                return

            ch = _ch0
            _smart = self._smart_cfg()
            _cb = _smart["center_bias"] if _smart["center_bias_enabled"] else 0.0
            # —— defer：CAST_LOCK 内不改轨/不改向（锁一结束，下一 tick 立刻执行新选择）——
            # 这里**不发任何键**：正在放的那一发已经按出去了，再按一次只会把锁续期、
            # 让 defer 变成"永远等下一刻"。最多等 `cast_lock_ms`（默认 220ms）。
            if ch.kind == "defer":
                try:
                    self.dbg["skill_used"] = "defer(cast_lock)"
                    self.dbg["attack_targets"] = list(ch.hits)
                    _ck_d = getattr(self, "_chase", None)
                    self.dbg["cast_lock_left"] = max(
                        0.0, round(float(getattr(_ck_d, "cast_until", 0.0)) - now, 3))
                except Exception:
                    pass
                if now >= float(getattr(self, "_defer_log_at", 0.0) or 0.0):
                    self._defer_log_at = now + 0.5
                    self.log(f"[skill] 等施法锁后再切：{ch.reason}")
                return

            # C-363：落点预演瞬移 —— 群攻可用且非施法锁时，若左右瞬移落点安全且能打更多怪则果断瞬移合打
            if (ch.aoe_ready and self._skills_mode() in ("coexist", "aoe_only")
                    and not self._cast_locked(now)):
                _cur_cov = max(ch.aoe_count, ch.rear_aoe_count) if ch.kind == "aoe" else 0
                if self._maybe_preview_teleport(snap, now, cur_aoe_count=_cur_cov):
                    self._check_stuck(snap)
                    return

            # —— a) 群攻（含"转身群攻"：turn 指出需要先转的方向）——
            if ch.kind == "aoe" and ch.target is not None and ch.key:
                # C-363：aoe_only 模式下若同层有 ≥2 只怪且走位到黄金重心位可明显多打，先走位再合打
                if (self._skills_mode() == "aoe_only" and _smart["aoe_only_reposition"]
                        and not self._cast_locked(now)):
                    _lv_a = self._same_level_targets(snap)
                    _cur_cov_a = max(ch.aoe_count, ch.rear_aoe_count)
                    if len(_lv_a) >= max(2, _cur_cov_a + 1):
                        try:
                            from src.engine.skill_select import find_best_aoe_stand_x
                            _ba = self.dbg.get("band")
                            _bax0 = float(_ba[0]) if isinstance(_ba, (list, tuple)) and len(_ba) >= 2 else None
                            _bax1 = float(_ba[1]) if isinstance(_ba, (list, tuple)) and len(_ba) >= 2 else None
                            _best_a = find_best_aoe_stand_x(
                                _lv_a, aoe_params, anchor_x=anchor_x, anchor_y=feet_y,
                                facing=self.facing, frame_w=fw,
                                x_min=_bax0, x_max=_bax1,
                                level_band_px=float(self.cfg.get("level_band_px", 70.0) or 70.0),
                                is_dead=self._is_dead_mob,
                                in_region=self._monster_in_ui,
                                min_targets=_cur_cov_a + 1,
                                center_bias=_cb,
                            )
                            if _best_a is not None:
                                _sxa, _sfacea, _scnta = _best_a
                                _dxa = float(_sxa) - anchor_x
                                _ta = min(_lv_a, key=lambda m: abs(m.center[0] - _sxa))
                                if (_scnta > _cur_cov_a
                                        and 18.0 < abs(_dxa) <= _smart["aoe_reposition_max_dx"]
                                        and not self._approach_blocked_by_fence(_ta, snap)):
                                    self.dbg["aoe_stand_x"] = round(float(_sxa), 1)
                                    self.dbg["aoe_stand_hits"] = int(_scnta)
                                    self.dbg["skill_used"] = "approach_for_aoe"
                                    self.dbg["attack_targets"] = list(_lv_a)
                                    self._approach(_dxa, snap, _ta)
                                    return
                        except Exception:
                            pass
                _hits_a = self._prefer_locked_side(list(ch.hits), anchor_x)
                t = self._pick_target(_hits_a, anchor_x)
                self._apply_skill(ch.key, ch.params, "aoe")
                self.last_box = ch.box
                try:
                    self.dbg["attack_targets"] = list(_hits_a)
                    self.dbg["skill_used"] = f"aoe({len(_hits_a)}只, {ch.key})"
                except Exception:
                    pass
                try:
                    cd = float((aoe_cfg or {}).get("cooldown", 0.6) or 0.6)
                except (TypeError, ValueError):
                    cd = 0.6
                cd_total = max(0.15, cd) + self._cd_extra()
                self._aoe_cd_until = now + cd_total
                # C-331：技能选择器这条路同样记 300~420ms 下限 + 真实 down/up 时刻
                self._skill_next_at = now + self._skill_floor_sec()
                self._note_skill(ch.key, "down", now)
                self._note_skill(ch.key, "up", now + 0.06)
                self._attack_last_hit_at = now
                self._attack_grace_extra_ms = self._sample_attack_finish_margin_ms()
                self._attack_finish_swung = False
                if ch.turn:
                    self.log(f"[skill] 转身群攻 {ch.key}：转身侧 {ch.aoe_count} 只"
                             f"（≥{ch.threshold}）→ 先转 {ch.turn}")
                else:
                    self.log(f"[skill] 群攻 {ch.key}：盒内 {ch.aoe_count} 只"
                             f"（≥{ch.threshold}）→ 冷却 {cd_total:.2f}s")
                self._attack(t, t.center[0] - anchor_x)
                return

            # —— a2) C-284 / C-302：coexist 死区贴进 —— 同层怪够群攻阈值、但群攻盒内 0 只
            # 优先用 1D 扫描线 `find_best_aoe_stand_x` 求最多覆盖站位 X（夹进安全围栏带），
            # 退化时回落走向最近怪；群攻冷却期不受影响，照常单体输出。
            if (ch.kind in ("single", "rear_single") and ch.aoe_ready
                    and self._skills_mode() == "coexist"
                    and (ch.aoe_count + ch.rear_aoe_count) <= 0):
                _lv = self._same_level_targets(snap)
                _need_n = max(2, int(ch.threshold))
                if len(_lv) >= _need_n:
                    _lv = self._prefer_locked_side(_lv, anchor_x)
                    _lv.sort(key=lambda m: abs(m.center[0] - anchor_x))
                    _t2 = _lv[0]
                    _dx2 = float(_t2.center[0]) - anchor_x
                    try:
                        from src.engine.skill_select import find_best_aoe_stand_x
                        _b = self.dbg.get("band")
                        _bx0 = float(_b[0]) if isinstance(_b, (list, tuple)) and len(_b) >= 2 else None
                        _bx1 = float(_b[1]) if isinstance(_b, (list, tuple)) and len(_b) >= 2 else None
                        _best = find_best_aoe_stand_x(
                            _lv, aoe_params, anchor_x=anchor_x, anchor_y=feet_y,
                            facing=self.facing, frame_w=fw,
                            x_min=_bx0, x_max=_bx1,
                            level_band_px=float(self.cfg.get("level_band_px", 70.0) or 70.0),
                            is_dead=self._is_dead_mob,
                            in_region=self._monster_in_ui,
                            min_targets=_need_n,
                            center_bias=_cb,
                        )
                        if _best is not None:
                            _sx, _sface, _scnt = _best
                            _dx2 = float(_sx) - anchor_x
                            _t2 = min(_lv, key=lambda m: abs(m.center[0] - _sx))
                            self.dbg["aoe_stand_x"] = round(float(_sx), 1)
                            self.dbg["aoe_stand_hits"] = int(_scnt)
                    except Exception:
                        pass
                    _bud = (float(getattr(single_params, "front", 150) or 150)
                            * float(self.cfg.get("approach_ratio", 3.2)))
                    if (abs(_dx2) <= _bud
                            and not self._approach_blocked_by_fence(_t2, snap)):
                        try:
                            self.dbg["skill_used"] = "approach_for_aoe"
                            self.dbg["attack_targets"] = list(_lv)
                        except Exception:
                            pass
                        self._approach(_dx2, snap, _t2)
                        return

            # —— b) 单体（当前朝向优先，其次回身盒）——
            if ch.kind in ("single", "rear_single") and ch.target is not None and ch.key:
                _hits_s = self._prefer_locked_side(list(ch.hits), anchor_x)
                t = self._pick_target(_hits_s, anchor_x)
                self._apply_skill(ch.key, ch.params, ch.kind)
                self.last_box = ch.box
                self._attack_last_hit_at = now    # C-244：空窗宽限计时起点
                self._attack_grace_extra_ms = self._sample_attack_finish_margin_ms()
                self._attack_finish_swung = False
                try:
                    self.dbg["attack_targets"] = list(_hits_s)
                    self.dbg["skill_used"] = f"{ch.kind}({len(_hits_s)}只, {ch.key})"
                except Exception:
                    pass
                if ch.kind == "rear_single":
                    self.log(f"[rear] 身后有 {len(_hits_s)} 只 → 转身攻击 "
                             f"{getattr(t, 'name', '?')}")
                self._attack(t, t.center[0] - anchor_x)
                return

            # c) 两个盒子都没命中：aoe_only 且有 ≥2 只活怪时优先走位到黄金重心位，否则追最近怪或巡逻
            _reach_max = float(getattr(single_params, "front", 150) or 150)
            if aoe_params is not None:
                _reach_max = max(_reach_max, float(getattr(aoe_params, "front", 0) or 0))
            level = self._same_level_targets(snap)
            if level:
                level = self._prefer_locked_side(level, anchor_x)
                level.sort(key=lambda m: abs(m.center[0] - anchor_x))
                t = level[0]
                dx = t.center[0] - anchor_x
                _used_aoe_move = False
                if (self._skills_mode() == "aoe_only" and _smart["aoe_only_reposition"]
                        and ch.aoe_ready and len(level) >= 2):
                    try:
                        from src.engine.skill_select import find_best_aoe_stand_x
                        _bc = self.dbg.get("band")
                        _bc0 = float(_bc[0]) if isinstance(_bc, (list, tuple)) and len(_bc) >= 2 else None
                        _bc1 = float(_bc[1]) if isinstance(_bc, (list, tuple)) and len(_bc) >= 2 else None
                        _best_c = find_best_aoe_stand_x(
                            level, aoe_params, anchor_x=anchor_x, anchor_y=feet_y,
                            facing=self.facing, frame_w=fw,
                            x_min=_bc0, x_max=_bc1,
                            level_band_px=float(self.cfg.get("level_band_px", 70.0) or 70.0),
                            is_dead=self._is_dead_mob,
                            in_region=self._monster_in_ui,
                            min_targets=2,
                            center_bias=_cb,
                        )
                        if _best_c is not None:
                            _sxc, _sfc, _scc = _best_c
                            _dxc = float(_sxc) - anchor_x
                            _tc = min(level, key=lambda m: abs(m.center[0] - _sxc))
                            if (abs(_dxc) <= _reach_max * float(self.cfg.get("approach_ratio", 3.2))
                                    and not self._approach_blocked_by_fence(_tc, snap)):
                                self.dbg["aoe_stand_x"] = round(float(_sxc), 1)
                                self.dbg["aoe_stand_hits"] = int(_scc)
                                self.dbg["skill_used"] = "approach_for_aoe"
                                self.dbg["attack_targets"] = list(level)
                                self._approach(_dxc, snap, _tc)
                                return
                    except Exception:
                        pass
                if not _used_aoe_move and abs(dx) <= _reach_max * float(self.cfg.get("approach_ratio", 3.2)):
                    if not self._approach_blocked_by_fence(t, snap):
                        self._approach(dx, snap, t)
                        return
            if self._maybe_fidget_pause(snap, now):
                return
            self._patrol_step(snap)
            return

        # —— 没有锚点时的退化逻辑（旧版：假设角色在视口中心） ——
        targets = self._same_level_targets(snap)
        if targets:
            t = targets[0]
            dx = t.center[0] - float(self.cfg.get("screen_center_x", 683))
            reach = float(self.cfg.get("reach_x", 200))
            if abs(dx) <= reach * float(self.cfg.get("attack_enter_ratio", 0.85)):
                self._attack(t, dx)
                return
            if abs(dx) <= reach * float(self.cfg.get("approach_ratio", 3.2)):
                self._approach(dx, snap, t)
                return
        self._patrol(snap)

    def _approach_blocked_by_fence(self, target: Detection, snap: Snapshot) -> bool:
        """追怪前检查会不会越过虚拟围栏。True = 别追（怪在围栏外，已贴边）。

        D-121 的成因之一：`_approach` 只看世界坐标的 edge_guard，围栏（`_fence_guard`）
        又在本 tick 提前返回，于是"追边缘怪"能一路走出平台。这里补上闸门。
        """
        # C-250：**世界坐标模式下也要拦跨平台怪**。原实现在 `_world_bounds_ok` 时直接
        # `return False`（"交给 _world_fence 兜住"），结果贴崖追隔壁台子的怪 → 掉层
        # （`_run_wolf_c249_fence.log` 有 9 次贴崖、2 次 RECOVER 就是这类）。
        if self._world_bounds_ok(snap) and self.graph is not None:
            pid = self._platform_now(snap)
            nodes = getattr(self.graph, "nodes", None) or {}
            node = nodes.get(int(pid)) if pid is not None else None
            if node is not None and float(getattr(node, "length", 0.0)) >= 120.0:
                lo, hi, _src = self._resolve_world_fence_bounds(node, pid)
                wx = float(getattr(snap, "world_x", 0.0))
                # 目标怪的世界 X：角色屏幕位移直接加世界位移（同平台内近似成立）
                try:
                    tgt_wx = wx + (float(target.center[0]) - float(snap.player_anchor[0]))
                except Exception:
                    tgt_wx = wx
                _pad = 15.0
                # ① 跨平台：目标在隔壁台子 → 直接不追（贴崖走过去必掉）
                if tgt_wx < float(node.x_min) - _pad or tgt_wx > float(node.x_max) + _pad:
                    # C-258：跨台拦截日志 1.5s 节流（每 tick 刷屏会淹没真信息）
                    _now_l = time.perf_counter()
                    if _now_l - float(getattr(self, "_xfence_log_at", 0.0)) > 1.5:
                        self._xfence_log_at = _now_l
                        self._xfence_skip = getattr(self, "_xfence_skip", 0)
                        self.log(f"[fence] 目标 {getattr(target, 'name', '?')} 世界 x={tgt_wx:.0f} "
                                 f"在本平台 #{pid} [{node.x_min:.0f},{node.x_max:.0f}] 外（跨台）→ 不追"
                                 f"（1.5s 内另有 {self._xfence_skip} 次同类拦截已省略）")
                    else:
                        self._xfence_skip = int(getattr(self, "_xfence_skip", 0)) + 1
                    try:
                        if self._chase is not None:
                            self._chase.side = None        # 放弃该方向追击锁
                    except Exception:
                        pass
                    return True
                # ② 贴边：怪在围栏缓冲带外、角色已贴围栏 → 拦住，回落巡逻
                if tgt_wx < lo and wx <= lo + 20.0:
                    self.log(f"[fence] 目标 {getattr(target, 'name', '?')} 在左围栏外"
                             f"（{tgt_wx:.0f} < {lo:.0f}，角色 {wx:.0f}）→ 不追，先回安全区")
                    try:
                        if self._chase is not None:
                            self._chase.side = None
                    except Exception:
                        pass
                    return True
                if tgt_wx > hi and wx >= hi - 20.0:
                    self.log(f"[fence] 目标 {getattr(target, 'name', '?')} 在右围栏外"
                             f"（{tgt_wx:.0f} > {hi:.0f}，角色 {wx:.0f}）→ 不追，先回安全区")
                    try:
                        if self._chase is not None:
                            self._chase.side = None
                    except Exception:
                        pass
                    return True
                return False
            # 平台未知/太短：退回旧行为（交给 `_world_fence()` 兜住）
            return False
        if self._world_bounds_ok(snap):
            # 有世界边界但拿不到 graph 节点：交给 `_world_fence()` 兜住
            return False
        band = self._safe_band(snap)
        if band is None:                  # 边界不可信：不追怪（交给巡逻停稳）
            return True
        if snap.player_anchor is None:
            return False
        lo, hi = band
        px = float(snap.player_anchor[0])
        tgt_x = float(target.center[0])
        if tgt_x > hi and px >= hi - 8:
            self.log(f"[fence] 目标 {target.name} 在围栏外（右 {tgt_x:.0f}>{hi}）→ 不追，先回安全区")
            return True
        if tgt_x < lo and px <= lo + 8:
            self.log(f"[fence] 目标 {target.name} 在围栏外（左 {tgt_x:.0f}<{lo}）→ 不追，先回安全区")
            return True
        return False

    def _pick_target(self, hits: List[Detection], anchor_x: float) -> Detection:
        """带粘性的目标选择（参考 03 §Hold Latch）：短时间内不来回横跳。"""
        now = time.perf_counter()
        cand = sorted(hits, key=lambda m: abs(m.center[0] - anchor_x))
        best = cand[0]
        lock = self._target_lock
        if lock is not None and (now - lock[0]) <= self._target_hold:
            locked_center = lock[1]
            still = [m for m in cand
                     if abs(m.center[0] - locked_center[0]) <= 60
                     and abs(m.center[1] - locked_center[1]) <= 60]
            if still:
                locked = still[0]
                if abs(best.center[0] - anchor_x) + self._target_switch_margin >= abs(locked.center[0] - anchor_x):
                    self._target_lock = (now, locked.center)
                    return locked
        self._target_lock = (now, best.center)
        return best

    # ---- 目标筛选 ----
    def _is_filtered_mob(self, m) -> bool:
        """C-238：dying/drop/尸体 等类别不作为攻击目标。"""
        try:
            _f = getattr(self, "_filter_class_names", None) or ()
            if not _f:
                return False
            name = str(getattr(m, "name", ""))
            if name in set(_f):
                return True
            # C-281：模型类别名可能带后缀（`mob_wolf_dying`），前缀命中同样算死怪。
            return any(name.startswith(str(f)) for f in _f)
        except Exception:
            return False

    def _is_dead_mob(self, m) -> bool:
        """C-281：**计数口径**用的"死怪"判定（群攻阈值绝不能把死亡动画算成 2 只）。

        三条任一成立即视为死怪：
          1. 类别名命中 `dead/dying/die/drop/corpse/...`（`_is_filtered_mob`，C-238）；
          2. 检测结果自带 `dying=True`（未来视觉侧若提供生命状态，无需改这里）；
          3. `class_id` 落在死怪类 id 集合里（`_filter_class_ids`，可选配置）。
        """
        if self._is_filtered_mob(m):
            return True
        if bool(getattr(m, "dying", False)):
            return True
        _ids = getattr(self, "_filter_class_ids", None) or ()
        if _ids:
            try:
                return int(getattr(m, "class_id", -1)) in set(_ids)
            except (TypeError, ValueError):
                return False
        return False

    def _monster_in_ui(self, bbox) -> bool:
        """怪物框是否落在 `monster=True` 屏蔽区（计数口径的"屏蔽区排除"）。"""
        try:
            return self._bbox_in_monster_region(bbox)
        except Exception:
            return False

    def _aoe_min_targets(self) -> int:
        """群攻阈值：`skills.aoe_min_targets` → `combat.aoe_min_targets` →
        `skills.aoe.min_targets` → 默认 2。**只能往上调，低于 2 一律抬到 2**（D-230）。"""
        sk = self._skills_cfg() or {}
        raw = sk.get("aoe_min_targets")
        if raw is None:
            raw = (self.cfg.get("combat") or {}).get("aoe_min_targets")
        if raw is None:
            raw = (sk.get("aoe") or {}).get("min_targets")
        return pool_min_targets(raw)

    def _cast_locked(self, now: float) -> bool:
        """是否处于施法锁定窗（刚出招，`cast_lock_ms` 内不许改向/换轨）。"""
        _ck = getattr(self, "_chase", None)
        until = float(getattr(_ck, "cast_until", 0.0) or 0.0)
        return float(now) < until

    def _choose_skill(self, snap: Snapshot, now: float) -> SkillChoice:
        """C-281：本 tick 的技能选择（唯一入口，纯计算 + 写 dbg，不按键）。

        `coexist` 的规则全部在 `src/engine/skill_select.py` 里（可单测），这里只负责
        把机器人上下文（参数/朝向/冷却/施法锁/死怪与屏蔽区判定）喂进去。
        """
        aoe_params, aoe_cfg = self._aoe_params()
        single_params, _single_cfg, single_key = self._single_params()
        fw = snap.frame_hw[1] if snap.frame_hw else 1366
        try:
            band = float(self.cfg.get("level_band_px", 70))
        except (TypeError, ValueError):
            band = 70.0
        ch = choose_skill(
            monsters=snap.monsters,
            anchor=snap.player_anchor,
            facing=str(self.facing or "right"),
            frame_w=fw,
            band=band,
            aoe_params=aoe_params,
            aoe_cfg=aoe_cfg,
            single_params=single_params,
            single_key=single_key,
            mode=self._skills_mode(),
            now=float(now),
            aoe_cd_until=float(getattr(self, "_aoe_cd_until", 0.0) or 0.0),
            aoe_min_targets=self._aoe_min_targets(),
            can_turn=not self._cast_locked(now),
            current_kind=str(getattr(self, "_active_skill_kind", "") or ""),
            is_dead=self._is_dead_mob,
            in_region=self._monster_in_ui,
        )
        # 可观测：网页/预览/日志能直接看到"当前统计到几只"
        try:
            self.dbg.update(ch.counts())
        except Exception:
            pass
        # C-284：节流（2s 一次）输出选择统计与选用原因，实机核对
        # "为什么没放群攻"不用翻源码——aoe/rear_aoe/single 计数 + 阈值 + kind + reason。
        # 纯观测：任何异常（含测试桩缺 log）都不能影响选择本身。
        if (ch.aoe_count or ch.rear_aoe_count or ch.single_count
                or ch.rear_single_count or ch.kind != "none"):
            try:
                if float(now) >= float(getattr(self, "_skill_stats_log_at", 0.0) or 0.0):
                    self._skill_stats_log_at = float(now) + 2.0
                    self.log(f"[skill] 统计 aoe={ch.aoe_count} rear_aoe={ch.rear_aoe_count}"
                             f" single={ch.single_count} rear_single={ch.rear_single_count}"
                             f"（阈值 {ch.threshold}）→ {ch.kind}：{ch.reason}")
            except Exception:
                pass
        self._last_choice = ch
        return ch

    def _same_level_targets(self, snap: Snapshot) -> List[Detection]:
        if not snap.monsters:
            return []
        band = float(self.cfg.get("same_platform_band_px", 190))
        # C-236：**优先用角色脚底 y 做参考**。旧实现取全场怪物 bottom 的中位数，
        # 上下层怪多时中位数会落在别的层上 → 误追到上下层（SKILL Phase 4~5）。
        _ref = None
        try:
            _pa = getattr(snap, "player_anchor", None)
            if _pa is not None and len(_pa) >= 2:
                _ref = float(_pa[1])
        except (TypeError, ValueError):
            _ref = None
        if _ref is None:
            bottoms = sorted(m.bbox[1] + m.bbox[3] for m in snap.monsters)
            _ref = bottoms[len(bottoms) // 2]
        # 有角色锚点时用更窄的 `level_band_px`（脚下 ±1 层内），否则退回宽 band
        _band = (float(self.cfg.get("level_band_px", 70))
                 if getattr(snap, "player_anchor", None) is not None else band)
        keep = [m for m in snap.monsters
                if abs((m.bbox[1] + m.bbox[3]) - float(_ref)) <= _band
                and not self._is_filtered_mob(m)]
        if not keep:
            keep = list(snap.monsters)
        cx = float(self.cfg.get("screen_center_x", 683))
        keep.sort(key=lambda m: abs(m.center[0] - cx))
        return keep

    # ---- 动作 ----
    def _attack(self, target: Detection, dx: float):
        now = time.perf_counter()
        try:                                   # C-193：预览里画"锚点→目标"连线
            self.dbg["target_center"] = (float(target.center[0]), float(target.center[1]))
        except Exception:
            pass
        self._release_moves()
        self._set_state("ATTACK", f"{target.name} dx={dx:.0f}")
        want = "right" if dx >= 0 else "left"
        # C-178：进攻击盒 = 追击完成（清锁、重新计预算）
        _ck = getattr(self, "_chase", None)
        if _ck is not None:
            _ck.reach(now)
        # 施法锁定窗内禁止反向：刚出招就转身会把技能前摇掐掉。
        if want != self.facing:
            if _ck is None or _ck.can_turn(now, self.facing, want):
                # C-240：转身前先松开攻击键（否则容易掐掉转身/判定丢失）
                # C-334：同向拦截 —— 只有"真的需要转身"才松手 + 点按
                _now_turn2 = time.perf_counter()
                if str(want) != str(getattr(self, "facing", "") or ""):
                    self._release_attack()
                    self._tap_nb(want)
                    self._dir_tapped_at = _now_turn2
                self.facing = want
                # C-173：原来是 time.sleep(0.03) —— 控制环里连 30ms 的 sleep 都不要。
                # C-329：改成 25~75ms 截断正态的随机保护窗，解除"转身→出招"的固定节拍。
                self._turn_guard_until = now + self._turn_guard_span()
            else:
                self._turn_blocked += 1

        # C-240：**长按模式** —— 攻击盒内有怪就按住攻击键不放，
        # 期间不按任何移动键（`_release_moves()` 已在上面调用），
        # 每隔 `repress_interval_range` 秒拟人松开 `release_ms_range` 毫秒再重按。
        if str(self.cfg.get("attack_mode", "tap")).lower() == "hold":
            acted = self._attack_hold_tick(now)
            self._last_attack = now
            # C-244：**只有真正发出按键动作才续施法锁**。空转 tick 若也 note_attack，
            # `cast_until` 会被无限续期 → 换向永远被挡（真机 `换向被挡=147`、
            # `cast=147` 与状态闪切同源）。
            if acted and _ck is not None:
                _ck.note_attack(now)
            return

        interval = self.human.attack_interval(float(self.cfg.get("attack_interval_sec", 0.65)),
                                              self._attack_hold_cfg()["tap_iv"]
                                              if str(self.cfg.get("attack_mode", "tap")).lower() == "tap"
                                              and self.cfg.get("attack_use_range") else None)
        if (now - self._last_attack >= interval
                and now >= getattr(self, "_turn_guard_until", 0.0)
                and self._skill_gate_ok(now)):
            # C-173：攻击是高频动作，必须非阻塞（原来 press_key 会卡 50~120ms）
            self._tap_async(self._attack_key_now())
            self._last_attack = now
            # C-331：单攻同样记 300~420ms 下限 + 真实 down/up 时刻
            self._skill_next_at = now + self._skill_floor_sec()
            self._note_skill(self._attack_key_now(), "down", now)
            # C-178：开施法锁定窗（纯时间戳），窗内 `_hold_dir` 不会反向
            if _ck is not None:
                _ck.note_attack(now)

    # ---- C-265：冰雷瞬移逼近 ----
    def _cfg_section(self, name: str) -> dict:
        """C-290：**兼容两种 cfg 口径**。

        `ControlWorker` 由 `run_grind` 构造时收到的是**扁平的 `grind` 子字典**
        （`grind = dict(cfg["grind"])`），而网页/单测里也可能直接给完整 config。
        旧代码一律 `self.cfg.get("grind")` → 扁平口径下永远拿到 `{}`，
        于是 `teleport_key`/`teleport_distance` 全读空：
        日志里"拓扑开启瞬移（键 x）"和"PathFSM 未配置 grind.teleport_key"同时出现，
        就是这里造成的（C-265 的瞬移逼近从上线起其实一直没生效）。
        """
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return {}
        sub = cfg.get(name)
        if isinstance(sub, dict):
            return sub
        return cfg if name == "grind" else {}

    def _teleport_cfg(self):
        """返回 `(key, dist, trigger, cooldown, settle)`；不满足启用条件返回 None。

        C-290：① 加统一开关 `teleport_enabled`（关 → 彻底不用）；
               ② 去掉 `job == "ice_lightning"` 硬依赖 —— 任何职业只要开关开且配了
                  `teleport_key` 就能用，关掉则彻底不用（尊重配置而不是职业名字）。
        """
        g = self._cfg_section("grind")
        if not bool(g.get("teleport_enabled", True)):
            return None
        key = str(g.get("teleport_key") or "").strip().lower()
        try:
            dist = float((self._cfg_section("physics")).get("teleport_distance", 0) or 0)
        except (TypeError, ValueError):
            return None
        if not key or dist <= 0:
            return None
        try:
            trig = float(g.get("teleport_trigger_dist",
                               max(dist * 1.2, 220)) or max(dist * 1.2, 220))
            cd = float(g.get("teleport_cooldown_sec", 0.55) or 0.55)
            settle = float(g.get("teleport_settle_sec", 0.39) or 0.39)
        except (TypeError, ValueError):
            trig, cd, settle = max(dist * 1.2, 220), 0.55, 0.39
        return key, dist, trig, cd, settle

    def _tp_safe(self, snap, direction: str, dist: float) -> bool:
        """防坠落预判：瞬移落点必须仍在当前平台的安全区内。"""
        try:
            if self.graph is None or not getattr(snap, "locate_ok", False):
                return False
            pid = self._platform_now(snap)
            node = (getattr(self.graph, "nodes", None) or {}).get(int(pid)) if pid is not None else None
            if node is None:
                return False
            lo, hi, _src = self._resolve_world_fence_bounds(node, pid)
            wx = float(snap.world_x)
            dest = wx + (dist if direction == "right" else -dist)
            if dest < float(node.x_min) + 15.0 or dest > float(node.x_max) - 15.0:
                return False
            return lo + 10.0 <= dest <= hi - 10.0
        except Exception:
            return False

    def _preview_tp_aoe_counts(self, snap: Snapshot, direction: str, dist: float) -> Tuple[int, int]:
        """C-363：预演当前位置 vs 瞬移落点 (wx ± dist) 的群攻可覆盖活怪数（纯计算，零 IO）。"""
        anchor = getattr(snap, "player_anchor", None)
        if anchor is None or not getattr(snap, "locate_ok", False):
            return (0, 0)
        aoe_params, _ = self._aoe_params()
        if aoe_params is None:
            aoe_params = getattr(self, "attack_params", None)
        if aoe_params is None:
            return (0, 0)
        from src.engine.skill_select import collect, opposite

        ax, ay = float(anchor[0]), float(anchor[1])
        hw = getattr(snap, "frame_hw", None) or (768, 1366)
        fw = float(hw[1]) if len(hw) >= 2 and hw[1] else 1366.0
        band = float((self.cfg or {}).get("level_band_px", 70.0) or 70.0)
        mobs = getattr(snap, "monsters", None) or ()
        two_way = bool(getattr(aoe_params, "two_way", False))
        cur_face = str(getattr(self, "facing", "right") or "right")

        def _best_at(x_pos: float) -> int:
            _, h1 = collect(mobs, (x_pos, ay), cur_face, aoe_params, fw, band, ay,
                            is_dead=self._is_dead_mob, in_region=self._monster_in_ui)
            best_c = len(h1)
            if not two_way:
                _, h2 = collect(mobs, (x_pos, ay), opposite(cur_face), aoe_params, fw, band, ay,
                                is_dead=self._is_dead_mob, in_region=self._monster_in_ui)
                best_c = max(best_c, len(h2))
            return best_c

        pred_ax = ax + (dist if direction == "right" else -dist)
        return (_best_at(ax), _best_at(pred_ax))

    def _update_tp_settle(self, snap: Snapshot, now: float) -> bool:
        """C-363：瞬移后等待新鲜视觉关键帧（且 world_x 朝预期方向移动）→ 提前解锁；超时兜底 ≤0.40s。"""
        settle_until = float(getattr(self, "_tp_settle_until", 0.0) or 0.0)
        if settle_until <= 0.0 or now >= settle_until:
            return False
        sc = self._smart_cfg()
        if not sc["teleport_fresh_unlock"]:
            return True
        sent_at = float(getattr(self, "_tp_sent_at", 0.0) or 0.0)
        if sent_at <= 0.0:
            return True
        if (now - sent_at) < 0.06:
            return True
        yolo_ts = float(getattr(snap, "yolo_ts", 0.0) or 0.0)
        sent_yolo_ts = float(getattr(self, "_tp_sent_yolo_ts", 0.0) or 0.0)
        snap_ts = float(getattr(snap, "ts", 0.0) or 0.0)
        sent_snap_ts = float(getattr(self, "_tp_sent_snap_ts", 0.0) or 0.0)
        filled_cnt = int(getattr(snap, "filled_count", 0) or 0)
        has_fresh_frame = (
            (yolo_ts > sent_yolo_ts and yolo_ts > sent_at)
            or (yolo_ts <= 0.0 and snap_ts > sent_snap_ts and snap_ts > sent_at and filled_cnt == 0)
        )
        if not has_fresh_frame:
            return True
        origin_wx = getattr(self, "_tp_origin_wx", None)
        exp_dir = str(getattr(self, "_tp_expected_dir", "") or "")
        exp_dist = float(getattr(self, "_tp_expected_dist", 0.0) or 0.0)
        if not getattr(snap, "locate_ok", False) or origin_wx is None or exp_dir not in ("left", "right"):
            return True
        delta_wx = float(snap.world_x) - float(origin_wx)
        signed = delta_wx if exp_dir == "right" else -delta_wx
        if signed < max(35.0, 0.25 * exp_dist):
            return True

        self._tp_settle_until = 0.0
        self._tp_sent_at = 0.0
        unlock_ms = round((now - sent_at) * 1000.0, 1)
        try:
            self.dbg["tp_unlock_ms"] = unlock_ms
        except Exception:
            pass
        self.log(f"[teleport] 新鲜帧解锁（{unlock_ms:.0f}ms，Δwx={signed:+.0f}px）→ 立即出手")
        return False

    def _maybe_preview_teleport(self, snap: Snapshot, now: float, *, cur_aoe_count: int = 0) -> bool:
        """C-363：瞬移落点预演 —— 左右 wx±dist 安全且群攻覆盖多于原地时果断瞬移合打。"""
        sc = self._smart_cfg()
        if not sc["teleport_preview_enabled"]:
            return False
        cfg = self._teleport_cfg()
        if cfg is None:
            return False
        _key, dist, _trig, _cd, _settle = cfg
        if now < float(getattr(self, "_tp_cd_until", 0.0) or 0.0):
            return False
        if not getattr(snap, "locate_ok", False) or snap.player_anchor is None:
            return False
        min_gain = sc["teleport_preview_min_gain"]
        best = None
        for d in ("right", "left"):
            if not self._tp_safe(snap, d, dist):
                continue
            cur_c, pred_c = self._preview_tp_aoe_counts(snap, d, dist)
            base_c = max(cur_aoe_count, cur_c)
            if pred_c >= max(2, base_c + min_gain):
                cand = (pred_c - base_c, pred_c, 1 if d == getattr(self, "facing", "right") else 0, d)
                if best is None or cand > best:
                    best = cand
        if best is None:
            return False
        d = best[3]
        return self._maybe_teleport(dist if d == "right" else -dist, snap, d, force_preview=True)

    def _maybe_teleport(self, dx: float, snap, direction: str, *, force_preview: bool = False) -> bool:
        """C-265 / C-363：远距 + 落点预演瞬移逼近。返回 True 表示本 tick 已按瞬移处理。"""
        cfg = self._teleport_cfg()
        if cfg is None:
            return False
        key, dist, trig, cd, settle = cfg
        now = time.perf_counter()
        sc = self._smart_cfg()
        preview_ok = bool(force_preview)
        if abs(float(dx)) <= trig and not preview_ok:
            if sc["teleport_preview_enabled"] and getattr(snap, "monsters", None):
                if self._tp_safe(snap, direction, dist):
                    cur_c, pred_c = self._preview_tp_aoe_counts(snap, direction, dist)
                    min_gain = sc["teleport_preview_min_gain"]
                    if pred_c >= max(2, cur_c + min_gain) or (
                        cur_c == 0 and pred_c >= 1 and abs(float(dx)) >= 0.45 * dist
                    ):
                        preview_ok = True
            if not preview_ok:
                return False
        if now < float(getattr(self, "_tp_cd_until", 0.0)):
            return False
        if not self._tp_safe(snap, direction, dist):
            if now - float(getattr(self, "_tp_block_log_at", 0.0)) > 1.5:
                self._tp_block_log_at = now
                self.log(f"[teleport] 落点不安全（dir={direction} dist={dist:.0f}）"
                         f" → 禁用瞬移，退回普通走位")
            return False
        # 长按攻击必须先松，避免掐掉瞬移/卡键
        if getattr(self, "_holding_attack", False) or getattr(self, "_held_attack_key", None):
            self._release_attack()
        self._hold_dir(direction)
        self._tap_nb(key, self._dwell_ms(50, 95))
        cd_total = max(0.15, cd) + self._cd_extra()
        max_settle = float(sc["teleport_max_settle_sec"])
        eff_settle = max(0.1, min(settle, max_settle))
        self._tp_cd_until = now + cd_total
        self._tp_settle_until = now + eff_settle
        self._tp_sent_at = now
        self._tp_sent_snap_ts = float(getattr(snap, "ts", 0.0) or 0.0)
        self._tp_sent_yolo_ts = float(getattr(snap, "yolo_ts", 0.0) or 0.0)
        self._tp_origin_wx = float(snap.world_x)
        self._tp_expected_dir = str(direction)
        self._tp_expected_dist = float(dist)
        self._stuck_mark = None               # 防抖：重置卡死基准
        self._tp_total = int(getattr(self, "_tp_total", 0)) + 1
        try:
            self.dbg["teleport"] = {"dir": direction, "from": float(snap.world_x),
                                    "dist": dist, "n": self._tp_total,
                                    "preview": bool(preview_ok and abs(float(dx)) <= trig)}
        except Exception:
            pass
        tag = "预演合打" if (preview_ok and abs(float(dx)) <= trig) else f"dx={float(dx):+.0f} > {trig:.0f}"
        self.log(f"[teleport] 瞬移 {direction} {dist:.0f}px（{tag}，"
                 f"冷却 {cd_total:.2f}s，保底 {eff_settle:.2f}s，累计 {self._tp_total} 次）")
        self._set_state("APPROACH", f"瞬移 {direction}")
        return True

    def _tp_reset(self, why: str = "") -> None:
        """C-265：急停/暂停/接管恢复时清零瞬移冷却与 settle。"""
        self._tp_cd_until = 0.0
        self._tp_settle_until = 0.0
        self._tp_sent_at = 0.0
        self._tp_sent_snap_ts = 0.0
        self._tp_sent_yolo_ts = 0.0
        self._tp_origin_wx = None
        self._tp_expected_dir = ""
        self._tp_expected_dist = 0.0
        if why:
            self.log(f"[teleport] {why} → 已清零瞬移冷却/settle")

    def _adopt_visual_facing(self, snap: Snapshot, now: float) -> None:
        """C-282：视觉朝向连续 N 次与指令记忆不符 → 采纳视觉（防击退背身空打）。

        视觉是独立信源（帽子左右模板分数），但挥刀/受击帧可能遮挡 —— 所以要求
        `visual_facing_confirm`（默认 3）个**采样周期**一致且置信分 > 0 才翻转，
        且 CAST_LOCK 内不翻转（不改向会掐掉前摇的判定口径与 skill_select 一致）。
        """
        vf = getattr(snap, "visual_facing", None)
        conf = float(getattr(snap, "visual_facing_conf", 0.0) or 0.0)
        need = max(2, int(self.cfg.get("visual_facing_confirm", 3) or 3))
        if vf and vf != getattr(self, "facing", None):
            self._vf_streak = int(getattr(self, "_vf_streak", 0)) + 1
            if self._vf_streak >= need and conf > 0.0 and not self._cast_locked(now):
                try:
                    self.log(f"[facing] 视觉朝向连续 {self._vf_streak} 次与记忆不符"
                             f"（{self.facing}→{vf}，conf={conf:.2f}）→ 采纳视觉")
                    self.facing = str(vf)
                    try:
                        self.dbg["visual_facing"] = str(vf)
                    except Exception:
                        pass
                except Exception:
                    pass
                self._vf_streak = 0
        else:
            self._vf_streak = 0

    def _reset_transient(self, why: str) -> None:
        """C-282：暂停/接管**恢复**时清掉全部残留瞬态。

        旧实现只在做暂停边沿时重置（且两条暂停路径不对称），恢复时什么都不清 ——
        hold-attack 的待释放队列、`_active_skill_kind`、施法锁、瞬移 settle 都带着
        旧世界的信息进入新决策。这里统一清（facing 不清：视觉朝向会自己纠偏）。
        """
        try:
            self._release_attack()
            self._release_moves()
        except Exception:
            pass
        _ck = getattr(self, "_chase", None)
        if _ck is not None:
            try:
                _ck.cast_until = 0.0
            except Exception:
                pass
        self._holding_attack = False
        self._held_attack_key = None
        self._active_skill_kind = ""
        self._attack_resume_at = 0.0
        self._attack_grace_extra_ms = 0.0
        self._attack_finish_swung = False
        self._fidget_until = 0.0
        self._vf_streak = 0
        self._tp_reset(why)
        try:
            _drain = getattr(self.vision, "consume_tap_impulse", None)
            if callable(_drain):
                _drain()
        except Exception:
            pass

    def _poll_override(self, now: float) -> bool:
        """C-282 / C-301：小游戏接管（web 租约 override=true）期间**冻结控制并休眠采集/视觉/OCR**。

        接管沿：松键 + 冻结控制 + 暂停 VisionWorker（含 UVC/TCP 采集）与 StatusOcrWorker；
        恢复沿：恢复采集/视觉/OCR + `_reset_transient` 全量清残留。
        返回 True 表示本 tick 应跳过决策。
        """
        _chk = getattr(self, "override_check", None)
        ov = False
        if callable(_chk):
            try:
                ov = bool(_chk())
            except Exception:
                ov = False
        was = bool(getattr(self, "_override_active", False))
        if ov and not was:
            self._override_active = True
            try:
                self._release_moves()
                self._release_attack()
            except Exception:
                pass
            for _w in (getattr(self, "vision", None), getattr(self, "_ocr_worker", None)):
                _sp = getattr(_w, "set_paused", None)
                if callable(_sp):
                    try:
                        _sp(True)
                    except Exception:
                        pass
            self._set_state("OVERRIDE", "小游戏接管中：控制与采集/推理已冻结")
            self.log("[override] 小游戏接管 → 已松键并休眠控制/采集/视觉/OCR")
        elif not ov and was:
            self._override_active = False
            for _w in (getattr(self, "vision", None), getattr(self, "_ocr_worker", None)):
                _sp = getattr(_w, "set_paused", None)
                if callable(_sp):
                    try:
                        _sp(False)
                    except Exception:
                        pass
            self._reset_transient("接管恢复")
            self.log("[override] 接管结束 → 采集/视觉/OCR 已恢复，残留按键/施法锁/瞬移 settle 已清零")
        if ov:
            time.sleep(0.02)      # 冻结态不占 CPU（与暂停态同一睡眠点约定）
        return ov

    # ---- C-310：非阻塞拟人辅助（摸鱼停顿 / 战斗收手惯性 / 追怪偶发短跳） ----
    def _sample_attack_finish_margin_ms(self) -> float:
        """战斗收手反应余量（50~200ms 截断正态，纯时间戳驱动，不阻塞）。"""
        return float(trunc_gauss(110.0, 32.0, 50.0, 200.0))

    def _fidget_safe(self, snap: Snapshot) -> bool:
        """判定当前是否处于允许摸鱼停顿的空闲安全态。"""
        if getattr(self, "path_fsm", None) is not None or getattr(self, "climb_sess", None) is not None:
            return False
        if getattr(self, "_wfence_active", False) or getattr(self, "_fence_target", None) is not None:
            return False
        if getattr(self, "_recover_active", False) or getattr(self, "_holding_attack", False):
            return False
        if getattr(snap, "dead", False):
            return False
        if str(getattr(self, "state", "")) in ("ATTACK", "FENCE", "RECOVER", "SWITCH", "DEAD", "WAIT", "OVERRIDE"):
            return False
        return True

    def _maybe_fidget_pause(self, snap: Snapshot, now: float) -> bool:
        """C-310：仅在空闲安全态触发非阻塞摸鱼停顿（`0.5~2.0s`），绝不 `time.sleep`。"""
        if not self._fidget_safe(snap):
            self._fidget_until = 0.0
            return False
        cur_until = float(getattr(self, "_fidget_until", 0.0) or 0.0)
        if now < cur_until:
            self._release_moves()
            self._release_attack()
            self._set_state("IDLE", f"摸鱼停顿 {cur_until - now:.2f}s")
            return True
        h = getattr(self, "human", None)
        fn = getattr(h, "next_fidget_pause", None) if h is not None else None
        if not callable(fn):
            return False
        pause = float(fn())
        if pause > 0.0:
            self._fidget_until = now + pause
            self._release_moves()
            self._release_attack()
            self._set_state("IDLE", f"摸鱼停顿 {pause:.2f}s")
            self.log(f"[human] 非阻塞摸鱼停顿 {pause:.2f}s")
            return True
        return False

    def _maybe_approach_jump(self, dx: float, snap: Snapshot, direction: str, now: float) -> bool:
        """C-310：长距离追怪（远离近身阈值且远离围栏边缘）极低概率穿插一次非阻塞短跳。"""
        if abs(float(dx)) <= 180.0:
            return False
        if getattr(self, "_wfence_active", False) or getattr(self, "_holding_attack", False):
            return False
        if now < float(getattr(self, "_approach_jump_cd_until", 0.0) or 0.0):
            return False
        if now < float(getattr(self, "_approach_jump_check_at", 0.0) or 0.0):
            return False
        self._approach_jump_check_at = now + 0.35
        anchor = getattr(snap, "player_anchor", None)
        if anchor is None:
            return False
        band = self._safe_band(snap)
        if band is None:
            return False
        lo, hi = band
        px = float(anchor[0])
        if (px - lo) <= 80.0 or (hi - px) <= 80.0:
            return False
        if random.random() >= 0.08:
            return False
        self._hold_dir(direction)
        self._tap_nb(str(self.cfg.get("jump_key", "space")), self._dwell_ms(65, 110))
        self._approach_jump_cd_until = now + float(trunc_gauss(5.5, 1.8, 3.0, 10.0))
        self.log(f"[human] 长距追怪偶发短跳（{direction} dx={float(dx):+.0f}px）")
        return True

    # ---------------- C-334：战斗→追击过渡（打破 4~36ms 平顶盒状切换） ----------------
    CHASE_GAP_LO = 0.025           # 对数正态下限 25ms
    CHASE_GAP_HI = 0.110           # 上限 110ms
    CHASE_PREROLL_P = 0.10         # 约 10% 提前抢跑
    CHASE_PREROLL_MS = (0.0, 20.0)  # 抢跑提前量 0~20ms

    def _chase_transition_sec(self) -> float:
        """收招→追击过渡等待：对数正态（中位 50ms，夹在 25~110ms，右偏长尾）。"""
        try:
            import math as _m
            import random as _r
            _v = _r.lognormvariate(_m.log(0.050), 0.35)
            return float(max(self.CHASE_GAP_LO, min(self.CHASE_GAP_HI, _v)))
        except Exception:
            return 0.055

    def _arm_chase_transition(self, now: float, want_dir: Optional[str] = None) -> None:
        """收招后安排拟人过渡：约 10% 把方向键**提前**压在松技能之前。"""
        self._chase_gap_until = float(now) + self._chase_transition_sec()
        try:
            if want_dir and random.random() < self.CHASE_PREROLL_P:
                _pre = random.uniform(*self.CHASE_PREROLL_MS) / 1000.0
                self._chase_preroll_dir = str(want_dir)
                self._chase_preroll_at = float(now) - _pre
                self.dbg["chase_preroll_ms"] = round(_pre * 1000.0, 1)
            else:
                self._chase_preroll_dir = None
        except Exception:
            self._chase_preroll_dir = None

    def _approach(self, dx: float, snap: Snapshot, target: Optional[Detection] = None):
        """追击（APPROACH）——带时间锁、预算与放弃冷却（C-178）。

        真机抽搐的根因就在这里：屏幕左右各有一只怪时，最近怪每帧换边，
        `dx` 变号 → `_hold_dir()` 折返（2 分钟 47 次换向）。
        现在改成：方向先过 `ChaseLock`，TTL 内不因对侧新怪折返；
        单目标追 `chase_budget_sec` 还没进攻击盒就放弃 + 该方向冷却。
        """
        # C-334：收招→追击的拟人过渡（4~36ms 平顶盒状切换是取证指纹）。
        try:
            _now_p = time.perf_counter()
            if _now_p < float(getattr(self, "_chase_gap_until", 0.0) or 0.0):
                _pd = getattr(self, "_chase_preroll_dir", None)
                if _pd and not getattr(self, "_chase_preroll_done", False):
                    self._chase_preroll_done = True
                    self._hold_dir(str(_pd))
                return
            self._chase_preroll_done = False
            self._chase_preroll_dir = None
        except Exception:
            pass
        now = time.perf_counter()
        side = "right" if dx > 0 else "left"
        if target is not None:
            try:                               # C-193：预览里画"锚点→目标"连线
                self.dbg["target_center"] = (float(target.center[0]), float(target.center[1]))
            except Exception:
                pass
        _ck = getattr(self, "_chase", None)
        _prev_side = getattr(_ck, "side", None) if _ck is not None else None
        if target is not None and _ck is not None:
            ev = _ck.note(now, side, target.center)
            if ev == "switch" and now - getattr(self, "_chase_sw_log_at", 0.0) > 1.5:
                self._chase_sw_log_at = now
                self.log(f"[chase] 换边 {_prev_side}→{side}（TTL {self.chase_lock_ttl:.1f}s 已过，"
                         f"目标 {target.name} dx={dx:.0f}px）")
            if ev == "hold":
                # 锁定期内：沿用锁定侧，哪怕另一侧那只"看起来更近"
                side = _ck.side or side
                if self._held_dir == side:
                    self._set_state("APPROACH", f"锁 {side}（拒绝折返）")
                    self._check_stuck(snap)
                    return
            if _ck.blocked(now, side):
                # 刚放弃过这个方向 → 冷却期不再追（否则会立刻回头重追）
                self._chase_cd_skips += 1
                self._release_moves()
                self._set_state("CHASE_CD", f"{side} 冷却中")
                return
            if _ck.expired(now):
                s = _ck.abort(now)
                self._release_moves()
                self.log(f"[chase] 追击 {s} 超预算 {self.chase_budget:.1f}s 未进入攻击盒"
                         f" → 放弃，该方向冷却 {self.chase_abort_cd*1000:.0f}ms"
                         f"（累计 {_ck.stats['abort']} 次）")
                self._set_state("PATROL", "chase_budget_exceeded")
                return
        self._set_state("APPROACH", f"dx={dx:.0f}")
        direction = side
        # C-265：冰雷远距瞬移优先（非阻塞；落点不安全会自动退回普通走位）
        if self._maybe_teleport(dx, snap, direction):
            self._check_stuck(snap)
            return
        if self._edge_guard(snap, direction):
            self._release_moves()
            self._set_state("PATROL", "接近目标但到平台边缘")
            self._patrol(snap)
            return
        # C-265 / C-363：瞬移后 settle 窗口内不因观测滞后反向折返，收到新鲜关键帧立即解锁
        if self._update_tp_settle(snap, now):
            if self._held_dir != direction:
                self._hold_dir(direction)
            self._set_state("APPROACH", f"瞬移 settle {direction}")
            self._check_stuck(snap)
            return
        self._maybe_approach_jump(dx, snap, direction, now)
        self._hold_dir(direction)
        self._check_stuck(snap)

    def _prefer_locked_side(self, hits: List[Detection], anchor_x: float) -> List[Detection]:
        """C-178：同侧优先 —— 对侧目标要"明显更近"（超过 `switch_margin_px`）才换边。

        这是抽搐的**第一道闸**：在目标筛选阶段就把"每帧换最近怪"抑制掉，
        比在 `_hold_dir()` 里硬挡更自然（角色仍朝锁定侧走，只是选的怪是锁定侧的）。
        """
        side = getattr(self._chase, "side", None) if getattr(self, "_chase", None) else None
        if side is None:
            return hits
        same = [m for m in hits if ((m.center[0] >= anchor_x) == (side == "right"))]
        if not same:
            # C-182：锁定侧一个目标都没有 → 说明锁失效，但要**连续几帧**都空才放开。
            # 检测抖动（怪被特效挡住一两帧）会瞬间走空，一帧就解锁会变成 101 次换向/2min。
            self._chase_side_empty_n = getattr(self, "_chase_side_empty_n", 0) + 1
            if self._chase_side_empty_n >= 5:
                self._chase.side = None
                self._chase.pos = None
                self._chase_side_empty_n = 0
            return hits
        self._chase_side_empty_n = 0
        if len(hits) < 2:
            return hits
        best_any = min(hits, key=lambda m: abs(m.center[0] - anchor_x))
        best_same = min(same, key=lambda m: abs(m.center[0] - anchor_x))
        if abs(best_any.center[0] - anchor_x) + getattr(self, "chase_switch_margin", 90.0) < abs(
                best_same.center[0] - anchor_x):
            return hits
        return same

    def _patrol(self, snap: Snapshot):
        # 平台巡逻：优先用画面识别出的脚下平台区间决定方向
        _ck = getattr(self, "_chase", None)
        if _ck is not None:
            _ck.idle_clear(time.perf_counter(), after=self.chase_lock_ttl)
        span = getattr(snap, "platform_span", None)
        if span and snap.player_anchor is not None:
            left, right, _y = span
            px = int(snap.player_anchor[0])
            margin = int(self.cfg.get("patrol_edge_margin", 70))
            left_room, right_room = px - left, right - px
            if left_room <= margin <= right_room:
                self.patrol_dir = "right"
            elif right_room <= margin <= left_room:
                self.patrol_dir = "left"
            elif left_room > margin and right_room > margin:
                self.patrol_dir = "right" if right_room >= left_room else "left"
            self._set_state("PATROL", f"dir={self.patrol_dir} span=[{left},{right}] px={px}")
        else:
            self._set_state("PATROL", f"dir={self.patrol_dir}")
        self._hold_dir(self.patrol_dir)
        self._check_stuck(snap)

    def _edge_guard(self, snap: Snapshot, direction: str) -> bool:
        """仅当世界坐标可信时才用平台边界；否则返回 False，交给停滞检测兜底。"""
        if not snap.locate_ok or self.graph is None or snap.platform_id is None:
            return False
        try:
            node = self.graph.nodes.get(snap.platform_id)
        except Exception:
            node = None
        if node is None:
            return False
        # C-250：用统一的围栏边界（含不对称 margin / 自定义区间），不再只用 safe_margin=25，
        # 否则追击步进会先冲进围栏缓冲带再被拉回。
        try:
            lo, hi, _src = self._resolve_world_fence_bounds(node, snap.platform_id)
        except Exception:
            margin = float(self.cfg.get("safe_margin", 25))
            lo, hi = float(node.x_min) + margin, float(node.x_max) - margin
        if direction == "right":
            return float(snap.world_x) >= hi
        return float(snap.world_x) <= lo

    def _check_stuck(self, snap: Snapshot):
        if self.dry_run:
            return
        if getattr(self, "_rest", None) is not None and self._rest.active:
            self._stuck_mark = None
            self._stuck_hits = 0
            return
        """用黄点归一化坐标判断"按住方向却不动"：到墙/边缘就换向，换向两次仍卡就跳。

        这条路不依赖世界坐标，因此即使该图没有可用的小地图画布匹配也能工作。
        """
        now = time.perf_counter()
        nx = snap.dot_norm[0]
        # C-182：只在"确实按着方向"且"不在打怪"时才算卡住。
        # 真机日志里 `[stuck] 1.2s 内黄点只移动 0.0000` 都是站桩打怪时触发的，
        # 结果被误判成卡住 → 下移 → 掉到 #2 → recover，来回折腾。
        if getattr(self, "_held_dir", None) is None:
            self._stuck_mark = None
            self._stuck_hits = 0
            return
        if now - float(getattr(self, "_last_attack", 0.0) or 0.0) < 0.9:
            self._stuck_mark = (now, nx)
            return
        # C-265：**瞬移 settle 窗口内不判卡**（观测滞后会让黄点看起来没动）
        if now < float(getattr(self, "_tp_settle_until", 0.0)):
            self._stuck_mark = (now, nx)
            return
        # C-246：**刚出围栏 0.5s 内不判卡**（那时正在换向，黄点本来就不动）
        if now - float(getattr(self, "_fence_released_at", 0.0) or 0.0) < 0.5:
            self._stuck_mark = (now, nx)
            return
        # C-246：**换向被 ChaseLock 挡住**时不判卡（等锁窗过去自然会动）
        try:
            _ck = getattr(self, "_chase", None)
            if _ck is not None and float(getattr(_ck, "cast_until", 0.0) or 0.0) > now:
                self._stuck_mark = (now, nx)
                return
        except Exception:
            pass
        mark = self._stuck_mark
        if mark is None:
            self._stuck_mark = (now, nx)
            return
        t0, x0 = mark
        window = float(self.cfg.get("stuck_check_sec", 1.2))
        if now - t0 < window:
            return
        moved = abs(nx - x0)
        self._stuck_mark = (now, nx)
        if moved < float(self.cfg.get("stuck_min_norm", 0.004)):
            self._stuck_hits += 1
            self.no_move_events += 1
            self.log(f"[stuck] {window:.1f}s 内黄点只移动 {moved:.4f}，处理 #{self._stuck_hits}"
                     + ("（连续无位移：若一直是这个，说明按键没送达游戏）" if self.no_move_events >= 3 else ""))
            # 实测（2026-11-28）：站在台阶/绳梯边缘时，纯左右无效，
            # 但"按住方向 + 跳"可以横移出去（nx 0.2204 -> 0.3172）。按序尝试：
            jump_key = str(self.cfg.get("jump_key", "alt"))
            # C-173：这里原来是 key_down + sleep(0.35) + key_up 的同步写法，单次
            # tick 350ms、三次叠加 800ms（实测 192740 那轮 150s 内触发 14 次）。
            # 改成"排延迟动作"，时序不变但不再阻塞控制环。
            if self._stuck_hits == 1:
                self._release_moves()
                self._key_down("down")
                self._at(now + 0.35, lambda: self._key_up("down"))
                self.log("[stuck] 尝试下移（脱绳/落到下层）")
            elif self._stuck_hits == 2:
                self._release_moves()
                self._hold_dir(self.patrol_dir)
                self._at(now + 0.12, lambda k=jump_key: self._tap_async(k, self._dwell_ms(70, 115)))
                self._at(now + 0.47, self._release_moves)
                self.log(f"[stuck] 按住 {self.patrol_dir} 起跳（跨出台阶/边缘）")
            else:
                self.patrol_dir = "left" if self.patrol_dir == "right" else "right"
                self._release_moves()
                self._hold_dir(self.patrol_dir)
                self._at(now + 0.12, lambda k=jump_key: self._tap_async(k, self._dwell_ms(70, 115)))
                self._at(now + 0.47, self._release_moves)
                self.log(f"[stuck] 反向 {self.patrol_dir} 起跳")
                self._stuck_hits = 0
            # C-294：这里每个 stuck 周期都会请求一次"点画面恢复焦点"，但真正点击由
            # `_click_game_view` 统一冷却（`focus_click_cooldown_sec`，默认 9s）+ 后台
            # 线程执行。实机 17:20:46–17:21:10 曾连点 13 次、把 tick 拖到 840ms。
            self._click_game_view("检测到无位移")
            self._maybe_switch_input_mode()
        else:
            self._stuck_hits = 0
            self.no_move_events = 0

    def _maybe_switch_input_mode(self):
        """连续无位移时，自动在 background/foreground 之间切一次，避免"键发了但游戏没收到"。"""
        if self._mode_switched or self.driver is None or not hasattr(self.driver, "set_mode"):
            return
        if self.no_move_events < 3:
            return
        cur = str(getattr(self.driver, "input_mode", "")).lower()
        if cur.startswith("interception"):
            return
        nxt = "foreground" if cur.startswith("background") else "background"
        try:
            self.driver.set_mode(nxt)
            self._mode_switched = True
            self.no_move_events = 0
            self.log(f"[fallback] 连续无位移，输入模式 {cur or '?'} -> {nxt}")
        except Exception as exc:
            self.log(f"[fallback] 切换输入模式失败：{exc}")
