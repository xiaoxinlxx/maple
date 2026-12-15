"""minimap_locator.py - 小地图 → 世界坐标定位器（本项目自研，替代参考实现的截断式匹配）

与参考 `PlatformGraph.minimap_norm_to_world` 的差异（骨架改造第一处补丁）：
1. canvas 四周 `BORDER_REPLICATE` 填充 `pad_px`，允许视口滚出画布底部/右侧
   （实测勇士部落 `offset_y=101`，`101+112 > canvas_h=184`；参考实现会把 offset 截断到 72，
   在贴底场景产生数百像素误差）。
2. 强制使用黄点浮点质心（`subpixel_pos`），不接受整数像素。
3. 平台判定用 `|surface - (world_y + 45)|` 最小者（黄点=身体中心），而不是最近表面。
4. 匹配失败时用上一帧 offset 先验输出"降级坐标"，并在结果里标记 `matched=False`，
   调用方可据此决定是否暂停动作。

用法：
    loc = MinimapLocator(graph)
    r = loc.locate(frame_bgr, tracker_result)
    if r.matched: motion.walk_to_x(r.world_x)
"""
from __future__ import annotations

import math
import base64
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.vision.x_kalman import (
    CameraDeadzoneProjector,
    NavState,
    UnifiedNavEstimator,
    XKalman,
)

DEFAULT_PAD_PX = 12
DEFAULT_MIN_SCORE = 0.55
MATCH_SCORE_STRONG = 0.80
# ---- 小地图两种形态（C-187 / D-135）----
# full_thumb：游戏把**整张** canvas 等比缩放到观测框里（实测 104040000 的
#             inner 144×114 == WZ canvas 144×114）。此时黄点→世界坐标是纯线性换算，
#             滑窗匹配没有任何意义：观测量与画布一样大，可滑动范围只有 0，
#             实测分数长期 0.57~0.59（健康值 ≥0.78），还会把 world_x 拖成负数。
# scrolled  ：观测框只是画布的一块窗口（如 116×130 vs 144×114），才用滑窗匹配。
# unknown   ：没有 canvas / 尺寸异常 → 保持旧行为，不冒险改路径。
MODE_FULL_THUMB = "full_thumb"
MODE_SCROLLED = "scrolled"
MODE_UNKNOWN = "unknown"
THUMB_SIZE_TOL_PX = 2
PLATFORM_ACCEPT_PX = 60.0   # 与站立面允许的最大残差（超过视为不在任何平台上）
# 两个滚动匹配候选世界 X 相距 ≤ 此值 → 视为同一位置的"肩峰"，不计入歧义。
# C-168 实测标定（`tools/analyze_minimap_period.py --map 104040000`）：
#   - canvas 144×114（1 canvas px = 16.09 世界 px），自相关**没有** NCC≥0.8 的重复周期；
#   - 实战口径（观测框 116×130 逐列模拟）最近竞争者恒在 **141 世界 px**（≈8.8 canvas px）
#     处、且分差 ≥0.10 —— 那是同一位置的肩峰，不是另一个真实位置；
#   - 可滑动范围 677 世界 px 内**没有**第二个高分位置。
# 所以阈值只需"高于肩峰距离、低于真实拷贝距离"：141 → 240 有余量，同时比 480 更严，
# 万一出现 240~480px 的真实拷贝也能被 margin 如实暴露（不虚高）。
SAME_PLACE_PX = 240.0
# 纵向"同一位置"容差（世界 px）。超高地图（canvas 高 > 观测框高）里各层 X 往往
# 几乎相同，只比 X 会把"上下两层"当成同一个肩峰，于是 margin 虚高、接管被放行到
# 错误楼层。240 世界 px ≈ 15 canvas px（2317 宽 / 144 px 那档约 16 px/canvas px），
# 与横向口径同源：只合并"真正挨着"的峰，不合并独立的纵向拷贝。
SAME_PLACE_Y_PX = 240.0
# `hint_world_y` 的默认接受半径（世界 px）。实测小地图纵向 1 canvas px ≈ 16~20 世界 px，
# 260 ≈ 13~16 canvas px：足够吸收"这一帧又滑了几格"，又不至于把相邻楼层算进来。
HINT_Y_PX_DEFAULT = 260.0
FOOT_OFFSET_PX = 45.0       # 黄点(身体中心) 与脚下站立面的固定高度差
                            # C-287：启动时 `configure_foot_offset(cfg)` 会用 config 的
                            # `minimap_feet_offset_world` / `player_hat_to_feet`（实配 38）
                            # 覆盖本值——与爬绳侧 / `platform_resolve` / PathFSM 统一口径，
                            # 不再"locator 45 / climber 38"各自为政（D-126 的 7px 差由
                            # 滞回吸收改为源头统一）。


def configure_foot_offset(cfg) -> float:
    """C-287：统一 feet_offset 口径——优先 config，返回最终生效值。

    优先级：`minimap_feet_offset_world` > `player_hat_to_feet` > 保持 45.0。
    只在 10~120px 合理区间内采纳，防手填乱值；必须在 MinimapLocator 使用前调用
    （run_grind 启动时调用一次；纯内存赋值，无 IO）。
    """
    global FOOT_OFFSET_PX
    try:
        v = float((cfg or {}).get("minimap_feet_offset_world")
                  or (cfg or {}).get("player_hat_to_feet") or 0.0)
    except (TypeError, ValueError):
        return FOOT_OFFSET_PX
    if 10.0 <= v <= 120.0:
        FOOT_OFFSET_PX = v
    return FOOT_OFFSET_PX
# 客户端渲染小地图时可能对 Canvas 做缩放（实测森林迷宫Ⅳ约 1.12×）。
# 匹配时按这些倍率逐个试，取最高分；首次命中后优先复用上次倍率。
SCALE_CANDIDATES = (1.0, 1.05, 1.08, 1.12, 1.16, 1.20, 0.95, 0.90, 1.25)


def half_up(v: float) -> int:
    """标准 Half-Up 取整（C-179）。

    为什么不用内置 `round()`：Python 用 banker's rounding，
    `round(2.5) = 2`、`round(1.5 * 116) = 174`（1.5×116 = 174.0 不涉及），
    但在 1.12× 这类倍率上 `round(116 * 1.125) = round(130.5) = 130`，
    而四舍五入应为 131 —— 差 1px 会让模板在亚像素边界上整体偏移，
    NCC 峰值被削平（实测 1.5x 附近分数掉 0.03~0.05）。

    `int(math.floor(v + 0.5))` 对正负号都按"远离零"的直觉取整，
    且与 `cv2.resize` 的尺寸语义一致。
    """
    return int(math.floor(float(v) + 0.5))


@dataclass
class LocateResult:
    matched: bool
    world_x: float
    world_y: float
    platform_id: Optional[int]
    score: float
    offset: Tuple[float, float]
    inner_box: Optional[Tuple[int, int, int, int]]
    residual_px: Optional[float]
    degraded_reason: str = ""
    margin: float = 0.0        # 区分度：比其它位置（世界 X 相距 >SAME_PLACE_PX）高多少分，
                               # 越小越歧义；没有其它候选时等于自身分数
    hint_used: bool = False    # 是否靠 hint_world_x 在歧义峰里挑出了这个
    hint_axes: str = ""        # C-189：先验实际起作用的轴 "x" / "y" / "xy"
    scale: float = 1.0         # 滚动匹配命中的缩放倍率（与 offset 一起可回灌给 locate()）
    kf_state: str = ""         # C-179：Kalman 处理结果 meas / extrap / snap / stale
    mode: str = ""             # C-187：full_thumb（整图缩略图）/ scrolled（滚动视口）


@dataclass
class _LegacyHit:
    """`platform_resolve` 不可用时的极简兜底结果（只需 pid/resid/cand_text）。"""
    pid: int
    resid: float
    held: bool = False
    cands: list = None

    def cand_text(self, limit: int = 4) -> str:
        return "n/a（platform_resolve 不可用）"


def _edge_map(gray: np.ndarray) -> np.ndarray:
    """Sobel 梯度幅值图（uint8）：用于重复纹理场景的辅助匹配。

    小地图里的墙体/台阶边缘在灰度上常常整片同色（大块纯色区域），灰度相关
    会在多个位置给出接近 1.0 的响应；梯度幅值只在真实边缘处有值，能把"这里有
    一条缝"和"这里是一片平地"区分开。
    """
    if gray is None or gray.size == 0:
        return np.zeros((1, 1), np.uint8)
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return cv2.convertScaleAbs(mag)


def _top_peaks(res: np.ndarray, thr: float, nms_px: int,
               max_peaks: int = 6) -> List[Tuple[float, Tuple[int, int]]]:
    """响应图上取若干局部峰（贪心 + 矩形抑制 = 简单 NMS），按分数降序。"""
    out: List[Tuple[float, Tuple[int, int]]] = []
    if res is None or res.size == 0:
        return out
    work = res.copy()
    r = max(1, int(nms_px))
    for _ in range(max(1, int(max_peaks))):
        _mn, mx, _ml, loc = cv2.minMaxLoc(work)
        if float(mx) < float(thr):
            break
        out.append((float(mx), (int(loc[0]), int(loc[1]))))
        x1, y1 = max(0, loc[0] - r), max(0, loc[1] - r)
        x2 = min(work.shape[1], loc[0] + r + 1)
        y2 = min(work.shape[0], loc[1] + r + 1)
        work[y1:y2, x1:x2] = -1.0
    return out


def jump_needs_confirm(prev_world, prev_ts, new_world, now, *,
                       y_px: float = 600.0, x_px: float = 500.0,
                       pending=None, pend_window: float = 1.5,
                       tol_px: float = 120.0):
    """C-326：跨层跳变二次确认（纯函数，便于单测）。

    `#1/#2/#9/#13` 这些层 X 几乎一样、只有 Y 差几百 px，小地图匹配在黄点咬错点时会单帧
    跳到别的层。这里不直接采信**单帧**的大跳变：先记 `pending`，下一帧若落在 pending 的
    `tol_px` 内就接受（真掉层/真传送 1 帧就确认掉了），否则继续挂起。

    返回 `(needs_confirm, new_pending)`：
      · `needs_confirm=True` → 本帧不采信新坐标（调用方沿用旧坐标、`locate_ok=False`）；
      · `new_pending=(wx, wy, ts)` 供下一帧比对，确认通过时为 None。
    """
    try:
        if new_world is None or prev_world is None:
            return False, pending
        if prev_ts is None or (now - float(prev_ts)) > 3.0:
            return False, pending          # 旧值太老：不做连续性判断
        dy = abs(float(new_world[1]) - float(prev_world[1]))
        dx = abs(float(new_world[0]) - float(prev_world[0]))
        dt = max(1e-3, float(now) - float(prev_ts))
        # ① 跨层量级：只看 Y 跨度（#1/#2/#9/#13 的 X 几乎一样，用 X 当必要条件会漏判）。
        # ② C-327：X 方向"物理不可能"的瞬移 —— 角色速度约 110~180px/s，
        #    0.5s 内横移 >x_px（默认 500）只能是匹配跳到地图另一侧的相似纹理上。
        _cross_layer = dy > float(y_px)
        _x_drift = (dx > float(x_px)) and (dt <= 0.5)
        if not (_cross_layer or _x_drift):
            return False, pending          # 连续且幅度在物理可达范围内
        if pending is not None:
            try:
                if ((now - float(pending[2])) <= float(pend_window)
                        and abs(float(new_world[0]) - float(pending[0])) <= float(tol_px)
                        and abs(float(new_world[1]) - float(pending[1])) <= float(tol_px)):
                    return False, None      # 第二帧一致 → 接受
            except (TypeError, ValueError, IndexError):
                pass
        return True, (float(new_world[0]), float(new_world[1]), float(now))
    except (TypeError, ValueError, IndexError):
        return False, pending


class LocateFreezeWatchdog:
    """「移动-坐标一致性」看门狗：角色明显在动、世界 X 却纹丝不动 → 判定位冻结。

    背景（C-163）：小地图是**滚动视口**，角色横向移动时黄点在框内几乎不动，
    匹配快路径会把"旧偏移"长期当成有效匹配，于是 `world_x` 卡在同一个值（实测
    卡在 -192 达 150s，控制层一直在判"走位停滞"）。单靠"连续 N 次相同"来判
    会漏掉慢速移动（1.5s 内只变 1~2px 也算冻结），所以这里用**时间 + 移动证据**双条件。

    为什么需要两路移动证据（实机实测，D-124）：
      - 主视口锚点（铭牌）位移：镜头跟着人走时铭牌几乎不动，只有镜头被地图边界
        钳制时铭牌才会大幅移动 → 单靠它会漏；
      - 画面滚动量（1/8 灰度相邻帧平均绝对差）：镜头在滚动时 15~23，静止时 ~4；
        但镜头被钳制时也会掉回 ~4 → 单靠它也会漏。
      两路取"或"，覆盖"正常走动"与"贴边走动"两种情形。

    判定规则（纯逻辑，无阻塞、无 sleep）：
      - 世界 X 变化 > `eps_px`：正常，整体清零；
      - **世界 Y 变化 ≥ `move_y_px`：垂直移动（爬绳/起跳/下跳），本来就不该期待 X 变 → 不算冻结**
        （C-166 补：实机 120s 里 12 次触发有 5 次发生在攀绳与 DOWN_JUMP 过程中，
        角色正在上升、`world_x` 恒定完全正常，纯属误判）；
      - 世界 X 不变：(锚点净位移 ≥ `move_px`，横向或纵向) 或 (画面在滚动的帧数 ≥ `scene_hits`)
        且 `(world_x, world_y)` 都在 `eps_px` 内持续 ≥ `hold_sec` → 返回 True（触发一次）。
        纵向那一半是 C-189 补的：超高地图（小地图纵向滚动）里"人在爬绳/走台阶、世界 Y
        却纹丝不动"同样是冻结，只盯 world_x 会一直抓不到；反过来若 world_y 真的在变
        （≥ `move_y_px`）就走上面的豁免，不会误杀正常爬绳。
    触发后进入 `cooldown_sec` 冷却，避免每帧重匹配拖慢视觉线程。
    """

    def __init__(self, hold_sec: float = 1.5, move_px: float = 40.0,
                 eps_px: float = 1.0, cooldown_sec: float = 3.0,
                 scene_move_diff: float = 8.0, scene_hits: int = 3,
                 move_y_px: float = 20.0,
                 min_scene_anchor_px: float = 10.0) -> None:
        self.hold_sec = float(hold_sec)
        self.move_px = float(move_px)
        self.eps_px = float(eps_px)
        self.cooldown_sec = float(cooldown_sec)
        self.scene_move_diff = float(scene_move_diff)
        self.scene_hits = int(scene_hits)
        self.move_y_px = float(move_y_px)
        # C-326：锚点净位移小于这个值时，**画面差分不得单独作为冻结证据**
        # （怪物走动/技能特效同样会让 scene_diff 升高）。
        self.min_scene_anchor_px = float(min_scene_anchor_px)
        self.last_block_reason = ""
        self.reset()

    def reset(self) -> None:
        self._world_x: Optional[float] = None
        self._world_y: Optional[float] = None      # 上一帧世界 Y（判"y 有没有在动"）
        self._anchor_x: Optional[float] = None
        self._anchor_y: Optional[float] = None
        self._anchor0: Optional[float] = None      # 冻结起点锚点 X（算净位移，不用抖动累加）
        self._anchor0_y: Optional[float] = None    # 冻结起点锚点 Y（纵向位移证据）
        self._y0: Optional[float] = None           # 冻结起点的世界 Y（垂直移动豁免用）
        self._y_since: Optional[float] = None      # 世界 Y 最近一次真正变化的时刻
        self._frozen_since: Optional[float] = None
        self._moved_px = 0.0
        self._moved_y_px = 0.0
        self._scene_n = 0
        self._cooldown_until = 0.0
        self.triggers = 0
        self.last_evidence = ""                    # 触发时的证据描述（写日志用）

    def _clear_freeze(self, now: float, anchor_x: Optional[float],
                      anchor_y: Optional[float] = None) -> None:
        self._frozen_since = now
        self._anchor0 = None if anchor_x is None else float(anchor_x)
        self._anchor0_y = None if anchor_y is None else float(anchor_y)
        self._moved_px = 0.0
        self._moved_y_px = 0.0
        self._scene_n = 0

    def update(self, now: float, world_x: Optional[float],
               anchor_x: Optional[float] = None,
               scene_diff: Optional[float] = None,
               world_y: Optional[float] = None,
               anchor_y: Optional[float] = None,
               actively_moving: bool = True) -> bool:
        """喂一帧（时间戳 + 世界 X + 主视口锚点 + 画面差分 + 世界 Y），返回是否检测到冻结。

        `anchor_y` 是 C-189 新增的**可选**参数（旧调用方不传也能跑）：超高地图上角色
        可能是"竖着走、world_y 卡住"，此时锚点只在纵向移动，只看 `anchor_x` 永远凑不出
        位移证据。两个轴取净位移的较大者。
        """
        if world_x is None:
            # 世界读数缺失：不积累、不判定（下一帧重新起算）
            self._frozen_since = None
            self._anchor0 = None
            self._anchor0_y = None
            self._y0 = None
            self._world_y = None
            self._y_since = None
            self._moved_px = 0.0
            self._moved_y_px = 0.0
            self._scene_n = 0
            return False

        wx = float(world_x)
        if self._world_x is None or abs(wx - self._world_x) > self.eps_px:
            self._world_x = wx
            self._anchor_x = None if anchor_x is None else float(anchor_x)
            self._anchor_y = None if anchor_y is None else float(anchor_y)
            self._world_y = None if world_y is None else float(world_y)
            self._y0 = self._world_y
            self._y_since = float(now) if world_y is not None else None
            self._clear_freeze(now, anchor_x, anchor_y)
            return False

        # ---- 世界 X 没动：先排除"垂直移动"（爬绳 / 起跳 / 下跳）----
        y_frozen = True          # 没给 world_y 时无从判断，按"不额外阻拦"处理（兼容旧行为）
        if world_y is not None:
            wy = float(world_y)
            if self._y0 is None:
                self._y0 = wy
                self._world_y = wy
                self._y_since = float(now)
            elif abs(wy - self._y0) >= self.move_y_px:
                # 人在上下走，且 Y 真的跟着变了 → X 不变是正常的，重置基线不判冻结。
                # C-189：这里必须要求 **world_y 也变了**；旧实现只看 world_x，
                # 超高地图上"锚点在动、X/Y 双双卡死"会一直判不出冻结。
                self._y0 = wy
                self._world_y = wy
                self._y_since = float(now)
                self._clear_freeze(now, anchor_x, anchor_y)
                return False
            if self._world_y is None or abs(wy - self._world_y) > self.eps_px:
                self._world_y = wy
                self._y_since = float(now)
            # "世界 Y 也在 eps 内持续 hold_sec 不变"才算冻结；只要 Y 还在慢慢动
            # （< move_y_px 的漂移/量化抖动）就一直续期，不给触发。
            y_frozen = (self._y_since is not None
                        and (now - self._y_since) >= self.hold_sec)

        # ---- 世界 X 没动：收集"人在动"的证据（横向或纵向）----
        if self._frozen_since is None:
            self._frozen_since = now
        if self._anchor0 is None and anchor_x is not None:
            self._anchor0 = float(anchor_x)
        if self._anchor0_y is None and anchor_y is not None:
            self._anchor0_y = float(anchor_y)
        if anchor_x is not None:
            self._anchor_x = float(anchor_x)
            self._moved_px = (abs(float(anchor_x) - self._anchor0)
                              if self._anchor0 is not None else 0.0)
        if anchor_y is not None:
            self._anchor_y = float(anchor_y)
            self._moved_y_px = (abs(float(anchor_y) - self._anchor0_y)
                                if self._anchor0_y is not None else 0.0)
        if scene_diff is not None and scene_diff >= self.scene_move_diff:
            self._scene_n += 1

        if now < self._cooldown_until:
            return False
        anchor_moved = max(self._moved_px, self._moved_y_px) >= self.move_px
        # C-326：**原地站立时画面差分不能单独定罪**
        #   · 锚点存在且净位移 < min_scene_anchor_px（默认 10px）→ 这波滚动更可能来自
        #     怪物走动/技能特效，只允许"锚点明显位移"这一路证据；
        #   · 控制层没有主动输出移动/爬绳指令（actively_moving=False）→ 同样不采信纯差分。
        _anchor_seen = (self._anchor0 is not None
                        and (self._anchor_x is not None or self._anchor_y is not None))
        _micro = max(self._moved_px, self._moved_y_px)
        scene_allowed = (self._scene_n >= self.scene_hits)
        if _anchor_seen and _micro < self.min_scene_anchor_px:
            scene_allowed = False
            if self._scene_n >= self.scene_hits:
                self.last_block_reason = (f"原地差分被拒：锚点净位移 {_micro:.0f}px "
                                          f"< {self.min_scene_anchor_px:.0f}px")
        elif not actively_moving:
            scene_allowed = False
            if self._scene_n >= self.scene_hits:
                self.last_block_reason = "原地差分被拒：本轮无移动/爬绳指令"
        if (now - self._frozen_since) >= self.hold_sec and (anchor_moved or scene_allowed) and y_frozen:
            self.triggers += 1
            _axis = "纵" if self._moved_y_px > self._moved_px else "横"
            self.last_evidence = (f"锚点位移={max(self._moved_px, self._moved_y_px):.0f}px"
                                  f"({_axis}向) 画面滚动帧={self._scene_n}"
                                  f" 冻结={now - self._frozen_since:.1f}s"
                                  f" y固={int(y_frozen)}"
                                  f" 锚点={'有' if _anchor_seen else '无'}"
                                  f" 指令={'有' if actively_moving else '无'}")
            self._cooldown_until = now + self.cooldown_sec
            self._clear_freeze(now, anchor_x, anchor_y)
            return True
        return False


class MinimapLocator:
    def __init__(
        self,
        graph: Any,
        pad_px: int = DEFAULT_PAD_PX,
        min_score: float = DEFAULT_MIN_SCORE,
        kf_enabled: bool = True,
        walk_speed_px_s: float = 110.0,
        rope_snap_px: float = 26.0,
        map_id: Optional[int] = None,
        size_tol_px: int = THUMB_SIZE_TOL_PX,
        calibration: Optional[Dict[str, Any]] = None,
        same_place_y_px: float = SAME_PLACE_Y_PX,
    ) -> None:
        self.graph = graph
        self.pad_px = int(pad_px)
        self.min_score = float(min_score)
        self._canvas_gray: Optional[np.ndarray] = None
        self._canvas_padded: Optional[np.ndarray] = None
        self._scale_cache: Dict[float, np.ndarray] = {}
        self._last_scale: float = 1.0
        self._last_scale_used: float = 1.0
        self._last_offset: Optional[Tuple[float, float]] = None
        # C-298：最近一次快路径命中相对上一帧的偏移差（|dx|, |dy|）
        self._fast_delta_px: Optional[Tuple[float, float]] = None
        self._meta = (getattr(graph, "minimap_meta", None) or {})
        self._prepare_canvas()
        # ---- C-187：小地图形态分流（D-135）----
        # map_id 优先用显式传入，其次取 graph.map_id（平台图构建时就有）。
        self.map_id = int(map_id if map_id is not None
                          else (getattr(graph, "map_id", 0) or 0) or 0)
        self.size_tol_px = max(0, int(size_tol_px))
        self.same_place_y_px = float(same_place_y_px)
        self._scrolled_axis: str = "x"          # 最近一次滚动匹配的定标轴（x=横向滑，y=纵向滑）
        self._scrolled_pad_px: int = 0          # 最近一次滚动匹配实际用的边缘填充
        self.calibration: Dict[str, Any] = dict(calibration or {})
        self._x_offset_by_map: Dict[str, float] = {}
        self._y_offset_by_map: Dict[str, float] = {}
        self._forced_mode: str = ""
        self.x_offset: float = 0.0             # 全局兜底（旧配置 minimap_x_offset）
        self.y_offset: float = 0.0             # 全局兜底（旧配置 minimap_y_offset，C-202）
        self.minimap_mode: str = ""            # 最近一次判定的形态
        self._mode_key: Optional[Tuple[int, int]] = None
        self.mode_counts: Dict[str, int] = {}
        self.mode_changes = 0
        self.scrolled_skipped = 0              # 缩略图模式下被跳过的慢匹配次数
        self.thumb_hits = 0
        # ---- C-203：城镇静态 NPC 黄点排斥 ----
        # 城镇小地图把 NPC 也画成黄点（与玩家同色同尺寸），`find_player_dot` 一旦
        # 咬上去就会靠 `prev` 一路"连续"跟死（真机 world_x 卡 -152 达 40s+）。
        # 这里保存 NPC 的**世界坐标**（由地图 `life` 节点提取），按需投影成当前
        # 观测框内的像素坐标交给黄点检测器做排斥。
        self.npc_world_pts: List[Tuple[float, float]] = []
        self._npc_canvas_pts: List[Tuple[float, float]] = []
        self.npc_exclude_radius: float = 4.0
        self.npc_proj_miss = 0                 # 无 offset 可用、无法投影的帧数（诊断用）
        # ---- C-179 / C-364：1D 输入感知 Kalman + 镜头死区融合导航估计（world_x）----
        # 只做"横向平滑 + 高低频融合 + 短时外推 + 爬绳吸附"，不参与平台判定（y 不动）。
        self.kf_enabled = bool(kf_enabled)
        self.rope_snap_px = max(1.0, float(rope_snap_px))
        self._kf = XKalman(walk_speed_px_s=walk_speed_px_s) if self.kf_enabled else None
        self.nav: Optional[UnifiedNavEstimator] = (
            UnifiedNavEstimator(
                self._kf,
                CameraDeadzoneProjector(map_bounds=self._resolve_map_x_bounds()),
                quant_step=16.0,
            )
            if self._kf is not None
            else None
        )
        self.kf_snaps = 0
        self.kf_extrap = 0

    def _resolve_map_x_bounds(self) -> Optional[Tuple[float, float]]:
        """解析地图水平世界边界 `(x_min, x_max)`，用于边缘镜头死区判定（C-364）。"""
        meta = self._meta or {}
        raw_map = getattr(self.graph, "raw_map", None) or {}
        vr = (meta.get("vrBounds") or meta.get("vr_bounds")
              or (raw_map.get("vrBounds") if isinstance(raw_map, dict) else None))
        if isinstance(vr, dict):
            try:
                vl = float(vr.get("left", vr.get("x_min")))
                vr_x = float(vr.get("right", vr.get("x_max")))
                if vr_x > vl + 10.0:
                    return (vl, vr_x)
            except (TypeError, ValueError):
                pass
        try:
            w_wz = float(meta.get("width", 0) or 0)
            cx0 = float(meta.get("centerX", 0) or 0)
            if w_wz > 200.0:
                return (-cx0, w_wz - cx0)
        except (TypeError, ValueError):
            pass
        nodes = getattr(self.graph, "nodes", None) or {}
        if nodes:
            try:
                xs0 = [float(n.x_min) for n in nodes.values()]
                xs1 = [float(n.x_max) for n in nodes.values()]
                if xs0 and xs1 and max(xs1) > min(xs0) + 10.0:
                    return (min(xs0), max(xs1))
            except (TypeError, ValueError):
                pass
        return None

    # ---------- canvas 准备 ----------
    def _prepare_canvas(self) -> None:
        meta = self._meta
        canvas_str = meta.get("canvas")
        gray = None
        if isinstance(canvas_str, str) and canvas_str:
            try:
                raw = base64.b64decode(canvas_str.split(",", 1)[-1])
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    if img.ndim == 3 and img.shape[2] >= 3:
                        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
                    elif img.ndim == 2:
                        gray = img
            except Exception:
                gray = None
        self._canvas_gray = gray
        self._canvas_grad = None
        if gray is None:
            self._canvas_padded = None
            self._canvas_size = (0.0, 0.0)
            return
        h, w = gray.shape
        p = self.pad_px
        self._canvas_padded = cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_REPLICATE)
        self._canvas_grad = _edge_map(gray)
        self._canvas_size = (float(w), float(h))
        self.canvas_w_mod4 = int(w) % 4          # 所有者提示：%4==3 时黄点→世界坐标误差放大
        self._init_trimmed_canvas_scale()

    def _init_trimmed_canvas_scale(self) -> None:
        """C-305（SKILL.md Phase 2 §2）：检测 Unity alpha 裁边小地图，启用 `2^mag` 严格换算 + 自动裁边原点恢复。

        背景：Unity 怀旧服贴图经 `img.getbbox()` 去掉了四周透明留白（如 101000000：179×322 → 174×310）。
        若仍用 `width/cw`、`height/ch` 换算，倍率会从 16.0 膨胀到 16.5/16.6，在 5146px 超高图上
        从底到顶线性漂移 100~165px（实测 #60 残差 71px > 60px → 平台识别失效、PLAN 超时中止）。
        只有当 `magnification > 0` 且画布相对 `w_wz/2^mag × h_wz/2^mag` 确实裁掉 ≥3px 时才激活，
        未裁边的 WZ `.img` 画布与合成单测完全沿用原路径。
        """
        self._use_mag_scale = False
        self._mag_scale = 0.0
        self._trim_x = 0.0
        self._trim_y = 0.0
        self._trim_score = 0.0

        meta = self._meta or {}
        cw, ch = self._canvas_size
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        try:
            mag = int(meta.get("magnification", 0) or 0)
        except (TypeError, ValueError):
            mag = 0
        if mag <= 0 or cw <= 0 or ch <= 0 or w_wz <= 0 or h_wz <= 0:
            return
        scale = float(2 ** mag)
        full_w = int(round(w_wz / scale))
        full_h = int(round(h_wz / scale))
        diff_w = full_w - int(round(cw))
        diff_h = full_h - int(round(ch))
        if diff_w < 3 and diff_h < 3:
            return
        if full_w < int(round(cw)) or full_h < int(round(ch)):
            return

        self._use_mag_scale = True
        self._mag_scale = scale

        # 优先级 1：meta / calibration 显式指定裁边原点
        cal_e = self.calibration_entry() if hasattr(self, "calibration") else {}
        tx_exp = cal_e.get("trim_x", meta.get("trimX"))
        ty_exp = cal_e.get("trim_y", meta.get("trimY"))
        if tx_exp is not None and ty_exp is not None:
            try:
                self._trim_x = float(tx_exp)
                self._trim_y = float(ty_exp)
                self._trim_score = 1.0
                return
            except (TypeError, ValueError):
                pass

        # 优先级 2：用本图 footholds + 梯绳按 2^mag 投影到完整画布，与灰度梯度相关求精确 (trim_x, trim_y)
        tx, ty, score = self._estimate_canvas_trim(
            self._canvas_gray, self.graph, full_w, full_h, cx0, cy0, scale
        )
        if score >= 0.25:
            self._trim_x = float(tx)
            self._trim_y = float(ty)
            self._trim_score = float(score)
        else:
            # 兜底：居中对称留白（保底不引入异常偏移）
            self._trim_x = max(0.0, (w_wz / scale - cw) * 0.5)
            self._trim_y = max(0.0, (h_wz / scale - ch) * 0.5)
            self._trim_score = float(score)

    @staticmethod
    def _estimate_canvas_trim(
        canvas_gray: Optional[np.ndarray],
        graph: Any,
        full_w: int,
        full_h: int,
        center_x: float,
        center_y: float,
        scale: float,
    ) -> Tuple[float, float, float]:
        """用地图自身平台线段 + 梯绳按 `2^mag` 投影求 alpha 裁边小地图的 `(trim_x, trim_y)`。"""
        if canvas_gray is None or graph is None or scale <= 0:
            return 0.0, 0.0, 0.0
        ch, cw = int(canvas_gray.shape[0]), int(canvas_gray.shape[1])
        if full_w < cw or full_h < ch or cw < 8 or ch < 8:
            return 0.0, 0.0, 0.0
        try:
            fh_map = np.zeros((full_h, full_w), dtype=np.float32)
            nodes = getattr(graph, "nodes", None) or {}
            drawn = 0
            for node in nodes.values():
                lines = getattr(node, "raw_lines", None) or ()
                if lines:
                    for seg in lines:
                        if isinstance(seg, dict) and "x1" in seg and "y1" in seg and "x2" in seg and "y2" in seg:
                            sx1, sy1, sx2, sy2 = seg["x1"], seg["y1"], seg["x2"], seg["y2"]
                        elif isinstance(seg, (list, tuple)) and len(seg) >= 4:
                            sx1, sy1, sx2, sy2 = seg[0], seg[1], seg[2], seg[3]
                        else:
                            continue
                        x1 = int(round((float(sx1) + center_x) / scale))
                        y1 = int(round((float(sy1) + center_y) / scale))
                        x2 = int(round((float(sx2) + center_x) / scale))
                        y2 = int(round((float(sy2) + center_y) / scale))
                        cv2.line(fh_map, (x1, y1), (x2, y2), 1.0, 1)
                        drawn += 1
                else:
                    x1 = int(round((float(getattr(node, "x_min", 0)) + center_x) / scale))
                    x2 = int(round((float(getattr(node, "x_max", 0)) + center_x) / scale))
                    y0 = int(round((float(getattr(node, "y", 0)) + center_y) / scale))
                    cv2.line(fh_map, (x1, y0), (x2, y0), 1.0, 1)
                    drawn += 1
            _lrs = getattr(graph, "ladder_ropes", None) or ()
            if isinstance(_lrs, dict):
                _lrs = _lrs.values()
            for lr in _lrs:
                lx = int(round((float(getattr(lr, "x", 0)) + center_x) / scale))
                ly1 = int(round((float(getattr(lr, "y1", 0)) + center_y) / scale))
                ly2 = int(round((float(getattr(lr, "y2", 0)) + center_y) / scale))
                cv2.line(fh_map, (lx, ly1), (lx, ly2), 0.7, 1)
            if drawn == 0:
                return 0.0, 0.0, 0.0
            fh_blur = cv2.GaussianBlur(fh_map, (3, 3), 0.8)
            gray_f = canvas_gray.astype(np.float32) / 255.0
            gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
            feat = np.clip(np.maximum(0.0, gy) * 0.7 + np.abs(gx) * 0.2 + gray_f * 0.3, 0.0, 1.0)
            res = cv2.matchTemplate(fh_blur, feat, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            return float(loc[0]), float(loc[1]), float(mx)
        except Exception:
            return 0.0, 0.0, 0.0

    @property
    def canvas_size(self) -> Tuple[float, float]:
        return self._canvas_size

    def invalidate_offset_cache(self) -> None:
        """清掉滚动偏移缓存 → 下一次匹配强制走全局多倍率搜索（慢路径）。"""
        self._last_offset = None
        self._fast_warm = False

    def reset_fast_path(self) -> None:
        """C-289：**彻底重置快路径状态**（丢坐标脱困专用）。

        与 `invalidate_offset_cache()` 的差别：这里连 `_last_scale` 与纵向跳变
        共识链一起清掉。贴边掉出平台时快路径会用"上一帧的倍率 + 偏移 ±20px"
        反复搜同一片（已经没有角色了），必须连倍率一起放开才能让慢路径重新
        给出正确落点（实机 `grind_20261207_125002.log` 的 100% 慢路径/丢坐标）。
        """
        self._last_offset = None
        self._last_scale = None
        self._vy_pending_seq = None
        self._fast_chain = 0
        self._fast_delta_px = None   # C-298：连续命中判据一起作废
        self._fast_warm = False     # C-290：慢路径刚成功 → 首帧即可用放宽阈值
        self._fast_warm = False      # C-290：清缓存后不许沿用放宽阈值
        self.fast_path_resets = int(getattr(self, "fast_path_resets", 0) or 0) + 1

    # ---------- 形态判定 / 按图标定（C-187） ----------
    def calibration_entry(self) -> Dict[str, Any]:
        """当前地图的标定条目（`minimap_calibration[map_id]`，缺省回落 `_default`）。"""
        cal = self.calibration or {}
        if not isinstance(cal, dict):
            return {}
        for key in (str(int(self.map_id or 0)), str(self.map_id or ""), "_default"):
            e = cal.get(key)
            if isinstance(e, dict):
                return e
        return {}

    def resolve_y_offset(self) -> float:
        """按图 Y 偏移（C-202）：标定条目 > 按图字典 > 全局 `minimap_y_offset`。

        为什么需要它（101000000 真机实测 `logs/_tmp_calib_move.log`）：
        WZ 的 `miniMap` 世界范围与 foothold 推出的平台 bounds **不是同一套坐标系**。
        本图 `miniMap.width/height = 2871x5146 / centerX=1283 / centerY=4654`，
        canvas 179x322（比例 16.04 / 15.98，缩放本身没问题），
        但 canvas 覆盖的世界 y 是 `[-4654, 492]`，而平台表的世界 y 是
        `[-4189, 364]` —— **纵向整体错位 465px**。

        实测后果：角色站在底层大平台 `#1`（表面 y=228.6）上，定位器报
        `world_y=-187`，平台判定落在上方 552px 的 `#11`（y=-255）上。
        横向没有这个问题（`x` 的错位只有约 59px，且被 `x_offset` 吸收感很低，
        实测右走 0.8s 世界 dx=+192px，与角色速度完全吻合）。

        所以 y 必须单独标定。标定方法见 `tools/whereami.py --calib-y`。
        """
        entry = self.calibration_entry()
        for src in (entry.get("y_offset"),):
            if src is not None:
                try:
                    return float(src)
                except (TypeError, ValueError):
                    pass
        try:
            v = self._y_offset_by_map.get(str(int(self.map_id or 0)))
            if v is not None:
                return float(v)
        except (TypeError, ValueError):
            pass
        try:
            return float(self.y_offset or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def resolve_x_offset(self) -> float:
        """按图 X 偏移：标定条目 > 按图字典 > 全局 `minimap_x_offset`。"""
        entry = self.calibration_entry()
        for src in (entry.get("x_offset"),):
            if src is not None:
                try:
                    return float(src)
                except (TypeError, ValueError):
                    pass
        try:
            v = self._x_offset_by_map.get(str(int(self.map_id or 0)))
            if v is not None:
                return float(v)
        except (TypeError, ValueError):
            pass
        try:
            return float(self.x_offset or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def configure_from_config(self, cfg: Optional[Dict[str, Any]],
                              map_id: Optional[int] = None) -> None:
        """从 `config.json` 读取按图标定（`minimap_calibration` / 按图 `minimap_x_offset`）。

        兼容三种写法：
          - `minimap_x_offset: 0.0`（旧版全局标量）；
          - `minimap_x_offset: {"104040000": -360.2}`（按图字典）；
          - `minimap_calibration: {"104040000": {"mode": "full_thumb", "x_offset": -360.2}}`
            （**推荐**：还能显式指定形态，跳过尺寸自动判定）。
        必须在 `locator.x_offset = ...` 之后调用：它会把全局值当兜底保留。
        """
        cfg = cfg or {}
        if map_id is not None:
            self.map_id = int(map_id)
        xo = cfg.get("minimap_x_offset", 0.0)
        if isinstance(xo, dict):
            self._x_offset_by_map = {str(k): float(v) for k, v in xo.items()
                                     if v is not None}
        else:
            try:
                self.x_offset = float(xo or 0.0)
            except (TypeError, ValueError):
                self.x_offset = 0.0
        yo = cfg.get("minimap_y_offset", 0.0)
        if isinstance(yo, dict):
            self._y_offset_by_map = {str(k): float(v) for k, v in yo.items()
                                     if v is not None}
        else:
            try:
                self.y_offset = float(yo or 0.0)
            except (TypeError, ValueError):
                self.y_offset = 0.0
        cal = cfg.get("minimap_calibration")
        # 配置即真相：没写 `minimap_calibration` 就视为"本图没有按图标定"，
        # 否则上一张图的 offset 会跟着新 cfg 一起活下去（切换 / 重配置时很危险）。
        self.calibration = dict(cal) if isinstance(cal, dict) else {}
        tol = cfg.get("minimap_thumb_size_tol_px")
        if tol is not None:
            try:
                self.size_tol_px = max(0, int(tol))
            except (TypeError, ValueError):
                pass
        entry = self.calibration_entry()
        mode = str(entry.get("mode") or "").strip().lower()
        self._forced_mode = mode if mode in (MODE_FULL_THUMB, MODE_SCROLLED) else ""
        self.x_offset = self.resolve_x_offset()
        self.y_offset = self.resolve_y_offset()
        self._mode_key = None            # 标定变了 → 下次重新判定

    # ---------- C-203：静态 NPC 黄点排斥 ----------
    def set_static_npcs(self, npcs: Optional[Any],
                        radius: Optional[float] = None) -> int:
        """登记地图 `life` 里的 NPC 世界坐标，返回登记数量。

        接受 `[{"x":..,"y":..}, ...]`、`[(x, y), ...]` 两种形式（离线 JSON 与
        `WzMapReader` 都产第一种；单测里为省事常用第二种）。坐标会被立刻换算成
        canvas 像素并缓存 —— 换算只依赖 `miniMap` 元数据，与观测框无关。
        """
        pts: List[Tuple[float, float]] = []
        for item in (npcs or []):
            try:
                if isinstance(item, dict):
                    x, y = item.get("x"), item.get("y")
                else:
                    x, y = item[0], item[1]
                if x is None or y is None:
                    continue
                pts.append((float(x), float(y)))
            except (TypeError, IndexError, ValueError, KeyError):
                continue
        self.npc_world_pts = pts
        if radius is not None:
            try:
                self.npc_exclude_radius = max(0.0, float(radius))
            except (TypeError, ValueError):
                pass
        self._npc_canvas_pts = [c for c in (self._world_to_canvas(x, y) for x, y in pts)
                                if c is not None]
        self.npc_proj_miss = 0
        return len(self._npc_canvas_pts)

    def _world_to_canvas(self, wx: float, wy: float) -> Optional[Tuple[float, float]]:
        """世界坐标 → canvas 像素（`_canvas_to_world` 的逆变换）。"""
        meta = self._meta or {}
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cw, ch = self._canvas_size
        if w_wz <= 0 or h_wz <= 0 or cw <= 0 or ch <= 0:
            return None
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        try:
            x_off = self.resolve_x_offset()
            y_off = self.resolve_y_offset()
        except Exception:
            x_off = y_off = 0.0
        return ((float(wx) + cx0 + x_off) * cw / w_wz,
                (float(wy) + cy0 + y_off) * ch / h_wz)

    def npc_exclude_points(self, inner_box: Optional[Tuple[int, int, int, int]] = None
                           ) -> List[Tuple[float, float]]:
        """把静态 NPC 投影成**当前观测框坐标系**下的像素点（供 `find_player_dot`）。

        - `full_thumb`：inner 就是整张 canvas，线性缩放即可（`bw/cw, bh/ch`）；
        - `scrolled`：inner 是 canvas 的滚动视口。滑动匹配的返回值满足
          `inner = canvas*scale - offset`（见 `locate_scrolled` 的 `_world()` 与
          `offset=(sx-pad, sy-pad)`），所以用上一次的 `_last_scale/_last_offset`
          反投影；**没有 offset 时返回空表**（首帧、尚未定位），宁可少排斥一次，
          也不要拿错误的投影把真实玩家点排掉。
        """
        if not self._npc_canvas_pts or inner_box is None:
            return []
        try:
            bw, bh = int(inner_box[2]), int(inner_box[3])
        except (TypeError, IndexError, ValueError):
            return []
        cw, ch = self._canvas_size
        if cw <= 0 or ch <= 0 or bw <= 0 or bh <= 0:
            return []
        mode = self.classify(inner_box)
        if mode == MODE_FULL_THUMB:
            sx, sy = bw / float(cw), bh / float(ch)
            return [(x * sx, y * sy) for x, y in self._npc_canvas_pts]
        if mode == MODE_SCROLLED:
            off = self._last_offset
            sc = float(self._last_scale or 1.0)
            if off is None or sc <= 0:
                self.npc_proj_miss += 1
                return []
            ox, oy = float(off[0]), float(off[1])
            out: List[Tuple[float, float]] = []
            for x, y in self._npc_canvas_pts:
                ix, iy = x * sc - ox, y * sc - oy
                # 视口外的不返回（否则会白占排斥预算，也和"看不见的黄点"语义不符）
                if -2.0 <= ix <= bw + 2.0 and -2.0 <= iy <= bh + 2.0:
                    out.append((ix, iy))
            return out
        return []

    def classify(self, inner_box: Optional[Tuple[int, int, int, int]]) -> str:
        """按 `inner_box` 与 WZ canvas 的尺寸关系判定小地图形态。

        判定规则（D-135 决定 2）：
          `|bw-cw| <= tol 且 |bh-ch| <= tol` ⇒ `full_thumb`（整图缩略图）；
          否则若 canvas 有效 ⇒ `scrolled`（滚动视口，才允许滑窗匹配）；
          canvas 缺失/尺寸为 0 ⇒ `unknown`（保持旧行为）。
        结果缓存在 `self.minimap_mode`，同时累计 `mode_counts` 供日志统计。
        """
        if not inner_box:
            return MODE_UNKNOWN
        try:
            bw, bh = int(inner_box[2]), int(inner_box[3])
        except (TypeError, IndexError, ValueError):
            return MODE_UNKNOWN
        cw, ch = self._canvas_size
        if self._forced_mode:
            mode = self._forced_mode
            # 安全阀：强制值与实际尺寸严重矛盾（小地图面板被误检成小框等）时以几何为准，
            # 否则会拿一个"整图"公式去算局部窗口，X 会整体偏掉。
            if (mode == MODE_FULL_THUMB and cw > 0 and ch > 0
                    and (abs(bw - cw) > max(self.size_tol_px, int(cw * 0.2))
                         or abs(bh - ch) > max(self.size_tol_px, int(ch * 0.2)))):
                mode = MODE_SCROLLED
        elif cw <= 0 or ch <= 0 or bw <= 0 or bh <= 0:
            mode = MODE_UNKNOWN
        elif (abs(bw - cw) <= self.size_tol_px
              and abs(bh - ch) <= self.size_tol_px):
            mode = MODE_FULL_THUMB
        else:
            mode = MODE_SCROLLED
        if self.minimap_mode and mode != self.minimap_mode:
            self.mode_changes += 1
        self.minimap_mode = mode
        self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1
        self._mode_key = (bw, bh)
        return mode

    def _thumb_world(self, inner_box, dot_xy) -> Optional[Tuple[float, float]]:
        """整图缩略图：内框坐标 → 世界坐标（纯线性，无模板匹配）。

        分母用**观测框**尺寸而不是 canvas：缩略图模式下两者相等（±tol），
        但万一差 1~2px，以游戏实际绘制出来的框为准更准（与
        `world_from_dot_clamped()` 同一口径）。
        """
        if not inner_box or dot_xy is None:
            return None
        try:
            _bx, _by, bw, bh = [int(v) for v in inner_box]
        except (TypeError, ValueError):
            return None
        meta = self._meta or {}
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        if bw <= 0 or bh <= 0 or w_wz <= 0 or h_wz <= 0:
            return None
        wx = float(dot_xy[0]) * (w_wz / float(bw)) - cx0 - self.resolve_x_offset()
        wy = (float(dot_xy[1]) * (h_wz / float(bh)) - cy0
              - self.resolve_y_offset())
        return wx, wy

    def locate_thumb(self, inner_box, dot_xy) -> Optional[LocateResult]:
        """整图缩略图的定位入口（不碰 `_last_offset`，也不进慢路径）。"""
        wxy = self._thumb_world(inner_box, dot_xy)
        if wxy is None:
            return None
        wx, wy = wxy
        pid, residual = self._resolve_platform(wx, wy,
                                               prefer_pid=getattr(self, "_last_pid", None))
        self._last_pid = pid if pid is not None else getattr(self, "_last_pid", None)
        self.thumb_hits += 1
        self.minimap_mode = MODE_FULL_THUMB
        return LocateResult(matched=True, world_x=wx, world_y=wy, platform_id=pid,
                            score=1.0, offset=(0.0, 0.0), inner_box=inner_box,
                            residual_px=residual, degraded_reason="",
                            mode=MODE_FULL_THUMB)

    # ---------- 主入口 ----------
    def locate_from_dot(self, frame_bgr: np.ndarray,
                        inner_box: Tuple[int, int, int, int],
                        dot_xy: Tuple[float, float]) -> Optional[LocateResult]:
        """给定内框与黄点（内框坐标），直接换算世界坐标。

        用于自研黄点提取器（`player_dot.find_player_dot`）绕过参考包严格的
        饱和度门槛时；其余逻辑与 `locate()` 完全一致。
        """
        class _Shim:
            is_detected = True
            subpixel_pos = None
            pixel_pos = None

        shim = _Shim()
        shim.inner_box = inner_box
        shim.subpixel_pos = (float(dot_xy[0]), float(dot_xy[1]))
        return self.locate(frame_bgr, shim)

    def world_from_dot_clamped(self, inner_box, dot_xy, confidence: float = 0.35):
        """**边缘兜底**：角色贴地图边缘时黄点会被夹在画布边界（或被裁掉一部分），
        此时常规匹配/滚动匹配都可能失败。这里直接把点夹进画布范围，用 canvas 比例换算，
        返回"低置信但可用"的世界坐标，避免整条链路因为 world=None 停摆。
        """
        if not inner_box or dot_xy is None:
            return None
        bx, by, bw, bh = inner_box
        meta = getattr(self, "_meta", {}) or {}
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        cw, ch = getattr(self, "_canvas_size", (0.0, 0.0))
        if w_wz <= 0 or h_wz <= 0 or cw <= 0 or ch <= 0:
            return None
        x = max(0.0, min(float(bw) - 1.0, float(dot_xy[0])))
        y = max(0.0, min(float(bh) - 1.0, float(dot_xy[1])))
        wx = x * (w_wz / float(bw)) - cx0 - self.resolve_x_offset()
        wy = y * (h_wz / float(bh)) - cy0 - self.resolve_y_offset()
        return LocateResult(matched=bool(confidence >= 0.3), world_x=wx, world_y=wy,
                            platform_id=None, score=float(confidence),
                            offset=(0.0, 0.0), inner_box=inner_box, residual_px=None,
                            degraded_reason="edge_clamped", mode=self.minimap_mode)

    def locate_scrolled(self, frame_bgr, inner_box, dot_xy=None, min_score=None,
                        hint_world_x=None, hint_px=450.0,
                        hint_world_y=None, hint_y_px=HINT_Y_PX_DEFAULT,
                        prefer_pid=None):
        """**滚动视口匹配**：游戏内小地图只显示地图局部（实测 116×130），
        与整图 canvas（144×114）长宽比不同，统一缩放匹配必然低分。

        做法：按"观测高 / canvas 高"缩放 canvas，再沿 x 滑动做模板匹配；
        命中后用 `(slide_x + dot_x)/scale` 换算到 canvas 像素，再转世界坐标。

        C-166 增强（解决"重复纹理 → 全局匹配落回同一歧义点，永远接管不了"）：

        1. **灰度 + 梯度双路融合**：`res = max(res_gray, 0.62*res_gray + 0.38*res_edge)`。
           纯色大块区域灰度相关会在多处逼近 1.0，梯度幅值只对真实边缘响应，
           融合后真实位置的分数会相对歧义位置抬起来；取 max 是保守做法 ——
           梯度这一路只能加分、不能把原本有效的灰度匹配压低。
        2. **多峰值候选**：每个倍率取前 4 个峰（NMS 去重），不再只信一个 minMaxLoc。
        3. **hint_world_x 先验**：若给了上一位姿，优先在 ±`hint_px` 世界像素内的
           候选里挑（分数允许比全局最佳低 0.03）；超出该范围的"最佳"多半是
           重复纹理的另一个拷贝。**约束失败时自动回退全局最佳**，不会因为先验
           过期而定位不到（角色真被传送走时靠这条兜底）。
        4. **平台合理性复排**：分数与最佳差 ≤0.06 的候选里，优先落在平台
           站立面上的（`_resolve_platform` 残差 ≤60px）。这一条专门治"周期纹理"：
           几个候选分数一样时，只有真实位置脚下有平台。
        5. 结果带 `margin`（选中峰比其它峰的分数优势）供上层做安全门控。

        C-189（超高纵向滚动图，如魔法密林）：

        6. **缩放后的 canvas 也做 `BORDER_REPLICATE` 填充**（与 `_scaled_padded()`
           同口径的 `pad_px`）：角色贴地图最上/最下时视口会滚出 canvas 边界
           （`sy < 0` 或 `sy + bh > th`），不填充就永远匹配不到那个位置
           （表现为低分或候选被跳过）。算坐标时减回 `pad_px`，返回值 `offset`
           仍是"未填充的缩放画布坐标"，上层回灌 `_last_offset` 不受影响。
        7. **纵向先验与区分度同时看 Y**：纵向滚动图各层 X 常常几乎一样，只比
           `hint_world_x` / `SAME_PLACE_PX` 无法区分上下层，margin 会虚高。
           新增 `hint_world_y` / `hint_y_px` 与 `same_place_y_px`。
        8. **平台复排带 `prefer_pid` 滞回**：先按残差、再按"是否保持当前平台"排序，
           避免接管瞬间在相邻楼层之间来回翻层。
        """
        if frame_bgr is None or inner_box is None:
            return None
        # C-187：整图缩略图（inner == canvas）走滑窗匹配毫无意义 —— 观测量与画布等大，
        # 可滑动范围 ≈0，分数被"边缘一致性"压到 0.57 一带，选中峰位置噪声会把
        # world_x 推出几百像素。这里直接拒绝，让上层继续用 `locate()` 的线性结果
        # （`world_from_dot_clamped()` 同公式），不再烧 20~40ms 的慢匹配。
        if self.classify(inner_box) == MODE_FULL_THUMB:
            self.scrolled_skipped += 1
            return None
        bx, by, bw, bh = inner_box
        obs = frame_bgr[by:by + bh, bx:bx + bw]
        if obs.size == 0:
            return None
        obs_gray = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY) if obs.ndim == 3 else obs
        canvas = getattr(self, "_canvas_gray", None)
        if canvas is None:
            return None
        ch, cw = canvas.shape[:2]
        if ch <= 0 or cw <= 0:
            return None
        meta = getattr(self, "_meta", {}) or {}
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        cx0 = float(meta.get("centerX", 0) or 0)
        cy0 = float(meta.get("centerY", 0) or 0)
        x_off = self.resolve_x_offset()
        y_off = self.resolve_y_offset()

        # 黄点要在匹配前取到：hint / 平台复排都要用它反推候选的世界坐标
        dot = dot_xy
        if dot is None:
            try:
                from src.vision.player_dot import find_player_dot
                dot = find_player_dot(obs)
            except Exception:
                dot = None
        if dot is None:
            dot = (bw / 2.0, bh / 2.0)
        dot_x = float(dot[0])

        # ---- 逐倍率匹配，收集多峰值候选 ----
        # C-174：定标轴取"更紧的那一边"。
        # 原来固定按高度定标（base = bh/ch），只在"canvas 比观测框宽"的横版小地图
        # 成立（本图 144×114 vs 观测 116×130）。105040304 的 canvas 是 83×177 的
        # 竖版，按高度缩放后宽只有 61px < 116px，**所有倍率都被 `if tw < bw` 跳过**
        # → cands 为空 → 静默返回 None（冻结后永远接管不了）。
        # 改成 max(...)：竖版自动转成"按宽度定标 + 纵向滑动"。世界坐标换算与
        # 缩放比无关（sc 只是统一比例），所以公式不用动。
        # 末尾 ×1.005 是舍入余量：否则 k=1.0 时 half_up(116.0)=116 刚好卡在边界，
        # 某个方向上差 1px 就会把主倍率也 skip 掉。
        base = max(bh / float(ch), bw / float(cw)) * 1.005
        self._scrolled_axis = "y" if (bw / float(cw)) > (bh / float(ch)) else "x"
        # C-189：缩放后画布也补一圈 `pad_px`（BORDER_REPLICATE）。超高地图上角色贴
        # 最上/最下时视口会滚出 canvas 边界，不填充的话那个位置根本不在搜索域里，
        # 表现就是"贴边低分 / 匹配不到"。填充后搜索域多出 2×pad，算坐标时再减回。
        pad = max(0, int(getattr(self, "pad_px", 0)))
        self._scrolled_pad_px = pad
        cands: List[Tuple[float, float, int, int, float]] = []   # score, scale, sx, sy, s_gray
        nms = max(10, int(bw * 0.10))     # 周期纹理的拷贝间距可能只有 ~40px，NMS 必须小；
                                          # 同峰肩峰由 margin 的 SAME_PLACE_PX 过滤掉
        edge = getattr(self, "_canvas_grad", None)
        obs_edge = _edge_map(obs_gray) if edge is not None else None
        for k in (1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15):
            sc = base * k
            tw, th = half_up(cw * sc), half_up(ch * sc)
            if tw + 2 * pad < bw or th + 2 * pad < bh:
                continue
            interp = cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR
            big = cv2.resize(canvas, (tw, th), interpolation=interp)
            if pad:
                big = cv2.copyMakeBorder(big, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            res_g = cv2.matchTemplate(big, obs_gray, cv2.TM_CCOEFF_NORMED)
            fused = res_g
            if edge is not None and obs_edge is not None:
                big_e = cv2.resize(edge, (tw, th), interpolation=interp)
                if pad:
                    big_e = cv2.copyMakeBorder(big_e, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
                if obs_edge.shape[0] <= big_e.shape[0] and obs_edge.shape[1] <= big_e.shape[1]:
                    res_e = cv2.matchTemplate(big_e, obs_edge, cv2.TM_CCOEFF_NORMED)
                    if res_e.shape == res_g.shape:
                        fused = np.maximum(res_g, 0.62 * res_g + 0.38 * res_e)
            # C-189：取 6 个峰（原 4 个）。加了边缘填充后，同一列会出现
            # "y=0 / y=±pad"几个高分孪生峰（纵向重复纹理 + 复制边框），
            # 4 个名额会被它们吃掉，真正的另一个拷贝反而进不了候选，
            # hint 就永远挑不到正确位置（test_scrolled_match 回灌用例暴露）。
            for s, (lx, ly) in _top_peaks(fused, 0.30, nms, 6):
                sg = float(res_g[ly, lx]) if (0 <= ly < res_g.shape[0]
                                              and 0 <= lx < res_g.shape[1]) else float(s)
                cands.append((float(s), float(sc), int(lx), int(ly), sg))
        if not cands:
            # 所有倍率都放不下（canvas 比观测框小/比例极端）→ 明确降级，不再静默 None
            self._scrolled_empty = getattr(self, "_scrolled_empty", 0) + 1
            return None
        cands.sort(key=lambda c: -c[0])
        best = cands[0][0]

        def _world(c):
            """候选峰 → 世界坐标（`lx/ly` 是填充后坐标，先减回 pad 才是画布左上角）。"""
            _s, _sc, _lx, _ly, _sg = c
            return (((_lx - pad) + dot_x) / _sc) * (w_wz / cw) - cx0 - x_off, \
                   (((_ly - pad) + float(dot[1])) / _sc) * (h_wz / ch) - cy0 - y_off

        # ---- ① hint 先验：在合理位移范围内挑"分数不掉队"的候选 ----
        # C-189：X/Y 联合判定。先用两轴同时约束；约束不到再退回单轴（先 X 后 Y），
        # 保证"先验过期/角色被传送"时不会因为多一个条件就完全失效。
        chosen = cands[0]
        hint_used = False
        hint_axes = ""
        hx = None if hint_world_x is None else float(hint_world_x)
        hy = None if hint_world_y is None else float(hint_world_y)
        if hx is not None or hy is not None:
            def _pick(use_x: bool, use_y: bool):
                best_c = None
                for c in cands:
                    if c[0] < best - 0.03:
                        continue
                    wx_h, wy_h = _world(c)
                    if use_x and abs(wx_h - hx) > float(hint_px):
                        continue
                    if use_y and abs(wy_h - hy) > float(hint_y_px):
                        continue
                    if best_c is None or c[0] > best_c[0]:
                        best_c = c
                return best_c

            pick = None
            if hx is not None and hy is not None:
                pick, hint_axes = _pick(True, True), "xy"
            if pick is None and hx is not None:
                pick, hint_axes = _pick(True, False), "x"
            if pick is None and hy is not None:
                pick, hint_axes = _pick(False, True), "y"
            if pick is not None:
                chosen = pick
                hint_used = True
            else:
                hint_axes = ""

        # ---- ② 平台合理性复排：分数并列时，只有真位置脚下有平台 ----
        # C-189：不再"第一个合格的就 break"，而是按 (是否当前平台, 残差, 分数) 排序。
        # 超高地图上相邻楼层残差都小，取第一个会造成接管瞬间翻层。
        if not hint_used and w_wz > 0:
            near = [c for c in cands if c[0] >= best - 0.06]
            pick = None
            pick_key = None
            for c in near:
                try:
                    wx_c, wy_c = _world(c)
                    pid, resid = self._resolve_platform(wx_c, wy_c, prefer_pid=prefer_pid)
                except Exception:
                    continue
                if pid is None or resid is None or resid > PLATFORM_ACCEPT_PX:
                    continue
                key = (0 if (prefer_pid is not None and int(pid) == int(prefer_pid)) else 1,
                       float(resid), -float(c[0]))
                if pick_key is None or key < pick_key:
                    pick_key, pick = key, c
            if pick is not None:
                chosen = pick

        score, sc, sx, sy, s_gray = chosen
        thr = float(min_score if min_score is not None else getattr(self, "min_score", 0.55))
        wx, wy = _world(chosen)

        # ---- ③ 区分度：选中的峰比"另一个真实位置"高多少 ----
        # 相距 ≤ SAME_PLACE_PX 且在 Y 上也 ≤ same_place_y_px 的算同位置的"肩峰"，
        # 不算歧义；没有其它候选时 margin = 自身分数（最干净的情形），有等价拷贝时 ≈0。
        same_y = float(getattr(self, "same_place_y_px", SAME_PLACE_Y_PX))
        margin = float(score)
        for c in cands:
            if c is chosen:
                continue
            try:
                wx_c, wy_c = _world(c)
            except Exception:
                continue
            if abs(wx_c - wx) > SAME_PLACE_PX or abs(wy_c - wy) > same_y:
                margin = min(margin, float(score - c[0]))
        margin = max(0.0, float(margin))

        ok = score >= thr
        # C-189：顺手把平台判出来（带滞回）。以前恒为 None，调用方拿到结果还得再问一次；
        # 现在 `_adopt_scrolled()` 可以直接用它做"横向/纵向"两套合并。
        pid = None
        resid = None
        try:
            pid, resid = self._resolve_platform(wx, wy, prefer_pid=prefer_pid)
        except Exception:
            pid, resid = None, None
        if pid is not None:
            self._last_pid = int(pid)
        # offset 给的是"缩放后 canvas 坐标系里的左上角"（与 `_match_offset()` 同一口径，
        # 已扣掉填充量），上层可以直接回灌成 `_last_offset` + `_last_scale`，
        # 让快路径从正确位置继续，不必每次冻结都重新走全局搜索。
        return LocateResult(matched=ok, world_x=wx, world_y=wy, platform_id=pid,
                            score=float(score), offset=(float(sx - pad), float(sy - pad)),
                            inner_box=inner_box, residual_px=resid,
                            degraded_reason="" if ok else f"scroll score {score:.2f}",
                            margin=margin, hint_used=hint_used, hint_axes=hint_axes,
                            scale=float(sc))

    def locate(self, frame_bgr: np.ndarray, tracker_result: Any) -> Optional[LocateResult]:
        if frame_bgr is None or tracker_result is None:
            return None
        if not getattr(tracker_result, "is_detected", False):
            return None
        inner_box = getattr(tracker_result, "inner_box", None)
        if not inner_box:
            return None
        bx, by, bw, bh = inner_box
        if bw <= 4 or bh <= 4:
            return None
        if by + bh > frame_bgr.shape[0] or bx + bw > frame_bgr.shape[1]:
            return None

        dot = getattr(tracker_result, "subpixel_pos", None)
        _int_fallback = False
        if dot is None:
            # 退化路径：只有整数像素时也接受，但精度会掉一半（记录在 reason 里）
            dot = getattr(tracker_result, "pixel_pos", None)
            if dot is None:
                return None
            dot = (float(dot[0]), float(dot[1]))
            # C-213：整数索引是"格"不是"点" → 需要 +0.5 补到像素中心
            _int_fallback = True
        lx, ly = float(dot[0]), float(dot[1])

        # C-187：先判形态再选算法。整图缩略图（如 104040000 的 144×114）直接线性换算，
        # **不跑** `_match_offset()` —— 那里在观测量==画布时只有 0 个可滑动位置，
        # 分数长期 0.57（阈值 0.55 勉强过），X 会被偏移量带成负数（真机 -192）。
        if self.classify(inner_box) == MODE_FULL_THUMB:
            _r = self.locate_thumb(inner_box, dot)
            if _r is not None:
                return _r

        offset, score, reason = self._match_offset(frame_bgr, bx, by, bw, bh)
        if offset is None:
            return None
        matched = score >= self.min_score
        if not matched:
            if self._last_offset is None:
                return LocateResult(False, 0.0, 0.0, None, score, (0.0, 0.0), inner_box, None,
                                    reason or "match_low_score_no_prior",
                                    mode=self.minimap_mode)
            offset = self._last_offset
            reason = reason or "match_low_score_prior_used"
        else:
            self._last_offset = offset

        s = float(getattr(self, "_last_scale_used", 1.0))
        wx, wy = self._canvas_to_world((offset[0] + lx) / s, (offset[1] + ly) / s,
                                       half_px=_int_fallback)
        # C-168：带上上一帧平台做滞回。重叠平台（#6/#7 层距 64px、阈值 60px）上，
        # y 抖 5px 就会在"判 None ↔ 判 #7"之间来回，围栏跟着抖。
        pid, residual = self._resolve_platform(wx, wy,
                                              prefer_pid=getattr(self, "_last_pid", None))
        self._last_pid = pid if pid is not None else getattr(self, "_last_pid", None)
        # C-208：低分 + prior 时若落点几何自洽 → 低置信放行。
        # 真机 07:48（魔法密林）：视口与 canvas 参考图的渲染差异让匹配分长期
        # 0.532（阈值 0.55），matched=False → 世界坐标 None → 控制端 RECOVER
        # 不发键 → 角色不动 → 画面不变 → 分数永远 0.532，闭环死锁 80s+。
        # 其实 prior offset 换算出的 (wx,wy) 能解析出残差 ≤ accept(60px) 的
        # 平台（#11，与真机位置吻合），说明 offset 与黄点几何自洽 —— 此时放行
        # 为低置信匹配（degraded_reason 留痕），比整条链路停摆好。误匹配由
        # 上层看门狗兜底（世界坐标连续相同 → 强制重匹配；锚动点不动 → 重置缓存）。
        if (not matched) and pid is not None and residual is not None \
                and float(residual) <= 60.0:
            matched = True
            reason = reason or "match_low_score_prior_used"
        # C-298：**scrolled 图的低分断档治理**（`SKILL.md` Phase 2 / Phase 3）。
        # 101000000 上角色挂在绳中间时 `pid=None`（离所有站立面都远）→ 上面那条
        # "残差 ≤60 才放行"永远不成立，而匹配分只有 0.48~0.54（视口与 canvas
        # 渲染差异 + 周期纹理）→ `matched=False` → `world_fn()` 连续十几秒 None
        # → PathFSM `PLAN 等待世界坐标` 到超时中止（实机 `grind_20261207_204106.log`
        # 20:42:23~28 正是这条）。此时若**先验 offset 有效 + 本帧黄点正常**，
        # 放行为低置信匹配（`degraded_reason=scrolled_low_score_prior`）比让整条
        # 链路停摆好：误匹配有 `LocateFreezeWatchdog`（世界坐标连续相同 / 锚动点不动）
        # 与上层 `reset_fast_path()` 兜底。
        if (not matched) and self._scrolled_low_score_ok(score):
            matched = True
            reason = "scrolled_low_score_prior"
        return LocateResult(matched, wx, wy, pid, score, offset, inner_box, residual, reason,
                            mode=self.minimap_mode)

    def _scrolled_low_score_ok(self, score: float) -> bool:
        """C-298：scrolled 图"低分但先验有效"是否可放行（返回 True 即 matched）。

        两道互斥判据（任一成立）：
          ① **先验带内**：`scrolled_low_score_min(0.46) <= score < min_score(0.55)`
             且 `_last_offset` 有效 —— 这是贴边/挂绳时最常见的区间；
          ② **连续命中且几乎没动**：`_fast_chain >= 2` 且上次快路径偏移差
             `max(|dx|,|dy|) <= 4px`（同一位置连续两帧算同一点，量化噪声内），
             且 `score >= scrolled_low_score_min`。
        两个条件都要求分数不低于 0.46：再低就更像"锁错位置"而不是"渲染差异"。
        放行次数单独计数，供遥测核对低分放行是否泛滥。
        """
        if str(getattr(self, "minimap_mode", "")) != MODE_SCROLLED:
            return False
        if getattr(self, "_last_offset", None) is None:
            return False
        try:
            s = float(score)
            low = float(getattr(self, "scrolled_low_score_min", 0.46))
            hi = float(self.min_score)
        except (TypeError, ValueError):
            return False
        ok = False
        if low <= s < hi:
            ok = True
        else:
            delta = getattr(self, "_fast_delta_px", None)
            if (int(getattr(self, "_fast_chain", 0) or 0) >= 2
                    and delta is not None and s >= low):
                try:
                    ok = max(float(delta[0]), float(delta[1])) <= 4.0
                except (TypeError, ValueError, IndexError):
                    ok = False
        if ok:
            self.scrolled_prior_passes = int(
                getattr(self, "scrolled_prior_passes", 0) or 0) + 1
        return bool(ok)

    # ---------- Kalman 平滑 / 爬绳吸附（C-179） ----------
    def filter_world_x(self, loc: Optional[LocateResult], now: Optional[float] = None,
                       dir_cmd: int = 0, climbing: bool = False,
                       rope_x: Optional[float] = None) -> Optional[LocateResult]:
        """对定位结果做 1D 输入感知 Kalman 平滑 / 短时外推 / 爬绳吸附（原地修改）。

        - `matched=True`：正常融合；>300px 的跳变按"传送/滚动接管"直接吸附；
        - `matched=False`：**不再原样返回上一帧**（上层会以为人没动），
          按 `dir_cmd` 速度先验外推 `max_extrap_sec` 内的位移，并在
          `degraded_reason` 里标 `kf_extrap` 供上层降级判定；
        - `climbing=True` 且给了 `rope_x`：横向误差 ≤ `rope_snap_px` 时把
          world_x 吸附到绳位（爬绳时横向不该有几百像素的抖动）。

        只改 `world_x`，`world_y` / `platform_id` 保持定位器原始结论 ——
        平台判定完全依赖 y，Kalman 不该插手（D-126）。
        """
        if loc is None or self._kf is None:
            return loc
        now = time.perf_counter() if now is None else float(now)
        matched = bool(getattr(loc, "matched", False))
        meas = float(loc.world_x) if matched else None
        if self.nav is not None:
            ns = self.nav.update_macro(
                now,
                meas,
                float(getattr(loc, "world_y", 0.0) or 0.0),
                matched=matched,
                dir_cmd=int(dir_cmd or 0),
            )
            x = ns.world_x if ns is not None else None
        else:
            x = self._kf.step(now, meas, int(dir_cmd or 0))
        if x is None:
            return loc
        loc.world_x = float(x)
        loc.kf_state = self._kf.last_state
        if meas is None and self._kf.last_state == "extrap":
            self.kf_extrap += 1
            r = loc.degraded_reason or ""
            if "kf_extrap" not in r:
                loc.degraded_reason = (r + ";kf_extrap") if r else "kf_extrap"
        # ---- 爬绳吸附：横向误差小就钉在绳位上 ----
        if climbing and rope_x is not None and int(dir_cmd or 0) == 0:
            try:
                rx = float(rope_x)
            except (TypeError, ValueError):
                rx = None
            if rx is not None:
                base_x = float(meas if meas is not None else loc.world_x)
                if abs(base_x - rx) <= self.rope_snap_px:
                    loc.world_x = self._kf.snap_to(rx)
                    if self.nav is not None:
                        self.nav.macro_wx = loc.world_x
                    loc.kf_state = "snap"
                    self.kf_snaps += 1
        return loc

    def update_micro_nav(
        self,
        now: float,
        *,
        anchor_x: Optional[float],
        anchor_score: float = 1.0,
        cam_dx_screen: Optional[float] = None,
        frame_w: Optional[float] = None,
        world_y: Optional[float] = None,
        dir_cmd: int = 0,
    ) -> Optional[NavState]:
        """C-364：视觉线程高频（60Hz）融入主屏补偿位移，抹平 16px 小地图台阶。"""
        if self.nav is None:
            return None
        return self.nav.update_micro(
            now,
            anchor_x=anchor_x,
            anchor_score=anchor_score,
            cam_dx_screen=cam_dx_screen,
            frame_w=frame_w,
            world_y=world_y,
            dir_cmd=dir_cmd,
        )

    def nav_state(self, now: Optional[float] = None) -> Optional[NavState]:
        """返回最新统一导航状态 `(world_x, vx, confidence, regime)`。"""
        if self.nav is None:
            return None
        return self.nav.state(now)

    def extrapolate_x(self, now: float, dir_cmd: int = 0) -> Optional[float]:
        """只做外推（黄点整帧丢失、没有 LocateResult 时用），返回世界 X 或 None。"""
        if self._kf is None:
            return None
        return self._kf.extrapolate(float(now), int(dir_cmd or 0))

    def apply_tap_impulse(self, dx_px: float) -> Optional[float]:
        """C-285：KVM 横向点按的子帧位移**原子**并入 Kalman 状态。"""
        if self._kf is None:
            return None
        return self._kf.apply_tap_impulse(dx_px)

    def kf_reset(self) -> None:
        """切图/回城/世界坐标重置时清滤波状态（避免用旧速度外推）。"""
        if self.nav is not None:
            self.nav.reset()
        elif self._kf is not None:
            self._kf.reset()

    # ---------- 匹配 ----------
    def _scaled_padded(self, scale: float) -> Optional[np.ndarray]:
        if self._canvas_gray is None:
            return None
        key = round(float(scale), 3)
        cached = self._scale_cache.get(key)
        if cached is not None:
            return cached
        h, w = self._canvas_gray.shape
        if abs(scale - 1.0) < 1e-3:
            base = self._canvas_gray
        else:
            base = cv2.resize(self._canvas_gray, (max(8, int(math.floor(w * scale + 0.5))),
                                                  max(8, int(math.floor(h * scale + 0.5)))),
                              interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        p = self.pad_px
        padded = cv2.copyMakeBorder(base, p, p, p, p, cv2.BORDER_REPLICATE)
        self._scale_cache[key] = padded
        return padded

    MATCH_WINDOW = 20          # 快路径搜索半径（px，画布尺度）
    VY_JUMP_MAX = 3.0          # C-228：单帧纵向 offset 跳变上限（≈48 世界像素）
    VY_JUMP_TOL = 2.0          # C-228：连续帧一致容差
    VY_JUMP_CONFIRM = 3        # C-285：跳变采纳的连续共识帧数（SKILL Phase 2）
    fast_min_score = 0.62      # 快路径命中阈值，低于它就退回全局搜索
    # C-289：**scrolled 地图的快路径阈值**。0.62 在 101000000（魔法密林）上
    # 实测 `fast=0 slow=847`（100% 全图慢匹配，anchor 60~190ms / P95 205ms）：
    # scrolled 视口只有画布的一小块，周期纹理会把 NCC 拉到 0.57~0.61 —— 明明
    # 是对的落点却判"不可信"。降到 0.57，但**必须有连续 fast 轨迹**（首帧/
    # 刚丢失时仍用 0.62），配合已有的 3 帧纵向共识防误锁。
    fast_min_score_scrolled = 0.57
    fast_min_score_edge = 0.52      # 贴左右/上下尽头（BORDER_REPLICATE 填充失真）再放宽
    fast_chain_need = 1             # 低阈值生效所需的最小连续 fast 命中数
    # C-298：先验与低分放行的两道口径
    offset_prior_min_score = 0.45   # 慢路径低于此分**不更新** `_last_offset`/`_last_scale`
    scrolled_low_score_min = 0.46   # scrolled 低分放行下限（配合有效 prior）

    def _fast_threshold(self, px: int, py: int, view, padded,
                        dx_px: Optional[float] = None,
                        dy_px: Optional[float] = None) -> Tuple[float, bool]:
        """C-289：本次快路径命中的阈值，以及"是否放宽"标记。

        分级（只在 `scrolled` 上放宽，`full_thumb` 永远用严格值）：
          · 无连续轨迹（首帧 / 刚从慢路径回来 / 清缓存后）→ `fast_min_score` 0.62；
          · scrolled + 已有连续 fast 轨迹 + **相机位移小**（≤ MATCH_WINDOW/2）→ 0.57；
          · 再叠"观测框顶到画布尽头"（`BORDER_REPLICATE` 填充把边缘内容复制，
            NCC 天然被拉低）→ 0.52。
        横向/纵向跳变超过半个搜索窗时不放宽 —— 那正是"锁到别处"的典型形态，
        宁可多跑一次慢路径也不能把坐标锁歪。

        C-298：**纵向尽头同样要放宽**。101000000（`inner=179x112`、`canvas=179x322`）
        是竖向滚动图，角色爬上/爬下时视口贴住画布 top/bottom，但旧实现只判了左右，
        于是贴边期间分数必然掉到 0.5x 却仍按 0.57/0.62 判 → 一路慢路径（实机
        `慢路径占比 85%~100%`、`world_fn()` 连续十几秒 None → PathFSM 规划超时）。
        """
        thr = float(self.fast_min_score)
        if str(getattr(self, "minimap_mode", "")) != MODE_SCROLLED:
            return thr, False
        chain = int(getattr(self, "_fast_chain", 0) or 0)
        # C-290：打破"鸡生蛋"死锁。旧逻辑要求 `_fast_chain >= 1` 才放低阈值，
        # 而慢路径一成功就把 `_fast_chain` 归零 —— 于是 scrolled 图上永远先用
        # 0.62 严格值试快路径，试不过又掉回慢路径再归零（实机 `fast=0 slow=1220`
        # 100% 慢路径、loop P95 165ms）。慢路径的 offset 是全局搜索出来的，
        # 本来就比"连续 fast 轨迹"更可信，所以只要"刚从慢路径成功回来"
        # （`_fast_warm`）且位移没超半个搜索窗，首帧就该用放宽阈值。
        if chain < int(self.fast_chain_need) and not bool(getattr(self, "_fast_warm", False)):
            return thr, False
        _gate = float(self.MATCH_WINDOW) * 0.5
        # C-298：位移门控看**两轴较大者** —— 竖版图上纵向滚一格也是整段纹理跳变
        for _d in (dx_px, dy_px):
            if _d is not None and float(_d) > _gate:
                return thr, False
        thr = float(self.fast_min_score_scrolled)
        loose = False
        try:
            p = int(self.pad_px)
            cw = int(padded.shape[1]) - 2 * p
            chh = int(padded.shape[0]) - 2 * p
            left = int(px) - p
            right = left + int(view.shape[1])
            top = int(py) - p
            bottom = top + int(view.shape[0])
            m = max(8, int(self.MATCH_WINDOW))
            _edge_x = cw > 0 and (left <= m or right >= cw - m)
            _edge_y = chh > 0 and (top <= m or bottom >= chh - m)
            if _edge_x or _edge_y:
                thr = float(self.fast_min_score_edge)
                loose = True
                self._edge_axis = "xy" if (_edge_x and _edge_y) else ("x" if _edge_x else "y")
        except Exception:
            pass
        return thr, loose

    def _match_offset(self, frame, bx, by, bw, bh) -> Tuple[Optional[Tuple[float, float]], float, str]:
        if self._canvas_gray is None:
            return None, 0.0, "no_canvas"
        view = frame[by:by + bh, bx:bx + bw]
        if view.ndim == 3:
            view = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        # ---- 快路径：沿用上一次的倍率与偏移，只在其 ±MATCH_WINDOW 内搜索 ----
        prev_off = getattr(self, "_last_offset", None)
        scale_guess = getattr(self, "_last_scale", None)
        if prev_off is not None and scale_guess is not None:
            padded = self._scaled_padded(scale_guess)
            if padded is not None and view.shape[0] <= padded.shape[0] and view.shape[1] <= padded.shape[1]:
                px = int(prev_off[0] + self.pad_px)
                py = int(prev_off[1] + self.pad_px)
                W = self.MATCH_WINDOW
                x1 = max(0, px - W); y1 = max(0, py - W)
                x2 = min(padded.shape[1], px + W + view.shape[1])
                y2 = min(padded.shape[0], py + W + view.shape[0])
                sub = padded[y1:y2, x1:x2]
                if sub.shape[0] >= view.shape[0] and sub.shape[1] >= view.shape[1]:
                    res = cv2.matchTemplate(sub, view, cv2.TM_CCOEFF_NORMED)
                    _, score, _, loc = cv2.minMaxLoc(res)
                    # C-289：按形态/边缘/位移决定本次快路径阈值
                    _dx_px = abs(float(loc[0] + x1 - self.pad_px) - float(prev_off[0]))
                    _dy_px = abs(float(loc[1] + y1 - self.pad_px) - float(prev_off[1]))
                    _thr, _loose = self._fast_threshold(px, py, view, padded,
                                                        _dx_px, _dy_px)
                    if score >= _thr:
                        if _loose:
                            self.edge_loose_hits = getattr(self, "edge_loose_hits", 0) + 1
                        off = (float(loc[0] + x1 - self.pad_px), float(loc[1] + y1 - self.pad_px))
                        # C-228/C-285：**纵向跳变抑制（3 帧连续共识）**。scrolled
                        # 地图的周期纹理会让人在平走时 offset_y 单帧跳几百世界像素
                        # （16px/格 → 上下层乱跳）。要求：单帧纵向跳变超过
                        # VY_JUMP_MAX 时，必须**连续 3 帧**候选一致（相邻差 ≤
                        # VY_JUMP_TOL）才采纳新 offset；不足 3 帧沿用上一帧
                        # offset（只更新横向）。
                        _prev_oy = float(prev_off[1])
                        _dy = abs(float(off[1]) - _prev_oy)
                        if _dy > self.VY_JUMP_MAX:
                            _seq = getattr(self, "_vy_pending_seq", None) or []
                            if (_seq
                                    and abs(float(off[1]) - float(_seq[-1]))
                                    <= self.VY_JUMP_TOL):
                                _seq = _seq + [float(off[1])]     # 连续一致 +1
                            else:
                                _seq = [float(off[1])]            # 断链 → 重新计数
                            if len(_seq) >= self.VY_JUMP_CONFIRM:
                                self._vy_pending_seq = None       # 3 帧共识 → 认可
                            else:
                                self._vy_pending_seq = _seq
                                off = (float(off[0]), _prev_oy)   # 只采纳横向
                                self.vy_jump_suppressed = getattr(
                                    self, "vy_jump_suppressed", 0) + 1
                        else:
                            self._vy_pending_seq = None
                        self._last_offset = off
                        self._last_scale_used = scale_guess
                        # C-298：记下本次快路径与上一帧的偏移差，供 `locate()` 的
                        # "连续命中且几乎没动"低分放行判断使用。
                        self._fast_delta_px = (abs(float(off[0]) - float(prev_off[0])),
                                               abs(float(off[1]) - _prev_oy))
                        self.fast_hits = getattr(self, "fast_hits", 0) + 1
                        self._fast_chain = int(getattr(self, "_fast_chain", 0) or 0) + 1
                        self._fast_warm = True     # C-290：轨迹连续，低阈值继续可用
                        return off, float(score), ""

        # ---- 慢路径：全局多倍率搜索（角色瞬移/切图后首次）----
        order = list(SCALE_CANDIDATES)
        if self._last_scale in order:
            order.remove(self._last_scale)
            order.insert(0, self._last_scale)
        best = (None, 0.0, 1.0)
        for s in order:
            padded = self._scaled_padded(s)
            if padded is None:
                continue
            if view.shape[0] > padded.shape[0] or view.shape[1] > padded.shape[1]:
                continue
            res = cv2.matchTemplate(padded, view, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best[1]:
                best = ((float(loc[0] - self.pad_px), float(loc[1] - self.pad_px)), float(score), float(s))
            if score >= 0.90:      # 足够好就不再扫其它倍率
                break
        offset, score, scale = best
        self.slow_hits = getattr(self, "slow_hits", 0) + 1
        self._fast_chain = 0        # C-289：慢路径 = 轨迹中断，下一帧低阈值不生效
        # C-290：但慢路径的 offset 是**全局搜索**出来的，比连续轨迹更可信 →
        # 标记"热"，让下一帧首帧起就能用放宽阈值（否则永远先试 0.62 再掉回慢路径）
        self._fast_warm = True
        # C-298：**极低分不许污染先验**。0.45 以下的"最佳峰"多半是噪声
        # （角色在绳上被遮挡、视口滚出画布、UI 闪烁），把它写进 `_last_offset` /
        # `_last_scale` 会让下一帧的快路径从错位置出发，越漂越远。
        # 保留旧先验，同时让本帧的坐标换算仍按旧先验的倍率（否则 offset/scale 会串口径）。
        if offset is None:
            return None, 0.0, "view_bigger_than_all_scales"
        if float(score) >= float(getattr(self, "offset_prior_min_score", 0.45)):
            self._last_offset = offset
            self._last_scale = scale
            self._last_scale_used = scale
            self._fast_delta_px = None      # 慢路径不参与"连续命中"判据
        else:
            self.stale_prior_skips = getattr(self, "stale_prior_skips", 0) + 1
            try:
                self._last_scale_used = float(self._last_scale or scale)
            except (TypeError, ValueError):
                self._last_scale_used = scale
        return offset, score, ""

    # ---------- 换算 ----------
    def _canvas_to_world(self, cx: float, cy: float, half_px: bool = False) -> Tuple[float, float]:
        """canvas 像素 → 世界坐标。

        C-213（`SKILL.md` Phase 2）：像素索引是**格**不是**点** —— 索引 `i` 覆盖
        `[i, i+1)`，中心在 `i+0.5`。亚像素定位（`find_player_dot` / `subpixel_pos`）
        返回的已经是"中心"，所以默认 `half_px=False`；只有走**整数索引**兜底
        （`MinimapTracker.pixel_pos`）时才需要 `half_px=True` 补半格。
        """
        meta = self._meta
        w_wz = float(meta.get("width", 0) or 0)
        h_wz = float(meta.get("height", 0) or 0)
        center_x = float(meta.get("centerX", 0) or 0)
        center_y = float(meta.get("centerY", 0) or 0)
        cw, ch = self._canvas_size
        if cw <= 0 or ch <= 0 or w_wz <= 0 or h_wz <= 0:
            return 0.0, 0.0
        # x_offset：用绳索地标标定出的系统偏移（见 tools/calibrate_x.py）；
        # C-187：改为按图解析（`minimap_calibration[map_id].x_offset` 优先）。
        # C-202：y_offset 同理 —— 超高图的 `miniMap.height/centerY` 与 foothold
        # 平台 bounds 不是同一套坐标系（101000000 差 465px），纵向整体错位会
        # 让平台判定落到上一层。标定见 `tools/whereami.py --calib-y`。
        _hx = 0.5 if half_px else 0.0
        _hy = 0.5 if half_px else 0.0
        if getattr(self, "_use_mag_scale", False) and getattr(self, "_mag_scale", 0.0) > 0.0:
            s = float(self._mag_scale)
            tx = float(getattr(self, "_trim_x", 0.0))
            ty = float(getattr(self, "_trim_y", 0.0))
            return ((float(cx) + tx + _hx) * s - center_x - self.resolve_x_offset(),
                    (float(cy) + ty + _hy) * s - center_y - self.resolve_y_offset())
        return ((float(cx) + _hx) * w_wz / cw - center_x - self.resolve_x_offset(),
                (float(cy) + _hy) * h_wz / ch - center_y - self.resolve_y_offset())

    def _resolve_platform_hit(self, wx: float, wy: float,
                              prefer_pid: Optional[int] = None):
        """返回 `PlatformHit`（含候选明细），供日志与消歧复盘用（C-168）。"""
        try:
            from src.engine.platform_resolve import resolve_platform
        except Exception:                      # 极端情况下退回旧行为
            pid, resid = self._resolve_platform(wx, wy)
            return None if pid is None else _LegacyHit(pid, resid or 0.0)
        return resolve_platform(self.graph, wx, wy, foot_offset=FOOT_OFFSET_PX,
                                accept_px=PLATFORM_ACCEPT_PX, prefer_pid=prefer_pid)

    def _resolve_platform(self, wx: float, wy: float,
                          prefer_pid: Optional[int] = None) -> Tuple[Optional[int], Optional[float]]:
        """世界坐标 → (平台 id, 残差)。

        C-168：统一走 `src/engine/platform_resolve.py`，与 `RopeClimber.platform_of()`
        同一套规则（滞回 + 沿用），不再两套参数各自判。传入 `prefer_pid` 可在
        重叠平台（本图 #6/#7 层高差仅 64px、阈值 60px）上避免层界抖动。
        """
        hit = self._resolve_platform_hit(wx, wy, prefer_pid=prefer_pid)
        if hit is None:
            return None, None
        if hit.held:
            # held = 残差已超 accept，只是"沿用上一平台"保住围栏身份；
            # 继续把真实残差返回，调用方可以据此决定要不要告警。
            return hit.pid, hit.resid
        return hit.pid, hit.resid

    def candidates(self, wx: float) -> List[Tuple[int, float]]:
        """返回该 X 处所有候选平台的 (id, 表面高度)，供调试/消歧复盘。"""
        out: List[Tuple[int, float]] = []
        for node in (getattr(self.graph, "nodes", None) or {}).values():
            if node.x_min - 5 <= wx <= node.x_max + 5:
                try:
                    out.append((int(node.id), float(node.surface_y_at(wx))))
                except Exception:
                    pass
        return out
