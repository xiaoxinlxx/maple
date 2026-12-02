"""player_locator.py - 主视口角色定位（铭牌为主 + 帽子联合验证 + YOLO 引导/兜底）

参考包 `main_view_detector._load_player_templates` 的做法：
  1. 铭牌切成多部件（full / left / right / mid / 6 个重叠小块），每块记录
     "相对铭牌中心的 x 偏移" 与 "脚底偏移"，命中后反推铭牌中心，做一致性投票；
  2. 帽子（player_hat.png / hat_left / hat_right）不再只是"兜底"，而是**联合验证**：
     同屏多峰时给帽子命中的候选加权，铭牌分数落灰区时用帽子做印证并微调 x。

C-186 重构要点（三种模式共用的定位内核）：
  * **全局粗搜降耗**：`prev=None` 时先 0.5x 降采样做整块铭牌匹配，取 Top-K 候选峰，
    再回原图在峰位 ±8px 小 ROI 里精修坐标与分数。1366x768 上单帧 ≤8ms。
  * **帽子消歧**：`peaks > 1` 时逐个候选峰头顶预期窗口跑轻量帽子匹配，
    帽子命中的候选在"同分档"里优先胜出（加权 0.25，远大于 PEAK_TOL=0.06）。
  * **灰区联合印证**：铭牌 0.55~0.80 时用帽子分数确认，并把 `feet_x` 微调到帽子中心。
  * **UI 屏蔽区**：`exclusion_regions` 里 `player=True` 的矩形一律丢弃（HUD 假峰）。
  * **引导 ROI**：`guide_roi=(x,y,w,h)` 时只在该框内搜铭牌/帽子，跳过全图扫描
    （fusion 模式下由 YOLO player 框扩边提供）。

产出：AnchorResult(anchor=(feet_x, feet_y), score, matched, source)
  source ∈ {"nametag_fast", "nametag_hat", "nametag_peak", "nametag",
            "hat", "yolo_guided", "yolo", "none"}
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.vision.exclusion import needs_rescale, scale_regions

TEMPLATE_DIR = os.path.join("assets", "templates")


@dataclass
class AnchorResult:
    anchor: Optional[Tuple[int, int]]
    score: float
    matched: bool
    source: str = "none"
    hat_score: float = 0.0
    votes: int = 0
    peaks: int = 0          # 全局搜索时命中的候选峰数量（>1 说明同屏可能有人抢锁）
    facing: str = ""        # C-183：命中哪张朝向帽子 → "left"/"right"/""（未用帽子时为空）


# C-183：模板整合 —— 只用 3 张（铭牌 + 左帽 + 右帽）。
# 原先是 player_nametag/player_hat/nameplate/player_namebar/hat_left/hat_right/... 共 9 张，
# 分属两套定位器（PlayerLocator 与 HeroLocator），换客户端要替换两遍、还容易漏。
# 现在两套定位器读同一套文件名，`player_hat.png` 只作旧目录兼容回落。
HAT_FILES = ("hat_left.png", "hat_right.png", "player_hat.png")


def regions_as_rects(regions, want: str = "player") -> List[Tuple[int, int, int, int]]:
    """从 `recognition_exclusion_regions` 里筛出 `want=True` 的矩形（x, y, w, h）。

    `PlayerLocator` 与 `YoloDetector` 共用同一份配置：`player=True` 只挡人物识别，
    `monster=True` 只挡怪物识别，互不影响（D-031 / C-186）。
    """
    out: List[Tuple[int, int, int, int]] = []
    for r in (regions or []):
        try:
            if not bool(r.get(want, False)):
                continue
            w, h = int(r.get("w", 0)), int(r.get("h", 0))
            if w <= 0 or h <= 0:
                continue
            out.append((int(r.get("x", 0)), int(r.get("y", 0)), w, h))
        except Exception:
            continue
    return out


class PlayerLocator:
    # ---------- 类级默认 ----------
    # 老测试里用 `PlayerLocator.__new__` 手工搭的"裸定位器"没有走 __init__，
    # 这里给类级默认值，保证那些属性缺省也能安全访问（不抛 AttributeError）。
    exclusion_regions: Tuple[Tuple[int, int, int, int], ...] = ()
    coarse_scale: float = 0.5
    hats: Tuple = ()
    hat_to_feet: float = 62.0
    last_global_ms: float = 0.0
    _raw_regions: Tuple = ()
    _regions_key: Optional[Tuple[int, int]] = None
    regions_base_size: Optional[Tuple[int, int]] = None

    def __init__(self, template_dir: str, min_score: float = 0.55,
                 prev_radius: int = 420, min_votes: int = 2,
                 hat_to_feet: float = 62.0,
                 exclusion_regions: Optional[Sequence[dict]] = None,
                 coarse_scale: float = 0.5,
                 regions_base_size: Optional[Sequence[int]] = None):
        """hat_to_feet：帽子模板底边到锚点（铭牌顶边）的像素距离，换模板必须标定。

        exclusion_regions：`recognition_exclusion_regions` 原样传入即可，
        内部只取 `player=True` 的矩形当人物识别的 UI 屏蔽区；**按帧尺寸自适应**
        （配置按 1366×768 标的，1280×720 下会自动重算，见 C-187 / D-135）。
        coarse_scale：全局搜索降采样倍率（0.5 ≈ 1/4 像素量，实测精度无损）。
        """
        self.template_dir = template_dir
        self.min_score = float(min_score)
        self.prev_radius = int(prev_radius)
        self.min_votes = max(1, int(min_votes))
        self.hat_to_feet = float(hat_to_feet)
        self._raw_regions = tuple(dict(r) for r in (exclusion_regions or [])
                                  if isinstance(r, dict))
        self.regions_base_size = (tuple(int(v) for v in regions_base_size[:2])
                                  if isinstance(regions_base_size, (list, tuple))
                                  and len(regions_base_size) >= 2 else None)
        self._regions_key = None
        self.exclusion_regions = tuple(regions_as_rects(exclusion_regions, "player"))
        sc = float(coarse_scale or 0.5)
        self.coarse_scale = sc if 0.3 <= sc < 1.0 else 0.5
        self.parts: List[Tuple[str, np.ndarray, float, float]] = []  # name, gray, dx, dy
        self.nametag_size = (0, 0)
        self.feet_offset_y = 0
        self.hat: Optional[np.ndarray] = None            # 兼容旧字段：指向首选帽子
        self.hats: List[Tuple[str, np.ndarray]] = []     # [(facing, gray)]，左/右朝向
        self._load()

    # ---------- 模板 ----------
    def _load(self):
        nt_path = os.path.join(self.template_dir, "player_nametag.png")
        if not os.path.isfile(nt_path):
            return
        img = cv2.imdecode(np.fromfile(nt_path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        h, w = img.shape[:2]
        self.nametag_size = (w, h)
        # 铭牌条模式（h 小、横向长）：锚点 y 就取铭牌顶边
        self.feet_offset_y = 0 if (h <= 50 or w / max(1, h) >= 1.8) else max(45, h - 45)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.parts.append(("full", gray, 0.0, self.feet_offset_y))
        if w >= 24:
            self.parts.append(("left", gray[:, :w // 2], -w / 4.0, self.feet_offset_y))
            self.parts.append(("right", gray[:, w // 2:], w / 4.0, self.feet_offset_y))
            self.parts.append(("mid", gray[:, w // 4: 3 * w // 4], 0.0, self.feet_offset_y))
        if w >= 48 and h >= 24:
            specs = [
                ("top_left", 0, max(30, w * 40 // 100), 0, h // 2),
                ("top_mid", w * 22 // 100, w * 68 // 100, 0, h // 2),
                ("top_right", w * 55 // 100, w, 0, h // 2),
                ("bottom_left", 0, max(30, w * 40 // 100), h // 2, h),
                ("bottom_mid", w * 22 // 100, w * 68 // 100, h // 2, h),
                ("bottom_right", w * 55 // 100, w, h // 2, h),
            ]
            for label, x1, x2, y1, y2 in specs:
                x1, x2, y1, y2 = int(x1), int(x2), int(y1), int(y2)
                if x2 - x1 < 20 or y2 - y1 < 12:
                    continue
                self.parts.append((label, gray[y1:y2, x1:x2],
                                   ((x1 + x2) / 2.0) - (w / 2.0),
                                   self.feet_offset_y - y1))

        # C-183：左右朝向帽子都加载（取最高分那张兜底定位，同时得到朝向）。
        # 旧目录只有 player_hat.png 时也能跑，只是拿不到朝向。
        for fname in HAT_FILES:
            hp = os.path.join(self.template_dir, fname)
            if not os.path.isfile(hp):
                continue
            hat = cv2.imdecode(np.fromfile(hp, np.uint8), cv2.IMREAD_COLOR)
            if hat is None or hat.shape[0] < 10 or hat.shape[1] < 10:
                continue
            facing = "left" if "left" in fname else ("right" if "right" in fname else "")
            self.hats.append((facing, cv2.cvtColor(hat, cv2.COLOR_BGR2GRAY)))
        if self.hats:
            self.hat = self.hats[0][1]

    @property
    def available(self) -> bool:
        return bool(self.parts) or bool(self.hats)

    def _find_part(self, name: str):
        return next((p for p in self.parts if p[0] == name), None)

    # ---------- 阈值 ----------
    # 早退阈值：整块铭牌（原图精修后）匹配到这个分数就认为命中，不再跑其余碎片
    EARLY_EXIT_SCORE = 0.80
    # 有 prev 时的搜索半径（4 帧内人物移动不了多远，150px 足够）
    PREV_RADIUS = 150
    # 全局搜索的多峰值参数（C-166）：
    #   PEAK_THR    低于此分的位置不进候选池（避免把噪声当候选）；
    #   PEAK_TOL    "得分足够高" 的容差：与最高分差 ≤ 该值都视为同一档，
    #               同档内改按"离画面中心近"择优 —— 同屏有别的玩家时，
    #               别人铭牌常常也能打到 0.9+，单取 minMaxLoc 会直接锁错人；
    #   PEAK_MAX    最多保留的局部峰值数（够用即可，多了只是白算）；
    #   NMS 半径    按铭牌宽度的一半做抑制，两个铭牌横向相距 <半宽时合并。
    PEAK_THR = 0.65
    PEAK_TOL = 0.06
    PEAK_MAX = 10
    # 粗搜回原图后的精修窗口（±px）
    REFINE_PAD = 8
    # 帽子联合验证：窗口命中阈值 / 候选加权 / 允许用帽子中心微调 feet_x 的最大偏差
    HAT_VERIFY_SCORE = 0.62
    HAT_BONUS = 0.25
    HAT_SNAP_PX = 14.0

    # C-185：屏幕 HUD 禁区。真机实测（北斗 1280x720）：全局搜索偶尔在左下角
    # 聊天栏 / 底部技能栏打出 0.98+ 的假峰，一旦采信就会锁死在 (119,702) 这种
    # 位置，并且因为 prev 引导把它当"上一帧"反复命中，形成永久误锁。
    # 名字条不可能出现在底部 HUD 条与左上小地图覆盖区，这里直接硬拒。
    HUD_BOTTOM_RATIO = 0.86
    HUD_MINIMAP_W = 260
    HUD_MINIMAP_H = 215

    def _hud_reject(self, x, y, shape) -> bool:
        """锚点是否落在 HUD 禁区（底部条 / 左上小地图）。"""
        if x is None or y is None:
            return True
        h = shape[0] if shape else 0
        if h and float(y) >= h * self.HUD_BOTTOM_RATIO:
            return True
        if float(x) <= self.HUD_MINIMAP_W and float(y) <= self.HUD_MINIMAP_H:
            return True
        return False

    def _reject(self, x, y, shape=None) -> bool:
        """HUD 禁区 + 配置里的 `player=True` 屏蔽区，命中即丢弃该候选。"""
        if self._hud_reject(x, y, shape):
            return True
        for rx, ry, rw, rh in getattr(self, "exclusion_regions", ()):
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return True
        return False

    def _sync_regions(self, shape) -> None:
        """按当前帧尺寸重算 `player=True` 屏蔽区（C-187 / D-135）。

        配置里的矩形是按 1366×768 手标的；客户区是 1280×720 时原样套用会让
        `bottom_bar(y=700,h=68)` 只剩最后 20px 有效，聊天栏/技能栏上半截漏在
        识别范围里（真机就是这里打出 0.989 假峰）。首帧（或分辨率变化）时按
        `src/vision/exclusion.py` 的锚定规则重算一次，之后只比一个元组。
        """
        raw = getattr(self, "_raw_regions", ())
        if not raw:
            return
        try:
            h, w = int(shape[0]), int(shape[1])
        except (IndexError, TypeError, ValueError):
            return
        key = (w, h)
        if key == getattr(self, "_regions_key", None):
            return
        self._regions_key = key
        if not needs_rescale(w, h, getattr(self, "regions_base_size", None)):
            self.exclusion_regions = tuple(regions_as_rects(raw, "player"))
            return
        scaled = scale_regions(raw, w, h, getattr(self, "regions_base_size", None))
        self.exclusion_regions = tuple(regions_as_rects(scaled, "player"))

    # ---------- 主入口 ----------
    def find(self, frame: np.ndarray, prev=None, prefer_x: Optional[float] = None,
             guide_roi=None, guide_source: Optional[str] = None) -> AnchorResult:
        """定位角色锚点。

        prev 非 None 时只在上帧位置周边 150px 内找（快、稳）；
        prev 为 None（首帧 / 连续 miss 后重建）时走**全局多峰值**搜索：
        0.5x 粗搜取峰 → 原图小 ROI 精修 → 帽子消歧 → 同分档内优选近中心。
        guide_roi=(x, y, w, h) 时优先只在该框内搜（fusion 模式的 YOLO 引导）。
        """
        if frame is None or not self.available:
            return AnchorResult(None, 0.0, False)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self._sync_regions(gray.shape)

        # ---- 外部引导 ROI：只在框内找，跳过全图扫描 ----
        if guide_roi is not None:
            gr = self._search_roi(gray, guide_roi)
            if gr is not None and gr.matched:
                if guide_source:
                    gr.source = guide_source
                return gr
            # 引导失败不直接返回：继续走 prev / 全局，宁可多花几毫秒也别断档

        # ---- 有 prev：小窗口 + 整块铭牌早退（1 次匹配，通常 <3ms）----
        # C-185：prev 本身落在禁区时直接忽略它 —— 否则一旦误锁，
        # 局部窗口会一直在禁区里"命中"，永远回不到正确位置（真机粘性误锁）。
        if prev is not None and self._reject(prev[0], prev[1], gray.shape):
            prev = None
        if prev is not None:
            R = self.PREV_RADIUS
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 60)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= 60 and gy2 - gy1 >= 60:
                sub = gray[gy1:gy2, gx1:gx2]
                full = self._find_part("full")
                if full is not None:
                    _n, tpl, dx, dy = full
                    th, tw = tpl.shape[:2]
                    if sub.shape[0] >= th and sub.shape[1] >= tw:
                        score, loc = self._window_match(sub, tpl)
                        if score >= self.EARLY_EXIT_SCORE:
                            feet_x = gx1 + loc[0] + tw / 2.0 + dx
                            feet_y = gy1 + loc[1] + dy
                            if self._reject(feet_x, feet_y, gray.shape):
                                # C-185：窗口内命中了禁区假峰 → 丢弃 prev 重建
                                return self._global_search(gray, prefer_x)
                            return AnchorResult((int(feet_x), int(feet_y)), float(score),
                                                True, "nametag_fast", 0.0, 1)
                # 分不够 → 走完整投票（仍然只在窗口内）
                vr = self._vote(gray, prev, crop=(gx1, gy1, sub))
                if vr.matched and vr.anchor is not None \
                        and self._reject(vr.anchor[0], vr.anchor[1], gray.shape):
                    vr = AnchorResult(None, 0.0, False)
                return vr

        # ---- 无 prev：全局多峰值搜索（粗搜 + 精修 + 帽子消歧）----
        return self._global_search(gray, prefer_x)

    # ---------- 全局搜索 ----------
    def _coarse_peaks(self, gray: np.ndarray,
                      tpl: np.ndarray) -> List[Tuple[float, Tuple[int, int]]]:
        """整块铭牌多峰搜索：默认 0.5x 降采样，返回**原图坐标**的候选峰。"""
        th, tw = tpl.shape[:2]
        sc = float(getattr(self, "coarse_scale", 0.5) or 0.5)
        if 0.3 <= sc < 1.0:
            sth, stw = int(round(th * sc)), int(round(tw * sc))
            if sth >= 6 and stw >= 6:
                small = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                if small.shape[0] >= sth and small.shape[1] >= stw:
                    stpl = cv2.resize(tpl, (stw, sth), interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(small, stpl, cv2.TM_CCOEFF_NORMED)
                    nms = max(8, int(stw * 0.5))
                    peaks = self._peaks(res, self.PEAK_THR, nms, self.PEAK_MAX)
                    inv = 1.0 / sc
                    return [(float(s), (int(round(p[0] * inv)), int(round(p[1] * inv))))
                            for s, p in peaks]
        # 模板太小 / 关闭降采样：退回原图整幅搜索（正确性优先）
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        nms = max(12, int(tw * 0.5))
        return self._peaks(res, self.PEAK_THR, nms, self.PEAK_MAX)

    def _refine(self, gray: np.ndarray, tpl: np.ndarray, lx: int, ly: int,
                pad: Optional[int] = None) -> Tuple[float, Tuple[int, int]]:
        """在粗搜峰位 ±pad 的小 ROI 里用原图模板精修坐标与分数。"""
        pad = self.REFINE_PAD if pad is None else int(pad)
        th, tw = tpl.shape[:2]
        H, W = gray.shape[:2]
        x1, y1 = max(0, int(lx) - pad), max(0, int(ly) - pad)
        x2, y2 = min(W, int(lx) + tw + pad), min(H, int(ly) + th + pad)
        if x2 - x1 < tw or y2 - y1 < th:
            return 0.0, (int(lx), int(ly))
        res = cv2.matchTemplate(gray[y1:y2, x1:x2], tpl, cv2.TM_CCOEFF_NORMED)
        _, sc, _, loc = cv2.minMaxLoc(res)
        return float(sc), (x1 + loc[0], y1 + loc[1])

    def _window_match(self, img: np.ndarray, tpl: np.ndarray
                      ) -> Tuple[float, Tuple[int, int]]:
        """单目标窗口匹配：0.5x 粗搜 + 原图小 ROI 精修（有 prev 的快路径用它）。

        直接对 300×360 的窗口跑原图 `matchTemplate` 在 1366×768 上要 3.5ms，
        降采样后只要 ~0.5ms，坐标精度由 ±8px 精修补回来（实测与全分辨率一致）。
        """
        th, tw = tpl.shape[:2]
        sc = float(getattr(self, "coarse_scale", 0.5) or 0.5)
        if 0.3 <= sc < 1.0:
            sth, stw = int(round(th * sc)), int(round(tw * sc))
            if sth >= 6 and stw >= 6 and img.shape[0] >= sth and img.shape[1] >= stw:
                small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                stpl = cv2.resize(tpl, (stw, sth), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(small, stpl, cv2.TM_CCOEFF_NORMED)
                _, s0, _, loc0 = cv2.minMaxLoc(res)
                inv = 1.0 / sc
                gx, gy = int(round(loc0[0] * inv)), int(round(loc0[1] * inv))
                if s0 < 0.45:            # 粗筛就没戏，没必要精修（省一次小图匹配）
                    return float(s0), (gx, gy)
                return self._refine(img, tpl, gx, gy)
        res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
        _, s, _, loc = cv2.minMaxLoc(res)
        return float(s), (int(loc[0]), int(loc[1]))

    def _global_search(self, gray: np.ndarray, prefer_x=None) -> AnchorResult:
        """全局多峰值搜索：0.5x 粗搜 → 精修 → 帽子消歧 → HUD/屏蔽区剔除。"""
        t0 = time.perf_counter()
        shape = gray.shape
        full = self._find_part("full")
        if full is not None:
            _n, tpl, dx, dy = full
            th, tw = tpl.shape[:2]
            if shape[0] >= th and shape[1] >= tw:
                cands = self._coarse_peaks(gray, tpl)
                # C-185/C-186：先剔除落在 HUD / 屏蔽区的假峰（真机聊天栏能打到 0.98+）
                cands = [(s, xy) for (s, xy) in cands
                         if not self._reject(xy[0] + tw / 2.0 + dx, xy[1] + dy, shape)]
                # 多峰 → 逐个候选峰做轻量帽子联合验证（同屏有人抢锁时靠它消歧）
                hats: Dict[Tuple[int, int], Tuple[float, float, str]] = {}
                if len(cands) > 1 and getattr(self, "hats", ()):
                    for _s, xy in cands[:4]:
                        hv = self._hat_verify(gray, xy[0] + tw / 2.0 + dx, xy[1] + dy)
                        if hv is not None:
                            hats[(xy[0], xy[1])] = hv
                pick = self._pick_peak_scored(cands, shape[1], prefer_x, tw, hats)
                self.last_global_ms = (time.perf_counter() - t0) * 1000.0
                if pick is not None:
                    _eff, _raw, (lx, ly) = pick
                    score, (rx, ry) = self._refine(gray, tpl, lx, ly)
                    feet_x = int(rx + tw / 2.0 + dx)
                    feet_y = int(ry + dy)
                    if not self._reject(feet_x, feet_y, shape):
                        if score >= self.EARLY_EXIT_SCORE:
                            return AnchorResult((feet_x, feet_y), float(score),
                                                True, "nametag_fast", 0.0, 1, len(cands))
                        # 灰区（0.55~0.80）：帽子联合印证 + 用帽子中心微调 feet_x
                        hv = hats.get((lx, ly))
                        if hv is None and getattr(self, "hats", ()):
                            hv = self._hat_verify(gray, feet_x, feet_y)
                        if hv is not None:
                            return AnchorResult((self._snap_x(feet_x, hv[1]), feet_y),
                                                float(score), True, "nametag_hat",
                                                float(hv[0]), 1, len(cands), hv[2])
                        # 无帽子印证：以选中峰为中心做局部投票精修（±PREV_RADIUS）
                        R = self.PREV_RADIUS
                        gx1 = max(0, feet_x - R)
                        gy1 = max(0, feet_y - R - 60)
                        gx2 = min(shape[1], feet_x + R)
                        gy2 = min(shape[0], feet_y + R)
                        if gx2 - gx1 >= 60 and gy2 - gy1 >= 60:
                            sub = gray[gy1:gy2, gx1:gx2]
                            vr = self._vote(gray, None, crop=(gx1, gy1, sub))
                            if vr.matched and not self._reject(vr.anchor[0], vr.anchor[1], shape):
                                vr.peaks = len(cands)
                                return vr
                        return AnchorResult((feet_x, feet_y), float(score), True,
                                            "nametag_peak", 0.0, 1, len(cands))
        # 全局没有可信峰：先做多部件投票（比单模板宽松），再退帽子；
        # 两者都落在禁区就如实报未匹配（上层冻结或切 YOLO 兜底）。
        vr = self._vote(gray, None, crop=None)
        if vr.matched and vr.anchor is not None \
                and not self._reject(vr.anchor[0], vr.anchor[1], shape):
            return vr
        hat = self._find_hat(gray, None)
        if hat is not None and hat.anchor is not None \
                and not self._reject(hat.anchor[0], hat.anchor[1], shape):
            return hat
        return AnchorResult(None, 0.0, False)

    def _search_roi(self, gray: np.ndarray, roi) -> Optional[AnchorResult]:
        """只在给定 ROI 内搜铭牌（再退帽子）。ROI 由 YOLO player 框扩边提供。"""
        try:
            x, y, w, h = [int(v) for v in list(roi)[:4]]
        except Exception:
            return None
        H, W = gray.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 - x1 < 40 or y2 - y1 < 40:
            return None
        sub = gray[y1:y2, x1:x2]
        full = self._find_part("full")
        if full is not None:
            _n, tpl, dx, dy = full
            th, tw = tpl.shape[:2]
            if sub.shape[0] >= th and sub.shape[1] >= tw:
                res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
                nms = max(10, int(tw * 0.5))
                peaks = self._peaks(res, max(0.55, self.PEAK_THR - 0.10), nms, 4)
                cands = []
                for s, (px, py) in peaks:
                    fx = x1 + px + tw / 2.0 + dx
                    fy = y1 + py + dy
                    if self._reject(fx, fy, gray.shape):
                        continue
                    cands.append((float(s), (x1 + px, y1 + py)))
                if cands:
                    prefer = x1 + (x2 - x1) / 2.0
                    pick = self._pick_peak(cands, W, prefer, tw)
                    if pick is not None:
                        _sc, (lx, ly) = pick
                        score, (rx, ry) = self._refine(gray, tpl, lx, ly)
                        feet = (int(rx + tw / 2.0 + dx), int(ry + dy))
                        if not self._reject(feet[0], feet[1], gray.shape):
                            if score >= self.EARLY_EXIT_SCORE:
                                return AnchorResult(feet, float(score), True,
                                                    "nametag_fast", 0.0, 1, len(cands))
                            hv = self._hat_verify(gray, feet[0], feet[1]) \
                                if getattr(self, "hats", ()) else None
                            if hv is not None:
                                return AnchorResult((self._snap_x(feet[0], hv[1]), feet[1]),
                                                    float(score), True, "nametag_hat",
                                                    float(hv[0]), 1, len(cands), hv[2])
                            return AnchorResult(feet, float(score), True,
                                                "nametag_peak", 0.0, 1, len(cands))
        # ROI 内没有铭牌 → 帽子（同样只在 ROI 内搜）
        hr = self._find_hat(sub, None)
        if hr is not None and hr.matched and hr.anchor is not None:
            ax, ay = int(hr.anchor[0]) + x1, int(hr.anchor[1]) + y1
            if not self._reject(ax, ay, gray.shape):
                hr.anchor = (ax, ay)
                return hr
        return None

    # ---------- 帽子联合验证 ----------
    def _hat_verify(self, gray: np.ndarray, cx: float, anchor_y: float
                    ) -> Optional[Tuple[float, float, str]]:
        """在候选锚点头顶的预期窗口里做**轻量**帽子匹配（窗口 ≈ 铭牌宽 × 帽高）。

        几何关系（C-183 实机标定，与 `_find_hat_one` 一致）：
            `anchor_y = 帽底 + hat_to_feet`  →  帽顶预期 `anchor_y - hat_to_feet - hat_h`
        命中返回 (score, 帽子中心 x, facing)，全部低于阈值返回 None。
        """
        hats = getattr(self, "hats", ())
        if not hats:
            return None
        H, W = gray.shape[:2]
        feet_off = float(getattr(self, "hat_to_feet", 62.0) or 62.0)
        best: Optional[Tuple[float, float, str]] = None
        for facing, hat in hats:
            hh, hw = hat.shape[:2]
            cy = int(anchor_y - feet_off - hh)
            x1 = max(0, int(cx - hw / 2.0 - 24))
            y1 = max(0, cy - 14)
            x2 = min(W, int(cx + hw / 2.0 + 24))
            y2 = min(H, cy + hh + 14)
            if x2 - x1 < hw or y2 - y1 < hh:
                continue
            res = cv2.matchTemplate(gray[y1:y2, x1:x2], hat, cv2.TM_CCOEFF_NORMED)
            _, sc, _, loc = cv2.minMaxLoc(res)
            if best is None or sc > best[0]:
                best = (float(sc), float(x1 + loc[0] + hw / 2.0), facing)
        if best is None or best[0] < self.HAT_VERIFY_SCORE:
            return None
        return best

    def _snap_x(self, feet_x: int, hat_cx: Optional[float]) -> int:
        """灰区命中时用帽子中心微调 feet_x（偏差过大说明帽子不是这个人的，不动）。"""
        if hat_cx is None:
            return int(feet_x)
        if abs(float(hat_cx) - float(feet_x)) <= self.HAT_SNAP_PX:
            return int(round(float(hat_cx)))
        return int(feet_x)

    # ---------- 多峰值 ----------
    @staticmethod
    def _peaks(res: np.ndarray, thr: float, nms_px: int,
               max_peaks: int = 10, keep_band: float = 0.12) -> List[Tuple[float, Tuple[int, int]]]:
        """从 matchTemplate 响应图取若干局部峰（贪心 + 矩形抑制，等价于简单 NMS）。

        返回 [(score, (x, y)), ...]，按分数降序。
        `keep_band`：找到第一个峰后，只继续收集"比它低不超过该值"的峰 ——
        比最高分低 0.12 以上的峰不可能进候选池（PEAK_TOL=0.06），继续扫只是白算。
        """
        out: List[Tuple[float, Tuple[int, int]]] = []
        if res is None or res.size == 0:
            return out
        work = res.copy()          # 不动调用方的响应图（可能被复用）
        r = max(1, int(nms_px))
        for _ in range(max(1, int(max_peaks))):
            _mn, mx, _ml, loc = cv2.minMaxLoc(work)
            if float(mx) < float(thr):
                break
            if out and float(mx) < out[0][0] - float(keep_band):
                break
            out.append((float(mx), (int(loc[0]), int(loc[1]))))
            x1, y1 = max(0, loc[0] - r), max(0, loc[1] - r)
            x2 = min(work.shape[1], loc[0] + r + 1)
            y2 = min(work.shape[0], loc[1] + r + 1)
            work[y1:y2, x1:x2] = -1.0
        return out

    def _pick_peak(self, cands: List[Tuple[float, Tuple[int, int]]],
                   frame_w: int, prefer_x: Optional[float],
                   tpl_w: int) -> Optional[Tuple[float, Tuple[int, int]]]:
        """在"分数够高"的一档候选里，选离画面中心（或 prefer_x）最近的那个。

        没有任何候选时返回 None（调用方回退到全图投票）。
        同一档内先比距离、距离相同再比分数 —— 距离是主判据，因为相机跟随角色，
        角色本身几乎永远在画面水平中央，别的玩家只是"恰好也在画面里"。
        """
        if not cands:
            return None
        best = max(c[0] for c in cands)
        pool = [c for c in cands if c[0] >= best - self.PEAK_TOL]
        cx_pref = (float(frame_w) / 2.0) if prefer_x is None else float(prefer_x)
        pool.sort(key=lambda c: (abs(c[1][0] + tpl_w / 2.0 - cx_pref), -c[0]))
        return pool[0]

    def _pick_peak_scored(self, cands: List[Tuple[float, Tuple[int, int]]],
                          frame_w: int, prefer_x: Optional[float], tpl_w: int,
                          hats: Optional[Dict[Tuple[int, int], Tuple[float, float, str]]] = None
                          ) -> Optional[Tuple[float, float, Tuple[int, int]]]:
        """带帽子加权的择优：返回 (有效分, 原始铭牌分, (x, y))。

        帽子命中的候选获得 `HAT_BONUS` 加分后再排序 —— 同屏两个铭牌分数接近时，
        "头顶真有帽子"的那个才是自己（C-186：防抢锁）。
        """
        if not cands:
            return None
        hats = hats or {}
        scored = []
        for s, xy in cands:
            bonus = self.HAT_BONUS if (int(xy[0]), int(xy[1])) in hats else 0.0
            scored.append((float(s) + bonus, float(s), xy))
        top = max(c[0] for c in scored)
        pool = [c for c in scored if c[0] >= top - self.PEAK_TOL]
        cx_pref = (float(frame_w) / 2.0) if prefer_x is None else float(prefer_x)
        pool.sort(key=lambda c: (abs(c[2][0] + tpl_w / 2.0 - cx_pref), -c[0]))
        return pool[0]

    def _vote(self, gray: np.ndarray, prev, crop=None) -> AnchorResult:
        """完整多部件投票（无早退）。crop=(gx1, gy1, sub) 时只在窗口内搜。"""
        votes: List[Tuple[float, float, float]] = []
        pad_left = pad_top = 0
        src = gray
        if crop is not None:
            pad_left, pad_top, src = crop
        for name, tpl, dx, dy in self.parts:
            th, tw = tpl.shape[:2]
            if th < 8 or tw < 8 or src.shape[0] < th or src.shape[1] < tw:
                continue
            res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
            if prev is not None:
                cx = int(prev[0] - dx - tw / 2) - pad_left
                cy = int(prev[1] - dy) - pad_top
                r = self.prev_radius
                x1, y1 = max(0, cx - r), max(0, cy - r)
                x2, y2 = min(res.shape[1], cx + r + 1), min(res.shape[0], cy + r + 1)
                sub = res[y1:y2, x1:x2]
                if sub.size == 0:
                    continue
                _, score, _, loc = cv2.minMaxLoc(sub)
                loc = (loc[0] + x1 + pad_left, loc[1] + y1 + pad_top)
            else:
                _, score, _, loc = cv2.minMaxLoc(res)
                loc = (loc[0] + pad_left, loc[1] + pad_top)
            if score < self.min_score:
                continue
            votes.append((loc[0] + tw / 2.0 + dx, loc[1] + dy, float(score)))

        if not votes:
            hat = self._find_hat(gray, prev)
            if hat is not None:
                return hat
            return AnchorResult(None, 0.0, False)

        votes.sort(key=lambda v: v[2], reverse=True)
        ref = votes[0]
        cluster = [v for v in votes if abs(v[0] - ref[0]) <= 40 and abs(v[1] - ref[1]) <= 25]
        if len(cluster) < self.min_votes and len(self.parts) > 1:
            cluster = [ref]
        xs = [v[0] for v in cluster]
        ys = [v[1] for v in cluster]
        score = max(v[2] for v in cluster)
        return AnchorResult((int(np.median(xs)), int(np.median(ys))), float(score),
                            True, "nametag", 0.0, len(cluster))

    def _find_hat(self, gray: np.ndarray, prev=None) -> Optional[AnchorResult]:
        """帽子兜底：**有 prev 时只搜窗口**；无 prev 时 0.5x 粗搜 + 原图精修。

        之前这里永远全图匹配（1366×768），一次就是几百毫秒，是"快照过期"的主因之一。
        C-183：左右朝向帽子各试一次，取最高分；`facing` 记录是哪张命中的。
        """
        best: Optional[AnchorResult] = None
        for facing, hat in getattr(self, "hats", ()):
            r = self._find_hat_one(hat, gray, prev)
            if r is None:
                continue
            r.facing = facing
            if best is None or r.score > best.score:
                best = r
        return best

    def _find_hat_one(self, hat: np.ndarray, gray: np.ndarray,
                      prev=None) -> Optional[AnchorResult]:
        th, tw = hat.shape[:2]
        if gray.shape[0] < th or gray.shape[1] < tw:
            return None
        feet = th + float(getattr(self, "hat_to_feet", 62.0) or 62.0)

        if prev is not None:
            R = 220
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 120)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= tw and gy2 - gy1 >= th:
                sub = gray[gy1:gy2, gx1:gx2]
                score, loc = self._window_match(sub, hat)
                if score >= 0.62:
                    return AnchorResult((int(gx1 + loc[0] + tw / 2), int(gy1 + loc[1] + feet)),
                                        float(score), True, "hat", float(score), 1)
                return None

        # 无 prev：0.5x 粗搜 + 原图 ±10px 精修
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sth, stw = max(8, int(th * 0.5)), max(8, int(tw * 0.5))
        if small.shape[0] < sth or small.shape[1] < stw:
            return None
        stpl = cv2.resize(hat, (stw, sth), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(small, stpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.55:
            return None
        cx, cy = loc[0] * 2, loc[1] * 2
        x1, y1 = max(0, cx - 10), max(0, cy - 10)
        x2, y2 = min(gray.shape[1], cx + tw + 10), min(gray.shape[0], cy + th + 10)
        sub = gray[y1:y2, x1:x2]
        if sub.shape[0] < th or sub.shape[1] < tw:
            return None
        res2 = cv2.matchTemplate(sub, hat, cv2.TM_CCOEFF_NORMED)
        _, score2, _, loc2 = cv2.minMaxLoc(res2)
        if score2 < 0.62:
            return None
        return AnchorResult((int(x1 + loc2[0] + tw / 2), int(y1 + loc2[1] + feet)),
                            float(score2), True, "hat", float(score2), 1)


class AnchorTracker:
    """锚点连续性看门狗：连续 miss 重建 + 防跳变切换（C-166）。

    两个实机问题（详见 D-125）：
      1. **误锁其他玩家**：`find()` 一旦锁到别人，调用方下一帧拿这个位置当 `prev`，
         小窗口搜索会把它"粘住"，越走越偏。所以连续 `miss_reset` 次定位失败必须把
         anchor 清成 None，强制回到全局搜索（全局搜索本身已用多峰值 + 中心偏好）。
      2. **低分跳变**：被击退/切图/瞬移时锚点会突然跳几百像素；低分跳变大概率是
         锁到别人或背景纹理，不能立刻采信 —— 要求分数 ≥ `jump_min_score`，或连续
         2 帧位置一致（`confirm_radius` 内）才切换。连续 `max_reject` 次被拒后强制
         接受，避免永久粘在旧位置（例如真的被传送走了）。

    纯逻辑、无 sleep、无 cv 调用，可直接单测。
    """

    def __init__(self, miss_reset: int = 6, jump_px: float = 260.0,
                 jump_min_score: float = 0.78, confirm_frames: int = 2,
                 confirm_radius: float = 60.0, max_reject: int = 6):
        self.miss_reset = max(1, int(miss_reset))
        self.jump_px = float(jump_px)
        self.jump_min_score = float(jump_min_score)
        self.confirm_frames = max(1, int(confirm_frames))
        self.confirm_radius = float(confirm_radius)
        self.max_reject = max(1, int(max_reject))
        self.reset()

    def reset(self) -> None:
        self.anchor: Optional[Tuple[float, float]] = None
        self.score: float = 0.0
        self.miss: int = 0
        self.reject: int = 0
        self._pending: Optional[Tuple[float, float, Optional[float]]] = None
        self.events = {"accept": 0, "hold": 0, "reset_miss": 0,
                       "confirm": 0, "jump_forced": 0}

    def update(self, ar, now: Optional[float] = None):
        """喂一帧 `AnchorResult`，返回 (生效锚点, 分数, 事件名)。

        事件名：""（无事）/ "accept" / "accept_jump" / "confirm" /
        "hold_jump(...)" / "reset_miss" / "jump_forced"，调用方据此打日志。
        """
        if (ar is None or not getattr(ar, "matched", False)
                or getattr(ar, "anchor", None) is None):
            self.miss += 1
            self._pending = None
            if self.anchor is not None and self.miss >= self.miss_reset:
                self.anchor = None
                self.score = 0.0
                self.miss = 0
                self.reject = 0
                self.events["reset_miss"] += 1
                return self.anchor, self.score, "reset_miss"
            return self.anchor, self.score, ""

        cand = (float(ar.anchor[0]), float(ar.anchor[1]))
        sc = float(ar.score)
        self.miss = 0

        if self.anchor is None:
            self.anchor, self.score = cand, sc
            self.reject = 0
            self._pending = None
            self.events["accept"] += 1
            return self.anchor, self.score, "accept"

        dist = math.hypot(cand[0] - self.anchor[0], cand[1] - self.anchor[1])
        if dist <= self.jump_px:
            self.anchor, self.score = cand, sc
            self.reject = 0
            self._pending = None
            self.events["accept"] += 1
            return self.anchor, self.score, "accept"

        # ---- 大跳变：高分直接采信 ----
        if sc >= self.jump_min_score or self.confirm_frames <= 1:
            self.anchor, self.score = cand, sc
            self.reject = 0
            self._pending = None
            self.events["accept"] += 1
            return self.anchor, self.score, "accept_jump"

        # ---- 低分大跳变：要求"连续 2 帧位置一致" ----
        confirmed = False
        if self._pending is not None:
            px, py, pts = self._pending
            near = math.hypot(cand[0] - px, cand[1] - py) <= self.confirm_radius
            fresh = (now is None or pts is None or (now - pts) <= 1.0)
            confirmed = bool(near and fresh)
        if confirmed:
            self.anchor, self.score = cand, sc
            self.reject = 0
            self._pending = None
            self.events["confirm"] += 1
            return self.anchor, self.score, "confirm"

        self._pending = (cand[0], cand[1], now)
        self.reject += 1
        if self.reject >= self.max_reject:
            self.anchor, self.score = cand, sc
            self.reject = 0
            self._pending = None
            self.events["jump_forced"] += 1
            return self.anchor, self.score, "jump_forced"

        self.events["hold"] += 1
        return self.anchor, self.score, f"hold_jump({dist:.0f}px,score={sc:.2f})"
