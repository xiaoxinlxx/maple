"""player_locator.py - 主视口角色定位（铭牌为主 + 帽子为辅）

参考包 `main_view_detector._load_player_templates` 的做法：
  1. 铭牌切成多部件（full / left / right / mid / 6 个重叠小块），每块记录
     "相对铭牌中心的 x 偏移" 与 "脚底偏移"，命中后反推铭牌中心，做一致性投票；
  2. 帽子（player_hat.png）作为辅证：在候选锚点上方窗口内匹配，命中则用它
     修正锚点 x，并在铭牌被遮挡时提供备用定位。

产出：AnchorResult(anchor=(feet_x, feet_y), score, matched, source)
  source ∈ {"nametag", "hat", "none"}
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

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


class PlayerLocator:
    def __init__(self, template_dir: str, min_score: float = 0.55,
                 prev_radius: int = 420, min_votes: int = 2,
                 hat_to_feet: float = 62.0):
        """hat_to_feet：帽子模板底边到脚底的像素距离（帽子兜底定位用，换模板必须标定）。"""
        self.template_dir = template_dir
        self.min_score = float(min_score)
        self.prev_radius = int(prev_radius)
        self.min_votes = max(1, int(min_votes))
        self.hat_to_feet = float(hat_to_feet)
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
        # 铭牌条模式（h 小、横向长）：脚底在铭牌顶边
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

    # ---------- 匹配 ----------
    # 早退阈值：整块铭牌匹配到这个分数就认为命中，不再跑其余 9 个碎片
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

    def find(self, frame: np.ndarray, prev=None, prefer_x: Optional[float] = None) -> AnchorResult:
        """定位角色脚底。

        prev 非 None 时只在上帧位置周边 150px 内找（快、稳）；
        prev 为 None（首帧 / 连续 miss 后重建）时走**全局多峰值**搜索：
        先找出所有 >=PEAK_THR 的局部峰，NMS 去重，再在"分数够高"的一档里优先
        选离画面中心（或 `prefer_x`）最近的那个，避免直接锁到同屏其他玩家身上。
        """
        if frame is None or not self.available:
            return AnchorResult(None, 0.0, False)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        # ---- 有 prev：小窗口 + 整块铭牌早退（1 次匹配，通常 <10ms）----
        # C-185：prev 本身落在 HUD 禁区时直接忽略它 —— 否则一旦误锁，
        # 局部窗口会一直在禁区里"命中"，永远回不到正确位置（真机粘性误锁）。
        if prev is not None and self._hud_reject(prev[0], prev[1], gray.shape):
            prev = None
        if prev is not None:
            R = self.PREV_RADIUS
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 60)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= 60 and gy2 - gy1 >= 60:
                sub = gray[gy1:gy2, gx1:gx2]
                full = next((p for p in self.parts if p[0] == "full"), None)
                if full is not None:
                    _n, tpl, dx, dy = full
                    th, tw = tpl.shape[:2]
                    if sub.shape[0] >= th and sub.shape[1] >= tw:
                        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
                        _, score, _, loc = cv2.minMaxLoc(res)
                        if score >= self.EARLY_EXIT_SCORE:
                            feet_x = gx1 + loc[0] + tw / 2.0 + dx
                            feet_y = gy1 + loc[1] + dy
                            if self._hud_reject(feet_x, feet_y, gray.shape):
                                # C-185：窗口内命中了 HUD 假峰 → 丢弃 prev 重建
                                return self._global_search(gray, prefer_x)
                            return AnchorResult((int(feet_x), int(feet_y)), float(score),
                                                True, "nametag_fast", 0.0, 1)
                # 分不够 → 走完整投票（仍然只在窗口内）
                return self._vote(gray, prev, crop=(gx1, gy1, sub))

        # ---- 无 prev：全局多峰值搜索（NMS + HUD 过滤 + 中心偏好）----
        return self._global_search(gray, prefer_x)

    def _global_search(self, gray: np.ndarray, prefer_x=None) -> AnchorResult:
        """全局多峰值搜索：NMS 去重 + HUD 禁区剔除 + 中心偏好。"""
        shape = gray.shape
        full = next((p for p in self.parts if p[0] == "full"), None)
        if full is not None:
            _n, tpl, dx, dy = full
            th, tw = tpl.shape[:2]
            if shape[0] >= th and shape[1] >= tw:
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                nms = max(12, int(tw * 0.5))
                cands = self._peaks(res, self.PEAK_THR, nms, self.PEAK_MAX)
                # C-185：先剔除落在 HUD 禁区的假峰（真机上聊天栏能打到 0.98+）
                cands = [(s, xy) for (s, xy) in cands
                         if not self._hud_reject(xy[0] + tw / 2.0 + dx, xy[1] + dy, shape)]
                pick = self._pick_peak(cands, shape[1], prefer_x, tw)
                if pick is not None:
                    score, (lx, ly) = pick
                    feet_x = int(lx + tw / 2.0 + dx)
                    feet_y = int(ly + dy)
                    if score >= self.EARLY_EXIT_SCORE:
                        return AnchorResult((feet_x, feet_y), float(score),
                                            True, "nametag_fast", 0.0, 1,
                                            len(cands))
                    # 分数中等（0.65~0.80）：以选中的峰为中心做局部投票精修，
                    # 只搜 ±PREV_RADIUS，既省时间又不会跑回别的玩家身上。
                    R = self.PREV_RADIUS
                    gx1 = max(0, feet_x - R)
                    gy1 = max(0, feet_y - R - 60)
                    gx2 = min(shape[1], feet_x + R)
                    gy2 = min(shape[0], feet_y + R)
                    if gx2 - gx1 >= 60 and gy2 - gy1 >= 60:
                        sub = gray[gy1:gy2, gx1:gx2]
                        vr = self._vote(gray, None, crop=(gx1, gy1, sub))
                        if vr.matched and not self._hud_reject(vr.anchor[0], vr.anchor[1], shape):
                            vr.peaks = len(cands)
                            return vr
                    if not self._hud_reject(feet_x, feet_y, shape):
                        return AnchorResult((feet_x, feet_y), float(score), True,
                                            "nametag_peak", 0.0, 1, len(cands))
        # 全局没有可信峰：先做多部件投票（比单模板宽松），再退帽子；
        # 两者都落在 HUD 禁区就如实报未匹配（上层冻结，不乱走）。
        vr = self._vote(gray, None, crop=None)
        if vr.matched and vr.anchor is not None \
                and not self._hud_reject(vr.anchor[0], vr.anchor[1], shape):
            return vr
        hat = self._find_hat(gray, None)
        if hat is not None and hat.anchor is not None \
                and not self._hud_reject(hat.anchor[0], hat.anchor[1], shape):
            return hat
        return AnchorResult(None, 0.0, False)

    # ---------- 多峰值 ----------
    @staticmethod
    def _peaks(res: np.ndarray, thr: float, nms_px: int,
               max_peaks: int = 10, keep_band: float = 0.12) -> List[Tuple[float, Tuple[int, int]]]:
        """从 matchTemplate 响应图取若干局部峰（贪心 + 矩形抑制，等价于简单 NMS）。

        返回 [(score, (x, y)), ...]，按分数降序。
        `keep_band`：找到第一个峰后，只继续收集"比它低不超过该值"的峰 ——
        比最高分低 0.12 以上的峰不可能进候选池（PEAK_TOL=0.06），继续扫只是白算
        （全局搜索一次 minMaxLoc 在 1366×768 上约 1~2ms，10 次就是 20ms）。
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
        for facing, hat in self.hats:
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
        feet = th + self.hat_to_feet

        if prev is not None:
            R = 220
            gx1 = max(0, int(prev[0]) - R)
            gy1 = max(0, int(prev[1]) - R - 120)
            gx2 = min(gray.shape[1], int(prev[0]) + R)
            gy2 = min(gray.shape[0], int(prev[1]) + R)
            if gx2 - gx1 >= tw and gy2 - gy1 >= th:
                sub = gray[gy1:gy2, gx1:gx2]
                res = cv2.matchTemplate(sub, hat, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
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

        事件名：""（无事）/ "accept" / "accept_jump" / "confirm" / "confirm" /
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
