"""player_dot.py - 小地图角色标记提取

颜色语义（**所有者已确认**）：
  - **黄色 = 本角色**（H24~42，S≥90，V≥170）；
  - **红色 = 其他玩家**（H<10 或 >170），**绝不能用来定位自己**；
  - 青色 = 小地图传送点图标。

因此：只认黄色；红色候选函数保留但**默认不参与**（供将来做"其他玩家识别"用）。
多候选取"最接近上一帧位置"；连续性失效返回 None（不回退到远处黄块）。

C-203：城镇小地图把 **NPC 也画成黄点**（同色、同尺寸、面积也几乎一样），
视觉上无法与玩家点区分。所以这里新增两层排斥：
  1. `exclude_pts`（静态）：由 `MinimapLocator.npc_exclude_points()` 从地图
     `life` 节点的 NPC 世界坐标投影而来，命中即丢弃；
  2. `frozen_pts`（动态）：`VisionWorker` 在"发了移动指令但黄点零位移"时把该
     坐标加入 TTL 黑名单，命中即丢弃（治"玩家走到 NPC 旁边被吸过去"）。
两者都是"宁可返回 None 也不锁死在假点上"，由上层用冻结看门狗兜底。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 红色（角色）
RED_LO1 = (0, 120, 120)
RED_HI1 = (10, 255, 255)
RED_LO2 = (170, 120, 120)
RED_HI2 = (180, 255, 255)

# 黄色（兜底）
LOWER = np.array([24, 90, 170], np.uint8)
UPPER = np.array([42, 255, 255], np.uint8)

MIN_SIZE = 3
MAX_SIZE = 7
MIN_AREA = 6
MAX_AREA = 42
MIN_ASPECT = 0.55
MAX_ASPECT = 1.8

# C-203：排斥半径默认 4px —— 与 NPC 图标半径同量级。太小（1~2px）挡不住
# "黄点贴到 NPC 点上差 1 格"的情形，太大（>8px）会把玩家在 NPC 身边正常
# 走动时的真实黄点一起排掉（城镇里 NPC 间距常常只有 10~20px）。
DEFAULT_EXCLUDE_RADIUS = 4.0


def _blobs(mask: np.ndarray, w: int, h: int) -> List[Tuple[float, float, int]]:
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: List[Tuple[float, float, int]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (MIN_SIZE <= bw <= MAX_SIZE and MIN_SIZE <= bh <= MAX_SIZE):
            continue
        if area < MIN_AREA or area > MAX_AREA:
            continue
        aspect = bw / max(1.0, float(bh))
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        # 贴边不再直接丢弃：角色在地图边缘时黄点会紧贴画布边框
        if x < 0 or y < 0 or x + bw > w or y + bh > h:
            continue
        if (x == 0 or y == 0 or x + bw == w or y + bh == h) and area < 12:
            continue   # 极小的贴边噪点仍排除
        out.append((float(centroids[i][0]), float(centroids[i][1]), int(area)))
    return out


def _red_candidates(inner_bgr: np.ndarray) -> List[Tuple[float, float, int]]:
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array(RED_LO1, np.uint8), np.array(RED_HI1, np.uint8))
    m2 = cv2.inRange(hsv, np.array(RED_LO2, np.uint8), np.array(RED_HI2, np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    h, w = inner_bgr.shape[:2]
    return _blobs(mask, w, h)


def yellow_mask(inner_bgr: np.ndarray) -> np.ndarray:
    """黄色掩膜（诊断用，和 `_yellow_candidates` 同一口径）。"""
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, LOWER, UPPER)


def _yellow_candidates(inner_bgr: np.ndarray) -> List[Tuple[float, float, int]]:
    h, w = inner_bgr.shape[:2]
    return _blobs(yellow_mask(inner_bgr), w, h)


# 兼容旧接口
def _candidates(inner_bgr: np.ndarray) -> List[Tuple[float, float, int]]:
    reds = _red_candidates(inner_bgr)
    return reds if reds else _yellow_candidates(inner_bgr)


def _dist2(a: Sequence[float], b: Sequence[float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return dx * dx + dy * dy


class StaticBgFilter:
    """C-287：静态背景黄块过滤（SKILL Phase 2 的"静态 canvas 背景减除"轻量实现）。

    背景：任务灯泡 / 黄砖纹理这类**长期驻留在 canvas 固定位置**的黄色小块，
    面积与宽高比都能通过 `_blobs` 的形状过滤（它们就是"画上去的一个点"），
    与玩家黄点在单帧上无法区分。但有一个不可伪装的差异——**时间维度**：
    玩家会动，背景不会。

    原理：对每个检测到的候选按 3px 网格量化计数；同一格连续出现
    `confirm_frames` 次（5Hz 定位 → 默认 60 次 = 12 秒）且期间**从未**被
    采纳为玩家点（`accepted_xy` 附近 6px 内的候选不计）→ 判为静态背景，
    在 `ttl_sec` 内作为 `exclude_pts` 返回。玩家站桩（DWELL 6s）远短于
    12s，且站桩期间它的候选每帧都被 `accepted_xy` 豁免，不会误伤。

    纯内存、无 IO；跨图要重建（换图时调用 `reset()`）。
    """

    QUANT_PX = 3.0             # 位置量化网格（吸收 ±1px 的质心抖动）
    ACCEPT_GUARD_PX = 6.0      # 被采纳玩家点附近多少 px 内的候选不计数

    def __init__(self, confirm_frames: int = 60, ttl_sec: float = 120.0):
        self.confirm_frames = max(2, int(confirm_frames))
        self.ttl_sec = max(1.0, float(ttl_sec))
        self._hits: dict = {}            # (qx, qy) -> [count, last_seen]
        self._banned: dict = {}          # (qx, qy) -> banned_until（中心坐标,）

    def reset(self) -> None:
        self._hits.clear()
        self._banned.clear()

    @classmethod
    def _key(cls, xy) -> tuple:
        return (int(float(xy[0]) // cls.QUANT_PX), int(float(xy[1]) // cls.QUANT_PX))

    def observe(self, cands, now: float, accepted_xy=None) -> None:
        """喂一帧的全部候选（含被连续性淘汰的），累计静态证据。"""
        ax = float(accepted_xy[0]) if accepted_xy is not None else None
        ay = float(accepted_xy[1]) if accepted_xy is not None else None
        guard2 = self.ACCEPT_GUARD_PX ** 2
        seen = set()
        for c in (cands or ()):
            k = self._key(c)
            seen.add(k)
            if ax is not None and (c[0] - ax) ** 2 + (c[1] - ay) ** 2 <= guard2:
                self._hits.pop(k, None)      # 玩家点本体 / 紧邻它的候选：证据清零
                continue
            ent = self._hits.get(k)
            if ent is None:
                self._hits[k] = [1, now]
                continue
            ent[0] += 1
            ent[1] = now
            if ent[0] >= self.confirm_frames:
                cx = (k[0] + 0.5) * self.QUANT_PX
                cy = (k[1] + 0.5) * self.QUANT_PX
                self._banned[k] = (now + self.ttl_sec, (cx, cy))
                self._hits.pop(k, None)
        # 本帧没再出现的格子：计数保留但不再增长（下次出现继续累计）
        for k in list(self._hits.keys()):
            if k not in seen and now - self._hits[k][1] > self.ttl_sec:
                self._hits.pop(k, None)

    def banned_pts(self, now: float) -> List[Tuple[float, float]]:
        """当前生效的静态背景点（内画布坐标），供 `exclude_pts` 合并。"""
        out = []
        for k, (until, center) in list(self._banned.items()):
            if now > until:
                self._banned.pop(k, None)    # TTL 过期：背景可能被客户端清掉，重新取证
                continue
            out.append(center)
        return out

    def stats(self) -> dict:
        return {"tracking": len(self._hits), "banned": len(self._banned),
                "confirm_frames": self.confirm_frames, "ttl_sec": self.ttl_sec}


def filter_excluded(
    cands: Sequence[Tuple[float, float, int]],
    exclude_pts: Optional[Sequence[Sequence[float]]] = None,
    exclude_radius: float = DEFAULT_EXCLUDE_RADIUS,
    frozen_pts: Optional[Sequence[Sequence[float]]] = None,
    frozen_radius: Optional[float] = None,
) -> Tuple[List[Tuple[float, float, int]], List[Tuple[float, float, int]]]:
    """按半径剔掉静态 NPC 点 / 动态冻结点，返回 `(保留, 被排掉)`。

    独立成函数是为了让单测能直接验证"排掉谁"，不必构造整帧图像。
    """
    r2 = max(0.0, float(exclude_radius)) ** 2
    fr = float(exclude_radius if frozen_radius is None else frozen_radius)
    fr2 = max(0.0, fr) ** 2
    statics = [tuple(p) for p in (exclude_pts or ())]
    frozens = [tuple(p) for p in (frozen_pts or ())]
    keep: List[Tuple[float, float, int]] = []
    drop: List[Tuple[float, float, int]] = []
    for c in cands:
        hit = any(_dist2(c, p) <= r2 for p in statics) \
            or any(_dist2(c, p) <= fr2 for p in frozens)
        (drop if hit else keep).append(c)
    return keep, drop


def candidate_details(inner_bgr: np.ndarray,
                      exclude_pts: Optional[Sequence[Sequence[float]]] = None,
                      exclude_radius: float = DEFAULT_EXCLUDE_RADIUS,
                      frozen_pts: Optional[Sequence[Sequence[float]]] = None,
                      ) -> List[dict]:
    """诊断用：列出全部黄色候选，附带坐标 / 面积 / HSV 均值 / 是否被排斥。

    `tools/diag_player_dot.py` 与单测都靠它对比"真玩家点"与"NPC 假点"的差异
    （用户提示：若两者 HSV 差得多，把 `LOWER/UPPER` 直接收紧会更稳）。
    """
    if inner_bgr is None or inner_bgr.size == 0:
        return []
    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    h, w = inner_bgr.shape[:2]
    cands = _blobs(mask, w, h)
    keep, drop = filter_excluded(cands, exclude_pts, exclude_radius, frozen_pts)
    dropped = {id(c): True for c in drop}
    out: List[dict] = []
    for c in cands:
        cx, cy = int(round(c[0])), int(round(c[1]))
        cx = min(max(cx, 0), w - 1)
        cy = min(max(cy, 0), h - 1)
        patch = hsv[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2].reshape(-1, 3)
        mean = patch.mean(axis=0) if patch.size else np.array([0.0, 0.0, 0.0])
        out.append({
            "xy": (float(c[0]), float(c[1])),
            "area": int(c[2]),
            "hsv": (float(mean[0]), float(mean[1]), float(mean[2])),
            "excluded": bool(dropped.get(id(c), False)),
        })
    return out


def find_player_dot(
    inner_bgr: np.ndarray,
    prev: Optional[Tuple[float, float]] = None,
    max_jump: float = 10.0,
    exclude_pts: Optional[Sequence[Sequence[float]]] = None,
    exclude_radius: float = DEFAULT_EXCLUDE_RADIUS,
    frozen_pts: Optional[Sequence[Sequence[float]]] = None,
    frozen_radius: Optional[float] = None,
    keep_best_if_all_excluded: bool = True,
) -> Optional[Tuple[float, float]]:
    """返回内画布坐标系下的 (x, y)；优先红色角色标记。

    `max_jump`（C-202）：连续性窗口，单位是**小地图上的像素**。
    原来是 60 —— 在本图（宽 179 / 高 322 的 canvas）上等于 60px，即 18% 的画布，
    换算成世界坐标是 60×16 = **960px**，等于没有任何约束。真机后果
    （`logs/_live_to87a.txt`）：角色在屏幕上从 x=674 走到 754，小地图黄点却
    冻在旧位置，world_x 恒定 -152 达数十秒，PathFSM 一直判"走位停滞"。
    本图小地图只在**纵向**滚动（inner 宽 179 == canvas 宽 179），横向位置全靠
    黄点表达，所以横向的连续性必须收紧。角色走速 240px/s、视觉 15~25Hz
    → 每帧位移 10~16 世界像素 = 0.6~1 个小地图像素，10px 已非常宽松。

    `exclude_pts` / `frozen_pts`（C-203）：静态 NPC 点与动态冻结点，见模块头注释。
    `keep_best_if_all_excluded=True` 时，若所有候选都被排掉则**退回未过滤的
    最优解**（并置位 `last_all_excluded`），避免城里 NPC 密集时直接返回 None
    让上层以为"黄点整帧丢失"而触发外推；调用方可以把它当"降级"信号处理。
    """
    if inner_bgr is None or inner_bgr.size == 0:
        return None
    find_player_dot.last_all_excluded = False      # type: ignore[attr-defined]
    find_player_dot.last_candidate_count = 0       # type: ignore[attr-defined]
    find_player_dot.last_candidates = []           # type: ignore[attr-defined]
    for cands in (_yellow_candidates(inner_bgr),):
        if not cands:
            continue
        # C-204：把候选数暴露给上层。**只有一个候选时绝不能拉黑它** ——
        # 拉黑只会让 `prev` 松手后还是挑回同一个点（甚至返回 None 白丢一帧），
        # 而永远不可能挑到"更好的点"。
        find_player_dot.last_candidate_count = len(cands)   # type: ignore[attr-defined]
        find_player_dot.last_candidates = [(float(c[0]), float(c[1]), int(c[2]))
                                           for c in cands]
        keep, _drop = filter_excluded(cands, exclude_pts, exclude_radius,
                                      frozen_pts, frozen_radius)
        if not keep:
            find_player_dot.last_all_excluded = True       # type: ignore[attr-defined]
            # 上一帧咬住的就是被排斥点（NPC / 冻结点）→ 必须松手，返回 None 让
            # 上层清 `prev` 重新做全局挑选；否则会永远"连续性成立"地跟死。
            if prev is not None:
                r = max(float(exclude_radius),
                        float(exclude_radius if frozen_radius is None else frozen_radius))
                if any(_dist2(prev, p) <= r * r
                       for p in (tuple(q) for q in (exclude_pts or ()))):
                    return None
                if any(_dist2(prev, p) <= r * r
                       for p in (tuple(q) for q in (frozen_pts or ()))):
                    return None
            if not keep_best_if_all_excluded:
                return None
            keep = list(cands)
        if prev is not None:
            near = [c for c in keep
                    if abs(c[0] - prev[0]) <= max_jump and abs(c[1] - prev[1]) <= max_jump]
            if near:
                return min(near, key=lambda c: (c[0] - prev[0]) ** 2 + (c[1] - prev[1]) ** 2)[:2]
            return None      # 连续性失效：宁可 None，也不要跳到别处的同色块
        h, w = inner_bgr.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        best = min(keep, key=lambda c: ((c[0] - cx) ** 2 + (c[1] - cy) ** 2) / max(1, c[2]))
        return best[0], best[1]
    return None


find_player_dot.last_all_excluded = False      # type: ignore[attr-defined]
find_player_dot.last_candidate_count = 0       # type: ignore[attr-defined]
find_player_dot.last_candidates = []           # type: ignore[attr-defined]
