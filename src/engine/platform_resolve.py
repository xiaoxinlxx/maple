"""platform_resolve.py - 世界坐标 → 平台 id 的统一判定（C-168）

为什么单独抽出来：`MinimapLocator._resolve_platform()` 和 `RopeClimber.platform_of()`
是**两套独立实现**，参数还不一致：

| | 脚底偏移 | 最大残差 | 多候选策略 |
| :--- | :--- | :--- | :--- |
| locator | 45px（硬编码） | 60px，超了返回 None | 取残差最小 |
| climber | 38px（config `minimap_feet_offset_world`） | **无上限**，永远返回某个平台 | 残差接近(≤12px)时取跨度最大 |

本图 `104040000` 的 `#6 (y=-85)` 与 `#7 (y=-149)` 在 x∈[1138,1337] 重叠、层高差 **64px**，
而 locator 的接受阈值是 **60px** —— 差 4px 就能把"还在 #6"判成 None 或判到 #7；
climber 侧没有上限，跳跃/下落途中 y 落到两层中间时会直接翻到 #7，制造"假掉层"。

统一规则（纯函数、无 IO、无 sleep，可单测）：

1. 收集所有 x 覆盖该点的平台，算 `resid = |surface_y_at(wx) - (wy + foot_offset)|`；
2. 若 `prefer_pid` 在候选里，且它的残差 ≤ `accept + hysteresis`，**优先沿用**它
   （层间距 64px ≫ hysteresis 25px，真跨层时残差差 64px，不会被粘住）；
3. 否则取残差最小者，且必须 ≤ `accept`；
4. 若没有候选 ≤ `accept`，但 `prefer_pid` 的残差 ≤ `hold`（默认 110px ≈ 1.7 层），
   返回 `held=True` 的"沿用"结果 —— 跳跃/落地瞬间 y 落在两层之间时**不要丢掉平台身份**，
   否则围栏保护会跟着失效（这正是 C-166 那两次 `平台=None` 的来源）；
5. 都超了才返回 None。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

DEFAULT_ACCEPT_PX = 60.0      # 与站立面的最大可接受残差
DEFAULT_HOLD_PX = 110.0       # 无候选达标时，"沿用上一平台"的最大残差（≈1.7 层）
DEFAULT_HYSTERESIS_PX = 25.0  # 沿用上一平台的额外宽容（远小于层间距 64px）
PLATFORM_TIE_PX = 12.0        # 残差差在 12px 内视为"同一高度"，改用跨度大小决胜
PLATFORM_TIE_LAYER_PX = 26.0  # C-229：跨度决胜仅限"同一水平层"（表面高差 ≤26px）
# C-287：默认脚底偏移统一到 config 口径（`minimap_feet_offset_world` / 
# `player_hat_to_feet`，实配 38.0）。此默认值只是兜底——调用方应显式传
# config 值（RopeClimber 已传 `feet_offset_world`，locator 用 `FOOT_OFFSET_PX`）。
DEFAULT_FOOT_OFFSET_PX = 38.0


@dataclass
class PlatformHit:
    pid: int
    resid: float
    held: bool = False                       # True = 残差已超 accept，靠"沿用"保住身份
    cands: List[Tuple[int, float, float]] = field(default_factory=list)  # (pid, surface_y, resid)

    def cand_text(self, limit: int = 4) -> str:
        """给日志用的候选列表：`#6(y=-85,r=3) #7(y=-149,r=61)`。"""
        parts = [f"#{p}(y={sy:.0f},r={r:.0f})" for p, sy, r in self.cands[:limit]]
        return " ".join(parts) if parts else "无候选"


def resolve_platform(graph, wx: float, wy: float, *,
                     foot_offset: float = DEFAULT_FOOT_OFFSET_PX,
                     accept_px: float = DEFAULT_ACCEPT_PX,
                     hold_px: float = DEFAULT_HOLD_PX,
                     hysteresis_px: float = DEFAULT_HYSTERESIS_PX,
                     prefer_pid: Optional[int] = None,
                     to_id: Optional[int] = None,
                     ramp_hysteresis_px: float = 45.0,
                     ramp_px: float = 40.0,
                     x_slack: float = 5.0) -> Optional[PlatformHit]:
    """返回最优平台判定（含候选明细），判不出返回 None。"""
    nodes = getattr(graph, "nodes", None) or {}
    cands: List[Tuple[int, float, float]] = []
    spans: dict = {}
    for node in nodes.values():
        try:
            if not (node.x_min - x_slack <= wx <= node.x_max + x_slack):
                continue
            surf = float(node.surface_y_at(wx))
        except Exception:
            continue
        pid = int(node.id)
        cands.append((pid, surf, abs(surf - (wy + foot_offset))))
        try:
            spans[pid] = float(node.x_max - node.x_min)
        except Exception:
            spans[pid] = 0.0
    if not cands:
        return None
    cands.sort(key=lambda c: (c[2], c[0]))
    # 残差几乎相同（≤12px，小地图量化级别）时取"跨度更大"的那块，更符合站立面语义；
    # 否则按残差最小。旧 `RopeClimber.platform_of` 就是这个规则，保留它避免回归。
    _min_resid = cands[0][2]
    _ref_sy = float(cands[0][1])
    # C-229：**同层高度约束**。只允许"同一水平层"的接缝之间按跨度决胜 ——
    # 否则 `#25`(y=-930) 与 `#21`(y=-772) 这种层差 64~75px 的上下层，
    # 只要残差差 ≤12px 就会被"跨度更大的上层"抢走身份（真机 #11→#21 被认成 #25）。
    near = [c for c in cands
            if c[2] <= _min_resid + PLATFORM_TIE_PX
            and abs(float(c[1]) - _ref_sy) <= PLATFORM_TIE_LAYER_PX]
    best_pid, _best_sy, best_resid = max(
        near, key=lambda c: (spans.get(c[0], 0.0), -c[2]))

    pref = None
    if prefer_pid is not None:
        pref = next((c for c in cands if c[0] == int(prefer_pid)), None)

    # ② 沿用上一平台：残差还在 accept+hysteresis 内就优先它，避免层界抖动
    if pref is not None:
        pref_sy = float(pref[1])
        best_sy = float(next((c[1] for c in cands if c[0] == best_pid), pref_sy))
        # C-209：斜坡/起伏平台上，相邻平台表面高差只有几十像素，黄点 16px 量化
        # 加 obs_lag 就能让"最优平台"在 #1/#2/#3 之间来回跳 → WALK 反复重规划。
        # 高差 ≤ ramp_px 时把滞回放宽到 ramp_hysteresis_px（仍远小于 64px 层距）。
        hyst = float(hysteresis_px)
        if abs(pref_sy - best_sy) <= float(ramp_px):
            hyst = max(hyst, float(ramp_hysteresis_px))
        # 目标平台优先：VERIFY 阶段要看得出"已经到 to_id"
        if (to_id is not None and int(best_pid) == int(to_id)
                and best_resid <= accept_px and best_pid != pref[0]):
            return PlatformHit(pid=best_pid, resid=best_resid, held=False, cands=cands)
        if pref[2] <= accept_px + hyst:
            # 只有当别的候选**明显更好**（差距 > hyst）才让位
            if best_resid + hyst >= pref[2]:
                return PlatformHit(pid=pref[0], resid=pref[2], held=False, cands=cands)

    if best_resid <= accept_px:
        return PlatformHit(pid=best_pid, resid=best_resid, held=False, cands=cands)

    # ④ 都不达标：若上一平台还在"一两层以内"，保住身份（围栏不失效）
    if pref is not None and pref[2] <= hold_px:
        return PlatformHit(pid=pref[0], resid=pref[2], held=True, cands=cands)

    return None
