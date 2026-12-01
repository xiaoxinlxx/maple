"""combat_lock.py - 抗震荡追击锁（ChaseLock，C-178）

背景（真机 `logs/grind_20261130_192740.log`）：2 分钟内 47 次 `[human] 换向`，
其中 19:29:11 一秒内 right/left/right/left 四次。根因不是 Humanizer，而是
**目标选择没有时间维度**：

  1. `_pick_target()` 只有 0.45s 位置粘性，且粘性条件宽松（±40px）；
  2. 屏幕左右各有一只怪时，"最近怪"每帧都可能换边 → dx 变号 → `_hold_dir()` 折返；
  3. `_attack()` 刚按出攻击，下一 tick 的 `_approach()` 立刻反向移动，出招判定丢失。

本模块只负责一件事：给"**追击方向**"加上时间维度 ——

  - `ttl`    锁定当前侧的最短时间（0.8~1.2s），期间对侧出现更近的怪也不折返；
  - `budget` 单目标追击预算（2.5s），超时未进入攻击盒就放弃；
  - `abort_cd` 放弃后对该侧的冷却（0.8s），避免立刻回头重追；
  - `cast_lock` 施法锁定窗（毫秒），出招后短时间内禁止反向移动。

全部基于 `time.perf_counter()` 时间戳，**无 sleep / 无 IO / 无锁**，
由控制线程单线程调用，单次 < 2µs。

术语：
  side — "left" / "right"，追击方向（不是目标 id）
  pos  — 目标检测中心 (x, y)；用 `same_target_px` 邻域判定"还是不是同一只怪"
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


class ChaseLock:
    """追击方向锁：TTL 锁定 / 预算放弃 / 放弃冷却 / 施法锁（纯时间戳）。"""

    def __init__(self, ttl: float = 1.0, budget: float = 2.5,
                 abort_cd: float = 0.8, cast_ms: float = 220.0,
                 same_target_px: float = 90.0, log=None) -> None:
        self.ttl = max(0.0, float(ttl))
        self.budget = max(0.1, float(budget))
        self.abort_cd = max(0.0, float(abort_cd))
        self.cast_lock = max(0.0, float(cast_ms)) / 1000.0
        self.same_target_px = max(1.0, float(same_target_px))
        self.log = log or (lambda *a, **k: None)

        self.side: Optional[str] = None
        self.since: float = 0.0
        self.pos: Optional[Tuple[float, float]] = None
        self.cast_until: float = 0.0
        self.cd: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self.stats: Dict[str, int] = {
            "start": 0, "hold": 0, "switch": 0, "retarget": 0,
            "abort": 0, "cd_block": 0, "cast_block": 0, "reach": 0,
        }

    # ---------------- 追击 ----------------
    def _begin(self, now: float, side: str, pos) -> None:
        self.side = side
        self.since = float(now)
        self.pos = None if pos is None else (float(pos[0]), float(pos[1]))

    def note(self, now: float, side: str, pos=None) -> Optional[str]:
        """喂一次"想往 side 追"，返回事件字符串（供调用方打日志）。

        - ``start``    新的追击开始（预算重新计时）
        - ``retarget`` 同侧换了目标（预算重新计时）
        - ``hold``     锁定期内，**拒绝换边**（调用方应沿用 ``self.side``）
        - ``switch``   TTL 已过，允许换边（预算重新计时）
        - ``None``     无变化
        """
        now = float(now)
        if self.side is None:
            self._begin(now, side, pos)
            self.stats["start"] += 1
            return "start"
        if side != self.side:
            if (now - self.since) < self.ttl:
                self.stats["hold"] += 1
                return "hold"
            self._begin(now, side, pos)
            self.stats["switch"] += 1
            return "switch"
        if pos is not None:
            p = (float(pos[0]), float(pos[1]))
            if self.pos is not None and (abs(p[0] - self.pos[0])
                                         + abs(p[1] - self.pos[1])) > self.same_target_px:
                self.pos = p
                self.since = now
                self.stats["retarget"] += 1
                return "retarget"
            if self.pos is None:
                self.pos = p
        return None

    def expired(self, now: float) -> bool:
        """单目标追击预算是否耗尽。"""
        return self.side is not None and (float(now) - self.since) >= self.budget

    def elapsed(self, now: float) -> float:
        return 0.0 if self.side is None else max(0.0, float(now) - self.since)

    def abort(self, now: float, side: Optional[str] = None) -> str:
        """放弃当前追击，并对该侧记一次冷却；返回被冷却的方向。"""
        s = side or self.side or "right"
        self.cd[s] = float(now) + self.abort_cd
        self.side = None
        self.pos = None
        self.stats["abort"] += 1
        return s

    def blocked(self, now: float, side: str) -> bool:
        """该方向是否还在"放弃冷却"里。"""
        if float(now) < self.cd.get(side, 0.0):
            self.stats["cd_block"] += 1
            return True
        return False

    def reach(self, now: float) -> None:
        """已进入攻击盒 → 追击完成：**保留 side**，只重置预算计时与位置基线。

        C-182 真机复现：旧实现连 side 一起清掉，而 ATTACK/APPROACH 在怪群里
        每秒交替十几次，于是每进一次攻击盒锁就被清零，下一帧 `note()` 又按
        "当前最近怪"重新 `start` → 左右翻转 47 次/2min（和加锁之前一样）。
        保留 side 后，同一侧连续作战不再丢锁；真要换边由 TTL(1.0s) 或
        `abort()` 决定，不会被单次攻击重置。
        """
        if self.side is not None:
            self.stats["reach"] += 1
            self.since = float(now)      # 打完这一只重新计预算，避免"刚打完就超时"
        self.pos = None                  # 目标已到达，位置基线作废（下一帧重设）

    def idle_clear(self, now: float, after: Optional[float] = None) -> bool:
        """离开战斗（巡逻/回位）后清掉过期锁定，避免"锁着一个早就不存在的方向"。"""
        if self.side is None:
            return False
        lim = float(self.ttl if after is None else after)
        if float(now) - self.since >= lim:
            self.side = None
            self.pos = None
            return True
        return False

    # ---------------- 施法锁 ----------------
    def note_attack(self, now: float) -> None:
        """按出攻击 → 开施法锁定窗，这段时间内禁止反向移动。"""
        if self.cast_lock > 0.0:
            self.cast_until = max(self.cast_until, float(now) + self.cast_lock)

    def can_turn(self, now: float, cur: Optional[str], want: str) -> bool:
        """是否允许把方向从 cur 改成 want（None 表示当前没按住方向）。"""
        if want is None or cur is None or want == cur:
            return True
        if float(now) < self.cast_until:
            self.stats["cast_block"] += 1
            return False
        return True

    # ---------------- 诊断 ----------------
    def stats_text(self) -> str:
        s = self.stats
        return (f"lock={s['hold']} switch={s['switch']} abort={s['abort']} "
                f"cd={s['cd_block']} cast={s['cast_block']} reach={s['reach']}")

    def as_dict(self) -> Dict[str, Any]:
        return {"side": self.side, "elapsed": None if self.side is None else self.elapsed(self.since),
                "ttl": self.ttl, "budget": self.budget, "abort_cd": self.abort_cd,
                "cast_lock": self.cast_lock, **self.stats}
