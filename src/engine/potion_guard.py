"""C-280 / D-229：自动喝药的**读数保护与节流**（纯逻辑，不碰 IO/输入）。

为什么要单独一层：`read_bars()` 给的是"当前帧这个矩形里有多少百分比是填充色"，
它在切图、过场、被 UI 遮挡、血条被技能特效盖住时会给出**看起来合理但完全错**的数
（C-277 实测测试端恒读 16%）。旧实现在这种帧上直接按键，等于白刷药。

本模块把判定收敛成三条可测规则：

1. **10Hz 节流**：40Hz 控制环里按 `eval_hz` 采样，不必每 tick 都比；
2. **异常计数 + 悬挂/恢复**：读数为 `None`、低于 `min_valid`、或单次**向下**跳变
   超过 `max_drop`（多半是换了条/复活/换图）都记一次异常；连续 `limit` 次异常 →
   该通道悬挂（不再喝药）；连续 `recover` 次正常读数后自动恢复。
3. **上下文拦截**：`dry_run` 由调用方处理（不按键、只记日志）；本层拦
   `override_active`（小游戏接管）、`dead`（死亡弹窗）、快照过期（`snap_age`）。

所有阈值都来自 `config.grind.potions`，代码里只有与几何无关的安全下限。
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def _f(raw: Any, default: float) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    return v


class _Channel:
    """单通道（HP 或 MP）的异常/恢复状态机。"""

    def __init__(self, name: str, min_valid: float, limit: int,
                 recover: int, max_drop: float) -> None:
        self.name = name
        self.min_valid = max(0.0, min_valid)
        self.limit = max(1, int(limit))
        self.recover = max(1, int(recover))
        self.max_drop = max(0.05, min(1.0, max_drop))
        self.anomalies = 0
        self.ok_streak = 0
        self.suspended = False
        self.prev: Optional[float] = None
        self.last_reason = ""

    def observe(self, ratio: Optional[float]) -> bool:
        """喂一次读数；返回该读数是否**可信**（可信才允许据此喝药）。"""
        if ratio is None:
            return self._fail("读数为 None（切图/遮挡/未标定）")
        try:
            v = float(ratio)
        except (TypeError, ValueError):
            return self._fail("读数不是数字")
        if not (v >= 0.0) or v > 1.0 + 1e-6:
            return self._fail(f"读数越界 {v:.3f}")
        if v < self.min_valid:
            return self._fail(f"读数 {v * 100:.1f}% 低于可信下限")
        if self.prev is not None and (self.prev - v) > self.max_drop:
            # 单次大跌 >max_drop：极可能是换了血条/复活/换图，不是真实受伤
            drop = self.prev - v
            self.prev = v
            return self._fail(f"单次下跌 {drop:.2f} 过大")
        self.prev = v
        self.anomalies = 0
        self.ok_streak += 1
        if self.suspended and self.ok_streak >= self.recover:
            self.suspended = False
            self.last_reason = "已恢复"
        return True

    def _fail(self, reason: str) -> bool:
        self.anomalies += 1
        self.ok_streak = 0
        self.last_reason = reason
        if self.anomalies >= self.limit:
            self.suspended = True
        return False


class PotionGuard:
    """把"能不能喝药"收敛成一次纯函数调用。"""

    DEFAULTS: Dict[str, Any] = {
        "eval_hz": 10.0,
        "min_valid": 0.02,
        "anomaly_frames": 5,
        "recover_frames": 3,
        "max_drop": 0.75,
        "snap_stale_sec": 0.75,
    }

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        c = dict(self.DEFAULTS)
        if isinstance(cfg, dict):
            c.update({k: v for k, v in cfg.items() if v is not None})
        self.cfg = c
        self.eval_hz = max(1.0, _f(c.get("eval_hz"), 10.0))
        self._interval = 1.0 / self.eval_hz
        self._last_eval = 0.0
        self.hp = _Channel("hp", _f(c.get("min_valid"), 0.02),
                           int(_f(c.get("anomaly_frames"), 5)),
                           int(_f(c.get("recover_frames"), 3)),
                           _f(c.get("max_drop"), 0.75))
        self.mp = _Channel("mp", _f(c.get("min_valid"), 0.02),
                           int(_f(c.get("anomaly_frames"), 5)),
                           int(_f(c.get("recover_frames"), 3)),
                           _f(c.get("max_drop"), 0.75))
        self.last_result: Dict[str, Any] = {"hp": False, "mp": False, "skipped": ""}
        self.counters: Dict[str, int] = {"hp_drink": 0, "mp_drink": 0,
                                         "hp_suspend": 0, "mp_suspend": 0,
                                         "skipped_rate": 0, "skipped_ctx": 0}

    def tick(self, *, hp: Optional[float], mp: Optional[float], now: float,
             hp_threshold: float, mp_threshold: float,
             hp_last_drink: float, mp_last_drink: float,
             cooldown_sec: float,
             snap_age: float = 0.0, dead: bool = False,
             override: bool = False) -> Dict[str, Any]:
        """返回 `{"hp": bool, "mp": bool, "skipped": str, ...}`（True = 现在该按键）。"""
        out: Dict[str, Any] = {"hp": False, "mp": False, "skipped": "",
                               "hp_ratio": hp, "mp_ratio": mp,
                               "hp_suspended": self.hp.suspended,
                               "mp_suspended": self.mp.suspended}
        if now - self._last_eval < self._interval:
            out["skipped"] = "rate"
            self.counters["skipped_rate"] += 1
            self.last_result = out
            return out
        self._last_eval = now
        if override:
            out["skipped"] = "override_active"
            self.counters["skipped_ctx"] += 1
            self.last_result = out
            return out
        if dead:
            out["skipped"] = "dead"
            self.counters["skipped_ctx"] += 1
            self.last_result = out
            return out
        stale = max(0.05, _f(self.cfg.get("snap_stale_sec"), 0.75))
        if snap_age > stale:
            out["skipped"] = "stale_snapshot"
            self.counters["skipped_ctx"] += 1
            self.last_result = out
            return out

        _hp_was, _mp_was = self.hp.suspended, self.mp.suspended
        hp_ok = self.hp.observe(hp)
        mp_ok = self.mp.observe(mp)
        if self.hp.suspended and not _hp_was:
            self.counters["hp_suspend"] += 1
        if self.mp.suspended and not _mp_was:
            self.counters["mp_suspend"] += 1
        out["hp_suspended"] = self.hp.suspended
        out["mp_suspended"] = self.mp.suspended
        out["hp_reason"] = self.hp.last_reason
        out["mp_reason"] = self.mp.last_reason
        cd = max(0.0, float(cooldown_sec or 0.0))

        if hp_ok and not self.hp.suspended and hp is not None \
                and float(hp) < float(hp_threshold) and (now - hp_last_drink) >= cd:
            out["hp"] = True
            self.counters["hp_drink"] += 1
        if mp_ok and not self.mp.suspended and mp is not None \
                and float(mp) < float(mp_threshold) and (now - mp_last_drink) >= cd:
            out["mp"] = True
            self.counters["mp_drink"] += 1
        self.last_result = out
        return out

    def status(self) -> Dict[str, Any]:
        return {
            "eval_hz": self.eval_hz,
            "hp": {"suspended": self.hp.suspended, "anomalies": self.hp.anomalies,
                   "reason": self.hp.last_reason, "ratio": self.hp.prev},
            "mp": {"suspended": self.mp.suspended, "anomalies": self.mp.anomalies,
                   "reason": self.mp.last_reason, "ratio": self.mp.prev},
            "counters": dict(self.counters),
        }
