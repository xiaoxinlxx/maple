"""humanize.py - 拟人化输入（全部用非均匀随机，不用固定值/纯均匀分布）

依据 `参考/拟人化.txt` 的 9 条要求实现：
  1. 时间节奏用**截断正态**（大部分集中在均值附近，偶尔慢半拍），不用均匀随机；
  2. 单键驻留时长 50~120ms（均值 ~82ms，偏态）；
  3. 复合键有 **20~80ms 重叠期**（前键未松开就按下后键）；
  4. 反向换向留 **20~70ms 微间隙**；
  5. 技能后摇/CD 额外 **50~200ms** 波动，连点间隔有起伏；
  6. 松手后 **30~80ms** 收手缓冲再执行下一步；
  7. 行为边界（巡逻折返、起跳点、药线）带随机容差；
  8. 每隔若干轮插入 **0.5~2s** 发呆停顿；
  9. 长时间尺度手速基准缓慢漂移。

用法：
    h = Humanizer()
    h.tap(driver, "space")                     # 驻留时长随机
    h.hold_for(driver, "left", 0.8)            # 按住时长随机化(±)
    h.combo(driver, "up", "space")             # 有重叠期
    h.turn(driver, "left", "right")            # 反向换向带间隙
    time.sleep(h.reaction())                   # 人类反应延迟
    time.sleep(h.attack_interval(0.65))        # 攻击间隔（带起伏）
    h.maybe_fidget("打怪中")                    # 偶发摸鱼
"""
from __future__ import annotations

import math
import random
import time
from typing import Optional


def trunc_gauss(mu: float, sigma: float, lo: float, hi: float,
                skew: float = 0.0) -> float:
    """截断正态；skew>0 时把分布往右偏（偶尔慢半拍）。"""
    for _ in range(8):
        v = random.gauss(mu, sigma)
        if skew:
            v += abs(random.gauss(0.0, skew))
        if lo <= v <= hi:
            return v
    return min(hi, max(lo, mu))


def lognormal(mu: float, sigma: float, lo: float, hi: float) -> float:
    """对数正态：右偏，适合"偶尔明显变慢"的节奏。"""
    v = random.lognormvariate(math.log(max(1e-3, mu)), sigma)
    return min(hi, max(lo, v))


class Humanizer:
    def __init__(self, seed: Optional[int] = None, fidget_every: int = 35):
        if seed is not None:
            random.seed(seed)
        self.fidget_every = max(5, int(fidget_every))
        self._actions = 0
        # 手速基准缓慢漂移（每 ~3 分钟变一次，±12%）
        self._speed = 1.0
        self._speed_until = time.time() + random.uniform(120, 240)

    # ---------- 基础节奏 ----------
    def _refresh_speed(self):
        now = time.time()
        if now >= self._speed_until:
            self._speed = trunc_gauss(1.0, 0.06, 0.85, 1.18)
            self._speed_until = now + random.uniform(120, 240)

    def reaction(self) -> float:
        """看到状态变化后的反应延迟：0.06~0.20s，多数在 0.09s 附近。"""
        self._refresh_speed()
        return trunc_gauss(0.095, 0.03, 0.05, 0.22, skew=0.01) * self._speed

    def dwell(self) -> float:
        """单键驻留时长(s)：50~120ms，峰值 75~90ms。"""
        self._refresh_speed()
        return trunc_gauss(0.082, 0.018, 0.050, 0.120, skew=0.004) * self._speed

    def dwell_ms(self, lo_ms: int = 50, hi_ms: int = 120) -> int:
        """非阻塞单键驻留时长（毫秒，截断正态并夹紧到 [lo_ms, hi_ms]）。"""
        lo = max(20, int(lo_ms))
        hi = max(lo, int(hi_ms))
        if lo == 50 and hi == 120:
            v = int(round(self.dwell() * 1000.0))
            return max(lo, min(hi, v))
        return int(round(self.gauss_range(float(lo), float(hi), skew=0.004)))

    def combine_overlap(self) -> float:
        """复合键重叠期(s)：20~80ms。"""
        return trunc_gauss(0.045, 0.015, 0.020, 0.080)

    def turn_gap(self) -> float:
        """反向换向微间隙(s)：20~70ms。"""
        return trunc_gauss(0.040, 0.014, 0.020, 0.070)

    def release_buffer(self) -> float:
        """松手后的收手缓冲(s)：30~80ms。"""
        return trunc_gauss(0.052, 0.014, 0.030, 0.080)

    def cd_extra(self) -> float:
        """技能可用后的额外容差(s)：50~200ms，右偏。"""
        return lognormal(0.085, 0.45, 0.050, 0.200)

    def gauss_range(self, lo: float, hi: float, skew: float = 0.0) -> float:
        """C-240：**任意 `[lo, hi]` 区间的截断正态采样**。

        用于让用户在 `config.json` 里自定义范围（松手间隔 / 停顿毫秒 / 点按间隔…）
        时仍然呈"中间高两头低"的正态分布，而不是均匀分布。

        `mu = (lo+hi)/2`、`sigma = (hi-lo)/6`（±3σ 覆盖整个区间），
        乘上手速漂移系数 `self._speed` 后**再 clamp 回 `[lo, hi]`**。
        """
        self._refresh_speed()
        lo = float(lo)
        hi = float(hi)
        if hi < lo:
            lo, hi = hi, lo
        if abs(hi - lo) < 1e-9:
            return lo
        mu = (lo + hi) / 2.0
        sigma = max(1e-4, (hi - lo) / 6.0)
        v = trunc_gauss(mu, sigma, lo, hi, skew=skew) * float(self._speed or 1.0)
        return min(hi, max(lo, v))

    def attack_interval(self, base: float, interval_range=None) -> float:
        """攻击/连点间隔。

        · 传了 `interval_range=[lo, hi]` → 直接走 `gauss_range(lo, hi, skew=0.03)`；
        · 没传 → 沿用旧行为（`base` 起伏 ±18%，右偏）。
        """
        self._refresh_speed()
        if interval_range is not None:
            try:
                lo, hi = float(interval_range[0]), float(interval_range[1])
                return max(0.05, self.gauss_range(lo, hi, skew=0.03))
            except (TypeError, ValueError, IndexError):
                pass
        jitter = trunc_gauss(1.0, 0.10, 0.82, 1.18, skew=0.03)
        return max(0.08, base * jitter * self._speed)

    # ---------- 动作 ----------
    def tap(self, drv, key: str, hold: Optional[float] = None):
        h = hold if hold is not None else self.dwell()
        drv.key_down(key)
        time.sleep(h)
        drv.key_up(key)
        self._tick()

    def hold_for(self, drv, key: str, seconds: float, jitter: float = 0.06):
        """按住固定时长，但时长本身加 6% 左右波动。"""
        d = max(0.04, seconds * trunc_gauss(1.0, jitter, 0.85, 1.15))
        drv.key_down(key)
        time.sleep(d)
        drv.key_up(key)
        self._tick()

    def hold_until(self, drv, key: str, condition, timeout: float = 6.0,
                   poll: float = 0.02) -> bool:
        drv.key_down(key)
        t0 = time.time()
        ok = False
        try:
            while time.time() - t0 < timeout:
                if condition():
                    ok = True
                    break
                time.sleep(poll)
        finally:
            drv.key_up(key)
        time.sleep(self.release_buffer())     # 收手缓冲
        self._tick()
        return ok

    def combo(self, drv, first: str, second: str, keep_first: bool = True):
        """复合键：**前键未松开就按下后键**（重叠 20~80ms）。"""
        drv.key_down(first)
        time.sleep(trunc_gauss(0.12, 0.03, 0.06, 0.22))   # 起手
        drv.key_down(second)
        time.sleep(self.dwell())
        drv.key_up(second)
        if keep_first:
            time.sleep(self.combine_overlap())
            drv.key_up(first)
        else:
            time.sleep(self.combine_overlap())
            drv.key_up(first)
        self._tick()

    def turn(self, drv, cur: Optional[str], new: str):
        """换向：反向时留 20~70ms 间隙；同向直接返回。"""
        if cur == new:
            return
        if cur:
            drv.key_up(cur)
            time.sleep(self.turn_gap())
        drv.key_down(new)
        self._tick()

    # ---------- 摸鱼 ----------
    def _tick(self):
        self._actions += 1

    def next_fidget_pause(self, count_action: bool = True, prob: float = 0.18) -> float:
        """C-310：非阻塞摸鱼停顿采样（严禁 `time.sleep`）。

        每隔 `fidget_every` 次计数以概率 `prob` 返回 `0.5~2.0s` 的对数正态停顿时长，
        其余情况返回 `0.0`；供 40Hz 控制循环用时间戳 `_fidget_until = now + pause` 驱动。
        """
        if count_action:
            self._tick()
        p = max(0.0, min(1.0, float(prob)))
        if self._actions and self._actions % self.fidget_every == 0:
            if random.random() < p:
                return float(lognormal(0.9, 0.4, 0.5, 2.0))
        return 0.0

    def maybe_fidget(self, tag: str = "", log=None) -> bool:
        """每 fidget_every 次动作有 ~18% 概率插入 0.5~2s 停顿（阻塞兼容旧脚本）。"""
        pause = self.next_fidget_pause(count_action=False)
        if pause > 0.0:
            if log:
                log(f"[human] 摸鱼停顿 {pause:.2f}s {tag}")
            time.sleep(pause)
            return True
        return False
