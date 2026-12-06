"""x_kalman.py - 1D（world_x）输入感知 Kalman 滤波（C-179）

小地图定位有两个先天缺陷，靠阈值补不住：

1. **黄点短暂丢失**：`find_player_dot()` 在怪物特效/传送/贴边时会连续几帧返回 None，
   上层于是拿到 `world_x = 上一帧`，控制环看到的是"人不动" → 误触发卡住自救/回位。
2. **滚动切换瞬间**：`locate_scrolled()` 接管的那一帧，世界 X 会跳 40~200px
   （旧偏移漂移量），单帧突变会让 `_world_fence()` / 围栏直接反向。

本模块是**标量**常速 Kalman（2 状态 [x, v]，无 numpy 依赖），特点：

- 有测量时正常融合，速度由数据估计（不依赖游戏速度表）；
- 无测量时按 `dir_cmd`（当前横向移动指令 -1/0/+1）做**速度先验**外推，
  外推位移硬上限 `speed * max_extrap_sec`，不至于把坐标甩飞；
- 大跳变（> `teleport_px`）直接吸附，不当成噪声（切图/传送/滚动接管）；
- 单次 < 5µs，40Hz 控制环与 60fps 视觉线程都可放心调用。

坐标系口径与 `MinimapLocator` 一致：**世界像素**，y 轴不参与。
"""
from __future__ import annotations

from typing import Optional


class XKalman:
    """1D 常速 Kalman：state = [x, v]（世界像素 / 世界像素每秒）。"""

    def __init__(self, walk_speed_px_s: float = 110.0, meas_var: float = 120.0 ** 2,
                 process_var: float = 140.0 ** 2, teleport_px: float = 300.0,
                 max_extrap_sec: float = 0.6) -> None:
        self.speed = max(1.0, float(walk_speed_px_s))
        self.r = max(1.0, float(meas_var))
        self.q = max(1.0, float(process_var))
        self.teleport_px = max(10.0, float(teleport_px))
        self.max_extrap_sec = max(0.05, float(max_extrap_sec))

        self.x: Optional[float] = None
        self.v: float = 0.0
        self.p00: float = 0.0
        self.p01: float = 0.0
        self.p11: float = 0.0
        self.t: Optional[float] = None
        self.last_state: str = "idle"      # idle / meas / extrap / snap
        self.updates: int = 0
        self.extrapolations: int = 0
        self.snaps: int = 0
        self.impulses: int = 0             # C-285：apply_tap_impulse 次数

    # ---------------- 内部 ----------------
    def reset(self) -> None:
        self.x = None
        self.v = 0.0
        self.p00 = self.p01 = self.p11 = 0.0
        self.t = None
        self.last_state = "idle"

    def _init(self, now: float, meas: float, dir_cmd: int) -> None:
        self.x = float(meas)
        self.v = float(dir_cmd) * self.speed * 0.5
        # 初始协方差：位置不确定（刚开机/切图），速度更不确定
        self.p00 = self.r
        self.p01 = 0.0
        self.p11 = (self.speed * 1.5) ** 2
        self.t = float(now)

    def _predict(self, dt: float, q_scale: float = 1.0) -> None:
        if dt <= 0.0:
            return
        self.x = float(self.x) + self.v * dt
        q = self.q * q_scale
        p00 = self.p00 + dt * (2.0 * self.p01 + dt * self.p11) + q * dt ** 3 / 3.0
        p01 = self.p01 + dt * self.p11 + q * dt ** 2 / 2.0
        p11 = self.p11 + q * dt
        self.p00, self.p01, self.p11 = p00, p01, p11

    def _clamp_v(self) -> None:
        lim = self.speed * 1.8
        if self.v > lim:
            self.v = lim
        elif self.v < -lim:
            self.v = -lim

    # ---------------- 对外 ----------------
    def step(self, now: float, meas: Optional[float], dir_cmd: int = 0) -> Optional[float]:
        """喂一次测量（可为 None），返回当前最优世界 X。

        `dir_cmd`：-1 左 / 0 静止 / +1 右。只在**没有测量**的外推阶段当先验用，
        有测量时完全由数据驱动（否则会把真实速度带偏）。
        """
        now = float(now)
        if meas is None:
            return self.extrapolate(now, dir_cmd)
        meas = float(meas)
        if self.x is None or self.t is None:
            self._init(now, meas, dir_cmd)
            self.last_state = "meas"
            self.updates += 1
            return self.x

        dt = now - self.t
        if dt < 0 or dt > 1.0:                      # 时间倒退/长时间没喂 → 重新起算
            self._init(now, meas, dir_cmd)
            self.last_state = "meas"
            self.updates += 1
            return self.x
        if abs(meas - self.x) > self.teleport_px:   # 切图/传送/滚动接管：直接吸附
            self.x = meas
            self.v = 0.0
            self.p00, self.p01, self.p11 = self.r, 0.0, (self.speed * 1.5) ** 2
            self.t = now
            self.last_state = "snap"
            self.snaps += 1
            self.updates += 1
            return self.x

        # 外推期间协方差被放大过，回到有测量时先按正常 q 预测，再融合
        self._predict(dt, q_scale=1.0)
        y = meas - self.x
        s = self.p00 + self.r
        k0 = self.p00 / s
        k1 = self.p01 / s
        self.x += k0 * y
        self.v += k1 * y
        self._clamp_v()
        self.p00 -= k0 * self.p00
        self.p01 -= k0 * self.p01
        self.p11 -= k1 * self.p01
        self.t = now
        self.last_state = "meas"
        self.updates += 1
        return self.x

    def extrapolate(self, now: float, dir_cmd: int = 0) -> Optional[float]:
        """没有测量时按 `dir_cmd` 速度先验外推（位移有硬上限）。"""
        if self.x is None or self.t is None:
            return None
        now = float(now)
        dt = now - self.t
        if dt <= 0.0:
            return self.x
        if dt > self.max_extrap_sec * 2.0:          # 太久没数据：别硬撑，交给上层判失效
            self.last_state = "stale"
            return self.x
        # 输入感知：知道在往哪走，就按行走速度把速度拉过去（时间常数 ~0.2s）
        if dir_cmd:
            target_v = float(dir_cmd) * self.speed
            a = min(1.0, dt / 0.2)
            self.v = self.v * (1.0 - a) + target_v * a
        else:
            self.v *= max(0.0, 1.0 - dt * 3.0)      # 无指令 → 速度快速衰减到 0
        x0 = self.x
        self._predict(dt, q_scale=6.0)              # 外推放大过程噪声，下次测量权重更高
        lim = self.speed * self.max_extrap_sec
        if self.x - x0 > lim:
            self.x = x0 + lim
        elif self.x - x0 < -lim:
            self.x = x0 - lim
        self.t = now
        self.last_state = "extrap"
        self.extrapolations += 1
        return self.x

    def snap_to(self, target: float) -> float:
        """把 x 直接吸附到目标（爬绳对齐用），速度与协方差一起收敛。"""
        self.x = float(target)
        self.v = 0.0
        self.p00 = min(self.p00, self.r * 0.25)
        self.p01 = 0.0
        if self.p11 > (self.speed * 0.3) ** 2:
            self.p11 = (self.speed * 0.3) ** 2
        self.last_state = "snap"
        self.snaps += 1
        return self.x

    def apply_tap_impulse(self, dx_px: float) -> Optional[float]:
        """C-285：把一次"点按位移"**原子**并入状态（子帧微调脉冲补偿）。

        对接 `SKILL.md` Phase 2 的 `apply_tap_impulse`：KVM 侧的横向点按
        （`consume_tap_impulse` 记下的子帧位移）太小、太短，不值得当一次
        测量（会污染速度估计）；直接平移 `x`——速度与协方差**都不动**，
        也**不更新 `t`**（它不是观测）。下一帧测量照常融合。
        """
        if self.x is None:
            return None
        try:
            dx = float(dx_px)
        except (TypeError, ValueError):
            return self.x
        if dx != dx or dx in (float("inf"), float("-inf")):   # NaN / Inf 防御
            return self.x
        self.x = float(self.x) + dx
        self.impulses += 1
        return self.x

    def stats_text(self) -> str:
        return (f"kf_upd={self.updates} extrap={self.extrapolations} "
                f"snap={self.snaps} state={self.last_state}")
