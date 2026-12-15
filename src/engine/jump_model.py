"""jump_model.py - 跳跃运动学模型（解析公式 + 离散步进仿真）

参考依据：
  `参考/SKILL.md`：gravity≈2000、jump_vy0≈-555、max_fall_speed≈670、walk_speed=125×speed%
  `参考/04_拓扑地图建模与路径规划.md`：`natural_fall_time(drop_y, gravity=2000, terminal=670)`
  `src/engine/motion_controller.py`：`fall_sec = sqrt(2*drop_y/g)`、跳跃顶点/滞空推导

本文件新增（参考里没有的）：
  1. **解析解**：给定竖直差 Δy 求落地时间与极限水平跨度；
  2. **离散步进仿真** `simulate_jump()`：用于拓扑建图时判定"跳不跳得上"，避免解方程踩边界；
  4. `reach_test()`：把轨迹与 foothold 线段做相交测试，并留安全边距（默认 18px）。

坐标系约定：**屏幕坐标（y 向下为正）**，因此 v_y0 为负值表示向上。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass
class JumpPhysics:
    gravity: float = 2000.0        # px/s²
    jump_vy0: float = -555.0       # px/s（负=向上）
    walk_speed: float = 125.0      # px/s @100% 移速
    terminal_fall: float = 670.0   # px/s
    safety_margin: float = 18.0    # 建图/判定安全边距


PHYS = JumpPhysics()


# ---------------- 解析公式 ----------------
def peak_height(p: JumpPhysics = PHYS) -> float:
    return (p.jump_vy0 ** 2) / (2.0 * p.gravity)


def peak_time(p: JumpPhysics = PHYS) -> float:
    return abs(p.jump_vy0) / p.gravity


def air_time_same_level(p: JumpPhysics = PHYS) -> float:
    return 2.0 * peak_time(p)


def max_span_same_level(speed_pct: float = 100.0, p: JumpPhysics = PHYS) -> float:
    return p.walk_speed * (speed_pct / 100.0) * air_time_same_level(p)


def landing_time_for_dy(dy: float, p: JumpPhysics = PHYS) -> Optional[float]:
    """跳起后落到相对高度 dy（屏幕坐标，向上为负）所需时间；无解返回 None。

    解 0.5*g*t² + v_y0*t - dy = 0，取正根。
    """
    a = 0.5 * p.gravity
    b = p.jump_vy0
    c = -dy
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    t1 = (-b + math.sqrt(disc)) / (2 * a)
    t2 = (-b - math.sqrt(disc)) / (2 * a)
    cands = [t for t in (t1, t2) if t > 0]
    return min(cands) if cands else None


def max_span_for_dy(dy: float, speed_pct: float = 100.0,
                    p: JumpPhysics = PHYS) -> Optional[float]:
    t = landing_time_for_dy(dy, p)
    if t is None:
        return None
    return p.walk_speed * (speed_pct / 100.0) * t


# ---------------- 离散步进仿真 ----------------
def simulate_jump(x0: float, y0: float, vx: float, vy0: Optional[float] = None,
                  p: JumpPhysics = PHYS, dt: float = 0.016,
                  max_t: float = 1.5) -> List[Tuple[float, float, float]]:
    """返回轨迹点 [(t, x, y)...]；y 为屏幕坐标（向下为正）。

    注：本项目不实现二段跳（那是飞侠技能），只模拟单跳 + 水平惯性。
    """
    vy = p.jump_vy0 if vy0 is None else vy0
    x, y = float(x0), float(y0)
    t = 0.0
    out: List[Tuple[float, float, float]] = []
    while t < max_t:
        x += vx * dt
        y += vy * dt
        vy += p.gravity * dt
        # 终端速度
        if vy > p.terminal_fall:
            vy = p.terminal_fall
        t += dt
        out.append((t, x, y))
    return out


def reach_test(x0: float, y0: float, vx: float, target_y: float,
               x_range: Tuple[float, float], p: JumpPhysics = PHYS,
               dt: float = 0.016) -> Tuple[bool, dict]:
    """跳跃能否落到目标高度且水平落在 [x1,x2]（含安全边距）。"""
    lo, hi = x_range
    lo += p.safety_margin
    hi -= p.safety_margin
    if hi <= lo:
        return False, {"reason": "目标平台太窄"}
    traj = simulate_jump(x0, y0, vx, p=p, dt=dt)
    # 先上升越过目标高度（y <= target_y），再下降回落穿过该高度时才算"落到平台上"
    above = False
    for (t, x, y) in traj:
        if not above and y <= target_y:
            above = True
        if above and y > target_y:
            ok = lo <= x <= hi
            return ok, {"t": round(t, 3), "x": round(x, 1), "y": round(y, 1),
                        "range": (round(lo, 1), round(hi, 1))}
    if above:
        return True, {"reason": "越过目标高度且未回落（视为可落上）"}
    return False, {"reason": "未到达目标高度"}


@dataclass
class JumpFeasibility:
    """起跳前动作可行性评估结果（C-364，纯计算，零阻塞）。"""
    ok: bool
    decision: str = "go"          # go | delay | brake | realign
    reason: str = ""
    delay_sec: float = 0.05


def evaluate_jump_feasibility(
    action: str,
    *,
    world_x: Optional[float] = None,
    vx: Optional[float] = None,
    confidence: float = 1.0,
    from_bounds: Optional[Tuple[float, float]] = None,
    aim_dir: Optional[str] = None,
    max_up_vx: float = 45.0,
    max_rope_vx: float = 40.0,
    max_opp_vx: float = 45.0,
    min_edge_margin: float = 10.0,
    min_confidence: float = 0.35,
) -> JumpFeasibility:
    """C-364：起跳前动作可行性评估（基于统一状态 `(world_x, vx, confidence)`）。

    - `JUMP_UP` / `JUMP_CLIMB_ROPE_UP`：置信度不足或横向余速未刹停时延后 1~2 帧或刹车；
    - `JUMP_LEFT` / `JUMP_RIGHT`：反向余速过大 → 刹车；或高速惯性 80ms 内将越出台沿
      `min_edge_margin` → 拦截延后/微修，防硬跳飞过头。
    """
    conf = float(confidence if confidence is not None else 1.0)
    if conf < float(min_confidence):
        return JumpFeasibility(
            ok=False,
            decision="delay",
            reason=f"定位置信度偏低({conf:.2f}<{min_confidence:.2f})",
            delay_sec=0.05,
        )

    act = str(action or "").upper()
    v = None if vx is None else float(vx)

    if act == "JUMP_UP":
        if v is not None and abs(v) > float(max_up_vx):
            dec = "brake" if abs(v) > 75.0 else "delay"
            return JumpFeasibility(
                ok=False,
                decision=dec,
                reason=f"JUMP_UP 横向余速未刹停(vx={v:+.0f}px/s)",
                delay_sec=0.05,
            )
        return JumpFeasibility(ok=True, decision="go", reason="ok")

    if act.startswith("JUMP_CLIMB"):
        if v is not None and abs(v) > float(max_rope_vx):
            dec = "brake" if abs(v) > 75.0 else "delay"
            return JumpFeasibility(
                ok=False,
                decision=dec,
                reason=f"抓绳前横向余速过大(vx={v:+.0f}px/s)",
                delay_sec=0.05,
            )
        return JumpFeasibility(ok=True, decision="go", reason="ok")

    if act.startswith(("JUMP_LEFT", "JUMP_RIGHT")):
        d = str(aim_dir or ("left" if act.startswith("JUMP_LEFT") else "right")).lower()
        if v is not None:
            if (d == "left" and v > float(max_opp_vx)) or (d == "right" and v < -float(max_opp_vx)):
                return JumpFeasibility(
                    ok=False,
                    decision="brake",
                    reason=f"{act} 反向余速过大(vx={v:+.0f}px/s)",
                    delay_sec=0.05,
                )
            if world_x is not None and from_bounds is not None:
                try:
                    x0, x1 = float(from_bounds[0]), float(from_bounds[1])
                    wx = float(world_x)
                    pred_wx = wx + v * 0.08
                    if d == "right" and v > float(max_up_vx):
                        if (x1 - pred_wx) < float(min_edge_margin) and (x1 - wx) >= 0.0:
                            return JumpFeasibility(
                                ok=False,
                                decision="realign",
                                reason=f"向右助跑惯性接近崖沿(余量 {x1 - pred_wx:.1f}px)",
                                delay_sec=0.05,
                            )
                    elif d == "left" and v < -float(max_up_vx):
                        if (pred_wx - x0) < float(min_edge_margin) and (wx - x0) >= 0.0:
                            return JumpFeasibility(
                                ok=False,
                                decision="realign",
                                reason=f"向左助跑惯性接近崖沿(余量 {pred_wx - x0:.1f}px)",
                                delay_sec=0.05,
                            )
                except (TypeError, ValueError, IndexError):
                    pass

    return JumpFeasibility(ok=True, decision="go", reason="ok")


def describe(p: JumpPhysics = PHYS) -> str:
    return (f"重力={p.gravity} 起跳速度={p.jump_vy0} 顶点高={peak_height(p):.1f}px "
            f"滞空={air_time_same_level(p):.3f}s 平地跨度@100%={max_span_same_level(100, p):.1f}px "
            f"@140%={max_span_same_level(140, p):.1f}px")
