"""path_executor.py - 【已弃用】阻塞式路径执行器，保留作对照参考

> 新代码请用 `src/engine/path_fsm.py`（`PathFSM`）：它把走位/跳跃/爬升全部改成
> 时间戳驱动的小状态，由 `ControlWorker` 40Hz 统一 tick，不再阻塞主循环。
> 本文件仅保留历史行为，方便回归对比。


边的动作类型（来自 `platform_graph.PlatformEdge.action`）：
  JUMP_CLIMB_ROPE_UP / JUMP_CLIMB_LADDER_UP  → 走到 ladder x，用 ClimbSession 抓爬
  JUMP_UP                                    → 走到 takeoff_x，原地跳（必要时带方向）
  JUMP_LEFT / JUMP_RIGHT                     → 走到 takeoff_x，方向+跳
  DOWN_JUMP                                  → 走到 trigger_x，方向+下+跳

设计原则（对齐 ARCHITECTURE.md 非阻塞四层）：
  执行器本身是**同步小步骤**，每步内部用世界坐标闭环；
  长动作（爬绳）委托给非阻塞 `ClimbSession`，调用方按 tick 推进。
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.jump_model import PHYS, reach_test


class PathExecutor:
    def __init__(self, graph, climber, world_fn: Callable, log: Callable[[str], None] = print,
                 run_log=None, max_replans: int = 4):
        self.graph = graph
        self.rc = climber
        self.world_fn = world_fn
        self.log = log
        self.rl = run_log
        self.max_replans = max_replans
        self.rc.world_fn = world_fn
        self.rc.graph = graph

    # ---------- 边的物理可行性（用跳跃模型验证，不可行的边直接重罚） ----------
    def edge_feasible(self, edge) -> bool:
        act = edge.action
        if act in ("JUMP_CLIMB_ROPE_UP", "JUMP_CLIMB_LADDER_UP", "DOWN_JUMP"):
            return True
        try:
            src = self.graph.nodes.get(edge.from_id)
            dst = self.graph.nodes.get(edge.to_id)
            if src is None or dst is None:
                return True
            tx = getattr(edge, "takeoff_x", None)
            if tx is None:
                tx = edge.trigger_x
            if tx is None:
                return True
            tx = float(tx)
            lo, hi = dst.x_min, dst.x_max
            if act == "JUMP_UP":
                ok, _info = reach_test(tx, src.y, 0.0, dst.y, (lo, hi))
                return ok
            if act in ("JUMP_LEFT", "JUMP_RIGHT"):
                vx = -PHYS.walk_speed if act == "JUMP_LEFT" else PHYS.walk_speed
                ok, _info = reach_test(tx, src.y, vx, dst.y, (lo, hi))
                return ok
            return True
        except Exception:
            return True

    prefer_rope: bool = True          # 实测跳跃落点不稳，优先走绳梯
    rope_bonus: float = 6.0           # 跳跃边的相对惩罚

    def edge_penalty(self, edge) -> float:
        """不可行的边重罚；同时（可选）给跳跃边加惩罚，让规划优先走绳梯。"""
        if not self.edge_feasible(edge):
            return 1000.0
        if self.prefer_rope and not edge.action.startswith("JUMP_CLIMB"):
            return self.rope_bonus
        return 0.0

    # ---------- 基础动作 ----------
    def platform_of(self, world):
        if world is None:
            return None
        try:
            return self.rc.platform_of(world)
        except Exception:
            return None

    def walk_to_x(self, target_x: float, tol: float = 14.0, timeout: float = 8.0) -> bool:
        t0 = time.time()
        last_x = None
        last_progress = time.time()
        while time.time() - t0 < timeout:
            wp = self.world_fn()
            if wp is None:
                time.sleep(0.05)
                continue
            d = target_x - wp[0]
            if abs(d) <= tol:
                return True
            # 卡死兜底：1.0s 无位移 → 方向+跳脱困
            if last_x is None or abs(wp[0] - last_x) > 3.0:
                last_x, last_progress = wp[0], time.time()
            elif time.time() - last_progress > 1.0:
                self.log("[path] 走位卡死 → 方向+跳脱困")
                key = "right" if d > 0 else "left"
                self.rc.drv.key_down(key)
                self.rc.drv.key_down(self.rc.jump_key)
                self.rc.drv.key_up(self.rc.jump_key)
                time.sleep(0.2)
                self.rc.drv.key_up(key)
                last_progress = time.time()
                continue
            key = "right" if d > 0 else "left"
            hold = max(0.10, min(0.45, abs(d) / 120.0))
            self.rc.drv.key_down(key)
            time.sleep(hold)
            self.rc.drv.key_up(key)
            time.sleep(0.05)
        return False

    def _jump(self, aim: Optional[str], air_hold: float = 0.22, down: bool = False):
        drv = self.rc.drv
        if down:
            drv.key_down("down")
            time.sleep(0.06)
        if aim:
            drv.key_down(aim)
            time.sleep(0.10)
        drv.key_down(self.rc.jump_key)
        time.sleep(0.09)
        drv.key_up(self.rc.jump_key)
        time.sleep(air_hold)
        if aim:
            drv.key_up(aim)
        if down:
            drv.key_up("down")

    def _climb(self, edge) -> bool:
        rope_x = float(edge.trigger_x)
        if not self.walk_to_x(rope_x, tol=12.0):
            self.log(f"[path] 走到绳/梯 x={rope_x:.0f} 未到位，仍尝试抓取")
        sess = ClimbSession(self.rc, ClimbCfg(), log=self.log)
        gap = None
        try:
            src = self.graph.nodes.get(edge.from_id)
            rope = self.graph.ladder_ropes.get(edge.ladder_id) if edge.ladder_id else None
            if src is not None and rope is not None:
                bottom = max(getattr(rope, "y1", src.y), getattr(rope, "y2", src.y))
                gap = float(src.y - bottom)
        except Exception:
            gap = None
        sess.start(rope_x, gap_px=gap)
        t_end = time.time() + 26.0
        while not sess.done and time.time() < t_end:
            sess.tick()
            time.sleep(0.02)
        if self.rl:
            self.rl.log("path_climb", edge=f"{edge.from_id}->{edge.to_id}",
                        ladder=edge.ladder_id, ok=sess.ok)
        return sess.ok

    def _ensure_grounded(self) -> bool:
        w0 = self.world_fn()
        if w0 is None:
            return False
        self.rc.drv.key_down("right")
        time.sleep(0.15)
        self.rc.drv.key_up("right")
        time.sleep(0.12)
        w1 = self.world_fn()
        if w1 is not None and abs(w1[0] - w0[0]) > 4.0:
            return True
        self.log("[path] 横向不可动（疑似挂绳）→ 方向+跳脱身")
        self.rc.drv.key_down("left")
        time.sleep(0.08)
        self.rc.drv.key_down(self.rc.jump_key)
        self.rc.drv.key_up(self.rc.jump_key)
        time.sleep(0.3)
        self.rc.drv.key_up("left")
        time.sleep(0.35)
        return True

    def exec_edge(self, edge) -> bool:
        act = edge.action
        start_pid = edge.from_id
        if act in ("JUMP_CLIMB_ROPE_UP", "JUMP_CLIMB_LADDER_UP"):
            ok = self._climb(edge)
            wp = self.world_fn()
            pid = self.platform_of(wp)
            self.log(f"[path] {start_pid}→{edge.to_id} 爬 {'成功' if ok else '失败'}，当前平台 #{pid}")
            return pid != start_pid

        if not self._ensure_grounded():
            return False
        tx = edge.takeoff_x if getattr(edge, "takeoff_x", None) is not None else edge.trigger_x
        if tx is not None:
            self.walk_to_x(float(tx), tol=12.0)
        if act == "JUMP_UP":
            self._jump(None, air_hold=0.12)
        elif act in ("JUMP_LEFT", "JUMP_RIGHT"):
            # 按住时长 = 需要位移 / 跑速（125px/s @100%），限制在 0.10~0.55s
            aim = "left" if act == "JUMP_LEFT" else "right"
            wp0 = self.world_fn()
            need = None
            try:
                if wp0 is not None and edge.landing_x is not None:
                    need = abs(float(edge.landing_x) - wp0[0])
            except Exception:
                need = None
            air = 0.22 if need is None else max(0.10, min(0.55, need / 125.0))
            self.log(f"[path] {act} 需要位移={None if need is None else round(need)}px → 按住 {air*1000:.0f}ms")
            self._jump(aim, air_hold=air)
        elif act == "DOWN_JUMP":
            self._jump(None, down=True)
        else:
            self.log(f"[path] 未知动作 {act}，按原地跳处理")
            self._jump(None, air_hold=0.12)
        time.sleep(0.45)
        wp = self.world_fn()
        pid = self.platform_of(wp)
        self.log(f"[path] {start_pid}→{edge.to_id} {act} 落点平台 #{pid}")
        return pid == edge.to_id

    def _recover_world(self, tries: int = 3) -> bool:
        """世界坐标丢失时（多为跑到地图边缘、小地图点被夹边/匹配失败）：
        先往回走一点，直到坐标恢复。"""
        for i in range(1, tries + 1):
            if self.world_fn() is not None:
                return True
            key = "left" if i % 2 == 1 else "right"
            hold = 0.8 * i
            self.log(f"[path] 世界坐标丢失 → 向 {key} 走 {hold:.1f}s 再试（第 {i} 次）")
            self.rc.drv.key_down(key)
            time.sleep(hold)
            self.rc.drv.key_up(key)
            time.sleep(0.3)
        return self.world_fn() is not None

    # ---------- 主流程 ----------
    def go_to(self, target_pid: int, expect_start: Optional[int] = None,
              map_probe=None) -> bool:
        """走到目标平台。若 `map_probe` 回调返回的地图 id 变化（=走到传送入口、被传送到下一张图），
        视为成功结束。"""
        for attempt in range(1, self.max_replans + 1):
            wp = self.world_fn()
            if map_probe is not None:
                try:
                    mid = map_probe()
                    if mid is not None and getattr(self, "_map_id0", None) is None:
                        self._map_id0 = mid
                except Exception:
                    pass
            if wp is None:
                if not self._recover_world():
                    self.log("[path] 无法恢复世界坐标，退出")
                    return False
                wp = self.world_fn()
                if wp is None:
                    continue
            cur = self.platform_of(wp)
            if cur is None:
                self.log("[path] 拿不到当前平台")
                return False
            if cur == target_pid:
                self.log(f"[path] 已在目标平台 #{target_pid}")
                return True
            path = self.graph.find_path(cur, target_pid,
                                        edge_penalty_fn=self.edge_penalty)
            if not path:
                self.log(f"[path] #{cur} → #{target_pid} 无路径")
                return False
            self.log(f"[path] 规划 {cur}→{target_pid}：{len(path)} 步 " +
                     " | ".join(f"{e.action}" for e in path))
            aborted = False
            for edge in path:
                # 关键护栏：执行前核对"当前平台 == 边的起点"，否则整条路径作废重规划
                wp_now = self.world_fn()
                cur_now = self.platform_of(wp_now)
                if cur_now != edge.from_id:
                    self.log(f"[path] 路径失效：当前平台 #{cur_now} ≠ 边起点 #{edge.from_id} → 重规划")
                    aborted = True
                    break
                if not self.edge_feasible(edge):
                    self.log(f"[path] 边不可行（物理校验失败）{edge.from_id}→{edge.to_id} {edge.action} → 重规划")
                    aborted = True
                    break
                if map_probe is not None:
                    try:
                        if map_probe() not in (None, self._map_id0):
                            self.log("[path] 地图已切换（走到传送入口）→ 视为到达目标")
                            return True
                    except Exception:
                        pass
                if not self.exec_edge(edge):
                    self.log(f"[path] 执行失败 {edge.from_id}→{edge.to_id} {edge.action} → 重规划")
                    aborted = True
                    break
                time.sleep(0.1)
            if aborted:
                continue
            wp = self.world_fn()
            cur2 = self.platform_of(wp)
            if cur2 == target_pid:
                self.log(f"[path] 到达目标平台 #{target_pid}（第 {attempt} 次尝试）")
                return True
            self.log(f"[path] 重规划：当前 #{cur2}，目标 #{target_pid}")
        return False
