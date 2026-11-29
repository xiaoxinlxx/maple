"""rope_router.py - 跨层路由：按"当前平台"动态选绳梯（替代静态链条）

流程：
    world(x,y) → 当前平台 id（地图 foothold 里 y 最接近的那个）
              → 从 graph.ladder_ropes 里找 bottom_platform == 当前 且 top 层更高的绳梯
              → 走到该绳梯 world x（一次长按）
              → RopeClimber.grab_rope() + climb_to_top()
              → 重新判定平台，继续下一段
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

from src.engine.jump_model import reach_test, PHYS


class RopeRouter:
    def __init__(self, graph, climber, world_fn: Callable[[], Optional[Tuple[float, float]]],
                 log: Callable[[str], None] = print, run_log=None):
        self.graph = graph
        self.rc = climber
        self.world_fn = world_fn
        self.log = log
        self.rl = run_log

    # ---------- 平台判定 ----------
    def current_platform(self, wx: float, wy: float) -> Optional[int]:
        cands = []
        for n in self.graph.nodes.values():
            if n.x_min - 8 <= wx <= n.x_max + 8:
                try:
                    sy = n.surface_y_at(wx)
                except Exception:
                    sy = n.y
                cands.append((abs(sy - wy), n.id, sy))
        if not cands:
            return None
        cands.sort()
        return cands[0][1]

    def next_rope_up(self, pid: Optional[int], wx: float) -> Optional[object]:
        """从当前平台向上走的绳梯（top 比 bottom 更高）。"""
        if pid is None:
            return None
        pool = []
        for r in self.graph.ladder_ropes.values():
            if r.bottom_platform_id != pid:
                continue
            top = self.graph.nodes.get(r.top_platform_id)
            bottom = self.graph.nodes.get(pid)
            if top is None or bottom is None:
                continue
            if top.y >= bottom.y:      # y 越小越高
                continue
            pool.append(r)
        if not pool:
            return None
        pool.sort(key=lambda r: abs(r.x - wx))
        return pool[0]

    def _find_source_platform(self, pid, wx: float, wy: float):
        """找"能平走过去、且带上行绳梯"的平台：优先同层，其次略低，代价含横向距离。"""
        have_up = {}
        for r in self.graph.ladder_ropes.values():
            top = self.graph.nodes.get(r.top_platform_id)
            bot = self.graph.nodes.get(r.bottom_platform_id)
            if top is None or bot is None or top.y >= bot.y:
                continue
            have_up.setdefault(r.bottom_platform_id, []).append(r)
        cur = self.graph.nodes.get(pid) if pid is not None else None
        best = None
        for pid2, ropes in have_up.items():
            if pid2 == pid:
                continue
            n = self.graph.nodes.get(pid2)
            if n is None:
                continue
            dy = (n.y - cur.y) if cur is not None else 0.0
            # 只能平走或往下走：比当前平台高 60px 以上的直接排除
            if dy < -60:
                continue
            cost = abs(n.center_x - wx) + abs(dy) * 4.0
            if best is None or cost < best[0]:
                best = (cost, pid2, n, ropes)
        return best

    def walk_to_world_x(self, target_x: float, tol: float = 22.0, tries: int = 3) -> bool:
        """按世界坐标横移：一次长按 → 核对残差 → 超差再补，最多 tries 轮。"""
        for i in range(1, tries + 1):
            wp = self.world_fn()
            if wp is None:
                time.sleep(0.05)
                continue
            d = target_x - wp[0]
            if abs(d) <= tol:
                self.log(f"[route] 横移到位 x={wp[0]:.0f} 目标={target_x:.0f} 残差={d:.0f}")
                return True
            key = "right" if d > 0 else "left"
            expect = 1.0 if d > 0 else -1.0

            def cond(_k=expect, _t=target_x):
                w2 = self.world_fn()
                if w2 is None:
                    return False
                return (_t - w2[0]) * _k <= 18.0

            self.log(f"[route] 横移第 {i} 轮 x={wp[0]:.0f} → {target_x:.0f}（差 {d:.0f}px）")
            self.rc.h.hold_until(self.rc.drv, key, cond,
                                 timeout=min(10.0, abs(d) / 100.0 + 1.2), poll=0.02)
            time.sleep(0.15)
        wp = self.world_fn()
        ok = wp is not None and abs(target_x - wp[0]) <= tol * 1.6
        self.log(f"[route] 横移结束 x={None if wp is None else round(wp[0])} 目标={target_x:.0f} → {'到位' if ok else '未到位'}")
        return ok

    # ---------- 向上跳（JUMP_UP） ----------
    def _find_jump_up_target(self, pid, wx: float):
        """找一块"比当前高 ≤70px、x 有重叠"的平台；优先选带上行绳梯的那块。"""
        cur = self.graph.nodes.get(pid) if pid is not None else None
        if cur is None:
            return None
        up_rope_pids = set()
        for r in self.graph.ladder_ropes.values():
            top = self.graph.nodes.get(r.top_platform_id)
            bot = self.graph.nodes.get(r.bottom_platform_id)
            if top is not None and bot is not None and top.y < bot.y:
                up_rope_pids.add(r.bottom_platform_id)
        best = None
        for n in self.graph.nodes.values():
            if n.id == pid:
                continue
            dy = cur.y - n.y            # >0 = 目标更高
            if dy < 10 or dy > 110:     # 粗略上限，精确判定交给仿真
                continue
            lo = max(cur.x_min, n.x_min)
            hi = min(cur.x_max, n.x_max)
            if hi - lo < 40:
                continue
            stand = max(lo + 20, min(hi - 20, n.center_x))
            # 用离散步进仿真判定：走到 stand 后起跳，能否落到目标平台
            vx = 1.0 if n.center_x >= stand else -1.0
            ok_stand, _i1 = reach_test(stand, cur.y, 0.0, n.y, (lo, hi))
            ok_run, _i2 = reach_test(stand, cur.y, vx * PHYS.walk_speed, n.y, (lo, hi))
            if not (ok_stand or ok_run):
                continue
            score = abs(stand - wx) + (0 if n.id in up_rope_pids else 400)
            if best is None or score < best[0]:
                best = (score, n, stand)
        return best

    def _can_move_horizontally(self, probe_dir: str = "right", sec: float = 0.15) -> bool:
        """按一小段方向键，看世界 x 是否变化 —— 判断"是否站在地面/是否挂在绳上"。"""
        w0 = self.world_fn()
        if w0 is None:
            return False
        self.rc.drv.key_down(probe_dir)
        time.sleep(sec)
        self.rc.drv.key_up(probe_dir)
        time.sleep(0.12)
        w1 = self.world_fn()
        if w1 is None:
            return False
        return abs(w1[0] - w0[0]) > 4.0

    def ensure_grounded(self, tries: int = 2) -> bool:
        """确保角色站在平台上（挂在绳上时横向不可动，需要方向+跳离开）。"""
        for i in range(1, tries + 1):
            if self._can_move_horizontally("right") or self._can_move_horizontally("left"):
                if i > 1:
                    self.log("[route] 已离开绳体，恢复横移")
                return True
            self.log(f"[route] 横向不可动（疑似挂绳）→ 方向+跳脱身 #{i}")
            self.rc.drv.key_down("right")
            time.sleep(0.10)
            self.rc.drv.key_down(self.rc.jump_key)
            time.sleep(0.09)
            self.rc.drv.key_up(self.rc.jump_key)
            time.sleep(0.30)
            self.rc.drv.key_up("right")
            time.sleep(0.35)
        return False

    def jump_up(self, target_node, stand_x: float, tries: int = 2) -> bool:
        """向上跳到 target_node：先确保站在地面 → 走到起跳点 → 方向+跳 → **验证 y 有上升**。"""
        if not self.ensure_grounded():
            self.log("[route] 仍无法横移，放弃向上跳")
            return False
        for i in range(1, tries + 1):
            if not self.walk_to_world_x(stand_x, tol=14.0):
                self.log(f"[route] 走向起跳点 {stand_x:.0f} 未到位（继续尝试）")
            wp = self.world_fn()
            if wp is None:
                return False
            y_before = wp[1]
            dx = target_node.center_x - wp[0]
            aim = "right" if dx > 0 else "left"
            # 方向 + 跳（重叠），并保持方向 0.25s 做空中位移
            self.rc.drv.key_down(aim)
            time.sleep(0.12)
            self.rc.drv.key_down(self.rc.jump_key)
            time.sleep(0.09)
            self.rc.drv.key_up(self.rc.jump_key)
            time.sleep(0.25)
            self.rc.drv.key_up(aim)
            # 验证：跳跃期间世界 y 必须下降（上升）≥20px
            rose = 0.0
            t0 = time.time()
            while time.time() - t0 < 0.6:
                wp2 = self.world_fn()
                if wp2 is not None and y_before - wp2[1] > rose:
                    rose = y_before - wp2[1]
                time.sleep(0.04)
            time.sleep(0.35)
            wp3 = self.world_fn()
            pid3 = self.current_platform(*wp3) if wp3 else None
            self.log(f"[route] 向上跳第 {i} 次：aim={aim} dx={dx:.0f} 上升={rose:.0f}px "
                     f"→ 平台#{pid3}")
            if self.rl:
                self.rl.log("jump_up", target=target_node.id, aim=aim, dx=round(dx, 1),
                            rose=round(rose, 1), landed_pid=pid3)
            if pid3 == target_node.id:
                return True
            if rose < 20:
                self.log("[route] 跳跃没生效（y 几乎没变）→ 先确保站地面再重试")
                if not self.ensure_grounded():
                    return False
        return False

    # ---------- 执行一段 ----------
    def climb_one(self) -> bool:
        wp = self.world_fn()
        if wp is None:
            self.log("[route] 拿不到世界坐标")
            return False
        wx, wy = wp
        pid = self.current_platform(wx, wy)
        rope = self.next_rope_up(pid, wx)
        if rope is None:
            # 先试"向上跳"：目标平台必须在跳跃高度内且 x 有重叠
            ju = self._find_jump_up_target(pid, wx)
            if ju is not None:
                _score, tnode, stand = ju
                self.log(f"[route] 平台#{pid} 无上行绳梯 → 向上跳到 平台#{tnode.id}"
                         f"（高差 {self.graph.nodes[pid].y - tnode.y:.0f}px, 起跳点 x={stand:.0f}）")
                if self.jump_up(tnode, stand):
                    return True
            cand = self._find_source_platform(pid, wx, wy)
            if cand is None:
                self.log(f"[route] 平台#{pid} 无上行绳梯，且找不到可去的源平台")
                return False
            dist, src_pid, src_node, src_ropes = cand
            self.log(f"[route] 平台#{pid} 无上行绳梯 → 走向源平台#{src_pid}"
                     f"（y={src_node.y}, 中心x={src_node.center_x}）")
            t0 = time.time()
            while time.time() - t0 < 14.0:
                wp = self.world_fn()
                if wp is None:
                    time.sleep(0.05)
                    continue
                d = src_node.center_x - wp[0]
                if abs(d) <= 30:
                    break
                key = "right" if d > 0 else "left"
                expect = 1.0 if d > 0 else -1.0

                def cond(_k=expect, _x=src_node.center_x):
                    w2 = self.world_fn()
                    if w2 is None:
                        return False
                    return (_x - w2[0]) * _k <= 30.0

                self.rc.h.hold_until(self.rc.drv, key, cond,
                                     timeout=min(8.0, abs(d) / 110.0 + 1.0), poll=0.02)
            wp = self.world_fn()
            if wp is None:
                return False
            pid = self.current_platform(*wp)
            wx, wy = wp
            rope = self.next_rope_up(pid, wx)
        self.log(f"[route] 当前平台#{pid} world=({wx:.0f},{wy:.0f}) → 目标 {None if not rope else f'{rope.kind_name}#{rope.id} x={rope.x}'}")
        if self.rl:
            self.rl.log("route_plan", pid=pid, world=(round(wx, 1), round(wy, 1)),
                        rope_id=(rope.id if rope is not None else None),
                        kind=(rope.kind_name if rope is not None else None),
                        rope_world_x=(float(rope.x) if rope is not None else None))
        if rope is None:
            return False

        # 走到绳梯 x（世界坐标闭环：一次长按 + 残差核对 + 最多 3 轮补走）
        if not self.walk_to_world_x(float(rope.x), tol=10.0):
            self.log(f"[route] 走不到绳梯#{rope.id} x={rope.x}，本次放弃")
            if self.rl:
                self.rl.log("route_walk_fail", rope_id=rope.id, rope_x=float(rope.x))
            return False

        ok = False
        for attempt in range(1, 3):
            self.walk_to_world_x(float(rope.x), tol=8.0)   # 世界坐标精对齐（比屏幕可靠）
            self.rc.align_to_rope(tol=14)
            ok = self.rc.grab_and_climb()
            if ok:
                break
            self.log(f"[route] 第 {attempt} 次抓爬失败，世界坐标精对齐后重试")
            self.walk_to_world_x(float(rope.x), tol=6.0)
            time.sleep(0.2)
        if self.rl:
            self.rl.log("route_grab", pid=pid, rope_id=rope.id, kind=rope.kind_name,
                        rope_world_x=float(rope.x), world=wp, ok=bool(ok))
        # 兜底：抓爬判定失败，但平台确实变高了 → 视为成功
        if not ok:
            wp_chk = self.world_fn()
            pid_chk = self.current_platform(*wp_chk) if wp_chk else None
            n_old = self.graph.nodes.get(pid)
            n_new = self.graph.nodes.get(pid_chk) if pid_chk is not None else None
            if n_new is not None and n_old is not None and n_new.y < n_old.y - 40:
                self.log(f"[route] 抓爬判失败，但平台 #{pid}→#{pid_chk} 已变高 → 视为成功")
                ok = True
        if not ok:
            return False
        wp2 = self.world_fn()
        if self.rl:
            self.rl.log("route_arrive", world=wp2,
                        platform=self.current_platform(*wp2) if wp2 else None)
        return True
