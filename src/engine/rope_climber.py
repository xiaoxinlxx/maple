"""rope_climber.py - 抓绳/爬绳/下绳（实测通过的按键序列）

2026-11-28 实测结论（射手训练场1 / 104040000）：
  - 对齐：主视口绳索列 → **角色锚点 x**（不能对齐屏幕中心，镜头有 ~33px 偏移）
  - 抓绳：**先按住 UP（约 0.18s 预按），再按跳跃键** —— 角色在上升段吸附绳索
    （实测锚点 y 462 → 366，截图确认角色挂在绳上）
  - 爬升：按住 UP / DOWN
  - 下绳：按住方向键 + 跳跃键（离开绳体落到平台）

用法：
    rc = RopeClimber(driver, cap, locator, log=print)
    rc.align_to_rope()        # -> bool，对齐到脚下最近的绳索列
    rc.grab()                 # -> bool，预按 UP + 跳
    rc.climb(seconds=1.5)     # 向上爬
    rc.descend(seconds=1.0)   # 向下爬
    rc.down_jump("right")     # 跳离绳索
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable, Optional

from src.vision.rope_vision import find_rope_columns
try:
    from src.vision.ladder_vision import find_ladder_columns as _find_ladder
except Exception:
    _find_ladder = None
try:
    from src.vision.ladder_vision import find_ladder_columns
except Exception:
    find_ladder_columns = None
from src.core.humanize import Humanizer, trunc_gauss


class RopeClimber:
    def __init__(self, driver, cap, locator=None, jump_key: str = "space",
                 log: Callable[[str], None] = print, run_log=None, world_fn=None):
        self.drv = driver
        self.cap = cap
        # 默认用"自己的名字条"定位（比称号条唯一，实测 8/8 帧锚点不变）
        if locator is None:
            import os
            tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "assets", "templates")
            # C-183：模板整合 —— 只维护 player_nametag.png + hat_left/right.png 三张，
            # 与 VisionWorker 的主定位读同一套（换客户端只裁一遍）。
            # 这里仍用 HeroLocator：它有"铭牌被遮 → 帽子兜底 + 判朝向"两件事，
            # 爬绳贴在绳上时铭牌经常被绳/UI 遮住，正需要这条兜底。
            if any(os.path.isfile(os.path.join(tdir, f))
                   for f in ("player_nametag.png", "nameplate.png")):
                from src.vision.hero_locator import HeroLocator
                locator = HeroLocator(tdir)      # 铭牌 + 帽子(左右) 定位
            else:
                nb = os.path.join(tdir, "player_namebar.png")
                if os.path.isfile(nb):
                    from src.vision.namebar_locator import NamebarLocator
                    locator = NamebarLocator(nb)
        self.loc = locator
        self.jump_key = jump_key
        self.log = log
        self._prev_anchor = None
        self.h = Humanizer()          # 拟人化节奏
        self.rl = run_log              # 结构化日志（RunLogger）
        self.world_fn = world_fn
        self.rope_world_x = None      # 当前目标绳的世界 X（外部注入）
        self.graph = None            # 由外部注入，用于判断是否贴近地图边界
        # C-173：控制环**禁止**同步抓帧。绑定 frame_fn 后一律复用它给的"最新帧"
        # （由 VisionWorker 产出），只有测试/离线场景 frame_fn 为空时才自己抓。
        self.frame_fn = None         # 可选：() -> BGR frame 或 None
        # C-173：可选的后台感知结果（RopeSensor），提供
        #   latest = (ts, anchor, rope, world, cols_head)
        self.sensor = None
        # 跳跃物理（所有者实测：高度 75~85px，平地跑跳水平 120~150px）
        self.jump_cfg = {"height_px": 75, "air_sec": 0.555,
                         "span_same_level_px": 120, "span_diagonal_px": 80,
                         "drop_margin_px": 18}       # () -> (world_x, world_y)：跑跳门控用世界坐标
        self._cur_dir = None
        self._use_prev = True

    # ---------- 观测 ----------
    def grab_frame(self):
        """取当前帧：优先复用视觉线程的最新帧，绝不在这里抓屏（C-173）。

        控制环 tick 里调用 `cap.capture_frame()` 会与 VisionWorker 抢同一把采集锁，
        实测一次能阻塞 300ms+（日志 tick 最大=344.51ms），40Hz 控制循环直接被拖死。
        """
        fn = self.frame_fn
        if fn is not None:
            try:
                f = fn()
                if f is not None:
                    return f
            except Exception:
                pass
        if self.cap is None:
            return None
        return self.cap.capture_frame()

    def _frame_anchor_rope(self, frame=None, use_prev=None):
        """一帧内取 (frame, anchor, rope)。

        `use_prev`（C-201）：显式控制是否用上一帧位置做窗口跟踪。默认跟随
        `self._use_prev`；后台感知线程在发现"世界坐标在动、锚点却一动不动"
        （典型是误锁到静态铭牌样式物体）时会传 False，强制走全局多峰值搜索。
        """
        if frame is None:
            frame = self.grab_frame()
        f = frame
        if f is None:                        # 采集器未绑定/没帧时降级，不抛异常打断控制线程
            return None, None, None
        _use_prev = self._use_prev if use_prev is None else bool(use_prev)
        try:
            a = self.loc.find(f, prev=self._prev_anchor if _use_prev else None)
        except TypeError:
            a = self.loc.find(f)
        anchor = a.anchor if a.matched else None
        if anchor is not None:
            self._prev_anchor = anchor
        # 角色身体会把绳索挡断 → 只在头顶上方找（参考 08 的"头顶安全搜索区"思路）
        y2 = (anchor[1] - 40) if anchor is not None else 470
        cols = find_rope_columns(f, y1=60, y2=max(120, y2))
        if not cols:
            # 头顶带找不到时放宽到"身体附近"：站在绳底时绳子可见段可能很短
            cols = find_rope_columns(f, y1=60, y2=int(anchor[1]) + 20 if anchor is not None else 470)
        rope = None
        if cols and anchor is not None:
            rope = min(cols, key=lambda c: abs(c.x - anchor[0]))
        elif cols:
            rope = cols[0]
        # 绳索检测器识别不了梯子（实测同帧只找到远处绳索列）→ 用梯子模板兜底
        if rope is None and _find_ladder is not None:
            try:
                lad = _find_ladder(f, y1=40, y2=max(120, y2))
            except Exception:
                lad = []
            if lad and anchor is not None:
                rope = min(lad, key=lambda c: abs(c.x - anchor[0]))
        return f, anchor, rope

    def anchor(self) -> Optional[tuple]:
        _f, a, _r = self._frame_anchor_rope()
        return a

    # ---------- 对齐 ----------
    def hold_until(self, key: str, condition, timeout: float = 6.0,
                   poll: float = 0.025, brake: float = 0.0) -> bool:
        """**一次按住方向键**，直到 condition() 为真（或超时）再松开。

        这样发出的是一条连续的长按（拟人），而不是高频"按→松→按→松"。
        brake：提前量（像素/条件提前量由 condition 自己处理，这里只做时间平滑）。
        """
        self.drv.key_down(key)
        t0 = time.time()
        ok = False
        try:
            while time.time() - t0 < timeout:
                if condition():
                    ok = True
                    break
                time.sleep(poll)
        finally:
            self.drv.key_up(key)
        return ok

    def align_to_rope(self, tol: int = 8, timeout: float = 8.0,
                      lag_brake: float = 14.0) -> bool:
        lag_brake = trunc_gauss(lag_brake, 3.0, 8.0, 22.0)   # 刹车点每次不同
        """一次长按走到绳下（拟人：按住→松开，绝不高频点按）。

        松开提前量 `lag_brake`：观测有 ~0.115s 延迟，速度 125px/s 时约 14px，
        所以当 |Δx| ≤ lag_brake 就松手，避免冲过头。
        """
        _f, anchor, rope = self._frame_anchor_rope()
        # 同样用"目标绳世界X预测屏幕列"来选绳，避免选到别的绳
        if _f is not None and anchor is not None and self.rope_world_x is not None and self.world_fn:
            from src.vision.rope_vision import find_rope_columns
            wp = self.world_fn()
            if wp is not None:
                cols = find_rope_columns(_f, y1=40, y2=max(120, anchor[1] - 40))
                if cols:
                    expect_x = anchor[0] + (self.rope_world_x - wp[0])
                    pick = min(cols, key=lambda c: abs(c.x - expect_x))
                    if abs(pick.x - expect_x) <= 60:
                        rope = pick
                    else:
                        self.log(f"[rope] 目标绳不在视野（期望 x={expect_x:.0f}，最近列 {pick.x}）→ 先走位")
                        rope = None
        if anchor is None or rope is None:
            return False
        d = rope.x - anchor[0]
        if abs(d) <= tol:
            self.log(f"[rope] 已对齐 d={d}")
            return True
        key = "right" if d > 0 else "left"
        expect = 1.0 if d > 0 else -1.0
        budget = abs(d) / 110.0 + 0.6

        def cond():
            _f2, a2, r2 = self._frame_anchor_rope()
            if a2 is None or r2 is None:
                return False
            dd = (r2.x - a2[0]) * expect
            return dd <= lag_brake

        ok = self.h.hold_until(self.drv, key, cond, timeout=min(6.0, budget), poll=0.02)
        _f3, a3, r3 = self._frame_anchor_rope()
        d3 = None if (a3 is None or r3 is None) else (r3.x - a3[0])
        self.log(f"[rope] 长按对齐结果 d={d3}（目标 |d|≤{tol}）")
        return ok and d3 is not None and abs(d3) <= max(tol, lag_brake)

    # ---------- 抓绳 ----------
    def grab(self, prehold: float = 0.18, verify_sec: float = 0.5,
             rope=None) -> bool:
        """抓绳/梯：**落地绳按住↑即可，悬空绳要先↑再跳**。

        - 落地绳（绳底贴地，`|脚底y − 绳底y| ≤ 14`）→ 走过去直接按住 ↑；
        - 悬空绳（绳底在脚上方）→ 先按住 ↑ 不松，再按跳；
        - 判据：结束时**明显高于起点**才算抓稳（爬到一半有浮动是正常的）。
        """
        if rope is None:
            _f, _a, rope = self._frame_anchor_rope()

        def _judge(y0, samples):
            ys = [y0] + samples
            final_y = ys[-1]
            lowest = min(ys)
            return (y0 - final_y) >= 20 and final_y <= lowest + 30

        before = self.anchor()
        if before is None:
            self.log("[rope] 抓绳前取不到锚点")
            return False
        y0 = before[1]

        grounded = False
        if rope is not None:
            gap = y0 - rope.bottom_y          # 绳底相对脚底：>0 表示绳底在脚上方
            grounded = gap <= 14
            self.log(f"[rope] 抓取方式={'落地绳(按住↑)' if grounded else '悬空绳(↑+跳)'}"
                     f"（绳底差 {gap}px）")
            if self.rl:
                self.rl.log("grab_mode", mode="grounded" if grounded else "airborne", gap=gap)

        def _sample(sec):
            out = []
            t0 = time.time()
            while time.time() - t0 < sec:
                time.sleep(0.08)
                a = self.anchor()
                if a is not None:
                    out.append(a[1])
            return out

        if grounded:
            # 落地绳：只按住 ↑
            self.drv.key_down("up")
            samples = _sample(verify_sec)
            self.drv.key_up("up")
            time.sleep(0.12)
            if _judge(y0, samples):
                self.log(f"[rope] 落地绳抓取成功：y {y0} -> {samples[-1] if samples else None}")
                if self.rl:
                    self.rl.log("grab_result", mode="grounded", ok=True, y0=y0,
                                y1=samples[-1] if samples else None)
                return True
            self.log(f"[rope] 落地绳按住↑没上去（{[y0] + samples}），改试 ↑+跳")

        # 悬空绳（或落地绳兜底）：先按住 ↑，再跳（重叠期）
        self.drv.key_down("up")
        time.sleep(trunc_gauss(prehold, 0.02, 0.14, 0.24))
        self.drv.key_down(self.jump_key)
        time.sleep(self.h.dwell())
        self.drv.key_up(self.jump_key)
        samples = _sample(verify_sec)
        self.drv.key_up("up")
        time.sleep(0.12)
        ok = _judge(y0, samples)
        # 「抓住」≠「挂稳」：再按住 ↑ 0.45s，若还能继续上升才算真挂上
        if ok:
            y_before_confirm = samples[-1] if samples else y0
            self.drv.key_down("up")
            more = _sample(0.45)
            self.drv.key_up("up")
            time.sleep(0.1)
            rose_more = (y_before_confirm - min(more)) if more else 0
            if rose_more < 12:
                self.log(f"[rope] 抓取存疑：按住↑后只再上升 {rose_more}px → 判为没挂稳")
                ok = False
            else:
                self.log(f"[rope] 挂稳确认：继续上升 {rose_more}px")
        self.log(f"[rope] 抓绳 {'成功' if ok else '没抓到'}：y {y0} -> "
                 f"{samples[-1] if samples else None}（样本 {[y0] + samples}）")
        if self.rl:
            self.rl.log("grab_result", mode="airborne", ok=ok, y0=y0,
                        y1=samples[-1] if samples else None, samples=[y0] + samples)
        return ok

    # ---------- 爬升 / 下降 ----------
    def climb(self, seconds: float = 1.5, stop_check: Optional[Callable[[], bool]] = None):
        self.drv.key_down("up")
        t0 = time.time()
        try:
            while time.time() - t0 < seconds:
                time.sleep(0.1)
                if stop_check is not None and stop_check():
                    break
        finally:
            self.drv.key_up("up")

    def _rope_above_head(self, expect_x=None, tol: int = 34, frame=None):
        """检测头顶是否还有绳索列（用当前帧）。爬到绳顶时绳子会从头顶消失。

        C-173：优先消费后台感知线程算好的 `cols_head`（纯比较，微秒级）；
        没有 sensor 时才回退到"拿帧 → 定位 → 列扫描"的同步路径。
        """
        from src.vision.rope_vision import find_rope_columns
        cols = None
        sens = self.sensor
        if sens is not None and getattr(sens, "latest", None) is not None:
            try:
                _ts, _a, _r, _w, cols = sens.latest
            except Exception:
                cols = None
            if cols is not None:
                if not cols:
                    return False
                if expect_x is None:
                    return True
                return any(abs(c.x - expect_x) <= tol for c in cols)
        if frame is None:
            frame = self.grab_frame()
        f = frame
        if f is None:                        # 采集器未绑定/无帧 → 返回未知，交由 FSM 走超时分支
            return None
        a = self.loc.find(f)
        anchor = a.anchor if a.matched else None
        if anchor is None:
            return None
        y2 = max(120, anchor[1] - 40)
        cols = find_rope_columns(f, y1=40, y2=y2, min_ratio=0.25)
        if not cols:
            return False
        if expect_x is None:
            return True
        return any(abs(c.x - expect_x) <= tol for c in cols)

    def platform_of(self, world, prefer_pid=None, to_id=None):
        """按 foothold 判定所在平台 id（供非阻塞 FSM 的 VERIFY 相位用）。

        C-168：改走 `src/engine/platform_resolve.py`，与 `MinimapLocator._resolve_platform()`
        同一套规则 —— 之前这里**没有最大残差上限**，跳跃/下落途中 y 落在两层之间时会
        直接翻到相邻层（本图 #6/#7 层高差仅 64px），制造"假掉层"并触发无谓的 RECOVER。
        现在：残差超限就返回 None，"上一平台还在一两层内"时返回 `prefer_pid`（沿用）。
        """
        if self.graph is None or world is None:
            return None
        wx, wy = world
        foot = float(getattr(self, "feet_offset_world", 38.0))
        try:
            from src.engine.platform_resolve import resolve_platform
            hit = resolve_platform(self.graph, float(wx), float(wy), foot_offset=foot,
                                   prefer_pid=prefer_pid, to_id=to_id)
            return None if hit is None else int(hit.pid)
        except Exception:
            pass
        # 兜底（platform_resolve 不可用）：保持旧语义，但要带上最大残差保护
        wy = wy + foot
        cands = []
        for n in self.graph.nodes.values():
            if n.x_min - 8 <= wx <= n.x_max + 8:
                try:
                    sy = n.surface_y_at(wx)
                except Exception:
                    sy = n.y
                span = float(n.x_max - n.x_min)
                cands.append((abs(sy - wy), -span, n.id))
        if not cands:
            return None
        cands.sort()
        best = cands[0]
        if best[0] > 60.0:
            return None
        near = [c for c in cands if c[0] <= best[0] + 12.0]
        return min(near, key=lambda c: (c[1], c[0]))[2]

    def grab_and_climb(self, rope=None, mode: str = "auto",
                       max_sec: float = 14.0, stall_sec: float = 1.3,
                       min_rise: int = 45, warmup: float = 1.2) -> bool:
        """**抓绳与爬升合并为一次连续按住 ↑**（关键：中途绝不松开）。

        之前 grab() 采样完就松手，角色会顺着绳滑回原处（实测样本
        `[455, 397, 394, 454]` —— 升了 60px 又滑下来）。这里全程不松 UP，
        直到"连续 stall_sec 无新高 + 已上升 min_rise"才松手。
        """
        if rope is None:
            _f, _a, rope = self._frame_anchor_rope()
        a0 = self.anchor()
        if a0 is None:
            self.log("[rope] 取不到锚点")
            return False
        y0 = a0[1]
        grounded = False
        gap = None
        if rope is not None:
            gap = y0 - rope.bottom_y
            grounded = gap <= 14
            # 用"绳在屏幕上的可视长度"动态定最小爬升量：至少爬满绳长的 75%
            rope_len = max(60, int(rope.bottom_y - rope.top_y))
            min_rise = max(min_rise, min(90, int(rope_len * 0.35)))   # 保守：绳长的 35%
            self.log(f"[rope] 绳可视长度={rope_len}px → 最小爬升要求={min_rise}px")
        use_jump = (mode == "jump") or (mode == "auto" and not grounded)
        self.log(f"[rope] 连续抓爬：方式={'↑+跳' if use_jump else '按住↑'}"
                 f"（绳底差 {gap}）")
        if self.rl:
            self.rl.log("grab_climb_start", y0=y0, gap=gap, use_jump=use_jump)

        # 一次连续按住 UP：需要跳时在 UP 未松开时按跳（重叠期）
        self.drv.key_down("up")
        t0 = time.time()
        best = y0
        samples = []
        start_wy = None
        best_wy = None
        if self.world_fn is not None:
            try:
                wp0 = self.world_fn()
                start_wy = None if wp0 is None else float(wp0[1])
                best_wy = start_wy
            except Exception:
                start_wy = best_wy = None
        last_progress = time.time()
        try:
            if use_jump:
                # 斜跳上绳：起跳同时按住朝绳的方向键，靠空中位移补掉水平残差
                aim = None
                cur = self.anchor()
                if rope is not None and cur is not None:
                    dx = rope.x - cur[0]
                    if 6 < abs(dx) <= 30:      # 只做小幅空中补正；差太多应该先走过去
                        aim = "right" if dx > 0 else "left"
                        self.drv.key_down(aim)
                        self.log(f"[rope] 斜跳补正：按住 {aim}（水平差 {dx:.0f}px）")
                        if self.rl:
                            self.rl.log("air_steer", dir=aim, dx=round(dx, 1))
                time.sleep(trunc_gauss(0.18, 0.02, 0.14, 0.24))
                self.drv.key_down(self.jump_key)
                time.sleep(self.h.dwell())
                self.drv.key_up(self.jump_key)
                if aim:
                    time.sleep(0.18)          # 空中继续带方向
                    self.drv.key_up(aim)
            expect_x = None
            if rope is not None:
                expect_x = rope.x
            poll = 0
            while time.time() - t0 < max_sec:
                time.sleep(0.1)
                poll += 1
                a = self.anchor()
                if a is None:
                    continue
                # 爬升量必须用**世界 y** 衡量：镜头跟随会让屏幕 y 很快饱和
                wy_now = None
                if self.world_fn is not None:
                    try:
                        wp = self.world_fn()
                        wy_now = None if wp is None else float(wp[1])
                    except Exception:
                        wy_now = None
                if wy_now is not None:
                    if best_wy is None or wy_now < best_wy - 1:
                        best_wy = wy_now
                        last_progress = time.time()
                elif a[1] < best - 1:
                    best = a[1]
                    last_progress = time.time()
                elapsed = time.time() - t0
                if self.rl and len(samples) < 60:
                    samples.append((round(elapsed, 2), a[1], round(best - a[1], 1)))
                # 主判据：绳子从头顶消失 = 已到绳顶（每 3 次采样查一次，省算力）
                rose_w = (start_wy - best_wy) if (start_wy is not None and best_wy is not None) else (y0 - best)
                if elapsed > warmup and poll % 3 == 0:
                    vis = self._rope_above_head(expect_x)
                    if vis is False and rose_w >= min_rise:
                        self.log(f"[rope] 绳索已从头顶消失（已上升 {y0 - best}px）→ 判定到顶")
                        if self.rl:
                            self.rl.log("climb_top_by_rope_gone", rise=y0 - best)
                        break
                if (elapsed > warmup and rose_w >= min_rise
                        and (time.time() - last_progress) >= stall_sec):
                    self.log(f"[rope] 连续 {stall_sec}s 无新高（已上升 {y0 - best}px）→ 判定到顶")
                    break
        finally:
            self.drv.key_up("up")
            time.sleep(0.15)

        rise_w = (start_wy - best_wy) if (start_wy is not None and best_wy is not None) else None
        rise = int(rise_w) if rise_w is not None else (y0 - best)
        ok = rise >= min_rise
        self.log(f"[rope] 连续抓爬{'成功' if ok else '失败'}：y {y0} -> {best}（上升 {rise}px）")
        if self.rl:
            self.rl.log("grab_climb_result", ok=ok, y0=y0, best=best, rise=rise,
                        after=self.anchor(), samples=samples[-40:])
        return ok

    def climb_to_top(self, max_sec: float = 10.0, stall_sec: float = 0.8,
                     min_rise: int = 45, warmup: float = 1.2) -> Optional[int]:
        """按住 ↑ 一路爬，到顶立刻松手。

        判定改成三重门控（修复"刚吸附就判到顶"）：
          - 前 `warmup` 秒不判到顶（吸附后会有短暂停顿）；
          - 必须已相对起点上升 ≥ `min_rise`；
          - 连续 `stall_sec` 没有新高，才认为到顶/卡住。
        """
        a0 = self.anchor()
        start_y = a0[1] if a0 else None
        self.drv.key_down("up")
        t0 = time.time()
        last_y = None
        best_y = None
        last_progress = time.time()
        try:
            while time.time() - t0 < max_sec:
                time.sleep(0.1)
                a = self.anchor()
                if a is None:
                    continue
                y = a[1]
                if best_y is None or y < best_y - 1:
                    best_y = y
                    last_progress = time.time()
                last_y = y
                elapsed = time.time() - t0
                rose = (start_y - best_y) if start_y is not None else 0
                if elapsed > warmup and rose >= min_rise and (time.time() - last_progress) >= stall_sec:
                    break
                if start_y is not None and y > start_y + 30:
                    self.log(f"[rope] 爬升中途滑落（y {start_y} -> {y}），提前结束")
                    break
        finally:
            self.drv.key_up("up")
            time.sleep(0.15)
        rose = (start_y - best_y) if (start_y is not None and best_y is not None) else None
        self.log(f"[rope] 爬到顶：起点 y={start_y} 最高 y={best_y} 上升={rose}"
                 f"（松手后 {self.anchor()}）")
        if self.rl:
            self.rl.log("climb_top", start_y=start_y, best_y=best_y, rise=rose,
                        after=self.anchor())
        return best_y

    def descend(self, seconds: float = 1.0):
        self.drv.key_down("down")
        time.sleep(seconds)
        self.drv.key_up("down")


    # ================= 跑跳（利用惯性）抓绳 =================
    # 物理参数取自参考 SKILL.md / physics_profile：gravity=2000, jump_vy0=555, walk vmax=125
    GRAVITY = 2000.0
    JUMP_VY0 = 555.0
    VMAX = 125.0

    def _capture_sec(self, rise: float) -> float:
        """跳跃上升段与绳底相交的时刻（参考 _run_jump_capture_time 的公式与夹取区间）。"""
        rise = max(0.0, float(rise))
        if rise <= 32.0:
            rise_needed, lo, hi = 42.0, 0.15, 0.22
        else:
            rise_needed = rise
            blend = min(1.0, (rise - 32.0) / 16.0)
            lo = 0.15 + (0.08 - 0.15) * blend
            hi = 0.22 + (0.26 - 0.22) * blend
        disc = max(0.0, self.JUMP_VY0 ** 2 - 2.0 * self.GRAVITY * rise_needed)
        cross = (self.JUMP_VY0 - math.sqrt(disc)) / self.GRAVITY if rise_needed > 0 else 0.12
        return max(lo, min(hi, cross))

    def _takeoff_point(self, anchor, rope, build_sec: float):
        """返回 (起跳点屏幕X, 预测水平位移, 抓取时刻)。

        水平位移改用**实测跳跃物理**：平地跑跳约 120px、斜上跳缩短到约 80px
        （所有者实测：高度 75~85px、平地 120~150px、抬高 50~65px 时 60~90px）。
        抓取时刻仍按竖直间隙用 `_capture_sec` 反推。
        """
        rise = anchor[1] - rope.bottom_y
        cap_sec = self._capture_sec(rise)
        span = float(self.jump_cfg["span_same_level_px"])
        if rise > 40:      # 绳底高 = 需要往上跳，水平跨度按斜上跳缩短
            span = float(self.jump_cfg["span_diagonal_px"])
        # 按抓取时刻占整个滞空的比例折算水平位移
        air = max(0.1, float(self.jump_cfg["air_sec"]))
        disp = span * min(1.0, (0.02 + cap_sec) / air)
        # 所有者反馈："一直按着 UP 说明起跳晚了" → 起跳点整体前移一个提前量
        lead = float(self.jump_cfg.get("runjump_lead_px", 26.0))
        disp += lead
        return rope.x - disp, disp, cap_sec

    def run_jump_grab(self, direction: str = "right", gate: float = 12.0,
                      build_sec: float = 0.35, timeout: float = 12.0) -> bool:
        """跑动中起跳抓绳。

        **重要**：镜头跟随角色，跑动时角色在屏幕上的 X 几乎不动（实测 vx≈0），
        所以速度与落点必须用**世界坐标**算；没有世界坐标时才退回屏幕坐标。
        """
        from collections import deque
        t0 = time.time()
        self._use_prev = False
        hist = deque()
        start_wx = None
        self.drv.key_down(direction)
        committed = False
        y_before = None
        vx = 0.0
        try:
            while time.time() - t0 < timeout:
                now = time.time()
                _f, anchor, rope = self._frame_anchor_rope()
                wx = None
                if self.world_fn is not None:
                    try:
                        wp = self.world_fn()
                        wx = None if wp is None else float(wp[0])
                    except Exception:
                        wx = None
                if wx is None:
                    time.sleep(0.03)
                    continue
                hist.append((now, wx))
                while len(hist) > 1 and now - hist[0][0] > 0.35:
                    hist.popleft()
                if len(hist) >= 2 and now - hist[0][0] >= 0.12:
                    vx = (wx - hist[0][1]) / (now - hist[0][0])
                sign = 1.0 if direction == "right" else -1.0
                if start_wx is None:
                    start_wx = wx
                run_dist = (wx - start_wx) * sign
                speed_ok = vx * sign >= 0.75 * self.VMAX and run_dist >= 30.0
                # 目标绳的世界 X：优先用调用方给的，否则用屏幕列 + 世界坐标反算
                rope_w = self.rope_world_x
                if rope_w is None or rope is None or anchor is None:
                    time.sleep(0.03)
                    continue
                # 用世界坐标预测抓取时刻的落点
                rise = anchor[1] - rope.bottom_y
                cap_sec = self._capture_sec(rise)
                pred_w = wx + sign * max(abs(vx), 1.0) * (0.02 + cap_sec)
                err = rope_w - pred_w
                if self.rl:
                    self.rl.log("runjump_gate_world", wx=round(wx, 1), vx=round(float(vx), 1),
                                pred_w=round(pred_w, 1), err=round(float(err), 1),
                                cap=round(cap_sec, 3), speed_ok=bool(speed_ok))
                if speed_ok and abs(err) <= gate:
                    committed = True
                    y_before = anchor[1]
                    self.drv.key_down("up")
                    time.sleep(trunc_gauss(0.03, 0.01, 0.01, 0.06))
                    self.drv.key_down(self.jump_key)
                    time.sleep(self.h.dwell())
                    self.drv.key_up(self.jump_key)
                    time.sleep(cap_sec + 0.25)
                    self.drv.key_up("up")
                    time.sleep(0.3)
                    break
                time.sleep(0.025)
        finally:
            self.drv.key_up(direction)
            self._use_prev = True
        after = self.anchor()
        ok = bool(committed and after is not None and y_before is not None
                  and (y_before - after[1]) > 40)
        self.log(f"[rope] 跑跳抓绳 {'成功' if ok else '失败'}"
                 f"（committed={committed}, vx≈{vx:.0f}, y {y_before} -> {after[1] if after else None}）")
        if self.rl:
            self.rl.log("runjump_result", ok=ok, committed=committed,
                        vx=round(float(vx), 1), y0=y_before,
                        y1=(after[1] if after else None))
        return ok

    def run_up_to_rope(self, direction: str = "auto", build_sec: float = 0.35,
                       tol: float = 12.0, timeout: float = 20.0) -> bool:
        """跑到起跳点后跑跳抓绳；**已越过绳轴才回撤**（参考规则）。

        决策顺序：
          1. |Δx| ≤ 8px                → 站位跳（成功率最高）
          2. 已越过绳轴 > 吸附窗(18px) → 回撤到起跳点再跑
          3. 否则                      → 直接起跑，边跑边判，命中窗口起跳
        跑跳失败时再兜底一次：贴到 ±8px 内改成站位跳。
        """
        _f, anchor, rope = self._frame_anchor_rope()
        if anchor is not None and rope is None:
            # 视野里没有绳索列：沿平台小幅搜索（每步 200ms 连续走，不用碎步）
            for step in range(1, 7):
                need = "right" if step % 2 == 1 else "left"
                self.drv.key_down(need); time.sleep(0.22); self.drv.key_up(need)
                time.sleep(0.12)
                _f, anchor, rope = self._frame_anchor_rope()
                if rope is not None:
                    self.log(f"[rope] 搜索第 {step} 步后发现绳索列 x={rope.x}")
                    break
        if anchor is None or rope is None:
            self.log("[rope] 看不到绳/角色，放弃")
            return False
        if direction == "auto":
            direction = "right" if rope.x >= anchor[0] else "left"
        sign = 1.0 if direction == "right" else -1.0
        cap_win = 18.0

        d = rope.x - anchor[0]
        if abs(d) <= 8:
            self.log(f"[rope] 已在站位窗内（Δ={d:.0f}），直接站位跳")
            if self.grab():
                return True

        passed = (anchor[0] - rope.x) * sign      # >0 = 已越过绳轴
        if passed > cap_win:
            # 只有真越过吸附窗才回撤，避免"人在绳前还往回退"
            takeoff_x, disp, cap = self._takeoff_point(anchor, rope, build_sec)
            retreat_x = takeoff_x - sign * 40.0
            self.log(f"[rope] 已越过绳轴 {passed:.0f}px > 吸附窗 {cap_win:.0f} → 回撤到 {retreat_x:.0f}")
            # 回撤也用"一次长按"（拟人），不用反复点按
            _f, a0, r0 = self._frame_anchor_rope()
            if a0 is not None:
                key = "right" if retreat_x > a0[0] else "left"
                expect = 1.0 if key == "right" else -1.0

                def _cond_retreat():
                    _f2, a2, _r2 = self._frame_anchor_rope()
                    if a2 is None:
                        return False
                    return (retreat_x - a2[0]) * expect <= 14.0

                self.hold_until(key, _cond_retreat,
                                timeout=min(6.0, abs(retreat_x - a0[0]) / 110.0 + 0.8),
                                poll=0.02)
                time.sleep(0.12)

        if self.run_jump_grab(direction=direction, build_sec=build_sec, timeout=timeout):
            return True

        # 兜底：贴到站位窗内改用站位跳
        self.log("[rope] 跑跳未成，尝试贴到绳下改站位跳")
        if self.align_to_rope(tol=8):
            if self.grab():
                return True
        return False

    # ================= 高层入口：跑跳优先 =================
    def grab_rope(self, direction: str = "auto", world=None, rope_world_x=None) -> bool:
        """抓绳主入口（按"落地绳/悬空绳 + 距离"分层，越稳的越先试）：

          1. 落地绳（绳底贴地）        → 走到位直接按住 ↑
          2. |Δx| ≤ 8                → 站位跳（↑+跳）
          3. 8 < |Δx| ≤ 70           → 长按走到绳下 → 站位跳
          4. 更远                     → 跑跳（惯性），失败再退回 3
        """
        _f, anchor, rope = self._frame_anchor_rope()
        # 关键：若调用方给了目标绳的世界X，就按"预测屏幕X"挑列，
        # 否则会选到离角色最近的另一根绳（例如刚爬完、此刻在脚下的那根）
        if _f is not None and anchor is not None and world is not None and rope_world_x is not None:
            from src.vision.rope_vision import find_rope_columns
            y2 = max(120, anchor[1] - 40)
            cols = find_rope_columns(_f, y1=60, y2=y2)
            if cols:
                expect_x = anchor[0] + (rope_world_x - world[0])
                pick = min(cols, key=lambda c: abs(c.x - expect_x))
                rope = pick if abs(pick.x - expect_x) <= 60 else None
                self.log(f"[rope] 目标绳预测屏幕X={expect_x:.0f} → 选中列 x={None if rope is None else rope.x}"
                         f"（候选 {[c.x for c in cols[:5]]}）")
                if self.rl:
                    self.rl.log("rope_identity", expect_x=round(expect_x, 1),
                                picked=rope.x, candidates=[c.x for c in cols[:6]])
        if anchor is None:
            self.log("[rope] 没有锚点")
            return False
        if rope is None:
            # 目标绳不在视野：若世界坐标已对齐，就直接原地"按住↑+跳"试抓
            resid = None
            if self.world_fn is not None and rope_world_x is not None:
                wp = self.world_fn()
                if wp is not None:
                    resid = rope_world_x - wp[0]
            if resid is not None and abs(resid) <= 15:
                self.log(f"[rope] 绳不在视野但世界残差 {resid:.0f}px → 原地 ↑+跳 试抓")
                if self.grab_and_climb(rope=None):
                    return True
            self.log("[rope] 没有可用目标绳")
            return False
        d = rope.x - anchor[0]
        # 镜头被夹住（角色远离屏幕中心）时，屏幕 Δx 不再等于真实距离 → 用世界坐标
        # 边界判据：屏幕锚点明显偏离中心，或世界 X 已贴近地图两端 → 认为镜头被夹住
        near_edge = False
        if world is not None:
            xs = [n.x_min for n in self._graph_nodes()] if hasattr(self, "_graph_nodes") else []
        camera_clamped = abs(anchor[0] - 683) > 180 or near_edge
        if self.graph is not None and world is not None:
            try:
                xmin = min(n.x_min for n in self.graph.nodes.values())
                xmax = max(n.x_max for n in self.graph.nodes.values())
                if world[0] - xmin < 220 or xmax - world[0] < 220:
                    camera_clamped = True
            except Exception:
                pass
        if camera_clamped and world is not None and rope_world_x is not None:
            d_world = rope_world_x - world[0]
            self.log(f"[rope] 镜头夹边 → 用世界距离判断（Δw={d_world:.0f}px，屏幕Δ={d:.0f}px）")
            d = d_world
        if rope_world_x is not None:
            self.rope_world_x = float(rope_world_x)
        if direction == "auto":
            direction = "right" if d >= 0 else "left"
        if self.rl:
            self.rl.log("grab_rope_entry", anchor=anchor, rope=rope.x,
                        rope_bottom=rope.bottom_y, delta=round(float(d), 1),
                        camera_clamped=camera_clamped,
                        world=None if world is None else (round(world[0], 1), round(world[1], 1)),
                        rope_world_x=rope_world_x)

        # 1) 落地绳
        if (anchor[1] - rope.bottom_y) <= 14 and abs(d) <= 12:
            self.log("[rope] 落地绳：直接按住 ↑")
            if self.grab(rope=rope):
                return True

        # 2) 站位跳（近距离连试两次不同时序，失败也不急着跑跳）
        if abs(d) <= 10:
            for attempt in range(2):
                if self.grab(rope=rope):
                    return True
                time.sleep(0.15)

        # 3) 长按走到绳下再跳
        if abs(d) <= 70:
            if self.align_to_rope(tol=8) and self.grab():
                return True

        # 4) 跑跳（仅当真有必要跑动时才用；近距离直接放弃跑跳）
        if abs(d) > 30 and self.run_up_to_rope(direction):
            return True

        # 兜底：贴近再站位跳
        if self.align_to_rope(tol=8):
            return self.grab()
        return False

    def run_jump_grab(self, direction: str = "right", gate: float = 12.0,
                      build_sec: float = 0.35, timeout: float = 12.0) -> bool:
        """跑动中起跳抓绳（**保速起跳**）。

        关键：预测必须用**实测速度**而不是假设 vmax，并且要求速度已经起来
        （≥0.8·vmax）才允许起跳，否则从静止点直接起跳必然跳短。
        """
        t0 = time.time()
        self._use_prev = False          # 跑动时人位移大，关闭邻域限制避免跟丢
        from collections import deque
        hist = deque()
        start_x = None
        self.drv.key_down(direction)
        committed = False
        y_before = None
        try:
            while time.time() - t0 < timeout:
                _f, anchor, rope = self._frame_anchor_rope()
                now = time.time()
                if anchor is None or rope is None:
                    time.sleep(0.03)
                    continue
                hist.append((now, anchor[0], anchor[1]))
                while len(hist) > 1 and now - hist[0][0] > 0.35:
                    hist.popleft()
                vx = 0.0
                if len(hist) >= 2 and now - hist[0][0] >= 0.15:
                    vx = (anchor[0] - hist[0][1]) / (now - hist[0][0])
                sign = 1.0 if direction == "right" else -1.0
                if start_x is None:
                    start_x = anchor[0]
                run_dist = (anchor[0] - start_x) * sign      # 已助跑的水平距离
                speed_ok = run_dist >= 40.0                  # 起跑够 40px 才允许起跳
                use_v = self.VMAX
                rise = anchor[1] - rope.bottom_y
                cap_sec = self._capture_sec(rise)
                disp = use_v * (0.02 + cap_sec)
                pred = anchor[0] + sign * disp
                err = rope.x - pred
                gate_now = gate * random.uniform(0.85, 1.15)   # 放行窗也有容差
                if self.rl:
                    self.rl.log("runjump_gate", x=round(anchor[0], 1), vx=round(float(vx), 1),
                                pred=round(pred, 1), err=round(err, 1),
                                cap=round(cap_sec, 3), gate=round(gate_now, 1),
                                speed_ok=bool(speed_ok))
                if speed_ok and abs(err) <= gate_now:
                    committed = True
                    y_before = anchor[1]
                    self.drv.key_down("up")
                    time.sleep(0.02)
                    self.drv.press_key(self.jump_key, 80)
                    time.sleep(cap_sec + 0.22)
                    self.drv.key_up("up")
                    time.sleep(0.3)
                    break
                time.sleep(0.025)
        finally:
            self.drv.key_up(direction)
            self._use_prev = True
        after = self.anchor()
        ok = bool(committed and after is not None and y_before is not None
                  and (y_before - after[1]) > 40)
        self.log(f"[rope] 跑跳抓绳 {'成功' if ok else '失败'}"
                 f"（committed={committed}, 助跑={run_dist if start_x else 0:.0f}px, "
                 f"y {y_before} -> {after[1] if after else None}）")
        return ok

    def run_up_to_rope(self, direction: str = "auto", build_sec: float = 0.35,
                       tol: float = 12.0, timeout: float = 20.0) -> bool:
        """跑到起跳点后跑跳抓绳；**已越过绳轴才回撤**（参考规则）。

        决策顺序：
          1. |Δx| ≤ 8px                → 站位跳（成功率最高）
          2. 已越过绳轴 > 吸附窗(18px) → 回撤到起跳点再跑
          3. 否则                      → 直接起跑，边跑边判，命中窗口起跳
        跑跳失败时再兜底一次：贴到 ±8px 内改成站位跳。
        """
        _f, anchor, rope = self._frame_anchor_rope()
        if anchor is not None and rope is None:
            # 视野里没有绳索列：沿平台小幅搜索（每步 200ms 连续走，不用碎步）
            for step in range(1, 7):
                need = "right" if step % 2 == 1 else "left"
                self.drv.key_down(need); time.sleep(0.22); self.drv.key_up(need)
                time.sleep(0.12)
                _f, anchor, rope = self._frame_anchor_rope()
                if rope is not None:
                    self.log(f"[rope] 搜索第 {step} 步后发现绳索列 x={rope.x}")
                    break
        if anchor is None or rope is None:
            self.log("[rope] 看不到绳/角色，放弃")
            return False
        if direction == "auto":
            direction = "right" if rope.x >= anchor[0] else "left"
        sign = 1.0 if direction == "right" else -1.0
        cap_win = 18.0

        d = rope.x - anchor[0]
        if abs(d) <= 8:
            self.log(f"[rope] 已在站位窗内（Δ={d:.0f}），直接站位跳")
            if self.grab():
                return True

        passed = (anchor[0] - rope.x) * sign      # >0 = 已越过绳轴
        if passed > cap_win:
            # 只有真越过吸附窗才回撤，避免"人在绳前还往回退"
            takeoff_x, disp, cap = self._takeoff_point(anchor, rope, build_sec)
            retreat_x = takeoff_x - sign * 40.0
            self.log(f"[rope] 已越过绳轴 {passed:.0f}px > 吸附窗 {cap_win:.0f} → 回撤到 {retreat_x:.0f}")
            # 回撤也用"一次长按"（拟人），不用反复点按
            _f, a0, r0 = self._frame_anchor_rope()
            if a0 is not None:
                key = "right" if retreat_x > a0[0] else "left"
                expect = 1.0 if key == "right" else -1.0

                def _cond_retreat():
                    _f2, a2, _r2 = self._frame_anchor_rope()
                    if a2 is None:
                        return False
                    return (retreat_x - a2[0]) * expect <= 14.0

                self.hold_until(key, _cond_retreat,
                                timeout=min(6.0, abs(retreat_x - a0[0]) / 110.0 + 0.8),
                                poll=0.02)
                time.sleep(0.12)

        if self.run_jump_grab(direction=direction, build_sec=build_sec, timeout=timeout):
            return True

        # 兜底：贴到站位窗内改用站位跳
        self.log("[rope] 跑跳未成，尝试贴到绳下改站位跳")
        if self.align_to_rope(tol=8):
            if self.grab():
                return True
        return False

    # ================= 高层入口：跑跳优先 =================
    def grab_rope(self, direction: str = "auto", world=None, rope_world_x=None) -> bool:
        """抓绳主入口：**跑跳为主**（怪物会把人弹开，站位靠微调不可靠）。

        1) 若已经站在绳附近（|Δx| ≤ 18）→ 直接预按 UP + 跳；
        2) 否则退回起跳点 → 起跑 → 命中窗口跑跳抓绳。
        """
        _f, anchor, rope = self._frame_anchor_rope()
        if anchor is not None and rope is not None:
            d = rope.x - anchor[0]
            if abs(d) <= 8:
                self.log(f"[rope] 已在绳下（Δ={d}），直接起跳抓")
                if self.grab():
                    return True
            if direction == "auto":
                direction = "right" if d >= 0 else "left"
        if direction == "auto":
            direction = "right"
        return self.run_up_to_rope(direction)

    def down_jump(self, direction: str = "right", hold: float = 0.12):
        # 拟人：按住方向 → 不松方向就按跳（重叠 20~80ms）→ 落地后松方向
        self.drv.key_down(direction)
        time.sleep(trunc_gauss(hold, 0.03, 0.06, 0.22))
        self.drv.key_down(self.jump_key)
        time.sleep(self.h.dwell())
        self.drv.key_up(self.jump_key)
        time.sleep(trunc_gauss(0.45, 0.08, 0.30, 0.70))
        self.drv.key_up(direction)
