"""climb_fsm.py - 非阻塞爬绳/跳台状态机（P0：消灭控制路径上的长 sleep）

架构要求（`ARCHITECTURE.md` §3）：任何"按住键 + sleep 等结果"的动作都要改成
时间戳驱动的小状态，每次 tick 只做一次判断，按键只在状态切换时发一次。

状态流转：
    IDLE → WALK（走到绳下）→ ALIGN（屏幕精对齐）→ JUMP（↑+跳，斜跳补正）
         → HOLD（按住 ↑ 爬升，监控世界 y）→ VERIFY（核对平台是否变高）→ DONE/FAIL

用法（在主循环里，每 tick 调一次）：
    sess = ClimbSession(climber, log=print)
    sess.start(rope_world_x=675.0)
    while ...:
        sess.tick(now)          # 永不阻塞，单次耗时 = 一次快照 + 少量判断
        if sess.done:
            break
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional


@dataclass
class ClimbCfg:
    walk_tol: float = 12.0          # 世界坐标横移容差
    align_tol: float = 14.0         # 屏幕对齐容差
    prehold: float = 0.18           # UP 预压
    jump_hold: float = 0.085        # 跳键驻留
    air_steer_max: float = 0.0      # 斜跳补正上限（0=关闭；实测补正会把角色带偏）
    min_rise: int = 55              # 最小上升（世界 y）
    stall_sec: float = 1.3          # 无新高多久判到顶
    warmup: float = 1.2             # 吸附后停顿保护
    top_hold_sec: float = 1.0       # 到顶后再按住 ↑ 的时间（实测 1.0s 才能踏上平台）
    timeout: float = 16.0           # 整个抓爬超时
    walk_timeout: float = 16.0


@dataclass
class ClimbState:
    phase: str = "IDLE"
    t_phase: float = 0.0
    rope_world_x: Optional[float] = None
    start_platform: Optional[int] = None
    walk_y0: Optional[float] = None
    step_dir: str = "right"
    t_start: float = 0.0
    y0_world: Optional[float] = None
    best_y_world: Optional[float] = None
    last_progress: float = 0.0
    held_dir: Optional[str] = None
    jump_done: bool = False
    log_tail: List[str] = field(default_factory=list)


class ClimbSession:
    def __init__(self, climber, cfg: Optional[ClimbCfg] = None,
                 log: Callable[[str], None] = print):
        self.rc = climber
        self.cfg = cfg or ClimbCfg()
        self.log = log
        self.st = ClimbState()
        self._cache = None
        self.done = False
        self.ok = False
        self.result: dict = {}

    # ---------------- 生命周期 ----------------
    def start(self, rope_world_x: float, gap_px: Optional[float] = None):
        now = time.perf_counter()
        self._gap_px = gap_px
        self.st = ClimbState(phase="WALK", t_phase=now, rope_world_x=float(rope_world_x),
                             t_start=now, last_progress=now)
        self.rc.rope_world_x = float(rope_world_x)
        try:
            wp0 = self.rc.world_fn() if self.rc.world_fn else None
            self.st.start_platform = self.rc.platform_of(wp0) if wp0 else None
        except Exception:
            self.st.start_platform = None
        self.done = self.ok = False
        self._unstuck = 0
        self._align_fail = 0
        self._rejump_done = False
        self._pre_adj = 0
        self._last_wx = None
        self._last_progress_wx = time.perf_counter()
        self.result = {}
        self.log(f"[climb] 开始 → 目标绳 world x={rope_world_x:.0f}")

    def abort(self, why: str = ""):
        self._release_all()
        self.st.phase = "FAIL"
        self.done = True
        self.ok = False
        self.result = {"ok": False, "reason": f"abort:{why}"}
        self.log(f"[climb] 中止 {why}")

    def cz(self, mu: float, sigma: float, lo: float, hi: float) -> float:
        """截断随机（拟人化）：在 [mu-sigma*2, mu+sigma*2] 内取正态，再夹到 [lo, hi]。"""
        import random
        v = random.gauss(mu, sigma)
        v = max(mu - 2 * sigma, min(mu + 2 * sigma, v))
        return float(max(lo, min(hi, v)))

    def _release_dir(self):
        """只松开方向键（保留 up / 跳键）。"""
        if self.st.held_dir:
            self.rc.drv.key_up(self.st.held_dir)
            self.st.held_dir = None

    def _release_all(self):
        self._release_dir()
        if self.st.held_dir:
            self.rc.drv.key_up(self.st.held_dir)
            self.st.held_dir = None
        # 抓爬过程中可能按住 up / 跳键，退出时必须一起松开
        try:
            self.rc.drv.key_up("up")
            self.rc.drv.key_up(self.rc.jump_key)
        except Exception:
            pass

    def _hold(self, key: str):
        """差量按住方向键；先清一次目标键，避免"记录说按着但实际松了"的失同步。"""
        if self.st.held_dir == key:
            return
        if self.st.held_dir:
            self.rc.drv.key_up(self.st.held_dir)
        try:
            self.rc.drv.key_up(key)      # 清除潜在失同步（幂等 key_down 的前提）
        except Exception:
            pass
        self.rc.drv.key_down(key)
        self.st.held_dir = key

    def _goto(self, phase: str, now: float):
        self.st.phase = phase
        self.st.t_phase = now

    # ---------------- 感知缓存（每 tick 只读缓存，不重复算） ----------------
    _sense_ttl = 0.08          # 80ms 更新一次感知，50Hz tick 只读缓存
    _sense_max_age = 0.50      # sensor 数据超过这个年龄视为失效，回退同步路径

    sensor = None          # 可选：后台感知线程（RopeSensor），.latest = (ts, anchor, rope, world, cols)

    def _sense(self, now: float):
        """返回 (anchor, rope, world)，带 TTL 缓存；昂贵计算最多每 80ms 一次。

        C-173：优先消费后台感知线程的结果 —— 控制环里**不能再抓帧**。
        之前这里每次 TTL 到期都会同步 `rc._frame_anchor_rope()`（抓帧 + 铭牌定位 +
        绳索列扫描），实测单次 344.51ms（`grind_20261130_192740.log`），直接把
        40Hz 控制循环打成 3Hz。
        """
        sens = self.sensor
        if sens is not None and getattr(sens, "latest", None) is not None:
            try:
                ts, anchor, rope, _world, *_rest = sens.latest
                if now - float(ts) <= self._sense_max_age:
                    # world 用当前 tick 现取的快照（读内存，微秒级），比 sensor 里
                    # 存的那份更及时，也不会有额外 I/O。
                    return anchor, rope, self._world()
            except Exception:
                pass
        if self._cache is not None and now - self._cache[0] < self._sense_ttl:
            return self._cache[1], self._cache[2], self._cache[3]
        anchor = rope = None
        try:
            _f, anchor, rope = self.rc._frame_anchor_rope()
        except Exception:
            pass
        world = self._world()
        self._cache = (now, anchor, rope, world)
        return anchor, rope, world

    # ---------------- 主 tick ----------------
    def tick(self, now: Optional[float] = None) -> str:
        now = now or time.perf_counter()
        ph = self.st.phase
        if ph in ("IDLE", "DONE", "FAIL"):
            return ph
        if now - self.st.t_start > self.cfg.timeout:
            self.abort("总超时")
            return self.st.phase

        if ph == "WALK":
            self._tick_walk(now)
        elif ph == "ALIGN":
            self._tick_align(now)
        elif ph == "JUMP":
            self._tick_jump(now)
        elif ph == "HOLD":
            self._tick_hold(now)
        elif ph == "VERIFY":
            self._tick_verify(now)
        elif ph == "RECEDE":
            self._tick_recede(now)
        elif ph == "TOP_HOLD":
            self._tick_top_hold(now)
        elif ph == "STEP_OFF":
            self._tick_step_off(now)
        return self.st.phase

    # ---------------- 各相位 ----------------
    def _world(self):
        try:
            return self.rc.world_fn() if self.rc.world_fn else None
        except Exception:
            return None

    def _tick_walk(self, now: float):
        _a, _r, wp = self._sense(now)
        if wp is None:
            return
        # 补偿黄点→世界坐标的系统性偏差（实测残差均值 +6.2px，见 D-096 的 50 次统计）
        target_x = self.st.rope_world_x - float(getattr(self, "rope_x_bias", 6.5))
        # 参考 `05_战斗状态机` §walk_to_x：把目标夹进 [x_min+margin, x_max-margin]，
        # 防止因为惯性冲下悬崖
        try:
            pid = self.rc.platform_of(wp) if hasattr(self.rc, "platform_of") else None
            node = self.rc.graph.nodes.get(pid) if (pid is not None and getattr(self.rc, "graph", None)) else None
            if node is not None:
                margin = 25.0
                lo, hi = node.x_min + margin, node.x_max - margin
                if hi > lo:
                    target_x = max(lo, min(hi, target_x))
        except Exception:
            pass
        d = target_x - wp[0]
        if int(now - self.st.t_phase) != int(getattr(self, "_walk_log_at", -1)):
            self._walk_log_at = now - self.st.t_phase
            self.log(f"[climb] WALK t={now - self.st.t_phase:.0f}s 残差={d:+.0f} "
                     f"wx={wp[0]:.0f} 目标={target_x:.0f}")
        if abs(d) <= self.cfg.walk_tol:
            self._release_all()
            self.log(f"[climb] 横移到位 残差={d:.0f} → ALIGN")
            self._goto("ALIGN", now)
            return
        if now - self.st.t_phase > self.cfg.walk_timeout:
            self.abort("横移超时")
            return

        # 掉层检测：世界 y 比 WALK 开始时低超过 72px（≈3 个最小地图像素）→ 判掉层
        if self.st.walk_y0 is None:
            self.st.walk_y0 = wp[1]
        if (now - self.st.t_phase) > 0.8 and wp[1] - self.st.walk_y0 > 72.0:
            self.log(f"[climb] 掉层（world y {self.st.walk_y0:.0f} → {wp[1]:.0f}），终止本段")
            self.abort("掉层")
            return
        # 防卡死（参考 05 §6 Unstuck）：1.2s 世界 x 没变化 → 判定挂在绳上/被卡，
        # 用"方向+跳"脱身（实测挂在绳上时纯按方向无效）
        cur_wx = wp[0]
        if self._last_wx is None:
            self._last_wx = cur_wx
            self._last_progress_wx = now
        if abs(cur_wx - self._last_wx) < 2.0:
            stalled = now - getattr(self, "_last_progress_wx", now)
        else:
            self._last_wx = cur_wx
            self._last_progress_wx = now
            stalled = 0.0
        if stalled > 1.2:
            self._unstuck = getattr(self, "_unstuck", 0) + 1
            if self._unstuck > 3:
                self.abort("横移卡死（3 次脱困无效）")
                return
            dir_key = "right" if d > 0 else "left"
            n = self._unstuck
            if n == 1:
                # 第 1 次：方向+跳（实测：挂在绳上时纯方向无效，方向+跳才能离开）
                self.log(f"[climb] 卡死脱困 #1：{dir_key}+跳")
                self._hold(dir_key)
                self.rc.drv.key_down(self.rc.jump_key)
                self.rc.drv.key_up(self.rc.jump_key)
            elif n == 2:
                self.log("[climb] 卡死脱困 #2：原地跳")
                self._release_all()
                self.rc.drv.key_down(self.rc.jump_key)
                self.rc.drv.key_up(self.rc.jump_key)
            else:
                back = "left" if dir_key == "right" else "right"
                self.log(f"[climb] 卡死脱困 #3：{back}+跳")
                self._hold(back)
                self.rc.drv.key_down(self.rc.jump_key)
                self.rc.drv.key_up(self.rc.jump_key)
            self._last_progress_wx = now
            return
        self._hold("right" if d > 0 else "left")

    def _tick_align(self, now: float):
        """精对齐：**用世界残差驱动**（页面坐标会因镜头跟随而自洽不收敛）。

        实测教训：`expect = anchor_x + (rope_world - world_x)` 这种式子，
        角色一移动，镜头跟着移动，两边同时变化 → d 永远不变，永远对不齐。
        正确做法：移动用 `rope_world - world_x`，屏幕只用于确认绳子在视野里。
        """
        anchor, rope, wp = self._sense(now)
        if wp is None or self.st.rope_world_x is None:
            return
        resid = self.st.rope_world_x - wp[0]
        if abs(resid) <= max(8.0, self.cfg.walk_tol):
            self._release_all()
            # 屏幕确认：视野里是否有一条绳在角色附近（±40px），没有也不阻塞
            near = None
            if rope is not None and anchor is not None:
                near = rope.x - anchor[0]
            # 绳子必须在视野内（屏幕差 ≤60）；但世界坐标已对齐时反复"先走近"会死循环，
            # 因此最多退回 WALK 2 次，之后强制盲跳（世界残差已 ≤tol，位置是对的）
            if near is not None and abs(near) > 60:
                self._align_fail = getattr(self, "_align_fail", 0) + 1
                if self._align_fail <= 1:
                    self.log(f"[climb] 绳不在视野（屏幕差 {near:+.0f}）→ 先走近（第 {self._align_fail} 次）")
                    self._pending_jump = False
                    self._goto("WALK", now)
                    return
                self.log(f"[climb] 绳仍不在视野（屏幕差 {near:+.0f}）→ 世界已补偿，直接盲跳")
                pass
            self._jump_screen_diff = near
            self._jump_world_resid = resid
            self.log(f"[climb] 精对齐完成 世界残差={resid:+.0f} 屏幕差={near if near is None else round(near)} → JUMP")
            self._up_pressed = False
            self._settle_done = False
            try:
                from src.vision.ladder_vision import LadderColumn
                anchor0, rope0, _w0 = self._sense(now)
                self._is_ladder = isinstance(rope0, LadderColumn)
            except Exception:
                self._is_ladder = False
            # 所有者定论：梯子与绳索本质相同，默认统一走"先↑后跳"；
            # 需要实验性对比时把 config.ladder_jump_first 设为 true。
            self._ladder_jump_first = bool(getattr(self, "ladder_jump_first", False))
            if getattr(self, "_is_ladder", False) and self._ladder_jump_first:
                self.log("[climb] 梯子实验模式：先跳后按 ↑")
            self.st.jump_done = False
            self._goto("JUMP", now)
            return
        if now - self.st.t_phase > 8.0:
            self.abort("精对齐超时")
            return
        self._hold("right" if resid > 0 else "left")

    def _tick_jump(self, now: float):
        """按时间戳分步：**先停稳 → 按住 UP → 跳**（斜跳补正可选）。"""
        drv = self.rc.drv
        settle = 0.18
        prehold = max(0.10, self.cfg.prehold)

        # 0) 停稳（刚到绳下时角色可能还在滑行，立刻按 UP 容易被吃键）
        if not getattr(self, "_settle_done", False):
            if now - self.st.t_phase < settle:
                return
            # 起跳前最后一次屏幕微修正：|Δ|>6px 就补一次短按（≤120ms）
            anchor, rope, _w = self._sense(now)
            if anchor is not None and rope is not None:
                dxs = rope.x - anchor.x if hasattr(anchor, "x") else (rope.x - anchor[0])
                # 硬门控：|屏幕差| > 12px 时先修正，最多 3 轮（实测 >12px 起跳 100% 失败）
                if abs(dxs) > 6 and getattr(self, "_pre_adj", 0) < 4:
                    self._pre_adj = getattr(self, "_pre_adj", 0) + 1
                    key = "right" if dxs > 0 else "left"
                    hold = max(0.06, min(0.18, abs(dxs) / 140.0))
                    self.log(f"[climb] 起跳前修正 #{self._pre_adj} {key} {hold*1000:.0f}ms（Δ={dxs:.0f}px > 6）")
                    self.rc.drv.key_down(key)
                    self._micro_until = now + hold
                    self._micro_key = key
                    self._settle_done = True
                    return
                if 6 < abs(dxs) <= 40:
                    key = "right" if dxs > 0 else "left"
                    hold = max(0.05, min(0.12, abs(dxs) / 140.0))
                    self.log(f"[climb] 起跳前微修正 {key} {hold*1000:.0f}ms（Δ={dxs:.0f}px）")
                    self.rc.drv.key_down(key)
                    self._micro_until = now + hold
                    self._micro_key = key
                    self._settle_done = True
                    return
            # 站立抓：绳底离脚面 ≤25px 时判定框能覆盖到，直接按住 ↑ 不跳（所有者提示）
            gap = getattr(self, "_gap_px", None)
            if gap is not None and gap <= 25.0:
                self.log(f"[climb] 绳底差 {gap:.0f}px ≤25 → 站立抓（松手后按住 ↑，不跳）")
                self.rc.drv.key_up("left"); self.rc.drv.key_up("right")
                self.rc.drv.key_down("up")
                self._up_pressed = True
                wp = self._world()
                self.st.y0_world = None if wp is None else wp[1]
                self.st.best_y_world = self.st.y0_world
                self.st.last_progress = now
                self._settle_done = True
                self._goto("HOLD", now)
                return
            self._settle_done = True
            self._up_at = now + 0.02
        if getattr(self, "_micro_key", None) and now >= getattr(self, "_micro_until", 0):
            self.rc.drv.key_up(self._micro_key)
            self._micro_key = None
            self.rc.drv.key_up("left"); self.rc.drv.key_up("right")   # 松手停稳再按 ↑
            self._up_at = now + 0.12

        # 1) 按住 UP
        if not getattr(self, "_up_pressed", False):
            if now >= getattr(self, "_up_at", 0):
                # 梯子：先跳、0.12s 后再按 ↑（实测 #3→#6 上升 241px）
                if getattr(self, "_ladder_jump_first", False) and not self.st.jump_done:
                    drv.key_down(self.rc.jump_key)
                    self.st.jump_done = True
                    self._ladder_up_at = now + 0.12
                    return
                drv.key_down("up")
                self._up_pressed = True
                self._jump_at = now + prehold
                # 斜跳补正（仅当残差 16~30px）
                anchor, rope, _w = self._sense(now)
                if anchor is not None and rope is not None:
                    dx = rope.x - anchor[0]
                    if 16 < abs(dx) <= self.cfg.air_steer_max:
                        self._hold("right" if dx > 0 else "left")
                        self.log(f"[climb] 斜跳补正 {self.st.held_dir} dx={dx:.0f}")
            return

        # 梯子：跳完 0.12s 再按 ↑，之后进入 HOLD
        if getattr(self, "_ladder_jump_first", False):
            if self.st.jump_done and now >= getattr(self, "_ladder_up_at", 0):
                drv.key_up(self.rc.jump_key)
                drv.key_down("up")
                self._up_pressed = True
                wp = self._world()
                self.st.y0_world = None if wp is None else wp[1]
                self.st.best_y_world = self.st.y0_world
                self.st.last_progress = now
                self.log(f"[climb] 梯子起跳完成（y0_world={self.st.y0_world}）→ HOLD")
                self._goto("HOLD", now)
            return

        # 2) 按跳
        if not self.st.jump_done:
            if now >= getattr(self, "_jump_at", 0):
                drv.key_down(self.rc.jump_key)
                self.st.jump_done = True
                self._air_release_at = now + self.cfg.jump_hold
            return

        # 3) 松跳键与补正方向，进入 HOLD（UP 保持按住）
        if now >= getattr(self, "_air_release_at", 0):
            drv.key_up(self.rc.jump_key)
            self._release_dir()
            wp = self._world()
            self.st.y0_world = None if wp is None else wp[1]
            self.st.best_y_world = self.st.y0_world
            self.st.last_progress = now
            self.log(f"[climb] 起跳完成（y0_world={self.st.y0_world}）→ HOLD")
            self._goto("HOLD", now)

    def _tick_hold(self, now: float):
        anchor, _r, wp = self._sense(now)
        if wp is not None and self.st.y0_world is not None:
            wy = wp[1]
            if self.st.best_y_world is None or wy < self.st.best_y_world - 1:
                self.st.best_y_world = wy
                self.st.last_progress = now
            rise = self.st.y0_world - self.st.best_y_world
        else:
            rise = 0
        if wp is not None:
            self._last_rise = rise
        el = now - self.st.t_phase
        # 世界坐标缺失兜底：连续 1.5s 拿不到 → 提前失败（避免干等到总超时）
        if wp is None:
            if getattr(self, "_no_world_since", None) is None:
                self._no_world_since = now
            if now - self._no_world_since > 3.0:
                last_rise = getattr(self, "_last_rise", 0.0)
                # 已爬了很长一段（>100px）说明确实在绳上，只是小地图点丢了 → 继续按 ↑ 收尾
                if max(rise, last_rise) >= 100:
                    self.log(f"[climb] 世界坐标缺失但已上升 {max(rise, last_rise):.0f}px → 继续按住 ↑ 盲收尾")
                    self._blind_top = True
                    self._goto("TOP_HOLD", now)
                else:
                    self.abort("HOLD 期间世界坐标缺失")
            return
        self._no_world_since = None
        if self.st.y0_world is None:
            self.st.y0_world = wp[1]
            self.st.best_y_world = wp[1]
            self.st.last_progress = now
            self.log(f"[climb] 起跳坐标缺失 → 用 HOLD 首个坐标做基线 y0={wp[1]:.0f}")
        # 诊断：每秒打印一次爬升状态
        if int(el) != int(getattr(self, "_last_log_el", -1)):
            self._last_log_el = el
            vis = self.rc._rope_above_head(anchor[0] if anchor else None)
            wx_txt = None if wp is None else round(wp[0] - self.st.rope_world_x, 1)
            self.log(f"[climb] HOLD t={el:.0f}s rise={rise:.0f}px anchor=({None if anchor is None else anchor[0]},"
                     f"{None if anchor is None else anchor[1]}) rope_above={vis} "
                     f"Δx={wx_txt} wy={None if wp is None else round(wp[1],1)}")
        # 起跳无效即刻补跳：0.35s 内上升 <10px 说明这一跳没吸附（或没跳起来）
        if False and el > 0.35 and rise < 10 and not getattr(self, "_rejump_done", False):
            self._rejump_done = True
            self.log(f"[climb] 起跳后 0.35s 仅上升 {rise:.0f}px → 立即补跳一次")
            self.rc.drv.key_down(self.rc.jump_key)
            time.sleep(0.08)
            self.rc.drv.key_up(self.rc.jump_key)
            return

        # 抓空重试：进入 HOLD 2.0s 仍几乎没上升 → 松手后退 8px 再对齐重抓
        if (el > 2.0 and rise < self.cfg.min_rise
                and (now - self.st.last_progress) > 1.2
                and getattr(self, "_grab_retry", 0) < 2):
            self._grab_retry = getattr(self, "_grab_retry", 0) + 1
            self.log(f"[climb] 抓到空（2s 仅上升 {rise:.0f}px）→ 松手后退重抓 #{self._grab_retry}")
            self.rc.drv.key_up("up")
            self.rc.drv.key_up(self.rc.jump_key)
            back = "left" if self.st.rope_world_x > (wp[0] if wp else 0) else "right"
            # C-173：原来是 key_down(back); sleep(0.12); key_up(back); sleep(0.25)
            # —— 单次 tick 阻塞 370ms。改成走 RECEDE 相位（按住 0.12s → 松 → 0.25s）。
            self._recede_key = back
            self._recede_released = False
            try:
                self.rc.drv.key_down(back)
            except Exception:
                pass
            self._align_fail = 0
            self._goto("RECEDE", now)
            return

        if el > self.cfg.warmup and rise >= self.cfg.min_rise and (now - self.st.last_progress) >= self.cfg.stall_sec:
            self.log(f"[climb] 爬到顶：世界上升 {rise:.0f}px → TOP_HOLD（继续按住↑踏上平台）")
            self._goto("TOP_HOLD", now)
            return
        # 绳是否已从头顶消失（物理到顶）
        if el > self.cfg.warmup and el > 1.0 and int(el * 10) % 4 == 0:
            vis = self.rc._rope_above_head(anchor[0] if anchor else None)
            if vis is False and rise >= max(30, self.cfg.min_rise // 2):
                self.log(f"[climb] 绳索消失（上升 {rise:.0f}px）→ TOP_HOLD")
                self._goto("TOP_HOLD", now)

    def _tick_recede(self, now: float):
        """后退一点点再重新对齐（保证起跳时绳子在视野里）。

        C-173：相位化，禁止在 tick 里 sleep。时间轴：
          0 ~ 0.12s  按住后退键
          0.12s      松开后退键
          0.37s      收尾 → WALK（重新对齐）
        """
        el = now - self.st.t_phase
        if el >= 0.12 and not getattr(self, "_recede_released", False):
            self._recede_released = True
            key = getattr(self, "_recede_key", None)
            if key:
                try:
                    self.rc.drv.key_up(key)
                except Exception:
                    pass
        if el >= 0.37:
            self._release_all()
            self._recede_released = False
            self._align_fail = 0
            self._goto("WALK", now)

    def _tick_top_hold(self, now: float):
        """到顶后**继续按住 ↑**，直到角色真的站上平台。

        实测教训（所有者反馈）：有时会停在离顶端差一点的位置。
        做法：按住 ↑，随机再加一段（0.9~1.6s）；若平台还没变、世界 y 又不稳定，
        再随机延长 0.3~0.7s，最多 3 次；确认"y 稳定 0.3s"后才松手。
        """
        el = now - self.st.t_phase
        if not getattr(self, "_th_init", False):
            self._th_init = True
            # 首段按住时长随机化（拟人 + 覆盖不同绳长）
            base = float(getattr(self.cfg, "top_hold_sec", 1.0))
            self._th_need = self.cz(base, 0.25, base - 0.3, base + 0.6)
            self._th_ext = 0
            self._th_stable_at = None
            self.log(f"[climb] TOP_HOLD 首段 {self._th_need:.2f}s（保持按住 ↑）")
        wp = self._world()
        if wp is None and el >= self._th_need + 0.8:
            self.rc.drv.key_up("up")
            self.log(f"[climb] TOP_HOLD {el:.2f}s（世界坐标缺失）→ 收尾 VERIFY")
            self._goto("VERIFY", now)
            return
        # 已到平台：y 稳定 0.3s 即可松开
        if wp is not None:
            if getattr(self, "_th_last_y", None) is None or abs(wp[1] - self._th_last_y) > 6.0:
                self._th_last_y = wp[1]
                self._th_stable_at = now
        if el >= self._th_need:
            pid_now = None
            try:
                pid_now = self.rc.platform_of(wp) if wp else None
            except Exception:
                pass
            stable = (self._th_stable_at is not None and now - self._th_stable_at >= 0.30)
            g = getattr(self.rc, "graph", None)
            moved = False
            if g is not None and pid_now is not None and self.st.start_platform is not None:
                n0, n1 = g.nodes.get(self.st.start_platform), g.nodes.get(pid_now)
                moved = bool(n0 and n1 and n1.y < n0.y - 20)
            if moved and stable:
                self.rc.drv.key_up("up")
                self.log(f"[climb] TOP_HOLD {el:.2f}s 到位（平台 #{pid_now}，y 稳定）→ VERIFY")
                self._goto("VERIFY", now)
                return
            if self._th_ext < 3:
                self._th_ext += 1
                extra = self.cz(0.3, 0.7, 0.3, 0.2)
                self._th_need += extra
                self.log(f"[climb] 还没站上平台（平台 #{pid_now}, 稳定={stable}）→ 再按住 ↑ {extra:.2f}s "
                         f"（第 {self._th_ext} 次延长，总需 {self._th_need:.2f}s）")
                return
        if el >= self._th_need + 2.0:
            self.rc.drv.key_up("up")
            self.log(f"[climb] TOP_HOLD 超长结束 {el:.2f}s → VERIFY 判定")
            self._goto("VERIFY", now)

    def _tick_step_off(self, now: float):
        """爬到顶后的落地确认。

        实测修正：**爬到顶后角色已经在平台上了**（继续按住 ↑ 会自动踏出），
        这时再"方向+跳"反而把它推下平台（实测 y 从 -16 掉回 179）。
        因此先只松手观察；只有确认仍挂在绳上（y 不稳定/平台没变）才补一次方向+跳。
        """
        el = now - self.st.t_phase
        drv = self.rc.drv
        if not getattr(self, "_so_stage", None):
            self._release_all()
            self._so_stage = 1
            self._so_at = now
            return
        if self._so_stage == 1:
            # 静置 0.45s 观察是否已站在平台上
            if now - self._so_at < 0.45:
                return
            wp = self._world()
            pid_now = self.rc.platform_of(wp) if (wp and hasattr(self.rc, "platform_of")) else None
            g = getattr(self.rc, "graph", None)
            ok = False
            if g is not None and pid_now is not None and self.st.start_platform is not None:
                n0, n1 = g.nodes.get(self.st.start_platform), g.nodes.get(pid_now)
                ok = bool(n0 and n1 and n1.y < n0.y - 20)
            self.log(f"[climb] 静置检查：平台 {self.st.start_platform}→{pid_now} ok={ok}")
            if ok:
                self._finish_step(ok=True)
                return
            # 仍挂在绳上 → 补一次 方向+跳
            self.log(f"[climb] 仍挂在绳上 → 补 {self.st.step_dir}+跳")
            self._hold(self.st.step_dir)
            drv.key_down(self.rc.jump_key)
            self._so_at = now
            self._so_stage = 2
            return
        # stage 2：松跳、静置后再确认
        if self._so_stage == 2:
            if now - self._so_at >= 0.12:
                drv.key_up(self.rc.jump_key)
                self._release_all()
                self._so_at = now
                self._so_stage = 3
            return
        if now - self._so_at < 0.45:
            return
        wp = self._world()
        pid_now = self.rc.platform_of(wp) if (wp and hasattr(self.rc, "platform_of")) else None
        g = getattr(self.rc, "graph", None)
        ok = False
        if g is not None and pid_now is not None and self.st.start_platform is not None:
            n0, n1 = g.nodes.get(self.st.start_platform), g.nodes.get(pid_now)
            ok = bool(n0 and n1 and n1.y < n0.y - 20)
        self.log(f"[climb] 落地确认（补跳后）：平台 {self.st.start_platform}→{pid_now} ok={ok}")
        self._finish_step(ok=ok)

    def _finish_step(self, ok: bool):
        self.rc.drv.key_up(self.rc.jump_key)
        self._release_all()
        self.ok = bool(ok)
        self.st.phase = "DONE" if ok else "FAIL"
        self.done = True
        wp = self._world()
        self.result = {"ok": bool(ok), "step_off": True,
                       "jump_screen_diff": getattr(self, "_jump_screen_diff", None),
                       "jump_world_resid": getattr(self, "_jump_world_resid", None),
                       "world": None if wp is None else (round(wp[0], 1), round(wp[1], 1))}
        self.log(f"[climb] 结束 ok={ok}")

    def _tick_verify(self, now: float):
        _a, _r, wp = self._sense(now)
        if wp is None:
            if getattr(self, "_blind_top", False):
                self.ok = True
                self.st.phase = "DONE"
                self.done = True
                self.result = {"ok": True, "blind_top": True,
                               "rise": self.st.y0_world - self.st.best_y_world
                               if (self.st.y0_world is not None and self.st.best_y_world is not None) else None}
                self.log("[climb] 盲收尾完成 → DONE（世界坐标缺失，按上升量判定）")
                return
            self.abort("VERIFY 取不到坐标")
            return
        pid = None
        try:
            pid = self.rc.platform_of(wp) if hasattr(self.rc, "platform_of") else None
        except Exception:
            pid = None
        rise = None
        if self.st.y0_world is not None and self.st.best_y_world is not None:
            rise = self.st.y0_world - self.st.best_y_world
        # 成功判据：**平台 id 变高**（唯一可信信号）；世界 y 仅作参考（1px≈16 世界px，噪声大）
        moved_up = False
        try:
            if pid is not None and self.st.start_platform is not None and pid != self.st.start_platform:
                g = getattr(self.rc, "graph", None)
                if g is not None:
                    n0 = g.nodes.get(self.st.start_platform)
                    n1 = g.nodes.get(pid)
                    moved_up = bool(n0 is not None and n1 is not None and n1.y < n0.y - 20)
        except Exception:
            moved_up = False
        self.ok = bool(moved_up)
        if moved_up:
            # 站在绳上时横向键无效 → 必须先踏出
            self.step_dir = "right" if (wp[0] < 1000) else "left"
            self.log(f"[climb] 到平台后踏出：按住 {self.step_dir} 0.22s")
            self._step_jump_down = False
            self._so_stage = 0
            self._so_at = now
            self._goto("STEP_OFF", now)
            return
        self.result = {"ok": self.ok, "moved_up": moved_up, "rise": rise,
                       "platform": pid, "start_platform": self.st.start_platform,
                       "world": (round(wp[0], 1), round(wp[1], 1))}
        self.st.phase = "DONE" if self.ok else "FAIL"
        self.done = True
        self.log(f"[climb] 结束 ok={self.ok} rise={rise} platform={pid}")
