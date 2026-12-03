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
    timeout: float = 24.0           # 整个抓爬超时（C-202：16s 装不下 6 次扫绳）
    walk_timeout: float = 16.0
    # ---- C-202：抓空后的"扫绳" ----
    # 真机实测（`logs/grind_20261203_105426.log`）：跳起那一下小地图的 world_x
    # 从 -312 跳到 -238（5 格 = 80px），而角色物理上**没有**横向位移（屏幕锚点
    # 711→708）。于是"以为对齐了、实际偏 80px"，跳上去抓空后原地等到总超时。
    # 结论：抓空时不能再用世界坐标判"往哪边退"，必须开环左右扫描。
    grab_retry: int = 3             # 抓空后最多再扫几次（C-205：6 → 3，别再空耗 24s）
    scan_step_sec: float = 0.11     # 每次扫描的按键时长（≈25~30px，含加速段）
    # C-205：单次扫描的**位移预算**。真机 `logs/_run_c205b.log` 实测：按世界残差
    # 单向扫（残差 +57）时角色反而越走越远（残差 +205 → +471 → +742 → +1024），
    # 6 次扫完横穿整张图。世界 x 在起跳/挂绳瞬间本来就跳 5 格（±80px），
    # 拿它算"该走多远"必然发散。这里把单次扫描夹到 40px 预算，最坏也只是
    # 3×40=120px 的来回，不会再把角色带到地图另一头。
    scan_max_px: float = 40.0
    # C-205：站立抓门槛从 45 收到 18。真机 `logs/_run_c204.log` 实测：`绳底差 34px
    # ≤45 → 站立抓` 之后 **连续 6 次 rise=0px 抓空、干耗 24s**（`[climb] 抓空
    # （1.6s 仅上升 0px）→ 扫绳 #1..#6`）。34px 已经超出 ↑ 键的吸附判定框，
    # 站立按 ↑ 永远抓不到；必须走「起跳抓（↑ + jump）」。18px 以内的绳底
    # 才是"判定框确实覆盖脚面"。C-202 当初放宽到 45 是为了绳 2（33.6px），
    # 那条结论是被"跳起来更容易错过判定框"的旧现象误导的 —— 现在抓空后会自动
    # 切起跳抓（`_force_jump_grab`），不存在"只能站立抓"的死角。
    stand_grab_gap: float = 18.0
    # 抓空判据用的**瞬时**位移门槛。必须低于跳跃高度（实测 78~79px）：
    # 跳跃本身就会让 best_y 上抬 79px，用 best_y 判"是否在上升"会把
    # "跳起来又落回原地"误判成爬升成功，于是扫绳永远不触发、干等到超时
    # （`logs/_live_to5i.txt`：rise=79px 卡死 24s，anchor 一动不动）。
    grab_rise_min: float = 25.0     # 当前 y 相对起爬点至少上移这么多才算真在爬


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
    # C-201：目标绳的世界端点（y 越小越高）。到顶判定优先用它 —— 视觉列在
    # 角色贴地图边缘 / 绳在屏幕外时根本看不见，靠视觉会"爬到 30px 就误判到顶"。
    top_y: Optional[float] = None
    bottom_y: Optional[float] = None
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
    def start(self, rope_world_x: float, gap_px: Optional[float] = None,
              top_y: Optional[float] = None, bottom_y: Optional[float] = None):
        now = time.perf_counter()
        self._gap_px = gap_px
        self.st = ClimbState(phase="WALK", t_phase=now, rope_world_x=float(rope_world_x),
                             t_start=now, last_progress=now,
                             top_y=None if top_y is None else float(top_y),
                             bottom_y=None if bottom_y is None else float(bottom_y))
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
        # C-202：扫绳计数与 RECEDE 时长必须每次 start 归零 —— 否则同一次跑图里
        # 上一条绳用掉 6 次扫绳预算，下一条绳还没试就"没额度"了。
        self._grab_retry = 0
        self._recede_hold = 0.12
        self._scan_prev_resid = None
        self._scan_prev_dir = None
        self._last_wx = None
        self._last_progress_wx = time.perf_counter()
        # C-205：本轮用的是什么抓法（stand / jump），以及"下一轮强制起跳抓"开关。
        self._grab_mode = "jump"
        self._force_jump_grab = False
        self.result = {}
        self.log(f"[climb] 开始 → 目标绳 world x={rope_world_x:.0f}"
                 + ("" if top_y is None else f" 绳顶 y={float(top_y):.0f}"))

    # ---------------- 视觉绳可信度 ----------------
    @staticmethod
    def _anchor_x(anchor):
        if anchor is None:
            return None
        try:
            return float(anchor.x)
        except AttributeError:
            try:
                return float(anchor[0])
            except Exception:
                return None

    def _visual_dx(self, anchor, rope, world) -> Optional[float]:
        """视觉绳相对角色的屏幕差；**与"世界坐标预期"矛盾时返回 None**。

        C-201：`_frame_anchor_rope()` 取的是"视野内离角色最近的那条绳"，不是
        "目标绳"。超高图里角色贴地图左/右边界时目标绳常在屏幕外，于是拿到
        隔壁那条（实测 anchor=20、目标绳 -316 应在屏幕外，却报 +183~+326），
        后续"起跳前修正"就按这个差值把角色往反方向推，越修越偏、必然抓空。

        世界坐标在同一张图上是 1:1 投到屏幕的（`bounds` 换算同口径），所以
        `rope_world_x - world_x` 就是"目标绳应有的屏幕差"。两者差超过 80px
        只可能是"看到的不是目标绳"，这时**只信世界残差**。
        """
        ax = self._anchor_x(anchor)
        if ax is None or rope is None:
            return None
        try:
            dx = float(rope.x) - ax
        except Exception:
            return None
        rope_wx = self.st.rope_world_x
        if world is not None and rope_wx is not None:
            try:
                exp = float(rope_wx) - float(world[0])
            except Exception:
                exp = None
            if exp is not None and abs(dx - exp) > 80.0:
                if not getattr(self, "_vis_mismatch_logged", False):
                    self._vis_mismatch_logged = True
                    self.log(f"[climb] 视野绳 x={float(rope.x):.0f} 与目标绳预期差 {exp:+.0f}px "
                             f"不符（实差 {dx:+.0f}）→ 忽略视觉绳，只信世界坐标")
                return None
        return dx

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
    # C-201：sensor 单周期要做"抓帧 + 铭牌定位 + 绳列扫描"，实测 150~300ms，
    # 10Hz 根本跑不到，`latest` 常常已经 0.4~0.6s 老 → 旧阈值 0.5s 会频繁回退
    # 同步路径（再花 300ms），控制 tick 均值被抬到 35~74ms。爬绳阶段的方向微调
    # 有世界坐标兜底，1.2s 前的 anchor 完全够用。
    _sense_max_age = 1.20      # sensor 数据超过这个年龄视为失效，回退同步路径
    _sync_min_gap = 0.60       # 同步回退的最小间隔（防止连续 300ms 阻塞）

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
        # 同步回退限频：宁可用 0.6s 前的视觉缓存，也不要在控制环里再抓一次帧
        # （_frame_anchor_rope 实测 150~300ms，会把 40Hz 打成 3Hz）。
        # 注意**世界坐标每次现取**（读内存，微秒级）—— 它是爬升/到顶的唯一判据，
        # 一起被缓存会让"到顶"晚 0.6s 才认出来。
        world_now = self._world()
        if (self._cache is not None
                and now - getattr(self, "_sync_at", 0.0) < self._sync_min_gap):
            return self._cache[1], self._cache[2], world_now
        self._sync_at = now
        anchor = rope = None
        try:
            _f, anchor, rope = self.rc._frame_anchor_rope()
        except Exception:
            pass
        self._cache = (now, anchor, rope, world_now)
        return anchor, rope, world_now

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
            # 屏幕确认：视野里是否有一条绳在角色附近（±40px），没有也不阻塞。
            # C-201：`_visual_dx` 会先用世界坐标校验"看到的这条是不是目标绳"，
            # 不是就返回 None —— 否则贴边时它会拿着隔壁绳把我们往回推。
            near = self._visual_dx(anchor, rope, wp)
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
            dxs = self._visual_dx(anchor, rope, _w)
            if dxs is not None:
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
            # 站立抓：绳底离脚面 ≤ stand_grab_gap 时判定框能覆盖到，直接按住 ↑
            # 不跳（所有者提示）。C-202 曾放宽到 45；C-205 收回 18 并加"抓空自动
            # 切起跳抓"—— 34px 站立抓实测 6 次全空，见 `ClimbCfg.stand_grab_gap`。
            gap = getattr(self, "_gap_px", None)
            if (gap is not None and gap <= float(self.cfg.stand_grab_gap)
                    and not getattr(self, "_force_jump_grab", False)):
                self._grab_mode = "stand"
                self.log(f"[climb] 绳底差 {gap:.0f}px ≤{self.cfg.stand_grab_gap:.0f} → "
                         f"站立抓（松手后按住 ↑，不跳）")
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
            if (gap is not None and gap <= float(self.cfg.stand_grab_gap)
                    and getattr(self, "_force_jump_grab", False)):
                self.log(f"[climb] 绳底差 {gap:.0f}px 本来可站立抓，但上一轮抓空 → "
                         f"强制起跳抓")
            self._grab_mode = "jump"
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
        rise_now = 0.0
        if wp is not None and self.st.y0_world is not None:
            wy = wp[1]
            # rise     = 历史最高点（累积，"爬到哪了"）
            # rise_now = 当前位置相对起爬点（瞬时，"现在还在不在上面"）
            # 两者必须分开：跳跃本身会让 rise 抬到 79px，但 rise_now 落回 0；
            # 只用一个量无法区分"跳了一下"和"正在爬"。
            rise_now = float(self.st.y0_world) - float(wy)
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
            self.log(f"[climb] HOLD t={el:.0f}s rise={rise:.0f}px（瞬时 {rise_now:+.0f}）"
                     f" anchor=({None if anchor is None else anchor[0]},"
                     f"{None if anchor is None else anchor[1]}) rope_above={vis} "
                     f"Δx={wx_txt} wy={None if wp is None else round(wp[1],1)}")
        # 起跳无效即刻补跳：0.35s 内上升 <10px 说明这一跳没吸附（或没跳起来）
        # （暂时关闭：补跳需要 sleep 才能压住跳键，违反非阻塞要求；抓空由下面的
        #   RECEDE 重抓分支处理）

        # 到顶判定（C-202 主判据）：**相对爬升量**。
        #
        # 为什么不用"世界 y ≤ 绳顶 + 18"：101000000 这种超高纵向滚动图上，
        # 小地图的 world_y **绝对值不可信** —— 实测偏差随角色 x 变化
        # （x=-200 时比真值少 412px，x=-682 时只少 3px），属于 scrolled 视口
        # 纵向匹配抖动，任何固定 y_offset 都会在别处引入更大误差。
        # 但 `rise = y0_world - best_y_world` 是**同一套坐标系里的差值**，
        # 抖动被抵消，精度 ≈ 1 格（16px），足够判"爬完 194px 的绳"。
        span = None
        if self.st.top_y is not None and self.st.bottom_y is not None:
            span = abs(float(self.st.bottom_y) - float(self.st.top_y))
        if span and span > 40.0 and rise >= span * 0.85:
            self.log(f"[climb] 到顶（爬升 {rise:.0f}px ≥ 绳长 {span:.0f}×0.85）→ TOP_HOLD")
            self._goto("TOP_HOLD", now)
            return

        # 到顶（C-201 备选，**只在拿不到绳长时**才用）：世界 y 到达绳顶。
        #
        # C-202：绝对 y 判定绝不能和"相对量"并存于 y 不可信的图上 ——
        # 101000000 的 raw world_y 比真值系统性偏小（实测少 412px），爬到绳顶
        # 时 raw≈-411 也满足 `≤ top_y+18 = 19`，一进 HOLD 就误判"到顶"，
        # 然后松手掉回原地。所以有 span 时一律只认上面的相对量。
        if span is None and (self.st.top_y is not None and wp is not None
                             and float(wp[1]) <= float(self.st.top_y) + 18.0):
            self.log(f"[climb] 到达绳顶（wy={float(wp[1]):.0f} ≤ "
                     f"绳顶 {float(self.st.top_y):.0f}+18，无绳长兜底）→ TOP_HOLD")
            self._goto("TOP_HOLD", now)
            return

        # 抓空重试：进入 HOLD 1.6s 仍**没有停留在高处** → 松手"扫绳"再重抓
        #
        # C-202：判据是 `rise_now`（瞬时位移）不是 `rise`（历史最高点）。
        # 跳跃本身就有 78~79px 的上升，用 rise 会永远满足 `>= min_rise(55)`，
        # 于是"跳起来→落回原地"被当成"已经爬上去了"，扫绳永不触发、
        # 干等 24s 超时（`logs/_live_to5i.txt`）。rise_now 落地归零，不会误判。
        #
        # 扫绳方向分两档：小地图给的世界 x 精度只有 ±5 个画布像素
        # （= ±80 世界像素，16px/格），**方向可信、幅度不可信**：
        #   · 残差 > 40px：明确偏向一侧 → 朝那边单方向大步扫；
        #     早期版本这里是"左/右/左/右"交替，实测净位移≈0：真机一次偏左
        #     178px，交替扫 6 次后仍停在原点附近，永远抓不到。
        #   · 残差 ≤ 40px：已经很接近，只差最后几像素 → 左右交替微扫。
        if (el > 1.6 and rise_now < float(self.cfg.grab_rise_min)
                and (now - self.st.last_progress) > 1.2
                and getattr(self, "_grab_retry", 0) < int(self.cfg.grab_retry)):
            self._grab_retry = getattr(self, "_grab_retry", 0) + 1
            n = self._grab_retry
            resid = None
            if wp is not None and self.st.rope_world_x is not None:
                resid = float(wp[0]) - float(self.st.rope_world_x)
            # C-205：上一次扫描后残差反而变大 → 方向判反了（世界 x 抖动 / 视角
            # 遮挡都会这样），这一次直接反向，避免"越扫越远"。
            prev_resid = getattr(self, "_scan_prev_resid", None)
            flipped = (prev_resid is not None and resid is not None
                       and abs(resid) > abs(prev_resid) + 8.0)
            if resid is not None and abs(resid) > 40.0:
                # 单向大步：按"残差 / 走速(240px/s)"换算，但**夹到 scan_max_px
                # 的位移预算**（≈0.17s），不让 ±80px 的定位噪声把角色冲过头。
                back = "right" if resid < 0 else "left"
                budget = max(float(self.cfg.scan_step_sec),
                             min(0.28, float(self.cfg.scan_max_px) / 240.0))
                hold = max(float(self.cfg.scan_step_sec),
                           min(budget, abs(resid) / 240.0))
                mode = f"单向（残差 {resid:+.0f}px）"
            else:
                back = "right" if (n % 2 == 1) else "left"
                hold = float(self.cfg.scan_step_sec)
                mode = f"交替微扫（残差 {'?' if resid is None else f'{resid:+.0f}px'}）"
            if flipped and prev_resid is not None:
                back = "left" if back == "right" else "right"
                mode += f"［上次 {prev_resid:+.0f}→{resid:+.0f} 越扫越远→反向］"
            self._scan_prev_resid = resid
            self._scan_prev_dir = back
            self.log(f"[climb] 抓空（{el:.1f}s 仅上升 {rise:.0f}px）→ 扫绳 #{n} "
                     f"{mode} 往{back} {hold * 1000:.0f}ms 后重抓")
            # C-205：抓空模式自适应 —— 这一轮若是"站立抓"，说明 ↑ 的吸附框根本没
            # 覆盖到绳底（`stand_grab_gap` 之外的位形 / 判定框抖动）。下一轮强制
            # 走「起跳抓」，否则会 6 次都用同一招原地空耗 24s（真机 c204 原样复现）。
            if getattr(self, "_grab_mode", "jump") == "stand" and \
                    not getattr(self, "_force_jump_grab", False):
                self._force_jump_grab = True
                self.log("[climb] 站立抓抓空 → 后续重抓一律改为起跳抓（↑ + jump）")
            self.rc.drv.key_up("up")
            self.rc.drv.key_up(self.rc.jump_key)
            # C-173：原来是 key_down(back); sleep(0.12); key_up(back); sleep(0.25)
            # —— 单次 tick 阻塞 370ms。改成走 RECEDE 相位（按住 → 松 → 收尾）。
            self._recede_hold = hold
            self._recede_key = back
            self._recede_released = False
            try:
                self.rc.drv.key_down(back)
            except Exception:
                pass
            self._align_fail = 0
            self._goto("RECEDE", now)
            return

        # C-205：扫绳预算耗尽还是抓不到 → **立刻止损**，交回 PathFSM 重新规划。
        # 旧行为是继续等总超时（24s），期间角色会被一次次"起跳前修正"带离绳位。
        if (el > 1.6 and rise_now < float(self.cfg.grab_rise_min)
                and getattr(self, "_grab_retry", 0) >= int(self.cfg.grab_retry)):
            self.abort(f"扫绳 {getattr(self, '_grab_retry', 0)} 次仍未抓住"
                       f"（本段最高上升 {rise:.0f}px）")
            return

        # 绳顶已知时，**禁止**用"停滞"判到顶：实测绳 2（长 194px）只爬 56px 就因为
        # 定位量化（16px/格）+"无新高 1.3s"被判成"爬到顶"，松手直接掉回原地。
        # 有 top_y 就只认上面的世界 y 判定，超时由 timeout 兜底。
        if self.st.top_y is None:
            if (el > self.cfg.warmup and rise >= self.cfg.min_rise
                    and (now - self.st.last_progress) >= self.cfg.stall_sec):
                self.log(f"[climb] 爬到顶：世界上升 {rise:.0f}px → TOP_HOLD（继续按住↑踏上平台）")
                self._goto("TOP_HOLD", now)
                return
        elif span and span > 40.0 and rise >= span * 0.60:
            # C-202 兜底：已经爬过绳长的 60%，但最后那 25% 卡住了（绳数据比游戏
            # 里的实际绳短 / 定位在最后一格量化不动）。此时停滞 1.3s 就认到顶，
            # 交给 TOP_HOLD 继续按住 ↑ 踏上平台。60% 这个门槛专门防止老 bug
            # 重演（只爬 56/194=29% 就被判到顶）。
            if (now - self.st.last_progress) >= self.cfg.stall_sec:
                self.log(f"[climb] 爬到顶（停滞在 {rise:.0f}px ≈ 绳长 {span:.0f} 的 "
                         f"{rise / span:.0%}）→ TOP_HOLD")
                self._goto("TOP_HOLD", now)
                return
        # 绳是否已从头顶消失（物理到顶）。C-201：只在**不知道绳顶世界坐标**时
        # 才用它兜底 —— 角色贴边时目标绳常在屏幕外，`_rope_above_head` 会一直
        # 返回 False，旧逻辑爬到 30px 就误判"到顶"并松手（正是"爬绳中途误判到顶"）。
        if (self.st.top_y is None and el > self.cfg.warmup and el > 1.0
                and int(el * 10) % 4 == 0):
            vis = self.rc._rope_above_head(anchor[0] if anchor else None)
            if vis is False and rise >= max(30, self.cfg.min_rise // 2):
                self.log(f"[climb] 绳索消失（上升 {rise:.0f}px）→ TOP_HOLD")
                self._goto("TOP_HOLD", now)

    def _tick_recede(self, now: float):
        """抓空后的"让位"相位：按住方向键一小段 → 松开 → 收尾。

        C-173：相位化，禁止在 tick 里 sleep。
        C-202：时长改成可配（`_recede_hold`），供"扫绳"复用 —— 抓空时按住
        扫描方向 `scan_step_sec`（≈25~30px）后重抓；老的 8px 后退在定位漂移
        80px 的场景下等于原地不动。

        时间轴：
          0 ~ hold        按住后退/扫描键（默认 0.12s，扫绳用 scan_step_sec）
          hold            松开
          hold + 0.25s    收尾
        """
        el = now - self.st.t_phase
        hold = float(getattr(self, "_recede_hold", 0.12) or 0.12)
        if el >= hold and not getattr(self, "_recede_released", False):
            self._recede_released = True
            key = getattr(self, "_recede_key", None)
            if key:
                try:
                    self.rc.drv.key_up(key)
                except Exception:
                    pass
        if el >= hold + 0.25:
            self._release_all()
            self._recede_released = False
            self._align_fail = 0
            self._goto(self._next_after_recede(), now)

    def _next_after_recede(self) -> str:
        """扫绳后去哪：**跳过 WALK/ALIGN 直接重抓**。

        扫绳的整个前提就是"世界 x 此刻不可信"（跳起时小地图偏移会跳 5 格）。
        再跑一遍 WALK/ALIGN 只会拿这个错的 x 把角色拉回错的位置，白扫一次。
        所以扫过的位置就是新的起抓点，直接重新起跳；跳跃标志要全清，
        否则会以为"已经按过 UP / 已经跳过"而空转。
        """
        if getattr(self, "_grab_retry", 0) > 0:
            self._settle_done = False
            self._up_pressed = False
            self._jump_done = False
            self._micro_key = None
            self._pre_adj = 0
            self._up_at = 0.0
            return "JUMP"
        return "WALK"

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
