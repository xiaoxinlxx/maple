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
from typing import Any, Callable, List, Optional

from src.engine.jump_model import evaluate_jump_feasibility


@dataclass
class ClimbCfg:
    walk_tol: float = 12.0          # 世界坐标横移容差
    align_tol: float = 14.0         # 屏幕对齐容差
    prehold: float = 0.10           # C-243：UP 预压 0.18 → 0.10（绳脚少挨撞，起手仍够）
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
    # ---- C-251：抛物线扫绳（替代"纯垂直 ↑+跳"赌单点 X）----
    # 根因：小地图 16px 量化 + 观测偏差，让"世界残差 ≤12px"仍可能偏 10~30px；
    # 纯垂直跳只覆盖单一 X，错位就抓空（`_run_wolf_c250_fence.log` 111~137 行：
    # 连续 3 次原地 `↑+跳`，上升只有 64px→16px，最后 3 次扫绳全废）。
    # 改成用水平跨度 30~45px 的抛物线**横穿绳轴**，容错窗口从"点"变成"段"。
    parabola_climb: bool = True     # 仅对非 stand_grab 的起跳抓生效
    parabola_offset_px: float = 28.0   # 相对绳 X 的安全侧起跳偏置
    parabola_sweep_px: float = 38.0    # 空中横向扫掠目标位移（换算 air_hold_sec）
    # ---- C-291：同一姿势不许连赌 ----
    # `grind_20261207_142749.log` 14:34:57~14:35:05：残差 -62 → 扫绳走近 → 纯垂直跳
    # → 抓空，残差变 -87 → 再扫 → 又纯垂直跳。纯垂直跳只覆盖一个 X 点，残差没变
    # 就说明"人根本没换位置"，此时必须换成交替抛物线横穿绳轴。
    scan_vertical_stuck_px: float = 4.0   # 残差变化 ≤ 此值视为"原地没动"
    scan_alt_wide_px: float = 30.0        # 交替扫绳的最小横向跨度
    # ---- C-373：宽台黄金斜跳起跳（提前在 24~44px 黄金距直接起跳，不再逼到 0px） ----
    golden_diag_approach: bool = False
    golden_diag_min_px: float = 24.0
    golden_diag_max_px: float = 44.0
    speed_pct: float = 100.0        # C-381：角色移速百分比（如 105.0），供 _walk_speed() 换算
    # ---- C-383：静态边 vs 惯性边分流（顺向助跑斜跳免刹车罚站） ----
    # C-383 实机（rope_bench_211040000_20261218_204055）：头顶绳 L#4 上 9/9 次惯性直跳飞出 59~145px
    # （105% 移速 + 空中无阻尼），故默认关闭，仅显式开启做对比实验。
    momentum_edge_enabled: bool = False
    momentum_min_px: float = 15.0
    momentum_max_px: float = 42.0
    momentum_min_plat_w: float = 120.0
    momentum_min_clearance_px: float = 45.0
    momentum_min_vx: float = 55.0
    momentum_air_hold_min: float = 0.055
    momentum_air_hold_max: float = 0.105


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
    dst_y: Optional[float] = None
    dst_pid: Optional[int] = None
    log_tail: List[str] = field(default_factory=list)


class ClimbSession:
    def __init__(self, climber, cfg: Optional[ClimbCfg] = None,
                 log: Callable[[str], None] = print,
                 nav_state_fn: Optional[Callable] = None):
        self.rc = climber
        self.cfg = cfg or ClimbCfg()
        self.log = log
        self._nav_state_fn = nav_state_fn
        self.feasibility_delays: int = 0
        self.st = ClimbState()
        self._cache = None
        self.done = False
        self.ok = False
        self.result: dict = {}

    # ---------------- 生命周期 ----------------
    def start(self, rope_world_x: float, gap_px: Optional[float] = None,
              top_y: Optional[float] = None, bottom_y: Optional[float] = None,
              dst_y: Optional[float] = None, dst_pid: Optional[int] = None):
        now = time.perf_counter()
        self._gap_px = gap_px
        self.st = ClimbState(phase="WALK", t_phase=now, rope_world_x=float(rope_world_x),
                             t_start=now, last_progress=now,
                             top_y=None if top_y is None else float(top_y),
                             bottom_y=None if bottom_y is None else float(bottom_y),
                             dst_y=None if dst_y is None else float(dst_y),
                             dst_pid=None if dst_pid is None else int(dst_pid))
        self.rc.rope_world_x = float(rope_world_x)
        try:
            wp0 = self.rc.world_fn() if self.rc.world_fn else None
            self.st.start_platform = self.rc.platform_of(wp0) if wp0 else None
            if wp0 is not None:
                self.st.walk_y0 = float(wp0[1])
        except Exception:
            wp0 = None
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
        # C-257：扫绳闭环状态
        self._scan_gain = 1.0        # 实测位移 / 期望位移（EMA 平滑）
        # C-332：扫绳闭环的"延迟采样 + 异常不采信"状态
        self._scan_measure_at = 0.0
        self._scan_sign_flips = 0
        # C-332：ALIGN 起跳前的世界 X 稳定计数
        self._align_wx_prev = None
        self._align_stable_n = 0
        self._scan_expect_px = 0.0   # 本轮期望位移（带符号）
        self._scan_start_wx = None   # 本轮起点世界 x
        self._scan_gain_used = 1.0
        self._scan_prev_resid = None
        self._scan_prev_dir = None
        # C-289：本轮扫绳语义（是否"朝绳单向走近"）与世界残差快照 ——
        # 供 `_tick_jump` 的重抓斜跳判断方向，必须在 start 归零。
        self._scan_toward_rope = False
        self._scan_world_resid = None
        # C-291：上一轮重抓是不是"纯垂直 ↑+跳"（禁止连续赌纯垂直，见 `_tick_jump`）
        self._scan_prev_vertical = None
        self._last_wx = None
        self._last_progress_wx = time.perf_counter()
        # C-292：HOLD 期 world_y / 锚点 y 独立停滞计时（每条绳重新起算）
        self._hold_wy_ref = None
        self._hold_wy_since = time.perf_counter()
        self._hold_ay_ref = None
        # C-310：本次爬绳的拟人化时序抖动（以 ClimbCfg 为基准 ±12%~15%，保安全下限）
        self._sample_climb_timings()
        self._hold_ay_since = time.perf_counter()
        # C-292：WALK 台沿防掉层状态
        self._plat_lo = None
        self._plat_hi = None
        self._walk_soft_done = False
        self._walk_back_key = None
        self._walk_back_until = 0.0
        self._walk_back_tries = 0
        # C-298：高速到位的短停稳窗口与过冲历史清理计数（每条绳重新起算）
        self._walk_settle_until = 0.0
        self._walk_overshoot_clears = 0
        # C-205：本轮用的是什么抓法（stand / jump），以及"下一轮强制起跳抓"开关。
        self._grab_mode = "jump"
        self._force_jump_grab = False
        # C-219：记录进入会话时的世界 Y，用于"掉层后禁止盲扫"
        self._start_wy = None
        self._start_wy_hist = []            # C-256：掉落基准采样缓冲
        self._start_wy_last = None          # C-256：上一帧 world_y（抖动检测）
        self._drop_spike_until = 0.0        # C-256：疑似掉层复核截止时刻
        self._on_rope = False
        self._hold_verified = False
        self._so_dir = None
        self._so_step_until = 0.0
        self._anchor_y_prev = None
        self._anchor_y_since = 0.0
        # C-243：受击无敌帧（被怪打断时的快抓窗口）
        self._iframe_until = 0.0
        self._iframe_hits = 0
        self._last_steady = None        # (now, wx, anchor_x)
        self._knock_events = 0
        self._knock_at = 0.0
        self._knock_land_until = 0.0
        self._hold_knock_off_n = 0
        self._knock_recover_n = 0
        self._climbed_on_rope = False
        self._high_hold_since = 0.0
        self._from_walk_align_retry = False
        self._golden_diag_jump = False
        self._golden_diag_dir = None
        # C-383：惯性边直跳 / 脱困保护窗 / 撞墙反向轻拉状态
        self._momentum_jump = False
        self._momentum_dir = None
        self._mom_vx_hist = []
        self._stuck_jump_until = 0.0
        self._sj_dir = None
        self._sj_jump_at = 0.0
        self._sj_jump_down = False
        self._sj_jump_up_at = 0.0
        self._sj_jump_released = False
        self._sj_dir_up_at = 0.0
        self._wall_bump_x0 = None
        self._wall_bump_at = 0.0
        self._wall_bump_dir = None
        self._wall_pull_key = None
        self._wall_pull_until = 0.0
        self._wall_pull_done_dir = None
        self._walk_align_fall_n = 0
        self._hold_last_wx = None
        self._hold_miss = 0
        self._from_recede = False
        self._dir_released_at = 0.0
        self._last_held_dir_at = 0.0
        self._reanchor_log_at = 0.0
        self._hold_air_log_at = 0.0
        self._align_feas_since = 0.0
        self._reanchor_skip = 0
        self._reanchor_prev_err = None
        self._no_world_since = None
        self._noworld_logged = False
        self._world_bias = 0.0
        self._wx_hist = []
        # C-208：每次 start 都必须清掉会话级的一次性标志，否则同一次跑图里
        # 第 2 条绳开始就再也打不出"视野绳与世界坐标不符"的诊断。
        self._vis_mismatch_logged = False
        self._ra_cache = None
        self._scan_prev_src = None
        # C-213：窄台 / 台旁绳 相关状态
        self._clamped_target_x = None
        self._off_edge_dx = 0.0
        self._narrow_walk = False
        self._air_key = None
        self._air_release_at = 0.0
        # C-352：首跳微抛物线**不在起跳瞬间按方向键**（会以满水平速度飞 50~70px），
        # 改为纯垂直离地、到顶点附近再短按一下。
        self._air_press_key: Optional[str] = None
        self._air_press_at: float = 0.0
        self._air_press_hold: float = 0.0
        self._runup_jump = False
        self._pending_air_key = None
        self._air_hold_sec = 0.17
        self._jump_release_at = 0.0
        self._jump_released = False
        self._settle_started_at = 0.0
        self._pulse_key = None
        self._pulse_ready_at = 0.0
        self._pulse_up_at = 0.0
        self.result = {}
        self.log(f"[climb] 开始 → 目标绳 world x={rope_world_x:.0f}"
                 + ("" if top_y is None else f" 绳顶 y={float(top_y):.0f}"))
        # C-373：起步即低于绳底 >110px（已掉层，目标绳够不到）→ 立刻止损交回重规划
        try:
            if (self.st.bottom_y is not None and wp0 is not None
                    and (float(wp0[1]) - float(self.st.bottom_y)) > 110.0):
                _below = float(wp0[1]) - float(self.st.bottom_y)
                self.abort(f"起步位置低于绳底 {_below:.0f}px（不可达）")
        except Exception:
            pass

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
        """视觉绳相对角色的屏幕差；**远场且与世界坐标矛盾时返回 None**。

        C-201：`_frame_anchor_rope()` 取的是"视野内离角色最近的那条绳"，不是
        "目标绳"。超高图里角色贴地图左/右边界时目标绳常在屏幕外，于是拿到
        隔壁那条（实测 anchor=20、目标绳 -316 应在屏幕外，却报 +183~+326），
        后续"起跳前修正"就按这个差值把角色往反方向推，越修越偏、必然抓空。

        世界坐标在同一张图上是 1:1 投到屏幕的（`bounds` 换算同口径），所以
        `rope_world_x - world_x` 就是"目标绳应有的屏幕差"。

        C-208：但"世界坐标是裁判"这个前提在爬绳期**不成立** —— 101000000 的
        小地图是 scrolled 视口，角色纵向快速移动时 `world_x` 会被连带打偏
        600~900px（`_run_c207.log` 21:29:16：视野绳就在角色右侧 +5px，
        `world_x` 却报 +864px 之外）。真正的判据是**屏幕距离**：

          * `|dx| ≤ VIS_NEAR_PX`：绳就贴在角色身边，不可能是"隔壁那条"
            （C-201 的误判场景实测是 +183~+326px）→ **无条件以视野绳为准**，
            并顺手把世界坐标反锚定回来（偏差多大都认，上限 VIS_REANCHOR_MAX）；
          * 否则才退回旧规则：与世界预期差 ≤ `VIS_REANCHOR_PX`（或世界坐标
            冻结）→ 重锚后用视野绳，超出则忽略。
        """
        ax = self._anchor_x(anchor)
        if ax is None or rope is None:
            return None
        try:
            if isinstance(rope, (tuple, list)) and len(rope) >= 2:
                dx = float(rope[1])
                rx = float(ax) + dx
            else:
                rx = float(rope.x)
                dx = rx - ax
        except Exception:
            return None
        rope_wx = self.st.rope_world_x
        exp = None
        if world is not None and rope_wx is not None:
            try:
                exp = float(rope_wx) - float(world[0])
            except Exception:
                exp = None
        # ---- 近场：无条件可信 ----
        if abs(dx) <= self.VIS_NEAR_PX:
            if exp is not None:
                err = float(dx) - float(exp)     # = world_x - world_x_true
                if (abs(err) > self.VIS_TRUST_PX
                        and abs(err) <= self.VIS_REANCHOR_MAX):
                    self._reanchor_world_x(err, dx, exp, "near")
            return dx
        # ---- 远场：仍要世界坐标做裁判 ----
        if exp is not None:
            err = float(dx) - float(exp)
            if abs(err) > self.VIS_TRUST_PX:
                stale = self._world_x_stale()
                if abs(err) <= self.VIS_REANCHOR_PX or stale:
                    self._reanchor_world_x(err, dx, exp, "stale" if stale else "window")
                    return dx
                if not getattr(self, "_vis_mismatch_logged", False):
                    self._vis_mismatch_logged = True
                    self.log(f"[climb] 视野绳 x={rx:.0f} 与目标绳预期差 {exp:+.0f}px "
                             f"不符（实差 {dx:+.0f}，差 {err:+.0f}px 超出重锚窗且离角色"
                             f" >{self.VIS_NEAR_PX:.0f}px）→ 忽略视觉绳，只信世界坐标")
                    self._vis_rope_ignored = True     # C-258：供起跳前修正护栏使用
                return None
        return dx

    # ---- C-207：世界坐标漂移的重锚窗口 ----
    # 真机 `logs/_run_c205g.log` 15:38:08：`视野绳 x=728 与目标绳预期差 -61px
    # 不符（实差 +39）→ 忽略视野绳，只信世界坐标`。问题是那会儿世界坐标**本身
    # 已经冻结**（紧接着就是 `世界坐标连续 8 次完全相同`），于是"只信世界坐标"
    # = 拿着一个错坐标去对准绳位，扫绳 3 次上升 0px 后中止。
    # 视觉绳是**直接观测**（屏幕像素），只要它还认得出目标绳，就该用来救场：
    # 偏差在窗口内 → 用视野绳引导横移，同时把世界坐标反向锚定回来。
    HOLD_NOWORLD_GRACE = 1.5      # 丢帧多久开始用视觉证据判断（并打一行日志）
    HOLD_NOWORLD_MAX = 6.0        # 有视觉证据时最多容忍这么久
    VIS_TRUST_PX = 45.0           # ≤ 此值：视觉与世界互相印证（C-209/212：80 太松，树干易误锁）
    VIS_REANCHOR_PX = 240.0       # ≤ 此值（或世界坐标疑似冻结）：以视野绳为准并重锚
    VIS_NEAR_PX = 140.0           # C-208：绳离角色屏幕差 ≤ 此值 → 必是目标绳，无条件可信
    REANCHOR_CALM_SEC = 0.4       # C-227：刚松键/扫绳/起跳后的停稳窗（窗内不锚定）
    REANCHOR_SANE_MAX = 120.0     # C-225：超过这个偏差一律不采信（视野认错绳/世界冻结）
    REANCHOR_STEP_MAX = 60.0      # C-211：单次反锚定上限
    REANCHOR_TOTAL_MAX = 240.0    # C-211：反锚定累计上限
    VIS_REANCHOR_MAX = 1400.0     # C-208：近场重锚的偏差上限（再大说明认错绳/视野脏）
    WORLD_STALE_SEC = 1.2         # 世界 x 这么久没动过 → 怀疑冻结
    HOLD_FALL_PX = 130.0          # C-208：HOLD 里世界 y 掉这么多且头顶无绳 → 判掉落
    # C-285：起跳后抓绳锁定（SKILL Phase 3 post-jump lockout guard）。
    # 起跳瞬间人还在原地，低矮绳索的判定框就能"碰到" → HOLD 首帧会提前判
    # 抓住/抓空。所有 JUMP→HOLD 路径都必须设 `_grab_lock_until`。
    POST_JUMP_LOCK_SEC = 0.15

    def _world_x_stale(self, window: Optional[float] = None) -> bool:
        """世界 x 最近 `WORLD_STALE_SEC` 是否几乎没变（冻结判定）。"""
        now = time.perf_counter()
        win = float(self.WORLD_STALE_SEC if window is None else window)
        hist = [t for t in getattr(self, "_wx_hist", []) if now - t[0] <= win]
        if len(hist) < 3:
            return False
        xs = [x for _, x in hist]
        return (max(xs) - min(xs)) < 3.0

    def _note_wx_history(self, wx) -> None:
        try:
            wx = float(wx)
        except (TypeError, ValueError):
            return
        hist = getattr(self, "_wx_hist", None)
        if hist is None:
            hist = self._wx_hist = []
        now = time.perf_counter()
        hist.append((now, wx))
        if len(hist) > 24:
            del hist[:-24]

    def _reanchor_world_x(self, err: float, dx: float, exp: float,
                          why: Any = "window") -> None:
        """C-207/C-208：把世界坐标按视野绳反锚定（`world_x_true = world_x - err`）。

        `why` 只影响日志措辞（"near" 近场直采 / "window" 重锚窗内 / "stale" 冻结）。
        """
        old_bias = float(getattr(self, "_world_bias", 0.0) or 0.0)
        # C-225：**反锚定必须验明正身**，否则会自我拉扯（`_run_c224_23min.log` 71 次）。
        # 三条前置：① 没有任何方向键在按（横向指令已释放，位置是"静止观测"）；
        #           ② 偏差幅度在可信范围（|err| ≤ REANCHOR_SANE_MAX=120px）；
        #           ③ 连续两次观测方向一致（防单帧抖动）。
        _h = getattr(getattr(self, "st", None), "held_dir", None)
        if _h is not None:
            self._reanchor_skip = getattr(self, "_reanchor_skip", 0) + 1
            return
        # C-226：**只在"站稳"或"确认已吸附上绳"时才允许反锚定**。
        # 空中/抓空阶段（HOLD 初期、JUMP、RECEDE）单次视觉偏差就能把 `_world_bias`
        # 拉 ±60px，正是 `_run_c225.log` 里仍有 35 次反复拉扯的来源。
        _phase = str(getattr(getattr(self, "st", None), "phase", "") or "")
        _on_rope = bool(getattr(self, "_on_rope", False))
        if not (_phase in ("WALK", "ALIGN") or _on_rope):
            self._reanchor_skip = getattr(self, "_reanchor_skip", 0) + 1
            return
        # C-230：**台旁绳且预期就有较大偏移** → 视野差大是正常的，不许拉 bias。
        if (abs(float(getattr(self, "_off_edge_dx", 0.0))) > 15.0
                and abs(float(err)) > 20.0):
            self._reanchor_skip = getattr(self, "_reanchor_skip", 0) + 1
            return
        # C-227：**停稳窗** —— 刚松键/刚扫绳/刚起跳的 0.4s 内，位置仍在惯性里，
        # 此时任何"世界 vs 视野"的偏差都不可信（真机表现为连续 ±60px 来回拉）。
        try:
            _now = time.perf_counter()
            _calm_after = max(float(getattr(self, "_micro_done_at", 0.0)),
                              float(getattr(self, "_jump_release_at", 0.0)),
                              float(getattr(self, "_recede_done_at", 0.0)),
                              float(getattr(self, "_dir_released_at", 0.0) or 0.0))
        except (TypeError, ValueError):
            _now, _calm_after = 0.0, 0.0
        if _now and (_now - _calm_after) < float(getattr(self, "REANCHOR_CALM_SEC", 0.4)):
            self._reanchor_skip = getattr(self, "_reanchor_skip", 0) + 1
            return
        if abs(float(err)) > float(getattr(self, "REANCHOR_SANE_MAX", 120.0)):
            self._reanchor_skip = getattr(self, "_reanchor_skip", 0) + 1
            return
        _prev_err = getattr(self, "_reanchor_prev_err", None)
        self._reanchor_prev_err = float(err)
        if (_prev_err is None or (float(_prev_err) * float(err)) <= 0.0
                or abs(float(err) - float(_prev_err)) > 60.0):
            # 方向翻转 / 幅度突变 → 这一帧不采信（等下一帧确认）
            if _prev_err is not None:
                self._reanchor_skip = getattr(self, "_reanchor_skip", 0) + 1
                return
        # C-211：单次反锚定幅度必须夹住 —— scrolled 视口在半空匹配漂移时会给出
        # 几百像素的脏偏移，直接写进 `_world_bias` 会污染后续所有动作
        # （爬绳方向、起跳点判断全跟着错）。单次 ≤ ±60px，绝对值 ≤ ±240px。
        _step_max = float(getattr(self, "REANCHOR_STEP_MAX", 60.0))
        _total_max = float(getattr(self, "REANCHOR_TOTAL_MAX", 240.0))
        _err = max(-_step_max, min(_step_max, float(err)))
        self._world_bias = max(-_total_max, min(_total_max, _err))
        near = (why == "near")
        if abs(self._world_bias - old_bias) < 12.0 and not near and why != "stale":
            return
        label = {"near": "绳在近场，直接采信视野",
                 "stale": "世界坐标疑似冻结",
                 "window": "偏差在重锚窗内"}.get(str(why), "偏差在重锚窗内")
        try:
            _nlog = time.perf_counter()
        except Exception:
            _nlog = 0.0
        if _nlog and (_nlog - float(getattr(self, "_reanchor_log_at", 0.0) or 0.0)) < 0.5:
            return
        self._reanchor_log_at = _nlog
        self.log(f"[climb] 视野绳与世界坐标不符（差 {err:+.0f}px，{label}）"
                 f"→ 以视野绳为准并反锚定：世界 x 修正 {self._world_bias:+.0f}px"
                 f"（屏幕差 {dx:+.0f} / 原预期 {exp:+.0f}）")

    def _wx(self, wp):
        """C-207：把反锚定的世界坐标偏差应用到残差计算上。"""
        if wp is None:
            return None
        try:
            return float(wp[0]) - float(getattr(self, "_world_bias", 0.0) or 0.0)
        except (TypeError, ValueError):
            return None

    WX_MED_N = 3                  # C-291：world_x 中值滑窗样本数

    def _wx_smooth(self, wx=None) -> Optional[float]:
        """C-291：world_x 中值平滑（取世界 x 短历史最近 N 个样本的中值）。

        scrolled 小地图的 world_x 以 16px 为一格量化，滚屏匹配一抖就是整格（甚至
        两格）。扫绳方向与残差直接吃这种跳变就会"明明偏左却往右扫"，实机
        `grind_20261207_142749.log` 的 `Δx=-13 → -52.9 → -87.1 → +143.3` 这种
        锯齿有一半是量化本身。3 帧中值把单帧跳变压掉，代价 ≈1 帧（25ms）延迟，
        相对 0.22s 级的扫绳动作可以忽略。历史由 `_world()` 每 tick 写入。
        """
        try:
            hist = list(getattr(self, "_wx_hist", []) or [])
        except TypeError:
            hist = []
        vals = [float(x) for _, x in hist[-int(self.WX_MED_N):]]
        if not vals:
            try:
                return None if wx is None else float(wx)
            except (TypeError, ValueError):
                return None
        vals.sort()
        return vals[len(vals) // 2]

    # ---- C-208：`rope_above` 必须带缓存 ----
    # `RopeClimber._rope_above_head()` 在没有后台 sensor 时会**同步**走
    # "抓帧 → 铭牌定位 → 绳列扫描"（实测 100~300ms）。HOLD 相位每秒问一次、
    # 丢帧分支每 tick 问一次 —— 真机 `_run_c207.log` 的 `最慢tick=100~141ms`
    # 就是这么来的。绳是否存在这一秒内不会变，缓存 0.45s 完全够用。
    ROPE_ABOVE_TTL = 0.45

    SCREEN_CENTER_X = 683.0       # C-293：视口中心（角色在屏幕上的近似 x）

    def _expect_rope_screen_x(self, anchor, wp):
        """C-293：`anchor` 丢失时，估算"目标绳"的预期屏幕 X。

        `_rope_above()` 一旦收到 `expect_x=None` 就会**完全跳过** `RopeSensor.cols`
        （没法比较），HOLD 于是在铭牌被绳/UI 遮挡的几秒里拿不到任何视觉证据 ——
        实机表现为 `rope_above=None` 一路到底、最后按世界坐标超时判死。

        角色在屏幕上近似固定在视口中心，绳与角色的屏幕差 ≈ 世界 x 差，所以：
            expect_x ≈ screen_center_x + (rope_world_x - wx)
        连世界坐标都没有时退回视口中心（至少让绳列信息还能被匹配到）。
        """
        try:
            if anchor is not None:
                return float(anchor[0])
        except (TypeError, ValueError, IndexError):
            pass
        cx = float(getattr(self.rc, "screen_center_x", self.SCREEN_CENTER_X)
                   or self.SCREEN_CENTER_X)
        try:
            rx = getattr(self.st, "rope_world_x", None)
            wx = None if wp is None else float(wp[0])
            if rx is not None and wx is not None:
                return cx + (float(rx) - wx)
        except (TypeError, ValueError):
            pass
        return cx

    HEAD_VIS_TTL = 0.6       # C-354：头顶 ROI 命中结果的有效期

    def _sensor_head_ok(self, now: float) -> Optional[bool]:
        """C-354 / C-377：传感器头顶 ROI 单帧高分或连续多帧共识命中 → 直接判定"绳在头顶"。"""
        sens = getattr(self, "sensor", None) or getattr(self.rc, "sensor", None)
        if sens is None:
            return None
        fn = getattr(sens, "is_head_accepted", None)
        if callable(fn):
            try:
                res = fn(now=now, ttl=self.HEAD_VIS_TTL)
            except Exception:
                res = None
            if res is True:
                acc = getattr(sens, "last_head_accepted", None) or getattr(sens, "last_head", None)
                if acc is not None:
                    try:
                        self.dbg["head_roi_score"] = round(float(acc[0]), 3)
                        self.dbg["head_roi_dx"] = round(float(acc[1]), 1)
                    except Exception:
                        pass
                return True
            if res is False:
                return False
            return None
        hh = getattr(sens, "last_head", None)
        if not hh:
            return None
        try:
            score, _dx, ts = hh
        except (TypeError, ValueError):
            return None
        if (now - float(ts)) > self.HEAD_VIS_TTL:
            return None
        if float(score) >= float(getattr(sens, "HEAD_SCORE_OK", 0.70)):
            try:
                self.dbg["head_roi_score"] = round(float(score), 3)
                self.dbg["head_roi_dx"] = round(float(_dx), 1)
            except Exception:
                pass
            return True
        return False

    def _head_verified_dx(self, now: float, min_ts: float = 0.0) -> Optional[float]:
        """C-377 / C-378：仅在 `head_roi_match` 稳定采信时返回主画面 `vis_dx`（超 ±95px 或早于 min_ts 视为无效）。"""
        if self._sensor_head_ok(now) is not True:
            return None
        sens = getattr(self, "sensor", None) or getattr(self.rc, "sensor", None)
        if sens is None:
            return None
        acc_ts = None
        acc = getattr(sens, "last_head_accepted", None)
        if acc is not None and len(acc) >= 3:
            try:
                acc_ts = float(acc[2])
            except (TypeError, ValueError):
                acc_ts = None
        if acc_ts is None:
            hh0 = getattr(sens, "last_head", None)
            if hh0 is not None and len(hh0) >= 3:
                try:
                    acc_ts = float(hh0[2])
                except (TypeError, ValueError):
                    acc_ts = None
        if min_ts > 0.0 and (acc_ts is None or acc_ts <= float(min_ts)):
            return None
        dx_val = None
        fn = getattr(sens, "head_accepted_dx", None)
        if callable(fn):
            try:
                dx_val = fn(now=now, ttl=self.HEAD_VIS_TTL)
            except Exception:
                dx_val = None
        if dx_val is None:
            hh = getattr(sens, "last_head", None)
            if hh and len(hh) >= 3:
                try:
                    if (now - float(hh[2])) <= self.HEAD_VIS_TTL:
                        dx_val = float(hh[1])
                except (TypeError, ValueError):
                    dx_val = None
        if dx_val is None:
            return None
        try:
            dx_f = float(dx_val)
        except (TypeError, ValueError):
            return None
        if abs(dx_f) > 95.0:
            return None
        return dx_f

    def _rope_above(self, now: float, expect_x) -> Optional[bool]:
        hit = getattr(self, "_ra_cache", None)
        _head_ok = self._sensor_head_ok(now)
        if _head_ok is not None:
            self._ra_cache = (now, _head_ok)
            return _head_ok
        if hit is not None and (now - hit[0]) < self.ROPE_ABOVE_TTL:
            return hit[1]
        # C-219：有后台 sensor 时**绝不**同步抓帧（实测 140ms/次，直接卡死控制环）。
        # sensor 的 `cols` 里就有绳列信息，直接据此判"头上还有没有绳"。
        sens = getattr(self, "sensor", None)
        if sens is not None:
            latest = getattr(sens, "latest", None)
            if isinstance(latest, (tuple, list)) and len(latest) >= 5:
                try:
                    ts = float(latest[0])
                    cols = latest[4] or []
                except (TypeError, ValueError):
                    cols = None
                if cols is not None and abs(now - ts) <= 1.2:
                    try:
                        ex = None if expect_x is None else float(expect_x)
                    except (TypeError, ValueError):
                        ex = None
                    val = None
                    if ex is not None:
                        # C-292：容差 12 → **28px**。小地图一档就是 16px，斜跳后
                        # 角色与绳列本来就会差半档到一档；12px 让"绳明明还在头上"
                        # 被判成 `rope_above=None`，HOLD 于是空等到超时。
                        val = any(abs(float(getattr(c, "x", ex)) - ex) <= 28.0 for c in cols)
                    self._ra_cache = (now, val)
                    return val
            # sensor 存在但数据过期：宁可用缓存/None，也不再同步抓帧
            self._ra_cache = (now, None)
            return None
        t0 = time.perf_counter()
        try:
            val = self.rc._rope_above_head(expect_x)
        except Exception:
            val = None
        cost = (time.perf_counter() - t0) * 1000.0
        self._ra_cache = (now, val)
        if cost >= 30.0:
            self.log(f"[climb] rope_above 检测 {cost:.0f}ms（无后台 sensor，"
                     f"控制环被同步抓帧阻塞；phase={self.st.phase}）")
        return val

    def _seam_surface_dy(self, a, b) -> Optional[float]:
        """C-293：两个平台在"接缝处"的表面高差（px）；算不出来返回 `None`。

        取重叠段中点为参考 x；端点相接（不重叠）时取双方靠近对方的端点。
        `surface_y_at` 在链的空隙会回落到最近端点，正好覆盖端点相接的情形。
        """
        try:
            _alo, _ahi = float(a.x_min), float(a.x_max)
            _blo, _bhi = float(b.x_min), float(b.x_max)
            lo, hi = max(_alo, _blo), min(_ahi, _bhi)
            if hi >= lo:
                x = (lo + hi) / 2.0
            elif _bhi < _alo:                 # b 在 a 左侧
                x = (_bhi + _alo) / 2.0
            else:                             # b 在 a 右侧
                x = (_ahi + _blo) / 2.0
            return abs(float(a.surface_y_at(x)) - float(b.surface_y_at(x)))
        except Exception:                                  # noqa: BLE001
            return None

    def _merged_bounds(self, node, graph) -> tuple:
        """C-293：把"可一脚踩过去"的斜坡接缝段合并成联合 `[lo, hi]`。

        只取单个 `node` 的 `[x_min, x_max]` 会把斜坡的接缝当成台沿：
        走过 dx≈0 的接缝就换了 id，随后 `WALK_EDGE_SOFT_PX` / `SCAN_EDGE_KEEP_PX`
        以为"快掉下去了"→ 提前松键停步 / 反向扫绳，实机表现为斜坡上反复原地打转。

        合并条件：`graph.seam_peers()` 命中（端点相接、高差 ≤60px）**且**
        本方法复核的接缝表面高差 ≤`SEAM_MERGE_DY`（56px，真台阶 92px 不会进来）。
        """
        try:
            lo, hi = float(node.x_min), float(node.x_max)
        except (TypeError, ValueError, AttributeError):
            return (None, None)
        try:
            peers = graph.seam_peers(int(node.id))
        except Exception:                                  # noqa: BLE001
            peers = ()
        for _pid in list(peers or ()):
            try:
                if int(_pid) == int(node.id):
                    continue
            except (TypeError, ValueError):
                continue
            nb = (getattr(graph, "nodes", None) or {}).get(_pid)
            if nb is None:
                continue
            _dy = self._seam_surface_dy(node, nb)
            if _dy is None or float(_dy) > float(self.SEAM_MERGE_DY):
                continue
            try:
                lo = min(lo, float(nb.x_min))
                hi = max(hi, float(nb.x_max))
            except (TypeError, ValueError):
                continue
        return (lo, hi)

    SEAM_MERGE_DY = 56.0        # C-293：接缝合并的表面高差上限（与 WALK_SIBLING_DY 同量级）

    def _plat_bounds(self, wp):
        """C-292：当前位置所属平台的左右边界 `(x_min, x_max)`；取不到 → `(None, None)`。

        扫绳/走位的"往台外走会掉层"判据都靠它。优先用 `platform_of` 现算
        （HOLD/RECEDE 里 `_plat_lo/_hi` 是 WALK 阶段的缓存，可能已经过期）。
        C-293：边界改为**合并斜坡接缝段**后的联合区间（见 `_merged_bounds`）。
        """
        try:
            pid = self.rc.platform_of(wp) if hasattr(self.rc, "platform_of") else None
            graph = getattr(self.rc, "graph", None)
            node = graph.nodes.get(pid) if (pid is not None and graph is not None) else None
            if node is None:
                return (None, None)
            return self._merged_bounds(node, graph)
        except Exception:                                  # noqa: BLE001
            return (None, None)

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

    # -------- C-310：爬绳时序微抖动（保持 ClimbCfg 默认值不变，安全下限兜底） --------
    @staticmethod
    def _trunc_gauss(mu: float, sigma: float, lo: float, hi: float) -> float:
        try:
            from src.core.humanize import trunc_gauss
            return float(trunc_gauss(mu, sigma, lo, hi))
        except Exception:
            import random
            v = random.gauss(mu, sigma)
            return float(max(lo, min(hi, v)))

    def _sample_climb_timings(self) -> None:
        """每次抓绳/爬绳采样本次会话的 `prehold`/`jump_hold`/`top_hold_sec`/`scan_step_sec`。

        以 `ClimbCfg` 原基准为中心做 ±12%~15% 截断正态微抖动，同时设严格安全下限：
          - `prehold`:      >= max(0.06, base * 0.85)（常态下不低于 0.085s）
          - `jump_hold`:    >= max(0.065, base * 0.85)（默认 0.085 → [0.072, 0.098]）
          - `top_hold_sec`: >= max(0.85, base * 0.85)（默认 1.0 → [0.85, 1.15]）
          - `scan_step_sec`: >= base（默认 0.11 → [0.11, min(SCAN_HOLD_MAX, 0.1265)]）
        """
        cfg = self.cfg
        # C-334：up↓ → alt↓ 预压延迟改为 **80~145ms 连续分布**（up 已按稳、跳键稍后到）
        p_base = max(0.08, float(getattr(cfg, "prehold", 0.10) or 0.10))
        p_lo, p_hi = 0.080, 0.145
        p_lo = max(0.06, p_base * 0.85)
        p_hi = max(p_lo, p_base * 1.15)
        self._run_prehold = self._trunc_gauss((p_lo + p_hi) / 2.0,
                                              (p_hi - p_lo) / 6.0, p_lo, p_hi)
        # C-334：抓空 HOLD 超时与重试前静默停顿（纯拟人，不影响落点物理）
        self._run_hold_timeout = float(self._rv(1.65, 2.15))
        self._run_retry_pause = float(self._rv(0.35, 0.65))

        j_base = max(0.065, float(getattr(cfg, "jump_hold", 0.085) or 0.085))
        j_lo = max(0.065, j_base * 0.85)
        j_hi = max(j_lo, j_base * 1.15)
        self._run_jump_hold = self._trunc_gauss(j_base, j_base * 0.06, j_lo, j_hi)

        t_base = max(0.85, float(getattr(cfg, "top_hold_sec", 1.0) or 1.0))
        t_lo = max(0.85, t_base * 0.85)
        t_hi = max(t_lo, t_base * 1.15)
        self._run_top_hold_sec = self._trunc_gauss(t_base, t_base * 0.06, t_lo, t_hi)

        s_base = max(0.05, float(getattr(cfg, "scan_step_sec", 0.11) or 0.11))
        s_cap = float(getattr(self, "SCAN_HOLD_MAX", 0.15) or 0.15)
        s_lo = s_base
        s_hi = max(s_lo, min(s_cap, s_base * 1.15))
        self._run_scan_step_sec = self._trunc_gauss((s_lo + s_hi) * 0.5, max(1e-4, (s_hi - s_lo) / 3.0), s_lo, s_hi)

    def _rv(self, lo: float, hi: float) -> float:
        """区间随机（优先 humanize.gauss_range，缺失时均匀分布）。"""
        try:
            h = getattr(self, "human", None)
            if h is not None and hasattr(h, "gauss_range"):
                return float(h.gauss_range(lo, hi))
        except Exception:
            pass
        try:
            import random as _r
            return _r.uniform(float(lo), float(hi))
        except Exception:
            return (float(lo) + float(hi)) / 2.0

    def _eff_hold_timeout(self) -> float:
        """C-334：抓空 HOLD 的兜底超时（1.65~2.15s 随机，每会话采样一次）。"""
        try:
            v = getattr(self, "_run_hold_timeout", None)
            if v is None:
                v = self._rv(1.65, 2.15)
                self._run_hold_timeout = v
            return float(v)
        except Exception:
            return 1.9

    def _eff_retry_pause(self) -> float:
        """C-334：重试前静默停顿（350~650ms 随机）。"""
        try:
            v = getattr(self, "_run_retry_pause", None)
            if v is None:
                v = self._rv(0.35, 0.65)
                self._run_retry_pause = v
            return float(v)
        except Exception:
            return 0.5

    def _eff_prehold(self) -> float:
        v = getattr(self, "_run_prehold", None)
        if v is None:
            self._sample_climb_timings()
            v = self._run_prehold
        return float(v)

    def _eff_jump_hold(self) -> float:
        v = getattr(self, "_run_jump_hold", None)
        if v is None:
            self._sample_climb_timings()
            v = self._run_jump_hold
        return float(v)

    def _eff_top_hold_sec(self) -> float:
        v = getattr(self, "_run_top_hold_sec", None)
        if v is None:
            self._sample_climb_timings()
            v = self._run_top_hold_sec
        return float(v)

    def _eff_scan_step_sec(self) -> float:
        v = getattr(self, "_run_scan_step_sec", None)
        if v is None:
            self._sample_climb_timings()
            v = self._run_scan_step_sec
        return float(v)

    def _release_dir(self, now: Optional[float] = None):
        """只松开方向键（保留 up / 跳键）。"""
        if self.st.held_dir:
            self.rc.drv.key_up(self.st.held_dir)
            self.st.held_dir = None
            try:
                self._dir_released_at = float(now if now is not None else time.perf_counter())
            except Exception:
                pass

    def _release_all(self, now: Optional[float] = None):
        self._release_dir(now)
        if self.st.held_dir:
            self.rc.drv.key_up(self.st.held_dir)
            self.st.held_dir = None
            try:
                self._dir_released_at = float(now if now is not None else time.perf_counter())
            except Exception:
                pass
        for _pattr in ("_pulse_key", "_align_pulse_key"):
            _pk = getattr(self, _pattr, None)
            if _pk:
                try:
                    self.rc.drv.key_up(_pk)
                    self._dir_released_at = float(now if now is not None else time.perf_counter())
                except Exception:
                    pass
                setattr(self, _pattr, None)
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

    def _reset_air_press(self) -> None:
        """C-354：清空"空中延迟补按"状态（切相位/重进 JUMP 时必须清零）。"""
        self._air_press_key = None
        self._air_press_at = 0.0
        self._air_press_hold = 0.0
        self._air_release_at = 0.0
        self._jump_released = False
        try:
            self._air_key = None
        except Exception:
            pass

    def _clear_scan_memory(self) -> None:
        """C-367：退回 WALK 重对齐前清空旧扫绳记忆，禁止把 5 秒前旧残差带进下一轮起跳。"""
        self._scan_world_resid = None
        self._scan_toward_rope = False
        self._scan_prev_dir = None
        self._scan_prev_resid = None
        self._scan_prev_src = None
        self._scan_start_wx = None
        self._scan_expect_px = 0.0
        self._scan_measure_at = 0.0

    def _reset_hold_watchdogs(self, now: float) -> None:
        """C-367：重进 HOLD/WALK/JUMP/RECEDE 时复位 wy/锚点停滞看门狗，防止 HOLD t=0s 瞬间误中止。"""
        _t = float(now)
        self._hold_wy_ref = None
        self._hold_wy_since = _t
        self._hold_ay_ref = None
        self._hold_ay_since = _t
        self._anchor_y_prev = None
        self._anchor_y_since = 0.0
        self._hold_verified = False
        self._hold_progress_at = _t
        self._hold_timeout_warned = False
        self._last_log_el = -1
        self._stall60_rise = -999.0

    def _goto(self, phase: str, now: float):
        # C-354：**每次切相位都清空中补按残留** —— 上一跳的延迟补按绝不能串到
        # 下一跳/下一相位里（18:23:56 的"左右互搏"就是它）。
        try:
            self._reset_air_press()
        except Exception:
            pass
        if phase == "WALK":
            self._from_recede = False
            self._from_walk_align_retry = False
            self._walk_align_fall_n = 0
            self._world_bias = 0.0
            self._reanchor_prev_err = None
            self._walk_prev_d = None
            self._last_direct_diag = False
            try:
                self._clear_scan_memory()
            except Exception:
                pass
        if phase == "RECEDE":
            self._from_walk_align_retry = False
        if phase == "HOLD":
            self._from_walk_align_retry = False
            self._hold_knock_off_n = 0
            self._climbed_on_rope = False
            self._high_hold_since = 0.0
        if phase in ("WALK", "ALIGN", "HOLD", "RECEDE"):
            self._golden_diag_jump = False
            self._golden_diag_dir = None
        if phase == "WALK":
            self._momentum_jump = False
            self._momentum_dir = None
            self._wall_bump_x0 = None
            self._wall_bump_at = 0.0
            self._wall_bump_dir = None
            self._wall_pull_key = None
            self._wall_pull_until = 0.0
        if phase == "ALIGN":
            self._walk_align_fall_n = 0
            self._align_feas_since = 0.0
            self._align_pulse_key = None
            self._align_pulse_up_at = 0.0
            self._align_pulse_ready_at = 0.0
            self._align_prev_resid = None
            self._align_flips = 0
            self._align_vis_active = False
            self._align_vis_pulses = 0
            self._align_vis_lost_since = 0.0
            self._align_vis_min_ts = 0.0
        if phase in ("HOLD", "WALK", "JUMP", "RECEDE"):
            try:
                self._reset_hold_watchdogs(now)
            except Exception:
                pass
        self.st.phase = phase
        self.st.t_phase = now

    def _detach_rope(self, now: float):
        """C-290：主动脱离绳/梯（方向 + 跳）。

        挂在绳上时**纯横向键是无效的**（游戏里吸附状态吃掉位移），这也是
        `_recover_world_escape()` 在 RECOVER 里连发 15 次 `right 150ms` 完全
        没用的原因。这里复用 `_unstuck` 的老经验：先按住方向，再点一次跳。
        非阻塞：按键状态记在 `st.held_dir`，下次 tick 的 `_release_all()` 会松。
        """
        try:
            d = str(getattr(self.st, "step_dir", "") or "right")
            if d not in ("left", "right"):
                d = "right"
            self._hold(d)
            self.rc.drv.key_down(self.rc.jump_key)
            self.rc.drv.key_up(self.rc.jump_key)
        except Exception:
            pass

    def _step_off_dir(self, wp) -> str:
        """C-290：爬绳落地后的踏出方向 —— 朝平台内侧/下一条边，而不是固定 right。

        旧实现 `self.step_dir`（不是 `self.st.step_dir`）写在了会话对象上，
        数据类字段永远是默认 "right" → 不管角色在哪都往右盲走 0.22s，
        窄台上直接踏空掉层。
        """
        # ① PathFSM 知道下一条边朝哪走 → 优先听它的（它才掌握全局路线）
        try:
            hint = str(getattr(self.rc, "hint_dir", "") or "").lower()
            if hint in ("left", "right"):
                return hint
        except Exception:
            pass
        # ② 其次朝当前平台中心（一定不会踏空）
        try:
            pid = self.rc.platform_of(wp) if (wp and hasattr(self.rc, "platform_of")) else None
            g = getattr(self.rc, "graph", None)
            node = (getattr(g, "nodes", {}) or {}).get(int(pid)) if pid is not None else None
            if node is not None and wp is not None:
                cx = (float(node.x_min) + float(node.x_max)) / 2.0
                return "right" if cx >= float(wp[0]) else "left"
        except Exception:
            pass
        return "right"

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
        # C-207：同步回退是唯一会"在控制环里抓帧"的地方，实测 150~300ms。
        # 每次发生都把耗时打出来（含调用方），否则只能靠 `[control] tick 最大=`
        # 猜是谁把 40Hz 打成 3Hz。
        _t_sync = time.perf_counter()
        try:
            _f, anchor, rope = self.rc._frame_anchor_rope()
        except Exception:
            pass
        _sync_ms = (time.perf_counter() - _t_sync) * 1000.0
        if _sync_ms >= 30.0:
            self.log(f"[climb] 同步感知回退 {_sync_ms:.0f}ms（抓帧+铭牌+绳扫描，"
                     f"控制环被阻塞；phase={self.st.phase}）")
        self._cache = (now, anchor, rope, world_now)
        return anchor, rope, world_now

    # ---------------- 主 tick ----------------
    def tick(self, now: Optional[float] = None) -> str:
        now = now or time.perf_counter()
        # C-332：扫绳闭环的**延迟采样**（等落地滑行与 5Hz 小地图刷新完成再算位移）
        _sm_at = float(getattr(self, "_scan_measure_at", 0.0) or 0.0)
        if _sm_at > 0.0 and now >= _sm_at:
            self._scan_measure_at = 0.0
            try:
                self._recede_measure_gain(now)
            except Exception:
                pass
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
        elif ph == "STUCK_JUMP_WAIT":
            self._tick_stuck_jump_wait(now)
        return self.st.phase

    MOMENTUM_STAGGER_SEC = 0.025
    TOP_SIGNED_ABOVE_PX = 24.0
    TOP_SIGNED_BELOW_PX = 8.0
    STUCK_JUMP_HOLD_SEC = 0.085
    STUCK_JUMP_STAGGER_SEC = 0.025
    STUCK_JUMP_WAIT_SEC = 0.38
    WALL_BUMP_SEC = 0.70
    WALL_BUMP_PX = 5.0
    WALL_PULL_BACK_SEC = 0.20

    WALL_BUMP_ENTRY_GRACE_SEC = 0.90
    WALL_BUMP_KNOCK_GRACE_SEC = 1.50
    WALL_BUMP_NEAR_ROPE_PX = 45.0

    def _wall_bump_suppressed(self, now: float, d) -> bool:
        """C-383 修订：WALK 入场/受击硬直/近绳脉冲区不判撞墙（实机 204055 L36/L223 误触发）。"""
        try:
            if (float(now) - float(self.st.t_phase)) < float(self.WALL_BUMP_ENTRY_GRACE_SEC):
                return True
            if float(now) < float(getattr(self, "_iframe_until", 0.0) or 0.0):
                return True
            if float(now) < float(getattr(self, "_knock_land_until", 0.0) or 0.0):
                return True
            _ka = float(getattr(self, "_knock_at", 0.0) or 0.0)
            if _ka > 0.0 and (float(now) - _ka) < float(self.WALL_BUMP_KNOCK_GRACE_SEC):
                return True
            if d is not None and abs(float(d)) <= float(self.WALL_BUMP_NEAR_ROPE_PX):
                return True
        except (TypeError, ValueError):
            return False
        return False

    def _note_mom_vx(self, now: float, wx: float) -> None:
        hist = getattr(self, "_mom_vx_hist", None)
        if hist is None:
            hist = self._mom_vx_hist = []
        hist.append((float(now), float(wx)))
        if len(hist) > 24:
            del hist[:-24]

    def _cur_vx(self, now: float) -> Optional[float]:
        _nav_fn = getattr(self, "_nav_state_fn", None)
        if callable(_nav_fn):
            try:
                _ns = _nav_fn()
                if _ns is not None and bool(getattr(_ns, "micro_active", False)):
                    return float(getattr(_ns, "vx", 0.0) or 0.0)
            except Exception:
                pass
        v = self._wx_velocity()
        if v is not None:
            return float(v)
        try:
            hist = [item for item in getattr(self, "_mom_vx_hist", []) if float(now) - float(item[0]) <= 0.4]
            if len(hist) < 3:
                return None
            t0, x0 = hist[0]
            t1, x1 = hist[-1]
            dt = float(t1) - float(t0)
            if dt < 0.12:
                return None
            v_est = (float(x1) - float(x0)) / dt
            lim = float(getattr(self, "VX_MAX", 200.0))
            return max(-lim, min(lim, v_est))
        except Exception:
            return None

    def _can_momentum_takeoff(self, now: float, wp, _wx: float, _eff, _moving: bool):
        """C-383：惯性边顺向助跑斜跳前置条件检查；不满足则走静态停稳对齐。"""
        if not bool(getattr(self.cfg, "momentum_edge_enabled", True)):
            return None
        if not _moving:
            return None
        if int(getattr(self, "_grab_retry", 0) or 0) > 0:
            return None
        _held = str(getattr(self.st, "held_dir", "") or "")
        if _held not in ("left", "right"):
            return None
        _gap_m = self._conservative_gap(getattr(self, "_gap_px", None), wp)
        if _gap_m is not None and _gap_m <= float(self.cfg.stand_grab_gap):
            return None
        _lo = getattr(self, "_plat_lo", None)
        _hi = getattr(self, "_plat_hi", None)
        if _lo is None or _hi is None:
            return None
        plat_w = float(_hi) - float(_lo)
        if plat_w < float(getattr(self.cfg, "momentum_min_plat_w", 120.0) or 120.0):
            return None
        _off_abs = abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0))
        if bool(getattr(self, "_narrow_walk", False)) and _off_abs <= 15.0:
            return None
        if self.st.rope_world_x is None:
            return None
        pos_x = float(_eff) if _eff is not None else float(_wx)
        resid_rope = float(self.st.rope_world_x) - pos_x
        if abs(resid_rope) <= 10.0:
            return None
        vis_dx = None
        _hvis = self._head_verified_dx(now)
        if _hvis is not None and abs(float(_hvis) - resid_rope) <= 45.0 and (float(_hvis) * resid_rope) > 0.0:
            vis_dx = float(_hvis)
        dx_use = float(vis_dx) if vis_dx is not None else resid_rope
        if abs(dx_use) <= 10.0:
            return None
        _min_px = float(getattr(self.cfg, "momentum_min_px", 15.0) or 15.0)
        _max_px = float(getattr(self.cfg, "momentum_max_px", 42.0) or 42.0)
        if not (_min_px <= abs(dx_use) <= _max_px):
            return None
        dir_key = "right" if dx_use > 0.0 else "left"
        if dir_key != _held:
            return None
        vx = self._cur_vx(now)
        if vx is None or (float(vx) * dx_use) <= 0.0:
            return None
        if abs(float(vx)) < float(getattr(self.cfg, "momentum_min_vx", 55.0) or 55.0):
            return None
        room_ahead = (float(_hi) - pos_x) if dir_key == "right" else (pos_x - float(_lo))
        if room_ahead < float(getattr(self.cfg, "momentum_min_clearance_px", 45.0) or 45.0):
            return None
        return (dir_key, dx_use, vis_dx, float(vx), plat_w, room_ahead)

    def _feet_wy(self, wp) -> Optional[float]:
        if wp is None:
            return None
        try:
            _fo = getattr(self.rc, "feet_offset_world", 38.0)
            _fo_val = 38.0 if _fo is None else float(_fo)
            return float(wp[1]) + _fo_val
        except (TypeError, ValueError, IndexError):
            return None

    def _resolve_dst_y(self, wp, pid_now) -> Optional[float]:
        if getattr(self.st, "dst_y", None) is not None:
            return float(self.st.dst_y)
        g = getattr(self.rc, "graph", None)
        nodes = getattr(g, "nodes", None) or {}
        if getattr(self.st, "dst_pid", None) is not None:
            dn = nodes.get(int(self.st.dst_pid))
            if dn is not None:
                try:
                    rx = float(self.st.rope_world_x) if self.st.rope_world_x is not None else float(wp[0])
                    return float(dn.surface_y_at(rx))
                except Exception:
                    return float(getattr(dn, "y", 0.0))
        if getattr(self.st, "top_y", None) is not None:
            return float(self.st.top_y)
        return None

    def _platform_is_top(self, pid_now, wp) -> bool:
        if pid_now is None:
            return False
        try:
            if getattr(self.st, "dst_pid", None) is not None:
                return int(pid_now) == int(self.st.dst_pid)
            g = getattr(self.rc, "graph", None)
            nodes = getattr(g, "nodes", None) or {}
            n1 = nodes.get(pid_now)
            if self.st.start_platform is not None:
                n0 = nodes.get(self.st.start_platform)
                if n0 is not None and n1 is not None and int(pid_now) != int(self.st.start_platform):
                    return bool(float(n1.y) < float(n0.y) - 20.0)
            else:
                dy = self._resolve_dst_y(wp, pid_now)
                if n1 is not None and dy is not None and wp is not None:
                    _climbed = (self.st.y0_world is None or (float(self.st.y0_world) - float(wp[1])) >= 40.0)
                    return bool(abs(float(n1.y) - float(dy)) <= 16.0 and _climbed)
        except Exception:
            return False
        return False

    def _in_top_signed_band(self, wp, pid_now):
        """C-383：有符号到顶高度区间 `(dst_y - 24) <= feet_wy <= (dst_y + 8)` 配合平台归属确认。"""
        fwy = self._feet_wy(wp)
        dy = self._resolve_dst_y(wp, pid_now)
        if fwy is None or dy is None:
            return (False, fwy, dy)
        _lo = float(dy) - float(self.TOP_SIGNED_ABOVE_PX)
        _hi = float(dy) + float(self.TOP_SIGNED_BELOW_PX)
        if not (_lo <= float(fwy) <= _hi):
            return (False, fwy, dy)
        return (bool(self._platform_is_top(pid_now, wp)), fwy, dy)

    def _start_stuck_jump(self, now: float, dir_key: Optional[str], reason: str = "") -> None:
        """C-383：启动非阻塞脱困原子跳并进入 `STUCK_JUMP_WAIT`（0.38s 内禁止被掐断）。"""
        self._release_all(now)
        self._sj_dir = dir_key if dir_key in ("left", "right") else None
        if self._sj_dir is not None:
            self._hold(self._sj_dir)
            self._sj_jump_at = float(now) + float(self.STUCK_JUMP_STAGGER_SEC)
            self._sj_dir_up_at = float(now) + 0.18
        else:
            self._sj_jump_at = float(now)
            self._sj_dir_up_at = 0.0
        self._sj_jump_down = False
        self._sj_jump_up_at = 0.0
        self._sj_jump_released = False
        self._stuck_jump_until = float(now) + float(self.STUCK_JUMP_WAIT_SEC)
        self.log(
            f"[climb] 卡死脱困原子跳 {self._sj_dir or '原地'}（{reason}，"
            f"保护窗 {self.STUCK_JUMP_WAIT_SEC:.2f}s）→ STUCK_JUMP_WAIT"
        )
        self._goto("STUCK_JUMP_WAIT", now)

    def _tick_stuck_jump_wait(self, now: float) -> None:
        """C-383：STUCK_JUMP_WAIT 保护窗，按最小脉宽/错峰完成脱困跳，期间严禁提前松键或中止。"""
        drv = self.rc.drv
        if not getattr(self, "_sj_jump_down", False) and now >= float(getattr(self, "_sj_jump_at", 0.0)):
            try:
                drv.key_down(self.rc.jump_key)
            except Exception:
                pass
            self._sj_jump_down = True
            self._sj_jump_up_at = float(now) + float(self.STUCK_JUMP_HOLD_SEC)
        if (getattr(self, "_sj_jump_down", False)
                and not getattr(self, "_sj_jump_released", False)
                and now >= float(getattr(self, "_sj_jump_up_at", 0.0))):
            try:
                drv.key_up(self.rc.jump_key)
            except Exception:
                pass
            self._sj_jump_released = True
        _sd = getattr(self, "_sj_dir", None)
        if _sd is not None and now >= float(getattr(self, "_sj_dir_up_at", 0.0)):
            try:
                drv.key_up(_sd)
            except Exception:
                pass
            if self.st.held_dir == _sd:
                self.st.held_dir = None
            self._sj_dir = None
        if now < float(getattr(self, "_stuck_jump_until", 0.0)):
            return
        if getattr(self, "_sj_jump_down", False) and not getattr(self, "_sj_jump_released", False):
            try:
                drv.key_up(self.rc.jump_key)
            except Exception:
                pass
            self._sj_jump_released = True
        if getattr(self, "_sj_dir", None) is not None:
            try:
                drv.key_up(self._sj_dir)
            except Exception:
                pass
            if self.st.held_dir == self._sj_dir:
                self.st.held_dir = None
            self._sj_dir = None
        self._stuck_jump_until = 0.0
        wp = self._world()
        if wp is not None:
            self._last_wx = wp[0]
        self._last_progress_wx = float(now)
        self.st.phase = "WALK"
        self.st.t_phase = float(now)

    # ---------------- 各相位 ----------------
    def _world(self):
        try:
            wp = self.rc.world_fn() if self.rc.world_fn else None
        except Exception:
            wp = None
        # C-207：顺手留一条世界 x 的短历史，用来判断"坐标是不是冻结了"
        if wp is not None:
            self._note_wx_history(wp[0])
        return wp

    def _tick_walk(self, now: float):
        if (self.st.phase == "STUCK_JUMP_WAIT"
                or now < float(getattr(self, "_stuck_jump_until", 0.0) or 0.0)):
            self._tick_stuck_jump_wait(now)
            return
        # C-383：撞墙反向轻拉收尾
        _wp_key = getattr(self, "_wall_pull_key", None)
        if _wp_key is not None:
            if now < float(getattr(self, "_wall_pull_until", 0.0) or 0.0):
                return
            try:
                self.rc.drv.key_up(_wp_key)
            except Exception:
                pass
            if self.st.held_dir == _wp_key:
                self.st.held_dir = None
            self._wall_pull_key = None
            self._wall_pull_until = 0.0
            self._wall_bump_x0 = None
            self._wall_bump_at = float(now)
            self._last_progress_wx = float(now)
            return
        _a, _r, wp = self._sense(now)
        if wp is None:
            return
        # C-292：台沿退回短步的收尾（按住 0.08s → 松键，下一帧再继续走位）
        _bk = getattr(self, "_walk_back_key", None)
        if _bk is not None:
            if now < float(getattr(self, "_walk_back_until", 0.0)):
                return
            try:
                self.rc.drv.key_up(_bk)
            except Exception:
                pass
            self._walk_back_key = None
            if self.st.held_dir == _bk:
                self.st.held_dir = None
            return
        self._detect_knock(now, wp, _a)      # C-243：受击无敌帧检测
        _in_iframe_w = now < float(getattr(self, "_iframe_until", 0.0) or 0.0)
        if _in_iframe_w and now < float(getattr(self, "_knock_land_until", 0.0) or 0.0):
            self._release_all(now)
            return
        # C-373：WALK 期连续 2 帧掉层（wy - walk_y0 > 72px）→ 不等 0.8s，立刻止损
        if self.st.walk_y0 is None:
            self.st.walk_y0 = float(wp[1])
        if (float(wp[1]) - float(self.st.walk_y0)) > 72.0:
            self._walk_align_fall_n = int(getattr(self, "_walk_align_fall_n", 0) or 0) + 1
            if self._walk_align_fall_n >= 2:
                self.log(f"[climb] WALK 期连续掉层（wy={wp[1]:.0f} vs 基线={self.st.walk_y0:.0f}）→ 立刻止损")
                self.abort("WALK/ALIGN 掉层")
                return
        else:
            self._walk_align_fall_n = 0
        # 补偿黄点→世界坐标的系统性偏差（实测残差均值 +6.2px，见 D-096 的 50 次统计）
        target_x = self.st.rope_world_x - float(getattr(self, "rope_x_bias", 6.5))
        # 参考 `05_战斗状态机` §walk_to_x：把目标夹进 [x_min+margin, x_max-margin]，
        # 防止因为惯性冲下悬崖
        raw_target_x = float(target_x)
        clamped = target_x
        try:
            pid = self.rc.platform_of(wp) if hasattr(self.rc, "platform_of") else None
            node = self.rc.graph.nodes.get(pid) if (pid is not None and getattr(self.rc, "graph", None)) else None
            if node is not None:
                # C-292：记下平台原始边界，供下面的台沿安全门使用
                try:
                    self._plat_lo = float(node.x_min)
                    self._plat_hi = float(node.x_max)
                except (TypeError, ValueError):
                    self._plat_lo = self._plat_hi = None
                # C-213：窄台边距 25 → **10**（`SKILL.md` Phase 3 的 8.5~11.5px 安全边距）。
                # 25px 会把"绳在台沿外侧"的目标点夹得离绳更远，WALK/ALIGN 来回拉扯。
                try:
                    width = float(node.x_max) - float(node.x_min)
                except (TypeError, ValueError):
                    width = 1e9
                narrow_plat = width < 60.0
                # C-230：**绳在平台外侧时统一用 10px 边距**（不论宽窄台）。
                # 25px 会把起跳点往台内推远 → 离绳更远、斜跳距离不够
                # （真机 #41→R16 偏 -64px、#66→R28 偏 -20px 都受此影响）。
                # 对齐 `SKILL.md` Phase 3 的 8.5~11.5px 崖边安全距。
                _raw_out = not (float(node.x_min) + 10.0 <= float(raw_target_x)
                                <= float(node.x_max) - 10.0)
                margin = 10.0 if (narrow_plat or _raw_out) else 25.0
                lo, hi = node.x_min + margin, node.x_max - margin
                if hi > lo:
                    clamped = max(lo, min(hi, target_x))
                # 窄台 或 绳在台沿外侧 → 都按"窄台"处理（脉冲逼近 + 斜跳）
                self._narrow_walk = bool(narrow_plat
                                         or abs(float(raw_target_x) - float(clamped)) > 25.0)
                # 绳在台子外侧（或超出安全区）→ 记下偏差，供 ALIGN/JUMP 用
                self._clamped_target_x = float(clamped)
                self._off_edge_dx = float(raw_target_x) - float(clamped)
        except Exception:
            self._clamped_target_x = float(clamped)
            self._off_edge_dx = 0.0
            self._plat_lo = self._plat_hi = None
        if getattr(self, "_clamped_target_x", None) is None:
            self._clamped_target_x = float(clamped)
            self._off_edge_dx = float(raw_target_x) - float(clamped)
        target_x = float(self._clamped_target_x)
        _wx = self._wx(wp)
        if _wx is None:
            return
        self._note_mom_vx(now, _wx)
        d = target_x - _wx
        # ---- C-298：移动中用「滞后补偿位置」判到达（`SKILL.md` Phase 3 / D-245）----
        # `obs_lag_sec≈0.115s` + 小地图 16px 量化，让**按住方向键**时真实位置比
        # `wp[0]` 超前 v×0.115（125px/s → ≈14px）。只拿观测 `_wx` 判"还差 12px"，
        # 松键后惯性还要再滑 15~20px —— 实机表现就是起跳点越过绳轴（跳早/跳晚），
        # `logs/grind_20261207_204106.log` 里 `残差=+5px` 却按右 200ms 飞出去也是同源。
        # 规则：**正在按方向键** → 用 `_eff_wx` 判到达；松键停稳后（held_dir=None）
        # → 回到未补偿的 `_wx` 复核，避免前馈把"人其实没动"算成到位。
        _moving = str(getattr(self.st, "held_dir", "") or "") in ("left", "right")
        _eff = self._eff_wx(wp) if _moving else None
        try:
            d_eff = target_x - float(_eff) if _eff is not None else float(d)
        except (TypeError, ValueError):
            d_eff = float(d)
        if int(now - self.st.t_phase) != int(getattr(self, "_walk_log_at", -1)):
            self._walk_log_at = now - self.st.t_phase
            self.log(f"[climb] WALK t={now - self.st.t_phase:.0f}s 残差={d:+.0f}"
                     f"{'' if _eff is None else f'（补偿后 {d_eff:+.0f}）'} "
                     f"wx={wp[0]:.0f} 目标={target_x:.0f}")
        # C-373：宽台安全绳首跳在 24~44px 黄金距直接松键进 JUMP 斜跳（不再逼到 0px 死区）
        try:
            _gd_lo = getattr(self, "_plat_lo", None)
            _gd_hi = getattr(self, "_plat_hi", None)
            _gd_gap = self._conservative_gap(getattr(self, "_gap_px", None), wp)
            _gd_stand = (_gd_gap is not None and _gd_gap <= float(self.cfg.stand_grab_gap))
            if (bool(getattr(self.cfg, "golden_diag_approach", False))
                    and int(getattr(self, "_grab_retry", 0) or 0) == 0
                    and not getattr(self, "_narrow_walk", False)
                    and abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) <= 15.0
                    and not _gd_stand
                    and _gd_lo is not None and _gd_hi is not None
                    and (float(_gd_hi) - float(_gd_lo)) >= 180.0
                    and (float(self.st.rope_world_x) - float(_gd_lo)) >= 65.0
                    and (float(_gd_hi) - float(self.st.rope_world_x)) >= 65.0):
                _gd_pos = float(_eff) if (_moving and _eff is not None) else float(_wx)
                _gd_dx = float(self.st.rope_world_x) - _gd_pos
                _gd_min = float(getattr(self.cfg, "golden_diag_min_px", 24.0) or 24.0)
                _gd_max = float(getattr(self.cfg, "golden_diag_max_px", 44.0) or 44.0)
                if _gd_min <= abs(_gd_dx) <= _gd_max:
                    self._release_all(now)
                    self._clear_wx_history()
                    self._golden_diag_jump = True
                    self._golden_diag_dir = "right" if _gd_dx > 0.0 else "left"
                    self._up_pressed = False
                    self._settle_done = False
                    self.st.jump_done = False
                    self._jump_screen_diff = None
                    self._jump_world_resid = None
                    self.log(f"[climb] 宽台黄金斜跳起跳准备 {self._golden_diag_dir}"
                             f"（距绳 {abs(_gd_dx):.0f}px ∈ [{_gd_min:.0f},{_gd_max:.0f}]）→ JUMP")
                    self._goto("JUMP", now)
                    return
        except Exception:
            pass
        # C-383：惯性边顺向助跑斜跳（宽台 >=120px + 前向安全空间 >=45px + 15~42px + 顺向速度）
        _mom = self._can_momentum_takeoff(now, wp, _wx, _eff, _moving)
        if _mom is not None:
            _mdir, _mdx, _mvis, _mvx, _mpw, _mroom = _mom
            _spd = max(80.0, float(self._walk_speed()))
            _t_air = max(
                float(getattr(self.cfg, "momentum_air_hold_min", 0.055) or 0.055),
                min(
                    float(getattr(self.cfg, "momentum_air_hold_max", 0.105) or 0.105),
                    (abs(float(_mdx)) / _spd) * 0.45,
                ),
            )
            try:
                self.rc.drv.key_down("up")
            except Exception:
                pass
            self._momentum_jump = True
            self._momentum_dir = _mdir
            self._up_pressed = True
            self._settle_done = True
            self.st.jump_done = False
            self._jump_at = float(now) + float(self.MOMENTUM_STAGGER_SEC)
            self._pending_air_key = _mdir
            self._air_hold_sec = _t_air
            self._scan_prev_vertical = False
            self._jump_screen_diff = _mvis
            self._jump_world_resid = float(self.st.rope_world_x) - (float(_eff) if _eff is not None else float(_wx))
            self._walk_prev_d = None
            self.log(
                f"[climb] 惯性边顺向斜跳 {_mdir}（残差 {_mdx:+.0f}px，vx={_mvx:+.0f}px/s，"
                f"台宽 {_mpw:.0f}px，前余量 {_mroom:.0f}px，空中保持 {_t_air * 1000:.0f}ms）→ JUMP"
            )
            self._goto("JUMP", now)
            return
        # C-373：台旁绳远离绳一侧收紧容差到 <=7px，避免停太远从绳底下方飞过
        _off_w_now = float(getattr(self, "_off_edge_dx", 0.0) or 0.0)
        _walk_tol_use = float(self.cfg.walk_tol)
        if abs(_off_w_now) > 15.0 and (float(d_eff) * _off_w_now) > 0.0:
            _walk_tol_use = min(_walk_tol_use, 7.0)
        if abs(d_eff) <= _walk_tol_use:
            self._release_all(now)
            _vx = self._wx_velocity()
            _fast = (_vx is not None
                     and abs(float(_vx)) >= float(self.WALK_ARRIVE_FAST_PX_S))
            if _fast:
                # 刚经历高速横移 → 清零过冲历史（`_eff_wx` 的前馈源）+ 保留短停稳，
                # 别把"还在跑"的速度带进 ALIGN/JUMP（否则 JUMP 会算出 +100~+150px 假残差）。
                self._clear_wx_history()
                self._settle_done = False
                self._settle_started_at = 0.0
                # C-332：停稳时间改成 220~280ms 随机（雪地/冰面惯性滑行实测 150~250ms）
                self._align_wx_prev = None
                self._align_stable_n = 0
                self._walk_settle_until = now + self._align_settle_sec()
                self._walk_overshoot_clears = int(
                    getattr(self, "_walk_overshoot_clears", 0) or 0) + 1
            self.log(f"[climb] 横移到位 残差={d:.0f}"
                     f"{'' if _eff is None else f'/补偿后 {d_eff:+.0f}'} → ALIGN"
                     + (f"（高速横移 vx={float(_vx):+.0f}px/s → 清过冲历史 + "
                        f"停稳 {self._align_settle_sec() * 1000:.0f}ms）"
                        if _fast else ""))
            self._goto("ALIGN", now)
            return
        # ---- C-292：台沿安全门 ----
        # 用**滞后补偿位置** `_eff_wx` 判而不是观测 `wx`：按住方向键时真实位置
        # 比小地图超前 ≈ v×0.115s（≈14px），用 wx 判永远差半格 —— 等看到"已经
        # 出界"时人已经掉下去了（实机 `抓空/WALK → 掉层复核` 反复出现）。
        #   · 已经越界（余量 ≤0）且台内还有 ≥20px → 先向台内短步退回；
        #   · 余量 <18px 且残差已 ≤24px（就差最后一格）→ 提前松键停稳，
        #     靠惯性收尾，别继续推着人往台外走（一次性，避免变成永久松键）。
        _lo_p = getattr(self, "_plat_lo", None)
        _hi_p = getattr(self, "_plat_hi", None)
        if _lo_p is not None and _hi_p is not None:
            _ex = self._eff_wx(wp)
            if _ex is None:
                _ex = float(_wx)
            _ex = float(_ex)
            # 越界判定与目标方向无关：只要预测位置已经出界、且台内还有空间，
            # 就先走回来 —— 这时候无论目标在哪边，往外再走一步都是掉层。
            _out_r = _ex - _hi_p
            _out_l = _lo_p - _ex
            _out_dir = "right" if _out_r > 0.0 else ("left" if _out_l > 0.0 else "")
            _out_px = max(_out_r, _out_l, 0.0)
            _in_room = (_ex - _lo_p) if _out_dir == "right" else (_hi_p - _ex)
            if _out_dir and _in_room >= 20.0:
                _tries = int(getattr(self, "_walk_back_tries", 0))
                if _tries < self.WALK_BACK_TRIES_MAX:
                    self._walk_back_tries = _tries + 1
                    _in = "left" if _out_dir == "right" else "right"
                    self._release_all(now)
                    try:
                        self.rc.drv.key_down(_in)
                    except Exception:
                        pass
                    self.st.held_dir = _in
                    self._walk_back_key = _in
                    self._walk_back_until = now + self.WALK_BACK_SEC
                    self.log(f"[climb] WALK 已越出{_out_dir}台沿 {_out_px:.0f}px"
                             f"（台内 {_in_room:.0f}px）→ 向台内 {_in} "
                             f"{self.WALK_BACK_SEC * 1000:.0f}ms 退回"
                             f"（第 {self._walk_back_tries}/{self.WALK_BACK_TRIES_MAX} 次）")
                    return
            else:
                _want = "right" if d > 0 else "left"
                _room_dir = ((_hi_p - _ex) if _want == "right" else (_ex - _lo_p))
                if (0.0 < _room_dir < self.WALK_EDGE_SOFT_PX
                        and abs(d) <= 24.0
                        and not getattr(self, "_walk_soft_done", False)):
                    self._walk_soft_done = True
                    self._release_all(now)
                    self.log(f"[climb] WALK 接近{_want}台沿（余量 {_room_dir:.0f}px < "
                             f"{self.WALK_EDGE_SOFT_PX:.0f}px）→ 提前松键停稳，靠惯性收尾")
                    return
                if _room_dir >= self.WALK_EDGE_SOFT_PX and abs(d) > 40.0:
                    self._walk_soft_done = False   # 走远了 → 允许下次再来一次轻停
        # C-371：全平台近绳（|d|≤24px）过零折返阻尼 + 短脉冲逼近。
        # 旧逻辑仅 _narrow_walk=True 时走短脉冲，宽台连续长按在 16px 量化 + 滞后下
        # 必然 ±50px 来回过冲，在绳下走来走去。
        _prev_wd = getattr(self, "_walk_prev_d", None)
        if (_prev_wd is not None and abs(float(d)) <= 24.0
                and (float(_prev_wd) * float(d)) < 0.0):
            self._release_all(now)
            self._clear_wx_history()
            self._align_wx_prev = None
            self._align_stable_n = 0
            self._walk_settle_until = now + self._align_settle_sec()
            self.log(f"[climb] WALK 过零折返（残差 {float(_prev_wd):+.0f}→{d:+.0f}）"
                     f"→ 停稳进 ALIGN")
            self._goto("ALIGN", now)
            return
        self._walk_prev_d = float(d) if abs(float(d)) <= 45.0 else None
        # C-372：无敌帧落地后处于宽台黄金斜跳距 [24, 36]px 时，直接松键进 JUMP 抢抓，减少怪堆逗留
        if (_in_iframe_w and 24.0 <= abs(float(d)) <= 36.0
                and abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0
                and not getattr(self, "_narrow_walk", False)):
            self._release_all(now)
            self._clear_wx_history()
            self._from_recede = True
            self._last_direct_diag = True
            self._scan_toward_rope = True
            self._scan_prev_dir = "right" if d > 0 else "left"
            self._scan_world_resid = -float(d)
            self._jump_screen_diff = None
            self._jump_world_resid = None
            self._up_pressed = False
            self._settle_done = False
            self.st.jump_done = False
            self.log(f"[climb] 无敌帧抢抓黄金斜跳距（残差 {d:+.0f}px）→ JUMP")
            self._goto("JUMP", now)
            return
        if abs(d) <= 24.0 and (not _in_iframe_w or abs(float(d)) <= max(8.0, self.cfg.walk_tol)):
            # C-232：**脉冲必须走完"按下 → 松键 → 停稳"闭环**。
            _pk = getattr(self, "_pulse_key", None)
            if _pk is not None:
                if now < float(getattr(self, "_pulse_up_at", 0.0)):
                    return                                    # 还没按满 → 等
                self.rc.drv.key_up(_pk)
                self._pulse_key = None
                try:
                    self._dir_released_at = float(now)
                except Exception:
                    pass
                _is_cliff_narrow = (bool(getattr(self, "_narrow_walk", False))
                                    and abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) > 15.0)
                # C-373：台旁窄台脉冲冷却拉到 220ms（覆盖 5Hz 小地图 200ms 周期，防同秒连按冲下悬崖）
                self._pulse_ready_at = now + (0.22 if _is_cliff_narrow else 0.10)
                return
            if now >= float(getattr(self, "_pulse_ready_at", 0.0)):
                key = "right" if d > 0 else "left"
                self._release_all(now)
                self.rc.drv.key_down(key)
                self._pulse_key = key
                _phold = 0.055 if abs(d) < 12 else 0.075
                if (bool(getattr(self, "_narrow_walk", False))
                        and abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) > 15.0):
                    _lo_pk = getattr(self, "_plat_lo", None)
                    _hi_pk = getattr(self, "_plat_hi", None)
                    _room_pk = None
                    if _lo_pk is not None and key == "left":
                        _room_pk = float(_wx) - float(_lo_pk)
                    elif _hi_pk is not None and key == "right":
                        _room_pk = float(_hi_pk) - float(_wx)
                    if _room_pk is not None and _room_pk < 35.0:
                        _phold = 0.055
                self._pulse_up_at = now + _phold
                _plabel = "窄台脉冲逼近" if getattr(self, "_narrow_walk", False) else "近绳脉冲逼近"
                self.log(f"[climb] {_plabel} {key} "
                         f"{int((self._pulse_up_at-now)*1000)}ms（残差 {d:+.0f}）")
            return
        if getattr(self, "_pulse_key", None) is not None:
            try:
                self.rc.drv.key_up(self._pulse_key)
                self._dir_released_at = float(now)
            except Exception:
                pass
            self._pulse_key = None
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
        # C-383：按住连续方向键但位移 < 5px（撞墙/顶台阶沿）→ 先反向轻拉 ~0.20s 脱身
        _held_wb = str(getattr(self.st, "held_dir", "") or "")
        if _held_wb in ("left", "right"):
            if (getattr(self, "_wall_bump_dir", None) != _held_wb
                    or getattr(self, "_wall_bump_x0", None) is None
                    or abs(float(cur_wx) - float(self._wall_bump_x0)) >= float(self.WALL_BUMP_PX)
                    or self._wall_bump_suppressed(now, d)):
                self._wall_bump_dir = _held_wb
                self._wall_bump_x0 = float(cur_wx)
                self._wall_bump_at = float(now)
            elif ((float(now) - float(getattr(self, "_wall_bump_at", now))) >= float(self.WALL_BUMP_SEC)
                  and not getattr(self, "_narrow_walk", False)
                  and getattr(self, "_wall_pull_done_dir", None) != _held_wb):
                _back_wb = "left" if _held_wb == "right" else "right"
                _lo_wb = getattr(self, "_plat_lo", None)
                _hi_wb = getattr(self, "_plat_hi", None)
                _room_wb = None
                if _lo_wb is not None and _hi_wb is not None:
                    _room_wb = (float(_hi_wb) - float(cur_wx)) if _back_wb == "right" else (float(cur_wx) - float(_lo_wb))
                if _room_wb is None or _room_wb >= 25.0:
                    self._release_all(now)
                    self._hold(_back_wb)
                    self._wall_pull_key = _back_wb
                    self._wall_pull_until = float(now) + float(self.WALL_PULL_BACK_SEC)
                    self._wall_pull_done_dir = _held_wb
                    self._wall_bump_x0 = float(cur_wx)
                    self._wall_bump_at = float(now)
                    self.log(
                        f"[climb] WALK 顶墙（按住 {_held_wb} 位移 < {self.WALL_BUMP_PX:.0f}px）"
                        f"→ 反向轻拉 {_back_wb} {self.WALL_PULL_BACK_SEC * 1000:.0f}ms"
                    )
                    return
        else:
            self._wall_bump_dir = None
            self._wall_bump_x0 = None
            self._wall_bump_at = float(now)
        if stalled > 1.2:
            self._unstuck = getattr(self, "_unstuck", 0) + 1
            if self._unstuck > 3:
                self.abort("横移卡死（3 次脱困无效）")
                return
            dir_key = "right" if d > 0 else "left"
            n = self._unstuck
            if n == 1:
                self._start_stuck_jump(now, dir_key, reason=f"脱困 #1 {dir_key}+跳")
            elif n == 2:
                self._start_stuck_jump(now, None, reason="脱困 #2 原地跳")
            else:
                back = "left" if dir_key == "right" else "right"
                self._start_stuck_jump(now, back, reason=f"脱困 #3 {back}+跳")
            return
        self._hold("right" if d > 0 else "left")

    def _align_settle_sec(self) -> float:
        """C-332：ALIGN 停稳时长（220~280ms 连续采样，均值 250ms）。"""
        try:
            return float(self._rv(self.ALIGN_SETTLE_LO, self.ALIGN_SETTLE_HI))
        except Exception:
            return (self.ALIGN_SETTLE_LO + self.ALIGN_SETTLE_HI) / 2.0

    def _scan_measure_delay_sec(self) -> float:
        """C-332：扫绳位移采样的预热时长（180~240ms）。"""
        try:
            return float(self._rv(self.SCAN_MEASURE_DELAY_LO, self.SCAN_MEASURE_DELAY_HI))
        except Exception:
            return (self.SCAN_MEASURE_DELAY_LO + self.SCAN_MEASURE_DELAY_HI) / 2.0

    def _rv(self, lo: float, hi: float) -> float:
        """区间随机（优先用 humanize 的 gauss，缺失时均匀分布）。"""
        fn = getattr(self, "rng", None)
        try:
            h = getattr(self, "human", None)
            if h is not None and hasattr(h, "gauss_range"):
                return float(h.gauss_range(lo, hi))
            if fn is not None and hasattr(fn, "uniform"):
                return float(fn.uniform(lo, hi))
        except Exception:
            pass
        import random as _r
        return _r.uniform(lo, hi)

    def _align_wx_stable(self, now: float, wx: Optional[float]) -> bool:
        """C-332：世界 X 连续 ALIGN_STABLE_FRAMES 帧不再明显漂移（±2px）。"""
        try:
            if wx is None:
                return False
            prev = getattr(self, "_align_wx_prev", None)
            if prev is not None and abs(float(wx) - float(prev)) <= self.ALIGN_STABLE_PX:
                self._align_stable_n = int(getattr(self, "_align_stable_n", 0)) + 1
            else:
                self._align_stable_n = 0
            self._align_wx_prev = float(wx)
            return int(getattr(self, "_align_stable_n", 0)) >= self.ALIGN_STABLE_FRAMES
        except (TypeError, ValueError):
            return False

    def _tick_align(self, now: float):
        """精对齐：**用世界残差驱动**（页面坐标会因镜头跟随而自洽不收敛）。

        实测教训：`expect = anchor_x + (rope_world - world_x)` 这种式子，
        角色一移动，镜头跟着移动，两边同时变化 → d 永远不变，永远对不齐。
        正确做法：移动用 `rope_world - world_x`，屏幕只用于确认绳子在视野里。
        """
        # C-298：WALK 高速到位的短停稳 —— 松键后先等惯性走完再动，别带着行进速度进起跳
        if now < float(getattr(self, "_walk_settle_until", 0.0) or 0.0):
            return
        if (now < float(getattr(self, "_iframe_until", 0.0) or 0.0)
                and now < float(getattr(self, "_knock_land_until", 0.0) or 0.0)):
            self._release_all(now)
            return
        _apk = getattr(self, "_align_pulse_key", None)
        if _apk is not None:
            if now < float(getattr(self, "_align_pulse_up_at", 0.0) or 0.0):
                return
            try:
                self.rc.drv.key_up(_apk)
                self._dir_released_at = float(now)
            except Exception:
                pass
            self._align_pulse_key = None
            if self.st.held_dir == _apk:
                self.st.held_dir = None
            _cool = 0.18 if getattr(self, "_align_vis_active", False) else 0.12
            self._align_pulse_ready_at = now + _cool
            if getattr(self, "_align_vis_active", False):
                self._align_vis_min_ts = float(now)
                _sens_clr = getattr(self, "sensor", None) or getattr(self.rc, "sensor", None)
                _clr_fn = getattr(_sens_clr, "clear_head_consensus", None)
                if callable(_clr_fn):
                    try:
                        _clr_fn(min_ts=float(now))
                    except Exception:
                        pass
            return
        anchor, rope, wp = self._sense(now)
        if wp is None or self.st.rope_world_x is None:
            return
        self._detect_knock(now, wp, anchor)  # C-243：受击无敌帧检测
        if self.st.walk_y0 is None:
            self.st.walk_y0 = float(wp[1])
        if (float(wp[1]) - float(self.st.walk_y0)) > 72.0:
            self._walk_align_fall_n = int(getattr(self, "_walk_align_fall_n", 0) or 0) + 1
            if self._walk_align_fall_n >= 2:
                self.log(f"[climb] ALIGN 期连续掉层（wy={wp[1]:.0f} vs 基线={self.st.walk_y0:.0f}）→ 立刻止损")
                self.abort("WALK/ALIGN 掉层")
                return
        else:
            self._walk_align_fall_n = 0
        _wx = self._wx(wp)
        if _wx is None:
            return
        # C-332：**起跳前必须确认已停稳** —— 世界 X 连续 2 帧不再漂移；
        # 但最多等 2.0s，超时仍按"残差达标即走"兜底（避免冰面永久滑行卡死）。
        _stable_ok = self._align_wx_stable(now, _wx)
        # C-332：视野已确认绳在正中（|near| ≤ 6px）时不必再等两帧 —— 视觉是更硬的证据
        try:
            if (abs(float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)) > 1e-3
                    and self._sensor_head_ok(now) is not True):
                _near_probe = None
            else:
                _near_probe = self._visual_dx(anchor, rope, wp)
        except Exception:
            _near_probe = None
        if _near_probe is not None and abs(float(_near_probe)) <= 6.0:
            _stable_ok = True
        # C-213：收敛判据改用**夹紧后的目标点**（绳在台外时，绳坐标永远到不了）
        # C-335：ALIGN 残差口径优先对齐**绳轴中心**（`rope_world_x`），
        # 而不是"夹紧到台沿 10px 的安全点"。夹紧点会让残差提前归零，
        # 于是起跳时真实离绳还差 `_off_edge_dx`（10~25px），16px 量化再抖一下 → 抓空。
        # 只有绳离台沿太远（>25px，走不过去）时才退回夹紧点，避免顶着边缘空转。
        _rope_x0 = self.st.rope_world_x
        _clamp_x0 = getattr(self, "_clamped_target_x", None)
        _off0 = abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0))
        if _rope_x0 is not None and (_clamp_x0 is None or _off0 <= 25.0):
            _target_x = float(_rope_x0)
        else:
            _target_x = _clamp_x0 if _clamp_x0 is not None else self.st.rope_world_x
        resid = float(_target_x) - _wx
        _world_resid = float(resid)
        # C-225：**近场视野优先**。真机 `_run_c224_23min.log` 14:24:30：
        # `横移到位 残差=0` → `精对齐完成 世界残差=+0 屏幕差=-17` → 起跳后 Δx 一路摆到 -245px。
        # 世界残差在这里是**冻结的**（wy 恒为 -666.649），只有视野绳是实时观测。
        _hvis_min_ts = float(getattr(self, "_align_vis_min_ts", 0.0) or 0.0)
        _hvis_dx = self._head_verified_dx(now, min_ts=_hvis_min_ts)
        _vis_rejected = False
        _raw_clamp_x0 = getattr(self, "_clamped_target_x", None)
        _raw_side_rope = (
            abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) > 15.0
            or (_raw_clamp_x0 is not None and _rope_x0 is not None
                and abs(float(_rope_x0) - float(_raw_clamp_x0)) > 15.0)
        )
        if _raw_side_rope or (
            abs(float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)) > 1e-3
            and self._sensor_head_ok(now) is not True
        ):
            _near = None
        elif _hvis_dx is not None:
            _near = float(_hvis_dx)
        else:
            _near = self._visual_dx(anchor, rope, wp)
        if (_near is not None and abs(float(_near)) <= self.VIS_NEAR_PX
                and abs(float(_wx) - float(getattr(self, "_last_wx_obs", _wx))) < 0.5):
            # 世界 x 连续两帧没变（冻结）→ 改用视野残差驱动收敛
            resid = float(_near)
        try:
            self._last_wx_obs = float(_wx)
        except (TypeError, ValueError):
            pass
        # 与绳的真实偏差（用于 JUMP 阶段的斜跳方向判定）
        self._off_edge_dx = float(self.st.rope_world_x) - float(_target_x)
        _side_rope = abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) > 15.0
        _vis_side_rope = _side_rope or (
            _clamp_x0 is not None and _rope_x0 is not None
            and abs(float(_rope_x0) - float(_clamp_x0)) > 15.0
        )
        # C-378：世界坐标一致性护栏 —— 若主画面 vis_dx 与真实世界残差偏差 > 45px
        # （尤其世界已对齐 |world_resid|<=12 却突然报 |vis_dx|>45px），判为背景冰柱误检并拒收。
        if _hvis_dx is not None and (
            abs(float(_hvis_dx) - _world_resid) > 45.0
            or (abs(_world_resid) <= 12.0 and abs(float(_hvis_dx)) > 45.0)
        ):
            self.log(
                f"[climb] ALIGN 视觉误检拒收（vis_dx={float(_hvis_dx):+.1f}px vs 世界残差={_world_resid:+.0f}px，"
                f"差={abs(float(_hvis_dx) - _world_resid):.0f}px）→ 复位视觉接管"
            )
            self._align_vis_active = False
            self._align_vis_lost_since = 0.0
            self._align_vis_min_ts = 0.0
            _hvis_dx = None
            _near = None
            _vis_rejected = True
            resid = _world_resid

        # C-377 / C-378：ALIGN 阶段以主画面视觉 Δx（head_roi_match 采信值）为最高优先级：
        # 只要 |vis_dx| > 8px，即使小地图世界残差已 <= 8px 也严禁直接 JUMP，
        # 必须脉冲走近至 |vis_dx| <= 6px 再起跳（台旁绳/平台边界护栏外）。
        if not _vis_side_rope and not _vis_rejected:
            if _hvis_dx is not None:
                self._align_vis_lost_since = 0.0
                if abs(_hvis_dx) > 8.0:
                    self._align_vis_active = True
                if getattr(self, "_align_vis_active", False) and abs(_hvis_dx) > 6.0:
                    if now < float(getattr(self, "_align_pulse_ready_at", 0.0) or 0.0):
                        return
                    _vkey = "right" if _hvis_dx > 0.0 else "left"
                    _lo_p = getattr(self, "_plat_lo", None)
                    _hi_p = getattr(self, "_plat_hi", None)
                    _edge_blocked = (
                        (_vkey == "left" and _lo_p is not None and float(_wx) <= float(_lo_p) + 12.0)
                        or (_vkey == "right" and _hi_p is not None and float(_wx) >= float(_hi_p) - 12.0)
                    )
                    _vpulses = int(getattr(self, "_align_vis_pulses", 0) or 0)
                    _cap_reached = (_vpulses >= 12) or ((now - self.st.t_phase) >= 5.0)
                    if _edge_blocked or _cap_reached:
                        _why_v = "平台边界保护" if _edge_blocked else f"视觉脉冲上限({_vpulses})"
                        self.log(
                            f"[climb] ALIGN 视觉优先让行（{_why_v}，vis_dx={_hvis_dx:+.1f}px，"
                            f"世界残差={resid:+.0f}px）"
                        )
                        self._align_vis_active = False
                    else:
                        if abs(_hvis_dx) <= 14.0:
                            _vdur = 0.050
                        elif abs(_hvis_dx) <= 28.0:
                            _vdur = 0.070
                        else:
                            _vdur = 0.105
                        self._release_all(now)
                        try:
                            self.rc.drv.key_down(_vkey)
                        except Exception:
                            pass
                        self._align_pulse_key = _vkey
                        _up_at = now + _vdur
                        self._align_pulse_up_at = _up_at
                        self._align_vis_pulses = _vpulses + 1
                        self._align_vis_min_ts = float(_up_at)
                        _sens_clr2 = getattr(self, "sensor", None) or getattr(self.rc, "sensor", None)
                        _clr_fn2 = getattr(_sens_clr2, "clear_head_consensus", None)
                        if callable(_clr_fn2):
                            try:
                                _clr_fn2(min_ts=float(_up_at))
                            except Exception:
                                pass
                        self.log(
                            f"[climb] ALIGN 视觉优先脉冲 {_vkey} {_vdur * 1000:.0f}ms"
                            f"（vis_dx={_hvis_dx:+.1f}px，世界残差={resid:+.0f}px，目标<=6px）"
                        )
                        return
                elif abs(_hvis_dx) <= 6.0:
                    self._align_vis_active = False
                    if abs(float(resid)) <= 45.0:
                        resid = float(_hvis_dx)
                        _stable_ok = True
            elif getattr(self, "_align_vis_active", False):
                if now < float(getattr(self, "_align_pulse_ready_at", 0.0) or 0.0):
                    return
                _lost_at = float(getattr(self, "_align_vis_lost_since", 0.0) or 0.0)
                if _lost_at <= 0.0:
                    self._align_vis_lost_since = float(now)
                    return
                if (now - _lost_at) <= 0.35:
                    return
                self._align_vis_active = False
                self._align_vis_lost_since = 0.0

        _align_tol_use = max(8.0, self.cfg.walk_tol)
        if abs(float(self._off_edge_dx)) > 15.0 and (float(resid) * float(self._off_edge_dx)) > 0.0:
            _align_tol_use = min(_align_tol_use, 7.0)
        if abs(resid) <= _align_tol_use:
            self._release_all(now)
            # C-332 / C-364 / C-369：起跳前先确保人物停稳且可行，严禁带着余速强跳
            _vx_c, _conf_c = self._wx_velocity(), 1.0
            _nav_fn = getattr(self, "_nav_state_fn", None)
            if callable(_nav_fn):
                try:
                    _ns_c = _nav_fn()
                    if _ns_c is not None and bool(getattr(_ns_c, "micro_active", False)):
                        _vx_c = float(getattr(_ns_c, "vx", 0.0) or 0.0)
                        _conf_c = float(getattr(_ns_c, "confidence", 1.0) or 1.0)
                except Exception:
                    pass
            _feas_c = evaluate_jump_feasibility(
                "JUMP_CLIMB_ROPE_UP",
                world_x=float(_wx),
                vx=_vx_c,
                confidence=_conf_c,
            )
            _feas_wait = False
            if not _feas_c.ok:
                if float(getattr(self, "_align_feas_since", 0.0) or 0.0) <= 0.0:
                    self._align_feas_since = float(now)
                if (now - float(self._align_feas_since)) < 0.50:
                    _feas_wait = True
            else:
                self._align_feas_since = 0.0
            _need_stable_wait = (not _stable_ok) and (now - self.st.t_phase) < 1.2
            if (_need_stable_wait or _feas_wait) and (now - self.st.t_phase) < 1.2:
                self._release_all(now)
                if _feas_wait:
                    self.feasibility_delays += 1
                if now - float(getattr(self, "_align_wait_log_at", 0.0)) >= 1.0:
                    self._align_wait_log_at = now
                    why_wait = _feas_c.reason if _feas_wait else "世界 X 仍在漂移"
                    self.log(f"[climb] 残差已达标但{why_wait} → 等停稳"
                             f"（已等 {now - self.st.t_phase:.1f}s）")
                return

            near = (
                None
                if _vis_rejected
                else (float(_hvis_dx) if _hvis_dx is not None else self._visual_dx(anchor, rope, wp))
            )
            # 绳子必须在视野内（屏幕差 ≤60）；但世界坐标已对齐时反复"先走近"会死循环，
            # 因此最多退回 WALK 2 次，之后强制盲跳（世界残差已 ≤tol，位置是对的）
            # C-213：绳在台子旁边（|off_edge_dx| > 15）时**禁止**退回 WALK ——
            # 绳物理上不在台面正上方，WALK 永远走不到，会 WALK↔ALIGN 死循环。
            _side_rope = abs(float(getattr(self, "_off_edge_dx", 0.0))) > 15.0
            if near is not None and abs(near) > 60 and _side_rope:
                self.log(f"[climb] 绳在台旁（偏离台沿 {self._off_edge_dx:+.0f}px），"
                         f"屏幕差 {near:+.0f} 不再退回 WALK → 直接斜跳抓")
            elif near is not None and abs(near) > 60:
                self._align_fail = getattr(self, "_align_fail", 0) + 1
                if self._align_fail <= 1:
                    self.log(f"[climb] 绳不在视野（屏幕差 {near:+.0f}）→ 先走近（第 {self._align_fail} 次）")
                    self._pending_jump = False
                    self._goto("WALK", now)
                    return
                self.log(f"[climb] 绳仍不在视野（屏幕差 {near:+.0f}）→ 世界已补偿，直接盲跳")
                # C-256：**盲跳必须清掉旧视野差**。否则 JUMP 阶段仍按 `near`（可能 ±60px）
                # 做起跳前横向微修正，把人从已对齐的位置推偏（实机 Δx 反号即此因）。
                near = None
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
            self._from_walk_align_retry = bool(int(getattr(self, "_grab_retry", 0) or 0) > 0)
            self._goto("JUMP", now)
            return
        if now - self.st.t_phase > 8.0:
            self.abort("精对齐超时")
            return
        # C-372：无敌帧期在 ALIGN 按距离快速分流，不在怪堆磨蹭
        if now < float(getattr(self, "_iframe_until", 0.0) or 0.0):
            if abs(float(resid)) > 48.0:
                self._release_all(now)
                self.log(f"[climb] 无敌帧内离绳 {abs(float(resid)):.0f}px > 48px → 回 WALK 快跑归位")
                self._goto("WALK", now)
                return
            if (12.0 < abs(float(resid)) <= 48.0
                    and abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0):
                self._release_all(now)
                self._from_recede = True
                self._last_direct_diag = True
                self._scan_toward_rope = True
                self._scan_prev_dir = "right" if resid > 0 else "left"
                self._scan_world_resid = -float(resid)
                self._jump_screen_diff = _near
                self._jump_world_resid = None
                self._up_pressed = False
                self._settle_done = False
                self.st.jump_done = False
                self.log(f"[climb] 无敌帧内处斜跳区（残差 {resid:+.0f}px）→ 立即 JUMP 抢抓")
                self._goto("JUMP", now)
                return
        _prev_ar = getattr(self, "_align_prev_resid", None)
        if (_prev_ar is not None and abs(float(resid)) <= 24.0
                and (float(_prev_ar) * float(resid)) < 0.0):
            self._align_flips = int(getattr(self, "_align_flips", 0) or 0) + 1
        self._align_prev_resid = float(resid)
        _flips = int(getattr(self, "_align_flips", 0) or 0)
        if _flips >= 2 or (_flips >= 1 and abs(float(resid)) <= 18.0):
            self._release_all(now)
            self._jump_screen_diff = _near
            self._jump_world_resid = resid
            self._up_pressed = False
            self._settle_done = False
            self.st.jump_done = False
            self.log(f"[climb] 精对齐过零收敛（残差={resid:+.0f}px，翻转 {_flips} 次）→ JUMP")
            self._from_walk_align_retry = bool(int(getattr(self, "_grab_retry", 0) or 0) > 0)
            self._goto("JUMP", now)
            return
        if abs(float(resid)) <= 40.0:
            if now >= float(getattr(self, "_align_pulse_ready_at", 0.0) or 0.0):
                _akey = "right" if resid > 0 else "left"
                self._release_all(now)
                try:
                    self.rc.drv.key_down(_akey)
                except Exception:
                    pass
                self._align_pulse_key = _akey
                self._align_pulse_up_at = now + (0.055 if abs(float(resid)) <= 18.0 else 0.075)
            return
        self._hold("right" if resid > 0 else "left")

    # ---- C-251：抛物线扫绳 --------------------------------------------
    PARABOLA_HOLD_MIN = 0.16        # 空中横向保持秒数下限
    PARABOLA_HOLD_MAX = 0.30        # 上限
    PARABOLA_PLAT_MIN_W = 100.0     # 平台宽度小于这个就不敢做长时斜跳
    PARABOLA_EDGE_SAFE = 10.0       # 距离平台边界的硬安全距
    PARABOLA_MIN_SIDE = 35.0        # 反向（安全侧）至少要有这么宽的落脚区

    def _walk_speed(self) -> float:
        """水平移速（px/s）：`PHYS.walk_speed * speed_pct`。"""
        try:
            from src.engine.jump_model import PHYS
            sp = float(getattr(self.cfg, "speed_pct", 100.0) or 100.0)
            return max(40.0, float(PHYS.walk_speed) * sp / 100.0)
        except Exception:
            return 125.0

    def _parabola_plan(self, now: float, want_px: float, key: str):
        """C-251：按"想在空中横移 want_px"反算 `air_hold_sec`，并做安全校验。

        返回 `(key, hold_sec, ok)`；`ok=False` 表示目标平台太窄/太靠崖，
        调用方应回退保守逻辑（短时斜跳或纯垂直）。
        """
        try:
            key = "right" if str(key) == "right" else "left"
            world = self._world()
            rng = self._plat_x_range(world)
            want = abs(float(want_px))
            spd = self._walk_speed()
            hold = min(self.PARABOLA_HOLD_MAX,
                       max(self.PARABOLA_HOLD_MIN, want / spd))
            if rng is None:
                return key, hold, True
            x_min, x_max = float(rng[0]), float(rng[1])
            width = x_max - x_min
            if width < self.PARABOLA_PLAT_MIN_W:
                # 窄台：只允许很短的斜跳（≤120ms），否则会冲出平台
                hold = min(hold, 0.12)
                return key, hold, False
            wx = float(world[0]) if world is not None else (x_min + x_max) / 2.0
            # 起跳方向上的可用空间
            room = (x_max - wx) if key == "right" else (wx - x_min)
            # 反向（安全侧）落脚空间
            side_room = (wx - x_min) if key == "right" else (x_max - wx)
            if side_room < self.PARABOLA_MIN_SIDE:
                # 安全侧太窄：不敢做长时斜跳
                hold = min(hold, 0.12)
                return key, hold, False
            # 冲出去的极限：按满 hold 的位移不能越过平台边界安全距
            need = spd * hold
            if need > room - self.PARABOLA_EDGE_SAFE:
                room_ok = max(0.0, room - self.PARABOLA_EDGE_SAFE)
                hold = min(self.PARABOLA_HOLD_MAX,
                           max(self.PARABOLA_HOLD_MIN, room_ok / spd))
                if room_ok < 12.0:
                    return key, 0.0, False      # 几乎没空间：别斜跳
            return key, hold, True
        except Exception:
            return ("right" if str(key) == "right" else "left"), 0.16, False

    def _parabola_sweep_side(self, vis_dx, world_resid, world) -> tuple:
        """C-251：决定往哪一侧扫绳。

        优先级：① 可信视野差 → 朝绳方向；② 世界残差 → 朝绳方向；
        ③ 都没有（量化导致"以为对齐"）→ 从**安全侧**起跳、朝绳轴扫过去，
        并保证起点与绳轴至少隔 `parabola_offset_px`。
        返回 `(key, want_px, source)`。
        """
        off = float(getattr(self.cfg, "parabola_offset_px", 28.0) or 28.0)
        sweep = float(getattr(self.cfg, "parabola_sweep_px", 38.0) or 38.0)
        if vis_dx is not None and abs(float(vis_dx)) > 10.0:
            k = "right" if float(vis_dx) > 0 else "left"
            return k, min(sweep, abs(float(vis_dx)) + 12.0), "vis"
        if world_resid is not None and abs(float(world_resid)) > 6.0:
            k = "right" if float(world_resid) > 0 else "left"
            return k, min(sweep, abs(float(world_resid)) + 14.0), "world"
        # 都没有可靠方向：挑平台内侧更宽敞的一侧当起点，朝绳轴扫
        key = "right"
        rng = self._plat_x_range(world)
        _room_r = _room_l = None
        if rng is not None and world is not None:
            wx = float(world[0])
            x_min, x_max = float(rng[0]), float(rng[1])
            _room_r = x_max - wx
            _room_l = wx - x_min
            key = "right" if _room_r >= _room_l else "left"
            # C-293：**斜坡上优先从较高一侧起跳**。低坡侧起跳时脚面更低，
            # 同一段按住 ↑ 的吸附余量更少（实机斜坡上"从下坡侧外跳"几乎必抓空）。
            # 只在较高一只内侧余量够放偏置（≥ parabola_offset_px）时才改。
            _high = self._higher_side(world)
            if _high == "right" and _room_r >= off:
                key = "right"
            elif _high == "left" and _room_l >= off:
                key = "left"
        # ---- C-298："offset" 大斜跳必须真的"先退到绳外侧"才成立 ----
        # 旧实现无条件返回 `max(sweep, off+10)`（38~48px），但冒险岛**空中无横向阻尼**：
        # 人已经站在绳正下方（`|resid| ≤ 6`，实机 `wx=201 / 绳=206`）、或这一侧根本
        # 没有 `off` 的退步空间时，这条"大斜跳"就是纯粹的飞出绳轴（实机 40~104px）。
        # 这种情形降级成小步横穿（≤22px，空中保持 ≤0.12s），由 `_air_hold_for()` 兑现。
        _under_rope = (world_resid is not None and abs(float(world_resid)) <= 6.0)
        _room_side = None
        if _room_r is not None and _room_l is not None:
            _room_side = _room_r if key == "right" else _room_l
        if _under_rope or (_room_side is not None and _room_side < off + 10.0):
            _small = min(22.0, max(12.0, float(sweep) * 0.5))
            return key, _small, "offset_small"
        # 起跳偏置：先退到 `off` 之外，再朝绳扫 `off + sweep`
        return key, max(sweep, off + 10.0), "offset"

    def _air_hold_for(self, want_px, hold_sec, src: str = "") -> float:
        """C-298：把斜跳的空中保持时长按**真实残差**收口。

        `_parabola_plan()` 给的是"按住多久能横移 want"，下限却是 0.16s；而 0.14~0.20s
        在空中就是 40~104px（无阻尼）。短距（≤`SHORT_SWEEP_PX`=24px）必须允许
        下探到 0.08~0.13s，否则"只差 10px 却飞 100px"永远修不掉
        （`logs/grind_20261207_204106.log` 20:42:04 起跳后 Δx 直接摆到 +104px）。
        """
        try:
            want = abs(float(want_px or 0.0))
        except (TypeError, ValueError):
            want = 0.0
        try:
            spd = max(1.0, float(self._walk_speed()))
        except Exception:
            spd = 125.0
        if want <= float(self.SHORT_SWEEP_PX):
            base = max(float(self.SHORT_HOLD_MIN),
                       min(float(self.SHORT_HOLD_MAX), want / spd))
        elif want > 50.0:
            base = max(0.14, min(0.20, float(hold_sec or 0.0)))
        else:
            # C-371：早松横向键 —— 空中无阻力且水平初速在离地帧锁定，
            # 将常规斜跳（≤50px）保持从 200ms 收口到 140~160ms，
            # 让上升后半段与顶点吸附窗全程仅按住 ↑。
            _cap = min(0.16, 0.14 + max(0.0, want - float(self.SHORT_SWEEP_PX)) / 1000.0)
            base = max(0.14, min(_cap, float(hold_sec or 0.0)))
        if str(src) == "offset_small":
            base = min(base, float(self.OFFSET_SMALL_HOLD_MAX))
        return float(base)

    def _grab_missed(self) -> bool:
        """C-298：本会话是否**已经抓空过**（决定还要不要赌抛物线）。

        三个来源任一命中即算：扫绳轮次 `_grab_retry`、抓空后强制的起跳抓
        `_force_jump_grab`、HOLD 里判过的抓空次数 `_hold_miss`。
        首次起跳且一次没抓空时，纯垂直 `↑+跳` 比"从安全侧大斜跳"稳得多。
        """
        try:
            if int(getattr(self, "_grab_retry", 0) or 0) > 0:
                return True
            if bool(getattr(self, "_force_jump_grab", False)):
                return True
            return int(getattr(self, "_hold_miss", 0) or 0) > 0
        except (TypeError, ValueError):
            return False

    SLOPE_DY_PX = 8.0          # C-293：绳左右各 20px 的表面高差 > 此值 → 判"在斜坡上"

    def _platform_node(self, wp):
        """当前位置所属平台节点（拿不到返回 None）。"""
        try:
            graph = getattr(self.rc, "graph", None)
            if graph is None or wp is None:
                return None
            pid = self.rc.platform_of(wp)
            return (getattr(graph, "nodes", None) or {}).get(pid)
        except Exception:                                  # noqa: BLE001
            return None

    def _is_slope(self, node, x) -> bool:
        """C-293：该平台在 `x` 处左右各 20px 的表面高差是否超过 `SLOPE_DY_PX`。"""
        if node is None:
            return False
        try:
            x = float(x)
            yl = float(node.surface_y_at(x - 20.0))
            yr = float(node.surface_y_at(x + 20.0))
            return abs(yl - yr) > float(self.SLOPE_DY_PX)
        except Exception:                                  # noqa: BLE001
            return False

    def _higher_side(self, world) -> Optional[str]:
        """C-293：斜坡上"表面更高"（世界 y 更小）的一侧，返回 `"left"`/`"right"`/`None`。"""
        node = self._platform_node(world)
        if node is None or world is None:
            return None
        try:
            wx = float(world[0])
            yl = float(node.surface_y_at(wx - 20.0))
            yr = float(node.surface_y_at(wx + 20.0))
            if abs(yl - yr) <= float(self.SLOPE_DY_PX):
                return None
            return "left" if yl < yr else "right"        # y 越小越高
        except Exception:                                  # noqa: BLE001
            return None

    def _conservative_gap(self, gap, wp):
        """C-293：斜坡上复核"站立抓"的落差，取**较大**落差（宁跳不站）。

        `_gap_px` 是 PathFSM 用 `src.surface_y_at(rope_x)` 算的（绳所在 x 处）。
        斜坡上角色实际站位 `wp[0]` 的表面可能更低（y 更大），真实落差更大；
        站立抓要求脚面与绳底足够近，用偏小的落差就会误判成"能站着抓"，
        实机表现为按住 ↑ 三秒 `rise=0px`（根本没抓住）。
        """
        try:
            if gap is None or self.st.bottom_y is None or wp is None:
                return gap
            node = self._platform_node(wp)
            if node is None:
                return gap
            rx = float(self.st.rope_world_x)
            if not self._is_slope(node, rx):
                return gap
            y_here = float(node.surface_y_at(float(wp[0])))
            y_rope = float(node.surface_y_at(rx))
            base = max(y_here, y_rope)     # y 越大 = 越低 → gap 越大 = 更保守
            return max(float(gap), base - float(self.st.bottom_y))
        except Exception:                                  # noqa: BLE001
            return gap

    def _plat_x_range(self, world):
        """当前所在平台的 [x_min, x_max]（拿不到返回 None）。

        C-293：与 `_plat_bounds` 走同一套**接缝合并**逻辑 —— 否则 `_pre_adj_room`
        会在斜坡接缝处算出"没空间了"，把本该走过去的横移判成掉层风险。
        """
        try:
            graph = getattr(getattr(self, "rc", None), "graph", None)
            if graph is None or world is None:
                return None
            pid = self.rc.platform_of(world)
            node = (getattr(graph, "nodes", None) or {}).get(pid)
            if node is None:
                return None
            lo, hi = self._merged_bounds(node, graph)
            if lo is None or hi is None:
                return None
            return (lo, hi)
        except Exception:
            return None

    def _is_wide_platform(self, world) -> bool:
        """C-227：当前平台是否宽台（宽度 ≥ 120px）。拿不到就当真（保守）。"""
        rng = self._plat_x_range(world)
        if rng is None:
            return True
        return (float(rng[1]) - float(rng[0])) >= 120.0

    def _pre_adj_room(self, dxs: float, world) -> Optional[float]:
        """该修正方向还剩多少安全空间（px）；拿不到边界返回 None（=不限制）。"""
        if dxs is None:
            return None
        rng = self._plat_x_range(world)
        if rng is None or world is None:
            return None
        lo, hi = rng[0] + 10.0, rng[1] - 10.0
        if hi <= lo:
            return None
        wx = float(world[0])
        return (hi - wx) if dxs > 0 else (wx - lo)

    def _pre_adj_dir_ok(self, dxs: float, world) -> bool:
        """C-209：修正方向必须还有 ≥8px 安全空间，否则宁可起跳也别贴边推。"""
        room = self._pre_adj_room(dxs, world)
        return True if room is None else room >= 8.0

    VX_MAX = 200.0          # C-219：世界 x 速度限幅（走速 125px/s，±200 已含冲刺余量）

    def _wx_velocity(self, win: float = 0.4) -> Optional[float]:
        """最近 `win` 秒内的世界 x 速度（px/s，**已限幅/去毛刺**）。

        16px 量化下，单帧跳一格（16px）除以小 dt 会算出 ±400px/s 的假速度
        （日志实测 -424 / +395），直接用会让 `_eff_wx` 反向误判斜跳方向。
        做法：
          1. 至少 3 个样本、跨度 ≥0.12s 才计算；
          2. 用首尾中点差（抗单点毛刺）；
          3. 限幅到 ±VX_MAX。
        """
        try:
            now = time.perf_counter()
            hist = [t for t in getattr(self, "_wx_hist", []) if now - t[0] <= win]
            if len(hist) < 3:
                return None
            (t0, x0), (t1, x1) = hist[0], hist[-1]
            dt = float(t1) - float(t0)
            if dt < 0.12:
                return None
            v = (float(x1) - float(x0)) / dt
            lim = float(getattr(self, "VX_MAX", 200.0))
            return max(-lim, min(lim, v))
        except Exception:
            return None

    # ---- C-298：到位后的"清过冲 / 短停稳"口径 ----
    WALK_ARRIVE_FAST_PX_S = 60.0        # 到达时横向速度 ≥ 此值 → 判"刚经历高速横移"
    WALK_ARRIVE_SETTLE_SEC = 0.12       # 高速到位后的短停稳（保底下限，C-332 起随机 220~280ms）
    # ---------------- C-332：本轮四项精修 ----------------
    # ① 首跳「16px 量化容差」：ALIGN 已对齐、但进 JUMP 那一帧现量残差会被小地图
    #    整格量化 + 余速带成 13~30px。此时若判"未对齐"就会走 200ms 大斜跳把人甩飞。
    FIRST_JUMP_QUANT_TOL = 28.0
    # ② ALIGN 停稳：雪地/冰面惯性滑行实测 150~250ms，120ms 不够 → 随机 220~280ms
    ALIGN_SETTLE_LO = 0.22
    ALIGN_SETTLE_HI = 0.28
    ALIGN_STABLE_FRAMES = 1             # "连续 2 帧不动" = 1 个确认对（差一修正）
    ALIGN_STABLE_PX = 2.0
    # ③ 扫绳闭环：采样前先等 180~240ms（落地滑行 + 小地图刷新）
    SCAN_MEASURE_DELAY_LO = 0.18
    SCAN_MEASURE_DELAY_HI = 0.24
    SCAN_UNRELIABLE_RATIO = 3.0         # |实测| > 3×|期望| 视为不可信
    # ④ 抓空后离绳超过这个距离就别原地跳了，直接走回去
    FAR_RESID_WALK_PX = 45.0
    SHORT_SWEEP_PX = 24.0               # 斜跳目标位移 ≤ 此值 → 按"短距"缩放保持时长
    SHORT_HOLD_MIN = 0.08               # 短距斜跳的空中保持下限
    SHORT_HOLD_MAX = 0.13               # 短距斜跳的空中保持上限
    OFFSET_SMALL_HOLD_MAX = 0.12        # `offset_small` 兜底斜跳的保持上限

    def _clear_wx_history(self) -> None:
        """C-298：清掉世界 x 速度历史（到位后不许把行进速度带进起跳阶段）。

        `_eff_wx()` 用 `_wx_hist` 估速度做 `obs_lag` 前馈；到位松键后若历史里还留着
        "刚跑过"的样本，JUMP 阶段会算出 ±100~150px 的**假残差**（C-232 的旧账），
        于是又触发一次大斜跳 → 空中无阻尼直接飞出绳轴。这里连同停滞基准 `_last_wx`
        一起清，下一帧起 `_wx_velocity()` 返回 None（前馈显式关闭）。
        """
        self._wx_hist = []
        self._last_wx = None
        self._last_progress_wx = time.perf_counter()

    IFRAME_SEC = 1.4          # C-243：受击无敌帧窗口
    KNOCK_DWX = 36.0          # C-369：世界 x 单帧突变阈值（>2 个 16px 量化格，防假击退）
    KNOCK_DANCHOR = 38.0      # C-369：屏幕锚点 x 单帧突变阈值

    def _detect_knock(self, now: float, wp=None, anchor=None) -> bool:
        """C-243：**未按方向键却横向突变** → 判"刚受击"，开无敌帧快抓窗口。

        只看 `WALK/ALIGN/JUMP 停稳期`；主动按方向键走位/斜跳或刚松键 0.35s 内不算。
        """
        try:
            wx = None if wp is None else float(wp[0])
        except (TypeError, ValueError):
            wx = None
        try:
            ax = None if anchor is None else float(anchor[0])
        except (TypeError, ValueError, IndexError):
            ax = None
        prev = getattr(self, "_last_steady", None)
        self._last_steady = (now, wx, ax)
        _held = getattr(getattr(self, "st", None), "held_dir", None)
        if _held is not None:              # 主动在按方向 → 记录最近按住时刻，并检测反向被怪撞飞
            self._last_held_dir_at = float(now)
            if (prev is not None and _held in ("left", "right")
                    and wx is not None and prev[1] is not None
                    and 0.0 < (now - float(prev[0])) <= 0.35):
                _phase_k = str(getattr(getattr(self, "st", None), "phase", "") or "")
                _dwx = float(wx) - float(prev[1])
                if _phase_k in ("WALK", "ALIGN", "JUMP") and (
                    (_held == "right" and _dwx <= -32.0)
                    or (_held == "left" and _dwx >= 32.0)
                ):
                    self._knock_events = getattr(self, "_knock_events", 0) + 1
                    self._iframe_until = now + float(self.IFRAME_SEC)
                    self._knock_at = float(now)
                    self._knock_land_until = float(now) + 0.20
                    self._clear_wx_history()
                    self.log(f"[climb] 移动中疑似受击反向击飞（按 {_held} 却位移 {_dwx:+.0f}px）"
                             f"→ 等落地并开无敌帧快抓 {self.IFRAME_SEC:.1f}s")
                    return True
            return False
        _rel_at = max(
            float(getattr(self, "_dir_released_at", 0.0) or 0.0),
            float(getattr(self, "_last_held_dir_at", 0.0) or 0.0),
        )
        if _rel_at > 0.0 and 0.0 <= (float(now) - _rel_at) < 0.35:
            return False
        if prev is None:
            return False
        _pt, _pwx, _pax = prev
        if (now - float(_pt)) > 0.45:      # 隔太久不判（避免把正常位移当击退）
            return False
        _phase = str(getattr(getattr(self, "st", None), "phase", "") or "")
        if _phase not in ("WALK", "ALIGN", "JUMP"):
            return False
        _jump = 0.0
        if wx is not None and _pwx is not None:
            _jump = max(_jump, abs(wx - _pwx))
        if ax is not None and _pax is not None:
            _jump = max(_jump, abs(ax - _pax) * 0.8)   # 屏幕 px 折算
        if _jump >= self.KNOCK_DWX or (ax is not None and _pax is not None
                                       and abs(ax - _pax) >= self.KNOCK_DANCHOR):
            self._knock_events = getattr(self, "_knock_events", 0) + 1
            self._iframe_until = now + float(self.IFRAME_SEC)
            self._knock_at = float(now)
            self._knock_land_until = float(now) + 0.20
            self._clear_wx_history()
            self.log(f"[climb] 疑似受击击退（横向突变 {_jump:.0f}px，未按方向键）"
                     f"→ 开无敌帧快抓 {self.IFRAME_SEC:.1f}s")
            return True
        return False

    def _eff_wx(self, wp) -> Optional[float]:
        """C-214：滞后补偿位置 `wx + vx * obs_lag_sec`（`SKILL.md` Phase 3）。

        按住方向键时真实位置**超前** `wp[0]` 约 `v * obs_lag`（本图实测 ≈0.115s）。
        用它判断"是否已经在绳下方"，可以避免"看着还差 12px、其实已经跑过绳"的抓空。
        """
        if wp is None:
            return None
        try:
            wx = self._wx(wp)
            if wx is None:
                return None
        except (TypeError, ValueError):
            return None
        vx = self._wx_velocity() or 0.0
        # C-219：刚做过起跳前微修正（`_micro_key`）→ 那一段的速度是"修正动作"造成的，
        # 拿它做 obs_lag 补偿会把斜跳方向算反。此时只信位置、不信速度。
        if getattr(self, "_micro_key", None) is not None or \
                (time.perf_counter() - float(getattr(self, "_micro_done_at", 0.0)) < 0.25):
            vx = 0.0
        # C-220：**停稳后起跳前，历史速度已失效**。`settle=0.18s` 停稳且当前没有按住
        # 方向键时，0.4s 历史里的那段位移是"走过来"的，不是"正在跑"——
        # 拿它做 obs_lag 前馈会把方向算反（真机 `15→20` 残差 -5、屏幕差 -1，
        # 却被 vx≈-128px/s 前馈成 right 200ms，直接甩下台）。
        # C-232：**只要停稳过就一律不前馈**（`_settle_done` 且没按左右键）。
        # 原来只靠 `_settle_started_at` 计时，`_settle_done` 之后该时间戳仍停在旧值，
        # 一旦有新的历史速度就会被算成 +100~+149px 假残差 → 200ms 跑跳甩飞。
        if (getattr(self, "st", None) is not None
                and getattr(self.st, "held_dir", None) is None
                and getattr(self, "_settle_done", False)):
            vx = 0.0
        elif (getattr(self, "st", None) is not None
                and getattr(self.st, "held_dir", None) is None
                and getattr(self, "_settle_started_at", 0.0) > 0.0
                and (time.perf_counter() - float(self._settle_started_at)) >= 0.18):
            vx = 0.0
        lag = float(getattr(self, "obs_lag_sec", 0.115) or 0.115)
        return wx + float(vx) * lag

    def _tick_jump(self, now: float):
        """按时间戳分步：**先停稳 → 按住 UP → 跳**（斜跳补正可选）。"""
        drv = self.rc.drv
        # C-243：**受击无敌帧内快抓** —— 不在怪堆里罚站。
        _in_iframe = now < float(getattr(self, "_iframe_until", 0.0))
        settle = 0.04 if _in_iframe else 0.18
        if not _in_iframe and bool(getattr(self, "_golden_diag_jump", False)):
            settle = 0.10
        prehold = 0.06 if _in_iframe else max(0.06, self._eff_prehold())

        # 0) 停稳（刚到绳下时角色可能还在滑行，立刻按 UP 容易被吃键）
        if not getattr(self, "_settle_done", False):
            if _in_iframe and now < float(getattr(self, "_knock_land_until", 0.0) or 0.0):
                return
            if not getattr(self, "_settle_started_at", 0.0):
                self._settle_started_at = now        # C-220：停稳计时起点
            if now - self.st.t_phase < settle:
                return
            # 起跳前最后一次屏幕微修正：|Δ|>6px 就补一次短按（≤120ms）
            anchor, rope, _w = self._sense(now)
            if _in_iframe and _w is not None and self.st.rope_world_x is not None:
                _wx_if = self._wx(_w)
                if (_wx_if is not None
                        and abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0
                        and abs(float(self.st.rope_world_x) - float(_wx_if)) > 48.0):
                    self.log(f"[climb] 无敌帧落地仍离绳 {abs(float(self.st.rope_world_x) - float(_wx_if)):.0f}px > 48px → 回 WALK 快跑")
                    self._release_all(now)
                    self._goto("WALK", now)
                    return
            dxs = self._visual_dx(anchor, rope, _w)
            # C-211：进 JUMP 前 ALIGN 已经对准（|屏幕差| ≤ 12），settle 后就不再动横向——
            # 10Hz 的视觉抖动会把已经站好的角色又推走。
            # C-226：12 → **6px**。7~12px 的偏差必须修，否则起跳后 HOLD 首帧 Δx 常落 18~54px。
            _pre_aligned = (getattr(self, "_jump_screen_diff", None) is not None
                            and abs(float(self._jump_screen_diff)) <= 6.0)
            if dxs is not None and bool(getattr(self, "_golden_diag_jump", False)):
                self.log("[climb] 宽台黄金斜跳准备 → 跳过起跳前微修正，保住助跑距")
                dxs = None
            # C-243：无敌帧内阈值放宽到 14px —— 别为 8px 误差再罚站一次
            if _in_iframe and getattr(self, "_jump_screen_diff", None) is not None:
                if abs(float(self._jump_screen_diff)) <= 14.0:
                    _pre_aligned = True
                    self.log(f"[climb] 无敌帧内已对准（屏幕差 {float(self._jump_screen_diff):+.0f}px）"
                             f"→ 跳过起跳前微修正，直接 ↑+跳")
            if dxs is not None and _pre_aligned:
                self.log(f"[climb] ALIGN 已对准（屏幕差 {self._jump_screen_diff:+.0f}）"
                         f"→ 跳过起跳前修正，直接按住 ↑ 起跳")
                dxs = None
            # C-223：**台旁绳一律跳过起跳前微修正**。台沿本身就在安全边界上，
            # 哪怕 60ms 的同向修正也会把角色推出台沿（`_run_c221.log` 41→48 掉层，
            # _off_edge_dx=-64px 仍执行了"起跳前修正 #1 left 60ms"）。
            _off_now = abs(float(getattr(self, "_off_edge_dx", 0.0)))
            if dxs is not None and _off_now > 15.0:
                self.log(f"[climb] 台旁绳（偏离台沿 {float(getattr(self, '_off_edge_dx', 0.0)):+.0f}px）"
                         f"→ 直接跳过起跳前修正（原地停稳后 ↑+斜跳）")
                dxs = None
            # C-227：扫绳重抓轮次里，**禁止与上次扫绳方向相反**的微修正 ——
            # `RECEDE` 刚把角色往 `_scan_prev_dir` 挪出去，起跳前又按反方向修回来，
            # 等于原地踏步（真机表现为"绳下反复来回走动"）。微修正直接交给起跳阶段的
            # 受限斜跳接管，不再用 `_pre_adj` 抵消扫绳位移。
            _scan_dir = getattr(self, "_scan_prev_dir", None)
            if (dxs is not None and int(getattr(self, "_grab_retry", 0) or 0) > 0
                    and _scan_dir is not None):
                _want = "right" if float(dxs) > 0 else "left"
                if _want != _scan_dir:
                    self.log(f"[climb] 扫绳重抓第 {self._grab_retry} 次：微修正方向 {_want} "
                             f"与扫绳方向 {_scan_dir} 相反 → 跳过（避免拉回原地）")
                    dxs = None
            # C-223：扫绳重抓轮次且视野已近场对准 → 也不要再修，否则会把刚扫出来的位移抵消掉
            if (dxs is not None and int(getattr(self, "_grab_retry", 0) or 0) > 0
                    and abs(float(dxs)) <= 20.0):
                self.log(f"[climb] 扫绳重抓第 {self._grab_retry} 次且视野差仅 {float(dxs):+.0f}px"
                         f" → 跳过起跳前修正（保住扫绳位移）")
                dxs = None
            elif (dxs is not None and int(getattr(self, "_grab_retry", 0) or 0) > 0
                    and bool(getattr(self, "_last_direct_diag", False))):
                self.log(f"[climb] 斜跳黄金距重抓（Δ={float(dxs):+.0f}px）"
                         f"→ 保住起跳距，跳过起跳前修正")
                dxs = None
            if dxs is not None:
                # C-209 护栏：世界残差已经对齐（|resid| ≤ walk_tol）时，禁止长按大修正——
                # 魔法森林窄台上 180ms 的修正会把角色推下台（#19 绳 x=224 掉回 #11）。
                _wresid = getattr(self, "_jump_world_resid", None)
                _wtol = max(8.0, float(self.cfg.walk_tol))
                # C-212：**"世界已对齐"必须同时满足"世界与视野不矛盾"**。
                # 101000000 真机（`logs/grind_20261204_103702.log` 10:37:12）：
                # 世界残差 -11（看起来对齐），视野屏幕差却是 +23，起跳后 Δx 摆到 -38~-52，
                # 人根本没在绳上 → 抓空。此处若只信世界坐标，就会把修正限到 80ms，
                # 40px 的偏差永远补不回来。判定改为：
                #   世界残差 ≤ walk_tol  **且**  |视野-世界| ≤ VIS_TRUST_PX 才算真对齐。
                try:
                    _wv_gap = None if _wresid is None else abs(float(dxs) - float(_wresid))
                except (TypeError, ValueError):
                    _wv_gap = None
                _world_ok = (_wresid is not None and abs(float(_wresid)) <= _wtol)
                # 符号也要一致：世界说"绳在左 -11"、视野说"绳在右 +23" 是**互相矛盾**，
                # 不能因为 |差值| 34 < 45 就当成一致（真机就是这么抓空的）。
                _sign_ok = True
                if (_wresid is not None and abs(float(_wresid)) > 6.0
                        and abs(float(dxs)) > 6.0):
                    _sign_ok = (float(_wresid) * float(dxs)) > 0
                _agree = bool((_wv_gap is None or _wv_gap <= float(self.VIS_TRUST_PX))
                              and _sign_ok)
                _aligned = bool(_world_ok and _agree)
                # C-375：已标定地图（minimap_x_offset != 0）且世界已对齐或处于扫绳重抓轮次，
                # 但无头顶模板命中（仅有颜色掩码 rope_vision，101000000 树干/藤蔓会误锁 +20~+153px 假绳）
                # → 禁止颜色掩码推走角色，避免 retry>=1 的 [21..45] 盲区推完再叠斜跳甩飞。
                _is_calibrated = abs(float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)) > 1e-3
                _in_retry = int(getattr(self, "_grab_retry", 0) or 0) > 0
                if (_is_calibrated
                        and (_world_ok or _in_retry)
                        and self._sensor_head_ok(now) is not True):
                    if abs(float(dxs)) > 6.0:
                        _wr_s = "无" if _wresid is None else f"{float(_wresid):+.0f}"
                        _why_cal = "世界已对齐" if _world_ok else f"重抓第{int(getattr(self, '_grab_retry', 0) or 0)}次"
                        self.log(
                            f"[climb] 已标定地图且{_why_cal}（world={_wr_s}）且无模板命中"
                            f" → 忽略颜色掩码视野差 {float(dxs):+.0f}px，跳过起跳前修正"
                        )
                    dxs = None
                if (dxs is not None and not _aligned and _wv_gap is not None
                        and _wv_gap > float(self.VIS_TRUST_PX)
                        and not getattr(self, "_wv_gap_logged", False)):
                    self._wv_gap_logged = True
                    self.log(f"[climb] 世界与视野不一致（world={float(_wresid):+.0f} "
                             f"视野={float(dxs):+.0f}，差 {_wv_gap:.0f}px > "
                             f"{self.VIS_TRUST_PX:.0f}）→ 以视野为准，允许完整修正")
                # C-258：**扫绳后 + 视野不可信 → 禁止大步修正**。
                # 实机 `_run_wolf_c256_climb.log`：扫绳刚把角色挪到位，起跳前又按
                # `|dxs|>45` 的视野差修 100+px，把角色推离绳轴 → 下一跳必抓空。
                if dxs is not None:
                    _vis_untrust = (abs(float(dxs)) > 45.0
                                    or bool(getattr(self, "_vis_rope_ignored", False)))
                    if _vis_untrust and int(getattr(self, "_grab_retry", 0) or 0) > 0:
                        self.log(f"[climb] 扫绳后视野不可信（Δ={float(dxs):+.0f}px"
                                 f"{'，已忽略视觉绳' if getattr(self, '_vis_rope_ignored', False) else ''}）"
                                 f" → 禁止大步起跳前修正")
                        dxs = None
                if dxs is not None:
                    _hold_cap = 0.08 if _aligned else 0.18
                    # C-221：绳在台沿外侧时，台边本来就在安全边界上，117~180ms 的同向修正
                    # 会直接走出台沿掉层（真机 41→48、20→30）。上限压到 60ms。
                    if abs(float(getattr(self, "_off_edge_dx", 0.0))) > 15.0:
                        _hold_cap = min(_hold_cap, 0.06)
                    # 方向安全性：修正方向不能把角色带出当前平台边界（内缩 10px）
                    _safe = self._pre_adj_dir_ok(dxs, _w)
                    # C-220：绳在台沿外侧（|off_edge_dx| > 15）且世界大致对齐时，
                    # **禁止与台沿方向相反的微修正**（dxs 与 off_edge_dx 异号 = 往背离绳的方向推）。
                    # 否则先往反方向推 80ms，再反向斜跳，等于白跑一趟还容易掉层。
                    _off_edge = float(getattr(self, "_off_edge_dx", 0.0))
                    if (abs(_off_edge) > 15.0 and _safe
                            and (float(dxs) * _off_edge) < 0):
                        _safe = False
                        self.log(f"[climb] 起跳前修正跳过：绳在台沿外侧 {_off_edge:+.0f}px，"
                                 f"不做反向修正（Δ={dxs:+.0f}）")
                    # C-227：宽台且偏差已很小（≤8px）→ 不再微调，直接按住 ↑ 起跳（少一步碎步）
                    if abs(float(dxs)) <= 8.0 and self._is_wide_platform(_w):
                        self.log(f"[climb] 宽台且 Δ={float(dxs):+.1f}px ≤8 → 跳过微调，直接起跳")
                        dxs = None
                    # C-227：微修正次数 4 → **2**（小碎步过多主因）
                    if dxs is not None and abs(dxs) > 6 and getattr(self, "_pre_adj", 0) < 2 and _safe:
                        self._pre_adj = getattr(self, "_pre_adj", 0) + 1
                        key = "right" if dxs > 0 else "left"
                        hold = max(0.06, min(_hold_cap, abs(dxs) / 140.0))
                        _room = self._pre_adj_room(dxs, _w)
                        if _room is not None:
                            # 窄台上按剩余空间压时长（240px/s 折算），避免推出台沿
                            hold = max(0.05, min(hold, _room / 240.0))
                        self.log(f"[climb] 起跳前修正 #{self._pre_adj} {key} {hold*1000:.0f}ms"
                                 f"（Δ={dxs:.0f}px > 6{'' if not _aligned else '，世界已对齐→限 80ms'}）")
                        self.rc.drv.key_down(key)
                        self._micro_until = now + hold
                        self._micro_key = key
                        self._up_at = now + hold + 0.12
                        self._settle_done = True
                        return
                    if dxs is not None and abs(dxs) > 6 and not _safe:
                        # C-211：这里**只打日志**，绝不落到下面的微修正分支去推——
                        # 旧代码在 `not _safe` / `_pre_adj >= 4` 之后还有一段
                        # `if 6 < abs(dxs) <= 40:` 的兜底微修正，会"打印跳过却照样推"，
                        # 窄台（#19 绳 x=224）就是这样被推下 #11 的。
                        self.log(f"[climb] 起跳前修正 跳过（Δ={dxs:.0f}px 该方向会走出平台边界）→ 直接起跳")
            # 站立抓：绳底离脚面 ≤ stand_grab_gap 时判定框能覆盖到，直接按住 ↑
            # 不跳（所有者提示）。C-202 曾放宽到 45；C-205 收回 18 并加"抓空自动
            # 切起跳抓"—— 34px 站立抓实测 6 次全空，见 `ClimbCfg.stand_grab_gap`。
            gap = getattr(self, "_gap_px", None)
            # C-293：斜坡上复核落差 —— 角色站位比绳位更低时真实落差更大，
            # 旧值（按绳位算）会把"必须跳"误判成"站着抓"，实机表现为按住 ↑ 三秒不动。
            gap = self._conservative_gap(gap, self._world())
            # C-221：绳在台沿外侧（|off_edge_dx| > 15）时**一律禁止站立抓** ——
            # 站立抓要往绳的方向按住 ↑ 不动，人却站在台沿上，直接掉下去
            # （真机 20→30）。强制走斜跳抓。
            _side = abs(float(getattr(self, "_off_edge_dx", 0.0))) > 15.0
            if _side and gap is not None and gap <= float(self.cfg.stand_grab_gap):
                self.log(f"[climb] 绳在台沿外侧 {float(getattr(self, '_off_edge_dx', 0.0)):+.0f}px"
                         f" → 禁止站立抓，强制斜跳抓")
            if (gap is not None and gap <= float(self.cfg.stand_grab_gap)
                    and not _side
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
        if getattr(self, "_micro_key", None):
            if now < float(getattr(self, "_micro_until", 0.0) or 0.0):
                return
            self.rc.drv.key_up(self._micro_key)
            self._micro_key = None
            self.rc.drv.key_up("left"); self.rc.drv.key_up("right")   # 松手停稳再按 ↑
            self._micro_done_at = now                                  # C-219
            self._dir_released_at = now
            # C-209：obs_lag(~0.115s) + 键位下发延迟，停稳 ≥80ms 再按 ↑，避免带横向速度冲下窄台
            self._up_at = now + max(0.08, 0.12)
            return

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
                # C-213：绳在台子旁边（|off_edge_dx| > 15）→ **带方向的斜跳抓**。
                # 参考 `SKILL.md` Phase 3："朝绳方向斜跳，空中保持到 ~0.15-0.20s 再松"。
                # 绳就在头顶（|off_edge_dx| ≤ 15）时保持纯垂直跳，不破坏原稳定性。
                _off = float(getattr(self, "_off_edge_dx", 0.0))
                # C-229：**扫绳重抓轮次必须听视野**。扫绳已把角色挪到新位置，
                # 再用初始 `_off_edge_dx` 决定方向就是往反方向跳
                # （`_run_c228.log` 的 11→19 / 11→21 连续抓空即为该因）。
                # 故扫绳轮次**不走** `_off_edge_dx` 分支，方向交给下面 step 1 的
                # `_scan_round` 分支（那里严格按 `_vis_dx` 符号决定）。
                _scan_round_pre = int(getattr(self, "_grab_retry", 0) or 0) > 0
                if abs(_off) > 15.0 and not _scan_round_pre:
                    # C-231：**先看近场视野**。真机 `#19→R11`（屏幕差 0）、`#41→R16`
                    # （屏幕差 -12）本来就已经在吸附框内，再斜跳必然飞过绳子。
                    _a0, _r0, _w0 = self._sense(now)
                    _vis0 = self._visual_dx(_a0, _r0, _w0)
                    if _vis0 is None:
                        _vis0 = getattr(self, "_jump_screen_diff", None)
                    if _vis0 is not None and abs(float(_vis0)) <= 12.0:
                        self.log(f"[climb] 台旁绳但视野已在吸附框内（差 {float(_vis0):+.0f}px）"
                                 f"→ 纯垂直 ↑+跳（不斜跳）")
                        self._pending_air_key = None
                        self._jump_at = now + prehold
                        self._jump_stage = 2
                        self._up_pressed = True
                        return
                    # C-232：**方向以 `_off` 的几何符号为准**（绳在台沿哪一侧是拓扑事实）。
                    # 视野只在**同号**时参与有效距离缩放；异号说明视野抖偏/锁错列，
                    # 忽略它的方向，否则会往台内反跳（`_run_c231.log` R12 那一串）。
                    _eff_off = abs(float(_off))
                    if _vis0 is not None and (float(_vis0) * float(_off)) > 0.0:
                        _eff_off = min(_eff_off, abs(float(_vis0)))
                    elif _vis0 is not None:
                        self.log(f"[climb] 视野差 {float(_vis0):+.0f}px 与绳侧 {_off:+.0f}px 异号"
                                 f" → 忽略视野方向，按几何侧起跳")
                    key = "right" if _off > 0 else "left"
                    # C-215：**预压期（prehold）只按 ↑ 停稳，不提前按方向键** ——
                    # 旧代码在这里就 `_hold(key)`，等于在窄台上先横走 0.18s 才起跳，
                    # 人还没跳就先贴到台沿/走下台。方向键改到"按跳键那一刻"再按。
                    self._pending_air_key = key
                    # C-230：**按 |off| 分档**，不再一律 150~200ms：
                    #   · 15 < |off| ≤ 30（如 #66→R28 偏 -20px）→ 80~110ms，防飞过绳子；
                    #   · 30 < |off| ≤ 45 → 120~160ms；
                    #   · |off| > 45（如 #41→R16 偏 -64px）→ 220~280ms，够飞到吸附框。
                    # C-231：冒险岛**空中无横向阻尼**（按住方向就一直加速），
                    # 所以时长必须按距离给，不再给 220~280ms 的长保持。
                    _aoff = float(_eff_off)
                    if _aoff <= 30.0:
                        self._air_hold_sec = max(0.045, min(0.065, _aoff / 450.0))
                    elif _aoff <= 50.0:
                        # C-232：85~115ms（R12 偏 -40px 用 45ms 太短，直接抓空）
                        self._air_hold_sec = max(0.085, min(0.115, _aoff / 400.0))
                    else:
                        self._air_hold_sec = max(0.115, min(0.14, _aoff / 450.0))
                    self.log(f"[climb] 斜跳抓绳准备 {key}（绳偏离台沿 {_off:+.0f}px，"
                             f"起跳后保持 {self._air_hold_sec * 1000:.0f}ms）")
                else:
                    # C-223：扫绳重抓轮次 / 刚做过视野微修正 → **禁止用世界残差触发跑跳**。
                    # 16px 量化 + 反锚定（单次 60px 上限）让 `_resid_eff` 在"视野已对准"
                    # 时也报出几十像素（`_run_c221.log` 11→19/11→21/11→15 都是这样甩飞的）。
                    _scan_round = int(getattr(self, "_grab_retry", 0) or 0) > 0
                    _md_at = float(getattr(self, "_micro_done_at", 0.0) or 0.0)
                    _just_micro = (_md_at > 0.0 and 0.0 <= (float(now) - _md_at) < 0.35)
                    # 注意：step 1 里 anchor/rope 未必已定义 → 这里重新感知一次（非阻塞）
                    _i_anchor, _i_rope, _i_w = self._sense(now)
                    _vis_dx = self._visual_dx(_i_anchor, _i_rope, _i_w)
                    _vis_ok = (_vis_dx is not None and abs(float(_vis_dx)) <= self.VIS_NEAR_PX)
                    if _just_micro and not _scan_round:
                        self._pending_air_key = None
                        self._air_hold_sec = 0.0
                        self._scan_prev_vertical = True
                        self._reset_air_press()
                        self.log("[climb] 起跳前修正已完成 → 纯垂直 ↑+跳")
                        self._jump_at = now + prehold
                        self._up_pressed = True
                        return
                    # C-373：消费宽台黄金斜跳（在 24~44px 黄金起跳距直接朝绳斜跳）
                    if bool(getattr(self, "_golden_diag_jump", False)) and not _scan_round:
                        self._golden_diag_jump = False
                        _gd_dir0 = getattr(self, "_golden_diag_dir", None)
                        self._golden_diag_dir = None
                        _r_gd = None
                        if self.st.rope_world_x is not None and _i_w is not None:
                            _e_gd = self._eff_wx(_i_w)
                            if _e_gd is not None:
                                _r_gd = float(self.st.rope_world_x) - float(_e_gd)
                        if _r_gd is not None and abs(float(_r_gd)) > 54.0:
                            self.log(f"[climb] 宽台黄金斜跳前已偏离 {abs(float(_r_gd)):.0f}px > 54px → 回 WALK")
                            self._release_all(now)
                            self._goto("WALK", now)
                            return
                        if _r_gd is not None and abs(float(_r_gd)) <= 14.0:
                            self._pending_air_key = None
                            self._air_hold_sec = 0.0
                            self._scan_prev_vertical = True
                            self._reset_air_press()
                            self.log(f"[climb] 宽台起跳前已滑至正下方（残差 {_r_gd:+.0f}px ≤ 14）→ 纯垂直 ↑+跳")
                            self._jump_at = now + prehold
                            self._up_pressed = True
                            return
                        _gd_dist = 34.0 if _r_gd is None else abs(float(_r_gd))
                        _gd_side = ("right" if _r_gd > 0.0 else "left") if _r_gd is not None else (_gd_dir0 or "right")
                        _pw_gd = min(float(self.cfg.parabola_sweep_px), max(28.0, _gd_dist + 8.0))
                        _fk_gd, _fhold_gd, _fok_gd = self._parabola_plan(now, _pw_gd, _gd_side)
                        self._reset_air_press()
                        self._pending_air_key = _fk_gd
                        self._scan_prev_vertical = False
                        self._air_hold_sec = self._air_hold_for(_pw_gd, _fhold_gd, "world")
                        self.log(f"[climb] 宽台黄金斜跳 {_fk_gd}（距绳 {_gd_dist:.0f}px，"
                                 f"目标横移 {_pw_gd:.0f}px，空中保持 {self._air_hold_sec * 1000:.0f}ms"
                                 f"{'' if _fok_gd else '，空间不足已缩短'}）")
                        self._jump_at = now + prehold
                        self._up_pressed = True
                        return
                    if _scan_round:
                        _wa_retry = bool(getattr(self, "_from_walk_align_retry", False))
                        self._from_walk_align_retry = False
                        # C-383 修订：ALIGN 出口已双确认居中（屏幕差 ≤6 且世界残差 ≤12、头顶绳）→ 重抓也纯垂直，
                        # 禁止被抛物线斜跳甩飞（实机 204055 R02/R03：精对齐 +3 后又斜跳 38px）。
                        _jsd_wa = getattr(self, "_jump_screen_diff", None)
                        _jwr_wa = getattr(self, "_jump_world_resid", None)
                        try:
                            _align_ok_wa = bool(
                                _wa_retry and _jsd_wa is not None and abs(float(_jsd_wa)) <= 6.0
                                and _jwr_wa is not None and abs(float(_jwr_wa)) <= 12.0
                                and abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) <= 15.0
                                and self._scan_prev_vertical is not True)
                        except (TypeError, ValueError):
                            _align_ok_wa = False
                        if _align_ok_wa:
                            self._pending_air_key = None
                            self._air_hold_sec = 0.0
                            self._scan_prev_vertical = True
                            self._reset_air_press()
                            self.log(f"[climb] 重对齐 ALIGN 已确认居中（屏幕差 {float(_jsd_wa):+.0f}px、"
                                     f"世界 {float(_jwr_wa):+.0f}px）→ 纯垂直 ↑+跳")
                            self._jump_at = now + prehold
                            self._up_pressed = True
                            return
                        if _wa_retry and self.st.rope_world_x is not None:
                            _e_wa = self._eff_wx(_i_w)
                            _r_wa = None if _e_wa is None else (float(self.st.rope_world_x) - float(_e_wa))
                            if (_r_wa is not None and abs(float(_r_wa)) <= 10.0
                                    and (_vis_dx is None or abs(float(_vis_dx)) <= 10.0)
                                    and self._scan_prev_vertical is not True):
                                self._pending_air_key = None
                                self._air_hold_sec = 0.0
                                self._scan_prev_vertical = True
                                self._reset_air_press()
                                self.log(f"[climb] 重对齐已正对绳轴（残差 {_r_wa:+.0f}px）→ 纯垂直 ↑+跳")
                                self._jump_at = now + prehold
                                self._up_pressed = True
                                return
                        # C-366：恢复真正的「起跳带方向抛物线斜跳」（废止纯垂直离地 + 200~320ms 延迟补按；
                        # 实机 grind_20261215_160511.log L86~91 证实现代怀旧服纯垂直离地后空中补按几乎零横移）。
                        # 抓空重抓轮次（retry>=1）一律走抛物线扫绳，严禁再赌原地纯垂直。
                        _pkey, _pwant, _psrc = None, 0.0, ""
                        _pkind = ""
                        # C-373：_scan_round 禁用与世界残差大幅反号的噪点视野（根治 J34/J37 反跳甩飞）
                        if _vis_ok and abs(float(_vis_dx)) > 8.0 and self.st.rope_world_x is not None:
                            _e_chk = self._eff_wx(_i_w)
                            if _e_chk is not None:
                                _wr_chk = float(self.st.rope_world_x) - float(_e_chk)
                                if abs(_wr_chk) >= 20.0 and (_wr_chk * float(_vis_dx)) < 0.0:
                                    self.log(f"[climb] 视野差 {float(_vis_dx):+.0f}px 与世界残差 {_wr_chk:+.0f}px "
                                             f"反号 → 忽略噪点视野")
                                    _vis_ok = False
                                _is_cal_sr = abs(float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)) > 1e-3
                                if (_vis_ok and _is_cal_sr and self._sensor_head_ok(now) is not True
                                        and abs(float(_vis_dx) - _wr_chk) > 20.0):
                                    self.log(
                                        f"[climb] 已标定地图无模板命中：视野差 {float(_vis_dx):+.0f}px 与世界残差 "
                                        f"{_wr_chk:+.0f}px 相差 {abs(float(_vis_dx) - _wr_chk):.0f}px > 20 → 忽略颜色掩码视野"
                                    )
                                    _vis_ok = False
                        if _vis_ok and abs(float(_vis_dx)) > 8.0:
                            # 视野可信：朝绳方向扫（越过中心一点点）
                            _pkey = "right" if float(_vis_dx) > 0 else "left"
                            _pwant = min(float(self.cfg.parabola_sweep_px),
                                         abs(float(_vis_dx)) + 12.0)
                            _psrc = f"视野差 {float(_vis_dx):+.0f}px"
                            _pkind = "vis"
                        else:
                            # C-289 / C-366：视野不可信时分语义决定方向；重抓轮次绝不退回原地纯垂直。
                            _prev = str(getattr(self, "_scan_prev_dir", "") or "")
                            _toward = bool(getattr(self, "_scan_toward_rope", False))
                            _sres = getattr(self, "_scan_world_resid", None)
                            _from_recede = bool(getattr(self, "_from_recede", False))
                            if _toward and _sres is not None:
                                # _live_r = rope_world_x - eff_wx（>0 绳在右，<0 绳在左）；
                                # _sres   = wx - rope_world_x（>0 绳在左，<0 绳在右）。
                                # C-369：仅刚经过真实 RECEDE（_from_recede=True）才用实时 _live_r 覆写 _sres，
                                # 离线静态桩直接测 _tick_jump 时保留 _sres 语义。
                                _live_r = None
                                if _from_recede:
                                    try:
                                        _prev_src = str(getattr(self, "_scan_prev_src", "") or "")
                                        _wb = float(getattr(self, "_world_bias", 0.0) or 0.0)
                                        if _prev_src == "视野" and abs(_wb) >= 12.0 and _i_w is not None:
                                            _e_live = float(_i_w[0])
                                        else:
                                            _e_live = self._eff_wx(_i_w)
                                        if _e_live is not None and self.st.rope_world_x is not None:
                                            _cand_r = float(self.st.rope_world_x) - float(_e_live)
                                            if (_prev_src == "视野" and abs(_wb) >= 12.0
                                                    and (_cand_r * float(_sres)) > 0.0):
                                                _live_r = None
                                            else:
                                                _live_r = _cand_r
                                    except Exception:
                                        _live_r = None
                                if _live_r is not None and abs(_live_r) <= 8.0:
                                    if abs(_live_r) <= 8.0 and self._scan_prev_vertical is False:
                                        self._pending_air_key = None
                                        self._air_hold_sec = 0.0
                                        self._scan_prev_vertical = True
                                        self._reset_air_press()
                                        self.log(f"[climb] 扫绳已正对绳轴（实时残差 {_live_r:+.0f}px）→ 纯垂直 ↑+跳")
                                        self._jump_at = now + prehold
                                        self._up_pressed = True
                                        return
                                    _alt_pd = (getattr(self, "_retry_alt_dir", None)
                                               or str(getattr(self, "_scan_prev_dir", "") or ""))
                                    _pkey = "left" if _alt_pd == "right" else "right"
                                    self._retry_alt_dir = _pkey
                                    _pwant = 20.0
                                    _pkind = "offset_small"
                                    _psrc = f"扫绳已到绳下（实时残差 {_live_r:+.0f}px，交替短斜跳）"
                                elif (_live_r is not None
                                      and ((_live_r * float(_sres)) > 0.0
                                           or abs(_live_r) < abs(float(_sres)) - 4.0)):
                                    _pkey = "right" if _live_r > 0 else "left"
                                    if abs(_live_r) <= 16.0:
                                        _pwant = min(float(self.SHORT_SWEEP_PX), max(14.0, abs(_live_r) + 8.0))
                                        _pkind = "offset_small"
                                    else:
                                        _pwant = min(float(self.cfg.parabola_sweep_px), abs(_live_r) + 10.0)
                                        _pkind = "world"
                                    _psrc = f"扫绳后实时残差 {_live_r:+.0f}px（原 {_sres:+.0f}）"
                                elif abs(float(_sres)) <= 6.0:
                                    _alt_pd = (getattr(self, "_retry_alt_dir", None)
                                               or str(getattr(self, "_scan_prev_dir", "") or ""))
                                    _pkey = "left" if _alt_pd == "right" else "right"
                                    self._retry_alt_dir = _pkey
                                    _pwant = 22.0
                                    _pkind = "offset_small"
                                    _psrc = f"重抓交替短斜跳（残差 {float(_sres):+.0f}px）"
                                else:
                                    _pkey = "right" if float(_sres) < 0 else "left"
                                    _pwant = min(float(self.cfg.parabola_sweep_px),
                                                 abs(float(_sres)) + 14.0)
                                    _psrc = (f"继续朝绳（世界残差 {float(_sres):+.0f}px，"
                                             f"上轮已朝 {_prev or '绳'} 走近）")
                            elif _prev in ("left", "right"):
                                _pkey = "left" if _prev == "right" else "right"
                                _psrc = f"反向扫（上次退开 {_prev}，小残差交替微扫）"
                            else:
                                _a2, _r2, _w2 = self._sense(now)
                                _resid2 = None
                                _e2 = self._eff_wx(_w2)
                                if _e2 is not None and self.st.rope_world_x is not None:
                                    _resid2 = float(self.st.rope_world_x) - float(_e2)
                                # C-375：斜跳抓空后已正对绳轴（|resid| <= 8px）且上轮不是纯垂直
                                # → 直接纯垂直 ↑+跳，避免原地再发 112ms 短斜跳甩飞 41px
                                if (_resid2 is not None and abs(float(_resid2)) <= 8.0
                                        and self._scan_prev_vertical is False):
                                    self._pending_air_key = None
                                    self._air_hold_sec = 0.0
                                    self._scan_prev_vertical = True
                                    self._reset_air_press()
                                    self.log(f"[climb] 重抓已正对绳轴（世界残差 {float(_resid2):+.0f}px）→ 纯垂直 ↑+跳")
                                    self._jump_at = now + prehold
                                    self._up_pressed = True
                                    return
                                _pkey, _pwant, _pkind = self._parabola_sweep_side(
                                    None, _resid2, _w2)
                                if (_not_recede := (not _from_recede and _prev not in ("left", "right"))):
                                    if _resid2 is not None and abs(float(_resid2)) <= max(12.0, float(self.cfg.walk_tol)):
                                        _pwant = min(float(self.SHORT_SWEEP_PX), max(14.0, abs(float(_resid2)) + 8.0))
                                        _pkind = "offset_small"
                                if (_pkind == "offset_small"
                                        and getattr(self, "_retry_alt_dir", None) in ("left", "right")
                                        and (_resid2 is None or abs(float(_resid2)) <= 6.0)):
                                    _pkey = "left" if self._retry_alt_dir == "right" else "right"
                                _psrc = f"世界残差 {'?' if _resid2 is None else f'{_resid2:+.0f}px'}"
                            # C-298 / C-369：仅真扫绳后（_from_recede / _prev）或大残差才抬到 38px/200ms；
                            # 已回 WALK→ALIGN 对准的重抓轮次保持短斜跳（<=0.13s），禁止原地 200ms 甩飞。
                            if (str(_pkind or "") != "offset_small"
                                    and not (str(_pkind or "") in ("vis", "world")
                                             and _pwant <= float(self.SHORT_SWEEP_PX))
                                    and (_from_recede or _prev in ("left", "right")
                                         or _pwant > float(self.SHORT_SWEEP_PX))):
                                _pwant = max(_pwant, float(self.cfg.parabola_offset_px) + 10.0)
                        _fk, _fhold, _fok = self._parabola_plan(now, _pwant, _pkey)
                        self._reset_air_press()
                        self._pending_air_key = _fk
                        self._retry_alt_dir = _fk
                        self._scan_prev_vertical = False     # C-291：本轮不是纯垂直
                        self._air_hold_sec = self._air_hold_for(_pwant, _fhold, _pkind)
                        self.log(f"[climb] 扫绳/微修正后抛物线斜跳 {_fk}"
                                 f"（{_psrc}，目标横移 {float(_pwant):.0f}px，空中保持 "
                                 f"{self._air_hold_sec * 1000:.0f}ms"
                                 f"{'' if _fok else '，空间不足已缩短'}）")
                        self._jump_at = now + prehold
                        self._up_pressed = True
                        return
                    # C-220：ALIGN 已对准（屏幕差 ≤12 且世界残差在 tol 内）且绳不在台沿外侧
                    # → **直接纯垂直跳**，不再用历史速度做任何横向判断。
                    _jd = getattr(self, "_jump_screen_diff", None)
                    _wr = getattr(self, "_jump_world_resid", None)
                    _tol = max(8.0, float(self.cfg.walk_tol))
                    # C-332：ALIGN 已确认对齐时，**没有视野**也算"已对准"（16px 量化不该翻案）
                    _aligned_here = ((_jd is not None and abs(float(_jd)) <= 6.0
                                      and _wr is not None and abs(float(_wr)) <= _tol
                                      and abs(_off) <= 15.0)
                                     or (_jd is None and _wr is not None
                                         and abs(float(_wr)) <= _tol
                                         and abs(_off) <= 15.0))
                    # C-332：首跳硬守卫（首次 + ALIGN 已对齐 + 无视野）→ 任何横向动作都禁
                    _c332_force_vertical = False
                    try:
                        _c332_force_vertical = bool(
                            int(getattr(self, "_grab_retry", 0) or 0) == 0
                            and _wr is not None and abs(float(_wr)) <= _tol
                            and _jd is None)
                    except (TypeError, ValueError):
                        _c332_force_vertical = False
                    if _aligned_here:
                        # C-332：`_jd` 可能为 None（无视野但 ALIGN 已对齐）→ 格式化要容错
                        _jd_txt = "无" if _jd is None else format(float(_jd), "+.0f")
                        _wr_txt = "?" if _wr is None else format(float(_wr), "+.0f")
                        self.log(f"[climb] ALIGN 已对准且绳在头顶（屏幕差 {_jd_txt}、"
                                 f"世界 {_wr_txt}）→ 纯垂直 ↑+跳")
                    # C-251：**统一抛物线入口**。只要视觉不可信（`None`）或偏得
                    # 明显（|Δ|>10），就不再依赖"世界残差 ≤12 就算对齐"的赌命垂直跳，
                    # 改用 30~45px 跨度的抛物线横穿绳轴（容错窗口从点变段）。
                    if bool(getattr(self.cfg, "parabola_climb", True)) \
                            and str(getattr(self, "_grab_mode", "jump")) != "stand":
                        try:
                            _pa, _pr, _pw2 = self._sense(now)
                            _pd = self._visual_dx(_pa, _pr, _pw2)
                        except Exception:
                            _pd, _pw2 = None, None
                        # 触发条件（C-251 收敛版，兼顾"首次已对准就垂直"的老契约）：
                        # ① 上一跳没上去（`_grab_retry>0`）→ 一律抛物线；
                        # ② 视野明确偏 >10px → 按视野方向抛物线；
                        # ③ 完全没有视野（`_visual_dx` 与 `_jump_screen_diff` 都 None）
                        #    → 说明"世界残差≤12 只是量化巧合"，从安全侧抛物线；
                        # ④ 视野确认已对准（`_jump_screen_diff` 有值且小）→ 保留纯垂直。
                        # C-298 补充 ⑤：**首次起跳 + 绳在头顶 + 世界已对齐 + 没抓空过**
                        #    → 禁掉"无视野 → offset 大斜跳"这条（实机 `wx=201 / 绳=206`、
                        #    残差 +5px 仍按右 200ms → 空中无阻尼飞出 40~104px）。纯垂直即可。
                        _jd_now = getattr(self, "_jump_screen_diff", None)
                        _wr_now = getattr(self, "_jump_world_resid", None)
                        _wtol_now = max(10.0, float(self.cfg.walk_tol))
                        # 现量世界残差（`_eff_wx` 口径）。`_jump_world_resid` 是 ALIGN 那一刻
                        # 记下的，可能已经过期（小地图冻结 / 扫绳后位移）→ 只作兜底。
                        _resid3 = None
                        _e3 = self._eff_wx(_pw2)
                        if _e3 is not None and self.st.rope_world_x is not None:
                            _resid3 = float(self.st.rope_world_x) - float(_e3)
                        _resid_live = _resid3 if _resid3 is not None else _wr_now
                        # C-332：ALIGN 那一刻已确认对齐（`_jump_world_resid` 在 tol 内）
                        try:
                            _align_confirmed = (_wr_now is not None
                                                and abs(float(_wr_now)) <= _wtol_now)
                        except (TypeError, ValueError):
                            _align_confirmed = False
                        # ① 余量：无视觉时，16px 量化把 12px 带成 13~30px 仍算"在绳下"
                        _quant_ok = bool(
                            _align_confirmed
                            and _pd is None and _jd_now is None
                            and _resid_live is not None
                            and abs(float(_resid_live)) <= float(self.FIRST_JUMP_QUANT_TOL))
                        try:
                            _first_overhead_aligned = bool(
                                int(getattr(self, "_grab_retry", 0) or 0) == 0
                                and abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0
                                and not self._grab_missed()
                                and _resid_live is not None
                                and (abs(float(_resid_live)) <= _wtol_now or _quant_ok))
                        except (TypeError, ValueError):
                            _first_overhead_aligned = False
                        # ② C-335：首跳守卫从"强制纯垂直"升级为"小跨度微抛物线"。
                        #    依据 `grind_20261213_133037.log`：16px 量化下纯垂直容错太窄，
                        #    首跳频繁抓空（残差 13~28px 也要靠 200ms 大斜跳救，一救就甩飞）。
                        #    现在：残差 ≤6px 纯垂直；否则朝绳轴做 **75~105ms** 的小斜跳
                        #    （≈15~22px 横穿），既补量化误差又绝不到 200ms 大跨度的量级。
                        # C-337：首跳**不再要求"无视觉"** —— 屏幕差有效时优先用它：
                        #   |屏幕差| ≤ 8px → 纯垂直；> 8px → 按视觉方向微抛物线。
                        #   屏幕差为 None 时退回世界残差（C-335 的 75~105ms 微抛物线）。
                        _first_jump_vertical = bool(
                            int(getattr(self, "_grab_retry", 0) or 0) == 0
                            and _align_confirmed)
                        _micro_span = abs(float(_resid_live)) if _resid_live is not None else 0.0
                        _need_par = (
                            int(getattr(self, "_grab_retry", 0) or 0) > 0
                            or (_pd is not None and abs(float(_pd)) > 10.0)
                            or (_pd is None and _jd_now is None and not _first_overhead_aligned)
                        )
                        if _first_jump_vertical:
                            # C-367 / C-369：首跳 settle 期间被怪击退/偏离 >45px（非台旁绳）→ 放弃硬跳，回 WALK 走近；
                            # 若近场视觉已确认在 45px 内（_pd 可信），不因 scrolled 世界 X 抖动误退回 WALK
                            try:
                                if (abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0
                                        and _resid_live is not None
                                        and abs(float(_resid_live)) > float(self.FAR_RESID_WALK_PX)
                                        and (_pd is None or abs(float(_pd)) > float(self.FAR_RESID_WALK_PX))):
                                    self.log(f"[climb] 起跳前被击退/偏离 {abs(float(_resid_live)):.0f}px > "
                                             f"{self.FAR_RESID_WALK_PX:.0f}px → 放弃起跳，回 WALK 走近")
                                    self._release_all()
                                    self._up_pressed = False
                                    self._settle_done = False
                                    self._jump_screen_diff = None
                                    self._jump_world_resid = None
                                    self._goto("WALK", now)
                                    return
                            except (TypeError, ValueError):
                                pass
                            # 首跳一律不走"200ms 大斜跳"这条路
                            _need_par = False
                            _first_overhead_aligned = True
                            try:
                                self._pending_air_key = None
                                self._scan_prev_vertical = True
                                # C-337：视觉优先（屏幕差）→ 阈值 8px；无视觉才用世界残差（6px）
                                # C-372：ALIGN 已双确认居中（|world|≤6 & |screen|≤6）时，屏蔽 >12px 单帧帽子噪音翻案
                                _pd_use = _pd
                                if (_pd_use is not None
                                        and _wr_now is not None and abs(float(_wr_now)) <= 6.0
                                        and _jd_now is not None and abs(float(_jd_now)) <= 6.0
                                        and abs(float(_pd_use) - float(_jd_now)) > 12.0):
                                    self.log(f"[climb] ALIGN 已双确认居中（屏幕 {_jd_now:+.0f}/世界 {_wr_now:+.0f}）"
                                             f"→ 忽略单帧视觉跳变 {_pd_use:+.0f}px，改纯垂直 ↑+跳")
                                    _pd_use = None
                                # C-375：已标定地图且世界对齐、无头顶模板命中时，同样屏蔽颜色掩码首跳误导
                                _is_cal_fj = abs(float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)) > 1e-3
                                _head_ok_fj = self._sensor_head_ok(now)
                                if (_is_cal_fj and _resid_live is not None
                                        and abs(float(_resid_live)) <= _wtol_now
                                        and _head_ok_fj is not True):
                                    _pd_use = None
                                    _jd_use = None
                                else:
                                    _jd_use = _jd_now
                                if _pd_use is not None:
                                    _src_dx = float(_pd_use)
                                    _vert_thr = 8.0
                                    _src_txt = f"屏幕差 {_src_dx:+.0f}px"
                                elif _jd_use is not None:
                                    _src_dx = float(_jd_use)
                                    _vert_thr = 8.0
                                    _src_txt = f"屏幕差 {_src_dx:+.0f}px"
                                else:
                                    _src_dx = float(_resid_live)
                                    _vert_thr = 10.0
                                    _src_txt = f"世界残差 {_src_dx:+.0f}px"
                                if abs(_src_dx) <= _vert_thr:
                                    self._air_hold_sec = 0.0
                                    self._pending_air_key = None
                                    self._reset_air_press()
                                    self.log(f"[climb] 首次起跳 + 偏差≤{_vert_thr:.0f}px（"
                                             f"{_src_txt}）→ 纯垂直 ↑+跳")
                                else:
                                    # C-366：改回起跳同时带方向短斜跳（先 _hold 再按跳键赋予水平初速度），
                                    # 废止「纯垂直离地后延迟 220~320ms 再补按」（实机证实空中补按几乎零横移）。
                                    _side = "right" if _src_dx > 0 else "left"
                                    _want = min(float(self.cfg.parabola_sweep_px), abs(_src_dx) + 8.0)
                                    _fk, _fhold, _fok = self._parabola_plan(now, _want, _side)
                                    self._reset_air_press()
                                    if _fhold > 0.0:
                                        self._pending_air_key = _fk
                                        self._air_hold_sec = max(
                                            0.085, min(0.125, self._air_hold_for(_want, _fhold))
                                        )
                                        self._scan_prev_vertical = False
                                        self._runup_jump = False
                                        self.log(
                                            f"[climb] 首次起跳微抛物线 {_fk}（{_src_txt}，"
                                            f"目标横移 {_want:.0f}px，起跳带方向保持 "
                                            f"{self._air_hold_sec * 1000:.0f}ms"
                                            f"{'' if _fok else '，空间不足已缩短'}）"
                                        )
                                    else:
                                        self._air_hold_sec = 0.0
                                        self._pending_air_key = None
                                        self._scan_prev_vertical = True
                                        self.log(f"[climb] 首次起跳（{_src_txt}，贴崖空间不足 → 回退纯垂直 ↑+跳）")
                            except Exception:
                                self._air_hold_sec = 0.0
                            self._jump_at = now + prehold
                            self._up_pressed = True
                            return
                        if _need_par:
                            _pk2, _pw3, _psrc3 = self._parabola_sweep_side(
                                _pd, _resid3, _pw2)
                            if _first_overhead_aligned and str(_psrc3) != "vis":
                                # C-298：首次起跳、人已经在绳正下方 → 不赌大斜跳
                                self.log(f"[climb] 首次起跳 + 绳在头顶 + 世界已对齐"
                                         f"（残差 {float(_resid_live):+.0f}px，屏幕差 "
                                         f"{'无' if _pd is None else format(float(_pd), '+.0f')}）"
                                         f"→ 拒绝 {_psrc3} 斜跳，改纯垂直 ↑+跳")
                            else:
                                _fk2, _fhold2, _fok2 = self._parabola_plan(now, _pw3, _pk2)
                                if _fhold2 > 0.0:
                                    self._pending_air_key = _fk2
                                    self._scan_prev_vertical = False   # C-291
                                    # C-256：首跳保持与扫绳对齐到 [0.14, 0.20]。
                                    # 实机 280ms 长斜跳 `Δx` 冲到 +176~201px（理论仅 35px），
                                    # 直接飞越绳轴 → 必抓空。
                                    # C-298：再按真实 want 收口（≤24px → 0.08~0.13s）。
                                    self._air_hold_sec = self._air_hold_for(
                                        _pw3, _fhold2, _psrc3)
                                    self.log(f"[climb] 抛物线斜跳 {_fk2}"
                                             f"（{_psrc3 if _psrc3 != 'vis' else '视野差 ' + format(float(_pd), '+.0f') + 'px'}"
                                             f"、世界残差 {'?' if _resid3 is None else format(_resid3, '+.0f')}px，"
                                             f"目标横移 {float(_pw3):.0f}px，保持 "
                                             f"{self._air_hold_sec * 1000:.0f}ms"
                                             f"{'' if _fok2 else '，空间不足已缩短'}）")
                                    self._jump_at = now + prehold
                                    self._up_pressed = True
                                    return
                                self.log(f"[climb] 抛物线不可行（方向空间不足）→ 回退保守起跳")

                    # C-214：绳在头顶（|off| ≤ 15）。分三种处理：
                    #   a) 滞后补偿后已基本在绳下（|resid_eff| ≤ 12）→ **纯垂直 ↑+跳**；
                    #   b) 宽台且助跑空间充足 → **滞后补偿跑跳**（按方向键助跑到 air_release_at）；
                    #   c) 其它（窄台小偏差）→ 只做既有的小幅斜跳补正。
                    anchor, rope, _w = self._sense(now)
                    _eff = self._eff_wx(_w)
                    _resid_eff = None
                    if _eff is not None and self.st.rope_world_x is not None:
                        _resid_eff = float(self.st.rope_world_x) - float(_eff)
                    _rng = self._plat_x_range(_w)
                    _plat_w = None if _rng is None else (float(_rng[1]) - float(_rng[0]))
                    if (not _aligned_here) and _resid_eff is not None \
                            and abs(_resid_eff) > 12.0 and _w is not None \
                            and not _c332_force_vertical:
                        key = "right" if _resid_eff > 0 else "left"
                        _room = None
                        if _rng is not None:
                            _wx_now = float(_w[0])
                            _room = (float(_rng[1]) - _wx_now) if key == "right" \
                                else (_wx_now - float(_rng[0]))
                        # 助跑空间 ≥40px 且平台不窄 → 跑跳；否则维持垂直跳（别在窄台上跑飞）
                        if (_plat_w is None or _plat_w >= 120.0) and (_room is None or _room >= 40.0):
                            # C-215：同样改成 pending（起跳瞬间再按方向键），
                            # 预压期只在原地按 ↑ 停稳，避免"还没跳就先横走"。
                            self._pending_air_key = key
                            _lag = float(getattr(self, "obs_lag_sec", 0.115) or 0.115)
                            self._air_hold_sec = max(0.15, min(0.20, prehold + _lag))
                            self._runup_jump = True
                            self.log(f"[climb] 滞后补偿跑跳抓绳 {key}"
                                     f"（残差_eff={_resid_eff:+.0f}px，vx≈{self._wx_velocity() or 0:.0f}px/s，"
                                     f"起跳后方向保持 {float(self._air_hold_sec)*1000:.0f}ms）")
                        elif anchor is not None and rope is not None:
                            dx = rope.x - anchor[0]
                            if 16 < abs(dx) <= self.cfg.air_steer_max:
                                self._hold("right" if dx > 0 else "left")
                                self.log(f"[climb] 斜跳补正 {self.st.held_dir} dx={dx:.0f}")
                    elif anchor is not None and rope is not None:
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
                # C-285：梯子路径同样要设起跳锁定（旧实现漏了这条 JUMP→HOLD 边，
                # 低矮梯子会在刚起跳瞬间提前触发抓绳/判空判定）。
                self._grab_lock_until = now + self.POST_JUMP_LOCK_SEC
                self.log(f"[climb] 梯子起跳完成（y0_world={self.st.y0_world}）→ HOLD"
                         f"（抓绳锁定 {self.POST_JUMP_LOCK_SEC*1000:.0f}ms）")
                self._goto("HOLD", now)
            return

        # 2) 按跳（C-366：斜跳时先按方向键再按跳键，确保离地帧具备水平初速度；
        #    两套释放时间戳互不覆盖）
        if not self.st.jump_done:
            if now >= getattr(self, "_jump_at", 0):
                _pk = getattr(self, "_pending_air_key", None)
                if _pk:
                    self._hold(_pk)
                    self._air_key = _pk
                    self._pending_air_key = None
                    self._air_release_at = now + float(getattr(self, "_air_hold_sec", 0.17))
                drv.key_down(self.rc.jump_key)
                self.st.jump_done = True
                _jh = self._eff_jump_hold()
                self._jump_release_at = now + _jh
                self._jump_released = False
                # C-216：**起跳同一帧**记录地面基线。旧代码在进 HOLD 时（0.15~0.20s 后）
                # 才采样，那时人已经跳起来 80px，`y0_world` 变成半空高度 → `rise`
                # 永远从半空起算，判"有没有往上爬"全错。
                wp0 = self._world()
                if wp0 is not None:
                    self.st.y0_world = float(wp0[1])
                    self.st.best_y_world = self.st.y0_world
                    self.st.last_progress = now
                # C-216/C-285：起跳后 150ms 防误判锁定（HOLD 初期不判抓空）。
                # 统一用 POST_JUMP_LOCK_SEC，两条 JUMP→HOLD 边共用同一常量。
                self._grab_lock_until = now + self.POST_JUMP_LOCK_SEC
                if _pk:
                    self.log(f"[climb] 起跳同时斜跳 {_pk}"
                             f"（跳键 {_jh*1000:.0f}ms / 方向 "
                             f"{float(getattr(self, '_air_hold_sec', 0.17))*1000:.0f}ms）")
            return

        # C-352：**空中延迟补按**（首跳微抛物线的第二阶段）。
        # 纯垂直离地后，到顶点附近再短按方向键，只补 15~22px，不会一飞 50~70px。
        _apk = getattr(self, "_air_press_key", None)
        if _apk and now >= float(getattr(self, "_air_press_at", 0.0)):
            self._air_press_key = None
            self._hold(_apk)
            self._air_key = _apk
            self._air_release_at = now + max(0.035, float(self._air_press_hold))
            self.log(f"[climb] 空中补按 {_apk}"
                     f"（起跳后 {now - self.st.t_phase:.2f}s，"
                     f"保持 {float(self._air_press_hold) * 1000:.0f}ms）")

        # 3) 各自到点释放：跳键 → 方向键 → 只剩 ↑ 进 HOLD
        if (not getattr(self, "_jump_released", False)
                and now >= float(getattr(self, "_jump_release_at", 0))):
            drv.key_up(self.rc.jump_key)
            self._jump_released = True
        if getattr(self, "_air_key", None) and now >= float(getattr(self, "_air_release_at", 0)):
            drv.key_up(self._air_key)
            self.log(f"[climb] 斜跳横向键 {self._air_key} 松开 → 只保留 ↑")
            if self.st.held_dir == self._air_key:
                self.st.held_dir = None
            self._air_key = None
        # C-355：**待触发的补按与保持期内的横向键都算进完成守卫**。
        # 只要 `_air_press_key` 或 `_air_key` 非空，严禁提前切入 HOLD（18:40:28）。
        _pending_press_at = 0.0
        if getattr(self, "_air_press_key", None):
            _pending_press_at = (float(getattr(self, "_air_press_at", 0.0))
                                 + max(0.035, float(getattr(self, "_air_press_hold", 0.0))))
        _done_at = max(float(getattr(self, "_jump_release_at", 0)),
                       float(getattr(self, "_air_release_at", 0)),
                       _pending_press_at)
        if (now >= _done_at
                and not getattr(self, "_air_press_key", None)
                and not getattr(self, "_air_key", None)):
            self._release_dir()
            if self.st.y0_world is None:            # C-216：只兜底，不覆盖起跳瞬间的基线
                wp = self._world()
                self.st.y0_world = None if wp is None else wp[1]
                self.st.best_y_world = self.st.y0_world
            self.st.last_progress = now
            self.log(f"[climb] 起跳完成（y0_world={self.st.y0_world}）→ HOLD")
            self._goto("HOLD", now)

    def _dropped_layer(self) -> bool:
        """C-219：世界 y 比进入会话时低超过 72px（≈3 个地图像素/一层）→ 已掉层。"""
        wp = None
        try:
            wp = self._world()
        except Exception:
            wp = None
        if wp is None:
            return False
        try:
            wy = float(wp[1])
        except (TypeError, ValueError):
            return False
        # C-256：`_start_wy` 基准加固。
        # 实机 `_run_wolf_c252_nofight.log`：起跳瞬间单帧 world_y 向上抖 64px
        # （-216 → -280），旧代码把这一帧当基准，落地后立刻 `wy - start > 72`
        # 误报"掉层"直接 abort。这里改成：
        #   ① 起跳/进 HOLD 后先攒够 `DROP_BASE_MIN_SAMPLES` 帧，取**中位数**当基准；
        #   ② 单帧相对基准的向上跳变 > `DROP_JITTER_PX` 视为观测抖动，先挂起
        #      `DROP_JITTER_CONFIRM` 秒复核，连续两帧都这么高才认账（真爬升会持续）。
        try:
            _hist = getattr(self, "_start_wy_hist", None)
            if _hist is None:
                _hist = []
                self._start_wy_hist = _hist
            _prev = getattr(self, "_start_wy_last", None)
            self._start_wy_last = wy
            if self._start_wy is None:
                # C-258：单帧相对上一帧向上跳 ≥32px（y 变小）→ 视为异常，先记一次；
                # 只有**连续 2 帧**都保持这个高位才认账（真爬升会持续，抖动会回来）。
                _dy_up = None if _prev is None else (float(_prev) - float(wy))
                if _dy_up is not None and _dy_up >= 32.0:
                    _streak = int(getattr(self, "_start_wy_streak", 0) or 0)
                    if _streak < 1:
                        self._start_wy_streak = _streak + 1
                        _hist.clear()
                        self.log(f"[climb] 起跳瞬间 world_y 向上跳 {_dy_up:.0f}px "
                                 f"（{_prev:.0f}→{wy:.0f}）→ 疑似观测抖动，暂不采纳为基准")
                        return False
                else:
                    self._start_wy_streak = 0
                if _prev is not None and _dy_up is not None and _dy_up >= self.DROP_JITTER_PX:
                    # 超过抖动阈值：即便连续，也只当一次观测（不写历史）
                    return False
                _hist.append(wy)
                if len(_hist) < self.DROP_BASE_MIN_SAMPLES:
                    return False
                _sorted = sorted(_hist)
                self._start_wy = _sorted[len(_sorted) // 2]     # 中位数更抗抖
                self.log(f"[climb] 掉落基准采样 {len(_hist)} 帧 → "
                         f"start_wy={self._start_wy:.1f}（中位数）")
                return False
        except Exception:
            if self._start_wy is None:
                self._start_wy = wy
                return False
        _delta = wy - float(self._start_wy)
        if _delta <= 72.0:
            self._drop_spike_until = 0.0
            return False
        # 向上抖动/瞬时跳变的复核：真爬升会持续，抖动 0.2s 内会回来
        _spike = getattr(self, "_drop_spike_until", 0.0)
        if _spike <= 0.0:
            self._drop_spike_until = time.perf_counter() + self.DROP_JITTER_CONFIRM
            self.log(f"[climb] 疑似掉层（Δy={_delta:+.0f}px）→ 先复核 "
                     f"{self.DROP_JITTER_CONFIRM:.2f}s，避免单帧抖动误判")
            return False
        if time.perf_counter() < _spike:
            return False
        return True

    def _scan_allowed(self, rise: float, rise_now: float, el: float, now: float) -> bool:
        """C-211：是否可以松手扫绳（抓空重试）。

        四条同时满足才允许：
          1. 已进 HOLD 超过 1.6s；
          2. `rise_now`（瞬时高度）低于 `grab_rise_min` —— 人此刻不在高处；
          3. **`rise`（历史最高）< 50px** —— 说明从来没成功上过绳。
             一旦 `rise >= 50` 就禁止扫绳：那等于主动从绳上跳下去，
             旧代码就是这么把"已经爬到一半"的角色甩回地面的；
          4. 距上次有进展 > 1.2s 且扫绳预算没用完。
        """
        if el <= 1.6:
            return False
        _side_ledge_miss = False
        try:
            _hwx = getattr(self, "_hold_last_wx", None)
            if (float(rise) < 95.0
                    and not bool(getattr(self, "_climbed_on_rope", False))
                    and (now - self.st.last_progress) > 1.0
                    and _hwx is not None and self.st.rope_world_x is not None
                    and abs(float(_hwx) - float(self.st.rope_world_x)) >= 24.0):
                _side_ledge_miss = True
        except Exception:
            _side_ledge_miss = False
        if not _side_ledge_miss:
            if float(rise_now) >= float(self.cfg.grab_rise_min):
                return False
            # `rise` 是历史最高点，但"跳起 79px 又落回"同样会让它 ≥50（老单测 B8 就是这一场景）。
            # 真正的判据是**当前仍在高处**：`rise_now` 也 ≥50 才说明人挂在绳上。
            if float(rise) >= 50.0 and float(rise_now) >= 50.0:
                return False
        if (now - self.st.last_progress) <= 1.2:
            return False
        return getattr(self, "_grab_retry", 0) < int(self.cfg.grab_retry)

    HOLD_MISS_DX = 45.0        # C-225：HOLD 首帧 |Δx| 超过此值 → 判"根本没抓住"
    # ---- C-291：踏出（STEP_OFF）防掉层 ----
    # 刚爬完绳人已经在台沿上，`step_dir` 再往外踏 0.12s 就是"爬上去又掉下来"
    # （实机 `grind_20261207_142749.log` 14:34:57 之后连续 "HOLD 丢帧 → 掉层复核"）。
    # 踏出前量一下沿 `step_dir` 方向还剩多少台面：<25px 缩到 0.05s，<8px 直接不踏。
    STEP_OFF_SEC = 0.12           # 正常踏出时长
    STEP_OFF_EDGE_PX = 25.0       # 距台沿不足此值 → 只轻踏 0.05s
    STEP_OFF_SKIP_PX = 8.0        # 距台沿不足此值 → 跳过踏出
    STEP_OFF_EDGE_TAP_SEC = 0.05
    # C-256：掉层基准采样与抖动过滤
    DROP_BASE_MIN_SAMPLES = 3     # 起跳后攒几帧再取中位数当基准
    DROP_JITTER_PX = 40.0         # 单帧向上跳变超过这个就视为观测抖动
    DROP_JITTER_CONFIRM = 0.20    # 疑似掉层的复核时长（秒）
    # ---- C-292：HOLD 期 world_y 独立停滞计时 ----
    # 实机 `grind_20261207_151428.log`：`rise=352px (76% < 80%)`、`wy` 连续
    # 17~18s 一格不动，但 60% 分支里那句 `self.st.last_progress = now`
    # 每帧给停滞计时"续命"，于是一直干等到 24s 总超时（每段白烧 20s+）。
    # 这里用**独立**的 wy 计时（不被 last_progress 刷新）：
    #   · 已爬过绳长 65% → 大概率是 16px 量化/基线误差没够到 80% → TOP_HOLD 自查；
    #   · 不足 65%（或无 span 且 rise<80）→ 当场 abort 交回 PathFSM 重规划。
    HOLD_STAG_SEC = 3.0           # wy 连续停滞多久算"人没在动"
    HOLD_STAG_WY_PX = 2.0         # wy 变化 ≤ 此值视为没动
    HOLD_STAG_TOP_FRAC = 0.65     # 停滞时按"已爬 ≥65% 绳长"切 TOP_HOLD
    HOLD_STAG_NO_SPAN_RISE = 80.0  # 无绳长时：rise ≥ 此值才当"可能到顶"
    # ---- C-292：WALK 台沿防掉层 ----
    WALK_EDGE_SOFT_PX = 18.0      # 朝目标方向的剩余台面 < 此值 → 提前松键停稳
    WALK_BACK_SEC = 0.08          # 越界后向台内退回的短按时长
    WALK_BACK_TRIES_MAX = 2       # 单次 WALK 内"退回"次数上限（防死循环）
    # ---- C-292：扫绳步长收紧 ----
    # 0.22s 在地面约 27px（45~85px 过冲的成因之一），收紧到 0.15s ≈ 19px。
    SCAN_HOLD_MAX = 0.15
    RETREAT_HOLD_MAX = 0.28       # C-373：小残差主动后撤拉出 30~38px 黄金斜跳起跳距
    SCAN_EDGE_KEEP_PX = 20.0      # 距台沿不足此值 → 禁止朝台外扫绳

    def _tick_hold(self, now: float):
        # C-334：抓空后"硬爬"的兜底超时（1.65~2.15s）。超过且没真上绳 →
        # 走与"假 HOLD"相同的回退路径（松键 → 重对齐/扫绳），不再空耗。
        try:
            # C-334：**兜底**而非主判据 —— 用 2× 采样值（约 3.3~4.3s），
            # 只在"上绳判定失败且完全没上升"时兜底，绝不抢既有的停滞/到顶判定。
            _stall = float(now) - float(getattr(self, "_hold_progress_at",
                                                float(self.st.t_phase)) or 0.0)
            if ((now - float(self.st.t_phase)) > (2.0 * self._eff_hold_timeout())
                    and not bool(getattr(self, "_on_rope", False))
                    and bool(getattr(self, "_hold_verified", False))
                    and _stall > self._eff_hold_timeout()):
                # C-334：**只记日志**（每会话一次）。阶段切换仍由既有的
                # 停滞判定 / 假 HOLD / 到顶判定负责 —— 那些路径已经实测过成功率，
                # 这里再加一条强制跳转只会把"正在爬"误判成"抓空"。
                if not getattr(self, "_hold_timeout_warned", False):
                    self._hold_timeout_warned = True
                    self.log(f"[climb] HOLD 已 {now - self.st.t_phase:.1f}s 未见上升"
                             f"（超时阈值 {self._eff_hold_timeout():.2f}s）"
                             f"→ 交给停滞判定处理")
        except Exception:
            pass
        anchor, _r, wp = self._sense(now)
        # C-226：只有真正在往上爬（rise_now 达标）才认为"已吸附上绳"
        try:
            _y0r = float(self.st.y0_world) if self.st.y0_world is not None else None
            _wyr = None if wp is None else float(wp[1])
            if _y0r is not None and _wyr is not None:
                self._on_rope = (_y0r - _wyr) >= float(self.cfg.grab_rise_min)
        except (TypeError, ValueError):
            self._on_rope = False
        if self._dropped_layer():                 # C-219：掉层后不再盲目爬/扫
            self.abort("起跳/扫绳掉层")
            return
        # C-225：**假 HOLD 快速判定**。真机上"离绳 40~250px 还在硬爬 1.6s + 扫绳 3 次"
        # 是最贵的失败路径（每段浪费 5~8s）。HOLD 首帧用**视野绳**验一次：
        # 若 |rope.x - anchor.x| > HOLD_MISS_DX，说明根本没抓住，立刻回退重对齐。
        if not getattr(self, "_hold_verified", False):
            self._hold_verified = True
            # C-226：**起跳后 150~200ms 内禁止判空**（`SKILL.md` Phase 3 的 post-jump lockout）。
            # 斜跳/跑跳在空中首帧本来就会摆到 ±60px 以上（真机 #20→#30 首帧 Δx=+63px），
            # 旧逻辑当场判 miss 退回 WALK → 空中切状态直接掉层。
            _lock_left = float(getattr(self, "_grab_lock_until", 0.0)) - now
            if _lock_left > -0.05:
                self._hold_verified = False      # 锁定窗内：下一帧再验
                return
            _dx0 = self._visual_dx(anchor, _r, wp)
            if _dx0 is not None and abs(float(_dx0)) > self.HOLD_MISS_DX:
                # C-230：**先判"台旁绳空中擦边吸附"**——这时绝不能松 ↑/跳键，
                # 否则空中直接掉下去。只有落回/掉层，或空中超过 1.2s 仍无上升才中止。
                try:
                    _y0p = float(self.st.y0_world) if self.st.y0_world is not None else None
                    _wyp = None if wp is None else float(wp[1])
                except (TypeError, ValueError):
                    _y0p = _wyp = None
                _side_rope0 = abs(float(getattr(self, "_off_edge_dx", 0.0))) > 15.0
                _airborne = (_y0p is not None and _wyp is not None
                             and (_wyp - _y0p) < -20.0)
                _air_el0 = now - float(getattr(self, "_jump_release_at", now))
                if _side_rope0 and _airborne and _air_el0 <= 1.2:
                    self.log(f"[climb] 台旁绳斜跳中（Δx={float(_dx0):+.0f}px，空中 "
                             f"{_air_el0*1000:.0f}ms）→ 保持 ↑ 继续尝试吸附")
                    self._hold_miss_wait = getattr(self, "_hold_miss_wait", 0) + 1
                    self._hold_verified = False
                    return
                # C-256：**未落地绝不计数、绝不松键**。
                # 实机 `_run_wolf_c252_nofight.log` 里 `Δx=+195px` 在同一个空中位形
                # 连打 3 次"假 HOLD"，每次都 `_release_all()` 把 ↑/跳键松开 →
                # 空中松键直接掉层，然后 `_landed` 判定永远不成立，形成死循环。
                # 正确顺序：先算落地，落地前只观望；落地后才计数 + 松键 + 回退。
                try:
                    _y0 = float(self.st.y0_world) if self.st.y0_world is not None else None
                    _wy = None if wp is None else float(wp[1])
                except (TypeError, ValueError):
                    _y0 = _wy = None
                # C-230：y 越小越高 —— 空中时 `wy < y0`（负差），**不能**算落地。
                # 落地/掉层都满足 `wy - y0 >= -20`。
                _landed = (_y0 is not None and _wy is not None
                           and (_wy - _y0) >= -20.0)
                if not _landed:
                    if (now - float(getattr(self, "_hold_air_log_at", 0.0) or 0.0)) >= 0.5:
                        self._hold_air_log_at = now
                        self.log(f"[climb] 假 HOLD 但仍在空中（Δx={float(_dx0):+.0f}px，"
                                 f"wy={_wy} y0={_y0}）→ 保持 ↑/跳键，等落地再回退")
                    self._hold_miss_wait = getattr(self, "_hold_miss_wait", 0) + 1
                    self._hold_verified = False       # 下一帧再验，但**不**本轮计数
                    return
                self._hold_miss = getattr(self, "_hold_miss", 0) + 1
                self.log(f"[climb] 假 HOLD：首帧视野Δx={float(_dx0):+.0f}px > "
                         f"{self.HOLD_MISS_DX:.0f} 且已落地 → 判抓绳失败，回退重对齐"
                         f"（第 {self._hold_miss} 次）")
                self._release_all()
                self.rc.drv.key_up("up")
                self.rc.drv.key_up(self.rc.jump_key)
                self._up_pressed = False
                self._grab_retry = int(getattr(self, "_grab_retry", 0)) + 1
                if self._grab_retry > int(self.cfg.grab_retry):
                    self.abort(f"假 HOLD {self._hold_miss} 次（离绳过远）")
                    return
                # 退回 WALK/ALIGN 重新对位（比盲扫 3 次快得多）
                self._settle_done = False
                self._jump_screen_diff = None
                self._jump_world_resid = None
                self._goto("WALK", now)
                return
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
        el = now - self.st.t_phase
        if rise_now >= 88.0:
            if float(getattr(self, "_high_hold_since", 0.0) or 0.0) <= 0.0:
                self._high_hold_since = float(now)
            if rise >= 108.0 or (now - float(self._high_hold_since)) >= 0.85:
                self._climbed_on_rope = True
        else:
            self._high_hold_since = 0.0
        if wp is not None:
            self._last_rise = rise
        # ---- C-207：HOLD 阶段丢帧容错 ----
        # 真机 `logs/_run_c205g.log` 15:38:19~22：`11→21`（ladder=10）起跳后
        # 世界坐标**整段**缺失，3s 到点就 `中止 HOLD 期间世界坐标缺失`，一次
        # 都没试过"绳还在头上"。小地图黄点偶尔丢 1~3s 是常态，直接判死
        # 等于把一条好边记黑。改法：先用视觉证据（`rope_above`：屏幕上方还有
        # 绳/梯）判断"人还在通道里"，有证据就把容忍窗口拉长到 `HOLD_NOWORLD_MAX`，
        # 真到上限再按"盲收尾"进 TOP_HOLD，让到顶判定自己去核对平台。
        if wp is None:
            if getattr(self, "_no_world_since", None) is None:
                self._no_world_since = now
            lost = now - self._no_world_since
            vis = self._rope_above(now, self._expect_rope_screen_x(anchor, wp))
            last_rise = getattr(self, "_last_rise", 0.0)
            best = max(rise, last_rise)
            # C-290：门槛 100→30px。实机 `grind_20261207_134033.log` 13:44:52 是
            # "已上升 32px、rope_above=None"就被判死 abort —— 32px 说明人确实在绳上
            # 爬过，只是黄点丢了；交回上层会让角色**仍挂在绳上**，下一段起跳直接撞绳。
            keep = bool(vis) or best >= 30.0
            if lost > self.HOLD_NOWORLD_GRACE and not getattr(self, "_noworld_logged", False):
                self._noworld_logged = True
                self.log(f"[climb] HOLD 丢帧 {lost:.1f}s（已上升 {best:.0f}px，"
                         f"rope_above={vis}）→ {'沿用预测继续按住 ↑' if keep else '暂无视觉证据'}")
            limit = self.HOLD_NOWORLD_MAX if keep else 3.0
            if lost > limit:
                if keep:
                    self.log(f"[climb] 世界坐标缺失 {lost:.1f}s 但视觉仍有绳在上方 → 盲收尾")
                    self._blind_top = True
                    self._goto("TOP_HOLD", now)
                elif not getattr(self, "_detach_tried", False):
                    # C-290：**先脱绳再中止**。挂着绳交回上层，角色会停在绳上：
                    # 下一次起跳撞绳、小地图画面也不动（坐标更难回来）。
                    # 挂绳时纯横向键无效，必须"方向+跳"（同 `_unstuck` 的老经验）。
                    self._detach_tried = True
                    self.log(f"[climb] 世界坐标缺失 {lost:.1f}s（已上升 {best:.0f}px，"
                             f"rope_above={vis}）→ 先脱绳（方向+跳）再中止")
                    self._detach_rope(now)
                    self._no_world_since = now          # 再给一个观察窗
                else:
                    self.abort(f"HOLD 期间世界坐标缺失（{lost:.1f}s，"
                               f"已上升 {best:.0f}px，rope_above={vis}）")
            return
        self._no_world_since = None
        self._noworld_logged = False
        if self.st.y0_world is None:
            self.st.y0_world = wp[1]
            self.st.best_y_world = wp[1]
            self.st.last_progress = now
            self.log(f"[climb] 起跳坐标缺失 → 用 HOLD 首个坐标做基线 y0={wp[1]:.0f}")
        # ---- C-208：起跳后掉下去 → 立刻止损 ----
        # `_run_c207.log` 21:29:07~20：`19→25` 跳起来没抓到绳，实际掉了 214px
        # （wy -662→-448），但 HOLD 只认 `rise_now < grab_rise_min`（"这跳没上去"），
        # 于是照着**已经漂掉的**世界 x 连扫 3 次绳（残差 +87→+679→+729，一路往右
        # 把角色带离绳位），7s 后才中止。掉层是明确的"这次没戏"，交回 PathFSM
        # 重新走过去比盲扫快得多，也不会把好边记成"爬升失败"。
        if (el > 0.8 and rise_now < -self.HOLD_FALL_PX
                and self._rope_above(now, self._expect_rope_screen_x(anchor, wp)) is False):
            self.abort(f"起跳后掉落 {-rise_now:.0f}px（头顶已无绳）")
            return
        # 诊断：每秒打印一次爬升状态
        if int(el) != int(getattr(self, "_last_log_el", -1)):
            self._last_log_el = el
            vis = self._rope_above(now, self._expect_rope_screen_x(anchor, wp))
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

        # C-383：有符号高度区间 (dst_y - 24) <= feet_wy <= (dst_y + 8) 配合平台归属确认辅助判到顶
        if (wp is not None
                and rise >= max(45.0, float(self.cfg.grab_rise_min))
                and (span is None or rise >= span * 0.70)):
            _pid_h = None
            try:
                _pid_h = self.rc.platform_of(wp) if hasattr(self.rc, "platform_of") else None
            except Exception:
                _pid_h = None
            _in_band_h, _fwy_h, _dy_h = self._in_top_signed_band(wp, _pid_h)
            if _in_band_h:
                _vis_h = self._rope_above(now, self._expect_rope_screen_x(anchor, wp))
                if _vis_h is not True:
                    self.log(
                        f"[climb] 到顶（有符号高度区间 feet_wy={_fwy_h:.0f} ∈ "
                        f"[{_dy_h - self.TOP_SIGNED_ABOVE_PX:.0f},{_dy_h + self.TOP_SIGNED_BELOW_PX:.0f}]，"
                        f"平台 #{_pid_h}）→ TOP_HOLD"
                    )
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
        # C-211：`rise >= 50` 说明**已经成功抓上过绳**（跳跃本身只有 78~79px，
        # 但抓上后的持续上升会稳步累积）。此时再松手扫绳 = 主动从绳上跳下去，
        # 之前就是这么把"已经爬到一半"的角色甩回地面的。已上绳后只允许
        # 继续爬 / 到顶，长时间无进展就 abort 交回 PathFSM。
        if self._dropped_layer():
            self.abort("起跳/扫绳掉层")
            return
        # C-372 / C-373：爬升中途被怪撞落绳秒级恢复（严格区分普通跳空 ~82px 与真上过绳 >=108px）
        _locked_ko = now < float(getattr(self, "_grab_lock_until", 0.0) or 0.0)
        _was_climbing = bool(
            (rise >= 108.0)
            or (bool(getattr(self, "_climbed_on_rope", False)) and rise >= 95.0 and el >= 1.0)
        )
        _r_ko = None
        if wp is not None and self.st.rope_world_x is not None:
            _wx_ko = self._wx(wp)
            if _wx_ko is not None:
                _r_ko = float(self.st.rope_world_x) - float(_wx_ko)
        if (not _locked_ko and _was_climbing and rise_now <= 15.0
                and int(getattr(self, "_knock_recover_n", 0) or 0) < 3
                and _r_ko is not None and abs(_r_ko) >= 32.0):
            self._hold_knock_off_n = int(getattr(self, "_hold_knock_off_n", 0) or 0) + 1
            if self._hold_knock_off_n >= 2:
                self._hold_knock_off_n = 0
                self._knock_recover_n = int(getattr(self, "_knock_recover_n", 0) or 0) + 1
                self._grab_retry = int(getattr(self, "_grab_retry", 0) or 0) + 1
                self._knock_events = getattr(self, "_knock_events", 0) + 1
                self._iframe_until = now + float(self.IFRAME_SEC)
                self._knock_at = float(now)
                self._knock_land_until = float(now) + 0.16
                self._clear_wx_history()
                try:
                    self.rc.drv.key_up("up")
                    self.rc.drv.key_up(self.rc.jump_key)
                except Exception:
                    pass
                self._up_pressed = False
                self._settle_done = False
                self.st.jump_done = False
                self._jump_screen_diff = None
                self._jump_world_resid = None
                if (22.0 <= abs(_r_ko) <= 48.0
                        and abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0):
                    _kdir = "right" if _r_ko > 0 else "left"
                    self._from_recede = True
                    self._last_direct_diag = True
                    self._scan_toward_rope = True
                    self._scan_prev_dir = _kdir
                    self._scan_world_resid = -_r_ko
                    self.log(f"[climb] 爬升中被怪撞落绳（rise={rise:.0f}→{rise_now:.0f}px，残差 {_r_ko:+.0f}px）"
                             f"→ 无敌帧朝 {_kdir} 直跳重抓")
                    self._goto("JUMP", now)
                else:
                    self.log(f"[climb] 爬升中被怪撞落绳（rise={rise:.0f}→{rise_now:.0f}px，残差 {_r_ko:+.0f}px）"
                             f"→ 无敌帧回 WALK 归位")
                    self._goto("WALK", now)
                return
        else:
            self._hold_knock_off_n = 0
        self._hold_last_wx = None if wp is None else self._wx(wp)
        if self._scan_allowed(rise, rise_now, el, now):
            # C-335：**抓空判定处就先看残差**。被怪撞飞到 60~144px 外时，
            # 旧流程还要先原地斜跳一次（再扫绳）才发现"离太远"，
            # 白白多一次甩飞。这里直接回 WALK 走近绳下重来。
            _live = None
            try:
                if wp is not None and self.st.rope_world_x is not None:
                    _e_live = self._eff_wx(wp)
                    if _e_live is not None:
                        _live = float(self.st.rope_world_x) - float(_e_live)
            except Exception:
                _live = None
            # 只在**已经抓空过至少一次**时才前置回退：首跳抓空仍先扫一次
            # （16px 量化下扫一次往往就抓住了）；被怪撞飞则是"第二次仍然很远"的形态。
            # 区间 45~90px 且**已经失败两次**才前置回退：
            #   · ≤45px：扫一次就能抓住，不值得走回去；
            #   · >90px：交给既有的"越扫越远 → abort"（c289 契约）；
            #   · 45~90px 且两次没进展 = 被撞飞/地形卡住，走回去比原地再跳划算。
            # C-352：**只要 >45px 就回 WALK**（被怪击退/硬跳甩飞都算），不再要求"失败两次"；
            # 只有 >90px 且从未抓空过的那种"越扫越远"仍交给既有 drift abort（保 c289 契约）。
            _r_now = int(getattr(self, "_grab_retry", 0) or 0)
            # C-352：**任何后续抓空**只要 >45px 就直接回 WALK（被怪击退的典型形态）。
            # 但"越扫越远"（比上一轮又远了 >90px）仍交给既有 drift abort，保持其语义。
            _prev_scan = getattr(self, "_scan_prev_resid", None)
            # C-367：_live 为 (rope_world_x - eff_wx)，而 _prev_scan 为 (wx - rope_world_x)，
            # 只有"同号且继续增大 >90px"才算越扫越远；反号被怪击退（如 +1→-156）应立即回 WALK。
            _live_signed = None if _live is None else -float(_live)
            _same_sign_grow = (_prev_scan is not None and _live_signed is not None
                               and (float(_prev_scan) * _live_signed) > 0.0)
            _grew_far = (_same_sign_grow
                         and _r_now >= 1
                         and abs(float(_live or 0.0)) > abs(float(_prev_scan)) + 90.0)
            # C-353：**首次抓空也算**，但只针对"被撞飞"这种**残差突然变大**的情形：
            # 与起跳/对齐时的残差相比超出 25px → 判定为被击退/甩飞 → 直接回 WALK 走近；
            # 若残差本来就有 45~90px（首跳没够着），仍先扫一次（保 c257/c292/climb_scan 契约）。
            _base_resid = None
            for _attr in ("_jump_world_resid", "_scan_world_resid", "_align_resid"):
                _v = getattr(self, _attr, None)
                if _v is not None:
                    _base_resid = abs(float(_v))
                    break
            _knocked = (_base_resid is not None
                        and abs(float(_live or 0.0)) - _base_resid > 25.0)
            if (_live is not None
                    and abs(float(_live)) > float(self.FAR_RESID_WALK_PX)
                    and (_r_now >= 1 or _knocked)
                    and not _grew_far):
                self._grab_retry = getattr(self, "_grab_retry", 0) + 1
                self.log(f"[climb] 抓空且离绳 {abs(float(_live)):.0f}px > "
                         f"{self.FAR_RESID_WALK_PX:.0f}px → 跳过原地斜跳/扫绳，直接回 WALK")
                self._release_all()
                self._up_pressed = False
                self._settle_done = False
                self._jump_screen_diff = None
                self._jump_world_resid = None
                self._align_wx_prev = None
                self._align_stable_n = 0
                self._align_fail = 0
                self._goto("WALK", now)
                return
            self._grab_retry = getattr(self, "_grab_retry", 0) + 1
            n = self._grab_retry
            # ---- C-208：扫绳残差优先用**视野** ----
            # 扫绳的全部依据就是"角色离绳还有多远、往哪边"。爬绳期的世界 x
            # 恰恰最不可信（scrolled 视口纵向滚动会把它连带打偏几百 px），
            # 而视野里那条绳是直接观测。`_run_c207.log` 21:29:16 的对照最刺眼：
            # 视野绳在角色右侧 +5px（几乎贴着），世界残差却报 +679px，
            # 于是"扫绳"一路往右，把角色带离真正要抓的那根绳。
            # 取舍：视野绳在近场（|dx| ≤ VIS_NEAR_PX）就用它算残差，
            # 否则才退回世界残差。
            resid = None
            resid_src = "world"
            if anchor is not None and _r is not None:
                try:
                    _vd = float(_r.x) - float(anchor[0])
                except Exception:
                    _vd = None
                if _vd is not None and abs(_vd) <= self.VIS_NEAR_PX:
                    resid = -float(_vd)          # 与"世界残差"统一符号：正 = 角色偏右
                    resid_src = "视野"
            if resid is None and wp is not None and self.st.rope_world_x is not None:
                # C-291：扫绳残差走中值平滑后的世界 x（抑制 16px 量化单帧跳变）
                _wxs = self._wx_smooth(wp[0])
                if _wxs is None:
                    _wxs = wp[0]
                resid = (float(_wxs) - float(getattr(self, "_world_bias", 0.0) or 0.0)
                         - float(self.st.rope_world_x))
            # C-205：上一次扫描后残差反而变大 → 方向判反了（世界 x 抖动 / 视角
            # 遮挡都会这样），这一次直接反向，避免"越扫越远"。
            # C-208：只有"同一个来源"的两次残差才可比 —— 视野残差与世界残差
            # 混着比会把"换了个尺子"误判成"越扫越远"。
            prev_resid = getattr(self, "_scan_prev_resid", None)
            if getattr(self, "_scan_prev_src", None) != resid_src:
                prev_resid = None
            # C-209：**只有同号**的两次残差才谈得上"越扫越远"。
            # 变号说明角色已经越过绳子（-75 → +164 就是典型），此时
            # `back` 已按新的 `resid` 指向绳子，再翻转就会朝反方向跑掉。
            flipped = (prev_resid is not None and resid is not None
                       and (float(prev_resid) * float(resid)) > 0.0
                       and abs(resid) > abs(prev_resid) + 8.0)
            _src = "" if resid_src == "world" else "/视野"
            # C-289：**越扫越远止损**。连续两轮扫绳后 |残差| 仍单调增大且已
            # 超过 90px，说明方向判断/地形把人往外带 —— 再扫只会耗光预算并
            # 把角色带离平台（实机 41→48 的 Δx 一路 -51→-138px）。提前 abort
            # 交回 PathFSM 重新规划（它知道当前真实平台，能换边/换绳）。
            if flipped and n >= 2 and abs(float(resid)) > 90.0:
                self.log(f"[climb] 扫绳连续增大（{prev_resid:+.0f}→{resid:+.0f}px"
                         f" > 90px 阈值）→ 提前止损，交回 PathFSM 重规划")
                self.abort(f"扫绳越扫越远（{prev_resid:+.0f}→{resid:+.0f}px）")
                return
            # C-257：**扫绳闭环 + 每轮必须换向**。
            # 旧实现按固定毫秒/固定像素预算单向扫，连按同一方向会累积初速，
            # 实际位移大于预算 → 越扫越偏（`_run_wolf_c256_climb.log`：残差
            # +31 → -114 → -139，三次全往同一边扫走）。
            _v = max(60.0, self._walk_speed())
            _gain = max(0.4, min(2.5, float(getattr(self, "_scan_gain", 1.0) or 1.0)))
            # C-290：残差 >=12px 就**朝绳单向走**。旧阈值 40px 让 12~40px 的偏差
            # 退化成 `n % 2` 奇偶盲扫 —— 明明知道绳在哪一边，却要往另一边"碰运气"，
            # 实机 `grind_20261207_134033.log` 的爬绳失败率就是这么来的。
            _toward_side = None
            if resid is not None and abs(float(resid)) >= 12.0:
                _toward_side = "right" if float(resid) < 0 else "left"
            _pd = getattr(self, "_scan_prev_dir", None)
            _slo, _shi = self._plat_bounds(wp)
            _retreat_wide = False
            if _toward_side is not None:
                back = _toward_side
                # 目标位移 = 残差 + 一点余量（越过绳轴），受 scan_max_px 约束
                want = min(float(self.cfg.scan_max_px), abs(float(resid)) + 10.0)
                mode = f"朝绳（残差 {resid:+.0f}px{_src}）"
            else:
                back = "right" if (n % 2 == 1) else "left"
                # C-372：小残差首次交替退开时优先朝空间充裕的一侧退足斜跳起跳距
                if _pd not in ("left", "right") and _slo is not None and _shi is not None and wp is not None:
                    _wxs_w = self._wx_smooth(wp[0])
                    if _wxs_w is None:
                        _wxs_w = float(wp[0])
                    _room_r = float(_shi) - float(_wxs_w)
                    _room_l = float(_wxs_w) - float(_slo)
                    if _room_l < 45.0 and _room_r >= 55.0:
                        back = "right"
                    elif _room_r < 45.0 and _room_l >= 55.0:
                        back = "left"
                _room_ret = None
                if _slo is not None and _shi is not None and wp is not None:
                    _wxs_r = self._wx_smooth(wp[0])
                    if _wxs_r is None:
                        _wxs_r = float(wp[0])
                    _room_ret = (float(_shi) - float(_wxs_r)) if back == "right" else (float(_wxs_r) - float(_slo))
                if (abs(float(getattr(self, "_off_edge_dx", 0.0) or 0.0)) <= 15.0
                        and (_room_ret is None or _room_ret >= 65.0)):
                    _retreat_wide = True
                    _want_off = max(34.0, float(getattr(self.cfg, "parabola_offset_px", 28.0) or 28.0) + 6.0)
                else:
                    _want_off = max(30.0, float(getattr(self.cfg, "parabola_offset_px", 28.0) or 28.0) + 4.0)
                want = min(float(self.cfg.scan_max_px), _want_off)
                mode = f"交替微扫（残差 {'?' if resid is None else f'{resid:+.0f}px{_src}'}）"
            # 闭环：按实测增益修正目标位移 → hold（scan_step_sec 带拟人微抖动且 >= 基准下限）
            want = max(12.0, want / _gain)
            if _retreat_wide:
                hold = max(self._eff_scan_step_sec(), min(self.RETREAT_HOLD_MAX, (want + 6.0) / _v))
            else:
                hold = max(self._eff_scan_step_sec(), min(self.SCAN_HOLD_MAX, want / _v))
            if _toward_side is None and _pd in ("left", "right") and back == _pd:
                back = "left" if _pd == "right" else "right"
                mode += f"［强制换向，上次 {_pd}］"
            if (flipped and prev_resid is not None and resid is not None
                    and abs(resid) >= 12.0):
                back = "left" if back == "right" else "right"
                mode += f"［上次 {prev_resid:+.0f}→{resid:+.0f} 越扫越远→反向］"
            elif flipped and prev_resid is not None and resid is not None:
                mode += f"［上次 {prev_resid:+.0f}→{resid:+.0f} 已换向，按当前残差走向］"
            # C-292：**距台沿 <20px 禁止朝台外扫绳**。抓空扫绳是在地面横移，
            # 朝台外扫一步就是掉层（实机 `抓空 → 扫绳 → 掉层复核` 连着出现）。
            if _slo is not None and _shi is not None:
                _wxs_e = self._wx_smooth(wp[0])
                if _wxs_e is None:
                    _wxs_e = float(wp[0])
                _wxs_e = float(_wxs_e)
                if back == "right" and (_shi - _wxs_e) < self.SCAN_EDGE_KEEP_PX:
                    back = "left"
                    mode += (f"［右侧距台沿 {_shi - _wxs_e:.0f}px < "
                             f"{self.SCAN_EDGE_KEEP_PX:.0f}px→改向左，防掉层］")
                elif back == "left" and (_wxs_e - _slo) < self.SCAN_EDGE_KEEP_PX:
                    back = "right"
                    mode += (f"［左侧距台沿 {_wxs_e - _slo:.0f}px < "
                             f"{self.SCAN_EDGE_KEEP_PX:.0f}px→改向右，防掉层］")
            # C-371 / C-373：最佳斜跳起跳区 [22, 46]px 直接跳过地面走近，保留助跑距并直接斜跳
            if (_toward_side is not None and not flipped and back == _toward_side
                    and 22.0 <= abs(float(resid)) <= 46.0
                    and abs(float(getattr(self, "_off_edge_dx", 0.0))) <= 15.0
                    and not (bool(getattr(self, "_last_direct_diag", False))
                             and (str(getattr(self, "_scan_prev_dir", "") or "") == back
                                  or (prev_resid is not None
                                      and (float(prev_resid) * float(resid)) > 0.0)))):
                self._from_recede = True
                self._last_direct_diag = True
                self._scan_prev_resid = resid
                self._scan_prev_src = resid_src
                self._scan_prev_dir = back
                self._scan_toward_rope = True
                self._scan_world_resid = resid
                try:
                    self.rc.drv.key_up("up")
                    self.rc.drv.key_up(self.rc.jump_key)
                except Exception:
                    pass
                self._up_pressed = False
                self._settle_done = False
                self.st.jump_done = False
                self._jump_screen_diff = None
                self._jump_world_resid = None
                self._align_fail = 0
                self.log(f"[climb] 抓空但已处斜跳黄金距（残差 {resid:+.0f}px{_src}）"
                         f"→ 跳过地面挪步，直接朝 {back} 斜跳重抓")
                self._goto("JUMP", now)
                return
            self._last_direct_diag = False
            self._scan_prev_resid = resid
            self._scan_prev_src = resid_src
            self._scan_prev_dir = back
            # C-289：记录本轮扫绳的**语义**（不是只看方向）。
            # `_scan_toward_rope=True` = 因为残差大而"朝绳单向走近"；
            # False = 小残差交替微扫（或翻转后反向），这时才允许
            # `_tick_jump` 用"反向抛物线横穿绳轴"的老策略。
            # C-290：门槛 40→12px，和上面的方向决策保持同一口径。
            _toward_side = None
            if resid is not None and abs(float(resid)) >= 12.0:
                _toward_side = "right" if float(resid) < 0 else "left"
            self._scan_toward_rope = bool(_toward_side is not None
                                          and back == _toward_side)
            self._scan_world_resid = resid
            # 闭环测量：记下起点世界 x 与本轮期望位移（带符号）
            try:
                _w0 = self._eff_wx(wp)
            except Exception:
                _w0 = None
            self._scan_start_wx = _w0
            self._scan_expect_px = want * (1.0 if back == "right" else -1.0)
            self._scan_gain_used = _gain
            self.log(f"[climb] 抓空（{el:.1f}s 仅上升 {rise:.0f}px）→ 扫绳 #{n} "
                     f"{mode} 往{back} {hold * 1000:.0f}ms"
                     f"（目标 {want:.0f}px，增益 {_gain:.2f}）后重抓")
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
        _locked = now < float(getattr(self, "_grab_lock_until", 0.0))
        if (el > 1.6 and not _locked and rise_now < float(self.cfg.grab_rise_min)
                and getattr(self, "_grab_retry", 0) >= int(self.cfg.grab_retry)):
            self.abort(f"扫绳 {getattr(self, '_grab_retry', 0)} 次仍未抓住"
                       f"（本段最高上升 {rise:.0f}px）")
            return

        # ---- C-292：world_y 独立停滞计时（不被 last_progress 续命）----
        # 必须放在"60% 停滞认到顶"之前：那条分支在 `rope_above=None` 时每帧都会
        # `last_progress = now`，把停滞计时一直续命 —— 实机就是靠这个干等到
        # 24s 总超时的（`HOLD t=17s rise=352px 76% < 80%`，wy 17~18s 不动）。
        _wy_stag = 0.0
        try:
            _wy_v = float(wp[1])
        except (TypeError, ValueError, IndexError):
            _wy_v = None
        if _wy_v is not None:
            _wy_ref = getattr(self, "_hold_wy_ref", None)
            if _wy_ref is None or abs(_wy_v - float(_wy_ref)) > self.HOLD_STAG_WY_PX:
                self._hold_wy_ref = _wy_v
                self._hold_wy_since = now
            _wy_stag = now - float(getattr(self, "_hold_wy_since", now))
        # 锚点 y 也要一起停住（能拿到时才要求）：锚点还在动 = 人确实在上升，
        # 只是 world_y 被 scrolled 视口粘住了，这时别急着收尾。
        _ay_stag = _wy_stag
        if anchor is not None:
            try:
                _ay_v = float(anchor[1])
            except (TypeError, ValueError, IndexError):
                _ay_v = None
            if _ay_v is not None:
                _ay_ref = getattr(self, "_hold_ay_ref", None)
                if _ay_ref is None or abs(_ay_v - float(_ay_ref)) > 2.0:
                    self._hold_ay_ref = _ay_v
                    self._hold_ay_since = now
                _ay_stag = now - float(getattr(self, "_hold_ay_since", now))
        if _wy_stag >= self.HOLD_STAG_SEC and _ay_stag >= self.HOLD_STAG_SEC:
            _known_span = bool(span and float(span) > 40.0)
            _frac_txt = f"{rise / float(span):.0%}" if _known_span else "?"
            if _known_span and rise >= float(span) * self.HOLD_STAG_TOP_FRAC:
                self.log(f"[climb] 爬升停滞 {_wy_stag:.1f}s（rise={rise:.0f}px ≈ 绳长 "
                         f"{float(span):.0f} 的 {_frac_txt}，wy 与锚点都不动）"
                         f"→ 切 TOP_HOLD 核对是否已站上平台")
                self._goto("TOP_HOLD", now)
                return
            if ((not _known_span and rise < self.HOLD_STAG_NO_SPAN_RISE)
                    or (_known_span
                        and rise < float(span) * self.HOLD_STAG_TOP_FRAC)):
                self.abort(f"爬升长期停滞（wy 连续 {_wy_stag:.1f}s 未变，"
                           f"rise={rise:.0f}px≈绳长 {_frac_txt}，不干等总超时）")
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
        elif (span and span > 40.0 and rise >= span * 0.60
              and rise_now >= max(45.0, float(self.cfg.grab_rise_min))):
            # C-202 兜底：已经爬过绳长的 60%，但最后那 25% 卡住了（绳数据比游戏
            # 里的实际绳短 / 定位在最后一格量化不动）。此时停滞 1.3s 就认到顶，
            # 交给 TOP_HOLD 继续按住 ↑ 踏上平台。60% 这个门槛专门防止老 bug
            # 重演（只爬 56/194=29% 就被判到顶）。
            if (now - self.st.last_progress) >= self.cfg.stall_sec:
                # C-231：**`world_y` 冻结 ≠ 到顶**。小地图纵向匹配在 scrolled 视口里
                # 会整段不动（真机爬到 60~85% 就"停住"），此时头顶明明还有绳。
                # 只要 `rope_above=True` 就继续按住 ↑ 爬，别切 TOP_HOLD。
                _vis_top = self._rope_above(now, self._expect_rope_screen_x(anchor, wp))
                if _vis_top is True:
                    self.st.last_progress = now
                    self.log(f"[climb] 停滞 {rise:.0f}px/{span:.0f}px 但绳仍在头顶"
                             f"（rope_above=True，疑似 world_y 冻结）→ 继续按住 ↑ 爬升")
                    return
                # C-291：**`rope_above=None` 时 60% 不够**。跳跃本身就让 rise 抬到
                # ~80px：短绳（130px）跳到顶点就"刚好 62%"，旧逻辑据此切 TOP_HOLD，
                # 于是人在地面被按住 ↑ 罚站 4s（实机 `grind_20261207_142749.log`
                # `HOLD t=0s rise=29px` 之后就误判）。没拿到视觉绳列时，至少要到
                # 绳长的 80% 才允许按"停滞"认到顶。
                if _vis_top is None and rise < span * 0.80:
                    if abs(rise - float(getattr(self, "_stall60_rise", -999.0))) > 8.0:
                        self._stall60_rise = rise
                        self.log(f"[climb] 停滞在 {rise:.0f}px（{rise / span:.0%} < 80%）"
                                 f"且 rope_above=None（无视觉绳列）→ 不认到顶，继续按住 ↑")
                    self.st.last_progress = now       # 别每帧重复判定
                    return
                self.log(f"[climb] 爬到顶（停滞在 {rise:.0f}px ≈ 绳长 {span:.0f} 的 "
                         f"{rise / span:.0%}，rope_above={_vis_top}）→ TOP_HOLD")
                self._goto("TOP_HOLD", now)
                return
        # C-232：**冻结/停滞止损**。`world_y` 在 scrolled 视口会整段不动，旧逻辑只能
        # 等满 24s 总超时（每段白耗 20s+）。这里用**屏幕锚点 y** 做第二判据：
        # 锚点 y 也停住 = 人真的没在动。
        try:
            _ay = None if anchor is None else float(anchor[1])
        except (TypeError, ValueError, IndexError):
            _ay = None
        if _ay is not None:
            _prev_ay = getattr(self, "_anchor_y_prev", None)
            _ay_since = float(getattr(self, "_anchor_y_since", 0.0))
            if _prev_ay is None or abs(_ay - float(_prev_ay)) > 1.0 or _ay_since <= 0.0:
                self._anchor_y_since = now
                self._anchor_y_prev = _ay
            elif now - _ay_since >= 2.5:
                # 锚点 2.5s 没动 + world_y 3.5s 没新高 + 已上绳
                if (el > 3.5 and rise >= 50.0
                        and (now - self.st.last_progress) >= 3.5):
                    _vis_chk = self._rope_above(now, self._expect_rope_screen_x(anchor, wp))
                    if _vis_chk is False:
                        if rise >= 120.0:
                            self.log(f"[climb] 冻结停滞（rise={rise:.0f}px，锚点 2.5s 未动）"
                                     f"→ 尝试 TOP_HOLD 核对是否已到顶")
                            self._goto("TOP_HOLD", now)
                            return
                        self.abort(f"爬升长期停滞（rise={rise:.0f}px，锚点/world_y 双冻结）")
                        return
        # 绳是否已从头顶消失（物理到顶）。C-201：只在**不知道绳顶世界坐标**时
        # 才用它兜底 —— 角色贴边时目标绳常在屏幕外，`_rope_above_head` 会一直
        # 返回 False，旧逻辑爬到 30px 就误判"到顶"并松手（正是"爬绳中途误判到顶"）。
        if (self.st.top_y is None and el > self.cfg.warmup and el > 1.0
                and int(el * 10) % 4 == 0):
            vis = self._rope_above(now, self._expect_rope_screen_x(anchor, wp))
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
                    self._dir_released_at = float(now)
                except Exception:
                    pass
        if el >= hold + 0.25:
            self._release_all(now)
            self._recede_released = False
            self._align_fail = 0
            self._recede_done_at = now          # C-227：扫绳收尾时刻（停稳窗起点）
            # C-332：**延迟采样** —— 落地滑行 + 5Hz 小地图刷新要 180~240ms，
            # 立刻采样会把上一跳的滞后位移算成本次移动（"往右走测出左移"的根因）。
            self._scan_measure_at = now + self._scan_measure_delay_sec()
            self.log(f"[climb] 扫绳收尾 → 等 "
                     f"{(self._scan_measure_at - now) * 1000:.0f}ms 再采样位移")
            self._goto(self._next_after_recede(now), now)

    def _recede_measure_gain(self, now: float) -> None:
        """C-257：扫绳闭环测量 —— 实测位移 / 期望位移 → 修正 `_scan_gain`。

        `gain = 实测/期望`，用 EMA(0.5) 平滑并夹在 [0.4, 2.5]。
        增益 > 1 表示"按同样毫秒走得更远"（初速累积/加速），下一轮就自动缩短；
        增益 < 1 表示"没走到"（被人/地形挡住），下一轮就加长。
        只在期望位移 ≥12px 且实测可信时更新，避免噪声污染。
        """
        try:
            exp = float(getattr(self, "_scan_expect_px", 0.0) or 0.0)
            start = getattr(self, "_scan_start_wx", None)
            if start is None or abs(exp) < 12.0:
                return
            wp = self._world()
            if wp is None:
                return
            cur = self._eff_wx(wp)
            if cur is None:
                return
            # C-293：**单帧 >32px 量化跳变 → 用中值平滑位置**。扫绳位移本身只有
            # 30~50px，小地图一抖就是整格（16px）甚至两格，单帧毛刺能把
            # 实测位移算成 0 或反向 → `_scan_gain` 被异常压低 → 下一轮越扫越短。
            _prev_gw = getattr(self, "_scan_gain_prev_wx", None)
            if _prev_gw is not None and abs(float(cur) - float(_prev_gw)) > 32.0:
                _sm = self._wx_smooth()
                if _sm is not None:
                    cur = float(_sm)
            self._scan_gain_prev_wx = float(cur)
            actual = float(cur) - float(start)
            if abs(actual) < 3.0:               # 几乎没动：观测不可信，不改增益
                return
            ratio = actual / exp
            # C-332：**反号或超界 → 本次测量不可信，不放大增益**。
            # 旧实现把反号当作 2.5×（下轮大幅缩短），遇到"往右走测出左移"就会
            # 让增益在 0.4↔2.5 之间来回震荡，越扫越乱。
            if ratio <= 0.0 or abs(float(actual)) > abs(float(exp)) * float(self.SCAN_UNRELIABLE_RATIO):
                self._scan_sign_flips = int(getattr(self, "_scan_sign_flips", 0) or 0) + 1
                self.log(f"[climb] 扫绳闭环：期望 {exp:+.0f}px / 实测 {actual:+.0f}px → "
                         f"反号或超界，本次不采信（连续 {self._scan_sign_flips} 次）")
                if self._scan_sign_flips >= 2:
                    self._scan_sign_flips = 0
                    self._scan_gain = 1.0
                    self.log("[climb] 扫绳闭环连续 2 次异常 → 增益重置为 1.00")
                return
            self._scan_sign_flips = 0
            ratio = max(0.4, min(2.5, ratio))
            old = float(getattr(self, "_scan_gain", 1.0) or 1.0)
            new = max(0.4, min(2.5, 0.5 * old + 0.5 * ratio))
            self._scan_gain = new
            self.log(f"[climb] 扫绳闭环：期望 {exp:+.0f}px / 实测 {actual:+.0f}px "
                     f"→ 增益 {old:.2f}→{new:.2f}")
        except Exception:
            pass

    def _next_after_recede(self, now: Optional[float] = None) -> str:
        """扫绳后去哪：**跳过 WALK/ALIGN 直接重抓**。

        扫绳的整个前提就是"世界 x 此刻不可信"（跳起时小地图偏移会跳 5 格）。
        再跑一遍 WALK/ALIGN 只会拿这个错的 x 把角色拉回错的位置，白扫一次。
        所以扫过的位置就是新的起抓点，直接重新起跳；跳跃标志要全清，
        否则会以为"已经按过 UP / 已经跳过"而空转。
        """
        # C-332：**离绳太远就不要再原地跳**（越跳越远）。实测抓空后残差常被甩到
        # 60~150px，原地斜跳只会把角色带得更偏；这里直接回 WALK 重新走到绳下。
        _now = float(now if now is not None else time.perf_counter())
        try:
            _wp = self._world()
            _e = self._eff_wx(_wp) if _wp is not None else None
            _far = (None if (_e is None or self.st.rope_world_x is None)
                    else abs(float(self.st.rope_world_x) - float(_e)))
        except Exception:
            _far = None
        # C-332：只有「离绳很远 **且** 这轮扫绳没把距离拉近」才回 WALK。
        # 否则正常扫绳（本来就要从 60~100px 外靠近）会被误判成"越扫越远"。
        _prev_far = getattr(self, "_scan_world_resid", None)
        # "越扫越远"的判据：本轮残差比上一轮**明显更大**（+3px 容差）；
        # 静态世界/正常靠近都算"没变差"，继续原地重抓。
        _worse = (_prev_far is not None
                  and abs(float(_far or 0.0)) > abs(float(_prev_far)) + 3.0)
        if (_far is not None
                and int(getattr(self, "_grab_retry", 0) or 0) > 0
                and ((float(_far) > float(self.FAR_RESID_WALK_PX) and _worse)
                     or float(_far) > 65.0)):
            self.log(f"[climb] 抓空后离绳 {float(_far):.0f}px > "
                     f"{self.FAR_RESID_WALK_PX:.0f}px"
                     f"{' 且本轮没靠近' if _worse else '（过远）'}"
                     f"（上轮 {abs(float(_prev_far or 0.0)):.0f}px）→ 放弃原地再跳，回 WALK 走近")
            self._settle_done = False
            self._up_pressed = False
            self._jump_screen_diff = None
            self._jump_world_resid = None
            self._align_wx_prev = None
            self._align_stable_n = 0
            self._align_fail = 0
            return "WALK"
        if getattr(self, "_grab_retry", 0) > 0:
            self._settle_done = False
            self._up_pressed = False
            # C-334：**真重试**前的静默停顿 350~650ms（纯拟人，不改起跳物理）
            try:
                if int(getattr(self, "_grab_retry", 0) or 0) > 0:
                    _pause = self._eff_retry_pause()
                    self._jump_at = max(float(getattr(self, "_jump_at", 0.0) or 0.0),
                                        float(now) + _pause)
                    self._retry_pause_until = float(now) + _pause
            except Exception:
                pass
            # C-216：必须复位**状态机里的** jump_done（旧代码写的是 self._jump_done，
            # 而真正拦路的是 `st.jump_done`）——之前扫绳重抓时它一直是 True，
            # 于是"按跳"分支整段被跳过，角色只按住 ↑ 不跳，rise 恒为 0px。
            self.st.jump_done = False
            self._micro_key = None
            self._pre_adj = 0
            self._up_at = 0.0
            # 每次重抓都要把斜跳/跑跳的残留状态清干净，保证能完整走
            # prehold → 按跳 → 空中保持 → HOLD
            self._pending_air_key = None
            self._air_key = None
            self._air_release_at = 0.0
            self._jump_release_at = 0.0
            self._jump_released = False
            self._runup_jump = False
            self._grab_lock_until = 0.0
            self._jump_at = 0.0
            # C-221：清空**首次 ALIGN 的对准快照** —— 否则重抓时 `_aligned_here`
            # 仍用旧值，把"该修正"误判成"已对准"，连续原地空跳（真机 1→5）。
            self._jump_screen_diff = None
            self._jump_world_resid = None
            self._wv_gap_logged = False
            self._settle_started_at = 0.0
            self._aligned_here = False
            self._from_recede = True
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
            # C-310：首段按住时长以 `top_hold_sec` 为基准做 ±15% 截断正态微抖动（安全下限 ≥0.85s）
            self._th_need = self._eff_top_hold_sec()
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
        # C-290：scrolled 视口里"一直按住 ↑ 但世界 y 不动、头顶也没绳"= 已经在平台上
        # （或根本没挂上）。再空按满 3.83s 只是僵直，1.2s 不动就提前核对平台。
        if wp is not None:
            _same_y = getattr(self, "_th_same_y", None)
            if _same_y is None or abs(float(wp[1]) - float(_same_y)) > 3.0:
                self._th_same_y = float(wp[1])
                self._th_same_at = now
            elif now - float(getattr(self, "_th_same_at", now) or now) >= 1.2:
                if self._rope_above(now, None) is False:
                    self.rc.drv.key_up("up")
                    self.log(f"[climb] TOP_HOLD 按住 ↑ 但 y 已 "
                             f"{now - self._th_same_at:.1f}s 不动（wy={float(wp[1]):.0f}，"
                             f"rope_above=False）→ 提前 VERIFY")
                    self._goto("VERIFY", now)
                    return
        pid_now = None
        if wp is not None:
            try:
                pid_now = self.rc.platform_of(wp)
            except Exception:
                pid_now = None
        in_band, fwy_top, dy_top = self._in_top_signed_band(wp, pid_now)
        stable = (self._th_stable_at is not None and now - self._th_stable_at >= 0.30)
        if in_band and el >= min(0.45, self._th_need) and (stable or el >= self._th_need):
            self.rc.drv.key_up("up")
            self.log(
                f"[climb] TOP_HOLD {el:.2f}s 有符号区间到位（平台 #{pid_now}，"
                f"feet_wy={fwy_top:.0f} ∈ [{dy_top - self.TOP_SIGNED_ABOVE_PX:.0f},"
                f"{dy_top + self.TOP_SIGNED_BELOW_PX:.0f}]）→ VERIFY"
            )
            self._goto("VERIFY", now)
            return
        if el >= self._th_need:
            moved = self._platform_is_top(pid_now, wp)
            if moved and stable:
                self.rc.drv.key_up("up")
                self.log(f"[climb] TOP_HOLD {el:.2f}s 到位（平台 #{pid_now}，y 稳定）→ VERIFY")
                self._goto("VERIFY", now)
                return
            if self._th_ext < 3:
                self._th_ext += 1
                extra = self.cz(0.3, 0.6, 0.3, 0.2)      # C-231：hi 0.7 → 0.6（原上下界写反）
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
            # C-233：**日志说"按住 step_dir 0.22s"就必须真的按**。原来 stage 0 只
            # `_release_all()` 就跳 stage 1，角色仍吸附在梯/绳边缘，静置检查自然判
            # "没站上平台"，白耗一次补跳。
            _sd = getattr(self.st, "step_dir", None) or "right"
            self._release_all()
            # C-290：轻踏 0.22 → 0.12s（爬绳后没必要走满 0.22，窄台上还容易踏空）
            # C-291：时长由 VERIFY 按"距台沿余量"预先算好（贴沿 0.05s / 太贴沿 0）
            _step_sec = float(getattr(self, "_so_step_sec", self.STEP_OFF_SEC))
            self._so_step_until = now + _step_sec
            if _step_sec <= 0.0:
                # 已经在台沿上：横向键只会踩空，直接进静置观察
                self._so_dir = None
                self._so_stage = 1
                self._so_at = now
                return
            try:
                drv.key_down(_sd)
                self._so_dir = _sd
            except Exception:
                self._so_dir = None
            self._so_stage = 0.5
            self._so_at = now
            self._so_ok_frames = 0
            return
        if self._so_stage == 0.5:
            # 轻踏阶段：到期松键 → 进静置观察
            if now < float(getattr(self, "_so_step_until", now)):
                return
            _sd = getattr(self, "_so_dir", None)
            if _sd:
                try:
                    drv.key_up(_sd)
                except Exception:
                    pass
            self._so_dir = None
            self._so_stage = 1
            self._so_at = now
            return
        if self._so_stage == 1:
            # C-290：静置观察窗 0.45 → 0.25s；并允许"连续 2 帧已判到更高平台"
            # 提前收工 —— 爬完绳后那半秒机械僵直在连跳链上很显眼。
            wp = self._world()
            pid_now = self.rc.platform_of(wp) if (wp and hasattr(self.rc, "platform_of")) else None
            ok = self._platform_is_top(pid_now, wp)
            if ok:
                self._so_ok_frames = int(getattr(self, "_so_ok_frames", 0) or 0) + 1
                if self._so_ok_frames >= 2:
                    self.log(f"[climb] 连续 2 帧已在平台 #{pid_now}（"
                             f"{now - self._so_at:.2f}s）→ 提前结束观察")
                    self._finish_step(ok=True)
                    return
            else:
                self._so_ok_frames = 0
            if now - self._so_at < 0.25:
                return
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
        ok = self._platform_is_top(pid_now, wp)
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
        # 成功判据：**平台 id 变高 / 命中有符号目标平台**（含 start_platform 缺失兜底）
        moved_up = self._platform_is_top(pid, wp)
        self.ok = bool(moved_up)
        if moved_up:
            # 站在绳上时横向键无效 → 必须先踏出
            # C-290：① 写 `st.step_dir`（旧代码写的是 `self.step_dir`，数据类字段
            #        永远是默认 right → 一直在向右盲走）；② 方向朝平台内侧/下一条边。
            self.st.step_dir = self._step_off_dir(wp)
            # C-291：**踏出前量台沿余量**。刚爬到顶时人往往就在台沿上，
            # 按着 step_dir 走 0.12s 直接踩空（然后小地图丢帧 → 掉层复核）。
            # 余量 <25px → 只轻踏 0.05s；<8px → 不踏，直接静置核对。
            self._so_step_sec = self.STEP_OFF_SEC
            _room = None
            try:
                _node = (getattr(getattr(self.rc, "graph", None), "nodes", None) or {}).get(pid)
                if _node is not None:
                    _wx_now = float(wp[0])
                    _sd = str(self.st.step_dir)
                    _room = ((float(_node.x_max) - _wx_now) if _sd == "right"
                             else (_wx_now - float(_node.x_min)))
                    if _room < self.STEP_OFF_SKIP_PX:
                        self._so_step_sec = 0.0
                    elif _room < self.STEP_OFF_EDGE_PX:
                        self._so_step_sec = self.STEP_OFF_EDGE_TAP_SEC
            except (TypeError, ValueError, AttributeError):
                _room = None
            self.log(f"[climb] 到平台后踏出：按住 {self.st.step_dir} "
                     f"{self._so_step_sec:.2f}s"
                     + ("" if _room is None else
                        f"（距台沿 {float(_room):.0f}px"
                        + ("，太贴沿 → 跳过踏出" if self._so_step_sec <= 0.0
                           else ("，贴沿 → 轻踏" if self._so_step_sec < self.STEP_OFF_SEC
                                 else ""))
                        + "）"))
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
