"""path_fsm.py - 非阻塞跨层路径状态机（P0：彻底消灭 PathExecutor 里的阻塞 sleep）

设计目标（对齐 ARCHITECTURE.md §3）：
  - **任何 tick 都不 sleep**：所有等待都用"时间戳 + 目标时间"表达；
  - 走位/跳跃/爬绳都是子状态，爬绳直接复用非阻塞的 `ClimbSession`；
  - 由 `ControlWorker` 以 30~60Hz 统一驱动，与打怪主循环同一个节拍。

状态机：
    IDLE
      → PLAN        （用 graph.find_path 规划下一条边）
      → WALK        （走向边的触发点/起跳点，差量按键 + 时间戳）
      → CLIMB       （委托 ClimbSession，逐 tick 推进）
      → JUMP        （时间戳序列：方向 → 跳 → 空中保持 → 松手）
      → VERIFY      （核对平台 id / 地图是否切换）
      → 下一条边 / DONE / FAIL（重规划）

对外接口：
    fsm = PathFSM(graph, climber, world_fn, log=..., run_log=..., map_probe=...)
    fsm.start(target_pid)
    while ...:
        fsm.tick(now)        # 永不阻塞
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.jump_model import PHYS, evaluate_jump_feasibility, reach_test


@dataclass
class PathStats:
    ticks: int = 0
    max_tick_ms: float = 0.0
    edges_done: int = 0
    replans: int = 0
    failures: Dict[str, int] = field(default_factory=dict)
    # C-198：走"带当前 X 的位置寻路"成功规划的跳数
    position_plans: int = 0
    # C-198：WALK 平台偏离（掉台/误登箱子）→ 秒级重规划的次数
    walk_deviations: int = 0
    # C-198：WALK 停滞分级脱困触发次数（第一次只松键短停，第二次才小跳）
    stall_recoveries: int = 0
    # C-198：JUMP/VERIFY 在错误平台上稳定站稳 → 提前判失败（不等 1.2s）
    early_fails: int = 0
    # C-198：落点与 `PlatformEdge.landing_x` 偏差超限的次数（仅诊断）
    landing_devs: int = 0
    # C-207：寻路耗时（控制环 40Hz，预算 25ms/次）
    plan_calls: int = 0
    plan_slow: int = 0
    plan_ms_total: float = 0.0
    # C-207：起跳未触发 → 重按次数
    jump_retries: int = 0
    # C-364：起跳前动作可行性延迟 + WALK 走廊微修次数
    feasibility_delays: int = 0
    corridor_fixes: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0


class PathFSM:
    # 走位
    WALK_TOL = 8.0
    WALK_STEP_MAX = 0.30          # 脉冲微调时的单次按住上限（远距离不用它）
    # ---------------- C-334：长走位连续按住（消灭 305ms 固定截止点与 24 拍抽搐） ----------------
    WALK_PULSE_GATE_PX = 70.0      # 离目标 > 这个距离 → 连续按住，不做脉冲
    WALK_HOLD_LONG = (0.90, 1.50)  # 连续按住的分段长度（到点只"续期"，不抬键）
    WALK_MAX_CONTINUOUS = 2.60     # 连续按住的硬上限（超过就自然松一下手）
    WALK_PULSE_HOLD = (0.06, 0.13)  # 近目标脉冲：每次独立采样
    WALK_PULSE_GAP = (0.07, 0.16)   # 近目标脉冲：下一拍从**松键后**重新计时
    WALK_STEP_MIN = 0.05
    # 起跳点距出发平台边缘至少留这么多（C-205c）。真机 `logs/_run_c205d.log`
    # 15:15:51：`#5`（x∈[-475,359]）给的 takeoff_x=334 距右沿只剩 25px，而
    # WALK 到点后还有 ~45px 惯性 → 角色冲出边缘掉进 #5/#4 之间 17px 的缝，
    # 落回 #1，然后整段循环重来。夹到边界内 50px 后跳距 67px 仍可达 #4。
    WALK_EDGE_MARGIN = 50.0
    WALK_STALL_SEC = 1.1          # 走位停滞判定
    WALK_TIMEOUT = 12.0           # 单段走位超时
    WALK_NO_COORD_SEC = 2.5       # C-226：拿不到世界坐标多久就止损
    EDGE_TIMEOUT = 32.0           # C-233：单条边总耗时兜底（WALK/JUMP/VERIFY 相位）
    # ---- C-198：WALK 平台偏离 / 分级脱困 ----
    WALK_OFF_SEC = 0.35           # 当前平台连续偏离这么久（≈14 帧）→ 重规划
                              # C-209：0.18s 在斜坡/起伏平台（101000000 #1/#2/#3）会被
                              # obs_lag + 16px Y 量化误判成"掉层"，20 秒内震荡重规划 4 次；
                              # 真掉层的层距 ≥64px，0.35s 完全够区分。
    WALK_RECOVER_PAUSE = 0.12     # 停滞第 1 级：松键短停，让角色重新贴回平台
    WALK_RECOVER_BACK = 0.12      # 第 1 级后半段：反向轻退一小步重对齐
    WALK_RECOVER_JUMP = 0.18      # 连续停滞第 2 次才允许"方向 + 小跳"脱困
    WALK_DROP_PAST_PX = 8.0      # C-223：14 → 8（越界后额外惯性会冲过紧贴边缘的下层：41→38）      # WALK_*_DROP：目标点越过边缘这么多，走出边缘自然下落
    MAX_WALK_DEVIATIONS = 5       # 连续偏离这么多次仍起不了步 → 才记边失败（防无限重规划）
    # ---- C-207：平台辨识抖动 / 观测滞后 ----
    # 真机 `logs/_run_c205g.log`：`#1↔#2`、`#5↔#11` 之间每 1~2 秒就一次
    # `WALK 偏离原平台 → 立即重规划`。它们的 foothold 端点只差 dx≤9/dy≤49px
    # （同一段走廊的接缝），小地图 16px 量化足以让平台 id 反复切换。
    WALK_OBS_LAG = 0.115          # SKILL obs_lag_sec：走位"到位"要按真实位置预判
    WALK_SPEED = 125.0            # 基准移速（config.movement_speed_percent=100）
    VERIFY_SIBLING_DY = 26.0      # 落点与期望平台表面差 ≤ 此值 → 视为同一平台
    # ---- C-208：爬升类边的"落点辨识"容差 ----
    # 真机 `_run_c207.log` 21:29:31：计划 `#11→#21 JUMP_CLIMB_ROPE_UP`，但那条绳的
    # 绳顶（world y=-971）其实在 #25（y=-930）之上、#21（y=-772）之下 —— 爬到顶
    # 必然站上 #25。拓扑把 to_id 记成同一绳道里更矮的 #21，于是判"落点不符 → 边
    # 失败 → 重规划"，白扔一条已经成功的爬升。
    # 判据（三条同时成立）：同一 x 走廊（区间重叠 ≥ `CLIMB_ALT_OVERLAP`）、
    # 落点在期望的**上方**（爬升落低才是真失败）、高差 ≤ `CLIMB_ALT_DY`。
    CLIMB_ALT_DY = 170.0
    CLIMB_ALT_OVERLAP = 60.0
    CLIMB_ALT_SLACK = 40.0        # 允许落点比期望低这么多（surface 内插误差）
    # 跳跃
    JUMP_SETTLE = 0.22            # 起跳前停稳（C-209：0.16 实测仍带 30~48px 惯性过冲）
    # C-290：同向连跳且横速已稳时的短停稳。连跳链（JUMP_UP→JUMP_UP…）里每条边
    # 都等满 0.22s 就是原地抖一下再跳，实机看起来"机械卡顿"。
    JUMP_SETTLE_FAST = 0.08
    # ---- DOWN_JUMP 专用（参考 motion_controller.down_jump: down≈109ms / jump≈124ms）----
    DJ_DOWN_PRE = 0.115           # down 预压（确保进入趴下姿态）
    DJ_JUMP_HOLD = 0.105          # 跳键按住
    DJ_RELEASE_GAP = 0.015        # 松 jump 后多久松 down
    DJ_CONFIRM_WIN = 0.30         # 下落确认窗口（基础值）
    DJ_CONFIRM_MAX = 1.20         # 确认窗口上限：仍在下降时可以逐帧延长到这个上限
    DJ_CONFIRM_EXT = 0.12         # 每次发现"还在下降"就延长这么久
    DJ_FALL_DY = 30.0             # 世界 Y 增大超过此值视为已穿台（浅落差也适用）
    DJ_PART_DROP = 0.45           # 位移达到本条边落差的这个比例也算"在下落"
    DJ_MAX_RETRY = 2              # 漏跳补试次数
    DJ_RETRY_GAP = 0.08           # 补试前的全松缓冲
    DJ_LONG_DROP_PX = 150.0       # 起止平台高差 ≥ 此值视为"长落差"，down 不再多留
    DJ_FALL_EPS = 2.0             # 世界 Y 增大超过此值即视为"已开始下穿" → 立刻松 down
    # ---- C-205：DOWN_JUMP 起手前二次确认 + 无下层止损 ----
    # 真机症状：底层 `#1` 上来回按 down+jump（原地下趴），因为平台归属靠
    # `DEFAULT_ACCEPT_PX=60` 判定，角色站在 #1 上、但 #3/#4 的判定带也覆盖到，
    # 于是 `from_id` 被认成 #3/#4 → 规划出 DOWN_JUMP → 底下根本没东西可穿。
    DJ_START_RESID_PX = 52.0      # C-221：45 → 52（与 LAND_RESID_PX 对齐）。
                                  # 16px 量化 + scrolled Y 抖动下，正常站在面上残差就有 31~39px，
                                  # 30 会把正常站位误判成"不在出发面"→ DOWN_JUMP 起手被取消。
    DJ_LOWER_MIN_PX = 40.0        # 该 x 处更低的平台至少要低这么多才算"有下层可穿"
    # ---- VERIFY：落点低于目标平台时快速判失败（不等满 1.2s）----
    VERIFY_BELOW_DY = 40.0        # 当前平台比目标平台低这么多 = 明显穿过目标层
    VERIFY_BELOW_SEC = 0.25       # 且持续这么久（防下落途中的瞬态误判）
    # ---- C-198：普通跳跃/爬升后的"落错平台"快速失败 ----
    VERIFY_WRONG_SEC = 0.28       # 落在错误平台且世界 Y 已站稳这么久 → 直接重规划
    Y_STABLE_PX = 2.0             # 世界 Y 抖动小于此值视为"站稳"（小地图量化 1px 级）
    Y_STABLE_WIN = 0.40           # 稳定性采样窗口
    # ---- C-198：落点核对（只记录，不判失败）----
    LANDING_X_TOL = 22.0          # 实际 wx 超出 landing_x_range 这么多 → 记偏差日志
    JUMP_HOLD = 0.085             # 跳键按住
    JUMP_AIR = 0.18               # 空中保持方向
    JUMP_VERIFY = 0.55            # 落地观察
    # ---- C-205：落地确认（治"空中误判落地"）----
    # 真机 `logs/_run_c204.log` 13:29:11：`已落到目标平台 #4（0.15s）→ 提前 VERIFY`
    # → `边完成 5→4`，1 秒后 `WALK 偏离原平台 #4 -> #1` —— 人其实还在空中，
    # 只是**穿过**了 #4 的判定带（`DEFAULT_ACCEPT_PX=60`），并且 0.12s 内世界 Y
    # 没变（magnification=4 ⇒ 1 canvas px = 16 世界 px，量化后长时间同值）。
    # 修法：① 观察窗必须覆盖观测滞后（obs_lag≈0.115s）+ 1~2 帧 → 0.30s；
    #       ② 稳定性容差按"1 canvas px 量化"给到 16px（顶点处 0.30s 内 y 至少
    #          变化 ~90px，绝不可能落进 16px 窗口，所以不会误判）
    #       ③ 还要求角色真的贴在目标平台的**支撑面**上（残差 ≤ 20px），
    #          空中经过时残差必然 > 20px。
    JUMP_EARLY_MIN = 0.30         # 进"落地观察"后至少看这么久再允许提前进 VERIFY
    LAND_CONFIRM_SEC = 0.30       # 落地确认窗口（≥ obs_lag 0.115 + 1~2 帧）
    LAND_Y_RANGE_PX = 16.0        # 量化容差：1 canvas px = 16 世界 px
    # 45 而不是 20：`platform_resolve` 的 accept 是 60，而世界 y 本身有 1~2 格
    # 量化 + 滚动匹配漂移，实测正常落地残差能到 30~40。拦"空中"靠的是
    # `LAND_CONFIRM_SEC` 的 Y 窗口（顶点附近 0.30s 内 y 至少变 90px），
    # 残差只做第二道保险：真的站在面上时不会再大于 45。
    LAND_RESID_PX = 52.0          # C-221：45 → 52（16px 量化下正常站稳残差 30~46px，
                                  # 45 会被 1px 抖动误判成"空中穿过未落地"；仍 < resolve 的 60px）
    # C-205d：起手前的高度复核余量（目标比起点高出「顶点高 + 这个」→ 不可达）
    JUMP_PEAK_MARGIN = 8.0
    VERIFY_TIMEOUT = 1.6          # VERIFY 兜底超时（= 确认窗 0.30 + 落地余量）
    # ---- C-207：起跳是否真的离地 ----
    # 真机 `logs/_run_c205g.log` 15:37:13 `边失败 (2,3,'JUMP_UP') 落点不符（实际 #2，
    # 已确认落地 0.30s）（wx=1297 wy=183 残差=16px Y幅度=0px）` —— 世界 Y 在原平台
    # 上**一动不动**，说明跳键根本没生效（不是"跳了又落回来"，那会有几十 px 起伏）。
    # 旧实现直接记边失败 → 重规划 → 换条边再来一次，白烧十几秒。
    # 现在：先确认"有没有离开地面"，没离开就重按（最多 JUMP_RETRY_MAX 次）。
    JUMP_NO_TAKEOFF_PX = 6.0      # 起跳后世界 Y 起伏小于此值 = 根本没离地（<0.4 canvas px）
    JUMP_TAKEOFF_CHECK_SEC = 0.30 # C-217：0.22 → 0.30（obs_lag 0.115 + 16px 量化延迟，
                                  # 0.22s 会把"刚起跳"误判成"没离地"→ 原地连跳重试）
    JUMP_RETRY_MAX = 2            # "起跳未触发"重按次数
    JUMP_RETRY_TAP_SEC = 0.05     # 重按前的站位微调（短点一下方向键）
    FAIL_PENALTY_1 = 18.0         # C-234：失败 1 次（偶发）
    FAIL_PENALTY_2 = 45.0         # C-234：失败 2 次
    FAIL_PENALTY_3 = 120.0        # C-234：失败 3 次
    FAIL_PENALTY_MAX = 5000.0     # C-234：失败 ≥4 次视为拉黑
    WALK_TOL_NARROW = 9.0         # C-235：窄台→窄台的高精度到位容差
    WALK_TOL_WIDE = 15.0          # C-235：其它组合放宽到 1 个量化像素
    NARROW_DEPART_SETTLE = 0.18   # C-234：窄台落地后的泄速静置
    NARROW_LAND_WIDE_PX = 160.0   # C-290：落点宽台阈值（≥此宽不再泄速静置）
    NARROW_LATERAL_SETTLE = 0.12  # C-234：窄台起跳的最短停稳
    JUMP_TAP_EDGE_SAFE_PX = 25.0  # C-234：贴边安全距（不足则禁止向外点按）
    # C-289：**崖边安全距硬门控**（对齐 `SKILL.md` Phase 3 的 8.5~11.5px）。
    # 实机 `grind_20261207_125002.log`：`离left沿仅 -117px` 还按 left 50ms 预压，
    # 把角色从台沿推出去 → #32→#33 落空 → 世界坐标丢失 → 回位死锁。
    # 余量 ≤ 8.5px 一律**不按同向方向键**；余量 ≤ 0（已在沿外）先向台内退回。
    JUMP_EDGE_CRIT_PX = 8.5
    JUMP_EDGE_FIX_SEC = 0.08      # 已在沿外时向台内退回的时长
    # C-291：**已在台沿外不再直接判死**。退回 0.08s 仍回不到台内时，旧实现
    # `_fail_edge` 把整条边记黑（实机 `grind_20261207_142749.log` 里
    # `边失败 (5, 11, 'TELEPORT_UP') 起跳点已在…台沿外` 这类同时出现多次），
    # 其实人还在平台判定带内、只要走回安全起跳点就能重来。改成回退 WALK 重走，
    # 单边最多 `EDGE_WALKBACK_TRIES_MAX` 次防死循环。
    EDGE_WALKBACK_MIN_ROOM = 20.0   # 台内侧至少这么多空间才值得走回去
    EDGE_WALKBACK_TRIES_MAX = 2     # 单边"回 WALK 重走"次数上限
    # C-291：WALK 停滞提前止损。连续停滞 3 次且距目标仍 >120px 时，硬耗满
    # `WALK_TIMEOUT=12s` 毫无意义（实机一条边走过去要 12s，整段链路就卡死），
    # 提前交回 PLAN 换路；单边最多 `WALK_REPLAN_TRIES_MAX` 次。
    # C-327：WALK 期间的"坐标漂移 / 越走越远"保护
    WALK_MAX_SPEED_PX_S = 700.0      # 角色实测 110~180px/s；超过这个量级只能是定位跳图
    WALK_WRONG_WAY_SEC = 2.5         # 单向按住多久算"执迷不悟"
    WALK_WRONG_WAY_PX = 40.0         # 且离目标反而更远这么多
    WALK_STALL_REPLAN_N = 3
    WALK_STALL_REPLAN_PX = 120.0
    WALK_REPLAN_TRIES_MAX = 2
    # C-293：**`TELEPORT_UP` 连续失败硬惩罚**。`+30s` 只是"绕开 30 秒的路"，
    # A* 下一次规划又把它选回来（实测 4 次 TELEPORT_UP 只成 1 次）。累计失败到
    # `TP_FAIL_HARD_COUNT` 次就按"这条垂直瞬移在这个位形上物理不可达"处理：
    # 冷却窗内重罚 `TP_FAIL_HARD_PEN`，窗口过期回落到 120s（不永久拉黑）。
    TP_FAIL_HARD_COUNT = 2
    TP_FAIL_HARD_PEN = 2000.0
    TP_FAIL_COOLDOWN_SEC = 180.0
    JUMP_BRAKE_VX = 40.0          # 起跳前残余横速超过此值 → 先反点刹车（消掉跑跳惯性）
    JUMP_TURN_PRE = 0.055         # C-223：0.12 → 0.055（0.12s 反向预压会先走 120ms，
                                  # 直接跨出起跳台边缘掉层：45→46、24→23、32→33）
    JUMP_BRAKE_PRE = 0.05         # C-221：刚刹车过的短预压（刹车已给初速度，不再叠加）
    JUMP_LATERAL_SETTLE = 0.06    # C-226：横跳只需 0.06s 停稳（不再清零水平速度）
    JUMP_RUNUP_PRE = 0.14         # C-226：同向横跳的助跑预压（建立 ~125px/s 初速度）
    JUMP_SHORT_PRE = 0.08         # C-230：近距/窄目标平台的助跑预压上限
    JUMP_AIR_NEAR = 0.075         # C-230：dx ≤ 45px 的空中保持
    JUMP_AIR_MID = 0.115          # C-230：45 < dx ≤ 75px 的空中保持
    JUMP_BRAKE_SEC = 0.06
    # ---- C-198：规划层切层惩罚（单位：秒，叠加在 edge.cost 上）----
    LAYER_SWITCH_PENALTY = 0.25   # 任何跳跃动作的基础切层代价
    BACKTRACK_PENALTY = 0.60      # 逆着目标方向切层的额外代价
    NARROW_LANDING_PX = 70.0      # 落点平台窄于此值（箱子/矮台）视为"高精度中转"
    NARROW_LANDING_PENALTY = 0.006  # 每窄 1px 的额外代价（上限 0.40s）
    # 其它
    EDGE_TIMEOUT = 32.0
    MAP_PROBE_INTERVAL = 2.5          # 地图探测限频（OCR 很慢，不能每 tick 调）
    MAX_FAILS_PER_EDGE = 4
    FEASIBILITY_MAX_WAIT_SEC = 0.35   # C-364：起跳前可行性延迟上限（防死等）
    CORRIDOR_EDGE_GUARD_PX = 20.0     # C-364：WALK 阶段非掉层边临近崖沿微修门槛
    CORRIDOR_BACK_SEC = 0.06          # C-364：走廊微修轻退时长

    def __init__(self, graph, climber, world_fn: Callable, log: Callable[[str], None] = print,
                 run_log=None, map_probe: Optional[Callable] = None,
                 blocked_edges: Optional[set] = None,
                 allow_portal: bool = False,
                 on_loc_freeze: Optional[Callable] = None,
                 teleport: Optional[dict] = None,
                 nav_state_fn: Optional[Callable] = None):
        self.graph = graph
        self.rc = climber
        # `allow_portal=True`，于是 101000000 这类有多组同图传送门的地图会规划出
        # 「#10 --PORTAL--> #81」这种一步窜 3121px 的"最短路"，真机跑到传送点后
        # VERIFY 永远等不到平台变化，1.2s 后记失败再规划，又选中同一条边 → 死循环。
        # 默认关掉；真要跑传送由上层换用 CombatFSM。
        self.allow_portal = bool(allow_portal)
        # C-287：瞬移边（TELEPORT_*）执行配置。None/无 key → TELEPORT_* 边在
        # `_feasible_geom` 里全部判不可行（自动过滤），A* 不会规划出来。
        # 结构：{"key": "x", "settle_sec": 0.39, "cooldown_sec": 0.55, "distance_px": 180}
        tp = dict(teleport or {})
        self.tp_cfg = tp
        # C-290：**统一开关**。`enabled=False` 时无论键位配没配，TELEPORT_* 一律
        # 过滤（无瞬移职业 / 想手动关掉时不用去删 config 里的键位）。
        self.tp_enabled = bool(tp.get("enabled", True))
        self.tp_key = str(tp.get("key") or "").strip().lower() if self.tp_enabled else ""
        self.tp_settle_sec = float(tp.get("settle_sec", 0.39) or 0.39)
        self.tp_cooldown_sec = float(tp.get("cooldown_sec", 0.55) or 0.55)
        self.tp_distance_px = float(tp.get("distance_px", 180.0) or 180.0)
        self.tp_last_cast_at = 0.0
        self._tp_stage = 0
        self._tp_stage_at = 0.0
        self._tp_dir_key: Optional[str] = None
        self._portal_stage = 0
        self._portal_at = 0.0
        self.world_fn = world_fn
        self._nav_state_fn = nav_state_fn
        self.log = log
        self.rl = run_log
        self.map_probe = map_probe
        self.rc.world_fn = world_fn
        self.rc.graph = graph

        self.state = "IDLE"
        self.t_state = 0.0
        self.done = False
        self.ok = False
        self.target_pid: Optional[int] = None
        self.path: List = []
        self.edge = None
        self.climb: Optional[ClimbSession] = None
        self.stats = PathStats()
        # C-208：本 tick 的相位耗时（PLAN/WALK/JUMP/CLIMB/VERIFY + plan + climb）
        self.prof: Dict[str, float] = {}
        self._blocked = set(blocked_edges or ())     # {(from,to,action)} 或 ladder id
        self._fails: Dict[Tuple, int] = {}
        # C-293：垂直瞬移最近一次失败的时刻（用于"连续失败冷却窗"判定）
        self._tp_fail_at: Dict[Tuple, float] = {}
        # C-207：边代价/可达性缓存（寻路热路径，90ms → 个位数 ms）
        self._pen_cache: Dict[Tuple, float] = {}
        self._feasible_cache: Dict[Tuple, bool] = {}
        # C-203：定位冻结护栏 —— 连续多条**不同**的边都在同一个世界坐标上失败，
        # 说明"人根本没动"（小地图锁死在 NPC 黄点上），不是这些边不可行。
        # 旧行为会把 3~4 条好边逐一拉黑，最后连正确路线都规划不出来。
        self.on_loc_freeze = on_loc_freeze
        self._fail_pos: List[Tuple[float, float, Tuple]] = []   # [(x, y, key), ...]
        self._freeze_streak = 0          # 连续被判"定位冻结"的次数
        self.loc_freeze_hits = 0         # 统计

        # 走位内部字段
        self._walk_target = 0.0
        self._walk_dir: Optional[str] = None
        self._walk_until = 0.0
        self._walk_hold_until = 0.0
        self._walk_last_x: Optional[float] = None
        self._walk_progress_at = 0.0
        # C-198：WALK 平台偏离 / 分级脱困
        self._walk_off_pid: Optional[int] = None       # 偏离时观测到的平台
        self._walk_off_since: Optional[float] = None   # 偏离起始时刻
        self._walk_dev_streak = 0                      # 连续"偏离→重规划"次数（成功一条边清零）
        self._walk_mode = "drive"                      # drive / pause / back
        self._walk_stalls = 0                          # 本段走位的连续停滞次数
        self._walk_best_d: Optional[float] = None      # 本段走位见过的最小 |Δx|
        self._recover_until = 0.0
        # 跳跃内部字段
        self._jump_stage = 0
        self._jump_at = 0.0
        self._jump_aim: Optional[str] = None
        # C-207：起跳是否真的离地 / 起跳点实测
        self._jump_y0: Optional[float] = None
        self._jump_y_lo: Optional[float] = None
        self._jump_y_hi: Optional[float] = None
        self._jump_retry = 0
        self._jump_takeoff_wx: Optional[float] = None
        self._jump_brake_at = 0.0
        self._jump_brake_key: Optional[str] = None
        self._jump_brake_done = False
        self._jump_feas_since: float = 0.0
        self._feas_log_at: float = 0.0
        self._corridor_fix_at: float = 0.0
        self._edge_fix_tries = 0        # C-289：崖边退回尝试计数
        self._walk_sib_logged = False
        self._verify_sib_logged = False
        self._wx_last: Optional[float] = None
        self._last_walk_dir: Optional[str] = None      # C-217：上一次走位方向（判"转身跳"）
        self._stable_pid: Optional[int] = None          # C-228：最近稳定平台（重规划滞回）
        self.lock_direct_route: bool = False             # C-245：patrol 模式锁直达路线
        self._last_climb_edge_key = None                # C-229：刚完成的边（踩空检测）
        self._last_climb_at = 0.0
        self._climb_land_fails: dict = {}
        self._settle_until = 0.0                        # C-234：窄台落地泄速窗口
        self._walk_last_d_sign = 0                      # C-235：反转跟踪
        self._walk_idle_dir = None                      # C-235：松键后的平滑前馈方向
        self._walk_idle_at = 0.0
        self._walk_reversals = 0
        self._rope_down_until = 0.0                    # C-219：下绳时长上限
        self._rope_down_key = None
        self._wx_vx: Optional[float] = None            # 世界 x 速度估计（px/s）
        self._wx_vx_at: Optional[float] = None
        self._dj_stage = 0
        self._dj_at = 0.0
        self._dj_y0: Optional[float] = None
        self._dj_confirm_until = 0.0
        self._dj_retry = 0
        self._dj_dh: Optional[float] = None      # 本条边的高差（to.y - from.y，正=向下）
        self._dj_last_y: Optional[float] = None  # 上一帧世界 Y（判断"还在下降"）
        self._dj_win_start = 0.0                 # 确认窗起点（延长上限按它算）
        self._dj_gap = self.DJ_RELEASE_GAP       # 本次下跳"松 jump → 松 down"的间隔
        self._dj_down_at = 0.0                   # down 按下的时刻（0=未按）
        self._verify_below_since: Optional[float] = None   # 落点低于目标的起始时刻
        # C-383：脱困原子跳保护窗（STUCK_JUMP_WAIT）与撞墙反向轻拉状态
        self._stuck_jump_until: float = 0.0
        self._sj_dir: Optional[str] = None
        self._sj_jump_at: float = 0.0
        self._sj_jump_down: bool = False
        self._sj_jump_up_at: float = 0.0
        self._sj_jump_released: bool = False
        self._sj_dir_up_at: float = 0.0
        self._sj_return_state: str = "WALK"
        self._wall_bump_x0: Optional[float] = None
        self._wall_bump_at: float = 0.0
        self._wall_bump_dir: Optional[str] = None
        self._wall_pull_until: float = 0.0
        self._wall_pull_done_dir: Optional[str] = None
        # C-198：Y 稳定性采样（(t, y) 队列），JUMP→VERIFY 之间连续复用，
        # 这样"落错平台"不需要在 VERIFY 里重新攒够 0.28s。
        self._y_hist: List[Tuple[float, float]] = []
        self._map_id0 = None
        self._world_cache = None
        self._world_at = 0.0
        self._map_now = None
        self._stop_probe = False

    # ---------------- 工具 ----------------
    def _goto(self, state: str, now: float):
        self.state = state
        self.t_state = now
        self._jump_feas_since = 0.0
        if state == "VERIFY":
            self._verify_below_since = None
        else:
            # Y 稳定性只在 "空中 → 落地核对" 这一段内复用；一旦离开
            # JUMP/VERIFY（重新规划、走位、爬绳）就必须清空，否则旧的
            # 站立样本会让下一次核对瞬间判"已站稳"。
            self._y_hist.clear()

    WORLD_TTL = 0.05          # 同一次 tick 内复用；50ms ≈ 20Hz 采样

    def _world(self):
        now = time.perf_counter()
        if self._world_cache is not None and now - self._world_at < self.WORLD_TTL:
            return self._world_cache
        try:
            w = self.world_fn()
        except Exception:
            w = None
        self._world_cache = w
        self._world_at = now
        return w

    def _pid(self, world=None, prefer_pid: Optional[int] = None,
             allow_to_id: bool = False):
        """当前平台 id。

        `prefer_pid` 走 `platform_resolve` 的滞回（残差 25px 内沿用上一平台），
        用于 WALK 阶段的"平走粘性锁"：小地图 Y 轴量化抖动时不要把角色
        判到头顶的箱子/矮台上。
        """
        w = world if world is not None else self._world()
        if w is None:
            return None
        try:
            if prefer_pid is not None:
                try:
                    # C-228：**WALK 阶段禁止用 to_id 绕过滞回** —— 否则平走时目标层会把
                    # 当前层"抢"过去，出现 `#1↔#2` 上下层来回跳。只有 VERIFY/落地核对
                    # （`allow_to_id=True`）才把 to_id 传进去。
                    _to = getattr(getattr(self, "edge", None), "to_id", None) if allow_to_id else None
                    return self.rc.platform_of(w, prefer_pid=int(prefer_pid), to_id=_to)
                except TypeError:
                    # 老实现/测试桩只接受 world 一个参数
                    return self.rc.platform_of(w)
            return self.rc.platform_of(w)
        except Exception:
            return None

    def _track_y(self, now: float, y: Optional[float]):
        """记录世界 Y，供"是否已站稳"判定；窗口外自动淘汰。"""
        if y is None:
            return
        self._y_hist.append((now, float(y)))
        cutoff = now - self.Y_STABLE_WIN
        while len(self._y_hist) > 2 and self._y_hist[0][0] < cutoff:
            self._y_hist.pop(0)

    def _y_stable(self, now: float, need_sec: float,
                  tol: Optional[float] = None) -> bool:
        """最近 `need_sec` 秒内世界 Y 抖动 ≤ tol（默认 `Y_STABLE_PX`，= 不再垂直运动）。"""
        if len(self._y_hist) < 3:
            return False
        if now - self._y_hist[0][0] < need_sec:
            return False
        lim = float(self.Y_STABLE_PX if tol is None else tol)
        ys = [y for _, y in self._y_hist]
        return (max(ys) - min(ys)) <= lim

    def _y_range(self) -> Optional[float]:
        """当前 `_y_hist` 窗口内的世界 Y 幅度（无样本返回 None）。"""
        if not self._y_hist:
            return None
        ys = [y for _, y in self._y_hist]
        return max(ys) - min(ys)

    def _platform_hit(self, world=None):
        """走 `platform_resolve` 拿 (pid, resid, held)；拿不到返回 None。

        C-205：落地判定不能只看 `platform_of()` 给的 id —— id 只看"残差从小到大
        且 ≤ 60px"，人在空中**穿过**某层的判定带时 id 也会翻到那一层。带上
        `resid` 才能区分"站在面上"（≤20px）和"从空中掠过"（20~60px）。
        """
        w = world if world is not None else self._world()
        if w is None:
            return None
        try:
            from src.engine.platform_resolve import resolve_platform
            foot = getattr(self.rc, "feet_offset_world", None)
            if foot is None:                 # 注意：0.0 是合法值（纯地面图/测试桩）
                foot = 45.0
            return resolve_platform(self.graph, float(w[0]), float(w[1]),
                                    foot_offset=float(foot))
        except Exception:
            return None

    def _edge_key(self, edge) -> Tuple:
        return (getattr(edge, "from_id", None), getattr(edge, "to_id", None),
                str(getattr(edge, "action", "")), getattr(edge, "ladder_id", None))

    def edge_penalty(self, edge) -> float:
        """不可行 / 已拉黑的边重罚；多次失败的边逐步加罚（就近改道）。

        C-207：**必须缓存**。`find_path_from_position` 在一次寻路里会对同一条边
        反复问价（实测 2728 次），而每次都要跑 `_feasible → reach_test →
        simulate_jump`（最坏 1.5s 的 16ms 步进）。实测单次寻路 **90~98ms**，
        40Hz 的 25ms 预算直接被它吃掉 4 倍 —— 真机 `控制 tick 最大=167ms`
        就是重规划撞上按键时序。缓存后同一次寻路只算一遍。
        失效点：`_fail_edge`（失败计数变了）与 `start()`（目标/黑名单变了）。
        """
        key = self._edge_key(edge)
        if key in self._blocked:
            return 5000.0
        if getattr(edge, "ladder_id", None) in self._blocked:
            return 5000.0
        # 缓存键必须带 target_pid：切层惩罚依赖"目标在哪层"（同一个 fsm 实例
        # 换目标时 `start()` 会清空，但单测/上层也可能直接改 target_pid）
        ck = (key, self.target_pid)
        cached = self._pen_cache.get(ck)
        if cached is not None:
            return cached
        pen = 0.0
        if not self._feasible(edge):
            pen += 1000.0
        # C-234：**分级惩罚**。旧的 `120 * fails` 让关键绳边偶发失败 1 次就被踢出规划
        # （`(25,41)` 3 次扫绳抓空 → 360s 惩罚 → 整条主绳路线被弃用，改走 5~7 连跳窄台）。
        _f = int(self._fails.get(key, 0))
        # C-245：**patrol 模式锁定直达路线**。回位跳绳失败 2 次就换"横跨全图 4 步"的
        # 绕路，比原地重试更糟（真机 `_run_wolf_c244_c.log`）。开关打开时，主爬绳边
        # （is_main_rope）的惩罚封顶，让 A* 始终愿意走原绳。
        if getattr(self, "lock_direct_route", False) and self._is_main_rope(edge):
            pen += min(float(self.FAIL_PENALTY_1), 18.0)
            self._pen_cache[ck] = pen
            return pen
        # C-243：**唯一回位通路不许拉黑**。RECOVER 时若这条边是通往 home_pid 的
        # 少数/唯一爬升边，被怪打断几次就锁死 → 永远回不去。这里把它的惩罚封顶。
        try:
            if self._is_only_route(edge):
                _cap = min(float(self.FAIL_PENALTY_3), self._orphan_cap())
                pen += _cap
                self._pen_cache[ck] = pen
                return pen
        except Exception:
            pass
        if _f <= 0:
            pass
        elif _f == 1:
            pen += self.FAIL_PENALTY_1          # 18s：偶发一次先保留
        elif _f == 2:
            pen += self.FAIL_PENALTY_2          # 45s
        elif _f == 3:
            pen += self.FAIL_PENALTY_3          # 120s
        else:
            pen += self.FAIL_PENALTY_MAX        # 5000：拉黑

        # C-292：**垂直瞬移失败记忆**。实机 `grind_20261207_151428.log` 里
        # `TELEPORT_UP` 反复 `落点不符 … Y幅度=0px`（25→35 / 53→60 / 55→60），
        # 说明这个位形的垂直瞬移物理上到不了 —— 再赌一次只是白等冷却 + settle
        # （~0.5s）。一次失败就 +30s，让同一次规划立刻回退确定性的
        # `JUMP_UP` / `JUMP_CLIMB`；失败越多罚越狠（上限 90）。
        # C-293：**连续 2 次失败后直接重罚（2000s）+ 冷却窗**。一轮实际跑图里
        # `+30s` 压不住 —— A* 只是"绕开 30 秒的路"，同一条边过几次规划又选回来
        # （`grind_20261207_161343.log` 4 次 TELEPORT_UP 只成 1 次，其余原地失败）。
        # 现在：失败 1 次仍温和（30s，保留"偶发一次"的容错）；≥2 次 → 2000s，
        # 并且在 `TP_FAIL_COOLDOWN_SEC` 冷却窗内**持续**保持重罚，冷却过期才回落
        # 到 120s（仍不鼓励，但不至于永久拉黑一条本来可用的边）。
        _act_pen = str(getattr(edge, "action", "") or "")
        if _f > 0 and _act_pen.startswith("TELEPORT") and _act_pen.endswith("_UP"):
            _cool = float(getattr(self, "_tp_fail_at", {}).get(key, 0.0) or 0.0)
            _cooling = (time.perf_counter() - _cool) <= self.TP_FAIL_COOLDOWN_SEC
            if _f >= self.TP_FAIL_HARD_COUNT:
                pen += self.TP_FAIL_HARD_PEN if _cooling else 120.0
            else:
                pen += 30.0 * min(_f, 3)

        pen += self._layer_switch_penalty(edge)
        self._pen_cache[ck] = pen
        return pen

    def _layer_switch_penalty(self, edge) -> float:
        """C-198：跳跃动作的"切层惩罚"（秒），叠加在 `edge.cost` 上。

        图上有一批"跳上旁边的箱子/矮台再跳回来"的短连接：A* 只按动作时长
        比价时它们是"捷径"，真机执行却要精确落点、还容易跳错层。给跳跃
        一个**适度**基础代价（0.25s，远小于任何真实绕路），再对两类情况
        额外加罚：

          1. 逆着目标方向切层（目标明显在下方却往上跳 / 反之）——
             这就是"路过箱子跳上去再下来"的典型形态；
          2. 落点平台过窄（< 70px）且不是本条路径的终点 —— 高精度中转。

        与 `find_path_from_position` 联动时，水平直走已按行走时间计费，
        因此"多跳一次"能被"多走一步"合理比下去，而真正的跨层捷径
        （目标就在上一层 / 只能靠绳子上下）依然是最优解。
        """
        act = str(getattr(edge, "action", "")).upper()
        _is_tp = act.startswith("TELEPORT_")
        if act == "DOWN_JUMP":
            pass                                  # 下跳也是切层动作，要计基础代价
        elif _is_tp:
            pass                                  # C-287：瞬移也切层，基础罚 × 0.6（快、落点准）
        elif not act.startswith("JUMP") or act.startswith("JUMP_CLIMB"):
            return 0.0
        pen = float(self.LAYER_SWITCH_PENALTY) * (0.6 if _is_tp else 1.0)
        # C-287：冷却计价 —— 瞬移链路每多一段就多等一次 cooldown（不能当免费连发）
        if _is_tp:
            pen += max(0.0, self.tp_cooldown_sec)
        nodes = getattr(self.graph, "nodes", None) or {}
        src = nodes.get(getattr(edge, "from_id", None))
        dst = nodes.get(getattr(edge, "to_id", None))
        if src is None or dst is None:
            return pen
        try:
            dy = float(dst.y) - float(src.y)          # 正 = 向下切层
        except Exception:
            return pen
        goal = nodes.get(self.target_pid) if self.target_pid is not None else None
        if goal is not None:
            try:
                goal_dy = float(goal.y) - float(src.y)
            except Exception:
                goal_dy = 0.0
            if dy < -8.0 and goal_dy > 60.0:
                pen += self.BACKTRACK_PENALTY + min(1.20, -dy / 125.0)
            elif dy > 8.0 and goal_dy < -60.0:
                pen += self.BACKTRACK_PENALTY + min(1.20, dy / 125.0)
        if self.target_pid is not None and getattr(dst, "id", None) != int(self.target_pid):
            try:
                width = float(dst.x_max) - float(dst.x_min)
            except Exception:
                width = None
            if width is not None and width < self.NARROW_LANDING_PX:
                # C-234：上限 0.40 → **2.5s**，让 A* 宁可多走平路/爬主绳，
                # 也不轻易规划 5~7 连跳的窄台绕行链路。
                pen += min(2.50, (self.NARROW_LANDING_PX - width) * self.NARROW_LANDING_PENALTY * 3.0)
        return pen

    def _orphan_cap(self) -> float:
        """C-243：唯一通路的惩罚上限（远小于 FAIL_PENALTY_MAX，但仍贵于正常边）。"""
        return 150.0

    def _is_main_rope(self, edge) -> bool:
        """C-245：这条边是不是"通往目标平台的主爬绳边"。

        判据：动作是爬绳（`JUMP_CLIMB*` / `CLIMB_ROPE*`），且 `to_id` 与目标的层距
        ≤ 1200px（同一段主爬升路线），或 `to_id == target_pid`。
        """
        act = str(getattr(edge, "action", "") or "")
        if not (act.startswith("JUMP_CLIMB") or act.startswith("CLIMB_ROPE")):
            return False
        if self.target_pid is None:
            return False
        nodes = getattr(self.graph, "nodes", None) or {}
        _dst = nodes.get(getattr(edge, "to_id", None))
        _goal = nodes.get(int(self.target_pid))
        if _dst is None or _goal is None:
            return False
        try:
            if int(getattr(edge, "to_id", -1)) == int(self.target_pid):
                return True
            return abs(float(_dst.y) - float(_goal.y)) <= 1200.0
        except (TypeError, ValueError):
            return False

    def _is_only_route(self, edge) -> bool:
        """C-243：这条边是否属于"通往目标平台的少数（≤2 条）爬升边"。

        判定很轻：只数图上**action 为爬绳/跳跃上行**且 `to_id == target_pid` 或
        能直接跨到目标层的边，≤2 条就认为稀缺 → 不该被重罚锁死。
        """
        if self.target_pid is None:
            return False
        act = str(getattr(edge, "action", "") or "")
        if not (act.startswith("JUMP") or act.startswith("CLIMB")):
            return False
        nodes = getattr(self.graph, "nodes", None) or {}
        _dst = nodes.get(getattr(edge, "to_id", None))
        _goal = nodes.get(int(self.target_pid))
        if _dst is None or _goal is None:
            return False
        try:
            # 只关心"朝目标方向推进"的边（上升或与目标同层）
            if float(_dst.y) > float(_goal.y) + 120.0:
                return False
        except (TypeError, ValueError):
            return False
        # PlatformGraph 没有 `edges` 列表 → 用 `get_edges_from(pid)` 逐节点数
        _cnt = 0
        _get = getattr(self.graph, "get_edges_from", None)
        if not callable(_get):
            return False
        for _pid in list(nodes.keys()):
            try:
                _lst = _get(int(_pid)) or ()
            except Exception:
                continue
            for e in _lst:
                _a = str(getattr(e, "action", "") or "")
                if not (_a.startswith("JUMP") or _a.startswith("CLIMB")):
                    continue
                _n = nodes.get(getattr(e, "to_id", None))
                if _n is None:
                    continue
                try:
                    if float(_n.y) <= float(_dst.y) + 60.0:
                        _cnt += 1
                except (TypeError, ValueError):
                    continue
                if _cnt > 2:
                    return False
        return 1 <= _cnt <= 2

    def _feasible(self, edge) -> bool:
        # C-207：纯几何判定（reach_test 每次要跑最多 90 步跳跃仿真），按边缓存。
        _k = self._edge_key(edge)
        _hit = self._feasible_cache.get(_k)
        if _hit is not None:
            return _hit
        _res = self._feasible_geom(edge)
        self._feasible_cache[_k] = _res
        return _res

    def _feasible_geom(self, edge) -> bool:
        act = str(getattr(edge, "action", ""))
        if act.startswith("TELEPORT_"):
            # C-287：瞬移边几何计价 —— 未配置瞬移键 = 全部过滤；距离超 teleport_distance = 过滤
            return self._teleport_geom_ok(edge)
        if act.startswith("JUMP_CLIMB") or act == "DOWN_JUMP":
            return True
        try:
            src = self.graph.nodes.get(edge.from_id)
            dst = self.graph.nodes.get(edge.to_id)
            if src is None or dst is None:
                return True
            tx = getattr(edge, "takeoff_x", None)
            tx = edge.trigger_x if tx is None else tx
            if tx is None:
                return True
            # C-205d：用**真实 surface** 而不是节点代表 y。101000000 的 #5 是
            # 一段 834px 长、高差 181px 的斜坡（节点 y=87，但 x=353 处面在 268），
            # 用节点 y 算会把"上跳 130px"看成"下跳 29px"，于是这条根本跳不上去
            # 的边被反复规划、反复白跳（真机 `logs/_run_c205e.log` 15:25:21）。
            s_y = self._surf_of(src, tx)
            lx = getattr(edge, "landing_x", None)
            d_y = self._surf_of(dst, lx) if lx is not None else float(dst.y)
            if act == "JUMP_UP":
                return reach_test(float(tx), s_y, 0.0, d_y, (dst.x_min, dst.x_max))[0]
            if act in ("JUMP_LEFT", "JUMP_RIGHT"):
                vx = -PHYS.walk_speed if act == "JUMP_LEFT" else PHYS.walk_speed
                return reach_test(float(tx), s_y, vx, d_y, (dst.x_min, dst.x_max))[0]
            return True
        except Exception:
            return True

    def _teleport_ready(self) -> bool:
        """C-287：瞬移通道是否可用（有键位 + 有距离）。未配置时 TELEPORT_* 全过滤。"""
        return bool(getattr(self, "tp_enabled", True)) and bool(self.tp_key) and self.tp_distance_px > 0.0

    def _teleport_geom_ok(self, edge) -> bool:
        """瞬移边的几何可行性：施法距离 ≤ teleport_distance_px（含冷却计价交给罚函数）。"""
        if not self._teleport_ready():
            return False
        try:
            src = self.graph.nodes.get(edge.from_id)
            dst = self.graph.nodes.get(edge.to_id)
            if src is None or dst is None:
                return False
            tx = getattr(edge, "takeoff_x", None)
            tx = edge.trigger_x if tx is None else tx
            if tx is None:
                return False
            lx = getattr(edge, "landing_x", None)
            act = str(getattr(edge, "action", "") or "")
            s_y = self._surf_of(src, tx)
            d_y = self._surf_of(dst, lx) if lx is not None else float(dst.y)
            if act.endswith("_UP"):
                rise = s_y - d_y                     # 上行量（正 = 向上）
                return self.TP_MIN_INTERVAL <= rise <= self.tp_distance_px
            if act.endswith("_DOWN"):
                drop = d_y - s_y                     # 下行量（正 = 向下）
                return -20.0 <= drop                 # 下行瞬移不设上限（重力免费）
            if act.endswith(("_LEFT", "_RIGHT")):
                if lx is None:
                    return False
                dx = abs(float(lx) - float(tx))
                return (self.TP_MIN_INTERVAL <= dx <= self.tp_distance_px
                        and abs(d_y - s_y) <= 80.0)   # 横向瞬移允许小高差
            return False
        except Exception:
            return False

    @staticmethod
    def _surf_of(node, x) -> float:
        """节点在 x 处的真实支撑面 y（`surface_y_at` 异常时退回节点代表 y）。"""
        if x is not None:
            try:
                return float(node.surface_y_at(float(x)))
            except Exception:
                pass
        return float(node.y)

    # ---------------- 生命周期 ----------------
    def start(self, target_pid: int):
        now = time.perf_counter()
        self.target_pid = int(target_pid)
        self.done = self.ok = False
        self.path = []
        self.edge = None
        self.climb = None
        self.stats = PathStats(started_at=now)
        # C-207：新目标 → 切层惩罚（依赖 target_pid）全部重算
        self._pen_cache.clear()
        self._walk_dev_streak = 0
        self._goto("PLAN", now)
        self._map_probe_at = 0.0
        self._map_now = None
        self._map_id0 = None
        self._stop_probe = False
        if self.map_probe is not None:
            import threading
            try:
                self._map_id0 = self.map_probe()
                self._map_now = self._map_id0
            except Exception:
                self._map_id0 = None
            def _probe_loop():
                while not self._stop_probe:
                    try:
                        self._map_now = self.map_probe()
                    except Exception:
                        pass
                    time.sleep(3.0)
            th = threading.Thread(target=_probe_loop, daemon=True, name="map-probe")
            th.start()
        self.log(f"[pathfsm] 启动 → 目标平台 #{target_pid}")

    def abort(self, why: str = ""):
        self._release_all()
        self.done = True
        self.ok = False
        self.state = "FAIL"
        self.log(f"[pathfsm] 中止 {why}")

    def _release_all(self):
        # 必须包含 down 与 jump_key：否则 DOWN_JUMP 失败/中止时 down 会粘住（角色一直趴在地上）
        keys = ["left", "right", "up", "down",
                getattr(self.rc, "jump_key", "space"), "space", "alt"]
        # C-287：瞬移/传送相位中止时不能粘键
        if getattr(self, "tp_key", ""):
            keys.append(self.tp_key)
        for k in dict.fromkeys(keys):
            try:
                self.rc.drv.key_up(k)
            except Exception:
                pass
        self._walk_dir = None
        self._jump_aim = None
        self._walk_mode = "drive"
        self._walk_stalls = 0
        self._walk_off_since = None
        self._walk_off_pid = None
        self._plan_rope_key = None
        self._plan_rope_y = None
        self._stuck_jump_until = 0.0
        self._sj_dir = None
        self._sj_jump_down = False
        self._sj_jump_released = False
        self._wall_bump_x0 = None
        self._wall_bump_at = 0.0
        self._wall_bump_dir = None
        self._wall_pull_until = 0.0

    # ---------------- 主 tick ----------------
    def tick(self, now: Optional[float] = None):
        now = now or time.perf_counter()
        t0 = time.perf_counter()
        # C-208：本 tick 的相位分段计时（上层 `ControlWorker` 会读走，
        # 打进 `[control] 最慢tick=…[相位=CLIMB(130ms)]`）
        self.prof = {}
        try:
            self._tick_inner(now)
        finally:
            cost = (time.perf_counter() - t0) * 1000.0
            self.prof["total"] = cost
            self.stats.ticks += 1
            if cost > self.stats.max_tick_ms:
                self.stats.max_tick_ms = cost
        return self.state

    def _prof_phase(self, name: str, fn, now: float):
        """跑一个相位处理函数并记录耗时（异常也要记录，不能吞掉计时）。"""
        t = time.perf_counter()
        try:
            fn(now)
        finally:
            d = (time.perf_counter() - t) * 1000.0
            self.prof[name] = self.prof.get(name, 0.0) + d

    def _tick_inner(self, now: float):
        st = self.state
        if st in ("IDLE", "DONE", "FAIL"):
            return
        # 地图切换（走到传送入口）→ 视为到达（**限频**：detect_map_id 是 OCR，1.5s/次）
        if self.map_probe is not None and st != "PLAN":
            mid = self._map_now
            if mid is not None and self._map_id0 is not None and mid != self._map_id0:
                self.log("[pathfsm] 地图已切换（传送入口）→ 完成")
                self._finish(True)
                return
        # C-233：**单边全局兜底 EDGE_TIMEOUT**。相位内部的超时（WALK_TIMEOUT=12s 等）
        # 一旦被某个无条件 return 的分支绕过，整条边会无限拖时间
        # （`_run_c232.log` 的 21→25 卡了近 12 分钟）。这里做最后一道闸。
        if st in ("WALK", "JUMP", "VERIFY", "TELEPORT", "PORTAL") \
                and getattr(self, "edge", None) is not None:
            if (now - float(getattr(self, "t_state", now))) > self.EDGE_TIMEOUT:
                self._fail_edge(now, f"{st} 相位超时 {self.EDGE_TIMEOUT:.0f}s（全局兜底）")
                return
        if st == "PLAN":
            self._prof_phase("PLAN", self._tick_plan, now)
        elif st == "WALK":
            self._prof_phase("WALK", self._tick_walk, now)
        elif st == "CLIMB":
            if self._tick_rope_down(now):
                return
            self._prof_phase("CLIMB", self._tick_climb, now)
        elif st == "JUMP":
            self._prof_phase("JUMP", self._tick_jump, now)
        elif st == "TELEPORT":
            self._prof_phase("TELEPORT", self._tick_teleport, now)
        elif st == "PORTAL":
            self._prof_phase("PORTAL", self._tick_portal, now)
        elif st == "STUCK_JUMP_WAIT":
            self._prof_phase("STUCK_JUMP_WAIT", self._tick_stuck_jump_wait, now)
        elif st == "VERIFY":
            self._prof_phase("VERIFY", self._tick_verify, now)

    STUCK_JUMP_HOLD_SEC = 0.085
    STUCK_JUMP_STAGGER_SEC = 0.025
    STUCK_JUMP_WAIT_SEC = 0.38
    WALL_BUMP_SEC = 0.70
    WALL_BUMP_PX = 5.0
    WALL_PULL_BACK_SEC = 0.20

    def _start_stuck_jump(self, now: float, dir_key: Optional[str],
                          return_state: str = "WALK", reason: str = "") -> None:
        """C-383：启动非阻塞脱困原子跳并进入 `STUCK_JUMP_WAIT`（0.38s 内禁止被重规划掐断）。"""
        self._release_walk_key()
        dk = dir_key if dir_key in ("left", "right") else None
        self._sj_dir = dk
        if dk is not None:
            try:
                self.rc.drv.key_down(dk)
            except Exception:
                pass
            self._walk_dir = dk
            self._last_walk_dir = dk
            self._sj_jump_at = float(now) + float(self.STUCK_JUMP_STAGGER_SEC)
            self._sj_dir_up_at = float(now) + float(self.WALK_RECOVER_JUMP)
        else:
            self._sj_jump_at = float(now)
            self._sj_dir_up_at = 0.0
        self._sj_jump_down = False
        self._sj_jump_up_at = 0.0
        self._sj_jump_released = False
        self._sj_return_state = str(return_state or "WALK")
        self._stuck_jump_until = float(now) + float(self.STUCK_JUMP_WAIT_SEC)
        self.log(
            f"[pathfsm] {reason or '脱困小跳'} → 原子跳 {dk or '原地'}（保护窗 {self.STUCK_JUMP_WAIT_SEC:.2f}s）"
        )
        self._goto("STUCK_JUMP_WAIT", now)

    def _tick_stuck_jump_wait(self, now: float) -> None:
        """C-383：STUCK_JUMP_WAIT 原子保护窗（按最小脉宽 85ms / 错峰 25ms 执行并屏蔽中途重规划）。"""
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
            self._release_walk_key()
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
            self._release_walk_key()
            self._sj_dir = None
        self._stuck_jump_until = 0.0
        wp = self._world()
        self._walk_mode = "drive"
        if wp is not None:
            self._walk_last_x = wp[0]
        self._walk_progress_at = float(now)
        self._wall_bump_x0 = None
        self._wall_bump_at = float(now)
        self._goto(getattr(self, "_sj_return_state", "WALK"), now)

    def _finish(self, ok: bool):
        self._stop_probe = True
        self._release_all()
        if self.climb is not None:
            try:
                self.climb.abort("path finish")
            except Exception:
                pass
            self.climb = None
        self.ok = bool(ok)
        self.done = True
        self.state = "DONE" if ok else "FAIL"
        self.stats.finished_at = time.perf_counter()
        self.log(f"[pathfsm] 结束 ok={ok} 步数={self.stats.edges_done} 重规划={self.stats.replans} "
                 f"偏离={self.stats.walk_deviations} 脱困={self.stats.stall_recoveries} "
                 f"快速失败={self.stats.early_fails} 落点偏差={self.stats.landing_devs} "
                 f"tick 最大={self.stats.max_tick_ms:.2f}ms")
        if self.rl:
            self.rl.log("pathfsm_done", ok=ok, edges=self.stats.edges_done,
                        replans=self.stats.replans, max_tick_ms=round(self.stats.max_tick_ms, 2),
                        position_plans=self.stats.position_plans,
                        walk_deviations=self.stats.walk_deviations,
                        stall_recoveries=self.stats.stall_recoveries,
                        early_fails=self.stats.early_fails,
                        landing_devs=self.stats.landing_devs)

    # ---------------- PLAN ----------------
    def _on_ladder_for_plan(self, wp) -> bool:
        """C-305：判断角色是否正挂在某根梯绳上（有世界坐标但不在任何平台面上）。"""
        if wp is None or self.graph is None:
            return False
        try:
            wx, wy = float(wp[0]), float(wp[1])
        except (TypeError, ValueError, IndexError):
            return False
        _lrs = getattr(self.graph, "ladder_ropes", None) or ()
        if isinstance(_lrs, dict):
            _lrs = _lrs.values()
        for lr in _lrs:
            try:
                lx = float(getattr(lr, "x", 0.0))
                ly1 = float(getattr(lr, "y1", 0.0))
                ly2 = float(getattr(lr, "y2", 0.0))
                lo_y, hi_y = (ly1, ly2) if ly1 <= ly2 else (ly2, ly1)
                if abs(wx - lx) <= 32.0 and (lo_y - 35.0) <= wy <= (hi_y + 35.0):
                    return True
            except (TypeError, ValueError):
                continue
        return False

    def _tick_plan(self, now: float):
        wp = self._world()
        # C-228：重规划时沿用"上一次稳定平台"做滞回，避免在接缝处来回改计划
        cur = self._pid(wp, prefer_pid=getattr(self, "_stable_pid", None))
        if cur is None:
            # C-305：挂绳脱困 —— 有世界坐标且就在某根梯绳上（例如上次爬绳超时/重启时
            # 仍悬在半空），不再干等 6s 中止，而是直接按住 ↑/↓ 爬完离绳再规划。
            if wp is not None and (now - self.t_state) >= 0.6 and self._on_ladder_for_plan(wp):
                _held_rk = getattr(self, "_plan_rope_key", None)
                if not _held_rk:
                    _want_key = "up"
                    try:
                        _tn = (getattr(self.graph, "nodes", None) or {}).get(int(self.target_pid))
                        if _tn is not None:
                            _ty = float(_tn.surface_y_at(float(wp[0])) if hasattr(_tn, "surface_y_at")
                                        else getattr(_tn, "y", wp[1]))
                            if _ty > float(wp[1]) + 40.0:
                                _want_key = "down"
                    except Exception:
                        _want_key = "up"
                    try:
                        self.rc.drv.key_down(_want_key)
                    except Exception:
                        pass
                    self._plan_rope_key = _want_key
                    self._plan_rope_y = float(wp[1])
                    self.t_state = now
                    self.log(f"[pathfsm] PLAN 检测到挂在梯绳上 world=({wp[0]:.0f},{wp[1]:.0f}) → 按住 {_want_key} 爬离梯绳")
                else:
                    # 只要 y 仍在持续变化（≥8px），刷新超时基线让长梯能爬到顶
                    _py0 = getattr(self, "_plan_rope_y", None)
                    if _py0 is not None and abs(float(wp[1]) - float(_py0)) >= 8.0:
                        self._plan_rope_y = float(wp[1])
                        self.t_state = now
            # C-326：把"为什么拿不到平台"分开讲清楚——`wp is None`（视觉没给坐标）
            # 与 `wp` 有值但 `platform_of` 认不出平台，排查方向完全不同。
            try:
                if wp is None:
                    _pdet = "wp=None（视觉未提供世界坐标）"
                else:
                    _pdet = (f"wp=({float(wp[0]):.0f},{float(wp[1]):.0f}) 但未匹配到平台"
                             f"（anchor_pid={getattr(self, '_stable_pid', None)}）")
            except Exception:
                _pdet = "wp=?"
            if now - self.t_state > 6.0:
                if getattr(self, "_plan_rope_key", None):
                    self._release_all()
                self.abort(f"规划阶段拿不到世界坐标（{_pdet}）")
            elif now - self.t_state > 1.0 \
                    and now >= getattr(self, "_plan_wait_log_at", 0.0):
                # C-286：PLAN 等待期节流播报（2s 一次），操作员能看到"在等定位"，
                # 不再是静默 6s 后一条中止——配合 _snapshot_world 的 PLAN 宽限。
                self._plan_wait_log_at = now + 2.0
                self.log(f"[pathfsm] PLAN 等待世界坐标…（已等 {now - self.t_state:.1f}s，{_pdet}）")
            return
        if getattr(self, "_plan_rope_key", None):
            try:
                self.rc.drv.key_up(self._plan_rope_key)
            except Exception:
                pass
            self._plan_rope_key = None
            self._plan_rope_y = None
        if cur == self.target_pid:
            self.log(f"[pathfsm] 已在目标平台 #{self.target_pid}")
            self._finish(True)
            return
        path = self._plan_path(cur, wp)
        if not path:
            self.log(f"[pathfsm] #{cur} → #{self.target_pid} 无可行路径")
            self._finish(False)
            return
        self.path = list(path)
        self.stats.replans += 1
        self.log(f"[pathfsm] 规划 #{cur}→#{self.target_pid}：{len(path)} 步 "
                 + " | ".join(str(e.action) for e in path))
        self._next_edge(now)

    PLAN_WARN_MS = 8.0            # 单次寻路超过这个耗时就在日志里点名（40Hz 只有 25ms）

    def _plan_path(self, cur: int, wp) -> List:
        _t0 = time.perf_counter()
        route = self._plan_path_inner(cur, wp)
        _ms = (time.perf_counter() - _t0) * 1000.0
        self.stats.plan_ms_total += _ms
        self.stats.plan_calls += 1
        self.prof["plan"] = self.prof.get("plan", 0.0) + _ms
        if _ms >= self.PLAN_WARN_MS:
            self.stats.plan_slow += 1
            self.log(f"[pathfsm] 寻路耗时 {_ms:.1f}ms（{cur}→{self.target_pid}，"
                     f"{len(route)} 步；40Hz 预算 25ms）")
        return route

    def _plan_path_inner(self, cur: int, wp) -> List:
        """C-198：带当前横坐标的寻路。

        同一长平台的不同落点不是同一状态：`find_path` 会把"从平台左端走到
        右端"当成零成本，于是经常选出一条"先跳上箱子、再跳回来"的反直觉
        路线。`find_path_from_position` 会把起跳前的行走、落点到下一跳的
        行走都按速度折算成时间，配合 `edge_penalty` 的切层惩罚才真正闭环。
        """
        cur_x: Optional[float] = None
        if wp is not None:
            try:
                cur_x = float(wp[0])
            except Exception:
                cur_x = None
        planner = getattr(self.graph, "find_path_from_position", None)
        if cur_x is not None and callable(planner):
            try:
                route = planner(cur, cur_x, self.target_pid,
                                edge_penalty_fn=self.edge_penalty,
                                allow_portal=self.allow_portal) or []
                if route:
                    self.stats.position_plans += 1
                    return route
                # 位置寻路无解不代表无路：它按 (平台, x) 建状态空间，理论上是
                # 超集，但防御性回退一次，避免图实现的边界 bug 让整条链路失败。
                self.log("[pathfsm] 位置寻路无解 → 回退 find_path 复核")
            except TypeError:
                # 测试桩/旧图实现没有 allow_portal 形参
                try:
                    route = planner(cur, cur_x, self.target_pid,
                                    edge_penalty_fn=self.edge_penalty) or []
                    if route:
                        self.stats.position_plans += 1
                        return route
                except Exception as exc:
                    self.log(f"[pathfsm] find_path_from_position 不可用（{exc}）→ 回退 find_path")
            except Exception as exc:      # 图实现不支持位置寻路 → 退回旧接口
                self.log(f"[pathfsm] find_path_from_position 不可用（{exc}）→ 回退 find_path")
        try:
            return self.graph.find_path(cur, self.target_pid,
                                        edge_penalty_fn=self.edge_penalty,
                                        allow_portal=self.allow_portal) or []
        except TypeError:
            return self.graph.find_path(cur, self.target_pid,
                                        edge_penalty_fn=self.edge_penalty) or []

    def _next_edge(self, now: float):
        # C-205：切边时无条件清一次 down（DOWN_JUMP 的各个中途分支都可能提前
        # 离开 JUMP 相位），防止"残留下趴键"让下一条 WALK 变成蹲着挪。
        try:
            self.rc.drv.key_up("down")
        except Exception:
            pass
        # C-233：**切边必须清掉脉冲状态**。`_pulse_key` 残留会让下一条边一开始就
        # "像在按键"，脉冲闭环永远等不到 `_pulse_ready_at`，或残留键把角色一直推着走
        # （`_run_c232.log` 的 21→25 卡 12 分钟）。
        try:
            if getattr(self, "_pulse_key", None):
                self.rc.drv.key_up(self._pulse_key)
        except Exception:
            pass
        self._pulse_key = None
        self._pulse_up_at = 0.0
        self._pulse_ready_at = 0.0
        self._pulse_logged = False
        self._walk_last_d_sign = 0        # C-235：临跳点反转跟踪
        self._walk_reversals = 0
        # C-234：**窄台/短台落地后强制泄速**。刚跳完落在 <120px 的短台上时，
        # 残余横速还在，直接连跳会带着惯性冲下台（`_run_c233.log` 连续短台横跳掉层）。
        # 这里给 180ms 全松键静置窗口，`_tick_walk` 里先等它。
        try:
            _done_edge = getattr(self, "edge", None)
            _done_act = str(getattr(_done_edge, "action", "") or "")
            _done_from = getattr(_done_edge, "from_id", None)
            _narrow_dep = False
            _land_wide = False
            if _done_act.startswith("JUMP") and not _done_act.startswith("JUMP_CLIMB") and _done_from is not None:
                _nodes = getattr(self.graph, "nodes", None) or {}
                _nd = _nodes.get(int(_done_from))
                _w = None if _nd is None else float(_nd.x_max) - float(_nd.x_min)
                _narrow_dep = bool(self._is_narrow_platform(_done_from)
                                   or (_w is not None and _w < 120.0))
                # C-290：**落点是宽台（≥160px）就不用"泄速静置"** —— 宽台有足够
                # 台面吸收残余横速，硬静置 0.18s 只是让连跳看起来一顿一顿的。
                # 只有「窄台 → 窄台」才保留完整 `NARROW_DEPART_SETTLE`。
                _to = getattr(_done_edge, "to_id", None)
                _td = _nodes.get(int(_to)) if _to is not None else None
                _tw = None if _td is None else float(_td.x_max) - float(_td.x_min)
                _land_wide = bool(_tw is not None and _tw >= self.NARROW_LAND_WIDE_PX)
            if _narrow_dep and not _land_wide:
                self._settle_until = now + self.NARROW_DEPART_SETTLE
                self._release_jump_keys()
                self.log(f"[pathfsm] 刚在窄台 #{_done_from} 落地 → 松键静置 "
                         f"{self.NARROW_DEPART_SETTLE*1000:.0f}ms 泄速后再走位")
            else:
                if _narrow_dep and _land_wide:
                    self.log(f"[pathfsm] 落点是宽台（#{getattr(_done_edge, 'to_id', '?')} "
                             f"宽 {_tw:.0f}px）→ 跳过泄速静置，直接走位")
                self._settle_until = 0.0
        except Exception:
            self._settle_until = 0.0
        self._dj_down_at = 0.0
        if not self.path:
            self._finish(True)
            return
        self.edge = self.path[0]
        act = str(getattr(self.edge, "action", ""))
        self._goto("WALK", now)
        self._walk_last_x = None
        self._walk_progress_at = now
        self._walk_mode = "drive"
        self._walk_stalls = 0
        self._walk_best_d = None
        self._drift_last = None          # C-327：漂移检测基线（每段走位重起算）
        self._drift_fast = 0
        self._wrong_way_at = None
        self._wrong_way_dir = None
        self._walk_off_pid = None
        self._walk_off_since = None
        self._wall_bump_x0 = None
        self._wall_bump_at = float(now)
        self._wall_bump_dir = None
        self._wall_pull_until = 0.0
        self._wall_pull_done_dir = None
        # C-207：新边 → 辨识抖动日志与"起跳重按"计数都归零
        self._walk_sib_logged = False
        self._verify_sib_logged = False
        self._jump_retry = 0
        self._edge_fix_tries = 0        # C-289：崖边退回安全区的尝试次数
        self._edge_walkback_tries = 0   # C-291：崖边越界 → 回 WALK 重走次数
        self._rev_walkback = 0          # C-292：临跳点越界 → 台内退回次数
        self._jump_y0 = None
        self._jump_y_lo = None
        self._jump_y_hi = None
        self._jump_takeoff_wx = None
        self._jump_brake_at = 0.0
        self._jump_brake_key = None
        self._jump_brake_done = False
        if act.startswith("JUMP_CLIMB"):
            tx = float(getattr(self.edge, "trigger_x", 0.0) or 0.0)
        else:
            tx = getattr(self.edge, "takeoff_x", None)
            tx = float(getattr(self.edge, "trigger_x", tx) if tx is None else tx)
        if act in ("WALK_LEFT_DROP", "WALK_RIGHT_DROP"):
            # 走出边缘自然下落：目标点要越过边缘，否则角色会停在边缘原地起跳
            step = self.WALK_DROP_PAST_PX if act == "WALK_RIGHT_DROP" else -self.WALK_DROP_PAST_PX
            tx += step
        else:
            # C-205c：起跳/抓绳点留在出发平台的安全区内（别贴边起跳）
            tx = self._clamp_takeoff(tx, getattr(self.edge, "from_id", None))
        self._walk_target = tx

    def _lateral_target_span(self):
        """C-230：返回 (目标横向距离 dx, 目标平台宽度)。拿不到给 None。"""
        try:
            _to = getattr(self.edge, "to_id", None)
            _node = (getattr(self.graph, "nodes", None) or {}).get(_to)
            _to_w = None if _node is None else float(_node.x_max) - float(_node.x_min)
        except (TypeError, ValueError):
            _node, _to_w = None, None
        _dx = None
        try:
            _lx = getattr(self.edge, "landing_x", None)
            _x0 = getattr(self, "_jump_takeoff_wx", None)
            if _lx is not None and _x0 is not None:
                _dx = abs(float(_lx) - float(_x0))
            elif _node is not None:
                _wp = self._world()
                if _wp is not None:
                    _dx = abs((float(_node.x_min) + float(_node.x_max)) / 2.0 - float(_wp[0]))
        except (TypeError, ValueError):
            _dx = None
        return _dx, _to_w

    def _scaled_air_sec(self) -> float:
        """C-230：依 `dx` 缩放空中横向保持时长（避免近台漂过头）。"""
        _dx, _to_w = self._lateral_target_span()
        if _dx is None:
            return float(self.JUMP_AIR)
        if _to_w is not None and _to_w < 45.0:
            _dx = min(_dx, 45.0)          # 窄目标一律当"近跳"处理
        if _dx <= 45.0:
            return float(self.JUMP_AIR_NEAR)
        if _dx <= 75.0:
            return float(self.JUMP_AIR_MID)
        return float(self.JUMP_AIR)

    def _clamp_takeoff(self, tx: float, from_id) -> float:
        """C-205c：把起跳点夹进出发平台的「边界内 WALK_EDGE_MARGIN」。

        为什么要夹：WALK 用"差量按键 + 惯性收尾"，到点后角色还会滑 ~45px
        （`logs/_run_c205d.log` 15:16:21 `x=379 目标=334`，`#5` 右沿 359）。
        贴边起跳 → 角色先冲出边缘掉进台间缝隙，起跳键根本没机会生效，
        表现就是"5→4 永远掉回 #1"。
        太窄的台（箱子/矮台，宽度 < 2×margin）不夹，否则没地方站。
        """
        node = (getattr(self.graph, "nodes", None) or {}).get(from_id)
        if node is None:
            return tx
        try:
            lo = float(node.x_min) + self.WALK_EDGE_MARGIN
            hi = float(node.x_max) - self.WALK_EDGE_MARGIN
            tx = float(tx)
        except Exception:
            return tx
        # C-221：`JUMP_LEFT` / `JUMP_RIGHT` 要保留跳距 —— 用 50px 内缩会把起跳点
        # 推到离边沿 50px，窄台/紧边就跳不过去（对齐 SKILL Phase 3 的 8.5~11.5px 崖边安全距）。
        _act = str(getattr(getattr(self, "edge", None), "action", "") or "")
        if _act.startswith(("JUMP_LEFT", "JUMP_RIGHT")):
            _m = min(self.WALK_EDGE_MARGIN, 10.0)
            lo = float(node.x_min) + _m
            hi = float(node.x_max) - _m
        if hi >= lo:
            _tx_clamped = max(lo, min(hi, tx))
            # C-293：斜坡复核（测试桩只挂了本方法时跳过，保持老单测可用）
            _slope_fn = getattr(self, "_slope_raise_takeoff", None)
            if _slope_fn is None:
                return _tx_clamped
            return _slope_fn(node, _tx_clamped, tx)
        # C-209：窄台（宽度 < 2×WALK_EDGE_MARGIN）按比例内缩，**至少保留 10px**，
        # 否则起跳点会贴在台沿（SKILL.md Phase 3：8.5~11.5px 安全边距）。
        try:
            width = float(node.x_max) - float(node.x_min)
        except Exception:
            return tx
        if width <= 0:
            return tx
        margin = max(10.0, min(self.WALK_EDGE_MARGIN, width * 0.15))
        lo2 = float(node.x_min) + margin
        hi2 = float(node.x_max) - margin
        if hi2 < lo2:                      # 极窄：取平台中心
            return (float(node.x_min) + float(node.x_max)) / 2.0
        return max(lo2, min(hi2, tx))

    SLOPE_TAKEOFF_DY = 8.0        # C-293：两端表面高差 > 此值 → 认为该平台是斜坡

    def _slope_raise_takeoff(self, node, tx: float, tx_orig: float) -> float:
        """C-293：斜坡上 `JUMP_UP` 的起跳点复核。

        `WALK_EDGE_MARGIN`(50px) 内缩是为了防"贴边起跳冲出台沿"，但在斜坡上它会把
        起跳点推到**坡的下方**：脚面更低 → 到目标平台的抬升高度变大，甚至超过
        `peak_height()`，于是这一跳物理上就到不了（实机表现为 JUMP_UP 反复
        `Y幅度=0px/16px`、来回重规划）。这里在"抬升高度已接近跳跃顶点"时，
        改挑一个仍距台沿 ≥12px、但表面更高的有效起跳点。
        """
        _act = str(getattr(getattr(self, "edge", None), "action", "") or "")
        if not _act.startswith("JUMP_UP"):
            return tx
        try:
            _lo_e = float(node.x_min) + 12.0
            _hi_e = float(node.x_max) - 12.0
        except (TypeError, ValueError, AttributeError):
            return tx
        if _hi_e <= _lo_e:
            return tx
        tx = max(_lo_e, min(_hi_e, float(tx)))
        try:
            y_lo = float(node.surface_y_at(_lo_e))
            y_hi = float(node.surface_y_at(_hi_e))
        except Exception:                                  # noqa: BLE001
            return tx
        if abs(y_lo - y_hi) <= self.SLOPE_TAKEOFF_DY:      # 不是斜坡
            return tx
        try:
            y_here = float(node.surface_y_at(tx))
            y_orig = float(node.surface_y_at(float(tx_orig)))
        except Exception:                                  # noqa: BLE001
            return tx
        # 内缩没把起跳点挪到明显更低的坡段 → 保持原样
        if y_here - y_orig <= 20.0:
            return tx
        nodes = getattr(self.graph, "nodes", None) or {}
        dst = nodes.get(getattr(getattr(self, "edge", None), "to_id", None))
        lx = getattr(getattr(self, "edge", None), "landing_x", None)
        try:
            from src.engine.jump_model import peak_height
            peak = float(peak_height())
            d_y = (float(dst.surface_y_at(float(lx)))
                   if (dst is not None and lx is not None) else None)
        except Exception:                                  # noqa: BLE001
            return tx
        if d_y is None or peak <= 0.0:
            return tx
        if (y_here - d_y) < peak * 0.85:                   # 抬升还宽裕 → 不折腾
            return tx
        up_dir = -1.0 if y_lo < y_hi else 1.0              # 朝表面更高（y 更小）一侧
        for step in (10.0, 20.0, 32.0, 44.0):
            cand = max(_lo_e, min(_hi_e, tx + up_dir * step))
            try:
                y_c = float(node.surface_y_at(cand))
            except Exception:                              # noqa: BLE001
                continue
            if y_c >= y_here - 6.0:                        # 没更高（或已到坡顶）
                continue
            self.log(f"[pathfsm] 斜坡内缩把起跳点推到更低处（表面 {y_here:.0f}→"
                     f"原 {y_orig:.0f}，抬升 {y_here - d_y:.0f}px ≈ 顶点 {peak:.0f}px）"
                     f"→ 起跳点 x {tx:.0f}→{cand:.0f}（表面 {y_c:.0f}，距台沿 "
                     f"{min(cand - _lo_e + 12.0, _hi_e - cand + 12.0):.0f}px）")
            return cand
        return tx

    # ---------------- WALK ----------------
    def _is_narrow_platform(self, pid) -> bool:
        """C-213：该平台是否窄台（宽度 < 60px）。"""
        node = (getattr(self.graph, "nodes", None) or {}).get(pid)
        if node is None:
            return False
        try:
            return (float(node.x_max) - float(node.x_min)) < 60.0
        except (TypeError, ValueError):
            return False

    def _pulse_tick(self, now: float) -> None:
        """到点松掉脉冲键。"""
        if getattr(self, "_pulse_key", None) and now >= getattr(self, "_pulse_up_at", 0.0):
            try:
                self.rc.drv.key_up(self._pulse_key)
            except Exception:
                pass
            self._pulse_key = None

    def _start_rope_down(self, now: float):
        """C-219：`CLIMB_ROPE_DOWN` —— 按住 `down` 沿绳下降，非阻塞。

        进入 CLIMB 相位，用 `_rope_down_until` 做时长上限；`VERIFY` 核对是否落到 to_id。
        """
        self._release_walk_key()
        rope_world_x = float(getattr(self.edge, "trigger_x", 0.0) or 0.0)
        try:
            self.rc.drv.key_down("down")
        except Exception:
            pass
        self._rope_down_key = "down"
        # 绳长未知：给 2.4s 上限（层距 64px / 下绳速度 ≈ 100px/s，留足余量）
        self._rope_down_until = now + 2.4
        self.log(f"[pathfsm] 下绳 #{getattr(self.edge, 'ladder_id', None)} "
                 f"x={rope_world_x:.0f} → 按住 ↓（上限 2.4s）")
        self._goto("CLIMB", now)

    def _tick_rope_down(self, now: float) -> bool:
        """返回 True 表示仍在下绳。"""
        until = float(getattr(self, "_rope_down_until", 0.0))
        if until <= 0.0:
            return False
        if now >= until:
            try:
                self.rc.drv.key_up("down")
            except Exception:
                pass
            self._rope_down_key = None
            self._rope_down_until = 0.0
            self.log("[pathfsm] 下绳到时 → VERIFY 核对落点")
            self._goto("VERIFY", now)
            return True
        return True

    def _tick_walk(self, now: float):
        if (self.state == "STUCK_JUMP_WAIT"
                or now < float(getattr(self, "_stuck_jump_until", 0.0) or 0.0)):
            self._tick_stuck_jump_wait(now)
            return
        self._pulse_tick(now)
        # C-234：窄台落地泄速窗口内 → 全松键静置（不发任何方向键）
        if now < float(getattr(self, "_settle_until", 0.0)):
            self._release_walk_key()
            return
        if getattr(self, "_walk_grace_until", 0.0) <= 0.0:
            self._walk_grace_until = now + self.WALK_LAND_GRACE
        wp = self._world()
        if wp is None:
            # C-226：**无坐标快速失败**。`_run_153439.log` 里锚点源 `none:75`（视觉整段丢失）时，
            # 每条边都要空转到超时（实测一次 2 分钟无进展）。这里 2.5s 拿不到坐标就止损，
            # 交回上层重规划（同时让 on_loc_freeze 自愈有机会介入）。
            if now - self.t_state > self.WALK_NO_COORD_SEC:
                self._fail_edge(now, "走位期间无坐标")
            return
        edge = self.edge
        act = str(getattr(edge, "action", ""))
        from_id = getattr(edge, "from_id", None)
        walk_drop = act in ("WALK_LEFT_DROP", "WALK_RIGHT_DROP")
        # 平走粘性锁：未主动按跳跃键时，平台判定优先沿用本条边的出发平台。
        # `resolve_platform` 只在残差 25px 内沿用（≈小地图量化抖动），真掉层
        # （本图最小层距 64px）依然会立刻切到新平台。
        pid = self._pid(wp, prefer_pid=from_id) if from_id is not None else self._pid(wp)
        if pid is not None:
            # C-228：记录"稳定平台"，供下一次 PLAN 做滞回（接缝处不要来回改计划）
            if getattr(self, "_stable_pid", None) == int(pid):
                pass
            else:
                self._stable_pid = int(pid)
        self._note_wx(now, wp[0])
        # C-327：坐标漂移/越走越远 → 松键 + 请求重定位 + 交回 PLAN（绝不单向死走撞墙）
        if self._walk_drift_guard(now, wp):
            return
        # C-364：WALK 走廊微修 —— 非掉层边临近崖沿且被余速/按键推向外侧时提前轻退回安全带
        if (not walk_drop and getattr(self, "_walk_mode", "drive") == "drive"
                and self._corridor_micro_fix(now, wp, edge)):
            return
        # C-207：观测滞后补偿。方向键按住时真实位置比 `wp[0]` 超前 v*obs_lag，
        # 而"到位→起跳"之间还有 0.16s 停稳 + 按键下发延迟。真机 JUMP_UP 的
        # 起跳点系统性偏 31~48px（#1→#5 计划 331 实际 289），就是拿滞后坐标
        # 判"到位"、人其实已经滑过起跳点造成的。
        wx_est = float(wp[0])
        # C-235：刚松键（`_walk_dir` 从按住切到 None）时，前馈不能**立刻消失** ——
        # 否则 `wx_est` 会瞬间回退 ~14px，残差反号 → 触发一次反向补步（乒乓）。
        # 这里用 `_walk_idle_dir` 在松键后继续沿用 0.15s 的方向前馈。
        _ff_dir = self._walk_dir
        if _ff_dir is None:
            _idle_at = float(getattr(self, "_walk_idle_at", 0.0))
            if _idle_at and (now - _idle_at) <= 0.15:
                _ff_dir = getattr(self, "_walk_idle_dir", None)
        if _ff_dir is not None:
            sign = 1.0 if _ff_dir == "right" else -1.0
            wx_est += sign * self.WALK_SPEED * self.WALK_OBS_LAG
        d = self._walk_target - wx_est
        # C-235：**临近窗口内的符号翻转计数**（>28px 的来回是正常走位，不计）
        _sign = 0
        if abs(d) > 1e-6:
            _sign = 1 if d > 0 else -1
        if abs(d) <= 28.0 and _sign != 0:
            _prev_sign = getattr(self, "_walk_last_d_sign", 0)
            if _prev_sign and _sign != _prev_sign:
                self._walk_reversals = int(getattr(self, "_walk_reversals", 0)) + 1
            self._walk_last_d_sign = _sign
        # WALK_*_DROP：走过边缘后平台必然变化，落点由 VERIFY 核对
        if walk_drop and pid is not None and int(pid) == int(getattr(edge, "to_id", -1)):
            self._release_walk_key()
            self.log(f"[pathfsm] 走出边缘已落到 #{pid} → VERIFY")
            self._goto("VERIFY", now)
            return
        # C-213：窄台 + 残差 ≤24px（≈1.5 个地图像素）→ 短脉冲点按逼近。
        # 连续长按在 16px 量化下会反复过冲（101000000 #19 宽仅 ~130px）。
        # C-226：短脉冲精逼近扩展到**所有跳跃边**（原来只给 <60px 窄台）——
        # ≥60px 台面在 `_clamp_takeoff` 只留 10px 崖边距时，长按方向键仍会走下台沿
        # （`_run_c225.log` #27→#20、#24→#15）。窄台→窄台要更精、窄台→宽台可放宽。
        # C-228：**排除爬绳边**（`JUMP_CLIMB*` 不是跳跃，抓绳由 ClimbSession 负责）。
        # 之前 `startswith("JUMP")` 把 `JUMP_CLIMB_ROPE_UP` 也算进来，宽台（如 #1）爬绳前
        # 会走无谓的脉冲碎步，且残差一旦卡在 tol 附近就在"点按↔松开"之间死循环
        # （`_run_c227.log` 全边 12s 走位超时）。
        _act_now = str(getattr(getattr(self, "edge", None), "action", "") or "")
        _is_jump_edge = (_act_now.startswith(("JUMP_UP", "JUMP_LEFT", "JUMP_RIGHT"))
                         and not _act_now.startswith("JUMP_CLIMB"))
        _target_narrow = self._is_narrow_platform(getattr(getattr(self, "edge", None), "to_id", None))
        _pulse_gate = 30.0
        if _is_jump_edge and not walk_drop and not _target_narrow:
            _pulse_gate = 28.0            # 窄台→宽台：允许更早松手（落点余量大）
        # C-228：**已在 WALK_TOL 内就不脉冲**（必须在下面"到位交接"之前返回，否则死循环）
        # C-235：**严格收窄到"跳跃边 + 窄台→窄台"**（`SKILL.md` Phase 3）。
        # 宽台→宽台、窄台→宽台、宽台→窄台 一律跳过脉冲微调 —— 真机上这三种组合
        # 的脉冲只会在临跳点来回碎步（16px 量化下永远进不了 tol）。
        _narrow_ok = bool(_is_jump_edge and self._is_narrow_platform(from_id)
                          and _target_narrow)
        _tol_p = self._walk_tol_now(from_id, _target_narrow)
        if ((abs(d) > _tol_p and abs(d) <= _pulse_gate)
                and _narrow_ok) and not walk_drop:
            # C-233：脉冲前先推进"超时 / 停滞脱困"，否则这里会无条件 return
            # 绕过 WALK_TIMEOUT 与脱困逻辑，把整条边拖到 12 分钟卡死
            # （`_run_c232.log` 的 21→25）。
            if self._walk_deadlock_guard(now, wp, d):
                return
            if now >= getattr(self, "_pulse_ready_at", 0.0):
                key = "right" if d > 0 else "left"
                if getattr(self, "_pulse_key", None) and self._pulse_key != key:
                    self.rc.drv.key_up(self._pulse_key)
                self._release_walk_key()
                hold = 0.06 if abs(d) < 12.0 else 0.08
                self.rc.drv.key_down(key)
                self._pulse_key = key
                self._pulse_up_at = now + hold
                self._pulse_ready_at = now + hold + 0.08      # 点按后短停稳
                if not getattr(self, "_pulse_logged", False):
                    self._pulse_logged = True
                    self.log(f"[pathfsm] 窄台脉冲逼近（残差 {d:+.0f}，点按 {int(hold*1000)}ms + 停稳 80ms）")
            return

        # C-235：临跳点已过冲反转 → 直接提交（不再来回修正）
        if self._walk_reversal_commit(now, d, wp, pid, from_id, walk_drop):
            return
        # 到位 → 交给下一阶段
        _is_climb_edge = (_act_now.startswith("JUMP_CLIMB")
                          or _act_now in ("CLIMB_ROPE_UP", "CLIMB_ROPE", "CLIMB_ROPE_DOWN"))
        _from_narrow = self._is_narrow_platform(from_id)
        _tol_now = self._walk_tol_now(from_id, _target_narrow)
        if _is_climb_edge and not _from_narrow:
            _tol_now = max(_tol_now, 22.0)
            try:
                _src_node = self.graph.nodes.get(from_id) if from_id is not None else None
                _trig_x = float(getattr(self.edge, "trigger_x", 0.0) or 0.0)
                if (bool(getattr(self.rc, "golden_diag_approach", False))
                        and _src_node is not None
                        and (float(_src_node.x_max) - float(_src_node.x_min)) >= 180.0
                        and (_trig_x - float(_src_node.x_min)) >= 65.0
                        and (float(_src_node.x_max) - _trig_x) >= 65.0):
                    # 仅在显式开启 golden_diag_approach 时提前停在 40px 起跳区；
                    # C-375 默认关闭行进间宽台黄金斜跳，恢复 WALK→ALIGN 22px 交接。
                    _tol_now = max(_tol_now, 40.0)
            except Exception:
                pass
        if abs(d) <= _tol_now:
            if walk_drop:
                # C-221：`d` 用的是**带 obs_lag 前馈**的估计位置，提前量在 16px 量化下
                # 会让"还没走出边沿"看起来已经过了，于是提前松键停在原平台/中间层
                # （真机 17→6、16→6、17→1）。这里改用**真实世界 x** 再确认一次。
                _edge_x = float(getattr(self.edge, "takeoff_x", None)
                                or getattr(self.edge, "trigger_x", 0.0) or 0.0)
                _dir = 1.0 if act == "WALK_RIGHT_DROP" else -1.0
                _passed = (float(wp[0]) - _edge_x) * _dir >= 0.0
                _pid_changed = (pid is not None and from_id is not None
                                and int(pid) != int(from_id))
                if not (_passed or _pid_changed):
                    if not getattr(self, "_drop_wait_logged", False):
                        self._drop_wait_logged = True
                        self.log(f"[pathfsm] WALK_DROP 未真正越过边缘"
                                 f"（真实 x={wp[0]:.0f} 边缘={_edge_x:.0f} pid=#{pid}）"
                                 f"→ 继续走，不提前松键")
                    self._walk_dir = "right" if _dir > 0 else "left"
                    try:
                        self.rc.drv.key_down(self._walk_dir)
                    except Exception:
                        pass
                    return
            self._release_walk_key()
            self._walk_mode = "drive"
            if walk_drop:
                # 已经走过边缘：下落是否到位由 VERIFY 核对（不再原地起跳）
                self.log(f"[pathfsm] 走出边缘（x={wp[0]:.0f}）→ VERIFY 核对落点")
                self._goto("VERIFY", now)
                return
            # C-219：`CLIMB_ROPE_UP` / `CLIMB_ROPE_DOWN` 不是跳跃动作！
            # 旧代码只认 `JUMP_CLIMB` 前缀，这两种会掉进 `_tick_jump()` 里
            # 按一次跳键然后判"起跳未触发"→ 整条边白跑。
            if act.startswith("JUMP_CLIMB") or act in ("CLIMB_ROPE_UP", "CLIMB_ROPE"):
                self._start_climb(now)
            elif act == "CLIMB_ROPE_DOWN":
                # 下绳：按住 down 沿绳下滑，由 VERIFY 核对落点（非阻塞、时间戳驱动）
                self._start_rope_down(now)
            else:
                self._dj_stage = 0
                self._dj_retry = 0
                self._goto("JUMP", now)
                self._jump_stage = 0
            return
        # ---- C-198：平台偏离秒级 Replan（掉台 / 误登箱子 / 跳错层后继续走）----
        # 只重规划、**不记边失败**：这是"走到一半被外力或误判带离"，不是这条边
        # 本身不可执行，计入 `_fails` 会把一条好边无辜拉黑。
        if not walk_drop and self._walk_off_hit(now, pid, from_id, wp[0]):
            self._release_walk_key()
            self._walk_mode = "drive"
            self.stats.walk_deviations += 1
            off_sec = now - (self._walk_off_since or now)
            self._walk_off_since = None
            self._walk_off_pid = None
            self._walk_dev_streak += 1
            self.log(f"[pathfsm] WALK 偏离原平台 #{from_id} -> #{pid}（持续 {off_sec:.2f}s，"
                     f"x={wp[0]:.0f} 目标={self._walk_target:.0f}，连续第 "
                     f"{self._walk_dev_streak} 次）→ 立即重规划")
            if self.rl:
                self.rl.log("pathfsm_walk_off", expect=int(from_id), actual=int(pid),
                            x=round(float(wp[0]), 1), target=round(float(self._walk_target), 1),
                            sec=round(off_sec, 3), edge=str(self._edge_key(edge)))
            # C-229：**刚爬完就踩空掉层 → 记"爬升边"的问题，而不是清白重规划**。
            # 真机 `#11→#21` 被认成 `#25`（跨层误判）→ 落地后立刻踩空掉回 `#11` →
            # 重规划又走同一条边，形成无限循环。这里在"刚完成爬升 ≤6s"且
            # "明显掉层（cur.y > from.y + 40）"时给那条爬升边累加惩罚。
            _just_climbed = (getattr(self, "_last_climb_edge_key", None) is not None
                             and (now - float(getattr(self, "_last_climb_at", 0.0))) <= 6.0)
            _cur_node = (getattr(self.graph, "nodes", None) or {}).get(int(pid)) if pid is not None else None
            _from_node = (getattr(self.graph, "nodes", None) or {}).get(int(from_id)) if from_id is not None else None
            _dropped = False
            try:
                _dropped = (_cur_node is not None and _from_node is not None
                            and float(_cur_node.y) > float(_from_node.y) + 40.0)
            except (TypeError, ValueError):
                _dropped = False
            if _just_climbed and _dropped:
                _k = self._last_climb_edge_key
                self._climb_land_fails = getattr(self, "_climb_land_fails", {})
                self._climb_land_fails[_k] = int(self._climb_land_fails.get(_k, 0)) + 1
                self.log(f"[pathfsm] 刚爬完就掉层（#{from_id}→#{pid}，cur.y={getattr(_cur_node, 'y', '?')} "
                         f"> from.y+40）→ 记为爬升落点误判第 {self._climb_land_fails[_k]} 次")
                if self._climb_land_fails[_k] >= 2:
                    self.log(f"[pathfsm] 该爬升边连续 {self._climb_land_fails[_k]} 次落点误判 → "
                             f"加罚并记失败（改道）")
                    self._fails[_k] = max(2, self._fails.get(_k, 0))
                    self._pen_cache.clear()
                    self._climb_land_fails[_k] = 0
                    self._walk_dev_streak = 0
                    self._fail_edge(now, f"爬升落点误判 #{from_id}→#{pid}")
                    return
            if self._walk_dev_streak >= self.MAX_WALK_DEVIATIONS:
                # 换了几次起点还是站不住：这不是"被带离"，而是这条边/这个平台
                # 判定本身不可用 → 交给失败计数把它拉黑，否则会无限重规划。
                self.log(f"[pathfsm] 连续 {self._walk_dev_streak} 次平台偏离仍起不了步 → 记边失败")
                self._walk_dev_streak = 0
                self._fail_edge(now, f"连续偏离 #{from_id}（实际 #{pid}）")
                return
            self._goto("PLAN", now)
            return
        # ---- C-198：分级脱困（先松键短停 / 反向轻退，连续停滞才小跳）----
        # C-292：临跳点越界后向台内的短步收尾（`_walk_reversal_commit` 触发）
        if self._walk_mode == "edgeback":
            if now < self._recover_until:
                return
            self._release_walk_key()
            self._walk_mode = "drive"
            self._walk_last_x = None       # 停滞计时重新起算（退回本身就动了 x）
            self._walk_progress_at = now
            return
        if self._walk_mode == "pause":
            if now < self._recover_until:
                return
            back = "left" if d > 0 else "right"
            self.rc.drv.key_down(back)
            self._walk_dir = back
            self._last_walk_dir = back
            self._recover_until = now + self.WALK_RECOVER_BACK
            self._walk_mode = "back"
            return
        if self._walk_mode == "back":
            if now < self._recover_until:
                return
            self._release_walk_key()
            if self._walk_stalls >= 2:
                key = "right" if d > 0 else "left"
                self._start_stuck_jump(now, key, return_state="WALK",
                                       reason=f"连续停滞 {self._walk_stalls} 次（x={wp[0]:.0f} 目标={self._walk_target:.0f}）")
                return
            self._walk_mode = "drive"
            self._walk_last_x = wp[0]
            self._walk_progress_at = now
            return
        if self._walk_mode == "wall_pull":
            if now < float(getattr(self, "_wall_pull_until", 0.0) or 0.0):
                return
            self._release_walk_key()
            self._walk_mode = "drive"
            self._wall_bump_x0 = None
            self._wall_bump_at = float(now)
            self._walk_last_x = wp[0]
            self._walk_progress_at = now
            self.log("[pathfsm] 反向轻拉完成 → 交回 PLAN 重规划")
            self._goto("PLAN", now)
            return
        # C-383：按住连续方向键但位移 < 5px（撞墙/顶台阶沿）→ 先反向轻拉 ~0.20s 再重规划
        _held_w = self._walk_dir
        if (_held_w in ("left", "right")
                and self._walk_mode == "drive"
                and not walk_drop
                and not _narrow_ok
                and now >= float(getattr(self, "_walk_grace_until", 0.0) or 0.0)):
            if (getattr(self, "_wall_bump_dir", None) != _held_w
                    or getattr(self, "_wall_bump_x0", None) is None
                    or abs(float(wp[0]) - float(self._wall_bump_x0)) >= float(self.WALL_BUMP_PX)):
                self._wall_bump_dir = _held_w
                self._wall_bump_x0 = float(wp[0])
                self._wall_bump_at = float(now)
            elif ((float(now) - float(getattr(self, "_wall_bump_at", now))) >= float(self.WALL_BUMP_SEC)
                  and getattr(self, "_wall_pull_done_dir", None) != _held_w):
                _moved_wb = abs(float(wp[0]) - float(self._wall_bump_x0))
                _dur_wb = float(now) - float(getattr(self, "_wall_bump_at", now))
                _back_wb = "left" if _held_w == "right" else "right"
                _node_wb = (getattr(self.graph, "nodes", None) or {}).get(from_id) if from_id is not None else None
                _room_wb = None
                if _node_wb is not None:
                    try:
                        _room_wb = (
                            (float(_node_wb.x_max) - float(wp[0]))
                            if _back_wb == "right"
                            else (float(wp[0]) - float(_node_wb.x_min))
                        )
                    except (TypeError, ValueError):
                        _room_wb = None
                self._wall_pull_done_dir = _held_w
                self._wall_bump_x0 = None
                self._wall_bump_at = float(now)
                self._release_walk_key()
                if _room_wb is None or _room_wb >= 20.0:
                    try:
                        self.rc.drv.key_down(_back_wb)
                    except Exception:
                        pass
                    self._walk_dir = _back_wb
                    self._last_walk_dir = _back_wb
                    self._walk_mode = "wall_pull"
                    self._wall_pull_until = float(now) + float(self.WALL_PULL_BACK_SEC)
                    self.log(
                        f"[pathfsm] WALK 撞墙/顶边（按住 {_held_w} {_dur_wb:.2f}s 位移 {_moved_wb:.1f}px < 5px）"
                        f"→ 反向轻拉 {_back_wb} {self.WALL_PULL_BACK_SEC * 1000:.0f}ms 后重规划"
                    )
                    return
                self.log(f"[pathfsm] WALK 顶死角落无回拉空间 → 直接重规划")
                self._goto("PLAN", now)
                return
        elif _held_w is None:
            self._wall_bump_dir = None
            self._wall_bump_x0 = None
            self._wall_bump_at = float(now)
        # 停滞判定：只有**实打实地接近目标**才算进展（"反向轻退"不算），
        # 否则脱困第二步永远等不到——轻退本身就会让 x 变化 > 3px。
        ad = abs(d)
        if self._walk_best_d is None:
            self._walk_best_d = ad
        elif ad < self._walk_best_d - 4.0:
            # 真有 >4px 的接近才算进展（小地图量化抖动是 ±1~2px）
            self._walk_best_d = ad
            self._walk_stalls = 0
        if self._walk_last_x is None or abs(wp[0] - self._walk_last_x) > 3.0:
            self._walk_last_x = wp[0]
            self._walk_progress_at = now
        elif now - self._walk_progress_at > self.WALK_STALL_SEC:
            self._walk_stalls += 1
            self.stats.stall_recoveries += 1
            self._release_walk_key()
            self._walk_mode = "pause"
            self._recover_until = now + self.WALK_RECOVER_PAUSE
            self._walk_progress_at = now
            tail = "，随后小跳" if self._walk_stalls >= 2 else "（不盲跳）"
            self.log(f"[pathfsm] 走位停滞第 {self._walk_stalls} 次（x={wp[0]:.0f} "
                     f"目标={self._walk_target:.0f}）→ 松键短停重对齐{tail}")
            return
        if now - self.t_state > self.WALK_TIMEOUT:
            self._fail_edge(now, "走位超时")
            return
        # 差量按键：一次按住一段，靠时间戳收尾（绝不 sleep）
        key = "right" if d > 0 else "left"
        # C-334 / C-369：远距离与宽台近绳连续按住，消除 70px 起步碎步
        if _is_climb_edge and not _from_narrow:
            _walk_pulse_gate = 24.0
        elif not _narrow_ok:
            _walk_pulse_gate = 28.0
        else:
            _walk_pulse_gate = float(self.WALK_PULSE_GATE_PX)
        _far = abs(d) > _walk_pulse_gate
        if _far:
            _started = float(getattr(self, "_walk_long_since", 0.0) or 0.0)
            if self._walk_dir is None:
                _started = now
                self._walk_long_since = now
            elif (now - _started) >= float(self.WALK_MAX_CONTINUOUS):
                # 按太久 → 自然松一下手（80~200ms），不停步、不换向
                self.rc.drv.key_up(self._walk_dir)
                self._walk_dir = None
                self._walk_long_since = 0.0
                self._hold_until = now + self._sample_walk_pause()
                self.log(f"[pathfsm] 连续走位 {self.WALK_MAX_CONTINUOUS:.1f}s → 自然松手 "
                         f"{(self._hold_until - now) * 1000:.0f}ms 再继续")
                return
            if self._walk_dir == key and now < getattr(self, "_hold_until", 0):
                return
            if self._walk_dir == key:
                # 到点只**续期**，不抬键（连续按住，无 up→down 重拍）
                self._hold_until = now + self._sample_walk_long()
                return
            if self._walk_dir is not None:
                self.rc.drv.key_up(self._walk_dir)
            self.rc.drv.key_down(key)
            self._walk_dir = key
            self._last_walk_dir = key
            if _started <= 0.0:
                self._walk_long_since = now
            self._hold_until = now + self._sample_walk_long()
            return
        # —— 近目标：脉冲微调（每次独立采样，下一拍从松键后重新计时）——
        if self._walk_dir is not None and now < getattr(self, "_hold_until", 0):
            return
        if self._walk_dir is not None:
            self.rc.drv.key_up(self._walk_dir)
            self._walk_dir = None
            self._pulse_ready_at = now + self._sample_walk_gap()
        if now < getattr(self, "_pulse_ready_at", 0.0):
            return
        hold = self._sample_walk_pulse(abs(d))
        self.rc.drv.key_down(key)
        self._walk_dir = key
        self._last_walk_dir = key
        self._hold_until = now + hold
        self._walk_long_since = 0.0

    # ---------------- C-334：走位时长采样（全部独立随机） ----------------
    def _sample_walk_long(self) -> float:
        try:
            return float(self._rv(self.WALK_HOLD_LONG[0], self.WALK_HOLD_LONG[1]))
        except Exception:
            return 1.2

    def _sample_walk_pulse(self, dist: float) -> float:
        lo, hi = self.WALK_PULSE_HOLD
        try:
            v = float(self._rv(lo, hi))
        except Exception:
            v = 0.09
        # 残差越大越允许久一点，但仍夹在采样区间内（不做固定 300ms）
        return float(max(lo, min(hi, v * (1.0 + min(1.0, abs(dist) / 70.0) * 0.25))))

    def _sample_walk_gap(self) -> float:
        try:
            return float(self._rv(self.WALK_PULSE_GAP[0], self.WALK_PULSE_GAP[1]))
        except Exception:
            return 0.10

    def _sample_walk_pause(self) -> float:
        try:
            return float(self._rv(0.08, 0.20))
        except Exception:
            return 0.12

    def _rv(self, lo: float, hi: float) -> float:
        import random as _r
        return _r.uniform(float(lo), float(hi))

    def _walk_tol_now(self, from_id=None, target_narrow=None) -> float:
        """C-235：**按平台宽度分级**的到位容差（`SKILL.md` Phase 3）。

        只有「窄台→窄台」需要高精度（16px 量化下 8~10px 已接近极限）；
        其它组合把容差放宽到 14~16px（覆盖 1 个量化像素），避免在临跳点被卡死。
        """
        try:
            _narrow_ok = bool(self._is_narrow_platform(from_id) and target_narrow)
        except Exception:
            _narrow_ok = False
        if _narrow_ok:
            return float(self.WALK_TOL_NARROW)
        return float(self.WALK_TOL_WIDE)

    def _walk_reversal_commit(self, now: float, d: float, wp, pid,
                              from_id, walk_drop: bool) -> bool:
        """C-235：**临跳点过冲反转阻尼**。

        在临近窗口内 `d` 的符号反复翻转 = 已在目标附近来回抖（16px 量化必然如此）。
        只要此刻处于安全起跳区间（没掉层、距崖沿 ≥10px），就**直接提交下一步动作**，
        不再来回反向修正。返回 True 表示本 tick 已提交。
        """
        if walk_drop or wp is None or from_id is None:
            return False
        if not self._is_jump_edge_action():
            return False
        # 安全起跳区间：距出发台沿 ≥10px
        _node = (getattr(self.graph, "nodes", None) or {}).get(int(from_id))
        if _node is None:
            return False
        # ---- C-292：**按起跳方向的越界拦截** ----
        # 下面的 `_room` 取的是"离最近台沿"的距离，不区分方向：站在台子左端、
        # 要往右跳时 `_room` 很大（因为右侧还有整条平台），可实际站位可能已经
        # 被惯性带出**左**台沿。实机 `grind_20261207_151428.log` 里
        # `临跳点过冲反转 1 次 → 停止修正，直接提交` 之后紧接着
        # `起跳点已在…台沿外（余量 -25px ~ -127px）` 就是这么来的：
        # 无条件 commit 等于"在台外起跳"，必然落空。
        # 注意必须放在 `_room >= 10` 之前 —— 越界时 `_room` 是负的，先返回 False
        # 就永远走不到这里（那才是"越界还提交"的真实路径）。
        try:
            _wxv = float(wp[0])
        except (TypeError, ValueError):
            _wxv = None
        if _wxv is not None:
            _act_v = str(getattr(getattr(self, "edge", None), "action", "") or "")
            _jdir = ("left" if _act_v.endswith("_LEFT")
                     else "right" if _act_v.endswith("_RIGHT") else "")
            if _jdir:
                try:
                    _out = ((float(_node.x_min) - _wxv) if _jdir == "left"
                            else (_wxv - float(_node.x_max)))
                    # 台内空间 = 从"最内侧台沿"到当前位置的跨度（能走回去多少）
                    _inward_room = ((float(_node.x_max) - _wxv) if _jdir == "left"
                                    else (_wxv - float(_node.x_min)))
                except (TypeError, ValueError):
                    _out, _inward_room = 0.0, 0.0
                if _out > 0.0 and _inward_room >= self.EDGE_WALKBACK_MIN_ROOM:
                    _tries = int(getattr(self, "_rev_walkback", 0))
                    if _tries < self.WALK_BACK_TRIES_MAX:
                        self._rev_walkback = _tries + 1
                        _in = "right" if _jdir == "left" else "left"
                        self._release_walk_key()
                        self._walk_mode = "edgeback"
                        self._recover_until = now + self.WALK_BACK_SEC
                        self.rc.drv.key_down(_in)
                        self._walk_dir = _in
                        self._last_walk_dir = _in
                        self.log(f"[pathfsm] 临跳点已越出{_jdir}台沿 {_out:.0f}px"
                                 f"（台内 {_inward_room:.0f}px）→ 禁止提交 {_act_v}，"
                                 f"先向台内 {_in} {self.WALK_BACK_SEC * 1000:.0f}ms 退回"
                                 f"（第 {self._rev_walkback}/{self.WALK_BACK_TRIES_MAX} 次）")
                        return True
                    # 退回上限用尽：不再拦，交回常规 WALK（防死锁在台沿外）
                    if not getattr(self, "_rev_walkback_gave_up", False):
                        self._rev_walkback_gave_up = True
                        self.log(f"[pathfsm] 临跳点已越出{_jdir}台沿 {_out:.0f}px 且退回 "
                                 f"{self.WALK_BACK_TRIES_MAX} 次无效 → 交回 WALK 继续走位")
        try:
            _wx = float(wp[0])
            _room = min(_wx - float(_node.x_min), float(_node.x_max) - _wx)
        except (TypeError, ValueError):
            return False
        if _room < 10.0:
            return False
        _rev = int(getattr(self, "_walk_reversals", 0))
        _target_narrow = self._is_narrow_platform(getattr(self.edge, "to_id", None))
        _both_narrow = self._is_narrow_platform(from_id) and _target_narrow
        _need = 2 if _both_narrow else 1
        if _rev < _need:
            return False
        if _both_narrow and abs(d) > 18.0:
            return False
        if abs(d) > 28.0:
            return False
        self._release_walk_key()
        self._walk_mode = "drive"
        self.log(f"[pathfsm] 临跳点过冲反转 {_rev} 次（残差 {d:+.0f}px，台沿余量 {_room:.0f}px）"
                 f"→ 停止修正，直接提交下一步动作")
        self._commit_next_action(now)
        return True

    def _is_jump_edge_action(self) -> bool:
        act = str(getattr(getattr(self, "edge", None), "action", "") or "")
        return (act.startswith(("JUMP_UP", "JUMP_LEFT", "JUMP_RIGHT", "TELEPORT_"))
                and not act.startswith("JUMP_CLIMB"))

    def _commit_next_action(self, now: float) -> None:
        """C-235：走位结束 → 按边类型切入下一相位（与"到位"分支同一套分派）。"""
        act = str(getattr(self.edge, "action", "") or "")
        if act.startswith("JUMP_CLIMB") or act in ("CLIMB_ROPE_UP", "CLIMB_ROPE"):
            self._start_climb(now)
        elif act == "CLIMB_ROPE_DOWN":
            self._start_rope_down(now)
        elif act.startswith("TELEPORT_"):
            # C-287：瞬移边 → 走位已到 trigger_x，进入施法相位（松方向→按键→settle→VERIFY）
            self._tp_stage = 0
            self._tp_stage_at = now
            self._tp_dir_key = None
            self._goto("TELEPORT", now)
        elif act == "PORTAL":
            # C-287：同图传送门 → 站稳后按 up，位置/平台变化交 VERIFY 核对
            self._portal_stage = 0
            self._portal_at = 0.0
            self._goto("PORTAL", now)
        else:
            self._dj_stage = 0
            self._dj_retry = 0
            self._goto("JUMP", now)
            self._jump_stage = 0

    # ---------------- TELEPORT（C-287：瞬移边非阻塞执行） ----------------
    TP_DIR_SETTLE = 0.15          # 到位后先松键停稳的静置时长
    TP_KEY_HOLD_SEC = 0.08        # 瞬移键按下时长（点按）
    TP_MIN_INTERVAL = 40.0        # 有效瞬移的最小层距（再小就该用 JUMP_UP）
    # C-292：**方向键必须先预压再按瞬移键**。C-291 已经把 `up`/`down` 按上了，
    # 但实机 `grind_20261207_151428.log` 里 25→35 / 49→52 / 53→60 / 55→60 仍是
    # `Y幅度=0px`：同一 tick 内连续下发「up↓ + x↓」时，客户端把技能方向和按键
    # 一起处理，取到的仍是按下瞬间的旧方向状态 → 垂直位移为 0。先按住方向
    # `TP_DIR_PREHOLD_SEC` 让状态落地，再按瞬移键。
    TP_DIR_PREHOLD_SEC = 0.04
    # C-292：临跳点越界后退回安全区的短步（`_walk_mode="edgeback"`）
    WALK_BACK_SEC = 0.08
    WALK_BACK_TRIES_MAX = 2       # 单边"越界退回"次数上限（防死循环）

    def _tick_teleport(self, now: float):
        """TELEPORT_UP/LEFT/RIGHT/DOWN 的非阻塞施法时序。

        走位（WALK 相位）已把角色带到 trigger_x 停稳；这里：
          stage 0  松方向键静置 0.15s（泄掉走位残余横速，瞬移落点不带偏移）；
          stage 1  横向瞬移按住方向键 + 按下瞬移键（0.08s）；
          stage 4  C-292：垂直瞬移专用——方向键已按住，预压 40ms 再按瞬移键；
          stage 2  松瞬移键与方向键，进入 `teleport_settle_sec` 护栏（等客户端
                   完成位移渲染，避免 VERIFY 用旧位置误判）；
          stage 3  settle 到点 → VERIFY 核对落点平台。
        冷却未到（`tp_cooldown_sec`）时在 stage 1 原地等待，不白按。
        """
        drv = self.rc.drv
        stage = int(getattr(self, "_tp_stage", 0))
        if stage == 0:
            self._release_walk_key()
            self._tp_stage = 1
            self._tp_stage_at = now + self.TP_DIR_SETTLE
            self.log(f"[pathfsm] 瞬移就位 x={self._walk_target:.0f}"
                     f"（{getattr(self.edge, 'action', '')}）→ 静置 {self.TP_DIR_SETTLE*1000:.0f}ms")
            return
        if stage == 1:
            if now < float(self._tp_stage_at):
                return
            # 冷却护栏：刚放过一次瞬移时等冷却，防止连按白按（技能没转好）
            _cd_left = self.tp_last_cast_at + self.tp_cooldown_sec - now
            if _cd_left > 0.0:
                return
            _act = str(getattr(self.edge, "action", "") or "")
            # C-291：**UP/DOWN 也必须按住方向键**（`SKILL.md` Phase 1 的
            # `dir + teleport` 原子组合）。旧实现给 `*_UP` 设 `None`，法师瞬移
            # 就变成"原地/水平瞬移"—— 实机 `grind_20261207_142749.log` 的
            # `边失败 (25, 35, 'TELEPORT_UP') 落点不符 … Y幅度=0px` 全是这个原因：
            # 垂直方向一次都没上去，只是白按了一下瞬移键。
            if _act.endswith("_LEFT"):
                self._tp_dir_key = "left"
            elif _act.endswith("_RIGHT"):
                self._tp_dir_key = "right"
            elif _act.endswith("_UP"):
                self._tp_dir_key = "up"
            elif _act.endswith("_DOWN"):
                self._tp_dir_key = "down"
            else:
                self._tp_dir_key = None
            if self._tp_dir_key:
                drv.key_down(self._tp_dir_key)
            self._tp_act = _act
            # C-292：垂直瞬移先预压方向 40ms，再按瞬移键（详见 TP_DIR_PREHOLD_SEC）
            if self._tp_dir_key in ("up", "down"):
                self._tp_stage = 4
                self._tp_stage_at = now + self.TP_DIR_PREHOLD_SEC
                self.log(f"[pathfsm] 瞬移预压方向 {self._tp_dir_key} "
                         f"{self.TP_DIR_PREHOLD_SEC * 1000:.0f}ms 后再按 {self.tp_key}"
                         f"（{_act}）")
                return
            drv.key_down(self.tp_key)
            self._tp_stage = 2
            self._tp_stage_at = now + self.TP_KEY_HOLD_SEC
            self.log(f"[pathfsm] 瞬移施法：按住 {self._tp_dir_key} + {self.tp_key}"
                     f" {self.TP_KEY_HOLD_SEC * 1000:.0f}ms（{_act}）")
            return
        if stage == 4:
            # C-292：方向已预压到点 → 按瞬移键（方向键保持按住）
            if now < float(self._tp_stage_at):
                return
            drv.key_down(self.tp_key)
            self._tp_stage = 2
            self._tp_stage_at = now + self.TP_KEY_HOLD_SEC
            self.log(f"[pathfsm] 瞬移施法：按住 {self._tp_dir_key} + {self.tp_key}"
                     f" {self.TP_KEY_HOLD_SEC * 1000:.0f}ms"
                     f"（{getattr(self, '_tp_act', '')}）")
            return
        if stage == 2:
            if now < float(self._tp_stage_at):
                return
            drv.key_up(self.tp_key)
            if self._tp_dir_key:
                drv.key_up(self._tp_dir_key)
                self._tp_dir_key = None
            self.tp_last_cast_at = now
            self._tp_stage = 3
            self._tp_stage_at = now + max(0.10, self.tp_settle_sec)
            self.log(f"[pathfsm] 瞬移键已放（settle {self.tp_settle_sec:.2f}s）→ VERIFY")
            return
        # stage 3：settle 护栏到点 → 交 VERIFY
        if now >= float(self._tp_stage_at):
            self._goto("VERIFY", now)

    # ---------------- PORTAL（C-287：同图传送门，allow_portal=True 才可达） ----------------
    PORTAL_UP_HOLD = 0.45         # 按住 up 的时长（传送门触发）
    PORTAL_STAND = 0.12           # 按键前停稳

    def _tick_portal(self, now: float):
        """走到传送门点后按 `up`，平台/地图变化由 VERIFY 统一核对。

        地图切换的情况 `_tick_inner` 顶部的 map_probe 分支会直接判"完成"。
        """
        drv = self.rc.drv
        stage = int(getattr(self, "_portal_stage", 0))
        if stage == 0:
            self._release_walk_key()
            self._portal_stage = 1
            self._portal_at = now + self.PORTAL_STAND
            return
        if stage == 1:
            if now < float(self._portal_at):
                return
            drv.key_down("up")
            self._portal_stage = 2
            self._portal_at = now + self.PORTAL_UP_HOLD
            self.log(f"[pathfsm] 传送门按 up {self.PORTAL_UP_HOLD*1000:.0f}ms → VERIFY 核对")
            return
        if stage == 2 and now >= float(self._portal_at):
            drv.key_up("up")
            self._goto("VERIFY", now)

    def _walk_deadlock_guard(self, now: float, wp, d: float) -> bool:
        """C-233：走位"卡死守卫"。脉冲分支里也必须能推进停滞/超时。

        返回 True 表示本 tick 已被守卫处理（调用方应直接 return）。
        """
        # ① 走位超时（硬失败）
        if now - self.t_state > self.WALK_TIMEOUT:
            self._fail_edge(now, "走位超时")
            return True
        # ② 分级脱困（pause/back 相位）
        if getattr(self, "_walk_mode", "drive") == "pause":
            if now < self._recover_until:
                return True
            back = "left" if d > 0 else "right"
            self.rc.drv.key_down(back)
            self._walk_dir = back
            self._last_walk_dir = back
            self._recover_until = now + self.WALK_RECOVER_BACK
            self._walk_mode = "back"
            return True
        if getattr(self, "_walk_mode", "drive") == "back":
            if now < self._recover_until:
                return True
            self._release_walk_key()
            if self._walk_stalls >= 2:
                key = "right" if d > 0 else "left"
                self._start_stuck_jump(now, key, return_state="WALK",
                                       reason=f"连续停滞 {self._walk_stalls} 次（x={wp[0]:.0f} 目标={self._walk_target:.0f}）")
                return True
            self._walk_mode = "drive"
            self._walk_last_x = wp[0]
            self._walk_progress_at = now
            return True
        # ③ 停滞判定（>WALK_STALL_SEC 无实质接近 → 松键短停）
        ad = abs(d)
        if getattr(self, "_walk_best_d", None) is None:
            self._walk_best_d = ad
        elif ad < float(self._walk_best_d) - 4.0:
            self._walk_best_d = ad
            self._walk_stalls = 0
        if self._walk_last_x is None or abs(float(wp[0]) - float(self._walk_last_x)) > 3.0:
            self._walk_last_x = float(wp[0])
            self._walk_progress_at = now
        elif now - float(getattr(self, "_walk_progress_at", now)) > self.WALK_STALL_SEC:
            self._walk_stalls += 1
            self.stats.stall_recoveries += 1
            self._release_walk_key()
            self._walk_mode = "pause"
            self._recover_until = now + self.WALK_RECOVER_PAUSE
            self._walk_progress_at = now
            tail = "，随后小跳" if self._walk_stalls >= 2 else "（不盲跳）"
            self.log(f"[pathfsm] 走位停滞第 {self._walk_stalls} 次（x={wp[0]:.0f} "
                     f"目标={self._walk_target:.0f}）→ 松键短停重对齐{tail}")
            # C-291：**连续停滞 3 次 + 距目标仍 >120px → 提前重规划**。
            # 这时人根本没在朝起跳点移动（被地形/判定挡在外侧），再耗下去只能等
            # `WALK_TIMEOUT=12s` 判死整条边。交回 PLAN 按真实平台换路更划算；
            # 计数按"边"记（`_edge_key`），同一条件下单边最多重规划 2 次。
            _ek = self._edge_key(self.edge)
            if getattr(self, "_stall_replan_key", None) != _ek:
                self._stall_replan_key = _ek
                self._stall_replans = 0
            _ad = abs(float(d))
            if (self._walk_stalls >= self.WALK_STALL_REPLAN_N
                    and _ad > self.WALK_STALL_REPLAN_PX
                    and int(getattr(self, "_stall_replans", 0)) < self.WALK_REPLAN_TRIES_MAX):
                self._stall_replans = int(getattr(self, "_stall_replans", 0)) + 1
                self._walk_stalls = 0
                self._walk_mode = "drive"
                self.log(f"[pathfsm] 连续停滞 {self.WALK_STALL_REPLAN_N} 次且距起跳点仍 "
                         f"{_ad:.0f}px > {self.WALK_STALL_REPLAN_PX:.0f}px → 提前止损，"
                         f"交回 PLAN 重规划（第 {self._stall_replans}/"
                         f"{self.WALK_REPLAN_TRIES_MAX} 次）")
                self._goto("PLAN", now)
                return True
            return True
        return False

    def _walk_sibling_ids(self, pid, wx) -> set:
        """C-207：`pid` 在当前 x 处的"同层兄弟"集合（含自身）。"""
        if pid is None:
            return set()
        fn = getattr(getattr(self, "graph", None), "walk_siblings", None)
        if not callable(fn):
            return {int(pid)}
        try:
            return set(fn(int(pid), float(wx)))
        except Exception:
            return {int(pid)}

    def _note_wx(self, now: float, wx) -> None:
        """记录世界 x 速度（px/s），供"起跳前是否还在滑"用。"""
        try:
            wx = float(wx)
        except (TypeError, ValueError):
            return
        if self._wx_vx_at is not None and now > self._wx_vx_at:
            dt = now - self._wx_vx_at
            if dt >= 0.03:
                inst = (wx - float(self._wx_last)) / dt if self._wx_last is not None else 0.0
                # 一阶低通，避免量化抖动放大成噪声速度
                self._wx_vx = inst if self._wx_vx is None else (0.6 * self._wx_vx + 0.4 * inst)
                self._wx_vx_at = now
                self._wx_last = wx
        else:
            self._wx_vx_at = now
            self._wx_last = wx

    SEAM_SIBLING_PX = 56.0       # C-220：同层接缝判定容差（≈层距 64px 的 7/8）

    def _walk_ramp_sibling(self, from_id, pid, wx: float) -> bool:
        """`from_id` 与 `pid` 是否同层可行走兄弟（斜坡 / 接缝）。

        C-209 起用 40px（斜坡）；C-220 放宽到 **56px** 并把"X 区间相接"也算进来 ——
        真机 `#61↔#56`、`#59↔#60` 这类接缝平台表面高差 40~56px，40px 判不出来，
        于是过渡区被反复当成"偏离原平台"，连续 5 次乒乓重规划把可行边记成失败。
        （层距 64px 仍大于 56px，真掉层不会被误吞。）
        """
        nodes = getattr(getattr(self, "graph", None), "nodes", None) or {}
        a = nodes.get(from_id)
        b = nodes.get(pid)
        if a is None or b is None:
            return False
        try:
            wx = float(wx)
            # X 区间相接（端点重合 ±12px）或 wx 落在 b 的扩展范围内
            overlap = (float(b.x_min) - 12.0 <= wx <= float(b.x_max) + 12.0)
            if not overlap:
                return False
            ya = float(a.surface_y_at(wx))
            yb = float(b.surface_y_at(wx))
        except Exception:
            return False
        return abs(ya - yb) <= self.SEAM_SIBLING_PX

    WALK_LAND_GRACE = 0.5        # C-215：刚落地/刚进 WALK 的宽限期

    def _walk_grace_left(self, now: float) -> float:
        return max(0.0, float(getattr(self, "_walk_grace_until", 0.0)) - now)

    LOC_FREEZE_HEAL_AT = 2        # C-219：第 2 次"定位冻结"就尝试自愈

    def _loc_freeze_heal(self, now: float, reason: str = "") -> bool:
        """全动作零位移时的最小自愈：重新聚焦窗口 → 全松键 → 点一次 ESC。

        真机 `logs/_run_c217.log`：NPC 弹窗/窗口失焦时，所有按键都没响应，
        表现为"世界坐标纹丝不动"。这里做一次可复现的自救，并把结论写进日志。
        返回 True 表示这次已执行自愈（调用方可跳过本 tick）。
        """
        self._loc_freeze_hits = getattr(self, "_loc_freeze_hits", 0) + 1
        if self._loc_freeze_hits < self.LOC_FREEZE_HEAL_AT:
            return False
        self._loc_freeze_hits = 0
        if now < getattr(self, "_loc_freeze_next", 0.0):
            return False
        self._loc_freeze_next = now + 3.0
        self._loc_heals = getattr(self, "_loc_heals", 0) + 1
        self.log("[pathfsm] 疑似窗口失焦/游戏内弹窗或角色受限导致按键无响应"
                 f"（全动作零位移 ×{self._loc_heals}）→ 自愈：重新聚焦 + 全松键 + ESC")
        try:
            driver = getattr(self.rc, "drv", None)
            drv = getattr(driver, "drv", driver)
            self._release_all()
            fn = getattr(drv, "ensure_focus", None)
            if callable(fn):
                try:
                    fn(True)
                except TypeError:
                    fn()
            try:
                drv.press_key("esc", 60)
            except Exception:
                pass
        except Exception as exc:
            self.log(f"[pathfsm] 自愈失败：{exc}")
        return True

    def _walk_off_hit(self, now: float, pid, from_id, wx=None) -> bool:
        """当前平台是否已连续 `WALK_OFF_SEC` 偏离本条边的出发平台。

        C-207：先排除"平台辨识抖动" —— `#1↔#2`（端点 dx=1/dy=39）这类接缝
        兄弟在同一段走廊上，黄点 16px 量化就足以让 id 来回跳。把它当"偏离"
        会让 WALK 每 1~2 秒重规划一次，永远走不到起跳点（真机 20 秒 0 进展）。
        """
        if from_id is None or pid is None:
            self._walk_off_pid = None
            self._walk_off_since = None
            return False
        # C-215：刚落地的 0.5s 内平台判定最容易抖（16px 量化 + obs_lag），
        # 这段时间只重置计时、不判偏离，避免"刚落地就触发 20 步重规划"。
        if self._walk_grace_left(now) > 0:
            self._walk_off_pid = int(pid) if pid is not None else None
            self._walk_off_since = None
            return False
        if int(pid) == int(from_id):
            self._walk_off_pid = None
            self._walk_off_since = None
            return False
        # C-209：斜坡/起伏平台（表面高差 ≤ 40px 且 X 区间重叠）视为同一可行走域。
        # 101000000 的 #1/#2/#3 是连续斜坡，黄点 16px 量化会让 pid 在它们之间跳，
        # 若按"偏离"处理就会 0.20s 一次无限重规划。
        if wx is not None and self._walk_ramp_sibling(from_id, pid, wx):
            self._walk_off_pid = None
            self._walk_off_since = None
            return False
        if wx is not None and int(pid) in self._walk_sibling_ids(from_id, wx):
            if not self._walk_sib_logged:
                self._walk_sib_logged = True
                self.log(f"[pathfsm] WALK 平台辨识抖动 #{from_id}↔#{pid}"
                         f"（同层接缝，表面高差 ≤56px）→ 视为同一可行走域，继续走位")
            self._walk_off_pid = None
            self._walk_off_since = None
            return False
        if self._walk_off_pid != int(pid) or self._walk_off_since is None:
            # 第一次观察到偏离：只开始计时，单帧毛刺不会触发重规划
            self._walk_off_pid = int(pid)
            self._walk_off_since = now
            return False
        return (now - self._walk_off_since) >= self.WALK_OFF_SEC

    def _set_walk_dir(self, direction: str) -> None:
        """C-217：按方向键走位时记录方向（供转身跳判定）。"""
        if getattr(self, "_walk_dir", None) != direction:
            if getattr(self, "_walk_dir", None):
                self.rc.drv.key_up(self._walk_dir)
            self.rc.drv.key_down(direction)
            self._walk_dir = direction
        self._last_walk_dir = direction

    def _request_relocate(self, reason: str) -> None:
        """C-327：请上层做一次全局重定位（换黄点/清缓存），异常只记日志。"""
        fn = getattr(self, "on_loc_freeze", None)
        if not callable(fn):
            return
        try:
            fn(f"pathfsm {reason}")
        except Exception as exc:            # noqa: BLE001
            self.log(f"[pathfsm] 定位重置回调异常（忽略）：{exc}")

    def _nav_vx_conf(self) -> Tuple[Optional[float], float]:
        """C-364 / C-369：仅当 micro_active=True 时取统一融合导航 `(vx, confidence)`，缺省退回本地 `_wx_vx`。"""
        fn = getattr(self, "_nav_state_fn", None)
        if callable(fn):
            try:
                ns = fn()
                if ns is not None and bool(getattr(ns, "micro_active", False)):
                    return float(getattr(ns, "vx", 0.0) or 0.0), float(getattr(ns, "confidence", 1.0) or 1.0)
            except Exception:
                pass
        return getattr(self, "_wx_vx", None), 1.0

    def _corridor_micro_fix(self, now: float, wp, edge) -> bool:
        """C-364：WALK 非掉层边临近出发台崖沿且外推时，提前松键短退回台内，减少掉层重规划。"""
        if edge is None or wp is None:
            return False
        if now - float(getattr(self, "_corridor_fix_at", 0.0) or 0.0) < 0.45:
            return False
        from_id = getattr(edge, "from_id", None)
        if from_id is None:
            return False
        node = (getattr(self.graph, "nodes", None) or {}).get(int(from_id))
        if node is None:
            return False
        try:
            wx = float(wp[0])
            x0, x1 = float(node.x_min), float(node.x_max)
            tx = float(getattr(self, "_walk_target", wx))
        except (TypeError, ValueError, IndexError):
            return False
        if x1 - x0 < 60.0:
            return False
        vx, _conf = self._nav_vx_conf()
        guard = float(self.CORRIDOR_EDGE_GUARD_PX)
        room_l = wx - x0
        room_r = x1 - wx
        inward = None
        if room_l < guard and tx >= x0 + guard + 15.0 and room_r >= 25.0:
            if self._walk_dir == "left" or (vx is not None and vx < -35.0):
                inward = "right"
        elif room_r < guard and tx <= x1 - guard - 15.0 and room_l >= 25.0:
            if self._walk_dir == "right" or (vx is not None and vx > 35.0):
                inward = "left"
        if inward is None:
            return False
        self._release_walk_key()
        self._walk_mode = "edgeback"
        self._recover_until = now + float(self.CORRIDOR_BACK_SEC)
        self._corridor_fix_at = float(now)
        self.rc.drv.key_down(inward)
        self._walk_dir = inward
        self._last_walk_dir = inward
        self.stats.corridor_fixes += 1
        self.log(f"[pathfsm] WALK 走廊微修（wx={wx:.0f}，台=[{x0:.0f},{x1:.0f}]）→ "
                 f"先向台内 {inward} {self.CORRIDOR_BACK_SEC * 1000:.0f}ms 防掉层")
        return True

    def _walk_drift_guard(self, now: float, wp) -> bool:
        """C-327：WALK 期间识别「坐标漂移」与「越走越远」，返回 True 表示本 tick 已处理。

        触发（任一）：
          · 物理不可能的速度：|Δx|/Δt > `WALK_MAX_SPEED_PX_S`(700) 连续 2 次；
          · 单向按住 ≥ `WALK_WRONG_WAY_SEC`(2.5s) 而离目标**反而更远** ≥ `WALK_WRONG_WAY_PX`(40px)。
        处理顺序固定为：**松方向键 → 请求全局重定位 → `_fail_edge` 交回 PLAN**，
        杜绝"按着单方向键一路撞墙"。
        """
        try:
            x = float(wp[0])
        except (TypeError, ValueError, IndexError):
            return False
        last = getattr(self, "_drift_last", None)
        self._drift_last = (x, float(now))
        # ---- ① 物理不可能的速度 ----
        if last is not None:
            _dx = abs(x - float(last[0]))
            _dt = max(1e-3, float(now) - float(last[1]))
            _v = _dx / _dt
            if _v > float(self.WALK_MAX_SPEED_PX_S):
                self._drift_fast = int(getattr(self, "_drift_fast", 0)) + 1
            else:
                self._drift_fast = 0
            if int(getattr(self, "_drift_fast", 0)) >= 2:
                self._drift_fast = 0
                self._release_walk_key()
                self._request_relocate("走位坐标漂移")
                self.log(f"[pathfsm] WALK 世界坐标速度异常 {_v:.0f}px/s"
                         f"（> {self.WALK_MAX_SPEED_PX_S:.0f}）→ 松键+重定位+重规划")
                self._fail_edge(now, "走位坐标漂移")
                return True
        # ---- ② 越走越远 ----
        _tt = getattr(self, "_walk_target", None)
        if self._walk_dir is not None and _tt is not None:
            try:
                _d = abs(float(_tt) - x)
            except (TypeError, ValueError):
                _d = None
            if _d is not None:
                _since = getattr(self, "_wrong_way_at", None)
                if (_since is None
                        or getattr(self, "_wrong_way_dir", None) != self._walk_dir):
                    self._wrong_way_at = float(now)
                    self._wrong_way_dir = self._walk_dir
                    self._wrong_way_d = _d
                elif (now - float(_since) >= float(self.WALK_WRONG_WAY_SEC)
                      and _d > float(getattr(self, "_wrong_way_d", _d))
                      + float(self.WALK_WRONG_WAY_PX)):
                    self._release_walk_key()
                    self._request_relocate("走位越走越远")
                    self.log(f"[pathfsm] 单向按住 {now - float(_since):.1f}s 而离目标更远"
                             f"（{float(getattr(self, '_wrong_way_d', _d)):.0f}→{_d:.0f}px）"
                             f"→ 松键+重定位+重规划")
                    self._wrong_way_at = None
                    self._fail_edge(now, "走位越走越远")
                    return True
        else:
            self._wrong_way_at = None
        return False

    def _release_walk_key(self):
        if self._walk_dir is not None:
            self.rc.drv.key_up(self._walk_dir)
            # C-235：记下"刚松键的方向与时刻"，让 `wx_est` 的前馈平滑衰减
            # （否则残差瞬间反号 → 反向补步 → 乒乓）
            self._walk_idle_dir = self._walk_dir
            self._walk_idle_at = time.perf_counter()
            self._walk_dir = None

    # ---------------- CLIMB ----------------
    def _record_climb_done(self, now: float) -> None:
        """C-229：记住"刚完成的边"，供落地后踩空检测用（主要针对爬升边）。"""
        try:
            self._last_climb_edge_key = self._edge_key(self.edge)
            self._last_climb_at = now
        except Exception:
            pass

    def _start_climb(self, now: float):
        rope_x = float(getattr(self.edge, "trigger_x", 0.0) or 0.0)
        gap = None
        top_y = None
        bottom_y = None
        try:
            src = self.graph.nodes.get(self.edge.from_id)
            rope = self.graph.ladder_ropes.get(self.edge.ladder_id) if self.edge.ladder_id else None
            if src is not None and rope is not None:
                y1 = getattr(rope, "y1", None)
                y2 = getattr(rope, "y2", None)
                if y1 is not None and y2 is not None:
                    # 世界 y 越小越高：绳顶 = min，绳底 = max
                    top_y = float(min(y1, y2))
                    bottom_y = float(max(y1, y2))
                bottom = max(getattr(rope, "y1", src.y), getattr(rope, "y2", src.y))
                # C-202：必须用**绳所在 x 处的真实表面**，不能用平台平均 y。
                # #1 是横跨全图的斜坡大平台（y 224~294，平均 297），绳 2 在
                # x=-316 处表面 y=228.6 —— 用平均值算出 gap=102px，把
                # ClimbSession 推到"跳跃抓"；真实落差只有 33.6px，本该
                # "站立抓"（按住 ↑ 不跳）。这是 101000000 底层反复抓空的直接原因。
                try:
                    src_y = float(src.surface_y_at(rope_x))
                except Exception:
                    src_y = float(src.y)
                # C-293：**斜坡上取较大落差**。`src_y` 是绳所在 x 处的表面；
                # 角色实际站位 `wp[0]` 可能更低（y 更大），真实落差更大。
                # 用偏小的落差会把"必须跳"判成"站着抓"，实机就是按住 ↑ 三秒 `rise=0px`。
                try:
                    _wp0 = self._world()
                    if _wp0 is not None:
                        _src_y_here = float(src.surface_y_at(float(_wp0[0])))
                        if _src_y_here > src_y:
                            src_y = _src_y_here
                except Exception:
                    pass
                gap = float(src_y - bottom)
        except Exception:
            gap = None
        # C-293：把"爬完朝哪边踏出"提前告诉 ClimbSession —— 它才知道踏出后该往哪走。
        # 依据下一条边（`self.path[1]`）的触发/起跳 x 与绳位的相对方向；
        # 没有下一条边（本段就是终点）时置 None，让 `_step_off_dir` 回落到平台中心。
        try:
            _hint = None
            if len(self.path) >= 2:
                _nxt = self.path[1]
                _tx = getattr(_nxt, "takeoff_x", None)
                if _tx is None:
                    _tx = getattr(_nxt, "trigger_x", None)
                if _tx is not None:
                    _d = float(_tx) - float(rope_x)
                    if abs(_d) >= 8.0:            # 8px 以内视为"原地"，不硬给方向
                        _hint = "right" if _d > 0 else "left"
            self.rc.hint_dir = _hint
            if _hint is not None:
                self.log(f"[pathfsm] 爬绳前注入踏出方向 hint={_hint}"
                         f"（下一条边触发点 x={float(_tx):.0f}，绳 x={float(rope_x):.0f}）")
        except Exception:
            pass
        _golden_diag = bool(getattr(self.rc, "golden_diag_approach", False))
        _sp_pct = float(getattr(self.graph, "character_speed_pct", 1.0) or 1.0) * 100.0
        self.climb = ClimbSession(
            self.rc,
            ClimbCfg(golden_diag_approach=_golden_diag, speed_pct=_sp_pct),
            log=self.log,
            nav_state_fn=getattr(self, "_nav_state_fn", None),
        )
        try:
            _rc_xo = float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)
            if abs(_rc_xo) <= 1e-3:
                _loc_rc = getattr(self.rc, "locator", None)
                if _loc_rc is not None:
                    _rc_xo = float(getattr(_loc_rc, "x_offset", 0.0) or 0.0)
            if abs(_rc_xo) > 1e-3:
                self.climb.rope_x_bias = 0.0
        except Exception:
            pass
        # C-173：把后台绳索感知线程挂上去，CLIMB 相位不再同步抓帧。
        self.climb.sensor = getattr(self.rc, "sensor", None)
        # C-201 / C-383：把绳顶/绳底及目标平台有符号高度传入 ClimbSession
        _dst_y = None
        _dst_pid = getattr(self.edge, "to_id", None)
        try:
            _dst_n = self.graph.nodes.get(_dst_pid) if _dst_pid is not None else None
            if _dst_n is not None:
                try:
                    _dst_y = float(_dst_n.surface_y_at(rope_x))
                except Exception:
                    _dst_y = float(_dst_n.y)
        except Exception:
            _dst_y = None
        self.climb.start(
            rope_x, gap_px=gap, top_y=top_y, bottom_y=bottom_y,
            dst_y=_dst_y, dst_pid=_dst_pid,
        )
        self._goto("CLIMB", now)

    def _tick_climb(self, now: float):
        if self.climb is None:
            self._fail_edge(now, "爬升会话丢失")
            return
        self.climb.tick(now)
        if not self.climb.done:
            if now - self.t_state > self.EDGE_TIMEOUT:
                self.climb.abort("路径层超时")
            return
        ok = self.climb.ok
        self.climb = None
        try:
            self.rc.hint_dir = None      # C-293：踏出方向提示只对本次爬升有效
        except Exception:                                  # noqa: BLE001
            pass
        if ok:
            # 爬升途中的 Y 采样不代表"站在平台上"，核对阶段重新开始
            self._y_hist.clear()
            self._goto("VERIFY", now)
        else:
            self._fail_edge(now, "爬升失败")

    # ---------------- JUMP ----------------
    def _jump_reach_ok(self, wp) -> Tuple[bool, str]:
        """C-205d：起跳前用**真实 surface** 复核高度可达性。

        为什么动作层也要查一遍（规划层 `_feasible` 已经查了同一条）：
        图边是离线生成的，`landing_x`/`takeoff_x` 可能与当前实际站位不同，
        再加上斜坡的 `surface_y_at` 偏差 —— 起手前用"此刻此 x"再算一次，
        不可达就立刻止损，不再白跳 7 秒（真机 `#5→#4` 连败两次都落回 #5）。
        """
        from src.engine.jump_model import peak_height
        act = str(getattr(self.edge, "action", ""))
        if act.startswith("JUMP_CLIMB") or act in ("DOWN_JUMP", "PORTAL"):
            return True, ""
        if act not in ("JUMP_UP", "JUMP_LEFT", "JUMP_RIGHT"):
            return True, ""
        nodes = getattr(self.graph, "nodes", None) or {}
        src = nodes.get(getattr(self.edge, "from_id", None))
        dst = nodes.get(getattr(self.edge, "to_id", None))
        if src is None or dst is None:
            return True, ""
        tx = getattr(self.edge, "takeoff_x", None)
        if tx is None:
            tx = getattr(self.edge, "trigger_x", None)
        if tx is None:
            tx = None if wp is None else float(wp[0])
        try:
            s_y = self._surf_of(src, tx)
            lx = getattr(self.edge, "landing_x", None)
            d_y = self._surf_of(dst, lx) if lx is not None else float(dst.y)
        except Exception:
            return True, ""
        rise = float(s_y) - float(d_y)      # > 0 表示目标更高（要往上跳）
        peak = float(peak_height())
        if rise > peak + self.JUMP_PEAK_MARGIN:
            return False, (f"目标高 {rise:.0f}px > 跳跃顶点 {peak:.0f}px"
                           f"（surface：{float(s_y):.0f} → {float(d_y):.0f}）")
        return True, ""

    def _release_jump_keys(self) -> None:
        """C-207：松开跳跃相关的一切键（跳键 / 方向 / 刹车微调）。"""
        try:
            self.rc.drv.key_up(self.rc.jump_key)
        except Exception:
            pass
        if self._jump_aim:
            try:
                self.rc.drv.key_up(self._jump_aim)
            except Exception:
                pass
            self._jump_aim = None
        if self._jump_brake_key:
            try:
                self.rc.drv.key_up(self._jump_brake_key)
            except Exception:
                pass
            self._jump_brake_key = None

    def _tick_jump(self, now: float):
        """非阻塞跳跃时序。`DOWN_JUMP` 单独一套（参考 motion_controller.down_jump）。"""
        act = str(getattr(self.edge, "action", ""))
        if act == "DOWN_JUMP":
            self._tick_down_jump(now)
            return
        aim = None
        # JUMP_LEFT / JUMP_RIGHT / JUMP_*_DROP 都要在空中持续按方向，否则
        # 原地起跳会直接落回起跳台（"跑跳"变"原地跳"）。
        if act.startswith("JUMP_LEFT"):
            aim = "left"
        elif act.startswith("JUMP_RIGHT"):
            aim = "right"
        stage = self._jump_stage
        if stage == 0:                       # 停稳
            # C-205d：起手前用真实 surface 复核一次高度可达性（不可达立刻止损）
            _ok, _why = self._jump_reach_ok(self._world())
            if not _ok:
                self.log(f"[pathfsm] JUMP 起手取消（{_why}）→ 判失败重规划")
                self._fail_edge(now, f"JUMP 起手取消（{_why}）")
                return
            # C-207：先兑现"刹车/站位微调"的松键，再进下一步
            if self._jump_brake_at:
                if now < self._jump_brake_at:
                    return
                self._release_jump_keys()
                self._jump_brake_at = 0.0
                self._jump_at = now + 0.05
                self._jump_stage = 1
                return
            # C-207：JUMP_UP 本身不带方向键，但角色身上往往还留着走位的横向惯性
            # —— 真机 1→5 计划起跳 331.5 实际 289（-42px），落点因此总偏 -31~-48px。
            # 起跳前反点一下把残余速度消掉；每条边只做一次，避免左右来回抖。
            # C-217：**转身跳跃也要刹车**。旧逻辑只在 `aim is None` 时刹，
            # 于是"先向右走、再 JUMP_LEFT"会带着右向惯性起跳 → 原地垂直跳/落点偏。
            _vx = self._wx_vx
            _reverse = (aim is not None and _vx is not None
                        and abs(float(_vx)) > self.JUMP_BRAKE_VX
                        and ((aim == "left" and float(_vx) > 0)
                             or (aim == "right" and float(_vx) < 0)))
            if ((aim is None or _reverse) and not self._jump_brake_done
                    and _vx is not None
                    and abs(float(_vx)) > self.JUMP_BRAKE_VX):
                brake = "left" if float(_vx) > 0 else "right"
                self._jump_brake_done = True
                self._jump_brake_key = brake
                self.rc.drv.key_down(brake)
                self._jump_brake_at = now + self.JUMP_BRAKE_SEC
                self.log(f"[pathfsm] 起跳前刹车 {brake} {self.JUMP_BRAKE_SEC * 1000:.0f}ms"
                         f"（残余横速 {float(_vx):+.0f}px/s，"
                         f"{'转身反向' if _reverse else '纵向惯性'}，防起跳点偏移）")
                return
            # C-226：**JUMP_UP 与横跳分开**。
            # `JUMP_UP` 需要先刹停水平速度（防过冲）；`JUMP_LEFT/RIGHT` 恰恰要**保留/建立**
            # 朝目标方向的水平初速度，否则离地速度远低于 `jump_model` 假设的 125px/s，
            # 跳距不够（真机"跳太早/跨度不够"）。
            _act_now = str(getattr(self.edge, "action", "") or "")
            _lateral = _act_now.startswith(("JUMP_LEFT", "JUMP_RIGHT"))
            # C-234：**窄台出发的横跳，停稳至少 0.12s**（0.06s 还带着上一跳的残余横速）
            _narrow_dep2 = False
            try:
                _fid = getattr(self.edge, "from_id", None)
                if _fid is not None:
                    _nd2 = (getattr(self.graph, "nodes", None) or {}).get(int(_fid))
                    _w2 = None if _nd2 is None else float(_nd2.x_max) - float(_nd2.x_min)
                    _narrow_dep2 = bool(self._is_narrow_platform(_fid)
                                        or (_w2 is not None and _w2 < 120.0))
            except Exception:
                _narrow_dep2 = False
            if _lateral:
                self._jump_at = now + (max(self.JUMP_LATERAL_SETTLE, self.NARROW_LATERAL_SETTLE)
                                       if _narrow_dep2 else self.JUMP_LATERAL_SETTLE)
            else:
                # C-290：**同向连跳且横速已稳 → 不必等满 0.22s**。
                # 只有"转身跳"（还需建立朝目标方向的初速）或"临近台沿 ≤25px"
                # （要走完刹车+退回安全区）才保留完整停稳。
                _fast_settle = False
                try:
                    _stable_vx = (_vx is not None and abs(float(_vx)) <= self.JUMP_BRAKE_VX)
                    _near_edge = False
                    _wp3 = self._world()
                    _node3 = (getattr(self.graph, "nodes", None) or {}).get(
                        getattr(self.edge, "from_id", None))
                    if _wp3 is not None and _node3 is not None:
                        _room_l = float(_wp3[0]) - float(_node3.x_min)
                        _room_r = float(_node3.x_max) - float(_wp3[0])
                        _near_edge = min(_room_l, _room_r) <= self.JUMP_TAP_EDGE_SAFE_PX
                    _fast_settle = bool(_stable_vx and not _near_edge
                                        and not getattr(self, "_jump_brake_done", False))
                except Exception:
                    _fast_settle = False
                if _fast_settle:
                    self._jump_at = now + self.JUMP_SETTLE_FAST
                    self.log(f"[pathfsm] 同向连跳且横速已稳"
                             f"（{(float(_vx) if _vx is not None else 0.0):+.0f}px/s）"
                             f" → 停稳缩到 {self.JUMP_SETTLE_FAST * 1000:.0f}ms")
                else:
                    self._jump_at = now + self.JUMP_SETTLE
            self._jump_stage = 1
            return
        if stage == 1:
            if now < self._jump_at:
                return
            # C-364：起跳前动作可行性门控（仅在统一导航状态或明确高速余速时介入，超时保底放行）
            _nv_vx, _nv_conf = self._nav_vx_conf()
            _wp_f = self._world()
            _nd_f = (getattr(self.graph, "nodes", None) or {}).get(
                getattr(self.edge, "from_id", None))
            _fb_f = (None if _nd_f is None
                     else (float(_nd_f.x_min), float(_nd_f.x_max)))
            _feas = evaluate_jump_feasibility(
                act,
                world_x=(None if _wp_f is None else float(_wp_f[0])),
                vx=_nv_vx,
                confidence=_nv_conf,
                from_bounds=_fb_f,
                aim_dir=aim,
            )
            if not _feas.ok:
                if float(getattr(self, "_jump_feas_since", 0.0) or 0.0) <= 0.0:
                    self._jump_feas_since = now
                if (now - float(self._jump_feas_since)) < float(self.FEASIBILITY_MAX_WAIT_SEC):
                    self.stats.feasibility_delays += 1
                    self._jump_at = now + float(_feas.delay_sec)
                    if now - float(getattr(self, "_feas_log_at", 0.0) or 0.0) >= 0.4:
                        self._feas_log_at = now
                        self.log(f"[pathfsm] 可行性延后起跳（{_feas.decision}：{_feas.reason}）")
                    return
            self._jump_feas_since = 0.0
            _prev_walk = getattr(self, "_last_walk_dir", None)
            # C-217：转身跳跃（aim 与上次走位方向相反，或刚做过刹车）→ 方向预压 0.12s，
            # 先把身体转过去、建立水平初速度，否则按跳键时只是原地垂直跳。
            _prev_walk = getattr(self, "_last_walk_dir", None)
            _braked = bool(getattr(self, "_jump_brake_done", False))
            _turn = bool(aim) and ((_prev_walk is not None and aim != _prev_walk) or _braked)
            # C-223：预压前先看"朝 aim 方向还剩多少台面" —— 不足 20px 时预压必须极短，
            # 否则光是转身就把人送出台沿。
            _edge_room = None
            if aim and self._world() is not None:
                _wp = self._world()
                _node = (getattr(self.graph, "nodes", None) or {}).get(
                    getattr(self.edge, "from_id", None))
                if _node is not None:
                    try:
                        _edge_room = ((float(_node.x_max) - float(_wp[0])) if aim == "right"
                                      else (float(_wp[0]) - float(_node.x_min)))
                    except (TypeError, ValueError):
                        _edge_room = None
            # C-221：**刚刹车过就不再叠加完整转身预压** —— 刹车本身已经建立了朝目标方向的
            # 初速度，再压 0.12s 会累计 ~180ms 横移冲出窄台（真机 23→27、25→26 掉层）。
            pre = self.JUMP_TURN_PRE if (_turn and not _braked) else 0.06
            if _braked and aim:
                pre = self.JUMP_BRAKE_PRE        # 0.05s 短预压
            # C-226：**同向横跳且台面充足 → 加长预压**，把水平初速度拉起来（匹配 jump_model）
            _lateral2 = str(getattr(self.edge, "action", "") or "").startswith(
                ("JUMP_LEFT", "JUMP_RIGHT"))
            # C-230：**近距 / 窄目标平台不要满额助跑**。真机 `#32→#33`（#33 极窄）、
            # `#45→#46` 都因为 0.14s 满额预压 + 0.18s 空中保持直接冲过头。
            _dx, _to_w = self._lateral_target_span()
            _short_hop = ((_to_w is not None and _to_w < 45.0)
                          or (_dx is not None and _dx <= 70.0))
            if (_lateral2 and aim and not _turn and not _braked
                    and (_edge_room is None or _edge_room >= 60.0)):
                if _short_hop:
                    pre = min(max(pre, 0.05), self.JUMP_SHORT_PRE)   # 0.05~0.08
                    self.log(f"[pathfsm] 近距/窄目标（dx={_dx if _dx is None else round(_dx)}px, "
                             f"宽={_to_w if _to_w is None else round(_to_w)}px）→ 预压压到 "
                             f"{pre*1000:.0f}ms")
                else:
                    pre = max(pre, self.JUMP_RUNUP_PRE)     # 0.14s
            if aim and _edge_room is not None and float(_edge_room) <= self.JUMP_EDGE_CRIT_PX:
                # C-289：**崖边硬门控**（`SKILL.md` Phase 3：8.5~11.5px 安全距）。
                # 余量 ≤ 8.5px 时一律不按同向方向键 —— 预压 50ms 也能把人推出台沿
                # （实机 `离left沿仅 -117px` 还按 left，直接掉空）。
                _inward = "left" if aim == "right" else "right"
                _in_room = None
                try:
                    _nd_in = (getattr(self.graph, "nodes", None) or {}).get(
                        getattr(self.edge, "from_id", None))
                    if _nd_in is not None and _wp is not None:
                        _wx_in = float(_wp[0])
                        _in_room = ((_wx_in - float(_nd_in.x_min)) if _inward == "left"
                                    else (float(_nd_in.x_max) - _wx_in))
                except (TypeError, ValueError):
                    _in_room = None
                if float(_edge_room) <= 0.0:
                    # 已在台沿外：绝不向外按方向键
                    if (_in_room is not None
                            and float(_in_room) >= self.EDGE_WALKBACK_MIN_ROOM
                            and int(getattr(self, "_edge_fix_tries", 0)) < 1):
                        self._edge_fix_tries = int(getattr(self, "_edge_fix_tries", 0)) + 1
                        self._release_jump_keys()
                        self._jump_brake_done = True
                        self._jump_brake_key = _inward
                        self._jump_brake_at = now + self.JUMP_EDGE_FIX_SEC
                        self._jump_stage = 0
                        self.rc.drv.key_down(_inward)      # 真按下去，到点由 stage0 松
                        self.log(f"[pathfsm] 已在{aim}台沿外（余量 {_edge_room:.0f}px）→ "
                                 f"禁止向外预压，先向台内 {_inward} "
                                 f"{self.JUMP_EDGE_FIX_SEC * 1000:.0f}ms 退回安全区再起跳")
                        return
                    # C-291：退回 0.08s 也没回到台内 → **回 WALK 走回安全起跳点**，
                    # 不把整条边记黑（拓扑没错，只是站位被惯性带出去了）。
                    if (_in_room is not None
                            and float(_in_room) >= self.EDGE_WALKBACK_MIN_ROOM
                            and int(getattr(self, "_edge_walkback_tries", 0))
                            < self.EDGE_WALKBACK_TRIES_MAX):
                        self._edge_walkback_tries = int(
                            getattr(self, "_edge_walkback_tries", 0)) + 1
                        self._release_jump_keys()
                        self._jump_stage = 0
                        self._jump_brake_at = 0.0
                        self._jump_brake_done = False
                        self._walk_mode = "drive"
                        self._walk_stalls = 0
                        self._walk_best_d = None
                        self._drift_last = None      # C-327：退回 WALK 时漂移基线重起算
                        self._drift_fast = 0
                        self._wrong_way_at = None
                        self._wrong_way_dir = None
                        self._walk_last_x = None
                        self._walk_progress_at = now
                        self.log(f"[pathfsm] 已在{aim}台沿外（余量 {_edge_room:.0f}px，"
                                 f"内侧 {float(_in_room):.0f}px）→ 退回 WALK 走回安全起跳点"
                                 f"（第 {self._edge_walkback_tries}/"
                                 f"{self.EDGE_WALKBACK_TRIES_MAX} 次，不拉黑此边）")
                        self._goto("WALK", now)
                        return
                    self._release_jump_keys()
                    self._fail_edge(now, f"起跳点已在{aim}台沿外（余量 {_edge_room:.0f}px，"
                                         f"内侧 {0 if _in_room is None else float(_in_room):.0f}px）"
                                         f"→ 站位无法起跳，重规划")
                    return
                # 0 < 余量 ≤ 8.5：跳过同向预压，纯垂直起跳（不向外挪半步）
                pre = 0.0
                self.log(f"[pathfsm] 离{aim}沿仅 {float(_edge_room):.1f}px"
                         f" ≤ {self.JUMP_EDGE_CRIT_PX:.1f}px → 跳过同向预压，纯垂直起跳")
            elif aim and _edge_room is not None and _edge_room < 20.0:
                # 离台沿不足 20px：预压压到 ≤0.05s（转身够用、不产生可见位移）
                pre = min(pre, 0.05)
                self.log(f"[pathfsm] 离{aim}沿仅 {_edge_room:.0f}px → 预压夹紧到 "
                         f"{pre*1000:.0f}ms（防转身走下台）")
            if aim and pre > 0.0:
                self.rc.drv.key_down(aim)
                self._jump_aim = aim
                if _turn:
                    self.log(f"[pathfsm] 转身跳跃预压 {aim} {pre*1000:.0f}ms"
                             f"（上次走位 {_prev_walk or '-'}）")
            self._jump_at = now + pre
            self._jump_stage = 2
            return
        if stage == 2:
            if now < self._jump_at:
                return
            # C-207：记下"起跳这一刻"的真实世界坐标 —— 后续落点偏差可以拆成
            # "起跳点偏了多少"和"空中漂了多少"，不用再靠猜。
            _wp = self._world()
            self._jump_y0 = None if _wp is None else float(_wp[1])
            self._jump_y_lo = self._jump_y0
            self._jump_y_hi = self._jump_y0
            if _wp is not None:
                _vx = float(self._wx_vx or 0.0)
                self._jump_takeoff_wx = float(_wp[0]) + _vx * self.WALK_OBS_LAG
            self.rc.drv.key_down(self.rc.jump_key)
            if aim:
                # C-217：起跳后记下这次的方向，供下一次"转身跳跃"判定
                self._last_walk_dir = aim
                # C-289：崖边起跳**没有地面预压**（pre=0 时 stage1 不按方向键），
                # 方向键改在离地同时按下 —— 否则 JUMP_LEFT/RIGHT 退化成纯垂直跳。
                if getattr(self, "_jump_aim", None) != aim:
                    self.rc.drv.key_down(aim)
                    self._jump_aim = aim
            self._jump_at = now + self.JUMP_HOLD
            self._jump_stage = 3
            return
        if stage == 3:
            if now < self._jump_at:
                return
            self.rc.drv.key_up(self.rc.jump_key)
            # C-230：空中横向保持时长按**目标横向距离**缩放（近台 75~115ms，远台才 180ms）
            self._jump_at = now + self._scaled_air_sec()
            self._jump_stage = 4
            return
        if stage == 4:
            if now < self._jump_at:
                return
            if self._jump_aim:
                self.rc.drv.key_up(self._jump_aim)
                self._jump_aim = None
            self._jump_at = now + self.JUMP_VERIFY
            self._jump_stage = 5
            self._jump_land_at = now
            self._y_hist.clear()
            return
        # stage == 5：落地观察。C-198：不再死等满 JUMP_VERIFY（0.55s）——
        #   · 已经落到目标平台 → 立刻进 VERIFY 记完成；
        #   · 落到某个实体平台且世界 Y 已站稳（不再垂直运动）→ 提前进 VERIFY，
        #     由 VERIFY 判断落点是否正确（错平台由 0.28s 快速失败接管）。
        # C-205：两个"提前"都必须先过 `_landed_ok()`（够长的 Y 窗口 + 贴面残差），
        # 否则人还在空中穿过目标层判定带时就会宣布落地（真机掉回 #1 的根因）。
        wp = self._world()
        # C-228：跳跃落地阶段允许 to_id（落地核对），WALK 阶段禁止
        pid = self._pid(wp, allow_to_id=True) if wp is not None else None
        if wp is not None:
            self._track_y(now, wp[1])
            try:
                _wy = float(wp[1])
                self._jump_y_lo = _wy if self._jump_y_lo is None else min(self._jump_y_lo, _wy)
                self._jump_y_hi = _wy if self._jump_y_hi is None else max(self._jump_y_hi, _wy)
            except (TypeError, ValueError):
                pass
        want = getattr(self.edge, "to_id", None)
        waited = now - getattr(self, "_jump_land_at", now)
        # ---- C-207：先判"到底跳没跳起来" ----
        # 世界 Y 从按下跳键到现在起伏不到 6px（<0.4 canvas px）且人仍在出发平台
        # （或其接缝兄弟）上 ⇒ 跳键没生效，不是"跳了又掉回来"。此时判落点失败
        # 会把一条好边记黑并重规划；正确做法是重按一次。
        _spread = None
        if self._jump_y_lo is not None and self._jump_y_hi is not None:
            _spread = float(self._jump_y_hi) - float(self._jump_y_lo)
        if (_spread is not None and waited >= self.JUMP_TAKEOFF_CHECK_SEC
                and _spread < self.JUMP_NO_TAKEOFF_PX
                and (pid is None or int(pid) in self._walk_sibling_ids(
                    getattr(self.edge, "from_id", None), wp[0] if wp else 0.0))):
            self._release_jump_keys()
            if self._jump_retry >= self.JUMP_RETRY_MAX:
                # 重按次数用完：这才是"这条边在这个站位上跳不起来"
                self.stats.early_fails += 1
                self._fail_edge(now, f"起跳未触发（跳键 {self._jump_retry + 1} 次均未离地，"
                                     f"世界 Y 起伏 {_spread:.0f}px）")
                return
            self._jump_retry += 1
            self.stats.jump_retries += 1
            # 站位微调：朝跳跃方向（无方向就朝目标平台）轻点一下，错开地形/朝向卡点
            tap = aim
            if tap is None:
                tap = "right"
                try:
                    _to = (getattr(self.graph, "nodes", None) or {}).get(want)
                    if _to is not None and wp is not None:
                        tap = "right" if float(_to.center_x) >= float(wp[0]) else "left"
                except Exception:
                    pass
            # C-234：**贴边不许往崖外点**。`_run_c233.log` 里"离left沿仅 3px / -15px"
            # 还点 left 50ms，直接把角色推下台掉回 #1。这里先算朝 tap 方向的剩余台面，
            # <25px 就改成"向台内退 50ms"，退不了就直接跳过微调重试。
            _tap = tap
            _tap_hold = self.JUMP_RETRY_TAP_SEC
            try:
                _fid = getattr(self.edge, "from_id", None)
                _nd = (getattr(self.graph, "nodes", None) or {}).get(int(_fid)) if _fid is not None else None
                _wx_now = float(wp[0]) if wp is not None else None
            except (TypeError, ValueError):
                _nd, _wx_now = None, None
            if _nd is not None and _wx_now is not None:
                try:
                    _room = ((float(_nd.x_max) - _wx_now) if _tap == "right"
                             else (_wx_now - float(_nd.x_min)))
                except (TypeError, ValueError):
                    _room = None
                if _room is not None and float(_room) <= 0.0:
                    # C-289：站位已在台沿外（世界 x 越界）→ 再怎么微调都跳不出去，
                    # 直接判这条边在当前站位失败，交回重规划（别再空烧重按预算）。
                    self._fail_edge(now, f"站位已在{tap}台沿外（余量 {float(_room):.0f}px，"
                                         f"世界 x={float(_wx_now):.0f}）→ 重规划")
                    return
                if _room is not None and float(_room) < self.JUMP_TAP_EDGE_SAFE_PX:
                    _inward = "left" if _tap == "right" else "right"
                    _in_room = ((_wx_now - float(_nd.x_min)) if _inward == "left"
                                else (float(_nd.x_max) - _wx_now))
                    if _in_room is not None and float(_in_room) >= 12.0:
                        _tap = _inward
                        _tap_hold = 0.05
                        self.log(f"[pathfsm] 贴边（离{('right' if aim=='right' else 'left')}沿仅 "
                                 f"{_room:.0f}px）→ 禁止向外点按，改为向台内 {_tap} 50ms 退回安全区")
                    else:
                        _tap = None
                        self.log(f"[pathfsm] 贴边且台内无余量（离沿 {_room:.0f}px，"
                                 f"内侧 {_in_room:.0f}px）→ 跳过站位微调，直接重试起跳")
            self._jump_brake_done = True
            self._jump_brake_key = _tap
            self._jump_brake_at = (now + _tap_hold) if _tap else 0.0
            self._jump_stage = 0
            self.log(f"[pathfsm] 起跳未触发（世界 Y 起伏 {_spread:.0f}px，仍在 "
                     f"#{getattr(self.edge, 'from_id', None)}）→ 第 {self._jump_retry} 次重按"
                     + (f"（先 {_tap} {_tap_hold * 1000:.0f}ms 微调站位）" if _tap else
                        "（跳过站位微调）"))
            return
        if self._landed_ok(now, wp, want, pid):
            self.log(f"[pathfsm] 已落到目标平台 #{pid} 且站稳 "
                     f"{self.LAND_CONFIRM_SEC:.2f}s"
                     f"（{waited:.2f}s）{self._land_brief(wp, want, pid)}→ 提前 VERIFY")
            self._goto("VERIFY", now)
            return
        if (pid is not None and want is not None and int(pid) != int(want)
                and waited >= self.LAND_CONFIRM_SEC
                and self._landed_ok(now, wp, None, pid)):
            self.log(f"[pathfsm] 已落到实体平台 #{pid} 且站稳（{waited:.2f}s）"
                     f"{self._land_brief(wp, None, pid)}→ 提前 VERIFY")
            self._goto("VERIFY", now)
            return
        if now >= self._jump_at:
            self._goto("VERIFY", now)

    def _land_diag(self, now: float, wp, want, pid) -> Tuple[bool, str]:
        """C-205：落地判据 + 不落地的人话原因（日志/单测都用它）。"""
        if wp is None or pid is None:
            return False, "无坐标/无平台"
        if want is not None and int(pid) != int(want):
            return False, f"平台 #{pid}≠#{want}"
        _target = int(want if want is not None else pid)
        node = None
        try:
            node = (getattr(self.graph, "nodes", None) or {}).get(_target)
        except Exception:
            node = None
        if node is not None:
            try:
                surf = float(node.surface_y_at(float(wp[0])))
            except Exception:
                try:
                    surf = float(node.y)
                except Exception:
                    surf = None
            if surf is not None:
                foot = getattr(self.rc, "feet_offset_world", None)
                if foot is None:
                    foot = 45.0
                resid = abs(surf - (float(wp[1]) + float(foot)))
                if resid > self.LAND_RESID_PX:
                    return False, f"离面 {resid:.0f}px>{self.LAND_RESID_PX:.0f}"
        rng = self._y_range()
        if not self._y_stable(now, self.LAND_CONFIRM_SEC, tol=self.LAND_Y_RANGE_PX):
            return False, (f"Y未站稳（幅度 "
                           f"{'?' if rng is None else f'{rng:.0f}px'} / "
                           f"{self.LAND_CONFIRM_SEC:.2f}s 窗）")
        return True, ""

    def _landed_ok(self, now: float, wp, want, pid) -> bool:
        """C-205：真·落地判据 = 贴面 + 在确认窗内世界 Y 不再变化 + 已过跳跃顶点。"""
        return self._land_diag(now, wp, want, pid)[0]

    def _land_brief(self, wp, want, pid) -> str:
        """落地判据的实测值（日志用）：`(wx,wy) 残差=.. Y幅度=..`。"""
        if wp is None:
            return ""
        try:
            wx, wy = float(wp[0]), float(wp[1])
        except Exception:
            return ""
        resid = None
        node = None
        try:
            node = (getattr(self.graph, "nodes", None) or {}).get(
                int(want if want is not None else pid))
        except Exception:
            node = None
        if node is not None:
            try:
                surf = float(node.surface_y_at(wx))
            except Exception:
                try:
                    surf = float(node.y)
                except Exception:
                    surf = None
            if surf is not None:
                foot = getattr(self.rc, "feet_offset_world", None)
                if foot is None:
                    foot = 45.0
                resid = abs(surf - (wy + float(foot)))
        rng = self._y_range()
        return (f"（wx={wx:.0f} wy={wy:.0f} 残差="
                f"{'?' if resid is None else f'{resid:.0f}px'} Y幅度="
                f"{'?' if rng is None else f'{rng:.0f}px'}）")

    # ---- DOWN_JUMP：down 预压 → jump → 松 jump → 少量后松 down → 下落确认 ----
    def _lower_platform_exists(self, wp) -> Optional[bool]:
        """C-205：当前 x 处是否存在"更低的平台"（供 DOWN_JUMP 止损用）。

        返回 True/False；世界坐标或图缺失时返回 None（表示"不知道"，不要拦）。
        """
        if wp is None or self.graph is None:
            return None
        try:
            wx, wy = float(wp[0]), float(wp[1])
        except Exception:
            return None
        nodes = getattr(self.graph, "nodes", None) or {}
        if not nodes:
            return None
        examined = 0
        for n in nodes.values():
            try:
                if not (float(n.x_min) <= wx <= float(n.x_max)):
                    continue
                try:
                    sy = float(n.surface_y_at(wx))
                except Exception:
                    sy = float(n.y)          # 桩/简化节点只有 y
            except Exception:
                continue
            examined += 1
            if sy >= wy + self.DJ_LOWER_MIN_PX:      # y 越大越低
                return True
        return None if examined == 0 else False

    def _dj_start_ok(self, wp) -> Tuple[bool, str]:
        """C-205：DOWN_JUMP 起手前二次确认（世界 Y / 平台归属）。

        只有「确实站在本边 from_id 的支撑面上（残差 ≤ DJ_START_RESID_PX）」
        且「该 x 处真的有更低的平台」才允许按 down+jump。否则立刻止损 ——
        底层原地反复下趴就是这两条都不满足还硬按造成的。
        """
        hit = self._platform_hit(wp)
        from_id = getattr(self.edge, "from_id", None)
        if hit is not None and from_id is not None:
            try:
                resid = float(getattr(hit, "resid", 0.0))
                if int(hit.pid) != int(from_id):
                    # C-220：接缝兄弟平台不能一票否决 —— `WALK` 早就允许在
                    # `#59/#60`、`#54/#53`、`#57/#53` 这类同层接缝上行走，
                    # 但这里仍严格要求 pid == from_id，于是接缝处频繁"起手取消"。
                    # 判据改为：pid ∈ 同层兄弟（含斜坡兄弟）且残差在允许范围内。
                    wx = None if wp is None else float(wp[0])
                    sib = set(self._walk_sibling_ids(from_id, wx)) if wx is not None else {int(from_id)}
                    try:
                        ramp = bool(self._walk_ramp_sibling(from_id, hit.pid, wx)) if wx is not None else False
                    except Exception:
                        ramp = False
                    if int(hit.pid) not in sib and not ramp:
                        return False, (f"自称 #{from_id}，实测 #{hit.pid}"
                                       f"（残差 {resid:.0f}px，非同层兄弟）")
                    if resid > self.DJ_START_RESID_PX:
                        return False, (f"不在 #{from_id}/#{hit.pid} 面上（残差 "
                                       f"{resid:.0f}px > {self.DJ_START_RESID_PX:.0f}）")
                elif resid > self.DJ_START_RESID_PX:
                    return False, (f"不在 #{from_id} 面上（残差 "
                                   f"{resid:.0f}px > {self.DJ_START_RESID_PX:.0f}）")
            except Exception:
                pass
        lower = self._lower_platform_exists(wp)
        if lower is False:
            return False, "该 x 处已是最低平台，无下层可穿"
        return True, ""

    def _tick_down_jump(self, now: float):
        stage = self._dj_stage
        if stage == 0:                                   # 停稳
            self._release_all()
            wp = self._world()
            # C-205：起手前的二次确认，避免"底层原地下趴"
            _ok, _why = self._dj_start_ok(wp)
            if not _ok:
                self.log(f"[pathfsm] DOWN_JUMP 起手取消（{_why}）→ 判失败重规划")
                self._fail_edge(now, f"DOWN_JUMP 起手取消（{_why}）")
                return
            self._dj_y0 = None if wp is None else float(wp[1])
            self._dj_at = now + self.JUMP_SETTLE
            self._dj_stage = 1
            self._dj_down_at = 0.0
            # 高差（正=向下）：落差越大，down 越要早松，否则下落途中会继续穿下一层
            self._dj_dh = self._edge_drop_px()
            self._dj_last_y = None
            self._dj_win_start = 0.0
            if self._dj_dh is not None and self._dj_dh >= self.DJ_LONG_DROP_PX:
                self._dj_gap = 0.0
            else:
                self._dj_gap = self.DJ_RELEASE_GAP
            self.log(f"[pathfsm] DOWN_JUMP 起手（y0={self._dj_y0} 落差="
                     f"{'?' if self._dj_dh is None else int(self._dj_dh)}px "
                     f"松down间隔={int(self._dj_gap*1000)}ms）")
            return
        if stage == 1:                                   # 按 down 预压
            if now < self._dj_at:
                return
            self.rc.drv.key_down("down")
            self._dj_down_at = now
            self._dj_at = now + self.DJ_DOWN_PRE
            self._dj_stage = 2
            return
        if stage == 2:                                   # 按跳
            if now < self._dj_at:
                return
            self.rc.drv.key_down(self.rc.jump_key)
            self._dj_at = now + self.DJ_JUMP_HOLD
            self._dj_stage = 3
            return
        if stage == 3:                                   # 松跳（down 再留一点）
            if now < self._dj_at:
                return
            self.rc.drv.key_up(self.rc.jump_key)
            self._dj_at = now + self._dj_gap
            self._dj_stage = 4
            return
        if stage == 4:                                   # 松 down（一旦开始下穿就立刻松）
            y_now = self._dj_world_y()
            if (self._dj_down_at and y_now is not None and self._dj_y0 is not None
                    and (y_now - self._dj_y0) > self.DJ_FALL_EPS):
                self.log(f"[pathfsm] DOWN_JUMP 已开始下穿（y {self._dj_y0:.0f}→{y_now:.0f}）"
                         f"→ 立刻松 down")
                self._release_down()
                self._dj_confirm_until = now + self._dj_window()
                self._dj_win_start = now
                self._dj_last_y = y_now
                self._dj_stage = 5
                return
            if now < self._dj_at:
                return
            self._release_down()
            self._dj_confirm_until = now + self._dj_window()
            self._dj_win_start = now
            self._dj_last_y = y_now
            self._dj_stage = 5
            return
        if stage == 5:                                   # 下落确认
            wp = self._world()
            y = None if wp is None else float(wp[1])
            dh = self._dj_dh
            moved = None
            if y is not None and self._dj_y0 is not None:
                moved = y - self._dj_y0
                # 判"在落"的口径（C-169）：浅落差 65px 时 30px 固定阈值要等 0.5s 以上，
                # 旧实现 0.30s 就报"未下落"并补跳 —— 补跳起手时人其实已经落到目标平台，
                # 再下跳当然不动，于是一次**成功**的下跳被记成"连续 2 次未下落"
                # （真机 18:59:42 边 (3,1)：y 112→128 判未落，1s 后实测 178 已落 #1）。
                need = self.DJ_FALL_DY
                if dh is not None:
                    need = max(self.DJ_FALL_DY * 0.6, dh * self.DJ_PART_DROP)
                landed = (dh is not None and moved >= dh - 25.0)
                if moved > self.DJ_FALL_DY or moved >= need or landed:
                    self.log(f"[pathfsm] DOWN_JUMP 已穿台 y {self._dj_y0:.0f}→{y:.0f}"
                             f"（+{moved:.0f}px，落差 {('?' if dh is None else int(dh))}px）"
                             f"→ VERIFY")
                    self._goto("VERIFY", now)
                    return
                # 还在垂直运动（先上后下也算）→ 延长观察窗，别急着重发按键。
                # 真机 17:48 的 #2→#1：y0=112，0.1s 后 y=96（跳起上升 16px），
                # 旧实现在这里就判"未下落"并补跳，而下一帧实测 y=178（已经落在 #1）。
                _ly = getattr(self, "_dj_last_y", None)
                _moving = _ly is not None and abs(y - _ly) > 1.5
                _above = moved < -self.DJ_FALL_EPS          # 比起跳点还高 = 人在空中
                if ((_moving or _above)
                        and now + self.DJ_CONFIRM_EXT
                        <= (self._dj_win_start or 0.0) + self.DJ_CONFIRM_MAX):
                    self._dj_confirm_until = max(self._dj_confirm_until,
                                                 now + self.DJ_CONFIRM_EXT)
                self._dj_last_y = y
            if now >= self._dj_confirm_until:
                # 已经有实质位移 → 不是"没触发"，只是掉得慢，交给 VERIFY 判落点，
                # 绝不能补跳（此时人已经在半空/落在目标上）
                if moved is not None and moved > self.DJ_FALL_EPS:
                    self.log(f"[pathfsm] DOWN_JUMP 确认窗到期但已下移 {moved:.0f}px → 交 VERIFY")
                    self._goto("VERIFY", now)
                    return
                if getattr(self, "_dj_retry", 0) < self.DJ_MAX_RETRY:
                    self._dj_retry = getattr(self, "_dj_retry", 0) + 1
                    self._release_all()
                    self._dj_down_at = 0.0
                    self.log(f"[pathfsm] DOWN_JUMP 未下落（y0={self._dj_y0} y={y}）"
                             f"→ 补跳第 {self._dj_retry} 次（全松 {int(self.DJ_RETRY_GAP*1000)}ms 后重发）")
                    self._dj_at = now + self.DJ_RETRY_GAP
                    self._dj_stage = 6
                    return
                # 补试耗尽 → 直接判失败重规划（不再进 VERIFY 空等 1.2s，
                # 也不能让 VERIFY 在"没掉下去"的情况下把这条边记成完成）
                self.log(f"[pathfsm] DOWN_JUMP 连续 {self.DJ_MAX_RETRY} 次未下落 → 判失败")
                self._fail_edge(now, "DOWN_JUMP 连续未下落")
                return
            return
        if stage == 6:                                   # 补跳缓冲结束 → 重跑整套时序
            if now < self._dj_at:
                return
            self._dj_stage = 0
            self._tick_down_jump(now)

    # ---- DOWN_JUMP 辅助 ----
    def _release_down(self):
        try:
            self.rc.drv.key_up("down")
        except Exception:
            pass
        self._dj_down_at = 0.0

    def _dj_world_y(self) -> Optional[float]:
        wp = self._world()
        return None if wp is None else float(wp[1])

    def _dj_window(self) -> float:
        """下落确认窗：落差越大给越久（65px → 0.30+0.15=0.45s；320px → 0.60s）。

        以前固定 0.30s：浅落差 65px 时角色大约需要 0.5s 才落到目标平台，
        0.30s 就报"未下落"→ 补跳时人已经落好 → 被判"连续 2 次未下落"（C-169）。
        """
        dh = self._dj_dh or 0.0
        return self.DJ_CONFIRM_WIN + min(0.30, max(0.0, dh) / 430.0)

    def _edge_drop_px(self) -> Optional[float]:
        """本条边的高差（to.y - from.y，正=向下；负=向上）。取不到节点返回 None。"""
        try:
            src = self.graph.nodes.get(getattr(self.edge, "from_id", None))
            dst = self.graph.nodes.get(getattr(self.edge, "to_id", None))
            if src is None or dst is None:
                return None
            return float(dst.y) - float(src.y)
        except Exception:
            return None

    # ---------------- VERIFY ----------------
    def _is_verify_sibling(self, want: int, pid: int, wp) -> bool:
        """C-207：`pid` 与期望平台在当前 x 处是否"踩着分不清"。

        与走位域同一个几何判据（接缝相连 / 表面高差 ≤56px），但落点判定
        再收紧一档到 `VERIFY_SIBLING_DY`（26px ≈ 1.6 canvas px）：
        落错一层（≥64px）必须照旧判失败。
        """
        if wp is None:
            return False
        try:
            wx = float(wp[0])
        except (TypeError, ValueError):
            return False
        sibs = self._walk_sibling_ids(want, wx)
        if int(pid) not in sibs:
            return False
        nodes = getattr(self.graph, "nodes", None) or {}
        a = nodes.get(int(want))
        b = nodes.get(int(pid))
        if a is None or b is None:
            return False
        try:
            dy = abs(float(a.surface_y_at(wx)) - float(b.surface_y_at(wx)))
        except Exception:
            dy = abs(float(a.y) - float(b.y))
        return dy <= self.VERIFY_SIBLING_DY

    def _climb_alt_landing(self, want: int, pid: int, wp) -> Optional[float]:
        """C-208：爬升类边的落点是不是"同一绳道里的另一层"。

        返回 `落点 - 期望` 的表面高差（负 = 落点更高），不是这种情况返回 None。

        背景见 `CLIMB_ALT_DY` 的注释：绳穿过好几层平台时，`to_id` 只记了其中
        一层，爬到顶实际站上的可能是更上面那层。这不是失败 —— 人确实爬上来了，
        只是"落脚点"和拓扑标注不一致。此时**接受这次爬升，但把控制权交回
        PLAN**，让它按真实平台重新规划（绝不能沿用旧 path 的下一步：那是从
        期望平台出发的边）。
        """
        if wp is None or pid is None:
            return None
        act = str(getattr(self.edge, "action", "")).upper()
        if "CLIMB" not in act:
            return None
        nodes = getattr(self.graph, "nodes", None) or {}
        a = nodes.get(int(want))
        b = nodes.get(int(pid))
        if a is None or b is None:
            return None
        try:
            wx = float(wp[0])
        except (TypeError, ValueError):
            wx = None
        try:
            ay = float(a.surface_y_at(wx)) if wx is not None else float(a.y)
            by = float(b.surface_y_at(wx)) if wx is not None else float(b.y)
        except Exception:
            ay, by = float(a.y), float(b.y)
        dy = by - ay                                   # < 0 = 落点比期望更高
        if abs(dy) > self.CLIMB_ALT_DY:
            return None
        up = "UP" in act or act.endswith("_UP")
        if up and dy > self.CLIMB_ALT_SLACK:            # 上爬却落到更低处 → 真失败
            return None
        if (not up) and dy < -self.CLIMB_ALT_SLACK:     # 下爬却落到更高处 → 真失败
            return None
        lo = max(float(a.x_min), float(b.x_min))
        hi = min(float(a.x_max), float(b.x_max))
        if (hi - lo) < self.CLIMB_ALT_OVERLAP:
            return None
        return dy

    def _tick_verify(self, now: float):
        wp = self._world()
        pid = self._pid(wp, allow_to_id=True)     # C-228：落地核对才允许 to_id 优先
        want = int(getattr(self.edge, "to_id", -1))
        if wp is not None:
            self._track_y(now, wp[1])
        # C-207：落点平台辨识容差 —— `#2/#3`、`#5/#11` 这类接缝兄弟在 x 处表面
        # 只差十几~几十 px，黄点量化后 id 认成兄弟是常态。按 id 严格判会永远
        # "落点不符 → 重规划 → 再跳"，实测把 `2→3` 反复打成失败。
        _sib_ok = (pid is not None and int(pid) != want
                   and self._is_verify_sibling(want, int(pid), wp))
        # C-208：爬绳/爬梯的"同一绳道另一层"落点 → 也算爬到了
        _alt_dy = (None if (pid is None or int(pid) == want or _sib_ok)
                   else self._climb_alt_landing(want, int(pid), wp))
        _alt_ok = _alt_dy is not None
        if (pid is not None and int(pid) == want) or _sib_ok or _alt_ok:
            # C-205：**不能只看 id**。人在空中穿过目标层判定带时 `platform_of()`
            # 也会返回目标 id（残差 ≤60 就收），于是"边完成"后角色还在空中，
            # 下一条 WALK 直接把它带出平台边缘掉回底层（真机 5→4 后掉 #1）。
            # 这里要求真·落地：贴面残差 + Y 在确认窗内不再变化 + 该判据
            # 连续成立 `LAND_HOLD_SEC`（滤掉跳跃顶点的"假站稳"，C-205b）。
            _chk = want if (pid is not None and int(pid) == want) else int(pid)
            if not self._landed_ok(now, wp, _chk, pid):
                if now - self.t_state > self.VERIFY_TIMEOUT:
                    _why = self._land_diag(now, wp, _chk, pid)[1]
                    self._fail_edge(now, f"空中穿过 #{want} 未落地（{_why}）")
                return
            if _sib_ok and not getattr(self, "_verify_sib_logged", False):
                self._verify_sib_logged = True
                self.log(f"[pathfsm] 落点平台辨识 #{want}≈#{pid}"
                         f"（同层接缝，表面差 ≤{self.VERIFY_SIBLING_DY:.0f}px）→ 视为达成")
            # C-198：落点核对（只记录偏差，不判失败，供后续调参）
            self._check_landing_x(wp, want)
            self.stats.edges_done += 1
            self._record_climb_done(now)      # C-229：记录刚完成的边
            self._walk_dev_streak = 0
            self._fail_pos = []          # C-203：成功一条边 → 冻结证据清零
            self._freeze_streak = 0
            if _alt_ok:
                # C-208：爬到顶站的是同一绳道的另一层 → 这次爬升算数，但**不能**
                # 沿用旧 path 的下一步（那是从期望平台出发的边）→ 交回 PLAN 重算。
                self.log(f"[pathfsm] 爬升落点辨识 #{want}→#{pid}"
                         f"（同一绳道，表面差 {float(_alt_dy):+.0f}px ≤{self.CLIMB_ALT_DY:.0f}）"
                         f"→ 以实际平台重新规划")
                self._goto("PLAN", now)
                return
            self.path.pop(0)
            self.log(f"[pathfsm] 边完成 {getattr(self.edge,'from_id',None)}→{want} "
                     f"({getattr(self.edge,'action','')})")
            self._next_edge(now)
            return
        # ---- 快速判失败：下跳明显穿过了目标层（落到更低的平台），不必等满 1.2s ----
        # 只在 DOWN_JUMP 上启用：上跳/平跳的"人在空中或落回起跳台"都属于正常过程，
        # 用 y 高低判断会误杀。（y 越大越低）
        if (str(getattr(self.edge, "action", "")) == "DOWN_JUMP"
                and pid is not None and pid != want):
            cur_node = self.graph.nodes.get(int(pid)) if getattr(self, "graph", None) else None
            want_node = self.graph.nodes.get(want) if getattr(self, "graph", None) else None
            if (cur_node is not None and want_node is not None
                    and float(cur_node.y) > float(want_node.y) + self.VERIFY_BELOW_DY):
                if self._verify_below_since is None:
                    self._verify_below_since = now
                elif now - self._verify_below_since >= self.VERIFY_BELOW_SEC:
                    self._fail_edge(
                        now, f"穿过目标层（期望 #{want} y={int(want_node.y)}，"
                             f"实际 #{pid} y={int(cur_node.y)}）")
                    return
            else:
                self._verify_below_since = None
        # ---- C-198/C-205：稳定停在**错误的**平台上 → 立刻重规划，不再空等 1.2s ----
        # C-205：判据从"pid 不是目标 + Y 稳定"升级为"真·落在那个面上"——
        # 否则人在空中穿过 #3 的判定带时也会判"落点不符"，把一条本来能成的边记失败
        # （真机 13:28:04 `边失败 (2,1) 落点不符（实际 #2，Y 已站稳 0.38s）`）。
        if (pid is not None and wp is not None and not _sib_ok
                and str(getattr(self.edge, "action", "")) != "PORTAL"):
            # PORTAL 走的是传送（本状态机不支持），保留旧的等待语义
            # C-205b：同样要"持续成立"，否则空中擦过某个平台的上沿就判错落点
            if self._landed_ok(now, wp, None, pid):
                self.stats.early_fails += 1
                self._fail_edge(now, f"落点不符（期望 #{want}，实际 #{pid}，"
                                     f"已确认落地 "
                                     f"{self.LAND_CONFIRM_SEC:.2f}s）"
                                     f"{self._land_brief(wp, None, pid)}")
                return
        else:
            self._y_hist.clear()
        # 还没落到目标：给一点落地时间，再判失败
        if now - self.t_state > self.VERIFY_TIMEOUT:
            self._fail_edge(now, f"落点不符（期望 #{want}，实际 #{pid}）"
                                 f"{self._land_brief(wp, want, pid)}")

    def _check_landing_x(self, wp, want: int):
        """落点核对：实际 wx 是否落在 `landing_x_range` / `landing_x` 附近。

        只写日志/事件，不改判定 —— 这份偏差正是后续调 `landing_x` 与
        起跳点（takeoff_x）的依据。
        """
        edge = self.edge
        if edge is None or wp is None:
            return
        try:
            wx = float(wp[0])
        except Exception:
            return
        rng = getattr(edge, "landing_x_range", None)
        lx = getattr(edge, "landing_x", None)
        lo = hi = None
        if rng:
            try:
                lo, hi = sorted((float(rng[0]), float(rng[1])))
            except Exception:
                lo = hi = None
        if lo is None and lx is not None:
            try:
                c = float(lx)
                lo, hi = c - self.LANDING_X_TOL, c + self.LANDING_X_TOL
            except Exception:
                return
        if lo is None:
            return
        if wx < lo:
            dev = wx - lo
        elif wx > hi:
            dev = wx - hi
        else:
            dev = 0.0
        if abs(dev) <= self.LANDING_X_TOL:
            return
        self.stats.landing_devs += 1
        lx_txt = ""
        if lx is not None:
            try:
                lx_txt = f"（landing_x={float(lx):.0f}）"
            except Exception:
                lx_txt = ""
        exp = f"[{lo:.0f},{hi:.0f}]" + lx_txt
        # C-207：把偏差拆成"起跳点偏了多少" + "空中漂了多少"，下次不用再猜
        _take = getattr(self, "_jump_takeoff_wx", None)
        _plan_tx = getattr(edge, "takeoff_x", None)
        _take_txt = ""
        if _take is not None:
            _take_txt = f" 起跳wx={float(_take):.0f}"
            if _plan_tx is not None:
                _take_txt += f"(计划{float(_plan_tx):.0f} Δ={float(_take) - float(_plan_tx):+.0f})"
            _take_txt += f" 空中漂={wx - float(_take):+.0f}"
        self.log(f"[pathfsm] 落点偏差 {getattr(edge,'action','')} "
                 f"#{getattr(edge,'from_id',None)}→#{want} 预期 {exp} "
                 f"实际 wx={wx:.0f} 偏差={dev:+.0f}px{_take_txt}（仅诊断）")
        if self.rl:
            self.rl.log("pathfsm_landing_dev", action=str(getattr(edge, "action", "")),
                        from_id=getattr(edge, "from_id", None), to_id=want,
                        wx=round(wx, 1), lo=round(lo, 1), hi=round(hi, 1),
                        dev=round(dev, 1), landing_x=lx_txt or None)

    # ---------------- 定位冻结护栏（C-203） ----------------
    FREEZE_POS_TOL_PX = 2.0          # 判定"同一个世界坐标"的容差
    FREEZE_MIN_DISTINCT = 3          # 连续这么多条**不同**边在同一位置失败 → 判冻结

    def _note_fail_pos(self, key: Tuple) -> bool:
        """记录一次失败时的世界坐标；返回 True 表示应判为"定位冻结"。"""
        try:
            pos = self.world_fn() if callable(self.world_fn) else None
        except Exception:
            pos = None
        if not pos or pos[0] is None:
            return False
        x, y = float(pos[0]), float(pos[1] if len(pos) > 1 else 0.0)
        tol = self.FREEZE_POS_TOL_PX
        # 只保留"同一位置"的连续失败；一换位置就整段重来
        if self._fail_pos:
            px, py, _pk = self._fail_pos[-1]
            if abs(px - x) > tol or abs(py - y) > tol:
                self._fail_pos = []
        self._fail_pos.append((x, y, key))
        if len(self._fail_pos) > 8:
            self._fail_pos = self._fail_pos[-8:]
        keys = {k for _x, _y, k in self._fail_pos}
        return len(keys) >= self.FREEZE_MIN_DISTINCT

    def _handle_loc_freeze(self, now: float, why: str) -> None:
        """定位冻结：回滚这些"假失败"、不拉黑，改叫上层重置定位并原地重试。"""
        x, y, _ = self._fail_pos[-1]
        n_keys = len({k for _a, _b, k in self._fail_pos})
        self.loc_freeze_hits += 1
        self._freeze_streak += 1
        # C-219：连续第 2 次冻结 → 做一次最小自愈（重新聚焦 + 全松键 + ESC）
        self._loc_freeze_heal(now, why)
        self.stats.failures["loc_freeze"] = self.loc_freeze_hits
        # 关键：同一位置上记下的失败都是"人没动"造成的假失败，必须回滚，
        # 否则 3 条边各背 1 次、再来一轮就都被拉黑了（旧行为正是这样把好边清空的）。
        for _fx, _fy, k in self._fail_pos:
            cur = self._fails.get(k, 0)
            if cur > 1:
                self._fails[k] = cur - 1
            elif cur == 1:
                self._fails.pop(k, None)
            if str(k) in self.stats.failures:
                if self._fails.get(k):
                    self.stats.failures[str(k)] = self._fails[k]
                else:
                    self.stats.failures.pop(str(k), None)
        self.log(f"[pathfsm] 连续 {n_keys} 条不同边都在 world=({x:.0f},{y:.0f}) "
                 f"零位移失败（{why}）→ 判为**定位冻结**，回滚这些假失败、不拉黑边，"
                 f"重置定位后原地重试（第 {self.loc_freeze_hits} 次）")
        self._fail_pos = []
        if callable(self.on_loc_freeze):
            try:
                self.on_loc_freeze(f"pathfsm 连续失败@{x:.0f},{y:.0f}")
            except Exception as exc:
                self.log(f"[pathfsm] 定位重置回调异常（忽略）：{exc}")
        self._release_all()
        self.climb = None
        # 冻结时不重规划（同一位置重规划还是同一条路），改成回到当前边起点重试
        self.state = "PLAN"
        self.t_state = now

    def _fail_edge(self, now: float, why: str):
        key = self._edge_key(self.edge) if self.edge is not None else ("?",)
        # C-203：先看是不是"人没动"（定位冻结）。爬绳失败要排除：那是真物理失败，
        # 世界坐标本来就可能不动（抓着绳原地滑）。
        # C-205：DOWN_JUMP 的"起手取消"也是**拓扑判定**（站错层/底下没路），
        # 不能当定位冻结回滚，否则永远学不到这条边不可行。
        _topo_why = ("爬升" in why or "起手取消" in why)
        if not _topo_why and self._note_fail_pos(key):
            self._handle_loc_freeze(now, why)
            return
        self._fails[key] = self._fails.get(key, 0) + 1
        # C-293：垂直瞬移失败记时刻 —— `edge_penalty` 据此判断"是否还在冷却窗内"
        try:
            _act_f = str(getattr(self.edge, "action", "") or "")
            if _act_f.startswith("TELEPORT") and _act_f.endswith("_UP"):
                self._tp_fail_at[key] = float(now)
        except Exception:                                  # noqa: BLE001
            pass
        # C-207：失败计数变了 → 该边在所有目标下的缓存都作废
        for _ck in [k for k in self._pen_cache if k[0] == key]:
            self._pen_cache.pop(_ck, None)
        self.stats.failures[str(key)] = self._fails[key]
        self.log(f"[pathfsm] 边失败 {key}：{why}（累计 {self._fails[key]} 次）→ 重规划")
        if self._fails[key] >= self.MAX_FAILS_PER_EDGE:
            self._blocked.add(key)
            self.log(f"[pathfsm] 边 {key} 连续失败 {self._fails[key]} 次 → 拉黑，改走其它路线")
        self._release_all()
        self.climb = None
        self._goto("PLAN", now)
