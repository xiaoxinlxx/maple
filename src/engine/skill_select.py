"""skill_select.py - coexist 单群共存的技能选择（纯逻辑，无 IO / 无 sleep / 无锁）

D-230 背景（C-262 留下的三个真实缺陷）：

  1. **群攻只统计"当前朝向"的盒子**。非 `two_way` 群攻时，身后 2 只怪不算数，
     于是一定要先走"回身单攻"——明明转身就能一发打 2 只，却被单体吃掉。
  2. **`hold` 模式的空窗宽限分支在群攻判定之前 return**。它只检查"当前生效盒"，
     群攻条件根本没被评估：连击保持期间新走进来第 2 只怪，要等宽限（~100ms）
     结束才可能切群攻，而且旧实现里"看当前盒"的语义还和主判定不一致。
  3. **统计口径散在三处**（主判定 / `_maybe_aoe_attack` / 宽限分支），
     每处各自 `targets_in_box + band + _is_filtered_mob`，改一处漏两处。

本模块只回答一个问题：**这一 tick 该放哪个技能**，返回 `SkillChoice`。
调用方（`ControlWorker`）负责按键、转身、冷却与日志。

规则（SKILL Phase 5 + 用户要求）：

  R1. 群攻优先：群攻可用（已配置 + 未冷却 + 有 key）且**当前朝向**盒内活怪数
      >= 阈值 → 必放群攻，不允许被单体/单体追击抢占。
      阈值：`coexist`/`single_only` 下为 `max(2, aoe_min_targets)`；
      **`aoe_only` 下固定为 1**（1 只也放群攻，这是该模式的定义，不受
      `aoe_min_targets >= 2` 的 D-230 约束——那条规则只防 coexist 钻空子）。
  R2. 转身即可覆盖：非 `two_way` 群攻时，**转身侧**达到阈值也算"在群攻范围内"。
      但受 `CAST_LOCK` 约束：锁内不得改向（`can_turn=False`）→ 返回
      `kind="defer"`，锁一结束的下一 tick 立刻切群攻（不半途掐掉前摇）。
  R3. 群攻不可用（冷却中 / 未配置 / 数量不足）→ 单体：先当前朝向，再回身单攻盒。
      **仅 `coexist` / `single_only` 生效；`aoe_only` 绝不回落单体**——宁可空转等
      群攻冷却，也不站桩单攻（C-284 实机教训：aoe_only 下回落单体=模式白设）。
  R4. 死亡动画 / 掉落 / 屏蔽区内的框**不计入任何计数**；`is_dead` / `in_region`
      由调用方注入（视觉侧的类别关键词与 `monster=True` 屏蔽区）。

刻意不做的事：不改状态机、不按键、不看时间戳（除传入的 `now` 用于冷却比较）。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.engine.attack_range import AttackParams, build_box, in_box

Box = Tuple[float, float, float, float]

DEFAULT_AOE_MIN_TARGETS: int = 2


def opposite(facing: Optional[str]) -> str:
    return "left" if str(facing) == "right" else "right"


def pool_min_targets(value: Any, default: int = DEFAULT_AOE_MIN_TARGETS) -> int:
    """群攻阈值：**只能调高，不能低于 2**。

    低于 2 会让"≥2 只绝对优先群攻"退化成"1 只也群攻"，与 `coexist` 的定义冲突；
    单只也想放群攻请用 `skills.mode="aoe_only"`（语义明确，不靠阈值钻空子）。
    """
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = int(default)
    return max(2, v)


def collect(monsters: Optional[Iterable],
            anchor: Sequence[float],
            facing: str,
            params: Optional[AttackParams],
            frame_w: float,
            band: float,
            feet_y: float,
            is_dead: Optional[Callable[[Any], bool]] = None,
            in_region: Optional[Callable[[Sequence[float]], bool]] = None
            ) -> Tuple[Optional[Box], List[Any]]:
    """统计盒内活怪：**唯一的命中口径**（盒内 + 同一层 ±band + 非死亡/掉落/屏蔽区）。

    返回 `(box, hits)`；`params is None` 时返回 `(None, [])`。
    盒内判定用 `params.mode`（`aabb` 相交 / `center` 中心点），与 `targets_in_box` 一致。
    """
    if params is None or anchor is None or len(anchor) < 2:
        return None, []
    box = build_box((float(anchor[0]), float(anchor[1])), str(facing or "right"),
                    params, int(frame_w or 1366))
    mode = str(getattr(params, "mode", "aabb") or "aabb")
    out: List[Any] = []
    for m in (monsters or ()):
        bbox = getattr(m, "bbox", None)
        if bbox is None or len(bbox) < 4:
            continue
        try:
            if not in_box(bbox, box, mode):
                continue
            if abs((float(bbox[1]) + float(bbox[3])) - float(feet_y)) > float(band):
                continue
        except (TypeError, ValueError, IndexError):
            continue
        if is_dead is not None and is_dead(m):
            continue
        if in_region is not None and in_region(bbox):
            continue
        out.append(m)
    return box, out


@dataclass
class SkillChoice:
    """一次技能选择的结果（只读；调用方照此执行）。"""

    kind: str = "none"              # aoe | single | rear_single | defer | none
    key: str = ""
    params: Optional[AttackParams] = None
    box: Optional[Box] = None
    hits: List[Any] = field(default_factory=list)
    target: Any = None
    dx: float = 0.0
    turn: Optional[str] = None      # 需要先转身的方向（"left" / "right"）
    threshold: int = DEFAULT_AOE_MIN_TARGETS
    aoe_hits: List[Any] = field(default_factory=list)
    rear_aoe_hits: List[Any] = field(default_factory=list)
    single_hits: List[Any] = field(default_factory=list)
    rear_single_hits: List[Any] = field(default_factory=list)
    aoe_ready: bool = False
    reason: str = ""

    @property
    def aoe_count(self) -> int:
        return len(self.aoe_hits)

    @property
    def rear_aoe_count(self) -> int:
        return len(self.rear_aoe_hits)

    @property
    def single_count(self) -> int:
        return len(self.single_hits)

    @property
    def rear_single_count(self) -> int:
        return len(self.rear_single_hits)

    @property
    def is_attack(self) -> bool:
        return self.kind in ("aoe", "single", "rear_single")

    def counts(self) -> dict:
        """给 `dbg` / 状态接口用的可观测计数。"""
        return {
            "aoe_hits": self.aoe_count,
            "rear_aoe_hits": self.rear_aoe_count,
            "single_hits": self.single_count,
            "rear_single_hits": self.rear_single_count,
            "aoe_threshold": int(self.threshold),
            "aoe_ready": bool(self.aoe_ready),
            "skill_kind": self.kind,
        }


def _nearest(hits: List[Any], anchor_x: float) -> Optional[Any]:
    if not hits:
        return None
    try:
        return min(hits, key=lambda m: abs(float(m.center[0]) - float(anchor_x)))
    except (TypeError, ValueError, IndexError, AttributeError):
        return hits[0]


def choose_skill(*,
                 monsters: Optional[Iterable],
                 anchor: Sequence[float],
                 facing: str,
                 frame_w: float = 1366,
                 band: float = 70.0,
                 aoe_params: Optional[AttackParams] = None,
                 aoe_cfg: Optional[dict] = None,
                 single_params: Optional[AttackParams] = None,
                 single_key: str = "",
                 mode: str = "coexist",
                 now: float = 0.0,
                 aoe_cd_until: float = 0.0,
                 aoe_min_targets: int = DEFAULT_AOE_MIN_TARGETS,
                 can_turn: bool = True,
                 current_kind: str = "",
                 is_dead: Optional[Callable[[Any], bool]] = None,
                 in_region: Optional[Callable[[Sequence[float]], bool]] = None
                 ) -> SkillChoice:
    """算出本 tick 的技能选择（无副作用）。

    `can_turn=False` 表示当前处于 `CAST_LOCK`（刚出招，改向会掐掉前摇）。
    `current_kind` 是"正在放的技能种类"（aoe / single / rear_single / push / ""）——
    单体打到一半、群攻条件刚刚达成时，必须**等施法锁结束再切**，不半途掐掉前摇。
    """
    md = str(mode or "coexist").strip().lower()
    if md not in ("coexist", "single_only", "aoe_only"):
        md = "coexist"
    # C-284：aoe_only 的定义就是"1 只也放群攻"——阈值固定 1，
    # 不吃 `aoe_min_targets >= 2`（那是 coexist 防钻空子的下限，见 D-230）。
    if md == "aoe_only":
        thr = 1
    else:
        thr = pool_min_targets(aoe_min_targets)
    ax = float(anchor[0]) if anchor is not None and len(anchor) >= 2 else 0.0
    fy = float(anchor[1]) if anchor is not None and len(anchor) >= 2 else 0.0
    back = opposite(facing)

    ch = SkillChoice(threshold=thr, reason="")
    _ab = _rb = _sb = _rbs = None      # 各盒的 box（供 dbg / last_box 用）

    def _collect(p, face):
        return collect(monsters, anchor, face, p, frame_w, band, fy,
                       is_dead=is_dead, in_region=in_region)

    # ---- 群攻（当前朝向 / 转身侧）----
    aoe_key = str(((aoe_cfg or {}).get("key") or "")).strip()
    ch.aoe_ready = bool(aoe_params is not None and aoe_key and now >= float(aoe_cd_until))
    if aoe_params is not None:
        _ab, ch.aoe_hits = _collect(aoe_params, facing)
        if not bool(getattr(aoe_params, "two_way", False)):
            _rb, ch.rear_aoe_hits = _collect(aoe_params, back)

    # ---- 单体（当前朝向 / 回身）----
    _sb, ch.single_hits = _collect(single_params, facing)
    if single_params is not None and not bool(getattr(single_params, "two_way", False)):
        _rbs, ch.rear_single_hits = _collect(single_params, back)

    # R1：当前朝向就够阈值 → 直接群攻（不看单体有没有目标）
    if md in ("coexist", "aoe_only") and ch.aoe_ready and ch.aoe_count >= thr:
        if current_kind in ("single", "rear_single") and not can_turn:
            # 单体前摇未走完：等 CAST_LOCK 结束再切，别在半途换键（会掐掉这一发）
            ch.kind = "defer"
            ch.reason = f"单体施法中，CAST_LOCK 结束后切群攻（{ch.aoe_count} 只 ≥ {thr}）"
            ch.hits = list(ch.aoe_hits)
            return ch
        ch.kind = "aoe"
        ch.key = aoe_key
        ch.params = aoe_params
        ch.box = _ab
        ch.hits = list(ch.aoe_hits)
        ch.reason = f"群攻 {ch.aoe_count} 只 ≥ {thr}"
        return _finish(ch, ax)

    # R2：转身即可覆盖
    if md in ("coexist", "aoe_only") and ch.aoe_ready and ch.rear_aoe_count >= thr:
        if not can_turn:
            ch.kind = "defer"
            ch.reason = f"CAST_LOCK 内不改向（转身侧群攻 {ch.rear_aoe_count} 只）"
            return ch
        ch.kind = "aoe"
        ch.key = aoe_key
        ch.params = aoe_params
        ch.box = _rb
        ch.hits = list(ch.rear_aoe_hits)
        ch.turn = back
        ch.reason = f"转身群攻 {ch.rear_aoe_count} 只 ≥ {thr}"
        return _finish(ch, ax)

    # R3：单体（当前朝向优先，其次回身盒）——仅 coexist / single_only；
    #     **aoe_only 绝不回落单体**（C-284）：宁可空转等群攻冷却，1 只也要等群攻。
    if md != "aoe_only":
        _single_min = max(1, int(getattr(single_params, "min_targets", 1) or 1))
        _skey = str(single_key or "").strip()
        if single_params is not None and _skey and ch.single_count >= _single_min:
            ch.kind = "single"
            ch.key = _skey
            ch.params = single_params
            ch.box = _sb
            ch.hits = list(ch.single_hits)
            ch.reason = f"单体 {ch.single_count} 只"
            return _finish(ch, ax)
        if single_params is not None and _skey and ch.rear_single_count >= _single_min:
            ch.kind = "rear_single"
            ch.key = _skey
            ch.params = single_params
            ch.box = _rbs
            ch.hits = list(ch.rear_single_hits)
            ch.turn = back
            ch.reason = f"回身单体 {ch.rear_single_count} 只"
            return _finish(ch, ax)

    ch.kind = "none"
    if md == "aoe_only":
        ch.reason = ("群攻冷却中（aoe_only 不回落单体）" if not ch.aoe_ready
                     else f"活怪不足阈值（群攻 {ch.aoe_count}/{thr}）")
    elif aoe_params is not None and not ch.aoe_ready:
        ch.reason = "群攻冷却中且单体不可用"
    elif ch.aoe_count or ch.rear_aoe_count:
        ch.reason = f"活怪不足阈值（群攻 {ch.aoe_count}/{thr}）"
    else:
        ch.reason = "盒内无活怪"
    return ch


def _default_is_dead(m: Any, death_class_ids: Optional[Iterable[int]] = None) -> bool:
    if bool(getattr(m, "dying", False)):
        return True
    name = str(getattr(m, "name", "") or "").lower()
    if any(tok in name for tok in ("dying", "die", "dead", "drop", "item", "meso")):
        return True
    if death_class_ids is not None:
        cid = getattr(m, "cls_id", getattr(m, "class_id", None))
        try:
            if cid is not None and int(cid) in set(death_class_ids):
                return True
        except (TypeError, ValueError):
            pass
    return False


def _default_in_exclusion(m: Any, exclusion_regions: Optional[Sequence[dict]] = None) -> bool:
    if not exclusion_regions:
        return False
    try:
        cx, cy = float(m.center[0]), float(m.center[1])
    except (TypeError, ValueError, IndexError, AttributeError):
        return False
    for reg in exclusion_regions:
        if not isinstance(reg, dict) or not reg.get("monster", True):
            continue
        rx, ry = float(reg.get("x", 0)), float(reg.get("y", 0))
        rw, rh = float(reg.get("w", 0)), float(reg.get("h", 0))
        if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
            return True
    return False


def find_best_weighted_stand_x(
    points: Optional[Iterable[Tuple[float, float]]],
    aoe_params: Optional[AttackParams],
    *,
    anchor_x: float,
    facing: str = "right",
    frame_w: int = 1366,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    min_weight: float = 1.0,
    center_bias: float = 0.0,
    centroid_weight: float = 0.5,
) -> Optional[Tuple[float, str, float]]:
    """通用 1D 扫描线加权最优站位 X（纯函数，O(N log N)，< 0.5ms）。

    给定带权点集 ``(x, weight)``，对每个 ``aoe_params`` 合法覆盖区间 ``[lo, hi]``
    夹在 ``[x_min, x_max]`` 后扫描求覆盖权重最大的区间 ``[L, R]``；
    当 ``center_bias > 0`` 时，将站位从贴边最近点 ``nearest_x`` 向区间中点与
    该组点几何重心的加权黄金位置平滑偏置，给怪物游走留出左右缓冲余量。
    返回 ``(stand_x, best_facing, best_weight)``。
    """
    if aoe_params is None or not points:
        return None
    pts: List[Tuple[float, float]] = []
    for item in points:
        try:
            px, pw = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if pw > 0.0:
            pts.append((px, pw))
    if not pts:
        return None

    lo_bound = float(x_min) if x_min is not None else -1e9
    hi_bound = float(x_max) if x_max is not None else 1e9
    if lo_bound > hi_bound:
        return None

    scale = max(0.25, float(frame_w) / 1366.0)
    f_px = max(1.0, float(getattr(aoe_params, "front", 150.0) or 150.0) * scale)
    b_px = max(0.0, float(getattr(aoe_params, "back", 0.0) or 0.0) * scale)
    two_way = bool(getattr(aoe_params, "two_way", False))

    ax = float(anchor_x)
    cur_face = "left" if str(facing or "").lower() == "left" else "right"
    faces = (cur_face,) if two_way else (cur_face, opposite(cur_face))
    min_w = float(min_weight)
    cb = max(0.0, min(1.0, float(center_bias)))
    wc = max(0.0, min(1.0, float(centroid_weight)))

    best: Optional[Tuple[float, float, int, float, float, str]] = None
    for face in faces:
        # 事件：(pos, kind[0=start,1=end], delta_w, delta_wx)
        events: List[Tuple[float, int, float, float]] = []
        for mx, mw in pts:
            if two_way:
                lo, hi = mx - f_px, mx + f_px
            elif face == "right":
                lo, hi = mx - f_px, mx + b_px
            else:
                lo, hi = mx - b_px, mx + f_px
            lo = max(lo_bound, lo)
            hi = min(hi_bound, hi)
            if lo <= hi:
                wx = mw * mx
                events.append((lo, 0, mw, wx))
                events.append((hi, 1, -mw, -wx))
        if not events:
            continue
        events.sort(key=lambda e: (e[0], e[1]))
        cur_w = 0.0
        cur_wx = 0.0
        n_ev = len(events)
        def _eval_seg(seg_lo: float, seg_hi: float) -> None:
            nonlocal best
            if cur_w <= 1e-9 or cur_w + 1e-9 < min_w or seg_lo > seg_hi:
                return
            nearest_x = max(seg_lo, min(seg_hi, ax))
            if cb > 0.0:
                mid_x = 0.5 * (seg_lo + seg_hi)
                centroid_x = cur_wx / cur_w
                clamped_c = max(seg_lo, min(seg_hi, centroid_x))
                golden_x = (1.0 - wc) * mid_x + wc * clamped_c
                sx = max(seg_lo, min(seg_hi, nearest_x + cb * (golden_x - nearest_x)))
            else:
                sx = nearest_x
            cand = (
                -round(cur_w, 6),
                abs(nearest_x - ax),
                0 if face == cur_face else 1,
                -(seg_hi - seg_lo) if cb > 0.0 else abs(sx - ax),
                sx,
                face,
            )
            if best is None or cand < best:
                best = cand

        i = 0
        while i < n_ev:
            x_now = events[i][0]
            had_start = False
            while i < n_ev and events[i][0] == x_now and events[i][1] == 0:
                had_start = True
                cur_w += events[i][2]
                cur_wx += events[i][3]
                i += 1
            if had_start:
                next_x = events[i][0] if i < n_ev else x_now
                _eval_seg(x_now, next_x)
            while i < n_ev and events[i][0] == x_now and events[i][1] == 1:
                cur_w += events[i][2]
                cur_wx += events[i][3]
                i += 1
            if i < n_ev and events[i][0] > x_now:
                _eval_seg(x_now, events[i][0])

    if best is None:
        return None
    return (float(best[4]), str(best[5]), float(-best[0]))


def find_best_aoe_stand_x(
    monsters: Optional[Iterable],
    aoe_params: Optional[AttackParams],
    *,
    anchor_x: float,
    anchor_y: Optional[float] = None,
    facing: str = "right",
    frame_w: int = 1366,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    level_band_px: float = 70.0,
    is_dead: Optional[Callable[[Any], bool]] = None,
    in_region: Optional[Callable[[Sequence[float]], bool]] = None,
    exclusion_regions: Optional[Sequence[dict]] = None,
    death_class_ids: Optional[Iterable[int]] = None,
    min_targets: int = DEFAULT_AOE_MIN_TARGETS,
    center_bias: float = 0.0,
    centroid_weight: float = 0.5,
) -> Optional[Tuple[float, str, int]]:
    """SKILL.md Phase 5 §1：1D 扫描线求群攻最优站位 X（纯函数，O(N log N)）。

    对同层活怪（过滤死亡动画与 monster 屏蔽区）按 ``aoe_params`` 的前/后半径构造
    可覆盖每只怪的站位区间 ``[lo, hi]``，钳位到 ``[x_min, x_max]`` 后扫描求覆盖怪数
    最多的区间。``center_bias == 0`` 时取最少位移贴边点；``center_bias > 0`` 时启用
    黄金重心偏置，向区间中点与怪群重心加权偏置，留出游走缓冲余量。

    返回 ``(stand_x, best_facing, best_count)``；覆盖数不足 ``min_targets`` 时返回 ``None``。
    """
    if aoe_params is None or not monsters:
        return None
    thr = max(1, int(min_targets))

    alive_xs: List[float] = []
    for m in monsters:
        if is_dead is not None:
            if is_dead(m):
                continue
        elif _default_is_dead(m, death_class_ids):
            continue
        bbox = getattr(m, "bbox", None)
        if in_region is not None and bbox is not None:
            if in_region(bbox):
                continue
        elif _default_in_exclusion(m, exclusion_regions):
            continue
        try:
            mx = float(m.center[0])
            if anchor_y is not None:
                if bbox is not None and len(bbox) >= 4:
                    my = float(bbox[1]) + float(bbox[3])
                else:
                    my = float(m.center[1])
                if abs(my - float(anchor_y)) > float(level_band_px):
                    continue
        except (TypeError, ValueError, IndexError, AttributeError):
            continue
        alive_xs.append(mx)

    if len(alive_xs) < thr:
        return None

    res = find_best_weighted_stand_x(
        [(mx, 1.0) for mx in alive_xs],
        aoe_params,
        anchor_x=anchor_x,
        facing=facing,
        frame_w=frame_w,
        x_min=x_min,
        x_max=x_max,
        min_weight=float(thr),
        center_bias=center_bias,
        centroid_weight=centroid_weight,
    )
    if res is None:
        return None
    return (float(res[0]), str(res[1]), int(round(res[2])))


class MobHeatmap:
    """L4 在线出怪热力滑动窗口（纯内存结构，无 IO / 无锁，控制环调用 < 0.3ms）。

    按平台 ID 维护最近 ``window_sec`` 秒内的世界 X 刷怪/见怪格子权重，
    自动淘汰过期冷清点，并复用 ``find_best_weighted_stand_x`` 计算夹在安全围栏内的黄金蹲点。
    """

    def __init__(
        self,
        window_sec: float = 240.0,
        grid_px: float = 40.0,
        sample_interval_sec: float = 0.5,
        min_samples: int = 3,
        max_records_per_pid: int = 400,
    ) -> None:
        self.window_sec = max(10.0, float(window_sec))
        self.grid_px = max(5.0, float(grid_px))
        self.sample_interval_sec = max(0.05, float(sample_interval_sec))
        self.min_samples = max(1, int(min_samples))
        self.max_records_per_pid = max(32, int(max_records_per_pid))
        self._records: Dict[int, deque] = {}
        self._last_sample_ts: Dict[int, float] = {}

    def prune(self, pid: int, now: float) -> None:
        q = self._records.get(int(pid))
        if not q:
            return
        cutoff = float(now) - self.window_sec
        while q and q[0][0] < cutoff:
            q.popleft()

    def record(
        self,
        pid: int,
        world_xs: Optional[Iterable[float]],
        now: float,
        *,
        force: bool = False,
    ) -> int:
        ipid = int(pid)
        ts = float(now)
        last = float(self._last_sample_ts.get(ipid, -1e9))
        if not force and (ts - last) < self.sample_interval_sec:
            return 0
        xs: List[float] = []
        for raw_x in (world_xs or ()):
            try:
                vx = float(raw_x)
            except (TypeError, ValueError):
                continue
            if vx == vx:  # exclude NaN
                xs.append(vx)
        if not xs:
            return 0
        self._last_sample_ts[ipid] = ts
        q = self._records.get(ipid)
        if q is None:
            q = deque(maxlen=self.max_records_per_pid)
            self._records[ipid] = q
        self.prune(ipid, ts)
        g = self.grid_px
        added = 0
        for vx in xs:
            bx = round(vx / g) * g
            q.append((ts, float(bx)))
            added += 1
        return added

    def bucket_weights(self, pid: int, now: float) -> List[Tuple[float, float]]:
        ipid = int(pid)
        self.prune(ipid, now)
        q = self._records.get(ipid)
        if not q:
            return []
        agg: Dict[float, float] = {}
        for _ts, bx in q:
            agg[bx] = agg.get(bx, 0.0) + 1.0
        return sorted(agg.items())

    def golden_camp_x(
        self,
        pid: int,
        aoe_params: Optional[AttackParams],
        *,
        now: float,
        anchor_x: float,
        x_min: Optional[float] = None,
        x_max: Optional[float] = None,
        facing: str = "right",
        frame_w: int = 1366,
        center_bias: float = 0.85,
    ) -> Optional[Tuple[float, float]]:
        buckets = self.bucket_weights(int(pid), now)
        if not buckets:
            return None
        total_w = sum(w for _x, w in buckets)
        if total_w < float(self.min_samples):
            return None
        if aoe_params is None:
            # 退化：无群攻参数时选最高权格子（夹在围栏内）
            lo_b = float(x_min) if x_min is not None else -1e9
            hi_b = float(x_max) if x_max is not None else 1e9
            if lo_b > hi_b:
                return None
            best_x, best_w = max(buckets, key=lambda kv: (kv[1], -abs(kv[0] - float(anchor_x))))
            return (max(lo_b, min(hi_b, best_x)), float(best_w))
        res = find_best_weighted_stand_x(
            buckets,
            aoe_params,
            anchor_x=anchor_x,
            facing=facing,
            frame_w=frame_w,
            x_min=x_min,
            x_max=x_max,
            min_weight=1.0,
            center_bias=center_bias,
            centroid_weight=0.5,
        )
        if res is None:
            return None
        return (float(res[0]), float(res[2]))


def _finish(ch: SkillChoice, anchor_x: float) -> SkillChoice:
    """补上 target / dx（纯计算，不做任何 IO）。"""
    t = _nearest(ch.hits, anchor_x)
    ch.target = t
    if t is not None:
        try:
            ch.dx = float(t.center[0]) - float(anchor_x)
        except (TypeError, ValueError, IndexError, AttributeError):
            ch.dx = 0.0
    return ch
