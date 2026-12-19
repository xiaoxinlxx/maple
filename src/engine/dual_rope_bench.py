"""dual_rope_bench.py - 双机全链路 50 轮闭环爬绳压测引擎（C-374 / D-321）。

严格遵守 SKILL.md 与 AGENTS.md 硬约束：
1. **40Hz 控制环零阻塞**：状态机内部完全禁止 `time.sleep`，全部用单调时间戳推进；
2. **双机纯净隔离**：零本地抓屏、零本地合成输入、零读游戏内存、零 SHM 创建；
3. **贴合真机链路**：直接驱动 `ClimbSession` + `PathFSM` + `RopeSensor`，
   覆盖左右双来向随机错位、16px 小地图量化相位、受击击退单列统计、
   `RopeSensor.head_roi_match` 得分分布与 JSONL 逐轮落盘。
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.engine.climb_fsm import ClimbCfg, ClimbSession
from src.engine.path_fsm import PathFSM


_CLIMB_ACTIONS = (
    "CLIMB_UP",
    "CLIMB_ROPE",
    "CLIMB_ROPE_UP",
    "CLIMB_LADDER_UP",
    "JUMP_CLIMB_ROPE_UP",
    "JUMP_CLIMB_LADDER_UP",
)


@dataclass
class BenchTarget:
    """目标爬绳及上下层平台几何描述。"""

    ladder_id: int
    bottom_pid: int
    top_pid: int
    rope_x: float
    top_y: Optional[float]
    bottom_y: Optional[float]
    gap_px: float
    low_x_min: float
    low_x_max: float
    top_x_min: float
    top_x_max: float
    return_ok: bool = True
    return_cost: float = 0.0


@dataclass
class DualBenchConfig:
    """双机闭环爬绳压测参数配置。"""

    rounds: int = 50
    ladder_id: Optional[int] = None
    offset_min_px: float = 50.0
    offset_max_px: float = 160.0
    edge_guard_px: float = 40.0
    walk_tol_px: float = 10.0
    settle_stable_sec: float = 0.25
    settle_max_wait_sec: float = 2.0
    settle_vx_thr: float = 15.0
    settle_dx_thr: float = 2.0
    descend_timeout_sec: float = 60.0
    descend_stable_sec: float = 0.35
    offset_timeout_sec: float = 8.0
    climb_timeout_sec: float = 28.0
    verify_top_sec: float = 1.5
    max_consec_failures: int = 5
    seed: Optional[int] = None
    golden_diag_approach: bool = False
    head_score_thr: float = 0.70
    jsonl_path: str = ""


def _platform_bounds(graph: Any, pid: int) -> Tuple[float, float, float]:
    node = graph.nodes[pid]
    return float(node.x_min), float(node.x_max), float(node.y)


def list_bench_targets(graph: Any) -> List[BenchTarget]:
    """列出地图上所有可作为双机爬绳压测目标的爬绳通道（含回落可达性检查）。"""
    out: List[BenchTarget] = []
    seen_lids = set()
    raw_edges = getattr(graph, "edges", None) or []
    if isinstance(raw_edges, dict):
        edges = [e for es in raw_edges.values() for e in (es or ())]
    else:
        edges = list(raw_edges)
    raw_ladders = getattr(graph, "ladder_ropes", None) or {}
    if isinstance(raw_ladders, dict):
        ladders_map = raw_ladders
    else:
        ladders_map = {
            int(getattr(lr, "id")): lr
            for lr in raw_ladders
            if getattr(lr, "id", None) is not None
        }
    nodes = getattr(graph, "nodes", {}) or {}
    find_path = getattr(graph, "find_path", None)

    for e in edges:
        if getattr(e, "action", None) not in _CLIMB_ACTIONS:
            continue
        lid = getattr(e, "ladder_id", None)
        if lid is None or lid in seen_lids:
            continue
        b_pid = getattr(e, "from_id", getattr(e, "from_pid", None))
        t_pid = getattr(e, "to_id", getattr(e, "to_pid", None))
        if b_pid not in nodes or t_pid not in nodes:
            continue
        seen_lids.add(lid)
        lx0, lx1, by = _platform_bounds(graph, b_pid)
        tx0, tx1, ty = _platform_bounds(graph, t_pid)
        lr = ladders_map.get(lid) or ladders_map.get(int(lid))
        rx = getattr(lr, "x", None) if lr is not None else None
        if rx is None:
            rx = getattr(e, "trigger_x", None)
        if rx is None:
            rx = getattr(e, "takeoff_x", None)
        if rx is None:
            rx = getattr(e, "landing_x", None)
        if rx is None:
            continue
        rx_f = float(rx)

        top_y = ty
        bottom_y = by
        if lr is not None:
            _y_top = getattr(lr, "y1", getattr(lr, "y_top", None))
            _y_bot = getattr(lr, "y2", getattr(lr, "y_bottom", None))
            if _y_top is not None:
                top_y = float(_y_top)
            if _y_bot is not None:
                bottom_y = float(_y_bot)

        ret_ok = True
        ret_cost = 0.0
        if callable(find_path):
            try:
                ret_path = find_path(t_pid, b_pid)
                if not ret_path:
                    ret_ok = False
                else:
                    ret_cost = sum(float(getattr(pe, "cost", 1.0) or 1.0) for pe in ret_path)
            except Exception:
                ret_ok = False

        b_node = nodes[b_pid]
        surface_fn = getattr(b_node, "surface_y_at", None)
        ground_y = float(surface_fn(rx_f)) if callable(surface_fn) else float(by)
        gap_px = max(0.0, ground_y - float(bottom_y)) if bottom_y is not None else 0.0
        out.append(BenchTarget(
            ladder_id=int(lid),
            bottom_pid=int(b_pid),
            top_pid=int(t_pid),
            rope_x=rx_f,
            top_y=float(top_y) if top_y is not None else None,
            bottom_y=float(bottom_y) if bottom_y is not None else None,
            gap_px=gap_px,
            low_x_min=lx0,
            low_x_max=lx1,
            top_x_min=tx0,
            top_x_max=tx1,
            return_ok=ret_ok,
            return_cost=ret_cost,
        ))
    out.sort(key=lambda t: t.ladder_id)
    return out


def select_bench_target(
    graph: Any,
    ladder_id: Optional[int] = None,
    cur_pid: Optional[int] = None,
    cur_wx: Optional[float] = None,
) -> BenchTarget:
    """选择一根适合闭环压测的目标绳（可显式指定 `ladder_id` 或自动挑最宽双侧可返路线）。"""
    targets = list_bench_targets(graph)
    if not targets:
        raise ValueError("当前地图没有可用于爬绳压测的 CLIMB 边")
    if ladder_id is not None:
        for t in targets:
            if int(t.ladder_id) == int(ladder_id):
                return t
        avail = [t.ladder_id for t in targets]
        raise ValueError(f"未找到 ladder_id={ladder_id}（可用：{avail}）")

    def _score(t: BenchTarget) -> Tuple[int, int, float, float]:
        room_l = max(0.0, t.rope_x - t.low_x_min)
        room_r = max(0.0, t.low_x_max - t.rope_x)
        two_side_room = min(room_l, room_r)
        cur_bonus = 1 if (cur_pid is not None and cur_pid in (t.bottom_pid, t.top_pid)) else 0
        dist_pen = 0.0 if cur_wx is None else -abs(t.rope_x - float(cur_wx))
        return (1 if t.return_ok else 0, cur_bonus, two_side_room, dist_pen)

    return max(targets, key=_score)


def _pick_offset_target(
    rope_x: float,
    x_min: float,
    x_max: float,
    cfg: DualBenchConfig,
    rng: random.Random,
    round_idx: int,
) -> Tuple[float, str, float]:
    """在 `[x_min + guard, x_max - guard]` 内选取左右平衡的 50~160px 随机错位点。

    Returns:
        (offset_x, approach_dir, signed_offset_from_rope)
    """
    guard = float(cfg.edge_guard_px)
    lo_bound = float(x_min) + guard
    hi_bound = float(x_max) - guard
    d_min = max(16.0, float(cfg.offset_min_px))
    d_max = max(d_min + 1.0, float(cfg.offset_max_px))

    left_lo = max(lo_bound, rope_x - d_max)
    left_hi = min(hi_bound, rope_x - d_min)
    right_lo = max(lo_bound, rope_x + d_min)
    right_hi = min(hi_bound, rope_x + d_max)

    can_left = left_lo <= left_hi
    can_right = right_lo <= right_hi

    if can_left and can_right:
        # 奇偶轮交替保证左/右双来向样本数均衡；同侧内部均匀采样覆盖 16px 相位
        prefer_left = (round_idx % 2 == 1)
        side_left = prefer_left
    elif can_left:
        side_left = True
    elif can_right:
        side_left = False
    else:
        # 极端窄台兜底：取离绳尽量远但留在安全边界内的点
        cand_l = max(lo_bound, rope_x - d_min)
        cand_r = min(hi_bound, rope_x + d_min)
        if abs(cand_l - rope_x) >= abs(cand_r - rope_x):
            x = cand_l
        else:
            x = cand_r
        approach_dir = "right" if x < rope_x else "left"
        return x, approach_dir, x - rope_x

    if side_left:
        x = rng.uniform(left_lo, left_hi)
        return x, "right", x - rope_x
    x = rng.uniform(right_lo, right_hi)
    return x, "left", x - rope_x


def classify_failure(
    *,
    ok: bool,
    knock_events: int = 0,
    abort_reason: str = "",
    phase_at_fail: str = "",
    end_wy: Optional[float] = None,
    bottom_y: Optional[float] = None,
    end_pid: Optional[int] = None,
    bottom_pid: Optional[int] = None,
    timed_out: bool = False,
) -> Tuple[str, bool]:
    """将失败结果拆分为「疑似受击击退」与「纯算法失败原因」。"""
    if ok:
        return "", False

    reason = str(abort_reason or "")
    suspected_knock = bool(
        int(knock_events or 0) > 0
        or any(tok in reason for tok in ("受击", "击退", "击飞", "无敌"))
    )
    if suspected_knock:
        return "knockback_interrupted", True

    if any(tok in reason for tok in ("重锚", "不可信", "视野", "reanchor")):
        return "vision_reanchor_overflow", False

    if any(tok in reason for tok in ("掉", "越界", "离开平台")):
        return "fell_off", False

    if (
        end_wy is not None
        and bottom_y is not None
        and float(end_wy) > float(bottom_y) + 35.0
        and end_pid != bottom_pid
    ):
        return "fell_off", False

    if timed_out or "超时" in reason or "timeout" in reason.lower():
        return "timeout", False

    if phase_at_fail in ("DESCEND", "OFFSET_MOVE", "SETTLE"):
        return f"{phase_at_fail.lower()}_failed", False

    return "miss_grab", False


def _percentile(sorted_vals: List[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_bench_records(
    records: List[Dict[str, Any]],
    head_score_thr: float = 0.70,
) -> Dict[str, Any]:
    """聚合 50 轮闭环压测的细粒度统计指标。"""
    n = len(records)
    if n == 0:
        return {
            "total_rounds": 0,
            "success_rounds": 0,
            "total_success_rate": 0.0,
            "one_shot_rounds": 0,
            "one_shot_rate": 0.0,
            "avg_duration_sec": 0.0,
            "avg_scan_count": 0.0,
            "avg_walk_returns": 0.0,
            "avg_settle_wait_sec": 0.0,
            "head_samples": 0,
            "head_hits": 0,
            "head_hit_rate": 0.0,
            "head_accepted_hits": 0,
            "head_accepted_rate": 0.0,
            "head_score_thr": float(head_score_thr),
            "head_score_mean": None,
            "head_score_min": None,
            "head_score_p10": None,
            "head_score_p50": None,
            "head_score_p90": None,
            "head_score_max": None,
            "knockback_failures": 0,
            "pure_algo_failures": 0,
            "algo_success_rate_excl_knockback": 0.0,
            "failure_breakdown": {},
            "by_direction": {},
            "phase_coverage": [],
        }

    ok_n = sum(1 for r in records if bool(r.get("ok")))
    one_shot_n = sum(1 for r in records if bool(r.get("one_shot")))
    durations = [float(r.get("duration_sec", 0.0) or 0.0) for r in records]
    scans = [float(r.get("scan_count", 0) or 0) for r in records]
    walks = [float(r.get("walk_returns", 0) or 0) for r in records]
    settles = [float(r.get("settle_wait_sec", 0.0) or 0.0) for r in records]

    all_scores: List[float] = []
    head_samples = 0
    head_hits = 0
    head_accepted_hits = 0
    for r in records:
        sc = [float(x) for x in (r.get("head_scores") or [])]
        all_scores.extend(sc)
        if sc:
            head_samples += len(sc)
            head_hits += sum(1 for x in sc if x >= float(head_score_thr))
        else:
            head_samples += int(r.get("head_samples", 0) or 0)
            head_hits += int(r.get("head_hits", 0) or 0)
        if r.get("head_accepted_hits") is not None:
            head_accepted_hits += int(r.get("head_accepted_hits", 0) or 0)
        else:
            head_accepted_hits += (
                sum(1 for x in sc if x >= float(head_score_thr))
                if sc else int(r.get("head_hits", 0) or 0)
            )
    sorted_scores = sorted(all_scores)

    knock_fail = 0
    algo_fail = 0
    breakdown: Dict[str, int] = {}
    for r in records:
        if r.get("ok"):
            continue
        reason = str(r.get("failure_reason") or "unknown")
        breakdown[reason] = breakdown.get(reason, 0) + 1
        if r.get("suspected_knockback"):
            knock_fail += 1
        else:
            algo_fail += 1

    non_knock_total = n - knock_fail
    algo_rate = (ok_n / non_knock_total) if non_knock_total > 0 else 0.0

    by_dir: Dict[str, Dict[str, Any]] = {}
    for d in ("left", "right"):
        sub = [r for r in records if r.get("approach_dir") == d]
        if sub:
            d_ok = sum(1 for r in sub if r.get("ok"))
            d_1s = sum(1 for r in sub if r.get("one_shot"))
            by_dir[d] = {
                "rounds": len(sub),
                "success": d_ok,
                "success_rate": d_ok / len(sub),
                "one_shot": d_1s,
                "one_shot_rate": d_1s / len(sub),
            }

    phases = sorted({int(r["quant_phase"]) for r in records if r.get("quant_phase") is not None})

    return {
        "total_rounds": n,
        "success_rounds": ok_n,
        "total_success_rate": ok_n / n,
        "one_shot_rounds": one_shot_n,
        "one_shot_rate": one_shot_n / n,
        "avg_duration_sec": sum(durations) / n,
        "avg_scan_count": sum(scans) / n,
        "avg_walk_returns": sum(walks) / n,
        "avg_settle_wait_sec": sum(settles) / n,
        "head_samples": head_samples,
        "head_hits": head_hits,
        "head_hit_rate": (head_hits / head_samples) if head_samples > 0 else 0.0,
        "head_accepted_hits": head_accepted_hits,
        "head_accepted_rate": (head_accepted_hits / head_samples) if head_samples > 0 else 0.0,
        "head_score_thr": float(head_score_thr),
        "head_score_mean": (sum(sorted_scores) / len(sorted_scores)) if sorted_scores else None,
        "head_score_min": sorted_scores[0] if sorted_scores else None,
        "head_score_p10": _percentile(sorted_scores, 0.10),
        "head_score_p50": _percentile(sorted_scores, 0.50),
        "head_score_p90": _percentile(sorted_scores, 0.90),
        "head_score_max": sorted_scores[-1] if sorted_scores else None,
        "knockback_failures": knock_fail,
        "pure_algo_failures": algo_fail,
        "algo_success_rate_excl_knockback": algo_rate,
        "failure_breakdown": breakdown,
        "by_direction": by_dir,
        "phase_coverage": phases,
    }


def format_bench_summary(summary: Dict[str, Any]) -> str:
    """格式化双机 50 轮闭环爬绳压测汇总报告。"""
    n = summary["total_rounds"]
    if n <= 0:
        return "[bench] 无有效轮次记录"
    lines = [
        f"=== 双机闭环爬绳压测汇总（{n} 轮）===",
        f"总爬顶成功率: {summary['success_rounds']}/{n} ({summary['total_success_rate']:.1%}) | "
        f"首跳一次抓住(1-shot): {summary['one_shot_rounds']}/{n} ({summary['one_shot_rate']:.1%})",
        f"剔除受击击退纯算法成功率: {summary['algo_success_rate_excl_knockback']:.1%} "
        f"(受击中断 {summary['knockback_failures']} 次, 纯算法失败 {summary['pure_algo_failures']} 次)",
        f"单轮平均耗时: {summary['avg_duration_sec']:.2f}s | "
        f"平均扫绳: {summary['avg_scan_count']:.2f} 次 | "
        f"平均回 WALK: {summary['avg_walk_returns']:.2f} 次 | "
        f"平均停稳等待: {summary['avg_settle_wait_sec']:.2f}s",
        f"16px 相位覆盖: {len(summary['phase_coverage'])}/16 个相位 {summary['phase_coverage']}",
    ]
    if summary["head_samples"] > 0:
        acc_hits = int(summary.get("head_accepted_hits", summary["head_hits"]) or 0)
        acc_rate = float(summary.get("head_accepted_rate", summary["head_hit_rate"]) or 0.0)
        lines.append(
            f"RopeSensor.head_roi_match (>={summary['head_score_thr']:.2f}): "
            f"{summary['head_hits']}/{summary['head_samples']} ({summary['head_hit_rate']:.1%}) | "
            f"共识采信: {acc_hits}/{summary['head_samples']} ({acc_rate:.1%}) | "
            f"得分分布 min={summary['head_score_min']:.3f} p10={summary['head_score_p10']:.3f} "
            f"p50={summary['head_score_p50']:.3f} p90={summary['head_score_p90']:.3f} "
            f"max={summary['head_score_max']:.3f}"
        )
    else:
        lines.append("RopeSensor.head_roi_match: 无有效样本（0 采样）")
    for d in ("left", "right"):
        ds = summary["by_direction"].get(d)
        if ds:
            lines.append(
                f"  来向 {d}: 成功 {ds['success']}/{ds['rounds']} ({ds['success_rate']:.1%}), "
                f"1-shot {ds['one_shot']}/{ds['rounds']} ({ds['one_shot_rate']:.1%})"
            )
    if summary["failure_breakdown"]:
        lines.append(f"失败原因分布: {summary['failure_breakdown']}")
    return "\n".join(lines)


class DualRopeBenchFSM:
    """非阻塞 40Hz 闭环爬绳压测状态机（纯时间戳驱动，零 `time.sleep`）。"""

    def __init__(
        self,
        graph: Any,
        climber: Any,
        target: BenchTarget,
        cfg: Optional[DualBenchConfig] = None,
        *,
        world_fn: Optional[Callable[[], Optional[Tuple[float, float]]]] = None,
        platform_fn: Optional[Callable[[], Optional[int]]] = None,
        sensor: Any = None,
        nav_state_fn: Optional[Callable[[], Any]] = None,
        teleport: Optional[dict] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.graph = graph
        self.rc = climber
        if getattr(self.rc, "graph", None) is None:
            try:
                self.rc.graph = graph
            except Exception:
                pass
        self.target = target
        self.cfg = cfg or DualBenchConfig()
        self.world_fn = world_fn or getattr(climber, "world_fn", None)
        if self.world_fn is not None:
            try:
                self.rc.world_fn = self.world_fn
            except Exception:
                pass
        self.platform_fn = platform_fn
        self.sensor = sensor if sensor is not None else getattr(climber, "sensor", None)
        self.nav_state_fn = nav_state_fn
        self.teleport = dict(teleport or {})
        self.log = log

        self.rng = random.Random(self.cfg.seed)
        self.records: List[Dict[str, Any]] = []
        self.done: bool = False
        self.aborted_reason: str = ""
        self.state: str = "IDLE"
        self.round_idx: int = 0
        self.consec_failures: int = 0

        self._phase_at: float = 0.0
        self._round_at: float = 0.0
        self._path_fsm: Optional[PathFSM] = None
        self._climb: Optional[ClimbSession] = None
        self._climb_prev_phase: str = ""
        self._jumps_in_round: int = 0
        self._walk_returns_in_round: int = 0
        self._scan_count_in_round: int = 0
        self._last_head_ts: float = -1.0
        self._head_scores: List[float] = []
        self._head_hits: int = 0
        self._head_samples: int = 0

        self._offset_x: float = target.rope_x
        self._approach_dir: str = "right"
        self._offset_signed: float = 0.0
        self._held_dir: Optional[str] = None
        self._settle_ok_since: Optional[float] = None
        self._prev_wx: Optional[float] = None
        self._prev_wx_at: Optional[float] = None
        self._start_wx: Optional[float] = None
        self._quant_phase: Optional[int] = None
        self._settle_wait_sec: float = 0.0
        self._verify_top_since: Optional[float] = None
        self._off_bottom_since: Optional[float] = None
        self._descend_land_since: Optional[float] = None

        if self.cfg.jsonl_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.cfg.jsonl_path)), exist_ok=True)
            with open(self.cfg.jsonl_path, "w", encoding="utf-8"):
                pass

    def _cur_world(self) -> Optional[Tuple[float, float]]:
        if not callable(self.world_fn):
            return None
        w = self.world_fn()
        if w is None or len(w) < 2 or w[0] is None or w[1] is None:
            return None
        return float(w[0]), float(w[1])

    def _cur_pid(self) -> Optional[int]:
        if callable(self.platform_fn):
            try:
                p = self.platform_fn()
                if p is not None:
                    return int(p)
            except Exception:
                pass
        w = self._cur_world()
        if w is None:
            return None
        rc_pfn = getattr(self.rc, "platform_of", None)
        if callable(rc_pfn):
            try:
                p = rc_pfn(w)
                if p is not None:
                    return int(p)
            except Exception:
                pass
        fn = getattr(self.graph, "platform_of", None)
        if callable(fn):
            try:
                p = fn(w[0], w[1])
                if p is not None:
                    return int(p)
            except Exception:
                pass
        return None

    def _is_on_bottom(self, w: Optional[Tuple[float, float]], pid: Optional[int]) -> bool:
        if pid is not None:
            return int(pid) == int(self.target.bottom_pid)
        if w is not None:
            node = (getattr(self.graph, "nodes", {}) or {}).get(self.target.bottom_pid)
            if node is not None and self.target.low_x_min - 25.0 <= w[0] <= self.target.low_x_max + 25.0:
                feet_off = float(getattr(self.rc, "feet_offset_world", 38.0) or 38.0)
                surf_fn = getattr(node, "surface_y_at", None)
                surf_y = float(surf_fn(w[0])) if callable(surf_fn) else float(node.y)
                return abs((w[1] + feet_off) - surf_y) <= 28.0
        return False

    def _is_on_top(self, w: Optional[Tuple[float, float]], pid: Optional[int]) -> bool:
        if pid is not None:
            return int(pid) == int(self.target.top_pid)
        if w is not None:
            node = (getattr(self.graph, "nodes", {}) or {}).get(self.target.top_pid)
            if node is not None and self.target.top_x_min - 25.0 <= w[0] <= self.target.top_x_max + 25.0:
                feet_off = float(getattr(self.rc, "feet_offset_world", 38.0) or 38.0)
                surf_fn = getattr(node, "surface_y_at", None)
                surf_y = float(surf_fn(w[0])) if callable(surf_fn) else float(node.y)
                return abs((w[1] + feet_off) - surf_y) <= 28.0
        return False

    def _release_keys(self) -> None:
        drv = getattr(self.rc, "drv", None)
        if drv is None:
            return
        try:
            drv.release_all_keys()
        except Exception:
            pass
        self._held_dir = None

    def _set_dir(self, d: Optional[str]) -> None:
        drv = getattr(self.rc, "drv", None)
        if drv is None or d == self._held_dir:
            self._held_dir = d
            return
        if self._held_dir in ("left", "right"):
            try:
                drv.key_up(self._held_dir)
            except Exception:
                pass
        if d in ("left", "right"):
            try:
                drv.key_down(d)
            except Exception:
                pass
        self._held_dir = d

    def start(self, now: Optional[float] = None) -> "DualRopeBenchFSM":
        t = float(now if now is not None else 0.0)
        self.done = False
        self.aborted_reason = ""
        self.records.clear()
        self.round_idx = 0
        self.consec_failures = 0
        self._begin_round(t)
        return self

    def _enter(self, state: str, now: float) -> None:
        self.state = state
        self._phase_at = now

    def _begin_round(self, now: float) -> None:
        if self.round_idx >= int(self.cfg.rounds):
            self._release_keys()
            self.done = True
            self.state = "DONE"
            return
        self.round_idx += 1
        self._round_at = now
        self._path_fsm = None
        self._climb = None
        self._climb_prev_phase = ""
        self._jumps_in_round = 0
        self._walk_returns_in_round = 0
        self._scan_count_in_round = 0
        self._last_head_ts = -1.0
        self._head_scores = []
        self._head_hits = 0
        self._head_accepted_hits = 0
        self._head_samples = 0
        self._settle_ok_since = None
        self._prev_wx = None
        self._prev_wx_at = None
        self._start_wx = None
        self._quant_phase = None
        self._settle_wait_sec = 0.0
        self._verify_top_since = None
        self._off_bottom_since = None
        self._descend_land_since = None
        self._release_keys()

        self._offset_x, self._approach_dir, self._offset_signed = _pick_offset_target(
            self.target.rope_x,
            self.target.low_x_min,
            self.target.low_x_max,
            self.cfg,
            self.rng,
            self.round_idx,
        )
        w = self._cur_world()
        pid = self._cur_pid()
        if self._is_on_bottom(w, pid):
            self._enter("OFFSET_MOVE", now)
        else:
            self._start_descend(now)

    def _start_descend(self, now: float) -> None:
        self._release_keys()
        self._descend_land_since = None
        pf = PathFSM(
            self.graph,
            self.rc,
            self.world_fn,
            log=self.log,
            teleport=self.teleport,
            nav_state_fn=self.nav_state_fn,
        )
        pf.start(self.target.bottom_pid)
        self._path_fsm = pf
        self._enter("DESCEND", now)

    def _start_climb(self, now: float) -> None:
        self._release_keys()
        w = self._cur_world()
        if w is not None:
            self._start_wx = float(w[0])
            self._quant_phase = int(round(float(w[0]))) % 16
        _sp_pct = float(getattr(self.graph, "character_speed_pct", 1.0) or 1.0) * 100.0
        c_cfg = ClimbCfg(golden_diag_approach=bool(self.cfg.golden_diag_approach), speed_pct=_sp_pct)
        cs = ClimbSession(self.rc, cfg=c_cfg, log=self.log, nav_state_fn=self.nav_state_fn)
        try:
            _rc_xo = float(getattr(self.rc, "minimap_x_offset", 0.0) or 0.0)
            if abs(_rc_xo) > 1e-3:
                cs.rope_x_bias = 0.0
        except Exception:
            pass
        if self.sensor is not None:
            cs.sensor = self.sensor
        _dst_y = None
        try:
            _dn = self.graph.nodes.get(self.target.top_pid)
            if _dn is not None:
                try:
                    _dst_y = float(_dn.surface_y_at(self.target.rope_x))
                except Exception:
                    _dst_y = float(_dn.y)
        except Exception:
            _dst_y = None
        cs.start(
            self.target.rope_x,
            gap_px=self.target.gap_px,
            top_y=self.target.top_y,
            bottom_y=self.target.bottom_y,
            dst_y=_dst_y,
            dst_pid=self.target.top_pid,
        )
        self._climb = cs
        self._climb_prev_phase = str(getattr(cs.st, "phase", ""))
        self._enter("CLIMB", now)

    def _poll_sensor(self) -> None:
        sens = self.sensor or getattr(self.rc, "sensor", None)
        if sens is None:
            return
        latest = getattr(sens, "latest", None)
        if not latest or len(latest) < 6:
            return
        last_head = latest[5]
        if not last_head or len(last_head) < 3:
            return
        score, _ddx, hts = float(last_head[0]), float(last_head[1]), float(last_head[2])
        if hts <= self._last_head_ts:
            return
        self._last_head_ts = hts
        self._head_scores.append(score)
        self._head_samples += 1
        if score >= float(self.cfg.head_score_thr):
            self._head_hits += 1
        fn_acc = getattr(sens, "is_head_accepted", None)
        if callable(fn_acc):
            try:
                if fn_acc(now=hts, ttl=0.6) is True:
                    self._head_accepted_hits += 1
            except Exception:
                if score >= float(self.cfg.head_score_thr):
                    self._head_accepted_hits += 1
        elif score >= float(self.cfg.head_score_thr):
            self._head_accepted_hits += 1

    def _finish_round(
        self,
        now: float,
        *,
        ok: bool,
        abort_reason: str = "",
        phase_at_fail: str = "",
        timed_out: bool = False,
    ) -> None:
        self._release_keys()
        w = self._cur_world()
        pid = self._cur_pid()
        knock_n = int(getattr(self._climb, "_knock_events", 0) or 0) if self._climb else 0
        fail_reason, suspected_knock = classify_failure(
            ok=ok,
            knock_events=knock_n,
            abort_reason=abort_reason,
            phase_at_fail=phase_at_fail,
            end_wy=(None if w is None else w[1]),
            bottom_y=self.target.bottom_y,
            end_pid=pid,
            bottom_pid=self.target.bottom_pid,
            timed_out=timed_out,
        )
        one_shot = bool(ok and self._jumps_in_round <= 1 and self._walk_returns_in_round == 0)
        rec = {
            "round_idx": self.round_idx,
            "ladder_id": self.target.ladder_id,
            "approach_dir": self._approach_dir,
            "offset_target_x": round(self._offset_x, 2),
            "offset_signed_px": round(self._offset_signed, 2),
            "start_wx": None if self._start_wx is None else round(self._start_wx, 2),
            "quant_phase": self._quant_phase,
            "settle_wait_sec": round(self._settle_wait_sec, 4),
            "duration_sec": round(max(0.0, now - self._round_at), 3),
            "ok": bool(ok),
            "one_shot": one_shot,
            "jumps": int(self._jumps_in_round),
            "scan_count": int(self._scan_count_in_round),
            "walk_returns": int(self._walk_returns_in_round),
            "knock_events": knock_n,
            "suspected_knockback": suspected_knock,
            "failure_reason": fail_reason,
            "abort_reason": abort_reason,
            "head_samples": self._head_samples,
            "head_hits": self._head_hits,
            "head_accepted_hits": self._head_accepted_hits,
            "head_scores": [round(x, 4) for x in self._head_scores],
            "end_wx": None if w is None else round(w[0], 2),
            "end_wy": None if w is None else round(w[1], 2),
            "end_pid": pid,
        }
        self.records.append(rec)
        if self.cfg.jsonl_path:
            with open(self.cfg.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self.log(
            f"[bench] R{self.round_idx:02d}/{self.cfg.rounds} "
            f"{'OK' if ok else 'FAIL'} dir={self._approach_dir} "
            f"off={self._offset_signed:+.0f}px phase={self._quant_phase} "
            f"1shot={one_shot} jumps={self._jumps_in_round} scans={self._scan_count_in_round} "
            f"walk_ret={self._walk_returns_in_round} t={rec['duration_sec']:.2f}s"
            + ("" if ok else f" reason={fail_reason}({abort_reason})")
        )

        if ok:
            self.consec_failures = 0
        else:
            self.consec_failures += 1
            if self.consec_failures >= int(self.cfg.max_consec_failures):
                self.aborted_reason = f"连续失败 {self.consec_failures} 轮（{fail_reason}），安全中止"
                self.log(f"[bench] {self.aborted_reason}")
                self.done = True
                self.state = "ABORTED"
                return

        self._begin_round(now)

    def tick(self, now: float) -> str:
        """推进 1 个控制环步（非阻塞，纯时间戳驱动）。"""
        if self.done:
            return self.state

        if self.state == "DESCEND":
            if (now - self._phase_at) >= float(self.cfg.descend_timeout_sec):
                self._finish_round(now, ok=False, abort_reason="下层归位超时",
                                   phase_at_fail="DESCEND", timed_out=True)
                return self.state
            w = self._cur_world()
            pid = self._cur_pid()
            if self._path_fsm is not None:
                if not self._path_fsm.done:
                    self._path_fsm.tick(now)
                if self._path_fsm.done:
                    w = self._cur_world()
                    pid = self._cur_pid()
                    if self._is_on_bottom(w, pid):
                        if self._descend_land_since is None:
                            self._descend_land_since = now
                        elif (now - self._descend_land_since) >= float(self.cfg.descend_stable_sec):
                            self._path_fsm = None
                            self._descend_land_since = None
                            self._off_bottom_since = None
                            self._enter("OFFSET_MOVE", now)
                    else:
                        self._descend_land_since = None
                        self._finish_round(now, ok=False, abort_reason="PathFSM 归位未落在目标下层平台",
                                           phase_at_fail="DESCEND")
                return self.state
            if self._is_on_bottom(w, pid):
                if self._descend_land_since is None:
                    self._descend_land_since = now
                elif (now - self._descend_land_since) >= float(self.cfg.descend_stable_sec):
                    self._descend_land_since = None
                    self._off_bottom_since = None
                    self._enter("OFFSET_MOVE", now)
            else:
                self._descend_land_since = None
            return self.state

        if self.state == "OFFSET_MOVE":
            if (now - self._phase_at) >= float(self.cfg.offset_timeout_sec):
                self._set_dir(None)
                self._finish_round(now, ok=False, abort_reason="错位走位超时",
                                   phase_at_fail="OFFSET_MOVE", timed_out=True)
                return self.state
            w = self._cur_world()
            pid = self._cur_pid()
            if w is None:
                self._set_dir(None)
                return self.state
            if not self._is_on_bottom(w, pid):
                if self._off_bottom_since is None:
                    self._off_bottom_since = now
                elif (now - self._off_bottom_since) >= 0.45:
                    self._set_dir(None)
                    self._finish_round(now, ok=False, abort_reason="错位走位掉离下层平台",
                                       phase_at_fail="OFFSET_MOVE")
                    return self.state
            else:
                self._off_bottom_since = None
            dx = self._offset_x - float(w[0])
            if abs(dx) <= float(self.cfg.walk_tol_px):
                self._set_dir(None)
                self._prev_wx = float(w[0])
                self._prev_wx_at = now
                self._settle_ok_since = None
                self._off_bottom_since = None
                self._enter("SETTLE", now)
                return self.state
            self._set_dir("right" if dx > 0.0 else "left")
            return self.state

        if self.state == "SETTLE":
            self._set_dir(None)
            w = self._cur_world()
            pid = self._cur_pid()
            if w is not None:
                if not self._is_on_bottom(w, pid):
                    if self._off_bottom_since is None:
                        self._off_bottom_since = now
                    elif (now - self._off_bottom_since) >= 0.45:
                        self._finish_round(now, ok=False, abort_reason="停稳期间掉离下层平台",
                                           phase_at_fail="SETTLE")
                        return self.state
                else:
                    self._off_bottom_since = None
            el_settle = now - self._phase_at
            if el_settle >= float(self.cfg.settle_max_wait_sec):
                self._settle_wait_sec = el_settle
                self._start_climb(now)
                return self.state
            vx = 0.0
            if callable(self.nav_state_fn):
                try:
                    ns = self.nav_state_fn()
                    if ns is not None and getattr(ns, "vx", None) is not None:
                        vx = abs(float(ns.vx))
                except Exception:
                    vx = 0.0
            step_dx = 0.0
            if w is not None:
                if self._prev_wx is not None:
                    step_dx = abs(float(w[0]) - self._prev_wx)
                self._prev_wx = float(w[0])
                self._prev_wx_at = now
            stable = (w is not None and vx <= float(self.cfg.settle_vx_thr)
                      and step_dx <= float(self.cfg.settle_dx_thr))
            if stable:
                if self._settle_ok_since is None:
                    self._settle_ok_since = now
                elif (now - self._settle_ok_since) >= float(self.cfg.settle_stable_sec):
                    self._settle_wait_sec = el_settle
                    self._start_climb(now)
                    return self.state
            else:
                self._settle_ok_since = None
            return self.state

        if self.state == "CLIMB":
            self._poll_sensor()
            if (now - self._phase_at) >= float(self.cfg.climb_timeout_sec):
                self._finish_round(now, ok=False, abort_reason="爬绳会话超时",
                                   phase_at_fail="CLIMB", timed_out=True)
                return self.state
            cs = self._climb
            if cs is None:
                self._finish_round(now, ok=False, abort_reason="ClimbSession 缺失",
                                   phase_at_fail="CLIMB")
                return self.state
            cur_phase = cs.tick(now)
            if cur_phase != self._climb_prev_phase:
                if cur_phase == "JUMP":
                    self._jumps_in_round += 1
                elif cur_phase == "WALK" and self._climb_prev_phase not in ("", "INIT"):
                    self._walk_returns_in_round += 1
                self._climb_prev_phase = cur_phase
            retry_n = int(getattr(cs, "_grab_retry", 0) or 0)
            if retry_n > self._scan_count_in_round:
                self._scan_count_in_round = retry_n

            if cs.done:
                if cs.ok:
                    w = self._cur_world()
                    pid = self._cur_pid()
                    if self._is_on_top(w, pid):
                        self._finish_round(now, ok=True)
                    else:
                        self._verify_top_since = now
                        self._enter("VERIFY_TOP", now)
                else:
                    _res = cs.result or {}
                    msg = str(_res.get("reason") or _res.get("msg") or "")
                    self._finish_round(now, ok=False, abort_reason=msg,
                                       phase_at_fail="CLIMB")
            return self.state

        if self.state == "VERIFY_TOP":
            w = self._cur_world()
            pid = self._cur_pid()
            if self._is_on_top(w, pid):
                self._finish_round(now, ok=True)
                return self.state
            if (now - self._phase_at) >= float(self.cfg.verify_top_sec):
                # ClimbSession 已判 ok 但未进入 top 范围（可能误登或短跳上沿）
                self._finish_round(now, ok=False, abort_reason="登顶复核未站在目标上层平台",
                                   phase_at_fail="VERIFY_TOP", timed_out=True)
            return self.state

        return self.state
