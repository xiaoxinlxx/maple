"""tools/simulate_pathfinding.py - 轻量离线寻路与动作仿真器（C-364）

复用现有 `PlatformGraphBuilder` 与 `jump_model` 物理模型，在离线状态下批量模拟
16px 小地图量化噪声、`obs_lag` 过冲与随机击退扰动下的全平台任意起止点路径执行：
  - 对比「纯 16px 小地图量化」vs「高低频融合 + 起跳可行性门控」路径与边级成功率；
  - 统计每条有向边 `(from_id, to_id, action)` 的失效率并输出推荐风险惩罚权重；
  - 纯计算/纯离线，零游戏窗口、零本地抓屏与合成输入。

示例命令：
    .venv\\Scripts\\python.exe tools\\simulate_pathfinding.py --map 211040000 --trials 100 --compare-fusion
    .venv\\Scripts\\python.exe tools\\simulate_pathfinding.py --map 104040000 --all-pairs --compare-fusion
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.jump_model import (  # noqa: E402
    JumpPhysics,
    evaluate_jump_feasibility,
    reach_test,
)
from src.engine.platform_graph import PlatformGraph, PlatformGraphBuilder  # noqa: E402


@dataclass
class EdgeStat:
    from_id: int
    to_id: int
    action: str
    attempts: int = 0
    successes: int = 0
    feasibility_saves: int = 0
    last_reason: str = ""

    @property
    def success_rate(self) -> float:
        return (self.successes / float(self.attempts)) if self.attempts > 0 else 1.0

    @property
    def suggested_penalty(self) -> float:
        return round((1.0 - self.success_rate) * 8.0, 2)


def load_offline_map_dict(map_id: str, offline_path: Optional[str] = None) -> Dict[str, Any]:
    """从 `assets/maps_offline.json`（或 `assets/maps/<id>.json`）加载地图字典。"""
    mid = str(map_id).strip()
    single = os.path.join(ROOT, "assets", "maps", f"{mid}.json")
    if os.path.isfile(single):
        with open(single, encoding="utf-8-sig") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("footholds"):
            return data

    off = offline_path or os.path.join(ROOT, "assets", "maps_offline.json")
    if not os.path.isfile(off):
        raise FileNotFoundError(f"找不到离线地图文件：{off}")
    with open(off, encoding="utf-8-sig") as fh:
        all_maps = json.load(fh)
    if mid not in all_maps or not isinstance(all_maps[mid], dict):
        avail = [k for k in all_maps.keys() if k != "_meta"]
        raise KeyError(f"地图 {mid} 不在 {off} 中（可用：{avail}）")
    return all_maps[mid]


def _simulate_edge(
    graph: PlatformGraph,
    edge,
    cur_wx: float,
    *,
    rng: random.Random,
    phys: JumpPhysics,
    quant_px: float,
    fusion_std_px: float,
    use_fusion: bool,
    use_feasibility: bool,
    obs_lag_sec: float,
    knockback_prob: float,
    speed_pct: float,
) -> Tuple[bool, float, int, str]:
    """按给定噪声与控制开关仿真单条边；返回 `(ok, next_wx, feas_saves, fail_reason)`。"""
    act = str(getattr(edge, "action", "") or "")
    src = graph.get_node(edge.from_id)
    dst = graph.get_node(edge.to_id)
    if src is None or dst is None:
        return (False, cur_wx, 0, "missing_node")

    tx = getattr(edge, "takeoff_x", None)
    if tx is None:
        tx = getattr(edge, "trigger_x", None)
    if tx is None:
        tx = float(src.center_x)
    tx = float(tx)

    # 1) 走位到位误差：16px 量化台阶 + obs_lag 过冲 vs 高低频融合 1~2px
    if use_fusion:
        pos_err = max(-4.0, min(4.0, rng.gauss(0.0, float(fusion_std_px))))
        lag_err = rng.gauss(0.0, 2.0)
        residual_vx = rng.gauss(0.0, 14.0)
    else:
        grid = max(1.0, float(quant_px))
        obs_quant = round((tx + rng.uniform(-0.49 * grid, 0.49 * grid)) / grid) * grid
        pos_err = obs_quant - tx
        lag_err = rng.uniform(-0.35, 0.35) * phys.walk_speed * (speed_pct / 100.0) * float(obs_lag_sec)
        residual_vx = rng.uniform(-65.0, 65.0)

    # 击退/惯性扰动
    if rng.random() < float(knockback_prob):
        residual_vx += rng.choice((-1.0, 1.0)) * rng.uniform(55.0, 125.0)

    launch_wx = max(float(src.x_min) - 6.0, min(float(src.x_max) + 6.0, tx + pos_err + lag_err))
    aim_dir = "left" if "LEFT" in act else ("right" if "RIGHT" in act else None)

    feas_saves = 0
    if use_feasibility and act.startswith("JUMP"):
        feas = evaluate_jump_feasibility(
            act,
            world_x=launch_wx,
            vx=residual_vx,
            confidence=0.88 if use_fusion else 0.58,
            from_bounds=(float(src.x_min), float(src.x_max)),
            aim_dir=aim_dir,
        )
        if not feas.ok:
            feas_saves += 1
            # 延迟 1~2 帧停稳/轻刹回退，显著压低过冲余速与出崖偏置
            residual_vx = rng.gauss(0.0, 15.0)
            if feas.decision == "realign" and aim_dir is not None:
                launch_wx += (-12.0 if aim_dir == "right" else 12.0)

    # 2) 按动作类型判定落点与是否成功
    if act in ("CLIMB_ROPE_UP", "CLIMB_ROPE", "CLIMB_ROPE_DOWN", "CLIMB_DOWN"):
        ok = abs(launch_wx - tx) <= 22.0 and (float(src.x_min) - 10.0 <= launch_wx <= float(src.x_max) + 10.0)
        next_x = float(dst.center_x) if ok else launch_wx
        return (ok, next_x, feas_saves, "" if ok else "rope_align_miss")

    if act.startswith("JUMP_CLIMB"):
        eff_x = launch_wx + residual_vx * 0.10
        ok = abs(eff_x - tx) <= 18.0
        next_x = tx if ok else max(float(src.x_min), min(float(src.x_max), eff_x))
        return (ok, next_x, feas_saves, "" if ok else "jump_climb_miss")

    if act == "DOWN_JUMP":
        lo_ov = max(float(src.x_min), float(dst.x_min))
        hi_ov = min(float(src.x_max), float(dst.x_max))
        land_x = launch_wx + residual_vx * 0.14
        ok = (hi_ov > lo_ov) and (lo_ov + 6.0 <= land_x <= hi_ov - 6.0)
        return (ok, land_x if ok else launch_wx, feas_saves, "" if ok else "down_jump_miss")

    if act in ("WALK_LEFT_DROP", "WALK_RIGHT_DROP"):
        drop_x = launch_wx + (18.0 if act == "WALK_RIGHT_DROP" else -18.0)
        ok = (float(dst.x_min) + 4.0 <= drop_x <= float(dst.x_max) - 4.0)
        return (ok, drop_x if ok else launch_wx, feas_saves, "" if ok else "walk_drop_miss")

    if act == "JUMP_UP":
        if launch_wx < float(src.x_min) - 2.0 or launch_wx > float(src.x_max) + 2.0:
            return (False, launch_wx, feas_saves, "jump_up_off_ledge")
        src_y = float(src.surface_y_at(launch_wx))
        dst_y = float(dst.y)
        ok, info = reach_test(
            launch_wx,
            src_y,
            residual_vx,
            dst_y,
            (float(dst.x_min), float(dst.x_max)),
            p=JumpPhysics(
                gravity=phys.gravity,
                jump_vy0=phys.jump_vy0,
                walk_speed=phys.walk_speed,
                terminal_fall=phys.terminal_fall,
                safety_margin=10.0,
            ),
        )
        lx = float(info.get("x", launch_wx)) if isinstance(info, dict) else launch_wx
        return (bool(ok), lx, feas_saves, "" if ok else f"jump_up_{info.get('reason', 'miss')}")

    if act.startswith(("JUMP_LEFT", "JUMP_RIGHT")):
        if launch_wx < float(src.x_min) - 3.0 or launch_wx > float(src.x_max) + 3.0:
            return (False, launch_wx, feas_saves, "jump_side_off_ledge")
        dir_sign = -1.0 if act.startswith("JUMP_LEFT") else 1.0
        base_vx = dir_sign * phys.walk_speed * (float(speed_pct) / 100.0)
        vx_launch = base_vx + 0.55 * residual_vx
        src_y = float(src.surface_y_at(launch_wx))
        dst_y = float(dst.y)
        ok, info = reach_test(
            launch_wx,
            src_y,
            vx_launch,
            dst_y,
            (float(dst.x_min), float(dst.x_max)),
            p=JumpPhysics(
                gravity=phys.gravity,
                jump_vy0=phys.jump_vy0,
                walk_speed=phys.walk_speed,
                terminal_fall=phys.terminal_fall,
                safety_margin=10.0,
            ),
        )
        lx = float(info.get("x", launch_wx)) if isinstance(info, dict) else launch_wx
        return (bool(ok), lx, feas_saves, "" if ok else "jump_side_miss")

    # 其余边（TELEPORT / PORTAL / WALK）默认按边界交集放行
    lx = float(edge.landing_x) if edge.landing_x is not None else float(dst.center_x)
    return (True, lx, feas_saves, "")


def run_simulation(
    map_id: str,
    *,
    trials: int = 120,
    all_pairs: bool = False,
    quant_px: float = 16.0,
    fusion_std_px: float = 1.5,
    use_fusion: bool = False,
    use_feasibility: bool = False,
    obs_lag_sec: float = 0.115,
    knockback_prob: float = 0.08,
    speed_pct: float = 100.0,
    seed: int = 42,
    offline_path: Optional[str] = None,
) -> Dict[str, Any]:
    """批量运行指定地图的离线路径仿真并输出整图/边级统计与建议惩罚。"""
    map_data = load_offline_map_dict(map_id, offline_path=offline_path)
    graph = PlatformGraphBuilder.build_from_map_dict(
        map_data, movement_speed_percent=float(speed_pct)
    )
    rng = random.Random(int(seed))
    phys = JumpPhysics()

    pids = sorted(int(pid) for pid in graph.nodes.keys())
    reachable_pairs: List[Tuple[int, int, list]] = []
    for a in pids:
        for b in pids:
            if a == b:
                continue
            path = graph.find_path(a, b, allow_portal=False)
            if path:
                reachable_pairs.append((a, b, path))

    if not reachable_pairs:
        return {
            "map_id": str(map_id),
            "map_name": graph.map_name,
            "nodes": len(pids),
            "reachable_pairs": 0,
            "paths_run": 0,
            "path_successes": 0,
            "path_success_rate": 0.0,
            "edge_attempts": 0,
            "edge_success_rate": 0.0,
            "feasibility_saves": 0,
            "risky_edges": [],
        }

    if all_pairs:
        selected = reachable_pairs
    else:
        n_pick = max(1, int(trials))
        selected = [rng.choice(reachable_pairs) for _ in range(n_pick)]

    edge_stats: Dict[Tuple[int, int, str], EdgeStat] = {}
    path_ok_cnt = 0
    total_feas_saves = 0

    for start_pid, _goal_pid, path in selected:
        src0 = graph.get_node(start_pid)
        cur_x = float(src0.center_x) if src0 is not None else 0.0
        path_ok = True
        for edge in path:
            ekey = (int(edge.from_id), int(edge.to_id), str(edge.action))
            st = edge_stats.get(ekey)
            if st is None:
                st = EdgeStat(ekey[0], ekey[1], ekey[2])
                edge_stats[ekey] = st
            st.attempts += 1
            ok, next_x, fsaves, reason = _simulate_edge(
                graph,
                edge,
                cur_x,
                rng=rng,
                phys=phys,
                quant_px=quant_px,
                fusion_std_px=fusion_std_px,
                use_fusion=use_fusion,
                use_feasibility=use_feasibility,
                obs_lag_sec=obs_lag_sec,
                knockback_prob=knockback_prob,
                speed_pct=speed_pct,
            )
            st.feasibility_saves += fsaves
            total_feas_saves += fsaves
            if ok:
                st.successes += 1
                cur_x = next_x
            else:
                st.last_reason = reason
                path_ok = False
                break
        if path_ok:
            path_ok_cnt += 1

    edge_attempts = sum(s.attempts for s in edge_stats.values())
    edge_successes = sum(s.successes for s in edge_stats.values())
    risky = [
        {
            "from_id": s.from_id,
            "to_id": s.to_id,
            "action": s.action,
            "attempts": s.attempts,
            "success_rate": round(s.success_rate, 4),
            "suggested_penalty": s.suggested_penalty,
            "last_reason": s.last_reason,
        }
        for s in sorted(edge_stats.values(), key=lambda x: (x.success_rate, -x.attempts))
        if s.success_rate < 0.999
    ]

    return {
        "map_id": str(map_id),
        "map_name": graph.map_name,
        "nodes": len(pids),
        "reachable_pairs": len(reachable_pairs),
        "use_fusion": bool(use_fusion),
        "use_feasibility": bool(use_feasibility),
        "paths_run": len(selected),
        "path_successes": path_ok_cnt,
        "path_success_rate": round(path_ok_cnt / float(len(selected)), 4),
        "edge_attempts": edge_attempts,
        "edge_success_rate": round(edge_successes / float(max(1, edge_attempts)), 4),
        "feasibility_saves": total_feas_saves,
        "risky_edges": risky,
    }


def _print_summary(rep: Dict[str, Any], label: str) -> None:
    print(
        f"[{label}] 地图={rep['map_id']}({rep['map_name']}) "
        f"节点={rep['nodes']} 可达对={rep['reachable_pairs']} "
        f"样本={rep['paths_run']} 整路成功率={rep['path_success_rate'] * 100:.1f}% "
        f"单边成功率={rep['edge_success_rate'] * 100:.1f}% "
        f"可行性拦截={rep['feasibility_saves']}"
    )
    for item in rep["risky_edges"][:8]:
        print(
            f"    风险边 #{item['from_id']}->{item['to_id']} [{item['action']}] "
            f"成功率={item['success_rate'] * 100:.1f}% (n={item['attempts']}) "
            f"建议惩罚=+{item['suggested_penalty']:.2f} 原因={item['last_reason']}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="轻量离线寻路蒙特卡洛仿真器（C-364）")
    ap.add_argument("--map", default="211040000", help="地图 ID（默认 211040000）")
    ap.add_argument("--trials", type=int, default=120, help="抽样路径数（默认 120）")
    ap.add_argument("--all-pairs", action="store_true", help="遍历全部可达 (from, to) 平台对")
    ap.add_argument("--compare-fusion", action="store_true", help="对比纯 16px 量化 vs 高低频融合+可行性门控")
    ap.add_argument("--quant-px", type=float, default=16.0, help="小地图量化台阶像素（默认 16）")
    ap.add_argument("--obs-lag", type=float, default=0.115, help="视觉延迟秒（默认 0.115）")
    ap.add_argument("--knockback-prob", type=float, default=0.08, help="击退/残余横速扰动概率（默认 0.08）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    ap.add_argument("--export-json", default="", help="可选：导出 JSON 报告路径")
    args = ap.parse_args()

    out: Dict[str, Any] = {}
    if args.compare_fusion:
        base = run_simulation(
            args.map,
            trials=args.trials,
            all_pairs=args.all_pairs,
            quant_px=args.quant_px,
            obs_lag_sec=args.obs_lag,
            knockback_prob=args.knockback_prob,
            use_fusion=False,
            use_feasibility=False,
            seed=args.seed,
        )
        fused = run_simulation(
            args.map,
            trials=args.trials,
            all_pairs=args.all_pairs,
            quant_px=args.quant_px,
            obs_lag_sec=args.obs_lag,
            knockback_prob=args.knockback_prob,
            use_fusion=True,
            use_feasibility=True,
            seed=args.seed,
        )
        _print_summary(base, "基线(纯16px量化)")
        _print_summary(fused, "融合+可行性门控")
        diff_pct = (fused["path_success_rate"] - base["path_success_rate"]) * 100.0
        print(f"[对比] 整路成功率变化: {diff_pct:+.1f}% "
              f"({base['path_success_rate'] * 100:.1f}% → {fused['path_success_rate'] * 100:.1f}%)")
        out = {"baseline": base, "fused": fused}
    else:
        rep = run_simulation(
            args.map,
            trials=args.trials,
            all_pairs=args.all_pairs,
            quant_px=args.quant_px,
            obs_lag_sec=args.obs_lag,
            knockback_prob=args.knockback_prob,
            use_fusion=True,
            use_feasibility=True,
            seed=args.seed,
        )
        _print_summary(rep, "仿真结果")
        out = rep

    if args.export_json:
        parent = os.path.dirname(os.path.abspath(args.export_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.export_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"[导出] 已保存至 {args.export_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
