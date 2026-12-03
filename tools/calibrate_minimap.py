"""calibrate_minimap.py - 用内存真值标定「按图小地图 X 偏移」（C-187 / D-135）

背景（D-133）：
  104040000 的小地图是**整图缩略图**（inner 144×114 == WZ canvas 144×114），
  换算是纯线性 `world_x = dot_x × (W_wz / inner_w) − centerX − x_offset`。
  但游戏绘制时存在一个**固定的横向偏移**（贴边/内缩/画布对齐差异），实测单点
  需要 `x_offset ≈ −360`，而 config 里是 0 → 世界 X 整体偏 -360，平台判定全错。

为什么需要这个工具：
  单点只能定截距，**不能验证斜率**。所以要求角色在同一张图上左右走动采样
  （建议 ≥10 个点、覆盖 ≥300px 的 dot 位移），再由本工具：
    1. 用 `vis_world_x − mem_x` 的中位数定 `x_offset`（对离群点稳健）；
    2. 用最小二乘拟合 `mem_x = a·dot_x + b`，把 `a` 与 WZ 理论斜率
       `map_w / inner_w` 对比 —— 差太多说明缩略图带内边距，斜率本身要重标；
    3. 输出残差（标定后 |dx| 的 P95），不达标就拒绝写配置。

用法：
    # 1) 采样（普通权限抓视觉 + 提权只读内存，见 HANDOFF §2.5 的两段式）
    python tools/verify_vision_with_memory.py --duration 60 --hz 10 --hwnd <HWND> \
        --mem-jsonl logs/mem_live.jsonl --out logs/vis.jsonl
    # 2) 分析（不写盘）
    python tools/calibrate_minimap.py --vis logs/vis.jsonl --map 104040000
    # 3) 确认无误后写进 config.json
    python tools/calibrate_minimap.py --vis logs/vis.jsonl --map 104040000 --write

**注意**：屏幕上的 `vis_world_x` 已经减过当前 `x_offset`，所以建议值是
`当前 offset + median(dx)`，不是 `median(dx)`。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONFIG_PATH = os.path.join(ROOT, "config.json")


# ---------------------------------------------------------------- 读取
def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def usable_rows(rows: List[Dict[str, Any]], map_id: Optional[int] = None
                ) -> List[Dict[str, Any]]:
    """只保留"有真值 + 有黄点坐标 + 有视觉世界 X"的样本。"""
    out: List[Dict[str, Any]] = []
    for r in rows:
        if r.get("mem_x") is None or r.get("vis_world_x") is None:
            continue
        if r.get("dot_x") is None or r.get("inner_w") in (None, 0):
            continue
        mid = r.get("mem_map_id") or r.get("target_map")
        if map_id is not None and mid not in (None, "") and int(mid) != int(map_id):
            continue
        out.append(r)
    return out


# ---------------------------------------------------------------- 统计
def _linfit(xs: List[float], ys: List[float]) -> Tuple[float, float]:
    """最小二乘 `y = a·x + b`；样本退化（x 无变化）时返回 (0, 中位 y)。"""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-9:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    a = sxy / sxx
    return a, my - a * mx


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = max(0, min(len(s) - 1, int(round((len(s) - 1) * p / 100.0))))
    return float(s[k])


def analyze(rows: List[Dict[str, Any]], current_offset: float = 0.0
            ) -> Dict[str, Any]:
    """核心：给一组已对齐的样本，算出建议 offset / 斜率 / 残差。"""
    dx = [float(r["vis_world_x"]) - float(r["mem_x"]) for r in rows]
    dot_x = [float(r["dot_x"]) for r in rows]
    mem_x = [float(r["mem_x"]) for r in rows]
    med = st.median(dx) if dx else 0.0
    mad = st.median([abs(v - med) for v in dx]) if dx else 0.0
    a, b = _linfit(dot_x, mem_x)

    inner_w = rows[0].get("inner_w") if rows else None
    map_w = rows[0].get("map_w") if rows else None
    exp_slope = None
    if inner_w and map_w:
        try:
            exp_slope = float(map_w) / float(inner_w)
        except (TypeError, ZeroDivisionError):
            exp_slope = None

    residual = [d - med for d in dx]
    return {
        "n": len(rows),
        "mode": (rows[0].get("minimap_mode") or "") if rows else "",
        "map_id": (rows[0].get("mem_map_id") or rows[0].get("target_map")) if rows else None,
        "dot_span": (max(dot_x) - min(dot_x)) if dx else 0.0,
        "dx_median": med,
        "dx_mad": mad,
        "dx_p95_abs": _pct([abs(v) for v in dx], 95),
        "suggested_offset": current_offset + med,
        "slope": a,
        "intercept": b,
        "expected_slope": exp_slope,
        "residual_p95": _pct([abs(v) for v in residual], 95),
    }


def verdict(res: Dict[str, Any], min_samples: int = 8, min_span: float = 40.0,
            max_residual: float = 25.0, slope_tol: float = 0.05) -> Tuple[bool, List[str]]:
    """判定这组样本够不够标定。返回 (是否可写, 提示列表)。"""
    notes: List[str] = []
    ok = True
    if res["n"] < min_samples:
        ok = False
        notes.append(f"样本数 {res['n']} < {min_samples}（请延长采样或提高 --hz）")
    if res["mode"] == "full_thumb" and res["dot_span"] < min_span:
        ok = False
        notes.append(f"黄点位移只有 {res['dot_span']:.0f}px < {min_span}px"
                     "（请在图上左右走动各 ~200px 再采）")
    if res["residual_p95"] > max_residual:
        ok = False
        notes.append(f"标定后残差 P95={res['residual_p95']:.1f}px > {max_residual}px"
                     "（真值/视觉时间对齐可能不够紧，或模式判错）")
    exp, got = res.get("expected_slope"), res.get("slope")
    if res["mode"] == "full_thumb" and exp and got:
        rel = abs(float(got) - float(exp)) / max(1e-6, abs(float(exp)))
        if rel > slope_tol:
            ok = False
            notes.append(f"斜率 {got:.3f} 与 WZ 理论值 {exp:.3f} 差 {rel * 100:.1f}%"
                         f" > {slope_tol * 100:.0f}%（缩略图可能带内边距，斜率本身要重标）")
    return ok, notes


# ---------------------------------------------------------------- 写配置
def write_offset(map_id: int, x_offset: float, mode: str = "",
                 path: str = CONFIG_PATH) -> float:
    cfg = json.load(open(path, encoding="utf-8-sig"))
    cal = cfg.get("minimap_calibration")
    if not isinstance(cal, dict):
        cal = {}
        cfg["minimap_calibration"] = cal
    entry = cal.get(str(int(map_id)))
    if not isinstance(entry, dict):
        entry = {}
        cal[str(int(map_id))] = entry
    entry["x_offset"] = round(float(x_offset), 1)
    if mode in ("full_thumb", "scrolled"):
        entry["mode"] = mode
    entry["calibrated_at"] = __import__("datetime").date.today().isoformat()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return float(entry["x_offset"])


def current_offset_for(cfg: Dict[str, Any], map_id: int) -> float:
    cal = (cfg.get("minimap_calibration") or {})
    entry = cal.get(str(int(map_id))) if isinstance(cal, dict) else None
    if isinstance(entry, dict) and entry.get("x_offset") is not None:
        return float(entry["x_offset"])
    xo = cfg.get("minimap_x_offset", 0.0)
    if isinstance(xo, dict):
        v = xo.get(str(int(map_id)))
        return float(v) if v is not None else 0.0
    try:
        return float(xo or 0.0)
    except (TypeError, ValueError):
        return 0.0


def format_report(res: Dict[str, Any]) -> str:
    lines = [
        "=" * 60,
        f"样本数={res['n']}  地图={res['map_id']}  形态={res['mode'] or '?'}",
        f"黄点位移={res['dot_span']:.1f}px",
        f"dx 中位={res['dx_median']:+.1f}px  MAD={res['dx_mad']:.1f}  |dx|P95={res['dx_p95_abs']:.1f}",
        f"斜率={res['slope']:.4f}  期望={res['expected_slope'] or 0:.4f}  "
        f"截距={res['intercept']:.1f}",
        f"建议 x_offset={res['suggested_offset']:+.1f}（当前 {res['suggested_offset'] - res['dx_median']:+.1f}）",
        f"标定后残差 P95={res['residual_p95']:.1f}px",
        "=" * 60,
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="按图小地图 X 偏移标定（只读 JSONL，不动主链路）")
    ap.add_argument("--vis", required=True, help="verify_vision_with_memory.py 产出的 JSONL")
    ap.add_argument("--map", type=int, default=0, help="目标地图 id（0=取样本里的）")
    ap.add_argument("--write", action="store_true", help="判定通过后写进 config.json")
    ap.add_argument("--force", action="store_true", help="判定不通过也写（不推荐）")
    ap.add_argument("--min-samples", type=int, default=8)
    ap.add_argument("--min-span", type=float, default=40.0)
    ap.add_argument("--max-residual", type=float, default=25.0)
    args = ap.parse_args(argv)

    if not os.path.isfile(args.vis):
        print(f"[失败] 找不到 {args.vis}")
        return 2
    rows = usable_rows(load_rows(args.vis), args.map or None)
    if not rows:
        print("[失败] 没有可用样本（需要 mem_x / vis_world_x / dot_x 同时存在）")
        return 2
    cfg = json.load(open(CONFIG_PATH, encoding="utf-8-sig"))
    map_id = int(args.map or (rows[0].get("mem_map_id") or rows[0].get("target_map") or 0))
    cur = current_offset_for(cfg, map_id)
    res = analyze(rows, cur)
    print(format_report(res))

    ok, notes = verdict(res, args.min_samples, args.min_span, args.max_residual)
    for n in notes:
        print("  [警告]", n)

    if not args.write:
        print("\n（未加 --write：只做分析）")
        return 0
    if not ok and not args.force:
        print("\n[拒绝写入] 判定未通过；确实要写请加 --force")
        return 1
    new_off = write_offset(map_id, res["suggested_offset"], res["mode"])
    print(f"\n[已写入] config.minimap_calibration[{map_id}].x_offset = {new_off:+.1f}")
    print("        下次启动自动生效；建议随即跑一轮真机确认 world_x 与平台判定。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
