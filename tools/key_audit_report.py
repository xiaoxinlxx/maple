"""key_audit_report.py —— 按键审计 JSONL 的统计摘要（C-324 / D-271）

输入：`logs/key_audit_*.jsonl`（一个或多个；默认取 `logs/` 下最新的文件）
输出：一张 Markdown 表 + 一段结论句（可直接贴给别的 AI 审计拟人度）+ 可选 JSON。

统计口径：
  · `hold_ms`：每次「down → up」的按住时长（`press` 点按也计入）
  · `gap_ms`：同键相邻两次 down 的间隔（优先用 `same_key_gap_ms`，缺则用 `gap_ms`）
  · 占空比：该键累计按住时长 / 覆盖时间跨度
  · 周期性：三个指标一起看 ——
      1. CV = std/mean（<0.05 判"疑似固定节拍"）
      2. gap 直方图（5ms 分箱）top-bin 占比（>0.60 判"高度集中"）
      3. 模 step 众数占比（step 在 10~200ms 自动搜；专治 40Hz 量化造成的假周期）

用法：
    .venv\\Scripts\\python.exe tools\\key_audit_report.py
    .venv\\Scripts\\python.exe tools\\key_audit_report.py logs/key_audit_20261212_181500.jsonl --json out.json
    .venv\\Scripts\\python.exe tools\\key_audit_report.py --keys left,alt,q
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- 统计小件
def _pct(values: List[float], q: float) -> float:
    """线性插值分位数（q ∈ [0,1]）。"""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return float(xs[lo] * (1 - frac) + xs[hi] * frac)


def _stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(st.fmean(values), 1),
        "std": round(st.pstdev(values), 1) if len(values) > 1 else 0.0,
        "min": round(min(values), 1),
        "max": round(max(values), 1),
        "p10": round(_pct(values, 0.10), 1),
        "p50": round(_pct(values, 0.50), 1),
        "p90": round(_pct(values, 0.90), 1),
    }


def _periodicity(values: List[float], bin_ms: int = 5) -> Dict[str, Any]:
    """周期性三件套：CV / top-bin 占比 / 模 step 众数占比。"""
    vals = [v for v in values if v > 0]
    if len(vals) < 8:
        return {"n": len(vals), "verdict": "样本不足", "cv": None}
    mean = st.fmean(vals)
    cv = (st.pstdev(vals) / mean) if mean > 0 else 0.0
    bins: Dict[int, int] = {}
    for v in vals:
        b = int(round(v / bin_ms)) * bin_ms
        bins[b] = bins.get(b, 0) + 1
    top_bin, top_cnt = max(bins.items(), key=lambda kv: kv[1])
    top_share = top_cnt / len(vals)
    best = {"step": 0, "share": 0.0, "mode_gap": 0.0}
    for step in range(10, 201, 5):
        buckets: Dict[int, int] = {}
        for v in vals:
            k = int(round(v / step))
            buckets[k] = buckets.get(k, 0) + 1
        k_best, c_best = max(buckets.items(), key=lambda kv: kv[1])
        share = c_best / len(vals)
        if share > best["share"]:
            best = {"step": step, "share": round(share, 3), "mode_gap": round(k_best * step, 1)}
    flags = []
    if cv < 0.05:
        flags.append("CV<0.05")
    if top_share > 0.60:
        flags.append(f"top-bin={top_bin}ms 占 {top_share:.0%}")
    if best["share"] >= 0.60:
        flags.append(f"模 {best['step']}ms 众数 {best['mode_gap']}ms 占 {best['share']:.0%}")
    verdict = "疑似固定节拍（" + "；".join(flags) + "）" if flags else "未见明显固定周期"
    return {"n": len(vals), "cv": round(cv, 4), "top_bin_ms": top_bin,
            "top_bin_share": round(top_share, 3), "best_step": best["step"],
            "best_step_share": best["share"], "verdict": verdict}


# ---------------------------------------------------------------- 读文件
def load_events(paths: List[str]) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    events.sort(key=lambda e: (e.get("ts_ms", 0), e.get("seq", 0)))
    return events


def analyze(events: List[Dict[str, Any]], keys: Optional[List[str]] = None) -> Dict[str, Any]:
    """按 key 聚合 hold/gap，并给出周期性判定。"""
    holds: Dict[str, List[float]] = {}
    gaps: Dict[str, List[float]] = {}
    held_since: Dict[str, float] = {}
    span_lo = events[0].get("ts_ms", 0) if events else 0
    span_hi = events[-1].get("ts_ms", 0) if events else 0

    for ev in events:
        k = str(ev.get("key") or "").lower()
        act = str(ev.get("action") or "")
        ts = ev.get("ts_ms")
        if not k or ts is None:
            continue
        if keys and k not in keys:
            continue
        ts = float(ts)
        if act == "down":
            g = ev.get("same_key_gap_ms", ev.get("gap_ms"))
            if g is not None:
                gaps.setdefault(k, []).append(float(g))
            if ev.get("press") and ev.get("_synthetic_hold") is not None:   # 预留
                holds.setdefault(k, []).append(float(ev["_synthetic_hold"]))
            held_since[k] = ts
        elif act == "up":
            h = ev.get("hold_ms")
            if h is not None:
                holds.setdefault(k, []).append(float(h))
            held_since.pop(k, None)

    span = max(0.0, span_hi - span_lo)
    out: Dict[str, Any] = {"span_ms": int(span), "files_events": len(events), "keys": {}}
    for k in sorted(set(list(holds) + list(gaps))):
        hv = holds.get(k, [])
        gv = gaps.get(k, [])
        duty = (sum(hv) / span) if span > 0 else 0.0
        out["keys"][k] = {
            "hold": _stats(hv),
            "gap": _stats(gv),
            "periodicity": _periodicity(gv),
            "duty": round(min(1.0, duty), 3),
            "presses": len(hv),
        }
    return out


# ---------------------------------------------------------------- 输出
def to_markdown(rep: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"- 覆盖时间跨度：**{rep['span_ms'] / 1000.0:.1f} s**，事件 {rep['files_events']} 条")
    lines.append("")
    lines.append("| 键 | 次数 | 按住 mean±std (ms) | min/max | P10/P50/P90 | 间隔 mean±std (ms) | 间隔 P50/P90 | 占空比 | 周期性 |")
    lines.append("| :-- | --: | :-- | :-- | :-- | :-- | :-- | --: | :-- |")
    for k, d in rep["keys"].items():
        h, g = d["hold"], d["gap"]
        h_txt = f"{h['mean']}±{h['std']}" if h.get("n") else "—"
        h_rng = f"{h['min']}/{h['max']}" if h.get("n") else "—"
        h_pct = f"{h['p10']}/{h['p50']}/{h['p90']}" if h.get("n") else "—"
        g_txt = f"{g['mean']}±{g['std']}" if g.get("n") else "—"
        g_pct = f"{g['p50']}/{g['p90']}" if g.get("n") else "—"
        per = d["periodicity"].get("verdict", "—")
        lines.append(f"| `{k}` | {d['presses']} | {h_txt} | {h_rng} | {h_pct} | {g_txt} | {g_pct} | {d['duty']:.2f} | {per} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="按键审计 JSONL 统计摘要")
    ap.add_argument("files", nargs="*", help="一个或多个 key_audit_*.jsonl（默认取 logs/ 下最新）")
    ap.add_argument("--keys", default="", help="只看这些键（逗号分隔，如 left,alt,q）")
    ap.add_argument("--json", default="", help="把统计结果另存为 JSON")
    args = ap.parse_args()

    paths = list(args.files)
    if not paths:
        cands = sorted(glob.glob(os.path.join(ROOT, "logs", "key_audit_*.jsonl")))
        if not cands:
            print("[x] logs/ 下没有 key_audit_*.jsonl —— 先跑一次 run_grind.py --record-keys")
            return 2
        paths = [cands[-1]]
    paths = [p if os.path.isabs(p) else os.path.join(ROOT, p) for p in paths]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        print("[x] 文件不存在：", ", ".join(missing))
        return 2

    events = load_events(paths)
    if not events:
        print("[x] 没有可解析的事件")
        return 2
    keys = [k.strip().lower() for k in args.keys.split(",") if k.strip()] or None
    rep = analyze(events, keys)
    rep["sources"] = paths

    print(f"# 按键审计摘要（{len(paths)} 个文件）")
    print()
    print(to_markdown(rep))
    print()
    bad = [k for k, d in rep["keys"].items() if "疑似固定节拍" in str(d["periodicity"].get("verdict", ""))]
    if bad:
        print(f"**结论**：{'、'.join('`%s`' % k for k in bad)} 的间隔高度集中，疑似机器固定节拍 → 建议加大随机化。")
    else:
        print("**结论**：各键间隔未见明显固定周期。")

    if args.json:
        out = args.json if os.path.isabs(args.json) else os.path.join(ROOT, args.json)
        with open(out, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"\n[ok] JSON 已写 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
