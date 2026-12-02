"""analyze_minimap_period.py - 小地图纹理重复周期离线标定（C-168）

背景：`locate_scrolled()` 用 `margin`（选中峰 vs 其它峰的分差）判断歧义。旧规则把
"世界 X 相距 ≤ SAME_PLACE_PX(480) 的峰"当成同一位置的肩峰不计入歧义；但这个阈值是拍脑袋
估的。若地图纹理的真实重复周期 < 480 世界 px，两个**不同位置**的等价拷贝会被误判成肩峰，
margin 虚高（本图就是这么被蒙过去的）。

本脚本对 wz `miniMap.canvas` 做水平自相关 + 自匹配，输出：
  - 最小强重复周期（canvas px 与世界 px 两种口径）；
  - 各个"准周期"峰及其相关度，便于人工复核；
  - 建议的 SAME_PLACE_PX（取最小周期的一半，且不低于 120 世界 px）。

用法：
  # 默认分析地图 104040000（读客户端 Data/Map）
  .venv\\Scripts\\python.exe tools\\analyze_minimap_period.py

  # 指定地图 / 已导出的 canvas png
  .venv\\Scripts\\python.exe tools\\analyze_minimap_period.py --map 103000000
  .venv\\Scripts\\python.exe tools\\analyze_minimap_period.py --canvas path/to/canvas.png

  # 也支持直接用 locator 里已缓存的 canvas（需要游戏帧，一般不用）
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402
CLIENT_MAP_ROOT = first_map_root()  # C-194：不再写死客户端路径


# ---------------------------------------------------------------- canvas 获取
def load_canvas_from_map(map_id: int, map_root: str):
    """从 wz 地图文件读 `miniMap.canvas`（base64 PNG）并解码成灰度图。

    返回 (gray, meta)：meta 里 `width/height` 是地图世界尺寸，用来换算 px 比例。
    """
    sys.path.insert(0, ROOT)
    from src.vision.wz_map_reader import WzMapReader

    reader = WzMapReader(map_root, iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    data = reader.load_map(int(map_id))
    mini = data.get("miniMap") or {}
    b64 = mini.get("canvas")
    if not b64:
        raise SystemExit(f"地图 {map_id} 没有 miniMap.canvas")
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("canvas PNG 解码失败")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    meta = {
        "map_id": int(map_id),
        "world_w": float(mini.get("width") or 0),
        "world_h": float(mini.get("height") or 0),
        "canvas_w": int(gray.shape[1]),
        "canvas_h": int(gray.shape[0]),
        "magnification": mini.get("magnification"),
    }
    return gray, meta


def load_canvas_from_png(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"读不到图片：{path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray, {"canvas_w": int(gray.shape[1]), "canvas_h": int(gray.shape[0])}


# ---------------------------------------------------------------- 周期分析
def _norm_patch(gray: np.ndarray, x0: int, w: int) -> np.ndarray:
    """取 [x0, x0+w) 的条带并做零均值归一化（消除亮度差异对相关的影响）。"""
    patch = gray[:, x0:x0 + w].astype(np.float32)
    patch = patch - patch.mean()
    n = float(np.linalg.norm(patch))
    return patch / n if n > 1e-6 else patch


def horizontal_autocorr(gray: np.ndarray, min_period: int = 4) -> np.ndarray:
    """逐列位移的归一化互相关（NCC）：返回长度 = 宽 - min_period 的数组。

    只沿 x 滑动（小地图是横向滚动视口，纵向没有滑动自由度，D-102）。
    """
    h, w = gray.shape[:2]
    out = []
    for d in range(min_period, w - 4):
        overlap = w - d
        if overlap < 12:
            break
        a = _norm_patch(gray[:, :overlap], 0, overlap)
        b = _norm_patch(gray[:, d:], 0, overlap)
        out.append(float((a * b).sum()))
    return np.array(out, dtype=np.float32)


def _peaks_1d(arr: np.ndarray, thr: float, min_gap: int, top: int = 8):
    """一维峰提取（贪心 + 间隔抑制），返回 [(index, value)]，按值降序。"""
    work = arr.copy()
    found = []
    for _ in range(top):
        if work.size == 0:
            break
        i = int(np.argmax(work))
        v = float(work[i])
        if v < thr:
            break
        found.append((i, v))
        lo = max(0, i - min_gap)
        hi = min(work.size, i + min_gap + 1)
        work[lo:hi] = -1.0
    return found


def match_template_period(gray: np.ndarray, min_period: int = 4):
    """独立校验：把 canvas 右侧裁一块当模板，在左侧整条上滑，看第二个高点在哪。

    与自相关互补 —— 自相关看整体能量，这里看"同一块图另一处能否完整对上"。
    """
    h, w = gray.shape[:2]
    tw = max(10, w // 6)
    tpl = gray[:, :tw]
    src = gray[:, tw:]
    if src.shape[1] < tw:
        return []
    res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)
    row = res[0] if res.ndim == 2 else res
    return _peaks_1d(np.asarray(row, dtype=np.float32), 0.60, max(3, tw // 3), 6)


def analyze(gray: np.ndarray, meta: dict, min_period: int = 4):
    cw = gray.shape[1]
    w_wz = float(meta.get("world_w") or 0)
    px_per_canvas = (w_wz / cw) if (w_wz > 0 and cw > 0) else 0.0
    ac = horizontal_autocorr(gray, min_period=min_period)
    peaks = _peaks_1d(ac, 0.55, max(3, min_period), 10)
    # 真正的"最小重复周期"：第一个相关度 ≥0.80 的峰（不是全局最高）
    strong = [(i + min_period, v) for i, v in peaks if v >= 0.80]
    strong.sort()
    tpl_peaks = match_template_period(gray, min_period=min_period)
    return {
        "canvas_w": cw,
        "canvas_h": int(gray.shape[0]),
        "px_per_canvas": px_per_canvas,
        "autocorr_peaks": [{"period_canvas": i + min_period, "ncc": round(v, 3)} for i, v in peaks],
        "strong_periods": [{"period_canvas": p, "world_px": round(p * px_per_canvas, 1),
                            "ncc": round(v, 3)} for p, v in strong],
        "template_offset_peaks": [{"offset_canvas": i, "ncc": round(v, 3),
                                   "world_px": round(i * px_per_canvas, 1)} for i, v in tpl_peaks],
        "min_period_canvas": strong[0][0] if strong else None,
        "min_period_world": round(strong[0][0] * px_per_canvas, 1) if strong else None,
    }


def suggest_same_place(period_world: float | None, floor_px: float = 120.0) -> float:
    """建议 SAME_PLACE_PX：最小重复周期的一半，且不低于 floor_px。

    取一半的理由：相距 < 半个周期的两个峰无法构成"两个不同位置"（它们必然落在
    同一段纹理内），而 ≥ 半个周期才有可能是另一个真实位置。
    """
    if not period_world or period_world <= 0:
        return 480.0
    return max(floor_px, round(period_world / 2.0, -1))


def simulate_ambiguity(gray: np.ndarray, meta: dict, obs_w: int = 116, obs_h: int = 130,
                       step: int = 2):
    """**实战口径**标定：按真实观测框尺寸模拟滚动视口，逐位置看"第二峰距离"。

    自相关回答的是"这张图自己重复吗"，但真正决定 `margin` 的是"在真实观测窗口尺寸下，
    另一个位置能拿多少分"。这里直接把 canvas 按 `obs_h/canvas_h` 放大、逐列裁观测窗口，
    跑一遍与 `locate_scrolled()` 相同的匹配（灰度 + 梯度融合、取多峰），统计：

      - `best_err`：最佳峰相对真值的世界 X 误差（判断匹配本身准不准）；
      - `second_dist`：**次优峰**（排除 ±40 世界px 的肩峰）与最佳峰的世界 X 距离；
      - `second_gap`：最佳峰分数 - 次优峰分数。

    若 `second_gap < 0.10` 且 `second_dist < SAME_PLACE_PX`，现行阈值就会把"另一个真实
    位置"当成肩峰，margin 虚高 —— 这正是要标定的情形。
    """
    sys.path.insert(0, ROOT)
    from src.vision.minimap_locator import _edge_map, _top_peaks

    ch, cw = gray.shape[:2]
    sc = obs_h / float(ch)
    tw, th = int(round(cw * sc)), int(round(ch * sc))
    big = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_LINEAR)
    big_e = cv2.resize(_edge_map(gray), (tw, th), interpolation=cv2.INTER_LINEAR)
    obs_gray = big[0:obs_h, 0:obs_w]
    obs_edge = _edge_map(obs_gray)
    if obs_edge.shape[0] > big_e.shape[0] or obs_edge.shape[1] > big_e.shape[1]:
        return {"error": "观测框比放大后的 canvas 还大，无法模拟"}
    w_wz = float(meta.get("world_w") or 0)
    px_per_canvas = (w_wz / cw) if (w_wz > 0 and cw > 0) else 16.0

    rows = []
    max_sx = tw - obs_w
    for sx in range(0, max(1, max_sx + 1), max(1, step)):
        obs = big[0:obs_h, sx:sx + obs_w]
        res_g = cv2.matchTemplate(big, obs, cv2.TM_CCOEFF_NORMED)
        res_e = cv2.matchTemplate(big_e, _edge_map(obs), cv2.TM_CCOEFF_NORMED)
        fused = np.maximum(res_g, 0.62 * res_g + 0.38 * res_e)
        peaks = _top_peaks(fused, 0.30, max(8, int(obs_w * 0.08)), 6)
        if not peaks:
            continue
        best_s, (bx, _by) = peaks[0]
        cands = []
        for s, (px, _py) in peaks[1:]:
            # 换算到"世界 X"口径的距离（px 位移 / sc * px_per_canvas）
            dist_w = abs(px - bx) / sc * px_per_canvas
            if dist_w <= 40.0:            # 真正的肩峰（同一位置）
                continue
            cands.append((float(s), float(dist_w)))
        second_s, second_d = (max(cands) if cands else (0.0, float("inf")))
        rows.append({
            "sx": sx,
            "best_err_world": abs(bx - sx) / sc * px_per_canvas,
            "best_score": round(float(best_s), 3),
            "second_score": round(float(second_s), 3),
            "second_dist_world": None if second_d == float("inf") else round(second_d, 1),
            "gap": round(float(best_s) - float(second_s), 3),
        })
    if not rows:
        return {"error": "没有可模拟的位置"}
    dists = [r["second_dist_world"] for r in rows if r["second_dist_world"] is not None]
    risky = [r for r in rows
             if r["second_dist_world"] is not None
             and r["second_dist_world"] < 480.0 and r["gap"] < 0.10]
    return {
        "obs": (obs_w, obs_h),
        "scale": round(sc, 3),
        "sampled": len(rows),
        "slide_range_canvas": [0, max_sx],
        "slide_range_world": round(max_sx / sc * px_per_canvas, 1),
        "best_err_world_p95": round(float(np.percentile([r["best_err_world"] for r in rows], 95)), 1),
        "second_dist_world": {
            "min": round(min(dists), 1) if dists else None,
            "p25": round(float(np.percentile(dists, 25)), 1) if dists else None,
            "median": round(float(np.percentile(dists, 50)), 1) if dists else None,
        },
        "risky_count": len(risky),
        "risky_ratio": round(len(risky) / len(rows), 3),
        "risky_examples": risky[:3],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--canvas", default="")
    ap.add_argument("--map-root", default=CLIENT_MAP_ROOT)
    ap.add_argument("--min-period", type=int, default=4)
    ap.add_argument("--json", default="", help="把结果写到指定 json")
    args = ap.parse_args()

    if args.canvas:
        gray, meta = load_canvas_from_png(args.canvas)
    else:
        gray, meta = load_canvas_from_map(args.map, args.map_root)

    rep = analyze(gray, meta, min_period=args.min_period)
    print("=" * 66)
    print(f"  小地图纹理重复周期分析  地图={meta.get('map_id', '?')}")
    print(f"  canvas={rep['canvas_w']}x{rep['canvas_h']}  "
          f"世界={meta.get('world_w', 0):.0f}x{meta.get('world_h', 0):.0f}  "
          f"换算={rep['px_per_canvas']:.2f} 世界px/canvas px")
    print("=" * 66)
    print("\n[1] 自相关峰（NCC 越高越像同一块图）")
    for p in rep["autocorr_peaks"]:
        print(f"    period={p['period_canvas']:>3} canvas px  "
              f"({p['period_canvas'] * rep['px_per_canvas']:>7.0f} 世界px)  NCC={p['ncc']:.3f}")
    print("\n[2] 强重复周期（NCC ≥ 0.80，升序）")
    if rep["strong_periods"]:
        for p in rep["strong_periods"]:
            print(f"    {p['period_canvas']:>3} canvas px = {p['world_px']:>7.0f} 世界px   NCC={p['ncc']:.3f}")
    else:
        print("    无（该地图小地图纹理基本唯一，margin 可信）")
    print("\n[3] 模板自匹配（左 1/6 条带在其余位置的最佳命中）")
    for p in rep["template_offset_peaks"]:
        print(f"    offset={p['offset_canvas']:>3} canvas px = {p['world_px']:>7.0f} 世界px   NCC={p['ncc']:.3f}")
    print("\n[4] 实战口径模拟（观测框 116x130，逐列看第二峰）")
    sim = simulate_ambiguity(gray, meta)
    if "error" in sim:
        print(f"    跳过：{sim['error']}")
    else:
        print(f"    放大倍率={sim['scale']} 采样={sim['sampled']} 个位置  "
              f"可滑动范围={sim['slide_range_world']:.0f} 世界px")
        print(f"    最佳峰误差 P95 = {sim['best_err_world_p95']:.0f} 世界px")
        sd = sim["second_dist_world"]
        print(f"    第二峰世界距离: min={sd['min']} p25={sd['p25']} median={sd['median']}")
        print(f"    会被现行 SAME_PLACE_PX(480) 误当肩峰的位置: {sim['risky_count']}"
              f" 个（{sim['risky_ratio']*100:.1f}%）")

    print("\n[5] 建议 SAME_PLACE_PX")
    sug = suggest_same_place(rep["min_period_world"])
    cur = 480.0
    try:
        sys.path.insert(0, ROOT)
        from src.vision.minimap_locator import SAME_PLACE_PX as cur  # noqa
    except Exception:
        pass
    print(f"    最小重复周期 = {rep['min_period_world']} 世界px"
          f"（{rep['min_period_canvas']} canvas px）")
    print(f"    建议 SAME_PLACE_PX = {sug:.0f}（现行 {cur:.0f}）")
    if rep["min_period_world"] and rep["min_period_world"] < cur:
        print("    ⚠ 现行阈值大于真实周期 → 不同位置的等价拷贝会被当成肩峰，margin 虚高")

    if args.json:
        with io.open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"meta": meta, "report": rep, "simulate": sim,
                       "suggested_same_place_px": sug}, fh, ensure_ascii=False, indent=1)
        print(f"\n[6] 明细已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
