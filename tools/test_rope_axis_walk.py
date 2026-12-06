"""test_rope_axis_walk.py - 绳索轴线定位精度测试（重复 50 次"走到绳下"）

背景（所有者指出）：
  梯子与绳索本质相同，**不需要两套抓起逻辑**；之前以为的差别，
  其实是"黄点 → 世界坐标"换算误差（尤其小地图 canvas 宽度 % 4 == 3 时更明显）。
  因此正解是：**直接用 Map.wz 的 `ladderRope` 精确 x 当绳轴**，然后用世界坐标闭环走过去。

本脚本做一件事：
  在空地上选一条绳索（默认 绳索#1，x=675），**只走到它底下**，重复 N 次（默认 50），
  每次都记录：
    - 世界残差 `rope_x - world_x`（黄点换算结果）
    - 屏幕残差 `rope_col_x - anchor_x`（主视口视觉结果，绳在视野内时才有）
    - 本次按键时长、耗时
  最后输出统计（均值/标准差/P95/命中率），并把每轮明细写 JSONL。

用法：
  python tools/test_rope_axis_walk.py --rope 1 --times 50
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.hero_locator import HeroLocator
from src.vision.rope_vision import find_rope_columns
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot
from src.engine.rope_climber import RopeClimber
from src.core.run_logger import RunLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--rope", type=int, default=1, help="ladderRope 的 id")
    ap.add_argument("--times", type=int, default=50)
    ap.add_argument("--tol", type=float, default=8.0, help="世界残差容忍（px）")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    raw = reader.load_map(args.map)
    graph = PlatformGraphBuilder.build_from_map_dict(raw, merge_short_platforms=True, enable_teleport=False)

    rope = None
    for r in graph.ladder_ropes.values():
        if r.id == args.rope:
            rope = r
            break
    if rope is None:
        print(f"找不到 ladderRope #{args.rope}")
        return
    print(f"目标绳: #{rope.id} kind={getattr(rope,'kind_name',None)} world_x={rope.x} "
          f"y={getattr(rope, 'y1', None)}~{getattr(rope, 'y2', None)} "
          f"平台 {rope.bottom_platform_id}→{rope.top_platform_id}")

    mini = raw.get("miniMap") or {}
    print(f"miniMap: width={mini.get('width')} height={mini.get('height')} "
          f"centerX={mini.get('centerX')} mag={mini.get('magnification')}")

    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    if getattr(mmloc, "_canvas_size", None):
        cw, ch = mmloc._canvas_size
        print(f"canvas: {cw}×{ch}  canvas_w % 4 = {cw % 4}"
              + ("   ← 所有者提示：%4==3 时黄点→世界坐标误差会放大" if cw % 4 == 3 else ""))
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    if hwnd is None:
        print("找不到游戏窗口")
        return
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    hero = HeroLocator(os.path.join(ROOT, "assets", "templates"))
    rc = RopeClimber(drv, cap, jump_key="space"); rc.graph = graph
    rc.feet_offset_world = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)

    rl = RunLogger(os.path.join(ROOT, "logs", time.strftime("rope_axis_%Y%m%d_%H%M%S.jsonl")))
    print("明细日志:", rl.path)

    def world():
        f = cap.capture_frame()
        if f is None:
            return None
        res = tracker.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None
        bx, by, bw, bh = box
        d = find_player_dot(f[by:by + bh, bx:bx + bw])
        if d is None:
            return None
        r = mmloc.locate_from_dot(f, box, d)
        if r is None or not r.matched:
            return None
        return (float(r.world_x), float(r.world_y))

    def screen_pair():
        f = cap.capture_frame()
        if f is None:
            return None, None
        a = hero.find(f)
        anchor = a.anchor if a.matched else None
        cols = find_rope_columns(f, y1=40, y2=int(anchor[1]) if anchor else 470)
        if not cols or anchor is None:
            return anchor, None
        near = min(cols, key=lambda c: abs(c.x - anchor[0]))
        return anchor, near.x - anchor[0]

    rows = []
    t_start = time.time()
    try:
        drv.release_all_keys(); time.sleep(0.3)
        for i in range(1, args.times + 1):
            t0 = time.time()
            holds = 0
            world_x0 = None
            # 每轮先"离开"约 100~160px，再走回来，确保真的在测收敛而不是站着不动
            away = "right" if (i % 2 == 1) else "left"
            pre = 0.55 + (i % 5) * 0.06
            drv.key_down(away); time.sleep(pre); drv.key_up(away)
            time.sleep(0.20)
            # 每轮先"离开"约 100~160px，再走回来，确保真的在测收敛而不是站着不动
            away = "right" if (i % 2 == 1) else "left"
            pre = 0.55 + (i % 5) * 0.06
            drv.key_down(away); time.sleep(pre); drv.key_up(away)
            time.sleep(0.20)
            # 每轮先"离开"约 100~160px，再走回来，确保真的在测收敛而不是站着不动
            away = "right" if (i % 2 == 1) else "left"
            pre = 0.55 + (i % 5) * 0.06
            drv.key_down(away); time.sleep(pre); drv.key_up(away)
            time.sleep(0.20)
            while time.time() - t0 < 6.0:
                wp = world()
                if wp is None:
                    time.sleep(0.05)
                    continue
                if world_x0 is None:
                    world_x0 = wp[0]
                d = rope.x - wp[0]
                if abs(d) <= args.tol:
                    break
                key = "right" if d > 0 else "left"
                hold = max(0.08, min(0.40, abs(d) / 120.0))
                drv.key_down(key); time.sleep(hold); drv.key_up(key)
                holds += 1
                time.sleep(0.10)
            time.sleep(0.25)
            wp = world()
            anchor, sresid = screen_pair()
            wresid = None if wp is None else rope.x - wp[0]
            row = {
                "i": i, "ok": bool(wresid is not None and abs(wresid) <= args.tol),
                "world_x": None if wp is None else round(wp[0], 1),
                "world_y": None if wp is None else round(wp[1], 1),
                "world_resid": None if wresid is None else round(wresid, 1),
                "screen_resid": sresid,
                "anchor_x": None if anchor is None else anchor[0],
                "holds": holds,
                "sec": round(time.time() - t0, 2),
            }
            rows.append(row)
            if rl:
                rl.log("rope_axis_walk", **row)
            print(f"[{i:02d}/{args.times}] world_x={row['world_x']} 残差={row['world_resid']} "
                  f"屏幕残差={row['screen_resid']} 按{holds}次 {row['sec']}s "
                  f"{'✓' if row['ok'] else '✗'}")
    finally:
        drv.release_all_keys(); cap.release(); drv.close()
        if rl:
            rl.close()

    # ---- 统计 ----
    wr = [r["world_resid"] for r in rows if r["world_resid"] is not None]
    sr = [r["screen_resid"] for r in rows if r["screen_resid"] is not None]
    print("\n===== 统计 =====")
    print(f"轮数: {len(rows)}  用时: {time.time()-t_start:.1f}s")
    if wr:
        absw = [abs(x) for x in wr]
        print(f"世界残差: 均值={statistics.mean(wr):+.1f} 标准差={statistics.pstdev(wr):.1f} "
              f"|绝对|均值={statistics.mean(absw):.1f} P95={sorted(absw)[int(len(absw)*0.95)-1]:.1f} 最大={max(absw):.1f}")
        for tol in (8, 16, 24, 32):
            hit = sum(1 for x in absw if x <= tol)
            print(f"  命中率 |残差|≤{tol}px: {hit}/{len(absw)} = {hit/len(absw)*100:.0f}%")
    if sr:
        abss = [abs(x) for x in sr]
        print(f"屏幕残差: 均值={statistics.mean(sr):+.1f} |绝对|均值={statistics.mean(abss):.1f} "
              f"P95={sorted(abss)[int(len(abss)*0.95)-1]:.1f} 最大={max(abss):.1f}")
        for tol in (8, 16, 24):
            hit = sum(1 for x in abss if x <= tol)
            print(f"  命中率 |屏幕残差|≤{tol}px: {hit}/{len(abss)} = {hit/len(abss)*100:.0f}%")


if __name__ == "__main__":
    main()
