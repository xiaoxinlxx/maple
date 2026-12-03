"""diag_player_dot.py - 小地图黄点诊断：裁剪原图 + 全部候选（含 HSV/面积/是否被排）

城镇里 NPC 与玩家都是黄点，肉眼几乎分不出。这个脚本把「当前这一帧」的小地图
裁剪放大、把每个黄色候选画框并打印 HSV 均值 / 面积 / 是否被静态 NPC 排斥，
用于判断：

  - 真玩家点与 NPC 假点在 HSV/面积上是否可分（可分就直接收紧 `player_dot.py`
    的 `LOWER/UPPER` / `MIN_AREA/MAX_AREA`，比排斥更稳）；
  - 静态 NPC 投影是否落在黄点上（投影公式 / `minimap_calibration` 是否对）。

用法：
  .venv\\Scripts\\python.exe tools\\diag_player_dot.py --map 101000000
  .venv\\Scripts\\python.exe tools\\diag_player_dot.py --map 101000000 --frames 5
  .venv\\Scripts\\python.exe tools\\diag_player_dot.py --map 101000000 --radius 6
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

import cv2

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator
from src.vision.offline_maps import (DEFAULT_OFFLINE_PATH, candidate_client_roots,
                                     load_map_dict)
from src.vision.player_dot import candidate_details, find_player_dot
from src.engine.platform_graph import PlatformGraphBuilder

CLIENT_FALLBACK = r"C:\Users\56993\Desktop\LXX\BeiDou-Client"


def _imwrite_u(path: str, img) -> bool:
    """`cv2.imwrite` 在含中文的路径（本项目根目录就有）下会静默失败，
    必须走 imencode + tofile 才能落盘。"""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=101000000)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--radius", type=float, default=None,
                    help="NPC 排斥半径（默认取 config 的 minimap_npc_exclude_radius）")
    ap.add_argument("--out", default="", help="输出目录（默认 logs/）")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    outdir = args.out or os.path.join(ROOT, "logs")
    os.makedirs(outdir, exist_ok=True)

    roots = candidate_client_roots(cfg) or [CLIENT_FALLBACK]
    map_dict, src = load_map_dict(args.map, roots, offline_path=DEFAULT_OFFLINE_PATH,
                                  allow_wz=True)
    graph = PlatformGraphBuilder.build_from_map_dict(
        map_dict, merge_short_platforms=True, enable_teleport=False,
        teleport_distance_px=150)
    locator = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)),
                             map_id=int(args.map))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    locator.configure_from_config(cfg, map_id=int(args.map))
    radius = float(args.radius if args.radius is not None
                   else (cfg.get("minimap_npc_exclude_radius", 4.0) or 4.0))
    n_npc = locator.set_static_npcs(map_dict.get("npcs") or [], radius=radius)
    print(f"[地图] {args.map} 来源={src}  平台={len(graph.nodes)}  "
          f"NPC={len(map_dict.get('npcs') or [])}（投影成功 {n_npc}）")

    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口")
        return 2
    rect = wm.get_client_rect()
    print(f"[窗口] {rect['width']}x{rect['height']}  hwnd={hwnd}")
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
    tracker = MinimapTracker()
    time.sleep(0.3)

    prev = None
    for i in range(max(1, args.frames)):
        frame = cap.capture_frame()
        if frame is None:
            print(f"[{i}] 抓帧失败")
            continue
        res = tracker.detect(frame)
        box = getattr(res, "inner_box", None)
        if not box:
            print(f"[{i}] 小地图未检测到")
            time.sleep(0.1)
            continue
        bx, by, bw, bh = box
        inner = frame[by:by + bh, bx:bx + bw]
        mode = locator.classify(box)
        exc = locator.npc_exclude_points(box)
        print(f"\n[{i}] inner_box={tuple(box)} {bw}x{bh} 形态={mode} "
              f"NPC排斥点={len(exc)} 投影miss={locator.npc_proj_miss} "
              f"offset={locator._last_offset} scale={locator._last_scale:.3f}")
        details = candidate_details(inner, exclude_pts=exc, exclude_radius=radius)
        if not details:
            print("     没有黄色候选（阈值可能太严，或小地图亮度异常）")
        else:
            print(f"     {'#':>2} {'x':>6} {'y':>6} {'面积':>4}  {'H':>5} {'S':>5} {'V':>5}  排斥")
            for k, d in enumerate(details):
                x, y = d["xy"]
                h, s, v = d["hsv"]
                print(f"     {k:>2} {x:>6.1f} {y:>6.1f} {d['area']:>4}  "
                      f"{h:>5.1f} {s:>5.1f} {v:>5.1f}  {'是' if d['excluded'] else '否'}")
        chosen = find_player_dot(inner, prev=prev, exclude_pts=exc,
                                 exclude_radius=radius)
        print(f"     → 选定黄点={chosen}  prev={prev}")
        prev = chosen if chosen is not None else prev

        # 保存「放大 4 倍 + 画候选框」的对比图（红=被排斥，绿=保留）
        vis = cv2.resize(inner, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        for d in details:
            x, y = d["xy"]
            col = (0, 0, 255) if d["excluded"] else (0, 255, 0)
            cv2.rectangle(vis, (int(x * 4) - 10, int(y * 4) - 10),
                          (int(x * 4) + 10, int(y * 4) + 10), col, 1)
        for ex, ey in exc:
            cv2.circle(vis, (int(ex * 4), int(ey * 4)), int(radius * 4), (255, 0, 255), 1)
        path = os.path.join(outdir, f"_dot_diag_{i}.png")
        ok1 = _imwrite_u(path, vis)
        ok2 = _imwrite_u(os.path.join(outdir, f"_dot_raw_{i}.png"), inner)
        if i == 0:
            _imwrite_u(os.path.join(outdir, "_dot_full_0.png"), frame)
        tag = "" if (ok1 and ok2) else "  [写盘失败]"
        print(f"     已保存 {path}（4x，红框=被排斥 / 绿框=保留 / 紫圈=NPC 排斥半径）{tag}")
        time.sleep(0.12)
    cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
