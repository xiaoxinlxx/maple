"""whereami.py - 只读探针：报当前世界坐标 / 脚下平台 id / 到目标平台的路径

不发送任何按键，只抓图做定位（用于确认"我现在在哪层""去 #N 该怎么走"）。

用法：
  .venv\\Scripts\\python.exe tools\\whereami.py                 # 默认目标 #6
  .venv\\Scripts\\python.exe tools\\whereami.py --target 12
  .venv\\Scripts\\python.exe tools\\whereami.py --frames 40
"""
import argparse
import collections
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator
from src.vision.player_dot import find_player_dot
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.platform_tracker import identify_platform, world_x_from_norm

# 客户端根目录以 config.json 的 client_root 为准（C-183：换客户端只改一处）；
# 这里的常量只在配置缺失时兜底。
CLIENT_FALLBACK = r"C:\Users\56993\Desktop\LXX\BeiDou-Client"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--target", type=int, default=6)
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口")
        return 2
    rect = wm.get_client_rect()
    print(f"[窗口] {rect['width']}x{rect['height']}")

    client_root = cfg.get("client_root") or CLIENT_FALLBACK
    print(f"[客户端] {client_root}")
    reader = WzMapReader(os.path.join(client_root, "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(
        reader.load_map(args.map), merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    locator = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()

    xs, ys, pids, loc_fail = [], [], [], 0
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
    prev_dot = None
    for i in range(args.frames):
        frame = cap.capture_frame()
        if frame is None:
            loc_fail += 1
            continue
        res = tracker.detect(frame)
        box = getattr(res, "inner_box", None)
        loc = None
        if box:
            bx, by, bw, bh = box
            inner = frame[by:by + bh, bx:bx + bw]
            dot = find_player_dot(inner, prev=prev_dot) if inner.size else None
            if dot is None and getattr(res, "is_detected", False) and res.pixel_pos:
                dot = (float(res.pixel_pos[0]), float(res.pixel_pos[1]))
            if dot is not None:
                prev_dot = dot
                loc = locator.locate_from_dot(frame, box, dot)
        if loc is not None and getattr(loc, "matched", False):
            h, w = frame.shape[:2]
            anchor = None
            try:
                from src.vision.player_locator import PlayerLocator
                tpl = os.path.join(ROOT, "assets", "templates")
                if not hasattr(main, "_pl") and os.path.isfile(os.path.join(tpl, "player_nametag.png")):
                    main._pl = PlayerLocator(tpl)
                if getattr(main, "_pl", None) is not None:
                    ar = main._pl.find(frame, prev=None)
                    if ar.matched:
                        anchor = ar.anchor
            except Exception:
                anchor = None
            pid = None
            if anchor is not None:
                info = identify_platform(graph, frame, anchor, float(loc.world_x), w,
                                         prev_y=float(loc.world_y))
                if info is not None:
                    pid = info.platform_id
            xs.append(float(loc.world_x))
            ys.append(float(loc.world_y))
            pids.append(pid)
        else:
            loc_fail += 1
        time.sleep(0.05)
    cap.release()

    if not xs:
        print(f"[失败] 定位全部失败（loc_fail={loc_fail}）")
        return 3

    wx = sorted(xs)[len(xs) // 2]
    wy = sorted(ys)[len(ys) // 2]
    cnt = collections.Counter([p for p in pids if p is not None])
    cur = cnt.most_common(1)[0][0] if cnt else None
    print(f"[定位] 帧={len(xs)}/{args.frames} 失败={loc_fail} "
          f"world=({wx:.0f},{wy:.0f}) x范围={min(xs):.0f}~{max(xs):.0f}")
    print(f"[平台] 当前=#{cur}  投票={dict(cnt)}")
    if cur is not None:
        n = graph.nodes.get(cur)
        if n:
            print(f"        #{cur}: y={n.y:.0f} x=[{n.x_min:.0f},{n.x_max:.0f}] len={n.length:.0f} "

                  f"layer={getattr(n, 'layer', None)}")
    tgt = graph.nodes.get(args.target)
    if tgt:
        print(f"[目标] #{args.target}: y={tgt.y:.0f} x=[{tgt.x_min:.0f},{tgt.x_max:.0f}] "
              f"len={tgt.length:.0f} layer={getattr(tgt, 'layer', None)}")
    if cur is not None and cur != args.target:
        p = graph.find_path(int(cur), int(args.target))
        if p:
            names = [getattr(e, "kind", None) or (e[0] if isinstance(e, (list, tuple)) else e) for e in p]
            print(f"[路径] #{cur} → #{args.target}：{len(p)} 条边  {names}")
        else:
            print(f"[路径] #{cur} → #{args.target}：无路径（拓扑断边）")
    elif cur == args.target:
        print(f"[路径] 已在目标平台 #{args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
