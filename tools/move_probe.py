"""move_probe.py - 诊断"发方向键了却走不动"：按键前后逐帧打印黄点与世界坐标

用途（只做诊断，不改任何状态）：
  - 按住方向键 0.8s，观察 dot_norm 与世界 X 是否一起变
    · dot_norm 变、world 不变 → 定位换算/相机钳制问题，不是人被挡住
    · 两者都不变            → 角色真的没动（挡墙/卡地形）

用法：
  .venv\\Scripts\\python.exe tools\\move_probe.py --dir right --hold 0.8
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

import json

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator
from src.vision.player_dot import find_player_dot
from src.vision.offline_maps import (MapSourceError, candidate_client_roots,
                                     load_map_dict)
from src.engine.platform_graph import PlatformGraphBuilder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--dir", default="right")
    ap.add_argument("--hold", type=float, default=0.8)
    ap.add_argument("--dry", action="store_true", help="只观测，不发键")
    ap.add_argument("--client-root", default=None, help="客户端根目录（缺省按 config/离线回退）")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    wm = WindowManager()
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口")
        return 2
    # 地图来源走 C-188 的两级回退（本地 WZ → assets/maps_offline.json），
    # 不再写死客户端路径：本机 `LXX\BeiDou-Client` 根本不存在，旧版这里必然崩。
    try:
        payload, src = load_map_dict(
            int(args.map),
            candidate_client_roots(cfg, extra=[args.client_root] if args.client_root else None))
    except MapSourceError as exc:
        print(f"[失败] {exc}")
        return 3
    print(f"[地图数据] 来源={src}")
    graph = PlatformGraphBuilder.build_from_map_dict(
        payload, merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    locator = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    # 按图标定（minimap_calibration["<map>"].x_offset）必须走这条，
    # 否则探针打印的 world_x 和实跑差一个固定偏移（C-191 之后差 -7.8）。
    locator.configure_from_config(cfg, map_id=int(args.map))
    print(f"[小地图] x_offset={locator.x_offset:.1f}")
    tracker = MinimapTracker()
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)

    driver = None
    if not args.dry:
        from src.core.interception_driver import InterceptionDriver
        driver = InterceptionDriver(hwnd, window_mgr=wm)
        print(f"[输入] driver={type(driver).__name__}")

    prev_dot = None

    def sample(tag, n=8):
        nonlocal prev_dot
        out = []
        for _ in range(n):
            f = cap.capture_frame()
            if f is None:
                continue
            res = tracker.detect(f)
            box = getattr(res, "inner_box", None)
            loc = None
            dn = None
            if box:
                bx, by, bw, bh = box
                inner = f[by:by + bh, bx:bx + bw]
                dot = find_player_dot(inner, prev=prev_dot) if inner.size else None
                if dot is not None:
                    prev_dot = dot
                    dn = (dot[0] / max(1, bw), dot[1] / max(1, bh))
                    loc = locator.locate_from_dot(f, box, dot)
            ok = bool(loc is not None and getattr(loc, "matched", False))
            out.append((dn, (loc.world_x, loc.world_y) if ok else None))
            time.sleep(0.06)
        good = [o for o in out if o[1] is not None]
        print(f"[{tag}] 采样 {len(out)} 成功 {len(good)}")
        for dn, w in out:
            print("   dot=" + ("None" if dn is None else f"({dn[0]:.4f},{dn[1]:.4f})")
                  + "  world=" + ("None" if w is None else f"({w[0]:.0f},{w[1]:.0f})"))
        if good:
            xs = [o[1][0] for o in good]
            print(f"   → x {min(xs):.0f}~{max(xs):.0f}")
        return good

    sample("按键前", 6)
    if driver is not None:
        print(f"[动作] 按住 {args.dir} {args.hold}s")
        driver.key_down(args.dir)
        time.sleep(args.hold)
        driver.key_up(args.dir)
        time.sleep(0.15)
    sample("按键后", 8)
    cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
