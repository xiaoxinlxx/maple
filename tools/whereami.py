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
    ap.add_argument("--calib-y", action="store_true",
                    help="只做 Y 偏移标定：列出每个「x 覆盖当前世界 x」的平台所对应的 "
                         "y_offset 建议值（C-202，超高图纵向错位诊断用）")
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
    _map_dict = reader.load_map(args.map)
    graph = PlatformGraphBuilder.build_from_map_dict(
        _map_dict, merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    locator = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    # C-203：与主链路同口径 —— 把 NPC 黄点排掉，否则这里的 world 读数会和
    # run_grind 的表现不一致（一个锁死在 NPC、一个没有）。
    _npc_n = locator.set_static_npcs(
        _map_dict.get("npcs") or [],
        radius=float(cfg.get("minimap_npc_exclude_radius", 4.0) or 4.0))
    if _npc_n:
        print(f"[小地图] 静态 NPC 排斥点={_npc_n} 个")
    # C-202：让按图标定（x_offset / y_offset）生效 —— 否则这里报的 world_y 是
    # 未修正值，跟主链路的结论对不上，`--calib-y` 的建议值也会差一个当前标定。
    try:
        locator.configure_from_config(cfg, args.map)
    except Exception as exc:
        print(f"[标定] configure_from_config 失败（按 0 偏移继续）：{exc}")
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

    if args.calib_y:
        # C-202：小地图的 `miniMap.width/height/centerY` 与 foothold 推出的平台
        # bounds 有时不是同一套坐标系（101000000 实测差 465px）。角色**站在某个
        # 平台上**时，真实的脚底 y 就是该平台在角色 x 处的表面：
        #     surface_y = node.surface_y_at(world_x)
        # 于是 `y_offset = surface_y - world_y`。逐个列出「x 覆盖当前 world_x」
        # 的平台所给出的建议值 —— 哪个是角色真实所在，由调用者结合画面判断
        # （底层通常是跨度最大的那个，`len` 越大越可能是地面）。
        print(f"[标定] 逐个候选平台给出的 y_offset 建议（world_x={wx:.0f}, world_y={wy:.0f}）")
        # 建议值要**和公式同号**：`world_y = 观测 - y_offset`，所以
        # 「观测比真值多出的量」= (实测 world_y + 当前 y_offset) - surface_y。
        # 直接输出 surface_y - world_y 会得到相反符号（踩过一次：#1 该写 -412.3
        # 却写成 +412.3，world_y 从 -187 变成 -599，平台判到 #15）。
        cur_yo = 0.0
        try:
            cur_yo = float(locator.resolve_y_offset())
        except Exception:
            pass
        print(f"       当前已生效 y_offset={cur_yo:+.1f}"
              f"（下表是「观测虚高量」，公式里是减，可直接写入 config）")
        rows = []
        for pid, node in graph.nodes.items():
            if not (node.x_min - 40 <= wx <= node.x_max + 40):
                continue
            try:
                sy = float(node.surface_y_at(float(wx)))
            except Exception:
                continue
            rows.append((node.length or 0.0, pid, node.y, sy, (wy + cur_yo) - sy))
        rows.sort(reverse=True)
        print(f"       {'pid':>5} {'平均y':>8} {'表面y':>9} {'跨度':>7}  建议 y_offset")
        for length, pid, ny, sy, off in rows[:12]:
            print(f"       #{pid:<4} {ny:>8.0f} {sy:>9.1f} {length:>7.0f}  {off:>+10.1f}")
        if rows:
            best = rows[0]
            print(f"[建议] 若角色确在最宽平台 #{best[1]}（跨度 {best[0]:.0f}）→ "
                  f"minimap_calibration[\"{args.map}\"].y_offset = {best[4]:.1f}")
        cap.release()
        return 0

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
        # 与 PathFSM 保持一致：① 只执行物理动作，规划里带 PORTAL 反而会在真机卡住；
        # ② 走 `find_path_from_position`（带当前 x），否则报出来的边序和真机不一样。
        p = None
        try:
            p = graph.find_path_from_position(
                int(cur), float(wx), int(args.target), allow_portal=False)
        except (TypeError, AttributeError):
            p = None
        if not p:
            try:
                p = graph.find_path(int(cur), int(args.target), allow_portal=False)
            except TypeError:
                p = graph.find_path(int(cur), int(args.target))
        if p:
            names = " | ".join(str(getattr(e, "action", "?")) for e in p)
            print(f"[路径] #{cur} → #{args.target}：{len(p)} 条边  {names}")
        else:
            print(f"[路径] #{cur} → #{args.target}：无路径（拓扑断边）")
    elif cur == args.target:
        print(f"[路径] 已在目标平台 #{args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
