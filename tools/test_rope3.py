"""test_rope3.py - 按地图文件绳索坐标 + 世界坐标对齐 的抓绳实测（SKILL.md 路线）

与 test_rope2.py 的区别：不再用「rope.x → 黄点 nx」的线性猜测，而是
    ① 用 MinimapLocator 解出真实世界坐标（射手训练场1 这类正常地图可以匹配）；
    ② 绳索屏幕 X = 角色锚点X + (rope.x - world_x)（主视口 1:1 像素）；
    ③ 走到绳索屏幕 X 附近（容差按小地图分辨率自适应）；
    ④ 按 SKILL.md：**提前按住 UP**（prehold ≈ 12.5px）→ 继续逼近 → 观察是否吸附；
       失败再试「原地跳 + 空中按住 UP」。

用法：
  python tools/test_rope3.py                 # 最近的一条绳
  python tools/test_rope3.py --map 104040000 --rope 1
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from test_rope import Prober
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot


def load_graph(map_id: int):
    import json
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(
        reader.load_map(map_id), merge_short_platforms=True, enable_teleport=False)
    return graph, cfg


def world_pos(p: Prober, loc: MinimapLocator, tracker: MinimapTracker):
    f = p.cap.capture_frame()
    if f is None:
        return None, None, None
    res = tracker.detect(f)
    box = getattr(res, "inner_box", None)
    anchor = p.loc.find(f)
    if not box:
        return None, None, anchor.anchor if anchor.matched else None
    bx, by, bw, bh = box
    # 优先用参考 tracker 自带的假黄点剔除结果（它做了背景相减 + 形状评分），
    # 我们的 find_player_dot 在这张图会被黄花/黄沙骗到，导致 80px 级跳变
    d = find_player_dot(f[by:by + bh, bx:bx + bw])
    if d is None:
        return None, None, anchor.anchor if anchor.matched else None
    r = loc.locate_from_dot(f, box, d)
    if r is None or not r.matched:
        return None, None, anchor.anchor if anchor.matched else None
    return float(r.world_x), float(r.world_y), (anchor.anchor if anchor.matched else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--rope", type=int, default=0, help="指定绳索 id；0=自动选最近的")
    ap.add_argument("--hold", type=float, default=1.2)
    args = ap.parse_args()

    graph, cfg = load_graph(args.map)
    loc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                         min_score=float(cfg.get("minimap_match_min_score", 0.55)))
    tracker = MinimapTracker()
    p = Prober()
    try:
        wx, wy, anchor = world_pos(p, loc, tracker)
        print(f"世界坐标: ({wx}, {wy})  角色锚点: {anchor}")
        if wx is None or anchor is None:
            print("拿不到世界坐标或锚点：这张图的小地图可能被裁剪（如 105040304），"
                  "请换 104040000 这类正常地图再测；或先修 canvas 匹配。")
            return 1

        ropes = sorted(graph.ladder_ropes.values(), key=lambda r: r.id)
        # 只考虑"底端在当前脚底高度附近"的绳梯，否则会选中地图顶部的绳子
        reachable = [r for r in ropes if abs(max(r.y1, r.y2) - wy) <= 200]
        print("同层可用绳梯:", [(r.id, r.kind_name, r.x, max(r.y1, r.y2)) for r in reachable])
        pool = reachable or ropes
        rope = next((r for r in ropes if r.id == args.rope), None) if args.rope else \
            min(pool, key=lambda r: abs(r.x - wx))
        print(f"目标 {rope.kind_name}#{rope.id} x={rope.x} y=[{rope.y1},{rope.y2}]")

        step = float(getattr(loc, "minimap_step_px", 0) or 0) or 1.0
        print(f"小地图 1px ≈ {step:.2f} 世界px")

        # 逼近绳索：按世界坐标闭合控制（不滚动屏幕，屏幕X会随镜头漂移，不能当目标）
        # 策略：先大步走到越界（dx 变号），再用 60ms 微脉冲收敛到 ±10 世界px
        def cur_wx():
            return world_pos(p, loc, tracker)[0]

        t0 = time.time()
        direction = None
        while time.time() - t0 < 12.0:
            wx = cur_wx()
            if wx is None:
                time.sleep(0.05)
                continue
            dx = rope.x - wx
            if abs(dx) <= 10.0:
                break
            need = "right" if dx > 0 else "left"
            if direction != need:
                if direction:
                    p.drv.key_up(direction)
                p.drv.key_down(need)
                direction = need
            time.sleep(0.02)
        if direction:
            p.drv.key_up(direction)
        time.sleep(0.15)

        # 微脉冲收敛
        for _ in range(12):
            wx = cur_wx()
            if wx is None:
                break
            dx = rope.x - wx
            if abs(dx) <= 5.0:
                break
            need = "right" if dx > 0 else "left"
            ms = 70 if abs(dx) > 25 else (40 if abs(dx) > 10 else 25)
            p.drv.key_down(need)
            time.sleep(ms / 1000.0)
            p.drv.key_up(need)
            time.sleep(0.09)

        wx, wy, anchor = world_pos(p, loc, tracker)
        print(f"逼近结果: 世界x={wx} 目标x={rope.x} 差值={None if wx is None else round(rope.x - wx,1)} 锚点={anchor}")

        before = p.sample()
        p.drv.key_down("up")
        time.sleep(0.5)
        p.drv.key_up("up")
        time.sleep(0.25)
        after = p.sample()
        ok = Prober._climbed(before, after)
        print(f"① 原地+UP 0.5s: ny {before[1]} -> {after[1]}  {'抓到了' if ok else '没抓到'}")

        if not ok:
            before = p.sample()
            p.drv.press_key("alt", 80)
            p.drv.key_down("up")
            time.sleep(args.hold)
            p.drv.key_up("up")
            time.sleep(0.35)
            after = p.sample()
            ok2 = Prober._climbed(before, after)
            print(f"② 起跳+UP {args.hold}s: ny {before[1]} -> {after[1]}  {'抓到了' if ok2 else '没抓到'}")

        if not ok:
            before = p.sample()
            p.drv.key_down("up")
            for d in ("left", "right", "left"):
                p.drv.key_down(d)
                time.sleep(0.12)
                p.drv.key_up(d)
                time.sleep(0.12)
            p.drv.key_up("up")
            time.sleep(0.3)
            after = p.sample()
            ok3 = Prober._climbed(before, after)
            print(f"③ 边走+UP: ny {before[1]} -> {after[1]}  {'抓到了' if ok3 else '没抓到'}")

    finally:
        p.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
