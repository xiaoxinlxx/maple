"""test_diagonal_grab.py - 斜跳上绳 50 次误差统计

每次迭代：
  1. 回到起始平台（必要时下跳一层）；
  2. 用世界坐标闭环走到绳轴附近 → 记录 **起跳前误差**（世界残差、屏幕差）；
  3. **斜跳上绳**：朝绳方向 + 跳（重叠 100ms）→ 空中保持方向 200ms → 按住 ↑；
  4. 采样 1.3s 世界 y，上升 ≥60px 视为吸附成功；
  5. 记录"吸附延迟""吸附后与绳轴的 Δx"，然后下跳回起点。

输出：成功率、起跳前误差分布（成功组 vs 失败组）、吸附延迟统计，全部写 JSONL。

用法：python tools/test_diagonal_grab.py --rope 1 --times 50
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.hero_locator import HeroLocator
from src.vision.rope_vision import find_rope_columns
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.world_reader import WorldReader
from src.engine.rope_climber import RopeClimber
from src.core.run_logger import RunLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--rope", type=int, default=1)
    ap.add_argument("--times", type=int, default=50)
    ap.add_argument("--tol", type=float, default=9.0, help="起跳前世界残差容差")
    ap.add_argument("--aim", type=float, default=0.10, help="斜跳时按住方向键的时长（秒）")
    ap.add_argument("--up-first", action="store_true", help="先按 ↑ 再斜跳（默认：先斜跳后按 ↑）")
    ap.add_argument("--no-aim", action="store_true", help="完全不带方向键（原地跳抓，对照组）")
    ap.add_argument("--back-off", type=float, default=35.0, help="起跳点相对绳轴的后撤距离（px）")
    ap.add_argument("--air-aim", type=float, default=0.10, help="空中保持方向的时长（秒）")
    ap.add_argument("--jump-hold", type=float, default=0.07, help="跳跃键按住时长（秒）")
    ap.add_argument("--settle-sec", type=float, default=0.35, help="起跳前停稳时长（秒）")
    ap.add_argument("--interval", type=float, default=0.45, help="两次尝试之间的间隔（秒）")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    rope = next((r for r in graph.ladder_ropes.values() if r.id == args.rope), None)
    if rope is None:
        print(f"找不到绳 #{args.rope}")
        return
    start_pid = rope.bottom_platform_id
    print(f"目标绳 #{rope.id} x={rope.x} 起始平台 #{start_pid} → 顶平台 #{rope.top_platform_id}")

    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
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
    wr = WorldReader(mmloc, tracker, log=print)
    rl = RunLogger(os.path.join(ROOT, "logs", time.strftime("diag_grab_%Y%m%d_%H%M%S.jsonl")))
    print("明细日志:", rl.path)

    def world():
        return wr.read(cap.capture_frame())

    rc.world_fn = world

    def pid():
        w = world()
        return None if w is None else rc.platform_of(w)

    def screen_diff():
        f = cap.capture_frame()
        if f is None:
            return None
        a = hero.find(f)
        if not a.matched:
            return None
        cols = find_rope_columns(f, y1=40, y2=max(120, a.anchor[1] - 40))
        if not cols:
            cols = find_rope_columns(f, y1=40, y2=a.anchor[1] + 20)
        if not cols:
            return None
        near = min(cols, key=lambda c: abs(c.x - a.anchor[0]))
        return int(near.x - a.anchor[0])

    def descend_to_start(timeout: float = 14.0) -> bool:
        """下跳/走边缘，直到回到起始平台。"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            p = pid()
            if p == start_pid:
                return True
            if p is None:
                drv.key_down("down"); drv.key_down("space")
                time.sleep(0.08); drv.key_up("space"); time.sleep(0.15)
                drv.key_up("down"); time.sleep(0.3)
                continue
            node = graph.nodes.get(p)
            w = world()
            if node is None or w is None:
                time.sleep(0.1)
                continue
            out_dir = "right" if (node.x_max - w[0]) < (w[0] - node.x_min) else "left"
            drv.key_down(out_dir)
            time.sleep(0.5)
            drv.key_up(out_dir)
            time.sleep(0.25)
            if pid() == p:      # 还没掉下去 → 下跳
                drv.key_down("down"); drv.key_down("space")
                time.sleep(0.08); drv.key_up("space"); time.sleep(0.15)
                drv.key_up("down"); time.sleep(0.35)
        return pid() == start_pid

    rows = []
    try:
        drv.release_all_keys(); time.sleep(0.3)
        if pid() != start_pid:
            print(f"先回起始平台（当前 #{pid()}）…")
            descend_to_start()
        for i in range(1, args.times + 1):
            t_it = time.time()
            # 脱绳：若横向不动，说明还挂在绳上（上一轮残留）
            _w0 = world(); _moved = False
            if _w0 is not None:
                drv.key_down("left"); time.sleep(0.15); drv.key_up("left"); time.sleep(0.12)
                _w1 = world()
                _moved = _w1 is not None and abs(_w1[0] - _w0[0]) > 4
            if not _moved:
                drv.key_down("space"); time.sleep(0.07); drv.key_up("space")
                time.sleep(0.35)
            # --- 走到绳轴 ---
            takeoff_x = rope.x - args.back_off
            # 先到起跳点左侧 25px，保证这次是"从左往右"接近（方向确定）
            t0 = time.time(); holds = 0
            w0 = world()
            if w0 is not None and w0[0] > takeoff_x - 10:
                while time.time() - t0 < 4.0:
                    w = world()
                    if w is None:
                        time.sleep(0.05); continue
                    if w[0] <= takeoff_x - 25:
                        break
                    drv.key_down("left"); time.sleep(0.12); drv.key_up("left"); time.sleep(0.06)
            # 自适应步长走位：残差越小步长越小，最后用 30ms 微步收敛到 ±3px
            t0 = time.time()
            while time.time() - t0 < 8.0:
                w = world()
                if w is None:
                    time.sleep(0.05); continue
                d = takeoff_x - w[0]
                if abs(d) <= 6.0:
                    break
                key = "right" if d > 0 else "left"
                hold = max(0.03, min(0.30, abs(d) / 150.0))
                drv.key_down(key)
                time.sleep(hold)
                drv.key_up(key)
                holds += 1
                time.sleep(0.10)
            w = world()
            if w is None:
                print(f"[{i:02d}] 坐标缺失，跳过")
                continue
            # 走位复核：|残差|>5px 就再走一遍（用更小步长）
            for _pass in range(2):
                w_chk = world()
                if w_chk is None or abs(takeoff_x - w_chk[0]) <= 8.0:
                    break
                t_r = time.time()
                while time.time() - t_r < 4.0:
                    w2 = world()
                    if w2 is None:
                        time.sleep(0.05); continue
                    d2 = takeoff_x - w2[0]
                    if abs(d2) <= 6.0:
                        break
                    key2 = "right" if d2 > 0 else "left"
                    drv.key_down(key2)
                    time.sleep(max(0.03, min(0.12, abs(d2) / 200.0)))
                    drv.key_up(key2)
                    time.sleep(0.10)

            # 停稳
            _stable, _last, _t = None, None, time.time()
            while time.time() - _t < 1.2:
                _w = world()
                if _w is None:
                    time.sleep(0.04); continue
                if _last is None or abs(_w[0] - _last) > 2.0:
                    _last = _w[0]; _stable = time.time()
                elif time.time() - _stable > args.settle_sec:
                    break
                time.sleep(0.04)
            # 视觉伺服：以屏幕差为准把 |Δ| 压到 ≤6px（屏幕 1:1 世界，精度高于量化坐标）
            for _k in range(5):
                sd = screen_diff()
                if sd is None or abs(sd) <= 6:
                    break
                key_s = "right" if sd > 0 else "left"
                drv.key_down(key_s)
                time.sleep(max(0.03, min(0.14, abs(sd) / 220.0)))
                drv.key_up(key_s)
                time.sleep(0.12)
            w = world() or w
            world_resid = takeoff_x - w[0]
            if abs(world_resid) > 8.0:
                print(f"[{i:02d}] 未到起跳点（残差 {world_resid:+.1f}），跳过本跳")
                rl.log("diag_grab", i=i, ok=False, skipped=True,
                       world_resid=round(world_resid, 1))
                descend_to_start(); time.sleep(args.interval)
                continue
            sdiff = screen_diff()
            y_before = w[1]
            # --- 斜跳上绳：朝绳方向 + 跳 ---
            # 方向朝绳轴（不是朝起跳点）：w 是当前世界 x，rope.x 是绳轴
            aim = "right" if (rope.x - w[0]) > 0 else "left"
            _node = graph.nodes.get(rope.bottom_platform_id)
            _bottom = max(getattr(rope, "y1", 0), getattr(rope, "y2", 0))
            _gap = None if _node is None else (_node.y - _bottom)
            grounded = (_gap is not None and _gap <= 25)
            if grounded:
                # 落地/矮绳：走过去按住 ↑ 即可（跳反而会离开绳底）
                drv.key_up("left"); drv.key_up("right"); time.sleep(0.12)
                drv.key_down("up")
            elif args.no_aim:
                drv.key_down("up"); time.sleep(0.15)
                drv.key_down("space"); time.sleep(args.jump_hold); drv.key_up("space")
            else:
                # 提前按住 ↑ 覆盖整个空中阶段；方向只给很小一段，避免飞过头
                drv.key_down("up"); time.sleep(0.08)
                drv.key_down(aim); time.sleep(max(0.02, args.aim))
                drv.key_down("space"); time.sleep(args.jump_hold); drv.key_up("space")
                time.sleep(args.air_aim); drv.key_up(aim)
            # --- 采样判断吸附 ---
            rise = 0.0; attach = None
            t_s = time.time()
            while time.time() - t_s < 1.3:
                w2 = world()
                if w2 is not None:
                    dy = y_before - w2[1]
                    if dy > rise:
                        rise = dy
                        if rise >= 130 and attach is None:
                            attach = round(time.time() - t_s, 2)
                time.sleep(0.04)
            drv.key_up("up"); time.sleep(0.15)
            ok = rise >= 130
            w3 = world()
            dx_after = None if w3 is None else round(w3[0] - rope.x, 1)
            row = dict(i=i, ok=ok, world_resid=round(world_resid, 1), screen_diff=sdiff,
                       rise=round(rise, 0), attach_sec=attach, dx_after=dx_after,
                       climbed=bool(rise >= 130),
                       holds=holds, sec=round(time.time() - t_it, 2))
            rows.append(row)
            rl.log("diag_grab", **row)
            print(f"[{i:02d}/{args.times}] {'✓' if ok else '✗'} 世界残差={world_resid:+.1f} "
                  f"屏幕差={sdiff} 上升={rise:.0f}px 吸附={attach}s 后Δx={dx_after}")
            if ok:
                drv.key_down("down"); drv.key_down("space")
                time.sleep(0.08); drv.key_up("space"); time.sleep(0.15)
                drv.key_up("down"); time.sleep(0.5)
            descend_to_start()
            time.sleep(args.interval)
    finally:
        drv.release_all_keys(); cap.release(); drv.close(); rl.close()

    # ---- 统计 ----
    n = len(rows); ok_n = sum(1 for r in rows if r["ok"])
    print("\n===== 斜跳上绳 50 次统计 =====")
    print(f"成功 {ok_n}/{n} = {ok_n/max(1,n)*100:.0f}%")
    def stat(key, sel):
        vals = [r[key] for r in rows if r[key] is not None and sel(r)]
        if not vals:
            return None
        a = [abs(v) for v in vals]
        return (statistics.mean(vals), statistics.mean(a), sorted(a)[max(0, int(len(a)*0.95)-1)], max(a), len(vals))
    for name, sel in (("成功组", lambda r: r["ok"]), ("失败组", lambda r: not r["ok"])):
        for key in ("world_resid", "screen_diff"):
            s = stat(key, sel)
            if s:
                print(f"  {name} {key}: 均值={s[0]:+.1f} |绝对|均值={s[1]:.1f} P95={s[2]:.1f} 最大={s[3]:.1f} (n={s[4]})")
    att = [r["attach_sec"] for r in rows if r["ok"] and r["attach_sec"]]
    if att:
        print(f"  吸附延迟: 均值={statistics.mean(att):.2f}s 中位={statistics.median(att):.2f}s 最大={max(att):.2f}s")
    bands = [(0, 4), (4, 8), (8, 12), (12, 999)]
    for lo, hi in bands:
        sel = [r for r in rows if r["screen_diff"] is not None and lo <= abs(r["screen_diff"]) < hi]
        if sel:
            k = sum(1 for r in sel if r["ok"])
            print(f"  屏幕差 {lo}~{hi}px: {k}/{len(sel)} = {k/len(sel)*100:.0f}%")


if __name__ == "__main__":
    main()
