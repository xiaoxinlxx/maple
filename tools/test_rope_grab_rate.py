"""test_rope_grab_rate.py - 抓绳成功率统计（重复"走到绳下 → 抓爬 → 回到起点"）

目的：坐标已实测足够准（见 test_rope_axis_walk），本脚本只量化**抓取动作**的成功率。
每轮：
  1. 确保站在起始平台（默认 #1）；
  2. 用 `ClimbSession` 走到绳轴（ladderRope 精确 x）并抓爬；
  3. 判定：平台 id 变高 = 成功；
  4. 回到起始平台（走向平台边缘摔下去），进入下一轮。

输出：成功率、各失败原因计数、每轮明细 JSONL。

用法：python tools/test_rope_grab_rate.py --rope 1 --times 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot
from src.engine.rope_climber import RopeClimber
from src.engine.climb_fsm import ClimbSession, ClimbCfg
from src.core.run_logger import RunLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--rope", type=int, default=1)
    ap.add_argument("--times", type=int, default=12)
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
    print(f"目标绳 #{rope.id} x={rope.x}  起始平台 #{start_pid} → 目标平台 #{rope.top_platform_id}")

    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    if hwnd is None:
        print("找不到游戏窗口")
        return
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    rc = RopeClimber(drv, cap, jump_key="space"); rc.graph = graph
    rc.feet_offset_world = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)
    rl = RunLogger(os.path.join(ROOT, "logs", time.strftime("rope_grab_%Y%m%d_%H%M%S.jsonl")))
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

    rc.world_fn = world

    def cur_pid():
        wp = world()
        return None if wp is None else rc.platform_of(wp)

    def return_to_start(timeout: float = 18.0) -> bool:
        """走向当前平台边缘摔回下一层，直到回到起始平台。"""
        node = graph.nodes.get(cur_pid())
        if node is None:
            return False
        t0 = time.time()
        direction = None
        while time.time() - t0 < timeout:
            pid = cur_pid()
            if pid == start_pid:
                if direction:
                    drv.key_up(direction)
                return True
            n2 = graph.nodes.get(pid) or node
            # 朝较近的边界外走
            mid = (n2.x_min + n2.x_max) / 2
            wp = world()
            if wp is None:
                time.sleep(0.05)
                continue
            out_dir = "right" if (n2.x_max - wp[0]) < (wp[0] - n2.x_min) else "left"
            if direction != out_dir:
                if direction:
                    drv.key_up(direction)
                drv.key_down(out_dir)
                direction = out_dir
            # 走边 2s 还没掉下去 → 用"下+跳"强制下坠（更可靠）
            if time.time() - t0 > 2.0 and int(time.time() * 2) % 6 == 0:
                drv.key_down("down")
                drv.key_down("space"); time.sleep(0.08); drv.key_up("space")
                time.sleep(0.15)
                drv.key_up("down")
            time.sleep(0.08)
        if direction:
            drv.key_up(direction)
        return cur_pid() == start_pid

    results = []
    reasons = Counter()
    try:
        drv.release_all_keys(); time.sleep(0.3)
        if cur_pid() != start_pid:
            print(f"当前不在起始平台（#{cur_pid()}），先回位…")
            return_to_start()
        for i in range(1, args.times + 1):
            t0 = time.time()
            # 站稳再开始（避免落地瞬间被判"掉层"）
            _stable_since = None
            _last_y = None
            _t_wait = time.time()
            while time.time() - _t_wait < 3.0:
                _wp = world()
                if _wp is None:
                    time.sleep(0.05); continue
                if _last_y is None or abs(_wp[1] - _last_y) > 2.0:
                    _last_y = _wp[1]; _stable_since = time.time()
                elif time.time() - _stable_since > 0.3:
                    break
                time.sleep(0.05)
            pid_before = cur_pid()
            _cfg = ClimbCfg()
            _cfg.timeout = 22.0
            sess = ClimbSession(rc, _cfg, log=lambda *a, **k: None)
            sess.start(float(rope.x))
            t_end = time.time() + 26
            while not sess.done and time.time() < t_end:
                sess.tick(); time.sleep(0.02)
            if not sess.done:
                sess.abort("外层超时")
            pid_after = cur_pid()
            ok = bool(pid_after == rope.top_platform_id) or bool(sess.ok)
            reason = "" if ok else (sess.result.get("reason") or f"platform {pid_before}→{pid_after}")
            results.append(ok)
            if not ok:
                reasons[reason] += 1
            rl.log("rope_grab_try", i=i, ok=ok, pid_before=pid_before, pid_after=pid_after,
                   reason=reason, sec=round(time.time() - t0, 2),
                   jump_screen_diff=sess.result.get("jump_screen_diff"),
                   jump_world_resid=sess.result.get("jump_world_resid"))
            print(f"[{i:02d}/{args.times}] {'成功' if ok else '失败'} 平台 {pid_before}→{pid_after} "
                  f"{('原因='+reason) if reason else ''} {time.time()-t0:.1f}s")
            if ok:
                if not return_to_start():
                    print("回不到起始平台，提前结束")
                    break
            else:
                # 失败后也确保回位，避免越跑越偏
                return_to_start(timeout=6.0)
            time.sleep(0.2)
    finally:
        drv.release_all_keys(); cap.release(); drv.close()
        rl.close()

    n = len(results)
    s = sum(1 for x in results if x)
    print("\n===== 抓绳成功率 =====")
    print(f"成功 {s}/{n} = {s/max(1,n)*100:.0f}%")
    if reasons:
        print("失败原因分布:")
        for k, v in reasons.most_common():
            print(f"  {v:>2}× {k}")


if __name__ == "__main__":
    main()
