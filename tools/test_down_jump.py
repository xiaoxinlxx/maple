"""test_down_jump.py - 真机 DOWN_JUMP 10 次验收（二层平台）

每次迭代：
  1. 用 `PathFSM` 走到目标平台（作为起点，确保站在可下跳的层）；
  2. 用 `PathFSM` 执行一次 DOWN_JUMP 到下一层，记录：是否一次成功 / 补跳次数 / 耗时；
  3. 再用 `PathFSM` 回到起点平台，进入下一轮。

输出：成功率、平均补跳次数、每次的关键日志（`DOWN_JUMP 起手/已穿台/未下落补跳`）。

用法：
  python tools/test_down_jump.py --times 10                # 自动挑当前平台可用的下跳边
  python tools/test_down_jump.py --times 10 --from 6 --to 12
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
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.world_reader import WorldReader
from src.engine.rope_climber import RopeClimber
from src.engine.path_fsm import PathFSM
from src.core.run_logger import RunLogger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--times", type=int, default=10)
    ap.add_argument("--from", dest="from_pid", type=int, default=0)
    ap.add_argument("--to", dest="to_pid", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--debug-video", default="")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()
    wm = WindowManager(); hwnd = wm.find_game_window()
    if hwnd is None:
        print("找不到游戏窗口")
        return
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    wr = WorldReader(mmloc, tracker, log=print)
    rc = RopeClimber(drv, cap, jump_key=str(cfg.get("jump_key", "space"))); rc.graph = graph
    rc.feet_offset_world = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)
    rl = RunLogger(os.path.join(ROOT, "logs", time.strftime("downjump_%Y%m%d_%H%M%S.jsonl")))
    print("明细日志:", rl.path)

    def world():
        return wr.read(cap.capture_frame())

    rc.world_fn = world
    viewer = None
    if args.preview or args.debug_video:
        from src.vision.debug_overlay import DebugViewer
        vpath = args.debug_video or None
        if vpath and not vpath.endswith(".mp4"):
            vpath = os.path.join(ROOT, "logs", time.strftime("downjump_%Y%m%d_%H%M%S.mp4"))
        viewer = DebugViewer(preview=bool(args.preview), video_path=vpath, scale=0.55, log=print)
        viewer.start()

    def pid_now():
        w = world()
        return None if w is None else rc.platform_of(w)

    def pick_edge():
        cur = pid_now()
        cands = []
        for fid, edges in graph.edges.items():
            for e in edges:
                if e.action == "DOWN_JUMP" and (args.from_pid in (0, fid)) and (args.to_pid in (0, e.to_id)):
                    cands.append((fid, e))
        if not cands:
            return None
        if cur is not None:
            same = [c for c in cands if c[0] == cur]
            if same:
                return same[0]
        return cands[0]

    def run_fsm(target: int, timeout: float = 40.0):
        fsm = PathFSM(graph, rc, world, log=print, run_log=rl)
        fsm.MAX_FAILS_PER_EDGE = 3
        fsm.start(int(target))
        t_end = time.time() + timeout
        while not fsm.done and time.time() < t_end:
            fsm.tick()
            if viewer is not None:
                try:
                    viewer.submit(cap.capture_frame(), None, fsm.state, fsm,
                                  list(getattr(drv, "active_keys", {}) or {}), 20.0,
                                  {"target_pid": target})
                except Exception:
                    pass
            time.sleep(1 / 40)
        if not fsm.done:
            fsm.abort("超时")
        return fsm

    rows = []
    try:
        edge_info = pick_edge()
        if edge_info is None:
            print("当前地图没有可用的 DOWN_JUMP 边")
            return
        fid, edge = edge_info
        print(f"使用下跳边：#{fid} → #{edge.to_id}  trigger_x={edge.trigger_x} "
              f"(y {graph.nodes[fid].y} → {graph.nodes[edge.to_id].y})")
        for i in range(1, args.times + 1):
            cur = pid_now()
            if cur != fid:
                print(f"[{i:02d}] 先回 #{fid}（当前 #{cur}）…")
                run_fsm(fid)
                cur = pid_now()
                if cur != fid:
                    print(f"[{i:02d}] 回不到 #{fid}，跳过")
                    continue
            t0 = time.time()
            fsm = run_fsm(edge.to_id, timeout=30.0)
            after = pid_now()
            ok = (after == edge.to_id)
            rows.append((ok, round(time.time() - t0, 1)))
            rl.log("down_jump_try", i=i, ok=ok, frm=fid, to=edge.to_id, after=after,
                   sec=round(time.time() - t0, 1))
            print(f"[{i:02d}] {'✓' if ok else '✗'} #{fid}→#{edge.to_id} "
                  f"实际 #{after}  用时 {time.time()-t0:.1f}s")
            if not ok:
                # 落点不对也尽量回到起点，继续下一次
                run_fsm(fid, timeout=30.0)
    finally:
        if viewer is not None:
            viewer.stop()
        rl.close(); drv.release_all_keys(); cap.release(); drv.close()

    if rows:
        n = len(rows)
        okn = sum(1 for r in rows if r[0])
        print(f"\n===== DOWN_JUMP {n} 次：成功 {okn}/{n} = {okn/n*100:.0f}% =====")
        print(f"平均用时 {statistics.mean([r[1] for r in rows]):.1f}s")


if __name__ == "__main__":
    main()
