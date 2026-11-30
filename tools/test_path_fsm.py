"""test_path_fsm.py - 非阻塞跨层路径状态机实跑（P0 验收）

判据：
  1. **tick 耗时**：单次 tick 应远小于 25ms（40Hz 节拍），报告均值/P95/最大；
  2. 能按图规划逐条执行边，失败自动重规划并逐步拉黑（不掉回起点）；
  3. 世界坐标丢失时有兜底（死推算 / 贴边夹取），不直接停摆。

用法：
  python tools/test_path_fsm.py --target 23 --seconds 120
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
from tools.run_grind import detect_map_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=0)
    ap.add_argument("--target", type=int, default=23)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--hz", type=float, default=40.0)
    ap.add_argument("--preview", action="store_true", help="实时调试小窗（旁观）")
    ap.add_argument("--debug-video", default="", help="带标注录像 mp4 路径")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))

    wm = WindowManager(); hwnd = wm.find_game_window()
    if hwnd is None:
        print("找不到游戏窗口")
        return
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)

    if not args.map:
        f0 = cap.capture_frame()
        args.map = detect_map_id(f0) if f0 is not None else 104040000
        print("检测地图:", args.map)

    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()
    wr = WorldReader(mmloc, tracker, log=print)
    rc = RopeClimber(drv, cap, jump_key="space"); rc.graph = graph
    rc.feet_offset_world = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)
    rl = RunLogger(os.path.join(ROOT, "logs", time.strftime("pathfsm_%Y%m%d_%H%M%S.jsonl")))
    print("明细日志:", rl.path)

    def world():
        return wr.read(cap.capture_frame())

    rc.world_fn = world
    blocked = set()
    for lid in (cfg.get("blocked_ladder_ids") or []):
        blocked.add(int(lid))
    viewer = None
    if args.preview or args.debug_video:
        from src.vision.debug_overlay import DebugViewer
        vpath = args.debug_video or None
        if vpath and not vpath.endswith(".mp4"):
            vpath = vpath + ".mp4" if os.path.isabs(vpath) else os.path.join(
                ROOT, "logs", time.strftime("pathfsm_debug_%Y%m%d_%H%M%S.mp4"))
        viewer = DebugViewer(preview=bool(args.preview), video_path=vpath, scale=0.55, log=print)
        viewer.start()

    fsm = PathFSM(graph, rc, world, log=print, run_log=rl,
                  map_probe=lambda: detect_map_id(cap.capture_frame()),
                  blocked_edges=blocked)
    fsm.MAX_FAILS_PER_EDGE = int(cfg.get("path_max_fail_per_edge", 4))

    period = 1.0 / max(5.0, args.hz)
    ticks = []
    try:
        wp = world()
        print("起点:", None if wp is None else (round(wp[0]), round(wp[1])),
              "平台:", None if wp is None else rc.platform_of(wp))
        fsm.start(args.target)
        t_end = time.time() + args.seconds
        while not fsm.done and time.time() < t_end:
            t0 = time.perf_counter()
            fsm.tick(t0)
            ticks.append((time.perf_counter() - t0) * 1000)
            if fsm.done:
                break
            if viewer is not None:
                try:
                    _f = cap.capture_frame()
                    _snap = rc.__dict__.get("_last_snap")
                    _extra = {"target_pid": args.target}
                    if fsm.edge is not None:
                        _extra["patrol_target"] = getattr(fsm.edge, "trigger_x", None)
                    viewer.submit(_f, _snap, fsm.state, fsm,
                                  list(getattr(drv, "active_keys", {}) or {}),
                                  1.0 / max(1e-3, period), _extra)
                except Exception:
                    pass
            rest = period - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
        if not fsm.done:
            fsm.abort("测试到时长上限")
    finally:
        if viewer is not None:
            viewer.stop()
        drv.release_all_keys(); cap.release(); drv.close(); rl.close()

    if ticks:
        s = sorted(ticks)
        print(f"\n===== tick 统计（{len(ticks)} 次，目标 {args.hz:.0f}Hz）=====")
        print(f"均值={statistics.mean(ticks):.2f}ms  P95={s[int(len(s)*0.95)-1]:.2f}ms  最大={s[-1]:.2f}ms")
    print(f"结果: ok={fsm.ok} 步数={fsm.stats.edges_done} 重规划={fsm.stats.replans}")
    if fsm.stats.failures:
        print("失败计数:", fsm.stats.failures)


if __name__ == "__main__":
    main()
