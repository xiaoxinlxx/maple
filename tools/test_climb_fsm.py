"""test_climb_fsm.py - 验证"非阻塞爬绳会话"：50Hz tick，记录每 tick 耗时

判据：
  1. 单次 tick 耗时必须远小于 50ms（非阻塞）；
  2. 会话结束时给出世界上升量与平台变化；
  3. 与旧的阻塞实现对比，功能不回退。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.engine.rope_climber import RopeClimber
from src.engine.climb_fsm import ClimbSession, ClimbCfg
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.player_dot import find_player_dot
from src.core.run_logger import RunLogger


class Sensor:
    """后台感知线程：12Hz 采集 anchor/rope/world，FSM 只读 latest（保证 tick 极快）。"""
    def __init__(self, rc, cap, tracker, mmloc):
        import threading
        self.rc = rc; self.cap = cap; self.tracker = tracker; self.mmloc = mmloc
        self.latest = None
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True, name="sensor")
        self.th.start()

    def _world(self):
        f = self.cap.capture_frame()
        res = self.tracker.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None
        bx, by, bw, bh = box
        d = find_player_dot(f[by:by + bh, bx:bx + bw])
        if d is None:
            return None
        r = self.mmloc.locate_from_dot(f, box, d)
        return None if (r is None or not r.matched) else (float(r.world_x), float(r.world_y))

    def _run(self):
        import time as _t
        while not self._stop.is_set():
            try:
                _f, anchor, rope = self.rc._frame_anchor_rope()
                self.latest = (_t.perf_counter(), anchor, rope, self._world())
            except Exception:
                pass
            _t.sleep(0.085)

    def stop(self):
        self._stop.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=104040000)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--hz", type=float, default=50.0)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(args.map),
                                                    merge_short_platforms=True, enable_teleport=False)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    print("小地图 X 偏移:", mmloc.x_offset)
    tracker = MinimapTracker()

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    log_path = os.path.join(ROOT, "logs", time.strftime("climbfsm_%Y%m%d_%H%M%S.jsonl"))
    rl = RunLogger(log_path)
    print("结构化日志:", log_path)

    def world_fn():
        f = cap.capture_frame()
        res = tracker.detect(f)
        box = getattr(res, "inner_box", None)
        if not box:
            return None
        bx, by, bw, bh = box
        d = find_player_dot(f[by:by + bh, bx:bx + bw])
        if d is None:
            return None
        r = mmloc.locate_from_dot(f, box, d)
        return None if (r is None or not r.matched) else (float(r.world_x), float(r.world_y))

    rc = RopeClimber(drv, cap, jump_key="space", run_log=rl, world_fn=world_fn)
    rc.graph = graph
    sensor = Sensor(rc, cap, tracker, mmloc)
    rc.world_fn = lambda: (sensor.latest[3] if sensor.latest else None)

    period = 1.0 / max(10.0, args.hz)
    try:
        for hop in range(1, args.hops + 1):
            for _ in range(40):
                wp = sensor.latest[3] if sensor.latest else None
                if wp is not None:
                    break
                time.sleep(0.05)
            if wp is None:
                print("拿不到世界坐标，退出")
                break
            pid = rc.platform_of(wp)
            n = graph.nodes.get(pid)
            # 选上行绳梯
            up = []
            for r in graph.ladder_ropes.values():
                if r.bottom_platform_id != pid:
                    continue
                top = graph.nodes.get(r.top_platform_id)
                if top is not None and n is not None and top.y < n.y:
                    up.append(r)
            if not up:
                print(f"[跳{hop}] 平台#{pid} 无上行绳梯，退出")
                break
            rope = min(up, key=lambda r: abs(r.x - wp[0]))
            print(f"\n=== 跳 {hop}：平台#{pid} world=({wp[0]:.0f},{wp[1]:.0f}) "
                  f"→ {rope.kind_name}#{rope.id} x={rope.x} ===")
            sess = ClimbSession(rc, ClimbCfg(), log=print)
            sess.sensor = sensor
            sess.start(float(rope.x))

            tick_times = []
            t_end = time.time() + 20.0
            while not sess.done and time.time() < t_end:
                t0 = time.perf_counter()
                sess.tick(t0)
                tick_times.append((time.perf_counter() - t0) * 1000)
                time.sleep(period)
            if not sess.done:
                sess.abort("外层超时")
            tt = sorted(tick_times)
            if tt:
                print(f"  tick 次数={len(tt)} 平均={sum(tt)/len(tt):.2f}ms "
                      f"P95={tt[int(len(tt)*0.95)-1]:.2f}ms 最大={tt[-1]:.2f}ms")
            print(f"  结果 ok={sess.ok} {sess.result}")
            if not sess.ok:
                break
    finally:
        try:
            sensor.stop()
        except Exception:
            pass
        rl.close(); drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
