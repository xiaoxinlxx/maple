"""test_recover_live.py - 真机验收：故意跳下平台，看是否能自动爬回原平台

流程：
  1. 后台启动 `run_grind.py`（会自行锁定 home_pid）；
  2. 等 8s 让巡逻平台锁定；
  3. 主动向下/向边缘走 + 下跳，把角色推下平台；
  4. 观察日志里是否出现 `[recover] 平台 #X ≠ #home → PathFSM 回位` 以及最终是否回到 home 平台。

用法：python tools/test_recover_live.py --seconds 70
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.world_reader import WorldReader
from src.vision.capture import ScreenCapture
from src.engine.rope_climber import RopeClimber
from src.vision.player_dot import find_player_dot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=70)
    ap.add_argument("--wait-lock", type=float, default=8.0)
    args = ap.parse_args()

    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    log_path = os.path.join(ROOT, "logs", time.strftime("recover_live_%Y%m%d_%H%M%S.log"))
    print(f"[1/4] 启动 run_grind 后台（{args.seconds}s），日志 {os.path.basename(log_path)}")
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen([py, os.path.join(ROOT, "tools", "run_grind.py"),
                             "--seconds", str(args.seconds), "--input-driver", "interception"],
                            stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
    reader = WzMapReader(os.path.join(cfg["client_root"], "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(reader.load_map(104040000),
                                                    merge_short_platforms=True)
    mmloc = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)), min_score=0.55)
    mmloc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    tracker = MinimapTracker()
    wr = WorldReader(mmloc, tracker, log=lambda *a, **k: None)
    rc = RopeClimber.__new__(RopeClimber); rc.graph = graph; rc.feet_offset_world = 38.0

    def world():
        return wr.read(cap.capture_frame())

    def pid():
        w = world()
        return None if w is None else rc.platform_of(w)

    try:
        # 等日志里出现"[recover] 巡逻平台锁定 = #X"，确认 home 已经锁到当前平台再动手
        home = None
        t_lock = time.time()
        while time.time() - t_lock < 20:
            try:
                txt = open(log_path, encoding="utf-8", errors="replace").read()
            except Exception:
                txt = ""
            hit = re.findall(r"巡逻平台锁定 = #(\d+)", txt)
            if hit:
                home = int(hit[-1])
                break
            time.sleep(0.4)
        p0 = pid()
        print(f"[2/4] 日志锁定 home=#{home}；当前平台 = #{p0}；开始把角色推下平台")
        if home is not None and p0 is not None and home != p0:
            print(f"    注意：home(#{home}) 与当前平台(#{p0}) 不一致，先等 2s 让状态稳定")
            time.sleep(2.0)
            p0 = pid()
        # 往一侧走并下跳，强行离开当前平台
        for _ in range(3):
            drv.key_down("down"); time.sleep(0.05)
            drv.key_down("right"); time.sleep(1.2)
            drv.key_down("space"); time.sleep(0.09); drv.key_up("space")
            time.sleep(0.35)
            drv.key_up("right"); drv.key_up("down"); time.sleep(0.4)
            p = pid()
            print(f"    尝试下跳 → 当前平台 #{p}")
            if p is not None and p0 is not None and p != p0:
                break
            drv.key_down("left"); time.sleep(1.0); drv.key_up("left"); time.sleep(0.3)

        print("[3/4] 观察 25s，看是否自动回位")
        t0 = time.time()
        seen = []
        while time.time() - t0 < 25:
            cur = pid()
            seen.append(cur)
            time.sleep(0.5)
        print(f"    平台轨迹: {seen}")

        print("[4/4] 等待 run_grind 结束并统计日志")
        try:
            proc.wait(timeout=max(5, args.seconds))
        except subprocess.TimeoutExpired:
            proc.kill()
        fh.close()
        text = open(log_path, encoding="utf-8", errors="replace").read()
        recover_lines = [l for l in text.splitlines() if "[recover]" in l or "Recover" in l]
        lock = [l for l in text.splitlines() if "巡逻平台锁定" in l]
        print("\n--- 结果 ---")
        for l in lock[:3]:
            print("  ", l.strip())
        for l in recover_lines[:8]:
            print("  ", l.strip())
        final = [l for l in text.splitlines() if "[结束]" in l]
        for l in final:
            print("  ", l.strip())
        ok = bool(recover_lines) and any("回位" in l or "PathFSM" in l for l in recover_lines)
        print("\n判定:", "通过（检测到掉层并触发回位）" if ok else "未观察到回位（需人工复核）")
    finally:
        drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
