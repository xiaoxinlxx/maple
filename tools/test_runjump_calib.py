"""test_runjump_calib.py - 跑跳上绳的小样本标定

每次试验：
  1. 退到绳前 `--back` 像素（默认 160）处站定；
  2. 朝绳持续跑，按"观测延迟补偿后的预测落点"决定何时起跳
     （eff_x = x + v*0.115；pred = eff_x + v*(0.02 + capture_sec)）；
  3. 记录 (起跳时测量x, 速度, 预测落点, 到绳误差, capture_sec, 是否抓到)；
  4. 若抓到，跳下来复位，继续下一次。

跑完输出成功率与"误差 vs 结果"的分布，用来决定 gate / capture_sec 是否需要整体偏移。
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

from collections import deque

from src.core.window import WindowManager
from src.core.interception_driver import InterceptionDriver
from src.vision.capture import ScreenCapture
from src.vision.hero_locator import HeroLocator
from src.engine.rope_climber import RopeClimber


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--back", type=float, default=160.0)
    ap.add_argument("--gate", type=float, default=10.0)
    ap.add_argument("--obs-lag", type=float, default=0.115)
    args = ap.parse_args()

    wm = WindowManager(); hwnd = wm.find_game_window()
    drv = InterceptionDriver(hwnd, window_mgr=wm); drv.ensure_focus(True)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=60)
    loc = HeroLocator(os.path.join(ROOT, "assets", "templates"))
    rc = RopeClimber(drv, cap, loc, jump_key="space")

    results = []
    try:
        rc.down_jump("right"); time.sleep(0.5)
        for trial in range(1, args.trials + 1):
            _f, anchor, rope = rc._frame_anchor_rope()
            if anchor is None or rope is None:
                print(f"[{trial}] 找不到绳/角色，跳过")
                continue
            sign = 1.0 if rope.x >= anchor[0] else -1.0
            direction = "right" if sign > 0 else "left"
            back_dir = "left" if direction == "right" else "right"

            # 退到绳前 back 像素
            t0 = time.time()
            while time.time() - t0 < 6:
                _f, a, r = rc._frame_anchor_rope()
                if a is None or r is None:
                    time.sleep(0.05); continue
                # 期望站在 rope.x - sign*back
                want = r.x - sign * args.back
                d = want - a[0]
                if abs(d) <= 10:
                    break
                need = "right" if d > 0 else "left"
                drv.key_down(need); time.sleep(max(0.15, min(0.5, abs(d) / 130.0)))
                drv.key_up(need); time.sleep(0.10)

            # 起跑 + 实时门控起跳
            hist = deque()
            drv.key_down(direction)
            committed = False
            gate_info = None
            y_before = None
            t0 = time.time()
            try:
                while time.time() - t0 < 8.0:
                    _f, a, r = rc._frame_anchor_rope()
                    now = time.time()
                    if a is None or r is None:
                        time.sleep(0.03); continue
                    hist.append((now, a[0], a[1]))
                    while len(hist) > 1 and now - hist[0][0] > 0.3:
                        hist.popleft()
                    v = 0.0
                    if len(hist) >= 2 and now - hist[0][0] >= 0.12:
                        v = (a[0] - hist[0][1]) / (now - hist[0][0])
                    v = max(-260.0, min(260.0, v))
                    rise = a[1] - r.bottom_y
                    cap_sec = rc._capture_sec(rise)
                    eff_x = a[0] + sign * abs(v) * args.obs_lag if v * sign > 0 else a[0]
                    pred = eff_x + sign * max(abs(v), 1.0) * (0.02 + cap_sec)
                    err = r.x - pred
                    remaining_now = (r.x - eff_x) * sign
                    if abs(err) <= args.gate and remaining_now > -20 and (v * sign) > 80:
                        committed = True
                        y_before = a[1]
                        gate_info = (round(a[0], 1), round(v, 1), round(pred, 1),
                                     round(err, 1), round(cap_sec, 3))
                        drv.key_down("up"); time.sleep(0.02)
                        drv.press_key("space", 80)
                        time.sleep(cap_sec + 0.22)
                        drv.key_up("up")
                        time.sleep(0.3)
                        break
                    time.sleep(0.02)
            finally:
                drv.key_up(direction)

            after = rc.anchor()
            ok = bool(committed and after and y_before and (y_before - after[1]) > 40)
            results.append(dict(trial=trial, committed=committed, ok=ok, gate=gate_info,
                                y0=y_before, y1=(after[1] if after else None)))
            print(f"[{trial}] 起跳门={gate_info} → {'抓到' if ok else '未抓到'}（y {y_before}→{after[1] if after else None}）")
            if ok:
                rc.climb(0.8)
                rc.down_jump("right"); time.sleep(0.6)
            else:
                time.sleep(0.4)

        ok_n = sum(1 for r in results if r["ok"])
        print(f"\n成功 {ok_n}/{len(results)}")
        errs = [r["gate"][3] for r in results if r["gate"]]
        if errs:
            print(f"起跳误差 err 均值={statistics.mean(errs):+.1f} 标准差={statistics.pstdev(errs):.1f}")
        ok_errs = [r["gate"][3] for r in results if r["ok"] and r["gate"]]
        bad_errs = [r["gate"][3] for r in results if not r["ok"] and r["gate"]]
        if ok_errs:
            print(f"成功样本 err: {ok_errs}")
        if bad_errs:
            print(f"失败样本 err: {bad_errs}")
        out = os.path.join(ROOT, "logs", "runjump_calib.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("样本已存:", out)
    finally:
        drv.release_all_keys(); cap.release(); drv.close()


if __name__ == "__main__":
    main()
