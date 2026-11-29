"""monitor_run.py - 实跑监控：启动打怪脚本，采样 EXP/画面，跑完给出结论

用法：
  .venv\\Scripts\\python.exe tools\\monitor_run.py --seconds 45 [--input-driver interception]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture

EXP_ROI = (830, 735, 200, 30)   # x, y, w, h（1366x768 客户区）


def save(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def read_exp(ocr, frame):
    x, y, w, h = EXP_ROI
    roi = frame[y:y + h, x:x + w]
    big = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    try:
        res, _ = ocr(big)
    except Exception:
        return None
    text = " ".join(t[1] for t in (res or []) if t and t[1])
    nums = re.findall(r"[\d.]+", text)
    return text.strip(), nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--input-driver", default="interception")
    ap.add_argument("--interval", type=float, default=6.0)
    args = ap.parse_args()

    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()

    wm = WindowManager()
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
    out_dir = os.path.join(ROOT, "_probe", "monitor")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%H%M%S")

    frame0 = cap.capture_frame()
    save(os.path.join(out_dir, f"start_{stamp}.png"), frame0)
    exp0 = read_exp(ocr, frame0)
    print(f"[监控] 开始 EXP 读数: {exp0}")

    cmd = [sys.executable, os.path.join(ROOT, "tools", "run_grind.py"),
           "--seconds", str(int(args.seconds)), "--input-driver", args.input_driver]
    proc = subprocess.Popen(cmd, cwd=ROOT)
    t0 = time.time()
    samples = []
    while proc.poll() is None and time.time() - t0 < args.seconds + 20:
        time.sleep(args.interval)
        f = cap.capture_frame()
        if f is None:
            continue
        e = read_exp(ocr, f)
        samples.append((round(time.time() - t0, 1), e))
        print(f"  t={samples[-1][0]:>5}s EXP={e}")
        save(os.path.join(out_dir, f"t{int(samples[-1][0])}_{stamp}.png"), f)

    proc.wait(timeout=30)
    time.sleep(1.0)
    frame1 = cap.capture_frame()
    save(os.path.join(out_dir, f"end_{stamp}.png"), frame1)
    exp1 = read_exp(ocr, frame1)
    cap.release()

    print(f"[监控] 结束 EXP 读数: {exp1}")
    if exp0 and exp1 and exp0[1] and exp1[1]:
        try:
            v0 = float(exp0[1][0].replace(",", ""))
            v1 = float(exp1[1][0].replace(",", ""))
            print(f"[监控] EXP 数值 {v0} -> {v1}  变化 {v1 - v0:+.0f}")
        except Exception:
            print("[监控] EXP 数值解析失败，请人工看截图")
    print(f"[监控] 截图目录: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
