"""人物铭牌匹配的"移动退化"探针（只读，不按键）。

背景：真机 62s 采样里 10% 的帧 `anchor_score` 掉到 0.65~0.73、`anchor_x` 在
60~80px 内漂，而小地图链路 `score` 恒 1.0。模板 `player_nametag.png` 是
69×16 的「浙CB88888」，**背景是深绿草地噪点、文字只占三成像素** —— 角色或
相机一动，背景错位就把 TM_CCOEFF_NORMED 拉下来。

本脚本按主链路同样的 `PlayerLocator.find()` 跑一遍，同时在同一位姿上比较四种
匹配策略的峰值分数，用真实画面决定要不要换匹配方式：

  gray   现行：灰度 TM_CCOEFF_NORMED
  bin    亮文字二值化（>150）后 TM_CCOEFF_NORMED
  edge   Sobel 幅值图 TM_CCOEFF_NORMED
  mask   只对文字像素做 TM_SQDIFF（OpenCV 的 mask 只在 SQDIFF/CCORR 生效）

输出 CSV（每帧一行）+ 可选 JPEG 存盘，最后打印各策略在"移动帧 / 静止帧"上的
分数分位，直接看谁更抗背景变化。

用法：
    python tools/probe_nametag_motion.py --seconds 25 --hz 20
    python tools/probe_nametag_motion.py --seconds 25 --save-jpeg 8
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import os
import sys
import time

import cv2
import numpy as np


def _dump(path: str, img, quality: int = 88) -> bool:
    """中文路径安全写盘：cv2.imwrite 在部分 MinGW/OpenCV 组合下会静默失败。"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    buf.tofile(path)
    return True

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.window import WindowManager                 # noqa: E402
from src.vision.capture import ScreenCapture             # noqa: E402
from src.vision.player_locator import PlayerLocator      # noqa: E402


def load_cfg() -> dict:
    import json
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as f:
        return json.load(f)


# ---------------- 四种预处理 ----------------
BIN_THR = 150


def prep_gray(g: np.ndarray) -> np.ndarray:
    return g


def prep_bin(g: np.ndarray) -> np.ndarray:
    return cv2.threshold(g, BIN_THR, 255, cv2.THRESH_BINARY)[1]


def prep_edge(g: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)
    mag = cv2.convertScaleAbs(cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5,
                                              cv2.convertScaleAbs(gy), 0.5, 0))
    return mag


def mask_of(tpl: np.ndarray) -> np.ndarray:
    """文字像素掩码：模板里比"局部暗背景"亮很多的像素。"""
    m = (tpl >= BIN_THR).astype(np.uint8) * 255
    if int((m > 0).sum()) < 20:          # 兜底：整体偏暗的模板别把 mask 弄空
        m = (tpl >= int(np.percentile(tpl, 75))).astype(np.uint8) * 255
    return m


def score_at(gray: np.ndarray, tpl: np.ndarray, cx: float, cy: float,
             win: int = 70) -> dict:
    """以 (cx, cy) 为中心裁 win 窗口，分别用四种策略取峰值分数。"""
    th, tw = tpl.shape[:2]
    x1 = max(0, int(cx - win)); y1 = max(0, int(cy - win))
    x2 = min(gray.shape[1], int(cx + win)); y2 = min(gray.shape[0], int(cy + win))
    sub = gray[y1:y2, x1:x2]
    if sub.shape[0] < th or sub.shape[1] < tw:
        return {}
    out = {}
    for name, fn in (("gray", prep_gray), ("bin", prep_bin), ("edge", prep_edge)):
        s, t = fn(sub), fn(tpl)
        try:
            _, sc, _, _ = cv2.minMaxLoc(cv2.matchTemplate(s, t, cv2.TM_CCOEFF_NORMED))
            out[name] = float(sc)
        except cv2.error:
            out[name] = float("nan")
    # masked SQDIFF：只算文字像素，再折算成 0~1（1=完美）
    m = mask_of(tpl)
    try:
        r = cv2.matchTemplate(sub, tpl, cv2.TM_SQDIFF, mask=m)
        mn = float(r.min())
        area = float((m > 0).sum()) or 1.0
        out["mask"] = float(max(0.0, 1.0 - (mn / (255.0 * 255.0 * area)) ** 0.5))
    except cv2.error:
        out["mask"] = float("nan")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--hwnd", type=int, default=4524322)
    ap.add_argument("--process", default="BeiDou.exe")
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "nametag_motion.csv"))
    ap.add_argument("--save-jpeg", type=int, default=0,
                    help="每隔 N 帧存一张 JPEG（0=不存）")
    args = ap.parse_args()

    cfg = load_cfg()
    tpl_dir = os.path.join(ROOT, "assets", "templates")
    pl = PlayerLocator(tpl_dir,
                       hat_to_feet=float(cfg.get("player_hat_to_feet", 38) or 38),
                       exclusion_regions=cfg.get("recognition_exclusion_regions"),
                       regions_base_size=cfg.get("recognition_exclusion_base_size"))
    if not pl.available:
        print("模板不可用：", tpl_dir)
        return 2
    _n, full_tpl, dx, dy = pl._find_part("full")
    tpl = cv2.cvtColor(full_tpl, cv2.COLOR_BGR2GRAY) if full_tpl.ndim == 3 else full_tpl
    print("模板 full:", tpl.shape, "dx=%.1f dy=%.1f" % (dx, dy))

    wm = WindowManager(target_process_name=args.process)
    wm.hwnd = int(args.hwnd)
    pid = ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(int(args.hwnd), ctypes.byref(pid))
    wm.pid = int(pid.value)
    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True,
                        max_fps=max(10.0, args.hz * 2.0))

    rows = []
    prev_gray = None
    prev = None
    low_dumps = 0
    t0 = time.perf_counter()
    nxt = t0
    i = 0
    jpeg_dir = os.path.join(ROOT, "logs", "nametag_motion")
    if args.save_jpeg:
        os.makedirs(jpeg_dir, exist_ok=True)
    print("采集中 %.0fs @ %.0fHz … 请来回走动（含停顿）" % (args.seconds, args.hz))
    while True:
        now = time.perf_counter()
        if now - t0 >= args.seconds:
            break
        if now < nxt:
            time.sleep(max(0.0, min(0.005, nxt - now)))
            continue
        nxt += 1.0 / max(1.0, args.hz)
        frame = cap.capture_frame()
        if frame is None:
            continue
        i += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ar = pl.find(frame, prev=prev)
        # 画面差分：整帧灰度绝对差均值（判断相机/角色是否在动）
        diff = 0.0
        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean())
        prev_gray = gray
        row = {"i": i, "t": time.perf_counter() - t0, "diff": round(diff, 3),
               "ok": int(bool(ar.matched)), "src": ar.source,
               "ax": ar.anchor[0] if ar.anchor else -1,
               "ay": ar.anchor[1] if ar.anchor else -1,
               "score": float(ar.score)}
        if ar.matched and ar.anchor:
            # 用"铭牌左上角"作为窗口中心（anchor 是脚底，偏移 -dy）
            cxc = float(ar.anchor[0]) - dx - tpl.shape[1] / 2.0
            cyc = float(ar.anchor[1]) - dy - tpl.shape[0] / 2.0
            row.update(score_at(gray, tpl, cxc, cyc))
            prev = ar.anchor
            if args.save_jpeg and i % args.save_jpeg == 0:
                _dump(os.path.join(jpeg_dir, "f%04d.jpg" % i), frame, 82)
            # 掉分帧一定存图：这是判断"背景失配 vs 遮挡 vs 别的东西"的唯一现场证据
            if args.save_jpeg and row["score"] < 0.80 and low_dumps < 30:
                low_dumps += 1
                _dump(os.path.join(jpeg_dir, "low_%04d_s%.2f.jpg" % (i, row["score"])),
                      frame, 88)
        rows.append(row)

    keys = ["i", "t", "diff", "ok", "src", "ax", "ay", "score",
            "gray", "bin", "edge", "mask"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("CSV →", args.out, " 帧数", len(rows))

    # ---- 汇总：按"锚点位移"分移动/静止两组，比分数分布 ----
    def pct(v, q):
        v = sorted(x for x in v if x == x)
        return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

    ds = sorted(r["diff"] for r in rows)
    thr = ds[int(0.6 * len(ds))] if ds else 0.0
    moving = [r for r in rows if r["diff"] > thr]
    still = [r for r in rows if r["diff"] <= thr]
    print("\n画面差分阈值 %.2f → 动 %d 帧 / 静 %d 帧" % (thr, len(moving), len(still)))
    print("掉分(<0.80)帧数: %d  最低: %.3f"
          % (sum(1 for r in rows if r.get("score", 1) < 0.80),
             min((r.get("score", 1) for r in rows), default=1)))
    print("%-6s %8s %8s %8s %8s" % ("策略", "移动p5", "移动中位", "静止中位", "整体p5"))
    for k in ("score", "gray", "bin", "edge", "mask"):
        mv = [r.get(k, float("nan")) for r in moving]
        st_ = [r.get(k, float("nan")) for r in still]
        al = [r.get(k, float("nan")) for r in rows]
        print("%-6s %8.3f %8.3f %8.3f %8.3f" % (
            k, pct(mv, 0.05), pct(mv, 0.5), pct(st_, 0.5), pct(al, 0.05)))
    print("\n判读：移动帧上谁的中位数/p5 掉得少，谁的抗背景变化能力就强。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
