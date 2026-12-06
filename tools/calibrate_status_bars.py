"""血/蓝条 ROI 标定：从一张实机截图里自动找出 HP（红）与 MP（蓝）条矩形。

为什么需要：`src/vision/status_bars.py` 的默认矩形是**测试客户端 1366×768** 的几何，
换到怀旧服后读出来是恒定伪值（D-140 因此挂起自动喝药）。ROI 必须按实际画面重标。

用法：
    # 1) 先拿一张实机截图（游戏在跑时，控制机侧抓一帧 PNG）
    # 2) 标定，只打印不改配置
    python tools/calibrate_status_bars.py --frame logs/shot.png
    # 3) 确认数值合理后写回 config.json
    python tools/calibrate_status_bars.py --frame logs/shot.png --write
    # 4) 没有截图时，用合成条自检算法本身
    python tools/calibrate_status_bars.py --selftest

输出的矩形与 `BarsConfig` 完全一致：`[x, y, w, h]`（像素，客户端内坐标）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

cv2.setNumThreads(1)          # SKILL.md Step 1：视觉入口单线程

HP_RANGES = (((0, 120, 100), (12, 255, 255)), ((168, 120, 100), (180, 255, 255)))
MP_RANGES = (((98, 120, 100), (138, 255, 255)),)
# 宽松掩码：用来找"空轨道"（实机里空槽是**同色系的暗红/暗蓝**，不是纯灰）。
# 若只按严格掩码，量到的是"已填充段"，不是整条轨道 —— 换图后比例会系统性偏高。
HP_LOOSE = (((0, 60, 35), (14, 255, 255)), ((166, 60, 35), (180, 255, 255)))
MP_LOOSE = (((95, 60, 35), (140, 255, 255)),)


def _mask(hsv: np.ndarray, ranges) -> np.ndarray:
    out = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        out = m if out is None else cv2.bitwise_or(out, m)
    return out if out is not None else np.zeros(hsv.shape[:2], np.uint8)


def _best_bar(mask: np.ndarray, min_w: int = 40, min_h: int = 8,
              max_h: int = 26) -> list:
    """列出所有"像条"的填充段（横向长条、高度在 8~26 之间），按 x 升序。"""
    kernel = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w < min_w or not (min_h <= h <= max_h):
            continue
        if w / float(max(1, h)) < 3.0:          # 血/蓝条必然横向长条
            continue
        out.append((x, y, w, h, area))
    return sorted(out)


def _extend_to_track(frame: np.ndarray, filled: tuple) -> tuple:
    """把"填充段"向左右扩到整条轨道。

    判据（实测怀旧服 1366×768）：轨道空槽是**亮灰**（三通道都 >80），
    填充是饱和红/蓝，两侧之外是 HUD 深色底。所以"列属于条" =
    该列在条带内 >=70% 的像素既非深底也不透明。
    """
    x, y, w, h = filled[:4]
    y0, y1 = max(0, y), min(frame.shape[0], y + h)
    band = frame[y0:y1]
    bright = (band.min(axis=2) > 70)            # 三通道都不暗 = 轨道/填充
    col_ok = bright.mean(axis=0) >= 0.70
    left = x
    while left - 1 >= 0 and col_ok[left - 1]:
        left -= 1
    right = x + w - 1
    while right + 1 < col_ok.shape[0] and col_ok[right + 1]:
        right += 1
    return (left, y, right - left + 1, h)


def detect_bars(frame: np.ndarray, bottom_ratio: float = 0.80) -> dict:
    """在底部带里找 HP/MP 条；返回 {hp_rect, mp_rect}（找不到的为 None）。

    步骤：严格色掩码找**填充段** → 找一对「同一行带、MP 在 HP 右侧、间隔 40~200px」
    的红/蓝组合（避免把底部装饰红条当成血条）→ 各自扩到整条轨道。
    只看填充段会把"当前血量比例"当成 100%，所以必须先扩轨道。
    """
    h = frame.shape[0]
    y0 = int(h * bottom_ratio)
    band = frame[y0:, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hp_runs = _best_bar(_mask(hsv, HP_RANGES), max_h=20)
    mp_runs = _best_bar(_mask(hsv, MP_RANGES), max_h=20)
    out = {"hp_rect": None, "mp_rect": None, "hp_filled": None, "mp_filled": None,
           "warnings": []}

    best = None
    for hp in hp_runs:
        for mp in mp_runs:
            if abs(hp[1] - mp[1]) > 4:
                continue
            gap = mp[0] - (hp[0] + hp[2])
            if not (40 <= gap <= 200) or mp[0] <= hp[0]:
                continue
            if abs(hp[3] - mp[3]) > 3:
                continue
            score = hp[4] + mp[4] - abs(gap - 90) * 4      # 面积越大越好，间隔越接近 90 越好
            if best is None or score > best[0]:
                best = (score, hp, mp)
    if best is not None:
        hp_fill, mp_fill = best[1], best[2]
    else:
        hp_fill = hp_runs[0] if hp_runs else None
        mp_fill = mp_runs[0] if mp_runs else None
        if hp_fill is not None or mp_fill is not None:
            out["warnings"].append("没找到同一行带的红/蓝配对，单条结果需人工确认")

    for key, fill in (("hp", hp_fill), ("mp", mp_fill)):
        if fill is None:
            out["warnings"].append(f"{key} 未找到填充段")
            continue
        track = _extend_to_track(band, fill)
        out[key + "_filled"] = [fill[0], fill[1] + y0, fill[2], fill[3]]
        out[key + "_rect"] = [track[0], track[1] + y0, track[2], track[3]]
        if track[2] < fill[2] * 1.05:
            out["warnings"].append(f"{key} 轨道与填充段同宽（{track[2]}px），"
                                   f"可能截图时这条正好满/空，轨道右边界需人工确认")
    return out


def _load(path: str) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _draw_synthetic(size, hp_rect, mp_rect, hp_fill=0.72, mp_fill=0.45):
    """造一张带已知血/蓝条的帧（含**亮灰空轨道**，贴近实机形态），用于验证检测算法本身。"""
    w, h = size
    frame = np.full((h, w, 3), 40, np.uint8)
    for rect, fill, fill_bgr in ((hp_rect, hp_fill, (40, 40, 220)),      # 亮红填充
                                 (mp_rect, mp_fill, (220, 120, 30))):    # 亮蓝填充
        x, y, bw, bh = rect
        cv2.rectangle(frame, (x - 2, y - 2), (x + bw + 2, y + bh + 2), (12, 12, 12), -1)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (150, 150, 150), -1)   # 空轨道=亮灰
        cv2.rectangle(frame, (x, y), (x + int(bw * fill), y + bh), fill_bgr, -1)
    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description="血/蓝条 ROI 标定（HP 红 / MP 蓝）")
    ap.add_argument("--frame", default="", help="实机截图路径（PNG/JPG）")
    ap.add_argument("--bottom-ratio", type=float, default=0.80, help="只搜底部多少比例（默认 0.80）")
    ap.add_argument("--write", action="store_true", help="确认无误后写回 config.json 的 status_bars")
    ap.add_argument("--selftest", action="store_true", help="合成条自检（不需要截图）")
    args = ap.parse_args()

    if args.selftest:
        size = (1366, 768)
        known = {"hp_rect": [300, 700, 180, 14], "mp_rect": [520, 700, 180, 14]}
        frame = _draw_synthetic(size, known["hp_rect"], known["mp_rect"])
        got = detect_bars(frame, 0.80)
        ok = True
        for key in ("hp_rect", "mp_rect"):
            g, k = got[key], known[key]
            same = g is not None and all(abs(a - b) <= 2 for a, b in zip(g[:2], k[:2])) \
                and abs(g[2] - k[2]) <= 4 and abs(g[3] - k[3]) <= 2
            print(f"[自检] {key}: 期望 {k} → 实测 {g}  {'OK' if same else '不一致'}")
            ok = ok and same
        from src.vision.status_bars import BarsConfig, read_bars
        hp, mp = read_bars(frame, BarsConfig(hp_rect=tuple(known["hp_rect"]),
                                             mp_rect=tuple(known["mp_rect"])))
        print(f"[自检] read_bars 复算: hp={hp:.3f}（画的是 0.72） mp={mp:.3f}（画的是 0.45）")
        ok = ok and hp is not None and abs(hp - 0.72) < 0.05 and mp is not None and abs(mp - 0.45) < 0.05
        print("结论:", "算法自检通过" if ok else "算法自检失败")
        return 0 if ok else 1

    if not args.frame:
        print("[失败] 需要 --frame <截图> 或 --selftest")
        return 2
    frame = _load(args.frame)
    if frame is None:
        print(f"[失败] 读不到截图：{args.frame}")
        return 2
    print(f"[输入] {args.frame}  {frame.shape[1]}x{frame.shape[0]}")
    got = detect_bars(frame, args.bottom_ratio)
    print(f"[检测] hp_rect={got['hp_rect']}  mp_rect={got['mp_rect']}")
    if not got["hp_rect"] or not got["mp_rect"]:
        print("[警告] 有一条没找到：可能是画面里血/蓝条被遮挡、颜色预设不符，"
              "或客户端分辨率变了。先用 --bottom-ratio 放宽重试。")
    if not args.write:
        print("\n[只读] 确认数值合理后加 --write 写回 config.json")
        return 0 if (got["hp_rect"] and got["mp_rect"]) else 1

    from src.vision.status_bars import BarsConfig
    path = os.path.join(ROOT, "config.json")
    with open(path, encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    base = BarsConfig.from_dict(cfg.get("status_bars"))
    bars = {
        "hp_rect": got["hp_rect"] or list(base.hp_rect),
        "mp_rect": got["mp_rect"] or list(base.mp_rect),
        "fill_threshold": base.fill_threshold,
        "calibrated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "calibrated_from": os.path.basename(args.frame),
    }
    cfg["status_bars"] = bars
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    print(f"[写入] config.json status_bars = {bars}")
    print("[提醒] 自动喝药仍受 grind.potions.enabled 控制，标定完记得把它设回 true 再验证一次。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
