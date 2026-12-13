"""test_c351_head_roi.py —— C-351：短循环切片 + 头顶安全 ROI 匹配

基准（235 灰"雪地"背景、头顶 ROI、已导出的真实模板）：
  · `connect_ladder_0_0`（48×23）：长条匹配 0.00 → **短切片 0.795**，ΔX 误差 ≤1px
  · `connect_rope_1_0`（16×180）：短切片 0.638，ΔX 误差 ≤2px
  · `connect_rope_0_2`（10×33，细绳）：短切片 0.482 → 按设计走**降级兜底**（<0.65）
单次耗时 0.3~0.5ms（首帧含缓存 2.1ms），满足 <2ms 预算。

运行：`.venv\\Scripts\\python.exe tests/test_c351_head_roi.py`
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

PASS = 0
FAIL = 0
IMGS = os.path.join(ROOT, "assets", "templates", "ropes", "imgs")


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


def _load(name):
    from src.vision.masked_template import load_template_png
    p = os.path.join(IMGS, name + ".png")
    if not os.path.exists(p):
        return None
    return load_template_png(p, is_ladder="ladder" in name)


def _scene(bg, tpl, feet=(700, 600), dx=0):
    f = np.full((768, 1366, 3), bg, np.uint8)
    th, tw = tpl.image.shape[:2]
    x = int(feet[0] + dx - tw // 2)
    y = int(feet[1] - 110)
    a = (tpl.alpha.astype(np.float32) / 255.0)[:, :, None]
    roi = f[y:y + th, x:x + tw].astype(np.float32)
    f[y:y + th, x:x + tw] = (tpl.image.astype(np.float32) * a + roi * (1 - a)).astype(np.uint8)
    return f


def group_a():
    print("\n--- A. 短切片工具 ---")
    from src.vision.masked_template import (SHORT_SLICE_H, head_safe_roi,
                                            make_short_templates, short_slice_bgra)
    check("A1 切片高度区间 32~48", SHORT_SLICE_H == (32, 48), str(SHORT_SLICE_H))
    t = _load("connect_rope_1_0")
    if t is None:
        print("  （模板未导出，跳过 A2~A4）")
        return
    seg = make_short_templates([t])[0]
    check("A2 180px 长条 → 短切片 32~48px",
          32 <= seg.image.shape[0] <= 48, f"h={seg.image.shape[0]}")
    check("A3 短切片保留 RGBA（Alpha 0/255 二值）",
          int((seg.alpha > 128).sum()) > 0
          and set(np.unique(seg.alpha[seg.alpha > 0])).issubset({255}),
          f"alpha_vals={sorted(set(np.unique(seg.alpha)))[:4]}")
    check("A4 记录水平中轴 anchor_x", getattr(seg, "anchor_x", None) == seg.image.shape[1] // 2,
          f"anchor_x={getattr(seg, 'anchor_x', None)}")

    x0, x1, y0, y1 = head_safe_roi(700, 600, (768, 1366))
    check("A5 头顶 ROI = [feet_x±50] × [feet_y-120, feet_y-50]",
          (x0, x1, y0, y1) == (650, 750, 480, 550), f"{(x0, x1, y0, y1)}")


def group_b():
    print("\n--- B. 雪地背景基准（长条 vs 短切片）---")
    from src.vision.masked_template import match_best, match_head_roi
    t = _load("connect_ladder_0_0")
    if t is None:
        print("  （connect_ladder_0_0 未导出，跳过 B 组）")
        return
    f = _scene(235, t)
    long_hit = match_best(f, [t], expect_x=700, threshold=0.0)
    long_score = 0.0 if long_hit is None else long_hit[0]
    sh = match_head_roi(f, [t], (700, 600), expected_x=700, threshold=0.0)
    check("B1 短切片得分显著高于长条", sh is not None and sh[0] > long_score + 0.2,
          f"长条={long_score:.3f} 短切片={None if sh is None else round(sh[0], 3)}")
    check("B2 短切片得分 ≥0.75（目标 0.80）", sh is not None and sh[0] >= 0.75,
          f"{None if sh is None else round(sh[0], 3)}")

    for dx in (0, 6, -8):
        f2 = _scene(235, t, dx=dx)
        hit = match_head_roi(f2, [t], (700, 600), expected_x=700, threshold=0.0)
        err = abs(hit[2] - dx) if hit else 999
        check(f"B3 ΔX 误差 ≤2px（真实偏移 {dx:+d}）", hit is not None and err <= 2.0,
              f"ΔX={None if hit is None else round(hit[2], 1)} err={err:.1f}")

    # 耗时
    t0 = time.perf_counter()
    for _ in range(20):
        match_head_roi(f, [t], (700, 600), expected_x=700, threshold=0.0)
    cost = (time.perf_counter() - t0) * 1000.0 / 20.0
    check("B4 单次耗时 <2ms", cost < 2.0, f"{cost:.2f}ms")

    # 深色背景同样可命中
    f3 = _scene(28, t)
    hit3 = match_head_roi(f3, [t], (700, 600), expected_x=700, threshold=0.0)
    check("B5 深色背景同样命中", hit3 is not None and hit3[0] >= 0.60,
          f"{None if hit3 is None else round(hit3[0], 3)}")


def group_c():
    print("\n--- C. 低分降级语义（细绳 <0.65 应回退）---")
    from src.vision.masked_template import HEAD_SCORE_HIGH, HEAD_SCORE_LOW, match_head_roi
    check("C1 阈值常量 0.70 / 0.65", (HEAD_SCORE_HIGH, HEAD_SCORE_LOW) == (0.70, 0.65),
          f"{HEAD_SCORE_HIGH}/{HEAD_SCORE_LOW}")
    t = _load("connect_rope_0_2")
    if t is None:
        print("  （connect_rope_0_2 未导出，跳过 C2~C3）")
        return
    f = _scene(235, t)
    hit = match_head_roi(f, [t], (700, 600), expected_x=700, threshold=0.0)
    score = 0.0 if hit is None else hit[0]
    check("C2 细绳得分低于降级阈值 → 应走兜底", score < HEAD_SCORE_LOW, f"score={score:.3f}")
    check("C3 即使低分也给出 ΔX（兜底仍可用）",
          hit is not None and abs(hit[2]) <= 3.0, f"ΔX={None if hit is None else round(hit[2], 1)}")


def group_d():
    print("\n--- D. 非阻塞约束（源码级）---")
    src = open(os.path.join(ROOT, "src", "vision", "masked_template.py"), encoding="utf-8").read()
    tail = src.split("def match_head_roi(")[1]
    check("D1 头顶 ROI 匹配内无 time.sleep / while 轮询",
          "time.sleep" not in tail and "while " not in tail)
    csrc = open(os.path.join(ROOT, "src", "engine", "climb_fsm.py"), encoding="utf-8").read()
    check("D2 ClimbSession 仍是时间戳驱动（无 sleep 微调循环）",
          "time.sleep" not in csrc)


def main():
    print("=" * 74)
    print("C-351 短循环切片 + 头顶安全 ROI")
    print("=" * 74)
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
