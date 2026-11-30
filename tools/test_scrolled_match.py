"""test_scrolled_match.py - 小地图"滚动视口匹配"区分度离屏回归（无需游戏）

覆盖 C-166 / D-125 的第 2 部分：重复纹理导致全局匹配落回同一歧义点时，
`locate_scrolled()` 必须
  1. 在唯一纹理地图上正常命中，且 `margin`（区分度）明显 > 0.10；
  2. 在**周期纹理**地图上如实报告"歧义"（margin ≈ 0）；全局最佳可能落在
     任意一个拷贝上 —— 这正是冻结的根因；
  3. 传入 `hint_world_x` 后，能在 ±hint_px 内挑出真实位置（`hint_used=True`），
     把歧义峰甩开；
  4. `hint` 给了一个**完全离谱**的位置时自动回退全局最佳（不会定位不到）；
  5. 结果里带 `margin` / `hint_used` 字段，且世界坐标换算与 canvas 倍率一致。

合成图构造：canvas 300×114（宽一些才能容纳多个周期拷贝），观测框 116×130 →
缩放倍率 ≈1.14（与实机一致）；1 canvas px = 16 世界 px（D-082）。

用法：python tools/test_scrolled_match.py
"""
from __future__ import annotations

import base64
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.vision.minimap_locator import MinimapLocator  # noqa: E402

RESULTS = []
CW, CH = 300, 114
PX_PER_CANVAS = 16          # 1 canvas px = 16 世界 px（D-082）
BW, BH = 116, 130           # 实机小地图视口尺寸


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


class _Graph:
    nodes: dict = {}

    def __init__(self, canvas_gray):
        ok, buf = cv2.imencode(".png", canvas_gray)
        assert ok
        b64 = base64.b64encode(buf.tobytes()).decode()
        self.minimap_meta = {
            "canvas": "data:image/png;base64," + b64,
            "width": CW * PX_PER_CANVAS,
            "height": CH * PX_PER_CANVAS,
            "centerX": 0,
            "centerY": 0,
        }


def _make_case(canvas_gray, slide_x, dot=(58.0, 100.0)):
    """按 canvas 裁出一帧小地图观测（模拟滚动视口），返回 (frame, box, dot, 真实世界X)。"""
    sc = BH / float(CH)
    tw, th = int(round(CW * sc)), int(round(CH * sc))
    big = cv2.resize(canvas_gray, (tw, th), interpolation=cv2.INTER_LINEAR)
    obs = big[0:BH, slide_x:slide_x + BW]
    frame = np.zeros((BH, BW, 3), np.uint8)
    frame[:, :, 0] = obs
    frame[:, :, 1] = obs
    frame[:, :, 2] = obs
    wx = ((slide_x + dot[0]) / sc) * PX_PER_CANVAS
    return frame, (0, 0, BW, BH), dot, wx


def _periodic_canvas(period=60):
    c = np.zeros((CH, CW), np.uint8)
    for x in range(CW):
        c[:, x] = 210 if (x // (period // 2)) % 2 == 0 else 45
    return c


def _unique_canvas():
    rng = np.random.default_rng(11)
    n = rng.integers(40, 220, size=(CH, CW), dtype=np.uint8)
    c = cv2.GaussianBlur(n, (7, 7), 0)
    # 加两条水平台阶，模拟平台表面（梯度特征有东西可匹配）
    c[60:62, :] = 240
    c[96:98, :] = 250
    return c


def main():
    print("\n[1] 唯一纹理：正常命中 + 区分度 margin 明显")
    c1 = _unique_canvas()
    loc1 = MinimapLocator(_Graph(c1))
    frame, box, dot, wx_true = _make_case(c1, 30)
    r = loc1.locate_scrolled(frame, box, dot, min_score=0.45)
    check("匹配成功", r is not None and r.matched, f"{None if r is None else round(r.score, 3)}")
    check(f"世界 X 误差 <25px（真值 {wx_true:.0f}）", r is not None
          and abs(r.world_x - wx_true) < 25, f"{None if r is None else round(r.world_x, 1)}")
    check("margin > 0.10（无歧义）", r is not None and r.margin > 0.10,
          f"{None if r is None else round(r.margin, 3)}")
    check("未使用 hint", r is not None and r.hint_used is False)

    print("\n[2] 周期纹理：全局匹配必然存在多个等价峰 → margin ≈ 0（如实暴露歧义）")
    c2 = _periodic_canvas(60)
    loc2 = MinimapLocator(_Graph(c2))
    frame2, box2, dot2, wx2 = _make_case(c2, 30)
    r2 = loc2.locate_scrolled(frame2, box2, dot2, min_score=0.45)
    check("仍能匹配（分数高）", r2 is not None and r2.matched
          and r2.score > 0.80, f"{None if r2 is None else round(r2.score, 3)}")
    check("margin < 0.10（歧义被识别出来）", r2 is not None and r2.margin < 0.10,
          f"{None if r2 is None else round(r2.margin, 3)}")

    print("\n[3] 周期纹理 + hint_world_x：从歧义拷贝里挑出真实位置")
    r3 = loc2.locate_scrolled(frame2, box2, dot2, min_score=0.45,
                              hint_world_x=wx2, hint_px=150.0)
    check("使用 hint", r3 is not None and r3.hint_used)
    check(f"世界 X 命中真值 ±40px（{wx2:.0f}）", r3 is not None
          and abs(r3.world_x - wx2) < 40, f"{None if r3 is None else round(r3.world_x, 1)}")
    # 换一个真实位置（另一处拷贝）验证 hint 真的在起作用
    frame3, box3, dot3, wx3 = _make_case(c2, 100)
    r3b = loc2.locate_scrolled(frame3, box3, dot3, min_score=0.45,
                               hint_world_x=wx3, hint_px=120.0)
    check("换位置后 hint 仍能锁定", r3b is not None and r3b.hint_used
          and abs(r3b.world_x - wx3) < 40,
          f"{None if r3b is None else round(r3b.world_x, 1)} vs {wx3:.0f}")

    print("\n[4] hint 离谱（±450 内没有任何候选）→ 回退全局最佳，不会定位不到")
    r4 = loc2.locate_scrolled(frame2, box2, dot2, min_score=0.45,
                              hint_world_x=wx2 + 3000.0, hint_px=100.0)
    check("仍然返回结果", r4 is not None)
    check("未强行使用离谱 hint", r4 is not None and r4.hint_used is False)
    check("结果仍是某个合理拷贝（与真值差为周期的整数倍）", r4 is not None
          and min(((r4.world_x - wx2) / (60 * PX_PER_CANVAS)) % 1.0,
                  1 - ((r4.world_x - wx2) / (60 * PX_PER_CANVAS)) % 1.0) < 0.08,
          f"{None if r4 is None else round(r4.world_x, 1)}")

    print("\n[5] 结果字段完整（margin / hint_used），倍率换算与世界坐标一致")
    check("LocateResult 带 margin", hasattr(r, "margin"))
    check("LocateResult 带 hint_used", hasattr(r, "hint_used"))
    # 同一帧、不同 dot → 世界 X 应平移相同像素数（1 obs px = 16/1.14 ≈ 14.03 世界 px）
    dot_b = (58.0 + 10.0, 100.0)
    rb = loc1.locate_scrolled(frame, box, dot_b, min_score=0.45)
    dx = (rb.world_x - r.world_x) if (rb is not None and r is not None) else 0.0
    check("黄点右移 10px → 世界 X 右移 ≈140（缩放后每 obs px ≈14 世界 px）",
          abs(dx - 140.0) < 20, f"{dx:.1f}")

    print("\n[6] offset/scale 回灌一致性 + 回灌后快路径能接着走")
    rec = loc1._canvas_to_world((r.offset[0] + dot[0]) / r.scale,
                                (r.offset[1] + dot[1]) / r.scale)
    check("offset/scale 换算回世界坐标一致",
          abs(rec[0] - r.world_x) < 1e-6 and abs(rec[1] - r.world_y) < 1e-6,
          f"({rec[0]:.1f},{rec[1]:.1f}) vs ({r.world_x:.1f},{r.world_y:.1f})")
    # 周期图上"带 hint 的正确结果"回灌后，快路径应能沿正确偏移继续，不再掉回歧义拷贝
    loc2._last_offset = (float(r3.offset[0]), float(r3.offset[1]))
    loc2._last_scale = float(r3.scale)
    loc2._last_scale_used = float(r3.scale)
    r6 = loc2.locate_from_dot(frame2, box2, dot2)
    check("回灌后 locate_from_dot 仍锁在真值 ±40px", r6 is not None
          and abs(r6.world_x - wx2) < 40,
          f"{None if r6 is None else round(r6.world_x, 1)} vs {wx2:.0f}")

    ok = all(cond for _, cond in RESULTS)
    print(f"\n共 {len(RESULTS)} 项，通过 {sum(1 for _, c in RESULTS if c)} 项")
    print("总判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
