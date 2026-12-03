"""test_anchor_locate.py - 角色锚点"多峰值 + 防跳变"离屏回归（无需游戏）

覆盖 C-166 / D-125：
  A. `PlayerLocator._peaks()` 多峰值 + NMS 去重；
  B. `_pick_peak()` 在"分数够高"的一档里按离画面中心近择优（防误锁其他玩家）；
  C. `find(prev=None)` 端到端：同屏两个相同铭牌时选中间那个；`prefer_x` 可覆盖；
  D. `AnchorTracker`：连续 6 次 miss 清空锚点 / 低分大跳变要连续 2 帧一致 /
     高分大跳变直接采信 / 反复横跳最终强制接受。

全部用合成图与纯逻辑驱动，不 sleep、不连游戏。

用法：python tools/test_anchor_locate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.vision.player_locator import PlayerLocator, AnchorResult, AnchorTracker  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _bare_locator(tpl):
    """绕过模板文件加载，手工塞一块"铭牌"进去（只测匹配逻辑）。"""
    loc = PlayerLocator.__new__(PlayerLocator)
    loc.template_dir = ""
    loc.min_score = 0.55
    loc.prev_radius = 420
    loc.min_votes = 2
    loc.parts = [("full", tpl, 0.0, 0.0)]
    loc.nametag_size = (tpl.shape[1], tpl.shape[0])
    loc.feet_offset_y = 0
    loc.hat = None
    return loc


def _frame_with_tags(tpl, spots, size=(400, 1000)):
    """在噪点背景上贴若干块铭牌；返回 (帧, 期望锚点列表)。"""
    rng = np.random.default_rng(7)
    bg = 120.0 + rng.normal(0.0, 6.0, size=size)
    frame = np.clip(bg, 0, 255).astype(np.uint8)
    th, tw = tpl.shape[:2]
    exp = []
    for (y, x) in spots:
        frame[y:y + th, x:x + tw] = tpl
        exp.append((x + tw // 2, y))
    return frame, exp


def main():
    rng = np.random.default_rng(42)
    tpl = rng.integers(0, 256, size=(18, 64), dtype=np.uint8)

    print("\n[A] _peaks：两个分离的峰都被找出，NMS 抑制重复")
    res = np.zeros((120, 400), np.float32)
    res[20:30, 50:60] = 0.90      # 峰 1（中心 55,25）
    res[20:30, 52:62] = 0.88      # 紧邻峰 1 → 应被 NMS 抑制
    res[80:95, 300:315] = 0.86    # 峰 2（与最高分同档，必须保留）
    res[60:70, 200:210] = 0.70    # 远低于最高分 → 不进候选（keep_band 剪枝）
    peaks = PlayerLocator._peaks(res, 0.65, 24, 10)
    check("峰数量 = 2（紧邻那个被抑制）", len(peaks) == 2, f"{len(peaks)} 个")
    check("最高峰 ≈0.90", abs(peaks[0][0] - 0.90) < 1e-3, f"{peaks[0][0]:.3f}")
    check("第二峰 ≈0.86", len(peaks) > 1 and abs(peaks[1][0] - 0.86) < 1e-3)
    check("低于最高分 0.12 以上的峰被剪枝",
          all(p[0] >= 0.90 - 0.12 for p in peaks), f"{[round(p[0], 2) for p in peaks]}")
    check("第二峰位置在 (300~314, 80~94)",
          len(peaks) > 1 and 300 <= peaks[1][1][0] <= 314 and 80 <= peaks[1][1][1] <= 94,
          f"{peaks[1][1] if len(peaks) > 1 else None}")
    check("阈值以下不进候选", all(p[0] >= 0.65 for p in peaks))

    print("\n[B] _pick_peak：分数同档时选离画面中心近的")
    loc = _bare_locator(tpl)
    cands = [(0.93, (800, 100)), (0.88, (380, 100))]      # 中心 500 → 380 更近
    pick = loc._pick_peak(cands, 1000, None, 64)
    check("选中近中心的 380", pick is not None and pick[1][0] == 380, f"{pick}")
    pick2 = loc._pick_peak(cands, 1000, 900.0, 64)
    check("prefer_x=900 时选 800", pick2 is not None and pick2[1][0] == 800, f"{pick2}")
    # 远处分数明显更高（超出 PEAK_TOL）→ 仍以分数为准
    cands2 = [(0.95, (800, 100)), (0.70, (380, 100))]
    pick3 = loc._pick_peak(cands2, 1000, None, 64)
    check("分数差距大时不强行拉中心", pick3 is not None and pick3[1][0] == 800, f"{pick3}")
    check("空候选返回 None", loc._pick_peak([], 1000, None, 64) is None)

    print("\n[C] find(prev=None)：同屏两个相同铭牌 → 锁中间那个")
    frame, exp = _frame_with_tags(tpl, [(100, 380), (250, 770)])
    r = loc.find(frame, prev=None)
    check("匹配成功", r.matched, f"source={r.source} score={r.score:.2f}")
    check("峰值数 ≥2", r.peaks >= 2, f"peaks={r.peaks}")
    check(f"锚点落在近中心那个 {exp[0]}", abs(r.anchor[0] - exp[0][0]) <= 3
          and abs(r.anchor[1] - exp[0][1]) <= 3, f"{r.anchor}")
    check("source 为 nametag_fast（整块命中）", r.source == "nametag_fast", r.source)
    r2 = loc.find(frame, prev=None, prefer_x=900)
    check(f"prefer_x=900 → 另一个玩家 {exp[1]}",
          r2.matched and abs(r2.anchor[0] - exp[1][0]) <= 3, f"{r2.anchor}")
    r3 = loc.find(frame, prev=(exp[0][0], exp[0][1]))
    check("有 prev 时小窗仍命中同一人", r3.matched and abs(r3.anchor[0] - exp[0][0]) <= 4,
          f"{r3.anchor}")

    print("\n[D] AnchorTracker：连续 6 次 miss 清空锚点")
    g = AnchorTracker(miss_reset=6, jump_px=260.0, jump_min_score=0.78)
    a, s, ev = g.update(AnchorResult((500, 300), 0.90, True))
    check("首帧 accept", ev == "accept" and a == (500.0, 300.0), f"{ev} {a}")
    for _ in range(5):
        a, s, ev = g.update(AnchorResult(None, 0.0, False))
    check("5 次 miss 仍保留旧锚点", a == (500.0, 300.0) and ev == "", f"{ev} {a}")
    a, s, ev = g.update(AnchorResult(None, 0.0, False))
    check("第 6 次 miss → reset_miss 且锚点清空", ev == "reset_miss" and a is None,
          f"{ev} {a}")
    a, s, ev = g.update(AnchorResult((700, 320), 0.80, True))
    check("清空后重新全局定位即 accept", ev == "accept" and a == (700.0, 320.0), f"{a}")

    print("\n[E] AnchorTracker：低分大跳变要连续 2 帧一致")
    g = AnchorTracker(miss_reset=6, jump_px=260.0, jump_min_score=0.78)
    g.update(AnchorResult((500, 300), 0.90, True), now=1.0)
    a, s, ev = g.update(AnchorResult((850, 300), 0.60, True), now=1.1)
    check("第 1 帧低分跳变 → 拒绝（保持旧锚点）",
          ev.startswith("hold_jump") and a == (500.0, 300.0), f"{ev} {a}")
    a, s, ev = g.update(AnchorResult((855, 305), 0.62, True), now=1.2)
    check("第 2 帧位置一致 → confirm 切换", ev == "confirm" and abs(a[0] - 855) < 1,
          f"{ev} {a}")
    # 两帧位置差太大 → 不确认
    g2 = AnchorTracker(miss_reset=6, jump_px=260.0, jump_min_score=0.78)
    g2.update(AnchorResult((500, 300), 0.90, True), now=2.0)
    g2.update(AnchorResult((850, 300), 0.60, True), now=2.1)
    a, s, ev = g2.update(AnchorResult((1200, 300), 0.60, True), now=2.2)
    check("两帧位置不一致 → 继续拒绝", ev.startswith("hold_jump") and a == (500.0, 300.0),
          f"{ev} {a}")

    print("\n[F] AnchorTracker：高分大跳变直接采信")
    g = AnchorTracker(miss_reset=6, jump_px=260.0, jump_min_score=0.78)
    g.update(AnchorResult((500, 300), 0.90, True), now=3.0)
    a, s, ev = g.update(AnchorResult((900, 300), 0.85, True), now=3.1)
    check("score 0.85 跳 400px → accept_jump", ev == "accept_jump" and a == (900.0, 300.0),
          f"{ev} {a}")

    print("\n[G] AnchorTracker：反复横跳最终强制接受（不会永久粘死）")
    g = AnchorTracker(miss_reset=6, jump_px=260.0, jump_min_score=0.78, max_reject=6)
    g.update(AnchorResult((500, 300), 0.90, True), now=4.0)
    evs = []
    for i in range(6):
        cx = (900, 300) if i % 2 == 0 else (200, 600)     # 两处来回跳，互相不确认
        a, s, ev = g.update(AnchorResult(cx, 0.55, True), now=4.1 + 0.05 * i)
        evs.append(ev)
    check("前 5 次都是 hold_jump",
          all(e.startswith("hold_jump") for e in evs[:5]), f"{evs}")
    check("第 6 次 jump_forced 接受", evs[-1] == "jump_forced", f"{evs[-1]}")
    check("锚点已跟随最后一次候选", a == (200.0, 600.0), f"{a}")

    ok = all(cond for _, cond in RESULTS)
    print(f"\n共 {len(RESULTS)} 项，通过 {sum(1 for _, c in RESULTS if c)} 项")
    print("总判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
