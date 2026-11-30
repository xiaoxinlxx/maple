"""test_locate_watchdog.py - 小地图"移动-坐标一致性"看门狗离屏回归（无需游戏）

覆盖 C-163 / D-124：角色横向在动、`world_x` 却纹丝不动 ≥1.5s 时，必须判定为
"定位冻结"并清掉滚动偏移缓存，逼下一次走全局匹配。

用合成时间戳（不 sleep、不依赖真实帧），逐条断言：
  1. 锚点持续移动 + 世界 X 冻结 1.5s → 恰好触发 1 次；冷却期内不重复触发；
  2. 世界 X 正常变化 → 永不触发（不误杀正常移动）；
  3. 角色真站着不动（锚点也不动）→ 不触发（静止不等于冻结）；
  4. 读数缺失（world/anchor 为 None）→ 不触发、不累积；
  5. `MinimapLocator.invalidate_offset_cache()` 确实把 `_last_offset` 清空。

用法：python tools/test_locate_watchdog.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.vision.minimap_locator import LocateFreezeWatchdog, MinimapLocator

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def drive(wd, t0, seconds, world_fn, anchor_fn, hz=20.0, scene_fn=None, worldy_fn=None):
    """按 20Hz 喂帧，返回触发次数。"""
    n = 0
    t = t0
    end = t0 + seconds
    step = 1.0 / hz
    while t < end:
        sd = None if scene_fn is None else scene_fn(t - t0)
        wy = None if worldy_fn is None else worldy_fn(t - t0)
        if wd.update(t, world_fn(t - t0), anchor_fn(t - t0), scene_diff=sd, world_y=wy):
            n += 1
        t += step
    return n


def main():
    print("\n[1] 锚点在动 + 世界 X 冻结 → 1.5s 后触发，且不重复触发")
    wd = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, cooldown_sec=3.0)
    # 锚点以 60px/s 匀速右移；世界 X 恒为 -192（C-163 的实测值）
    n = drive(wd, 100.0, 4.0, lambda s: -192.0, lambda s: 600.0 + 60.0 * s)
    check("4s 内触发次数 = 1", n == 1, f"触发 {n} 次")
    check("累计触发计数 triggers = 1", wd.triggers == 1, f"triggers={wd.triggers}")

    print("\n[2] 世界 X 正常变化 → 永不触发")
    wd2 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0)
    n = drive(wd2, 200.0, 6.0, lambda s: 500.0 + 120.0 * s, lambda s: 600.0 + 120.0 * s)
    check("6s 内 0 次触发", n == 0, f"触发 {n} 次")

    print("\n[3] 角色原地静止（锚点也不动）→ 不触发")
    wd3 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0)
    n = drive(wd3, 300.0, 6.0, lambda s: 500.0, lambda s: 700.0)
    check("6s 内 0 次触发", n == 0, f"触发 {n} 次")

    print("\n[4] 读数缺失 → 不触发")
    wd4 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0)
    got = 0
    t = 400.0
    for i in range(80):
        if wd4.update(t, None if i % 2 == 0 else 500.0, None if i % 3 == 0 else 600.0 + i):
            got += 1
        t += 0.05
    check("缺读数期间 0 次触发", got == 0, f"触发 {got} 次")

    print("\n[5] 轻微抖动 < eps 不算移动，也不该触发（世界 X 稳定但锚点只抖 1px）")
    wd5 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, eps_px=1.0)
    n = drive(wd5, 500.0, 4.0, lambda s: 500.0 + (0.5 if int(s * 10) % 2 else -0.5),
              lambda s: 700.0 + (1.0 if int(s * 10) % 2 else -1.0))
    check("4s 内 0 次触发", n == 0, f"触发 {n} 次")

    print("\n[6] 镜头跟随时锚点几乎不动，但画面在滚（差≈20）→ 仍应触发")
    wd6 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, scene_move_diff=8.0, scene_hits=3)
    n = drive(wd6, 450.0, 4.0, lambda s: -192.0, lambda s: 590.0 + 2.0 * s,
              scene_fn=lambda s: 20.0)
    check("4s 内触发 1 次", n == 1, f"触发 {n} 次｜{wd6.last_evidence}")

    print("\n[7] 世界冻结 + 画面静止（差≈4）→ 不触发（人真的站着）")
    wd7 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, scene_move_diff=8.0)
    n = drive(wd7, 460.0, 4.0, lambda s: 500.0, lambda s: 590.0, scene_fn=lambda s: 4.0)
    check("4s 内 0 次触发", n == 0, f"触发 {n} 次")

    print("\n[8] 垂直移动豁免：世界 X 不动但 Y 在升（爬绳/上升）→ 不触发")
    wd8 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n = drive(wd8, 470.0, 5.0, lambda s: 500.0, lambda s: 600.0 + 8.0 * s,
              scene_fn=lambda s: 20.0, worldy_fn=lambda s: 100.0 - 60.0 * s)
    check("爬绳 5s 内 0 次触发", n == 0, f"触发 {n} 次")

    print("\n[9] 垂直移动豁免：下跳瞬间 Y 突增（X 同时不变）→ 不触发")
    wd9 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n = drive(wd9, 480.0, 4.0, lambda s: 500.0, lambda s: 700.0,
              scene_fn=lambda s: 15.0,
              worldy_fn=lambda s: 100.0 + (200.0 if int(s * 10) % 4 == 0 else 0.0))
    check("反复垂直抖动 4s 内 0 次触发", n == 0, f"触发 {n} 次")

    print("\n[10] Y 也冻结（真的横向冻结）→ 仍然要触发")
    wd10 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n = drive(wd10, 490.0, 4.0, lambda s: -192.0, lambda s: 600.0 + 60.0 * s,
              scene_fn=lambda s: 20.0, worldy_fn=lambda s: 176.0)
    check("X/Y 都不动 + 锚点在动 → 触发 1 次", n == 1, f"触发 {n} 次")

    print("\n[11] invalidate_offset_cache() 清空滚动偏移")
    class _G:
        minimap_meta = {}
    loc = MinimapLocator(_G())
    loc._last_offset = (12.0, 34.0)
    loc.invalidate_offset_cache()
    check("_last_offset 已被清空", loc._last_offset is None, f"{loc._last_offset}")

    ok = all(cond for _, cond in RESULTS)
    print(f"\n共 {len(RESULTS)} 项，通过 {sum(1 for _, c in RESULTS if c)} 项")
    print("总判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
