"""test_c330_fence_fall.py —— C-330：围栏锁定期间的掉层 / 卡死看门狗

覆盖：
  A. 边缘 1 帧平台 id 抖动：**保持锁定**（不误解围栏）
  B. 真正掉到下层：
     B1 Y 高度差超限（>90px）→ 立刻解围栏 + 松键
     B2 稳定在非锁定平台 ≥0.35s → 解围栏 + 松键
     B3 解围栏后 `_tick` 的进入条件成立（`not _wfence_active`）→ `_recover_step()` 可接管
  C. FENCE 超过 4.5s 未回安全区 → 自动退出，不再死按方向键
  D. 仍是差量发键（同方向不重复 down）

运行：`.venv\\Scripts\\python.exe tests/test_c330_fence_fall.py`
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


from test_c329_key_timing import make_bot, _Snap      # noqa: E402  复用 C-329 的桩

# #6 平台面 y = -26；脚底偏移 38 → 站在 #6 上时 world_y = -64
SURF6 = -26.0
FOOT = 38.0
Y_ON6 = SURF6 - FOOT


def _fence_bot(pid=6, started_ago=0.0, wx=1020.0, held="left"):
    w = make_bot()
    w._wfence_active = True
    w._wfence_pid = int(pid)
    w._wfence_dir = "left"
    w._wfence_started_at = time.perf_counter() - float(started_ago)
    w._fence_off_since = None
    w._fence_fell_why = ""
    w._held_dir = held
    w._stuck_mark = time.perf_counter()
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 单帧 pid 抖动保持锁定 ---")
    w = _fence_bot()
    seq = [6, 1, 6]          # 中间一帧跳到 #1（C-249 记录过的抖动）
    results = []
    for pid in seq:
        snap = _Snap(world_x=1020.0, pid=pid)
        snap.world_y = Y_ON6
        results.append(w._world_fence(snap))
    check("A1 三帧都被接管（围栏未误解）", results == [True, True, True], str(results))
    check("A2 锁定仍在", w._wfence_active is True and w._wfence_pid == 6,
          f"{w._wfence_active}/{w._wfence_pid}")
    check("A3 仍在按住方向键", w._held_dir == "left", str(w._held_dir))
    check("A4 未记录掉层理由（抖动不算）",
          "等确认" in (w._fence_fell_why or "") or w._fence_fell_why == "",
          w._fence_fell_why)

    # A5：抖动后回到 #6 且安全区 → 正常解除（说明抖动没污染状态）
    w2 = _fence_bot()
    s = _Snap(world_x=1020.0, pid=1)
    s.world_y = Y_ON6
    w2._world_fence(s)
    s2 = _Snap(world_x=700.0, pid=6)      # 退回滞回带内
    s2.world_y = Y_ON6
    check("A5 抖动后正常退回 → 解除", w2._world_fence(s2) is False and not w2._wfence_active)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 真掉层 → 解围栏交回 RECOVER ---")
    # B1：Y 高度差超限（先在两帧"站得住"的样本上建立 Y 基线，再喂掉层帧）
    w = _fence_bot()
    for _ in range(2):
        good = _Snap(world_x=1020.0, pid=6)
        good.world_y = Y_ON6
        w._world_fence(good)
    check("B0 基线已建立（bias≈0，样本 ≥2）",
          int(getattr(w, "_fence_y_bias_n", 0)) >= 2
          and abs(float(getattr(w, "_fence_y_bias", 999))) <= 5.0,
          f"n={getattr(w, '_fence_y_bias_n', 0)} bias={getattr(w, '_fence_y_bias', None)}")
    snap = _Snap(world_x=1020.0, pid=6)
    snap.world_y = -300.0                 # 与基线差 236px
    hit = w._world_fence(snap)
    check("B1 Y 差超限 → 立即解围栏", hit is False and w._wfence_active is False,
          f"hit={hit} active={w._wfence_active}")
    check("B2 锁定与方向已清空",
          w._wfence_pid is None and w._wfence_dir is None,
          f"{w._wfence_pid}/{w._wfence_dir}")
    check("B3 已松方向键", w._held_dir is None, str(w._held_dir))
    check("B4 有明确告警日志",
          any("强制解除围栏" in m and "已掉离锁定平台" in m for m in w.logs),
          str(w.logs[-1:]))
    check("B5 交权条件成立（RECOVER 可进）", (not w._wfence_active) is True)

    # B6：稳定切层 ≥0.35s（Y 仍贴合 #6，靠平台判定兜住）
    w2 = _fence_bot()
    snap = _Snap(world_x=1020.0, pid=1)
    snap.world_y = Y_ON6
    first = w2._world_fence(snap)          # 第一帧：只记起始时刻
    check("B6 首帧切层不立刻解（抖动保护）", first is True and w2._wfence_active is True)
    time.sleep(0.40)                       # 超过 0.35s 确认窗
    snap2 = _Snap(world_x=1020.0, pid=1)
    snap2.world_y = Y_ON6
    second = w2._world_fence(snap2)
    check("B7 连续 ≥0.35s 非锁定平台 → 解围栏", second is False and w2._wfence_active is False,
          f"second={second} active={w2._wfence_active}")
    check("B8 日志写明稳定切层",
          any("稳定在 #1" in m for m in w2.logs), str(w2.logs[-1:]))


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. FENCE 超时兜底（>4.5s）---")
    w = _fence_bot(started_ago=5.0)
    snap = _Snap(world_x=1020.0, pid=6)
    snap.world_y = Y_ON6
    hit = w._world_fence(snap)
    check("C1 超 4.5s → 强制退出", hit is False and w._wfence_active is False,
          f"hit={hit} active={w._wfence_active}")
    check("C2 已松键并清计时", w._held_dir is None and w._wfence_started_at == 0.0,
          f"{w._held_dir}/{w._wfence_started_at}")
    check("C3 日志含持续时长", any("FENCE 持续" in m for m in w.logs), str(w.logs[-1:]))

    # C4：4.5s 以内的正常回撤不受影响
    w2 = _fence_bot(started_ago=1.0)
    s = _Snap(world_x=1020.0, pid=6)
    s.world_y = Y_ON6
    check("C4 1s 内的正常围栏继续接管", w2._world_fence(s) is True and w2._wfence_active is True)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 仍保持差量发键（不重复 down）---")
    w = _fence_bot(held=None)
    snap = _Snap(world_x=1020.0, pid=6)
    snap.world_y = Y_ON6
    w._world_fence(snap)
    d1 = len(w.driver.downs())
    w._world_fence(snap)
    d2 = len(w.driver.downs())
    check("D1 同方向只按一次", d1 == 1 and d2 == 1, f"{d1}→{d2}")
    check("D2 没有多余 up", len(w.driver.ups()) == 0, f"ups={len(w.driver.ups())}")

    gb = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    check("D3 源码保留差量判断", "if self._held_dir != direction:" in gb)
    check("D4 常量存在", all(k in gb for k in ("FENCE_FELL_Y_PX", "FENCE_FELL_CONFIRM_SEC",
                                               "FENCE_MAX_SEC")))


def main():
    print("=" * 74)
    print("C-330 围栏掉层 / 卡死看门狗")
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
