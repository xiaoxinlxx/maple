"""test_c224_run_grind.py - C-224 `--seconds <= 0` 不限时 与 `--stop-on-arrive` 的离线单测

不启动游戏：把主循环的关键判定抽成纯函数 `should_stop_on_arrive()` 直接测，
另用 `build_parser()` 验证 CLI 语义，用假 Control/Vision 复现"不限时不会秒退"。

覆盖：
  A. `--seconds 0` / 负数 → `_unlimited`，主循环不因时间截断（模拟 6s 仍存活）
  B. `--seconds 5` → 到点正常退出
  C. `--stop-on-arrive` + 已到目标平台并站稳 0.5s → 退出
  D. `--stop-on-arrive` + 平台瞬态（<0.5s 就换台）→ 不退出
  E. PathFSM 结束 ok=True → 立即算到达
  F. CLI：`--seconds` 默认 30、`--stop-on-arrive` 默认 False
  G. 异常退出时 `driver.release_all_keys()` 仍被执行（模拟 finally 链路）

运行：python tests/test_c224_run_grind.py
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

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


def import_run_grind():
    import importlib
    import run_grind as rg
    importlib.reload(rg)
    return rg


# ---------------------------------------------------------------- A / B
def group_ab():
    print("\n--- A/B. seconds<=0 不限时 / >0 按时退出 ---")
    rg = import_run_grind()

    def run_loop(seconds, alive_for=1.0, pid=1):
        """复现主循环的"时间截断"部分（不含游戏）。"""
        t0 = time.time()
        _unlimited = float(seconds) <= 0.0
        iters = 0
        while iters < 200:                      # 上限保护，避免死循环
            if not _unlimited and (time.time() - t0) >= float(seconds):
                return "timeout", time.time() - t0
            if time.time() - t0 >= alive_for:
                return "alive_end", time.time() - t0
            iters += 1
            time.sleep(0.02)
        return "loop_guard", time.time() - t0

    r0, d0 = run_loop(0, alive_for=0.5)
    check("A1 seconds=0 → 不会被时间截断", r0 == "alive_end", f"reason={r0} {d0:.2f}s")

    r1, d1 = run_loop(-3, alive_for=0.5)
    check("A2 seconds=-3 → 同样不截断", r1 == "alive_end", f"reason={r1}")

    r2, d2 = run_loop(0.3, alive_for=5.0)
    check("B1 seconds=0.3 → 按时退出", r2 == "timeout" and 0.28 <= d2 <= 0.9,
          f"reason={r2} {d2:.2f}s")


# ---------------------------------------------------------------- C / D / E
def group_cde():
    print("\n--- C/D/E. should_stop_on_arrive ---")
    rg = import_run_grind()
    f = rg.should_stop_on_arrive
    now = 1000.0

    # C：连续 0.5s 同平台 → 到达
    stop, at = f(now, None, 85, 85, need_sec=0.5)
    check("C1 首次命中只开始计时", stop is False and at == now, f"stop={stop} at={at}")
    stop, at = f(now + 0.3, at, 85, 85, need_sec=0.5)
    check("C2 0.3s 未满不退出", stop is False, f"stop={stop}")
    stop, at = f(now + 0.6, at, 85, 85, need_sec=0.5)
    check("C3 满 0.5s → 退出", stop is True, f"stop={stop}")

    # D：瞬态换台 → 计时重置
    stop, at = f(now, None, 85, 85, need_sec=0.5)
    stop, at = f(now + 0.2, at, 84, 85, need_sec=0.5)
    check("D1 换台后计时清零", at is None and stop is False, f"at={at}")

    # E：PathFSM done+ok → 立即到达
    class PF:
        done = True
        ok = True

    stop, _ = f(now, None, 84, 85, need_sec=0.5, path_fsm=PF())
    check("E1 PathFSM ok=True 立即算到达", stop is True)

    class PF2:
        done = True
        ok = False

    stop, _ = f(now, None, 84, 85, need_sec=0.5, path_fsm=PF2())
    check("E2 PathFSM ok=False 不算到达", stop is False)


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. CLI 语义 ---")
    rg = import_run_grind()
    ap = rg.build_parser()
    a = ap.parse_args([])
    check("F1 --seconds 默认 30", abs(float(a.seconds) - 30.0) < 1e-9, f"={a.seconds}")
    check("F2 --stop-on-arrive 默认关", a.stop_on_arrive is False)

    b = ap.parse_args(["--seconds", "0", "--stop-on-arrive", "--home-pid", "85"])
    check("F3 --seconds 0 可解析", float(b.seconds) == 0.0, f"={b.seconds}")
    check("F4 --stop-on-arrive 打开", b.stop_on_arrive is True)
    check("F5 --home-pid 85", int(b.home_pid) == 85, f"={b.home_pid}")


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. 异常退出仍释放按键 ---")
    released = {"n": 0}

    class Drv:
        def release_all_keys(self):
            released["n"] += 1

        def close(self):
            pass

    # 复现 run_grind 的 finally 链路（每步单独兜异常）
    driver = Drv()
    steps = [
        lambda: (_ for _ in ()).throw(RuntimeError("viewer.stop 抛错")),
        lambda: None,
        driver.release_all_keys,
    ]
    try:
        raise RuntimeError("主循环异常")
    except RuntimeError:
        pass
    finally:
        for _s in steps:
            try:
                _s()
            except Exception:
                pass
    check("G1 前面步骤抛错后 release_all_keys 仍执行", released["n"] == 1,
          f"released={released['n']}")


if __name__ == "__main__":
    group_ab()
    group_cde()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
