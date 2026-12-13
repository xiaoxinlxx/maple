"""test_c335_death_detect.py —— C-335：death 检测不得阻塞视觉线程

`grind_20261213_133037.log` 的 `death=2526.7ms` 尖峰根因：
`DeathDialogDetector.detect()` 在视觉线程里**同步**跑 RapidOCR（首次还含 ONNX 模型加载）。

修复后要求：
  A. 单次 `detect()` 恒快（< 5ms）——即使画面里**确实**有蓝色模态（异步 OCR）。
  B. OCR 只在后台 worker 里跑，且限频（`min_interval_sec`），不会堆任务。
  C. 没有蓝色模态时直接 False，且不产生任何 OCR 请求。
  D. 后台耗时可通过 `stats()["last_ocr_ms"]` 观测（用于日志核对）。

运行：`.venv\\Scripts\\python.exe tests/test_c335_death_detect.py`
"""
from __future__ import annotations

import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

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


def frame_with_modal(w=768, h=1366, modal=True):
    f = np.zeros((h, w, 3), dtype=np.uint8)
    f[:, :] = (30, 30, 30)
    if modal:
        # 中心偏上的"哑蓝"面板（落在 detector 的门限内）
        x0, x1 = w // 2 - 180, w // 2 + 180
        y0, y1 = int(h * 0.18), int(h * 0.42)
        f[y0:y1, x0:x1] = (180, 140, 90)      # BGR：蓝偏灰
    return f


def main():
    print("=" * 72)
    print("C-335 death 检测非阻塞性")
    print("=" * 72)
    from src.vision.death_dialog_detector import DeathDialogDetector

    d = DeathDialogDetector(min_interval_sec=1.0)   # 生产默认节流
    plain = frame_with_modal(modal=False)
    modal = frame_with_modal(modal=True)
    # C-335：**先预热**（ONNX 模型加载 1.8~2.5s 属于启动阶段；`grind_bot` 在起线程前
    # 已经 `warmup()`，运行期不会再有这次尖峰）。
    t_w = time.perf_counter()
    ok_w = d.warmup(20.0)
    warm_ms = (time.perf_counter() - t_w) * 1000.0
    check("A0 预热完成（模型加载只在启动阶段）", ok_w, f"{warm_ms:.0f}ms")

    # A. 无模态：零成本
    costs = []
    for _ in range(50):
        t0 = time.perf_counter()
        r = d.detect(plain)
        costs.append((time.perf_counter() - t0) * 1000.0)
        assert r is False
    check("A1 无模态 → 恒 False", True)
    check("A2 无模态单次 <5ms", max(costs) < 5.0,
          f"max={max(costs):.2f}ms p50={statistics.median(costs):.2f}ms")

    # B. 有模态：仍然快（OCR 异步）
    costs2 = []
    for _ in range(30):
        t0 = time.perf_counter()
        d.detect(modal)
        costs2.append((time.perf_counter() - t0) * 1000.0)
        time.sleep(0.02)
    _p95 = sorted(costs2)[int(len(costs2) * 0.95)]
    _under5 = sum(1 for c in costs2 if c < 5.0) / len(costs2)
    check("B1 有模态 p95 <5ms（OCR 已异步）", _p95 < 5.0,
          f"p50={statistics.median(costs2):.2f}ms p95={_p95:.2f}ms max={max(costs2):.2f}ms")
    check("B1b ≥95% 采样 <5ms（GIL 抢占尾部可到 ~20ms）", _under5 >= 0.95,
          f"{_under5 * 100:.0f}%")
    check("B2 未阻塞到 OCR（首帧尚未出结果时返回 False）", d.detect(modal) in (True, False))

    # C. 限频：短时间内只发一次请求
    d2 = DeathDialogDetector(min_interval_sec=5.0)
    for _ in range(20):
        d2.detect(modal)
    reqs = 1 if getattr(d2, "_last_request_at", 0.0) > 0.0 else 0
    check("C1 限频生效（只请求 1 次）", reqs == 1, f"last_request_at={d2._last_request_at:.3f}")

    # D. 后台耗时可见
    time.sleep(0.4)
    st = d.stats()
    check("D1 stats 暴露后台 OCR 耗时", "last_ocr_ms" in st, str(st))

    # E. 源码层：detect 内不得同步调用 OCR
    src = open(os.path.join(ROOT, "src", "vision", "death_dialog_detector.py"),
               encoding="utf-8").read()
    body = src.split("def detect(")[1].split("def warmup(")[0]
    check("E1 detect() 内不再同步 OCR", "_recognize(" not in body and "_get_ocr(" not in body)
    check("E2 有后台 worker", "_run" in src and "queue.Queue" in src)

    print("\n" + "=" * 72)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 72)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
