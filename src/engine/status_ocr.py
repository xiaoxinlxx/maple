"""C-280 / D-229：经验（EXP）状态栏 OCR 的**低频旁路线程**。

设计要点（对应 SKILL.md 的非阻塞热循环）：

- 40Hz 视觉/控制主循环**一行都不碰 OCR**。本线程按 `status_bar_ocr.hz`（默认 1Hz）
  自己取"视觉线程最近一帧"，跑 `StatusBarReader.read(run_ocr=True)`，成功才喂
  `ExperienceRateTracker`。
- 取帧只读 `vision.latest_frame()` + `latest_frame_age()`（无锁快照引用）；帧太旧
  （切图/卡顿/被遮挡）直接跳过，不拿旧画面算经验。
- 章节内 `cv2.setNumThreads(1)`，与其余视觉入口一致（SKILL Step 1）。
- 连续失败达到 `max_fail` 次 → 标记 `ok=False + reason`，遥测里明说"EXP 未标定/
  读不到"，**不编造 0**；恢复后自动清掉。
- 全部异常吞掉：OCR 缺依赖（rapidocr 没装）也只降级，不影响打怪。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "hz": 1.0,
    "ocr_hp_mp": False,        # 稳定运行时只认 EXP 行，HP/MP 走色条快路径
    "max_frame_age_sec": 0.5,
    "max_fail": 5,
    "full_ocr_fallback_sec": 30.0,   # 完整检测兜底（2~3s 级）至少间隔这么久
    "roi": None,               # {x,y,w,h,frame_w,frame_h}；None → 由 status_bars 推导
    "roi_pad_top": 44,
    "roi_pad_bottom": 14,
    "roi_pad_x": 10,
    "window_sec": 300.0,       # ExperienceRateTracker 滑动窗口
}


def resolve_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    if isinstance(raw, dict):
        cfg.update(raw)
    return cfg


class StatusOcrWorker(threading.Thread):
    """低频 EXP OCR 线程（daemon）。失败只降级，不抛异常。"""

    def __init__(self, vision, bars_cfg: Optional[Dict[str, Any]] = None,
                 ocr_cfg: Optional[Dict[str, Any]] = None, log=print) -> None:
        super().__init__(daemon=True, name="exp-ocr")
        from src.vision.status_bar_reader import ExperienceRateTracker  # noqa: PLC0415

        self.vision = vision
        self.cfg = resolve_config(ocr_cfg)
        self.bars = dict(bars_cfg or {})
        self.log = log
        self.hz = max(0.1, float(self.cfg.get("hz") or 1.0))
        self.interval = 1.0 / self.hz
        self.tracker = ExperienceRateTracker(
            window_sec=float(self.cfg.get("window_sec") or 300.0))
        self._reader = None
        self._stop_evt = threading.Event()
        self._paused_evt = threading.Event()
        self._resume_evt = threading.Event()
        self._resume_evt.set()
        self._lock = threading.Lock()
        self._roi: Optional[Dict[str, Any]] = None
        self._roi_resolved_for = None
        self._fail = 0
        self._last_ok_at = 0.0
        self._warned = set()
        self.reads = 0
        self.ocr_runs = 0
        self._state: Dict[str, Any] = {
            "ok": False, "reason": "尚未采样", "ts": 0.0,
            "exp_current": None, "exp_percent": None,
            "hp_percent": None, "mp_percent": None,
            "ocr_ms": 0.0, "ocr_confidence": 0.0,
        }

    # ---------------- 生命周期 ----------------
    def set_paused(self, paused: bool) -> None:
        """SKILL.md Step 1/Phase 6：小游戏接管期间暂停 OCR（不累计失败、不占核）。"""
        if paused:
            self._paused_evt.set()
            self._resume_evt.clear()
        else:
            self._paused_evt.clear()
            self._resume_evt.set()

    def is_paused(self) -> bool:
        return bool(self._paused_evt.is_set())

    def stop(self) -> None:
        self._stop_evt.set()
        self._resume_evt.set()

    def run(self) -> None:                                  # noqa: D401
        try:
            import cv2                                        # noqa: PLC0415
            cv2.setNumThreads(1)                              # SKILL Step 1
        except Exception:
            pass
        if not self.cfg.get("enabled", True):
            with self._lock:
                self._state.update(ok=False, reason="status_bar_ocr.enabled=false", ts=time.time())
            return
        while not self._stop_evt.is_set():
            if self._paused_evt.is_set():
                self._resume_evt.wait(0.05)
                continue
            t0 = time.perf_counter()
            try:
                self._tick()
            except Exception as exc:                          # noqa: BLE001
                self._note_fail(f"异常：{type(exc).__name__}: {exc}")
            sleep = self.interval - (time.perf_counter() - t0)
            if sleep > 0 and self._stop_evt.wait(sleep):
                break

    # ---------------- 单次采样 ----------------
    def _frame(self):
        getter = getattr(self.vision, "latest_frame", None)
        if not callable(getter):
            return None
        try:
            frame = getter()
            age = float(getattr(self.vision, "latest_frame_age", lambda: 0.0)())
        except Exception:
            return None
        if frame is None:
            return None
        if age > float(self.cfg.get("max_frame_age_sec") or 0.5):
            return None
        return frame

    def _resolve_roi(self, shape) -> Optional[Dict[str, Any]]:
        from src.vision.status_bar_reader import derive_roi_from_bars  # noqa: PLC0415

        roi = self.cfg.get("roi")
        if isinstance(roi, dict) and roi:
            return roi
        key = (int(shape[0]), int(shape[1]))
        if self._roi is None or self._roi_resolved_for != key:
            self._roi = derive_roi_from_bars(
                self.bars, shape,
                pad_top=int(self.cfg.get("roi_pad_top") or 44),
                pad_bottom=int(self.cfg.get("roi_pad_bottom") or 14),
                pad_x=int(self.cfg.get("roi_pad_x") or 10))
            self._roi_resolved_for = key
            if self._roi is None and "no_roi" not in self._warned:
                self._warned.add("no_roi")
                self.log("[经验] 没有可用的状态栏 ROI：请在 config.status_bar_ocr.roi 标定，"
                         "或先标定 status_bars（HP/MP 矩形）")
        return self._roi

    def _tick(self) -> None:
        from src.vision.status_bar_reader import StatusBarReader  # noqa: PLC0415

        frame = self._frame()
        if frame is None:
            self._note_fail("没有可用帧（视觉线程未跑或帧太旧）")
            return
        roi = self._resolve_roi(frame.shape)
        if not roi:
            self._note_fail("状态栏 ROI 未标定")
            return
        if self._reader is None:
            # 完整 OCR 兜底很贵（实测 2.7s/次）：默认拉到 30s 一次，避免长期偷核
            self._reader = StatusBarReader(
                full_ocr_fallback_sec=float(self.cfg.get("full_ocr_fallback_sec") or 30.0))
        t0 = time.perf_counter()
        reading = self._reader.read(
            frame, roi, run_ocr=True,
            ocr_hp_mp=bool(self.cfg.get("ocr_hp_mp", False)))
        ocr_ms = (time.perf_counter() - t0) * 1000.0
        self.reads += 1
        # 只有真正跑了 OCR（文字带变化或首次）才算一次推理，用于诊断开销
        if getattr(reading, "ocr_lines", ()):
            self.ocr_runs += 1
        if not getattr(reading, "roi_valid", False):
            self._note_fail("ROI 超出画面或过小")
            return
        exp_cur = getattr(reading, "exp_current", None)
        exp_pct = getattr(reading, "exp_percent", None)
        if exp_cur is None or exp_pct is None:
            self._note_fail("EXP 文字未识别（布局/字体不匹配或遮挡）")
            return
        self.tracker.update(int(exp_cur), float(exp_pct), time.perf_counter())
        # C-308：对外展示已通过离群校验的 tracker.last_exp/last_percent，
        # 避免单帧丢位（如 1177666→117766）被直接透出到遥测和网页。
        shown_exp = self.tracker.last_exp if self.tracker.last_exp is not None else int(exp_cur)
        shown_pct = self.tracker.last_percent if self.tracker.last_percent is not None else float(exp_pct)
        hp_pct = getattr(reading, "hp_percent", None)
        mp_pct = getattr(reading, "mp_percent", None)
        with self._lock:
            self._state = {
                "ok": True, "reason": "", "ts": time.time(),
                "exp_current": int(shown_exp), "exp_percent": float(shown_pct),
                "hp_percent": (float(hp_pct) / 100.0) if hp_pct is not None else None,
                "mp_percent": (float(mp_pct) / 100.0) if mp_pct is not None else None,
                "ocr_ms": round(ocr_ms, 1),
                "ocr_confidence": round(float(getattr(reading, "ocr_confidence", 0.0) or 0.0), 3),
            }
        self._fail = 0
        self._last_ok_at = time.time()

    def _note_fail(self, reason: str) -> None:
        self._fail += 1
        max_fail = max(1, int(self.cfg.get("max_fail") or 5))
        with self._lock:
            if self._fail >= max_fail:
                self._state.update(ok=False, reason=str(reason)[:120], ts=time.time())
            else:
                # 还没到阈值：保留上次好值，只更新"最近一次尝试"的时间
                self._state["ts"] = self._state.get("ts") or time.time()
        if self._fail == max_fail:
            self.log(f"[经验] EXP OCR 连续失败 {self._fail} 次（{reason}）→ 暂停速率统计，"
                     "打怪不受影响")

    # ---------------- 对外快照 ----------------
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        stats = self.tracker.stats()
        st.update({
            "total_gain": stats["total_gain"],
            "avg_exp_per_hour": stats["avg_exp_per_hour"],
            "realtime_exp_per_hour": stats["realtime_exp_per_hour"],
            "samples": stats["samples"],
            "rejected": stats["rejected"],
            "elapsed_sec": stats["elapsed_sec"],
            "reads": self.reads,
            "ocr_runs": self.ocr_runs,
            "alive": self.is_alive(),
        })
        return st
