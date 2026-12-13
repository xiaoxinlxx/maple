# -*- coding: utf-8 -*-
"""C-334：打破 Windows 64Hz 时钟栅格 —— 进程级 1ms 定时器精度。"""
from __future__ import annotations

import ctypes
import sys
from typing import Optional


class TimerResolution:
    """`winmm.timeBeginPeriod(1)` 上下文管理器（Windows 专用，其它平台空转）。

    背景：Windows 默认调度节拍 15.625ms（64Hz）。任何 `time.sleep()`/`WaitForSingleObject`
    都会被抬到该栅格上，于是发键时间戳出现 15.625ms 整数倍尖峰（按键取证报告的头号指纹）。
    `timeBeginPeriod(1)` 把本进程所在系统的定时器分辨率提到 1ms，配合调度线程的
    "短睡 + 末段自旋"，按下/抬起时刻才呈连续毫秒分布。

    设计要点：
      · **幂等 + 引用计数**：多处（主入口、调度器、测试夹具）都可以申请，只有最后一个
        `release()` 才真正 `timeEndPeriod(1)`，不会互相踩。
      · **失败静默降级**：非 Windows / ctypes 不可用 / API 缺失 → `active()` 返回 False，
        调用方按原逻辑跑，不影响功能。
    """

    _ref_count = 0
    _winmm = None
    _failed = False

    def __init__(self, period_ms: int = 1) -> None:
        self.period_ms = max(1, int(period_ms))
        self._entered = False

    # ---------------- 类级 API ----------------
    @classmethod
    def _lib(cls):
        if cls._failed or not sys.platform.startswith("win"):
            return None
        if cls._winmm is None:
            try:
                cls._winmm = ctypes.WinDLL("winmm")
                cls._winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
                cls._winmm.timeBeginPeriod.restype = ctypes.c_uint
                cls._winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
                cls._winmm.timeEndPeriod.restype = ctypes.c_uint
            except Exception:
                cls._failed = True
                return None
        return cls._winmm

    @classmethod
    def acquire(cls, period_ms: int = 1) -> bool:
        lib = cls._lib()
        if lib is None:
            return False
        if cls._ref_count == 0:
            try:
                lib.timeBeginPeriod(int(period_ms))
            except Exception:
                cls._failed = True
                return False
        cls._ref_count += 1
        return True

    @classmethod
    def release(cls) -> bool:
        lib = cls._lib()
        if lib is None:
            return False
        if cls._ref_count <= 0:
            return False
        cls._ref_count -= 1
        if cls._ref_count == 0:
            try:
                lib.timeEndPeriod(1)
            except Exception:
                pass
        return True

    @classmethod
    def active(cls) -> bool:
        return cls._ref_count > 0

    # ---------------- 上下文管理器 ----------------
    def __enter__(self):
        TimerResolution.acquire(self.period_ms)
        self._entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._entered:
            TimerResolution.release()
            self._entered = False
        return False


def acquire(period_ms: int = 1) -> bool:
    """便捷函数：申请 1ms 定时器精度（成对调用 `release()`）。"""
    return TimerResolution.acquire(period_ms)


def release() -> bool:
    return TimerResolution.release()
