"""shm_writer.py —— LKVM v1 无锁双缓冲共享内存帧发布器（LocalKVM_Frame_v1）。

严格对齐 `参考/shm_minimal_demo_共享内存demo/AGENT_SHM_GUIDE.md` 与 `shm_minimal_demo.py`
的二进制布局与同步协议，供外部测谎/小游戏识别消费端（UnifiedMonitor `shm_capture.py`）
零拷贝只读接入：

  Offset 0                    .. 63                     : 64B LKVMHeader (`<4sIIIIIIIQQI12x`)
  Offset 64                   .. 64 + slot_size - 1     : Slot 0 紧排 BGR 像素负载
  Offset 64 + slot_size       .. 64 + 2*slot_size - 1   : Slot 1 紧排 BGR 像素负载

Windows 实现说明：
  使用标准库 `mmap.mmap(-1, total_size, tagname=name)` 创建当前桌面会话局部命名
  Section（等价 Win32 `CreateFileMappingW(INVALID_HANDLE_VALUE, ..., name)`），
  可被 `LocalKVMShmClient` / `discover_shm_streams()` / `probe_shm_status()` 与
  `SharedMemory(name=..., create=False)` 直接发现和读取；关闭时先写 `writer_pid=0`
  再释放映射句柄，最后一个句柄关闭后由内核自动销毁，无需 `.unlink()`。
"""
from __future__ import annotations

import mmap
import os
import re
import struct
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

DEFAULT_SHM_NAME = "LocalKVM_Frame_v1"
_VALID_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")


def validate_shm_name(name: str) -> str:
    """校验会话局部共享内存名称（拒绝 Global\\ 前缀与非法字符）。"""
    s = str(name or "").strip()
    if not s:
        raise ValueError("共享内存名称不能为空")
    if s.lower().startswith("global\\") or "\\" in s or "/" in s:
        raise ValueError(f"共享内存名称禁止包含 Global\\ 或路径分隔符（收到 {name!r}）")
    if not _VALID_NAME_RE.match(s):
        raise ValueError(f"非法共享内存名称 {name!r}（仅允许 A-Za-z0-9_.-，长度 1..128）")
    return s


class LkvmShmWriter:
    """LKVM v1 无锁双缓冲共享内存帧发布器（仅写，序列号防撕裂）。"""

    SHM_MAGIC = b"LKVM"
    SHM_VERSION = 1
    HEADER_SIZE = 64
    HEADER_STRUCT = struct.Struct("<4sIIIIIIIQQI12x")

    FMT_YUY2 = 0
    FMT_BGR = 1
    FMT_NV12 = 2
    FMT_BGRA = 3
    FMT_RGB = 4
    FMT_RGBA = 5
    FMT_UYVY = 6
    FMT_I420 = 7
    FMT_NV21 = 8
    FMT_YV12 = 9
    FMT_YVYU = 10

    MIN_SLOT_SIZE = 6144
    MAX_SLOT_SIZE = 64 * 1024 * 1024
    MAX_DATA_LEN = 35389440
    MIN_DIM = 64
    MAX_WIDTH = 4096
    MAX_HEIGHT = 2160

    def __init__(
        self,
        name: str = DEFAULT_SHM_NAME,
        max_width: int = 1920,
        max_height: int = 1080,
        max_bpp: int = 3,
    ) -> None:
        self.name = validate_shm_name(name)
        raw_slot = int(max_width) * int(max_height) * int(max_bpp)
        aligned_slot = ((raw_slot + 4095) // 4096) * 4096
        self.slot_size = max(self.MIN_SLOT_SIZE, aligned_slot)
        if self.slot_size > self.MAX_SLOT_SIZE:
            raise ValueError(f"slot_size={self.slot_size} 超过 64 MiB 上限")
        self.total_size = self.HEADER_SIZE + 2 * self.slot_size
        self.pid = os.getpid()
        self.seq = 0
        self.active_slot = 1  # 首帧写入 slot 0
        self.last_size: Optional[Tuple[int, int]] = None
        self._lock = threading.Lock()

        # Windows 会话局部命名映射（无 Global\ 前缀，与 UnifiedMonitor shm_capture.py 100% 互通）
        self._mm: Optional[mmap.mmap] = mmap.mmap(-1, self.total_size, tagname=self.name)
        self._mv: Optional[memoryview] = memoryview(self._mm)
        self._write_header_unlocked(
            slot=0, w=0, h=0, fmt_code=self.FMT_BGR,
            data_len=0, seq=0, ts_ns=0, pid=self.pid,
        )

    @property
    def is_open(self) -> bool:
        return self._mm is not None and self._mv is not None

    def _write_header_unlocked(
        self,
        slot: int,
        w: int,
        h: int,
        fmt_code: int,
        data_len: int,
        seq: int,
        ts_ns: int,
        pid: int,
    ) -> None:
        assert self._mv is not None
        self._mv[: self.HEADER_SIZE] = self.HEADER_STRUCT.pack(
            self.SHM_MAGIC,
            self.SHM_VERSION,
            self.slot_size,
            int(slot),
            int(w),
            int(h),
            int(fmt_code),
            int(data_len),
            int(seq),
            int(ts_ns),
            int(pid),
        )

    def publish_raw(self, payload: bytes | memoryview, width: int, height: int, fmt_code: int) -> int:
        w, h = int(width), int(height)
        if not (self.MIN_DIM <= w <= self.MAX_WIDTH and self.MIN_DIM <= h <= self.MAX_HEIGHT):
            raise ValueError(f"帧尺寸越界：{w}x{h}（允许 {self.MIN_DIM}..{self.MAX_WIDTH} x {self.MIN_DIM}..{self.MAX_HEIGHT}）")
        data_len = len(payload)
        if data_len <= 0 or data_len > self.slot_size or data_len > self.MAX_DATA_LEN:
            raise ValueError(f"负载长度 {data_len} 越界（slot_size={self.slot_size}）")

        with self._lock:
            if self._mv is None or self._mm is None:
                raise RuntimeError("LkvmShmWriter 已关闭")
            # 1. 先写非活跃槽位（读端仍在读旧 active_slot，零撕裂）
            next_slot = 0 if self.seq == 0 else (1 - self.active_slot)
            offset = self.HEADER_SIZE + next_slot * self.slot_size
            self._mv[offset : offset + data_len] = payload

            # 2. 再更新 64B 帧头发布新 active_slot 与单调递增 seq
            self.seq += 1
            self.active_slot = next_slot
            self.last_size = (w, h)
            self._write_header_unlocked(
                slot=next_slot,
                w=w,
                h=h,
                fmt_code=int(fmt_code),
                data_len=data_len,
                seq=self.seq,
                ts_ns=time.perf_counter_ns(),
                pid=self.pid,
            )
            return self.seq

    def publish_bgr(self, frame_bgr: np.ndarray) -> int:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"期望 (H, W, 3) BGR 数组，收到 {getattr(frame_bgr, 'shape', type(frame_bgr))}")
        if not frame_bgr.flags["C_CONTIGUOUS"] or frame_bgr.dtype != np.uint8:
            frame_bgr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        return self.publish_raw(frame_bgr.data.cast("B"), w, h, self.FMT_BGR)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "open": self.is_open,
                "pid": self.pid if self.is_open else 0,
                "seq": self.seq,
                "active_slot": self.active_slot,
                "slot_size": self.slot_size,
                "last_size": self.last_size,
            }

    def close(self) -> None:
        with self._lock:
            mv, self._mv = self._mv, None
            mm, self._mm = self._mm, None
            if mv is not None:
                try:
                    # 优雅退出前必须把 writer_pid 清 0，通知读端流已结束
                    mv[: self.HEADER_SIZE] = self.HEADER_STRUCT.pack(
                        self.SHM_MAGIC,
                        self.SHM_VERSION,
                        self.slot_size,
                        int(self.active_slot),
                        0,
                        0,
                        self.FMT_BGR,
                        0,
                        int(self.seq),
                        time.perf_counter_ns(),
                        0,
                    )
                except Exception:
                    pass
                try:
                    mv.release()
                except Exception:
                    pass
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass

    def __enter__(self) -> "LkvmShmWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
