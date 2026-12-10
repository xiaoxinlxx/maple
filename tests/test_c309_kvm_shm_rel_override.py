"""C-309：双机测谎接管 —— LKVM v1 共享内存供图 + 回环相对鼠标接管服务单测。

覆盖：
  A. `LkvmShmWriter`（对齐 `参考/shm_minimal_demo_共享内存demo/`）：
     - 64B 帧头二进制布局 `<4sIIIIIIIQQI12x>`、双缓冲槽位 0/1 交替、单调 seq、
       `FMT_BGR=1`、1366x768 像素逐字节一致（用独立只读 `SharedMemory(create=False)` 验证）；
     - 优雅退出 `close()` 前写 `writer_pid=0`，句柄全关后自动销毁；
     - `validate_shm_name` 拒绝 `Global\\` 前缀与非法字符。
  B. `UvcFrameSource` → 还原 1366x768 → `LkvmShmWriter`：
     - 1920x1080 假采集卡经 `crop` + `output_size=(1366,768)` 写入 SHM 为 1366x768 BGR；
     - 挂有 SHM 时 `RemoteScreenCapture.keeps_capture_alive_on_pause=True`，
       `VisionWorker.set_paused(True)` 仅休眠识别而不中断 SHM 供图。
  C. `OverrideServer` 相对鼠标转发接 `SerialHidSink`（离线假串口，不碰硬件、不发 `MX`）：
     - `start` 立刻发 `RA` 并触发暂停回调；
     - `move_rel`（`dx/dy`，支持 `noreply`）→ `MM <dx> <dy>`，无 `MX`；
     - `mouse_button`（`button`, `down`）→ `MB`/`MU`，参数校验；
     - `click`（原地与带 `dx/dy`）→ `MB`+`MU`，无 `MX`；
     - `heartbeat` 续命、看门狗超时与断连自动松键（`MU` + `RA`）并恢复。
  D. `tools/run_grind.py` CLI 与 `resolve_kvm_bridge_options` 参数解析。

运行：`.venv\\Scripts\\python.exe -m unittest tests.test_c309_kvm_shm_rel_override -v`
"""
from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading
import time
import unittest
from multiprocessing.shared_memory import SharedMemory
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.grind_bot import VisionWorker                              # noqa: E402
from src.net.frame_source import RemoteScreenCapture, UvcFrameSource       # noqa: E402
from src.net.override_server import OverrideServer                         # noqa: E402
from src.net.serial_hid import SerialHidSink                               # noqa: E402
from src.net.shm_writer import LkvmShmWriter, validate_shm_name            # noqa: E402
from tools import run_grind as RG                                          # noqa: E402

HEADER_STRUCT = struct.Struct("<4sIIIIIIIQQI12x")


class _FakeTransport:
    def __init__(self):
        self.opened = False
        self.lines = []
        self._lock = threading.Lock()

    def open(self):
        self.opened = True
        return self

    def is_open(self):
        return self.opened

    def write(self, data: bytes) -> int:
        with self._lock:
            for ln in data.decode("ascii", "ignore").splitlines():
                if ln:
                    self.lines.append(ln)
        return len(data)

    def read(self, max_bytes: int = 256) -> bytes:
        return b""

    def close(self):
        self.opened = False

    def snapshot(self):
        with self._lock:
            return list(self.lines)


class _FakeCap:
    def __init__(self, frame: np.ndarray, delay: float = 0.005):
        self._frame = frame
        self._delay = delay
        self.reads = 0
        self.released = False

    def isOpened(self):
        return not self.released

    def set(self, prop, val):
        return True

    def read(self):
        time.sleep(self._delay)
        self.reads += 1
        return True, self._frame

    def release(self):
        self.released = True


class _NdjsonClient:
    def __init__(self, port: int):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        self.sock.settimeout(2.0)
        self._buf = bytearray()

    def send(self, obj: dict, expect_reply: bool = True):
        self.sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))
        if not expect_reply:
            return None
        while b"\n" not in self._buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("connection closed")
            self._buf.extend(chunk)
        idx = self._buf.index(b"\n")
        line = bytes(self._buf[:idx])
        del self._buf[:idx + 1]
        return json.loads(line.decode("utf-8"))

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


# ================================================================ A
class LkvmShmWriterTest(unittest.TestCase):
    """A. LKVM v1 双缓冲共享内存二进制协议与生命周期验证。"""

    def test_a1_name_validation_rejects_global_prefix(self):
        self.assertEqual(validate_shm_name("LocalKVM_Frame_v1"), "LocalKVM_Frame_v1")
        for bad in ("", "Global\\LocalKVM_Frame_v1", "a/b", "bad name"):
            with self.assertRaises(ValueError):
                validate_shm_name(bad)

    def test_a2_double_buffer_layout_pixel_parity_and_graceful_pid_zero(self):
        name = f"LocalKVM_C309_{os.getpid()}_{int(time.time() * 1000) % 100000}"
        f1 = np.full((768, 1366, 3), (12, 34, 56), dtype=np.uint8)
        f2 = np.full((768, 1366, 3), (78, 90, 123), dtype=np.uint8)
        f2[10:20, 30:40] = (200, 210, 220)

        w = LkvmShmWriter(name=name, max_width=1366, max_height=768, max_bpp=3)
        reader = None
        try:
            seq1 = w.publish_bgr(f1)
            self.assertEqual(seq1, 1)
            # 独立只读客户端按 LKVM v1 协议读取
            reader = SharedMemory(name=name, create=False)
            hdr1 = HEADER_STRUCT.unpack_from(reader.buf, 0)
            magic, ver, slot_size, active_slot, ww, hh, fmt, dlen, seq, ts_ns, pid = hdr1
            self.assertEqual(magic, b"LKVM")
            self.assertEqual(ver, 1)
            self.assertEqual(active_slot, 0)
            self.assertEqual((ww, hh, fmt, dlen, seq), (1366, 768, 1, 1366 * 768 * 3, 1))
            self.assertEqual(pid, os.getpid())
            self.assertGreater(ts_ns, 0)

            # 发布第二帧：切到 slot 1，像素逐字节一致
            seq2 = w.publish_bgr(f2)
            self.assertEqual(seq2, 2)
            hdr2 = HEADER_STRUCT.unpack_from(reader.buf, 0)
            self.assertEqual(hdr2[3], 1, "第二帧应切到双缓冲 slot 1")
            self.assertEqual(hdr2[8], 2)
            off = 64 + hdr2[3] * hdr2[2]
            got = np.frombuffer(reader.buf[off : off + hdr2[7]], dtype=np.uint8).reshape(768, 1366, 3).copy()
            self.assertTrue(np.array_equal(got, f2), "读回的 1366x768 BGR 像素必须完全一致")

            # 保持读端打开，验证 writer.close() 先把 writer_pid 写 0
            w.close()
            self.assertFalse(w.is_open)
            hdr_closed = HEADER_STRUCT.unpack_from(reader.buf, 0)
            self.assertEqual(hdr_closed[10], 0, "优雅关闭必须写入 writer_pid=0")
        finally:
            w.close()
            if reader is not None:
                reader.close()

        # 最后一个句柄关闭后，Windows 会话命名段自动销毁
        with self.assertRaises(FileNotFoundError):
            s = SharedMemory(name=name, create=False)
            s.close()


# ================================================================ B
class UvcShmIntegrationTest(unittest.TestCase):
    """B. UvcFrameSource 还原 1366x768 写入 SHM，且接管休眠识别时保持供图。"""

    def test_b1_uvc_publishes_restored_1366x768_and_stays_alive_on_vision_pause(self):
        name = f"LocalKVM_Uvc_{os.getpid()}_{int(time.time() * 1000) % 100000}"
        raw_1080 = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        raw_1080[208:208 + 768, 345:345 + 1229] = (15, 120, 230)
        cap = _FakeCap(raw_1080, delay=0.005)
        shm = LkvmShmWriter(name=name, max_width=1920, max_height=1080, max_bpp=3)
        reader = None
        try:
            with mock.patch("cv2.VideoCapture", return_value=cap):
                uvc = UvcFrameSource(
                    device_index=0,
                    crop=(345, 208, 1229, 768),
                    output_size=(1366, 768),
                    shm_writer=shm,
                    log=lambda *_: None,
                ).start()
                rsc = RemoteScreenCapture(uvc, log=lambda *_: None)
                try:
                    f = uvc.read_wait(2.0)
                    self.assertIsNotNone(f)
                    self.assertEqual(f.shape, (768, 1366, 3))
                    reader = SharedMemory(name=name, create=False)
                    hdr = HEADER_STRUCT.unpack_from(reader.buf, 0)
                    self.assertEqual((hdr[4], hdr[5], hdr[6]), (1366, 768, 1))
                    self.assertGreaterEqual(hdr[8], 1)

                    # 模拟 VisionWorker 在接管态调用 set_paused(True)：识别暂停但 SHM 采集不断流
                    self.assertTrue(rsc.keeps_capture_alive_on_pause)
                    vw = VisionWorker.__new__(VisionWorker)
                    vw._paused_evt = threading.Event()
                    vw._resume_evt = threading.Event()
                    vw._resume_evt.set()
                    vw.cap = rsc
                    vw.set_paused(True)
                    self.assertTrue(vw.is_paused())
                    self.assertFalse(uvc.is_paused(), "SHM 供图激活时不得暂停底层 UVC 采帧")
                    seq_before = shm.seq
                    time.sleep(0.06)
                    self.assertGreater(shm.seq, seq_before, "接管期间 SHM seq 必须持续增长防 SHM_STALL")
                finally:
                    rsc.release()
        finally:
            shm.close()
            if reader is not None:
                reader.close()


# ================================================================ C
class OverrideRelativeMouseSerialTest(unittest.TestCase):
    """C. 回环 NDJSON 接管服务直接转发相对鼠标至 SerialHidSink（无 MX）。"""

    def _wait_for(self, pred, timeout: float = 1.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def test_c1_move_rel_mouse_button_click_and_watchdog_with_serial_hid(self):
        tr = _FakeTransport()
        sink = SerialHidSink(port="COM3", transport=tr, heartbeat_sec=5.0, log=lambda *_: None).start()
        changes = []
        resumed = threading.Event()

        def _on_chg(active, meta):
            changes.append((active, meta))
            if not active:
                resumed.set()

        srv = OverrideServer(
            sink, host="127.0.0.1", port=0,
            on_override_change=_on_chg,
            watchdog_interval_sec=0.02,
            log=lambda *_: None,
        ).start()
        cli = None
        try:
            self.assertTrue(self._wait_for(lambda: sink.connected))
            cli = _NdjsonClient(srv.bound_port)

            # start：立刻 release_all_keys（RA）+ 触发接管暂停回调
            r0 = cli.send({"id": 1, "op": "start", "ttl_ms": 600, "game_type": "lie_detector"})
            self.assertTrue(r0["ok"])
            self.assertTrue(srv.override_active)
            self.assertTrue(any(a for a, _ in changes))

            # move_rel：同步与 noreply 均直达 MM <dx> <dy>
            r1 = cli.send({"id": 2, "op": "move_rel", "dx": 18, "dy": -9})
            self.assertEqual((r1["ok"], r1["dx"], r1["dy"]), (True, 18, -9))
            cli.send({"op": "move_rel", "dx": -5, "dy": 12, "noreply": True}, expect_reply=False)

            # 非法 move_rel 被拒
            r_bad = cli.send({"id": 3, "op": "move_rel", "dx": "nan", "dy": 0})
            self.assertFalse(r_bad["ok"])
            self.assertEqual(r_bad["code"], "bad_params")

            # mouse_button：直接调 MB/MU，非布尔 down 报错
            r_mb1 = cli.send({"id": 4, "op": "mouse_button", "button": "left", "down": True})
            r_mb2 = cli.send({"id": 5, "op": "mouse_button", "button": "left", "down": False})
            self.assertTrue(r_mb1["ok"] and r_mb2["ok"])
            r_mbbad = cli.send({"id": 6, "op": "mouse_button", "button": "left", "down": "yes"})
            self.assertFalse(r_mbbad["ok"])

            # click（带相对 dx/dy，不依赖 MX）
            r_clk = cli.send({"id": 7, "op": "click", "button": "right", "dx": 4, "dy": 3})
            self.assertTrue(r_clk["ok"])

            # heartbeat 续命
            r_hb = cli.send({"id": 8, "op": "heartbeat", "ttl_ms": 500})
            self.assertTrue(r_hb["ok"])

            # 等待串口写线程消费完队列
            self.assertTrue(self._wait_for(lambda: "MU right" in tr.snapshot()))
            lines = tr.snapshot()
            self.assertIn("RA", lines)
            self.assertIn("MM 18 -9", lines)
            self.assertIn("MM -5 12", lines)
            self.assertIn("MM 4 3", lines)
            self.assertIn("MB left", lines)
            self.assertIn("MU left", lines)
            self.assertIn("MB right", lines)
            self.assertIn("MU right", lines)
            self.assertFalse(any(ln.startswith("MX ") for ln in lines),
                             f"相对鼠标接管严禁发出 MX 绝对坐标：{lines}")

            # 保持按住左键且停止发心跳 → 看门狗自动松左键 + RA + 恢复
            self.assertTrue(cli.send({"id": 9, "op": "mouse_button", "button": "left", "down": True})["ok"])
            self.assertTrue(resumed.wait(1.5), "看门狗超时必须自动恢复主循环")
            self.assertFalse(srv.override_active)
            self.assertTrue(self._wait_for(lambda: tr.snapshot().count("MU left") >= 2))
        finally:
            if cli:
                cli.close()
            srv.stop()
            sink.close()

    def test_c2_key_tap_forwards_esc_to_serial_hid(self):
        tr = _FakeTransport()
        sink = SerialHidSink(port="COM3", transport=tr, heartbeat_sec=5.0, log=lambda *_: None).start()
        srv = OverrideServer(
            sink, host="127.0.0.1", port=0, watchdog_interval_sec=0.05, log=lambda *_: None
        ).start()
        cli = None
        try:
            self.assertTrue(self._wait_for(lambda: sink.connected))
            cli = _NdjsonClient(srv.bound_port)
            self.assertTrue(cli.send({"id": 1, "op": "start", "ttl_ms": 1000})["ok"])
            r_ok = cli.send({"id": 2, "op": "key_tap", "key": "esc", "hold_ms": 40})
            self.assertEqual((r_ok["ok"], r_ok["key"], r_ok["hold_ms"]), (True, "esc", 40))
            r_bad = cli.send({"id": 3, "op": "key_tap", "key": "esc;rm"})
            self.assertFalse(r_bad["ok"])
            self.assertEqual(r_bad["code"], "bad_params")
            self.assertTrue(self._wait_for(lambda: "KU esc" in tr.snapshot(), timeout=1.0))
            lines = tr.snapshot()
            self.assertIn("KD esc", lines)
            self.assertIn("KU esc", lines)
            self.assertEqual(srv.status()["stats"]["keys"], 1)
            self.assertTrue(cli.send({"id": 4, "op": "end"})["ok"])
        finally:
            if cli:
                cli.close()
            srv.stop()
            sink.close()


# ================================================================ D
class RunGrindKvmBridgeOptionsTest(unittest.TestCase):
    """D. tools/run_grind.py CLI 与双机桥接默认策略。"""

    def test_d1_dual_defaults_and_cli_overrides(self):
        ap = RG.build_parser()
        args = ap.parse_args([])
        dual = RG.resolve_kvm_bridge_options(args, {}, "uvc", "serial")
        self.assertTrue(dual["shm_enabled"])
        self.assertEqual(dual["shm_name"], "LocalKVM_Frame_v1")
        self.assertTrue(dual["override_enabled"])
        self.assertEqual((dual["override_host"], dual["override_port"]), ("127.0.0.1", 24910))

        local = RG.resolve_kvm_bridge_options(args, {}, "local", "local")
        self.assertFalse(local["shm_enabled"])
        self.assertFalse(local["override_enabled"])

        args_off = ap.parse_args(["--no-shm", "--no-override-server"])
        off = RG.resolve_kvm_bridge_options(args_off, {}, "uvc", "serial")
        self.assertFalse(off["shm_enabled"])
        self.assertFalse(off["override_enabled"])

        args_custom = ap.parse_args(["--shm-name", "Custom_KVM_1", "--override-port", "24911"])
        cust = RG.resolve_kvm_bridge_options(args_custom, {}, "uvc", "serial")
        self.assertTrue(cust["shm_enabled"])
        self.assertEqual(cust["shm_name"], "Custom_KVM_1")
        self.assertTrue(cust["override_enabled"])
        self.assertEqual(cust["override_port"], 24911)


if __name__ == "__main__":
    unittest.main(verbosity=2)
