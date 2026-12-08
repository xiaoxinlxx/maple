"""test_c301_skill_alignment.py —— C-301（D-249）：对照 SKILL.md 补齐三项双机规范

覆盖：
  A. 小游戏高优接管低功耗休眠（SKILL.md Step 1 / Phase 1 / Phase 6）：
     - UvcFrameSource.set_paused(True/False)：停轮询、不释放句柄、stalled=False、capture_fps=0.0；
     - RemoteScreenCapture.set_paused 委托；
     - StatusOcrWorker.set_paused：零 OCR、不记假失败；
     - ControlWorker._poll_override 联动休眠/恢复 VisionWorker(+cap) 与 StatusOcrWorker。
  B. 子帧横向点按脉冲闭环（SKILL.md Phase 1 §2 / Phase 2 §2）：
     - SerialHidSink / TcpHidSink.press_key 记录短横向点按（≤250ms），consume_tap_impulse 原子清零；
     - ControlWorker._tap_async → VisionWorker.consume_tap_impulse → XKalman.apply_tap_impulse 平移 x。
  C. Web 双机参数白名单更新 + tools/probe_uvc.py 黑边 crop 推荐（全离线，不写仓库 config.json）。

运行：`.venv/Scripts/python.exe -m unittest tests.test_c301_skill_alignment -v`
"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.net.frame_source import RemoteScreenCapture, UvcFrameSource   # noqa: E402
from src.net.hid_sink import TcpHidSink                                # noqa: E402
from src.net.serial_hid import SerialHidSink                           # noqa: E402
from src.engine.grind_bot import ControlWorker, VisionWorker           # noqa: E402
from src.engine.status_ocr import StatusOcrWorker                      # noqa: E402
from src.vision.x_kalman import XKalman                                # noqa: E402
from tools import probe_uvc as PU                                      # noqa: E402
from web import runtime_engine as RE                                   # noqa: E402


class _CountingFakeCap:
    def __init__(self, frame: np.ndarray, delay: float = 0.004):
        self._frame = frame
        self._delay = delay
        self.reads = 0
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def set(self, prop, val) -> bool:
        return True

    def read(self):
        time.sleep(self._delay)
        self.reads += 1
        return True, self._frame

    def release(self) -> None:
        self.released = True


class _FakeSerialTransport:
    def open(self): return self
    def is_open(self): return True
    def write(self, data): return len(data)
    def read(self, n=256): return b""
    def close(self): pass


# ================================================================ A
class OverridePauseSleepTest(unittest.TestCase):
    """A. 接管休眠：采集卡 / RemoteScreenCapture / VisionWorker / StatusOcrWorker。"""

    def test_a1_uvc_pause_stops_polling_without_closing_and_reports_zero_fps(self):
        cap = _CountingFakeCap(np.full((48, 64, 3), 20, dtype=np.uint8), delay=0.005)
        with mock.patch("cv2.VideoCapture", return_value=cap):
            src = UvcFrameSource(device_index=0, log=lambda *_: None).start()
            try:
                self.assertIsNotNone(src.read_wait(2.0))
                time.sleep(0.08)
                st_run = src.stats()
                self.assertFalse(st_run["paused"])
                self.assertGreater(st_run["capture_fps"], 0.0)

                # 暂停：立即停止轮询、不释放底层句柄、stalled=False、capture_fps=0.0
                src.set_paused(True)
                time.sleep(0.04)
                reads_at_pause = cap.reads
                time.sleep(0.12)
                self.assertLessEqual(cap.reads - reads_at_pause, 1, "暂停期间不得继续高频轮询")
                self.assertFalse(cap.released, "暂停不得释放采集卡句柄")
                st_p = src.stats()
                self.assertTrue(st_p["paused"])
                self.assertFalse(st_p["stalled"], "SKILL Phase 1：暂停时 stalled 必须为 False")
                self.assertEqual(st_p["capture_fps"], 0.0)

                # 恢复：重新出帧、capture_fps 恢复 > 0
                src.set_paused(False)
                time.sleep(0.10)
                self.assertGreater(cap.reads, reads_at_pause + 3)
                st_res = src.stats()
                self.assertFalse(st_res["paused"])
                self.assertGreater(st_res["capture_fps"], 0.0)
            finally:
                src.close()
        self.assertTrue(cap.released)

    def test_a2_remote_screen_capture_delegates_set_paused(self):
        cap = _CountingFakeCap(np.full((24, 32, 3), 10, dtype=np.uint8), delay=0.005)
        with mock.patch("cv2.VideoCapture", return_value=cap):
            uvc = UvcFrameSource(device_index=0, log=lambda *_: None).start()
            rsc = RemoteScreenCapture(uvc, log=lambda *_: None)
            try:
                self.assertFalse(rsc.is_paused())
                rsc.set_paused(True)
                self.assertTrue(rsc.is_paused())
                self.assertTrue(uvc.is_paused())
                rsc.set_paused(False)
                self.assertFalse(rsc.is_paused())
            finally:
                rsc.release()

    def test_a3_ocr_worker_pause_skips_ticks_without_false_fail(self):
        class _DummyVis:
            def latest_frame(self): return None
            def latest_frame_age(self): return 0.0

        ocr = StatusOcrWorker(_DummyVis(), ocr_cfg={"enabled": True, "hz": 20.0}, log=lambda *_: None)
        ocr.set_paused(True)
        ocr.start()
        try:
            time.sleep(0.18)
            self.assertTrue(ocr.is_paused())
            self.assertEqual(ocr._fail, 0, "暂停期间不得累计 OCR 假失败")
            self.assertEqual(ocr.reads, 0)
        finally:
            ocr.stop()
            ocr.join(timeout=1.5)

    def test_a4_poll_override_propagates_pause_and_resume(self):
        events = []

        class _StubCap:
            def set_paused(self, p): events.append(("cap", p))

        class _StubVis:
            def __init__(self):
                self.cap = _StubCap()
                self._paused = False
                self.impulses = 12.0

            def set_paused(self, p):
                self._paused = p
                events.append(("vision", p))
                self.cap.set_paused(p)

            def consume_tap_impulse(self):
                v, self.impulses = self.impulses, 0.0
                return v

        class _StubOcr:
            def set_paused(self, p): events.append(("ocr", p))

        cw = ControlWorker.__new__(ControlWorker)
        cw.vision = _StubVis()
        cw._ocr_worker = _StubOcr()
        cw._override_active = False
        cw.log = lambda *_: None
        cw._release_moves = lambda: events.append(("release_moves", True))
        cw._release_attack = lambda: events.append(("release_attack", True))
        cw._set_state = lambda *a, **kw: None
        cw._reset_transient = lambda why="": (cw.vision.consume_tap_impulse(), events.append(("reset", why)))

        flag = {"ov": True}
        cw.override_check = lambda: flag["ov"]
        self.assertTrue(cw._poll_override(time.perf_counter()))
        self.assertIn(("vision", True), events)
        self.assertIn(("cap", True), events)
        self.assertIn(("ocr", True), events)

        flag["ov"] = False
        self.assertFalse(cw._poll_override(time.perf_counter()))
        self.assertIn(("vision", False), events)
        self.assertIn(("cap", False), events)
        self.assertIn(("ocr", False), events)
        self.assertEqual(cw.vision.impulses, 0.0, "接管恢复必须清掉陈旧脉冲")


# ================================================================ B
class TapImpulsePlumbingTest(unittest.TestCase):
    """B. 子帧横向点按脉冲：HID Sink / ControlWorker → VisionWorker → XKalman。"""

    def test_b1_serial_and_tcp_sink_record_and_consume_tap_impulse(self):
        s = SerialHidSink("COM_TEST", 921600, transport=_FakeSerialTransport(), log=lambda *_: None)
        s.press_key("right", 80)     # +0.08s
        s.press_key("left", 40)      # -0.04s -> net +0.04s -> +5.0px @125px/s
        s.press_key("q", 80)         # 非横向键忽略
        s.press_key("right", 500)    # 长按 (>250ms) 忽略
        dx = s.consume_tap_impulse(125.0)
        self.assertAlmostEqual(dx, 5.0, places=4)
        self.assertEqual(s.consume_tap_impulse(125.0), 0.0, "consume 必须原子清零")

        t = TcpHidSink("127.0.0.1", 1, "", log=lambda *_: None)
        t.press_key("left", 100)     # -0.10s -> -15.0px @150px/s
        self.assertAlmostEqual(t.consume_tap_impulse(150.0), -15.0, places=4)
        self.assertEqual(t.consume_tap_impulse(150.0), 0.0)

    def test_b2_control_tap_async_feeds_vision_and_kalman(self):
        vis = VisionWorker.__new__(VisionWorker)
        vis._tap_impulse_lock = threading.Lock()
        vis._tap_impulse_px = 0.0
        vis._tap_driver = None
        vis._walk_speed_px_s = 125.0

        class _StubDriver:
            def __init__(self):
                self.downs = []
            def key_down(self, k):
                self.downs.append(k)

        cw = ControlWorker.__new__(ControlWorker)
        cw.vision = vis
        cw.driver = _StubDriver()
        cw.dry_run = False
        cw.actions = 0
        cw._pending_release = []
        cw._focus_if_needed = lambda: None

        cw._tap_async("right", 80)   # +10.0px
        cw._tap_async("q", 80)       # 非横向忽略
        dx = vis.consume_tap_impulse()
        self.assertAlmostEqual(dx, 10.0, places=4)

        kf = XKalman()
        kf.step(1.0, 200.0, dir_cmd=0)
        v_before = kf.v
        t_before = kf.t
        new_x = kf.apply_tap_impulse(dx)
        self.assertAlmostEqual(new_x, 210.0, places=4)
        self.assertEqual(kf.v, v_before, "apply_tap_impulse 不得污染速度")
        self.assertEqual(kf.t, t_before, "apply_tap_impulse 不得改观测时间戳")


# ================================================================ C
class WebDualParamsAndProbeUvcTest(unittest.TestCase):
    """C. Web _update_params 双机配置白名单 + tools/probe_uvc.py 离线验证。"""

    def test_c1_web_update_params_validates_dual_machine_fields(self):
        mem = {"grind": {}, "uvc": {"device_index": 0, "width": 1920, "height": 1080, "fps": 60, "fourcc": "MJPG", "crop": None},
               "serial": {"port": "COM3", "baud": 921600}, "web_hotkey_enabled": False}
        saved = {}

        def _fake_save(c):
            saved["cfg"] = dict(c)

        eng = RE.RuntimeEngine(dict(mem))
        with mock.patch.object(RE, "load_config", side_effect=lambda: dict(mem)), \
             mock.patch.object(RE, "save_config", side_effect=_fake_save):
            res = eng._update_params({
                "capture_source": "uvc",
                "input_sink": "serial",
                "uvc": {"device_index": 1, "width": 1920, "height": 1080, "fps": 60,
                        "fourcc": "mjpg", "crop": "10,20,1366,768", "buffersize": 1},
                "serial": {"port": "COM5", "baud": 921600},
            })
        self.assertTrue(res["ok"])
        c = saved["cfg"]
        self.assertEqual(c["capture_source"], "uvc")
        self.assertEqual(c["input_sink"], "serial")
        self.assertEqual(c["uvc"]["device_index"], 1)
        self.assertEqual(c["uvc"]["fourcc"], "MJPG")
        self.assertEqual(c["uvc"]["crop"], [10, 20, 1366, 768])
        self.assertEqual(c["serial"], {"port": "COM5", "baud": 921600})

        # 非法值/NaN 必须被拒绝
        saved.clear()
        with mock.patch.object(RE, "load_config", side_effect=lambda: dict(mem)), \
             mock.patch.object(RE, "save_config", side_effect=_fake_save):
            res_bad = eng._update_params({
                "capture_source": "invalid_src",
                "input_sink": "hack",
                "uvc": {"device_index": "NaN", "width": 99999, "crop": "bad", "fps": float("inf")},
                "serial": {"baud": "NaN"},
            })
        self.assertEqual(res_bad["changed"], [], f"非法输入不应改配置：{res_bad}")
        self.assertNotIn("cfg", saved)

    def test_c2_probe_uvc_suggest_crop(self):
        # 无黑边满幅画面 → None（无需裁剪）
        full_bright = np.full((768, 1366, 3), 80, dtype=np.uint8)
        self.assertIsNone(PU.suggest_crop(full_bright, target_size=(1366, 768)))

        # 1920x1080 带黑边，中间 (120, 90, 1366, 768) 为亮游戏区
        letterbox = np.zeros((1080, 1920, 3), dtype=np.uint8)
        letterbox[90:90 + 768, 120:120 + 1366] = (40, 120, 200)
        self.assertEqual(PU.suggest_crop(letterbox, target_size=(1366, 768)), (120, 90, 1366, 768))

        # 纯黑无信号 → None
        self.assertIsNone(PU.suggest_crop(np.zeros((768, 1366, 3), dtype=np.uint8)))

    def test_c3_probe_device_offline_mock(self):
        letterbox = np.zeros((1080, 1920, 3), dtype=np.uint8)
        letterbox[100:100 + 768, 200:200 + 1366] = (50, 90, 140)
        cap = _CountingFakeCap(letterbox, delay=0.005)
        with mock.patch("cv2.VideoCapture", return_value=cap):
            info = PU.probe_device(0, width=1920, height=1080, fps=60, seconds=0.25)
        self.assertIsNotNone(info)
        self.assertEqual(info["size"], (1920, 1080))
        self.assertGreater(info["frames"], 5)
        self.assertGreater(info["capture_fps"], 0.0)
        self.assertEqual(info["suggest_crop"], (200, 100, 1366, 768))
        self.assertTrue(cap.released)


if __name__ == "__main__":
    unittest.main(verbosity=2)
