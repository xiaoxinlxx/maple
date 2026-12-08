"""test_c300_uvc_frame_source.py —— C-300（D-248）：USB HDMI 采集卡帧源（Route 1）

对照：
  * `SKILL.md` Step 1「双机边界与并发隔离」——零本地抓屏、零本地合成输入、
    零 SHM create/unlink、`cv2.setNumThreads(1)`、`finally: release_all`；
  * `src/net/frame_source.py`（`UvcFrameSource`、`parse_crop`、`RemoteScreenCapture`）；
  * `tools/run_grind.py`（`--capture-source uvc` / `--uvc-*` / `--capture-crop`）；
  * `web/runtime_engine.py`（`build_dual_machine_args` / `_start` 透传）与 `config.json`。

全部纯离线（mock `cv2.VideoCapture`，不依赖真实采集卡，不写仓库 `config.json`）。

运行：`.venv/Scripts/python.exe -m unittest tests.test_c300_uvc_frame_source -v`
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import tokenize
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.net.frame_source import (   # noqa: E402
    FrameSource,
    LatestFrame,
    RemoteScreenCapture,
    UvcFrameSource,
    detect_game_client_rect,
    parse_crop,
)
from tools import run_grind as RG     # noqa: E402
from web import runtime_engine as RE  # noqa: E402


class _FakeVideoCapture:
    """离线假 VideoCapture：记录 CAP_PROP_* 设置、支持帧序列/断线模拟/释放计数。"""

    def __init__(self, frames=None, opened: bool = True, delay_sec: float = 0.002,
                 fail_after: int = -1, raise_on_read: bool = False):
        self._frames = list(frames) if frames is not None else []
        self._opened = opened
        self.delay_sec = float(delay_sec)
        self.fail_after = int(fail_after)
        self.raise_on_read = bool(raise_on_read)
        self.props = {}
        self.read_calls = 0
        self.released = False
        self.release_count = 0

    def isOpened(self) -> bool:
        return bool(self._opened and not self.released)

    def set(self, prop_id: int, value) -> bool:
        self.props[int(prop_id)] = value
        return True

    def read(self):
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        self.read_calls += 1
        if self.raise_on_read:
            raise RuntimeError("simulated USB unplug")
        if self.fail_after >= 0 and self.read_calls > self.fail_after:
            return False, None
        if not self._frames:
            return False, None
        idx = min(self.read_calls - 1, len(self._frames) - 1)
        item = self._frames[idx]
        if item is None:
            return False, None
        return True, item

    def release(self) -> None:
        self.released = True
        self.release_count += 1


def _solid(h: int, w: int, val: int) -> np.ndarray:
    return np.full((h, w, 3), int(val) % 256, dtype=np.uint8)


# ================================================================ A
class UvcFrameSourceTest(unittest.TestCase):
    """A. UvcFrameSource：CAP_DSHOW / 丢旧留新 / crop / 断线重连 / read_wait。"""

    def test_a1_opens_dshow_and_sets_props(self):
        caps = []
        open_calls = []

        def fake_vc(idx, backend=None):
            open_calls.append((idx, backend))
            c = _FakeVideoCapture([_solid(1080, 1920, 42)], delay_sec=0.005)
            caps.append(c)
            return c

        with mock.patch("cv2.VideoCapture", side_effect=fake_vc), \
             mock.patch("cv2.setNumThreads") as m_threads:
            src = UvcFrameSource(
                device_index=2, width=1920, height=1080, fps=60,
                fourcc="MJPG", buffersize=1, log=lambda *_: None,
            ).start()
            try:
                f = src.read_wait(2.0)
                self.assertIsNotNone(f)
                self.assertEqual(f.shape, (1080, 1920, 3))
            finally:
                src.close()

        self.assertIsInstance(src, FrameSource)
        self.assertGreaterEqual(len(open_calls), 1)
        self.assertEqual(open_calls[0], (2, cv2.CAP_DSHOW))
        m_threads.assert_called_with(1)
        c = caps[0]
        self.assertEqual(c.props.get(cv2.CAP_PROP_FOURCC), cv2.VideoWriter_fourcc(*"MJPG"))
        self.assertEqual(c.props.get(cv2.CAP_PROP_FRAME_WIDTH), 1920)
        self.assertEqual(c.props.get(cv2.CAP_PROP_FRAME_HEIGHT), 1080)
        self.assertEqual(c.props.get(cv2.CAP_PROP_FPS), 60.0)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            self.assertEqual(c.props.get(cv2.CAP_PROP_BUFFERSIZE), 1)
        self.assertTrue(c.released, "close() 后必须释放采集卡句柄")
        self.assertFalse(src._thread.is_alive(), "close() 后后台线程必须退出")

    def test_a2_drop_old_keep_latest_nonblocking(self):
        seq_frames = [_solid(48, 64, i) for i in range(1, 35)]
        cap = _FakeVideoCapture(seq_frames, delay_sec=0.002)

        with mock.patch("cv2.VideoCapture", return_value=cap):
            src = UvcFrameSource(device_index=0, log=lambda *_: None).start()
            try:
                first = src.read_wait(2.0)
                self.assertIsNotNone(first)
                # 慢消费者：等待生产者连发多帧
                time.sleep(0.18)
                t0 = time.perf_counter()
                latest = src.read()
                dt = time.perf_counter() - t0
                st = src.stats()
            finally:
                src.close()

        self.assertLess(dt, 0.05, "read() 必须非阻塞立即返回")
        self.assertIsNotNone(latest)
        self.assertGreaterEqual(st["frames"], 15)
        self.assertGreaterEqual(st["dropped"], 10, "慢消费者必须丢旧留新并计 dropped")
        self.assertEqual(st["size"], (64, 48))
        self.assertFalse(st["stale"])
        self.assertGreaterEqual(st["age_sec"], 0.0)
        # 最新帧应明显推进到序列后部
        self.assertGreaterEqual(int(latest[0, 0, 0]), 15)

    def test_a3_crop_client_area(self):
        # 构造 1920x1080 画面，在客户区 (100, 80, 1366, 768) 填充唯一标记
        full = np.zeros((1080, 1920, 3), dtype=np.uint8)
        full[80:80 + 768, 100:100 + 1366] = (11, 22, 33)
        full[80, 100] = (99, 88, 77)
        full[80 + 767, 100 + 1365] = (12, 34, 56)
        cap = _FakeVideoCapture([full], delay_sec=0.005)

        with mock.patch("cv2.VideoCapture", return_value=cap):
            src = UvcFrameSource(
                device_index=0, width=1920, height=1080,
                crop=(100, 80, 1366, 768), log=lambda *_: None,
            ).start()
            try:
                f = src.read_wait(2.0)
                st = src.stats()
            finally:
                src.close()

        self.assertIsNotNone(f)
        self.assertEqual(f.shape, (768, 1366, 3))
        self.assertTrue(f.flags["C_CONTIGUOUS"])
        self.assertEqual(tuple(f[0, 0]), (99, 88, 77))
        self.assertEqual(tuple(f[767, 1365]), (12, 34, 56))
        self.assertEqual(st["size"], (1366, 768))
        self.assertEqual(st["crop"], (100, 80, 1366, 768))

    def test_a3b_crop_and_output_size_resize(self):
        full = _solid(1080, 1920, 42)
        cap = _FakeVideoCapture([full], delay_sec=0.002)
        with mock.patch("cv2.VideoCapture", return_value=cap):
            src = UvcFrameSource(
                device_index=0, crop=(345, 204, 1229, 691),
                output_size=(1366, 768), log=lambda *_: None,
            ).start()
            try:
                f = src.read_wait(2.0)
                st = src.stats()
            finally:
                src.close()
        self.assertIsNotNone(f)
        self.assertEqual(f.shape, (768, 1366, 3))
        self.assertEqual(st["output_size"], (1366, 768))
        self.assertEqual(st["size"], (1366, 768))

    def test_a3c_auto_crop_detects_synthetic_game_window_at_arbitrary_position(self):
        # 在 1920x1080 紫色壁纸上的任意位置 (210, 140) 放置 1200x700 假游戏窗（白标题栏 + 深灰底栏 + 红/绿/蓝青 4 按钮）
        bg = np.full((1080, 1920, 3), (150, 90, 155), dtype=np.uint8)
        wx, wy, ww, wh = 210, 140, 1200, 700
        # 白色标题栏 (26px 高)
        bg[wy - 26:wy, wx:wx + ww] = (245, 245, 245)
        # 游戏主区域（浅绿天空+草地）
        bg[wy:wy + wh - 60, wx:wx + ww] = (180, 140, 80)
        # 聊天条（浅粉灰）
        bg[wy + wh - 60:wy + wh - 34, wx:wx + ww] = (210, 185, 220)
        # 深灰底栏（BGR 对应 H≈93, S≈40, V≈64）
        bg[wy + wh - 34:wy + wh, wx:wx + ww] = (64, 60, 54)
        # 右侧红 / 绿 / 蓝 / 青 4 枚按钮（x 在 0.72w..0.99w）
        by0, by1 = wy + wh - 30, wy + wh - 4
        bg[by0:by1, wx + int(ww * 0.72):wx + int(ww * 0.78)] = (20, 20, 210)   # 红
        bg[by0:by1, wx + int(ww * 0.79):wx + int(ww * 0.85)] = (20, 185, 35)   # 绿
        bg[by0:by1, wx + int(ww * 0.86):wx + int(ww * 0.92)] = (210, 110, 15)  # 蓝
        bg[by0:by1, wx + int(ww * 0.93):wx + int(ww * 0.99)] = (215, 165, 20)  # 青

        det = detect_game_client_rect(bg)
        self.assertIsNotNone(det, "必须识别出任意位置的游戏窗口")
        self.assertAlmostEqual(det[0], wx, delta=8)
        self.assertAlmostEqual(det[1], wy, delta=4)
        self.assertAlmostEqual(det[2], ww, delta=12)
        self.assertAlmostEqual(det[3], wh, delta=6)

        # 纯色无游戏画面 → 返回 None（零误报）
        blank = np.full((1080, 1920, 3), (40, 30, 80), dtype=np.uint8)
        self.assertIsNone(detect_game_client_rect(blank))

        # UvcFrameSource(auto_crop=True) 首帧自动锁定 crop 并输出 1366x768
        cap = _FakeVideoCapture([bg], delay_sec=0.002)
        with mock.patch("cv2.VideoCapture", return_value=cap):
            src = UvcFrameSource(
                device_index=0, auto_crop=True, output_size=(1366, 768),
                log=lambda *_: None,
            ).start()
            try:
                f = src.read_wait(2.0)
                st = src.stats()
            finally:
                src.close()
        self.assertIsNotNone(f)
        self.assertEqual(f.shape, (768, 1366, 3))
        self.assertTrue(st["auto_crop"])
        self.assertEqual(st["auto_crop_detected"], det)

        # CLI --capture-crop auto 解析
        ap = RG.build_parser()
        ns = ap.parse_args(["--capture-source", "uvc", "--capture-crop", "auto"])
        opts = RG.resolve_uvc_options(ns, {"client_size": [1366, 768]})
        self.assertTrue(opts["auto_crop"])
        self.assertEqual(opts["output_size"], (1366, 768))

    def test_a4_disconnect_returns_none_and_auto_reconnects(self):
        cap1 = _FakeVideoCapture([_solid(32, 48, 7)], delay_sec=0.003, fail_after=3)
        cap2 = _FakeVideoCapture([_solid(32, 48, 99)], delay_sec=0.005)
        caps = [cap1, cap2]
        opened_n = {"n": 0}
        cap1_done = threading.Event()

        def fake_vc(idx, backend=None):
            i = opened_n["n"]
            opened_n["n"] += 1
            if i == 0:
                return caps[0]
            return caps[1]

        orig_release = cap1.release

        def _release_hook():
            orig_release()
            cap1_done.set()

        cap1.release = _release_hook

        with mock.patch("cv2.VideoCapture", side_effect=fake_vc):
            src = UvcFrameSource(
                device_index=0, reconnect_sec=0.22, stale_sec=0.5,
                fail_reconnect_threshold=2, log=lambda *_: None,
            ).start()
            try:
                f1 = src.read_wait(2.0)
                self.assertIsNotNone(f1)
                self.assertEqual(int(f1[0, 0, 0]), 7)
                # 等第一段断线并释放旧句柄
                self.assertTrue(cap1_done.wait(2.0), "断线后必须释放旧采集句柄")
                time.sleep(0.05)
                # 重连等待期间 read() 必须返回 None 且 stale=True
                self.assertIsNone(src.read(), "断线重连期间 read() 必须返回 None")
                st_mid = src.stats()
                self.assertTrue(st_mid["stale"])
                self.assertGreaterEqual(st_mid["reconnects"], 1)
                self.assertTrue(st_mid["last_error"])
                # 等待重连到 cap2 并产出新帧
                f2 = src.read_wait(2.0)
                self.assertIsNotNone(f2, "重连后必须恢复出帧")
                self.assertEqual(int(f2[0, 0, 0]), 99)
                st_end = src.stats()
            finally:
                src.close()

        self.assertGreaterEqual(opened_n["n"], 2)
        self.assertTrue(cap1.released)
        self.assertTrue(cap2.released)
        self.assertGreaterEqual(st_end["reconnects"], 1)
        self.assertFalse(st_end["stale"])

    def test_a5_read_wait_timeout_when_device_fails_to_open(self):
        bad_cap = _FakeVideoCapture([], opened=False)
        with mock.patch("cv2.VideoCapture", return_value=bad_cap):
            src = UvcFrameSource(
                device_index=9, reconnect_sec=0.1, log=lambda *_: None,
            ).start()
            try:
                f = src.read_wait(0.25)
                st = src.stats()
            finally:
                src.close()
        self.assertIsNone(f)
        self.assertTrue(st["stale"])
        self.assertEqual(st["age_sec"], -1.0)
        self.assertIn("open", st["last_error"])

    def test_a6_parse_crop_validation(self):
        self.assertIsNone(parse_crop(None))
        self.assertIsNone(parse_crop(""))
        self.assertIsNone(parse_crop([]))
        self.assertEqual(parse_crop("10,20,1366,768"), (10, 20, 1366, 768))
        self.assertEqual(parse_crop("10，20，1366，768"), (10, 20, 1366, 768))
        self.assertEqual(parse_crop([0, 0, 1280, 720]), (0, 0, 1280, 720))
        for bad in ("1,2,3", "0,0,0,768", "-1,0,100,100", "a,b,c,d", 123):
            with self.assertRaises(ValueError):
                parse_crop(bad)


# ================================================================ B
class RemoteScreenCaptureCompatTest(unittest.TestCase):
    """B. RemoteScreenCapture 同时兼容 TcpFrameSource 与 UvcFrameSource。"""

    def test_b1_wraps_uvc_frame_source(self):
        cap_dev = _FakeVideoCapture([_solid(120, 200, 55)], delay_sec=0.005)
        with mock.patch("cv2.VideoCapture", return_value=cap_dev):
            uvc = UvcFrameSource(device_index=0, log=lambda *_: None).start()
            self.assertIsNotNone(uvc.read_wait(2.0))
            rsc = RemoteScreenCapture(uvc, log=lambda *_: None)
            try:
                f1 = rsc.capture_frame()
                self.assertIsNotNone(f1)
                self.assertEqual(f1.shape, (120, 200, 3))
                self.assertEqual(rsc.frame_seq, 1)
                f_roi = rsc.capture_frame(roi_box=(10, 20, 50, 40))
                self.assertEqual(f_roi.shape, (40, 50, 3))
                self.assertEqual(rsc.frame_seq, 2)
                self.assertIsNone(rsc.capture_visible_client())
                self.assertTrue(rsc.rebind_window(123))
            finally:
                rsc.release()
        self.assertTrue(cap_dev.released, "RemoteScreenCapture.release() 必须释放底层 UvcFrameSource")


# ================================================================ C
class CliAndWebPassthroughTest(unittest.TestCase):
    """C. run_grind.py CLI 解析 + config.json + web/runtime_engine.py 双机参数透传。"""

    def test_c1_run_grind_parser_supports_uvc(self):
        ap = RG.build_parser()
        ns = ap.parse_args([
            "--capture-source", "uvc",
            "--uvc-index", "1",
            "--uvc-size", "1920x1080",
            "--uvc-fps", "60",
            "--uvc-fourcc", "MJPG",
            "--capture-crop", "12,34,1366,768",
            "--input-sink", "serial",
            "--serial-port", "COM5",
            "--dry-run",
        ])
        self.assertEqual(ns.capture_source, "uvc")
        self.assertEqual(ns.uvc_index, 1)
        self.assertEqual(ns.uvc_size, "1920x1080")
        self.assertEqual(ns.uvc_fps, 60)
        self.assertEqual(ns.uvc_fourcc, "MJPG")
        self.assertEqual(ns.capture_crop, "12,34,1366,768")
        self.assertEqual(ns.input_sink, "serial")
        self.assertEqual(ns.serial_port, "COM5")

        opts = RG.resolve_uvc_options(ns, {})
        self.assertEqual(opts["device_index"], 1)
        self.assertEqual((opts["width"], opts["height"]), (1920, 1080))
        self.assertEqual(opts["fps"], 60)
        self.assertEqual(opts["fourcc"], "MJPG")
        self.assertEqual(opts["crop"], (12, 34, 1366, 768))

    def test_c2_uvc_options_cli_overrides_config_including_index_zero(self):
        ap = RG.build_parser()
        cfg = {
            "uvc": {
                "device_index": 3,
                "width": 1280,
                "height": 720,
                "fps": 30,
                "fourcc": "YUY2",
                "crop": [1, 2, 640, 480],
                "buffersize": 2,
            }
        }
        # 未传 CLI → 全部取 config.uvc
        ns_default = ap.parse_args(["--capture-source", "uvc"])
        o1 = RG.resolve_uvc_options(ns_default, cfg)
        self.assertEqual(o1["device_index"], 3)
        self.assertEqual((o1["width"], o1["height"]), (1280, 720))
        self.assertEqual(o1["fps"], 30)
        self.assertEqual(o1["fourcc"], "YUY2")
        self.assertEqual(o1["crop"], (1, 2, 640, 480))
        self.assertEqual(o1["buffersize"], 2)

        # CLI 显式传 --uvc-index 0 必须能覆盖 config.uvc.device_index=3
        ns_zero = ap.parse_args(["--capture-source", "uvc", "--uvc-index", "0", "--uvc-size", "1366x768"])
        o2 = RG.resolve_uvc_options(ns_zero, cfg)
        self.assertEqual(o2["device_index"], 0)
        self.assertEqual((o2["width"], o2["height"]), (1366, 768))

    def test_c3_invalid_uvc_size_raises(self):
        for bad in ("1920", "0x1080", "abc", "1920x-10"):
            with self.assertRaises(ValueError):
                RG.parse_uvc_size(bad)

    def test_c4_config_json_has_uvc_section(self):
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fp:
            cfg = json.load(fp)
        self.assertIn("uvc", cfg)
        uvc = cfg["uvc"]
        for k in ("device_index", "width", "height", "fps", "fourcc", "crop"):
            self.assertIn(k, uvc, f"config.uvc 缺少键 {k}")

    def test_c5_web_runtime_engine_passthrough_dual_args(self):
        dual_cfg = {
            "capture_source": "uvc",
            "input_sink": "serial",
            "uvc": {
                "device_index": 1,
                "width": 1920,
                "height": 1080,
                "fps": 60,
                "fourcc": "MJPG",
                "crop": [10, 20, 1366, 768],
            },
            "serial": {"port": "COM4", "baud": 921600},
            "last_map_id": "101000000",
            "web_hotkey_enabled": False,
        }
        got_args = RE.build_dual_machine_args(dual_cfg)
        self.assertIn("--capture-source", got_args)
        self.assertEqual(got_args[got_args.index("--capture-source") + 1], "uvc")
        self.assertEqual(got_args[got_args.index("--uvc-index") + 1], "1")
        self.assertEqual(got_args[got_args.index("--uvc-size") + 1], "1920x1080")
        self.assertEqual(got_args[got_args.index("--uvc-fps") + 1], "60")
        self.assertEqual(got_args[got_args.index("--uvc-fourcc") + 1], "MJPG")
        self.assertEqual(got_args[got_args.index("--capture-crop") + 1], "10,20,1366,768")
        self.assertEqual(got_args[got_args.index("--input-sink") + 1], "serial")
        self.assertEqual(got_args[got_args.index("--serial-port") + 1], "COM4")
        self.assertEqual(got_args[got_args.index("--serial-baud") + 1], "921600")

        # 端到端验证 RuntimeEngine._start()（不写 config.json，不启真进程）
        started = {}

        class _FakePopen:
            def __init__(self, cmd, **kw):
                started["cmd"] = list(cmd)
                self.stdout = iter([])
                self.pid = 99999

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        mem_cfg = dict(dual_cfg, grind={"mode": "patrol"})
        eng = RE.RuntimeEngine(dict(mem_cfg))
        with mock.patch.object(RE, "load_config", return_value=dict(mem_cfg)), \
             mock.patch.object(RE, "save_config"), \
             mock.patch.object(RE.subprocess, "Popen", _FakePopen):
            res = eng._start({"seconds": "10", "dry_run": True})
        self.assertTrue(res.get("ok"), str(res))
        cmd = started.get("cmd") or []
        self.assertIn("--capture-source", cmd)
        self.assertIn("uvc", cmd)
        self.assertIn("--capture-crop", cmd)
        self.assertIn("10,20,1366,768", cmd)
        self.assertIn("--input-sink", cmd)
        self.assertIn("serial", cmd)
        self.assertIn("--serial-port", cmd)
        self.assertIn("COM4", cmd)


# ================================================================ D
class BoundaryIsolationTest(unittest.TestCase):
    """D. 静态隔离：frame_source.py 无本地抓屏/合成输入/内存读取/SHM 创建，run_grind 短路且清理。"""

    @staticmethod
    def _code_only(path: str) -> str:
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        out = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in (tokenize.COMMENT, tokenize.STRING):
                out.append(" " * len(tok.string))
            else:
                out.append(tok.string)
        return "".join(out)

    def test_d1_frame_source_no_banned_apis(self):
        code = self._code_only(os.path.join(ROOT, "src", "net", "frame_source.py"))
        for bad in ("BitBlt", "PrintWindow", "ImageGrab", "SendInput",
                    "PostMessage", "SetCursorPos", "keybd_event", "ReadProcessMemory"):
            self.assertNotIn(bad, code, f"frame_source.py 不得使用 {bad}")
        self.assertIn("setNumThreads", code, "UVC 采集入口必须调用 cv2.setNumThreads(1)")

    def test_d2_run_grind_uvc_short_circuits_and_closes_in_finally(self):
        with open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8") as fp:
            src = fp.read()
        i_uvc = src.find('_cap_mode == "uvc"')
        i_wm = src.find("wm = WindowManager(")
        self.assertGreater(i_uvc, 0)
        self.assertGreater(i_wm, i_uvc, "uvc 分支必须先于本地 WindowManager 构造")
        i_fin = src.index("finally:")
        self.assertGreater(src.find("remote_src.close()", i_fin), i_fin,
                           "finally 必须释放采集卡 remote_src.close()")
        self.assertGreater(src.find("release_all_keys", i_fin), i_fin,
                           "finally 必须调用 release_all_keys")


if __name__ == "__main__":
    unittest.main(verbosity=2)
