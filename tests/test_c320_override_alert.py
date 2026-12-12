"""test_c320_override_alert.py —— C-320（D-267）接管提示音

对照 AGENTS §5「控制线程永不等待」与 C-309 的锁序 DAG：
`OverrideServer._notify_change()` 可能在持 `_state_lock` 的路径上被调用，
所以提示音必须是「边沿判断 + daemon 线程」，绝不能在回调里 `winsound.Beep`。

覆盖：
  A. 边沿语义：False→True 只响一次；True→True 不重复；False→False 不响；再来一次会再响
  B. 关闭开关：完全不出声，但边沿状态照常维护
  C. 非阻塞：回调立即返回（<50ms），即使播放要 300ms
  D. 异常静默：播放抛异常不外泄，只记 last_error
  E. 播放策略：配了 wav 用 PlaySound；wav 不存在回退 Beep 三连；无 wav 直接 Beep
  F. 接线：run_grind 的 CLI 三态互斥、回调里调用 on_change、config 有 alert 键

运行：`.venv/Scripts/python.exe -m unittest tests.test_c320_override_alert -v`
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core.override_alert import OverrideAlert   # noqa: E402


class _Recorder:
    """假播放器：记录调用次数，可选阻塞时长/抛异常。"""

    def __init__(self, delay: float = 0.0, boom: bool = False):
        self.calls = 0
        self.delay = delay
        self.boom = boom

    def __call__(self):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.boom:
            raise RuntimeError("speaker on fire")


def _wait(pred, timeout: float = 2.0, step: float = 0.01) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


# ================================================================ A
class EdgeSemanticsTest(unittest.TestCase):
    def test_a1_rising_edge_fires_once(self):
        rec = _Recorder()
        a = OverrideAlert(enabled=True, player=rec)
        self.assertTrue(a.on_change(True))
        self.assertTrue(_wait(lambda: rec.calls == 1))
        self.assertEqual(a.status()["triggered"], 1)

    def test_a2_repeated_active_does_not_refire(self):
        rec = _Recorder()
        a = OverrideAlert(enabled=True, player=rec)
        a.on_change(True)
        self.assertTrue(_wait(lambda: rec.calls == 1))
        for _ in range(5):
            self.assertFalse(a.on_change(True), "True→True 不得再响")
        time.sleep(0.1)
        self.assertEqual(rec.calls, 1)
        self.assertEqual(a.status()["suppressed"], 5)

    def test_a3_false_does_nothing_then_rearms(self):
        rec = _Recorder()
        a = OverrideAlert(enabled=True, player=rec)
        self.assertFalse(a.on_change(False))
        time.sleep(0.05)
        self.assertEqual(rec.calls, 0)
        a.on_change(True)
        self.assertTrue(_wait(lambda: rec.calls == 1))
        self.assertFalse(a.on_change(False))          # 结束不响
        a.on_change(True)                            # 下一局再响
        self.assertTrue(_wait(lambda: rec.calls == 2))

    def test_a4_reset_rearms_after_active(self):
        rec = _Recorder()
        a = OverrideAlert(enabled=True, player=rec)
        a.on_change(True)
        self.assertTrue(_wait(lambda: rec.calls == 1))
        a.reset()                                    # 边沿清零（不打断正在播的那一声）
        self.assertTrue(a.on_change(True))
        self.assertTrue(_wait(lambda: rec.calls == 2))


# ================================================================ B
class DisabledTest(unittest.TestCase):
    def test_b1_disabled_never_plays(self):
        rec = _Recorder()
        a = OverrideAlert(enabled=False, player=rec)
        self.assertFalse(a.on_change(True))
        time.sleep(0.15)
        self.assertEqual(rec.calls, 0)
        st = a.status()
        self.assertFalse(st["enabled"])
        self.assertEqual(st["triggered"], 0)

    def test_b2_disabled_still_tracks_state(self):
        rec = _Recorder()
        a = OverrideAlert(enabled=False, player=rec)
        a.on_change(True)
        self.assertTrue(a.status()["last_active"])
        a.on_change(False)
        self.assertFalse(a.status()["last_active"])


# ================================================================ C
class NonBlockingTest(unittest.TestCase):
    def test_c1_callback_returns_immediately(self):
        rec = _Recorder(delay=0.30)
        a = OverrideAlert(enabled=True, player=rec)
        t0 = time.perf_counter()
        self.assertTrue(a.on_change(True, {"op": "start"}))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.05, f"回调耗时 {elapsed*1000:.1f}ms，必须 <50ms（不得阻塞 24910 应答）")
        # 注意：不在此处断言 rec.calls==0 —— daemon 线程可能已经抢到调度，断言会变成竞态；
        # 真正要守的是"回调自身不等播放"（上面的 <50ms）与"最终确实响了"（下面这行）。
        self.assertTrue(_wait(lambda: rec.calls == 1, timeout=2.0), "后台线程最终要真的响")

    def test_c2_play_thread_is_daemon(self):
        rec = _Recorder(delay=0.2)
        a = OverrideAlert(enabled=True, player=rec)
        a.on_change(True)
        self.assertTrue(_wait(lambda: rec.calls == 1))
        t = a._thread
        self.assertIsNotNone(t)
        self.assertTrue(t.daemon, "必须 daemon，否则进程退出会被一声提示音拖住")


# ================================================================ D
class SilentFailureTest(unittest.TestCase):
    def test_d1_player_exception_is_swallowed(self):
        rec = _Recorder(boom=True)
        a = OverrideAlert(enabled=True, player=rec)
        self.assertTrue(a.on_change(True))            # 不抛
        self.assertTrue(_wait(lambda: rec.calls == 1))
        self.assertTrue(_wait(lambda: bool(a.status()["last_error"])))
        self.assertIn("speaker on fire", a.status()["last_error"])

    def test_d2_missing_winsound_is_swallowed(self):
        saved = sys.modules.pop("winsound", None)
        sys.modules["winsound"] = None                # 模拟"导入了但不可用"
        try:
            a = OverrideAlert(enabled=True)
            self.assertTrue(a.on_change(True))
            self.assertTrue(_wait(lambda: bool(a.status()["last_error"])), a.status())
        finally:
            if saved is not None:
                sys.modules["winsound"] = saved
            else:
                sys.modules.pop("winsound", None)


# ================================================================ E
class PlaybackPolicyTest(unittest.TestCase):
    def _fake_winsound(self):
        calls = {"play": [], "beep": []}

        class _W(types.ModuleType):
            SND_FILENAME = 0x00020000

            def PlaySound(self, path, flags):     # noqa: N802
                calls["play"].append((path, flags))

            def Beep(self, freq, ms):             # noqa: N802
                calls["beep"].append((freq, ms))

        return _W("winsound"), calls

    def test_e1_beep_triplet_without_wav(self):
        fake, calls = self._fake_winsound()
        saved = sys.modules.get("winsound")
        sys.modules["winsound"] = fake
        try:
            a = OverrideAlert(enabled=True, beep_times=3, beep_ms=20, beep_gap_s=0.0)
            a.on_change(True)
            self.assertTrue(_wait(lambda: len(calls["beep"]) == 3))
            self.assertEqual(len(calls["play"]), 0)
            self.assertEqual([c[1] for c in calls["beep"]], [20, 20, 20])
        finally:
            if saved is not None:
                sys.modules["winsound"] = saved
            else:
                sys.modules.pop("winsound", None)

    def test_e2_configured_wav_uses_playsound(self):
        fake, calls = self._fake_winsound()
        wav = os.path.join(ROOT, "config.json")      # 仓库里确实存在的任意文件（只为走"有 wav 分支"）
        saved = sys.modules.get("winsound")
        sys.modules["winsound"] = fake
        try:
            a = OverrideAlert(enabled=True, wav_path=wav)
            a.on_change(True)
            self.assertTrue(_wait(lambda: len(calls["play"]) == 1))
            self.assertEqual(calls["play"][0][1], fake.SND_FILENAME)
            self.assertEqual(len(calls["beep"]), 0)
        finally:
            if saved is not None:
                sys.modules["winsound"] = saved
            else:
                sys.modules.pop("winsound", None)

    def test_e3_missing_wav_falls_back_to_beep(self):
        fake, calls = self._fake_winsound()
        logs = []
        saved = sys.modules.get("winsound")
        sys.modules["winsound"] = fake
        try:
            a = OverrideAlert(enabled=True, wav_path="no/such/file.wav",
                              beep_times=2, beep_ms=20, beep_gap_s=0.0, log=logs.append)
            a.on_change(True)
            self.assertTrue(_wait(lambda: len(calls["beep"]) == 2))
            self.assertEqual(len(calls["play"]), 0)
            self.assertTrue(any("wav 不存在" in m for m in logs), logs)
            # 只提示一次
            a.on_change(False)
            a.on_change(True)
            self.assertTrue(_wait(lambda: len(calls["beep"]) == 4))
            self.assertEqual(sum(1 for m in logs if "wav 不存在" in m), 1)
        finally:
            if saved is not None:
                sys.modules["winsound"] = saved
            else:
                sys.modules.pop("winsound", None)


# ================================================================ F
class WiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8") as fp:
            cls.src = fp.read()

    def test_f1_callback_calls_on_change(self):
        self.assertIn("from src.core.override_alert import OverrideAlert", self.src)
        fn = self.src[self.src.index("def _on_override_change"):]
        fn = fn[:fn.index("def ", 10)] if "def " in fn[10:] else fn
        self.assertIn("_alert.on_change(bool(active), meta)", fn,
                      "接管回调必须先触发提示音（且用 try 包住）")

    def test_f2_cli_three_state_mutex(self):
        from tools.run_grind import build_parser
        ap = build_parser()
        ns = ap.parse_args([])
        self.assertIsNone(ns.override_alert, "默认不覆盖配置")
        self.assertTrue(ap.parse_args(["--override-alert"]).override_alert)
        self.assertFalse(ap.parse_args(["--no-override-alert"]).override_alert)
        with self.assertRaises(SystemExit):
            ap.parse_args(["--override-alert", "--no-override-alert"])
        self.assertEqual(ap.parse_args(["--override-alert-wav", "a.wav"]).override_alert_wav, "a.wav")

    def test_f3_config_defaults(self):
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fp:
            cfg = json.load(fp)
        ov = cfg.get("override_server") or {}
        self.assertTrue(ov.get("alert_enabled"), "默认开启")
        self.assertEqual(ov.get("alert_wav"), "")
        self.assertNotIn("enabled", ov, "不得写入 enabled 键（会改变双机默认开启语义）")

    def test_f4_config_fallback_in_source(self):
        self.assertIn('_ov_cfg.get("alert_enabled", True)', self.src)
        self.assertIn('_ov_cfg.get("alert_wav")', self.src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
