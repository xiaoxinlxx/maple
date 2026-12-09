"""C-313 离线单元测试：OverrideServer 诊断日志、弹窗守护 2 帧防抖与遥测接管态透传。"""
from __future__ import annotations

import json
import socket
import time
import unittest
from types import SimpleNamespace

import numpy as np

from src.engine.grind_bot import VisionWorker
from src.net.override_server import OverrideServer
from tools.run_grind import _telemetry_payload
from web.runtime_engine import RuntimeEngine


class _DummySink:
    def __init__(self):
        self.events = []

    def mouse_move(self, dx, dy):
        self.events.append(("MM", dx, dy))

    def mouse_button(self, button, down):
        self.events.append(("MB" if down else "MU", button))

    def release_all_keys(self):
        self.events.append(("RA",))


class TestC313OverrideDiagAndTelemetry(unittest.TestCase):
    def test_override_server_logs_connect_reject_and_disconnect(self):
        logs = []
        sink = _DummySink()
        srv = OverrideServer(sink, host="127.0.0.1", port=0, log=logs.append).start()
        try:
            with socket.create_connection(("127.0.0.1", srv.bound_port), timeout=2.0) as s:
                s.settimeout(2.0)
                f = s.makefile("r", encoding="utf-8")
                # 1. bad_json
                s.sendall(b"{bad\n")
                r1 = json.loads(f.readline())
                self.assertEqual(r1["code"], "bad_json")
                # 2. not_active
                s.sendall(b'{"op":"move_rel","dx":5,"dy":5}\n')
                r2 = json.loads(f.readline())
                self.assertEqual(r2["code"], "not_active")
                # 3. start + unknown_op + end
                s.sendall(b'{"op":"start","game_type":"liedetect","phase":"COUNTDOWN"}\n')
                self.assertTrue(json.loads(f.readline())["ok"])
                s.sendall(b'{"op":"bogus_op"}\n')
                r3 = json.loads(f.readline())
                self.assertEqual(r3["code"], "unknown_op")
                s.sendall(b'{"op":"end"}\n')
                self.assertTrue(json.loads(f.readline())["ok"])
            # 等待服务端断开日志落齐
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not any("已断开" in x for x in logs):
                time.sleep(0.02)
        finally:
            srv.stop()

        joined = "\n".join(logs)
        self.assertIn("已连接", joined)
        self.assertIn("bad_json", joined)
        self.assertIn("not_active", joined)
        self.assertIn("unknown_op", joined)
        self.assertIn("已断开", joined)

    def test_dialog_guard_requires_two_consecutive_frames(self):
        v = VisionWorker.__new__(VisionWorker)
        v.log = lambda _m: None
        v._dialog_hits = 0
        v._dialog_need_esc = False
        v._dialog_next_esc = 0.0
        v._dialog_total = 0

        white = np.full((768, 1366, 3), 255, dtype=np.uint8)
        dark = np.zeros((768, 1366, 3), dtype=np.uint8)

        # 单帧白闪不得触发 ESC
        self.assertTrue(v._dialog_guard_once(white, 10.0))
        self.assertFalse(v._dialog_need_esc)

        # 中间插一帧暗画面 → 计数归零
        self.assertFalse(v._dialog_guard_once(dark, 10.1))
        self.assertEqual(v._dialog_hits, 0)
        self.assertFalse(v._dialog_need_esc)

        # 连续 2 帧白底弹窗 → 触发 ESC
        self.assertTrue(v._dialog_guard_once(white, 10.2))
        self.assertFalse(v._dialog_need_esc)
        self.assertTrue(v._dialog_guard_once(white, 10.3))
        self.assertTrue(v._dialog_need_esc)
        self.assertEqual(v._dialog_total, 1)

    def test_telemetry_payload_and_web_merge_expose_override_state(self):
        snap = SimpleNamespace(
            world_x=100.0, world_y=-200.0, map_platform_id=1,
            locate_ok=True, hp_ratio=0.9, mp_ratio=0.8,
            monsters=[], anchor_source="nametag", infer_ms=10.0,
        )
        ctrl = SimpleNamespace(facing="right", state="OVERRIDE", _potion_guard=None)
        payload = _telemetry_payload(
            snap=snap,
            control=ctrl,
            fps=40.0,
            elapsed=12.3,
            map_id="101000000",
            lease_state=(True, True),
            ocr_state=None,
            extra={
                "override_game_type": "liedetect",
                "override_phase": "ACTIVE",
                "override_started_at": 1700000000.0,
            },
            preview_stats={"encoded": 5},
        )
        self.assertTrue(payload["override_active"])
        self.assertTrue(payload["preview"]["override"])
        self.assertEqual(payload["override_game_type"], "liedetect")
        self.assertEqual(payload["override_phase"], "ACTIVE")

        # 验证 RuntimeEngine._merge_telemetry 把回环接管态合并到 Web 快照
        eng = RuntimeEngine.__new__(RuntimeEngine)
        eng.cfg = {"live_telemetry": {"enabled": True}}
        st = {
            "override_active": False,
            "override_game_type": "",
            "override_phase": "",
            "override_started_at": 0.0,
            "map_id": "101000000",
        }
        eng.telemetry = lambda: dict(payload)
        eng._merge_telemetry(st)

        self.assertTrue(st["override_active"])
        self.assertEqual(st["override_game_type"], "liedetect")
        self.assertEqual(st["override_phase"], "ACTIVE")
        self.assertEqual(st["override_started_at"], 1700000000.0)

    def test_app_js_calls_apply_override_before_early_return(self):
        """C-314 防回退：pullState() 必须在 if (APP.override) return 之前调用 applyOverride。"""
        import os
        app_js = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "web", "static", "app.js",
        )
        with open(app_js, encoding="utf-8") as fh:
            src = fh.read()
        idx_fn = src.index("async function pullState()")
        body = src[idx_fn : idx_fn + 900]
        i_apply = body.index("applyOverride(!!st.override_active, st);")
        i_ret = body.index("if (APP.override) return;")
        self.assertLess(i_apply, i_ret, "applyOverride 必须在早退前执行，否则接管结束无法自动退出卡片")


if __name__ == "__main__":
    unittest.main()
