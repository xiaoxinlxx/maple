"""test_c302_skill_phase567.py —— C-302（D-250）：SKILL.md Phase 5/6/7 落地验收

覆盖：
  A. Phase 5 §1：`find_best_aoe_stand_x()` 1D 扫描线群攻聚类站位（对称/单向/围栏钳位/
     过滤死怪与屏蔽区与异层/最少位移平局决胜）；
  B. Phase 6 §1：`OverrideServer` / `KvmOverrideMover` / `px_to_hid16`（仅回环绑定、
     ping/start/heartbeat/move_px/mouse_down/click/release_all/end、not_active/not_owner、
     抢占递增 session_seq、60Hz noreply 合并、断连自动全松、TTL 看门狗自动恢复）；
  C. Phase 7：Web UI「双机采集与硬件输出」卡片静态结构、`dualTouched` 守卫。

运行：`.venv/Scripts/python.exe -m unittest tests.test_c302_skill_phase567 -v`
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.engine.attack_range import AttackParams                    # noqa: E402
from src.engine.skill_select import find_best_aoe_stand_x           # noqa: E402
from src.net.override_server import OverrideServer, px_to_hid16     # noqa: E402


def _mob(cx: float, cy: float = 400.0, name: str = "slime", cid: int = 0, w: float = 40.0, h: float = 40.0):
    # 与 Detection.bbox 一致：(x, y, w, h)，脚底 y = y + h = cy
    return SimpleNamespace(
        center=(cx, cy - h / 2.0),
        bbox=(cx - w / 2.0, cy - h, w, h),
        name=name,
        cls_id=cid,
        score=0.9,
    )


# ================================================================ A
class SweepLineAoeTest(unittest.TestCase):
    """A. Phase 5 §1：1D 扫描线 find_best_aoe_stand_x。"""

    def test_a1_two_way_picks_max_cluster_closest_to_anchor(self):
        # 3 只怪聚在 500, 560, 620；1 只孤怪在 200；aoe front=150 two_way=True
        # 覆盖三只怪的合法站位区间 = [620-150, 500+150] = [470, 650]
        # 角色在 100 → 最少位移站位应恰好在 470.0
        mobs = [_mob(200), _mob(500), _mob(560), _mob(620)]
        aoe = AttackParams(front=150, back=150, up=100, down=100, two_way=True, min_targets=2)
        res = find_best_aoe_stand_x(mobs, aoe, anchor_x=100.0, anchor_y=400.0, frame_w=1366, min_targets=2)
        self.assertIsNotNone(res)
        sx, face, cnt = res
        self.assertEqual(cnt, 3)
        self.assertAlmostEqual(sx, 470.0, places=2)

    def test_a2_directional_finds_best_facing_and_stand_x(self):
        # 单向技能 front=120, back=10：怪在 600, 680；角色在 750 朝左可直接打或走近
        # 朝左时覆盖 600 与 680 的站位区间 = [680-10, 600+120] = [670, 720]，距 750 最近是 720
        mobs = [_mob(600), _mob(680)]
        aoe = AttackParams(front=120, back=10, up=100, down=100, two_way=False, min_targets=2)
        res = find_best_aoe_stand_x(mobs, aoe, anchor_x=750.0, anchor_y=400.0, facing="right", frame_w=1366, min_targets=2)
        self.assertIsNotNone(res)
        sx, face, cnt = res
        self.assertEqual(cnt, 2)
        self.assertEqual(face, "left")
        self.assertAlmostEqual(sx, 720.0, places=2)

    def test_a3_clamps_to_fence_bounds_and_rejects_unreachable(self):
        mobs = [_mob(900), _mob(960)]
        aoe = AttackParams(front=100, back=100, up=100, down=100, two_way=True, min_targets=2)
        # 合法覆盖区间 [860, 1000]；若围栏限制在 [100, 880] → 站位夹在 [860, 880]，距 500 最近是 860
        res = find_best_aoe_stand_x(mobs, aoe, anchor_x=500.0, x_min=100.0, x_max=880.0, min_targets=2)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[0], 860.0, places=2)
        # 若围栏限制在 [100, 750]，无法同时覆盖 2 只 → None
        res_none = find_best_aoe_stand_x(mobs, aoe, anchor_x=500.0, x_min=100.0, x_max=750.0, min_targets=2)
        self.assertIsNone(res_none)

    def test_a4_filters_dead_excluded_and_other_levels(self):
        mobs = [
            _mob(500, 400, name="slime_dying"),     # 死亡动画过滤
            _mob(520, 400, name="slime", cid=9),    # death_class_ids 过滤
            _mob(540, 400, name="slime"),           # 屏蔽区过滤
            _mob(550, 200, name="slime"),           # 异层过滤
            _mob(560, 400, name="slime"),           # 仅剩 1 只活怪
        ]
        aoe = AttackParams(front=150, back=150, up=100, down=100, two_way=True, min_targets=2)
        excl = [{"x": 530, "y": 350, "w": 30, "h": 80, "monster": True}]
        res = find_best_aoe_stand_x(
            mobs, aoe, anchor_x=500.0, anchor_y=400.0, level_band_px=70.0,
            exclusion_regions=excl, death_class_ids={9}, min_targets=2,
        )
        self.assertIsNone(res, "过滤死怪/屏蔽区/异层后仅剩 1 只，不得返回群攻站位")


# ================================================================ B
class _StubHidSink:
    def __init__(self):
        self.mouse_mode = "relative"
        self.events = []
        self.lock = threading.Lock()

    def move_px(self, x, y, w, h):
        with self.lock:
            self.events.append(("move_px", x, y, w, h))

    def mouse_button(self, btn, down):
        with self.lock:
            self.events.append(("btn", btn, down))

    def release_all_keys(self):
        with self.lock:
            self.events.append(("release_all",))

    def set_mouse_mode(self, mode):
        with self.lock:
            self.mouse_mode = mode
            self.events.append(("mouse_mode", mode))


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


class OverrideServerTest(unittest.TestCase):
    """B. Phase 6 §1：高优接管回环 TCP NDJSON 服务端。"""

    def test_b1_px_to_hid16_and_loopback_guard(self):
        self.assertLess(px_to_hid16(0, 1366), -32700)
        self.assertGreater(px_to_hid16(1365, 1366), 32700)
        self.assertLessEqual(abs(px_to_hid16(682.5, 1366)), 30)
        for bad in ((float("nan"), 100), (10, 0), (10, -5)):
            with self.assertRaises(ValueError):
                px_to_hid16(*bad)
        with self.assertRaises(ValueError):
            OverrideServer(_StubHidSink(), host="0.0.0.0", port=0)

    def test_b2_protocol_ownership_coalescing_and_takeover(self):
        sink = _StubHidSink()
        changes = []
        srv = OverrideServer(
            sink, host="127.0.0.1", port=0,
            on_override_change=lambda a, m: changes.append((a, m)),
            watchdog_interval_sec=0.02,
        ).start()
        c1 = c2 = None
        try:
            c1 = _NdjsonClient(srv.bound_port)
            r_ping = c1.send({"id": 1, "op": "ping"})
            self.assertTrue(r_ping["ok"])
            self.assertEqual(r_ping["id"], 1)
            self.assertFalse(r_ping["active"])

            # 未激活拒绝控制
            r_no = c1.send({"id": 2, "op": "click", "button": "left"})
            self.assertFalse(r_no["ok"])
            self.assertEqual(r_no["code"], "not_active")

            # 启动接管
            r_st = c1.send({"id": 3, "op": "start", "ttl_ms": 2000, "mouse_mode": "absolute",
                            "game_type": "rune", "phase": "arrows"})
            self.assertTrue(r_st["ok"])
            self.assertEqual(r_st["session_seq"], 1)
            self.assertTrue(srv.override_active)
            self.assertIn(("release_all",), sink.events)
            self.assertEqual(sink.mouse_mode, "absolute")

            # 非持有者控制被拒
            c2 = _NdjsonClient(srv.bound_port)
            r_un = c2.send({"id": 4, "op": "click", "button": "left"})
            self.assertFalse(r_un["ok"])
            self.assertEqual(r_un["code"], "not_owner")

            # 60Hz noreply move_px 合并 + click 先 flush
            for i in range(25):
                c1.send({"op": "move_px", "x": 100 + i * 5, "y": 200, "width": 1366, "height": 768,
                         "noreply": True}, expect_reply=False)
            r_clk = c1.send({"id": 5, "op": "click", "button": "left"})
            self.assertTrue(r_clk["ok"])
            self.assertIn(("btn", "left", True), sink.events)
            self.assertIn(("btn", "left", False), sink.events)

            # c1 按住左键后，c2 用 start 干净抢占 → 必须松开旧持有者的左键并递增 session_seq
            c1.send({"id": 6, "op": "mouse_down", "button": "left"})
            r_take = c2.send({"id": 7, "op": "start", "ttl_ms": 1500})
            self.assertTrue(r_take["ok"])
            self.assertEqual(r_take["session_seq"], 2)
            # 确认恢复后 end 清理
            r_end = c2.send({"id": 8, "op": "end"})
            self.assertTrue(r_end["ok"])
            self.assertFalse(srv.override_active)
            self.assertEqual(sink.mouse_mode, "relative")
            self.assertTrue(any(not a for a, _ in changes))
        finally:
            if c1:
                c1.close()
            if c2:
                c2.close()
            srv.stop()

    def test_b3_disconnect_auto_releases_and_resumes(self):
        sink = _StubHidSink()
        resumed = threading.Event()
        srv = OverrideServer(
            sink, host="127.0.0.1", port=0,
            on_override_change=lambda a, m: resumed.set() if not a else None,
            watchdog_interval_sec=0.02,
        ).start()
        try:
            c = _NdjsonClient(srv.bound_port)
            self.assertTrue(c.send({"op": "start", "ttl_ms": 5000})["ok"])
            self.assertTrue(c.send({"op": "mouse_down", "button": "right"})["ok"])
            # 模拟客户端崩溃断连（未发 end）
            c.close()
            self.assertTrue(resumed.wait(1.5), "断连后必须自动清理并触发恢复回调")
            self.assertFalse(srv.override_active)
            self.assertIn(("btn", "right", False), sink.events)
            self.assertGreaterEqual(srv.status()["stats"]["disconnect_cleanups"], 1)
        finally:
            srv.stop()

    def test_b4_ttl_watchdog_auto_expires(self):
        sink = _StubHidSink()
        resumed = threading.Event()
        srv = OverrideServer(
            sink, host="127.0.0.1", port=0,
            on_override_change=lambda a, m: resumed.set() if not a else None,
            watchdog_interval_sec=0.02,
        ).start()
        c = None
        try:
            c = _NdjsonClient(srv.bound_port)
            # ttl_ms 夹紧到 500ms
            r = c.send({"op": "start", "ttl_ms": 100})
            self.assertEqual(r["ttl_ms"], 500)
            self.assertTrue(c.send({"op": "mouse_down", "button": "left"})["ok"])
            self.assertTrue(resumed.wait(1.5), "TTL 到期后看门狗必须自动释放并恢复")
            self.assertFalse(srv.override_active)
            self.assertIn(("btn", "left", False), sink.events)
            self.assertGreaterEqual(srv.status()["stats"]["ttl_expiries"], 1)
        finally:
            if c:
                c.close()
            srv.stop()


# ================================================================ C
class WebDualCardStaticTest(unittest.TestCase):
    """C. Phase 7：Web UI 双机采集与硬件输出配置卡片静态检查。"""

    def test_c1_html_and_js_have_dual_machine_controls(self):
        with open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8") as f:
            html = f.read()
        with open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8") as f:
            js = f.read()
        for cid in ("inCaptureSource", "inUvcIndex", "inUvcWidth", "inUvcHeight",
                    "inUvcFps", "inUvcFourcc", "inUvcAutoCrop", "inUvcCrop", "inInputSink",
                    "inSerialPort", "inSerialBaud", "btnDualSave"):
            self.assertIn(f'id="{cid}"', html, f"index.html 缺少 #{cid}")
            self.assertIn(f"#{cid}", js, f"app.js 缺少 #{cid} 绑定")
        self.assertIn("dualTouched", js)
        self.assertIn("auto_crop", js)
        self.assertIn("双机采集与硬件输出", html)

    def test_c2_uvc_auto_crop_update_snapshot_and_cli_args(self):
        from unittest import mock
        from web import runtime_engine as RE

        mem = {
            "grind": {},
            "capture_source": "uvc",
            "input_sink": "serial",
            "uvc": {"device_index": 0, "width": 1920, "height": 1080, "fps": 60,
                    "fourcc": "MJPG", "auto_crop": True, "crop": [345, 208, 1229, 768]},
            "serial": {"port": "COM3", "baud": 921600},
            "web_hotkey_enabled": False,
        }
        saved = {}

        def _fake_save(c):
            saved["cfg"] = dict(c)
            mem.clear()
            mem.update(c)

        eng = RE.RuntimeEngine(dict(mem))
        with mock.patch.object(RE, "load_config", side_effect=lambda: dict(mem)), \
             mock.patch.object(RE, "save_config", side_effect=_fake_save):
            # 1) 初始 snapshot 含 auto_crop=True
            st0 = eng.snapshot()
            self.assertIs(st0["uvc"].get("auto_crop"), True)

            # 2) 通过 update_params 关闭 auto_crop 并持久化
            r_off = eng._update_params({"uvc": {"auto_crop": False, "crop": "10,20,1366,768"}})
            self.assertTrue(r_off["ok"])
            self.assertIn("uvc", r_off["changed"])
            self.assertIs(saved["cfg"]["uvc"]["auto_crop"], False)
            self.assertEqual(saved["cfg"]["uvc"]["crop"], [10, 20, 1366, 768])
            self.assertIs(eng.snapshot()["uvc"]["auto_crop"], False)

            # 3) 再切回 auto_crop=True 并清空 crop
            r_on = eng._update_params({"uvc": {"auto_crop": True, "crop": None}})
            self.assertTrue(r_on["ok"])
            self.assertIs(saved["cfg"]["uvc"]["auto_crop"], True)
            self.assertIsNone(saved["cfg"]["uvc"]["crop"])

        # 4) build_dual_machine_args 透传行为校验
        args_auto = RE.build_dual_machine_args({
            "capture_source": "uvc",
            "uvc": {"device_index": 0, "auto_crop": True, "crop": [345, 208, 1229, 768]},
        })
        self.assertIn("--capture-crop", args_auto)
        self.assertEqual(args_auto[args_auto.index("--capture-crop") + 1], "auto")

        args_manual = RE.build_dual_machine_args({
            "capture_source": "uvc",
            "uvc": {"device_index": 0, "auto_crop": False, "crop": [345, 208, 1229, 768]},
        })
        self.assertIn("--capture-crop", args_manual)
        self.assertEqual(args_manual[args_manual.index("--capture-crop") + 1], "345,208,1229,768")

        args_none = RE.build_dual_machine_args({
            "capture_source": "uvc",
            "uvc": {"device_index": 0, "auto_crop": False, "crop": None},
        })
        self.assertNotIn("--capture-crop", args_none)

        args_legacy_str = RE.build_dual_machine_args({
            "capture_source": "uvc",
            "uvc": {"device_index": 0, "auto_crop": False, "crop": "auto"},
        })
        self.assertNotIn("--capture-crop", args_legacy_str)


class LiveFixRegressionTest(unittest.TestCase):
    """D. C-303 真机联调揪出的两处回归防护（窄台围栏防倒置 + 弓手缺 melee_push 不崩溃）。"""

    def test_d1_narrow_platform_fence_never_inverts(self):
        from types import SimpleNamespace
        from src.engine.grind_bot import ControlWorker

        cw = ControlWorker.__new__(ControlWorker)
        cw.fence_margin = 200
        cw._fence_jitter = 0
        cw.fence_left_margin = 0
        cw.fence_right_margin = 0
        cw.cfg = {}
        cw.map_id = "104040000"
        node = SimpleNamespace(x_min=1220.0, x_max=1391.0, length=171.0)
        lo, hi, _src = cw._resolve_world_fence_bounds(node, 4)
        self.assertLess(lo, hi, f"窄台围栏不得倒置: [{lo}, {hi}]")
        self.assertGreaterEqual(lo, 1220.0 + 20.0)
        self.assertLessEqual(hi, 1391.0 - 20.0)

    def test_d2_melee_push_cfg_missing_returns_tuple_no_crash(self):
        from types import SimpleNamespace
        from src.engine.grind_bot import ControlWorker

        cw = ControlWorker.__new__(ControlWorker)
        cw.cfg = {"job": "archer"}
        params, push = cw._melee_push_cfg()
        self.assertIsNone(params)
        self.assertIsNone(push)
        snap = SimpleNamespace(player_anchor=(600.0, 400.0), monsters=[], frame_hw=(768, 1366))
        self.assertFalse(cw._maybe_archer_push(snap, 1.0, 400.0, 120))


if __name__ == "__main__":
    unittest.main(verbosity=2)
