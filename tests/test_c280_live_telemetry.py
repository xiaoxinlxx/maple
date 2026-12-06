"""C-280 / D-229：实时遥测与「按需标注帧」门控的单元测试。

锁住的契约（对应 SKILL.md 的非阻塞热循环 / 零空闲浪费 / 可移植性）：

1. 遥测是**原子写**：读侧永远拿到完整 JSON，不会读到半截；
2. 遥测**过期即视为没有**（`stale_sec`），网页必须回落到抓屏而不是显示死数据；
3. 标注帧只在**有租约且未接管**时才被发布；没有租约时主程序一个像素都不画；
4. `/api/frame` 优先转发主程序的标注帧；主程序没跑/帧过期 → 回落原有逻辑；
5. 配置里的路径可以是相对路径（按仓库根展开），也可以是绝对路径（测试用临时目录）。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core import live_telemetry as LT            # noqa: E402


def _cfg(tmp: str, hz: float = 5.0, stale: float = 3.0, preview_enabled: bool = True,
         lease_ttl: float = 2.5, preview_hz: float = 6.0) -> dict:
    """返回 `config.live_telemetry` **子字典**（run_grind/web 都是这么取配置的）。"""
    return {
        "enabled": True,
        "file": os.path.join(tmp, "live_telemetry.json"),
        "hz": hz,
        "stale_sec": stale,
        "preview": {
            "enabled": preview_enabled,
            "file": os.path.join(tmp, "live_preview.jpg"),
            "lease_file": os.path.join(tmp, "live_preview.lease"),
            "lease_ttl_sec": lease_ttl,
            "hz": preview_hz,
            "quality": 70,
            "scale": 0.75,
            "draw": True,
        },
    }


def _engine_cfg(tmp: str, **kw) -> dict:
    """整份 config（RuntimeEngine 要的是整份，内部再取子字典）。"""
    cfg = {"live_telemetry": _cfg(tmp, **kw), "web_hotkey_enabled": False}
    return cfg


class AtomicWriteTest(unittest.TestCase):
    def test_write_then_read_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "a.json")
            self.assertTrue(LT.atomic_write_json(p, {"x": 1, "msg": "中文"}))
            self.assertEqual(LT.read_json(p), {"x": 1, "msg": "中文"})
            self.assertFalse(os.path.exists(p + ".tmp"), "临时文件必须被 os.replace 带走")

    def test_read_json_rejects_broken_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "b.json")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write('{"half": ')          # 半截 JSON
            self.assertIsNone(LT.read_json(p), "坏文件必须当成没有，不能抛异常")

    def test_stale_json_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "c.json")
            LT.atomic_write_json(p, {"x": 1})
            old = time.time() - 10
            os.utime(p, (old, old))
            self.assertIsNotNone(LT.read_json(p))                       # 不设 stale → 照读
            self.assertIsNone(LT.read_json(p, stale_sec=3.0),
                              "超过 stale_sec 的遥测必须视为没有")

    def test_relative_path_resolves_against_project_root(self):
        cfg = {"file": "logs/live_telemetry.json"}
        self.assertEqual(LT.telemetry_path(cfg),
                         os.path.join(LT.PROJECT_ROOT, "logs", "live_telemetry.json"))
        self.assertNotIn(":", os.path.relpath(LT.telemetry_path(cfg), LT.PROJECT_ROOT),
                         "仓库内相对路径不该带盘符")


class WriterThrottleTest(unittest.TestCase):
    def test_hz_throttle_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp, hz=0.5)                      # 2 秒一次
            w = LT.TelemetryWriter(cfg)
            self.assertTrue(w.publish({"a": 1}, force=True))
            self.assertFalse(w.publish({"a": 2}), "节流内第二次必须被丢掉")
            self.assertTrue(w.publish({"a": 3}, force=True), "force 必须无视节流")
            self.assertEqual(LT.read_json(w.path)["a"], 3)

    def test_disabled_writer_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            cfg["enabled"] = False
            w = LT.TelemetryWriter(cfg)
            self.assertFalse(w.publish({"a": 1}, force=True))
            self.assertFalse(os.path.exists(w.path))

    def test_payload_gets_ts_and_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = LT.TelemetryWriter(_cfg(tmp))
            w.publish({"world_x": 12.0}, force=True)
            d = LT.read_json(w.path)
            self.assertIn("ts", d)
            self.assertEqual(d["pid"], os.getpid())
            self.assertEqual(d["world_x"], 12.0)


class PreviewLeaseTest(unittest.TestCase):
    def test_no_lease_means_no_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease = LT.PreviewLease(_cfg(tmp))
            self.assertFalse(lease.active(), "没有租约时主程序不该画图")
            self.assertEqual(lease.state(), (False, False))

    def test_touch_lease_activates_and_carries_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            lease = LT.PreviewLease(cfg)
            LT.touch_lease(cfg, override=False)
            self.assertTrue(lease.active())
            self.assertEqual(lease.state(), (True, False))
            LT.touch_lease(cfg, override=True)
            self.assertEqual(lease.state(), (True, True),
                             "接管标志必须随租约一起传给主程序")

    def test_expired_lease_deactivates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp, lease_ttl=0.25)
            lease = LT.PreviewLease(cfg)
            LT.touch_lease(cfg)
            self.assertTrue(lease.active())
            old = time.time() - 5
            os.utime(LT.lease_path(cfg), (old, old))
            self.assertFalse(lease.active(), "过期租约必须失效（零空闲浪费）")

    def test_publish_jpeg_writes_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp)
            lease = LT.PreviewLease(cfg)
            self.assertTrue(lease.publish_jpeg(b"\xff\xd8fakejpg"))
            self.assertEqual(LT.read_bytes(lease.jpg_path), b"\xff\xd8fakejpg")
            self.assertEqual(lease.encode_count, 1)

    def test_preview_disabled_ignores_lease_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(tmp, preview_enabled=False)
            LT.touch_lease(cfg)
            lease = LT.PreviewLease(cfg)
            self.assertFalse(lease.active())


class RuntimeEngineMergeTest(unittest.TestCase):
    """网页侧：遥测合并进 /api/state、/api/frame 优先用标注帧。"""

    def _engine(self, cfg: dict):
        from web.runtime_engine import RuntimeEngine
        cfg.setdefault("web_hotkey_enabled", False)
        return RuntimeEngine(cfg=cfg)

    def test_snapshot_merges_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _engine_cfg(tmp)
            eng = self._engine(cfg)
            try:
                LT.atomic_write_json(LT.telemetry_path(cfg['live_telemetry']), {
                    "world_x": 1234.0, "world_y": -56.0, "platform_id": 7,
                    "facing": "left", "fsm_state": "ATTACK", "fps": 41.5,
                    "hp": 0.42, "mp": 0.83, "exp_percent": 25.3,
                    "exp_current": 1101614, "total_gain": 54321,
                    "avg_exp_per_hour": 1234567.0, "realtime_exp_per_hour": 987654.0,
                    "map_id": "101040001", "ocr": {"ok": True, "samples": 12},
                    "preview": {"lease": True},
                })
                st = eng.snapshot()
                self.assertEqual(st["world_x"], 1234.0)
                self.assertEqual(st["platform_id"], 7)
                self.assertEqual(st["facing"], "left")
                self.assertEqual(st["fsm_state"], "ATTACK")
                self.assertAlmostEqual(st["hp"], 0.42)
                self.assertAlmostEqual(st["exp"], 0.253)       # 百分比 → 0..1 进度条
                self.assertEqual(st["exp_percent"], 25.3)
                self.assertEqual(st["total_exp_gain"], 54321)
                self.assertAlmostEqual(st["exp_per_hour"], 1234567.0)  # 旧字段兼容
                self.assertAlmostEqual(st["realtime_exp_per_hour"], 987654.0)
                self.assertTrue(st["telemetry"]["ok"])
                self.assertEqual(st["telemetry"]["ocr"]["samples"], 12)
            finally:
                eng.stop_global_hotkey()

    def test_stale_telemetry_marks_not_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _engine_cfg(tmp)
            eng = self._engine(cfg)
            try:
                p = LT.telemetry_path(cfg['live_telemetry'])
                LT.atomic_write_json(p, {"world_x": 5.0})
                old = time.time() - 30
                os.utime(p, (old, old))
                st = eng.snapshot()
                self.assertFalse(st["telemetry"]["ok"], "过期遥测不许冒充实时")
            finally:
                eng.stop_global_hotkey()

    def test_live_prefers_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _engine_cfg(tmp)
            eng = self._engine(cfg)
            try:
                LT.atomic_write_json(LT.telemetry_path(cfg['live_telemetry']), {
                    "world_x": 9.0, "world_y": 8.0, "platform_id": 3,
                    "facing": "right", "fsm_state": "PATROL", "hp": 0.9, "mp": 0.8,
                    "attack_box": [1, 2, 3, 4], "fence_lo": 10, "fence_hi": 20})
                lv = eng.live()
                self.assertEqual(lv["world_x"], 9.0)
                self.assertEqual(lv["platform_id"], 3)
                self.assertEqual(lv["attack_box"], [1, 2, 3, 4])
                self.assertEqual((lv["fence_lo"], lv["fence_hi"]), (10, 20))
            finally:
                eng.stop_global_hotkey()

    def test_frame_uses_live_preview_when_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _engine_cfg(tmp)
            eng = self._engine(cfg)
            try:
                LT.atomic_write_json(LT.telemetry_path(cfg['live_telemetry']), {"world_x": 1.0})
                eng.touch_lease()          # 生产路径：server 取帧前先续租
                jpg = b"\xff\xd8\xff\xe0LIVEJPEG"
                LT.atomic_write_bytes(LT.preview_path(cfg['live_telemetry']), jpg)
                status, body, extra = eng.frame("main")
                self.assertEqual(status, 200)
                self.assertEqual(body, jpg)
                self.assertEqual(extra.get("X-Live-Preview"), "1",
                                 "转发主程序标注帧时要带标记，便于前端/排查区分来源")
            finally:
                eng.stop_global_hotkey()

    def test_frame_falls_back_when_preview_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _engine_cfg(tmp, preview_hz=6.0)
            eng = self._engine(cfg)
            try:
                LT.atomic_write_json(LT.telemetry_path(cfg['live_telemetry']), {"world_x": 1.0})
                LT.touch_lease(cfg['live_telemetry'])
                p = LT.preview_path(cfg['live_telemetry'])
                LT.atomic_write_bytes(p, b"\xff\xd8OLD")
                old = time.time() - 5
                os.utime(p, (old, old))
                status, body, extra = eng.frame("main")
                self.assertNotEqual(extra.get("X-Live-Preview"), "1",
                                    "标注帧过期 → 必须回落，不许拿旧帧冒充实时")
                self.assertIn(status, (200, 204, 503))       # 回落后的行为保持原样
            finally:
                eng.stop_global_hotkey()

    def test_override_blocks_frame_and_is_published_to_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _engine_cfg(tmp)
            eng = self._engine(cfg)
            try:
                eng.set_override(True, "ox_quiz", "phase1")
                status, body, extra = eng.frame("main")
                self.assertEqual((status, body), (204, None))
                self.assertEqual(extra.get("X-Override-Active"), "1")
                lease = LT.read_json(LT.lease_path(cfg['live_telemetry']))
                self.assertTrue(lease.get("override"),
                                "接管标志要写进租约，主程序据此停画/停药")
            finally:
                eng.stop_global_hotkey()


class RunGrindWiringTest(unittest.TestCase):
    """源码级防回退：主程序必须真的把遥测/标注帧/OCR 接上，且门控顺序不能反。"""

    def _src(self, rel: str) -> str:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            return fh.read()

    def test_wires_telemetry_lease_and_ocr(self):
        src = self._src("tools/run_grind.py")
        for token in ("TelemetryWriter(", "PreviewLease(", "StatusOcrWorker(",
                      "control.override_check = ", "_encode_preview_jpeg("):
            self.assertIn(token, src, f"run_grind 缺少 {token} 的接线")

    def test_preview_is_lease_gated_before_encoding(self):
        src = self._src("tools/run_grind.py")
        i_due = src.index("_lease.due()")
        i_enc = src.index("_encode_preview_jpeg(_frame")
        self.assertLess(i_due, i_enc,
                        "必须先判租约与节拍，再编码 —— 否则没有网页在看时也在白跑 JPEG")

    def test_preview_reuses_debug_overlay(self):
        src = self._src("tools/run_grind.py")
        seg = src[src.index("def _encode_preview_jpeg"):src.index("def _make_regions_resolver")]
        self.assertIn("draw_debug(", seg, "网页标注帧必须复用桌面预览的绘制函数，不许另写一套")
        self.assertIn("IMWRITE_JPEG_QUALITY", seg)

    def test_overlay_draws_exclusion_regions(self):
        src = self._src("tools/run_grind.py")
        self.assertIn('_extra["exclusion_regions"]', src,
                      "标注帧要带屏蔽区（与 --preview 一致）")


class UiWiringTest(unittest.TestCase):
    """网页控件与指标必须落到 DOM 上（纯静态检查，不需要浏览器）。"""

    def test_index_has_exp_metrics_and_potion_controls(self):
        with open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        for elem in ('id="ovExpTotal"', 'id="ovExpAvg"', 'id="ovExpRT"',
                     'id="pillTele"', 'id="expHint"',
                     'id="inPotCd"', 'id="inPotHz"'):
            self.assertIn(elem, html, f"index.html 缺少 {elem}")

    def test_app_js_reads_new_state_fields(self):
        with open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        for token in ("total_exp_gain", "avg_exp_per_hour", "realtime_exp_per_hour",
                      "cooldown_sec", "eval_hz", "renderExpHint"):
            self.assertIn(token, js, f"app.js 未消费 {token}")

    def test_potion_threshold_is_normalised_by_api(self):
        with open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8") as fh:
            eng = fh.read()
        self.assertIn("fv / 100.0", eng, "阈值 >1 时按百分比归一（60 → 0.6）")


if __name__ == "__main__":
    unittest.main(verbosity=2)