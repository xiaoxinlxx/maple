"""test_c324_key_audit.py —— C-324（D-271）独立按键审计

覆盖：
  A. KeyAuditSink 语义：down/up 配对、hold_ms、gap_ms / same_key_gap_ms、dup、孤儿 up、
     press_key 的合成 up（显式时长 / None 兜底 / None+阻塞驱动实测）、release_all 补 up、透传
  B. Writer/线程：批量落盘可解析、卡写盘时调用侧仍 <5ms、队列满只计数不阻塞、写异常不抛、close 收尾
  C. 并发：两线程同时发键，hold_ms 不串、seq 唯一连续
  D. 接线：CLI 参数、run_grind 包装与 state_fn、config 默认关、.gitignore 排除
  E. 报告工具：hold/gap 统计与周期性判定（固定节拍 vs 随机）

运行：`.venv/Scripts/python.exe -m unittest tests.test_c324_key_audit -v`
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from src.core.key_audit import KeyAuditSink   # noqa: E402


class _FakeDriver:
    """最小驱动：记录调用、可配置 press_key 的行为。"""

    input_mode = "fake"

    def __init__(self, press_block: float = 0.0, press_accepts_duration: bool = False):
        self.calls = []
        self.press_block = press_block
        self.press_accepts_duration = press_accepts_duration

    def key_down(self, key, vk_code=None):
        self.calls.append(("down", key))

    def key_up(self, key, vk_code=None):
        self.calls.append(("up", key))

    def press_key(self, key, duration_ms=None, vk_code=None):
        self.calls.append(("press", key, duration_ms))
        if self.press_block:
            time.sleep(self.press_block)

    def release_all_keys(self):
        self.calls.append(("release_all",))

    def click_client(self, x, y):
        return f"click:{x},{y}"

    def stats(self):
        return {"who": "fake"}


def _mk(driver=None, **kw):
    td = tempfile.mkdtemp(prefix="ka_")
    path = os.path.join(td, "key_audit_test.jsonl")
    kw.setdefault("flush_ms", 30)
    sink = KeyAuditSink(driver or _FakeDriver(), path, **kw)
    return sink, path, td


def _read(path):
    out = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ================================================================ A
class SinkSemanticsTest(unittest.TestCase):
    def test_a1_down_up_hold_and_seq(self):
        sink, path, _ = _mk()
        sink.key_down("left")
        time.sleep(0.02)
        sink.key_up("left")
        sink.close()
        evs = _read(path)
        self.assertEqual([e["action"] for e in evs], ["down", "up"])
        self.assertGreaterEqual(evs[1]["hold_ms"], 15)
        self.assertLess(evs[1]["hold_ms"], 200)
        self.assertEqual([e["seq"] for e in evs], [1, 2])
        self.assertTrue(all(e["key"] == "left" for e in evs))

    def test_a2_gap_and_same_key_gap(self):
        sink, path, _ = _mk()
        sink.key_down("left")
        sink.key_up("left")
        time.sleep(0.03)
        sink.key_down("right")          # 跨键间隔
        time.sleep(0.03)
        sink.key_up("right")
        time.sleep(0.03)
        sink.key_down("right")          # 同键间隔
        sink.key_up("right")
        sink.close()
        evs = [e for e in _read(path) if e["action"] == "down"]
        self.assertIn("gap_ms", evs[1])
        self.assertGreaterEqual(evs[1]["gap_ms"], 25)
        self.assertIn("same_key_gap_ms", evs[2])
        self.assertGreaterEqual(evs[2]["same_key_gap_ms"], 25)
        self.assertNotIn("same_key_gap_ms", evs[0])

    def test_a3_duplicate_down_keeps_original_hold(self):
        sink, path, _ = _mk()
        sink.key_down("q")
        time.sleep(0.02)
        sink.key_down("q")              # 重复按下（驱动会再发一次 KD）
        time.sleep(0.02)
        sink.key_up("q")
        sink.close()
        evs = [e for e in _read(path) if e["key"] == "q"]
        self.assertEqual(evs[1].get("dup"), True)
        self.assertGreaterEqual(evs[-1]["hold_ms"], 30, "hold 必须从第一次 down 算起")

    def test_a4_orphan_up_is_not_recorded(self):
        sink, path, _ = _mk()
        sink.key_up("w")                # 从未按下
        sink.close()
        self.assertEqual(_read(path), [])
        self.assertEqual(sink.audit_stats()["orphan_up"], 1)

    def test_a5_press_key_explicit_duration(self):
        drv = _FakeDriver()
        sink, path, _ = _mk(drv)
        sink.press_key("alt", 120)
        sink.close()
        evs = _read(path)
        self.assertEqual(len(evs), 2)
        self.assertTrue(evs[0]["press"] and evs[1]["press"])
        self.assertEqual(evs[1]["hold_ms"], 120)
        self.assertEqual(evs[1]["ts_ms"] - evs[0]["ts_ms"], 120)
        self.assertIn(("press", "alt", None), drv.calls, "转发时不带 duration，保持驱动默认")

    def test_a6_press_key_none_uses_default(self):
        drv = _FakeDriver()             # 立即返回（Serial/Tcp 语义）
        sink, path, _ = _mk(drv)
        sink.press_key("q")             # 不传 duration —— 绝不能抛 TypeError
        sink.close()
        evs = _read(path)
        self.assertEqual(evs[1]["hold_ms"], 60, "None + 非阻塞驱动 → 兜底 60ms")

    def test_a7_press_key_none_uses_measured_block(self):
        drv = _FakeDriver(press_block=0.08)   # 本地 Win32 语义：内部 sleep
        sink, path, _ = _mk(drv)
        sink.press_key("q")
        sink.close()
        evs = _read(path)
        self.assertGreaterEqual(evs[1]["hold_ms"], 70)
        self.assertLess(evs[1]["hold_ms"], 400)

    def test_a8_release_all_closes_holds(self):
        drv = _FakeDriver()
        sink, path, _ = _mk(drv)
        sink.key_down("left")
        sink.key_down("alt")
        time.sleep(0.02)
        sink.release_all_keys()
        sink.close()
        evs = _read(path)
        rel = [e for e in evs if e["action"] == "release_all"]
        self.assertEqual(len(rel), 1)
        self.assertEqual(rel[0]["held_count"], 2)
        ups = [e for e in evs if e["action"] == "up"]
        self.assertEqual({e["key"] for e in ups}, {"left", "alt"})
        self.assertTrue(all(e.get("reason") == "release_all" for e in ups))
        self.assertEqual(sink.audit_stats()["held"], [])
        self.assertIn(("release_all",), drv.calls)

    def test_a9_state_label(self):
        sink, path, _ = _mk(state_fn=lambda: "ATTACK")
        sink.key_down("q")
        sink.key_up("q")
        sink.close()
        self.assertTrue(all(e["state"] == "ATTACK" for e in _read(path)))

    def test_a10_transparent_passthrough(self):
        drv = _FakeDriver()
        sink, path, _ = _mk(drv)
        try:
            self.assertEqual(sink.input_mode, "fake")
            self.assertEqual(sink.click_client(3, 4), "click:3,4")
            self.assertEqual(sink.stats()["who"], "fake")
        finally:
            sink.close()

    def test_a11_release_tracked_keys_forwards(self):
        drv = _FakeDriver()
        sink, path, _ = _mk(drv)
        sink.key_down("right")
        sink.release_tracked_keys()
        sink.close()
        self.assertIn(("release_all",), drv.calls)
        self.assertEqual(sink.audit_stats()["held"], [])


# ================================================================ B
class WriterTest(unittest.TestCase):
    def test_b1_batch_flush_offloads(self):
        sink, path, _ = _mk(flush_ms=10)
        for i in range(50):
            sink.key_down("left")
            sink.key_up("left")
        sink.close()
        evs = _read(path)
        self.assertEqual(len(evs), 100)
        self.assertEqual([e["seq"] for e in evs], list(range(1, 101)))

    def test_b2_call_side_never_blocks(self):
        sink, path, _ = _mk()
        orig = sink._writer._write
        sink._writer._write = lambda recs: time.sleep(0.5)   # 假装磁盘极慢
        try:
            t0 = time.perf_counter()
            for _ in range(20):
                sink.key_down("left")
                sink.key_up("left")
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.05, f"20 组按键耗时 {elapsed*1000:.1f}ms，必须远小于写盘时间")
        finally:
            sink._writer._write = orig
            sink.close()

    def test_b3_queue_full_drops_without_blocking(self):
        sink, path, _ = _mk(queue_max=64)
        sink._writer._write = lambda recs: time.sleep(1.0)   # 写线程彻底堵住
        t0 = time.perf_counter()
        for i in range(500):
            sink.key_down("left")
        elapsed = time.perf_counter() - t0
        self.assertGreater(sink.audit_stats()["dropped"], 0, "队列满必须计数丢弃")
        self.assertLess(elapsed, 1.0, "灌 500 条也不能被写盘拖住")
        sink.close()

    def test_b4_write_error_is_swallowed(self):
        sink, path, _ = _mk()
        sink._writer._fh.close()          # 制造写失败
        sink.key_down("q")
        sink.key_up("q")
        time.sleep(0.1)
        sink.close()                      # 不抛
        self.assertGreaterEqual(sink.audit_stats()["write_errors"], 1)

    def test_b5_close_joins_thread(self):
        sink, path, _ = _mk()
        sink.key_down("a")
        sink.close()
        st = sink._writer.stats()
        self.assertFalse(st["alive"])
        self.assertGreaterEqual(st["written"], 1)

    def test_b6_missing_dir_is_created(self):
        td = tempfile.mkdtemp(prefix="ka_dir_")
        path = os.path.join(td, "sub", "dir", "key_audit_x.jsonl")
        sink = KeyAuditSink(_FakeDriver(), path, flush_ms=10)
        sink.key_down("a")
        sink.close()
        self.assertTrue(os.path.isfile(path))


# ================================================================ C
class ConcurrencyTest(unittest.TestCase):
    def test_c1_two_threads_keep_hold_sane(self):
        sink, path, _ = _mk(flush_ms=10)
        keys = ["left", "right", "alt", "q"]

        def worker(idx):
            k = keys[idx % len(keys)]
            for _ in range(100):
                sink.key_down(k)
                sink.key_up(k)

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        sink.close()
        evs = _read(path)
        ups = [e for e in evs if e["action"] == "up"]
        self.assertEqual(len(ups), 200)
        self.assertTrue(all(e.get("hold_ms") is not None and e["hold_ms"] >= 0 for e in ups))
        seqs = [e["seq"] for e in evs]
        self.assertEqual(len(set(seqs)), len(seqs), "seq 必须唯一")
        self.assertEqual(seqs, sorted(seqs), "seq 顺序必须与写盘顺序一致")
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)), "seq 必须连续")


# ================================================================ D
class WiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8") as fp:
            cls.src = fp.read()

    def test_d1_cli(self):
        from tools.run_grind import build_parser
        ap = build_parser()
        self.assertFalse(ap.parse_args([]).record_keys, "默认关")
        self.assertTrue(ap.parse_args(["--record-keys"]).record_keys)
        self.assertEqual(ap.parse_args(["--key-audit-dir", "D:/x"]).key_audit_dir, "D:/x")

    def test_d2_wraps_driver_and_injects_state(self):
        self.assertIn("from src.core.key_audit import KeyAuditSink", self.src)
        self.assertIn("driver = _ka_sink", self.src, "包装后必须回写 driver（ControlWorker/_tap_driver/finally 都读它）")
        self.assertIn("_ka_sink.state_fn = lambda: getattr(control, \"state\", \"\")", self.src)

    def test_d3_config_default_off(self):
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as fp:
            cfg = json.load(fp)
        ka = cfg.get("key_audit") or {}
        # C-328 之后 `enabled` 由所有者在网页开关控制（运行时会写进 config），
        # 这里只校验"字段存在且是 bool"，不再把某次运行后的状态当默认值（同 C-323 的漂移教训）。
        self.assertIsInstance(ka.get("enabled"), bool, "enabled 必须是 bool")
        self.assertEqual(int(ka.get("queue_max")), 8192)
        self.assertEqual(int(ka.get("flush_ms")), 200)

    def test_d4_gitignore_excludes_audit(self):
        with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as fp:
            gi = fp.read()
        self.assertIn("logs/key_audit_*.jsonl", gi, "审计文件不入库（所有者指定）")


# ================================================================ E
class ReportToolTest(unittest.TestCase):
    def test_e1_stats_and_hold(self):
        import key_audit_report as R
        evs = [
            {"ts_ms": 0, "seq": 1, "key": "left", "action": "down"},
            {"ts_ms": 100, "seq": 2, "key": "left", "action": "up", "hold_ms": 100},
            {"ts_ms": 200, "seq": 3, "key": "left", "action": "down", "same_key_gap_ms": 200},
            {"ts_ms": 300, "seq": 4, "key": "left", "action": "up", "hold_ms": 100},
        ]
        rep = R.analyze(evs)
        d = rep["keys"]["left"]
        self.assertEqual(d["hold"]["n"], 2)
        self.assertAlmostEqual(d["hold"]["mean"], 100.0, places=1)
        self.assertEqual(d["gap"]["n"], 1)
        self.assertEqual(d["gap"]["p50"], 200.0)

    def test_e2_periodicity_detects_fixed_rhythm(self):
        import key_audit_report as R
        fixed = [1000 + i * 0 + 0 for i in range(20)]          # 全同
        fixed = [500.0] * 20
        rep = R._periodicity(fixed)
        self.assertIn("疑似固定节拍", rep["verdict"])

    def test_e3_periodicity_random_not_flagged(self):
        import key_audit_report as R
        import random
        rnd = random.Random(7)
        vals = [rnd.uniform(80, 700) for _ in range(40)]
        rep = R._periodicity(vals)
        self.assertIn("未见明显固定周期", rep["verdict"])

    def test_e4_markdown_has_table(self):
        import key_audit_report as R
        evs = [{"ts_ms": 0, "seq": 1, "key": "q", "action": "down"},
               {"ts_ms": 60, "seq": 2, "key": "q", "action": "up", "hold_ms": 60}]
        md = R.to_markdown(R.analyze(evs))
        self.assertIn("| 键 |", md)
        self.assertIn("`q`", md)


class WebConsoleSwitchTest(unittest.TestCase):
    """C-328：按键审计开关搬到网页控制台（状态回显 / 白名单持久化 / 命令行下发）。"""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8") as fp:
            cls.rt = fp.read()
        with open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8") as fp:
            cls.hp = fp.read()
        with open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8") as fp:
            cls.js = fp.read()

    def test_f1_backend_wiring(self):
        self.assertIn('k == "key_audit_enabled"', self.rt, "update_params 白名单")
        self.assertIn('st["key_audit"]', self.rt, "snapshot 状态回显")
        self.assertIn("key_audit_*.jsonl", self.rt, "状态里要能列出最近一份审计文件")

    def test_f2_ui_markup(self):
        self.assertIn('id="inKeyAudit"', self.hp, "启动卡片要有勾选框")
        self.assertIn("keyAuditLast", self.hp, "要显示最近一份文件名")

    def test_f3_ui_logic(self):
        self.assertIn("key_audit_enabled", self.js, "勾选即持久化")
        self.assertIn("record_keys", self.js, "启动 payload 要带上")
        self.assertIn("st.key_audit", self.js, "要按状态回显")

    def test_f4_run_args(self):
        from tools import grind_ui as G
        on = {"key_audit": {"enabled": True}}
        off = {"key_audit": {"enabled": False}}
        base = {"map_id": "1", "seconds": "0"}
        self.assertIn("--record-keys", G.build_run_args(on, dict(base)))
        self.assertNotIn("--record-keys", G.build_run_args(off, dict(base)))
        # UI 显式勾选也要生效（即使 config 里是关的）
        self.assertIn("--record-keys",
                      G.build_run_args(off, dict(base, record_keys=True)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
