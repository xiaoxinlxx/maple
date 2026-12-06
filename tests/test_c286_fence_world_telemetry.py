"""C-286：电子围栏坐标口径分离 + 围栏配置清零 Bug + PLAN 定位宽限 回归测试。

对应实机日志 `logs/grind_20261206_194205.log`：
- 遥测 fence_lo/hi 写的是屏幕 band（77~1289），网页拓扑 px() 投影后画到 #1 偏左
  （世界围栏 fence_world_* 没有出口）→ 三端解耦；
- ControlWorker.__init__ 1478-1481 行重复清零，把 cfg 读出的左右独立边距与
  CLI --fence-bounds 覆盖全部抹掉 → 配置永不生效；
- 掉层回位时黄点 matched=False 持续 6s → PathFSM PLAN「拿不到世界坐标」中止
  → 2s 冷却 → 无限循环。

测试全部零注入（不碰窗口/进程），符合 SKILL.md Step 1。
"""
import sys
import unittest
from types import SimpleNamespace
import time

sys.path.insert(0, ".")
sys.path.insert(0, "web")
sys.path.insert(0, "tools")

from src.engine.grind_bot import ControlWorker           # noqa: E402


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class _FakeVision:
    """可编程视觉桩：按队列吐快照。"""

    def __init__(self, snaps):
        self.snaps = list(snaps)
        self.calls = 0

    def snapshot(self):
        self.calls += 1
        if len(self.snaps) > 1:
            return self.snaps.pop(0)
        return self.snaps[0]


class _FakeFSM:
    def __init__(self, state="PLAN", done=False):
        self.state = state
        self.done = done


def _make_worker(snaps, fsm=None, cfg=None):
    cw = ControlWorker.__new__(ControlWorker)
    cw.cfg = dict(cfg or {})
    cw.vision = _FakeVision(snaps)
    cw.path_fsm = fsm if fsm is not None else _FakeFSM("PLAN", done=False)
    cw.log = (lambda m: None)
    return cw


class InitFenceConfigTest(unittest.TestCase):
    """② __init__ 真实构造回归：cfg 的围栏配置不许被重复初始化清零。"""

    def _build(self, cfg_extra):
        cfg = {
            "fence_margin_px": 65,
            "map_id": "211040000",
        }
        cfg.update(cfg_extra)
        logs = []
        cw = ControlWorker(None, None, None, cfg, log=logs.append)
        return cw, logs

    def test_01_左右独立边距保留(self):
        cw, _ = self._build({"fence_left_margin_px": 90, "fence_right_margin_px": 140})
        self.assertEqual(cw.fence_left_margin, 90, "fence_left_margin_px 被清零了！")
        self.assertEqual(cw.fence_right_margin, 140, "fence_right_margin_px 被清零了！")

    def test_02_cli覆盖保留(self):
        cw, _ = self._build({"_fence_override_pending": [460, 960]})
        self.assertEqual(cw._fence_override, [460, 960],
                         "_fence_override_pending 被 __init__ 清成 None 了！")
        self.assertIsNone(cw._fence_override_pid)

    def test_03_缺省回退零值(self):
        cw, _ = self._build({})
        self.assertEqual(cw.fence_left_margin, 0)
        self.assertEqual(cw.fence_right_margin, 0)
        self.assertIsNone(cw._fence_override)

    def test_04_源码不再有重复清零块(self):
        src = _read("src/engine/grind_bot.py")
        i = src.index("self._pause_log_at")
        seg = src[i:i + 1200]
        self.assertNotIn("self.fence_left_margin = 0", seg,
                         "pause 初始化之后不允许再把 fence margin 清零（C-286）")
        self.assertNotIn("self._fence_override = None", seg)


class SnapshotWorldGraceTest(unittest.TestCase):
    """③ PLAN 阶段瞬时定位丢失宽限（WALK/其他阶段不受影响）。"""

    def _matched(self, x=1678.0, y=-124.0):
        return SimpleNamespace(world_x=x, world_y=y, locate_ok=True)

    def _lost(self, x=1678.0, y=-209.0):
        return SimpleNamespace(world_x=x, world_y=y, locate_ok=False)

    def test_10_正常matched返回并缓存(self):
        cw = _make_worker([self._matched()])
        w = cw._snapshot_world()
        self.assertEqual(w, (1678.0, -124.0))
        self.assertIsNotNone(getattr(cw, "_last_matched_world", None))

    def test_11_PLAN内宽限沿用matched坐标(self):
        cw = _make_worker([self._matched(), self._lost()])
        self.assertEqual(cw._snapshot_world(), (1678.0, -124.0))   # 建立 matched 缓存
        self.assertEqual(cw._snapshot_world(), (1678.0, -124.0),  # 丢失帧：PLAN 宽限
                         "PLAN 内黄点短暂丢失必须沿用最近 matched 坐标")

    def test_12_非PLAN阶段不宽限(self):
        for st in ("WALK", "VERIFY", "JUMP"):
            cw = _make_worker([self._matched(), self._lost()],
                              fsm=_FakeFSM(st, done=False))
            self.assertEqual(cw._snapshot_world(), (1678.0, -124.0))
            self.assertIsNone(cw._snapshot_world(),
                              f"{st} 阶段不许吃旧坐标（会误导转向）")

    def test_13_宽限过期返回None(self):
        cw = _make_worker([self._matched(), self._lost()])
        self.assertEqual(cw._snapshot_world(), (1678.0, -124.0))
        cw._last_matched_world = ((1678.0, -124.0), time.perf_counter() - 5.0)  # 超 2s
        self.assertIsNone(cw._snapshot_world())

    def test_14_宽限可配且0关闭(self):
        cw = _make_worker([self._matched(), self._lost()],
                          cfg={"world_stale_grace_sec": 0})
        self.assertEqual(cw._snapshot_world(), (1678.0, -124.0))
        self.assertIsNone(cw._snapshot_world(), "world_stale_grace_sec=0 必须关闭宽限")

    def test_15_从未matched不编造(self):
        cw = _make_worker([self._lost()])
        self.assertIsNone(cw._snapshot_world(), "没有 matched 历史时绝不允许编造坐标")

    def test_16_宽限日志节流一次(self):
        logs = []
        cw = _make_worker([self._matched(), self._lost()])
        cw.log = logs.append
        cw._snapshot_world()
        cw._snapshot_world()
        cw._snapshot_world()
        n = sum(1 for m in logs if "PLAN 宽限" in m)
        self.assertEqual(n, 1, "宽限日志只许播报一次（节流），实际 %d 次" % n)


class FenceWorldTelemetryTest(unittest.TestCase):
    """① 世界围栏 / 屏幕围栏 三端解耦的静态断言。"""

    def test_20_world_fence写pid与时间戳(self):
        src = _read("src/engine/grind_bot.py")
        self.assertIn('self.dbg["fence_pid"]', src)
        self.assertIn('self.dbg["fence_world_at"]', src)

    def test_21_run_grind遥测透传世界围栏(self):
        src = _read("tools/run_grind.py")
        self.assertIn('"fence_world_lo"', src)
        self.assertIn('"fence_world_hi"', src)
        self.assertIn('"fence_pid"', src)
        self.assertIn('"fence_world_age"', src)
        # 屏幕 band 与世界围栏在 _extra 里是两条独立字段
        self.assertIn('_dbg.get("fence_world_lo")', src)
        self.assertIn('_band[0], _band[1]', src)

    def test_22_runtime_engine透传且feet口径对齐(self):
        src = _read("web/runtime_engine.py")
        self.assertIn('body["fence_world_lo"]', src)
        self.assertIn('body["fence_pid"]', src)
        self.assertIn('body["fence_world_age"]', src)
        # feet 优先 player_hat_to_feet（定位同源口径），不再直接用 physics 缺省 45
        self.assertIn('player_hat_to_feet', src)
        i = src.index("player_hat_to_feet")
        self.assertLess(i, src.index('"feet_offset": feet'),
                        "live() 的 feet 计算必须先于 feet_offset 输出")

    def test_23_drawLive只用世界围栏(self):
        src = _read("web/static/app.js")
        self.assertIn("fence_world_lo", src, "drawLive 必须改用世界围栏字段")
        self.assertNotIn("px(Number(lv.fence_lo))", src,
                         "屏幕 band 绝不允许进 px() 投影（C-286 根因）")
        self.assertIn("fence_world_age", src, "必须有新鲜度守卫")
        self.assertIn("fence_pid", src, "围栏必须画在归属平台上")

    def test_24_诊断文案区分两种根因(self):
        src = _read("src/engine/grind_bot.py")
        self.assertIn("无候选（x 超出所有平台）", src)
        self.assertIn("残差全部超限", src)

    def test_25_PLAN等待节流播报(self):
        src = _read("src/engine/path_fsm.py")
        self.assertIn("_plan_wait_log_at", src)
        self.assertIn("PLAN 等待世界坐标", src)


if __name__ == "__main__":
    unittest.main()
