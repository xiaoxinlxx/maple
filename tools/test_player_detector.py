"""test_player_detector.py - 人物识别三模式（opencv / yolo / fusion）离屏回归 + 性能基准

覆盖 C-186（`src/vision/player_locator.py` / `src/vision/yolo_detector.py` /
`src/engine/grind_bot.py:VisionWorker`）：

  A. 0.5x 粗搜 + 原图小 ROI 精修：坐标精度与全分辨率搜峰一致；
  B. 同屏双铭牌抢锁：帽子联合验证把锁正确锁到"头顶有帽子"的那个；
  C. 铭牌灰区（0.55~0.80）：帽子印证生效（source=nametag_hat）并用帽子中心微调 feet_x；
  D. fusion：prev 丢失 → YOLO player 框扩边当 guide_roi 找回铭牌（source=yolo_guided）；
  E. fusion：重度遮挡（铭牌帽子全无）→ 退化为 YOLO bbox 底边中心（source=yolo）；
  F. 三模式切换 + 模型无 player 类别时的向后兼容（自动退化 opencv，不报错）；
  G. `player=True` 的 UI 屏蔽区过滤（PlayerLocator 与 YoloDetector 两侧）；
  H. 性能基准：1366x768 下有 prev / 无 prev 全局 / 带 guide_roi 三条路径平均耗时。

全部用合成图 + 假检测器驱动，不 sleep、不连游戏、不加载 ONNX。

用法：python tools/test_player_detector.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from src.vision.player_locator import (PlayerLocator, AnchorResult,  # noqa: E402
                                       regions_as_rects, HAT_FILES)
from src.vision.yolo_detector import YoloDetector, Detection  # noqa: E402
from src.engine.grind_bot import VisionWorker  # noqa: E402

TPL_DIR = os.path.join(ROOT, "assets", "templates")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _read(name):
    import cv2 as _cv
    p = os.path.join(TPL_DIR, name)
    if not os.path.isfile(p):
        return None
    return _cv.imdecode(np.fromfile(p, np.uint8), _cv.IMREAD_GRAYSCALE)


def _bg(h=600, w=1000, seed=7, mean=120.0, sigma=6.0):
    rng = np.random.default_rng(seed)
    return np.clip(mean + rng.normal(0.0, sigma, (h, w)), 0, 255).astype(np.uint8)


def _bare(tpl, hats=(), hat_to_feet=38.0, regions=()):
    """绕过模板文件加载，手工塞铭牌/帽子（只测匹配与调度逻辑）。"""
    loc = PlayerLocator.__new__(PlayerLocator)
    loc.template_dir = ""
    loc.min_score = 0.55
    loc.prev_radius = 420
    loc.min_votes = 2
    loc.parts = [("full", tpl, 0.0, 0.0)]
    loc.nametag_size = (tpl.shape[1], tpl.shape[0])
    loc.feet_offset_y = 0
    loc.hat = None
    loc.hats = list(hats)
    loc.hat_to_feet = float(hat_to_feet)
    loc.exclusion_regions = tuple(regions)
    loc.coarse_scale = 0.5
    return loc


class _FakeDetector:
    """假 YOLO：只为调度逻辑提供 `has_player_class` / `player_ids` / `last_infer_ms`。"""

    def __init__(self, has_player=True, names=None):
        self.names = names if names is not None else {"0": "monster", "1": "player"}
        self.player_ids = YoloDetector._class_ids(self.names, ["player", "hero"])
        self.has_player_class = bool(self.player_ids)
        self.player_conf = 0.50
        self.exclusion_regions = []
        self.player_regions = []
        self._last_ms = 3.0
        self.split = ([], [])

    @property
    def last_infer_ms(self):
        return self._last_ms

    def detect(self, frame, run_ts=None):
        return list(self.split[0])

    def detect_split(self, frame, run_ts=None):
        return self.split


def _worker(locator, det, mode="fusion"):
    """构造一个不跑线程的 VisionWorker，并把定位器换成合成模板版。"""
    v = VisionWorker(None, None, det, None, log=lambda m: None,
                     player_mode=mode, player_class_names=["player", "hero"],
                     player_conf=0.50)
    v._anchor_locator = locator
    return v


def _players(*boxes, score=0.90):
    return [Detection(class_id=1, name="player", score=score, bbox=b,
                      center=(b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)) for b in boxes]


# ---------------------------------------------------------------- A
def group_a_coarse_refine(tpl):
    print("\n[A] 0.5x 粗搜 + 原图小 ROI 精修：坐标精度")
    th, tw = tpl.shape
    loc = _bare(tpl)
    check("默认降采样倍率 = 0.5",
          abs(PlayerLocator(TPL_DIR, coarse_scale=0.5).coarse_scale - 0.5) < 1e-9)
    worst = 0
    ok_all = True
    for i, (x, y) in enumerate([(300, 90), (600, 380), (880, 450), (300, 460)]):
        f = _bg(600, 1000, seed=100 + i)
        f[y:y + th, x:x + tw] = tpl
        r = loc.find(f, prev=None)
        dx = abs(r.anchor[0] - (x + tw // 2)) if r.anchor else 999
        dy = abs(r.anchor[1] - y) if r.anchor else 999
        worst = max(worst, dx, dy)
        ok_all = ok_all and r.matched and dx <= 2 and dy <= 2
    check("4 个随机位置的锚点误差均 ≤2px", ok_all, f"最大误差 {worst}px")

    # 与全分辨率搜峰对比：同一帧结果必须一致
    f = _bg(600, 1000, seed=55)
    f[380:380 + th, 600:600 + tw] = tpl
    r_half = loc.find(f, prev=None)
    loc_full = _bare(tpl)
    loc_full.coarse_scale = 1.0
    r_full = loc_full.find(f, prev=None)
    check("0.5x 与全分辨率结果一致",
          r_half.anchor == r_full.anchor and abs(r_half.score - r_full.score) < 0.02,
          f"{r_half.anchor} vs {r_full.anchor} / {r_half.score:.3f} vs {r_full.score:.3f}")
    check("命中走 nametag_fast（整块早退）", r_half.source == "nametag_fast", r_half.source)
    check("last_global_ms 已记录", r_half is not None and loc.last_global_ms > 0.0,
          f"{loc.last_global_ms:.2f}ms")

    # prev 快路径同样走 0.5x 粗搜 + 精修，锚点不得偏移
    r_prev = loc.find(f, prev=(600 + tw // 2, 380))
    check("prev 快路径锚点仍精确", r_prev.matched and abs(r_prev.anchor[0] - (600 + tw // 2)) <= 2
          and abs(r_prev.anchor[1] - 380) <= 2, str(r_prev.anchor))


# ---------------------------------------------------------------- B
def group_b_hat_disambiguation(tpl, hat):
    print("\n[B] 同屏双铭牌抢锁：帽子联合验证消歧")
    th, tw = tpl.shape
    hh, hw = hat.shape
    f = _bg(600, 1000, seed=11)
    other_x, other_y = 460, 300        # 别人的铭牌，离画面中心更近（500）
    self_x, self_y = 780, 250          # 自己的铭牌
    f[other_y:other_y + th, other_x:other_x + tw] = tpl
    f[self_y:self_y + th, self_x:self_x + tw] = tpl
    self_cx = self_x + tw // 2
    # 帽子按几何关系贴在自己头顶：帽顶 y = 锚点 y - hat_to_feet - 帽高
    hat_y = self_y - int(38) - hh
    f[hat_y:hat_y + hh, self_cx - hw // 2:self_cx - hw // 2 + hw] = hat

    no_hat = _bare(tpl)
    with_hat = _bare(tpl, hats=[("right", hat)])
    r0 = no_hat.find(f, prev=None)
    r1 = with_hat.find(f, prev=None)
    check("同屏两峰都被检出", r0.peaks >= 2, f"peaks={r0.peaks}")
    check("无帽子时按'近中心'优先 → 锁到别人",
          r0.matched and abs(r0.anchor[0] - (other_x + tw // 2)) <= 2,
          f"{r0.anchor}（期望别人 {(other_x + tw // 2, other_y)}）")
    check("有帽子时帽子命中的候选加权胜出 → 锁到自己",
          r1.matched and abs(r1.anchor[0] - self_cx) <= 2 and abs(r1.anchor[1] - self_y) <= 2,
          f"{r1.anchor}（期望自己 {(self_cx, self_y)}）")
    check("消歧后仍是高分命中（未降级）", r1.score >= 0.80 and r1.source == "nametag_fast",
          f"score={r1.score:.3f} source={r1.source}")

    # 帽子不在候选窗口内（贴到画面最左）→ 不应改变选择
    f2 = f.copy()
    f2[hat_y:hat_y + hh, self_cx - hw // 2:self_cx - hw // 2 + hw] = _bg(1, 1, seed=3)[0, 0]
    r_nohat = _bare(tpl, hats=[("right", hat)]).find(f2, prev=None)
    check("帽子不匹配时退回中心优先", abs(r_nohat.anchor[0] - (other_x + tw // 2)) <= 2,
          str(r_nohat.anchor))


# ---------------------------------------------------------------- C
def group_c_gray_zone(tpl, hat):
    print("\n[C] 铭牌灰区（0.55~0.80）：帽子印证 + 用帽子中心微调 feet_x")
    th, tw = tpl.shape
    hh, hw = hat.shape
    rng = np.random.default_rng(21)
    f = _bg(600, 1000, seed=21)
    patch = np.clip(tpl.astype(np.float32) + rng.normal(0, 80, (th, tw)), 0, 255).astype(np.uint8)
    nx, ny = 600, 250
    f[ny:ny + th, nx:nx + tw] = patch
    nametag_cx = nx + tw // 2
    hat_cx = nametag_cx + 6               # 故意偏移 6px，验证 feet_x 会被微调
    hat_y = ny - int(38) - hh
    f[hat_y:hat_y + hh, hat_cx - hw // 2:hat_cx - hw // 2 + hw] = hat

    loc = _bare(tpl, hats=[("right", hat)])
    r = loc.find(f, prev=None)
    check("灰区分数落在 0.55~0.80", 0.55 <= r.score < 0.80, f"{r.score:.3f}")
    check("source = nametag_hat（帽子印证生效）", r.source == "nametag_hat", r.source)
    check("hat_score 达标", r.hat_score >= PlayerLocator.HAT_VERIFY_SCORE, f"{r.hat_score:.2f}")
    check("facing = right", r.facing == "right", r.facing)
    check("feet_x 被微调到帽子中心（+6px）", abs(r.anchor[0] - hat_cx) <= 1,
          f"{r.anchor[0]} vs {hat_cx}")

    # 没有帽子 → 退回多部件投票 / 单峰，source 不再是 nametag_hat
    r2 = _bare(tpl).find(f, prev=None)
    check("无帽子时灰区退回 nametag 投票链路", r2.matched and r2.source != "nametag_hat",
          r2.source)

    # 帽子离得太远（>HAT_SNAP_PX）→ 不允许把 feet_x 拉走
    f3 = f.copy()
    f3[hat_y:hat_y + hh, hat_cx - hw // 2:hat_cx - hw // 2 + hw] = 128
    far_cx = nametag_cx + 40
    f3[hat_y:hat_y + hh, far_cx - hw // 2:far_cx - hw // 2 + hw] = hat
    r3 = _bare(tpl, hats=[("right", hat)]).find(f3, prev=None)
    check("帽子偏差过大时不拉走 feet_x", abs(r3.anchor[0] - nametag_cx) <= 8,
          f"{r3.anchor[0]} vs {nametag_cx}")


# ---------------------------------------------------------------- D
def group_d_fusion_guide(tpl):
    print("\n[D] fusion：prev 丢失 → YOLO player 框扩边当 guide_roi 找回铭牌")
    th, tw = tpl.shape
    f = _bg(600, 1000, seed=31)
    nx, ny = 600, 300
    f[ny:ny + th, nx:nx + tw] = tpl
    loc = _bare(tpl)
    # prev 远离真名字条（模拟丢锁后 prev 已经不可信）
    ar0 = loc.find(f, prev=(90, 400))
    check("opencv 单路用失效 prev 确实找不到", not ar0.matched, ar0.source)

    det = _FakeDetector()
    v = _worker(loc, det, mode="fusion")
    v._last_players = _players((nx - 20, ny, tw + 40, 140), score=0.88)
    v._last_players_ts = time.perf_counter()
    ar = v._locate_player(f, prev=(90, 400))
    check("fusion 由 YOLO 引导找回铭牌", ar.matched and ar.source == "yolo_guided", ar.source)
    check("引导锚点 = 铭牌中心", abs(ar.anchor[0] - (nx + tw // 2)) <= 2, str(ar.anchor))

    # 引导 ROI 覆盖不到 → 不应把结果锁死在引导框里
    v._last_players = _players((10, 10, 60, 60), score=0.88)
    v._last_players_ts = time.perf_counter()
    ar2 = v._locate_player(f, prev=(90, 400))
    check("引导框没用时不会返回引导框内的假坐标",
          (not ar2.matched) or ar2.source != "yolo_guided", f"{ar2.source} {ar2.anchor}")

    # 引导 ROI 的扩边方向：向上留得比向下多（铭牌在头顶）
    x, y, w, h = 500, 400, 100, 120
    rx, ry, rw, rh = VisionWorker._expand_bbox((x, y, w, h), (720, 1280))
    check("guide_roi 向上扩边 > 向下扩边", (y - ry) > (ry + rh - (y + h)),
          f"上={y - ry} 下={ry + rh - (y + h)}")
    check("guide_roi 覆盖人物框", rx <= x and ry <= y and rx + rw >= x + w and ry + rh >= y + h)


# ---------------------------------------------------------------- E
def group_e_yolo_fallback(tpl):
    print("\n[E] fusion：重度遮挡（铭牌/帽子全无）→ YOLO bbox 底边中心兜底")
    f = _bg(600, 1000, seed=41)          # 干净噪点：无铭牌、无帽子
    loc = _bare(tpl)
    check("opencv 单路在遮挡帧上不匹配", not loc.find(f, prev=None).matched)

    det = _FakeDetector()
    v = _worker(loc, det, mode="fusion")
    box = (600, 320, 80, 150)
    v._last_players = _players(box, score=0.83)
    v._last_players_ts = time.perf_counter()
    ar = v._locate_player(f, prev=None)
    check("兜底 source=yolo", ar.source == "yolo", ar.source)
    check("锚点 = bbox 底边中心",
          ar.anchor == (600 + 40, 320 + 150), f"{ar.anchor} vs {(640, 470)}")
    check("score = 检测置信度", abs(ar.score - 0.83) < 1e-6, f"{ar.score:.2f}")

    # 置信度低于 player_yolo_confidence → 不采信
    v._last_players = _players(box, score=0.31)
    v._last_players_ts = time.perf_counter()
    ar2 = v._locate_player(f, prev=None)
    check("低于 player_yolo_confidence 的框不采信", not ar2.matched, f"{ar2.source} {ar2.score}")

    # 人物框过期（>0.35s）→ 不采信
    v._last_players = _players(box, score=0.90)
    v._last_players_ts = time.perf_counter() - 1.0
    ar3 = v._locate_player(f, prev=None)
    check("过期人物框不采信", not ar3.matched, f"{ar3.source}")


# ---------------------------------------------------------------- F
def group_f_modes(tpl):
    print("\n[F] 三模式切换 + 无 player 类别模型的向后兼容")
    th, tw = tpl.shape
    f = _bg(600, 1000, seed=51)
    nx, ny = 500, 300
    f[ny:ny + th, nx:nx + tw] = tpl
    loc = _bare(tpl)
    box = (nx - 20, ny, tw + 40, 160)

    det = _FakeDetector()
    v_open = _worker(loc, det, mode="opencv")
    v_yolo = _worker(loc, det, mode="yolo")
    v_fuse = _worker(loc, det, mode="fusion")
    for v in (v_open, v_yolo, v_fuse):
        v._last_players = _players(box, score=0.90)
        v._last_players_ts = time.perf_counter()

    r_open = v_open._locate_player(f, prev=None)
    check("opencv 模式 → 只走铭牌", r_open.matched and r_open.source.startswith("nametag"),
          r_open.source)
    r_yolo = v_yolo._locate_player(f, prev=None)
    check("yolo 模式 → 只取 bbox 底边中心",
          r_yolo.source == "yolo" and r_yolo.anchor == (nx + tw // 2, ny + 160),
          f"{r_yolo.source} {r_yolo.anchor}")
    r_fuse = v_fuse._locate_player(f, prev=None)
    check("fusion 有铭牌时优先铭牌（不用 YOLO）",
          r_fuse.source.startswith("nametag") and abs(r_fuse.anchor[0] - (nx + tw // 2)) <= 2,
          f"{r_fuse.source} {r_fuse.anchor}")

    # 模型不含 player 类别 → fusion / yolo 都退化到 opencv，且不报错
    det_np = _FakeDetector(names={"0": "monster", "1": "mob"})
    check("无 player 类别 → has_player_class=False", det_np.has_player_class is False)
    for mode in ("fusion", "yolo"):
        v = _worker(loc, det_np, mode=mode)
        check(f"{mode} 模式自动降级为 opencv", v.effective_player_mode() == "opencv",
              v.effective_player_mode())
        r = v._locate_player(f, prev=None)
        check(f"{mode} 降级后仍能定位铭牌", r.matched and r.source.startswith("nametag"),
              r.source)

    # 无检测器（--no-yolo）同样降级
    v_nodet = _worker(loc, None, mode="fusion")
    check("detector=None 时 fusion 降级 opencv", v_nodet.effective_player_mode() == "opencv")

    # 非法模式名回落到 fusion
    v_bad = _worker(loc, det, mode="bogus")
    check("非法模式名回落到 fusion", v_bad.player_mode == "fusion", v_bad.player_mode)

    # 类别映射
    check("_class_ids: player/hero 都认",
          YoloDetector._class_ids({"0": "monster", "1": "player", "2": "Hero"},
                                  ["player", "hero"]) == frozenset({1, 2}))
    check("_class_ids: 无匹配返回空集",
          YoloDetector._class_ids({"0": "monster"}, ["player", "hero"]) == frozenset())
    check("_class_ids: 空名单返回空集",
          YoloDetector._class_ids({"1": "player"}, []) == frozenset())


# ---------------------------------------------------------------- G
def group_g_exclusion_regions(tpl):
    print("\n[G] player=True 的 UI 屏蔽区过滤（PlayerLocator / YoloDetector）")
    th, tw = tpl.shape
    region = {"x": 560, "y": 270, "w": 200, "h": 60, "monster": True, "player": True,
              "label": "ad_banner"}
    f = _bg(600, 1000, seed=61)
    nx, ny = 620, 280
    f[ny:ny + th, nx:nx + tw] = tpl

    rects = regions_as_rects([region, dict(region, player=False, label="monster_only")], "player")
    check("regions_as_rects 只取 player=True", len(rects) == 1, str(rects))

    r_block = PlayerLocator(TPL_DIR, exclusion_regions=[region]).find(f, prev=None) \
        if os.path.isfile(os.path.join(TPL_DIR, "player_nametag.png")) else None
    if r_block is not None:
        check("铭牌整体落在屏蔽区 → 不采信",
              not r_block.matched or not (560 <= r_block.anchor[0] <= 760),
              f"{r_block.anchor}")

    # 用合成模板版定位器复核（不依赖实机模板尺寸）
    loc_blk = _bare(tpl, regions=[(560, 270, 200, 60)])
    r_b = loc_blk.find(f, prev=None)
    check("合成定位器：屏蔽区内不采信", not r_b.matched, f"{r_b.anchor}")

    # 同一个矩形但 player=False → 不挡人物
    f2 = _bg(600, 1000, seed=62)
    f2[ny:ny + th, nx:nx + tw] = tpl
    loc_ok = _bare(tpl, regions=[])
    r_ok = loc_ok.find(f2, prev=None)
    check("无屏蔽区时正常命中", r_ok.matched and abs(r_ok.anchor[0] - (nx + tw // 2)) <= 2,
          str(r_ok.anchor))

    # prev 落在屏蔽区 → 丢弃 prev 重新全局（不允许在禁区里"命中"）
    r_prev_bad = loc_blk.find(f2, prev=(630, 285))
    check("prev 落在屏蔽区 → 丢弃并重建", not r_prev_bad.matched, str(r_prev_bad.anchor))

    # YoloDetector 侧：player 屏蔽区只挡人物框
    d = YoloDetector.__new__(YoloDetector)
    d.exclusion_regions = [{"x": 0, "y": 690, "w": 1366, "h": 78}]
    d.player_regions = [region, {"x": 0, "y": 690, "w": 1366, "h": 78}]
    check("YOLO：人物框落在 player 屏蔽区 → 丢弃",
          d._excluded(600, 275, 60, 40, d.player_regions) is True)
    check("YOLO：人物框在画面中央 → 保留",
          d._excluded(500, 300, 60, 40, d.player_regions) is False)

    # VisionWorker 侧的同类过滤
    v = _worker(_bare(tpl), _FakeDetector(), mode="fusion")
    v._player_regions = ((560, 270, 200, 60),)
    check("VisionWorker：屏蔽区内的人物框被剔除", v._bbox_in_region((600, 275, 60, 40)) is True)
    check("VisionWorker：正常人物框保留", v._bbox_in_region((300, 300, 60, 40)) is False)


# ---------------------------------------------------------------- H
def group_h_benchmark(tpl):
    print("\n[H] 性能基准（1366x768，单线程，模拟视觉线程）")
    cv2.setNumThreads(1)
    th, tw = tpl.shape
    f = _bg(768, 1366, seed=71)
    nx, ny = 600, 380
    f[ny:ny + th, nx:nx + tw] = tpl
    loc = _bare(tpl)
    roi = (nx - 60, ny - 60, tw + 120, th + 200)

    for _ in range(3):
        loc.find(f, prev=(nx + tw // 2, ny))
        loc.find(f, prev=None)
        loc.find(f, guide_roi=roi, guide_source="yolo_guided")

    t0 = time.perf_counter()
    for _ in range(30):
        loc.find(f, prev=(nx + tw // 2, ny))
    prev_ms = (time.perf_counter() - t0) / 30 * 1000

    t0 = time.perf_counter()
    for _ in range(12):
        loc.find(f, prev=None)
    glob_ms = (time.perf_counter() - t0) / 12 * 1000

    t0 = time.perf_counter()
    for _ in range(30):
        loc.find(f, guide_roi=roi, guide_source="yolo_guided")
    guide_ms = (time.perf_counter() - t0) / 30 * 1000

    print(f"      有 prev           : {prev_ms:6.2f} ms  (预算 ≤3.00)")
    print(f"      无 prev 全局搜峰  : {glob_ms:6.2f} ms  (预算 ≤8.00)")
    print(f"      带 guide_roi      : {guide_ms:6.2f} ms  (预算 ≤3.00)")
    check("有 prev ≤3ms", prev_ms <= 3.0, f"{prev_ms:.2f}ms")
    check("无 prev 全局搜峰 ≤8ms", glob_ms <= 8.0, f"{glob_ms:.2f}ms")
    check("带 guide_roi ≤3ms", guide_ms <= 3.0, f"{guide_ms:.2f}ms")

    # 粗搜相比全分辨率整幅搜索的加速比
    loc_full = _bare(tpl)
    loc_full.coarse_scale = 1.0
    for _ in range(2):
        loc_full.find(f, prev=None)
    t0 = time.perf_counter()
    for _ in range(8):
        loc_full.find(f, prev=None)
    full_ms = (time.perf_counter() - t0) / 8 * 1000
    print(f"      全分辨率对照     : {full_ms:6.2f} ms  → 加速 {full_ms / max(glob_ms, 1e-6):.1f}x")
    check("0.5x 粗搜比全分辨率快 ≥2x", full_ms / max(glob_ms, 1e-6) >= 2.0,
          f"{full_ms:.1f}ms / {glob_ms:.1f}ms")


def main():
    print("=" * 70)
    print("人物识别三模式（opencv / yolo / fusion）离屏回归  C-186")
    print("=" * 70)
    tpl = _read("player_nametag.png")
    if tpl is None:
        print("[跳过] assets/templates/player_nametag.png 不存在")
        return 1
    hat = _read("hat_right.png")
    if hat is None:
        hat = np.random.default_rng(9).integers(0, 256, size=(24, 48), dtype=np.uint8)
    else:
        hat = cv2.resize(hat, (48, max(12, int(48 * hat.shape[0] / max(1, hat.shape[1])))))
    print(f"模板：铭牌 {tpl.shape[1]}x{tpl.shape[0]}，帽子 {hat.shape[1]}x{hat.shape[0]}")

    group_a_coarse_refine(tpl)
    group_b_hat_disambiguation(tpl, hat)
    group_c_gray_zone(tpl, hat)
    group_d_fusion_guide(tpl)
    group_e_yolo_fallback(tpl)
    group_f_modes(tpl)
    group_g_exclusion_regions(tpl)
    group_h_benchmark(tpl)

    ok = all(c for _, c in RESULTS)
    print("\n" + "=" * 70)
    print(f"共 {len(RESULTS)} 项，通过 {sum(1 for _, c in RESULTS if c)} 项")
    print("总判定:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
