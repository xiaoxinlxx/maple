"""test_templates_unified.py —— C-183 模板整合回归（只用 3 张：铭牌 + 左帽 + 右帽）

验证：
  组 1  模板目录只放 3 张时，PlayerLocator / HeroLocator 都能加载
  组 2  PlayerLocator 全局搜索命中铭牌，锚点 x/y 正确（铭牌顶边 = 脚底）
  组 3  铭牌被遮 → 帽子兜底定位 + facing 正确
  组 4  HeroLocator 走同一套 3 张也能定位、能给朝向
  组 5  旧目录只有 player_hat.png（无左右帽）→ 仍可用，facing 为空
  组 6  模板缺失 → available=False，find() 不抛异常

运行：.venv\\Scripts\\python.exe tools\\test_templates_unified.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.vision.player_locator import PlayerLocator, HAT_FILES  # noqa: E402
from src.vision.hero_locator import HeroLocator  # noqa: E402

TPL_DIR = os.path.join(ROOT, "assets", "templates")
KEEP = ("player_nametag.png", "hat_left.png", "hat_right.png")

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [OK]   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  ({detail})" if detail else ""))


def _tmpdir_with(files):
    d = tempfile.mkdtemp(prefix="tpl_")
    for f in files:
        src = os.path.join(TPL_DIR, f)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(d, f))
    return d


def _imread(path):
    """项目路径含中文，cv2.imread 会读不到 → 统一走 imdecode。"""
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def _read(name):
    p = os.path.join(TPL_DIR, name)
    img = _imread(p)
    assert img is not None, f"模板缺失：{p}"
    return img


def _bg(h=720, w=1280, seed=7):
    """低频噪声底图：纯色会让 TM_CCOEFF_NORMED 退化，噪声太细又不像游戏画面。"""
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 190, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)


def _stick(frame, tpl, x, y):
    h, w = tpl.shape[:2]
    frame[y:y + h, x:x + w] = tpl
    return frame


def group1_load():
    print("\n[组 1] 只保留 3 张模板时两套定位器都能加载")
    d = _tmpdir_with(KEEP)
    try:
        pl = PlayerLocator(d)
        check("PlayerLocator.available", pl.available is True)
        n_parts = len(pl.parts)
        check("铭牌至少切出 4 个部件（full/left/right/mid）", n_parts >= 4,
              f"{[p[0] for p in pl.parts]}")
        # 部件数取决于模板尺寸：h>=24 且 w>=48 才会额外切 6 块小片（抗遮挡投票）。
        # 新客户端的小号名字条只有 ~73×16，拿不到这 6 块 —— 属已知限制，不是缺陷。
        print("         （当前铭牌 {} × {} → {} 个部件；≥48×24 才有 10 个）"
              .format(pl.nametag_size[0], pl.nametag_size[1], n_parts))
        check("加载到左右两张帽子", len(pl.hats) == 2,
              f"{[(f, h.shape) for f, h in pl.hats]}")
        check("朝向标签正确", [f for f, _ in pl.hats] == ["left", "right"],
              str([f for f, _ in pl.hats]))
        check("hat 兼容字段仍指向首选帽子", pl.hat is not None)

        hl = HeroLocator(d)
        check("HeroLocator.available", hl.available is True)
        check("HeroLocator 读到铭牌", len(hl.plates) == 1,
              str([p.shape for p in hl.plates]))
        check("HeroLocator 左右帽齐全", hl.hat_l is not None and hl.hat_r is not None)
    finally:
        shutil.rmtree(d, ignore_errors=True)

    print("\n[组 1b] 大尺寸铭牌（≥48×24）仍切 10 个部件")
    bak = os.path.join(TPL_DIR, "player_nametag.png.bak")
    if not os.path.isfile(bak):
        check("存在 player_nametag.png.bak 用于大模板测试", False, "无备份，跳过")
    else:
        d2 = tempfile.mkdtemp(prefix="tpl_big_")
        try:
            shutil.copy2(bak, os.path.join(d2, "player_nametag.png"))
            pl2 = PlayerLocator(d2)
            check("大铭牌切 10 块", len(pl2.parts) == 10,
                  f"{pl2.nametag_size} → {len(pl2.parts)}")
        finally:
            shutil.rmtree(d2, ignore_errors=True)


def group2_nametag():
    print("\n[组 2] 全局搜索：铭牌命中，锚点 = (铭牌中心X, 铭牌顶Y)")
    pl = PlayerLocator(TPL_DIR)
    tpl = _read("player_nametag.png")
    th, tw = tpl.shape[:2]
    x, y = 600, 380
    frame = _stick(_bg(), tpl, x, y)
    r = pl.find(frame, prev=None)
    check("命中", r.matched is True, f"source={r.source} score={r.score:.3f}")
    check("score 足够高", r.score >= 0.90, f"{r.score:.3f}")
    if r.matched:
        check("锚点 X ≈ 铭牌中心", abs(r.anchor[0] - (x + tw / 2)) <= 6,
              f"{r.anchor[0]} vs {x + tw / 2:.0f}")
        check("锚点 Y ≈ 铭牌顶边（feet_offset_y=0）",
              abs(r.anchor[1] - y) <= 6, f"{r.anchor[1]} vs {y}")

    print("\n[组 2b] 有 prev 时小窗口快路径")
    r2 = pl.find(frame, prev=(x + tw // 2, y))
    check("prev 快路径命中", r2.matched and r2.source == "nametag_fast",
          f"source={r2.source} score={r2.score:.3f}")


def group3_hat_fallback():
    print("\n[组 3a] 帽子兜底链路（直接调 _find_hat，隔离铭牌碎片干扰）")
    pl = PlayerLocator(TPL_DIR)
    for want in ("hat_right.png", "hat_left.png"):
        tpl = _read(want)
        th, tw = tpl.shape[:2]
        x, y = 640, 300
        frame = _stick(_bg(seed=11), tpl, x, y)      # 画面里只有帽子，没有铭牌
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        r = pl._find_hat(gray, prev=None)
        expect = "right" if "right" in want else "left"
        check(f"{want} → 兜底命中", r is not None and r.matched,
              f"score={getattr(r, 'score', 0):.3f}")
        check(f"{want} → source=hat", getattr(r, "source", "") == "hat",
              getattr(r, "source", ""))
        check(f"{want} → facing={expect}", getattr(r, "facing", "") == expect,
              getattr(r, "facing", ""))
        if r is not None and r.matched:
            check(f"{want} → 锚点 X ≈ 帽子中心", abs(r.anchor[0] - (x + tw / 2)) <= 8,
                  f"{r.anchor[0]} vs {x + tw / 2:.0f}")
            check(f"{want} → 脚底 Y = 帽顶 + 帽高 + hat_to_feet",
                  abs(r.anchor[1] - (y + th + pl.hat_to_feet)) <= 8,
                  f"{r.anchor[1]} vs {y + th + pl.hat_to_feet:.0f}")

    print("\n[组 3b] find() 整体兜底：铭牌分数被压到阈值下 → 落到帽子")
    # 合成图里帽子的纹理会让铭牌碎片打到 ~0.61（真实画面不会），
    # 这里把 min_score 提到 0.72 模拟「铭牌确实看不清」，专测兜底分支。
    strict = PlayerLocator(TPL_DIR, min_score=0.72)
    tpl = _read("hat_right.png")
    th, tw = tpl.shape[:2]
    frame = _stick(_bg(seed=23), tpl, 640, 300)
    r = strict.find(frame, prev=None)
    check("落到帽子兜底", r.matched and r.source == "hat",
          f"source={r.source} score={r.score:.3f}")
    check("兜底时 facing=right", r.facing == "right", r.facing)
    check("兜底 Y 在帽子下方（>帽顶）", r.matched and r.anchor[1] > 300 + th,
          str(getattr(r, "anchor", None)))


def group4_hero_locator():
    print("\n[组 4] HeroLocator 用同一套 3 张：铭牌定位 + 朝向")
    hl = HeroLocator(TPL_DIR)
    tpl = _read("player_nametag.png")
    th, tw = tpl.shape[:2]
    x, y = 520, 400
    frame = _stick(_bg(seed=13), tpl, x, y)
    pose = hl.find(frame, prev=None)
    check("铭牌命中", pose.matched is True, f"source={pose.source} s={pose.plate_score:.3f}")
    check("source=nameplate", pose.source == "nameplate", pose.source)
    if pose.matched:
        check("锚点 X ≈ 铭牌中心", abs(pose.anchor[0] - (x + tw / 2)) <= 8,
              f"{pose.anchor[0]} vs {x + tw / 2:.0f}")
        check("锚点 Y ≈ 铭牌顶边", abs(pose.anchor[1] - y) <= 8,
              f"{pose.anchor[1]} vs {y}")

    print("\n[组 4b] 只有右帽时 HeroLocator 也能兜底并判朝向")
    hat = _read("hat_right.png")
    hh, hw = hat.shape[:2]
    f2 = _stick(_bg(seed=17), hat, 700, 320)
    p2 = hl.find(f2, prev=None)
    check("帽子兜底命中", p2.matched is True, f"source={p2.source}")
    if p2.matched:
        check("facing=right", p2.facing == "right", str(p2.facing))


def group5_legacy_hat():
    print("\n[组 5] 旧目录（只有 player_hat.png，无左右帽）仍可用")
    src = os.path.join(TPL_DIR, "player_hat.png.bak")
    if not os.path.isfile(src):
        check("存在 player_hat.png.bak 用于兼容测试", False, "已无备份，跳过")
    else:
        d = tempfile.mkdtemp(prefix="tpl_old_")
        try:
            shutil.copy2(os.path.join(TPL_DIR, "player_nametag.png"),
                         os.path.join(d, "player_nametag.png"))
            shutil.copy2(src, os.path.join(d, "player_hat.png"))
            pl = PlayerLocator(d)
            check("单帽子也能加载", len(pl.hats) == 1, str(len(pl.hats)))
            check("facing 留空（不分朝向）", pl.hats[0][0] == "", repr(pl.hats[0][0]))
            tpl = _imread(os.path.join(d, "player_hat.png"))
            frame = _stick(_bg(seed=19), tpl, 660, 320)
            r = pl.find(frame, prev=None)
            check("单帽子兜底仍能命中", r.matched is True,
                  f"source={r.source} score={r.score:.3f}")
        finally:
            shutil.rmtree(d, ignore_errors=True)

    print("\n[组 5b] HAT_FILES 顺序：左右帽优先，player_hat 只作回落")
    check("HAT_FILES 首项是 hat_left", HAT_FILES[0] == "hat_left.png", str(HAT_FILES))


def group6_empty():
    print("\n[组 6] 目录为空 → available=False，find() 不抛异常")
    d = tempfile.mkdtemp(prefix="tpl_empty_")
    try:
        pl = PlayerLocator(d)
        check("PlayerLocator.available=False", pl.available is False)
        r = pl.find(np.zeros((720, 1280, 3), np.uint8), prev=None)
        check("PlayerLocator 返回未匹配", r.matched is False and r.anchor is None)
        hl = HeroLocator(d)
        check("HeroLocator.available=False", hl.available is False)
        p = hl.find(np.zeros((720, 1280, 3), np.uint8), prev=None)
        check("HeroLocator 返回未匹配", p.matched is False)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def group7_perf():
    print("\n[组 7] 定位耗时（真机 1280×720 画面尺度）")
    import time
    pl = PlayerLocator(TPL_DIR)
    tpl = _read("player_nametag.png")
    frame = _stick(_bg(), tpl, 600, 380)
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        pl.find(frame, prev=(600 + tpl.shape[1] // 2, 380))
    prev_ms = (time.perf_counter() - t0) / n * 1000
    check("prev 快路径 < 25ms", prev_ms < 25.0, f"{prev_ms:.2f}ms")
    t0 = time.perf_counter()
    for _ in range(5):
        pl.find(frame, prev=None)
    glob_ms = (time.perf_counter() - t0) / 5 * 1000
    check("全局搜索 < 120ms", glob_ms < 120.0, f"{glob_ms:.2f}ms")


def _read_any(names):
    for n in names:
        img = _imread(os.path.join(TPL_DIR, n))
        if img is not None:
            return img
    return None


def group8_hud_reject():
    """C-185：HUD 禁区过滤（真机在左下角聊天栏打出 0.98+ 假峰，导致永久误锁）。"""
    print("\n[组 8] HUD 禁区过滤（底部聊天栏假峰 / 左上小地图）")
    pl = PlayerLocator(TPL_DIR)
    tpl = _read("player_nametag.png")
    th, tw = tpl.shape[:2]
    true_x, true_y = 600, 380
    true_cx = true_x + tw / 2.0

    # 真名字条在中央偏下，另在底部 HUD 贴一块同样的图案（同分假峰，且更靠近画面中心）
    frame = _bg()
    _stick(frame, tpl, true_x, true_y)
    _stick(frame, tpl, 560, 680)
    check("HUD 底部阈值落在禁区内", 680 >= frame.shape[0] * PlayerLocator.HUD_BOTTOM_RATIO)

    ar = pl.find(frame, prev=None)
    check("全局搜索命中真名字条（未被底部假峰抢走）", ar.matched is True,
          f"matched={ar.matched} anchor={ar.anchor}")
    if ar.matched:
        check("锚点 x 正确", abs(ar.anchor[0] - (true_cx)) <= 8, str(ar.anchor))
        check("锚点 y 在禁区内之外", ar.anchor[1] < frame.shape[0] * PlayerLocator.HUD_BOTTOM_RATIO,
              str(ar.anchor))

    # 误锁恢复：prev 被喂了 HUD 哨兵（真机实测的 119,702）
    ar2 = pl.find(frame, prev=(119, 702))
    check("prev 落在禁区 → 丢弃 prev 重建", ar2.matched is True and ar2.anchor is not None,
          f"anchor={ar2.anchor}")
    if ar2.matched and ar2.anchor:
        check("重建后回到真名字条", abs(ar2.anchor[0] - true_cx) <= 8, str(ar2.anchor))

    # 只有 HUD 假峰：宁可报未匹配，也不能把锚点交到禁区
    only_hud = _bg(seed=11)
    _stick(only_hud, tpl, 560, 680)
    ar3 = pl.find(only_hud, prev=None)
    ok3 = (ar3.matched is False) or (
        ar3.anchor is not None
        and ar3.anchor[1] < only_hud.shape[0] * PlayerLocator.HUD_BOTTOM_RATIO
        and not (ar3.anchor[0] <= PlayerLocator.HUD_MINIMAP_W
                 and ar3.anchor[1] <= PlayerLocator.HUD_MINIMAP_H))
    check("只剩 HUD 假峰时不返回禁区锚点", ok3, f"matched={ar3.matched} anchor={ar3.anchor}")

    # 左上小地图区同理
    mini = _bg(seed=13)
    _stick(mini, tpl, 100, 120)
    ar4 = pl.find(mini, prev=None)
    ok4 = (ar4.matched is False) or not (
        ar4.anchor[0] <= PlayerLocator.HUD_MINIMAP_W and ar4.anchor[1] <= PlayerLocator.HUD_MINIMAP_H)
    check("左上小地图区不被采信", ok4, f"matched={ar4.matched} anchor={ar4.anchor}")


def main():
    print("=" * 66)
    group1_load()
    group2_nametag()
    group3_hat_fallback()
    group4_hero_locator()
    group5_legacy_hat()
    group6_empty()
    group7_perf()
    group8_hud_reject()
    print("=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
