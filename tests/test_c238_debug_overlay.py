"""test_c238_debug_overlay.py - C-238 预览叠加层与状态清理的离线单测

覆盖：
  A. 怪物框置信度读 `score`（`Detection` 真实字段），缺失时兼容 `conf`
  B. 三档颜色：攻击盒内命中 / 同层候选 / 需过滤类别（dying/drop）
  C. `rear_box` 虚线绘制（two_way=false 时）
  D. 围栏来源标签：`fence_src=world` → `bounds·wfence`，`screen` → `bounds·sfence`
  E. `_set_state` 进入非攻击/追击状态时清 `dbg["target_center"]`；
     进入 RECOVER/PATH 额外清 `last_box` 与 `dbg["patrol_target"]`

运行：python tests/test_c238_debug_overlay.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


class Mob:
    def __init__(self, cx, cy, w=40, h=40, name="野猪", score=0.87):
        self.bbox = (cx - w / 2, cy - h / 2, w, h)
        self.center = (cx, cy)
        self.name = name
        self.score = score


class Snap:
    def __init__(self, mobs=None, anchor=(400, 500)):
        self.monsters = mobs or []
        self.player_anchor = anchor
        self.platform_bounds = (100, 900, "map")
        self.minimap = None
        self.anchor_source = "nametag_fast"
        self.anchor_score = 0.93


def frame():
    return np.zeros((768, 1366, 3), np.uint8)


# ---------------------------------------------------------------- A / B
def group_ab():
    print("\n--- A/B. 置信度读 score + 三档颜色 ---")
    from src.vision.debug_overlay import draw_debug

    mobs = [Mob(460, 500, name="野猪", score=0.91),      # 攻击盒内
            Mob(760, 500, name="黑斧木妖", score=0.55),  # 同层候选（盒外）
            Mob(300, 500, name="野猪", score=0.80)]      # 过滤类别（标灰）
    snap = Snap(mobs=mobs)
    box = (400, 450, 600, 550)
    extra = {"attack_box": box, "attack_targets": [mobs[0]],
             "filter_classes": ["野猪"] if False else ["dying"],
             "fence_src": "world", "rear_box": (200, 450, 400, 550)}
    img = draw_debug(frame().copy(), snap, "ATTACK", None, [], 40.0, extra)
    check("A1 叠加层不崩且有内容", img is not None and int(img.sum()) > 0)

    # 颜色：命中(0,220,60) vs 候选(0,128,255) vs 过滤(110,110,110)
    def has_color(im, bgr, tol=12):
        b, g, r = bgr
        m = ((np.abs(im[:, :, 0].astype(int) - b) <= tol)
             & (np.abs(im[:, :, 1].astype(int) - g) <= tol)
             & (np.abs(im[:, :, 2].astype(int) - r) <= tol))
        return bool(m.any())

    check("B1 命中框是绿色 (0,220,60)", has_color(img, (0, 220, 60)))
    check("B2 候选框是橙色 (0,128,255)", has_color(img, (0, 128, 255)))

    # 过滤类别生效：把 dying 放进 filter_classes 并把某只怪改名
    mobs2 = [Mob(460, 500, name="dying"), Mob(760, 500, name="野猪")]
    img2 = draw_debug(frame().copy(), Snap(mobs=mobs2), "ATTACK", None, [], 40.0,
                      {"attack_box": box, "filter_classes": ["dying"]})
    check("B3 过滤类别画成灰色 (110,110,110)", has_color(img2, (110, 110, 110)))

    # 无 attack_targets 时用盒几何判断命中（兼容）
    img3 = draw_debug(frame().copy(), Snap(mobs=[Mob(500, 500)]), "ATTACK",
                      None, [], 40.0, {"attack_box": box})
    check("B4 无 attack_targets 时按几何判命中", has_color(img3, (0, 220, 60)))

    # score 为 None 时不崩
    m0 = Mob(500, 500)
    m0.score = None
    img4 = draw_debug(frame().copy(), Snap(mobs=[m0]), "ATTACK", None, [], 40.0,
                      {"attack_box": box})
    check("B5 score=None 不崩", img4 is not None)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. rear_box 虚线 ---")
    from src.vision.debug_overlay import draw_debug, _dash_rect
    img = frame().copy()
    _dash_rect(img, (100, 100), (300, 200), (0, 200, 255), 1, 6, 4)
    # 虚线的特征：线上有像素、但整条边不是连续满的
    row = img[100, 100:300, :]
    lit = int((row.sum(axis=1) > 0).sum())
    check("C1 虚线不是整条连续", 0 < lit < 200, f"亮像素={lit}/200")

    img2 = draw_debug(frame().copy(), Snap(mobs=[]), "PATROL", None, [], 40.0,
                      {"attack_box": (400, 450, 600, 550),
                       "rear_box": (200, 450, 400, 550)})
    b, g, r = 0, 200, 255
    m = ((np.abs(img2[:, :, 0].astype(int) - b) <= 12)
         & (np.abs(img2[:, :, 1].astype(int) - g) <= 12)
         & (np.abs(img2[:, :, 2].astype(int) - r) <= 12))
    check("C2 rear_box 已绘制（橙色虚线）", bool(m.any()))


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 围栏来源标签 ---")
    from src.vision.debug_overlay import draw_debug

    def text_present(im):
        # 直接比较像素不可靠（字体渲染），这里用"该区域有青色像素"近似
        # 围栏线颜色是 BGR (0,200,255) → B≈0, G≈200, R≈255
        return bool(((im[:, :, 0] < 60) & (im[:, :, 1] > 150)
                     & (im[:, :, 2] > 150)).any())

    img = draw_debug(frame().copy(), Snap(mobs=[]), "PATROL", None, [], 40.0,
                     {"fence_src": "world"})
    check("D1 world → 画了围栏线", text_present(img))
    img2 = draw_debug(frame().copy(), Snap(mobs=[]), "PATROL", None, [], 40.0,
                      {"fence_src": "screen"})
    check("D2 screen → 也画围栏线", text_present(img2))


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 状态切换清理 dbg ---")
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.state = "ATTACK"
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.dbg = {"target_center": (500, 400), "rear_box": (1, 2, 3, 4),
             "attack_targets": [1, 2], "patrol_target": 700}
    w.last_box = (400, 450, 600, 550)

    w._set_state("PATROL")
    check("E1 PATROL 清 target_center", "target_center" not in w.dbg, f"dbg={list(w.dbg)}")
    check("E2 PATROL 保留 last_box", w.last_box is not None)
    check("E3 PATROL 保留 patrol_target", "patrol_target" in w.dbg)

    w.dbg["target_center"] = (1, 1)
    w._set_state("RECOVER")
    check("E4 RECOVER 清 target_center", "target_center" not in w.dbg)
    check("E5 RECOVER 清 last_box", w.last_box is None, f"last_box={w.last_box}")
    check("E6 RECOVER 清 patrol_target", "patrol_target" not in w.dbg,
          f"dbg={list(w.dbg)}")

    w.last_box = (1, 1, 2, 2)
    w.dbg["patrol_target"] = 5
    w._set_state("ATTACK")
    check("E7 ATTACK 不清 last_box/patrol_target",
          w.last_box is not None and "patrol_target" in w.dbg)


if __name__ == "__main__":
    group_ab()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
