"""test_c356_monster_models_wiring.py —— C-356：三套怪物模型接入校验

验证 `config.monster_models` 覆盖 云彩公园 1-6（200010000/020/040/050/070/080）、
巨人森林（105040306）、寒冰平原（211050000），且对应 `models/<map>/best.onnx` + `model_meta.json`
存在、类别名非空、ONNX 能被 YoloDetector 正常加载。

运行：`.venv\\Scripts\\python.exe tests/test_c356_monster_models_wiring.py`
"""
from __future__ import annotations

import json
import os
import sys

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


EXPECT = {
    "云彩公园1-6": ["200010000", "200020000", "200040000",
                    "200050000", "200070000", "200080000"],
    "巨人森林": ["105040306"],
    "寒冰平原": ["211050000"],
    "死亡之林1-4": ["211041100", "211041200", "211041300", "211041400"],
}
EXPECT_CLASSES = {
    "200010000": {"蝴蝶精_3000001", "蝴蝶精_3000002", "星光精灵", "月光精灵", "日光精灵"},
    "105040306": {"猴子", "风独眼兽", "黑石头人", "混种石头人"},
    "211050000": {"野狼", "白狼"},
    "211041100": {"僵尸", "黑山老妖"},
    "211041400": {"僵尸", "黑山老妖"},
}


def group_a(cfg):
    print("\n--- A. config.monster_models 覆盖 ---")
    mm = cfg.get("monster_models") or {}
    for zone, mids in EXPECT.items():
        for mid in mids:
            rel = mm.get(mid) or ""
            check(f"A {zone} {mid} 已登记", bool(rel), f"v={rel!r}")
            if rel:
                full = os.path.join(ROOT, rel)
                check(f"A {mid} best.onnx 存在", os.path.isfile(full),
                      f"{rel} {round(os.path.getsize(full) / 1e6, 1)}MB" if os.path.isfile(full) else rel)
                meta = os.path.join(os.path.dirname(full), "model_meta.json")
                check(f"A {mid} model_meta.json 存在", os.path.isfile(meta))


def group_b(cfg):
    print("\n--- B. 类别名与模型加载 ---")
    from src.vision.yolo_detector import YoloDetector
    mm = cfg.get("monster_models") or {}
    for mid, want in EXPECT_CLASSES.items():
        rel = mm.get(mid) or ""
        if not rel:
            check(f"B {mid} 有模型路径", False, "缺失")
            continue
        try:
            det = YoloDetector(os.path.join(ROOT, rel), imgsz=640, conf=0.35, device="cpu")
            got = set(str(v) for v in (det.names or {}).values())
            check(f"B {mid} 可加载且类别正确", got == want, f"got={sorted(got)}")
        except Exception as e:
            check(f"B {mid} 可加载", False, f"{type(e).__name__}: {str(e)[:80]}")


def group_c(cfg):
    print("\n--- C. run_grind 取值口径一致（str(map_id)）---")
    mm = cfg.get("monster_models") or {}
    check("C1 键都是纯数字字符串（与 str(map_id) 对齐）",
          all(str(k).isdigit() for k in mm), f"keys={list(mm)[:6]}")
    check("C2 至少三张新图能按 int→str 命中",
          all(str(m) in mm for m in (200010000, 105040306, 211050000)))


def main():
    print("=" * 74)
    print("C-356 怪物模型接入校验")
    print("=" * 74)
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    group_a(cfg)
    group_b(cfg)
    group_c(cfg)
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
