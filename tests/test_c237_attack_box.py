"""test_c237_attack_box.py - C-237 攻击盒范围（150/150/100/100）+ CLI 自定义的离线单测

覆盖：
  A. config.json 里 `grind.attack` = front/back 150、up/down 100
  B. `build_box` 几何：以角色锚点为中心 300×200；身前/身后 120px 都命中，260px 不命中
  C. `front == back` 时朝向不再影响盒子（等价双向），并提示若要方向性需给不同值
  D. `--attack-front/back/up/down` CLI 覆盖能被解析

运行：python tests/test_c237_attack_box.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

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


def load_attack_cfg():
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    return dict((cfg.get("grind") or {}).get("attack") or {})


def params_from(a):
    from src.engine.attack_range import AttackParams
    return AttackParams(front=int(a["front"]), back=int(a["back"]),
                        up=int(a["up"]), down=int(a["down"]),
                        two_way=bool(a.get("two_way", False)),
                        min_targets=int(a.get("min_targets", 1)),
                        mode=str(a.get("mode", "aabb")))


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. config.json 攻击盒数值 ---")
    a = load_attack_cfg()
    check("A1 front = 150", int(a.get("front", -1)) == 150, f"={a.get('front')}")
    check("A2 back = 150", int(a.get("back", -1)) == 150, f"={a.get('back')}")
    check("A3 up = 100", int(a.get("up", -1)) == 100, f"={a.get('up')}")
    check("A4 down = 100", int(a.get("down", -1)) == 100, f"={a.get('down')}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 盒子几何与命中判定 ---")
    from src.engine.attack_range import build_box, in_box
    p = params_from(load_attack_cfg())
    anchor = (683, 500)
    box = build_box(anchor, "right", p, frame_w=1366)
    w = box[2] - box[0]
    h = box[3] - box[1]
    check("B1 盒子宽 = front+back = 300", abs(w - 300.0) < 1e-6, f"w={w:.0f}")
    check("B2 盒子高 = up+down = 200", abs(h - 200.0) < 1e-6, f"h={h:.0f}")
    check("B3 左右对称（front==back）",
          abs((anchor[0] - box[0]) - (box[2] - anchor[0])) < 1e-6,
          f"l={anchor[0]-box[0]:.0f} r={box[2]-anchor[0]:.0f}")

    check("B4 身前 120px 命中", in_box((683 + 100, 470, 40, 40), box, p.mode) is True)
    check("B5 身后 120px 命中", in_box((683 - 160, 470, 40, 40), box, p.mode) is True)
    check("B6 身前 260px 不命中", in_box((683 + 240, 470, 40, 40), box, p.mode) is False)
    check("B7 上方 80px 命中", in_box((683, 400, 40, 40), box, p.mode) is True)
    check("B8 上方 180px 不命中", in_box((683, 300, 40, 40), box, p.mode) is False)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. front==back 时朝向不影响盒子 ---")
    from src.engine.attack_range import build_box
    p = params_from(load_attack_cfg())
    b_r = build_box((683, 500), "right", p, frame_w=1366)
    b_l = build_box((683, 500), "left", p, frame_w=1366)
    check("C1 朝向 left/right 盒子一致", b_r == b_l, f"{b_r} vs {b_l}")
    check("C2 因此等价于双向判定", p.front == p.back,
          f"front={p.front} back={p.back}")

    # 非对称示例（说明"要方向性就给不同值"）
    p2 = params_from({"front": 200, "back": 40, "up": 100, "down": 100})
    b2 = build_box((683, 500), "right", p2, frame_w=1366)
    check("C3 非对称时盒子偏向朝向侧",
          (b2[2] - 683) > (683 - b2[0]),
          f"l={683-b2[0]:.0f} r={b2[2]-683:.0f}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. CLI 覆盖可解析 ---")
    import run_grind as rg
    ap = rg.build_parser()
    a = ap.parse_args([])
    check("D1 默认不覆盖（None）",
          a.attack_front is None and a.attack_back is None
          and a.attack_up is None and a.attack_down is None)
    b = ap.parse_args(["--attack-front", "180", "--attack-back", "60",
                       "--attack-up", "120", "--attack-down", "80"])
    check("D2 四个参数都能解析",
          (b.attack_front, b.attack_back, b.attack_up, b.attack_down) == (180, 60, 120, 80),
          f"{b.attack_front}/{b.attack_back}/{b.attack_up}/{b.attack_down}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
