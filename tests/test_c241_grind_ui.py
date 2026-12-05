"""test_c241_grind_ui.py - C-241 控制台 UI 的离线单测（不需要 tkinter 窗口）

覆盖：
  A. `apply_ui_config` 写回不破坏其它字段（monster_models / 排除区等大对象保留）
  B. `build_run_args` 参数拼装（干跑/预览/时长/地图/home/mode/攻击盒覆盖）
  C. `parse_range` / `fmt_range` 解析健壮性
  D. `save_config` 原子写 + `.bak_ui` 备份，且能原样读回
  E. `attack_hold_human` / `attack` 子结构只更新给定键

运行：python tests/test_c241_grind_ui.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile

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


def base_cfg():
    return {
        "client_root": "C:/x",
        "preview": True,
        "grind": {
            "attack_key": "w",
            "jump_key": "alt",
            "mode": "patrol",
            "attack_interval_sec": 0.65,
            "attack_mode": "tap",
            "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                       "two_way": False, "min_targets": 1, "mode": "aabb"},
            "attack_hold_human": {"repress_interval_range": [2.5, 6.0],
                                  "release_ms_range": [45, 110],
                                  "tap_burst_prob": 0.25,
                                  "tap_interval_range": [0.45, 0.85]},
            "auto_switch": {"enabled": True, "extra": "keep"},
            "potions": {"enabled": True, "hp_thr": 0.55},
        },
        "monster_models": {"101040001": "models/101040001/best.onnx"},
        "recognition_exclusion_regions": [{"x": 1, "y": 2, "w": 3, "h": 4}],
    }


def ui_all():
    return {
        "dry_run": True, "preview": False, "seconds": "60",
        "map_id": "101040001", "home_pid": "3", "grind_mode": "patrol",
        "auto_switch": False, "potions": False,
        "attack_key": "CTRL", "jump_key": "Alt",
        "attack_mode": "hold", "attack_interval_sec": "0.5",
        "repress_range": "3, 7", "release_range": "50 120",
        "tap_burst_prob": "1.5", "tap_range": "[0.4,0.9]",
        "box_front": "180", "box_back": "70", "box_up": "120", "box_down": "90",
        "box_two_way": True, "input_driver": "interception",
    }


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. apply_ui_config 不破坏其它字段 ---")
    import grind_ui as G
    cfg = base_cfg()
    before = copy.deepcopy(cfg)
    G.apply_ui_config(cfg, ui_all())

    check("A1 monster_models 保留",
          cfg.get("monster_models") == before["monster_models"],
          f"{cfg.get('monster_models')}")
    check("A2 recognition_exclusion_regions 保留",
          cfg.get("recognition_exclusion_regions") == before["recognition_exclusion_regions"])
    check("A3 client_root 保留", cfg.get("client_root") == "C:/x")
    g = cfg["grind"]
    check("A4 attack_key 小写化", g["attack_key"] == "ctrl", g["attack_key"])
    check("A5 jump_key 小写化", g["jump_key"] == "alt", g["jump_key"])
    check("A6 attack_mode 更新", g["attack_mode"] == "hold", g["attack_mode"])
    check("A7 attack_interval_sec 转 float",
          abs(float(g["attack_interval_sec"]) - 0.5) < 1e-9, g["attack_interval_sec"])
    check("A8 auto_switch.enabled 关闭但保留 extra",
          g["auto_switch"]["enabled"] is False and g["auto_switch"]["extra"] == "keep",
          f"{g['auto_switch']}")
    check("A9 potions.enabled 关闭但保留 hp_thr",
          g["potions"]["enabled"] is False and g["potions"]["hp_thr"] == 0.55,
          f"{g['potions']}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. build_run_args 拼装 ---")
    import grind_ui as G
    cfg = base_cfg()
    ui = ui_all()
    G.apply_ui_config(cfg, ui)
    args = G.build_run_args(cfg, ui)

    def has_pair(flag, val):
        return flag in args and args[args.index(flag) + 1] == str(val)

    check("B1 --map", has_pair("--map", "101040001"), f"{args}")
    check("B2 --home-pid", has_pair("--home-pid", "3"))
    check("B3 --seconds", has_pair("--seconds", "60"))
    check("B4 --grind-mode patrol", has_pair("--grind-mode", "patrol"))
    check("B5 --dry-run 存在", "--dry-run" in args)
    check("B6 预览关闭 → --no-preview", "--no-preview" in args and "--preview" not in args)
    check("B7 --attack-front 180", has_pair("--attack-front", "180"), f"{args}")
    check("B8 --attack-back 70", has_pair("--attack-back", "70"))
    check("B9 --input-driver", has_pair("--input-driver", "interception"))

    # 空 map/home/seconds 不产生参数
    ui2 = {"dry_run": True, "preview": True, "seconds": "", "map_id": "",
           "home_pid": "", "grind_mode": "patrol"}
    args2 = G.build_run_args(base_cfg(), ui2)
    # C-261：空时长 = 一直运行，必须显式传 --seconds 0（不能落回 default=30）
    check("B10 空 map/home 不拼参数；空时长显式 --seconds 0",
          "--map" not in args2 and "--home-pid" not in args2
          and "--seconds" in args2 and args2[args2.index("--seconds") + 1] == "0",
          f"{args2}")
    check("B11 预览开启 → --preview", "--preview" in args2 and "--no-preview" not in args2)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. parse_range / fmt_range ---")
    import grind_ui as G
    cases = [("2.5, 6", [2.5, 6.0]), ("[2.5,6]", [2.5, 6.0]), ("2.5 6", [2.5, 6.0]),
             ("6,2.5", [2.5, 6.0]), ("", [2.5, 6.0]), ("abc", [2.5, 6.0])]
    for text, want in cases:
        got = G.parse_range(text, (2.5, 6.0))
        check(f"C parse_range({text!r}) → {want}", got == want, f"got={got}")
    check("C3 fmt_range 正常", G.fmt_range([2.5, 6.0]) == "2.5, 6")
    check("C4 fmt_range 脏值不崩", isinstance(G.fmt_range(None), str))

    # 越界 clamp：tap_burst_prob 1.5 → 1.0
    cfg = base_cfg()
    G.apply_ui_config(cfg, {"tap_burst_prob": "1.5"})
    check("C5 tap_burst_prob 截到 1.0",
          abs(cfg["grind"]["attack_hold_human"]["tap_burst_prob"] - 1.0) < 1e-9,
          f"{cfg['grind']['attack_hold_human']['tap_burst_prob']}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. save_config 原子写 + 备份 ---")
    import grind_ui as G
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "config.json")
        cfg = base_cfg()
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)
        G.apply_ui_config(cfg, ui_all())
        G.save_config(cfg, path=p)
        check("D1 备份文件已生成", os.path.isfile(p + ".bak_ui"))
        back = json.load(open(p + ".bak_ui", encoding="utf-8"))
        check("D2 备份是改前内容", back["grind"]["attack_mode"] == "tap",
              back["grind"]["attack_mode"])
        now = json.load(open(p, encoding="utf-8"))
        check("D3 写回后是新值", now["grind"]["attack_mode"] == "hold")
        check("D4 无残留 .tmp", not os.path.isfile(p + ".tmp"))
        check("D5 JSON 可重新解析且字段完整",
              now.get("monster_models") is not None and "grind" in now)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 子结构只更新给定键 ---")
    import grind_ui as G
    cfg = base_cfg()
    G.apply_ui_config(cfg, {"repress_range": "3,7"})
    hh = cfg["grind"]["attack_hold_human"]
    check("E1 repress 更新", hh["repress_interval_range"] == [3.0, 7.0], f"{hh}")
    check("E2 release 保持原值", hh["release_ms_range"] == [45, 110], f"{hh}")
    check("E3 attack 盒子未动",
          cfg["grind"]["attack"]["front"] == 150, f"{cfg['grind']['attack']}")
    check("E4 attack.min_targets 等字段保留",
          cfg["grind"]["attack"].get("min_targets") == 1
          and cfg["grind"]["attack"].get("mode") == "aabb")

    # 只改盒子
    cfg2 = base_cfg()
    G.apply_ui_config(cfg2, {"box_front": "200", "box_two_way": True})
    ab = cfg2["grind"]["attack"]
    check("E5 只改 front/two_way，其余保留",
          ab["front"] == 200 and ab["two_way"] is True
          and ab["back"] == 150 and ab["up"] == 100 and ab["down"] == 100, f"{ab}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
