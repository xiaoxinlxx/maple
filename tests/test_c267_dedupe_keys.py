"""test_c267_dedupe_keys.py - C-267 技能编辑器与键位设置去重

覆盖：
  A. `RuntimeEngine._set_skill` 不传 key 时**保留**原 key（绝不回退 ctrl/alt）
  B. 只有显式传非空 key 且 sid=="single" 才同步 `grind.attack_key`
  C. 先 `update_params({"attack_key": "q"})` 再存 single 射程，key 仍为 "q"
  D. 清空 key（显式空串）可清槽位，但不影响 grind.attack_key
  E. 桌面端 `apply_ui_config`：空 key 改射程不覆盖攻击键
  F. 前端：`#inSkillKey` 已移除、只读提示存在、btnSkill 不传 key、
     btnKeys 支持清空、输入驱动说明文案

运行：python tests/test_c267_dedupe_keys.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "web"))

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


def fresh_engine(**skills):
    import runtime_engine as RE
    cfg = {"grind": {"attack_key": "w",
                     "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                                "min_targets": 1}},
           "skills": skills or {"single": {"key": "q", "reach": 150, "height": 100,
                                           "aoe": False, "min_targets": 1,
                                           "cooldown": 0.65}}}
    RE.load_config = lambda: cfg
    RE.save_config = lambda c: None
    return RE.RuntimeEngine(cfg=cfg), cfg


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 不传 key 保留原 key ---")
    eng, cfg = fresh_engine()
    r = eng.command("set_skill", {"id": "single", "reach": 180})
    sg = r["skills"]["single"]
    check("A1 key 保留 q（不是 ctrl）", sg["key"] == "q", f"{sg['key']}")
    check("A2 reach 已更新", float(sg["reach"]) == 180.0, f"{sg['reach']}")
    check("A3 grind.attack_key 未被动过", cfg["grind"]["attack_key"] == "w",
          f"{cfg['grind']['attack_key']}")

    # aoe 槽已配置 aoe.key=alt → 改射程不应变 ctrl/alt
    eng2, cfg2 = fresh_engine(single={"key": "q", "reach": 150},
                              aoe={"key": "e", "reach": 200, "aoe": True,
                                   "min_targets": 2, "cooldown": 1.2})
    r2 = eng2.command("set_skill", {"id": "aoe", "height": 140})
    check("A4 aoe 槽不传 key 保留 e", r2["skills"]["aoe"]["key"] == "e",
          f"{r2['skills']['aoe']['key']}")

    # 槽位原本不存在 + 不传 key → 用默认键（合理的首次创建）
    eng3, _ = fresh_engine(single={"key": "q", "reach": 150})
    r3 = eng3.command("set_skill", {"id": "melee_push", "reach": 80})
    mp = r3["skills"]["melee_push"]
    check("A5 新槽位不传 key → 默认键", mp["key"] == "ctrl", f"{mp['key']}")
    check("A6 新槽位参数正常", float(mp["reach"]) == 80.0 and mp["min_targets"] == 1,
          f"{mp}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 只在显式 key 时同步 grind.attack_key ---")
    eng, cfg = fresh_engine()
    eng.command("set_skill", {"id": "single", "key": "Z", "reach": 190})
    check("B1 显式 key → attack_key 同步", cfg["grind"]["attack_key"] == "z",
          f"{cfg['grind']['attack_key']}")
    check("B2 grind.attack 盒同步",
          cfg["grind"]["attack"]["front"] == 190, f"{cfg['grind']['attack']}")

    eng2, cfg2 = fresh_engine()
    eng2.command("set_skill", {"id": "aoe", "key": "R", "reach": 210})
    check("B3 aoe 槽不写 grind.attack_key", cfg2["grind"]["attack_key"] == "w",
          f"{cfg2['grind']['attack_key']}")

    eng3, cfg3 = fresh_engine()
    eng3.command("set_skill", {"id": "single", "reach": 300})
    check("B4 不传 key 时 grind.attack 也不被改",
          cfg3["grind"]["attack"].get("front") == 150, f"{cfg3['grind']['attack']}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. update_params 改键后再存射程 ---")
    eng, cfg = fresh_engine()
    r = eng.command("update_params", {"attack_key": "q"})
    check("C1 update_params 改键生效",
          r.get("changed") == ["attack_key"] and cfg["grind"]["attack_key"] == "q",
          f"{r.get('changed')}")
    check("C2 skills.single.key 同步为 q",
          cfg["skills"]["single"]["key"] == "q", f"{cfg['skills']['single']['key']}")
    r2 = eng.command("set_skill", {"id": "single", "reach": 180, "cooldown": 0.5})
    check("C3 保存射程后 key 仍 q", r2["skills"]["single"]["key"] == "q",
          f"{r2['skills']['single']['key']}")
    check("C4 attack_key 仍 q", cfg["grind"]["attack_key"] == "q")
    check("C5 射程已改", float(r2["skills"]["single"]["reach"]) == 180.0)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 显式清空 key ---")
    eng, cfg = fresh_engine()
    r = eng.command("set_skill", {"id": "aoe", "key": ""})
    check("D1 显式空串 → 槽位 key 清空", r["skills"]["aoe"]["key"] == "",
          f"{r['skills']['aoe']['key']!r}")
    check("D2 清空 aoe 不影响 attack_key", cfg["grind"]["attack_key"] == "w")
    eng2, cfg2 = fresh_engine()
    eng2.command("set_skill", {"id": "single", "key": ""})
    check("D3 清空 single 不改 attack_key", cfg2["grind"]["attack_key"] == "w",
          f"{cfg2['grind']['attack_key']}")


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 桌面端去重 ---")
    import grind_ui as G
    cfg = {"grind": {"attack_key": "q", "attack": {"front": 150, "up": 100}},
           "skills": {"single": {"key": "q", "reach": 150, "height": 100,
                                 "aoe": False, "min_targets": 1, "cooldown": 0.65}}}
    G.apply_ui_config(cfg, {"skill_slot": "single", "skill_reach": "180",
                            "skill_key": "", "skill_height": "120"})
    check("E1 空 key + 改射程 → 键保持 q",
          cfg["skills"]["single"]["key"] == "q", f"{cfg['skills']['single']['key']}")
    check("E2 射程/高度生效",
          float(cfg["skills"]["single"]["reach"]) == 180.0
          and float(cfg["skills"]["single"]["height"]) == 120.0,
          f"{cfg['skills']['single']}")
    check("E3 grind.attack_key 仍 q", cfg["grind"]["attack_key"] == "q",
          f"{cfg['grind']['attack_key']}")
    check("E4 grind.attack.front 未被改", cfg["grind"]["attack"].get("front") == 150,
          f"{cfg['grind']['attack']}")

    G.apply_ui_config(cfg, {"skill_slot": "single", "skill_key": "Z"})
    check("E5 显式 key → 同步 attack_key", cfg["grind"]["attack_key"] == "z",
          f"{cfg['grind']['attack_key']}")

    try:
        app = G.GrindConsole()
        app.update_idletasks()
        uiv = app._ui_values()
        check("E6 桌面技能槽仍输出 key（供显式修改）", "skill_key" in uiv,
              f"{uiv.get('skill_key')!r}")
    finally:
        try:
            app.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 前端 ---")
    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("F1 已移除 #inSkillKey 输入框", 'id="inSkillKey"' not in html)
    check("F2 有只读提示 #skillKeyHint", 'id="skillKeyHint"' in html)
    check("F3 提示文案指向键位设置", "键位设置" in html)
    check("F4 app.js 无 #inSkillKey 读写", "$('#inSkillKey')" not in js)
    check("F5 app.js 有 setSkillKeyHint", "setSkillKeyHint" in js)
    check("F6 btnSkill 不传 key",
          "key: $('#inSkillKey')" not in js and "id: id," in js)
    check("F7 btnSkill 仍传四项盒参数",
          all(k in js for k in ("reach: Number($('#inReach')",
                                "height: Number($('#inHeight')",
                                "min_targets: Number($('#inMinTargets')",
                                "cooldown: Number($('#inCooldown')")))
    check("F8 btnKeys 允许清空 aoe 键", "key: aoeKey" in js)
    check("F9 btnKeys 允许清空 push 键", "key: pushKey" in js)
    check("F10 保存键位后重置 skillTouched", "APP.skillTouched = false" in js)
    check("F11 输入驱动说明（前台 SendInput）", "前台(SendInput)" in html)
    check("F12 输入驱动说明（后台 PostMessage）", "后台(PostMessage)" in html)
    check("F13 输入驱动说明（Interception）", "Interception 驱动" in html)

    # 硬性约束：Web 层不得出现内存读取/合成输入
    for f in ("web/runtime_engine.py", "web/server.py"):
        src = open(os.path.join(ROOT, f), encoding="utf-8").read()
        bad = [k for k in ("ReadProcessMemory", "SendInput", "keybd_event",
                           "PostMessage", "SetCursorPos") if k in src]
        check(f"F14 {f} 无内存读取/合成输入", not bad, f"{bad}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
