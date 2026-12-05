"""test_c263_config_parity.py - C-263 桌面端 / 网页端技能与模式配置对齐

覆盖：
  A. `web/runtime_engine.snapshot()` 回显 `grind_mode` / `attack_mode` /
     `attack_hold_human` / `skills_mode`
  B. `_update_params()` 白名单与归一：`mode`（full→map）、`attack_mode`、
     `attack_hold_human`（部分合并 + 非法拒绝）、`skills_mode`
  C. `_set_skill(mode=...)` 与 `_set_skill(id=...)` 双路径
  D. 桌面端 `MODE_LABELS`（map + 兼容 full）、`SKILL_MODE_LABELS`、分槽读写
  E. `apply_ui_config()`：skills.mode / 分槽 entry / single 同步 grind.attack_*
  F. 前端：`#inGrindMode` / `#inSkillMode` / `#inAttackMode` / 拟人参数 + app.js 守卫

运行：python tests/test_c263_config_parity.py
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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. snapshot 回显 ---")
    import runtime_engine as RE
    cfg = {"grind": {"mode": "map", "attack_mode": "hold",
                     "attack_hold_human": {"repress_interval_range": [0.8, 1.8],
                                           "release_ms_range": [45, 110],
                                           "tap_burst_prob": 0.25,
                                           "tap_interval_range": [0.45, 0.85]}},
           "skills": {"mode": "single_only", "single": {"key": "w"}}}
    st = RE.RuntimeEngine(cfg=cfg).snapshot()
    check("A1 grind_mode", st.get("grind_mode") == "map", f"{st.get('grind_mode')}")
    check("A2 attack_mode", st.get("attack_mode") == "hold", f"{st.get('attack_mode')}")
    check("A3 skills_mode", st.get("skills_mode") == "single_only",
          f"{st.get('skills_mode')}")
    hh = st.get("attack_hold_human") or {}
    check("A4 attack_hold_human 四项齐全",
          all(k in hh for k in ("repress_interval_range", "release_ms_range",
                                "tap_burst_prob", "tap_interval_range")), f"{sorted(hh)}")
    # 缺省回落
    st2 = RE.RuntimeEngine(cfg={"grind": {}, "skills": {}}).snapshot()
    check("A5 缺省 grind_mode=patrol", st2.get("grind_mode") == "patrol")
    check("A6 缺省 attack_mode=tap", st2.get("attack_mode") == "tap")
    check("A7 缺省 skills_mode=coexist", st2.get("skills_mode") == "coexist")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. _update_params 白名单 ---")
    import runtime_engine as RE
    orig = RE.save_config
    RE.save_config = lambda c: None
    try:
        eng = RE.RuntimeEngine(cfg={"grind": {"mode": "patrol", "attack_mode": "tap"},
                                    "skills": {"mode": "coexist"}})
        r = eng.command("update_params", {"mode": "map"})
        check("B1 mode=map 生效",
              r.get("changed") == ["mode"] and eng.cfg["grind"]["mode"] == "map",
              f"{r.get('changed')}")
        r = eng.command("update_params", {"mode": "full"})
        check("B2 兼容旧值 full → map",
              r.get("changed") == ["mode"] and eng.cfg["grind"]["mode"] == "map",
              f"{eng.cfg['grind']['mode']}")
        r = eng.command("update_params", {"mode": "chaos"})
        check("B3 非法 mode 被忽略", r.get("changed") == [], f"{r.get('changed')}")

        r = eng.command("update_params", {"attack_mode": "hold"})
        check("B4 attack_mode=hold 生效",
              eng.cfg["grind"]["attack_mode"] == "hold", f"{r.get('changed')}")
        r = eng.command("update_params", {"attack_mode": "x"})
        check("B5 非法 attack_mode 被忽略", r.get("changed") == [])

        r = eng.command("update_params",
                        {"attack_hold_human": {"repress_interval_range": [1.0, 2.0]}})
        hh = eng.cfg["grind"].get("attack_hold_human") or {}
        check("B6 拟人参数部分合并",
              hh.get("repress_interval_range") == [1.0, 2.0]
              and hh.get("tap_burst_prob") is not None, f"{hh}")
        r = eng.command("update_params",
                        {"attack_hold_human": {"repress_interval_range": "bad"}})
        check("B7 非法拟人参数被拒绝", r.get("changed") == [], f"{r.get('changed')}")

        r = eng.command("update_params", {"skills_mode": "aoe_only"})
        check("B8 skills_mode=aoe_only 生效",
              (eng.cfg.get("skills") or {}).get("mode") == "aoe_only", f"{r.get('changed')}")
        r = eng.command("update_params", {"skills_mode": "bad"})
        check("B9 非法 skills_mode 被忽略", r.get("changed") == [])
    finally:
        RE.save_config = orig


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. _set_skill(mode) ---")
    import runtime_engine as RE
    written = {}
    orig_load, orig_save = RE.load_config, RE.save_config
    cfg = {"grind": {"attack_key": "ctrl",
                     "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                                "min_targets": 1}},
           "skills": {}}
    RE.load_config = lambda: cfg
    RE.save_config = lambda c: written.update({"cfg": c})
    try:
        eng = RE.RuntimeEngine(cfg=cfg)
        r = eng.command("set_skill", {"mode": "single_only"})
        check("C1 只改 mode 也能保存",
              r.get("ok") and written["cfg"]["skills"].get("mode") == "single_only",
              f"{written.get('cfg', {}).get('skills')}")
        r2 = eng.command("set_skill", {"id": "aoe", "key": "E", "reach": 210,
                                       "height": 130, "min_targets": 2,
                                       "cooldown": 1.4})
        aoe = written["cfg"]["skills"]["aoe"]
        check("C2 保存 aoe 槽", aoe["key"] == "e" and float(aoe["reach"]) == 210.0, f"{aoe}")
        check("C3 mode 未被覆盖", written["cfg"]["skills"].get("mode") == "single_only",
              f"{written['cfg']['skills'].get('mode')}")
    finally:
        RE.load_config, RE.save_config = orig_load, orig_save


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 桌面端常量与分槽读写 ---")
    import grind_ui as G
    check("D1 MODE_LABELS 全图 = map",
          G.MODE_LABELS.get("全图扫荡") == "map", f"{G.MODE_LABELS}")
    check("D2 兼容旧值 full → map",
          G.MODE_ALIASES.get("full") == "map", f"{G.MODE_ALIASES}")
    check("D3 SKILL_MODE_LABELS 三项",
          set(G.SKILL_MODE_LABELS.values()) == {"coexist", "single_only", "aoe_only"},
          f"{G.SKILL_MODE_LABELS}")
    check("D4 三个技能槽常量", tuple(G.SKILL_SLOTS) == ("single", "aoe", "melee_push"),
          f"{G.SKILL_SLOTS}")
    for slot in ("single", "aoe", "melee_push"):
        check(f"D5 {slot} 默认结构齐全",
              all(k in G.SKILL_DEFAULTS[slot] for k in
                  ("key", "reach", "height", "aoe", "min_targets", "cooldown")),
              f"{sorted(G.SKILL_DEFAULTS[slot])}")

    try:
        app = G.GrindConsole()
        app.update_idletasks()
        check("D6 界面有技能模式下拉", hasattr(app, "var_skill_mode"),
              f"{app.var_skill_mode.get()}")
        check("D7 界面有槽位下拉", hasattr(app, "var_skill_slot"),
              f"{app.var_skill_slot.get()}")
        check("D8 槽位表单已回填", app.e_sk_key.get() != "", f"{app.e_sk_key.get()}")
        # 切到 aoe 槽 → 表单变化
        app.var_skill_slot.set("群攻")
        app._load_skill_slot()
        check("D9 切槽后回填群攻默认值",
              app.e_sk_key.get() and float(app.e_sk_reach.get() or 0) >= 100,
              f"{app.e_sk_key.get()}/{app.e_sk_reach.get()}")
        check("D10 群攻默认勾选 aoe", bool(app.var_sk_aoe.get()) is True)
    finally:
        try:
            app.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. apply_ui_config（不丢字段） ---")
    import grind_ui as G
    cfg = {"grind": {"attack_key": "w",
                     "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                                "min_targets": 1},
                     "attack_hold_human": {"repress_interval_range": [2.5, 6.0]}},
           "skills": {"single": {"key": "w", "reach": 150, "height": 100,
                                 "aoe": False, "min_targets": 1, "cooldown": 0.65},
                      "aoe": {"key": "alt", "reach": 200, "height": 120,
                              "aoe": True, "min_targets": 2, "cooldown": 1.2}},
           "monster_models": {"211040000": "models/211040000/best.onnx"},
           "compute_device": "auto"}
    before_models = dict(cfg["monster_models"])
    ui = {"skills_mode": "aoe_only", "skill_slot": "aoe", "skill_key": "Q",
          "skill_reach": "230", "skill_height": "150", "skill_min": "3",
          "skill_cooldown": "1.6", "skill_aoe": True,
          "job": "archer", "compute_device": "cpu"}
    G.apply_ui_config(cfg, ui)
    check("E1 skills.mode 写入", cfg["skills"].get("mode") == "aoe_only",
          f"{cfg['skills'].get('mode')}")
    aoe = cfg["skills"]["aoe"]
    check("E2 aoe 槽被更新",
          aoe["key"] == "q" and float(aoe["reach"]) == 230.0
          and int(aoe["min_targets"]) == 3, f"{aoe}")
    check("E3 single 槽保留", cfg["skills"]["single"]["key"] == "w")
    check("E4 monster_models 保留", cfg["monster_models"] == before_models)
    check("E5 compute_device 写入", cfg.get("compute_device") == "cpu")
    check("E6 job 写入", (cfg.get("grind") or {}).get("job") == "archer")

    # 保存 single 时同步 grind.attack_*
    cfg2 = {"grind": {"attack": {}}, "skills": {}}
    G.apply_ui_config(cfg2, {"skill_slot": "single", "skill_key": "Z",
                             "skill_reach": "180", "skill_height": "130",
                             "skill_min": "1", "skill_cooldown": "0.5",
                             "skill_aoe": False})
    check("E7 single 同步 grind.attack_key", cfg2["grind"]["attack_key"] == "z",
          f"{cfg2['grind']['attack_key']}")
    check("E8 single 同步 grind.attack 盒",
          cfg2["grind"]["attack"]["front"] == 180 and cfg2["grind"]["attack"]["up"] == 130,
          f"{cfg2['grind']['attack']}")

    # 不填 slot 时不动 skills
    cfg3 = {"grind": {}, "skills": {"single": {"key": "w"}}}
    G.apply_ui_config(cfg3, {"skills_mode": "coexist"})
    check("E9 无 slot 时不动槽位",
          cfg3["skills"]["single"]["key"] == "w" and cfg3["skills"]["mode"] == "coexist")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 前端 ---")
    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    for el, label in (("inGrindMode", "挂机模式"), ("inSkillMode", "技能释放模式"),
                      ("inAttackMode", "攻击方式")):
        check(f"F1 有 #{el}（{label}）", f'id="{el}"' in html)
    for el in ("inRepress", "inReleaseMs", "inBurstProb", "inTapIv"):
        check(f"F2 有拟人参数 #{el}", f'id="{el}"' in html)
    check("F3 挂机模式含 map", 'value="map"' in html and 'value="patrol"' in html)
    check("F4 技能模式三选项",
          all(f'value="{v}"' in html for v in ("coexist", "single_only", "aoe_only")))
    check("F5 攻击方式两选项",
          'value="hold"' in html and 'value="tap"' in html)
    check("F6 app.js 有 fillCombat", "fillCombat" in js)
    check("F7 app.js 有防覆盖守卫", "combatTouched" in js)
    check("F8 app.js 保存战斗配置", "btnCombat" in js and "update_params" in js)
    check("F9 app.js 范围解析 parseRange", "parseRange" in js)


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
