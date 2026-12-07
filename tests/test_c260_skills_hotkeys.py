"""test_c260_skills_hotkeys.py - C-260 单攻/群攻打通 + 快捷键调整 + 依赖提示

覆盖：
  A. `RuntimeEngine.snapshot()["skills"]`：未配置时由 `grind.attack_key/attack` 推导 single；
     配置后原样回显；`compute_device` 仍在
  B. `_set_skill()`：single / aoe 双槽保存；aoe 默认 `min_targets=2`、single 默认 1；
     保存 single 时同步 `grind.attack_key` / `grind.attack`
  C. `ControlWorker`：`_skills_cfg/_attack_key_now/_switch_attack_key/_aoe_params`；
     AOE 命中达标且不在冷却 → 用 aoe.key 并进入冷却；未配置 aoe → 完全退回老逻辑
  D. 快捷键：主程序 `_hotkey_pressed()` 支持 F10（保留 F12）并记录命中键；日志含键名
  E. 前端：index.html 技能编辑器含 min_targets/cooldown、F9/F10 文案且无 Esc、
     推理设备依赖提示；app.js 有 fillSkillForm 回显、F10→stop、无 Escape

运行：python tests/test_c260_skills_hotkeys.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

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
    print("\n--- A. snapshot skills ---")
    import runtime_engine as RE
    # 未配置 skills → 由 grind 推导
    eng = RE.RuntimeEngine(cfg={"grind": {"attack_key": "ctrl", "attack_interval_sec": 0.5,
                                          "attack": {"front": 160, "up": 110, "min_targets": 1}},
                                "compute_device": "cpu"})
    st = eng.snapshot()
    check("A1 snapshot 含 skills", "skills" in st, f"{sorted(st)[:6]}")
    check("A2 snapshot 仍含 compute_device", st.get("compute_device") == "cpu")
    sk = st["skills"]
    check("A3 缺省有 single", isinstance(sk, dict) and sk.get("single"), f"{sk}")
    check("A4 缺省 aoe 为 None", sk.get("aoe") is None, f"{sk.get('aoe')}")
    s1 = sk["single"]
    check("A5 single.key 来自 grind.attack_key", s1["key"] == "ctrl", f"{s1['key']}")
    check("A6 single.reach 来自 attack.front", float(s1["reach"]) == 160.0, f"{s1['reach']}")
    check("A7 single.height 来自 attack.up", float(s1["height"]) == 110.0, f"{s1['height']}")
    check("A8 single.min_targets=1", int(s1["min_targets"]) == 1)
    check("A9 single.aoe=False", s1["aoe"] is False)

    # 已配置 → 原样回显
    eng2 = RE.RuntimeEngine(cfg={"grind": {},
                                "skills": {"single": {"key": "w", "reach": 150, "height": 100,
                                                      "aoe": False, "cooldown": 0.65,
                                                      "min_targets": 1},
                                           "aoe": {"key": "alt", "reach": 220, "height": 140,
                                                   "aoe": True, "cooldown": 1.2,
                                                   "min_targets": 3}}})
    sk2 = eng2.snapshot()["skills"]
    check("A10 配置后 single 原样", sk2["single"]["key"] == "w", f"{sk2['single']['key']}")
    check("A11 配置后 aoe 原样", sk2["aoe"]["key"] == "alt"
          and sk2["aoe"]["min_targets"] == 3, f"{sk2['aoe']}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. _set_skill 双槽 + 同步 grind ---")
    import runtime_engine as RE
    written = {}
    orig_load, orig_save = RE.load_config, RE.save_config
    cfg = {"grind": {"attack_key": "ctrl", "attack": {"front": 150, "back": 150,
                                                     "up": 100, "down": 100,
                                                     "min_targets": 1}}}
    RE.load_config = lambda: cfg
    RE.save_config = lambda c: written.update({"cfg": c})
    try:
        eng = RE.RuntimeEngine(cfg=cfg)
        r = eng.command("set_skill", {"id": "single", "key": "W", "reach": 170,
                                      "height": 120, "aoe": False, "cooldown": 0.5})
        check("B1 single 保存成功", r.get("ok") and written["cfg"]["skills"]["single"]["key"] == "w",
              f"{written.get('cfg', {}).get('skills')}")
        g = written["cfg"]["grind"]
        check("B2 single 同步 grind.attack_key", g.get("attack_key") == "w", f"{g.get('attack_key')}")
        check("B3 single 同步 grind.attack 盒",
              g["attack"]["front"] == 170 and g["attack"]["up"] == 120,
              f"{g['attack']}")
        check("B4 single 默认 min_targets=1",
              written["cfg"]["skills"]["single"]["min_targets"] == 1)

        r2 = eng.command("set_skill", {"id": "aoe", "key": "alt", "reach": 240,
                                      "height": 150, "aoe": True, "cooldown": 1.5})
        aoe = written["cfg"]["skills"]["aoe"]
        check("B5 aoe 保存成功", r2.get("ok") and aoe["key"] == "alt", f"{aoe}")
        check("B6 aoe 默认 min_targets=2", aoe["min_targets"] == 2, f"{aoe['min_targets']}")
        check("B7 aoe 不改 grind.attack_key",
              written["cfg"]["grind"].get("attack_key") == "w",
              f"{written['cfg']['grind'].get('attack_key')}")
        check("B8 aoe.min_targets 下限 2（传 1 也被抬到 2）",
              (eng.command("set_skill", {"id": "aoe", "key": "alt",
                                         "min_targets": 1}),
               written["cfg"]["skills"]["aoe"]["min_targets"])[1] == 2,
              f"{written['cfg']['skills']['aoe']['min_targets']}")
    finally:
        RE.load_config, RE.save_config = orig_load, orig_save


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. ControlWorker 单攻/群攻 ---")
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams

    def make_bot(cfg_extra=None):
        w = ControlWorker.__new__(ControlWorker)
        w.cfg = {"attack_key": "ctrl", "attack_mode": "tap", "attack_interval_sec": 0.65,
                 "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                            "two_way": False, "min_targets": 1, "mode": "aabb"},
                 "level_band_px": 70}
        if cfg_extra:
            w.cfg.update(cfg_extra)
        w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
        w._held_attack_key = None
        w._holding_attack = False
        w._active_attack_key = ""
        w._aoe_cd_until = 0.0
        w.released = []
        w._release_attack = lambda: w.released.append("release")
        w.logs = []
        w.log = lambda m, *a, **k: w.logs.append(str(m))
        w.dbg = {}
        w.facing = "right"
        w._tap_async = lambda k, ms=70: w.logs.append(f"tap:{k}")
        w._tap_nb = lambda k, ms=None: w.logs.append(f"tapsync:{k}")
        from src.core.humanize import Humanizer
        w.human = Humanizer()
        w._attack_resume_at = 0.0
        w._attack_burst_left = 0
        w._attack_burst_at = 0.0
        w._attack_repress_at = 0.0
        w.driver = type("D", (), {"key_down": lambda self, k: None,
                                  "key_up": lambda self, k: None})()
        w._key_down = lambda k: None
        w._key_up = lambda k: None
        w._flush_pending_release = lambda now: None
        w._pending_release = []
        w._turn_guard_until = 0.0
        w._turn_blocked = 0
        w._last_attack = 0.0
        w._chase = None
        w._release_moves = lambda: None
        w._set_state = lambda st, why="": setattr(w, "state", st)
        w._prefer_locked_side = lambda hits, ax: hits
        w._pick_target = lambda hits, ax: hits[0]
        w._is_filtered_mob = lambda m: False
        w._same_level_targets = lambda snap: list(snap.monsters or [])
        return w

    class Mob:
        def __init__(self, cx, cy=500, name="野狼"):
            self.bbox = (cx - 20, cy - 20, 40, 40)
            self.center = (cx, cy)
            self.name = name
            self.score = 0.9

    class Snap:
        def __init__(self, mobs):
            self.monsters = mobs
            self.player_anchor = (400, 500)
            self.frame_hw = (768, 1366)

    # 未配置 skills → 退回老逻辑
    w = make_bot()
    check("C1 未配置 → _skills_cfg 为 None", w._skills_cfg() is None)
    check("C2 未配置 → _attack_key_now 用 attack_key", w._attack_key_now() == "ctrl")
    check("C3 未配置 → _aoe_params 返回 (None, None)",
          w._aoe_params() == (None, None))
    check("C4 未配置 → _maybe_aoe_attack 直接 False",
          w._maybe_aoe_attack(Snap([Mob(430)]), time.perf_counter(), 500.0, 70) is False)

    # 配置 aoe（min_targets=2）→ 两只怪命中即用 aoe.key
    w2 = make_bot({"skills": {
        "single": {"key": "ctrl", "reach": 150, "height": 100, "aoe": False,
                   "cooldown": 0.65, "min_targets": 1},
        "aoe": {"key": "alt", "reach": 220, "height": 140, "aoe": True,
                "cooldown": 1.2, "min_targets": 2}}})
    params, aoe = w2._aoe_params()
    check("C5 aoe 参数解析", params is not None and params.min_targets == 2,
          f"{params.min_targets if params else None}")
    now = time.perf_counter()
    fired = w2._maybe_aoe_attack(Snap([Mob(430), Mob(470)]), now, 500.0, 70)
    check("C6 两只怪 → 群攻接管", fired is True)
    check("C7 切到 aoe.key", w2._attack_key_now() == "alt", f"{w2._attack_key_now()}")
    check("C8 进入 aoe 冷却", w2._aoe_cd_until > now, f"{w2._aoe_cd_until - now:.2f}s")
    check("C9 打了 [skill] 群攻日志",
          any("[skill] 群攻 alt" in m for m in w2.logs), f"{w2.logs[-2:]}")
    check("C10 冷却中不再触发",
          w2._maybe_aoe_attack(Snap([Mob(430), Mob(470)]), time.perf_counter(), 500.0, 70) is False)

    # 只有 1 只（不足 min_targets）→ 不接管，走单攻
    w3 = make_bot({"skills": {"aoe": {"key": "alt", "reach": 220, "height": 140,
                                      "aoe": True, "cooldown": 1.2, "min_targets": 2}}})
    check("C11 单只怪不触发群攻",
          w3._maybe_aoe_attack(Snap([Mob(430)]), time.perf_counter(), 500.0, 70) is False)

    # 切键必须先松旧的
    w4 = make_bot({"skills": {"aoe": {"key": "alt", "reach": 220, "height": 140,
                                      "aoe": True, "cooldown": 1.0, "min_targets": 2}}})
    w4._held_attack_key = "ctrl"
    w4._switch_attack_key("alt")
    check("C12 换键前先 _release_attack", w4.released == ["release"], f"{w4.released}")
    check("C13 换键后 active=alt", w4._active_attack_key == "alt")
    w4.released.clear()
    w4._held_attack_key = "alt"
    w4._switch_attack_key("alt")
    check("C14 同键不重复松", w4.released == [], f"{w4.released}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 主程序快捷键 F10 / F12 ---")
    import inspect
    from src.engine.grind_bot import ControlWorker
    src = inspect.getsource(ControlWorker._hotkey_pressed)
    check("D1 保留 F12（stop_hotkey）", "self.stop_hotkey" in src)
    # C-264：F10 归暂停，急停只留 F12
    _body = src.split('"""', 2)[-1]        # 去掉 docstring，只看代码体
    check("D2 不再用 F10 急停（代码体无 0x79）", "0x79" not in _body,
          "代码体仍含 0x79")
    check("D3 已移除 stop_hotkey_f10 开关", "stop_hotkey_f10" not in src)
    check("D4 记录命中键名", "_stop_hotkey_hit" in src)
    src_run = inspect.getsource(ControlWorker.run)
    check("D5 日志标明触发键",
          "getattr(self, '_stop_hotkey_hit', 'F12')" in src_run, "未找到")

    # 行为：模拟 GetAsyncKeyState
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {"stop_hotkey_f10": True}
    w.stop_hotkey = 0x7B
    pressed = {"f12": True, "f10": False}

    class FakeU:
        @staticmethod
        def GetAsyncKeyState(vk):
            if vk == 0x7B:
                return 0x8000 if pressed["f12"] else 0
            if vk == 0x79:
                return 0x8000 if pressed["f10"] else 0
            return 0
    import ctypes
    real = ctypes.windll.user32
    try:
        class _W:
            user32 = FakeU
        ctypes.windll = _W
        check("D6 F12 按下 → 急停 True", w._hotkey_pressed() is True)
        check("D7 命中键名 = F12", getattr(w, "_stop_hotkey_hit", "") == "F12",
              f"{getattr(w, '_stop_hotkey_hit', None)}")
        pressed["f12"] = False
        pressed["f10"] = True
        check("D8 F10 不再触发急停", w._hotkey_pressed() is False)
        check("D9 F10 不写命中键名", getattr(w, "_stop_hotkey_hit", "F12") == "F12")
    finally:
        ctypes.windll = type("X", (), {"user32": real})


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 前端 ---")
    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("E1 技能编辑器含最少目标数", 'id="inMinTargets"' in html)
    check("E2 技能编辑器含冷却", 'id="inCooldown"' in html)
    check("E3 快捷键文案 F9 启动 / F10 暂停 / F12 急停",
          "F9</b> 启动" in html and "F10</b> 暂停/恢复" in html and "F12</b> 急停" in html)
    check("E4 文案里没有 Esc", "Esc" not in html)
    check("E5 依赖提示（DirectML）", "onnxruntime-directml" in html)
    check("E6 依赖提示（CUDA/cuDNN + 回退）",
          "onnxruntime-gpu" in html and "回退 CPU" in html)
    check("E7 app.js 有技能回显", "fillSkillForm" in js)
    check("E8 切换 slot 会重新回显", "$('#inSkillId').addEventListener('change'" in js)
    check("E9 保存技能带 min_targets/cooldown",
          "min_targets: Number($('#inMinTargets')" in js and "cooldown: Number($('#inCooldown')" in js)
    _f12_seg = js[js.index("ev.key === 'F12'"):][:200]
    check("E10 F12 → stop", "cmd('stop')" in _f12_seg, _f12_seg[:80].replace("\n", " "))
    # C-288：地图下拉框内部允许 Escape 关列表（不抢全局键），
    #        所以只检查 window 的 keydown 处理器
    _kb = js[js.index("window.addEventListener('keydown'"):]
    if "$('#btnTopoLoad')" in _kb:
        _kb = _kb[:_kb.index("$('#btnTopoLoad')")]
    check("E11 全局快捷键已移除 Escape 分支", "'Escape'" not in _kb)
    check("E12 用户改过不被回显覆盖", "skillTouched" in js)

    gui = open(os.path.join(ROOT, "tools", "grind_ui.py"), encoding="utf-8").read()
    check("E13 桌面版有依赖提示", "onnxruntime-directml" in gui and "回退 CPU" in gui)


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
