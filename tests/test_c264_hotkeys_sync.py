"""test_c264_hotkeys_sync.py - C-264 配置双向同步 + 热键统一（F9/F10/F12/F7）

覆盖：
  A. `apply_ui_config()` 保存攻击盒时同步 `skills.single`（`ControlWorker` 的真相源）
  B. `_load_into_ui()` 优先回显 `skills.single`
  C. `RuntimeEngine`：`snapshot()` 回显 grind/physics/vision/patrol；
     `_update_params()` 接受 auto_switch/potions/patrol_platforms/vision.*；
     `NaN` 由 server 层的 `math.isfinite()` 拦下
  D. `ControlWorker` 热键：F10=暂停（0x79）、F12=急停（0x7B）、二者互不冲突；
     `pause_request.txt` 消费后删除
  E. 桌面端：F9/F10 绑定 + `on_toggle_pause()` 写请求文件
  F. 前端：`stateSeq` 序号守卫、技能输入聚焦不覆写、F9 启动/F10 暂停/F12 急停文案

运行：python tests/test_c264_hotkeys_sync.py
"""
from __future__ import annotations

import json
import math
import os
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
    print("\n--- A. apply_ui_config 同步 skills.single ---")
    import grind_ui as G
    cfg = {"grind": {"attack_key": "w", "attack_interval_sec": 0.65,
                     "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                                "min_targets": 1}}, "skills": {}}
    G.apply_ui_config(cfg, {"box_front": "230", "box_up": "150", "attack_key": "Z"})
    sg = cfg["skills"]["single"]
    check("A1 skills.single.reach 跟随攻击盒", float(sg["reach"]) == 230.0, f"{sg}")
    check("A2 skills.single.height 跟随", float(sg["height"]) == 150.0, f"{sg}")
    check("A3 skills.single.key 跟随 attack_key", sg["key"] == "z", f"{sg['key']}")
    check("A4 保留 aoe/min_targets/cooldown 字段",
          all(k in sg for k in ("aoe", "min_targets", "cooldown")), f"{sorted(sg)}")
    check("A5 grind.attack 仍被写入",
          cfg["grind"]["attack"]["front"] == 230, f"{cfg['grind']['attack']}")
    # 再次保存其它字段不应丢 skills.single
    G.apply_ui_config(cfg, {"job": "archer"})
    check("A6 后续保存不丢 skills.single", cfg["skills"]["single"]["reach"] == 230.0)
    # skills.single 已有自定义 cooldown 时应保留
    cfg2 = {"grind": {"attack": {"front": 150, "up": 100}},
            "skills": {"single": {"key": "q", "reach": 150, "height": 100,
                                  "cooldown": 0.42, "min_targets": 1}}}
    G.apply_ui_config(cfg2, {"box_front": "180"})
    check("A7 已有 cooldown 不被覆盖",
          abs(float(cfg2["skills"]["single"]["cooldown"]) - 0.42) < 1e-9,
          f"{cfg2['skills']['single']['cooldown']}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. _load_into_ui 优先 skills.single ---")
    import grind_ui as G
    # 造一份"grind 与 skills 不一致"的配置，界面应显示 skills.single 的值
    orig_load = G.load_config
    G.load_config = lambda *a, **k: {
        "grind": {"attack_key": "w", "mode": "patrol",
                  "attack": {"front": 111, "back": 111, "up": 222, "down": 222,
                             "min_targets": 1}},
        "skills": {"mode": "coexist",
                   "single": {"key": "q", "reach": 333, "height": 444,
                              "aoe": False, "min_targets": 1, "cooldown": 0.6}}}
    try:
        app = G.GrindConsole()
        app.update_idletasks()
        check("B1 射程回显 skills.single.reach", app.e_front.get() == "333",
              f"{app.e_front.get()}")
        check("B2 高度回显 skills.single.height", app.e_up.get() == "444",
              f"{app.e_up.get()}")
    finally:
        try:
            app.destroy()
        except Exception:
            pass
        G.load_config = orig_load


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. RuntimeEngine 回显 / 保存 / NaN ---")
    import runtime_engine as RE
    import server as S
    cfg = {"grind": {"mode": "map", "attack_mode": "hold",
                     "attack_hold_human": {"repress_interval_range": [0.8, 1.8]},
                     "auto_switch": {"enabled": True}, "potions": {"enabled": False},
                     "patrol_platforms": [6, 9]},
           "physics": {"speed_pct": 100, "teleport_distance": 0},
           "vision": {"model": "best", "stride": 2, "facing_detect": True},
           "skills": {}}
    eng = RE.RuntimeEngine(cfg=cfg)
    st = eng.snapshot()
    check("C1 回显 grind 四件套",
          st.get("grind_mode") == "map" and st.get("attack_mode") == "hold"
          and "attack_hold_human" in st and "skills_mode" in st,
          f"{st.get('grind_mode')}/{st.get('attack_mode')}")
    check("C2 回显 auto_switch / potions",
          st.get("auto_switch") is True and st.get("potions") is False,
          f"{st.get('auto_switch')}/{st.get('potions')}")
    check("C3 回显 physics", isinstance(st.get("physics"), dict)
          and st["physics"].get("speed_pct") == 100, f"{st.get('physics')}")
    check("C4 回显 vision", isinstance(st.get("vision"), dict)
          and st["vision"].get("stride") == 2, f"{st.get('vision')}")
    check("C5 回显 patrol_platforms", st.get("patrol_platforms") == [6, 9],
          f"{st.get('patrol_platforms')}")

    orig = RE.save_config
    RE.save_config = lambda c: None
    try:
        for key, val in (("auto_switch", False), ("potions", {"enabled": True}),
                         ("patrol_platforms", [1, 2]), ("stride", 3)):
            r = eng.command("update_params", {key: val})
            check(f"C6 保存 {key}", bool(r.get("changed")), f"{r.get('changed')}")
            # 注意：每次 `_update_params` 都从磁盘重新 load_config，
            # 测试里 save_config 被打桩不落盘 → 只能在**当次调用后**立刻校验。
            if key == "patrol_platforms":
                check("C7 patrol_platforms 落值",
                      (eng.cfg.get("grind") or {}).get("patrol_platforms") == [1, 2],
                      f"{(eng.cfg.get('grind') or {}).get('patrol_platforms')}")
            if key == "stride":
                check("C8 vision.stride 落值",
                      (eng.cfg.get("vision") or {}).get("stride") == 3,
                      f"{(eng.cfg.get('vision') or {}).get('stride')}")
    finally:
        RE.save_config = orig

    ok, why = S.params_ok({"speed_pct": float("nan")})
    check("C9 NaN 被 server 拦下", ok is False, why)
    ok2, _ = S.params_ok({"speed_pct": float("inf")})
    check("C10 Infinity 被拦下", ok2 is False)

    real = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    bad = []
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and v.strip().lower() in ("nan", "inf", "-inf"):
                    bad.append(k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(real)
    check("C11 config.json 无 NaN 残留", not bad, f"{bad}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. ControlWorker 热键 F10 暂停 / F12 急停 ---")
    import ctypes
    from src.engine.grind_bot import ControlWorker

    w = ControlWorker.__new__(ControlWorker)
    w.cfg = {}
    w.paused = False
    w._pause_key_prev = False
    w._pause_log_at = 0.0
    w._pause_hotkey_vk = 0x79
    w._chase = None
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._release_moves = lambda: w.logs.append("moves")
    w._release_attack = lambda: w.logs.append("attack")

    pressed = {"f10": False, "f12": False}

    class FakeU:
        @staticmethod
        def GetAsyncKeyState(vk):
            if vk == 0x79:
                return 0x8000 if pressed["f10"] else 0
            if vk == 0x7B:
                return 0x8000 if pressed["f12"] else 0
            return 0

    real_u = ctypes.windll.user32
    try:
        ctypes.windll = type("W", (), {"user32": FakeU})
        # F10 边沿 → 暂停
        pressed["f10"] = True
        w._poll_pause_hotkey(time.perf_counter())
        check("D1 F10 按下 → 暂停", w.paused is True, f"{w.paused}")
        check("D2 暂停时松键", "moves" in w.logs and "attack" in w.logs, f"{w.logs[:4]}")
        check("D3 日志标注 F10",
              any("[pause] 检测到 F10" in m for m in w.logs), f"{w.logs[-1:]}")
        # 松开再按 → 恢复
        pressed["f10"] = False
        w._poll_pause_hotkey(time.perf_counter() + 0.5)
        pressed["f10"] = True
        w._poll_pause_hotkey(time.perf_counter() + 1.0)
        check("D4 再按 F10 → 恢复", w.paused is False, f"{w.paused}")

        # F12 急停：与 F10 互不干扰
        w.stop_hotkey = 0x7B
        pressed["f12"] = True
        check("D5 F12 按下 → 急停触发", w._hotkey_pressed() is True)
        check("D6 命中键名 F12", getattr(w, "_stop_hotkey_hit", "") == "F12",
              f"{getattr(w, '_stop_hotkey_hit', None)}")
        pressed["f12"] = False
        pressed["f10"] = True
        check("D7 F10 不再触发急停", w._hotkey_pressed() is False)
    finally:
        ctypes.windll = type("X", (), {"user32": real_u})

    # pause_request.txt 消费
    w2 = ControlWorker.__new__(ControlWorker)
    w2.paused = False
    w2._pause_log_at = 0.0
    w2.logs = []
    w2.log = lambda m, *a, **k: w2.logs.append(str(m))
    w2._release_moves = lambda: None
    w2._release_attack = lambda: None
    path = os.path.join(ROOT, "logs", "pause_request.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("pause")
    w2._poll_pause_request(time.perf_counter())
    check("D8 请求文件 → 暂停", w2.paused is True)
    check("D9 文件消费后删除", not os.path.isfile(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("resume")
    w2._poll_pause_request(time.perf_counter() + 0.5)
    check("D10 请求 resume → 恢复", w2.paused is False)
    if os.path.isfile(path):
        os.remove(path)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 桌面端热键绑定 ---")
    import grind_ui as G
    app = G.GrindConsole()
    try:
        app.update_idletasks()
        check("E1 有 _bind_hotkeys", hasattr(app, "_bind_hotkeys"))
        check("E2 有 on_toggle_pause", hasattr(app, "on_toggle_pause"))
        check("E3 F9 绑定存在", bool(app.bind_all("<F9>")))
        check("E4 F10 绑定存在", bool(app.bind_all("<F10>")))
        app.on_toggle_pause()
        path = os.path.join(ROOT, "logs", "pause_request.txt")
        check("E5 写入 pause 请求",
              os.path.isfile(path) and open(path, encoding="utf-8").read().strip() == "pause")
        app.on_toggle_pause()
        check("E6 再切写入 resume",
              open(path, encoding="utf-8").read().strip() == "resume")
        os.remove(path)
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
    check("F1 文案 F9 启动", "F9</b> 启动" in html, "未找到")
    check("F2 文案 F10 暂停/恢复", "F10</b> 暂停/恢复" in html)
    check("F3 文案 F12 急停", "F12</b> 急停" in html)
    check("F4 app.js 有 stateSeq 序号", "stateSeq" in js)
    check("F5 晚到响应被丢弃", "seq !== APP.stateSeq" in js)
    check("F6 写操作后作废在途请求", "APP.stateSeq += 1" in js)
    # C-267 去掉 #inSkillKey（键位统一到「键位设置」），正则为 in(Reach|Height|...)
    check("F7 技能输入聚焦不覆写", "in(Reach|Height|MinTargets|Cooldown|Aoe)" in js)
    check("F8 F9 等同点击启动", "$('#btnStart').click()" in js)
    check("F9 F10 分支存在", "ev.key === 'F10'" in js)
    check("F10 F12 急停分支存在", "ev.key === 'F12'" in js)
    check("F11 无 noop 非法动作", "noop" not in js)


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
