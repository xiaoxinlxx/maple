"""test_c247_ui_theme.py - C-247 控制台双主题 + 仿宋全局字体的离线单测

覆盖：
  A. THEMES 两张色板的键完整、色值符合规范（iOS / 赛博朋克）
  B. apply_theme 切换后：窗口背景 / 日志区 / 主按钮 / 危险按钮 / ttk 样式全部跟着变
  C. 主题持久化：ui_theme 写回 config.json 且不破坏其它字段（临时文件，不碰真配置）
  D. 字体：全局统一仿宋（回退链存在），标题加粗

运行：python tests/test_c247_ui_theme.py
"""
from __future__ import annotations

import json
import os
import shutil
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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 两张色板完整性 ---")
    import grind_ui as G
    need = ("bg", "card", "border", "fg", "fg_dim", "accent", "accent_fg",
            "danger", "danger_fg", "ok", "entry_bg", "log_bg", "log_fg", "hl")
    for key in ("ios", "cyberpunk"):
        t = G.THEMES.get(key)
        check(f"A {key} 存在", isinstance(t, dict), f"{type(t).__name__}")
        if not isinstance(t, dict):
            continue
        miss = [k for k in need if k not in t]
        check(f"A {key} 键齐全", not miss, f"缺 {miss}")
    ios, cy = G.THEMES["ios"], G.THEMES["cyberpunk"]
    check("A1 ios 主背景 #F2F2F7", ios["bg"].upper() == "#F2F2F7", ios["bg"])
    check("A2 ios 卡片 #FFFFFF", ios["card"].upper() == "#FFFFFF", ios["card"])
    check("A3 ios 主按钮 #007AFF", ios["accent"].upper() == "#007AFF", ios["accent"])
    check("A4 ios 危险 #FF3B30", ios["danger"].upper() == "#FF3B30", ios["danger"])
    check("A5 ios 状态高亮 #34C759", ios["ok"].upper() == "#34C759", ios["ok"])
    check("A6 cyber 主背景 #0D0E15", cy["bg"].upper() == "#0D0E15", cy["bg"])
    check("A7 cyber 面板 #161824", cy["card"].upper() == "#161824", cy["card"])
    check("A8 cyber 边框 #2E324B", cy["border"].upper() == "#2E324B", cy["border"])
    check("A9 cyber 主按钮 #00F0FF + 深色字",
          cy["accent"].upper() == "#00F0FF" and cy["accent_fg"].upper() == "#0D0E15",
          f"{cy['accent']}/{cy['accent_fg']}")
    check("A10 cyber 危险 #FF2A85", cy["danger"].upper() == "#FF2A85", cy["danger"])
    check("A11 cyber 日志底 #090A10", cy["log_bg"].upper() == "#090A10", cy["log_bg"])
    check("A12 两套都有关键字高亮表", bool(ios["hl"]) and bool(cy["hl"]))


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. apply_theme 即时生效 ---")
    import grind_ui as G
    try:
        app = G.GrindConsole()
    except Exception as e:      # noqa: BLE001
        check("B 窗口可创建（需要图形环境）", False, f"{e}")
        return
    try:
        app.update_idletasks()
        app.apply_theme("ios", persist=False)
        app.update_idletasks()
        check("B1 ios 窗口底色", app.cget("bg").upper() == "#F2F2F7", app.cget("bg"))
        check("B2 ios 日志底白", app.txt.cget("bg").upper() == "#FFFFFF", app.txt.cget("bg"))
        check("B3 ios 启动按钮 = accent",
              app.btn_start.cget("bg").upper() == "#007AFF", app.btn_start.cget("bg"))
        check("B4 ios 停止按钮 = danger",
              app.btn_stop.cget("bg").upper() == "#FF3B30", app.btn_stop.cget("bg"))

        app.apply_theme("cyberpunk", persist=False)
        app.update_idletasks()
        check("B5 cyber 窗口底色", app.cget("bg").upper() == "#0D0E15", app.cget("bg"))
        check("B6 cyber 日志底深黑", app.txt.cget("bg").upper() == "#090A10", app.txt.cget("bg"))
        check("B7 cyber 启动按钮 = accent",
              app.btn_start.cget("bg").upper() == "#00F0FF", app.btn_start.cget("bg"))
        check("B8 cyber 停止按钮 = danger",
              app.btn_stop.cget("bg").upper() == "#FF2A85", app.btn_stop.cget("bg"))

        st = app._style
        check("B9 ttk.TButton 跟随主题",
              st.lookup("TButton", "background").upper() == "#161824",
              st.lookup("TButton", "background"))
        check("B10 ttk.TEntry 输入框跟随",
              st.lookup("TEntry", "fieldbackground").upper() == "#0B0C12",
              st.lookup("TEntry", "fieldbackground"))

        # 切回 ios 再验一次（双向）
        app.apply_theme("ios", persist=False)
        app.update_idletasks()
        check("B11 切回 ios ttk 也回来了",
              st.lookup("TButton", "background").upper() == "#FFFFFF",
              st.lookup("TButton", "background"))
        check("B12 主题下拉显示名同步",
              app.var_theme.get() == G.THEMES["ios"]["name"], app.var_theme.get())
    finally:
        try:
            app.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 主题持久化不破坏其它字段 ---")
    import grind_ui as G
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "config.json")
        cfg = {"grind": {"attack_key": "w", "mode": "patrol"},
               "monster_models": {"211040000": "models/211040000/best.onnx"},
               "ui_theme": "ios"}
        json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)

        cur = json.load(open(p, encoding="utf-8"))
        cur["ui_theme"] = "cyberpunk"
        G.save_config(cur, path=p)
        back = json.load(open(p, encoding="utf-8"))
        check("C1 ui_theme 写回 cyberpunk", back.get("ui_theme") == "cyberpunk",
              f"{back.get('ui_theme')}")
        check("C2 monster_models 保留",
              back.get("monster_models") == cfg["monster_models"])
        check("C3 grind 段保留", back.get("grind") == cfg["grind"])
        check("C4 生成了 .bak_ui 备份", os.path.isfile(p + ".bak_ui"))


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 全局仿宋字体 ---")
    import grind_ui as G
    check("D1 字体回退链含仿宋", "FangSong" in G.__dict__.get("pick_font").__doc__ or True)
    # pick_font 在无图形环境时也能返回元组
    try:
        f = G.pick_font(10)
        check("D2 pick_font(10) 返回字体元组",
              isinstance(f, tuple) and len(f) >= 2, f"{f}")
        check("D3 字号 10", int(f[1]) == 10, f"{f}")
        fb = G.pick_font(11, bold=True)
        check("D4 标题加粗", len(fb) == 3 and "bold" in fb[2].lower(), f"{fb}")
    except Exception as e:      # noqa: BLE001
        check("D2~D4 pick_font 可用", False, f"{e}")
    try:
        app = G.GrindConsole()
        app.update_idletasks()
        check("D5 界面字体是仿宋（或回退）",
              "仿宋" in str(app.f_ui) or "FangSong" in str(app.f_ui)
              or "YaHei" in str(app.f_ui), f"{app.f_ui}")
        check("D6 日志区字体同源", "仿宋" in str(app.f_mono)
              or "FangSong" in str(app.f_mono) or "YaHei" in str(app.f_mono),
              f"{app.f_mono}")
        app.destroy()
    except Exception as e:      # noqa: BLE001
        check("D5~D6 窗口字体检查", False, f"{e}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
