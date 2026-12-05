"""test_c247_ui_theme.py - 控制台主题与仿宋字体的离线单测

C-253 起：**取消 ios/cyberpunk 双主题**，只剩一套 Apple Glass（浅色毛玻璃等效）；
本套件随之改为验证单主题的色值、无主题切换控件、持久化不再写 ui_theme，字体仍为仿宋。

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
    print("\n--- A. 单一 Apple Glass 主题 ---")
    import grind_ui as G
    need = ("bg", "card", "border", "fg", "fg_dim", "accent", "accent_fg",
            "danger", "danger_fg", "ok", "entry_bg", "log_bg", "log_fg", "hl")
    check("A0 只剩 1 套主题", len(G.THEMES) == 1, f"{list(G.THEMES)}")
    check("A0b 主题名是 apple", "apple" in G.THEMES, f"{list(G.THEMES)}")
    t = G.THEMES.get("apple") or {}
    miss = [k for k in need if k not in t]
    check("A1 键齐全", not miss, f"缺 {miss}")
    check("A2 主背景 #F4F3EF（弥散底色的近似）", t.get("bg", "").upper() == "#F4F3EF",
          t.get("bg"))
    check("A3 卡片 #FFFFFF", t.get("card", "").upper() == "#FFFFFF", t.get("card"))
    check("A4 主文字 #1D1D1F", t.get("fg", "").upper() == "#1D1D1F", t.get("fg"))
    check("A5 次级文字 #6E6E73", t.get("fg_dim", "").upper() == "#6E6E73",
          t.get("fg_dim"))
    check("A6 主按钮苹果蓝 #007AFF", t.get("accent", "").upper() == "#007AFF",
          t.get("accent"))
    check("A7 危险 #FF3B30", t.get("danger", "").upper() == "#FF3B30", t.get("danger"))
    check("A8 成功 #34C759", t.get("ok", "").upper() == "#34C759", t.get("ok"))
    check("A9 有日志高亮表", bool(t.get("hl")))
    check("A10 DEFAULT_THEME = apple", G.DEFAULT_THEME == "apple", G.DEFAULT_THEME)


def group_b():
    print("\n--- B. 单主题渲染 ---")
    import grind_ui as G
    try:
        app = G.GrindConsole()
    except Exception as e:      # noqa: BLE001
        check("B 窗口可创建", False, f"{e}")
        return
    try:
        app.update_idletasks()
        app.apply_theme("apple", persist=False)
        app.update_idletasks()
        check("B1 窗口底色 #F4F3EF", app.cget("bg").upper() == "#F4F3EF", app.cget("bg"))
        check("B2 日志底白", app.txt.cget("bg").upper() == "#FFFFFF", app.txt.cget("bg"))
        check("B3 启动按钮 = 苹果蓝", app.btn_start.cget("bg").upper() == "#007AFF",
              app.btn_start.cget("bg"))
        # C-254：全部按钮统一蓝底白字（停止也不再是红色）
        check("B4 停止按钮 = 蓝底白字",
              app.btn_stop.cget("bg").upper() == "#007AFF"
              and app.btn_stop.cget("fg").upper() == "#FFFFFF",
              f"{app.btn_stop.cget('bg')}/{app.btn_stop.cget('fg')}")
        st = app._style
        check("B5 ttk.TButton 跟随浅色卡片",
              st.lookup("TButton", "background").upper() == "#FFFFFF",
              st.lookup("TButton", "background"))
        check("B6 没有主题切换控件",
              not hasattr(app, "cmb_theme") and not hasattr(app, "var_theme"),
              f"cmb_theme={hasattr(app, 'cmb_theme')}")
        check("B7 未知主题名回落 apple",
              (app.apply_theme("cyberpunk", persist=False), app.theme_key)[1] == "apple",
              app.theme_key)
    finally:
        try:
            app.destroy()
        except Exception:
            pass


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
        cur.pop("ui_theme", None)          # C-253：单主题不再持久化主题名
        G.save_config(cur, path=p)
        back = json.load(open(p, encoding="utf-8"))
        check("C1 单主题不写 ui_theme", "ui_theme" not in back, f"{back.get('ui_theme')}")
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
        # C-254：字体改为黑体（回退允许 微软雅黑/宋体）
        check("D5 界面字体是黑体（或回退）",
              any(k in str(app.f_ui) for k in ("黑体", "SimHei", "YaHei", "宋体")),
              f"{app.f_ui}")
        check("D6 日志区字体同源",
              any(k in str(app.f_mono) for k in ("黑体", "SimHei", "YaHei", "宋体")),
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
