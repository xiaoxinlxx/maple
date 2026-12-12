"""test_c266_window_player_input.py - C-266 窗口绑定 / 人物识别 / 角色预设 / 输入与药水

覆盖：
  A. config 与引擎：window_title/process/hwnd、player_detector_mode、
     player_hat_to_feet / player_yolo_confidence / player_nametag_masked、
     player_profiles / player_profile、input_driver / input_mode、potions 读写
  B. `list_windows` 只读枚举（window 列表结构 + server 白名单）
  C. `run_grind.py`：`--window-title/--window-process/--hwnd/--player-profile`
     与 `--player-mode` 拼接、预设模板目录透传
  D. `VisionWorker(template_dir=...)`：自定义目录生效、空值回落 assets/templates
  E. 桌面端：新卡片控件读写 + apply_ui_config 落盘 + 无硬编码 interception
  F. 前端：窗口/人物/输入/药水控件 + 三组 touched 守卫

运行：python tests/test_c266_window_player_input.py
"""
from __future__ import annotations

import inspect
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
    print("\n--- A. 配置与引擎 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    # 只校验"有值且是字符串"——实际标题/进程名随当前运行端而定（如 北斗/Maplestory.exe）
    for k in ("window_title", "window_process"):
        _v = cfg.get(k)
        check(f"A1 config.{k} 已配置", isinstance(_v, str) and bool(_v.strip()), f"{_v!r}")
    check("A2 config.window_hwnd 存在", "window_hwnd" in cfg, f"{cfg.get('window_hwnd')}")
    check("A3 player_detector_mode", cfg.get("player_detector_mode") in
          ("fusion", "opencv", "yolo"), f"{cfg.get('player_detector_mode')}")
    check("A4 player_hat_to_feet 存在", "player_hat_to_feet" in cfg,
          f"{cfg.get('player_hat_to_feet')}")
    check("A5 player_yolo_confidence 存在", "player_yolo_confidence" in cfg)
    check("A6 player_nametag_masked 存在", "player_nametag_masked" in cfg)
    check("A7 player_profiles 是 dict", isinstance(cfg.get("player_profiles"), dict),
          f"{list((cfg.get('player_profiles') or {}).keys())}")
    check("A8 player_profile 存在", "player_profile" in cfg, f"{cfg.get('player_profile')}")
    check("A9 input_driver 合法", cfg.get("input_driver") in
          ("auto", "interception", "win32"), f"{cfg.get('input_driver')}")
    check("A10 input_mode 合法", cfg.get("input_mode") in
          ("foreground", "background"), f"{cfg.get('input_mode')}")
    pot = (cfg.get("grind") or {}).get("potions") or {}
    check("A11 potions hp/mp 键与阈值齐全",
          all(k in pot for k in ("enabled", "hp_key", "mp_key",
                                 "hp_threshold", "mp_threshold")), f"{sorted(pot)}")

    import runtime_engine as RE
    eng = RE.RuntimeEngine(cfg={"grind": {"potions": {"enabled": False, "hp_key": "1",
                                                    "mp_key": "2", "hp_threshold": 0.55,
                                                    "mp_threshold": 0.3}},
                                "window_title": "冒险岛怀旧服",
                                "window_process": "Maplestory_Classic.exe",
                                "window_hwnd": 0,
                                "player_detector_mode": "fusion",
                                "player_hat_to_feet": 62.0,
                                "player_yolo_confidence": 0.5,
                                "player_nametag_masked": True,
                                "player_profile": "default",
                                "player_profiles": {"default": {"template_dir": "assets/templates"}},
                                "input_driver": "auto", "input_mode": "foreground"})
    st = eng.snapshot()
    for key in ("window_title", "window_process", "window_hwnd", "player_detector_mode",
                "player_hat_to_feet", "player_yolo_confidence", "player_nametag_masked",
                "player_profile", "player_profiles", "input_driver", "input_mode",
                "potions_cfg"):
        check(f"A12 snapshot 回显 {key}", key in st, f"{sorted(st)[:8]}...")

    orig = RE.save_config
    RE.save_config = lambda c: None
    try:
        r = eng.command("update_params", {"player_detector_mode": "OPENCV"})
        check("A13 识别模式归一", eng.cfg["player_detector_mode"] == "opencv",
              f"{r.get('changed')}")
        r = eng.command("update_params", {"player_detector_mode": "bogus"})
        check("A14 非法识别模式拒绝", r.get("changed") == [])
        r = eng.command("update_params", {"player_hat_to_feet": "NaN"})
        check("A15 帽底脚底拒绝 NaN", r.get("changed") == [])
        r = eng.command("update_params", {"input_driver": "win32"})
        check("A16 input_driver 白名单通过", eng.cfg["input_driver"] == "win32")
        r = eng.command("update_params", {"input_driver": "evil"})
        check("A17 非法 input_driver 拒绝", r.get("changed") == [])
        r = eng.command("update_params", {"input_mode": "background"})
        check("A18 input_mode 通过", eng.cfg["input_mode"] == "background")
        r = eng.command("update_params", {"window_hwnd": 12345})
        check("A19 window_hwnd 写入", int(eng.cfg["window_hwnd"]) == 12345)
        r = eng.command("update_params", {"potions": {"enabled": True, "hp_threshold": 60}})
        pot2 = eng.cfg["grind"]["potions"]
        check("A20 potions 阈值 % 归一", abs(float(pot2["hp_threshold"]) - 0.6) < 1e-9,
              f"{pot2.get('hp_threshold')}")
        _mp_before = eng.cfg["grind"]["potions"].get("mp_threshold")
        r = eng.command("update_params", {"potions": {"mp_threshold": "inf"}})
        check("A21 potions 阈值拒绝 inf（值不变）",
              eng.cfg["grind"]["potions"].get("mp_threshold") == _mp_before,
              f"{eng.cfg['grind']['potions'].get('mp_threshold')!r} vs {_mp_before!r}")
    finally:
        RE.save_config = orig


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. list_windows 只读枚举 ---")
    import runtime_engine as RE
    import server as S
    eng = RE.RuntimeEngine(cfg={"window_title": "冒险岛怀旧服",
                                "window_process": "Maplestory_Classic.exe", "grind": {}})
    ws = eng.list_windows()
    check("B1 返回 list", isinstance(ws, list), f"{type(ws)}")
    check("B2 枚举到窗口（本机应有）", len(ws) >= 1, f"{len(ws)} 个")
    if ws:
        w = ws[0]
        check("B3 条目字段齐全",
              all(k in w for k in ("hwnd", "title", "process", "width", "height")),
              f"{sorted(w)}")
    check("B4 server 白名单含 list_windows", "list_windows" in S.ALLOWED_ACTIONS)
    r = eng.command("list_windows")
    check("B5 command 分发可用", r.get("ok") is True and "windows" in r, f"{list(r)}")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. run_grind CLI ---")
    src = open(os.path.join(ROOT, "tools", "run_grind.py"), encoding="utf-8").read()
    for flag in ("--window-title", "--window-process", "--hwnd",
                 "--player-profile", "--player-mode"):
        check(f"C1 有 {flag}", flag in src)
    check("C2 WindowManager 用配置的进程/标题",
          "WindowManager(target_process_name=_wproc, target_window_title=_wtitle)" in src)
    check("C3 优先 --hwnd 走 select_window", "wm.select_window(hwnd)" in src)
    check("C4 回退 find_game_window", "hwnd = wm.find_game_window()" in src)
    check("C5 预设模板目录透传 template_dir", "template_dir=_tpl_dir" in src)
    check("C6 预设可覆盖 job", '"job"' in src and "cfg.setdefault(\"grind\", {})" in src)
    check("C7 --player-mode 写入 cfg",
          'cfg["player_detector_mode"] = args.player_mode' in src)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. VisionWorker template_dir ---")
    from src.engine.grind_bot import VisionWorker
    sig = inspect.signature(VisionWorker.__init__)
    check("D1 构造签名有 template_dir", "template_dir" in sig.parameters,
          f"{list(sig.parameters)[-3:]}")
    src = inspect.getsource(VisionWorker.__init__)
    check("D2 目录不存在时回落 assets/templates",
          'os.path.join(_root, "assets", "templates")' in src)
    check("D3 设置 self.template_dir", "self.template_dir = _tpl_dir" in src)
    check("D4 PlayerLocator 用 _tpl_dir", "PlayerLocator(_tpl_dir" in src)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 桌面端 ---")
    import grind_ui as G
    src = open(os.path.join(ROOT, "tools", "grind_ui.py"), encoding="utf-8").read()
    check("E1 无硬编码 interception",
          '"input_driver": "interception"' not in src and
          "'input_driver': 'interception'" not in src)
    check("E2 有 PLAYER_MODE_LABELS", hasattr(G, "PLAYER_MODE_LABELS"),
          f"{G.PLAYER_MODE_LABELS}")
    check("E3 有 INPUT_DRIVER_LABELS", hasattr(G, "INPUT_DRIVER_LABELS"))
    check("E4 有 INPUT_MODE_LABELS", hasattr(G, "INPUT_MODE_LABELS"))

    cfg = {"grind": {}, "skills": {}}
    G.apply_ui_config(cfg, {"window_title": "冒险岛怀旧服", "window_process": "Maplestory_Classic.exe",
                            "window_hwnd": "777", "player_detector_mode": "opencv",
                            "player_hat_to_feet": "70", "player_yolo_confidence": "0.44",
                            "player_nametag_masked": False, "player_profile": "default",
                            "input_driver": "win32", "input_mode": "background",
                            "potions_enabled": True, "hp_key": "f1", "mp_key": "f2",
                            "hp_threshold": "65", "mp_threshold": "0.4"})
    check("E5 窗口写入", cfg["window_title"] == "冒险岛怀旧服" and int(cfg["window_hwnd"]) == 777,
          f"{cfg.get('window_hwnd')}")
    check("E6 人物设置写入",
          cfg["player_detector_mode"] == "opencv"
          and abs(float(cfg["player_hat_to_feet"]) - 70) < 1e-9, f"{cfg.get('player_hat_to_feet')}")
    check("E7 输入写入", cfg["input_driver"] == "win32" and cfg["input_mode"] == "background")
    pot = cfg["grind"]["potions"]
    check("E8 药水写入", pot["enabled"] is True and pot["hp_key"] == "f1")
    check("E9 药水阈值归一", abs(float(pot["hp_threshold"]) - 0.65) < 1e-9,
          f"{pot.get('hp_threshold')}")

    try:
        app = G.GrindConsole()
        app.update_idletasks()
        check("E10 界面有窗口标题输入", app.e_win_title.get() != "")
        # E11（C-323）：不再要求初始必须是 fusion —— 界面初始值跟随 config.player_detector_mode，
        # 只校验"下拉里显示的那一项"确实对应配置值（标签→代码 映射一致）。
        _cfg_pm = str((app.cfg or {}).get("player_detector_mode") or "fusion").strip().lower()
        if _cfg_pm not in ("fusion", "opencv", "yolo"):
            _cfg_pm = "fusion"
        _label = app.var_player_mode.get()
        check("E11 界面人物模式下拉与配置一致",
              G.PLAYER_MODE_LABELS.get(_label) == _cfg_pm,
              f"label={_label} cfg={_cfg_pm}")
        check("E12 界面有输入驱动下拉", app.var_input_driver.get() in G.INPUT_DRIVER_LABELS)
        check("E13 界面有药水开关", hasattr(app, "var_potions"))
        uiv = app._ui_values()
        check("E14 _ui_values 输出新字段",
              all(k in uiv for k in ("window_title", "player_detector_mode",
                                     "input_driver", "potions_enabled")))
        check("E15 build_run_args 带上 input_driver",
              "--input-driver" in G.build_run_args({"grind": {}}, uiv))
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
    for el in ("inWinTitle", "inWinProc", "inWinHwnd", "inWinPick", "btnWinList",
               "btnWinSave", "inPlayerMode", "inHatToFeet", "inPlayerConf",
               "inNametagMasked", "inPlayerProfile", "btnPlayerSave",
               "inInputDriver", "inInputMode", "inPotions", "inHpKey", "inMpKey",
               "inHpThr", "inMpThr", "btnInputSave"):
        check(f"F1 有 #{el}", f'id="{el}"' in html)
    check("F2 三种识别方式选项",
          all(f'value="{v}"' in html for v in ("fusion", "opencv", "yolo")))
    check("F3 两种输入驱动选项",
          all(f'value="{v}"' in html for v in ("auto", "interception", "win32")))
    check("F4 药水标定提示", "标定" in html and "ROI" in html)
    check("F5 app.js 三组 touched 守卫",
          all(k in js for k in ("winTouched", "playerTouched", "inputTouched")))
    check("F6 app.js 调 list_windows", "cmd('list_windows')" in js)
    check("F7 app.js 保存人物设置", "player_detector_mode: $('#inPlayerMode').value" in js)
    check("F8 app.js 保存药水", "potions: {" in js and "hp_threshold:" in js)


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
