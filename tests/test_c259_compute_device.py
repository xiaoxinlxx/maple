"""test_c259_compute_device.py - C-259 YOLO 推理设备（compute_device）读写单测

覆盖：
  A. 桌面控制台 `grind_ui.apply_ui_config`：
     - 合法值（auto/dml/directml/cuda/cpu，任意大小写与空白）写入 **顶层** `cfg["compute_device"]`
     - 非法值 / 空串 / None → 不污染既有值；缺省时补 `"auto"`
     - 不破坏其它字段（monster_models / grind 段）
  B. 显示名映射 `COMPUTE_DEVICE_LABELS` 与 `_ui_values()` 的正确映射
  C. Web `RuntimeEngine`：
     - `snapshot()` 返回 `compute_device`
     - `_update_params({"compute_device": ...})` 合法才写、非法静默忽略
     - 只改内存 cfg（测试里用临时 config，不写真实 config.json）
  D. 前端：index.html 有 `#inComputeDevice` 四个选项；app.js 首次同步 + devTouched 守卫 + 保存带上

运行：python tests/test_c259_compute_device.py
"""
from __future__ import annotations

import json
import os
import re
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


def fresh_cfg(**over):
    cfg = {"grind": {"attack_key": "w"},
           "monster_models": {"211040000": "models/211040000/best.onnx"},
           "compute_device": "auto"}
    cfg.update(over)
    return cfg


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. apply_ui_config 读写 compute_device ---")
    import grind_ui as G
    for raw, want in (("auto", "auto"), ("AUTO", "auto"), (" dml ", "dml"),
                      ("DirectML", "directml"), ("CUDA", "cuda"), ("cpu", "cpu")):
        cfg = fresh_cfg()
        G.apply_ui_config(cfg, {"compute_device": raw})
        check(f"A 合法值 {raw!r} → {want}", cfg.get("compute_device") == want,
              f"{cfg.get('compute_device')!r}")

    for raw in ("vulkan", "gpu", "dml2", ""):
        cfg = fresh_cfg(compute_device="cuda")
        G.apply_ui_config(cfg, {"compute_device": raw})
        check(f"A 非法值 {raw!r} 保持原值", cfg.get("compute_device") == "cuda",
              f"{cfg.get('compute_device')!r}")

    cfg = fresh_cfg()
    G.apply_ui_config(cfg, {"compute_device": None})
    check("A None 保持原值", cfg.get("compute_device") == "auto")

    cfg = {"grind": {}}
    G.apply_ui_config(cfg, {"compute_device": "bad"})
    check("A 缺省且非法 → 补 auto", cfg.get("compute_device") == "auto",
          f"{cfg.get('compute_device')!r}")

    # 写在顶层，不进 grind
    cfg = fresh_cfg()
    G.apply_ui_config(cfg, {"compute_device": "dml"})
    check("A 写在顶层而非 grind", "compute_device" not in cfg["grind"]
          and cfg["compute_device"] == "dml", f"{sorted(cfg)}")

    # 不破坏其它字段
    cfg = fresh_cfg()
    before = json.loads(json.dumps(cfg))
    G.apply_ui_config(cfg, {"compute_device": "cuda", "attack_key": "ctrl"})
    check("A monster_models 保留", cfg["monster_models"] == before["monster_models"])
    check("A grind 其它字段保留", cfg["grind"].get("attack_key") == "ctrl")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 显示名映射 ---")
    import grind_ui as G
    labels = getattr(G, "COMPUTE_DEVICE_LABELS", {})
    check("B1 四个选项齐全", len(labels) == 4, f"{labels}")
    check("B2 值集合正确",
          set(labels.values()) == {"auto", "dml", "cuda", "cpu"}, f"{sorted(labels.values())}")
    # 技术名词（CUDA / DirectML / CPU）保留原文，但每项都应有中文说明或为纯技术名
    check("B3 显示名带中文说明或为纯技术名",
          all((k in ("CPU", "CUDA (N卡)", "DirectML (Win独显/核显)"))
              or any("\u4e00" <= ch <= "\u9fff" for ch in k) for k in labels),
          f"{list(labels)}")
    check("B4 合法值集合含 directml",
          "directml" in getattr(G, "COMPUTE_DEVICE_VALID", ()), f"{G.COMPUTE_DEVICE_VALID}")

    # 反向映射（中文 → 配置值）走 _ui_values 同款逻辑
    rev = {v: k for k, v in labels.items()}
    check("B5 反向映射 auto → 自动", rev["auto"] == "自动 (CUDA→DML→CPU)")
    check("B6 反向映射 dml → DirectML", rev["dml"] == "DirectML (Win独显/核显)")
    check("B7 反向映射 cpu → CPU", rev["cpu"] == "CPU")


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. RuntimeEngine.snapshot / _update_params ---")
    import runtime_engine as RE
    eng = RE.RuntimeEngine(cfg={"grind": {}, "compute_device": "dml"})
    check("C1 snapshot 含 compute_device", "compute_device" in eng.snapshot(),
          f"{sorted(eng.snapshot())[:6]}")
    check("C2 snapshot 值正确", eng.snapshot()["compute_device"] == "dml",
          f"{eng.snapshot()['compute_device']!r}")

    eng2 = RE.RuntimeEngine(cfg={"grind": {}})
    check("C3 缺省回落 auto", eng2.snapshot()["compute_device"] == "auto",
          f"{eng2.snapshot()['compute_device']!r}")

    # 只测内存 cfg，避免写真实 config.json
    eng2.save_config = lambda cfg: None          # 打桩：不落盘
    orig = RE.save_config
    RE.save_config = lambda cfg: None
    try:
        r = eng2.command("update_params", {"compute_device": "CUDA"})
        check("C4 合法值写入并计入 changed",
              r.get("changed") == ["compute_device"]
              and eng2.cfg.get("compute_device") == "cuda",
              f"{r.get('changed')} → {eng2.cfg.get('compute_device')!r}")
        r2 = eng2.command("update_params", {"compute_device": "  cpu  "})
        check("C5 空白值也能规范化", eng2.cfg.get("compute_device") == "cpu",
              f"{eng2.cfg.get('compute_device')!r}")
        r3 = eng2.command("update_params", {"compute_device": "vulkan"})
        check("C6 非法值被静默忽略", r3.get("changed") == []
              and eng2.cfg.get("compute_device") == "cpu",
              f"{r3.get('changed')} → {eng2.cfg.get('compute_device')!r}")
        check("C7 非法值不抛异常", isinstance(r3, dict) and r3.get("ok") is True)
    finally:
        RE.save_config = orig

    # 真实 config.json 未被这些用例改动（值本身可以变：C-270/D-218 已把默认改成 directml）
    import grind_ui as _UI
    real = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    _v = str(real.get("compute_device"))
    check("C8 真实 config.json 是合法设备值", _v in _UI.COMPUTE_DEVICE_VALID,
          f"{_v!r} not in {sorted(_UI.COMPUTE_DEVICE_VALID)}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 前端 ---")
    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("D1 有 #inComputeDevice", 'id="inComputeDevice"' in html)
    for v in ("auto", "dml", "cuda", "cpu"):
        check(f"D2 选项 {v}", f'value="{v}"' in html)
    check("D3 在视觉与按键视图里",
          html.index('id="inComputeDevice"') > html.index('id="view-vision"'))
    check("D4 app.js 首次同步", "APP.devInit" in js and "st.compute_device" in js)
    check("D5 用户改过不被覆盖", "devTouched" in js)
    check("D6 未聚焦才覆盖", "document.activeElement !== devSel" in js)
    check("D7 保存时带上 compute_device", "compute_device: $('#inComputeDevice').value" in js)
    check("D8 保存后允许重新同步", "APP.devTouched = false" in js)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
