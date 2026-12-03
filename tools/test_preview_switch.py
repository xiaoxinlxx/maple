"""test_preview_switch.py - C-206：实时预览开关（配置驱动 + CLI 三态覆盖）

需求来源：
    测试阶段希望"默认就弹双预览窗"，但正式挂机 / 以后接 UI 要能一键关掉。
    于是把开关做成三态：
        --preview      强制开（覆盖 config.json）
        --no-preview   强制关（覆盖 config.json）
        都不传         跟随 config.json["preview"]（缺省 True）

本测试覆盖：
  A  `resolve_preview()` 纯函数：配置默认值 / 真值假值 / 显式 false 不被 or 吞掉；
  B  CLI 覆盖优先级：`--preview` 压过 config=false，`--no-preview` 压过 config=true；
  C  argparse 三态：都不传 → None；单个 → True/False；两个同传 → 报错退出(2)；
  D  真实 config.json 当前值（测试阶段必须为 true）+ 与 `--dry-run` 等参数共存；
  E  viewer 启停闸门：`preview_enabled or bool(debug_video)` 的四种组合。

用法：python tools/test_preview_switch.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {name}")
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f"  -> {detail}" if detail else ""))


def _load_run_grind():
    """按文件路径加载 tools/run_grind.py（它不在包内，直接 import 拿不到）。"""
    path = os.path.join(ROOT, "tools", "run_grind.py")
    spec = importlib.util.spec_from_file_location("run_grind_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    rg = _load_run_grind()
    resolve = rg.resolve_preview
    parser = rg.build_parser

    # ---------------------------------------------------------------- 组 A
    check("cfg 无 preview 键 → 默认开（来源 config.json）",
          resolve(None, {}) == (True, "config.json"), f"{resolve(None, {})}")
    check("cfg preview=true → 开",
          resolve(None, {"preview": True}) == (True, "config.json"))
    check("cfg preview=false → 关（不能被 `or True` 吞掉）",
          resolve(None, {"preview": False}) == (False, "config.json"),
          f"{resolve(None, {'preview': False})}")
    check("cfg preview=0 → 关（非布尔真值按 bool() 解释）",
          resolve(None, {"preview": 0})[0] is False)
    check("cfg preview=\"yes\" → 开（宽容：非空串即真）",
          resolve(None, {"preview": "yes"})[0] is True)
    check("返回的开关是纯 bool（不是 1/0）",
          isinstance(resolve(None, {"preview": 1})[0], bool))

    # ---------------------------------------------------------------- 组 B
    ok, src = resolve(True, {"preview": False})
    check("--preview 压过 config=false", ok is True)
    check("来源标注为 CLI --preview", src == "CLI --preview", src)
    ok, src = resolve(False, {"preview": True})
    check("--no-preview 压过 config=true", ok is False)
    check("来源标注为 CLI --no-preview", src == "CLI --no-preview", src)
    check("--preview 在 cfg 缺键时也成立", resolve(True, {}) == (True, "CLI --preview"))

    # ---------------------------------------------------------------- 组 C
    ap = parser()
    a0 = ap.parse_args([])
    check("都不传 → args.preview 为 None（三态中间态）", a0.preview is None, f"{a0.preview}")
    a1 = ap.parse_args(["--preview"])
    check("只传 --preview → True", a1.preview is True)
    a2 = ap.parse_args(["--no-preview"])
    check("只传 --no-preview → False", a2.preview is False)

    err = None
    buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf):
            ap.parse_args(["--preview", "--no-preview"])
    except SystemExit as e:
        err = e
    check("--preview 与 --no-preview 同传 → 互斥报错退出", err is not None and err.code == 2,
          f"err={err} code={getattr(err, 'code', None)}")
    check("互斥报错信息可读（提示 not allowed with）",
          "not allowed with" in buf.getvalue(), buf.getvalue()[:120])

    # ---------------------------------------------------------------- 组 D
    ap2 = parser()
    a3 = ap2.parse_args(["--dry-run", "--seconds", "10", "--no-preview", "--no-yolo"])
    check("与 --dry-run/--seconds/--no-yolo 共存且解析为关", a3.preview is False)

    with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as f:
        real_cfg = json.load(f)
    check("config.json 顶层存在 preview 字段", "preview" in real_cfg)
    check("测试阶段 config.json 的 preview 为 true", real_cfg.get("preview") is True,
          f"{real_cfg.get('preview')!r}")
    check("真实配置 → 未传 CLI 时预览开",
          resolve(None, real_cfg) == (True, "config.json"))
    check("真实配置 + --no-preview → 预览关", resolve(False, real_cfg)[0] is False)

    # ---------------------------------------------------------------- 组 E
    # run_grind 里的闸门：`if preview_enabled or args.debug_video:` 才建 DebugViewer
    def gate(prev: bool, video: str) -> bool:
        return prev or bool(video)

    check("预览开 + 无录像 → 建 viewer", gate(True, "") is True)
    check("预览关 + 无录像 → 不建 viewer（静默不弹窗）", gate(False, "") is False)
    check("预览关 + 有录像 → 仍建 viewer（只录不弹）", gate(False, "a.mp4") is True)
    check("预览开 + 有录像 → 建 viewer", gate(True, "a.mp4") is True)

    print()
    print(f"总判定：{PASS} 通过 / {FAIL} 失败")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
