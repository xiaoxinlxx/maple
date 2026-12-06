#!/usr/bin/env python3
"""calib_checklist.py - 实机/双机校准检查清单（--dry-run，只读零注入）

C-285：SKILL Step 1 / Phase 3 要求的"双机参数校准"自查工具。**只读**：
  - 读 `config.json` 与 `src` 常量，报告当前生效值与建议核对方式；
  - 解析最新 `logs/grind_*.log` 的 `[vision]` 性能行（视觉线程 fps / fill 耗时）；
  - 读 `logs/live_telemetry.json`（若主程序在跑）看 `fill_dx` / `visual_facing` 是否导出。

用法：
    python tools/calib_checklist.py --dry-run
    python tools/calib_checklist.py --dry-run --log logs/grind_20261206_164049.log

绝不抓帧、绝不发键（SKILL Step 1 硬边界），双机/单机均可安全运行。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OK, WARN, SKIP = "[达标]", "[待核对]", "[跳过]"


def _fmt(tag, name, detail):
    print(f"  {tag} {name}：{detail}")


def load_config() -> dict:
    p = os.path.join(ROOT, "config.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:                      # noqa: BLE001
        print(f"  !! 读 config.json 失败：{exc}")
        return {}


def latest_log(explicit: str | None) -> str | None:
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    logs = sorted(glob.glob(os.path.join(ROOT, "logs", "grind_*.log")))
    return logs[-1] if logs else None


def parse_vision_lines(path: str) -> list[str]:
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "[vision] 均值/P95" in line:
                    out.append(line.rstrip())
    except OSError:
        pass
    return out[-3:]


def parse_ms(field: str, line: str) -> tuple[float, float] | None:
    """从 `key=均值/P95ms` 里取均值（如 `loop=23.9/61.4ms` → 23.9）。"""
    m = re.search(rf"(?:^|\s){re.escape(field)}=([0-9.]+)/([0-9.]+)ms", line)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="只读检查清单（本工具恒为只读，此开关仅为显式声明）")
    ap.add_argument("--log", default=None, help="指定 grind 日志（默认取最新）")
    args = ap.parse_args()

    print("== 实机/双机校准检查清单（--dry-run，只读） ==")
    cfg = load_config()

    # ---- ① obs_lag_sec ----
    print("\n① obs_lag_sec（观测滞后前瞻，SKILL Phase 3）")
    from src.engine.path_fsm import PathFSM                          # noqa: E402
    _lag = float(getattr(PathFSM, "WALK_OBS_LAG", 0.115))
    _fmt(OK, "当前生效值", f"walk/path_fsm={_lag*1000:.0f}ms（climb 同源 0.115s 默认）")
    _fmt(SKIP, "核对方式",
         "游戏机侧：小地图黄点从'人走'到'点走'的延迟（录屏逐帧）；"
         "≈ obs_lag 时 ✓；偏差 >30ms 时调 path_fsm.WALK_OBS_LAG 并重跑窄平台用例")

    # ---- ② 视觉线程 fps ----
    print("\n② 视觉线程 fps（SKILL Phase 4：≥30fps，YOLO 关键帧 + 补帧）")
    log = latest_log(args.log)
    if log is None:
        _fmt(WARN, "日志", "找不到 logs/grind_*.log —— 先跑一轮实机/双机再核对")
    else:
        lines = parse_vision_lines(log)
        if not lines:
            _fmt(WARN, "日志", f"{os.path.relpath(log, ROOT)} 里没有 [vision] 性能行")
        else:
            last = lines[-1]
            loop = parse_ms("loop", last)
            if loop:
                mean, p95 = loop
                fps = 1000.0 / mean if mean > 0 else 0.0
                tag = OK if mean <= 33.0 else WARN
                _fmt(tag, f"loop 均值 {mean:.1f}ms（P95 {p95:.1f}ms）",
                     f"≈{fps:.0f} fps {'≥30 达标' if mean <= 33.0 else '低于 30fps → 查 YOLO/补帧耗时'}")
            for fld in ("yolo", "fill", "capture"):
                ms = parse_ms(fld, last)
                if ms:
                    _fmt(SKIP, f"{fld} 均值/P95", f"{ms[0]:.1f}/{ms[1]:.1f}ms")
            _fmt(SKIP, "日志来源", os.path.relpath(log, ROOT))

    # ---- ③ fill_dx（补帧相机位移）----
    print("\n③ fill_dx 命中率（C-282 帧间补帧：位移中位数=相机位移）")
    tele_p = os.path.join(ROOT, cfg.get("live_telemetry", {}).get("file")
                          or "logs/live_telemetry.json")
    exported = False
    if os.path.isfile(tele_p):
        try:
            with open(tele_p, encoding="utf-8") as f:
                tele = json.load(f)
            has = ("fill_dx" in tele) or ("fill" in json.dumps(tele)[:4000])
            _fmt(OK if has else WARN, "遥测导出",
                 f"{'已含 fill_dx（可直接核对命中率=非 None 占比）' if has else '未导出 fill_dx → 待接线后可自动核对'}")
            exported = has
        except Exception as exc:                  # noqa: BLE001
            _fmt(WARN, "遥测", f"live_telemetry.json 读失败：{exc}")
    else:
        _fmt(WARN, "遥测", "live_telemetry.json 不存在（主程序未运行）")
    if not exported:
        _fmt(SKIP, "手工核对", "日志 grep '补帧' / 观察怪物框在 YOLO 间隔帧是否平滑跟随")

    # ---- ④ visual_facing 命中率 ----
    print("\n④ visual_facing 命中率（C-282 帽子判向，confirm=3 才翻转）")
    if os.path.isfile(tele_p):
        try:
            with open(tele_p, encoding="utf-8") as f:
                tele = json.load(f)
            has = "visual_facing" in json.dumps(tele)
            _fmt(OK if has else WARN, "遥测导出",
                 "已导出 → 命中率 = visual_facing 非 None 占比；"
                 "与控制层翻转（日志 grep '朝向'）对账" if has
                 else "未导出 → 待接线；手工核对：日志 grep '朝向'")
        except Exception:                          # noqa: BLE001
            _fmt(WARN, "遥测", "读失败（同上）")
    else:
        _fmt(WARN, "遥测", "live_telemetry.json 不存在")
    _fmt(SKIP, "阈值核对",
         f"config.visual_facing = enabled={cfg.get('visual_facing', {}).get('enabled')} "
         f"period={cfg.get('visual_facing', {}).get('period_sec')}s "
         f"confirm={cfg.get('visual_facing', {}).get('confirm')} min_conf={cfg.get('visual_facing', {}).get('min_conf')}")

    # ---- ⑤ 双机待切换项 ----
    print("\n⑤ 双机 KVM 待切换项（当前 capture_source/input_sink）")
    cs = str(cfg.get("capture_source") or "local")
    isk = str(cfg.get("input_sink") or "local")
    _fmt(SKIP, "当前模式", f"capture_source={cs} · input_sink={isk}")
    if cs == "local" and isk == "local":
        print("      → 单机 local 模式：切双机时需 ① 启动游戏机侧 KVM 采集（SHM 发布）+")
        print("        TCP HID Gateway；② config.capture_source='kvm'、input_sink='kvm'；")
        print("        ③ 重跑本清单核对 obs_lag（KVM 传输会改变观测滞后）。")

    print("\n== 清单结束（未做任何注入/抓帧） ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
