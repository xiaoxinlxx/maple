"""干跑验证：角色 YOLO 模型 + 铭牌/帽子模板 + 屏蔽区（不需要开游戏、不需要实机帧）。

做的事（全部只读，不改配置）：
  1. 按 `config.json` 解析模型与模板路径，检查文件存在、meta 类别名、provider、imgsz 钳位；
  2. 合成 1366×768 帧，粘一张铭牌 + 一张帽子，跑 `PlayerLocator.find()` 全局搜索，
     核对锚点位置（应为铭牌中心 x / 铭牌顶边 y）、命中来源、朝向、文字掩码分；
  3. 把铭牌粘进「小地图屏蔽区」内，验证 `recognition_exclusion_regions` 生效（应拒绝）；
  4. 同一张帧跑 `YoloDetector.detect_split()`，确认模型能加载并给出耗时（画面是合成的，
     不校验检出数量，只校验链路可跑 + 类别映射正确）；
  5. 打印 `player_hat_to_feet` 的取值链路（顶层值 vs `player_profiles` 覆盖值）。

用法：
    python tools/verify_player_stack.py
    python tools/verify_player_stack.py --frame path/to/shot.png   # 有实机截图时优先用真帧
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

cv2.setNumThreads(1)          # SKILL.md Step 1：视觉入口统一单线程，避免 CPU 尖峰

from src.core.player_profiles import resolve_profile  # noqa: E402  C-279：模型只认角色目录


def load_cfg() -> dict:
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
        return json.load(fh)


def resolve(path: str) -> str:
    """相对路径按工程根解析（config 里不写死盘符）。"""
    if not path:
        return ""
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def paste_bgra(frame: np.ndarray, tpl: np.ndarray, x: int, y: int) -> bool:
    """把模板贴到 BGR 帧上：4 通道按 alpha 混合，3 通道直接覆盖。"""
    h, w = tpl.shape[:2]
    if y < 0 or x < 0 or y + h > frame.shape[0] or x + w > frame.shape[1]:
        return False
    roi = frame[y:y + h, x:x + w]
    if tpl.ndim == 3 and tpl.shape[2] == 4:
        a = (tpl[:, :, 3:4].astype(np.float32) / 255.0)
        roi[:] = (tpl[:, :, :3].astype(np.float32) * a
                  + roi.astype(np.float32) * (1 - a)).astype(np.uint8)
    else:
        roi[:] = tpl[:, :, :3] if tpl.ndim == 3 else tpl
    return True


def synthetic_frame(size, nt, hat, anchor_xy, hat_to_feet: int) -> np.ndarray:
    """造一张带铭牌+帽子的人物帧；anchor = (铭牌中心 x, 铭牌顶边 y)。"""
    w, h = size
    rng = np.random.default_rng(7)
    frame = np.full((h, w, 3), 96, np.uint8)
    frame = np.clip(frame.astype(np.int16) + rng.integers(-12, 12, frame.shape), 0, 255).astype(np.uint8)
    ax, ay = anchor_xy
    if nt is not None:
        nh, nw = nt.shape[:2]
        paste_bgra(frame, nt, int(ax - nw // 2), int(ay))
    if hat is not None:
        hh, hw = hat.shape[:2]
        paste_bgra(frame, hat, int(ax - hw // 2), int(ay - hat_to_feet - hh))
    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description="角色模型 + 铭牌模板干跑验证")
    ap.add_argument("--frame", default="", help="可选：用真实截图代替合成帧")
    ap.add_argument("--json", default="", help="可选：把结果写成 JSON")
    args = ap.parse_args()

    cfg = load_cfg()
    ok = True
    report = {}

    # ---------------- 1. 模型与模板 ----------------
    # C-279/D-228：人物模型只放在 assets/players/<角色名>/best.onnx（models/player/ 已删）。
    # 走与 run_grind.py 完全相同的解析链，避免"自检一套、运行另一套"。
    prof_name = str(cfg.get("player_profile") or "default")
    prof_r = resolve_profile(prof_name, cfg)
    model_path = prof_r["model_path"] or ""
    meta_path = os.path.join(os.path.dirname(model_path), "model_meta.json") if model_path else ""
    tpl_dir = prof_r["template_dir"] or resolve("assets/templates")

    print("=" * 68)
    print("1) 资源加载")
    print(f"   预设   : {prof_name}（来源={prof_r.get('origin')}）")
    print(f"   模型   : {os.path.relpath(model_path, ROOT) if os.path.isfile(model_path) else (model_path or '未配置')}"
          f"（来源={prof_r.get('model_from') or '无'}）")
    print(f"   模板目录: {os.path.relpath(tpl_dir, ROOT) if os.path.isdir(tpl_dir) else tpl_dir}")
    for _w in (prof_r.get("warnings") or []):
        print(f"   [提示] {_w}")
    if not model_path:
        print("   [提示] 该角色没有人物模型 → 人物识别只走铭牌/帽子链路，跳过第 5 节 YOLO 检查")
    if model_path and not os.path.isfile(model_path):
        print("   [失败] 模型文件不存在")
        return 2
    meta = {}
    model_names = []
    want_names = list(cfg.get("player_class_names") or ["player", "hero"])
    if model_path and os.path.isfile(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8-sig"))
    if model_path:
        model_names = [str(v) for _, v in sorted((meta.get("names") or {}).items())]
        print(f"   meta    : imgsz={meta.get('imgsz')} nc={meta.get('nc')} names={model_names}")
        missing_names = [n for n in want_names if n not in model_names]
        print(f"   config.player_class_names = {want_names}"
              + (f"  ← 模型里没有 {missing_names}（不会命中，无副作用）" if missing_names else ""))
        report["model_names"] = model_names
        report["config_player_class_names"] = want_names

    tpls = {}
    for fname in ("player_nametag.png", "hat_left.png", "hat_right.png"):
        p = os.path.join(tpl_dir, fname)
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED) if os.path.isfile(p) else None
        if img is None:
            print(f"   [失败] 模板缺失或不可读：{fname}")
            ok = False
            continue
        tpls[fname] = img
        print(f"   模板 {fname:<20} {img.shape[1]}x{img.shape[0]} channels={img.shape[2] if img.ndim == 3 else 1}")
    report["templates"] = {k: [int(v.shape[1]), int(v.shape[0])] for k, v in tpls.items()}

    # ---------------- 2. hat_to_feet 取值链路 ----------------
    prof = (cfg.get("player_profiles") or {}).get(prof_name) or {}
    top_val = cfg.get("player_hat_to_feet")
    # C-278：run_grind 实际用的是 resolve_profile 合并后的值（目录 profile.json 会补缺）
    eff_val = prof_r.get("player_hat_to_feet")
    if eff_val is None:
        eff_val = prof.get("player_hat_to_feet", top_val if top_val is not None else 62.0)
    print()
    print("2) player_hat_to_feet 取值链路")
    print(f"   顶层 config.player_hat_to_feet = {top_val}")
    print(f"   profile[{prof_name}].player_hat_to_feet = {prof.get('player_hat_to_feet')}")
    print(f"   目录 profile.json.player_hat_to_feet = {prof_r.get('player_hat_to_feet')}")
    print(f"   → 运行时实际生效 = {eff_val}（目录 profile.json / config 覆盖顶层，见 run_grind.py）")
    report["hat_to_feet"] = {"top_level": top_val, "profile": prof.get("player_hat_to_feet"),
                             "effective": eff_val}

    # ---------------- 3. PlayerLocator 合成帧干跑 ----------------
    from src.vision.player_locator import PlayerLocator

    size = tuple(cfg.get("client_size") or (1366, 768))
    regions = cfg.get("recognition_exclusion_regions") or []
    loc = PlayerLocator(tpl_dir, hat_to_feet=float(eff_val), exclusion_regions=regions,
                        nametag_masked=bool(cfg.get("player_nametag_masked", True)),
                        nametag_masked_thr=float(cfg.get("player_nametag_masked_thr", 0.6)))
    print()
    print("3) PlayerLocator 干跑")
    print(f"   available={loc.available} nametag={loc.nametag_size} hats={[h[0] for h in loc.hats]} "
          f"文字掩码={'已建' if loc._nt else '未建'} 屏蔽矩形(player)={loc.exclusion_regions}")

    if args.frame and os.path.isfile(args.frame):
        frame = cv2.imdecode(np.fromfile(args.frame, np.uint8), cv2.IMREAD_COLOR)
        src = f"实机帧 {args.frame}"
    else:
        nt = tpls.get("player_nametag.png")
        hat = tpls.get("hat_left.png")
        anchor = (int(size[0] * 0.42), int(size[1] * 0.40))
        frame = synthetic_frame(size, nt, hat, anchor, int(float(eff_val)))
        src = f"合成帧 {size[0]}x{size[1]}（铭牌中心 {anchor}）"
    print(f"   输入: {src}")

    t0 = time.perf_counter()
    res = loc.find(frame, prev=None)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"   find() → matched={res.matched} anchor={res.anchor} score={res.score:.3f} "
          f"source={res.source} facing={res.facing or '-'} peaks={res.peaks} {ms:.1f}ms")
    report["locator"] = {"matched": bool(res.matched), "anchor": res.anchor,
                         "score": round(float(res.score), 3), "source": res.source,
                         "facing": res.facing, "ms": round(ms, 2), "input": src}
    if not res.matched:
        print("   [失败] 合成帧上未命中铭牌 —— 模板或匹配阈值有问题")
        ok = False
    elif not args.frame:
        exp_x, exp_y = anchor
        dx = abs(int(res.anchor[0]) - exp_x)
        dy = abs(int(res.anchor[1]) - exp_y)
        print(f"   锚点偏差: dx={dx} dy={dy}（应 ≤2px；锚点 = 铭牌中心 x / 铭牌顶边 y）")
        report["locator"]["anchor_err"] = [dx, dy]
        if dx > 2 or dy > 2:
            ok = False

    # ---------------- 4. 屏蔽区生效验证 ----------------
    # 注意：`_reject` 有两条来源 —— ① 代码里硬编码的 HUD 禁区（左上 x<=260&y<=215、
    # 底部 y>=0.86h）；② config 的 recognition_exclusion_regions 里 player=True 的矩形。
    # 小地图区被 ① 覆盖，所以「小地图里的假铭牌被拒」并不能证明 ② 生效；
    # 这里特意用 `ad_banner_and_quest`（x 在屏幕右侧）验证 ②，再用 `skill_grid`
    # （player=False）做反向对照，证明配置里标记 player=false 的区域不会被误挡。
    print()
    print("4) 屏蔽区（recognition_exclusion_regions）验证")

    def _probe(label: str, rect: dict, expect_matched: bool) -> None:
        nonlocal ok
        nt = tpls.get("player_nametag.png")
        ax = int(rect["x"] + rect["w"] / 2)
        ay = int(rect["y"] + rect["h"] / 2 - (nt.shape[0] // 2 if nt is not None else 0))
        test_frame = synthetic_frame(size, nt, None, (ax, ay), 0)
        r = loc.find(test_frame, prev=None)
        hud = loc._hud_reject(ax, ay, test_frame.shape)
        cfg_rej = (not hud) and loc._reject(ax, ay, test_frame.shape)
        why = "硬编码 HUD 禁区" if hud else ("config 屏蔽区" if cfg_rej else "无拦截")
        print(f"   贴到 {label} 中心({ax},{ay}) → matched={r.matched} anchor={r.anchor} "
              f"source={r.source}｜拒绝来源={why}")
        report.setdefault("exclusion", []).append(
            {"label": label, "rect": rect, "anchor": [ax, ay],
             "matched": bool(r.matched), "hud_reject": bool(hud), "config_reject": bool(cfg_rej),
             "expect_matched": expect_matched})
        if bool(r.matched) != expect_matched:
            print(f"   [失败] 期望 matched={expect_matched}，实际 {r.matched}")
            ok = False

    for r in regions:
        if r.get("label") == "ad_banner_and_quest":
            _probe("ad_banner_and_quest（player=True）", r, expect_matched=False)
        elif r.get("label") == "skill_grid":
            _probe("skill_grid（player=False）", r, expect_matched=True)
    mm = next((x for x in regions if x.get("label") == "minimap_panel"), None)
    if mm is not None:
        ax, ay = int(mm["x"] + mm["w"] / 2), int(mm["y"] + mm["h"] / 2)
        hud = loc._hud_reject(ax, ay, (size[1], size[0]))
        print(f"   小地图区中心({ax},{ay}) → 硬编码 HUD 禁区={hud}"
              f"（config 里该区 player=false，所以拦截来自硬编码规则，不是配置）")

    # ---------------- 5. YoloDetector 加载与推理 ----------------
    print()
    print("5) YoloDetector 干跑")
    from src.vision.yolo_detector import YoloDetector

    if not model_path:
        print("   [跳过] 该角色没有 best.onnx（C-279：人物模型只认 assets/players/<角色名>/）")
    else:
        try:
            det = YoloDetector(
                model_path, meta_path=meta_path,
                imgsz=int(cfg.get("player_infer_imgsz") or 0) or None,
                conf=float(cfg.get("player_yolo_confidence", 0.5)),
                device=str(cfg.get("compute_device") or "auto"),
                exclusion_regions=regions,
                player_class_names=want_names,
                player_conf=float(cfg.get("player_yolo_confidence", 0.5)),
                regions_base_size=size,
            )
        except Exception as exc:                  # noqa: BLE001
            print(f"   [失败] 模型加载失败：{exc}")
            return 3
        print(f"   provider={det.provider} imgsz={det.imgsz}"
              + (f"（配置值被钳到 {det.imgsz_clamped}）" if det.imgsz_clamped else ""))
        print(f"   has_player_class={det.has_player_class} "
              f"player_ids={sorted(getattr(det, 'player_ids', []))}")
        ms_list = []
        for _ in range(3):
            t0 = time.perf_counter()
            mons, players = det.detect_split(frame)
            ms_list.append((time.perf_counter() - t0) * 1000.0)
        print(f"   detect_split(): monsters={len(mons)} players={len(players)} "
              f"耗时 {min(ms_list):.1f}/{np.median(ms_list):.1f} ms（min/median，空画面）")
        report["yolo"] = {"provider": det.provider, "imgsz": int(det.imgsz),
                          "has_player_class": bool(det.has_player_class),
                          "ms_min": round(min(ms_list), 2), "ms_med": round(float(np.median(ms_list)), 2)}
        if not det.has_player_class:
            print("   [警告] 模型里没有 player 类 → fusion/yolo 模式会退化为 opencv（铭牌链路）")

    # ---------------- 6. 结论 ----------------
    print()
    print("=" * 68)
    print("结论:", "全部通过" if ok else "有失败项（见上）")
    print("说明: 合成帧只验证「资源加载 + 匹配/屏蔽逻辑」；真机精度（hat_to_feet、屏蔽区边界、"
          "血蓝条 ROI）必须用实机截图复核。")
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)
        print(f"结果写入 {args.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
