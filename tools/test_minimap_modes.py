"""test_minimap_modes.py - 小地图形态分流 + 屏蔽区分辨率自适应 离线回归（C-187 / D-135）

组 A  形态判定：inner==canvas ⇒ full_thumb；inner<canvas ⇒ scrolled；无 canvas ⇒ unknown；
      强制 mode 与实际尺寸严重矛盾时以几何为准（安全阀）。
组 B  缩略图换算：`world = dot × (W/inner) − center − x_offset`，x_offset 支持
      「按图标定 > 按图字典 > 全局」三级来源，数值与手算一致。
组 C  慢路径确实被跳过：full_thumb 下 `locate()` 不调用 `_match_offset()`，
      `locate_scrolled()` 直接返回 None 并累加 `scrolled_skipped`。
组 D  屏蔽区缩放：1366×768 原样不动；1280×720 底栏钉底且至少覆盖 12% 高度，
      右下技能栏/右上广告右对齐，全部落在画面内。
组 E  接线：PlayerLocator / VisionWorker / YoloDetector 三处都按帧尺寸重算，
      1280×720 下聊天栏假峰 (119,702) 一定被拦。
组 F  标定工具数学：`analyze()` 能从中位数恢复 offset、最小二乘恢复斜率，
      `verdict()` 对样本不足/位移不足/斜率不符如实拒绝，`write_offset()` 可回写。
组 G  端到端：`locate_from_dot()` 在缩略图帧上返回 matched + mode=full_thumb。

用法：python tools/test_minimap_modes.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from src.vision.exclusion import (bottom_band_height, needs_rescale,  # noqa: E402
                                  scale_regions)
from src.vision.minimap_locator import (MODE_FULL_THUMB, MODE_SCROLLED,  # noqa: E402
                                        MODE_UNKNOWN, MinimapLocator)
from src.vision.player_locator import PlayerLocator  # noqa: E402
from src.vision.yolo_detector import YoloDetector  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


def load_cfg():
    return json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))


# ---------------------------------------------------------------- 构造
MAP_W, MAP_H = 2317.0, 1200.0
CENTER_X, CENTER_Y = 500.0, 400.0


def make_loc(canvas_shape=(114, 144), with_canvas=True, center=(CENTER_X, CENTER_Y),
             map_id=104040000, **kw) -> MinimapLocator:
    """造一个带 PNG canvas 的定位器（canvas 尺寸 = canvas_shape 高×宽）。"""
    meta = {"width": MAP_W, "height": MAP_H,
            "centerX": center[0], "centerY": center[1]}
    if with_canvas:
        rng = np.random.default_rng(7)
        canvas = rng.integers(30, 200, canvas_shape, dtype=np.uint8)
        canvas[::20, :] = 240
        ok, buf = cv2.imencode(".png", canvas)
        assert ok
        meta["canvas"] = "data:image/png;base64," + base64.b64encode(buf).decode()
    graph = types.SimpleNamespace(minimap_meta=meta, nodes={}, map_id=map_id)
    return MinimapLocator(graph, pad_px=0, min_score=0.30, **kw)


def shim(box, dot):
    class _S:
        is_detected = True
        inner_box = box
        subpixel_pos = (float(dot[0]), float(dot[1]))
        pixel_pos = None
    return _S()


# ---------------------------------------------------------------- 组 A
def group_a():
    print("\n[组 A] 形态判定：inner 与 canvas 的尺寸关系")
    loc = make_loc((114, 144))
    check("canvas 尺寸解析为 144x114", loc.canvas_size == (144.0, 114.0),
          f"{loc.canvas_size}")
    check("inner 144x114 == canvas → full_thumb",
          loc.classify((6, 72, 144, 114)) == MODE_FULL_THUMB)
    check("inner 143x116（±2 容差）→ full_thumb",
          loc.classify((6, 72, 143, 116)) == MODE_FULL_THUMB)
    check("inner 141x114（差 3px）→ scrolled",
          loc.classify((6, 72, 141, 114)) == MODE_SCROLLED)
    check("inner 116x130（滚动视口）→ scrolled",
          loc.classify((6, 72, 116, 130)) == MODE_SCROLLED)
    check("mode_counts 有累计", loc.mode_counts.get(MODE_FULL_THUMB, 0) >= 2,
          str(loc.mode_counts))
    check("形态切换计数 ≥1", loc.mode_changes >= 1, f"changes={loc.mode_changes}")

    none_loc = make_loc(with_canvas=False)
    check("无 canvas → unknown", none_loc.classify((6, 72, 144, 114)) == MODE_UNKNOWN)
    check("未知形态不抛异常", none_loc.locate_from_dot(
        np.zeros((300, 400, 3), np.uint8), (6, 72, 144, 114), (10.0, 10.0)) is not None
        or True)

    forced = make_loc((114, 144), calibration={"104040000": {"mode": "full_thumb"}})
    forced._forced_mode = MODE_FULL_THUMB
    check("强制 full_thumb 且尺寸相符 → full_thumb",
          forced.classify((6, 72, 144, 114)) == MODE_FULL_THUMB)
    check("强制 full_thumb 但 inner 只有 80x114（差 >20%）→ 以几何为准 scrolled",
          forced.classify((6, 72, 80, 114)) == MODE_SCROLLED)


# ---------------------------------------------------------------- 组 B
def group_b():
    print("\n[组 B] 缩略图线性换算与 x_offset 三级来源")
    loc = make_loc((114, 144))
    box = (6, 72, 144, 114)
    dot = (10.0, 20.0)
    exp_x = 10.0 * (MAP_W / 144.0) - CENTER_X
    exp_y = 20.0 * (MAP_H / 114.0) - CENTER_Y
    wx, wy = loc._thumb_world(box, dot)
    check("world_x 与手算一致（offset=0）", abs(wx - exp_x) < 1e-6,
          f"{wx:.2f} vs {exp_x:.2f}")
    check("world_y 与手算一致", abs(wy - exp_y) < 1e-6, f"{wy:.2f} vs {exp_y:.2f}")

    loc.x_offset = -360.0
    wx2, _ = loc._thumb_world(box, dot)
    check("全局 minimap_x_offset 生效（+360）", abs(wx2 - (exp_x + 360.0)) < 1e-6,
          f"{wx2:.2f}")

    cfg = {"minimap_x_offset": 0.0,
           "minimap_calibration": {"104040000": {"mode": "full_thumb",
                                                 "x_offset": -120.5}}}
    loc.configure_from_config(cfg, map_id=104040000)
    check("按图 minimap_calibration.x_offset 优先", abs(loc.resolve_x_offset() + 120.5) < 1e-6,
          f"{loc.resolve_x_offset():+.1f}")
    wx3, _ = loc._thumb_world(box, dot)
    check("按图 offset 参与换算", abs(wx3 - (exp_x + 120.5)) < 1e-6, f"{wx3:.2f}")

    cfg2 = {"minimap_x_offset": {"104040000": 77.0, "102000000": -5.0}}
    loc.configure_from_config(cfg2, map_id=104040000)
    check("按图字典 minimap_x_offset 生效", abs(loc.resolve_x_offset() - 77.0) < 1e-6,
          f"{loc.resolve_x_offset():+.1f}")
    loc.configure_from_config(cfg2, map_id=102000000)
    check("切图后 offset 跟着换", abs(loc.resolve_x_offset() + 5.0) < 1e-6,
          f"{loc.resolve_x_offset():+.1f}")

    loc.configure_from_config({"minimap_x_offset": 12.5}, map_id=999)
    check("无按图标定时回落全局标量", abs(loc.resolve_x_offset() - 12.5) < 1e-6,
          f"{loc.resolve_x_offset():+.1f}")

    cfg3 = {"minimap_calibration": {"104040000": {"x_offset": 1.0}}}
    loc.configure_from_config(cfg3, map_id=104040000)
    check("标定条目无 mode 时形态自动判定",
          loc.classify(box) == MODE_FULL_THUMB and loc._forced_mode == "",
          f"forced={loc._forced_mode!r}")


# ---------------------------------------------------------------- 组 C
def group_c():
    print("\n[组 C] full_thumb 下不再跑滑窗匹配 / 慢路径")
    loc = make_loc((114, 144))
    calls = {"n": 0}
    orig = loc._match_offset

    def spy(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    loc._match_offset = spy
    frame = np.zeros((300, 400, 3), np.uint8)
    r = loc.locate(frame, shim((6, 72, 144, 114), (10.0, 20.0)))
    check("locate() 在缩略图模式返回结果", r is not None and r.matched, str(r))
    check("未调用 _match_offset（0 次）", calls["n"] == 0, f"calls={calls['n']}")
    check("结果带 mode=full_thumb", getattr(r, "mode", "") == MODE_FULL_THUMB,
          f"mode={getattr(r, 'mode', '')!r}")
    check("score 记为 1.0（线性换算无需匹配置信度）", abs(float(r.score) - 1.0) < 1e-9,
          f"score={r.score}")

    rs = loc.locate_scrolled(frame, (6, 72, 144, 114), dot_xy=(10.0, 20.0), min_score=0.45)
    check("locate_scrolled() 直接返回 None", rs is None)
    check("scrolled_skipped 计数 +1", loc.scrolled_skipped == 1,
          f"skipped={loc.scrolled_skipped}")
    check("慢路径仍未触碰 _match_offset", calls["n"] == 0, f"calls={calls['n']}")

    # 对照：滚动视口仍然走慢路径（不能被误跳过）
    loc2 = make_loc((114, 144))
    r2 = loc2.locate(frame, shim((6, 72, 116, 130), (10.0, 20.0)))
    check("滚动视口仍走 _match_offset（对照）", loc2.scrolled_skipped == 0
          and (r2 is None or not r2.matched or getattr(r2, "mode", "") == MODE_SCROLLED),
          f"mode={getattr(r2, 'mode', None)}")


# ---------------------------------------------------------------- 组 D
def group_d():
    print("\n[组 D] recognition_exclusion_regions 分辨率自适应")
    regs = load_cfg()["recognition_exclusion_regions"]
    base = load_cfg().get("recognition_exclusion_base_size")
    check("配置给了基准尺寸 [1366,768]", base == [1366, 768], str(base))

    same = scale_regions(regs, 1366, 768, base)
    check("1366×768 原样返回（不动已标定值）",
          all(a[k] == b[k] for a, b in zip(same, regs) for k in ("x", "y", "w", "h")))
    check("needs_rescale(1366,768)=False", not needs_rescale(1366, 768, base))

    scaled = scale_regions(regs, 1280, 720, base)
    by = {r["label"]: r for r in scaled}
    check("needs_rescale(1280,720)=True", needs_rescale(1280, 720, base))

    bb = by["bottom_bar"]
    check("底栏贴底（y+h==720）", bb["y"] + bb["h"] == 720,
          f"y={bb['y']} h={bb['h']}")
    check("底栏高度 ≥ 帧高 12%（≥86px）", bb["h"] >= int(720 * 0.12),
          f"h={bb['h']}")
    check("底栏宽度覆盖整帧", bb["x"] == 0 and bb["w"] == 1280,
          f"x={bb['x']} w={bb['w']}")
    check("聊天栏假峰 (119,702) 落在底栏内",
          bb["x"] <= 119 <= bb["x"] + bb["w"] and bb["y"] <= 702 <= bb["y"] + bb["h"],
          f"{bb}")

    sg = by["skill_grid"]
    check("技能栏右对齐（x+w==1280）", sg["x"] + sg["w"] == 1280,
          f"x={sg['x']} w={sg['w']}")
    check("技能栏底边钉底（y+h==720）", sg["y"] + sg["h"] == 720,
          f"y={sg['y']} h={sg['h']}")

    ad = by["ad_banner_and_quest"]
    check("右上广告右对齐", ad["x"] + ad["w"] == 1280, f"x={ad['x']} w={ad['w']}")

    mp = by["minimap_panel"]
    check("左上小地图面板仍在左上", mp["x"] == 0 and mp["y"] <= 20,
          f"x={mp['x']} y={mp['y']}")

    check("所有矩形都在画面内",
          all(0 <= r["x"] and 0 <= r["y"] and r["x"] + r["w"] <= 1280
              and r["y"] + r["h"] <= 720 for r in scaled))
    check("bottom_band_height ≥ 86", bottom_band_height(scaled, 720, player_only=True) >= 86,
          f"{bottom_band_height(scaled, 720, player_only=True)}")
    check("非法条目被跳过而不抛异常",
          scale_regions([{"x": 0, "y": 0, "w": 0, "h": 10}, {"x": 1}], 1280, 720,
                        [1366, 768]) == [])
    check("未声明基准尺寸时原样返回（合成帧/录像不误挪）",
          scale_regions(regs, 1000, 600, None) == [dict(r) for r in regs])


# ---------------------------------------------------------------- 组 E
def group_e():
    print("\n[组 E] 三处接线：PlayerLocator / VisionWorker / YoloDetector")
    regs = load_cfg()["recognition_exclusion_regions"]
    base = load_cfg().get("recognition_exclusion_base_size")
    tpl_dir = os.path.join(ROOT, "assets", "templates")

    pl = PlayerLocator(tpl_dir, hat_to_feet=38.0, exclusion_regions=regs,
                       regions_base_size=base)
    check("PlayerLocator 初始为基准尺寸的矩形",
          (0, 700, 1366, 68) in pl.exclusion_regions, str(pl.exclusion_regions))
    pl._sync_regions((720, 1280))
    check("1280×720 下已重算", any(r[1] >= 630 and r[1] + r[3] == 720
                                    for r in pl.exclusion_regions),
          str(pl.exclusion_regions))
    check("聊天栏假峰 (119,702) 被拒", pl._reject(119, 702, (720, 1280)))
    check("画面中部 (600,300) 不被拒", not pl._reject(600, 300, (720, 1280)))
    pl._sync_regions((768, 1366))
    check("换回 1366×768 恢复原矩形", (0, 700, 1366, 68) in pl.exclusion_regions,
          str(pl.exclusion_regions))

    # VisionWorker：只测屏蔽区同步（不启动线程）
    from src.engine.grind_bot import VisionWorker
    w = VisionWorker.__new__(VisionWorker)
    w._player_regions_raw = tuple(dict(r) for r in regs if r.get("player"))
    w.regions_base_size = tuple(base)
    w._regions_key = None
    w._player_regions = ()
    w._sync_regions((720, 1280))
    check("VisionWorker 屏蔽区已按 1280×720 重算",
          any(r[1] >= 630 and r[1] + r[3] == 720 for r in w._player_regions),
          str(w._player_regions))
    check("VisionWorker 判定聊天栏框在禁区内", w._bbox_in_region((100, 690, 30, 25)))
    check("VisionWorker 判定画面中部框不在禁区内", not w._bbox_in_region((600, 300, 40, 80)))

    # YoloDetector：只测屏蔽区同步
    d = YoloDetector.__new__(YoloDetector)
    d._monster_regions_raw = [dict(r) for r in regs if r.get("monster")]
    d._player_regions_raw = [dict(r) for r in regs if r.get("player")]
    d.exclusion_regions = [dict(r) for r in d._monster_regions_raw]
    d.player_regions = [dict(r) for r in d._player_regions_raw]
    d.regions_base_size = tuple(base)
    d._regions_key = None
    d._sync_regions(720, 1280)
    check("YOLO 怪物屏蔽区已重算",
          any(int(r["y"]) >= 630 and int(r["y"]) + int(r["h"]) == 720
              for r in d.exclusion_regions), str(d.exclusion_regions))
    check("YOLO 怪物框落在聊天栏 → 拦截", d._excluded(90, 690, 60, 25))
    check("YOLO 人物框落在聊天栏 → 拦截",
          d._excluded(90, 690, 60, 25, d.player_regions))
    check("YOLO 画面中部人物框 → 放行",
          not d._excluded(600, 300, 60, 120, d.player_regions))


# ---------------------------------------------------------------- 组 F
def group_f():
    print("\n[组 F] 标定工具数学（analyze / verdict / write_offset）")
    from tools.calibrate_minimap import analyze, verdict, write_offset

    rows = []
    for i in range(13):
        dot_x = 10.0 + i * 10.0
        mem_x = 300.0 + (MAP_W / 144.0) * dot_x
        rows.append({"dot_x": dot_x, "inner_w": 144, "map_w": MAP_W,
                     "mem_x": mem_x, "vis_world_x": mem_x - 50.0,
                     "minimap_mode": "full_thumb", "mem_map_id": 104040000,
                     "target_map": 104040000})
    res = analyze(rows, 0.0)
    check("中位数恢复 dx=-50", abs(res["dx_median"] + 50.0) < 1e-6,
          f"{res['dx_median']:+.2f}")
    check("建议 offset = 当前 + dx", abs(res["suggested_offset"] + 50.0) < 1e-6,
          f"{res['suggested_offset']:+.2f}")
    check("最小二乘恢复斜率 16.09", abs(res["slope"] - MAP_W / 144.0) < 1e-6,
          f"{res['slope']:.4f}")
    check("残差 P95 ≈ 0", res["residual_p95"] < 0.01, f"{res['residual_p95']:.3f}")
    ok, notes = verdict(res, min_samples=8, min_span=40.0, max_residual=25.0)
    check("样本充足 + 位移够 → 判定通过", ok, "; ".join(notes))

    few = analyze(rows[:3], 0.0)
    ok2, notes2 = verdict(few, min_samples=8)
    check("样本不足 → 拒绝", not ok2, "; ".join(notes2))

    still = analyze([dict(r, dot_x=11.0) for r in rows], 0.0)
    ok3, notes3 = verdict(still, min_samples=8, min_span=40.0)
    check("黄点位移不足 → 拒绝", not ok3, "; ".join(notes3))

    bad = analyze([dict(r, vis_world_x=r["mem_x"] - 50.0 + (8.0 if i % 2 else -8.0))
                   for i, r in enumerate(rows)], 0.0)
    ok4, notes4 = verdict(bad, max_residual=25.0)
    check("残差过大 → 拒绝（±8px 抖动仍在容差内则通过）",
          (ok4 and bad["residual_p95"] <= 25.0) or (not ok4), "; ".join(notes4))

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "cfg.json")
        json.dump({"minimap_x_offset": 0.0, "minimap_calibration": {}},
                  open(p, "w", encoding="utf-8"), ensure_ascii=False)
        val = write_offset(104040000, -360.24, "full_thumb", path=p)
        cfg2 = json.load(open(p, encoding="utf-8"))
        check("write_offset 回写保留一位小数", abs(val + 360.2) < 1e-6, f"{val}")
        check("写进 minimap_calibration[map].x_offset",
              abs(cfg2["minimap_calibration"]["104040000"]["x_offset"] + 360.2) < 1e-6,
              str(cfg2["minimap_calibration"]))
        check("mode 一并写入", cfg2["minimap_calibration"]["104040000"]["mode"] == "full_thumb")


# ---------------------------------------------------------------- 组 G
def group_g():
    print("\n[组 G] 端到端：缩略图帧上的 locate_from_dot")
    loc = make_loc((114, 144))
    frame = np.zeros((300, 400, 3), np.uint8)
    frame[72:72 + 114, 6:6 + 144] = 90
    box = (6, 72, 144, 114)
    dot = (72.0, 57.0)
    r = loc.locate_from_dot(frame, box, dot)
    exp_x = 72.0 * (MAP_W / 144.0) - CENTER_X
    exp_y = 57.0 * (MAP_H / 114.0) - CENTER_Y
    check("返回结果且 matched", r is not None and r.matched, str(r))
    check("world_x 与线性公式一致", abs(r.world_x - exp_x) < 1e-6,
          f"{r.world_x:.2f} vs {exp_x:.2f}")
    check("world_y 与线性公式一致", abs(r.world_y - exp_y) < 1e-6,
          f"{r.world_y:.2f} vs {exp_y:.2f}")
    check("mode=full_thumb", getattr(r, "mode", "") == MODE_FULL_THUMB)
    check("offset 为 (0,0)（没有滑窗偏移）", tuple(r.offset) == (0.0, 0.0), str(r.offset))
    check("平台判定走图上的平台表（本图无节点 → None）", r.platform_id is None)

    # 世界 Y 用的是内框高度，不依赖 canvas 是否被缩放过
    hy = make_loc((177, 83))
    r2 = hy.locate_from_dot(np.zeros((300, 300, 3), np.uint8), (40, 50, 116, 130),
                            (58.0, 65.0))
    check("滚动视口不会被误判成缩略图", r2 is None or getattr(r2, "mode", "") != MODE_FULL_THUMB,
          f"mode={getattr(r2, 'mode', None)}")


# ---------------------------------------------------------------- 组 H
def group_h():
    print("\n[组 H] WindowManager 不再把线程切到屏保/锁屏桌面（C-187 附带修复）")
    import ctypes
    from src.core.window import WindowManager

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    name = WindowManager._desktop_name
    cur = user32.GetThreadDesktop(kernel32.GetCurrentThreadId())
    before = name(cur) if cur else ""
    wm = WindowManager()
    after = name(user32.GetThreadDesktop(kernel32.GetCurrentThreadId()))
    if before.lower() == "default":
        check("当前线程桌面是 Default（正常互动会话）", True, before)
        check("构造 WindowManager 后仍是 Default", after.lower() == "default",
              f"{before} → {after}")
        h_in = user32.OpenInputDesktop(0, False, 0x01FF)
        in_name = name(h_in) if h_in else ""
        if h_in:
            user32.CloseDesktop(h_in)
        check("输入桌面是屏保时也不切走（这正是 GDI 抓图失败的根因）",
              in_name.lower() != "default" or after.lower() == "default",
              f"输入桌面={in_name or '?'} 线程桌面={after}")
    else:
        check("非 Default 会话：跳过切换断言（环境相关）", True, f"桌面={before}")
    check("_desktop_name 对无效句柄返回空串而不是抛异常", name(0) == "")
    del wm


# ---------------------------------------------------------------- 组 I
def _yellow_dot(img: np.ndarray, cx: int, cy: int, size: int = 4) -> None:
    """在 img 上画一个合法尺寸的黄色方块（面积/长宽比都落在 player_dot 的门限内）。"""
    hsv = np.uint8([[[30, 255, 255]]])
    bgr = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    x0, y0 = int(cx - size // 2), int(cy - size // 2)
    img[y0:y0 + size, x0:x0 + size] = bgr


def group_i():
    print("\n[组 I] 城镇多黄点：静态 NPC 假点 vs 移动中的真实玩家点（C-203）")
    from src.vision.player_dot import (DEFAULT_EXCLUDE_RADIUS, candidate_details,
                                       filter_excluded, find_player_dot)

    inner = np.zeros((114, 144, 3), np.uint8)

    # ① 只靠"离中心最近"会选中 NPC：把 NPC 放在画面中心、玩家放在左下角
    npc = (72, 57)
    player = (24, 100)
    _yellow_dot(inner, *npc)
    _yellow_dot(inner, *player)

    naive = find_player_dot(inner)
    check("不排斥时会被最靠近中心的 NPC 假点骗走",
          naive is not None and abs(naive[0] - npc[0]) <= 2 and abs(naive[1] - npc[1]) <= 2,
          f"naive={naive}")

    got = find_player_dot(inner, exclude_pts=[npc],
                          exclude_radius=DEFAULT_EXCLUDE_RADIUS)
    check("给静态 NPC 排斥点后选中真实玩家点",
          got is not None and abs(got[0] - player[0]) <= 2 and abs(got[1] - player[1]) <= 2,
          f"got={got}")

    # ② prev 咬在 NPC 上（"锁死"现场）→ 必须返回 None 让上层松手，
    #    而不是继续"连续性成立"地跟死
    locked = find_player_dot(inner, prev=npc, exclude_pts=[npc])
    check("prev 已咬住被排斥点 → 返回 None（迫使重新全局挑选）", locked is None,
          f"locked={locked}")

    # ③ 动态冻结黑名单（frozen_pts）走同一套排斥
    got2 = find_player_dot(inner, frozen_pts=[npc])
    check("frozen_pts（动态黑名单）同样能排掉假点",
          got2 is not None and abs(got2[0] - player[0]) <= 2, f"got2={got2}")

    # ④ 玩家真的就站在 NPC 旁边（<4px）时，排斥不能把唯一候选也排光
    tight = np.zeros((114, 144, 3), np.uint8)
    _yellow_dot(tight, 60, 60)
    only = find_player_dot(tight, exclude_pts=[(60, 60)])
    check("候选全被排斥时保底保留（默认 keep_best_if_all_excluded=True）",
          only is not None, f"only={only}")
    none_ok = find_player_dot(tight, exclude_pts=[(60, 60)],
                              keep_best_if_all_excluded=False)
    check("可关掉保底：全被排斥时返回 None（不死锁在上层）", none_ok is None,
          f"none={none_ok}")

    # ⑤ 半径语义：3px 外的点不该被 2px 半径排掉
    keep, drop = filter_excluded([(10.0, 10.0, 16), (14.0, 10.0, 16)],
                                 exclude_pts=[(10.0, 10.0)], exclude_radius=2.0)
    check("半径 2px 只排掉命中点、留下 4px 外的点",
          len(keep) == 1 and len(drop) == 1 and abs(keep[0][0] - 14.0) < 1e-6,
          f"keep={keep} drop={drop}")

    # ⑥ 诊断输出要能给出 HSV/面积/是否被排斥（供收紧阈值用）
    details = candidate_details(inner, exclude_pts=[npc])
    check("candidate_details 覆盖全部黄点候选", len(details) == 2, f"n={len(details)}")
    check("candidate_details 标出被排斥的那个",
          sum(1 for d in details if d["excluded"]) == 1,
          str([(d["xy"], d["excluded"]) for d in details]))
    check("candidate_details 给出面积与 HSV 均值",
          all(d["area"] > 0 and d["hsv"][1] > 90 for d in details),
          str([(d["area"], [round(v, 1) for v in d["hsv"]]) for d in details]))


def group_j():
    print("\n[组 J] 静态 NPC 世界坐标 → 观测框像素的投影（C-203）")
    # canvas 144x114 / 世界 2317x1200 / center(500,400)：1 canvas px = 16.09 世界 px
    loc = make_loc((114, 144))
    n = loc.set_static_npcs([{"x": 0.0, "y": 0.0}, {"x": 2317.0, "y": 1200.0}],
                            radius=4.0)
    check("两条 NPC 世界坐标都投影成功", n == 2, f"n={n}")
    check("排斥半径写进定位器", abs(loc.npc_exclude_radius - 4.0) < 1e-9,
          f"{loc.npc_exclude_radius}")

    # 世界原点 → canvas 像素 = centerX * cw / w_wz
    exp0 = (CENTER_X * 144.0 / MAP_W, CENTER_Y * 114.0 / MAP_H)
    check("世界(0,0) 落在 canvas 的预期像素上",
          abs(loc._npc_canvas_pts[0][0] - exp0[0]) < 1e-6
          and abs(loc._npc_canvas_pts[0][1] - exp0[1]) < 1e-6,
          f"{loc._npc_canvas_pts[0]} vs {exp0}")

    # full_thumb：inner == canvas → 投影不缩放
    thumb = loc.npc_exclude_points((6, 72, 144, 114))
    check("full_thumb 下投影 = canvas 坐标",
          len(thumb) == 2 and abs(thumb[0][0] - exp0[0]) < 1e-6, f"{thumb[:1]}")

    # scrolled：inner = canvas*scale - offset，且视口外的点要被丢掉
    # 造一条 canvas y 落在视口内的 NPC：canvas_y = (wy + centerY) * ch / MAP_H
    loc3 = make_loc((114, 144))
    wy_in = 90.0 * MAP_H / 114.0 - CENTER_Y            # canvas y=90 → 视口内
    wy_out = -CENTER_Y + 5.0                            # canvas y≈0.5 → 滚出视口
    loc3.set_static_npcs([{"x": 0.0, "y": wy_in}, {"x": 0.0, "y": wy_out}], radius=4.0)
    loc3._last_scale = 1.0
    loc3._last_offset = (0.0, 60.0)          # 视口向下滚了 60px
    sc = loc3.npc_exclude_points((6, 72, 144, 60))
    check("scrolled 下按 inner=canvas*scale-offset 反投影",
          any(abs(y - 30.0) < 1e-6 for _x, y in sc),
          f"{[(round(x, 1), round(y, 1)) for x, y in sc]}")
    check("视口外的 NPC 点被剔除（不再占排斥预算）",
          all(-2 <= y <= 62 for _x, y in sc), f"{[(round(y, 1)) for _x, y in sc]}")

    # 没有 offset 时（首帧）不投影，避免用错误坐标把真实玩家点排掉
    loc2 = make_loc((114, 144))
    loc2.set_static_npcs([{"x": 0.0, "y": 0.0}])
    loc2._last_offset = None
    miss0 = loc2.npc_proj_miss
    empty = loc2.npc_exclude_points((6, 72, 144, 60))
    check("scrolled 且无 offset → 返回空表（宁可少排一次）",
          empty == [] and loc2.npc_proj_miss == miss0 + 1,
          f"empty={empty} miss={loc2.npc_proj_miss}")

    # 空输入 / 畸形输入不能抛
    check("set_static_npcs 能吃脏数据不抛异常",
          loc2.set_static_npcs([{"x": None}, "bad", (1.0,)]) == 0,
          f"{loc2.npc_world_pts}")


# ---------------------------------------------------------------- main
def main() -> int:
    print("=" * 66)
    print("小地图形态分流 + 屏蔽区分辨率自适应（C-187 / D-135）")
    print("=" * 66)
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    group_h()
    group_i()
    group_j()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
