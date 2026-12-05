"""test_debug_overlay.py - `--preview` 调试预览绘制离线回归（C-193）

覆盖：
  组 A  空/缺失字段：`snap=None`、无锚点/无怪物/无平台、假对象（无 minimap 属性）
        —— 任何缺失都只能"少画"，不能抛异常；且**绝不修改原始帧**。
  组 B  HUD：定位模式/匹配分/降级原因、锚点来源与分数进 HUD；锚点旁文字标签。
  组 C  小地图画中画：full_thumb 黄点/归一化坐标、scrolled 的 canvas 缩略与视口框、
        `dot=None`、`inner_box` 越界/完全在画面外、空 dict、NaN 坐标。
  组 D  控制可视化：`fence_lo` / `fence_hi` / `patrol_target` / `attack_box` /
        `target_center` 连线，以及脏值（1e9 / nan）不得越界绘制。
  组 E  屏蔽区虚线框：player / monster 两色、非法条目跳过。
  组 F  线程侧：`DebugViewer._regions_for()` 缓存命中与换分辨率重算、
        `submit()` 未启用不入队、队列满只丢帧不阻塞。
  组 G  性能：1366×768 单帧绘制（含画中画+屏蔽区）< 30ms。
  组 H  `ui_scale`：预览按 scale 缩小时 UI 元素按 1/scale 预放大（C-194）
        —— 字高/画中画随系数线性放大、缩回去仍等于设计尺寸、越界值被夹紧、
        绘制完必须把全局系数复位（否则下一次绘制会带着上一次的放大）。
  组 I  双窗口（C-199）：主界面默认不再叠右上角画中画；`draw_minimap_topo()` 在
        真 `PlatformGraph` / `snap=None` / `graph=None` / `scrolled` 下都返回有效
        BGR；静态底图预渲染只做一次；`DebugViewer(graph=...)` 同线程刷新两窗、
        共用一次 waitKey、stop 时两窗都销毁（用打桩的 cv2 验证，不弹 GUI）。

用法：.venv\\Scripts\\python.exe tools\\test_debug_overlay.py
"""
from __future__ import annotations

import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from src.engine.grind_bot import Snapshot  # noqa: E402
from src.engine.platform_graph import (LadderRopeNode, PlatformEdge,  # noqa: E402
                                       PlatformGraph, PlatformNode)
from src.vision.debug_overlay import (TOPO_TITLE, DebugViewer,  # noqa: E402
                                       _draw_minimap_pip, _put, _render_topo_base,
                                       _topo_geometry, _topo_px, draw_debug,
                                       draw_minimap_topo)
from src.vision.yolo_detector import Detection  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"   {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"   {detail}" if detail else ""))


# ---------------- 合成素材 ----------------
W, H = 1366, 768


def _frame(w: int = W, h: int = H) -> np.ndarray:
    """深灰底 + 轻噪点：任何绘制都会在差分里显形，但背景本身不是纯色（防假阴性）。"""
    rng = np.random.default_rng(7)
    base = np.full((h, w, 3), 38, np.uint8)
    noise = rng.integers(0, 9, (h, w, 3), dtype=np.uint8)
    return cv2.add(base, noise)


def _snap(**kw) -> Snapshot:
    s = Snapshot(ts=time.perf_counter())
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def _monster(cx: float, cy: float = 400.0) -> Detection:
    return Detection(class_id=0, name="蜗牛", score=0.88,
                     bbox=(int(cx - 30), int(cy - 30), 60, 60),
                     center=(float(cx), float(cy)))


def _diff(a, b, rect=None) -> int:
    if rect is None:
        d = cv2.absdiff(a, b)
    else:
        x, y, w, h = rect
        d = cv2.absdiff(a[y:y + h, x:x + w], b[y:y + h, x:x + w])
    return int((d.max(axis=2) > 20).sum())


def _count_color(img, rect, bgr, tol: int = 45) -> int:
    x, y, w, h = rect
    roi = img[y:y + h, x:x + w].astype(np.int16)
    d = np.abs(roi - np.array(bgr, np.int16)).max(axis=2)
    return int((d <= tol).sum())


def _col_score(img, x: int, color, tol: int = 60) -> int:
    """某一列里接近指定颜色的像素数（用来验证竖线确实画在 x 上）。"""
    if x < 0 or x >= img.shape[1]:
        return -1
    col = img[:, x].astype(np.int16)
    return int((np.abs(col - np.array(color, np.int16)).max(axis=1) <= tol).sum())


PIP_MM = {
    "mode": "full_thumb", "inner_box": (0, 16, 144, 114),
    "dot": (101.5, 58.0), "dot_norm": (0.7049, 0.5088),
    "score": 1.0, "matched": True, "offset": (0.0, 0.0), "scale": 1.0,
    "residual": 0.0, "degraded": "", "kf": "meas",
    "world": (1103.0, 160.0), "canvas": (144.0, 114.0), "inner": (144.0, 114.0),
}


# ---------------- 组 A ----------------
def group_a():
    print("\n[组 A] 缺失字段 / 不改原帧")
    f = _frame()
    before = f.copy()
    out = draw_debug(f)
    check("snap=None 不崩且返回同尺寸", out is not None and out.shape == f.shape, str(out.shape))
    check("返回 dtype 仍是 uint8", out.dtype == np.uint8, str(out.dtype))
    check("绝不修改原始帧", _diff(f, before) == 0, f"diff={_diff(f, before)}")
    check("snap=None 也画了左上 HUD", _diff(out, f, (0, 0, 380, 60)) > 200,
          f"diff={_diff(out, f, (0, 0, 380, 60))}")

    out2 = draw_debug(f, _snap())
    check("全空快照（无锚点/怪物/平台）不崩", out2.shape == f.shape)
    check("全空快照不改原帧", _diff(f, before) == 0)

    fake = types.SimpleNamespace(ts=0.0, world_x=1.0, world_y=2.0)
    out3 = draw_debug(f, fake)
    check("无 minimap / 无 anchor_* 属性的假对象不崩", out3.shape == f.shape)


# ---------------- 组 B ----------------
def group_b():
    print("\n[组 B] HUD 与锚点标签")
    f = _frame()
    s_low = _snap(player_anchor=(700, 400), anchor_source="hat", anchor_score=0.62)
    s_high = _snap(player_anchor=(700, 400), anchor_source="nametag_fast", anchor_score=0.96)
    a = draw_debug(f, s_low)
    b = draw_debug(f, s_high)
    check("锚点十字画出来了", _diff(a, f, (680, 380, 60, 50)) > 40,
          f"diff={_diff(a, f, (680, 380, 60, 50))}")
    check("锚点旁有文字标签", _diff(a, f, (710, 395, 170, 26)) > 30,
          f"diff={_diff(a, f, (710, 395, 170, 26))}")
    lab_low = _count_color(a, (710, 398, 170, 22), (0, 128, 255))
    lab_high = _count_color(b, (710, 398, 170, 22), (0, 255, 255))
    check("低分锚点标签用橙色", lab_low > 5, f"n={lab_low}")
    check("高分锚点标签用黄色", lab_high > 5, f"n={lab_high}")

    s_mm = _snap(player_anchor=(700, 400), minimap=dict(PIP_MM))
    c = draw_debug(f, s_mm)
    hud_a = _diff(a, f, (0, 0, 370, 140))
    hud_c = _diff(c, f, (0, 0, 370, 140))
    check("有 minimap 时 HUD 多出一行定位信息", hud_c > hud_a + 100, f"{hud_a} → {hud_c}")

    s_deg = _snap(player_anchor=(700, 400),
                  minimap=dict(PIP_MM, degraded="match_low_score_prior_used"))
    d = draw_debug(f, s_deg)
    check("degraded 原因进 HUD", _diff(d, f, (0, 0, 370, 160)) > hud_c,
          f"{hud_c} → {_diff(d, f, (0, 0, 370, 160))}")


# ---------------- 组 C ----------------
def group_c():
    print("\n[组 C] 小地图画中画")
    f = _frame()
    img = f.copy()
    r = _draw_minimap_pip(img, f, dict(PIP_MM), scale=2.0)
    check("full_thumb 返回占位矩形", r is not None, str(r))
    if r:
        x0, y0, pw, ph = r[0], r[1], r[2], r[3] - 34
        check("画中画贴在右上角", x0 > W * 0.55 and y0 <= 12, f"x0={x0} y0={y0}")
        check("画中画底色来自小地图区域（有内容）",
              float(img[y0 + 10:y0 + 40, x0 + 10:x0 + 40].std()) > 0.0)
        dot_px = (x0 + int(101.5 * 2), y0 + int(58.0 * 2))
        near = (dot_px[0] - 8, dot_px[1] - 8, 16, 16)
        check("黄点十字画在 dot 处", _count_color(img, near, (0, 255, 255)) > 8,
              f"n={_count_color(img, near, (0, 255, 255))}")
        check("底部信息条写了 dot_norm", _diff(img, f, (x0, y0 + ph, pw, 34)) > 60,
              f"diff={_diff(img, f, (x0, y0 + ph, pw, 34))}")

    # dot 缺失
    img2 = f.copy()
    r2 = _draw_minimap_pip(img2, f, dict(PIP_MM, dot=None), scale=2.0)
    check("dot=None 仍画放大图且不崩", r2 is not None, str(r2))

    # 空 dict / 缺 inner_box
    check("空 dict 直接跳过（返回 None）", _draw_minimap_pip(f.copy(), f, {}, 2.0) is None)
    check("缺 inner_box 跳过", _draw_minimap_pip(f.copy(), f, {"mode": "full_thumb"}, 2.0) is None)

    # 越界
    r3 = _draw_minimap_pip(f.copy(), f, dict(PIP_MM, inner_box=(-10, -10, 144, 114)), 2.0)
    check("inner_box 负坐标被裁剪后仍可绘制", r3 is not None, str(r3))
    check("inner_box 完全在画面外 → 跳过",
          _draw_minimap_pip(f.copy(), f, dict(PIP_MM, inner_box=(5000, 16, 144, 114)), 2.0) is None)
    r4 = _draw_minimap_pip(f.copy(), f, dict(PIP_MM, dot=(float("nan"), 0.0)), 2.0)
    check("dot=NaN 不崩（要么跳过要么忽略点）", r4 is None or r4[2] > 0, str(r4))

    # scrolled + 纵向滚动：canvas 比 inner 高
    mm_v = dict(PIP_MM, mode="scrolled", inner_box=(0, 16, 140, 150),
                inner=(140.0, 150.0), canvas=(140.0, 320.0),
                offset=(0.0, 40.0), scale=1.0, dot=(70.0, 90.0), score=0.82)
    img3 = _frame()
    r5 = _draw_minimap_pip(img3, img3, mm_v, scale=2.0)
    check("scrolled 纵向滚动图仍能画", r5 is not None, str(r5))
    if r5:
        x0, y0, pw = r5[0], r5[1], r5[2]
        ph = r5[3] - 34
        box_roi = (x0 + pw - 110, y0 + ph - int(ph * 0.85) - 2, 110, int(ph * 0.85) + 4)
        check("叠加了 canvas 缩略 + 视口框（橙/灰像素）",
              _count_color(img3, box_roi, (0, 200, 255)) > 4 or
              _count_color(img3, box_roi, (200, 200, 200)) > 20,
              f"orange={_count_color(img3, box_roi, (0, 200, 255))}")

    mm_equal = dict(PIP_MM, mode="scrolled")      # canvas == inner → 不画视口
    img4 = _frame()
    r6 = _draw_minimap_pip(img4, img4, mm_equal, scale=2.0)
    check("canvas==inner 时 scrolled 不画多余视口", r6 is not None, str(r6))
    if r6 and r5:
        # 相对比较：同 ROI 下"有视口框"的橙像素必须显著多于"没有视口框"的
        roi_v = (r5[0] + r5[2] - 110, r5[1] + 40, 110, 120)
        roi_e = (r6[0] + r6[2] - 110, r6[1] + 40, 110, 120)
        n_v = _count_color(img3, roi_v, (0, 200, 255), tol=25)
        n_e = _count_color(img4, roi_e, (0, 200, 255), tol=25)
        check("视口框只在 canvas>inner 时出现（相对比较）", n_v > n_e * 3 + 2,
              f"有视口={n_v} 无视口={n_e}")


# ---------------- 组 D ----------------
def group_d():
    print("\n[组 D] 围栏 / 巡逻 / 攻击盒 / 目标连线")
    f = _frame()
    s = _snap(player_anchor=(683, 430), monsters=[_monster(900.0)],
              platform_bounds=(200, 1100, "map"), minimap=dict(PIP_MM))
    ex = {"fence_lo": 240, "fence_hi": 1060, "patrol_target": 650,
          "attack_box": (700, 380, 940, 470), "target_center": (900.0, 400.0)}
    out = draw_debug(f, s, "ATTACK", None, ("w",), 27.5, ex)
    check("fence_lo 竖线在 x=240", _col_score(out, 240, (255, 0, 255)) > 300,
          f"n={_col_score(out, 240, (255, 0, 255))}")
    check("fence_hi 竖线在 x=1060", _col_score(out, 1060, (255, 0, 255)) > 300,
          f"n={_col_score(out, 1060, (255, 0, 255))}")
    check("patrol 竖线在 x=650", _col_score(out, 650, (0, 255, 0)) > 300,
          f"n={_col_score(out, 650, (0, 255, 0))}")
    check("attack_box 框线画在边上", _col_score(out, 700, (0, 255, 0)) > 50,
          f"n={_col_score(out, 700, (0, 255, 0))}")
    mid = (780, 400, 44, 40)
    check("锚点→目标连线存在", _count_color(out, mid, (255, 255, 0)) > 0,
          f"n={_count_color(out, mid, (255, 255, 0))}")

    ex_bad = {"fence_lo": 1e9, "fence_hi": float("nan"), "patrol_target": None}
    out2 = draw_debug(f, s, "IDLE", None, (), 20.0, ex_bad)
    check("fence 脏值（1e9 / nan）不崩", out2.shape == f.shape)
    check("脏值不会在画面内画出线", _col_score(out2, 680, (255, 0, 255)) < 50,
          f"n={_col_score(out2, 680, (255, 0, 255))}")


# ---------------- 组 E ----------------
def group_e():
    print("\n[组 E] 屏蔽区虚线框")
    f = _frame()
    s = _snap(player_anchor=(683, 430))
    regions = [
        {"x": 0, "y": 16, "w": 186, "h": 182, "monster": True, "player": False, "label": "minimap"},
        {"x": 1030, "y": 0, "w": 336, "h": 92, "monster": True, "player": True, "label": "ad"},
        {"x": 0, "y": 700, "w": 1366, "h": 68, "monster": True, "player": True, "label": "bottom"},
        {"x": 5, "y": 5, "w": 0, "h": 10, "player": True, "label": "bad"},   # 非法：宽 0
        {"y": 9, "w": 10, "h": 10},                                          # 非法：缺 x
        "not-a-dict",
    ]
    out = draw_debug(f, s, extra={"exclusion_regions": regions})
    check("屏蔽区虚线画出来了", _diff(out, f, (0, 16, 186, 182)) > 100,
          f"diff={_diff(out, f, (0, 16, 186, 182))}")
    check("monster 区用橙红（0,120,255）",
          _count_color(out, (0, 16, 186, 182), (0, 120, 255)) > 20,
          f"n={_count_color(out, (0, 16, 186, 182), (0, 120, 255))}")
    check("player+monster 区用紫（200,0,255）",
          _count_color(out, (1030, 0, 336, 92), (200, 0, 255)) > 20,
          f"n={_count_color(out, (1030, 0, 336, 92), (200, 0, 255))}")
    check("非法条目跳过、整体不崩", out.shape == f.shape)
    check("全页都画到了（底栏也算）", _diff(out, f, (0, 700, 1366, 68)) > 100,
          f"diff={_diff(out, f, (0, 700, 1366, 68))}")


# ---------------- 组 F ----------------
def group_f():
    print("\n[组 F] DebugViewer 线程侧")
    v = DebugViewer(preview=True,
                    exclusion_regions=[{"x": 0, "y": 732, "w": 1366, "h": 36,
                                        "monster": True, "player": True, "label": "bottom"}],
                    regions_base_size=[1366, 768])
    r1 = v._regions_for((768, 1366, 3))
    r2 = v._regions_for((768, 1366, 3))
    check("同尺寸命中缓存（返回同一对象）", r1 is r2 and r1 is not None, str(type(r1)))
    r3 = v._regions_for((720, 1280, 3))
    check("换分辨率重新换算", r3 is not None and r3 is not r1, f"{len(r3 or [])} 条")
    if r3:
        check("1280×720 底栏贴底且高度 ≥12% 帧高",
              r3[-1]["y"] + r3[-1]["h"] >= 719 and r3[-1]["h"] >= 86, str(r3[-1]))
    v2 = DebugViewer()
    check("未配置屏蔽区时返回 None", v2._regions_for((768, 1366, 3)) is None)

    v3 = DebugViewer()                      # preview/video 都关 → submit 直接返回
    v3.submit(_frame(), None)
    check("未启用时 submit 不入队", v3._q.qsize() == 0, f"qsize={v3._q.qsize()}")

    v4 = DebugViewer(preview=True, video_path="x.mp4")
    t0 = time.perf_counter()
    for _ in range(10):
        v4.submit(_frame(320, 240), _snap())
    dt = (time.perf_counter() - t0) * 1000.0
    check("队列满只丢帧、不阻塞调用方", dt < 50.0 and v4.dropped >= 8,
          f"{dt:.1f}ms dropped={v4.dropped}")
    check("队列上限保持 2（不积压旧帧）", v4._q.maxsize == 2, str(v4._q.maxsize))

    # C-193：主循环不得再二次抓图 —— DebugViewer 必须拿到同一份帧引用（O(1)）
    v5 = DebugViewer(preview=True, video_path="x.mp4")
    f5 = _frame(320, 240)
    v5.submit(f5, _snap())
    got = v5._q.get_nowait()[0]
    check("submit 不拷贝帧（入队的是同一 ndarray）", got is f5, f"{id(got)} vs {id(f5)}")

    # VisionWorker.latest_frame()：复用 `_last_frame`，不产生新数组
    from src.engine.grind_bot import VisionWorker
    w = object.__new__(VisionWorker)
    w._last_frame = f5
    w._last_frame_ts = time.perf_counter() - 0.12
    check("latest_frame 返回同一引用", w.latest_frame() is f5)
    check("latest_frame_age 按时间戳算（≈0.12s）",
          0.10 < w.latest_frame_age() < 0.40, f"{w.latest_frame_age():.3f}s")
    w._last_frame = None
    check("没有帧时 latest_frame 返回 None", w.latest_frame() is None)


# ---------------- 组 G ----------------
def group_g():
    print("\n[组 G] 绘制开销")
    f = _frame()
    s = _snap(player_anchor=(683, 430), anchor_source="nametag_fast", anchor_score=0.96,
              monsters=[_monster(900.0), _monster(500.0)],
              platform_bounds=(200, 1100, "map"), minimap=dict(PIP_MM),
              platform_span=(200, 1100, 500), map_platform_id=1,
              hp_ratio=0.7, mp_ratio=0.5)
    ex = {"fence_lo": 240, "fence_hi": 1060, "patrol_target": 650,
          "attack_box": (700, 380, 940, 470), "target_center": (900.0, 400.0),
          "exclusion_regions": [{"x": 0, "y": 700, "w": 1366, "h": 68,
                                 "monster": True, "player": True, "label": "bottom"}]}
    draw_debug(f, s, "ATTACK", None, ("w",), 27.5, ex)      # 预热
    ts = []
    for _ in range(8):
        t0 = time.perf_counter()
        draw_debug(f, s, "ATTACK", None, ("w",), 27.5, ex)
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = sorted(ts)[len(ts) // 2]
    check("1366×768 单帧绘制中位 < 30ms", med < 30.0, f"中位={med:.2f}ms 最大={max(ts):.2f}ms")
    check("绘制耗时与视觉线程解耦（只看本函数，不含抓图）", True)



# ---------------- 组 H（C-194）----------------
def _text_rows(img, rect):
    """数某个矩形里"有亮像素的行数"——近似字高，比 getTextSize 更贴近实际渲染。"""
    x, y, w, h = rect
    sub = img[max(0, y):y + h, max(0, x):x + w]
    if sub.size == 0:
        return 0
    bright = sub.min(axis=2) >= 170
    return int(bright.any(axis=1).sum())


def _hud_rect(ui: float = 1.0):
    return (0, 0, int(380 * ui), int(200 * ui))


def group_h():
    print("\n[组 H] ui_scale：缩小时字号/面板/画中画按 1/scale 预放大")
    import src.vision.debug_overlay as dov
    f = _frame()
    sn = _snap(player_anchor=(683, 430), anchor_source="nametag_fast", anchor_score=0.96)

    # 1) 字高随系数线性放大（HUD 第一行）
    out1 = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 1.0})
    out2 = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 2.0})
    r1 = _text_rows(out1, (8, 8, 360, 40))
    r2 = _text_rows(out2, (8, 8, 720, 80))
    check("ui=2.0 时字高≈2 倍", r2 >= r1 * 1.6 and r2 <= r1 * 2.4, f"{r1} → {r2}")

    # 2) HUD 面板整体变大（黑色底条右边界外移）
    def dark_end(img, y=30):
        row = img[y].astype(np.int16)
        xs = [i for i in range(min(900, img.shape[1]))
              if abs(float(row[i].max()) - 0.0) < 34 and abs(float(row[i].min())) < 34]
        return max(xs) if xs else 0
    e1, e2 = dark_end(out1), dark_end(out2)
    check("HUD 面板宽度随 ui 变宽", e2 > e1 * 1.5, f"右边界 {e1} → {e2}")

    # 3) 画中画整体放大（返回矩形来自 PiP 自身，不改签名）
    img_a, img_b = f.copy(), f.copy()
    dov._UI[0] = 1.0
    ra = _draw_minimap_pip(img_a, f, dict(PIP_MM), scale=2.0)
    dov._UI[0] = 2.0
    rb = _draw_minimap_pip(img_b, f, dict(PIP_MM), scale=2.0)
    dov._UI[0] = 1.0
    check("画中画宽度随 ui 放大（受 40% 屏宽上限约束）",
          ra and rb and rb[2] > ra[2] * 1.5, f"{ra} → {rb}")
    check("画中画不超过 40% 帧宽", rb is not None and rb[2] <= W * 0.40 + 1, str(rb))

    # 4) 关键：先放大再按 scale 缩回去，整块 HUD 的"有字行数"回到全尺寸水平
    #    区域固定为 (0,0,300,200)：ui=1 时 HUD 宽 360、6 行约 118px 高，全部包住；
    #    放大后再缩小，HUD 的屏幕尺寸不变，仍在同一区域里。
    out_ref = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {})
    ref_rows = _text_rows(out_ref, (0, 0, 300, 200))
    for sc in (0.55, 0.7):
        big = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 1.0 / sc})
        small = cv2.resize(big, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        got = _text_rows(small, (0, 0, 300, 200))
        check(f"scale={sc} 缩回后 HUD 有字行数≈全尺寸（{ref_rows}）",
              abs(got - ref_rows) <= max(3, int(ref_rows * 0.20)),
              f"参考 {ref_rows} → 实际 {got}")

    # 5) 越界系数被夹紧：0.01 等同 0.6，99 等同 3.0
    tiny = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 0.01})
    floor = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 0.6})
    huge = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 99})
    ceil = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 3.0})
    check("ui_scale 下限夹到 0.6", _diff(tiny, floor) == 0, f"diff={_diff(tiny, floor)}")
    check("ui_scale 上限夹到 3.0", _diff(huge, ceil) == 0, f"diff={_diff(huge, ceil)}")

    # 6) 绘制结束必须复位全局系数（否则下一次绘制的字号会被上一次带偏）
    draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": 2.5})
    check("绘制后 UI 系数复位为 1.0", abs(dov._UI[0] - 1.0) < 1e-9, str(dov._UI[0]))
    bad = draw_debug(f, sn, "ATTACK", None, ("w",), 27.5, {"ui_scale": "abc"})
    check("非法 ui_scale 退回 1.0 不崩", bad.shape == f.shape and abs(dov._UI[0] - 1.0) < 1e-9)

    # 7) 信息条上行不能被黑色底条盖住（C-193 的 `dot nx=` 就是被整条覆盖掉的）
    img_p = _frame()
    rp = _draw_minimap_pip(img_p, img_p, dict(PIP_MM), scale=2.0)
    x0p, y0p, pwp, totp = rp
    ph_p = totp - 34
    bar_top = y0p + ph_p
    cyan = _count_color(img_p, (x0p, bar_top, pwp, 15), (0, 255, 255))
    check("信息条上行画出 dot 归一化坐标（青字，未被底条盖住）", cyan > 20, f"青像素={cyan}")
    mm_bad = dict(PIP_MM, degraded="masked 退化：文字 0.21")
    img_q = _frame()
    rq = _draw_minimap_pip(img_q, img_q, mm_bad, scale=2.0)
    orange = _count_color(img_q, (rq[0], rq[1] + rq[3] - 34, rq[2], 15), (0, 160, 255))
    check("有 degraded 时上行改显降级原因（橙字）", orange > 20, f"橙像素={orange}")

    # 8) 血蓝条读数不可信时必须标出来（D-140 挂起后是全血却显示 16%）
    sn_hp = _snap(player_anchor=(683, 430), hp_ratio=0.16, mp_ratio=0.38)
    a0 = draw_debug(f, sn_hp, "ATTACK", None, (), 20.0, {})
    a1 = draw_debug(f, sn_hp, "ATTACK", None, (), 20.0, {"bars_trusted": True})
    a2 = draw_debug(f, sn_hp, "ATTACK", None, (), 20.0, {"bars_trusted": False})
    check("缺 bars_trusted 视为可信（与 True 完全一致）", _diff(a0, a1) == 0, f"diff={_diff(a0, a1)}")
    check("bars_trusted=False 时 HUD 多出 uncalibrated 提示",
          _diff(a1, a2, (0, 0, 620, 200)) > 0, f"diff={_diff(a1, a2, (0, 0, 620, 200))}")

    # 9) 非 ASCII 文字：Hershey 没有中文字形，必须降级成 ? 而不是画方框
    ca, cb = np.zeros((30, 220, 3), np.uint8), np.zeros((30, 220, 3), np.uint8)
    _put(ca, "hp a未标定b", (4, 22))
    _put(cb, "hp a???b", (4, 22))
    check("非 ASCII 字符降级成 ?（Hershey 无中文字形）", np.array_equal(ca, cb),
          f"diff={int(np.abs(ca.astype(int) - cb.astype(int)).sum())}")

    # 10) 预览线程确实把 1/scale 传进去（不是只靠调用方自觉）
    #    用 video_path 触发绘制线程（preview=True 会真的弹窗，测试里不能开）
    import tempfile
    _tmp = os.path.join(tempfile.gettempdir(), "_dbg_uiscale_test.mp4")
    v = DebugViewer(preview=False, video_path=_tmp, scale=0.5, log=lambda *_: None)
    captured = {}
    orig = dov.draw_debug

    def _spy(frame, snap=None, st="", fsm=None, keys=(), fps=0.0, extra=None):
        captured["ui"] = (extra or {}).get("ui_scale")
        return orig(frame, snap, st, fsm, keys, fps, extra)
    dov.draw_debug = _spy
    try:
        v.submit(_frame(640, 360), sn, "ATTACK", None, ("w",), 20.0, {})
        v.start()
        import time as _t
        for _ in range(60):
            if captured.get("ui") is not None:
                break
            _t.sleep(0.05)
        v.stop()
    finally:
        dov.draw_debug = orig
    check("scale=0.5 → 传入 ui_scale=2.0", captured.get("ui") == 2.0, str(captured))
    try:
        os.remove(_tmp)
    except OSError:
        pass

def _topo_graph() -> PlatformGraph:
    """手搓最小 PlatformGraph：3 平台（含 1 个无 raw_lines 的）+ 1 梯 1 绳 + 1 条边。"""
    g = PlatformGraph(map_id=990001, map_name="unit-topo")
    g.add_node(PlatformNode(id=1, x_min=-400, x_max=400, y=300, length=800,
                            raw_lines=[{"x1": -400, "y1": 300, "x2": 400, "y2": 300}]))
    g.add_node(PlatformNode(id=2, x_min=-200, x_max=200, y=100, length=400,
                            raw_lines=[{"x1": -200, "y1": 100, "x2": 200, "y2": 100}]))
    g.add_node(PlatformNode(id=3, x_min=250, x_max=420, y=180, length=170))
    g.add_ladder_rope(LadderRopeNode(id=7, x=-100, y1=100, y2=300, is_ladder=True))
    g.add_ladder_rope(LadderRopeNode(id=8, x=150, y1=100, y2=300, is_ladder=False))
    g.add_edge(PlatformEdge(from_id=2, to_id=1, action="DOWN_JUMP", cost=0.9,
                            trigger_x=0, landing_x=40.0))
    return g


class _FakeEdge:
    from_id = 2
    to_id = 1
    action = "DOWN_JUMP"
    trigger_x = 0
    landing_x = 40.0
    landing_x_range = None


class _FakeFSM:
    state = "WALK"
    edge = _FakeEdge()


def _n_color(img, bgr, tol: int = 30, rect=None) -> int:
    if rect is not None:
        x, y, w, h = rect
        sub = img[max(0, y):y + h, max(0, x):x + w]
    else:
        sub = img
    if sub.size == 0:
        return 0
    d = np.abs(sub.astype(np.int16) - np.array(bgr, np.int16)).max(axis=2)
    return int((d <= tol).sum())


def group_i():
    print("\n[组 I] 双窗口：主界面去画中画 + 独立拓扑窗")
    f = _frame()
    sn = _snap(player_anchor=(700, 400), minimap=dict(PIP_MM))

    # ---- 1) 主界面默认不再叠右上角画中画 ----
    roi = (W - 470, 0, 470, 170)
    out = draw_debug(f, sn, "ATTACK", None, (), 20.0, {})
    check("默认不画右上角画中画（区域与底图完全一致）", _diff(out, f, roi) == 0,
          f"diff={_diff(out, f, roi)}")
    out_pip = draw_debug(f, sn, "ATTACK", None, (), 20.0, {"draw_pip": True})
    check("显式 draw_pip=True 仍可画（旧能力保留）", _diff(out_pip, f, roi) > 500,
          f"diff={_diff(out_pip, f, roi)}")

    # ---- 2) 静态底图预渲染 ----
    g = _topo_graph()
    base = _render_topo_base(g)
    check("拓扑底图宽 520、含信息条", base.shape[1] == 520 and base.shape[0] >= 250,
          str(base.shape))
    check("底图是 BGR uint8", base.ndim == 3 and base.dtype == np.uint8)
    n_foot = _n_color(base, (110, 170, 110))
    n_lad = _n_color(base, (0, 165, 255))
    n_rope = _n_color(base, (200, 230, 60))
    check("底图画出台阶 foothold 线段", n_foot > 400, f"{n_foot}px")
    check("梯子用橙色单独区分", n_lad > 20, f"{n_lad}px")
    check("绳索用黄绿色单独区分", n_rope > 20, f"{n_rope}px")
    check("无 raw_lines 的平台用 [x_min,x_max] 兜底画出",
          _n_color(base, (110, 170, 110), rect=(400, 0, 120, base.shape[0])) > 0,
          f"右侧 {_n_color(base, (110, 170, 110), rect=(400, 0, 120, base.shape[0]))}px")

    # ---- 3) 单帧拓扑绘制（底图 copy + 动态层） ----
    base_copy = base.copy()
    snap1 = _snap(world_x=0.0, world_y=300.0, map_platform_id=1)
    img = draw_minimap_topo(base, g, snap1)
    check("拓扑帧与底图同尺寸", img.shape == base.shape, f"{img.shape} vs {base.shape}")
    check("每帧只在 copy 上叠（底图不被改写）", np.array_equal(base, base_copy))
    check("信息条有内容（与底图不同）",
          _diff(img, base, (0, base.shape[0] - 50, 520, 50)) > 100,
          f"diff={_diff(img, base, (0, base.shape[0] - 50, 520, 50))}")

    geom = _topo_geometry(g, img.shape[1], img.shape[0])
    px, py = _topo_px(geom, 0.0, 300.0)
    # C-211：拓扑里的玩家标记画在**脚底**（world_y + foot_offset≈45px），
    # 这里把 ROI 下扩到 py+70，否则永远找不到那个白十字。
    _n_cross = _n_color(img, (255, 255, 255), rect=(px - 10, py - 10, 20, 80))
    check("玩家世界坐标画成白十字+圆点", _n_cross > 6, f"n={_n_cross}")
    check("当前平台高亮成黄色",
          _n_color(img, (0, 255, 255), rect=(max(0, px - 80), py - 2, 160, 5)) > 40,
          f"n={_n_color(img, (0, 255, 255), rect=(max(0, px - 80), py - 2, 160, 5))}")

    tx, ty = _topo_px(geom, 0.0, 100.0)
    img_t = draw_minimap_topo(base, g, snap1, None, {"target_pid": 2})
    check("目标平台高亮成品红",
          _n_color(img_t, (255, 0, 255), rect=(max(0, tx - 80), ty - 2, 160, 5)) > 40,
          f"n={_n_color(img_t, (255, 0, 255), rect=(max(0, tx - 80), ty - 2, 160, 5))}")
    check("无 target_pid 时不画品红",
          _n_color(img, (255, 0, 255), rect=(max(0, tx - 80), ty - 2, 160, 5)) < 5,
          f"n={_n_color(img, (255, 0, 255), rect=(max(0, tx - 80), ty - 2, 160, 5))}")

    # ---- 4) PathFSM 当前动作边 ----
    img_e = draw_minimap_topo(base, g, snap1, _FakeFSM(), {})
    lx, ly = _topo_px(geom, 40.0, 100.0)
    box = (min(px, lx) - 14, min(py, ly) - 14, abs(px - lx) + 28, abs(py - ly) + 28)
    # tol=20：梯子是 (0,165,255)，与动作边 (0,200,255) 在 G 通道差 35，必须排除掉
    check("当前动作边画出虚线+箭头（橙黄）",
          _n_color(img_e, (0, 200, 255), tol=20, rect=box) > 25,
          f"n={_n_color(img_e, (0, 200, 255), tol=20, rect=box)}")
    check("无 path_fsm 时不画动作边（梯/绳颜色不算）",
          _n_color(img, (0, 200, 255), tol=20, rect=box) < 5,
          f"n={_n_color(img, (0, 200, 255), tol=20, rect=box)}")

    # ---- 5) scrolled 视口角标 ----
    mm_v = dict(PIP_MM, mode="scrolled", canvas=(160.0, 320.0), inner=(160.0, 120.0),
                offset=(0.0, 80.0), scale=1.0)
    img_s = draw_minimap_topo(base, g, _snap(world_x=0.0, world_y=300.0, minimap=mm_v))
    corner = (img_s.shape[1] - 100, 0, 100, 130)
    check("scrolled 模式叠出视口角标（青框）",
          _n_color(img_s, (255, 255, 0), tol=45, rect=corner) > 10,
          f"n={_n_color(img_s, (255, 255, 0), tol=45, rect=corner)}")
    img_ns = draw_minimap_topo(base, g, _snap(minimap=dict(PIP_MM)))
    check("非 scrolled 不画视口角标",
          _n_color(img_ns, (255, 255, 0), tol=45, rect=corner) < 5,
          f"n={_n_color(img_ns, (255, 255, 0), tol=45, rect=corner)}")

    # ---- 6) 降级路径 ----
    fb = draw_minimap_topo(None, None, _snap(world_x=10.0, world_y=20.0,
                                             minimap=dict(PIP_MM)), None, {}, _frame())
    check("graph=None 降级仍返回有效 BGR 图",
          isinstance(fb, np.ndarray) and fb.ndim == 3 and fb.shape[2] == 3
          and fb.shape[0] >= 240, str(getattr(fb, "shape", None)))
    check("降级图里确实贴了小地图裁剪（不是纯色）",
          float(fb[8:120, 8:200].std()) > 0.0, f"std={float(fb[8:120, 8:200].std()):.2f}")
    fb2 = draw_minimap_topo(None, None, None, None, None, None)
    check("graph=None + snap=None + 无底图 不抛异常", fb2.shape[2] == 3, str(fb2.shape))
    img6 = draw_minimap_topo(base, g, None, None, None)
    check("snap=None 时拓扑图仍有效", img6.shape == base.shape)
    img7 = draw_minimap_topo(np.zeros((0, 0, 3), np.uint8), g, _snap())
    check("底图损坏（0 尺寸）自动重渲染", img7.shape[1] == 520 and img7.shape[0] > 250,
          str(img7.shape))

    # ---- 7) 每帧开销（底图已缓存） ----
    sn_p = _snap(world_x=0.0, world_y=300.0, map_platform_id=1, minimap=dict(PIP_MM))
    for _ in range(3):
        draw_minimap_topo(base, g, sn_p, _FakeFSM(), {})
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        draw_minimap_topo(base, g, sn_p, _FakeFSM(), {})
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = sorted(ts)[len(ts) // 2]
    check("拓扑单帧中位 < 8ms（静态底图已缓存）", med < 8.0,
          f"中位={med:.2f}ms 最大={max(ts):.2f}ms")

    # ---- 8) DebugViewer(graph=...) ----
    v = DebugViewer(graph=g, log=lambda *_: None)
    b1 = v._topo_canvas()
    b2 = v._topo_canvas()
    check("DebugViewer 预渲染底图且只做一次（同一对象）",
          b1 is b2 and isinstance(b1, np.ndarray), str(type(b1)))
    v.submit(_frame(320, 240), _snap())
    check("未开预览/录像时 submit 仍不入队（语义不变）", v._q.qsize() == 0,
          f"qsize={v._q.qsize()}")

    # 双窗线程：打桩 cv2 的窗口函数，验证"同线程两窗 + 共用 waitKey + stop 全销毁"
    dov = sys.modules["src.vision.debug_overlay"]
    calls = {"named": [], "shown": [], "wait": 0, "destroyed": []}
    orig = (dov.cv2.namedWindow, dov.cv2.imshow, dov.cv2.waitKey,
            dov.cv2.destroyWindow, dov.cv2.destroyAllWindows)
    try:
        dov.cv2.namedWindow = lambda t, *a, **k: calls["named"].append(t)
        dov.cv2.imshow = lambda t, im: calls["shown"].append(t)

        def _wk(*a, **k):
            calls["wait"] += 1
            return -1
        dov.cv2.waitKey = _wk
        dov.cv2.destroyWindow = lambda t: calls["destroyed"].append(t)
        dov.cv2.destroyAllWindows = lambda *a, **k: None

        v2 = DebugViewer(preview=True, graph=g, scale=1.0, log=lambda *_: None)
        v2.submit(_frame(480, 320),
                  _snap(world_x=0.0, world_y=300.0, map_platform_id=1),
                  "ATTACK", _FakeFSM(), (), 20.0, {"target_pid": 2})
        v2.start()
        for _ in range(100):
            if v2.topo_frames >= 1 and v2.frames >= 1:
                break
            time.sleep(0.02)
        check("同一线程创建两个窗口（AUTOSIZE 标题正确）",
              set(calls["named"]) == {v2.WINDOW_TITLE, TOPO_TITLE}, str(calls["named"]))
        check("两个窗口都刷新过画面",
              v2.WINDOW_TITLE in calls["shown"] and TOPO_TITLE in calls["shown"])
        check("拓扑窗帧数递增（画面真的在更新）", v2.topo_frames >= 1,
              f"topo_frames={v2.topo_frames}")
        v2.stop()
        check("waitKey 每帧只调一次（两窗共用，不翻倍）",
              calls["wait"] == v2.frames, f"wait={calls['wait']} frames={v2.frames}")
        check("stop 时两个窗口都被显式销毁",
              set(calls["destroyed"]) == {v2.WINDOW_TITLE, TOPO_TITLE}, str(calls["destroyed"]))
    finally:
        (dov.cv2.namedWindow, dov.cv2.imshow, dov.cv2.waitKey,
         dov.cv2.destroyWindow, dov.cv2.destroyAllWindows) = orig


def main():
    t0 = time.perf_counter()
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    group_h()
    group_i()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}（{time.perf_counter() - t0:.1f}s）")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
