"""test_tall_map_scroll.py - 超高地图（纵向滚动视口）定位与冻结恢复离线回归（C-189）

背景：魔法密林这类超高地图，游戏内小地图是**纵向裁剪**的：WZ canvas 140×320，
观测框只有 140×150。此时
  · `classify()` 必须判 `scrolled`（不能走整图缩略图的线性换算）；
  · `locate_scrolled()` 的 `world_y` 是**真正匹配出来的量**（纵向有自由度），
    而不是横向匹配的副产品；
  · 旧 `VisionWorker` 无条件 `_rs.world_y = loc.world_y`，会让角色在层间移动时
    y 永远停在上层 → 平台/围栏全错。C-189 改成按"纵向是否可滑"分开取舍。

覆盖内容：
  组 A  形态与几何：canvas 140×320 / inner 140×150 ⇒ scrolled；定标轴切到 y。
  组 B  层间移动：上层 → 下层（world_y 变化 >200px），`locate_scrolled()` 的 y 与
        platform_id 都跟着变。
  组 C  `VisionWorker._adopt_scrolled()`：纵向可滑时保留观测 y（不被旧读数覆盖）；
        纵向不可滑（144×114 整图/横版）时沿用旧 y；`_scrolled_prev` 纵向跳变
        >600px 视为命中纵向重复纹理 → 只采纳横向。
  组 D  贴顶/贴底边缘：视口滚出 canvas 边界 8px 时，`BORDER_REPLICATE` 填充让匹配
        仍然命中；去掉填充（pad_px=0）则误差上百像素（对照实验）。
  组 E  纵向重复纹理：上下两段完全相同 ⇒ margin 如实变小；`hint_world_y` 能锁定
        真实层；没有 hint 时 `_resolve_platform` 的残差复排挑"脚下真有平台"的那个。
  组 F  `LocateFreezeWatchdog` 纵向冻结：锚点只在纵向移动 + X/Y 双双卡死 ⇒ 触发；
        world_y 真的随爬绳变化 ⇒ 不误触发；y 仍在缓慢漂移 ⇒ 不判冻结。

用法：python tools/test_tall_map_scroll.py
"""
from __future__ import annotations

import base64
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from src.engine.grind_bot import Snapshot, VisionWorker  # noqa: E402
from src.engine.platform_graph import PlatformGraphBuilder  # noqa: E402
from src.vision.minimap_locator import (MODE_FULL_THUMB, MODE_SCROLLED,  # noqa: E402
                                        LocateFreezeWatchdog, LocateResult,
                                        MinimapLocator, half_up)

PASS = 0
FAIL = 0

# ---- 超高地图几何：canvas 140×320，世界 2000×6400 ----
CW, CH = 140, 320
W_WZ, H_WZ = 2000.0, 6400.0
CX, CY = 1000.0, 3200.0
PX_X = W_WZ / CW            # 14.29 世界 px / canvas px
PX_Y = H_WZ / CH            # 20.00
BOX = (10, 20, CW, 150)     # inner_box：宽=canvas 宽，高只有 150（纵向裁剪）
FOOT = 45.0                 # 黄点(身体中心) → 脚下站立面


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


# ---------------------------------------------------------------- 素材
def tall_canvas(seed: int = 5, surfaces=(-2000, 0, 2000)) -> np.ndarray:
    """带横竖纹理的 140×320 画布：横线给 y 定位、竖线给 x 定位。"""
    rng = np.random.default_rng(seed)
    c = rng.integers(25, 95, size=(CH, CW), dtype=np.uint8)
    c = cv2.GaussianBlur(c, (5, 5), 0)
    for wy in surfaces:
        y = int(round((float(wy) + CY) / PX_Y))
        y = max(0, min(CH - 12, y))
        c[y:y + 3, :] = 246
        c[y + 3:y + 9, :] = 55
    for x in (18, 69, 119):
        c[:, x:x + 2] = 225
    return c


def repeated_canvas() -> np.ndarray:
    """上下两段完全相同（0:150 复制到 170:320），模拟纵向重复纹理。"""
    c = tall_canvas(seed=9, surfaces=(2000,))
    c[170:320, :] = c[0:150, :]
    return c


def build_locator(canvas: np.ndarray, surfaces=(-2000, 0, 2000),
                  pad_px: int = 12, map_id: int = 888000001):
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    meta = {
        "canvas": "data:image/png;base64," + base64.b64encode(buf).decode(),
        "width": W_WZ, "height": H_WZ, "centerX": CX, "centerY": CY,
        "canvasWidth": CW, "canvasHeight": CH, "magnification": 4,
    }
    footholds = [{"id": i + 1, "piece": i + 1, "layerId": 0, "groupId": 0,
                  "x1": -900, "y1": int(s), "x2": 900, "y2": int(s),
                  "prev": 0, "next": 0}
                 for i, s in enumerate(surfaces)]
    map_dict = {"id": map_id, "name": f"Map_{map_id}", "streetName": "测试超高",
                "miniMap": meta, "footholds": footholds, "ladderRopes": [],
                "portals": [], "vrBounds": {"left": 0, "right": 2000, "top": 0,
                                            "bottom": 6400, "x": 0, "y": 0,
                                            "width": 2000, "height": 6400}}
    graph = PlatformGraphBuilder.build_from_map_dict(map_dict)
    loc = MinimapLocator(graph, pad_px=pad_px, min_score=0.45, map_id=map_id)
    return loc, graph


def base_scale(box) -> float:
    return max(box[3] / float(CH), box[2] / float(CW)) * 1.005


def dot_for(sy: float, world_y: float, box=BOX) -> tuple:
    """给定视口偏移 sy，算出"脚正好踩在 world_y 那条平台上"的黄点 y。

    黄点是身体中心，`foot = wy + FOOT`（往下为正），所以 `wy = world_y - FOOT`。
    """
    sc = base_scale(box)
    return (box[2] / 2.0, (float(world_y) - FOOT + CY) * sc / PX_Y - float(sy))


def truth_world(sy: float, dot, box=BOX) -> tuple:
    sc = base_scale(box)
    return (((sy + float(dot[0])) / sc) * PX_X - CX,
            ((sy + float(dot[1])) / sc) * PX_Y - CY)


def make_frame(loc, sy: float, dot, box=BOX):
    """按缩放后的 canvas（含 pad）裁出观测框，贴进一张 360×400 的帧里。"""
    sc = base_scale(box)
    bw, bh = int(box[2]), int(box[3])
    ch, cw = loc._canvas_gray.shape
    tw, th = half_up(cw * sc), half_up(ch * sc)
    big = cv2.resize(loc._canvas_gray, (tw, th), interpolation=cv2.INTER_LINEAR)
    p = int(getattr(loc, "pad_px", 0))
    padded = cv2.copyMakeBorder(big, p, p, p, p, cv2.BORDER_REPLICATE)
    y0 = p + int(sy)
    y0 = max(0, min(padded.shape[0] - bh, y0))
    obs = padded[y0:y0 + bh, p:p + bw]
    frame = np.zeros((box[1] + bh + 40, box[0] + bw + 40, 3), np.uint8)
    frame[box[1]:box[1] + bh, box[0]:box[0] + bw] = cv2.cvtColor(obs, cv2.COLOR_GRAY2BGR)
    return frame, dot


def pid_at(graph, world_y: float, wx: float = 0.0):
    best = None
    for node in graph.nodes.values():
        if not (node.x_min - 5 <= wx <= node.x_max + 5):
            continue
        surf = float(node.surface_y_at(wx)) if hasattr(node, "surface_y_at") else float(node.y)
        d = abs(surf - float(world_y))
        if d <= 6.0 and (best is None or d < best[1]):
            best = (int(node.id), d)
    return None if best is None else best[0]


# ---------------------------------------------------------------- 组 A
def group_a():
    print("\n[A] 超高图形态与几何")
    loc, graph = build_locator(tall_canvas())
    check("canvas 尺寸 140×320", loc.canvas_size == (140.0, 320.0), f"{loc.canvas_size}")
    check("inner 140×150 ⇒ scrolled", loc.classify(BOX) == MODE_SCROLLED, loc.minimap_mode)
    check("inner == canvas 时才判 full_thumb",
          loc.classify((0, 0, 140, 320)) == MODE_FULL_THUMB)
    check("观测框比 canvas 矮（纵向有自由度）", BOX[3] < loc.canvas_size[1],
          f"{BOX[3]} < {loc.canvas_size[1]:.0f}")
    frame, dot = make_frame(loc, 0, dot_for(0, -2000.0))
    r = loc.locate_scrolled(frame, BOX, dot, min_score=0.45)
    check("定标轴切到 y（按宽度定标、纵向滑窗）",
          getattr(loc, "_scrolled_axis", "") == "y", f"axis={getattr(loc, '_scrolled_axis', '?')}")
    check("locate_scrolled 命中", r is not None and bool(r.matched),
          f"{None if r is None else round(r.score, 3)}")


# ---------------------------------------------------------------- 组 B
def group_b():
    print("\n[B] 层间移动：上层 → 下层，world_y 必须跟着变")
    loc, graph = build_locator(tall_canvas())
    pid_hi = pid_at(graph, -2000.0)
    pid_lo = pid_at(graph, 2000.0)
    check("平台表里找到 -2000 / 2000 两层", pid_hi is not None and pid_lo is not None,
          f"hi={pid_hi} lo={pid_lo}")

    f1, d1 = make_frame(loc, 0, dot_for(0, -2000.0))
    r1 = loc.locate_scrolled(f1, BOX, d1, min_score=0.45)
    t1 = truth_world(0, d1)
    check("上层：world_y ≈ 真值", r1 is not None and abs(r1.world_y - t1[1]) < 60,
          f"{None if r1 is None else round(r1.world_y)} vs {t1[1]:.0f}")
    check("上层：platform_id = 上层平台",
          r1 is not None and r1.platform_id == pid_hi,
          f"{None if r1 is None else r1.platform_id} vs {pid_hi}")

    f2, d2 = make_frame(loc, 160, dot_for(160, 2000.0))
    r2 = loc.locate_scrolled(f2, BOX, d2, min_score=0.45)
    t2 = truth_world(160, d2)
    check("下层：world_y ≈ 真值", r2 is not None and abs(r2.world_y - t2[1]) < 60,
          f"{None if r2 is None else round(r2.world_y)} vs {t2[1]:.0f}")
    check("下层：platform_id = 下层平台",
          r2 is not None and r2.platform_id == pid_lo,
          f"{None if r2 is None else r2.platform_id} vs {pid_lo}")
    check("层间 world_y 变化 > 200px",
          r1 is not None and r2 is not None and abs(r2.world_y - r1.world_y) > 200.0,
          f"{abs((r2.world_y if r2 else 0) - (r1.world_y if r1 else 0)):.0f}px")
    return loc, graph, pid_hi, pid_lo, r1, r2


# ---------------------------------------------------------------- 组 C
def _worker(loc) -> VisionWorker:
    w = VisionWorker.__new__(VisionWorker)      # 只测纯逻辑，不启动线程
    w.locator = loc
    w._snapshot = Snapshot(0.0)
    w.log = lambda *_a, **_k: None
    w._scrolled_prev = None
    return w


def group_c(ctx):
    print("\n[C] VisionWorker._adopt_scrolled()：横/纵轴分开取舍")
    loc, _graph, pid_hi, pid_lo, r1, r2 = ctx
    w = _worker(loc)
    now = time.perf_counter()

    check("纵向可滑被识别出来", w._scrolled_vertical_free(r2, BOX) is True)
    loc_old = LocateResult(matched=True, world_x=r1.world_x, world_y=r1.world_y,
                           platform_id=pid_hi, score=1.0, offset=(0.0, 0.0),
                           inner_box=BOX, residual_px=0.0)
    # 正常情形：上一条滚动结果在 1.5s 内、纵向只差 ~120px（真实跑动速度）
    rs = LocateResult(**{**r2.__dict__})
    info = w._adopt_scrolled(loc_old, rs, BOX,
                             prev_scrolled=(r2.world_x, r2.world_y - 120.0, now - 0.3))
    check("allow_y=True", info["allow_y"] is True)
    check("world_y 用观测值（不被旧读数覆盖）",
          abs(rs.world_y - r2.world_y) < 1e-6 and abs(rs.world_y - loc_old.world_y) > 200.0,
          f"{rs.world_y:.0f} (旧 {loc_old.world_y:.0f})")
    check("平台重判到下层", rs.platform_id == pid_lo, f"{rs.platform_id} vs {pid_lo}")
    check("info 记录 prev_pid/new_pid", info["prev_pid"] == pid_hi and info["new_pid"] == pid_lo,
          f"{info['prev_pid']}→{info['new_pid']}")

    # 连续性：上一次滚动结果纵向差 3000px → 判定为纵向重复纹理，只取横向
    rs2 = LocateResult(**{**r2.__dict__})
    bad_prev = (r2.world_x, r2.world_y - 3000.0, now - 0.2)
    info2 = w._adopt_scrolled(loc_old, rs2, BOX, prev_scrolled=bad_prev)
    check("纵向跳变 >600px 被判为不可信", info2["y_rejected"] is True and info2["allow_y"] is False)
    check("此时 world_y 回退到旧读数",
          abs(rs2.world_y - loc_old.world_y) < 1e-6, f"{rs2.world_y:.0f}")
    check("横向仍被采纳", abs(rs2.world_x - r2.world_x) < 1e-6, f"{rs2.world_x:.0f}")

    # 旧窗口超出 1.5s：先验过期，不再拦
    rs3 = LocateResult(**{**r2.__dict__})
    info3 = w._adopt_scrolled(loc_old, rs3, BOX,
                              prev_scrolled=(r2.world_x, r2.world_y - 3000.0, now - 5.0))
    check("先验过期（>1.5s）不再拦纵向", info3["allow_y"] is True and rs3.world_y > 0,
          f"{rs3.world_y:.0f}")

    # 纵向不可滑：canvas 144×114、观测 116×130（104040000 的形态）
    xs = np.zeros((114, 144), np.uint8)
    xs[:, :72] = 200
    xs[:, 72:] = 40
    xs[40:44, :] = 245
    ok, buf = cv2.imencode(".png", xs)
    meta = {"canvas": "data:image/png;base64," + base64.b64encode(buf).decode(),
            "width": 2317.0, "height": 1832.0, "centerX": 530.0, "centerY": 1278.0}
    graph_h = PlatformGraphBuilder.build_from_map_dict(
        {"id": 104040000, "miniMap": meta, "footholds": [], "ladderRopes": [], "portals": []})
    loc_h = MinimapLocator(graph_h, pad_px=12, map_id=104040000)
    hbox = (6, 72, 116, 130)
    w_h = _worker(loc_h)
    check("横版（canvas 144×114 / inner 116×130）无纵向自由度",
          w_h._scrolled_vertical_free(
              LocateResult(True, 0.0, 0.0, None, 0.5, (0.0, 0.0), hbox, None,
                           scale=1.14), hbox) is False)
    rs_h = LocateResult(matched=True, world_x=1231.0, world_y=-333.0, platform_id=None,
                        score=0.6, offset=(12.0, 0.0), inner_box=hbox, residual_px=None,
                        scale=1.14)
    loc_old_h = LocateResult(matched=True, world_x=1200.0, world_y=-330.0, platform_id=2,
                             score=1.0, offset=(0.0, 0.0), inner_box=hbox, residual_px=1.0)
    info_h = w_h._adopt_scrolled(loc_old_h, rs_h, hbox)
    check("横版：allow_y=False", info_h["allow_y"] is False)
    check("横版：world_y 沿用旧读数", abs(rs_h.world_y - (-330.0)) < 1e-6, f"{rs_h.world_y}")
    check("横版：横向仍更新", abs(rs_h.world_x - 1231.0) < 1e-6, f"{rs_h.world_x}")


# ---------------------------------------------------------------- 组 D
def group_d():
    print("\n[D] 贴底滚出画布：边缘填充让匹配仍然命中")
    canvas = tall_canvas()
    loc, _ = build_locator(canvas)
    sc = base_scale(BOX)
    th = half_up(CH * sc)
    max_free = th - BOX[3]
    sy = max_free + 8                       # 滚出画布 8px（只有填充才够得到）
    dot = dot_for(sy, 2000.0)
    frame, _ = make_frame(loc, sy, dot)
    truth = truth_world(sy, dot)
    r = loc.locate_scrolled(frame, BOX, dot, min_score=0.45)
    check(f"sy={sy}（超出 canvas 底边 8px）仍能命中",
          r is not None and bool(r.matched),
          f"{None if r is None else round(r.score, 3)}")
    check("填充后 world_y 误差 <60px",
          r is not None and abs(r.world_y - truth[1]) < 60.0,
          f"{None if r is None else round(r.world_y)} vs {truth[1]:.0f}")
    check("实际用了 pad>0（不是退回无填充）",
          getattr(loc, "_scrolled_pad_px", 0) > 0, f"pad={getattr(loc, '_scrolled_pad_px', 0)}")

    loc0, _ = build_locator(canvas, pad_px=0)
    r0 = loc0.locate_scrolled(frame, BOX, dot, min_score=0.45)
    err0 = abs(r0.world_y - truth[1]) if r0 is not None else 1e9
    check("对照：pad=0 时贴边 8px 会带来上百像素误差（这就是要填充的原因）",
          r0 is None or err0 > 100.0, f"{None if r0 is None else round(r0.world_y)} 误差={err0:.0f}")
    check("填充后比不填充准得多",
          r is not None and (r0 is None or abs(r.world_y - truth[1]) < err0 - 40.0),
          f"填充误差 {abs(r.world_y - truth[1]):.0f} vs 无填充 {err0:.0f}")

    # 贴顶：sy=0 且黄点在最上面几行
    dot_top = (BOX[2] / 2.0, 6.0)
    frame_top, _ = make_frame(loc, 0, dot_top)
    rt = loc.locate_scrolled(frame_top, BOX, dot_top, min_score=0.45)
    ttop = truth_world(0, dot_top)
    check("贴顶（sy=0）同样命中且 y 正确",
          rt is not None and abs(rt.world_y - ttop[1]) < 60.0,
          f"{None if rt is None else round(rt.world_y)} vs {ttop[1]:.0f}")


# ---------------------------------------------------------------- 组 E
def group_e():
    print("\n[E] 纵向重复纹理：margin 如实、hint_world_y 锁定、平台复排")
    canvas = repeated_canvas()
    loc, graph = build_locator(canvas, surfaces=(2000,))
    pid_lo = pid_at(graph, 2000.0)
    check("重复纹理地图里只有下层平台", pid_lo is not None, f"pid={pid_lo}")

    dot = dot_for(170, 2000.0)
    frame, _ = make_frame(loc, 170, dot)
    truth = truth_world(170, dot)
    check("黄点 y 落在观测框内（构造有效）", 0 <= dot[1] < BOX[3], f"dot_y={dot[1]:.1f}")

    r = loc.locate_scrolled(frame, BOX, dot, min_score=0.45)
    check("重复纹理：仍能匹配", r is not None and bool(r.matched),
          f"{None if r is None else round(r.score, 3)}")
    check("上下两段完全相同 ⇒ margin 如实变小（<0.10）",
          r is not None and r.margin < 0.10, f"{None if r is None else round(r.margin, 3)}")
    check("无 hint 时平台残差复排挑中'脚下有平台'的下层",
          r is not None and r.platform_id == pid_lo and abs(r.world_y - truth[1]) < 60,
          f"pid={None if r is None else r.platform_id} wy={None if r is None else round(r.world_y)}")

    rh = loc.locate_scrolled(frame, BOX, dot, min_score=0.45,
                             hint_world_y=truth[1], hint_y_px=120.0)
    check("hint_world_y 生效", rh is not None and rh.hint_used is True)
    check("hint 轴记录为 y", rh is not None and rh.hint_axes in ("y", "xy"),
          f"{None if rh is None else rh.hint_axes}")
    check("hint_world_y 把结果锁在真层",
          rh is not None and abs(rh.world_y - truth[1]) < 40.0,
          f"{None if rh is None else round(rh.world_y)} vs {truth[1]:.0f}")

    # 离谱 hint：不因为多一个条件就定位不到
    rw = loc.locate_scrolled(frame, BOX, dot, min_score=0.45,
                             hint_world_y=truth[1] + 5000.0, hint_y_px=60.0)
    check("离谱 hint_world_y 自动回退全局最佳", rw is not None and bool(rw.matched),
          f"{None if rw is None else round(rw.world_y)}")


# ---------------------------------------------------------------- 组 F
def _drive(wd, t0, seconds, wx_fn, ax_fn, wy_fn, ay_fn=None, hz=20.0, scene=None):
    n = 0
    t = t0
    step = 1.0 / hz
    end = t0 + seconds
    while t < end:
        s = t - t0
        kw = dict(scene_diff=None if scene is None else scene(s), world_y=wy_fn(s))
        if ay_fn is not None:
            kw["anchor_y"] = ay_fn(s)
        if wd.update(t, wx_fn(s), ax_fn(s), **kw):
            n += 1
        t += step
    return n


def group_f():
    print("\n[F] 看门狗：纵向冻结")
    # 1) 锚点只在纵向移动 + X/Y 双双卡死 → 必须触发
    wd = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n = _drive(wd, 100.0, 4.0, lambda s: -192.0, lambda s: 600.0,
               lambda s: 176.0, ay_fn=lambda s: 300.0 + 60.0 * s)
    check("纵向锚点移动 + world 卡死 → 触发 1 次", n == 1, f"触发 {n} 次｜{wd.last_evidence}")
    check("证据里标出纵向位移", "纵向" in wd.last_evidence or "纵" in wd.last_evidence,
          wd.last_evidence)

    # 2) 横向锚点不动、纵向锚点动，旧实现会漏 → 新实现仍触发
    wd2 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n2 = _drive(wd2, 200.0, 4.0, lambda s: 500.0 + 0.5 * (1 if int(s * 20) % 2 else -1),
                lambda s: 700.0, lambda s: 900.0, ay_fn=lambda s: 200.0 - 70.0 * s)
    check("只横抖 1px、纵向移动 70px/s，仍能判出冻结", n2 == 1, f"触发 {n2} 次")

    # 3) world_y 真的随爬绳变化 → 不误触发
    wd3 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n3 = _drive(wd3, 300.0, 5.0, lambda s: 500.0, lambda s: 600.0 + 8.0 * s,
                lambda s: 100.0 - 60.0 * s, ay_fn=lambda s: 400.0 - 50.0 * s)
    check("爬绳（world_y 跟着变）5s 内 0 次触发", n3 == 0, f"触发 {n3} 次")

    # 4) world_y 缓慢漂移（< move_y_px 但 > eps）→ 视为还在动，不判冻结
    wd4 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n4 = _drive(wd4, 400.0, 4.0, lambda s: -192.0, lambda s: 600.0 + 60.0 * s,
                lambda s: 176.0 + 4.0 * s, ay_fn=lambda s: 300.0)
    check("world_y 仍在缓慢变化 → 不误触发", n4 == 0, f"触发 {n4} 次")
    # 5) 兼容：不传 anchor_y / world_y 的旧调用仍按原规则工作
    wd5 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0)
    n5 = 0
    t = 500.0
    for _ in range(80):
        if wd5.update(t, -192.0, 600.0 + (t - 500.0) * 60.0):
            n5 += 1
        t += 0.05
    check("旧签名（无 anchor_y/world_y）仍触发 1 次", n5 == 1, f"触发 {n5} 次")

    # 6) 静止（两个轴都不动）→ 不触发
    wd6 = LocateFreezeWatchdog(hold_sec=1.5, move_px=40.0, move_y_px=20.0)
    n6 = _drive(wd6, 600.0, 4.0, lambda s: 500.0, lambda s: 700.0,
                lambda s: 300.0, ay_fn=lambda s: 500.0)
    check("人真的站着不动 → 不触发", n6 == 0, f"触发 {n6} 次")


# ---------------------------------------------------------------- main
def main() -> int:
    print("=" * 66)
    print("超高地图（纵向滚动视口）定位 + 冻结恢复（C-189）")
    print("=" * 66)
    group_a()
    ctx = group_b()
    group_c(ctx)
    group_d()
    group_e()
    group_f()
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
