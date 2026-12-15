"""motion_fill.py - YOLO 关键帧之间的怪物目标补帧（C-282 / SKILL Phase 4）

背景：`VisionWorker` 每 `yolo_every_n=3` 帧跑一次 YOLO（C-186），间隔帧的
`monsters=list(last_dets)` 只是**沿用旧 bbox** —— 怪物在走/角色在动/相机在滚时，
控制层拿到的目标位置会滞后 2 帧（60Hz 下 ~33ms）。视觉朝向估计、群攻计数、
追怪 dx 全部吃这个滞后。

做法（SKILL Phase 4 的"帧间光流/相机位移 + 小 ROI 模板补帧"的轻量版）：

1. 对上一帧的每个怪物 bbox，取其**小 ROI**（bbox + pad）作为模板；
2. 在当前帧的对应搜索窗（bbox 平移 pad 的邻域）里 `cv2.matchTemplate` 求最优位移；
3. 匹配分 >= `accept` 才更新 bbox/center，否则保留旧框（宁旧勿错）；
4. **相机位移** = 所有命中框位移的 X 中位数 —— 相机滚动时怪物的屏幕位移 =
   自身运动 + 相机位移，中位数能滤掉个别乱匹配的框。

约束（SKILL Step 1）：
- 纯函数、无状态、无 I/O；异常由调用方兜底（补帧失败退回旧框，绝不能比没有差）；
- 单帧代价可控：最多 `max_dets` 个 ROI、每个 ROI 一次小窗 matchTemplate，
  1366x768 实测 ~1ms/框，12 框 <15ms —— 仅在 YOLO 间隔帧执行，YOLO 帧跳过。
"""

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.vision.yolo_detector import Detection

DEFAULTS = {
    "pad": 14,          # 搜索窗半径（px）：60Hz 相邻帧位移一般 <10px
    "accept": 0.55,     # NCC 匹配分下限，低于则保留旧框
    "max_dets": 12,     # 单帧最多补几个框（控制最坏耗时）
    "min_side": 6,      # 模板太小（w/h < 6px）不值得匹配
    "camera_distill": True,   # 用位移中位数做相机位移校正
}


def fill_detections(frame_gray: np.ndarray, prev_gray: np.ndarray,
                    dets: Sequence[Detection], *,
                    pad: int = DEFAULTS["pad"], accept: float = DEFAULTS["accept"],
                    max_dets: int = DEFAULTS["max_dets"],
                    min_side: int = DEFAULTS["min_side"],
                    camera_distill: bool = DEFAULTS["camera_distill"],
                    ) -> Tuple[List[Detection], Optional[int]]:
    """返回 `(新 Detection 列表, 相机位移 dx 或 None)`。任何输入异常退回原列表。

    `frame_gray` / `prev_gray`：当前帧与上一帧的灰度图（同尺寸）。
    相机位移 dx：命中框 X 位移的中位数（四舍五入取整）；不足 2 个命中框时为 None。
    """
    if frame_gray is None or prev_gray is None:
        return list(dets), None
    if frame_gray.shape != prev_gray.shape:
        return list(dets), None
    fh, fw = frame_gray.shape[:2]
    if len(dets) == 0:
        return [], None

    out: List[Detection] = []
    shifts: List[int] = []
    for det in list(dets)[: max(1, int(max_dets))]:
        try:
            x, y, w, h = (int(v) for v in det.bbox)
            if w < int(min_side) or h < int(min_side):
                out.append(det)
                continue
            # 模板：上一帧的 bbox（略缩 2px，避免把边缘背景带进来）
            tx1 = max(0, x + 2)
            ty1 = max(0, y + 2)
            tx2 = min(fw, x + w - 2)
            ty2 = min(fh, y + h - 2)
            if tx2 - tx1 < int(min_side) or ty2 - ty1 < int(min_side):
                out.append(det)
                continue
            tpl = prev_gray[ty1:ty2, tx1:tx2]
            # 搜索窗：当前帧上 bbox 附近 ±pad
            sx1 = max(0, x - int(pad))
            sy1 = max(0, y - int(pad))
            sx2 = min(fw, x + w + int(pad))
            sy2 = min(fh, y + h + int(pad))
            if sx2 - sx1 < tpl.shape[1] or sy2 - sy1 < tpl.shape[0]:
                out.append(det)
                continue
            search = frame_gray[sy1:sy2, sx1:sx2]
            res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _ml, (mx_x, mx_y) = cv2.minMaxLoc(res)
            if mx < float(accept):
                out.append(det)          # 匹配不可信 → 宁旧勿错
                continue
            dx = (sx1 + mx_x) - tx1
            dy = (sy1 + mx_y) - ty1
            shifts.append(int(dx))
            nx, ny = x + int(dx), y + int(dy)
            # 新框夹回画面内
            nx = max(0, min(fw - w, nx))
            ny = max(0, min(fh - h, ny))
            out.append(Detection(
                class_id=det.class_id, name=det.name, score=det.score,
                bbox=(nx, ny, w, h),
                center=(nx + w / 2.0, ny + h / 2.0),
            ))
        except Exception:
            out.append(det)

    cam_dx: Optional[int] = None
    if camera_distill and len(shifts) >= 2:
        cam_dx = int(round(float(np.median(np.asarray(shifts, dtype=np.float64)))))
    return out, cam_dx


def estimate_bg_cam_dx(
    frame_gray: np.ndarray,
    prev_gray: np.ndarray,
    *,
    exclude_anchor: Optional[Sequence[float]] = None,
    search_pad: int = 24,
    accept: float = 0.55,
) -> Optional[float]:
    """C-364：超轻量纯背景横向相机屏幕位移估计（px，零额外 YOLO 推理，<0.5ms）。

    避开顶部小地图/广告条与底部 HUD、并避开人物锚点 ±70px，在半分辨率中部背景条带做
    水平 1D 相关匹配。镜头右移时背景在屏幕上左移，返回负值（`< 0`）。
    空白纹理或置信度不足时返回 `None`，严禁猜测。
    """
    if frame_gray is None or prev_gray is None:
        return None
    if getattr(frame_gray, "shape", None) != getattr(prev_gray, "shape", None):
        return None
    fh, fw = frame_gray.shape[:2]
    if fh < 240 or fw < 480:
        return None
    try:
        fy0 = max(190, int(fh * 0.34))
        fy1 = min(fh - 100, fy0 + 96)
        if fy1 - fy0 < 32:
            return None
        pad_half = max(4, int(search_pad) // 2)
        pad_full = pad_half * 2
        pw_half = min(72, max(40, fw // 20))
        pw_full = pw_half * 2

        centers = (int(fw * 0.25), int(fw * 0.50), int(fw * 0.75))
        dxs: List[float] = []
        for cx_full in centers:
            if exclude_anchor is not None and abs(cx_full - float(exclude_anchor[0])) < 84.0:
                continue
            tx0 = (max(pad_full, cx_full - pw_full // 2) // 2) * 2
            tx1 = min(fw - pad_full, tx0 + pw_full)
            if tx1 - tx0 < 36:
                continue
            tpl = prev_gray[fy0:fy1:2, tx0:tx1:2]
            if float(tpl.std()) < 6.0:
                continue
            sx0 = tx0 - pad_full
            sx1 = tx1 + pad_full
            search = frame_gray[fy0:fy1:2, sx0:sx1:2]
            if search.shape[1] < tpl.shape[1] or search.shape[0] < tpl.shape[0]:
                continue
            res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _ml, (mx_x, _mx_y) = cv2.minMaxLoc(res)
            if float(mx) >= float(accept):
                sub = 0.0
                if 0 < mx_x < res.shape[1] - 1:
                    v_l = float(res[0, mx_x - 1])
                    v_c = float(res[0, mx_x])
                    v_r = float(res[0, mx_x + 1])
                    denom = v_l - 2.0 * v_c + v_r
                    if abs(denom) > 1e-6:
                        sub = max(-0.5, min(0.5, 0.5 * (v_l - v_r) / denom))
                dxs.append(float(mx_x + sub - pad_half) * 2.0)
        if not dxs:
            return None
        return float(np.median(np.asarray(dxs, dtype=np.float64)))
    except Exception:
        return None
