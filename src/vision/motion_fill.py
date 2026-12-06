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
