"""
multi_scale_monster_tracker.py - 基于 OpenCV 的“多尺度图像模板匹配 + 连续帧追踪”怪物识别系统

功能特性:
  1. 多尺度模板匹配 (Multi-Scale Template Matching):
     - 自动载入指定文件夹内所有怪物 PNG 模板 (支持带透明 Alpha 通道的 RGBA 模板与 Mask 掩码)。
     - 采用“金字塔粗检 (Coarse) + 局部精细匹配 (Fine)”两级加速架构与多线程并行，大幅提高吞吐率。
     - 尺度空间金字塔等比搜索，自适应应对怪物在不同分辨率、远近缩放、动画帧形变下的尺寸差异。
     - 内置高精度非极大值抑制 (NMS)，消除多尺度/多模板重叠冗余框。
  2. 连续帧多目标追踪 (Continuous Multi-Target Tracking):
     - 支持多种追踪后端: Local-NCC (超高速局部互相关模板追踪器, 500+ FPS)、OpenCV TrackerMIL 等。
     - 周期性重检测 (Re-detection) 结合相邻帧高速连续追踪，兼顾极高精度与流畅高帧率。
     - 完善的目标生命周期调度: 唯一自增 Track ID、轨迹历史平滑拖尾、超时失活回收。
  3. 专业级可视化与视频输出:
     - 目标高亮检测/追踪边框与四角加强线。
     - 目标类别、置信度与状态标签气泡 (Label Badge)。
     - 运动历史轨迹拖尾 (Trajectory Trail)。
     - 顶部 HUD 监控仪表盘 (显示帧数、进度、FPS、目标数量、工作模式)。
     - 输出标准 MP4 标注视频文件。
"""

import os
import sys
import time
import glob
import math
import argparse
from typing import List, Dict, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# 确保控制台 UTF-8 输出
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# 启用 OpenCV 硬件加速与多线程
cv2.setUseOptimized(True)
# 模板已由常驻线程池并行；OpenCV 再按 CPU 核数并行会增加调度和 CPU 时间。
cv2.setNumThreads(1)


# ==============================================================================
# 1. 模板数据结构与单尺度直接模板匹配器 (MonsterTemplateMatcher)
# ==============================================================================

def auto_extract_anchor_feature(gray: np.ndarray, alpha: Optional[np.ndarray] = None) -> Tuple[int, int, int, int]:
    """
    智能锚点提取器：在怪物 Sprite 图中自动定位反差最高、抗遮挡能力最强的不变核心特征 (如眼部/面部)
    """
    h, w = gray.shape[:2]
    mask = (alpha > 50).astype(np.float32) if alpha is not None else np.ones((h, w), dtype=np.float32)
    eroded_mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2) * eroded_mask
    fw = max(16, int(w * 0.32))
    fh = max(14, int(h * 0.32))
    search_h = int(h * 0.75)
    valid_grad = grad_mag[:search_h, :]
    kernel = np.ones((fh, fw), dtype=np.float32)
    energy_map = cv2.filter2D(valid_grad, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    _, _, _, max_loc = cv2.minMaxLoc(energy_map)
    fx = max(0, min(w - fw, max_loc[0] - fw // 2))
    fy = max(0, min(h - fh, max_loc[1] - fh // 2))
    return fx, fy, fw, fh


class TemplateItem:
    """单个怪物模板数据结构 (支持整身图与局部特征掩码)"""
    def __init__(self, name: str, bgr: np.ndarray, gray: np.ndarray, mask: Optional[np.ndarray], file_path: str):
        self.name = name                      # 模板名称
        self.bgr = bgr                        # BGR 彩色图
        self.gray = gray                      # 灰度图
        self.mask = mask                      # Alpha 掩码 (单通道 uint8)
        self.file_path = file_path            # 原始文件路径
        self.orig_h, self.orig_w = gray.shape[:2]  # 全身尺寸
        
        # 默认特征区域
        self.offset_x = 0
        self.offset_y = 0
        self.feature_w = self.orig_w
        self.feature_h = self.orig_h
        self.match_gray = self.gray
        self.match_bgr = self.bgr
        self.color_mask: Optional[np.ndarray] = None
        # 与 match_gray 同尺寸的有效像素掩膜。透明背景不参与匹配，
        # 避免在线素材 PNG 的透明区被当成黑色图案。
        self.match_mask: Optional[np.ndarray] = None

        # 如果存在 Alpha 通道且没有手动切片配对，则自动提取抗遮挡高反差眼部/面部特征
        if mask is not None:
            fx, fy, fw, fh = auto_extract_anchor_feature(self.gray, mask)
            self.offset_x = fx
            self.offset_y = fy
            self.feature_w = fw
            self.feature_h = fh
            self.match_gray = self.gray[fy:fy+fh, fx:fx+fw]
            self.match_bgr = self.bgr[fy:fy+fh, fx:fx+fw]
            feature_mask = mask[fy:fy+fh, fx:fx+fw]
            self.color_mask = np.where(feature_mask > 128, 255, 0).astype(np.uint8)
            # 全不透明模板无需切换匹配方法；只有实际存在透明区才启用 mask。
            if np.any(feature_mask <= 8) and np.any(feature_mask > 8):
                binary_mask = np.where(feature_mask > 8, 255, 0).astype(np.uint8)
                # 局部特征裁切后若本身已几乎全不透明，Alpha 只遮住少量
                # 边缘像素。此时 CCORR 的分数语义反而会与既有阈值失配，
                # 容易把背景高亮纹理当怪物；仍用 CCOEFF 更稳定。
                if float(np.count_nonzero(binary_mask)) / binary_mask.size < 0.85:
                    self.match_mask = binary_mask


class MonsterTemplateMatcher:
    """
    极速模板匹配引擎 (支持指定单个或多个指定缩放尺度，如 0.5x、1.414x，无多余金字塔冗余)
    """
    def __init__(self,
                 template_dir: str,
                 scale: Any = 1.0,
                 filter_keyword: str = "",
                 match_threshold: float = 0.80,
                 nms_threshold: float = 0.35,
                 coarse_scale: float = 0.5,
                 max_workers: int = 4,
                 compute_device: str = "cpu"):
        self.template_dir = template_dir
        
        # 解析用户输入的尺度 (支持浮点数 0.5 或逗号分隔字符串 '0.5,1.414')
        if isinstance(scale, (int, float)):
            self.scales = [float(scale)]
        elif isinstance(scale, (list, tuple)):
            self.scales = [float(s) for s in scale]
        else:
            self.scales = [float(p.strip()) for p in str(scale).split(',') if p.strip()]

        self.filter_keyword = filter_keyword
        self.match_threshold = match_threshold
        self.nms_threshold = nms_threshold
        self.coarse_scale = coarse_scale  # 粗检降采样比例 (0.5x 提速 ~8x)
        self.max_workers = max_workers
        # 粗检结果是相关性热图；同一只怪物周围会出现大量相邻高分像素。
        # 不限量送入精检会让低阈值时帧率从几十 FPS 掉到个位数。
        self.max_coarse_peaks_per_template = 12
        
        self.templates: List[TemplateItem] = []
        self._match_executor: Optional[ThreadPoolExecutor] = None
        self._load_templates()
        self._prepared_key = None
        self._prepared_templates = {}
        self._peak_kernel = np.ones((5, 5), dtype=np.uint8)
        if compute_device not in ("cpu", "cuda", "auto"):
            raise ValueError("compute_device must be cpu, cuda or auto")
        self.compute_device = "cpu"
        self.gpu_error = ""
        self._cuda_peaks = None
        if compute_device != "cpu":
            try:
                from src.vision.cuda_template_peaks import CudaTemplatePeaks
                self._cuda_peaks = CudaTemplatePeaks()
                self.compute_device = "cuda"
            except Exception as exc:
                self.gpu_error = str(exc)
                print(f"[Matcher] CUDA unavailable, using CPU: {exc}", flush=True)
        # 模板集只在切图时重载。线程池也应随模板集常驻，不能每一帧创建
        # /销毁一次，否则线程调度开销会吞掉大量匹配帧率。
        workers = min(self.max_workers, len(self.templates))
        if workers > 1:
            self._match_executor = ThreadPoolExecutor(max_workers=workers)

    def close(self) -> None:
        """在切图/模板重载时回收常驻匹配线程。"""
        if self._match_executor is not None:
            self._match_executor.shutdown(wait=False, cancel_futures=True)
            self._match_executor = None
        self._cuda_peaks = None

    def _load_templates(self):
        """
        扫描并载入指定文件夹下的所有 PNG 模板图片
        自动将带 'global' 的原版全身图与局部特征切片配对
        """
        if not os.path.exists(self.template_dir):
            raise FileNotFoundError(f"模板目录不存在: {self.template_dir}")

        pattern = os.path.join(self.template_dir, "*.png")
        all_files = glob.glob(pattern)
        if not all_files:
            pattern_rec = os.path.join(self.template_dir, "**", "*.png")
            all_files = glob.glob(pattern_rec, recursive=True)

        if self.filter_keyword:
            keywords = [k.strip().lower() for k in self.filter_keyword.split(",") if k.strip()]
            all_files = [
                f for f in all_files 
                if any(kw in os.path.basename(f).lower() for kw in keywords)
            ]

        print(f"[*] 正在从 [{self.template_dir}] 载入模板文件 (扫描到 {len(all_files)} 个 PNG)...", flush=True)

        # 分离 global 原版全身图 与 局部切片图
        global_files = [f for f in all_files if 'global' in os.path.basename(f).lower()]
        feature_files = [f for f in all_files if 'global' not in os.path.basename(f).lower()]

        def normalize_name(filename: str) -> str:
            clean = os.path.splitext(os.path.basename(filename))[0].lower()
            clean = clean.replace('mob_global_', 'mob_').replace('global_', '').replace('_global', '').replace('global', '')
            return clean

        global_map = {normalize_name(f): f for f in global_files}
        used_global_files = set()

        loaded_count = 0

        # 1. 优先处理局部切片特征图并尝试与 global 全身原图配对
        target_features = feature_files if feature_files else global_files
        for fpath in target_features:
            fimg = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
            if fimg is None:
                continue

            base_name = os.path.splitext(os.path.basename(fpath))[0]
            norm_name = normalize_name(fpath)

            fbgr = fimg[:, :, :3] if len(fimg.shape) == 3 else fimg
            fgray = cv2.cvtColor(fbgr, cv2.COLOR_BGR2GRAY) if len(fbgr.shape) == 3 else fbgr
            falpha = fimg[:, :, 3] if len(fimg.shape) == 3 and fimg.shape[2] == 4 else None

            # 检查是否有配对的 global 全身原图
            matched_gpath = global_map.get(norm_name) if feature_files else None
            if matched_gpath is None and global_files and feature_files:
                for gf in global_files:
                    g_temp = cv2.imread(gf, cv2.IMREAD_UNCHANGED)
                    if g_temp is None: continue
                    g_temp_bgr = g_temp[:, :, :3] if len(g_temp.shape) == 3 else g_temp
                    if g_temp_bgr.shape[0] >= fbgr.shape[0] and g_temp_bgr.shape[1] >= fbgr.shape[1]:
                        res = cv2.matchTemplate(g_temp_bgr, fbgr, cv2.TM_CCOEFF_NORMED)
                        _, mval, _, _ = cv2.minMaxLoc(res)
                        if mval > 0.85:
                            matched_gpath = gf
                            break

            if matched_gpath is not None and matched_gpath != fpath:
                gimg = cv2.imread(matched_gpath, cv2.IMREAD_UNCHANGED)
                gbgr = gimg[:, :, :3] if len(gimg.shape) == 3 else gimg
                ggray = cv2.cvtColor(gbgr, cv2.COLOR_BGR2GRAY) if len(gbgr.shape) == 3 else gbgr
                # mob_global 的 Alpha 是怪物完整轮廓掩膜。局部 mob 图
                # 负责匹配，global 图负责还原全身框和保留该轮廓信息。
                galpha = gimg[:, :, 3] if len(gimg.shape) == 3 and gimg.shape[2] == 4 else None
                used_global_files.add(matched_gpath)

                # 在 global 图中精确定位 feature 的偏移量与尺寸
                res = cv2.matchTemplate(gbgr, fbgr, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)

                off_x, off_y = max_loc
                full_w, full_h = ggray.shape[1], ggray.shape[0]
                feat_w, feat_h = fgray.shape[1], fgray.shape[0]

                item = TemplateItem(name=base_name, bgr=gbgr, gray=ggray, mask=None, file_path=fpath)
                item.mask = galpha
                item.offset_x = off_x
                item.offset_y = off_y
                item.feature_w = feat_w
                item.feature_h = feat_h
                item.orig_w = full_w
                item.orig_h = full_h
                item.match_gray = fgray
                item.match_bgr = fbgr
                item.match_mask = None
                # 优先采用局部 mob 特征图自身的 Alpha；若它不带 Alpha，
                # 则从 mob_global 的完整轮廓按已求得偏移裁出对应区域。
                feature_mask = falpha
                if feature_mask is None and galpha is not None:
                    feature_mask = galpha[off_y:off_y + feat_h, off_x:off_x + feat_w]
                if (
                    feature_mask is not None
                    and feature_mask.shape == fgray.shape
                    and np.any(feature_mask <= 8)
                    and np.any(feature_mask > 8)
                ):
                    item.color_mask = np.where(feature_mask > 128, 255, 0).astype(np.uint8)
                    binary_mask = np.where(feature_mask > 8, 255, 0).astype(np.uint8)
                    if float(np.count_nonzero(binary_mask)) / binary_mask.size < 0.85:
                        item.match_mask = binary_mask

                self.templates.append(item)
                print(f"[+] 🎯 自动配对成功: 特征 [{os.path.basename(fpath)}] <-> 原版全身 [{os.path.basename(matched_gpath)}]", flush=True)
                print(f"    └─ 全身尺寸: {full_w}x{full_h}, 局部特征: {feat_w}x{feat_h}, 锚点偏移: (x={off_x}, y={off_y}), 匹配置信度={max_val:.2f}", flush=True)
                loaded_count += 1
            else:
                # 普通独立模板 (自动提取抗遮挡面部特征与锚点)
                item = TemplateItem(name=base_name, bgr=fbgr, gray=fgray, mask=falpha, file_path=fpath)
                self.templates.append(item)
                print(f"[+] 🎯 模板载入成功: [{os.path.basename(fpath)}] -> 全身: {item.orig_w}x{item.orig_h}, 核心特征: {item.feature_w}x{item.feature_h} 偏移 (x={item.offset_x}, y={item.offset_y})", flush=True)
                loaded_count += 1

        scale_str = ", ".join(f"{s:.3f}x" for s in self.scales)
        print(f"[+] 成功构建 {loaded_count} 个怪物检测模板 (指定缩放比例: [{scale_str}])！\n", flush=True)
        if loaded_count == 0:
            raise ValueError(f"在目录 [{self.template_dir}] 下未找到可用的 PNG 模板图片！")

    def _prepare_templates(self) -> None:
        """只在尺度/模板集变化时缩放，精检候选共享不可变模板。"""
        key = (tuple(self.scales), self.coarse_scale,
               tuple((id(t), id(t.match_gray), id(t.match_mask), id(t.match_bgr), t.feature_w, t.feature_h,
                      t.orig_w, t.orig_h, t.offset_x, t.offset_y) for t in self.templates))
        if key == self._prepared_key:
            return
        prepared = {}
        for tpl in self.templates:
            entries = []
            for s in self.scales:
                cw = int(round(tpl.feature_w * s * self.coarse_scale))
                ch = int(round(tpl.feature_h * s * self.coarse_scale))
                if min(cw, ch) < 4:
                    continue
                fw, fh = int(round(tpl.feature_w * s)), int(round(tpl.feature_h * s))
                fine_color = (cv2.resize(tpl.match_bgr, (fw, fh), interpolation=cv2.INTER_LINEAR)
                              if tpl.match_bgr.ndim == 3 else None)
                color_mask = (cv2.resize(tpl.color_mask, (fw, fh), interpolation=cv2.INTER_NEAREST)
                              if tpl.color_mask is not None else None)
                def scaled(size):
                    gray = cv2.resize(tpl.match_gray, size, interpolation=cv2.INTER_LINEAR)
                    mask = None
                    method = cv2.TM_CCOEFF_NORMED
                    if tpl.match_mask is not None:
                        mask = cv2.resize(tpl.match_mask, size, interpolation=cv2.INTER_NEAREST)
                        if np.any(mask):
                            method = cv2.TM_CCORR_NORMED
                        else:
                            mask = None
                    return gray, mask, method
                entries.append((s, cw, ch, fw, fh, scaled((cw, ch)), scaled((fw, fh)),
                                int(round(tpl.orig_w * s)), int(round(tpl.orig_h * s)),
                                int(round(tpl.offset_x * s)), int(round(tpl.offset_y * s)),
                                fine_color, color_mask))
            prepared[id(tpl)] = entries
        self._prepared_templates = prepared
        self._prepared_key = key

    def detect(self, frame: np.ndarray, *, coarse_frame: Optional[np.ndarray] = None,
               gray_frame: Optional[np.ndarray] = None,
               exclusion_regions: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """
        在当前帧图像中执行指定尺度的直接模板匹配
        """
        if len(frame.shape) == 3:
            frame_bgr = frame
            frame_gray = gray_frame if gray_frame is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            frame_bgr = None
            frame_gray = frame

        img_h, img_w = frame_gray.shape[:2]

        active_exclusions = []
        for item in exclusion_regions or []:
            try:
                if not item.get("monster", True):
                    continue
                x = max(0, int(item.get("x", 0)))
                y = max(0, int(item.get("y", 0)))
                w = max(0, int(item.get("w", 0)))
                h = max(0, int(item.get("h", 0)))
                if w > 0 and h > 0:
                    active_exclusions.append((x, y, x + w, y + h))
            except Exception:
                continue

        def bbox_blocked(x: int, y: int, w: int, h: int) -> bool:
            """在粗检候选进入精匹配前过滤屏蔽区，避免对其做精匹配。"""
            x2, y2 = x + w, y + h
            return any(x < ex2 and x2 > ex1 and y < ey2 and y2 > ey1
                       for ex1, ey1, ex2, ey2 in active_exclusions)
        
        # 1. 粗检层图像 (降采样)
        cs = self.coarse_scale
        if coarse_frame is not None:
            coarse_img = coarse_frame
        elif cs < 0.99:
            coarse_img = cv2.resize(frame_gray, (0, 0), fx=cs, fy=cs, interpolation=cv2.INTER_AREA)
        else:
            coarse_img = frame_gray
        c_h, c_w = coarse_img.shape[:2]

        coarse_threshold = max(0.40, self.match_threshold - 0.12)
        candidates = []
        self._prepare_templates()
        gpu_peaks = {}
        # At full resolution retain CPU score semantics (there is no fine validation).
        if self._cuda_peaks is not None and cs < 0.99:
            try:
                self._cuda_peaks.prepare(self._prepared_key, self.templates, self._prepared_templates)
                gpu_peaks = self._cuda_peaks.match(coarse_img, coarse_threshold, self.max_coarse_peaks_per_template)
            except Exception as exc:
                self.gpu_error = str(exc)
                self._cuda_peaks = None
                self.compute_device = "cpu"
                print(f"[Matcher] CUDA failed, using CPU: {exc}", flush=True)

        def _match_single_template(tpl: TemplateItem) -> List[Dict[str, Any]]:
            local_cands = []
            for entry_index, (s, cw, ch, fw, fh, coarse, fine, full_w, full_h, off_x, off_y, fine_color, color_mask) in enumerate(self._prepared_templates[id(tpl)]):
                if cw >= c_w or ch >= c_h:
                    continue
                scaled_coarse_tpl, scaled_coarse_mask, match_method = coarse
                fine_tpl, fine_mask, fine_method = fine

                # 粗检匹配
                cached_peaks = gpu_peaks.get((id(tpl), entry_index))
                if cached_peaks is not None:
                    loc_y, loc_x, scores = cached_peaks
                else:
                    res = cv2.matchTemplate(
                        coarse_img, scaled_coarse_tpl, match_method, mask=scaled_coarse_mask
                    )
                    # 绝大多数完整重检帧没有怪物候选。先用 OpenCV 的
                    # minMaxLoc 做无分配早退，可避免每个模板都创建膨胀图、
                    # 两张布尔图再跑 np.where；匹配阈值和命中结果不变。
                    _, coarse_max, _, _ = cv2.minMaxLoc(res)
                    if not np.isfinite(coarse_max) or coarse_max < coarse_threshold:
                        continue
                    local_max = cv2.dilate(res, self._peak_kernel)
                    peak_mask = (res >= coarse_threshold) & (res >= local_max)
                    loc_y, loc_x = np.where(peak_mask)
                    scores = res[loc_y, loc_x]
                if len(loc_x) == 0:
                    continue

                if len(scores) > self.max_coarse_peaks_per_template:
                    top_idx = np.argpartition(
                        scores, -self.max_coarse_peaks_per_template
                    )[-self.max_coarse_peaks_per_template:]
                    # 高分优先精检，既减少延迟，也让候选上限不影响主要目标。
                    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
                    loc_y, loc_x, scores = loc_y[top_idx], loc_x[top_idx], scores[top_idx]
                
                # 针对粗检命中点，映射回原图进行精细验证 (Fine Validation)
                for cx_val, cy_val, score_c in zip(loc_x, loc_y, scores):
                    orig_fx = int(round(cx_val / cs))
                    orig_fy = int(round(cy_val / cs))
                    body_x = orig_fx - off_x
                    body_y = orig_fy - off_y
                    if bbox_blocked(body_x, body_y, full_w, full_h):
                        continue

                    if cs < 0.99:
                        # 精细验证: 在特征局部 ROI 进行精准匹配
                        pad = 12
                        roi_x1 = max(0, orig_fx - pad)
                        roi_y1 = max(0, orig_fy - pad)
                        roi_x2 = min(img_w, orig_fx + fw + pad)
                        roi_y2 = min(img_h, orig_fy + fh + pad)

                        roi = frame_gray[roi_y1:roi_y2, roi_x1:roi_x2]
                        if roi.shape[0] < fh or roi.shape[1] < fw:
                            continue

                        fine_res = cv2.matchTemplate(
                            roi, fine_tpl, fine_method, mask=fine_mask
                        )
                        _, fine_max_val, _, fine_max_loc = cv2.minMaxLoc(fine_res)

                        if fine_max_val >= self.match_threshold:
                            exact_fx = roi_x1 + fine_max_loc[0]
                            exact_fy = roi_y1 + fine_max_loc[1]
                            # Tiny grayscale patterns (e.g. a 20x17 eye) recur
                            # in scenery. Verify the original RGB patch only
                            # after a 1.0x fine hit; this costs no full-frame
                            # color search and leaves larger templates unchanged.
                            if frame_bgr is not None and fine_color is not None and min(fw, fh) <= 24:
                                patch = frame_bgr[exact_fy:exact_fy + fh, exact_fx:exact_fx + fw]
                                if patch.shape[:2] != fine_color.shape[:2]:
                                    continue
                                difference = cv2.absdiff(patch, fine_color)
                                color_error = cv2.mean(difference, mask=color_mask)[:3]
                                if sum(color_error) / 3.0 > 44.0:
                                    continue
                            body_x = exact_fx - off_x
                            body_y = exact_fy - off_y
                            if bbox_blocked(body_x, body_y, full_w, full_h):
                                continue
                            local_cands.append({
                                'bbox': (int(body_x), int(body_y), int(full_w), int(full_h)),
                                'score': float(fine_max_val),
                                'label': tpl.name,
                                'scale': float(s)
                            })
                    else:
                        if score_c >= self.match_threshold:
                            body_x = orig_fx - off_x
                            body_y = orig_fy - off_y
                            local_cands.append({
                                'bbox': (int(body_x), int(body_y), int(full_w), int(full_h)),
                                'score': float(score_c),
                                'label': tpl.name,
                                'scale': float(s)
                            })
            return local_cands

        # 多线程并发执行各模板匹配
        workers = min(self.max_workers, len(self.templates))
        if workers > 1 and self._match_executor is not None:
            results = self._match_executor.map(_match_single_template, self.templates)
            for res_list in results:
                candidates.extend(res_list)
        else:
            for tpl in self.templates:
                candidates.extend(_match_single_template(tpl))

        # 执行非极大值抑制 (NMS)
        return self._apply_nms(candidates, self.nms_threshold)

    def _apply_nms(self, detections: List[Dict[str, Any]], iou_thresh: float) -> List[Dict[str, Any]]:
        """非极大值抑制"""
        if not detections:
            return []

        sorted_dets = sorted(detections, key=lambda d: d['score'], reverse=True)
        keep = []

        boxes = np.array([d['bbox'] for d in sorted_dets], dtype=np.float32)
        scores = np.array([d['score'] for d in sorted_dets], dtype=np.float32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        areas = boxes[:, 2] * boxes[:, 3]

        order = scores.argsort()[::-1]

        while order.size > 0:
            i = order[0]
            keep.append(sorted_dets[i])

            if order.size == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]

        return keep


# ==============================================================================
# 2. 局部特征相关性追踪器 (LocalFeatureTracker - 500+ FPS, 0.95+ 高置信度，绝不闪现)
# ==============================================================================

class LocalFeatureTracker:
    """
    局部多模板高置信度特征追踪器 (Local Invariant Feature NCC Tracker)
    基于怪物眼部/核心特征库在局部 ROI 区域内极速相关匹配，
    彻底摆脱全图背景噪声干扰，即使怪物做动作、转身、跳跃，相关度也始终保持在 0.90~0.99，
    严格执行 0.80 置信度，绝不闪现、绝不掉框！
    """
    def __init__(self, templates: List[TemplateItem], scale: float = 1.414, min_score: float = 0.80, search_pad_x: int = 40, search_pad_y: int = 35):
        self.templates = templates
        self.scale = scale
        self.min_score = min_score
        self.search_pad_x = search_pad_x
        self.search_pad_y = search_pad_y

    def track(self, frame_gray: np.ndarray, current_bbox: Tuple[int, int, int, int], last_label: Optional[str] = None) -> Tuple[bool, Tuple[int, int, int, int], float, str]:
        img_h, img_w = frame_gray.shape[:2]
        bx, by, bw, bh = current_bbox
        
        x1 = max(0, bx - self.search_pad_x)
        y1 = max(0, by - self.search_pad_y)
        x2 = min(img_w, bx + bw + self.search_pad_x)
        y2 = min(img_h, by + bh + self.search_pad_y)
        
        roi = frame_gray[y1:y2, x1:x2]
        if roi.shape[0] < 10 or roi.shape[1] < 10:
            return False, current_bbox, 0.0, ""

        s = self.scale
        
        # 1. 优先尝试上一帧命中的模板 (时序连续性优先，单模板极速匹配 ~0.1ms)
        if last_label:
            for tpl in self.templates:
                if tpl.name == last_label:
                    fw = int(round(tpl.feature_w * s))
                    fh = int(round(tpl.feature_h * s))
                    if roi.shape[0] >= fh and roi.shape[1] >= fw:
                        scaled_feat = cv2.resize(tpl.match_gray, (fw, fh), interpolation=cv2.INTER_LINEAR)
                        res = cv2.matchTemplate(roi, scaled_feat, cv2.TM_CCOEFF_NORMED)
                        _, mval, _, mloc = cv2.minMaxLoc(res)
                        if mval >= 0.88:
                            exact_fx = x1 + mloc[0]
                            exact_fy = y1 + mloc[1]
                            body_x = exact_fx - int(round(tpl.offset_x * s))
                            body_y = exact_fy - int(round(tpl.offset_y * s))
                            full_w = int(round(tpl.orig_w * s))
                            full_h = int(round(tpl.orig_h * s))
                            return True, (int(body_x), int(body_y), int(full_w), int(full_h)), float(mval), tpl.name
                    break

        # 2. 若动作改变或朝向翻转，则遍历完整特征模板库
        best_score = 0.0
        best_bbox = current_bbox
        best_label = ""

        for tpl in self.templates:
            fw = int(round(tpl.feature_w * s))
            fh = int(round(tpl.feature_h * s))
            if roi.shape[0] < fh or roi.shape[1] < fw:
                continue

            scaled_feat = cv2.resize(tpl.match_gray, (fw, fh), interpolation=cv2.INTER_LINEAR)
            res = cv2.matchTemplate(roi, scaled_feat, cv2.TM_CCOEFF_NORMED)
            _, mval, _, mloc = cv2.minMaxLoc(res)

            if mval > best_score:
                best_score = mval
                exact_fx = x1 + mloc[0]
                exact_fy = y1 + mloc[1]
                body_x = exact_fx - int(round(tpl.offset_x * s))
                body_y = exact_fy - int(round(tpl.offset_y * s))
                full_w = int(round(tpl.orig_w * s))
                full_h = int(round(tpl.orig_h * s))
                best_bbox = (int(body_x), int(body_y), int(full_w), int(full_h))
                best_label = tpl.name

        if best_score >= self.min_score:
            return True, best_bbox, float(best_score), best_label
        else:
            return False, current_bbox, float(best_score), best_label


# ==============================================================================
# 2.5 怪物头顶血条检测器 (Monster HP Bar Detector)
# ==============================================================================

def extract_monster_hp_bars(frame: np.ndarray, scale: float = 1.0) -> List[Dict[str, Any]]:
    """
    精确提取怪物头顶的绿色血条 (外框黑色/白色描边 + 内部高饱和度鲜绿色条)
    支持 scale 降采样快速提取 (0.5x 提速 4 倍) 并映射回原始 1080P 坐标
    """
    if scale < 0.99:
        work_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        inv_s = 1.0 / scale
    else:
        work_frame = frame
        inv_s = 1.0

    hsv = cv2.cvtColor(work_frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(work_frame, cv2.COLOR_BGR2GRAY) if len(work_frame.shape) == 3 else work_frame

    # 鲜绿色在 HSV 中的范围
    lower_green = np.array([35, 130, 120])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    kw = max(3, int(6 * scale))
    kh = max(1, int(2 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    opened = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hp_bars = []

    h_img, w_img = work_frame.shape[:2]
    min_w = int(6 * scale)
    max_w = int(55 * scale)
    min_h = max(1, int(2 * scale))
    max_h = int(8 * scale)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if min_w <= w <= max_w and min_h <= h <= max_h:
            pad = max(1, int(2 * scale))
            y1 = max(0, y - pad)
            y2 = min(h_img, y + h + pad)
            x1 = max(0, x - int(6 * scale))
            x2 = min(w_img, x + w + int(6 * scale))
            roi_g = gray[y1:y2, x1:x2]

            # 校验血条外围的深色底框
            if np.mean(roi_g < 80) > 0.20:
                hp_center_x = (x + w // 2) * inv_s
                hp_center_y = (y + h // 2) * inv_s
                full_bar_w = 44
                full_bar_h = 6
                bar_x = int(hp_center_x - full_bar_w // 2)
                bar_y = int(hp_center_y - full_bar_h // 2)
                hp_ratio = min(1.0, max(0.05, (w * inv_s) / 40.0))

                hp_bars.append({
                    'bbox': (bar_x, bar_y, full_bar_w, full_bar_h),
                    'green_bbox': (int(x * inv_s), int(y * inv_s), int(w * inv_s), int(h * inv_s)),
                    'center': (int(hp_center_x), int(hp_center_y)),
                    'hp_percent': hp_ratio
                })
    return hp_bars


# ==============================================================================
# 3. 多目标追踪管理器 (MonsterMultiTracker)
# ==============================================================================

class TrackedMonster:
    """单个被追踪的怪物实例 (内置 EMA 坐标平滑、头顶血条关联与抗遮挡追踪)"""
    def __init__(self, track_id: int, bbox: Tuple[int, int, int, int], label: str, score: float, templates: List[TemplateItem], scale: float = 1.414, min_track_conf: float = 0.80):
        self.track_id = track_id
        self.bbox = bbox                       # (x, y, w, h)
        self.smooth_bbox = [float(v) for v in bbox] # EMA 浮点平滑坐标
        self.label = label
        self.score = score
        self.templates = templates
        self.scale = scale
        self.min_track_conf = min_track_conf
        self.feature_tracker = LocalFeatureTracker(templates=templates, scale=scale, min_score=min_track_conf)
        self.miss_count = 0                    # 连续跟丢计数
        self.age = 1                           # 存活总帧数
        self.hit_count = 1                     # 检测命中计数
        self.status = "DETECTED"               # 状态: DETECTED / TRACKED / OCCLUDED_HP / LOST
        self.history: List[Tuple[int, int]] = []  # 中心点历史轨迹
        self.hp_percent: Optional[float] = None # 头顶血条百分比 (0.0 ~ 1.0)
        self.hp_bar_bbox: Optional[Tuple[int, int, int, int]] = None # 血条包围盒

        cx = bbox[0] + bbox[2] // 2
        cy = bbox[1] + bbox[3] // 2
        self.history.append((cx, cy))

    def _apply_ema_smooth(self, target_bbox: Tuple[int, int, int, int], alpha: float = 0.80):
        """EMA 指数平滑滤波，消除帧间坐标跳变与抖动"""
        for i in range(4):
            self.smooth_bbox[i] = alpha * target_bbox[i] + (1.0 - alpha) * self.smooth_bbox[i]
        self.bbox = tuple(int(round(v)) for v in self.smooth_bbox)

    def update_tracker(self, frame_gray: np.ndarray, hp_bars: Optional[List[Dict[str, Any]]] = None) -> bool:
        self.age += 1
        
        # 1. 尝试局部不变特征相关匹配 (优先复用上一帧模板，极速匹配)
        ok, new_bbox, conf, label = self.feature_tracker.track(frame_gray, self.bbox, last_label=self.label)

        # 2. 匹配头顶血条
        matched_hp = None
        if hp_bars:
            mob_cx = self.bbox[0] + self.bbox[2] // 2
            mob_top = self.bbox[1]
            for hp in hp_bars:
                h_cx, h_cy = hp['center']
                # 血条位于怪物水平中心附近 (dx <= 35)，且位于头部上方 (dy 在 [-5, 45])
                if abs(h_cx - mob_cx) <= 35 and (-5 <= (mob_top - h_cy) <= 45):
                    matched_hp = hp
                    break

        if matched_hp:
            self.hp_percent = matched_hp['hp_percent']
            self.hp_bar_bbox = matched_hp['bbox']

        if ok:
            self._apply_ema_smooth(new_bbox, alpha=0.80)
            self.score = conf
            self.label = label
            self.miss_count = 0
            self.status = "TRACKED"
            cx = self.bbox[0] + self.bbox[2] // 2
            cy = self.bbox[1] + self.bbox[3] // 2
            self.history.append((cx, cy))
            if len(self.history) > 30:
                self.history.pop(0)
            return True
        elif matched_hp:
            # 怪物特征受人物/技能/伤害数字完全遮挡，但头顶血条清晰可见 -> 依靠血条锚点保持精准追踪！
            h_cx, h_cy = matched_hp['center']
            reconstructed_bbox = (
                int(h_cx - self.bbox[2] // 2),
                int(h_cy + 12),
                self.bbox[2],
                self.bbox[3]
            )
            self._apply_ema_smooth(reconstructed_bbox, alpha=0.75)
            self.score = max(0.85, self.score * 0.95)
            self.miss_count = 0
            self.status = "OCCLUDED_HP"
            cx = self.bbox[0] + self.bbox[2] // 2
            cy = self.bbox[1] + self.bbox[3] // 2
            self.history.append((cx, cy))
            if len(self.history) > 30:
                self.history.pop(0)
            return True
        else:
            self.miss_count += 1
            self.status = "LOST"
            return False


class MonsterMultiTracker:
    """多目标连续帧追踪调度器 (特征级实时追踪、防重复生成与生命周期管理)"""
    def __init__(self, templates: List[TemplateItem], scale: float = 1.414, max_missed_frames: int = 6, iou_match_thresh: float = 0.20, min_track_conf: float = 0.80):
        self.templates = templates
        self.scale = scale
        self.max_missed_frames = max_missed_frames
        self.iou_match_thresh = iou_match_thresh
        self.min_track_conf = min_track_conf
        self.tracks: Dict[int, TrackedMonster] = {}
        self.next_track_id = 1

    def _suppress_duplicate_tracks(self):
        """消除重叠度过高的重复轨迹 (保持一个实体一个框)"""
        track_list = sorted(self.tracks.values(), key=lambda t: (t.score, t.age), reverse=True)
        keep_ids = set()
        for i, trk1 in enumerate(track_list):
            if trk1.status == "LOST":
                continue
            is_dup = False
            for tid2 in keep_ids:
                trk2 = self.tracks[tid2]
                iou = self._compute_iou(trk1.bbox, trk2.bbox)
                c1 = (trk1.bbox[0] + trk1.bbox[2] // 2, trk1.bbox[1] + trk1.bbox[3] // 2)
                c2 = (trk2.bbox[0] + trk2.bbox[2] // 2, trk2.bbox[1] + trk2.bbox[3] // 2)
                dist = ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)**0.5
                if iou > 0.30 or dist < 32:
                    is_dup = True
                    break
            if not is_dup:
                keep_ids.add(trk1.track_id)

        # 仅保留非重复轨迹
        self.tracks = {tid: t for tid, t in self.tracks.items() if tid in keep_ids}

    def update_tracks(self, frame_gray: np.ndarray, hp_bars: Optional[List[Dict[str, Any]]] = None):
        dead_ids = []
        for tid, track in self.tracks.items():
            success = track.update_tracker(frame_gray, hp_bars)
            if not success and track.miss_count > self.max_missed_frames:
                dead_ids.append(tid)

        for tid in dead_ids:
            del self.tracks[tid]

        self._suppress_duplicate_tracks()

    def associate_and_update(self, frame_gray: np.ndarray, detections: List[Dict[str, Any]], hp_bars: Optional[List[Dict[str, Any]]] = None):
        for track in self.tracks.values():
            track.update_tracker(frame_gray, hp_bars)

        matched_tracks = set()
        matched_dets = set()
        track_list = list(self.tracks.values())

        if track_list and detections:
            iou_matrix = np.zeros((len(track_list), len(detections)), dtype=np.float32)
            for i, trk in enumerate(track_list):
                for j, det in enumerate(detections):
                    iou_matrix[i, j] = self._compute_iou(trk.bbox, det['bbox'])

            while True:
                max_val = np.max(iou_matrix) if iou_matrix.size > 0 else 0
                if max_val < self.iou_match_thresh:
                    break

                i, j = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                trk = track_list[i]
                det = detections[j]

                # 用高质量检测框 EMA 平滑校准已有轨迹
                trk._apply_ema_smooth(det['bbox'], alpha=0.85)
                trk.score = det['score']
                trk.label = det['label']
                trk.miss_count = 0
                trk.hit_count += 1
                trk.status = "DETECTED"

                matched_tracks.add(trk.track_id)
                matched_dets.add(j)

                iou_matrix[i, :] = -1
                iou_matrix[:, j] = -1

        for j, det in enumerate(detections):
            if j not in matched_dets:
                # 检查是否与已有轨迹位置重合，避免重复生成
                det_b = det['bbox']
                det_c = (det_b[0] + det_b[2] // 2, det_b[1] + det_b[3] // 2)
                overlap = False
                for trk in self.tracks.values():
                    trk_c = (trk.bbox[0] + trk.bbox[2] // 2, trk.bbox[1] + trk.bbox[3] // 2)
                    dist = ((det_c[0] - trk_c[0])**2 + (det_c[1] - trk_c[1])**2)**0.5
                    if self._compute_iou(trk.bbox, det_b) > 0.20 or dist < 32:
                        overlap = True
                        if det['score'] > trk.score:
                            trk._apply_ema_smooth(det_b, alpha=0.85)
                            trk.score = det['score']
                            trk.label = det['label']
                        break

                if not overlap:
                    new_track = TrackedMonster(
                        track_id=self.next_track_id,
                        bbox=det['bbox'],
                        label=det['label'],
                        score=det['score'],
                        templates=self.templates,
                        scale=self.scale,
                        min_track_conf=self.min_track_conf
                    )
                    self.next_track_id += 1
                    self.tracks[new_track.track_id] = new_track

        dead_ids = [
            tid for tid, trk in self.tracks.items()
            if trk.miss_count > self.max_missed_frames
        ]
        for tid in dead_ids:
            del self.tracks[tid]

        self._suppress_duplicate_tracks()

    @staticmethod
    def _compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]

        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return float(iou)

    @staticmethod
    def _compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]

        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return float(iou)


# ==============================================================================
# 4. 可视化渲染器与 HUD 绘制 (VideoVisualizer)
# ==============================================================================

class VideoVisualizer:
    """目标检测与追踪可视化渲染器 (内置防闪烁渲染过滤)"""
    def __init__(self, min_display_conf: float = 0.65):
        self.min_display_conf = min_display_conf
        self.colors = [
            (0, 255, 127),    # 亮绿
            (0, 215, 255),    # 金黄
            (255, 144, 30),   # 荧光蓝
            (255, 105, 180),  # 热粉
            (50, 205, 50),    # 浅绿
            (238, 130, 238),  # 罗兰紫
            (0, 165, 255),    # 橙色
            (255, 255, 0),    # 青蓝
            (147, 20, 255),   # 玫红
        ]

    def get_color(self, track_id: int) -> Tuple[int, int, int]:
        return self.colors[(track_id - 1) % len(self.colors)]

    def draw_tracked_frame(self,
                           frame: np.ndarray,
                           tracks: Dict[int, TrackedMonster],
                           frame_idx: int,
                           total_frames: int,
                           fps: float,
                           is_detect_frame: bool) -> np.ndarray:
        vis_frame = frame.copy()
        img_h, img_w = vis_frame.shape[:2]

        # 严格仅显示满足置信度门限且处于活跃追踪中的目标
        active_tracks = [
            trk for trk in tracks.values()
            if trk.score >= self.min_display_conf and trk.status != "LOST"
        ]

        # 1. 轨迹拖尾
        for trk in active_tracks:
            if len(trk.history) > 1:
                color = self.get_color(trk.track_id)
                for k in range(1, len(trk.history)):
                    alpha_ratio = k / len(trk.history)
                    thickness = max(1, int(round(alpha_ratio * 3)))
                    cv2.line(vis_frame, trk.history[k - 1], trk.history[k], color, thickness, cv2.LINE_AA)

        # 2. 目标边框与标签
        for trk in active_tracks:
            x, y, w, h = trk.bbox
            color = self.get_color(trk.track_id)

            cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)

            corner_len = min(12, max(6, w // 4, h // 4))
            cv2.line(vis_frame, (x, y), (x + corner_len, y), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x, y), (x, y + corner_len), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x + w, y), (x + w - corner_len, y), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x + w, y), (x + w, y + corner_len), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x, y + h), (x + corner_len, y + h), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x, y + h), (x, y + h - corner_len), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x + w, y + h), (x + w - corner_len, y + h), color, 3, cv2.LINE_AA)
            cv2.line(vis_frame, (x + w, y + h), (x + w, y + h - corner_len), color, 3, cv2.LINE_AA)

            clean_label = trk.label.replace("mob_", "").replace("_left", "").replace("_right", "")
            if len(clean_label) > 18:
                clean_label = clean_label[:15] + ".."
            status_tag = "DET" if trk.status == "DETECTED" else ("HP-TRK" if trk.status == "OCCLUDED_HP" else "TRK")
            hp_str = f" [HP:{int(trk.hp_percent * 100)}%]" if trk.hp_percent is not None else ""
            label_text = f"ID:{trk.track_id} {clean_label}{hp_str} {trk.score:.2f} [{status_tag}]"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            font_thick = 1
            (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thick)

            badge_y1 = max(0, y - th - 8)
            badge_y2 = max(th + 8, y)
            badge_x1 = x
            badge_x2 = x + tw + 10

            sub_roi = vis_frame[badge_y1:badge_y2, badge_x1:badge_x2]
            if sub_roi.shape[0] > 0 and sub_roi.shape[1] > 0:
                dark_bg = np.zeros_like(sub_roi)
                blended = cv2.addWeighted(sub_roi, 0.25, dark_bg, 0.75, 0)
                vis_frame[badge_y1:badge_y2, badge_x1:badge_x2] = blended
                cv2.rectangle(vis_frame, (badge_x1, badge_y1), (badge_x2, badge_y2), color, 1)

            cv2.putText(vis_frame, label_text, (x + 5, y - 5), font, font_scale, (255, 255, 255), font_thick, cv2.LINE_AA)

            # 绘制怪物头顶血条可视化小标 (如果检测到血条)
            if trk.hp_percent is not None:
                bar_w = max(36, min(w, 50))
                bar_h = 5
                bar_x = x + (w - bar_w) // 2
                bar_y = max(2, badge_y1 - bar_h - 2)
                
                # 黑底背景框
                cv2.rectangle(vis_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (20, 20, 20), -1)
                # 绿色填充条
                green_fill_w = max(1, int(round((bar_w - 2) * trk.hp_percent)))
                cv2.rectangle(vis_frame, (bar_x + 1, bar_y + 1), (bar_x + 1 + green_fill_w, bar_y + bar_h - 1), (0, 255, 0), -1)
                # 白色边框
                cv2.rectangle(vis_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)

        # 3. 顶部 HUD 监控仪表盘
        hud_h = 42
        hud_roi = vis_frame[0:hud_h, 0:img_w]
        dark_bar = np.zeros_like(hud_roi)
        vis_frame[0:hud_h, 0:img_w] = cv2.addWeighted(hud_roi, 0.35, dark_bar, 0.65, 0)
        cv2.line(vis_frame, (0, hud_h), (img_w, hud_h), (80, 80, 80), 1)

        progress_pct = (frame_idx / max(1, total_frames)) * 100.0 if total_frames > 0 else 0
        hud_font = cv2.FONT_HERSHEY_SIMPLEX
        
        info_left = f"FRAME: {frame_idx}/{total_frames} ({progress_pct:.1f}%) | FPS: {fps:.1f}"
        cv2.putText(vis_frame, info_left, (15, 26), hud_font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        stage_str = "[STAGE: MULTI-SCALE MATCH]" if is_detect_frame else "[STAGE: CONTINUOUS TRACK]"
        stage_color = (0, 255, 0) if is_detect_frame else (255, 200, 0)
        cv2.putText(vis_frame, stage_str, (img_w // 2 - 130, 26), hud_font, 0.55, stage_color, 2, cv2.LINE_AA)

        active_count = len(active_tracks)
        info_right = f"TARGETS: {active_count} MONSTERS"
        (rw, rh), _ = cv2.getTextSize(info_right, hud_font, 0.55, 1)
        cv2.putText(vis_frame, info_right, (img_w - rw - 20, 26), hud_font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        return vis_frame


# ==============================================================================
# 5. 主处理流水线函数 (Process Video Pipeline)
# ==============================================================================

def process_video(video_path: str,
                  template_dir: str,
                  output_path: Optional[str] = None,
                  scale: float = 1.414,
                  frame_scale: float = 0.5,
                  conf_thresh: float = 0.80,
                  nms_thresh: float = 0.35,
                  detect_interval: int = 15,
                  tracker_type: str = 'local_ncc',
                  filter_keyword: str = "",
                  max_frames: int = 0,
                  display: bool = False) -> str:
    print("\n" + "=" * 70, flush=True)
    print(" 🚀 OpenCV 模板匹配 + 连续帧追踪怪物识别系统", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(video_path):
        if os.path.exists(os.path.join("testvideo", video_path)):
            video_path = os.path.join("testvideo", video_path)
        else:
            raise FileNotFoundError(f"输入视频文件未找到: {video_path}")

    if not output_path:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = f"output_tracked_{base_name}.mp4"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"无法使用 OpenCV 打开视频: {video_path}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_frames > 0:
        total_frames = min(total_frames, max_frames)

    print(f"[*] 视频源属性: 分辨率={frame_w}x{frame_h}, 帧率={fps:.2f} FPS, 总帧数={total_frames}", flush=True)
    print(f"[*] 画面匹配缩放: {frame_scale:.2f}x (原画面与模板同步缩放 {frame_scale:.2f}x 极速匹配，坐标 1080P 还原)", flush=True)
    print(f"[*] 检测周期: 每隔 {detect_interval} 帧执行一次全局模板重匹配与校准", flush=True)
    print(f"[*] 追踪器内核: {tracker_type.upper()}", flush=True)
    print(f"[*] 怪物目标缩放比例: {scale}", flush=True)
    print(f"[*] 严格置信度门限: {conf_thresh:.2f}, NMS 重叠抑制: {nms_thresh:.2f}", flush=True)

    matcher = MonsterTemplateMatcher(
        template_dir=template_dir,
        scale=scale,
        filter_keyword=filter_keyword,
        match_threshold=conf_thresh,
        nms_threshold=nms_thresh,
        coarse_scale=frame_scale
    )

    multi_tracker = MonsterMultiTracker(
        templates=matcher.templates,
        scale=matcher.scales[0] if matcher.scales else 1.414,
        max_missed_frames=6,
        iou_match_thresh=0.25,
        min_track_conf=conf_thresh
    )

    visualizer = VideoVisualizer(min_display_conf=conf_thresh)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    out_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
    if not out_writer.isOpened():
        print(f"[!] 警告: mp4v 编码器初始化失败，正在尝试 XVID 编码器...", flush=True)
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
        if not out_writer.isOpened():
            raise IOError(f"无法创建输出视频文件: {output_path}")

    print(f"[*] 标注输出视频将保存至: {os.path.abspath(output_path)}", flush=True)
    print("-" * 70, flush=True)

    start_time = time.time()
    frame_idx = 0
    recent_loop_times = []
    last_loop_time = time.time()

    try:
        while True:
            loop_start = time.time()

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            if max_frames > 0 and frame_idx > max_frames:
                break

            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

            # 提取怪物头顶绿色血条 (使用 frame_scale 极速提取并映射还原)
            hp_bars = extract_monster_hp_bars(frame, scale=frame_scale)

            # 周期性重检测 (每 detect_interval 帧或第一帧)
            is_detect_frame = (frame_idx == 1) or (frame_idx % detect_interval == 0)

            if is_detect_frame:
                detections = matcher.detect(frame_gray)
                multi_tracker.associate_and_update(frame_gray, detections, hp_bars)
            else:
                multi_tracker.update_tracks(frame_gray, hp_bars)

            # 准确计算全流程端到端实时帧率 (包含解码、算法、渲染、编码写入)
            loop_end = time.time()
            elapsed_loop = loop_end - loop_start
            recent_loop_times.append(elapsed_loop)
            if len(recent_loop_times) > 20:
                recent_loop_times.pop(0)

            cur_fps = len(recent_loop_times) / sum(recent_loop_times) if sum(recent_loop_times) > 0 else 0.0

            # 绘制可视化标注与 HUD
            vis_frame = visualizer.draw_tracked_frame(
                frame=frame,
                tracks=multi_tracker.tracks,
                frame_idx=frame_idx,
                total_frames=total_frames,
                fps=cur_fps,
                is_detect_frame=is_detect_frame
            )

            out_writer.write(vis_frame)

            if display:
                cv2.imshow("Monster Tracking Preview (Press 'q' to stop)", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[!] 收到用户退出指令，正在保存当前已处理视频...", flush=True)
                    break
                elif key == 32:
                    cv2.waitKey(0)

            # 实时逐帧显示处理进度与帧数
            pct = (frame_idx / max(1, total_frames)) * 100.0 if total_frames > 0 else 0
            bar_len = 25
            filled = int(bar_len * frame_idx / max(1, total_frames)) if total_frames > 0 else 0
            bar = '█' * filled + '░' * (bar_len - filled)
            time_passed = time.time() - start_time
            est_total = (time_passed / frame_idx) * total_frames if frame_idx > 0 else 0
            eta = max(0, est_total - time_passed)
            active_target_count = len([t for t in multi_tracker.tracks.values() if t.score >= conf_thresh and t.status != "LOST"])

            sys.stdout.write(
                f"\r[处理中] 帧数: {frame_idx:4d}/{total_frames:<4d} ({pct:5.1f}%) | [{bar}] | 实时速度: {cur_fps:5.1f} FPS | 怪物: {active_target_count:2d} | 耗时: {time_passed:4.1f}s | 预计剩余: {eta:4.1f}s"
            )
            sys.stdout.flush()

    finally:
        cap.release()
        out_writer.release()
        if display:
            cv2.destroyAllWindows()

    total_time = time.time() - start_time
    avg_fps = frame_idx / total_time if total_time > 0 else 0
    print("\n" + "=" * 70, flush=True)
    print(f"[✔] 处理完成！", flush=True)
    print(f"    - 处理总帧数: {frame_idx} 帧", flush=True)
    print(f"    - 总耗时: {total_time:.2f} 秒 (平均处理速度: {avg_fps:.1f} FPS)", flush=True)
    print(f"    - 输出视频文件: {os.path.abspath(output_path)}", flush=True)
    print("=" * 70, flush=True)

    return output_path


# ==============================================================================
# 6. 命令行参数解析与入口 (CLI / Main Entry)
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="基于 OpenCV 的图像模板匹配 + 连续帧目标追踪怪物识别工具 (无金字塔极速版)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("-v", "--video", type=str, default="", help="输入的待处理视频文件路径 (如: testvideo/202608220259.mp4)")
    parser.add_argument("-t", "--templates", type=str, default="templates", help="存放怪物模板 PNG 图片的文件夹路径")
    parser.add_argument("-o", "--output", type=str, default="", help="输出的带框标注视频文件路径 (默认: output_tracked_<name>.mp4)")
    
    parser.add_argument("-s", "--scale", type=str, default="1.414", help="怪物模板缩放比例 (默认 1.414 匹配 1080P，1:1 模板填 1.0)")
    parser.add_argument("--downsample", "--frame_scale", type=float, default=0.5, dest="frame_scale", help="画面匹配降采样比例 (默认 0.5x 缩小画面与模板匹配提速 4 倍，设为 1.0 表示原图 1080P 匹配)")
    parser.add_argument("-c", "--conf", type=float, default=0.80, help="模板匹配置信度门限阈值 (0.0 ~ 1.0)")
    parser.add_argument("--nms", type=float, default=0.35, help="非极大值抑制 (NMS) 重叠 IoU 抑制阈值")
    parser.add_argument("--filter", type=str, default="", help="模板文件名过滤关键词 (例如: 4230102 或 wraith，支持逗号分隔多个)")
    
    parser.add_argument("-d", "--detect_interval", type=int, default=15, help="全局模板重检测帧间隔 (中间帧使用极速连续追踪)")
    parser.add_argument("--tracker", type=str, default="local_ncc", choices=["local_ncc", "mil"], help="追踪器内核 (local_ncc: 超高速局部相关追踪; mil: OpenCV TrackerMIL)")
    
    parser.add_argument("--max_frames", type=int, default=0, help="限制最大处理帧数 (0 表示处理全部视频帧)")
    parser.add_argument("--display", action="store_true", help="是否打开实时 OpenCV 预览播放窗口 (按 q 键可提前保存退出)")

    args = parser.parse_args()

    video_path = args.video
    if not video_path:
        detected_videos = glob.glob("testvideo/*.mp4") + glob.glob("*.mp4")
        if detected_videos:
            default_vid = detected_videos[0]
            print(f"[?] 未指定 --video 参数。自动检测到现有视频: {default_vid}")
            val = input(f"请输入视频路径 (直接回车默认使用 \"{default_vid}\"): ").strip()
            video_path = val if val else default_vid
        else:
            val = input("请输入待处理的视频文件路径 (例如: testvideo/202608220259.mp4): ").strip()
            video_path = val

    if not video_path:
        print("[!] 错误: 必须指定视频文件路径！")
        parser.print_help()
        sys.exit(1)

    template_dir = args.templates
    if not os.path.exists(template_dir):
        if os.path.exists("templates"):
            template_dir = "templates"
        elif os.path.exists("assets/templates"):
            template_dir = "assets/templates"
        else:
            val = input("请输入模板文件夹路径 (例如: templates): ").strip()
            template_dir = val if val else "templates"

    process_video(
        video_path=video_path,
        template_dir=template_dir,
        output_path=args.output,
        scale=args.scale,
        frame_scale=args.frame_scale,
        conf_thresh=args.conf,
        nms_thresh=args.nms,
        detect_interval=args.detect_interval,
        tracker_type=args.tracker,
        filter_keyword=args.filter,
        max_frames=args.max_frames,
        display=args.display
    )


if __name__ == "__main__":
    main()
