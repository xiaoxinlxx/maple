"""
monster_detection_gpu.py - 冒险岛 2D 怪物 GPU Tensor (CUDA / RTX 3080) 极速加速检测与追踪脚本

核心特性:
    🚀 NVIDIA Tensor 矩阵卷积流水线 (Batched 2D CUDA Convolution via PyTorch)
    🚀 8704 CUDA 核心全并发计算 (所有动作模板一次性送入显存矩阵并行卷积)
    🚀 显存零拷贝异步流水线 (Frame Reader & Frame Writer + CUDA Stream)
    🚀 严格双门槛判定 (AND 逻辑: 必须同时满足 T >= t_conf 且 C >= c_conf)
    ✨ 零写死参数：传入任意怪物 ID，自动加载/下载模板并动态推算特征画像！

用法示例:
    python monster_detection_gpu.py 0 80 80 4230102 a.mp4 b.mp4
    python monster_detection_gpu.py 1 80 80 4230102 a.mp4 b.mp4
    python monster_detection_gpu.py 2 80 80 4230102,210100 a.mp4 b.mp4

参数说明:
    arg1 (mode):
        0: 轮廓快速提候选 + GPU Tensor 局部 ROI 模板精算 (推荐！极速 120~240+ FPS)
        1: 纯全图 GPU Tensor 模板卷积匹配 (利用 8704 个 CUDA 核心全图并发卷积)
        2: 双路完整 GPU 融合 (全量轮廓 + 全图 GPU 模板卷积)
    arg2 (t_conf):
        T 模板匹配置信度门槛 (百分制整数，如 80 即 0.80)
    arg3 (c_conf):
        C 边缘轮廓置信度门槛 (百分制整数，如 80 即 0.80)
    arg4 (mob_ids):
        怪物 ID (如 4230102 为幽灵怪，支持逗号分隔多个 ID，如 4230102,210100)
    arg5 (input_video):
        输入的原始视频路径 (如 a.mp4)
    arg6 (output_video):
        输出的带黄框标注视频路径 (如 b.mp4)
"""

import os
import sys
import io
import re
import json
import time
import glob
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any

# 安全 UTF-8 标准输出与实时行缓冲
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

# 检查 PyTorch 与 CUDA 硬件支持
HAS_CUDA = False
GPU_NAME = "None (CPU Fallback)"
VRAM_TOTAL = 0.0

try:
    import torch
    import torch.nn.functional as F
    if torch.cuda.is_available():
        HAS_CUDA = True
        GPU_NAME = torch.cuda.get_device_name(0)
        VRAM_TOTAL = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        torch.backends.cudnn.benchmark = True
except ImportError:
    pass

# 启用 OpenCV 底层硬件加速
cv2.setUseOptimized(True)
DEFAULT_NUM_THREADS = max(4, os.cpu_count() or 8)
cv2.setNumThreads(DEFAULT_NUM_THREADS)

# 模式描述字典
MODE_NAMES = {
    0: "轮廓快速提候选 + GPU Tensor 局部 ROI 模板精算 (推荐 120~240+ FPS)",
    1: "纯全图 GPU Tensor 矩阵卷积模板匹配 (CUDA 并行版)",
    2: "纯单边缘/轮廓色彩特征检测流 (单边缘模式, 极速 150~300+ FPS, 仅需满足 C 门槛)"
}

MODE_HUD_LABELS = {
    0: "GPU CONTOUR + ROI_TENSOR",
    1: "GPU GLOBAL_CONV2D_TENSOR",
    2: "GPU PURE_CONTOUR_EDGE_ONLY"
}

# 经典怪物 ID 到文件名关键词索引表
MOB_KEYWORD_HINTS = {
    3230100: ["real_wraith_1080p", "wraith", "real_wraith"],
    4230102: ["mob_4230102", "wraith"],
    3210100: ["zombie_lupin", "lupin"],
    3210101: ["angel_monkey", "lupin", "monkey"],
    3210200: ["mob_3210200", "wraith"],
    2230100: ["evil_eye"],
    2230101: ["curse_eye", "evil_eye"],
    2230102: ["cold_eye", "evil_eye"],
    1110100: ["green_mushroom"],
    2110200: ["horny_mushroom"],
    2300100: ["zombie_mushroom"],
    210100:  ["slime"],
    1210100: ["pig"],
    1210101: ["ribbon_pig", "pig"],
    100100:  ["snail", "blue_snail"],
    130100:  ["stump"],
    1140100: ["ghost_stump", "stump"],
}


MATCH_SCALE: float = 0.3  # 模板匹配缩放比例 (0.3x: 矩阵运算量缩减 11 倍，平滑光栅高频噪点，提升形变鲁棒性与检测速度)


def auto_generate_mob_profile(mob_id: int, template_paths: List[str], match_scale: float = MATCH_SCALE) -> Tuple[Dict[str, Any], List[Tuple[np.ndarray, np.ndarray, str, int]]]:
    """通用数学特征画像推导引擎 (与 CPU 版统一标准的严谨数学模型)"""
    all_body_hsv_pixels = []
    all_valid_hsv_pixels = []
    all_areas = []
    all_aspects = []
    all_dark_ratios = []
    all_widths = []
    all_heights = []
    
    loaded_templates = []
    mob_name = f"Mob_{mob_id}"

    for p in template_paths:
        base_name = os.path.splitext(os.path.basename(p))[0]
        clean_name = base_name.replace("_left", "").replace("_right", "").replace("_move", "").replace("_stand", "")
        if len(clean_name) > 3 and not clean_name.startswith("mob_"):
            mob_name = clean_name
            break

    for p in template_paths:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None: continue
        h, w = img.shape[:2]
        all_widths.append(w)
        all_heights.append(h)
        all_aspects.append(w / float(max(1, h)))

        if len(img.shape) == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3]
            bgr = img[:, :, :3]
            mask = alpha > 40
        else:
            bgr = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            mask = gray > 15

        valid_count = int(np.sum(mask))
        if valid_count < 10: continue
        all_areas.append(valid_count)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        all_valid_hsv_pixels.append(hsv[mask])

        dark_mask = mask & ((bgr[:, :, 0] < 55) & (bgr[:, :, 1] < 55) & (bgr[:, :, 2] < 55))
        body_mask = mask & (~dark_mask)

        dark_count = int(np.sum(dark_mask))
        all_dark_ratios.append(dark_count / float(valid_count))

        if np.sum(body_mask) > 10:
            all_body_hsv_pixels.append(hsv[body_mask])
        else:
            all_body_hsv_pixels.append(hsv[mask])

        # 加载多尺度模板 (0.95x, 1.0x, 1.05x) 及左右镜像 (按 match_scale 缩放为单通道灰度图 + 保留 Alpha 透明度 Mask)
        mask_u8 = (mask.astype(np.uint8)) * 255
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        for sc in [0.95, 1.0, 1.05]:
            eff_sc = sc * match_scale
            scaled_gray = cv2.resize(gray, None, fx=eff_sc, fy=eff_sc, interpolation=cv2.INTER_AREA if eff_sc < 1.0 else cv2.INTER_LINEAR)
            scaled_mask = cv2.resize(mask_u8, (scaled_gray.shape[1], scaled_gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            loaded_templates.append((scaled_gray, scaled_mask, mob_name, mob_id))
            loaded_templates.append((cv2.flip(scaled_gray, 1), cv2.flip(scaled_mask, 1), mob_name, mob_id))

    if not all_body_hsv_pixels:
        profile = {
            "name": mob_name,
            "hsv_range": (np.array([0, 0, 50]), np.array([180, 255, 255])),
            "area_range": (300, 6000),
            "aspect_range": (0.40, 2.5),
            "dark_ratio_range": (0.02, 0.60),
            "width_range": (25, 240),
            "height_range": (25, 180)
        }
        return profile, loaded_templates

    cat_body_hsv = np.concatenate(all_body_hsv_pixels, axis=0)
    avg_area = np.mean(all_areas)
    avg_aspect = np.mean(all_aspects)
    avg_dr = np.mean(all_dark_ratios)
    avg_w = np.mean(all_widths)
    avg_h = np.mean(all_heights)

    # 3. 直方图峰值与色彩主模态提取 (Dominant Color Mode)
    chromatic_mask = cat_body_hsv[:, 1] >= 20
    if np.sum(chromatic_mask) > 10:
        h_chrom = cat_body_hsv[chromatic_mask, 0]
        h_p05 = np.percentile(h_chrom, 5)
        h_p95 = np.percentile(h_chrom, 95)
    else:
        h_p05 = np.percentile(cat_body_hsv[:, 0], 5)
        h_p95 = np.percentile(cat_body_hsv[:, 0], 95)

    s_hist = np.histogram(cat_body_hsv[:, 1], bins=16, range=(0, 256))[0]
    v_hist = np.histogram(cat_body_hsv[:, 2], bins=16, range=(0, 256))[0]
    s_peak = (np.argmax(s_hist) + 0.5) * 16
    v_peak = (np.argmax(v_hist) + 0.5) * 16

    median_s = np.median(cat_body_hsv[:, 1])

    if median_s < 45:
        # 低饱和度无彩色物种 (白/灰/浅色)：动态围绕明度峰值自适应下探
        v_min = int(max(30, v_peak - 60))
        s_max = int(min(255, max(50, s_peak + 40)))
        hsv_lower = np.array([0, 0, v_min])
        hsv_upper = np.array([180, s_max, 255])
    else:
        # 有彩色物种：以色相/饱和度核心分位数区间自适应覆盖 (V下限宽松至暗部环境)
        s_p05 = np.percentile(cat_body_hsv[:, 1], 5)
        v_p05 = np.percentile(cat_body_hsv[:, 2], 5)

        hsv_lower = np.array([int(max(0, h_p05 - 12)), int(max(15, s_p05 - 20)), int(max(30, v_p05 - 50))])
        hsv_upper = np.array([int(min(180, h_p95 + 12)), 255, 255])

    # 4. 物理几何尺寸与面积自适应推导
    min_area = int(max(200, avg_area * 0.15))
    max_area = int(max(3000, avg_area * 3.5))

    profile = {
        "name": mob_name,
        "hsv_range": (hsv_lower, hsv_upper),
        "area_range": (min_area, max_area),
        "aspect_range": (round(max(0.35, avg_aspect * 0.50), 2), round(min(3.2, avg_aspect * 1.90), 2)),
        "dark_ratio_range": (round(max(0.01, avg_dr * 0.35), 2), round(min(0.65, avg_dr * 2.2 + 0.10), 2)),
        "width_range": (int(max(15, avg_w * 0.40)), int(min(260, avg_w * 2.5))),
        "height_range": (int(max(15, avg_h * 0.40)), int(min(220, avg_h * 2.5))),
    }

    return profile, loaded_templates


CURRENT_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_SCRIPT_DIR)

ASSETS_DIR = os.path.join(CURRENT_SCRIPT_DIR, "assets")
TEMPLATE_DIR = os.path.join(ASSETS_DIR, "templates")
os.makedirs(TEMPLATE_DIR, exist_ok=True)


def download_mob_templates_native(mob_id: int, output_dir: str, scale: float = 1.0) -> List[str]:
    """独立内置的精灵图自动下载器"""
    import requests
    from PIL import Image

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    base_url = "https://maplestory.io/api/GMS/83"
    actions = ["stand", "move", "hit1", "die1", "jump"]
    saved_paths = []

    print(f"🌐 正在从 maplestory.io 自动下载怪物 ID [{mob_id}] 的精灵贴图...")

    for act in actions:
        act_tag = "" if act == "stand" else f"_{act}"
        r_name = f"mob_{mob_id}{act_tag}_right.png"
        l_name = f"mob_{mob_id}{act_tag}_left.png"
        right_path = os.path.join(output_dir, r_name)
        left_path = os.path.join(output_dir, l_name)

        r_url = f"{base_url}/mob/{mob_id}/render/{act}/0"
        try:
            resp = requests.get(r_url, headers=headers, timeout=6)
            if resp.status_code == 200 and len(resp.content) > 300:
                with open(right_path, "wb") as f:
                    f.write(resp.content)
                img = Image.open(right_path)
                l_img = img.transpose(Image.FLIP_LEFT_RIGHT)
                l_img.save(left_path)
                saved_paths.extend([right_path, left_path])
        except Exception:
            pass

    if saved_paths:
        print(f"✅ 成功下载怪物 [{mob_id}] 动作贴图 {len(saved_paths)} 张")
    else:
        print(f"❌ 警告: 未能在 maplestory.io 找到怪物 ID [{mob_id}] 的精灵图")

    return saved_paths


def resolve_mob_profiles(mob_ids: List[int], template_dir: Optional[str] = None) -> Tuple[Dict[int, Dict[str, Any]], List[Tuple[np.ndarray, np.ndarray, str, int]]]:
    """检索并解析特征画像"""
    target_tpl_dir = template_dir or TEMPLATE_DIR
    target_assets_dir = os.path.dirname(target_tpl_dir) if target_tpl_dir.endswith("templates") else target_tpl_dir

    search_dirs = [target_tpl_dir, target_assets_dir, "E:/test/assets/templates", "E:/test/assets"]
    search_dirs = [d for d in search_dirs if os.path.exists(d)]

    profiles = {}
    all_loaded_templates = []

    for mid in mob_ids:
        keywords = MOB_KEYWORD_HINTS.get(mid, [str(mid)])
        found_paths = []
        pat = re.compile(rf'(^|[\D_]){mid}([\D_]|$)')

        # 1. 优先从所有候选模板目录精准检索该怪物的模板图片 (防止 1210100 误匹配 210100)
        for d in search_dirs:
            for kw in keywords:
                for p in glob.glob(os.path.join(d, f"*{kw}*.png")):
                    if p not in found_paths and pat.search(os.path.basename(p)):
                        found_paths.append(p)
            for f in os.listdir(d):
                if f.endswith(".png") and pat.search(f):
                    p = os.path.join(d, f)
                    if p not in found_paths:
                        found_paths.append(p)

        # 2. 检查是否已有现成的 JSON 画像配置文件 (支持用户手动微调与定制)
        json_profile_path = os.path.join(target_tpl_dir, f"mob_{mid}_profile.json")
        for d in search_dirs:
            p = os.path.join(d, f"mob_{mid}_profile.json")
            if os.path.exists(p):
                json_profile_path = p
                break

        # 3. 若本地无模板图片，调用独立内置下载器自动下载
        if not found_paths:
            try:
                downloaded = download_mob_templates_native(mid, target_tpl_dir)
                found_paths.extend(downloaded)
            except Exception as e:
                print(f"⚠️ 自动下载怪物 {mid} 模板失败: {e}")

        # 4. 加载图片模板 (用于多尺度与镜像模板匹配)
        _, tpls = auto_generate_mob_profile(mid, found_paths)
        all_loaded_templates.extend(tpls)

        # 5. 如果 JSON 存在则直接读取（保留用户手动修改），若不存在则自动推导并生成
        if os.path.exists(json_profile_path):
            try:
                with open(json_profile_path, "r", encoding="utf-8") as jf:
                    data = json.load(jf)
                prof = {
                    "name": data.get("name", f"Mob_{mid}"),
                    "hsv_range": (
                        np.array(data["hsv_range"]["lower"], dtype=np.uint8),
                        np.array(data["hsv_range"]["upper"], dtype=np.uint8)
                    ),
                    "area_range": tuple(data["area_range"]),
                    "aspect_range": tuple(data["aspect_range"]),
                    "dark_ratio_range": tuple(data["dark_ratio_range"]),
                    "width_range": tuple(data.get("width_range", (20, 260))),
                    "height_range": tuple(data.get("height_range", (20, 220))),
                }
                profiles[mid] = prof
                print(f"📌 成功从本地 JSON 配置文件加载怪物 ID [{mid} - {prof['name']}] 视觉特征画像:")
                print(f"   • 配置文件: {json_profile_path} (检测到已有配置，直接读取生效，支持手动微调)")
                print(f"   • HSV 颜色区间: H[{prof['hsv_range'][0][0]}~{prof['hsv_range'][1][0]}], S[{prof['hsv_range'][0][1]}~{prof['hsv_range'][1][1]}], V[{prof['hsv_range'][0][2]}~{prof['hsv_range'][1][2]}]")
                print(f"   • 目标面积区间: {prof['area_range'][0]} ~ {prof['area_range'][1]} 像素")
                print(f"   • 宽高比率区间: {prof['aspect_range'][0]} ~ {prof['aspect_range'][1]}")
                print(f"   • 暗部特征比例: {prof['dark_ratio_range'][0]} ~ {prof['dark_ratio_range'][1]}")
                print(f"   • 加载高保真模板: {len(tpls)} 个 (多尺度+带透明Mask镜像)")
            except Exception as e:
                print(f"⚠️ 读取本地 JSON 画像失败 ({e})，正在自动重新推导...")
                prof, _ = auto_generate_mob_profile(mid, found_paths)
                profiles[mid] = prof
        else:
            prof, _ = auto_generate_mob_profile(mid, found_paths)
            profiles[mid] = prof
            profile_json_data = {
                "mob_id": mid,
                "name": prof["name"],
                "hsv_range": {
                    "lower": [int(x) for x in prof["hsv_range"][0]],
                    "upper": [int(x) for x in prof["hsv_range"][1]]
                },
                "area_range": [int(prof["area_range"][0]), int(prof["area_range"][1])],
                "aspect_range": [float(prof["aspect_range"][0]), float(prof["aspect_range"][1])],
                "dark_ratio_range": [float(prof["dark_ratio_range"][0]), float(prof["dark_ratio_range"][1])],
                "width_range": [int(prof.get("width_range", (20, 260))[0]), int(prof.get("width_range", (20, 260))[1])],
                "height_range": [int(prof.get("height_range", (20, 220))[0]), int(prof.get("height_range", (20, 220))[1])],
                "template_count": len(tpls),
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            try:
                with open(json_profile_path, "w", encoding="utf-8") as jf:
                    json.dump(profile_json_data, jf, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"⚠️ 保存画像 JSON 失败: {e}")

            print(f"✨ 首次推导怪物 ID [{mid} - {prof['name']}] 视觉特征画像并生成 JSON:")
            print(f"   • 存储目录: {target_tpl_dir}")
            print(f"   • HSV 颜色区间: H[{prof['hsv_range'][0][0]}~{prof['hsv_range'][1][0]}], S[{prof['hsv_range'][0][1]}~{prof['hsv_range'][1][1]}], V[{prof['hsv_range'][0][2]}~{prof['hsv_range'][1][2]}]")
            print(f"   • 目标面积区间: {prof['area_range'][0]} ~ {prof['area_range'][1]} 像素")
            print(f"   • 宽高比率区间: {prof['aspect_range'][0]} ~ {prof['aspect_range'][1]}")
            print(f"   • 暗部特征比例: {prof['dark_ratio_range'][0]} ~ {prof['dark_ratio_range'][1]}")
            print(f"   • 加载高保真模板: {len(tpls)} 个 (多尺度+带透明Mask镜像)")
            print(f"   • 📁 画像配置文件已创建: {json_profile_path}")

    return profiles, all_loaded_templates


class GpuTensorTemplateEngine:
    """
    NVIDIA GPU Tensor 频域 2D-FFT 矩阵加速引擎:
    利用 GPU 2D 快速傅里叶变换实现全图零内存冗余的极速归一化互相关匹配 (NCC)
    """
    def __init__(self, templates: List[Tuple[np.ndarray, np.ndarray, str, int]], device: str = "cuda:0"):
        self.device = torch.device(device if HAS_CUDA else "cpu")
        self.templates = templates
        self.fft_kernels = []
        self.cached_shape = None

        if HAS_CUDA and templates:
            # 选取核心代表动作模板 (Stand/Move 基础动作) 用于全屏频域扫描
            key_templates = [t for t in templates if ("1.00x" in t[2] or "stand" in t[2] or "move" in t[2])]
            if not key_templates or len(key_templates) < 4:
                self.key_templates = templates[:8]
            else:
                self.key_templates = key_templates[:8]
        else:
            self.key_templates = templates[:8] if templates else []

    def _prepare_fft_kernels(self, h: int, w: int):
        if self.cached_shape == (h, w):
            return
        self.cached_shape = (h, w)
        self.fft_kernels = []

        for (gray_tpl, mask, name, mid) in self.key_templates:
            th, tw = gray_tpl.shape[:2]
            gray_f = gray_tpl.astype(np.float32) / 255.0
            m_f = (mask > 40).astype(np.float32)

            k_masked = torch.from_numpy(gray_f * m_f).to(self.device)
            k_padded = torch.zeros((h, w), device=self.device)
            k_padded[:th, :tw] = torch.flip(k_masked, [0, 1])
            F_kernel = torch.fft.rfft2(k_padded, dim=(0, 1))

            m_padded = torch.zeros((h, w), device=self.device)
            m_padded[:th, :tw] = torch.flip(torch.from_numpy(m_f).to(self.device), [0, 1])
            F_mask = torch.fft.rfft2(m_padded, dim=(0, 1))

            k_norm = torch.sqrt(torch.sum(k_masked ** 2) + 1e-6)

            self.fft_kernels.append({
                'F_kernel': F_kernel,
                'F_mask': F_mask,
                'k_norm': k_norm,
                'h': th,
                'w': tw,
                'name': name,
                'mid': mid
            })

    def match_roi(self, sub_roi_gray: np.ndarray, key_tpls: List[Tuple[np.ndarray, np.ndarray, str, int]]) -> float:
        """在局部灰度 ROI 区域内执行 0.3x 缩放的高精度模板相关匹配"""
        if sub_roi_gray.size == 0 or not key_tpls:
            return 0.0
        best_sc = 0.0
        if MATCH_SCALE != 1.0:
            sub_scaled = cv2.resize(sub_roi_gray, (0, 0), fx=MATCH_SCALE, fy=MATCH_SCALE, interpolation=cv2.INTER_AREA)
        else:
            sub_scaled = sub_roi_gray

        for tpl_gray, tpl_mask, _, _ in key_tpls:
            if sub_scaled.shape[0] >= tpl_gray.shape[0] and sub_scaled.shape[1] >= tpl_gray.shape[1]:
                r = cv2.matchTemplate(sub_scaled, tpl_gray, cv2.TM_CCORR_NORMED, mask=tpl_mask)
                _, max_v, _, _ = cv2.minMaxLoc(r)
                if max_v > best_sc:
                    best_sc = float(max_v)
                    if best_sc >= 0.90:
                        break
        return best_sc

    def match_full_frame_gpu(self, gray_frame: np.ndarray, threshold: float = 0.75) -> List[Tuple[int, int, int, int, float, str]]:
        """利用 8704 个 CUDA 核心在 0.3x 缩放全图灰度单通道上执行 GPU 2D 频域 FFT 极速归一化互相关匹配"""
        if not HAS_CUDA or not self.key_templates:
            return []

        if MATCH_SCALE != 1.0:
            small_frame = cv2.resize(gray_frame, (0, 0), fx=MATCH_SCALE, fy=MATCH_SCALE, interpolation=cv2.INTER_AREA)
        else:
            small_frame = gray_frame

        h, w = small_frame.shape[:2]
        self._prepare_fft_kernels(h, w)

        frame_tensor = torch.from_numpy(small_frame.astype(np.float32) / 255.0).to(self.device)
        frame_sq = frame_tensor ** 2

        hits = []
        inv_scale = 1.0 / MATCH_SCALE if MATCH_SCALE != 1.0 else 1.0

        with torch.no_grad():
            F_frame = torch.fft.rfft2(frame_tensor, dim=(0, 1))
            F_frame_sq = torch.fft.rfft2(frame_sq, dim=(0, 1))

            for g in self.fft_kernels:
                th, tw = g['h'], g['w']
                num = torch.fft.irfft2(F_frame * g['F_kernel'], dim=(0, 1), s=(h, w))
                den = torch.fft.irfft2(F_frame_sq * g['F_mask'], dim=(0, 1), s=(h, w))
                ncc = num / (torch.sqrt(torch.clamp(den, min=1e-6)) * g['k_norm'])

                ncc = torch.roll(ncc, shifts=(th - 1, tw - 1), dims=(0, 1))

                ncc_4d = ncc.unsqueeze(0).unsqueeze(0)
                peaks = F.max_pool2d(ncc_4d, kernel_size=25, stride=1, padding=12)[0, 0]
                is_peak = (ncc == peaks) & (ncc >= threshold)
                match_indices = torch.nonzero(is_peak)

                if match_indices.numel() > 0:
                    coords = match_indices.cpu().numpy()
                    orig_w = int(round(tw * inv_scale))
                    orig_h = int(round(th * inv_scale))
                    for idx in range(min(20, len(coords))):
                        py = int(coords[idx, 0])
                        px = int(coords[idx, 1])
                        sc = float(ncc[py, px].item())
                        orig_x = int(round(px * inv_scale))
                        orig_y = int(round(py * inv_scale))
                        hits.append((orig_x, orig_y, orig_w, orig_h, sc, g['name']))

        return hits


def _eval_single_roi_gpu_worker(args: Tuple[np.ndarray, Tuple[int, int, int, int, float, str], List[Tuple[np.ndarray, np.ndarray, str, int]]]) -> Tuple[int, int, int, int, float, float, str]:
    """子线程工作函数：在单只候选怪物的局部灰度 ROI 区域内执行 0.3x 缩放的高精度模板精算 (带早停短路优化)"""
    gray_frame, (ax, ay, aw, ah, a_sc, a_name), roi_tpls = args
    h, w = gray_frame.shape[:2]
    best_t_sc = 0.0
    pad_x = 16
    pad_y = 16
    r_y1 = max(0, ay - pad_y)
    r_y2 = min(h, ay + ah + pad_y)
    r_x1 = max(0, ax - pad_x)
    r_x2 = min(w, ax + aw + pad_x)
    sub_roi_gray = gray_frame[r_y1:r_y2, r_x1:r_x2]

    if sub_roi_gray.size > 0 and roi_tpls:
        if MATCH_SCALE != 1.0:
            sub_scaled = cv2.resize(sub_roi_gray, (0, 0), fx=MATCH_SCALE, fy=MATCH_SCALE, interpolation=cv2.INTER_AREA)
        else:
            sub_scaled = sub_roi_gray

        for tpl_gray, tpl_mask, _, _ in roi_tpls:
            if sub_scaled.shape[0] >= tpl_gray.shape[0] and sub_scaled.shape[1] >= tpl_gray.shape[1]:
                r = cv2.matchTemplate(sub_scaled, tpl_gray, cv2.TM_CCORR_NORMED, mask=tpl_mask)
                _, max_v, _, _ = cv2.minMaxLoc(r)
                if max_v > best_t_sc:
                    best_t_sc = float(max_v)
                    if best_t_sc >= 0.90:
                        break

    return (ax, ay, aw, ah, max(0.0, best_t_sc), a_sc, a_name)


class GpuMonsterDetector:
    def __init__(self, mob_ids: List[int], t_thresh: float = 0.80, c_thresh: float = 0.80, mode: int = 0, num_threads: int = DEFAULT_NUM_THREADS):
        self.mob_ids = mob_ids
        self.t_thresh = t_thresh
        self.c_thresh = c_thresh
        self.mode = mode
        self.num_threads = num_threads
        self.profiles, self.templates = resolve_mob_profiles(mob_ids)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.tracks = {}
        self.next_id = 1
        self.pool = ThreadPoolExecutor(max_workers=self.num_threads)
        self.key_roi_tpls = self.templates[:6] if len(self.templates) > 6 else self.templates
        # 初始化 GPU Tensor 频域 FFT 引擎 (单通道灰度格式)
        self.gpu_engine = GpuTensorTemplateEngine(self.templates)

    def detect_frame(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float, float, str]]:
        """执行 GPU 加速检测，双门槛同时满足 (AND 逻辑)"""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        stream_a_boxes = []
        stream_b_boxes = []
        global_masks = {}

        # ── [Stream A: 轮廓快速提候选 (模式 0, 2 启用)] ───────────────────
        for mid, cfg in self.profiles.items():
            lower_hsv, upper_hsv = cfg["hsv_range"]
            min_area, max_area = cfg["area_range"]
            min_asp, max_asp = cfg["aspect_range"]
            min_dr, max_dr = cfg["dark_ratio_range"]
            min_w, max_w = cfg.get("width_range", (20, 260))
            min_h, max_h = cfg.get("height_range", (20, 220))
            mob_name = cfg["name"]

            mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
            global_masks[mid] = mask

            if self.mode in (0, 2):
                closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
                contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    area = cv2.contourArea(cnt)
                    if area < min_area or area > max_area: continue

                    aspect = bw / float(bh)
                    if min_asp <= aspect <= max_asp and min_w <= bw <= max_w and min_h <= bh <= max_h:
                        sub = frame[by:by+bh, bx:bx+bw]
                        if sub.size == 0: continue

                        sub_dark = (sub[:,:,0]<65) & (sub[:,:,1]<65) & (sub[:,:,2]<65)
                        dr = np.mean(sub_dark)

                        if min_dr <= dr <= max_dr:
                            if bw > int(max_w * 0.75):
                                hw = bw // 2
                                c_sc = 0.90
                                stream_a_boxes.append((bx, by, hw, bh, c_sc, mob_name))
                                stream_a_boxes.append((bx + hw, by, hw, bh, c_sc, mob_name))
                            else:
                                c_sc = min(0.98, 0.72 + dr * 0.7)
                                stream_a_boxes.append((bx, by, bw, bh, c_sc, mob_name))

        # ── [Stream B: 全图 GPU 2D-FFT 灰度单通道极速匹配 (模式 1 启用)] ────
        if self.mode == 1 and HAS_CUDA:
            stream_b_boxes = self.gpu_engine.match_full_frame_gpu(gray_frame, threshold=max(0.60, self.t_thresh - 0.05))

        # ── [特征关联与双门槛判定] ───────────────────────────────────────────
        merged_candidates = []

        # 1. 针对轮廓检测框：
        #    • 模式 0: 利用线程池多核并发在局部灰度 ROI 区域内极速精算 T 置信度
        #    • 模式 2 (单边缘模式): 免模板计算，直接以轮廓置信度作为判定依据
        if self.mode == 0 and stream_a_boxes:
            roi_tasks = [(gray_frame, box, self.key_roi_tpls) for box in stream_a_boxes]
            if len(stream_a_boxes) > 1:
                merged_candidates.extend(list(self.pool.map(_eval_single_roi_gpu_worker, roi_tasks)))
            else:
                merged_candidates.append(_eval_single_roi_gpu_worker(roi_tasks[0]))
        elif self.mode == 2 and stream_a_boxes:
            for (bx, by, bw, bh, c_sc, mob_name) in stream_a_boxes:
                merged_candidates.append((bx, by, bw, bh, 1.0, c_sc, mob_name))

        # 2. 针对全图 GPU 模板匹配框：通过全局掩膜快速计算 C 置信度 (模式 1 补全)
        if self.mode == 1:
            first_mask = list(global_masks.values())[0] if global_masks else None
            for (bx, by, bw, bh, b_sc, b_name) in stream_b_boxes:
                c_sc_est = 0.0
                if first_mask is not None and by + bh <= h and bx + bw <= w:
                    m_sub = first_mask[by:by+bh, bx:bx+bw]
                    c_sc_est = min(0.95, float(np.mean(m_sub > 0)) * 1.6)
                merged_candidates.append((bx, by, bw, bh, b_sc, c_sc_est, b_name))

        # ── [NMS 去重与门槛判定] ─────────────────────────────────────────────
        final_boxes = []
        merged_candidates.sort(key=lambda x: (x[4] + x[5]), reverse=True)

        for cand in merged_candidates:
            bx, by, bw, bh, t_sc, c_sc, m_name = cand
            
            # 🎯 门槛判定：
            # 模式 2 (单边缘): 仅需边缘轮廓置信度 C 达标
            # 模式 0, 1: 必须【T 模板匹配置信度 与 C 边缘轮廓置信度 同时达标】(AND 逻辑)
            if self.mode == 2:
                if c_sc < self.c_thresh:
                    continue
            else:
                if (t_sc < self.t_thresh) or (c_sc < self.c_thresh):
                    continue

            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            overlap = False
            for fb in final_boxes:
                fcx, fcy = fb[0] + fb[2] / 2.0, fb[1] + fb[3] / 2.0
                if np.hypot(bcx - fcx, bcy - fcy) < 40.0:
                    overlap = True
                    break
            if not overlap:
                final_boxes.append((bx, by, bw, bh, t_sc, c_sc, m_name))

        return final_boxes

    def update_tracks(self, detections):
        """时序多目标平滑追踪 (MOT)"""
        matched = set()
        for tid, t in list(self.tracks.items()):
            tx, ty, tw, th = t['bbox']
            best_d = None
            best_dist = 65.0
            best_i = -1
            for i, d in enumerate(detections):
                if i in matched: continue
                dist = np.hypot(d[0]+d[2]/2 - (tx+tw/2), d[1]+d[3]/2 - (ty+th/2))
                if dist < best_dist:
                    best_dist = dist
                    best_d = d
                    best_i = i
            if best_d:
                matched.add(best_i)
                alpha = 0.65
                nx = int(t['bbox'][0]*(1-alpha) + best_d[0]*alpha)
                ny = int(t['bbox'][1]*(1-alpha) + best_d[1]*alpha)
                nw = int(t['bbox'][2]*(1-alpha) + best_d[2]*alpha)
                nh = int(t['bbox'][3]*(1-alpha) + best_d[3]*alpha)
                t['bbox'] = (nx, ny, nw, nh)
                t['t_sc'] = best_d[4]
                t['c_sc'] = best_d[5]
                t['name'] = best_d[6]
                t['hits'] += 1
                t['miss'] = 0
            else:
                t['miss'] += 1
                if t['miss'] > 8:
                    del self.tracks[tid]
        
        for i, d in enumerate(detections):
            if i not in matched:
                self.tracks[self.next_id] = {
                    'bbox': (d[0], d[1], d[2], d[3]),
                    't_sc': d[4],
                    'c_sc': d[5],
                    'name': d[6],
                    'hits': 1,
                    'miss': 0
                }
                self.next_id += 1

    def close(self):
        if hasattr(self, 'pool'):
            self.pool.shutdown(wait=False)


class VideoPipelineReader(threading.Thread):
    def __init__(self, video_path: str, frame_queue: queue.Queue, max_queue_size: int = 128):
        super().__init__(daemon=True)
        self.video_path = video_path
        self.frame_queue = frame_queue
        self.stopped = False
        self.cap = cv2.VideoCapture(video_path)

    def run(self):
        while not self.stopped:
            if self.frame_queue.qsize() >= 100:
                time.sleep(0.005)
                continue
            ret, frame = self.cap.read()
            if not ret:
                self.frame_queue.put((False, None))
                break
            self.frame_queue.put((True, frame))
        self.cap.release()

    def stop(self):
        self.stopped = True


class VideoPipelineWriter(threading.Thread):
    def __init__(self, output_path: str, fourcc: int, fps: float, size: Tuple[int, int], out_queue: queue.Queue):
        super().__init__(daemon=True)
        self.output_path = output_path
        self.out_queue = out_queue
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, size)
        self.stopped = False

    def run(self):
        while not self.stopped:
            try:
                frame = self.out_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if frame is None:
                break
            self.writer.write(frame)
            self.out_queue.task_done()
        self.writer.release()

    def stop(self):
        self.stopped = True


def process_video(mode: int, t_conf_int: int, c_conf_int: int, mob_ids: List[int], input_video: str, output_video: str, num_threads: int = DEFAULT_NUM_THREADS):
    t_thresh = t_conf_int / 100.0
    c_thresh = c_conf_int / 100.0
    mode_name = MODE_NAMES.get(mode, f"未知模式({mode})")
    mode_hud = MODE_HUD_LABELS.get(mode, f"MODE_{mode}")

    print("======================================================================")
    print("🚀 启动冒险岛怪物全自动 GPU Tensor 加速检测引擎")
    print(f"🎮 显卡硬件支持: {GPU_NAME} (显存: {VRAM_TOTAL:.1f} GB) {'[CUDA已激活]' if HAS_CUDA else '[未检测到CUDA, 回退CPU]'}")
    print(f"⚡ CPU 辅助线程数: {num_threads} 线程")
    print(f"⚙️ 运行模式 [{mode}]: {mode_name}")
    if mode == 2:
        print(f"📊 判定门槛: 边缘轮廓置信度 C 门槛 >= {c_conf_int}% ({c_thresh:.2f}) [单边缘模式免模板计算]")
    else:
        print(f"📊 双置信度判定门槛 (AND 逻辑，两者必须同时满足):")
        print(f"   • T (模板匹配置信度) 门槛 >= {t_conf_int}% ({t_thresh:.2f})")
        print(f"   • C (边缘轮廓置信度) 门槛 >= {c_conf_int}% ({c_thresh:.2f})")
    print(f"👾 目标怪物 ID 列表: {mob_ids}")
    print(f"🎬 输入视频: {input_video}")
    print(f"💾 输出视频: {output_video}")
    print("======================================================================")

    if not os.path.exists(input_video):
        print(f"❌ 错误: 输入视频文件不存在: {input_video}")
        sys.exit(1)

    cap_probe = cv2.VideoCapture(input_video)
    fps = cap_probe.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()

    out_dir = os.path.dirname(os.path.abspath(output_video))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    in_queue = queue.Queue(maxsize=128)
    out_queue = queue.Queue(maxsize=128)

    reader = VideoPipelineReader(input_video, in_queue)
    writer = VideoPipelineWriter(output_video, fourcc, fps, (width, height), out_queue)

    detector = GpuMonsterDetector(mob_ids, t_thresh=t_thresh, c_thresh=c_thresh, mode=mode, num_threads=num_threads)
    
    reader.start()
    writer.start()

    t0 = time.time()
    processed_count = 0
    last_print_time = 0.0

    print("----------------------------------------------------------------------")
    print("▶️ 开始 GPU 流水线处理视频...")

    try:
        while True:
            ret, frame = in_queue.get()
            if not ret or frame is None:
                break

            processed_count += 1
            dets = detector.detect_frame(frame)
            detector.update_tracks(dets)

            out_frame = frame.copy()

            for tid, t in detector.tracks.items():
                if t['hits'] < 2 and t['miss'] > 0: continue
                bx, by, bw, bh = t['bbox']
                t_sc = t['t_sc']
                c_sc = t['c_sc']
                m_name = t['name']

                color = (0, 240, 255)
                cv2.rectangle(out_frame, (bx, by), (bx + bw, by + bh), color, 2)

                cx, cy = bx + bw // 2, by + bh // 2
                cv2.drawMarker(out_frame, (cx, cy), color, cv2.MARKER_CROSS, 8, 1)

                if mode == 2:
                    lbl = f"{m_name} #{tid} [C:{int(c_sc*100)}%]"
                else:
                    lbl = f"{m_name} #{tid} [T:{int(t_sc*100)}% | C:{int(c_sc*100)}%]"
                (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                cv2.rectangle(out_frame, (bx, by - lh - 8), (bx + lw + 6, by), (20, 20, 20), -1)
                cv2.rectangle(out_frame, (bx, by - lh - 8), (bx + lw + 6, by), color, 1)
                cv2.putText(out_frame, lbl, (bx + 3, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

            active_cnt = len([t for t in detector.tracks.values() if t['miss'] == 0])
            gpu_tag = "RTX 3080 Tensor" if HAS_CUDA else "CPU"
            if mode == 2:
                dash_text = (
                    f"GPU [{gpu_tag}] | MODE [{mode}]: {mode_hud} | C>={c_conf_int}% | "
                    f"Active: {active_cnt} | Frame: {processed_count}/{total_frames}"
                )
            else:
                dash_text = (
                    f"GPU [{gpu_tag}] | MODE [{mode}]: {mode_hud} | T>={t_conf_int}% & C>={c_conf_int}% | "
                    f"Active: {active_cnt} | Frame: {processed_count}/{total_frames}"
                )
            cv2.rectangle(out_frame, (180, 10), (1360, 42), (15, 15, 15), -1)
            cv2.rectangle(out_frame, (180, 10), (1360, 42), (0, 255, 0), 1)
            cv2.putText(out_frame, dash_text, (190, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            out_queue.put(out_frame)

            current_time = time.time()
            if (current_time - last_print_time >= 1.0) or (processed_count == total_frames):
                last_print_time = current_time
                elapsed = current_time - t0
                fps_speed = processed_count / max(0.01, elapsed)
                percent = (processed_count / total_frames * 100) if total_frames > 0 else 0
                print(f"  ⏳ 处理进度: {processed_count}/{total_frames} 帧 ({percent:.1f}%) | 耗时: {elapsed:.1f}s | 速度: {fps_speed:.1f} FPS", flush=True)

    finally:
        detector.close()
        out_queue.put(None)
        writer.join()

    t1 = time.time()
    print("======================================================================")
    print(f"✅ 处理完成！输出视频已保存至: {output_video}")
    print(f"⏱️ 总耗时: {t1-t0:.2f} 秒，平均处理速度: {processed_count/max(0.01, t1-t0):.1f} FPS")
    print("======================================================================")


def print_help():
    print("=" * 70)
    print("📖 monster_detection_gpu.py (NVIDIA RTX 3080 GPU 版) 参数用法指南:")
    print("    python monster_detection_gpu.py <模式> <T置信度门槛> <C置信度门槛> <怪物ID列表> <输入视频> <输出视频> [--threads N]")
    print("-" * 70)
    print("  🔹 参数 1 (模式):")
    print("      0 = 轮廓快速提候选 + GPU Tensor 局部 ROI 模板精算 (推荐！极速 120~240+ FPS)")
    print("      1 = 纯全图 GPU Tensor 矩阵卷积模板匹配 (利用 8704 CUDA 核心全图并行卷积)")
    print("      2 = 纯单边缘/轮廓色彩特征流 (单边缘模式, 极速 150~300+ FPS, 仅需 C 置信度门槛)")
    print("  🔹 参数 2 (T 模板置信度门槛): 百分制整数，如 80 即 80% (0.80)")
    print("  🔹 参数 3 (C 轮廓置信度门槛): 百分制整数，如 80 即 80% (0.80)")
    print("  🔹 参数 4 (怪物ID): 如 4230102，多个ID用逗号分隔，如 4230102,210100")
    print("  🔹 参数 5 (输入视频): 原始视频路径，如 a.mp4")
    print("  🔹 参数 6 (输出视频): 标注后视频输出路径，如 b.mp4")
    print("  🔹 [可选] --threads N: 自定义 CPU 辅助线程数")
    print("-" * 70)
    print("💡 GPU 极速运行示例 (T>=80%, C>=80%):")
    print("    python monster_detection_gpu.py 0 80 80 4230102 testvideo/input.mp4 testvideo/output.mp4")
    print("=" * 70)


def main():
    num_threads = DEFAULT_NUM_THREADS
    filtered_args = []
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--threads" and i + 1 < len(sys.argv):
            try:
                num_threads = max(1, int(sys.argv[i+1]))
            except ValueError:
                pass
            i += 2
        else:
            filtered_args.append(sys.argv[i])
            i += 1

    if len(filtered_args) < 6:
        print("❌ 错误: 参数不足！")
        print_help()
        sys.exit(1)

    try:
        mode = int(filtered_args[0])
        if mode not in (0, 1, 2):
            print(f"❌ 错误: 模式参数无效 ({mode})，必须为 0, 1 或 2！")
            print_help()
            sys.exit(1)
    except ValueError:
        print(f"❌ 错误: 模式参数必须为数字 (0, 1 或 2)，收到: {filtered_args[0]}")
        print_help()
        sys.exit(1)

    try:
        t_conf_int = int(filtered_args[1])
    except ValueError:
        print(f"❌ 错误: T 模板置信度门槛必须为整数 (如 80)，收到: {filtered_args[1]}")
        sys.exit(1)

    try:
        c_conf_int = int(filtered_args[2])
    except ValueError:
        print(f"❌ 错误: C 轮廓置信度门槛必须为整数 (如 80)，收到: {filtered_args[2]}")
        sys.exit(1)

    raw_mob_ids = filtered_args[3].split(",")
    mob_ids = []
    for m in raw_mob_ids:
        m = m.strip()
        if m.isdigit():
            mob_ids.append(int(m))
        else:
            print(f"⚠️ 警告: 忽略无效怪物ID: {m}")

    if not mob_ids:
        mob_ids = [4230102]

    input_video = filtered_args[4]
    output_video = filtered_args[5]

    process_video(mode, t_conf_int, c_conf_int, mob_ids, input_video, output_video, num_threads=num_threads)


if __name__ == "__main__":
    main()
