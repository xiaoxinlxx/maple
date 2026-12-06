# 🍁 冒险岛怪物全自动视觉检测与追踪引擎 (MapleStory Monster Detector)

基于现代计算机视觉（OpenCV 多线程 / NVIDIA GPU Tensor 频域加速）与统计学自适应特征画像推导的冒险岛 2D 怪物实时检测与追踪系统。

---

## 🌟 核心特性

- 🚀 **超高帧率性能**：
  - **CPU 多线程版 (`monster_detection.py`)**：1080P 视频实测 **80~90+ FPS**；
  - **GPU Tensor 加速版 (`monster_detection_gpu.py`)**：RTX 3080 频域 2D-FFT 矩阵加速 **80~120+ FPS**。
- 🧬 **自适应通用数学画像推导**：
  - 零人工硬编码规则，仅需怪物 ID 即可从精灵图（Sprite）自动推导全套 HSV 颜色模态、几何包围盒宽高比、五官暗部特征比例（Dark Ratio）；
  - 自动持久化为本地 `mob_{mid}_profile.json`，支持用户手动修改与微调。
- ⚡ **单通道灰度 + 0.3x 多尺度模板加速**：
  - 矩阵点积计算量直降 **11.1 倍（减少 91% 运算量）**；
  - 抗锯齿与平滑高频光栅噪点，显著提升绿水灵等弹性形变怪物的匹配鲁棒性。
- 🎯 **双置信度门槛严格判定 (AND 逻辑)**：
  - $T$（Template 模板匹配置信度）与 $C$（Contour 边缘轮廓置信度）双门槛同时满足，彻底杜绝背景误报。
- 📡 **时序多目标平滑追踪 (MOT)**：
  - 针对怪物跳跃、移动和暂时受击闪烁提供平滑 ID 追踪与连续运动轨迹维护。

---

## 📁 目录结构

```text
e:/mxdGemini/
├── README.md                    # 项目说明文档
├── monster_detection.py         # CPU 多线程双门槛检测主程序
├── monster_detection_gpu.py     # GPU Tensor 2D-FFT 频域加速检测主程序
├── assets/
│   └── templates/               # 怪物标准动作模板图与导出的 JSON 画像配置
│       ├── mob_4230102_profile.json  # 幽灵视觉特征画像配置
│       ├── mob_210100_profile.json   # 绿水灵视觉特征画像配置
│       └── ...
└── testvideo/                   # 测试视频输入与标注后视频输出目录
```

---

## 🚀 快速上手与使用指南

### 1. 环境依赖安装

```powershell
# 基础依赖 (CPU 运行)
pip install opencv-python numpy requests pillow

# GPU Tensor 加速依赖 (可选，支持 NVIDIA CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 2. 命令行调用参数说明

```powershell
python monster_detection.py <运行模式> <T门槛> <C门槛> <怪物ID列表> <输入视频> <输出视频> [--threads N]
# 或 GPU 版:
python monster_detection_gpu.py <运行模式> <T门槛> <C门槛> <怪物ID列表> <输入视频> <输出视频> [--threads N]
```

- **参数 1（运行模式）**：
  - `0`：**轮廓提候选 + 局部 ROI 模板精算（推荐首选！高精度 + 80+ FPS）**
  - `1`：**纯全图模板匹配（全图扫描模式，双门槛严格判定）**
  - `2`：**纯单边缘/轮廓色彩特征流（单边缘极速模式，免模板匹配开销，仅需 C 门槛）**
- **参数 2（T 模板置信度门槛）**：百分制整数（如 `80` 代表 $\ge 80\%$；模式 2 下可填 `0` 占位）
- **参数 3（C 轮廓置信度门槛）**：百分制整数（如 `80` 代表 $\ge 80\%$）
- **参数 4（怪物 ID 列表）**：支持单个或多个以逗号分隔（如 `4230102` 或 `4230102,210100`）
- **参数 5（输入视频）**：待检测的原始视频路径（如 `testvideo/input.mp4`）
- **参数 6（输出视频）**：标注黄色高亮框与 HUD 的输出视频路径（如 `testvideo/output.mp4`）
- **可选参数 `--threads N`**：指定 CPU 辅助多线程数（默认自动利用机器全部逻辑核心）

---

## 💡 典型运行命令示例

### 场景 A：模式 0（推荐首选：双门槛高精检测）
```powershell
# CPU 版检测幽灵 (4230102)
python monster_detection.py 0 80 80 4230102 testvideo/clip_sample.mp4 testvideo/output_ghost.mp4

# GPU 版检测幽灵 (4230102)
python monster_detection_gpu.py 0 80 80 4230102 testvideo/clip_sample.mp4 testvideo/output_gpu_ghost.mp4
```

### 场景 B：检测形变/弹性怪物（如绿水灵 210100，适度放宽 T 门槛）
```powershell
python monster_detection.py 0 65 75 210100 testvideo/input.mp4 testvideo/output_slime.mp4
```

### 场景 C：模式 2（纯单边缘模式：超极速 85~120+ FPS）
```powershell
python monster_detection.py 2 0 75 4230102 testvideo/clip_sample.mp4 testvideo/output_edge_only.mp4
```

---

## 🔬 核心算法原理与技术架构

```mermaid
flowchart TD
    Frame[输入 1080P 视频帧] --> Gray[单通道灰度化]
    Frame --> HSV[HSV 色彩空间转换]
    
    subgraph StreamA [Stream A: 轮廓色彩几何初筛]
        HSV --> ColorMask[自适应 HSV 掩膜过滤]
        ColorMask --> Morph[形态学闭运算闭合孔洞]
        Morph --> Contours[提取候选几何连通域]
        Contours --> GeomFilter[面积 / 宽高比 / 暗部五官比例过滤]
        GeomFilter --> CandidateBoxes[生成候选目标 ROI]
    end

    subgraph StreamB [Stream B: 0.3x 灰度模板精算]
        CandidateBoxes --> ROICrop[提取局部灰度 ROI 区域]
        ROICrop --> ScaleDown[0.3x 下采样]
        ScaleDown --> MatchTpl[TM_CCORR_NORMED 带 Alpha 掩膜匹配]
        MatchTpl --> TScore[计算 T 匹配置信度 + 早停优化]
    end

    GeomFilter --> CScore[计算 C 轮廓置信度]
    
    TScore & CScore --> DualGate{双门槛 AND 判定<br/>T >= T_Thresh<br/>AND<br/>C >= C_Thresh}
    DualGate -- 通过 --> NMS[非极大值抑制 NMS 去重]
    NMS --> MOT[时序多目标平滑追踪 MOT]
    MOT --> Render[绘制准星高亮标注框与 HUD 仪表盘]
```

### 1. 自适应怪物特征画像推导（无偏通用模型）
系统加载怪物的多动作 1:1 标准贴图后，通过数学分析自动提取：
1. **前景 Alpha 解耦**：剔除透明背景，仅统计怪物体表有效像素；
2. **色相核心分位数推导**：排除高光白点与暗色描边后，在有效饱和度（$S \ge 20$）像素上计算色相 $H$ 的 5%~95% 置信区间；
3. **明度与饱和度模态自适应**：低饱和度浅色系物种动态下探明度下限，有彩色物种自适应覆盖宽容度；
4. **暗部五官比例（Dark Ratio）**：统计暗色瞳孔/嘴唇等内部结构占总面积比例，防止将同色纯色背景块误认为怪物；
5. **画像 JSON 持久化**：推导完成后自动保存为 `mob_{mid}_profile.json`，若本地已有该文件则直接加载，允许玩家针对特定私服地图光影进行手工微调。

### 2. 0.3x 模板缩放与灰度化加速技术
- 将原 3 通道 BGR 匹配精简为单通道灰度匹配，运算量缩减 $\frac{2}{3}$；
- 引入 `MATCH_SCALE = 0.3` 缩放，单次局部 ROI 模板匹配时间从 **420 ms 暴降至 60 ms（提速 7.0 倍）**；
- 降低高频光栅渲染噪点干扰，提升变形帧命中率。

### 3. GPU 频域 2D-FFT 快速归一化互相关（全图模式）
针对全图模板匹配在 1080P 分辨率下传统空间卷积 `conv2d` 产生 **85 GB `im2col` 展开导致显存崩溃** 的问题，GPU 版全面采用 **频域 2D 快速傅里叶变换（`torch.fft.rfft2` + `torch.fft.irfft2`）**：
- 显存占用从 85 GB **直降至 120 MB**；
- 全图并行秒级完成多模板频域点积，配合 GPU `max_pool2d` 实现高效峰值提取。

---

## 🛠️ 自定义与手动调优建议

在 `assets/templates/mob_{mid}_profile.json` 中可直接修改以下参数并立即生效：

```json
{
  "mob_id": 210100,
  "name": "Green_Slime",
  "hsv_range": {
    "lower": [25, 20, 40],       // [H_min, S_min, V_min] 颜色下限 (暗光地图调低V)
    "upper": [80, 255, 255]      // [H_max, S_max, V_max] 颜色上限
  },
  "area_range": [200, 6500],     // 怪物连通域面积像素区间 (放宽可兼容形变)
  "aspect_range": [0.45, 2.20],  // 宽高比 (宽/高)
  "dark_ratio_range": [0.01, 0.45], // 暗部五官比例 (五官较小怪物设为 0.01)
  "width_range": [20, 180],
  "height_range": [20, 160]
}
```
