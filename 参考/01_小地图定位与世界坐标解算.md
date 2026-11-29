# 01_小地图定位与世界坐标解算说明文档

## 1. 模块定位与核心职责

在冒险岛 2D 横版卷轴环境中，主视口镜头会随着角色走动而频繁移动，且受复杂技能特效、怪物重叠和天气背景干扰，无法直接作为可靠的全局绝对坐标来源。而左上角的小地图（Minimap）具备稳定的拓扑投影比例与角色黄点标志，是全自动寻路、跳台对齐与跨层巡航的绝对坐标基准（Ground Truth）。

本模块的核心职责包括：
1. **自适应小地图视口检测**：在任意屏幕分辨率、DPI、不同行数标题栏（1~3 行）下，像素级精准锁定小地图内部深色物理画布（`inner_box`），彻底剔除周围浅色边框与分割线。
2. **高精度角色黄点提取**：在低饱和抗锯齿、平台线黄色纹理粘连、特效遮挡等复杂情况下，提取亚像素级角色重心 `(norm_x, norm_y)`，并识别红点（其他玩家）与蓝圈（传送门）。
3. **卷轴逆解（Scrolling Inverse Solver）**：针对地铁、废都、神木村等超长/超高地图小地图窗口仅显示局部的情况，通过完整 Canvas 模板匹配逆解出当前窗口在整张地图中的全局偏移 `(offset_x, offset_y)`。
4. **物理世界坐标换算与拓扑吸附**：结合地图元数据（`centerX`, `centerY`, `width`, `height`）映射到官方 Foothold 世界坐标系，并执行平台 Y 轴吸附与梯绳 X 轴中轴吸附。
5. **运动学连续滤波（InputAwareHorizontalKalman）**：将小地图离散量化步长（1px 小地图通常对应 15~40px 世界坐标）视为区间观测，并把方向键推力/阻力作为控制输入，输出连续的水平世界坐标；Y 轴仍直接使用 raw 世界坐标，再交给拓扑吸附。

---

## 2. 核心数据结构与三种关键尺寸

### 2.1 必须严格区分的三种尺寸体系

地图数据（来自 WZ 或 Maplestory.io JSON）中包含三套极易混淆的尺寸：

```json
{
  "miniMap": {
    "centerX": 1819,
    "centerY": -34,
    "width": 1773,
    "height": 2175,
    "magnification": 4,
    "canvas": "data:image/png;base64,iVBORw0KGgo..."
  }
}
```

| 尺寸名称 | 来源 | 单位 | 物理含义与典型示例 |
| :--- | :--- | :--- | :--- |
| **物理世界尺寸** (`miniMap.width / height`) | 地图 JSON `miniMap` 元数据 | 世界坐标 px | 大地图物理碰撞体的边界跨度，例如 `1773 × 2175` |
| **完整 Canvas 尺寸** (`canvas_w, canvas_h`) | Base64 PNG 解码后的图片分辨率 | 真实像素 px | 整张地图完整缩略图的真实分辨率，例如 `110 × 455`。**禁止**用 `width / magnification` 替代！ |
| **可视视口尺寸** (`inner_box.w / h`) | 游戏当前截图中识别出的画布 | 屏幕像素 px | 当前屏幕左上角实际展现给玩家的小地图内容区域，例如 `110 × 112` |

> [!CAUTION]
> 当 `canvas_w > inner_box.w + 5` 或 `canvas_h > inner_box.h + 5` 时，说明小地图发生了**卷轴**（视口仅能看到全图的一部分）。此时若直接使用 `norm_x * width` 计算世界坐标，会导致人物在卷轴边缘时坐标发生严重畸变！

### 2.2 追踪结果数据结构 (`TrackerResult`)

```python
@dataclass
class TrackerResult:
    is_detected: bool = False                          # 本帧是否成功提取到角色位置
    pixel_pos: Optional[Tuple[int, int]] = None       # 小地图内部整数像素坐标 (x, y)
    subpixel_pos: Optional[Tuple[float, float]] = None # 亚像素级质心坐标 (cx, cy)
    norm_pos: Optional[Tuple[float, float]] = None    # 视口归一化坐标 (0.0~1.0, 0.0~1.0)
    velocity: Tuple[float, float] = (0.0, 0.0)        # 归一化速度 (vx, vy)，单位 1/秒
    speed: float = 0.0                                # 标量速率
    other_players: List[Tuple[int, int]] = field(default_factory=list) # 其他玩家红点坐标
    portals: List[Tuple[int, int]] = field(default_factory=list)       # 传送门蓝圈坐标
    inner_box: Optional[Tuple[int, int, int, int]] = None # 内部深色画布在屏幕中的 (x, y, w, h)
    timestamp: float = 0.0                            # 采集单调时间戳 (perf_counter)
```

---

## 3. 自适应小地图画布检测算法 (`find_minimap_inner_box`)

小地图外层通常包含金/银边框、1~3 行文字标题栏（地图名、街道名、任务提示等），内部是一个纯深色（接近黑灰色）的矩形区域。

### 3.1 检测执行流水线

```mermaid
flowchart TD
    A[原始截图] --> B[截取左上角 ROI: 宽 40%, 高 35%]
    B --> C[灰度化 + Canny 边缘检测: 30, 100]
    C --> D[cv2.findContours 查找闭合矩形候选]
    D --> E{几何与深色过滤}
    E -- 满足条件 --> F[面积优先 + 暗色比例综合评分排序]
    F --> G[最优矩形执行 _refine_pure_dark_client_rect 剥离边框]
    G --> H[输出最终纯净 inner_box]
    E -- 无候选 --> I[备选: 深色掩码形态学闭运算]
```

### 3.2 筛选几何约束与色彩验证
* **位置约束**：`3 <= x <= 18`，`60 <= y <= 120`（跳过上方的标题文字栏）。
* **尺寸约束**：`bw >= 100`，`bh >= 80`，宽高比 `bw / bh` 介于 `0.4 ~ 3.0`。
* **深色背景验证**：
  $$\text{dark\_ratio} = \frac{\sum (B < 85 \land G < 85 \land R < 85)}{\text{total\_pixels}} > 0.40$$
  $$\text{mean\_bgr} = \text{mean}(sub) < 110$$
* **评分函数**：优先取面积最大的候选矩形，暗色比例作为辅助，避免在右侧带有大量亮色平台时误截取左侧子区域。

### 3.3 边框剥离算法 (`_refine_pure_dark_client_rect`)
为了剔除 1~3px 的灰色内描边与标题分割横线，采用沿四边向内扫描均值亮度的收敛算法：
```python
def _refine_pure_dark_client_rect(roi_img: np.ndarray, outer_box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = outer_box
    gray = cv2.cvtColor(roi_img[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape

    # 1. 优先剔除上下浅色横线 (装饰线/标题下分割线)
    edge_scan_y = min(12, max(2, sh // 10))
    top_in = 0
    while top_in < edge_scan_y and np.mean(gray[top_in, :]) >= 90:
        top_in += 1
    bot_in = 0
    while bot_in < edge_scan_y and np.mean(gray[sh - 1 - bot_in, :]) >= 90:
        bot_in += 1

    # 2. 在剔除上下亮边后的纯净行区间内，扫描左右浅色垂直边框
    valid_rows = gray[top_in:max(top_in + 5, sh - bot_in), :]
    edge_scan_x = min(12, max(2, sw // 15))
    left_in = 0
    while left_in < edge_scan_x and np.mean(valid_rows[:, left_in]) >= 90:
        left_in += 1
    right_in = 0
    while right_in < edge_scan_x and np.mean(valid_rows[:, sw - 1 - right_in]) >= 90:
        right_in += 1

    return (x + left_in, y + top_in, max(10, w - left_in - right_in), max(10, h - top_in - bot_in))
```

---

## 4. 角色黄点与辅助目标提取

### 4.1 角色黄点识别算法
角色在小地图上表现为一个 `4×4 ~ 7×7` 像素的亮黄色小方块/圆块。提取过程分为 **HSV 过滤**、**连通域初筛**、**多维特征综合评分** 以及 **模板追踪保底**。

#### (1) HSV 颜色阈值
```python
# 涵盖抗锯齿产生的低饱和边缘像素与核心亮黄色
lower_yellow = np.array([22, 80, 185], dtype=np.uint8)
upper_yellow = np.array([32, 255, 255], dtype=np.uint8)
mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
```

#### (2) 连通域初筛与粘连窗口扫描
使用 `cv2.connectedComponentsWithStats(mask, connectivity=8)`。允许的标准连通域尺寸集合：
$$\text{Candidate Sizes} = \{(4,4), (4,5), (5,4), (5,5), (6,5), (5,6), (6,6), (6,7), (7,6), (7,7)\}$$
面积限制：$5 \le \text{area} \le 60$，像素填充密度 $\ge 0.28$。

**粘连处理**：当角色站在同色黄色平台线（如某些金字塔、玩具城地图）时，黄点会与平台线融合成超长连通域（如 `24×6`）。算法在粘连块内部使用标准滑动窗口（$5\times 5 \sim 6\times 6$）切割候选块，分别参与评分。

#### (3) 多维评分模型 (`dot_score`)
为了准确区分角色黄点与地图上的黄色文字/细线，计算六项物理特征并加权：
$$S = 1.35 \cdot \text{CoreRatio} + 1.00 \cdot (1 - \frac{\sigma_{\text{BGR}}}{28}) + 0.55 \cdot \text{AreaFit} + 0.35 \cdot \text{SquareFit} + 0.45 \cdot \text{DensityFit} + 0.55 \cdot \text{Symmetry}$$

* **CoreRatio（高饱和核心占比）**：$S \ge 235$ 像素比例。
* **Symmetry（翻转对称性）**：上下镜像与左右镜像的一致度。黄点天然对称，而平台线条翻转重合度极低。
* **Channel STD（色彩一致性）**：BGR 通道在目标区域内的标准差。

#### (4) 掩膜模板动态追踪（抗抗锯齿与纹理破坏）
首次高分确认黄点后，系统缓存其小图切片及掩膜：
```python
# 后续帧在上一帧坐标半径 20px 局部窗口内执行掩膜模板匹配
match = cv2.matchTemplate(search_crop, self._yellow_dot_template, cv2.TM_CCORR_NORMED, mask=self._yellow_dot_template_mask)
_, score, _, loc = cv2.minMaxLoc(match)
# 得分 >= 0.92 即可在连通域发生形变时持续锁定目标
```

### 4.2 红点与传送门识别
* **其他玩家红点**：BGR 通道阈值过滤：
  $$\text{Red Mask} = (R > 180) \land (G < 75) \land (B < 75)$$
  连通域面积在 $2 \sim 60\text{ px}$ 判定为红点玩家。
* **传送门蓝圈**：
  $$\text{Portal Mask} = (B > 180) \land (G > 130) \land (R < 100)$$
  连通域面积在 $4 \sim 120\text{ px}$ 提取外接圆心。

---

## 5. 小地图卷轴逆解与物理世界坐标映射

这是整个定位模块中数学推导最严谨的核心部分。

### 5.1 完整 Canvas 模板匹配主方案

```mermaid
flowchart LR
    A[地图数据 Canvas] -->|Base64 解码| B[完整灰度全图 full_gray: canvas_w × canvas_h]
    C[当前截图 inner_box] -->|灰度化| D[当前视口图 crop_gray: visible_w × visible_h]
    B & D --> E[cv2.matchTemplate: TM_CCOEFF]
    E --> F[minMaxLoc 求解最佳偏移: offset_x, offset_y]
    F --> G[计算全局 Canvas 坐标]
```

1. **模板匹配求解视口偏移**：
   ```python
   # full_gray: 完整地图缩略图 (大图)
   # crop_gray: 游戏画面截取的小地图内部视口 (小图)
   res = cv2.matchTemplate(full_gray, crop_gray, cv2.TM_CCOEFF)
   _, max_val, _, max_loc = cv2.minMaxLoc(res)
   offset_x, offset_y = max_loc[0], max_loc[1]
   ```
   `max_loc` 即为当前可视窗口左上角在全图 Canvas 中的像素偏移量。

2. **亚像素局部坐标转 Canvas 绝对坐标**：
   $$\text{canvas\_x} = \text{offset\_x} + (\text{norm\_x} \times \text{visible\_w})$$
   $$\text{canvas\_y} = \text{offset\_y} + (\text{norm\_y} \times \text{visible\_h})$$

3. **Canvas 绝对坐标转物理世界坐标**：
   $$\text{world\_x} = \text{round}\left( \text{canvas\_x} \times \frac{\text{miniMap.width}}{\text{canvas\_w}} - \text{miniMap.centerX} \right)$$
   $$\text{world\_y} = \text{round}\left( \text{canvas\_y} \times \frac{\text{miniMap.height}}{\text{canvas\_h}} - \text{miniMap.centerY} \right)$$

> [!IMPORTANT]
> `offset_x == 0` 或 `offset_y == 0` 是极其常见的合法匹配结果（例如地图卷轴正好停留在最左端或最顶端）。代码中必须使用独立的布尔变量 `matched_x = True` 判定，**绝对不能**写成 `if offset_x:`！

### 5.2 匹配失败时的几何兜底策略
当画面剧烈闪烁、黑屏或模板匹配得分偏低时，采用黄点在视口内的相对位置做线性插值保底：
```python
# 当黄点处于左侧 45% 以内，认定视口贴合最左侧；处于右侧 55% 以外，认定视口贴合最右侧；中间 10% 做线性过渡
if local_x <= visible_w * 0.45:
    offset_x = 0
elif local_x >= visible_w * 0.55:
    offset_x = canvas_w - visible_w
else:
    ratio = (local_x - visible_w * 0.45) / (visible_w * 0.10)
    offset_x = (canvas_w - visible_w) * ratio
```

---

## 6. 拓扑图吸附机制 (Snapping)

小地图换算得到的 `raw_world_pos` 存在 $\pm 5\text{ px}$ 的离散浮动与视觉量化误差。必须结合地图物理层（`PlatformGraph`）执行吸附：

### 6.1 平台吸附规则（站立状态）
1. 遍历当前 X 坐标覆盖的所有平台线段（Foothold），找到 Y 轴距离最近的平台。
2. **仅吸附 Y 轴**：
   $$\text{snapped\_x} = \text{raw\_wx}$$
   $$\text{snapped\_y} = \text{platform.surface\_y\_at}(\text{raw\_wx}) - 45$$
   （45px 为角色站立时脚底与身体判定中心的垂直偏移）。
3. **严禁将 X 轴吸附到平台中点**，否则角色在平台上左右移动时会导致坐标无法连续变化。

### 6.2 梯绳吸附规则（攀爬状态）
1. 当角色处于爬梯状态（由视觉姿态、无地面支撑或按住 Up/Down 触发）：
   $$\text{snapped\_x} = \text{ladder.x}$$
   $$\text{snapped\_y} = \text{clamp}(\text{raw\_wy}, \text{ladder.y1}, \text{ladder.y2})$$
2. 强制将 X 坐标锁死在梯子垂直中轴线上，Y 限制在梯子有效区间内。

---

## 7. 运动学连续滤波模型 (`InputAwareHorizontalKalman`)

小地图黄点是量化观测：黄点在同一个小地图像素格内移动时，换算出的 `raw_wx` 仍可能不变；若把每一帧都当作精确坐标，人物会被错误地吸回格点中心。当前主模型是 `src/vision/world_filter.py` 中的输入感知一维 Kalman 模型，状态为 `[x, vx]`。

### 7.1 运动模型参数
* 速度上限：$v_{\max} = 125.0 \times \frac{\text{speed\_percent}}{100.0}\text{ px/s}$；运行时 `movement_speed_percent` 来自 `config.json`。
* 按住方向键的推力加速度：`push_accel = 1500 px/s²`。
* 松键后的地面阻力减速度：`drag_accel = 900 px/s²`。
* 过程加速度噪声：`process_accel_noise = 520 px/s²`。
* 观测噪声下限：`measurement_noise_floor = 4 px²`。
* 单步预测 `dt` 限制在 `0~0.25s`，速度始终裁剪到 `[-v_max, +v_max]`。

方向键通过 `InputDriver.key_event_callback` 更新 `direction ∈ {-1, 0, +1}`，不是额外的坐标观测。按住方向时模型加速，松键时模型按阻力减速；因此被怪物撞击、短暂丢失黄点或同格量化期间仍能保留短时连续预测。

### 7.2 量化区间观测与重锚
对每个 `raw_wx`，以当前 `measurement_step_px` 的一半构造观测区间：

```text
[raw_wx - measurement_step_px / 2,
 raw_wx + measurement_step_px / 2]
```

* 预测值在区间内：不移动 X 均值，避免同一个量化格的 60Hz 重复观测把人物拉回格心。
* 预测值越过区间：只用最近的区间边界做 Kalman 校正，并把最终 X 投影回区间。
* 区间外创新达到 `max(60, measurement_step_px * 2.25)`：认为发生传送、坠落或强制位移，直接以 `raw_wx` 重锚并清零速度。
* 松键且量化观测连续稳定至少 `150ms`：施加 `vx=0` 约束，但保留当前格内的 X 均值。

`WorldCoordinateKalman` 仍保留在代码中作为早期二维常速度实现，但当前导航主链不调用它；Y 轴也没有进入当前主 Kalman，而是使用 `raw_wy` 与平台/绳索吸附结果。

### 7.3 当前坐标输出链
视觉线程先写入 `raw_world_pos`，再由 `InputAwareHorizontalKalman` 生成连续 X；`current_player_raw_world_pos` 始终保留未吸附坐标，供下跳、脱绳和异常位移判断。拓扑图 YOU 标记和导航使用滤波后的 X 加 raw Y，最后根据平台或梯绳状态生成 `snapped_pos`。

---

## 8. 复现指引与避坑指南

针对需要复现本模块的智能体，必须遵循以下核心准则：

1. **地图切换重置**：换图时必须调用 `reset_map_calibration()`，清空 `cached_inner_box`、模板缓存和历史轨迹，否则旧图的窗口尺寸会污染新图。
2. **防溢出裁剪**：裁剪 `inner_map` 时必须严格检查 `[by:by+bh, bx:bx+bw]` 是否超出截取图像边界，避免在游戏窗口缩放或拖拽时抛出 `IndexError`。
3. **EMA 平滑只用于速度**：
   - 提取的 `norm_pos` 必须保持原始亚像素值，直接提供给世界坐标与卷轴匹配计算。
   - EMA 平滑仅用于计算 `TrackerResult.velocity`，不得用于坐标映射，否则会导致换向时坐标产生严重的相位滞后。
4. **单通道模板匹配**：Canvas 模板匹配必须在单通道灰度图上执行（`cv2.COLOR_BGR2GRAY`），禁止在三通道彩色图上跑大尺寸匹配以保证每帧耗时 $< 2\text{ms}$。
