# 03_多尺度怪物识别与时序追踪说明文档

## 1. 模块定位与核心职责

在冒险岛的战斗场景中，怪物具备多帧动画（走动、静止、受击后仰闪白、施法、死亡消散）、尺寸形变、以及不同地图分辨率下的缩放差异。单纯依赖传统单尺度静态模板匹配会出现帧率低、漏检率高、受击闪白后目标丢失以及幽灵框（已死亡怪物残留）等严重问题。

本模块构建了一套完整的 **“多尺度模板粗精双层匹配 + 连续时序多目标追踪 (MOT) + 攻击时效硬门控”** 体系，核心职责包括：
1. **模板规范与不变锚点特征自动提取**：支持带 Alpha 透明通道的怪物 Sprite，自动通过梯度能量算子提取眼部/面部等高反差抗遮挡核心锚点。
2. **金字塔粗精双级加速架构**：利用金字塔粗检（0.6x 降采样，支持 CUDA/多线程）极速缩减搜索空间，原分辨率精检校准置信度，单帧耗时 $< 4\text{ms}$。
3. **NMS 非极大值抑制**：剔除不同尺度与多模板在同一实体上产生的重叠候选框。
4. **MOT 多目标时序追踪（TrackedMob）**：具备毫秒级物理惯性外推、指数加权平滑滤波（EMA）与自适应生命周期管理。
5. **攻击有效性硬门控（Attack Observation Freshness）**：严格隔离“视觉平滑框”与“攻击决策有效性”，彻底消除攻击空挥。
6. **最优目标锁定与防抖保持（Hold Latch）**：实现攻击盒内就近索敌与受击闪烁防抖。

---

## 2. 核心数据模型

### 2.1 时序追踪目标 (`TrackedMob`)

```python
@dataclass
class TrackedMob:
    track_id: int                                   # 全局唯一自增追踪 ID
    name: str                                       # 怪物名称或类别 (如 "mob_3210800")
    bbox: Tuple[int, int, int, int]                 # 当前估算的视口包围盒 (x, y, w, h)
    cx: float                                       # 目标中心点 X (浮点精度)
    cy: float                                       # 目标中心点 Y (浮点精度)
    w: float                                        # 目标宽度
    h: float                                        # 目标高度
    score: float                                    # 最近一次模板匹配置信度 (0.0~1.0)
    vx: float = 0.0                                 # 水平速度估计 (px/帧)
    vy: float = 0.0                                 # 垂直速度估计 (px/帧)
    hits: int = 1                                   # 累计连续匹配命中次数
    time_since_update_sec: float = 0.0              # 距离上一次观测更新的时间差 (秒)
    last_update_ts: float = field(default_factory=time.perf_counter) # 真实模板命中的单调时钟
    last_track_ts: float = field(default_factory=time.perf_counter)  # 光流/时序外推更新的单调时钟
    consecutive_full_scan_misses: int = 0           # 连续完整扫描漏检批次数
    attack_observation_hard_timeout_sec: float = 0.50 # 攻击判定硬超时阈值 (默认 500ms)
    attack_observation_hard_timeout_enabled: bool = True
```

### 2.2 战斗决策目标快照 (`MonsterTarget`)

```python
@dataclass
class MonsterTarget:
    name: str
    bbox: Tuple[int, int, int, int]         # (x, y, w, h)
    center: Tuple[int, int]                  # (cx, cy)
    score: float                             # 置信度
    distance: float                          # 距离角色身体中心的欧氏像素距离
    is_in_attack_range: bool = False         # 是否落在当前主要攻击判定盒内
    relative_direction: str = "right"        # 相对角色的方位 ("left" 或 "right")
    track_id: Optional[int] = None           # 绑定的 MOT Track ID
    last_update_ts: float = 0.0
    consecutive_full_scan_misses: int = 0
    is_fresh_for_attack: bool = False        # 是否通过攻击新鲜度校验
```

---

## 3. 模板数据结构与不变锚点特征自动提取

### 3.1 模板目录与文件规范
所有怪物模板按官方标准 Mob ID 分目录存储在 `templates/<MobID>/` 下，例如：
```
templates/
└── 3210800/             # 猴子 (Lupin)
    ├── mob_global.png   # 带透明 Alpha 通道的全身 Sprite
    └── mob.png          # 局部高反差面部切片 (可选，若无则自动提取)
```

### 3.2 不变锚点特征自动提取算法 (`auto_extract_anchor_feature`)

怪物的肢体、尾巴在行走动画中摆动剧烈，但面部/眼部特征几何结构高度稳定且反差强烈。系统利用 Sobel 梯度能量图自动定位最佳局部特征：

```mermaid
flowchart TD
    A[载入 RGBA 模板图] --> B[提取 Alpha 掩膜并腐蚀 3x3 排除透明边缘]
    B --> C[计算水平与垂直 Sobel 梯度: Gx, Gy]
    C --> D[计算梯度幅值: Grad = sqrt Gx^2 + Gy^2 * Mask]
    D --> E[限制搜索区域在怪物上半身: 高度前 75%]
    E --> F[2D 均值卷积滤波计算局部能量分布]
    F --> G[minMaxLoc 寻找最大能量峰值作为锚点]
    G --> H[输出锚点切片: fx, fy, fw, fh]
```

#### 算法实现源码：
```python
def auto_extract_anchor_feature(gray: np.ndarray, alpha: Optional[np.ndarray] = None) -> Tuple[int, int, int, int]:
    h, w = gray.shape[:2]
    # 1. 提取有效 Alpha 掩码并轻微腐蚀，排除外轮廓反走样像素
    mask = (alpha > 50).astype(np.float32) if alpha is not None else np.ones((h, w), dtype=np.float32)
    eroded_mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    
    # 2. 计算 Sobel 梯度幅值图
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2) * eroded_mask
    
    # 3. 设定特征窗大小 (约占整身宽度的 32%、高度的 32%)
    fw = max(16, int(w * 0.32))
    fh = max(14, int(h * 0.32))
    
    # 4. 只在怪物的上半身 (0 ~ 75% 高度) 区域搜索面部特征
    valid_grad = grad_mag[:int(h * 0.75), :]
    kernel = np.ones((fh, fw), dtype=np.float32)
    energy_map = cv2.filter2D(valid_grad, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    
    # 5. 寻找能量最大位置
    _, _, _, max_loc = cv2.minMaxLoc(energy_map)
    fx = max(0, min(w - fw, max_loc[0] - fw // 2))
    fy = max(0, min(h - fh, max_loc[1] - fh // 2))
    return fx, fy, fw, fh
```

---

## 4. 金字塔粗精双级匹配与加速架构

如果直接拿多个几十像素的模板在 1080p 画面上全图跑 `matchTemplate`，帧率通常只有 10~15 FPS。本系统采用两级流水线实现 60+ FPS：

```mermaid
sequenceDiagram
    autonumber
    participant Frame as 原图帧 (1920x1080)
    participant Coarse as 粗检引擎 (0.6x 尺度空间)
    participant NMS as 粗检 NMS 去重
    participant Fine as 精检引擎 (原分辨率裁剪区)
    participant Tracker as MOT 时序追踪器

    Frame->>Coarse: 降采样至 0.6x，使用掩码模板并行扫描
    Note over Coarse: 支持 CUDA 加速或 4~8 线程并发
    Coarse-->>NMS: 收集所有高分响应候选点
    NMS-->>Fine: 过滤多尺度重叠框，映射回原图并裁切局部 ROI
    Fine->>Fine: 原图精细模板匹配，计算亚像素几何中心
    Fine-->>Tracker: 交付高质量候选集 (x, y, w, h, score, name)
```

### 4.1 屏蔽排除区域（Exclusion Masks）
在匹配前，必须将屏幕上的固定 UI 区域（小地图窗口、底部血条、技能栏、聊天框）在掩码中置零，避免地图图标或技能图标被误判为怪物。

### 4.2 非极大值抑制（NMS）
在同一只怪物身上，由于动画形变或多尺度搜索，可能会同时激活 0.9x、1.0x、1.1x 三个检测框。采用标准 IoU 去重：
$$\text{IoU}(B_1, B_2) = \frac{\text{Area}(B_1 \cap B_2)}{\text{Area}(B_1 \cup B_2)}$$
设定 $\text{NMS Threshold} = 0.35$。排序后保留置信度最高的一个，抑制其余冗余框。

---

## 5. 多目标时序追踪器 (`TrackedMob`)

### 5.1 物理预测外推 (`predict`)
在两次模板完整扫描之间，或者目标短暂受击闪白导致检测掉帧时，MOT 追踪器依靠物理时间与阻尼模型维持生命周期：
```python
def predict(self, dt_sec: float):
    # 速度阻尼衰减系数 (阻尼率 3.0，最小保留 0.2 保底惯性)
    decay = max(0.2, 1.0 - dt_sec * 3.0)
    self.cx += self.vx * dt_sec * 60.0 * decay
    self.cy += self.vy * dt_sec * 60.0 * decay
    self.bbox = (int(self.cx - self.w / 2), int(self.cy - self.h / 2), int(self.w), int(self.h))
    self.time_since_update_sec += dt_sec
```

### 5.2 观测关联与平滑滤波更新 (`update`)
采用贪心匹配或匈牙利算法，将新一轮检测框与现有追踪目标根据中心距离（门限 $< 65\text{ px}$）与 IoU 进行关联：
```python
def update(self, det_bbox, det_score, det_name, current_ts):
    new_w, new_h = float(det_bbox[2]), float(det_bbox[3])
    new_cx = float(det_bbox[0]) + new_w / 2.0
    new_cy = float(det_bbox[1]) + new_h / 2.0

    dt = max(0.005, current_ts - self.last_update_ts)
    inst_vx = (new_cx - self.cx) / (dt * 60.0)
    inst_vy = (new_cy - self.cy) / (dt * 60.0)

    # 指数移动平均平滑 (EMA)
    self.vx = 0.35 * self.vx + 0.65 * inst_vx
    self.vy = 0.35 * self.vy + 0.65 * inst_vy
    self.cx = 0.75 * new_cx + 0.25 * self.cx
    self.cy = 0.75 * new_cy + 0.25 * self.cy
    self.w = 0.7 * new_w + 0.3 * self.w
    self.h = 0.7 * new_h + 0.3 * self.h

    self.bbox = (int(self.cx - self.w / 2), int(self.cy - self.h / 2), int(self.w), int(self.h))
    self.score = det_score
    self.hits += 1
    self.time_since_update_sec = 0.0
    self.last_update_ts = current_ts
    self.last_track_ts = current_ts
    self.consecutive_full_scan_misses = 0
```

### 5.3 失活与回收
当一个目标满足以下任一条件时，从追踪列表中剔除：
1. `time_since_update_sec > tracker_buffer_time_sec`（由 `tracker_buffer_ms` 控制，GUI 当前允许 `0~400ms`；代码默认 `120ms`，当前 `config.json` 若设为 `100ms` 就按 `100ms` 执行）。
2. `consecutive_full_scan_misses >= 3`（连续 3 次大图完整模板扫描未见）。

---

## 6. 统一攻击时效性硬门控 (`is_fresh_attack_observation`)

这是保证打怪**绝不打空挥、不打尸体**的关键逻辑。

### 6.1 视觉连贯性与攻击判定解耦
* **人眼视觉感受**：需要怪物框流畅不闪烁，因此允许光流和速度外推在受击闪白的 0.2 秒内画出黄色/蓝色预测框。
* **战斗决策判定**：必须严格依赖“真实模板命中”。追踪缓冲只用于短时遮挡/闪白期间保持框，不会把目标变成新的模板命中；怪物死亡后会进入 0.5 秒的消散动画，如果外推继续生效，挂机脚本就会一直对着空气挥刀。

### 6.2 判定函数规范
```python
ATTACK_OBSERVATION_MAX_AGE_SEC = 0.50  # 真实命中最大容忍时限 500ms
ATTACK_OBSERVATION_MAX_MISSES = 20     # 最大容忍连续漏检次数

def is_fresh_attack_observation(target: Any, now: Optional[float] = None) -> bool:
    current = time.perf_counter() if now is None else float(now)
    obs_age = current - target.last_update_ts
    
    # 1. 硬超时限制：如果已经超过 500ms 没有真实模板命中，坚决判定为无效目标
    if obs_age > ATTACK_OBSERVATION_MAX_AGE_SEC:
        return False

    # 2. 光流有效性：若光流仍在持续跟踪且在 300ms 刷新内
    track_age = current - getattr(target, "last_track_ts", 0.0)
    if track_age <= 0.30 and obs_age <= ATTACK_OBSERVATION_MAX_AGE_SEC:
        return True

    # 3. 扫描漏检次数
    misses = getattr(target, "consecutive_full_scan_misses", 0)
    return misses <= ATTACK_OBSERVATION_MAX_MISSES and obs_age <= ATTACK_OBSERVATION_MAX_AGE_SEC
```
只有 `is_fresh_for_attack == True` 的目标，才会被赋予红色攻击框（HUD Red Box）并触发战斗状态机执行普攻或技能。

---

## 7. 最优目标锁定与防抖保持（Hold Latch）

### 7.1 索敌优先级评分
遍历当前视口内所有有效目标，按以下规则筛选 `locked_target`：
1. **必须处于攻击判定盒内**（`is_in_attack_range == True`）。
2. **方位一致性优先**：与角色当前朝向一致的目标优先级显著高于身后盲区目标。
3. **距离最小优先**：按与角色身体中心的二维欧氏距离排序。

### 7.2 锁定保持窗口（Hold Latch）
```python
# 防止因怪物轻微后仰导致单帧距离变化，在两只怪之间高频切换目标
if self._locked_target_id is not None and now < self._locked_target_until:
    # 如果先前锁定的目标仍然存在且新鲜，强制继续保持锁定
    previous_target = find_target_by_id(self._locked_target_id)
    if previous_target and previous_target.is_fresh_for_attack:
        return previous_target

# 否则重新选出最佳目标并重置保持时间 (150ms)
self._locked_target_id = best_target.track_id
self._locked_target_until = now + 0.15
```

---

## 8. 复现指引与工程建议

1. **模板尺度校准（Template Scale）**：
   - 官方 WZ 提取的 Sprite 尺寸与游戏客户端渲染可能存在固定缩放（例如 1080p 客户端相比经典版放大了 1.41 倍）。
   - 在初始化 `MonsterTemplateMatcher` 时，需设置全局 `scale=1.41`，使模板分辨率与画面实际渲染大小 1:1 对齐。
2. **线程池隔离**：
   - 模板匹配必须在独立的后台工作线程池（`max_workers=4`）中异步执行，通过 generation 标号丢弃因切图导致晚到的检测批次。
   - 主检测循环消费最新不可变检测包（`MonsterDetectionBatch`），保证画面捕获不发生阻塞。
3. **透明通道掩模必选**：
   - 调用 `cv2.matchTemplate` 时必须传入 Alpha 转换得到的 `mask`，使用 `cv2.TM_CCORR_NORMED`。若不带掩码，模板四周的透明区域会被当成纯黑像素匹配，导致在复杂背景下置信度严重下降。
