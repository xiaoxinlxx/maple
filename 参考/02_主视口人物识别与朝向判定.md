# 02_主视口人物识别与朝向判定说明文档

## 1. 模块定位与核心职责

在主游戏视口（Main Viewport）中，角色本体是索敌攻击、受击判断、近身对齐与技能判定的几何中心。主视口分辨率通常为 `800×600`、`1024×768` 或 `1920×1080`，画面中充斥着复杂的怪物、地形纹理、天气粒子和技能光效。

本模块的核心职责包括：
1. **角色主视口定位**：基于角色专属名字牌（Nametag）与勋章的高鲁棒性视觉检测，定位角色脚底站立线（Foothold Anchor）与身体中心坐标 `(px, py)`。
2. **抗遮挡多部件空间分解**：在角色攀爬绳梯、释放大范围技能或受击闪白导致名字牌局部被遮挡时，通过多重重叠小部件聚类投票，保持 60+ FPS 稳定追踪。
3. **多玩家防误认（Disambiguation）**：自适应提取自身名字牌的 HSV 颜色指纹，并结合主视口摄像机居中先验，从多人同屏画面中精准锁定自身角色。
4. **多模态视觉朝向识别（Facing Direction Engine）**：融合视觉局部特征模板、双门限滞后滤波、硬件按键状态检测与运动学外推，实现 $< 4\text{ms}$ 零迟滞朝向瞬时翻转。
5. **攻击动作锁（Attack Action Lock）**：在挥刀、施法动画和剑气光效遮蔽角色面部时，对朝向施加状态锁，彻底杜绝朝向在技能期间因光效误翻转。
6. **动态攻击判定盒推导**：根据实时朝向与技能范围，计算前方攻击盒、后方回身盒与游击拉扯盒（Skirmish Box）。

---

## 2. 核心数据模型

### 2.1 主视口检测结果 (`MainViewResult`)

```python
@dataclass
class MainViewResult:
    player_found: bool = False                      # 主视口中是否成功识别角色
    player_pos: Optional[Tuple[int, int]] = None    # 角色身体中心 (px, py) 视口坐标
    player_bbox: Optional[Tuple[int, int, int, int]] = None  # 角色身体包围盒 (x, y, w, h)
    feature_bbox: Optional[Tuple[int, int, int, int]] = None # 匹配到的帽子/面部特征框
    facing_direction: str = "right"                 # 角色当前朝向: "left" 或 "right"
    facing_confidence: float = 1.0                  # 朝向判定置信度 (0.0~1.0)
    is_facing_locked: bool = False                  # 当前是否处于攻击动作保护锁中
    attack_box: Optional[Tuple[int, int, int, int]] = None      # 当前主要攻击判定盒 (x, y, w, h)
    rear_attack_box: Optional[Tuple[int, int, int, int]] = None # 单向技能转身攻击候选盒
    front_skirmish_box: Optional[Tuple[int, int, int, int]] = None # 前方游击拉扯盒
    rear_skirmish_box: Optional[Tuple[int, int, int, int]] = None  # 后方游击拉扯盒
    monsters: List[Any] = field(default_factory=list)          # 当前视口内可见的所有怪物目标
    locked_target: Optional[Any] = None             # 当前锁定的最优攻击怪物
    proc_time_ms: float = 0.0                       # 本帧处理耗时 (ms)
    timestamp: float = 0.0                          # 时间戳
```

---

## 3. 角色定位与名字牌多部件空间分解

### 3.1 名字牌与真实脚底站立线（Foothold Anchor）模式匹配

用户只需在配置目录下提供一张模板切片 `assets/templates/player_nametag.png`。系统根据宽高比自适应分为两种工作模式：

```mermaid
flowchart TD
    A[载入 player_nametag.png] --> B{宽高比 w/h >= 1.8 或 h <= 50?}
    B -- 是: 纯名牌/勋章模式 --> C[脚底 line 在名牌顶边: feet_offset_y = 0]
    C --> D[包围盒: char_h = 55, char_w = w * 0.45]
    B -- 否: 角色全身大框模式 --> E[脚底 line 位于名牌上方 45px]
    E --> F[包围盒: char_h = h - 45, char_w = w]
```

* **模式 1（名牌/勋章长条模式）**：常见切片仅包含角色脚下的深蓝/深棕名字牌。脚底站立点即为名牌顶部水平切线，身体中心位于名牌中心上方约 27px 处。
* **模式 2（全身竖框模式）**：切片包含帽子至名牌的整身画面。名牌底边向上 45px 判定为实际踏足表面。

### 3.2 动态自适应颜色指纹（Color Fingerprint）提取

不同职业或公会的名字牌底色略有差异（青蓝色、深黑色、棕色等）。系统启动时自动分析模板，提取专属颜色指纹：
1. 转换至 HSV 空间。
2. 过滤掉边缘纯黑阴影（$V < 35$）以及内部白色文字笔画（$S < 30 \land V > 200$）。
3. 计算剩余有效背景像素的中位数：$H_{\text{dom}}, S_{\text{dom}}, V_{\text{dom}}$。
4. 生成动态 HSV 容差掩码区间：
   $$\text{Hue Range} = [H_{\text{dom}} - 18, H_{\text{dom}} + 18]$$
   $$\text{Sat Range} = [\max(25, S_{\text{dom}} - 75), 255]$$
   $$\text{Val Range} = [\max(35, V_{\text{dom}} - 75), 255]$$

### 3.3 六分区重叠空间多部件分解（抗绳梯与技能遮挡）

角色在攀爬绳梯、释放群攻技能或被伤害数字（Damage Skins）覆盖时，完整名字牌极易失分。为此，算法将名字牌切分为 **多尺度空间子部件**：

```
+-----------------------------------+
|      top_left  |  top_mid  |  top_right   |  (上半部：0 ~ h/2)
+-----------------------------------+
|    bottom_left | bottom_mid| bottom_right |  (下半部：h/2 ~ h)
+-----------------------------------+
|<--- 40% w ---->|           |<--- 45% w --->|
```

1. **基础部件**：`nametag_full`、`nametag_left`（左半部）、`nametag_right`（右半部）、`nametag_mid`（中央部）。
2. **6 个重叠小分区**：`top_left`, `top_mid`, `top_right`, `bottom_left`, `bottom_mid`, `bottom_right`。
3. **每个部件绑定相对偏移向量**：例如 `top_left` 命中的局部坐标，加上预设的 `(+offset_x, +offset_y)`，能够反推出完整名字牌的基准中心。
4. **一致性投票聚类（Consensus Voting）**：
   - 收集所有子部件的响应极大值点。
   - 对预测出的中心点执行距离聚类（距离门限 $\le 6\text{ px}$）。
   - 即使 6 个部件中有 4 个被绳子或剑气遮挡，仅凭剩余 2 个部件的重合投票，依然能 100% 准确重构角色脚底位置。

### 3.4 多玩家防误认（Disambiguation）

当画面出现其他玩家时，通过联合代价函数进行排除：
$$\text{Cost} = \lambda_1 \cdot (1 - \text{TemplateScore}) + \lambda_2 \cdot \text{ColorProfileMismatch} + \lambda_3 \cdot \frac{\text{DistanceToScreenCenter}}{\text{ScreenDiagonal}}$$
* 自身角色绝大多数时间处于镜头居中视野附近。
* 只有名字牌颜色指纹完全匹配且距离摄像机中心合理的候选才被认定为自身角色。

---

## 4. 多模态视觉朝向判定引擎

角色朝向判定必须做到 **零迟滞（Zero Latency）** 与 **零抖动（Zero Jitter）**。

### 4.1 四模态感知架构

```mermaid
graph TD
    A[当前帧截屏] --> B1[视觉特征互相关匹配: 头发/帽子/服饰]
    A --> B2[硬件物理按键采样: GetAsyncKeyState VK_LEFT/RIGHT]
    A --> B3[运动学模型水平速度: vx 方向]
    A --> B4[攻击保护锁状态: facing_lock_until]

    B4 -- 处于保护期 --> C[强制维持上一稳定朝向]
    B4 -- 未锁定 --> D[多模态仲裁器]
    B1 & B2 & B3 --> D
    D --> E[双门限滞后滤波器: Hysteresis Filter]
    E --> F[输出最终朝向: left / right]
```

### 4.2 视觉特征匹配与双门限滞后判定（Hysteresis Thresholding）

用户配置 `facing_templates_gray`（角色面部、帽子或衣服特征），包含向左和向右两组模板。
计算归一化相关系数：
$$S_{\text{left}} = \max \text{matchTemplate}(\text{ROI}, T_{\text{left}}, \text{TM\_CCOEFF\_NORMED})$$
$$S_{\text{right}} = \max \text{matchTemplate}(\text{ROI}, T_{\text{right}}, \text{TM\_CCOEFF\_NORMED})$$

#### 转向仲裁规则：
```python
FACING_FEATURE_VISIBLE_SCORE = 0.60   # 基础可见度阈值
FACING_SWITCH_MIN_SCORE = 0.60        # 允许转身的最低分数
FACING_SWITCH_MIN_MARGIN = 0.025      # 滞后差值门限
FACING_SWITCH_IMMEDIATE_SCORE = 0.75  # 立即转身的置信度门限
FACING_SWITCH_IMMEDIATE_MARGIN = 0.10 # 立即转身的差值门限

score_diff = abs(S_left - S_right)

# 1. 强置信度瞬时翻转 (无需防抖等待，响应速度 < 4ms)
if best_score >= FACING_SWITCH_IMMEDIATE_SCORE and score_diff >= FACING_SWITCH_IMMEDIATE_MARGIN:
    self.current_facing = "left" if S_left > S_right else "right"
    self._facing_pending_count = 0

# 2. 常规滞后防抖翻转 (需要连续 2 帧稳定超过 Margin)
elif best_score >= FACING_SWITCH_MIN_SCORE and score_diff >= FACING_SWITCH_MIN_MARGIN:
    candidate_facing = "left" if S_left > S_right else "right"
    if candidate_facing != self.current_facing:
        if self._facing_pending_direction == candidate_facing:
            self._facing_pending_count += 1
            if self._facing_pending_count >= 2:
                self.current_facing = candidate_facing
                self._facing_pending_count = 0
        else:
            self._facing_pending_direction = candidate_facing
            self._facing_pending_count = 1
```

### 4.3 硬件物理按键介入（Hardware State Bypass）
通过 Windows API 直接读取键盘控制器状态：
```python
is_left_down = bool(user32.GetAsyncKeyState(0x25) & 0x8000)
is_right_down = bool(user32.GetAsyncKeyState(0x27) & 0x8000)
```
当检测到明确的左/右按键按下且角色未被障碍物阻挡时，直接介入并提高对应方向的仲裁权重，使得角色在起步走动瞬间攻击判定盒即刻完成翻转。

---

## 5. 攻击动作保护锁 (`lock_facing_during_attack`)

### 5.1 为什么必须设置动作保护锁？
角色在挥刀、施展魔法（如群攻冰雷、落雷、飞镖）时：
1. 身体会做出大幅度的前倾、后仰或跳起动作。
2. 武器刀光、魔法爆炸特效会瞬间覆盖角色面部和头部。
3. 此时视觉特征匹配得分会骤降至 $0.35 \sim 0.55$，极易因为光效的随机像素导致朝向在攻击瞬间发生“伪翻转”（例如本来向右挥刀，突然因为左侧光效误判向左，导致后续技能全部打空）。

### 5.2 锁定逻辑实现
```python
def lock_facing_during_attack(self, facing: Optional[str] = None, duration_sec: float = 0.45):
    """
    当战斗决策层发送攻击键时调用。
    :param facing: 发起攻击时的明确朝向
    :param duration_sec: 攻击动作持续时间 (默认 450ms，根据职业攻速配置)
    """
    now = time.perf_counter()
    if facing in ("left", "right"):
        self.current_facing = facing
    self._facing_pending_direction = None
    self._facing_pending_count = 0
    # 在当前时间基础上延长锁定截止时限
    self.facing_lock_until = max(self.facing_lock_until, now + max(0.0, float(duration_sec)))
```
在主视口检测循环中，若 `now < self.facing_lock_until`，跳过所有视觉朝向翻转逻辑，强制保持当前朝向，并将 `is_facing_locked` 设为 `True`。

---

## 6. 攻击判定盒与游击拉扯盒生成

攻击判定盒（Attack Bounding Box）是判断怪物是否处于命中范围的核心几何体。

```
                       [attack_reach_y_up]
                               ▲
                               │
               +---------------+---------------+
               |               |               |
[behind_reach] |   角色中心    |               | [attack_reach_x]
<------------->|    (px, py)   |               |---------------->
               |               |               |
               +---------------+---------------+
                               │
                               ▼
                      [attack_reach_y_down]
```

### 6.1 几何推导公式

设定角色身体中心像素坐标为 $(P_x, P_y)$：
* `reach_x`：武器或技能横向打击距离（例如普通近战 240px，魔法 400px）。
* `reach_y_up`：技能上方判定跨度（默认约 140px）。
* `reach_y_down`：技能下方判定跨度（默认约 140px）。
* `behind_x`：身后盲区判定距离（如刀光残留，通常 40px）。

#### 当角色朝向为 `right` 时：
$$\text{Box}_x = P_x - \text{behind\_x}$$
$$\text{Box}_y = P_y - \text{reach\_y\_up}$$
$$\text{Box}_w = \text{reach\_x} + \text{behind\_x}$$
$$\text{Box}_h = \text{reach\_y\_up} + \text{reach\_y\_down}$$

#### 当角色朝向为 `left` 时：
$$\text{Box}_x = P_x - \text{reach\_x}$$
$$\text{Box}_y = P_y - \text{reach\_y\_up}$$
$$\text{Box}_w = \text{reach\_x} + \text{behind\_x}$$
$$\text{Box}_h = \text{reach\_y\_up} + \text{reach\_y\_down}$$

### 6.2 扩展判定盒
1. **单向技能回身盒 (`rear_attack_box`)**：如果技能是单向打击，后方如果有怪，通过此盒判断“是否只需转个身就能直接攻击”。
2. **游击拉扯盒 (`skirmish_box`)**：对于远程职业（飞侠、弓箭手），怪如果贴脸太近（$d < 60\text{ px}$）无法射击，通过近身拉扯盒触发“后退一步再射击”决策。

---

## 7. 复现指引与工程建议

1. **模板分辨率匹配**：
   - 名字牌模板 `player_nametag.png` 的尺寸必须与游戏运行分辨率严格对应（不要将 800x600 下截取的名字牌用于 1080p 客户端）。
2. **线程隔离**：
   - 主视口特征检测计算量小（$< 3\text{ms}$），与小地图定位处于同一视觉主线程运行。
   - 检测结果打包为 `MainViewResult` 不可变对象向战斗线程提供，避免并发读写。
3. **坐标空值保护**：
   - 若角色因切图、黑屏、瞬移导致 `player_found = False`，`player_pos` 必须置为 `None`，同时保持上一帧的 `facing_direction`，禁止重置为默认朝向造成判定盒闪烁。
