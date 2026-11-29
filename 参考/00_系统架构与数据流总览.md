# 系统架构与数据流协同总览

本文档为项目的总体架构与协同说明，旨在让其他智能体（AI Agent）或开发人员能够快速建立全局认知，理解各个模块之间的职责边界、数据流转路径、坐标系转换层级以及并发调度模型。

> 文档同步基线：2026-09-21。以下内容以当前代码为准；`config.json` 中的运行时覆盖值可能与代码默认值不同。

---

## 1. 系统分层架构

系统整体分为五层架构，各层单向依赖或通过明确定义的回调/事件进行通信：

```mermaid
graph TD
    subgraph Layer 1: 底层捕获与驱动层
        A1[ScreenCapture: DXGI / BitBlt]
        A2[InputDriver: Win32 ScanCode / PostMessage / SendInput]
        A3[WindowManager: Win32 HWND / ClientRect]
    end

    subgraph Layer 2: 视觉感知与特征提取层
        B1[MinimapTracker: 视口检测 / 黄点提取 / EMA滤波]
        B2[MainViewDetector: 名字牌识别 / 朝向判定 / 攻击盒生成]
        B3[MultiScaleMonsterBackend: 锚点金字塔匹配 / 线程池]
        B4[MapResolver: RapidOCR 地图名解析 / 怪物数据映射]
    end

    subgraph Layer 3: 状态估计与世界建模层
        C1[PlatformGraph: Foothold拓扑 / 梯绳图 / A*寻路]
        C2[WorldCoordinate: 卷轴逆解 / 平台吸附 / 梯绳中轴对齐]
        C3[InputAwareHorizontalKalman: 输入感知水平滤波 / 量化区间校准]
        C4[MOTTracker: 多目标时序滤波 / 阻尼外推 / 攻击新鲜度]
    end

    subgraph Layer 4: 规划与决策控制层
        D1[CombatFSM: 全局战斗状态机 / 索敌 / 靠近 / 攻击 / 拾取]
        D2[PlatformPatrolFSM: 宏观平台巡航 / 边调度 / 验证 / 恢复]
        D3[WorldRoutePlanner: WZ Type=2 跨地图传送门图 / 最优换图]
        D4[WaypointManager: 交互式航点录制 / 稀疏采样]
    end

    subgraph Layer 5: 动作执行与业务交互层
        E1[MotionController: 闭环行走 / 防跌落刹车 / 跑跳接力 / 攀爬]
        E2[GUI App: Tkinter 暗黑控制台 / 实时HUD / 调试仪表盘]
        E3[ReconnectController: 断线视觉识别 / 登录重连 / 状态恢复]
    end

    A1 --> B1 & B2
    B1 --> C2
    B2 --> C4
    C2 & C3 --> C1
    C1 & C4 --> D1
    D1 --> D2 & D3
    D1 & D2 --> E1
    E1 --> A2
    E3 --> A2
    D1 & C1 & B1 & B2 --> E2
```

---

## 2. 核心坐标系体系与换算链

系统内存在四个相互独立的坐标空间，开发与复现时必须严格隔离，严禁将不同坐标系数值直接进行算术运算：

| 坐标系名称 | 原点与范围 | 物理意义 | 典型变量名 |
| :--- | :--- | :--- | :--- |
| **主游戏视口坐标 (Viewport PX)** | 游戏客户区左上角为 `(0, 0)`，范围 `[0, W_win] × [0, H_win]` | 用于鼠标点击、主视口人物特征、怪物边框渲染、攻击判定盒 | `player_pos`, `attack_box`, `det_bbox` |
| **小地图视口坐标 (Minimap Inner PX)** | 小地图暗色内容画布左上角为 `(0, 0)`，尺寸 `[0, visible_w] × [0, visible_h]` | 提取黄点像素位置与归一化比例的基准 | `inner_box`, `subpixel_pos`, `pixel_pos` |
| **小地图完整 Canvas 坐标 (Canvas PX)** | 地图数据解码出的完整小地图图片左上角 `(0, 0)`，尺寸 `[0, canvas_w] × [0, canvas_h]` | 包含整个地图所有区域的小地图全貌，模板匹配与全局卷轴的基底 | `canvas_x`, `canvas_y`, `offset_x`, `offset_y` |
| **物理世界坐标 (World Coordinate)** | 地图官方 Foothold 坐标系，原点一般位于地图逻辑中心附近，单位为像素，Y轴向下为正（或官方物理系） | 平台线段、梯子、传送门、寻路图、跨图计算的统一基准 | `raw_wx`, `world_x`, `current_player_world_pos` |

### 坐标传递标准流水线：
```
[游戏截图帧]
    │
    ▼
1. 小地图内画布提取: inner_box = (bx, by, visible_w, visible_h)
    │
    ▼
2. 黄色连通域提取: 局部亚像素坐标 (local_x, local_y) -> 归一化 (norm_x, norm_y)
    │
    ▼
3. 卷轴逆解 (模板匹配): 完整 Canvas 上的偏移 (offset_x, offset_y)
    │  canvas_x = offset_x + local_x
    │  canvas_y = offset_y + local_y
    ▼
4. 线性缩放与中心偏移:
    │  world_x = round(canvas_x * (miniMap.width / canvas_w) - miniMap.centerX)
    │  world_y = round(canvas_y * (miniMap.height / canvas_h) - miniMap.centerY)
    ▼
5. 输入感知水平滤波: filtered_x = InputAwareHorizontalKalman.correct_measurement(raw_wx)
   （Y 轴保留 raw 世界坐标；平台/绳索吸附在后续拓扑层处理）
    │
    ▼
6. 拓扑图吸附 (Snapping):
    站在平台上: snapped_y = platform.surface_y_at(x) - 45
    在梯绳上: snapped_x = ladder.x, snapped_y = clamp(world_y, ladder.y1, ladder.y2)
```

---

## 3. 并发模型与线程架构

为了在保证 60+ FPS 流畅视觉感知的同时避免复杂计算导致控制卡顿，系统采用了多线程并发与无锁/细粒度锁设计：

```mermaid
sequenceDiagram
    autonumber
    participant GUI as GUI 渲染线程 (Tkinter)
    participant Vision as 视觉主线程 (60 FPS)
    participant MonsterBackend as 怪物模板工作池 (ThreadPool)
    participant Combat as 战斗决策线程 (CombatFSM)
    participant Driver as 底层输入模拟 (SendInput)

    Note over Vision: 抓取最新帧 ScreenCapture
    Vision->>Vision: 运行 MinimapTracker 提取角色世界坐标
    Vision->>Vision: 运行 MainViewDetector 计算人物朝向与名牌
    Vision->>MonsterBackend: 异步分发检测帧 (MonsterDetectionBatch)
    Note over MonsterBackend: 金字塔粗检 + 精检 + NMS
    MonsterBackend-->>Vision: 返回候选框并更新 MOT 时序追踪 (TrackedMob)
    
    Vision-->>Combat: 共享内存传递快照: (player_pos, facing, fresh_monsters)
    Note over Combat: 战斗 FSM 决策轮询 (约 30~50Hz)
    alt 攻击框内有新鲜怪物 (Priority Interrupt)
        Combat->>Driver: 发送瞬时攻击键 (Ctrl)
    else 巡航行进中
        Combat->>Combat: PlatformPatrolFSM 计算动作边 (walk / jump / climb)
        Combat->>Driver: 发送平走/跳跃序列
    end

    Vision-->>GUI: 传递带 HUD 标注的调试帧与状态指标
    GUI->>GUI: 刷新画布与仪表盘
```

### 关键数据一致性约定：
1. **快照式消费（Snapshot Isolation）**：`CombatFSM` 不直接持有视觉线程的正在修改中的变量，而是每轮决策前读取不可变的浅拷贝结果快照（`MainViewResult`）。
2. **时效性双重门控（Observation Freshness）**：渲染框允许由光流/惯性维持以保证人眼视觉连贯，但战斗判定函数 `is_fresh_attack_observation` 严格检查 `obs_age <= 0.50s` 且 `consecutive_full_scan_misses <= 20`，杜绝幽灵框导致空挥。
3. **攻击瞬时短路（Priority Interrupt）**：当底层走位控制器 `MotionController.walk_to_x` 正在执行平走时，每 10ms 检查一次 `priority_interrupt_checker()`，若怪物进入攻击盒立即松开方向键并终止走位，让出 CPU 执行权给攻击分支。
4. **输入与 UI 线程隔离**：断线重连线程不直接操作 Tk 控件，而是将状态放入 `_reconnect_ui_queue`，由 GUI 主线程定时消费；地图拓扑哨兵线程也通过事件唤醒，避免每次按键创建 OCR 线程。
5. **拓扑缓存优先级**：加载地图拓扑时先查内存缓存，再校验并读取 `assets/topology_cache/*.json` 落盘缓存；源地图 JSON、标定文件或 WZ 源签名变化时自动放弃旧缓存并重建。

---

## 4. 模块文档体系索引

为了完整复现各个子系统，请按需深入阅读对应子模块的详细说明文档：

1. **定位与坐标解算**：[01_小地图定位与世界坐标解算.md](./01_小地图定位与世界坐标解算.md)
   - 包含：小地图内框检测、HSV 黄点提取、完整 Canvas 模板匹配逆解卷轴、平台/梯绳吸附、运动学模型。
2. **人物主视口识别**：[02_主视口人物识别与朝向判定.md](./02_主视口人物识别与朝向判定.md)
   - 包含：名字牌自适应颜色指纹、6 分区重叠空间多部件分解、多模态朝向判定、攻击动作保护锁。
3. **怪物识别与追踪**：[03_多尺度怪物识别与时序追踪.md](./03_多尺度怪物识别与时序追踪.md)
   - 包含：Sobel 锚点特征提取、金字塔粗精匹配架构、MOT 阻尼时序外推、攻击有效性硬超时。
4. **拓扑建模与路径规划**：[04_拓扑地图建模与路径规划.md](./04_拓扑地图建模与路径规划.md)
   - 包含：Foothold/梯绳聚类、动作转移边生成（下跳/跳跃/攀爬）、A* 平台寻路、跨图传送门编排。
5. **战斗状态机与巡逻决策**：[05_战斗状态机与多层巡逻决策.md](./05_战斗状态机与多层巡逻决策.md)
   - 包含：双层状态机（BotState + PatrolPhase）、闭环行走防跌落、起跳线门控、卡死检测与脱困恢复。

### 当前实现补充

- `InputAwareHorizontalKalman` 是导航、平台定位和拓扑图 YOU 标记使用的主水平坐标模型；早期 `HorizontalMotionModel` 仍接收输入作为并行对照，但不是当前主输出。
- 地图拓扑缓存为版本 2 JSON，缓存内含平台、梯绳、动作边、传送点、Canvas 元数据和标定样本，不依赖重启后仍存在的内存状态。
- 拓扑图会绘制 WZ `type/pt=1` 隐藏传送点与 `type/pt=2` 普通传送点；`type=0` 出生点不绘制为可触发传送点。跨地图 `WorldRoutePlanner` 仍只把 `type=2` 作为跨图出口。
- `ReconnectController` 是独立于战斗 FSM 的 F6 重连状态机，使用登录参考图做连续两帧确认，并通过 DPAPI 保护经典客户端密码。
