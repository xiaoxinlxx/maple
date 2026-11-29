# ARCHITECTURE.md — 非阻塞四层流水线（项目基准架构）

> 基线版本 v1.0 ｜ 建立日期 2026-11-29 ｜ 来源：项目所有者给出的架构思路
> 本文件是**架构基准**：任何实现与本文冲突时，以本文为准；若要偏离，必须在 `DECISIONS.md` 留痕。

---

## 0. 一句话原则

把 **Python + YOLO + 键鼠控制 + 巡逻打怪** 串成一条**非阻塞四层流水线**：
**每帧只做一次推理、一次状态机推进，绝不在主循环里写死 `sleep()` 卡住画面识别。**

---

## 1. 数据流（4 个核心模块）

```text
[1. 画面采集] ──▶ [2. YOLO 识别 + 坐标提取] ──▶ [3. 巡逻打怪状态机] ──▶ [4. 差量键鼠驱动]
  (WGC/DXGI)          (best.onnx / GPU 推理)        (非阻塞时间戳 FSM)        (SendInput / HID)
```

四层之间的契约：
- 视觉层只产出**数据快照**（玩家坐标、怪物列表、时间戳），永不直接按键；
- 决策层只读快照 + 自己的时间戳，产出**意图**（要走哪个方向 / 是否出手 / 要不要爬绳）；
- 驱动层只执行意图，负责**差量同步**（该按才按、该放才放）与**异常兜底**（`release_all`）。

---

## 2. 各层职责与硬性要求

### 2.1 画面采集层（capture）
- 优先 WGC / DXGI（当前实现：WGC + 客户区裁剪）；
- 主循环 20~30 FPS，用**时间间隔**控制节拍，不用死 `sleep` 阻塞识别；
- 采集失败/无新帧时返回 `None`，由上层按"快照过期"处理，不得抛异常中断。

### 2.2 视觉识别层（detector）
- 模型**只加载一次**（onnxruntime），provider 选择 CUDA → DirectML → CPU 自动降级，并**打印实际 provider**；
- 每帧输出两类坐标：
  - **玩家**：脚底中心 `((x1+x2)/2, y2)`；本项目额外用「铭牌 + 帽子(左右)」做主定位，小地图黄点做世界坐标；
  - **怪物**：框中心或底边中点；训练时加入掉落卡片 / 宠物等负样本，避免对着卡片放技能（已排除 UI 区域）。
- 推理频率可降（`yolo_every_n`），但**控制线程永不等待推理**。

### 2.3 巡逻打怪决策层（bot_fsm）⭐ 核心
**禁止**写"按下左键 → sleep(2) → 攻击"这类死流程，必须是非阻塞状态机：

1. **索敌**：先按同层过滤 `|mob_y − player_y| < 阈值`，再按水平距离或密度排序；
2. **状态流转**：
   - `PATROL`：无怪时沿平台路点巡逻（含随机容差）；一发现怪立刻切 `APPROACH`；
   - `APPROACH`：差量按键持续朝目标方向按住，直到进入射程（如 `|dx| ≤ 180px`）；
   - `ATTACK`：确保朝向 → 检查 CD（`now − last_cast_t`）→ 触发攻击，记录后摇结束时间戳，**期间不阻塞识别**；
     目标死亡/超射程立即切回 `APPROACH` 或 `PATROL`；
   - 扩展状态（本项目）：`FENCE`（虚拟围栏回撤）、`DWELL`（驻留）、`RECOVER`（掉层回位）、`DEAD`（死亡复活）、
     `CLIMB_*`（爬绳/跳台，见 §3）。
3. **并列周期任务**（不得打断主状态）：
   - 定时吃药 / 补 Buff（血蓝条 ROI 读数，阈值带随机区间）；
   - 防卡死：方向键按住 >1s 且坐标未变 → 小跳脱困 / 反向走两步。

### 2.4 键鼠控制层（input_driver）
- 统一抽象 `key_down / key_up / tap / release_all`，底层可换（当前：Interception 驱动级注入，可回退 Win32）；
- **差量同步**：记录当前按住的键，方向变化时先松旧再按新；
- **异常兜底**：绑定全局急停热键（F12 停止 / F7 立即松键），`finally` 必调 `release_all()`；
- 拟人化：按键驻留、重叠期、换向间隙全部走非均匀随机（`src/core/humanize.py`）。

---

## 3. 非阻塞约束（本项目当前最大技术债）

**任何"按住键 + sleep 等结果"的动作都必须改成时间戳驱动的小状态**，例如爬绳：

```
CLIMB_ALIGN → CLIMB_JUMP → CLIMB_HOLD（每 tick 只按需改键）→ CLIMB_VERIFY → 回到 PATROL
```

每次 `tick()`：
- 只做一次快照读取 + 一次判断；
- 需要保持按键时**只在状态切换时发一次**（差量），后续 tick 什么都不发；
- 用 `now − state_since` 判断超时，而不是 `sleep`。

> 现状：`RopeClimber` / `RopeRouter` 内部仍是阻塞实现（`hold_until` + `time.sleep`），
> 只能在**独立线程或子状态**里跑；迁进主 FSM 是当前的优先重构项（见 `STATUS.md` 架构审计表）。

---

## 4. 主循环骨架（目标形态）

```python
while running:
    now = time.monotonic()
    frame = capture.grab()
    player, mobs = detector.infer(frame)      # 视觉线程产出快照
    if not player:
        fsm.on_player_lost(now)               # 短暂遮挡可惯性保持 <200ms，超时松键保命
    else:
        fsm.tick(now, player, mobs)           # 非阻塞推进
    buff_manager.tick(now)                    # 并列周期任务
```

---

## 5. 落地顺序（所有者建议，按此推进）

1. 先把**「单平台左右巡逻 + 看到怪走过去放技能」**跑通；
2. 确认 YOLO 帧率、攻击距离阈值、技能后摇时间都调顺；
3. 再往上加**爬绳 / 跨平台寻路 / 全图寻怪**。

---

## 6. 文件对应关系

| 层 | 本项目文件 |
| :--- | :--- |
| 采集 | `src/vision/capture.py`、`src/core/window.py` |
| 识别 | `src/vision/yolo_detector.py`、`hero_locator.py`、`minimap_locator.py`、`platform_probe.py`、`rope_vision.py` |
| 决策 | `src/engine/grind_bot.py`（VisionWorker / ControlWorker）、`attack_range.py`、`platform_tracker.py`、`rope_router.py` |
| 驱动 | `src/core/interception_driver.py`、`input_driver.py`、`humanize.py` |
| 日志 | `src/core/run_logger.py`（JSONL） |
