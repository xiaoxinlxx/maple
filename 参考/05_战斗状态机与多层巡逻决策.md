# 05_战斗状态机与多层巡逻决策说明文档

> 本文的代码块是与当前实现对应的伪代码，重点展示状态流转和安全门控；实际源码还包含线程同步、日志、停止事件和兼容旧调用方的处理。

## 1. 模块定位与核心职责

战斗状态机与巡航决策系统是自动化挂机的大脑。它负责将视觉感知层提取的“角色位置、朝向、怪物坐标”与拓扑寻路层规划的“宏观平台路径”，转化为协调有序的高层决策，并通过物理微动作控制器驱动键盘，实现全自动索敌、走位、歼灭、跑图与卡死脱困。

本模块的核心职责包括：
1. **多层有限状态机（Hierarchical FSM）**：
   - 全局战斗状态机 `CombatFSM`：管理角色宏观生命周期（巡逻、逼近、攻击、拾取、脱困）。
   - 平台巡航状态机 `PlatformPatrolFSM`：负责单张地图内多平台巡逻的边调度、执行、验证与停留等待。
   - 平台动作微状态机 `PlatformTransitionState`：负责跨层动作边（起跳、攀爬、下跳）的短段微执行。
2. **高优先级攻击中断机制（Priority Interrupt）**：在跑路或走位过程中，一旦怪物落入攻击盒，瞬时短路走位并立即挥刀。
3. **闭环物理动作执行器（MotionController）**：
   - 包含防跌落刹车保护（Safe Margin）的闭环地面行走 `walk_to_x`。
   - 跑跳接力起跳 `jump_step` 与短平台下跳 `down_jump`。
   - 梯绳对齐、攀爬与顶部翻越 `climb_ladder`。
4. **卡死检测与逃逸恢复机制（Unstuck & Recovery）**：位移停滞检测、失败边惩罚绕路、盲爬脱绳。
5. **底层输入模拟驱动（InputDriver）**：Win32 扫描码、后台 `PostMessage` / 前台 `SendInput`、鼠标点击/滚轮/文本输入与急停保护。

---

## 2. 核心状态机架构与状态定义

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PATROLLING: 启动挂机
    
    PATROLLING --> APPROACHING: 当前平台远处发现怪物
    PATROLLING --> ATTACKING: 攻击盒内发现新鲜怪物 (Priority Interrupt)
    
    APPROACHING --> ATTACKING: 进入攻击盒
    APPROACHING --> PATROLLING: 怪物消失/被抢
    
    ATTACKING --> ATTACKING: 连击 / 技能释放
    ATTACKING --> LOOTING: 怪物消灭, 判定掉落物
    ATTACKING --> PATROLLING: 范围内无怪, 恢复巡航
    
    LOOTING --> PATROLLING: 拾取完成
    
    PATROLLING --> UNSTUCK: 检测到位移停滞 (卡死)
    APPROACHING --> UNSTUCK: 走位超时
    UNSTUCK --> PATROLLING: 脱困成功, 惩罚重置
```

### 2.1 全局战斗状态 (`BotState`)

```python
class BotState(Enum):
    IDLE = "空闲"                    # 停止状态
    PATROLLING = "巡逻中"            # 在指定平台路线间移动巡航
    APPROACHING = "靠近怪物"          # 目标在同一平台但超出射程，走位拉近
    ATTACKING = "攻击歼灭"            # 怪物进入攻击盒，转向并输出技能
    LOOTING = "拾取物品"              # 走到掉落物坐标按拾取键
    UNSTUCK = "卡死脱困"              # 触发异常解脱策略
    ATTACK_ONLY_WAIT = "仅攻击待命"   # 原地炮台模式 (不巡逻，只打贴脸怪)
```

### 2.2 平台巡航状态 (`PatrolPhase`)
`PlatformPatrolFSM` 负责平台间动作边的稳健推进：
* `OBSERVE`（观察）：获取当前所在平台 ID 与物理世界坐标。
* `PLAN`（规划）：若不在目标平台上，调用 A\* 计算下一步转移边（Edge）。
* `EXECUTE`（执行）：分发动作边到 `MotionController`（下跳/跳台/爬梯）。
* `VERIFY`（验证）：动作执行后，等待 0.2~0.4s 确认是否成功落地在目标平台上。
* `RECOVER`（恢复）：若落地失败，增加该边失败计数，回退到安全位置或重新寻路。
* `ARRIVED`（到位）：成功到达目标平台。
* `POSITIONING`（站位）：走动到平台中部的巡逻驻留点。
* `DWELLING`（驻留）：在该平台上停留设定时长（如 3~8 秒）击杀刷出的怪物。

平台巡逻不是“算出一条路径后一次性执行”，而是每个动作边都经过观察—执行—验证闭环：

```python
def patrol_tick():
    pos = get_world_position()              # filtered X + raw Y / topology snap
    current = graph.find_player_platform(*pos)

    if current is None:
        recover_from_unknown_location()
        return

    target = next_patrol_platform(current.id)
    if current.id == target:
        position_or_dwell(current)
        return

    path = graph.find_path(
        current.id, target,
        allow_run_jump=settings.enable_run_jump_grab,
        edge_penalty_fn=runtime_failure_penalty,
    )
    if not path:
        mark_navigation_failure(current.id, target)
        enter_recovery("no path")
        return

    edge = path[0]
    set_transition_state("EXECUTE", edge)
    ok = execute_edge(edge)
    set_transition_state("VERIFY", edge)
    if ok and verify_arrived(edge.to_id):
        clear_edge_failure(edge)
        set_transition_state("ARRIVED", edge)
    else:
        record_edge_failure(edge)
        set_transition_state("RECOVER", edge)
```

验证阶段不能只依赖“Y 看起来变了”：需要同时检查目标平台 ID/站立带、角色 Y 与目标表面高度，以及动作类型对应的绳梯/下跳证据。失败边会进入运行时惩罚，避免下一轮继续无限重复同一条错误边。

---

## 3. 高优先级攻击中断机制 (Priority Interrupt)

在挂机过程中，“打怪”具有绝对最高优先级。角色绝不能在怪物已经贴脸时仍机械地执行走位动作。

```mermaid
sequenceDiagram
    autonumber
    participant Patrol as 巡逻状态机 (PatrolPhase)
    participant Motion as 动作控制器 (walk_to_x)
    participant Vision as 主视口检测器 (MainViewDetector)
    participant Combat as 战斗调度核心

    Patrol->>Motion: 执行行走指令: walk_to_x(target_x=1200)
    loop 每 10ms 闭环检查
        Motion->>Motion: 维持按下 Right 方向键
        Motion->>Vision: 调用 priority_interrupt_checker()
        Vision-->>Motion: 发现怪物进入 attack_box (is_in_attack_range=True)
        Note over Motion: 触发攻击短路中断！
        Motion->>Motion: 立即释放方向键并刹车 (self.stop())
        Motion-->>Patrol: 返回 False (last_walk_priority_interrupted=True)
    end
    Patrol-->>Combat: 让出主控制权
    Combat->>Combat: 切换至 ATTACKING 状态
    Combat->>Combat: 瞬时转身并释放攻击键 (Ctrl)
```

### 核心实现逻辑：
`MotionController.walk_to_x` 内置检查回调：
```python
checker = self.priority_interrupt_checker
if checker is not None and checker():
    self.stop()
    self.last_walk_priority_interrupted = True
    self.log("⚔️ [攻击优先中断] 攻击盒变红，停止地面走位并让行攻击")
    return False
```

---

## 4. 底层物理动作执行器 (`MotionController`)

### 4.1 闭环地面走位 (`walk_to_x`)
```python
def walk_to_x(
    self,
    target_x: int,
    get_player_pos: Callable[[], Optional[Tuple[int, int]]],
    tolerance: int = 18,
    timeout_sec: float = 3.5,
    stop_event = None,
    platform_bounds: Optional[Tuple[int, int]] = None,
    safe_margin: int = 25,
    early_takeoff_x: Optional[int] = None,
    speed_scale: float = 1.0,
    preserve_direction_on_arrival: bool = False,
) -> bool:
```
* **防跌落安全保护（Safe Margin）**：
  若传入当前平台的物理边界 `platform_bounds = (x_min, x_max)`，无论目标 X 位于何处，计算出的实际刹停边界限制在 $[x_{\min} + \text{safe\_margin}, x_{\max} - \text{safe\_margin}]$，防止因为速度惯性冲下悬崖。
* **提前起跳触发（Early Takeoff Gate）**：
  若指定了 `early_takeoff_x`（例如平台边缘跳跃线），一旦角色 X 到达该线，函数立即返回 `True` 且保留方向键按下状态（`preserve_direction_on_arrival=True`），无缝接力进入跑跳函数。
* **占空比微调（Duty Cycle）**：
  在对齐梯绳等极小容差（$\pm 3\text{px}$）场景下，设定 `speed_scale = 0.4`，通过点按（按下 30ms / 释放 45ms）消除超调震荡。

走位循环的关键判断顺序是“停止/急停 → 攻击中断 → 超时 → 读取连续控制坐标 → 平台边界保护 → 方向输入”：

```python
while not stop_event.is_set():
    if priority_interrupt_checker and priority_interrupt_checker():
        stop()                         # 立即让攻击分支接管
        last_walk_priority_interrupted = True
        return False

    if monotonic() - started_at > timeout_sec:
        stop()
        return False

    x, y = get_player_pos()             # 主控制坐标，不是主视口像素
    target = clamp_to_platform(target_x, platform_bounds, safe_margin)
    if early_takeoff_x is not None and crossed_gate(x, early_takeoff_x):
        return True                     # 可保留方向键接力跳跃
    if abs(target - x) <= tolerance:
        stop_or_preserve_direction()
        return True

    direction = "right" if target > x else "left"
    hold_or_pulse(direction, speed_scale)
    sleep(0.01~0.02)
```

被怪物撞击导致 raw X 反向跨格时，运动控制器会把它当作外力位移诊断，清除旧的运动趋势并重新计算剩余距离；raw X 不会直接抢占当前连续控制坐标。

### 4.2 跑跳接力与原地跳台 (`jump_step`)
1. **跑跳接力（Run-Jump Relay）**：
   - 保持当前行进方向键（Left/Right）按下。
   - 由 `run_jump_grab` 使用 `jump_key` 发起助跑跳；跳跃保持时长、是否失败后改用直跳，以及失败次数由特殊参数控制。
   - 跑跳抓绳失败后，若启用 `run_jump_fallback_to_static_grab`，可按指定失败次数切换到绳下原地抓绳。
   - 顶部脱绳不再只看一次平台命中：必须在进入闭环后沿目标方向新增水平位移，并连续满足落台判定，避免把进入前的黄点量化偏差误判为已经离绳。
2. **原地起跳（Stationary Jump）**：
   - 先按住 Alt，随后在空中轻点方向键，用于垂直狭窄缝隙的跳跃。

### 4.3 平台下跳 (`down_jump`)
冒险岛经典下跳时序由 `MotionController.down_jump()` 分六个阶段执行，所有时长都可通过 `config.json` 或 `timings_override` 覆盖：

```text
阶段 1  起跳前中性缓冲：等待 down_jump_pre_neutral_ms
阶段 2  按下 DOWN，预压 down_jump_down_prep_ms
阶段 3  保持 DOWN，同时按住 Jump down_jump_jump_hold_ms，然后松 Jump
阶段 4  若 raw 世界 Y 尚未比基线下降超过 3px，且开启 down_jump_retry_enabled，
        保持 DOWN 再补按一次 Jump，持续 down_jump_retry_jump_hold_ms
阶段 5  等待下落确认，最长保持 DOWN down_jump_post_down_hold_ms；确认后松 DOWN，
        再等待 down_jump_post_neutral_ms
阶段 6  额外等待着陆 down_jump_wait_land_ms（调用方传 wait_land_sec 时优先）
```

代码默认值为 `50 / 50 / 100 / 100 / 200 / 100 / 450ms`，依次对应阶段 1、阶段 2、首跳、补跳、DOWN 保持、DOWN 松开后等待和着陆等待；补跳默认开启于代码默认配置，实际运行以当前 `config.json` 为准。当前工作区配置覆盖为首跳 `210ms`、补跳关闭、着陆等待 `350ms`，其余仍为 `50 / 50 / 200 / 100ms`。下跳确认使用 raw 世界坐标的 Y 变化，不使用已经吸附到平台后的 Y。

### 4.4 梯绳对齐与攀爬 (`climb_ladder`)
1. **水平对齐**：调用 `walk_to_x(ladder.x, tolerance=3, speed_scale=0.5)` 将角色 X 精确对齐到梯子垂直中轴（$\pm 3\text{px}$ 容差）。
2. **抓梯判定**：按住 `Up` 键 150ms。若 `get_is_climbing()` 变为 `True`（小地图黄点 X 锁死且 Y 开始向上移动），判定成功上梯。
3. **爬行监控**：保持按住 `Up`，每 100ms 检查 Y 坐标向上递减。
4. **梯顶出梯翻越**：当到达梯子顶部 $y_1$ 附近，配合轻点方向键与跳跃键，将角色翻越并安全落到顶端平台上表面。

当前攀爬闭环可概括为：

```python
def climb_ladder(rope, direction="up"):
    align_to_x(rope.x, tolerance=rope_x_tolerance)
    press(direction_key(direction))

    attached = False
    watch_y = None
    while within_climb_timeout(rope):
        raw = get_raw_world_position()
        physical = get_snapped_world_position()
        attached = is_climbing() or rope_axis_error(raw.x, rope.x) <= tolerance

        if attached and watch_y is not None:
            progress = watch_y - physical.y if direction == "up" else physical.y - watch_y
            if progress >= required_climb_progress:
                release_horizontal_key()
        watch_y = physical.y

        if reached_rope_end(physical.y, rope, direction):
            return adaptive_top_exit(rope, direction)
        if attached and no_progress_for(1.20):
            return False
        sleep(0.015)

    release_all_keys()
    return False
```

绳顶退出时，`_adaptive_top_exit` 会记录进入闭环时的 raw X；只有按目标方向新增至少 `max(4, min(12, measurement_step*0.5))px` 的定向位移，并同时满足连续落台确认，才接受“已经离绳”。这避免了黄点量化误差让角色提前被判定为落台。

---

## 5. 完整战斗循环实现 (Combat Loop)

战斗主逻辑在后台独立工作线程中运行（约 30~50Hz 轮询）：

```python
def _combat_tick(self):
    # 1. 抓取主视口快照
    res = self.detector.last_result
    player_pos = res.player_pos
    locked_target = res.locked_target

    # 2. 状态分发
    if self.state == BotState.PATROLLING:
        # 检查是否有怪物进入攻击盒
        if locked_target and locked_target.is_in_attack_range and locked_target.is_fresh_for_attack:
            self.state = BotState.ATTACKING
            return

        # 检查是否同一平台远处有怪
        if self._should_approach_monster(res):
            self.state = BotState.APPROACHING
            return

        # 否则推进平台巡航
        self.patrol_fsm.tick()

    elif self.state == BotState.ATTACKING:
        if not locked_target or not locked_target.is_fresh_for_attack:
            self.state = BotState.PATROLLING
            return

        # 2.1 调整朝向 (若怪物在身后，先瞬时转身)
        if locked_target.relative_direction != res.facing_direction:
            turn_key = "left" if locked_target.relative_direction == "left" else "right"
            self.driver.tap_key(turn_key, duration=0.03)
            time.sleep(0.04)

        # 2.2 锁定朝向，防止技能特效干扰视觉
        self.detector.lock_facing_during_attack(locked_target.relative_direction, duration_sec=0.45)

        # 2.3 发送攻击按键
        self.driver.tap_key(self.attack_key, duration=0.06)
        
        # 2.4 技能后摇与连击控制
        time.sleep(self.config.get("attack_delay_sec", 0.35))

    elif self.state == BotState.APPROACHING:
        # 朝怪物 X 走位，并受平台边缘保护
        target_x = locked_target.center[0] # 或世界坐标
        self.motion.walk_to_x(target_x, tolerance=80)
        self.state = BotState.PATROLLING
```

---

### 5.1 目标新鲜度与攻击/巡逻分流

战斗线程不会因为“画面上还留着一个框”就持续攻击。目标必须同时满足模板观测新鲜、未超过攻击硬超时、位于攻击盒内；否则攻击分支退出，控制权回到巡逻或靠近逻辑。

```python
def dispatch(best_target, player, facing, world_pos):
    fresh = [mob for mob in tracks
             if mob.real_template_age() <= tracker_buffer_time
             and mob.consecutive_full_scan_misses < max_scan_misses]
    target, in_attack_box = choose_best_target(player, facing, fresh)

    if target and in_attack_box and target.is_fresh_for_attack:
        attack(target)
        return

    if target and not configured_platform_patrol:
        approach(target)                 # 无平台路线时才追怪
        return

    # 配置了平台巡逻时，范围外目标只记录，不抢走巡逻方向键。
    patrol(world_pos)
```

攻击执行时若目标在身后，先用极短反向点按完成转身，再锁定朝向约 `0.45s`，最后发送攻击键并等待技能后摇。走位过程中的 `priority_interrupt_checker()` 复用同一套新鲜度和攻击盒判定，因此可以在 `walk_to_x()` 中途抢占方向键。

---

## 6. 卡死检测与逃逸恢复机制 (Unstuck & Recovery)

### 6.1 卡死检测判定准则
在 `PATROLLING` 或 `APPROACHING` 状态下，若满足以下条件之一，判定为卡死：
1. **位移停滞超时**：角色物理世界坐标位移跨度 $|\Delta X| < 12 \land |\Delta Y| < 12$ 持续超过 3.5 秒。
2. **动作边反复失败**：同一条动作边连续执行失败次数 $\ge 2$。
3. **梯绳停滞**：处于爬梯状态但在 2.0 秒内 Y 坐标无任何上升。

### 6.2 分级逃逸策略

```mermaid
graph TD
    A[检测到卡死] --> B{第一级: 微动作脱困}
    B -->|反向走动 0.4s + 随机跳跃| C{是否脱困?}
    C -- 是 --> D[恢复正常巡逻]
    C -- 否 --> E{第二级: 拓扑避障重寻路}
    E -->|对当前失败边施加 +50s 惩罚代价| F[调用 A* 规划备用绕行路线]
    F --> G{是否脱困?}
    G -- 是 --> D
    G -- 否 --> H{第三级: 强制下跳/重置}
    H -->|连续执行 Down+Alt 掉落到最底平台| D
```

### 6.3 失败计数与备用边伪代码

失败计数按动作边保存，而不是只按平台保存；跑跳抓绳还会按“源平台、目标平台、绳梯 ID”区分失败记录。

```python
def execute_edge_with_recovery(edge):
    ok = execute_edge(edge)
    if ok and verify_edge_result(edge):
        edge_failures.pop(edge.key, None)
        return True

    failures = edge_failures.get(edge.key, 0) + 1
    edge_failures[edge.key] = failures
    add_runtime_penalty(edge, penalty=50.0)

    if edge.is_run_jump_grab and failures >= run_jump_failure_limit:
        if enable_run_jump_fallback:
            log("跑跳抓绳达到失败次数，改用绳下原地跳抓")
            return execute_static_rope_grab(edge)

    if failures >= 2:
        # 下一次 find_path 会避开当前边；仍可沿备用边继续巡逻。
        return replan_from_current_location()

    return retry_after_safe_reposition(edge)
```

卡死判断通常结合三个证据：连续一段时间世界坐标几乎不变、同一边连续失败、攀爬状态超过约 `1.20s` 没有 Y 方向进度。恢复动作结束后必须重新读取地图位置，不能假定角色仍在原平台。

---

## 7. 底层输入驱动 (`InputDriver`)

当前 `InputDriver` 自己定义 Win32 `INPUT` 联合体，不再依赖 `pydirectinput`。按键通道按 `input_mode` 分为：

* `background`：向目标窗口投递键盘/鼠标消息，适合游戏窗口不在前台时运行；
* `foreground`：必要时切换游戏窗口焦点，再通过 `SendInput` 发送扫描码和鼠标事件。

方向键、Jump、攻击键等仍通过扫描码发送；Alt 会保留必要的 VK/扫描码兼容处理。驱动现在还提供 `click_client()`、`mouse_wheel_client()`、`type_text()` 和 `replace_text()`，供断线重连状态机操作登录页。密码文本不进入按键审计日志，并且上层配置保存的是 Windows DPAPI 密文。

`release_all_keys()` 是全局急停边界：程序退出、F6 状态切换、断线接管或异常返回时都必须释放当前活动键，防止方向键或 Jump 粘住。当前驱动没有旧版文档所述的“每次按键固定随机 ±8ms”通用延时；具体动作时序由 `MotionController` 和配置参数显式控制。

按键发送的逻辑可以简化为：

```python
def key_down(key):
    if key in active_keys:
        return
    if input_mode == "background":
        post_key_message(hwnd, key, down=True)
    else:
        ensure_focus()
        sendinput_scancode(key, up=False)
    active_keys.add(key)
    notify_motion_model(key, pressed=True)

def key_up(key):
    if input_mode == "background":
        post_key_message(hwnd, key, down=False)
    else:
        sendinput_scancode(key, up=True)
    active_keys.discard(key)
    notify_motion_model(key, pressed=False)

def release_all_keys():
    for key in list(active_keys):
        key_up(key)
    # 即使 active_keys 记录不完整，也发送已知方向/修饰键的 KEYUP。
```

方向键事件同时更新世界 X 的输入感知滤波器；输入驱动本身不负责判断角色是否真的移动，移动是否成功仍由小地图 raw 坐标和拓扑验证完成。

## 8. 断线重连状态机 (`ReconnectController`)

`src/engine/reconnect_fsm.py` 是独立于 `CombatFSM` 的后台控制器，只在 F6 运行且 `reconnect_enabled` 开启时接管流程：

1. 对登录/断线参考图做缩放后的边缘匹配，连续识别到同一状态两帧后才激活，先释放所有按键并停止战斗、巡逻和移动。
2. 支持 `auto`、官方客户端和经典客户端两套登录页状态；按配置点击确定、登录、区服、频道、人物和开始游戏。
3. 检测到“账号仍在线”提示时按 Enter 确认，并等待 `reconnect_account_online_wait_sec` 后继续，避免立即重复登录。
4. 进入人物页后等待地图就绪；主界面恢复游戏状态后请求恢复 F6，UI 状态通过队列回到 Tk 主线程。

关键配置包括 `reconnect_client_profile`、区服/频道/人物的 index 与 total，以及 `reconnect_password_protected`。密码只能通过设置窗口写入 DPAPI 密文，不应把明文放入日志、Markdown 或 `config.json` 手工记录。

---

## 9. 复现指引与工程建议

1. **绝对禁止阻塞视觉线程**：
   - 状态机的 `time.sleep()` 与动作执行必须放在独立线程中运行。
   - 视觉线程只负责高频（60FPS）生产 `TrackerResult` 和 `MainViewResult`，状态机通过不可变快照读取最新数据。
2. **边缘保护裕量（Safe Margin）**：
   - 角色物理移速越高，`safe_margin` 必须成比例放大（100% 移速建议 25px，140% 移速建议 35px），确保刹车时不会由于滑动惯性失足掉落。
3. **攻击锁定时长与职业适配**：
   - 近战双手剑攻击动画较慢（450~500ms），单手剑/拳套较快（300~350ms）。`lock_facing_during_attack` 的时长必须与实际使用的技能动画严格匹配，不可写死。
