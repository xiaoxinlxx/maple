# 04_拓扑地图建模与路径规划说明文档

> 本文的代码块以当前实现为依据，用于说明控制流和判定条件；为突出算法省略了类型检查、日志、锁和异常处理，不能直接复制运行。

## 1. 模块定位与核心职责

在复杂的 2D 平台游戏（Platformer）中，地图由错落有致的高低浮空平台、倾斜地面、梯子、绳索和传送门构成。如果仅依靠简单的像素坐标进行直线逼近，角色会频繁撞墙、掉落到下层平台或卡在死角。

本模块的核心职责包括：
1. **数据驱动的平台与梯绳拓扑建模（PlatformGraphBuilder）**：纯数据驱动解析游戏 WZ 或 JSON 中的原始碰撞体（Foothold）与梯绳通道（LadderRope），自动完成线段聚类、斜坡保留、层级分化与边界计算。
2. **物理动作转移边自动生成（Action Edges Generation）**：通过射线碰撞模拟与 2D 跳跃抛物线包络分析，自动生成 `DOWN_JUMP`（下跳）、`JUMP_LEFT` / `JUMP_RIGHT`（平跳/跳台）、`CLIMB_UP` / `CLIMB_DOWN`（攀爬）等有向动作边及其起跳/着陆区间。
3. **平台级 A\* 路径规划（Platform A\* Pathfinding）**：考虑动作时间开销（如爬梯较慢、下跳极快）的启发式寻路算法，规划任意两平台间的最优动作链条。
4. **闭环巡航路线自动生成（Cyclical Patrol Generation）**：支持用户指定目标平台集合，自动串联出闭环巡逻路线。
5. **跨地图传送门图与换图规划（WorldRoutePlanner）**：基于 WZ `type=2` 可见传送门构建跨地图宏观有向图，自动规划跨地图跳点序列。
6. **交互式航点录制器（WaypointManager）**：支持手动录制、稀疏采样（80px）与动作标记。
7. **拓扑持久化缓存**：将已解析的平台、梯绳、动作边、传送点和小地图元数据写入 `assets/topology_cache/`，重启后可直接恢复，源文件变化时自动失效。

---

## 2. 核心数据结构

### 2.1 平台节点 (`PlatformNode`)

```python
@dataclass
class PlatformNode:
    id: int                       # 平台唯一编号 (1-indexed)
    x_min: int                    # 平台左物理边界 X
    x_max: int                    # 平台右物理边界 X
    y: int                        # 平台平均物理表面高度 (Y 轴向下为正)
    length: int                   # 平台水平跨度 (x_max - x_min)
    layer: int = 0                # 所在垂直层级 (自底向上从 1 开始)
    foothold_ids: List[int] = field(default_factory=list) # 聚合的原始 Foothold ID 列表
    raw_lines: List[Dict[str, int]] = field(default_factory=list) # 原始线段数据 [{'x1','y1','x2','y2'}]

    def surface_y_at(self, x: float) -> float:
        """
        计算合并平台在指定 X 处的精确表面高度 Y。
        斜坡、微小台阶通过局部线段插值精确重构，严禁将斜坡平均化成水平线！
        """
        candidates: List[float] = []
        for line in self.raw_lines:
            x1, y1 = float(line['x1']), float(line['y1'])
            x2, y2 = float(line['x2']), float(line['y2'])
            dx = x2 - x1
            if abs(dx) < 1e-9:
                continue
            if min(x1, x2) <= x <= max(x1, x2):
                ratio = (float(x) - x1) / dx
                candidates.append(y1 + ratio * (y2 - y1))
        if candidates:
            # 取最接近平台基准高度的一条
            return min(candidates, key=lambda v: abs(v - self.y))
        return float(self.y)
```

### 2.2 梯绳节点 (`LadderRopeNode`)

```python
@dataclass
class LadderRopeNode:
    id: int                       # 梯绳唯一编号 (1-indexed)
    x: int                        # 梯绳垂直 X 坐标
    y1: int                       # 顶端 Y 坐标 (数值较小)
    y2: int                       # 底端 Y 坐标 (数值较大)
    is_ladder: bool = False       # True: 梯子 (Ladder), False: 绳索 (Rope)
    bottom_platform_id: Optional[int] = None  # 底部相交的平台 ID
    top_platform_id: Optional[int] = None     # 顶部相交的平台 ID
```

### 2.3 动作转移边 (`PlatformEdge`)

```python
@dataclass
class PlatformEdge:
    from_id: int                  # 源平台 ID
    to_id: int                    # 目标平台 ID
    action: str                   # "DOWN_JUMP", "JUMP_LEFT", "JUMP_RIGHT", "CLIMB_UP", "CLIMB_DOWN"
    cost: float                   # 转移代价权重 (通常以秒为单位)
    trigger_x: Optional[int] = None           # 动作触发基准 X (如梯绳 X)
    trigger_x_range: Optional[Tuple[int, int]] = None  # 可触发动作的区间 (如可下跳窗口)
    landing_x: Optional[float] = None          # 预估落点 X
    target_y: Optional[int] = None            # 动作完成后的目标 Y
    ladder_id: Optional[int] = None           # 关联的梯绳 ID (若为爬梯动作)
    is_rope: bool = False                     # 是否为绳索
    description: str = ""                     # 可读动作日志
    # 短段级微动作计划 (供底层执行器精确门控)
    takeoff_x: Optional[float] = None
    takeoff_x_range: Optional[Tuple[float, float]] = None
    landing_x_range: Optional[Tuple[float, float]] = None
```

---

## 3. 拓扑图构建算法 (`PlatformGraphBuilder`)

### 3.1 原始数据读取与 Foothold 聚类
原始地图数据提供了一系列有向折线段 Foothold：
```json
{"id": 1, "x1": -500, "y1": 120, "x2": -200, "y2": 120, "prev": 0, "next": 2}
```
1. **剔除垂直墙体**：$|x_2 - x_1| < 2$ 的线段属于不可站立的侧墙，存入 `foothold_lines_by_id` 备用，不参与平台聚类。
2. **首尾相连聚类**：根据 `next` / `prev` 指针将同一连续地形线段串联成链条。
3. **同层水平重叠合并**：若两个链条高度差 $\Delta Y \le 12\text{ px}$ 且水平投影重合或缝隙 $\le 20\text{ px}$，聚类为同一个宏观 `PlatformNode`。
4. **表面高度保存**：所有线段保留在 `raw_lines` 中，供 `surface_y_at(x)` 进行实时精确求值。

### 3.2 构图主流程伪代码

下面是 `PlatformGraphBuilder.build_from_map_dict()` 的逻辑等价伪代码。真实实现还会读取标定样本、保留原始 Foothold 映射并处理异常数据。

```python
def build_graph(map_data, merge_short_platforms=True,
                enable_teleport=False, teleport_distance_px=150):
    graph = PlatformGraph(
        map_id=map_data.id,
        map_name=map_data.name,
        vr_bounds=map_data.vrBounds,
        minimap_meta=map_data.miniMap,
    )

    # 原始 Foothold 永远保留：用于斜坡插值、短段跳跃和调试。
    raw_lines = extract_foothold_lines(map_data.footholds)
    graph.foothold_lines_by_id = index_by_id(raw_lines)

    standable = [line for line in raw_lines if is_standable(line)]
    platforms = cluster_and_merge(
        standable,
        topology_lines=raw_lines,
        merge_short_platforms=merge_short_platforms,
    )
    for platform in platforms:
        graph.add_node(platform)

    graph.ladder_ropes = bind_ladders_to_platforms(
        map_data.ladderRopes, graph.nodes
    )

    generate_platform_edges(graph)          # 下跳、普通跳、爬梯、自然下落
    generate_foothold_edges(graph)          # 长平台内部的短 Foothold 跳跃
    generate_same_map_portal_edges(graph)   # 同图成对传送点
    graph.portals = copy_raw_portals(map_data.portals)
    return graph
```

`merge_short_platforms` 只影响宏观节点数量，不会删除原始线段；执行器需要短段起跳区时，会通过 `source_foothold_id` / `target_foothold_id` 回到原始 Foothold 计划。

---

## 4. 动作转移边自动推导与生成

这是整个路径规划图最具技术深度的物理模拟部分。

```mermaid
flowchart TD
    A[遍历平台对: Source, Target] --> B{空间几何关系分析}
    B -- Target 在正下方且有水平重叠 --> C[检测 DOWN_JUMP]
    B -- Target 在左右相邻近距离 --> D[检测 JUMP_LEFT / JUMP_RIGHT]
    A --> E[遍历 LadderRopes]
    E --> F[寻找上下相交平台, 建立 CLIMB_UP / CLIMB_DOWN]
```

### 4.1 下跳边生成 (`DOWN_JUMP`)
1. **重叠区间计算**：先计算两个平台的共同水平区间，再收缩两端 10px 作为触发安全区：
   $$X_{\text{overlap}} = [\max(S.x_{min}, T.x_{min}),\min(S.x_{max}, T.x_{max})]$$
   $$X_{\text{trigger}} = [X_{overlap.min}+10, X_{overlap.max}-10]$$
2. **有效性条件**：
   - 目标平台必须在源平台下方，`35px <= ΔY <= 320px`。
   - 共同区间宽度至少 `50px`；触发区间不足时不生成下跳边。
   - 近层下跳优先保留；更深的下跳只有在计划 X 不被近层平台拦截时才保留。
3. **参数配置**：
   - `action = "DOWN_JUMP"`
   - `trigger_x_range = (X_start, X_end)`
   - `cost = 0.18 + ΔY / 1000.0`；它是确定性较高的近层动作，通常优先于绕边或长距离下落。

伪代码：

```python
for upper in graph.nodes:
    for lower in graph.nodes:
        drop = lower.y - upper.y
        overlap_lo = max(upper.x_min, lower.x_min)
        overlap_hi = min(upper.x_max, lower.x_max)
        if not (35 <= drop <= 320 and overlap_hi - overlap_lo >= 50):
            continue

        safe_lo, safe_hi = overlap_lo + 10, overlap_hi - 10
        trigger_x = lower.center_x if safe_lo <= lower.center_x <= safe_hi \
                    else (safe_lo + safe_hi) / 2
        add_edge(upper, lower, action="DOWN_JUMP",
                 trigger_x=round(trigger_x),
                 trigger_x_range=(safe_lo, safe_hi),
                 landing_x=trigger_x,
                 cost=round(0.18 + drop / 1000, 2))

# 对同一源平台的深层下跳做垂直通道遮挡过滤。
for edge in down_jump_edges_from(upper):
    if is_deeper_than_nearest(edge) and hits_nearer_platform(edge.trigger_x):
        remove(edge)
```

### 4.2 跳跃边生成 (`JUMP_LEFT` / `JUMP_RIGHT`)
角色在跑动起跳时受水平速度与重力共同作用，构成运动包络面。当前构图使用 `v_y0=-555px/s`、`g=2000px/s²`，水平速度基准为 `125px/s`，空中水平推进时间最多按 `0.5s` 计。
* **最大向上高度**：$v_{y0}^2/(2g) \approx 77\text{ px}$；目标平台低于源平台时还要检查跳跃轨迹和落点。
* **水平落点**：先求下降支到达目标 Y 的时间，再计算 `launch_x ± 125 * min(0.5, air_time)`。
* **起跳门控线（Takeoff Gate）**：
  - 起跳区间由源 Foothold 的有效线段计算，而不是始终套用整个平台边缘常数。
  - 目标落点必须落在目标 Foothold 的安全区间，且中间平台不能截获轨迹。
  - `confidence` 会综合起跳区宽度、落点余量、间隙和反向 `force`，用于同类候选边排序。

核心计算伪代码：

```python
def jump_landing_x(launch_x, source_y, target_y, direction):
    g, vy0, vx = 2000.0, -555.0, 125.0
    dy = target_y - source_y
    disc = vy0 * vy0 + 2 * g * dy
    if disc < 0:
        return None                       # 达不到目标高度
    air_time = (-vy0 + sqrt(disc)) / g    # 下降支交点
    travel = vx * min(0.5, air_time)
    return launch_x + (travel if direction == "right" else -travel)

def candidate_is_valid(source_line, target_line, direction):
    for launch_x in sample_safe_launch_points(source_line, direction):
        landing_x = jump_landing_x(launch_x, source_line.y,
                                   target_line.y, direction)
        if landing_x in target_line.safe_interval:
            if not intersects_intermediate_platforms(launch_x, landing_x):
                yield score_and_build_edge(...)
```

### 4.3 攀爬边生成 (`CLIMB_UP` / `CLIMB_DOWN`)
梯子与绳索是跨层垂直跃迁的核心官方通道：
1. **底部相交检测**：梯子底端 $y_2$ 与平台表面高度差在 $[-35, +35]\text{ px}$ 范围内，且梯子 $X$ 落在平台 $[x_{\min}, x_{\max}]$ 之间。
2. **顶部相交检测**：梯子顶端 $y_1$ 与平台表面高度差在 $[-20, +40]\text{ px}$ 范围内。
3. **生成动作边**：
   - `CLIMB_UP`：从底平台到顶平台，`trigger_x = ladder.x`，`cost = 2.0 + ladder.length / 80.0`。
   - `CLIMB_DOWN`：从顶平台到底平台，`trigger_x = ladder.x`，`cost = 1.5 + ladder.length / 100.0`。

### 4.4 长距离自然下落

对没有中间平台阻挡的长落差，构图器和 `MotionController.walk_off_drop` 使用同一套简化运动学：重力约 `2000 px/s²`，终端下落速度约 `670 px/s`，先计算到达目标高度的自然下落时间，再在目标平台安全落点附近释放方向键。目标平台会预留约 `8~16 px` 的边距，避免持续按方向直接越过窄平台。

```python
def natural_fall_time(drop_y, gravity=2000, terminal=670):
    terminal_t = terminal / gravity
    terminal_y = 0.5 * gravity * terminal_t ** 2
    if drop_y <= terminal_y:
        return sqrt(2 * drop_y / gravity)
    return terminal_t + (drop_y - terminal_y) / terminal

def plan_walk_off_drop(source, target, direction):
    exit_x = source.x_max + 4 if direction == "right" else source.x_min - 4
    if intercepted_by_middle_platform(exit_x):
        return None
    landing_x = nearest_safe_target_x(target, direction, margin=8)
    fall = natural_fall_time(target.y - source.y)
    return Edge(action=f"WALK_{direction.upper()}_DROP",
                trigger_x=exit_x, landing_x=landing_x,
                cost=0.45 + (target.y - source.y) / 900)
```

对于 `ΔY > 300px` 且边缘自然下落被中间平台截获的情况，构图器会尝试 `JUMP_LEFT_LONG_DROP` / `JUMP_RIGHT_LONG_DROP`：按下降时间计算轨迹在每个中间平台高度处的 `x_at_mid`，只有整条轨迹没有碰到中间平台才建立长落差边。

---

## 5. 路径规划算法实现

### 5.1 平台级 A\* 最优寻路算法 (`find_path`)

```python
def find_path(self, start_pid: int, target_pid: int) -> Optional[List[PlatformEdge]]:
    if start_pid == target_pid:
        return []

    # 优先队列元素: (f_score, cost, current_pid, path_edges)
    open_set = []
    heapq.heappush(open_set, (0.0, 0.0, start_pid, []))
    visited_costs = {start_pid: 0.0}

    while open_set:
        f, current_cost, current_id, path = heapq.heappop(open_set)
        if current_id == target_pid:
            return path

        for edge in self.get_outgoing_edges(current_id):
            next_id = edge.to_id
            new_cost = current_cost + edge.cost
            
            if next_id not in visited_costs or new_cost < visited_costs[next_id]:
                visited_costs[next_id] = new_cost
                # 欧氏距离启发元 (结合标准移速 125px/s 归一化为时间秒)
                h_dist = self._heuristic_distance(next_id, target_pid)
                h_score = h_dist / 125.0
                heapq.heappush(open_set, (new_cost + h_score, new_cost, next_id, path + [edge]))
    return None
```

### 5.2 循环巡航路线编排 (`build_patrol_route`)
当用户在界面勾选多个平台（例如 `[1, 4, 7, 2]`）进行循环刷怪时：
1. 依次规划每对相邻平台的最优路径：$P_1 \to P_4$、$P_4 \to P_7$、$P_7 \to P_2$、$P_2 \to P_1$。
2. 将多段短路径拼接为闭环有向动作边链条。
3. 巡逻状态机（`PlatformPatrolFSM`）循环消费此链条，实现全天候永不卡顿的闭环巡航。

### 5.3 当前寻路的字典序代价

当前 `find_path()` 虽然沿用 A* / Dijkstra 接口，但实际优先队列的比较键是：

```python
metric = (
    round(total_cost * 100),  # 第一优先：预计动作时间/代价
    rope_count,               # 第二优先：相同代价时少走绳梯
    hop_count,                # 第三优先：相同前两项时少分段
)
```

每条边还可以通过 `edge_penalty_fn(edge)` 加入运行时失败惩罚。也就是说，实机某条边连续失败后，下一次规划不必修改地图 JSON，只需临时提高该边代价，就能让路线切换到备用边；导航失败计数清空或换图后再恢复。

```python
def find_path(start, target, allow_run_jump=True):
    queue = [(metric(0, 0, 0), start, [])]
    best = {start: metric(0, 0, 0)}
    while queue:
        current_metric, node, path = heappop(queue)
        if node == target:
            return path
        if current_metric != best[node]:
            continue
        for edge in graph.edges[node]:
            if not allow_run_jump and is_outside_source_platform(edge):
                continue
            next_metric = add_metric(current_metric, edge)
            if next_metric < best.get(edge.to_id, INFINITY):
                best[edge.to_id] = next_metric
                heappush(queue, (next_metric, edge.to_id, path + [edge]))
    return []
```

---

## 6. 跨地图传送门图与换图规划 (`WorldRoutePlanner`)

为了支持大范围跑图、任务换线或换图刷怪，系统解析 WZ 格式的 `portal` 节点：
* `PlatformGraph.portals` 保留地图 JSON/WZ 中的全部原始传送点字段（包括 `type`/`pt`），用于拓扑图核对和缓存恢复。
* 拓扑图绘制 `type/pt=1` 隐藏传送点与 `type/pt=2` 普通可见传送点；`type/pt=0` 是出生点，不当作可触发传送点绘制。
* 跨地图 `WorldRoutePlanner` 仍只筛选属性 `type == 2` 的普通可见传送门（隐藏 `type == 1` 不纳入跨地图规划；出生点也排除）。
* 记录传送门的 `source_map_id`、`target_map_id`、门坐标 `(x, y)` 以及所在的 `source_platform_id`。

拓扑图显示和跨图寻路是两条不同链路：

```python
for portal in graph.portals:
    portal_type = int(portal.get("type", portal.get("pt", -1)))
    if portal_type in (1, 2):
        draw_portal_marker(portal, hidden=(portal_type == 1))

        # 只有可见跨图门才进入宏观地图路由。
        if portal_type == 2 and portal.get("toMap") not in (None, 999999999):
            world_route.add_edge(
                source_map=graph.map_id,
                target_map=portal["toMap"],
                source_portal=portal,
            )
```

因此，`type=1` 隐藏门可以在拓扑图上核对位置，但不会因为“图上画出来了”就自动成为 `WorldRoutePlanner` 的跨地图路线边。

```mermaid
flowchart LR
    Map100[射手村: 100000000] -->|Portal: east00| Map101[射手村东部原野: 100000100]
    Map101 -->|Portal: east00| Map102[射手村训练场: 100000201]
```

### 换图执行步骤：
1. **宏观图寻路**：通过 Dijkstra 算法在地图图上求解起始地图到目标地图的最短跳数序列。
2. **图内导航**：使用 `PlatformGraph` 规划走到当前地图出口传送门所在的 Foothold。
3. **进门交互**：`MotionController.walk_to_x(portal.x)` 精准到位后，发送瞬时 `Up` 键。
4. **切图确认**：监控小地图 Canvas 尺寸或 OCR 地图名称变化，确认切图成功后加载新图拓扑。靠近 `portal_ocr_trigger_range_px`（当前代码默认 `200px`）的跨图 `type=2` 传送点，在发送 `UP` 后会请求 OCR 加速；哨兵线程消费请求，避免按键线程直接启动多个 OCR。

### 6.1 拓扑缓存与失效规则

拓扑加载顺序为：当前进程内缓存 → `assets/topology_cache/{mapid}_{merged/raw}[_tpN].json` → 重新解析本地地图/WZ 数据。落盘缓存外层版本为 `2`，图体内部 `cache_schema` 也为 `2`，保存内容包括：

* 平台节点、梯绳、动作边和同图传送边；
* 原始传送点列表（因此拓扑图重启后仍能画出隐藏/可见门）；
* `miniMap` Canvas 元数据、Foothold 线段和最近的 X/Y 标定样本；
* `merge_short_platforms`、传送边模式与数据源签名。

缓存签名包含 `data/maps/<MapID>.json`、`assets/minimap_x_calibrations.json` 的修改时间，以及 WZ 源签名。任一依赖变化、模式变化、缓存损坏或版本不匹配都会跳过缓存并重建；写入采用临时文件后 `os.replace`，避免留下半个 JSON。

```python
def load_or_build_topology(map_id, merge_short_platforms, settings):
    key = (str(map_id), bool(merge_short_platforms))
    if key in memory_cache:
        return memory_cache[key]

    signature = topology_source_signature(map_id)
    path = cache_path(map_id, merge_short_platforms, settings)
    payload = read_json_if_exists(path)
    if cache_is_current(payload, map_id, merge_short_platforms, signature):
        graph = PlatformGraph.from_cache_dict(payload["graph"])
    else:
        map_data = load_local_map_or_wz(map_id)
        graph = PlatformGraphBuilder.build_from_map_dict(
            map_data,
            merge_short_platforms=merge_short_platforms,
            enable_teleport=settings.enable_teleport,
        )
        atomic_write_json(path, {
            "cache_version": 2,
            "source_signature": signature,
            "graph": graph.to_cache_dict(),
        })
    memory_cache[key] = graph
    return graph
```

注意：落盘缓存只缓存“解析结果”，不缓存当前角色位置、当前动作状态或怪物框；换图/重启后仍需重新做视觉识别。

---

## 7. 交互式航点录制器 (`WaypointManager`)

除自动拓扑外，系统提供轻量级玩家轨迹录制功能：
* **稀疏采样滤波**：
  $$\text{Record Condition} = (|P_x - L_x| \ge 80) \lor (|P_y - L_y| \ge 40) \lor (\text{Action} \ne \text{"WALK"})$$
* **动作标记**：支持在指定位置打标 `DOWN_JUMP`、`WAIT`（原地停留）等特殊动作。
* **序列化**：导出为 `data/routes/route_map_<MapID>.json`，供快速回放。

---

## 8. 复现指引与工程建议

1. **Foothold 坐标系注意**：
   - 官方 Foothold 的 Y 轴向下为正，原点 `(0, 0)` 通常在地图中心，坐标数值允许为负数（如 $x = -1250$）。
   - 计算距离与高差时严格遵循带符号代数运算。
2. **边缘起跳安全冗余**：
   - 绝不能刚好走到平台最边缘端点才起跳，必须预留 $15\sim 25\text{ px}$ 安全边距，否则角色由于微小速度惯性直接滑落，导致起跳动作落空。
3. **下跳射线遮挡校验必选**：
   - 生成下跳边时，若 Source 与 Target 之间存在第三个平台，必须截断下跳边，否则角色下跳会中途落在中间平台上而发生导航错乱。
