# 小地图不完整显示时的世界坐标换算交接文档

本文描述当前项目中：当游戏左上角小地图只显示完整地图 canvas 的一部分（横向或纵向卷轴）时，如何由截图中的角色黄点换算出世界坐标。

适用代码：

- `src/vision/tracker.py`
- `src/engine/platform_graph.py`
- `src/gui/app.py`

## 1. 必须区分的三种尺寸

地图 JSON 的 `miniMap` 中有三种不能混用的数据：

```json
{
  "miniMap": {
    "centerX": 1819,
    "centerY": -34,
    "width": 1773,
    "height": 2175,
    "magnification": 4,
    "canvas": "base64 PNG..."
  }
}
```

| 名称 | 含义 |
| --- | --- |
| `miniMap.width / height` | 大地图物理世界尺寸，单位为世界坐标 px |
| `miniMap.canvas` | 完整小地图图片的 Base64 PNG；解码尺寸才是完整 canvas 像素大小 |
| `inner_box.w / h` | 当前游戏截图中实际可见的小地图画布尺寸 |

例子：完整 canvas 为 `110 × 455 px`，当前屏幕只显示 `110 × 112 px`，大地图物理尺寸为 `1773 × 2175`。这说明小地图发生了纵向卷轴。

## 2. 当前可视小地图窗口识别

`MinimapTracker.detect()` 从游戏截图左上角截取搜索区：

```python
sw = min(frame_width, max(360, int(frame_width * 0.40)))
sh = min(frame_height, max(320, int(frame_height * 0.35)))
roi = full_game_frame[0:sh, 0:sw]
```

随后 `find_minimap_inner_box()` 识别真正的内部小地图画布：

```python
inner_box = (screen_x, screen_y, visible_w, visible_h)
```

规则：Canny 边缘和闭合矩形候选、标题下方位置约束、内部深色比例校验、按面积选最大候选、去除灰色边框。连续三帧找不到黄点时清空缓存框并重新识别。

`inner_box` 是**当前可视窗口**，不一定等于完整 JSON canvas。

## 3. 角色黄点识别

在 `inner_box` 内做 HSV 阈值分割：

```python
lower = [22, 140, 185]
upper = [30, 255, 255]
mask = cv2.inRange(hsv, lower, upper)
```

对连通域筛选：

```text
宽：3～12 px
高：3～12 px
面积：5～60 px
```

按面积选最大候选。输出：

```python
subpixel_pos = (centroid_x_float, centroid_y_float)
pixel_pos = (round(centroid_x_float), round(centroid_y_float))
```

世界坐标换算使用归一化坐标，并经过 EMA 平滑：

```python
norm_x_raw = centroid_x / visible_w
norm_y_raw = centroid_y / visible_h

norm_x = alpha * norm_x_raw + (1 - alpha) * previous_norm_x
norm_y = alpha * norm_y_raw + (1 - alpha) * previous_norm_y
```

`TrackerResult.norm_pos` 即平滑后的 `(norm_x, norm_y)`。

## 4. 读取完整 JSON canvas

`PlatformGraph.minimap_norm_to_world()` 优先解码 `miniMap.canvas`，并缓存灰度图：

```python
raw_png = base64.b64decode(miniMap["canvas"])
canvas = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_UNCHANGED)
full_gray = cv2.cvtColor(canvas[:, :, :3], cv2.COLOR_BGR2GRAY)

canvas_w = full_gray.shape[1]
canvas_h = full_gray.shape[0]
```

若 canvas 缺失，才退回：

```python
canvas_w = round(miniMap.width / miniMap.magnification)
canvas_h = round(miniMap.height / miniMap.magnification)
```

优先级必须保持：

```text
canvas 实际解码尺寸 > width / magnification 推算尺寸
```

## 5. 无卷轴时的基础换算

若完整 canvas 全部可见：

```text
visible_w == canvas_w
visible_h == canvas_h
```

则：

```python
offset_x = 0
offset_y = 0

canvas_x = norm_x * visible_w
canvas_y = norm_y * visible_h

scale_x = miniMap.width / canvas_w
scale_y = miniMap.height / canvas_h

world_x = round(canvas_x * scale_x - miniMap.centerX)
world_y = round(canvas_y * scale_y - miniMap.centerY)
```

## 6. 小地图显示不全时的卷轴逆解

当：

```python
canvas_w > visible_w + 5
# 或
canvas_h > visible_h + 5
```

当前窗口仅是完整 canvas 的局部区域。需要先求当前可视窗口在完整 canvas 中的左上角偏移：

```python
offset_x
offset_y
```

局部黄点坐标：

```python
local_x = norm_x * visible_w
local_y = norm_y * visible_h
```

完整 canvas 坐标：

```python
canvas_x = offset_x + local_x
canvas_y = offset_y + local_y
```

再换算世界坐标：

```python
scale_x = miniMap.width / canvas_w
scale_y = miniMap.height / canvas_h

world_x = round(canvas_x * scale_x - miniMap.centerX)
world_y = round(canvas_y * scale_y - miniMap.centerY)
```

## 7. 主方案：完整 canvas 与当前窗口模板匹配

输入：

```python
full_gray        # JSON canvas 解码后的完整灰度图
crop_gray_frame  # 当前截图 inner_box 的灰度图
```

计算：

```python
match = cv2.matchTemplate(full_gray, crop_gray_frame, cv2.TM_CCOEFF)
_, score, _, max_loc = cv2.minMaxLoc(match)

offset_x = max_loc[0]
offset_y = max_loc[1]
```

`max_loc` 表示当前游戏可见小地图窗口，在完整 JSON canvas 中的左上角位置。

完整公式：

```python
visible_w = min(inner_box_w, canvas_w)
visible_h = min(inner_box_h, canvas_h)

local_x = norm_x * visible_w
local_y = norm_y * visible_h

canvas_x = offset_x + local_x
canvas_y = offset_y + local_y

world_x = round(canvas_x * miniMap.width / canvas_w - miniMap.centerX)
world_y = round(canvas_y * miniMap.height / canvas_h - miniMap.centerY)
```

这是当前处理横向、纵向小地图显示不全的主算法。

## 8. 模板匹配失败时的几何兜底

若 canvas 模板匹配不可用，当前实现用黄点在可视窗口中的位置粗略估计卷轴：

```python
if local_x >= visible_w * 0.55:
    offset_x = canvas_w - visible_w
elif local_x <= visible_w * 0.45:
    offset_x = 0
else:
    ratio_x = (local_x - visible_w * 0.45) / (visible_w * 0.10)
    offset_x = (canvas_w - visible_w) * ratio_x
```

Y 轴逻辑相同。

含义：黄点在窗口左/上侧时假设相机在 canvas 左/上端；黄点在窗口右/下侧时假设相机在 canvas 右/下端；中央 10% 区间做线性插值。

这只是保底方案，不能替代模板匹配，尤其不能作为绳梯精确对齐的唯一来源。

## 9. 平台与绳梯吸附

`minimap_norm_to_world()` 的结果为原始世界坐标：

```python
raw_world = (raw_wx, raw_wy)
```

随后调用：

```python
graph.get_snapped_player_world_pos(raw_wx, raw_wy)
```

站在平台上：

```python
snapped_x = raw_wx
snapped_y = platform.y - 45
```

仅吸附 Y；X 不允许吸附到平台中点。

在绳子或梯子上：

```python
snapped_x = ladder_or_rope.x
snapped_y = clamp(raw_wy, rope.y1, rope.y2)
```

绳梯上 X 吸附到中轴，Y 保持在绳梯端点范围内。

## 10. 当前项目中的三套坐标

| 名称 | 来源 | 用途 |
| --- | --- | --- |
| `raw_world_pos` | 小地图 canvas 换算结果 | 原始视觉测量、落地与诊断 |
| `current_player_world_pos` | 预测 X + 原始 Y，再平台/绳梯吸附 | 导航、主界面、拓扑图 YOU 点 |
| F8 显示 | 黄点局部坐标、canvas/窗口尺寸、换算结果 | 调试与校验 |

主线程中的坐标更新等价于：

```python
raw_wx, raw_wy = graph.minimap_norm_to_world(
    norm_x,
    norm_y,
    crop_gray_frame=inner_box_gray,
)

filtered_x = horizontal_kalman.correct_measurement(raw_wx)

world_x, world_y = graph.get_snapped_player_world_pos(
    round(filtered_x),
    raw_wy,
)

platform, rope, is_climbing = graph.find_player_location(world_x, world_y)
```

当前策略是：X 由 `InputAwareHorizontalKalman` 连续预测；Y 暂时保持小地图测量值，避免把跳跃/绳梯垂直运动错误积分。早期 `HorizontalMotionModel` 仍可能在 GUI 中作为并行对照，但不应把它写成主输出。

## 11. 实现时必须保留的约束

1. 不得把 `miniMap.width / height` 当成 canvas 图片尺寸。
2. 有 canvas 时，必须从 Base64 PNG 解码得到完整 canvas 宽高。
3. `inner_box` 是当前可视窗口，不等于完整 canvas。
4. 有卷轴时，不能直接把 `norm_x * miniMap.width` 当世界坐标。
5. 正确顺序必须是：

```text
黄点局部坐标
→ 当前可视窗口局部坐标
→ 加 canvas 卷轴偏移
→ 完整 canvas 坐标
→ 乘世界/canvas 比例
→ 减 centerX / centerY
→ 平台或绳梯吸附
```

6. `offset_x == 0` 或 `offset_y == 0` 是合法模板匹配结果，必须用独立的 `matched_x / matched_y` 标志判断匹配是否成功，不能用 `if offset_x` 判断。
7. 应记录 `offset_x`、`offset_y`、`match_score`、`match_reason`，便于复盘卷轴换算问题。

## 12. 调试数据

单步跨层调试时，坐标追踪 CSV 会记录：

```text
时间
黄点整数坐标
归一化坐标
raw 世界坐标
吸附后坐标
inner_box
canvas offset_x / offset_y
模板分数
换算路径
```

排查问题时优先确认：

1. `inner_box` 是否包住真实地图画布；
2. canvas 解码尺寸是否正确；
3. `match_score` 是否稳定；
4. `offset_x / offset_y` 是否随卷轴变化；
5. raw 世界坐标是否先正确，再检查平台/绳梯吸附和运动预测。
