# 人物模型迁移记录（2026-12-06，C-279 / D-228）

## 结论

`models/player/` 已删除。人物 YOLO **只认 `assets/players/<角色名>/best.onnx`**，
`config.player_model_path` 置空（仅作老配置兜底位，正常不用）。

## 删除的文件（用户要求：旧模型是错的）

| 路径 | 大小 | mtime | md5 |
|---|---|---|---|
| `models/player/best.onnx` | 10,723,231 | 2026-12-06 09:11 | `b3ebe2b1e981fd3dd7d9f3ffbd664287` |
| `models/player/model_meta.json` | 243 | 2026-12-06 09:11 | `965ad13fb41856ecba748dafcddb28aa` |

这两份来自旧训练任务 `datasets/player_8maps_v1`（C-196 那批），C-277 实测对本端实机帧
**零检出**：conf 0.50→0.05 全档 0 个，imgsz 640/416、裁剪放大 3x 均 0，直喂 ONNX
（BGR 最大 0.0014 / RGB 0.0392）同样 0 —— 不是预处理问题，是模型没见过这个角色外观。

**已不可恢复**（本地删除；`models/` 在 GitHub 同步的"权重"过滤里，远端也没有）。
若日后要做对比实验，只能按 N-27 重训。

## 替代者（唯一在用的模型）

| 路径 | 大小 | mtime | md5 |
|---|---|---|---|
| `assets/players/龙港守法市民/best.onnx` | 10,624,067 | 2025-12-05 23:40 | `143db0bc751852abbd50adfb9f9b1f6b` |

- 训练任务：`1_WZ_YOLO_Generator/outputs/yolo_20261205_231355_8maps`
- `model_meta.json`：`imgsz=[640,640] nc=1 names={0: player}`
- ONNX 直测：输入 `images [1,3,640,640] float`，输出 `output0 [1,5,8400]`（4 bbox + 1 类），加载正常
- 同目录另有 `best.pt` / `last.pt`（5.49MB，训练权重，不入库）

## 取值链路（改后）

```
人物模型：profile.model → assets/players/<角色名>/best.onnx → config.player_model_path（现已空）
人物模板：profile.template_dir → assets/players/<角色名> → assets/templates
```

`run_grind.py` 在 `DualDetector` 之前完成解析，把角色模型写进 `cfg["player_model_path"]`，
日志行 `[人物] 预设=<名> … 模型=…(角色目录)` 可核对。
