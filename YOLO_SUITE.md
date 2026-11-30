# YOLO_SUITE.md — 外部 YOLO 训练器套件（他人程序）熟悉笔记

> 位置：`C:\Users\56993\Desktop\LXX\YOLOtrain`
> 版本：`WZ_YOLO_Suite_v1_7_1_win64`（2026-11-27 探查）
> 性质：**外部程序，只读**。本项目不修改它，只按它的接口取数据集/模型/地图信息。

---

## 1. 四个子程序与入口

| 目录 | 形态 | 作用 | 入口 |
| :--- | :--- | :--- | :--- |
| `1_WZ_YOLO_Generator` | **编译 EXE**（PyInstaller 48MB + PySide6 运行时，无源码） | 从客户端 WZ 合成 YOLO 训练集（含地图背景/怪物/主角/宠物/掉落/伤害数字/遮挡） | `1_启动YOLO训练集生成器.cmd` |
| `2_YOLO_Trainer_Lab` | **完整 Python 源码**（`app/yolo_trainer_lab`） | 训练 + 导出 ONNX | GUI：`2_启动YOLO模型训练器.cmd`；CLI：`python -m yolo_trainer_lab.cli` |
| `3_YOLO_Detector_Lite` | **编译 EXE**（68MB，含 `directml.dll`） | 实时/离线 ONNX 推理演示 | `3_启动轻量YOLO识别器.cmd` |
| `4_YOLO_Auto_MCP` | 脚本 + `SKILL.md` | 把 `yolo-auto-mcp` 注册到 AI 客户端，实现"生成→训练→评估"自动闭环 | `4_一键注册AI自动调参MCP.bat` |

产物落点（MCP 说明明确）：
- 数据集 → `1_WZ_YOLO_Generator/outputs/`
- 训练结果 → `2_YOLO_Trainer_Lab/runs/`

**本机现状（2026-11-27 实测）**：这两个目录**都还不存在**，说明生成器/训练器在这台机器上还没跑过；也没有任何 `*.pt` / `*.onnx` / `data.yaml`。

---

## 2. 训练器（有源码，可无头调用）

### 2.1 CLI

```powershell
# 用本套件的 .venv（首次运行 GUI 会自动建）或任意装了 ultralytics 的 Python
python -m yolo_trainer_lab.cli --data <data.yaml 或数据集根目录> --model yolo11n `
    --profile maple_2d --epochs 60 --imgsz 640 --batch 16 --workers 0 --device cuda:0
```
- `--convert-pt <pt>`：只做 `.pt → best.onnx + model_meta.json`，不训练。
- 关键默认：`imgsz=640`、`epochs=60`、`patience=15`、`batch=16`、`workers=0`（Windows 推荐）、`--export-onnx` 默认开。

### 2.2 `maple_2d` 训练档（针对 2D 像素美术调过）

```
cos_lr=True, hsv_h=0.005, hsv_s=0.25, hsv_v=0.20,
degrees=0, translate=0.08, scale=0.20, shear=0, perspective=0,
flipud=0, fliplr=0.5, mosaic=0.4, close_mosaic=10,
mixup=0, copy_paste=0, erasing=0, box=7.5, cls=0.5, dfl=1.5
```
- 注释说明：默认 Ultralytics 的强色偏/强缩放会破坏像素美术与细小掉落物，故压低。
- **方向类保护**：若 `data.yaml` 的类名含 `_左`/`_右`（或 `_left`/`_right`），训练器会把 `fliplr` 强制为 0，避免左右朝向被翻转学错（README v1.6.1 明写）。
- 我们冰雷法师的打击朝向依赖这个——**如果数据集是方向分类，必须保留该保护**。

### 2.3 模型产物契约

`export_pt_to_onnx_bundle()`：
- `best.onnx`：`model.export(format="onnx", imgsz=..., opset=17, dynamic=False, simplify=False)`
- 同目录 `model_meta.json`：`{ "0": "类名0", "1": "类名1", ... }`（UTF-8，字符串键）

**这两件就是本项目检测层的输入契约**——我们只需要读 `best.onnx` + `model_meta.json`，不需要跑它的 EXE。

---

## 3. 生成器（无源码，靠参数文件逆向）

它读一个 **job config JSON**（`schema_version 3.0`），样例：`YOLOtrain/最佳生成器参数_best_generator_job_config_map103000805.json`。

### 3.1 顶层结构

```
client_root           客户端根目录（样例写的是 E:\mxdonline\mxdclassic）
client_region         "CN"
map_id                目标地图（样例 103000805）
selected_mob_ids      要合成的怪物（样例 [1110100, 2110200]）
selected_attack_entry_ids / debuff / vfx   要叠的技能特效条目
selected_valuable_drop_ids + drop_share_weights   掉落物与权重
meso_share_weights    金币权重
main_character        主角外观（skin/face/hair/cap/coat/weapon…）+ 是否显示名牌
synthesis             合成参数（见下）
total_images / val_ratio / export_seg_polygons / export_workers / map_jobs
```

### 3.2 `synthesis` 关键项（决定数据集长相）

```
viewport_width=1366, viewport_height=768, render_scale=1.0   ← 与我们实际客户端完全一致
min_mobs_per_image=6, max_mobs_per_image=12
mob_overlap_ratio=0.22 (min 0.18 ~ max 0.62)   怪物互相遮挡
enable_foreground_occlusion / enable_overlap_occlusion / enable_combat_occlusion
hit_mob_prob=0.4, non_hit_hp_bar_prob=0.25, damage 30~500, crit_prob=0.15   受击闪白与伤害数字
enable_player_negatives + player_name_tag_prob=0.85      主角作为"非目标"负样本
enable_random_npc_negatives / enable_pet_negatives         NPC/宠物负样本
empty_bg_prob=0.09                                        空背景负样本
enable_positive_dying=True, positive_dying_class_mode=independent   死亡动画作为正类（独立类）
bbox_mode=alpha_amodal, heavy_occlusion_thresh=0.6, min_visible_ratio=0.32
enable_drops, drop_density, min/max_drops_per_image=11~17, meso_vs_drop_ratio=0.42
seed=20261103
```

> 这意味着：**数据集不是"拍屏标注"，是从 WZ 精灵合成的**。好处是量大、框精确、可覆盖闪白/遮挡；风险是与真机渲染存在域差（同一份 README 也承认合成图不能替代真机帧）。

### 3.3 它对客户端的读法（字符串取证 + 用户确认）

**用户确认：这个生成器就是针对我们的客户端做的**，地图信息、怪物各类帧都能通过它提取。

在 `WZ_YOLO_Generator.exe` 里检索到的符号（PyInstaller 保留的类/函数名）证实了这一点：

```
yolo_dataset_lab\wz\wz_client.py
  WzClientAdapter._load_mob_tree / _collect_mob_actions / _decode_mob_frames_from_actions
  WzClientAdapter.load_mob_species -> MobSpeciesInfo(
        mob_id, name_cn, name_en, level, max_hp, undead, spawn_count, frames, has_location, annotations)
  BUILTIN_V83_MOB_NAMES            # 内置 v83 怪物名表
另有 ms_container / ms_spine / snow2 / chacha20 / parse_skill_imgs 等 WZ 读取件
以及 footholds(13) / Map.wz(4) / split_wz(7) / valuable_drop(48) / 刷怪(17) 等
```

要点：
- 它读的是 **Mob/<id>.img 的动作树**（stand/move/hit1/die1…），并解码成带 Alpha 的帧 —— 与我们 `tools/export_mob_frames.py` 做的事同源同构。
- `MobSpeciesInfo` 里有 `spawn_count`、`has_location` → 它**确实掌握刷怪点**，只是不落盘成骨架文件（EXE 内无 `skeleton.json` 字样）。
- 支持 `split_wz`（解包后的 WZ 目录），与我们 `BeiDou-Client\Data\*` 结构一致 → 可直接吃我们的客户端。

---

## 4. 与"地图信息"相关的现实结论

用户说"地图信息（绳索、平台、刷怪点）也可以在里面拿到"。核对后：

| 数据 | 生成器是否给文件 | 我们的替代来源（已实测可用） |
| :--- | :--- | :--- |
| 平台 Foothold | ❌ 不落盘（内部用） | `src/vision/wz_map_reader.WzMapReader` + `PlatformGraphBuilder`（勇士部落 121 平台/15 梯绳，4ms 建图） |
| 梯绳 LadderRope | ❌ | 同上（`graph.ladder_ropes`，含 `x/y1/y2/is_ladder`） |
| 传送门 | ❌ | `graph.portals`（type 0/1/2 全量） |
| 刷怪点 | ❌（只在合成时用，不落盘） | `WzMapReader.load_map()['mobs']` — **实测只给出「怪物 ID 去重列表」，没有坐标**（`_extract_life` 只取 `id`）。见下方实测 |
| 地图 1:1 底图 | ❌（内部渲染背景用） | 需要时用参考包 `render_topology_image` 或自建拼图 |

### 4.1 实测：本地 WZ 能直接拿到的地图信息

| 地图 | mobs(去重ID) | npcs | portals | ladders | footholds |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 102000000 勇士部落（城镇） | 0 | 27 | 36 | 15 | — |
| 103000805 | 2 `[2110200, 1110100]` | 2 | 2 | 6 | 91 |
| 101030000 | 2 `[130100, 1110101]` | 0 | 14 | 18 | 377 |
| 101010000 | 2 `[210100, 130101]` | 0 | 16 | 3 | 337 |

> 注意 `103000805` 的 mobs 恰好与生成器样例配置的 `selected_mob_ids: [1110100, 2110200]` 一致 —— 说明该样例就是针对这张图生成的，且它读的怪物 ID 与本地客户端同源。

**缺口（待补）**：`_extract_life` 现在只保留 `{"id": ...}`，`life` 节点里的 `x` / `cy` / `fh`（刷怪坐标与所属 foothold）没有解析。要"定点刷怪""按刷怪点排巡逻"，需要扩展它（`src/vision/wz_map_reader.py` 的 `_extract_life`）。

### 4.2 我们已经能自己导出怪物帧（不依赖生成器 GUI）

新增 `tools/export_mob_frames.py`，直读本地 `Data/Mob/<id>.img` 并解码带 Alpha 的帧：

```powershell
.venv\Scripts\python.exe tools\export_mob_frames.py 1110100 2110200
# -> assets/mob_frames/<id>/<action>_<idx>.png + meta.json（origin/lt/rb/delay）
```

实测（2026-11-27）：
```
[1110100] 12 帧 {stand:3, move:4, hit1:1, die1:4}
[2110200] 12 帧 {stand:3, move:4, hit1:1, die1:4}
```
用途：给双流模板检测器供模板（替代联网资产）、核对 YOLO 数据集里的怪与我们客户端是否同一套外观。

→ **地图信息我们已经有更直接的来源**（本地 WZ 直读），不需要依赖这个 EXE 落盘；生成器的价值在**合成数据集**。

---

## 5. 我们的接入计划

| 步骤 | 谁做 | 产出 |
| :--- | :--- | :--- |
| 1. 生成数据集 | **用户**用 GUI 跑一次（选客户端、地图、怪物、1366×768、900 张） | `1_WZ_YOLO_Generator/outputs/<job>/`（含 `data.yaml` + images/labels） |
| 2. 确认类名与格式 | 我 | 读 `data.yaml` 的 `names`，写进本文档 §6 |
| 3. 训练（有显卡的机器） | 用户 或 我用 CLI | `runs/<name>/weights/best.pt` + `best.onnx` + `model_meta.json` |
| 4. 写检测层 | 我 | `src/vision/yolo_detector.py`：`onnxruntime` 推理（CPU 默认，`DmlExecutionProvider` 可选），输出 `MonsterTarget`/`TrackedMob`，套 `recognition_exclusion_regions` |
| 5. 联调 | 我 | 与双流模板基线对拍误检/漏检，回填 `PROJECT.md` A6 |

推理端**不依赖** `3_YOLO_Detector_Lite`（那是演示程序），我们只要 ONNX + meta。

---

## 6. 待确认（跑一次生成器即可全部消掉）

1. ~~`client_root` 指向哪个客户端~~ **已确认（2026-11-27 用户 + EXE 符号）：就是为我们的客户端做的**。
2. ~~能否吃 `Data/*.img`~~ **已确认可**（它支持 `split_wz`）。
3. `data.yaml` 的 `names` 实际命名（是否含 `_左/_右` 方向类、`dying` 死亡类、`drop` 掉落类）——**仍待跑一次生成器**。
4. 单张图平均目标数（6~12 只）与我们实际地图刷怪密度差多少。
5. `yolo-auto-mcp` 能否被本会话直接驱动（stdio JSON-RPC 探测挂起，需正式 MCP 客户端；暂不依赖）。
6. **生成器界面里是否提供「导出地图信息 / 骨架 / 刷怪点」的落盘按钮**？它内部有 `spawn_count` / `has_location`，但没找到落盘文件名；若有该按钮，可直接拿现成的刷怪点坐标，省掉我们扩展 `_extract_life`（N-15）。

---

---

## 8. 首轮训练成果评估（2026-11-27，森林迷宫 105040304）

### 8.1 数据集

| 项 | 值 |
| :--- | :--- |
| 产物目录 | `1_WZ_YOLO_Generator/outputs/yolo_20261127_165615_map105040304` |
| 地图 | **105040304 森林迷宫Ⅳ** |
| 图片 | 100（train 85 / val 15） |
| 标注框 | 695（train 587 / val 108，约 6.9 只/图） |
| 类别 | 2：`0 风独眼兽`（train 190 框）、`1 黑石头人`（train 397 框）→ 约 1:2 不均衡，但都够多 |
| 合成参数 | viewport 1366×768、render_scale 1.0、mobs 6~12、掉落开、`empty_bg_prob=0.09`、`hit_mob_prob=0.4`、seed=None |
| 客户端 | `BeiDou-Client\\Data`（**确认是本客户端**，region GMS / format img） |

### 8.2 训练配置与指标

`runs/detect_20261127_183226`：`yolo11n.pt`、60 epochs、imgsz 640、batch 16、**device=cpu**、workers 0、mosaic 0.4、close_mosaic 10、fliplr 0.5、lr0 0.01。

| 指标 | 值 |
| :--- | :--- |
| 最佳轮次 | epoch 46 |
| Precision | **0.991** |
| Recall | **1.000** |
| mAP50 | **1.000** |
| mAP50-95 | **0.897**（末轮 0.888） |
| 产物 | `best.onnx` 10.4MB + `best.pt` 5.4MB + `model_meta.json`（nc=2，类名对） |

### 8.3 我自己跑的独立验证（`tools/yolo_probe.py`）

| 输入 | 结果 |
| :--- | :--- |
| val 图 `...00018.jpg` | 6 个框，黑石头人 0.86~0.94、风独眼兽 0.84，位置与真值吻合 |
| val 图 `...00006.jpg` | 10 个框，最高 0.935；两个 0.42~0.62 的低分框是边缘/部分出屏目标 |
| val 图 `...00004.jpg` | 0 框（应为空背景负样本，正确） |
| **真机城镇截图** `_probe/client_平台1.png` | **误检 1 个「黑石头人」conf=0.425 @ (1041,1,201×118)** ← 位置正压右上任务条/白色横幅 |

**CPU 推理实测（本机 Ryzen 7 6800H，`onnxruntime` CPU，8 线程）**：
```
imgsz=640  均值 25.8ms  P50 25.7ms  最小 24.3ms
providers = ['AzureExecutionProvider', 'CPUExecutionProvider']   ← 无 DirectML/CUDA
```
→ 单帧 25.8ms ≈ 39 FPS 上限；按 D-016 每 3 帧推理（K=3）可留出 ≥60FPS 感知余量。

### 8.4 真机视频验收（MCP `evaluate_video`，2026-11-27 19:47）

录屏：`datasets/videos/forest4_20261127_194703.mp4`（森林迷宫Ⅳ 实机，1366×768，15fps，**375 帧 / 25s**，角色边打边走）

| 指标 | 值 | 门槛（套件 SKILL） | 判定 |
| :--- | ---: | :--- | :--- |
| sampled_frames | 375 | — | — |
| total_detections | 4153 | — | 平均 **11.1 个/帧** |
| frames_with_detections_ratio | **1.000** | — | 每帧都有目标 |
| mean_conf | **0.835** | — | — |
| high_conf_ratio | **0.937** | — | 93.7% 检测置信度在高档 |
| **miss_flicker_rate** | **0.0035**（14 次） | ≤ 0.02 | ✅ |
| **isolated_blip_rate** | **0.0053**（22 次） | ≤ 0.02 | ✅ |
| hesitation_ratio | 0.012 | — | 犹豫帧仅 1.2% |
| multi_class_collision | **0** | — | 无同类框打架 |
| **stability_score** | **97.4** | — | 高 |
| static_lock_suspects | 0 | — | 无卡死框 |

分职业/分类：

| 类 | 检出数 | 帧覆盖率 | 平均置信度 | miss_flicker | blip | 中位框 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 风独眼兽 | 2805 | 1.00 | 0.798 | 13 | 17 | 90×53 |
| 黑石头人 | 1348 | 1.00 | 0.912 | 1 | 5 | 175×152 |

**尺度一致性（关键）**：`median_video_to_dataset_ratio = 0.997`（风独眼兽 0.986 / 黑石头人 0.997）→ 合成时 `render_scale=1.0` 与真机渲染**几乎 1:1**，说明生成器参数没设错，不需要额外缩放补偿。

视觉复核：`_probe/eval_forest4/visual_review/overview_grid.png` 六帧抽样框位贴合，怪群/遮挡/受击均稳定跟随。

**结论**：这版模型在"这张图 + 这两类怪 + 本机客户端"上**可用**；缺口仍是跨图跨怪泛化（未验证）与 UI 误检过滤（D-031）。

### 8.5 结论与风险（必须一起看）

1. **mAP50=1.0 是"合成域内"的成绩**：val 只有 15 张且与 train 同源同分布，**不能当泛化证据**。真机域差（光照、特效、UI、缩放）没测过。
2. **已经发现真机 UI 误检**（右上任务条 conf 0.425）。`config.json` 的 `recognition_exclusion_regions` 必须在**推理后过滤**（或推理前遮罩），否则 UI 会被当成怪去打。
3. **样本量偏小**：100 张 vs 生成器支持 900+/多图；类别不均衡 1:2。
4. **训练在 CPU 上**：60 epoch 约 27 分钟（100 张）。900 张在 CPU 上要数小时，建议丢到有显卡的机器。
5. 掉落物（`enable_drops`）**没有导出成独立类**（nc=2），只是作为遮挡物；若以后要"捡东西"，得单独开掉落类数据集。

---

## 9. MCP 自动化通道（已打通，2026-11-27 实测）

`3_YOLO_Detector_Lite\bin\YOLO_Auto_MCP.exe` 是标准 stdio JSON-RPC MCP 服务（协议 2024-11-05，serverInfo `yolo-auto-mcp 1.7.1`）。用 `_probe/mcp_probe.py` 已验证可驱动，**9 个工具**：

| 工具 | 用途 | 关键参数 |
| :--- | :--- | :--- |
| `suite_status` | 看 GPU、最近数据集、训练 run、活跃任务 | — |
| `inspect_client_maps` | **读客户端里的地图/怪物/掉落** | `client_root`（必填）、`map_id`、`query`、`hunting_only`、`limit` |
| `diagnose_dataset_and_run` | 诊断类别均衡/框尺寸/PR 缺口 | `dataset_dir`、`run_dir` |
| `generate_dataset` | 合成数据集（单图/多图、多线程） | `client_root`、`map_ids`、`images_per_map`、`val_ratio`、`base_job_config_path`、`synthesis_overrides` |
| `start_training` | 起训练 + 导出 ONNX（后台或同步） | `data_yaml`（必填）、`model`、`epochs`、`imgsz`、`device`、`wait` |
| `get_training_status` / `stop_training` | 轮询 / 提前停止 | `job_id` |
| `evaluate_video` | **零标注**评估实机视频（闪烁/孤立误检/置信度稳定性） | `model_path`、`video_path`、`stride`、`provider` |
| `manage_experiments` | 调参账本（记录/查询最优） | `action` |

### 9.1 实测：`inspect_client_maps` 直接读我们的客户端

```json
{"client_info": {"root_path": "...\\BeiDou-Client\\Data", "format": "img", "region": "GMS",
  "map_count": 5363, "mob_count": 2057, "display_name": "BeiDou-Client [img / GMS]",
  "has_full_combat_assets": true}, "matched_map_count": 3298, ...}
```
每条地图记录含：`map_id / name_cn / category / mob_spawn_count / mob_ids` —— **刷怪数量与怪物 ID 直接从它这里拿**，比我们自己解析 `life` 更快（但同样没有坐标）。

### 9.2 调用姿势（不依赖 MCP SDK）

`_probe/mcp_probe.py` 里是可直接复用的最小客户端：`initialize` → `notifications/initialized` → `tools/list` / `tools/call`，newline-delimited JSON，文本 UTF-8。

---

## 10. 本项目侧：检测层与换图流水线（2026-11-27 落地）

### 10.1 `src/vision/yolo_detector.py`

```python
from src.vision.yolo_detector import YoloDetector
det = YoloDetector("models/105040304/best.onnx", exclusion_regions=cfg["recognition_exclusion_regions"])
dets = det.detect(frame)              # -> [Detection(name, score, bbox, center)]
targets = det.detect_targets(frame)   # -> [MonsterTarget]（对齐参考包接口）
det.last_infer_ms                     # 最近一帧总耗时
```

要点：
- 输入 BGR 任意分辨率（内部 letterbox 到 `model_meta.json` 的 imgsz，导出为静态 640）。
- **推理后按 `recognition_exclusion_regions` 丢弃 UI 框**（中心落入，或与屏蔽区 IoU ≥ 0.5）。
- 后处理全程向量化（`argmax(axis=1)` + 掩码），逐行循环会白吃 ~20ms。
- 设备：`device="cpu"|"cuda"|"dml"`，缺 provider 自动回退 CPU 并暴露 `det.provider`。

### 10.2 实测（1366×768，Ryzen 7 6800H，CPU）

| 场景 | 结果 |
| :--- | :--- |
| 森林迷宫Ⅳ 实机帧 | 15 个目标（黑石头人 0.94/0.93/0.93、风独眼兽 0.85…），含 1 个 minimap 区误检被屏蔽 |
| 勇士部落城镇帧 | **0 个**（广告条框 `1030,0,336,92` 生效前是 1 个 0.43 误检） |
| 单帧耗时 | 合计 **36.8ms**（P50 36.2；其中 `session.run` ≈ 26~33ms） |

### 10.3 `tools/map_pipeline.py`（换图一条命令）

```powershell
# 生成 900 张（显式指定怪）→ 训练 60 epoch →（有录像则）视频评估
python tools/map_pipeline.py --map 105040304 --mobs 1110100,2110200 --images 900 `
    --stage all --epochs 60 --device cpu --video datasets/videos/forest4_xxx.mp4

# 已有数据集，只训练+评估
python tools/map_pipeline.py --map 105040304 --stage train_eval --data <data.yaml> --video <mp4>
```

- **生成**走 MCP `generate_dataset`；**训练**默认走训练器自带 venv 的 CLI（`yolo_trainer_lab.core.cli`，比 MCP `start_training` 稳定）；**评估**走 MCP `evaluate_video`。
- 三个已修坑（都写进代码）：
  1. `--base-config` 的 `map_id` 会覆盖 `--map` → 曾误生成 103000805 白跑一轮（D-036）；现已提前拦截 + 生成后校验 `dataset_manifest.json`。
  2. **ultralytics 训练前要下载 `Arial.Unicode.ttf`（22MB，实测 10~30KB/s）→ 训练静默卡死 10+ 分钟**（D-037）；现在训练前用 `simhei.ttf` 占位。
  3. 默认选怪与期望不一致（同图出现 `石头人/黑石头人` vs `风独眼兽/黑石头人`）→ 用 `--mobs` 显式指定（D-038）。
- 训练器模块路径是 `yolo_trainer_lab.core.cli`（不是 `yolo_trainer_lab.cli`），PYTHONPATH 指向 `2_YOLO_Trainer_Lab\app`。
- 产物记录：`pipeline/<map>_<时间戳>.json`（data.yaml / onnx / run_dir / 评估指标）。

### 10.4 端到端实测（2026-11-27 20:17）

| 阶段 | 结果 |
| :--- | :--- |
| 生成 10 张（105040304，默认选怪） | 8 train / 2 val，`data.yaml` nc=2 |
| CLI 训练 3 epoch（CPU） | 约 1 分钟，导出 `best.onnx` 10.1MB（输出 1×6×8400，nc=2 正确） |
| MCP 评估（森林迷宫录像） | 19.9s 出报告：`stability 61.8 / miss_flicker 0.0296 / blip 0.0916` —— **指标差是因为这个 3-epoch 小模型认的是"石头人"而视频里是"风独眼兽"，属于类不匹配，不是链路问题** |

---

## 11. 红线
1. 不修改 `YOLOtrain/` 下任何文件（外部程序，只读）。
2. 不用合成图替代真机帧做门限标定（README 自己也承认会偏乐观）。
3. 训练产物必须带 `model_meta.json`，禁止只拷 `best.onnx`（否则类名与索引对不上）。
