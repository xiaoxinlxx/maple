# PROVENANCE.md — 代码来源与改造边界

> 建立日期：2026-11-27 ｜ 依据：`DECISIONS.md` D-026（Q-01 决策）

## 1. 来源

| 目录 | 来源 | 许可证/说明 |
| :--- | :--- | :--- |
| `src/` | `参考/无黄点的定位算法_no_minimap_with_101000000_assets.zip` 内的 `src/`（他人成功实现，约 5.3 万行） | 参考包自带 `wz_python_tool/LICENSE`（MIT 类），`third_party/xfeat` 为 Apache-2.0；本项目内部使用 |
| `wz_python_tool/` | 同上，WZ 解析器（含 ChaCha20 / SNOW2 / BC7 解码） | 保留原 LICENSE 文件 |
| `src/vision/minimap_locator.py` | **本项目自研**（新增，非参考包） | 本项目所有 |
| `tools/check_locator.py` | **本项目自研** | 本项目所有 |
| `assets/minimap_calibration/102000000.json` | **本项目实测** | 本项目所有 |

原始压缩包保存在 `参考/`，解包副本在 `_unpacked/`，两者均为只读档案（D-009）。

## 2. 改造边界（骨架改造策略）

**冻结区（不改，直接复用）**
- `src/core/`（input_driver、window、manual_input_recorder、performance_timing）
- `src/vision/tracker.py`、`capture.py`、`world_filter.py`、`wz_map_reader.py`、`ladder_aligner.py`、`ladder_detector.py`
- `src/engine/platform_graph.py`、`motion_controller.py`、`platform_patrol_fsm.py`、`world_patrol.py`、`reconnect_fsm.py`、`death_recovery.py`、`waypoint_manager.py`、`attack_skills.py`
- `wz_python_tool/` 全部

**改造区（本项目重写/替换）**
| 目标 | 现状 | 计划 |
| :--- | :--- | :--- |
| 怪物识别 | `src/vision/main_view_detector.py` 的模板匹配（`detect_monsters_classic`） | 替换为 YOLO 推理（`src/vision/yolo_detector.py`），输出仍走 `TrackedMob`/`MonsterTarget` 接口 |
| 小地图→世界坐标 | `platform_graph.minimap_norm_to_world`（视口超出画布时会截断 offset） | 由 `src/vision/minimap_locator.py` 接管（D-027） |
| 线程模型 | 视觉线程 + 独立模板扫描线程 | 按 AGENTS §5 拆成视觉生产者 + 30~60Hz 控制消费者 |
| 配置 | 参考包 `config.json` 仅少量键 | 本项目 `config.json` 增加 `client_root` / `compute_device` / UI 屏蔽区 / 定位参数 |

**新增区（参考包没有的）**
- `tools/` 验收脚本
- `assets/minimap_calibration/` 实测样本
- 后续 `models/`（YOLO 权重）、`datasets/`（标注数据）

## 3. 必须遵守

1. 修改参考文件时，**在文件头加 `# [MODIFIED yyyy-mm-dd] 原因`**，便于区分原包行为与我们的改动。
2. 不得把参考代码改名后声称为自研；对外说明只称"基于参考实现改造"。
3. 参考包里的 `E:\BeiDou-Client` 等硬编码路径一律改配置项（D-017）。
4. `_unpacked/` 与 `参考/` 只读，任何实验都在 `src/` 或 `_probe/` 里做。
