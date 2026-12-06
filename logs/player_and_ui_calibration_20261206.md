# 2026-12-06 资源接入与双机边界核对报告（C-277 / D-226）

> 触发：迁移到新机（控制运行机）后，按 `SKILL.md` 重新核对地图口径、角色识别链路与双机边界。
> 全部结论都有可复现命令与实机证据；没有实测支撑的一律标「待确认」。

## 1. 地图元数据：测试端口径 → 怀旧服口径

**配置**：`config.unity_client_root = D:/MXD/冒险岛online`、`config.map_prefer_unity = false`
（false 的理由见 §1.3；`true` 可强制每次以怀旧服为准，代价是每个进程首载 ~11s）。

### 1.1 重导结果

命令（逐图执行，`--overwrite` 整体替换；缓存里**没有任何**手工标定键，所以覆盖无损失）：

```bash
python tools/extract_retro_maps.py --source unity --map-id <ID> --overwrite
```

| 地图 | foothold 旧→新 | rope | portal 旧→新 | miniMap 旧→新（canvas / 世界尺寸） |
| :--- | :--- | :--- | :--- | :--- |
| 101000000 | 1203 → **1237** | 37 → 37 | 55 → 55 | 179×322 → **174×310** |
| 101040001 | 新增 | 8 | 16 | **173×91**（原缓存没有这张图） |
| 104040000 | 181 → 181 | 8 | 18 → 18（**条目不同**） | 144×114 → **140×107**；height 1832 → 1892 |
| 105040304 | 110 → **119** | 5 | 11 → **12** | 83×177 → **88×173**；width 1333 → **1493**；centerX 403 → **478** |
| 211040000 | 170 → 170 | 11 | 7 → 7 | 203×95 → **209×91**；width 3251 → **3431**；centerX 1088 → **1178** |

重导后自检：`python tools/diff_map_sources.py --all-cached` → **5/5 一致**；
全部条目 `_source = retro_unity`、`_source_path = unity:<id>`，`assets/maps_offline.json` 内**零绝对路径**。

### 1.2 差异性质（不能一律当 bug）

- `211040000`：foothold / rope / portal **完全一致**，只有 miniMap 元数据不同 → 旧缓存是测试端口径，
  定位换算会偏（`scale = width / canvasWidth`），**必须换**。
- `101000000`：foothold 数量差 34，逐段看是**同一段地面被切成更细的子段**
  （旧：`(-1118,-1237,-1095,-1238)`；新：`(-1118,-1237,-1109,-1235)` + `(-1109,-1235,-1103,-1238)`），
  几何一致、粒度不同；拓扑重建结果 87 → 92 平台，属预期。
- `105040304`：存在**真实几何位移**（竖墙 x=-348 → x=-438）与 portal 增删（1 条 → 2 条），
  两端是不同版本的地图，必须用怀旧服那份。
- `104040000`：portal 18 条但条目不同（D-225 已证测试端那份的坐标在怀旧服文件里不存在）。

### 1.3 为什么 `map_prefer_unity` 保持 `false`

缓存现在已是怀旧服口径，运行时命中缓存即可，不必每次付 11s 读 bundle。
一致性靠两道保险：① `tools/diff_map_sources.py` 可随时核对；② `run_grind` 在缓存来源不是
`retro_unity` 时会打 `[地图数据][警告]`，并给出重导命令。

---

## 2. 角色识别链路（实机帧）

**帧来源**：本机正在运行的怀旧服客户端（PID 19712 / 标题「冒险岛怀旧服」/ 客户区 1366×768），
用 `python tools/grab_frame.py` 抓 3 帧（`logs/_probe/shot.png`、`shot_b1/b2.png`）。

### 2.1 铭牌模板：旧模板对本端完全失效 → 已换

| 项 | 旧模板 | 实机画面 |
| :--- | :--- | :--- |
| 文件 | `assets/templates/player_nametag.png`（69×16） | — |
| 样式 | 白字 + 暗绿半透明底，内容是 **`斩CB8888`** | 白底圆角框 + 深色字，内容是 **`龙港守法市民`** |
| 全帧最佳 NCC | **0.346**（阈值 0.55 → 不命中） | — |
| `PlayerLocator.find()` | `matched=False` | — |

处理：从实机帧裁剪 `x 775..845, y 449..465`（70×16）作为新模板，安装到
`assets/templates/player_nametag.png`（旧文件留档 `player_nametag.png.bak.20261206_cb8888`），
并把通道统一成 RGBA。

**验证（3 帧）**：`matched=True`，`anchor=(810, 449)`，`score=1.000`，`source=nametag_fast`，
耗时 4.8~7.6ms。锚点 = 铭牌中心 x / 铭牌顶边 y，与造帧位置误差 0px。

### 2.2 文字掩码逻辑修正（白底深字模板）

原 `_build_nametag_mask()` 取「亮像素 = 文字」，是为暗底白字模板写的。
新模板上这样圈到的是**背景**（占比 69.6%），掩码等于整块、背景一换分数就崩。
改为：若亮像素占比 > 50%，则改取**暗**像素（`<= 30 分位`）作为笔画。
修正后 `tools/test_player_detector.py` 由 111/113 → **113/113**，`tools/test_templates_unified.py` **51/51**。

### 2.3 `player_hat_to_feet`：配置内自相矛盾，已对齐

- 顶层 `config.player_hat_to_feet = 38`（HANDOFF 记录的「新号实测 38」）
- `player_profiles.default.player_hat_to_feet = 62.0`（代码默认值，旧模板期遗留）
- `run_grind` 里 **profile 覆盖顶层** → 实际一直在跑 **62**，38 从未生效

处理：profile 改为 `38.0` 与顶层一致。**仍待真机精标**：`hat_to_feet` 的语义是
「帽子模板底边 → 铭牌顶边」的距离，而现有帽子模板同样是旧角色/旧端的，
无法用当前画面反推；该参数只影响「帽子联合验证」的加权，不影响铭牌锁定。

### 2.4 人物 YOLO 模型：加载正常，但在本端**零检出**

- `models/player/best.onnx`（10.7MB）+ `model_meta.json`（`imgsz=640, nc=1, names={0: player}`）加载正常
- provider = **DmlExecutionProvider**，`imgsz=416`（`player_infer_imgsz`，未被钳制）
- `has_player_class=True`、`player_ids=[0]`
- **实机帧 `detect_split()` → players=0**；conf 扫 0.50/0.35/0.25/0.15/0.05 全为 0；
  imgsz 640/416 与「角色附近裁剪 + 放大 3x」也都为 0
- 直接喂 ONNX（letterbox 640，BGR vs RGB）：最大类别分 **0.0014 / 0.0392**，`score>0.05` 的框 **0 个**
  → 不是预处理/通道顺序问题，是模型没学会这个角色外观

结论：`player_detector_mode=fusion` 在当前状态下**实际只靠铭牌**（YOLO 分支空转）。
由于 `player_on_demand=true`，铭牌锁定时根本不跑人物模型，代价可忽略。
要恢复 YOLO 分支必须**用本端画面重采 8 图样本重训**（待决策，未做）。

### 2.5 屏蔽区（`recognition_exclusion_regions`）

4 个矩形（1366×768 基准）：`minimap_panel`(player=false)、`ad_banner_and_quest`(player=true)、
`bottom_bar`(player=true)、`skill_grid`(player=false)。实测：

| 用例 | 结果 |
| :--- | :--- |
| 假铭牌贴进 `ad_banner_and_quest` | `matched=False`，拒绝来源 = **config 屏蔽区** ✓ |
| 假铭牌贴进 `skill_grid`（player=false） | `matched=True`，未被误挡 ✓ |
| 假铭牌贴进 `minimap_panel`（player=false） | 被拒，但拒绝来自**代码里硬编码的 HUD 禁区**（x≤260 且 y≤215），不是配置 |

→ 小地图区的拦截是硬编码保证的，配置里把它标 `player=false` 与代码行为不一致，**不影响安全**，
但以后若要「允许在小地图区识别人物」会失效。已在 `tools/verify_player_stack.py` 里显式标注来源。

### 2.6 血/蓝条 `status_bars` ROI：首次真机标定

工具：`python tools/calibrate_status_bars.py --frame <png> [--write]`（`--selftest` 用合成条自检算法）。

实测（客户区 1366×768）：

| 项 | 旧（硬编码默认） | 新（实机标定） |
| :--- | :--- | :--- |
| hp_rect | (466, 747, 178, 16) | **(465, 747, 167, 16)** |
| mp_rect | (656, 747, 178, 16) | **(633, 747, 167, 16)** |
| `read_bars` on 实机帧 | hp 0.489 / mp 0.567 | hp **0.521** / mp **0.737** |
| UI 文本真值 | 1572/2620 = 0.600 / 1304/1727 = 0.755 | 同 |

- MP 误差由 **-0.19** 收敛到 **-0.018**；HP 仍有 **-0.079** 偏差
- 血条放大观察：亮红填充 + **亮灰空槽**（有刻度线），没有「伤害延迟变色段」，
  红段 87px / 轨道 167px ≈ 0.52，而文本是 0.60 → **条的像素长度与 HP 百分比不是严格线性**
  （或 2620 含临时加成），单点无法反推。已在 D-226 记为待确认，需第二个血量点（例如掉到 30%）再拟合。

接线修复：`BarsConfig` 过去是 `BarsConfig()` 硬编码，**config 里配了也不生效**。
现在 `BarsConfig.from_dict()` + `VisionWorker(status_bars=...)` + `run_grind` 读 `cfg["status_bars"]`。
`grind.potions.enabled` 仍为 `false`（未擅自打开自动喝药）。

---

## 3. 双机边界（SKILL.md Step 1 / Step 8）

新增 `tools/scan_boundaries.py`（tokenize 精确抹掉注释/字符串，避免误报），并接进单测
`tests/test_boundary_scan.py`。当前结果 **8/8 通过**：

| 项 | 结论 |
| :--- | :--- |
| A 生产包零内存读取 | ✅ `src/`、`web/` 无 `ReadProcessMemory` / `PROCESS_VM_READ` / Toolhelp 快照（仅 `tools/beidou_mem_reader.py` 有，且未被生产包 import） |
| B 本地合成输入 | ✅ 仅出现在 `src/core/input_driver.py`、`src/gui/app.py`、`src/gui/system_tray.py`、`src/minigame/bridge.py`（本地模式适配器，共 25 处） |
| C 本地抓屏 | ✅ 仅 `src/vision/capture.py`（本地采集适配器） |
| D SHM | ✅ 无 `SharedMemory(create=True)` / `shm.unlink()`（本项目帧走 TCP，此条为将来预留） |
| E `cv2.setNumThreads(1)` | ✅ 本轮补在 `src/vision/capture.py`；`src/engine/grind_bot.py` 原有 |
| F 键鼠收尾 release | ✅ `run_grind.py` 的 `finally` 内含 `driver.release_all_keys` |
| G 双机短路本地驱动 | ✅ `capture_source=tcp → RemoteScreenCapture`、`input_sink=tcp → TcpHidSink`，两分支都在本地构造之前 |
| H 内存工具未被生产包 import | ✅ |

`tools/host_agent.py` 里的 BitBlt / SendInput 是**游戏机侧**代理（远程端），与「控制机零本机抓屏/合成输入」不冲突。

---

## 4. 本轮新增/修改文件

新增：
- `tools/diff_map_sources.py` — 缓存 vs 怀旧服逐字段比对（集合口径）
- `tools/verify_player_stack.py` — 模型/模板/屏蔽区干跑验证（`--frame` 可用实机帧）
- `tools/calibrate_status_bars.py` — 血蓝条 ROI 自动标定（含 `--selftest`）
- `tools/grab_frame.py` — 抓一张客户区静帧（QA，tools 内）
- `tools/scan_boundaries.py` — 双机边界静态扫描
- `tests/test_boundary_scan.py` — 把扫描接入 unittest

修改：
- `assets/maps_offline.json` — 5 张图全部改为怀旧服口径
- `assets/templates/player_nametag.png` — 换成实机铭牌（旧档留 `.bak.20261206_cb8888`）
- `src/vision/player_locator.py` — 文字掩码支持「亮底暗字」
- `src/vision/status_bars.py` — 新增 `BarsConfig.from_dict`
- `src/engine/grind_bot.py` / `tools/run_grind.py` — `status_bars` 走配置
- `src/vision/capture.py` — 入口 `cv2.setNumThreads(1)`
- `config.json` — `player_profiles.default.player_hat_to_feet: 62 → 38`；新增 `status_bars`
