# ENVIRONMENT.md — 运行环境与依赖基线（P0 交付物）

> 建立日期：2026-11-27 ｜ 探测人：AI 员工（lead）｜ 来源：本机实测命令输出，非文档引用
> 用途：任何"在我机器上跑不起来"的问题，先对照本文件。所有实测项都带命令，可复现。

---

## 1. 本机硬件与系统（实测）

| 项 | 值 | 备注 |
| :--- | :--- | :--- |
| OS | Windows 11 家庭版 中文版，10.0.26200 | `Win32_OperatingSystem` |
| CPU | AMD Ryzen 7 6800H（8C/16T） | `Win32_Processor` |
| 内存 | 15.2 GB | 双通道核显共享，实际可用约 13~14 GB |
| 独显 | **无 NVIDIA 设备**，`nvidia-smi` 不存在 | GPU 路线在本机不可用 |
| 显卡 | AMD Radeon(TM) Graphics（核显，AdapterRAM 512MB 为上报值，实际共享内存） | 支持 OpenCL/DirectML，不支持 CUDA |
| 虚拟显示 | Todesk Virtual Display、GameViewer Virtual Display | 远程/串流会额外增加显示器，抓屏时注意选对 `DISPLAY` |
| 物理显示器 | 单屏 1920×1200（`\\.\DISPLAY1`，primary） | 游戏以 **1366×768 窗口**运行，窗口模式下不受此限 |
| 磁盘 | 未取到（`Get-PSDrive C,E` 因 E 不存在整体报错）| 工作区在 C 盘，**待确认**剩余空间 |

**结论**：本机只能跑 **CPU 推理**；GPU 训练/推理放到有 NVIDIA 的机器上（与用户确认一致）。

---

## 2. Python 环境（实测）

| 项 | 值 |
| :--- | :--- |
| 解释器 | `C:\Users\56993\AppData\Local\Programs\Python\Python312\python.exe` |
| 版本 | Python 3.12.10 |
| PATH 状态 | **`python` 未进 PATH**（PATH 里只有 WindowsApps 的占位 stub，跑会失败）。所有命令必须用绝对路径或先建 venv |
| 包管理器 | pip 25.0.1；已装 `uv`（`C:\Users\56993\AppData\Roaming\uv\`） |
| 虚拟环境 | ✅ 已建立：`C:\Users\56993\Desktop\LXX\焚绝_0921\.venv`（3.12.10 / pip 25.0.1） |

### 2.1 依赖现状（`pip list` + `importlib.util.find_spec` 实测）

| 包 | 状态 | 参考代码是否必需 |
| :--- | :--- | :--- |
| numpy 2.5.4 | ✅ 已装 | 必需 |
| opencv-python 5.0.0.93 | ✅ 已装 | 必需 |
| pycryptodome 3.17 | ✅ 已装 | WZ 解析必需（参考要求 ==3.23.0，当前 3.17 偏旧，**待验证**） |
| mss 10.2.0 | ✅ 已装 | 可选（自研抓屏备用） |
| psutil | ❌ 缺 | 必需（内存监控/FPS 统计） |
| pywin32 (win32api) | ❌ 缺 | 必需（窗口/托盘/DPAPI） |
| requests | ❌ 缺 | 必需（资产下载） |
| Pillow (PIL) | ❌ 缺 | 必需（Tk 预览、图元处理） |
| rapidocr-onnxruntime | ❌ 缺 | 必需（地图名/血蓝药 OCR） |
| onnxruntime | ❌ 缺 | OCR 依赖 |
| windows-capture (WGC) | ❌ 缺 | 可选（缺失时参考代码回退 GDI） |
| torch | ❌ 缺 | YOLO 必需（CPU 版） |
| tqdm | ❌ 缺 | 轻量进度条 |
| ultralytics | ❌ 缺 | YOLO 训练/推理封装 |

### 2.2 参考源码完整性验证（实测，已验证）

```
python -m compileall -q _unpacked\no_minimap _unpacked\edge
→ exit 0
```
- 112 个 `.py`，共 **59,822 行**，全部通过语法编译（无语法错误、无编码损坏）。
- 结论：解包出的源码包**结构完整可用**，后续报错只会来自缺依赖或路径，不会是文件损坏。

### 2.3 venv 实装结果（2026-11-27 实测）

已装并验证可导入（`.venv\Scripts\python.exe`）：

| 包 | 版本 | 说明 |
| :--- | :--- | :--- |
| numpy | 2.5.5 | |
| opencv-python | **5.1.0** | 见下方 API 冒烟 |
| Pillow | 13.0.0 | |
| onnxruntime | 1.32.0 | |
| rapidocr-onnxruntime | ✅ | OCR 可用 |
| pywin32 / psutil / requests / pycryptodome / windows-capture / tqdm | ✅ | |

**OpenCV 5.1 API 冒烟（实测通过）**：
```
cv2.matchTemplate(frame, tpl, cv2.TM_CCORR_NORMED, mask=mask) → OK, score 1.0
cv2.findContours(...) → 返回 2 元组 OK
cv2.connectedComponentsWithStats → OK
```
→ 风险 R-02（5.x 不兼容 4.x API）**已排除**，不必回退 4.10。

**参考模块导入冒烟（14/14 通过）**：
`src.vision.tracker`、`world_filter`、`main_view_detector`、`multi_scale_monster_backend`、`wz_map_reader`、`ladder_aligner`、`src.engine.platform_graph`、`motion_controller`、`combat_fsm`、`platform_patrol_fsm`、`attack_skills`、`src.core.input_driver`、`src.vision.capture`、`map_resolver` 全部 import 成功（**没有 torch 也能跑**，torch 仅 GPU 分支需要）。

### 2.4 本地 WZ → 拓扑图 端到端冒烟（实测）

用本机客户端 `Data/Map` 直接建图，**不依赖游戏运行**：

| 地图 | 平台 | 梯绳 | 动作边 | 传送点 | 读取 | 构图 | A\* 抽样 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 101000000 | 87 | 37 | 513 | 55 | 98 ms | 308 ms | 1→87 共 10 段（含 PORTAL / DOWN_JUMP / JUMP_UP） |
| 103000805 | 9 | 6 | 42 | 2 | 10 ms | 4 ms | 1→9 共 5 段（含 JUMP_CLIMB_LADDER_UP） |
| 100000000 | 51 | 2 | 313 | 34 | 36 ms | 44 ms | 1→51 无路径（该图两平台不连通，属正常） |

可读地图总数 **5363** 张（`list_map_ids()`），说明 `WzMapReader` 与本地 WZ 格式完全兼容。脚本：`_probe/probe_topology.py`，输出：`_probe/topology_check.txt`。

---

## 3. 游戏客户端约束

| 项 | 值 | 来源 |
| :--- | :--- | :--- |
| 客户端目录 | `C:\Users\56993\Desktop\LXX\BeiDou-Client` | 用户确认 |
| 客户端身份 | 北斗（BeiDou）汉化版，**GMS v83 系（Ezorsia 基线）** | 详见 [CLIENT.md](CLIENT.md) |
| 运行形态 | **冒险岛单机版**（离线模拟器 + 客户端，不连官方服） | 用户确认 |
| 版本号 | 与**冒险岛怀旧服国服**一致 → 实测判定 **v83 系**（非 079） | [CLIENT.md](CLIENT.md) §1.2 |
| 窗口分辨率 | **1366 × 768**（用户口述）；`config.ini` 当前为 1280×720 → **以运行时客户区实测为准** | 用户确认 + 实测冲突 |
| 职业 | **冰雷法师** = 三转 `221` / 四转 `222`（212 是火毒，已纠正） | [CLIENT.md](CLIENT.md) §3 |
| 输入模式 | 后台 `PostMessage` 优先，前台 `SendInput` 兜底 | 参考 `05` §7 |

### 3.1 版本号：已由本地实测判定为 v83 系

- 最初公开信息冲突（[国服怀旧服基底 079](https://m.18183.com/gonglue/202607/c4bqg451.html) vs [V083 复刻 2009](https://m.toutiao.com/article/7656785329915281963/)），无法凭网络定案。
- **实测结论**：本机 `BeiDou-Client` 的 WZ region 探测返回 `GMS`，`Data/` 为 v83 提取结构，Skill img 覆盖到 232 四转，Mob 2057 / Map 5363 可读 → 判定 **GMS v83 系（Ezorsia 底板）**。详见 [CLIENT.md](CLIENT.md) §1。
- 仍需注意：**技能名与数值被私服改造过**（如 2121001 叫"创世之破"、2121007 叫"天降落星"、mpCon 3500），所以**不能拿官方 v83 资料当数值依据**，一切从本地 WZ 读。

### 3.2 1366×768 带来的既有红利（重要）

参考包 `config.json` 里的识别屏蔽区是：
```json
{"x": 0, "y": 697, "w": 1366, "h": 71, "monster": true, "player": true}
```
`1366 × 768` 的底部 71px 正好是快捷键/技能栏 —— 说明**参考包本身就是按 1366×768 调的**，其坐标类参数（小地图搜索区 40%×35%、攻击盒像素值、名字牌模板尺寸）大概率可直接沿用，**不需要 1.41× 的缩放换算**（1.41≈1920/1366，是给 1080p 客户端用的）。这一条要作为 P1 的首个验证点。

---

## 4. 与识别路线相关的硬约束（本机 CPU-only）

| 指标 | 现状 | 影响 |
| :--- | :--- | :--- |
| 无 CUDA | 核显 AMD | 参考的 `cuda_template_peaks` / `cuda_hp_bar_detector` / XFeat-CUDA 在本机**不可用**，全部走 CPU 分支 |
| YOLO CPU 推理预算 | yolov8n@640 在 6800H 上约 **25~45ms/帧**（8 线程，估算值，**待实测**） | 无法达到 60FPS 逐帧推理 |
| 应对策略（已定，见 `DECISIONS.md` D-016） | ① 推理降频（每 K 帧 1 次，K=3~5）+ 参考的 LK 光流外推补帧；② 推理输入裁 ROI（排除 y≥697 UI 区、左上小地图区）；③ 模型选 n 级、输入 416/320 | 保证 60FPS 感知 + 10~20Hz 真实检测 |
| 训练位置 | 有显卡的机器 | 训练与本机开发解耦，交付物是 `.pt` + 推理封装，本机只做 CPU 推理 |

---

## 5. 依赖安装记录（已于 2026-11-27 执行完毕）

```powershell
$py = 'C:\Users\56993\AppData\Local\Programs\Python\Python312\python.exe'
& $py -m venv C:\Users\56993\Desktop\LXX\焚绝_0921\.venv
& C:\Users\56993\Desktop\LXX\焚绝_0921\.venv\Scripts\python.exe -m pip install -U pip
& C:\Users\56993\Desktop\LXX\焚绝_0921\.venv\Scripts\python.exe -m pip install `
    "numpy>=2.0" "opencv-python>=4.10" psutil pywin32 requests Pillow `
    rapidocr-onnxruntime onnxruntime tqdm windows-capture pycryptodome
& C:\Users\56993\Desktop\LXX\焚绝_0921\.venv\Scripts\python.exe -m pip install `
    torch --index-url https://download.pytorch.org/whl/cpu
```
结果：核心依赖全部就绪（§2.3）；`torch` CPU 版单独安装（装完前不影响 P1 基线，参考 CPU 路径不需要 torch）。

---

## 6. 风险清单

| 编号 | 风险 | 触发条件 | 应对 |
| :--- | :--- | :--- | :--- |
| R-01 | 版本号错配（079 vs 083） | MobID/技能判定框对不上 | 先按 §3.1 确认；所有 ID 只从本地 WZ 读，不硬编码 |
| R-02 | opencv 5.x API 与参考代码不兼容 | `matchTemplate` 带 mask、`findContours` 返回值 | 先跑冒烟，失败即锁 4.10 |
| R-03 | 无 CUDA 导致参考 GPU 分支导入报错 | `torch` 未装时 `HAS_CUDA` 分支 | 参考代码有 CPU 回退，禁止为跑通而装 CUDA 版 torch |
| R-04 | 虚拟显示器抢抓屏 | 远程桌面/串流开启 | 抓屏按窗口 HWND（`PrintWindow`/BitBlt），不按全屏坐标 |
| R-05 | `python` 不在 PATH | 任何脚本双击运行失败 | 统一用 `.venv\Scripts\python.exe` 绝对路径 + 提供 `启动.cmd` |

---

## 7. 复现命令（本文件所有实测项）

```powershell
(Get-CimInstance Win32_OperatingSystem).Caption
(Get-CimInstance Win32_Processor).Name
Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM
Get-Command nvidia-smi -ErrorAction SilentlyContinue
Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Screen]::AllScreens
& 'C:\Users\56993\AppData\Local\Programs\Python\Python312\python.exe' -V
& 'C:\Users\56993\AppData\Local\Programs\Python\Python312\python.exe' -m pip list
& 'C:\Users\56993\AppData\Local\Programs\Python\Python312\python.exe' -m compileall -q _unpacked\no_minimap _unpacked\edge
```
