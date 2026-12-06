# 迁移说明 · 冒险岛 v83 视觉挂机脚本（焚绝_0921）

> 生成时间：2026-12-06 09:01
> 旧机器：`ynn` / Windows 11 (10.0.26200) / Python 3.12.10
> 用途：把项目整体搬到新电脑继续开发；旧电脑之后只作纯游戏主机。

---

## 0. 一分钟上手（新电脑）

```powershell
# 1) 装 Python 3.12（勾选 Add to PATH），把本目录拷到例如 D:\maple
cd D:\maple

# 2) 建虚拟环境 + 装依赖（先看 requirements_snapshot.txt 顶部核心版本）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -U pip
.venv\Scripts\python.exe -m pip install -r requirements_snapshot.txt

# 3) 按显卡二选一（三者互斥，千万别混装）
#    有 N 卡且装好 CUDA/cuDNN：
.venv\Scripts\pip install onnxruntime-gpu
#    只有 Win 独显/核显（DirectML）：
.venv\Scripts\pip install onnxruntime-directml
#    纯 CPU（默认，本包已含 onnxruntime 1.32.0）：
#    什么都不用做

# 4) 清掉旧机器残留（重要）
#    config.json 里 window_hwnd 已在本迁移包内置 0，若你手改过请再确认一次
notepad config.json    # 检查 window_title / window_process / client_root / retro_client_root

# 5) 干跑验证（不发按键，最安全）
.venv\Scripts\python.exe tools\run_grind.py --seconds 20 --dry-run --preview

# 6) 实跑（必须管理员权限，Interception 需要内核级注入）
#    右键「终端/命令行」→ 以管理员身份运行
.venv\Scripts\python.exe tools\run_grind.py --seconds 0
```

---

## 1. 项目当前进度（截至 C-269 / D-217）

- **视觉链路**：YOLO（`models/211040000/best.onnx`，类别 `{0:野狼, 1:白狼}`，mAP50 0.8037）
  + 小地图黄点定位 + 模板/融合/纯 YOLO 三种人物识别模式，`VisionWorker` 与控制线程彻底解耦（40Hz 控制环）。
- **战斗**：单攻 / 群攻 / 弓手近战推怪**三独立攻击盒**；`skills.mode ∈ coexist/single_only/aoe_only`；
  重叠区按怪数决定群攻/单攻，群攻外但单攻内直接单攻；冰雷**远距瞬移逼近**（防坠落预判 + 0.39s settle）。
- **寻路**：`PathFSM`（IDLE→PLAN→WALK→CLIMB→JUMP→VERIFY）+ `PlatformGraph` 拓扑 + 绳索闭环扫视。
- **控制面**：Web（`web/server.py` + 静态页，只读控制面）+ tkinter 桌面控制台（`tools/grind_ui.py`），
  两端配置读写同一份 `config.json`。
- **测试**：`python -m unittest discover -s tests -v` → **Ran 57 suites / OK**（每套内部几十项断言）。
- **文档**：`STATUS.md`（进度流水）、`DECISIONS.md`（D-001~D-217 决策记录）、`HANDOFF.md`、`PROJECT.md`、
  `参考/00~05` 模块设计文档、`参考/SKILL.md`（架构与安全约束）。

### 已定位、待在新机器复测的问题

| # | 问题 | 现状 |
| :- | :--- | :--- |
| 1 | **启动秒退**（`VisionWorker` 里 `_tpl` 未定义 → `NameError`） | **C-269 已修**，干跑 10s 退出码 0 / 零 error |
| 2 | 全局 **F9 热键启动**（游戏窗口在前台也能触发） | 已实现（只读 `GetAsyncKeyState(0x78)`，20Hz 边沿检测），**待实机验证** |
| 3 | 无效 `--hwnd` 回退 | 已实现：`select_window` 返回 False → 提示 + 回退查找 + 清 `config.window_hwnd` |
| 4 | `--input-mode` 漏传（`build_run_args`） | 已修，`foreground`/`background` 能正确传给 `run_grind.py` |
| 5 | 快速退出诊断 | 已实现：非 0 退出（尤其 5s 内）→ error 日志带「退出码｜原因｜最后一条」 |
| 6 | 药水自动喝（`grind.potions`） | **挂起**：测试端与实际端血/蓝条 UI 几何不同，读数恒为伪值；需在新机器重新标定 ROI |
| 7 | 冰雷瞬移实机效果 | 逻辑+单测通过，**待实机看 `[teleport]` 日志比例** |

---

## 2. 新电脑必须改的配置项

`config.json` 里这几项来自旧机器，迁移包里已把 `window_hwnd` 置 0，其余请按新环境改：

| 键 | 旧值 | 说明 |
| :--- | :--- | :--- |
| `window_hwnd` | `0`（已清零） | 关掉客户端再开、或换机后句柄必变；0 = 按标题/进程自动查找 |
| `window_title` | `北斗` | 新客户端标题不同则改，网页「游戏窗口」卡片可改 |
| `window_process` | `Maplestory.exe` | 同上，进程名 |
| `client_root` | `C:\Users\56993\Desktop\LXX\BeiDou_Shapes_v4_Release\BeiDou-Client` | 客户端根目录（读 WZ 地图用），新机器路径不同则改 |
| `retro_client_root` | `D:/Program Files/MXD` | 怀旧端根目录 |
| `compute_device` | `auto` | 装好 onnxruntime-gpu/-directml 后启动日志会显示实际 provider |

> 客户端 `WZ` 路径对不上会导致 `[地图数据] 来源=WZ img ...` 失败 → 地图/拓扑加载不出来。

---

## 3. 包里有什么（393 个文件 / 88.0 MB）

```
maple_migration_bundle/
├─ MIGRATION_NOTES.md          ← 本文件
├─ MIGRATION_SCAN.txt          ← 路径/句柄残留体检（5 条待确认）
├─ environment_snapshot.txt    ← Python/显卡/CUDA/核心库版本
├─ requirements_snapshot.txt   ← pip freeze 全量 + 核心库版本标注
├─ FILE_MANIFEST.txt           ← 每个文件大小 + sha1 前 12 位（校验用）
├─ config.json                 ← 运行配置（window_hwnd 已清零）
├─ SKILL.md / AGENTS.md        ← 架构与协作规范
├─ PROJECT.md / STATUS.md / DECISIONS.md / HANDOFF.md
├─ src/        84 个  ← 全部源码（engine / vision / core / minimap…）
├─ tools/      91 个  ← 启动器、控制台、标定与数据集工具
├─ tests/      47 个  ← 全量单元测试（unittest 可直接跑）
├─ web/         5 个  ← 网页控制台（server + 静态页）
├─ assets/     41 个  ← 地图数据、模板（player_nametag/hat_left/hat_right）、标定文件
├─ models/     10 个  ← 5 套 YOLO 权重 best.onnx（101040001/104040000/105040304/211040000/player）
├─ drivers/    20 个  ← Interception 驱动与 DLL
├─ prototype/  36 个  ← 早期原型脚本（参考用）
├─ wz_python_tool/ 17 个 ← WZ 解析工具
├─ 参考/       12 个  ← 00~05 模块设计文档 + SKILL.md + 参考数据库
└─ pipeline/    1 个
```

### 故意没进包（需要时再单独拷）

| 排除项 | 原因 |
| :--- | :--- |
| `.venv/` | 新机器重建（见第 0 节），拷过去反而会因为路径写死而坏掉 |
| `__pycache__/` `.pytest_cache/` | 编译缓存 |
| `.git/` | 体积大；需要提交历史就 `git clone https://github.com/xiaoxinlxx/maple` 再覆盖文件 |
| `logs/` | **621 MB** 运行日志/录像/截图；需要复盘时按文件名单独拷 |
| `.secrets/` | **含 GitHub token，属凭据，绝不能进 U 盘** |
| `_probe/` `_unpacked/` | 调试截图与解包临时目录（约 80 MB，可由脚本重新生成） |
| `datasets/` | 原始训练视频（23 MB），只在重训模型时需要 |
| `.claude/` `.dsh/` `.idea/` `.vscode/` | 工具配置 |

---

## 4. 验证清单（新电脑按顺序打勾）

- [ ] `python -V` 是 3.12.x
- [ ] `.venv\Scripts\python.exe -m pytest --version`（或 `-m unittest discover -s tests -v`）
      → 全部通过（当前基线 **57 suites OK**）
- [ ] `node --check web/static/app.js` → exit 0（旧机没装 Node，此项一直没跑过，新机装上后必须补）
- [ ] 干跑：`tools\run_grind.py --seconds 20 --dry-run --preview` → 日志出现
      `[窗口] hwnd=… 客户区=1366x768`、`[检测] … provider=…`、`[结束] 视觉帧=…`，退出码 0
- [ ] 网页控制台：双击 `启动网页控制台.cmd` → 「开始运行」（先勾试运行）→ 预览有画面
- [ ] 桌面控制台：双击 `启动控制台.cmd` → 各卡片配置能保存、重启后不跳回旧值
- [ ] 真跑（管理员）：`--seconds 0`，观察 `[skill]` / `[teleport]` / `[fence]` 日志是否合理
- [ ] 全局 F9：游戏窗口在前台时按 F9 → 网页日志出现 `[热键] 检测到全局 F9 → 启动打怪主程序`

---

## 5. 回滚/对照

- 源工程仍在旧电脑 `C:\Users\56993\Desktop\LXX\焚绝_0921`（本次迁移**未修改、未删除**任何原文件）。
- 本次唯一新增文件是 `tools/build_migration_bundle.py`（生成本包的脚本，可重复执行）。
- 旧电脑清理请在**新电脑验证跑通之后**再做；建议顺序：
  1. 新机全部验证项打勾 → 2. 再把旧机 `logs/`、`.venv/`、`_probe/`、`_unpacked/`、`datasets/` 删除
  → 3. 最后决定是否保留 `.git/` 与源码（纯游戏主机可只留客户端）。
