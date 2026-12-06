# HANDOFF.md — 交接书

> 最近更新：2026-12-06（迁移到新机后） ｜ 交接状态：本机环境已落地、双机链路已回环验证、单测 246 全绿（skip 7）+ 双机边界门禁 8/8；真机验收要等游戏机接上（最新 C-282 / D-231）
>
> **C-282 / D-231 速览（性能自检：四个缺口补齐）**：
> ① **怪物帧间补帧**：`src/vision/motion_fill.py`（纯函数）—— YOLO 间隔帧小 ROI 模板匹配逐框求位移，
> 命中分 ≥0.55 才更新（宁旧勿错），位移中位数=相机位移；实测 12 框 0.73ms/帧，异常退回旧框。
> ② **独立视觉朝向**：HeroLocator 帽子判向（~1s 节流）→ Snapshot.visual_facing；控制层连续 3 个采样周期
> 不符才翻转（挥刀遮挡不单帧采信，CAST_LOCK 内不翻）—— 防击退背身空打。
> ③ **override 冻结**（最严重）：小游戏接管期间控制循环照常跑、和网页小游戏抢键盘 → 接管沿松键+冻结，
> 恢复沿 `_reset_transient` 全量清残留（hold-attack/技能种类/施法锁/瞬移 settle）。
> ④ **pause/resume 对称化**：控制台与 F10 两条路径统一，暂停沿+恢复沿都 `_reset_transient`。
> 小地图/寻路/双机边界排查均达标未动。
>
> **C-281 / D-230 速览（coexist 单群共存：统一技能选择器）**：
> ① 决策全部收拢到 `src/engine/skill_select.py` **纯逻辑选择器**（无 I/O/time/cv2，源码断言封禁）：
> 群攻可用且活怪 >= `aoe_min_targets`（默认 2，只能调高）→ **必放群攻**；非 two_way 时"转身即可覆盖"也算数；
> CAST_LOCK 内不改向 → `defer`（锁结束立刻切，defer 期间 hold 继续长按不掉键）；冷却/不足 → 单体。
> ② 修掉三个真缺陷：主决策自写判定（转身侧怪永不触发群攻）、C-244 空窗宽限在 hold 期间直接 return
> （群攻条件从未被评估）、`_maybe_aoe_attack` 老入口不滤死怪/屏蔽区 —— 三处都有源码断言防回退。
> ③ 口径统一：死亡动画（dying 后缀 / `death_class_ids` / dying 标记）与 `monster=True` 屏蔽区不计入；
> `dbg` 暴露 `skill_kind/aoe_hits/single_hits/aoe_threshold` 供核对。
> ④ `config.skills` 增 `aoe_min_targets=2`；`single.min_targets` 2→1（否则只剩 1 只怪时两边都不出手）。
> ⑤ `test_c262` 的 `decide()` 改为调用真实选择器（旧版手抄判定逻辑，测试全绿但主线有 bug 的根源）。
>
> **C-280 / D-229 速览（网页实时标注帧 + 喝药保护 + 经验三指标）**：
> ① **三条旁路全部走"文件级只读状态交换"**，不共享内存：`logs/live_telemetry.json`（机器人 5Hz）、
> `logs/live_preview.lease`（网页每次 `/api/frame` 续租，TTL 2.5s）、`logs/live_preview.jpg`（机器人，
> **仅租约有效且未 override** 才生成）。全部原子写（`.tmp` + `os.replace`）、只存仓库相对路径、
> 读侧坏文件/过期一律当"没有遥测"，**绝不抛异常**。
> ② **门控顺序是硬约束**：主循环先 `_lease.due()` 再 `_encode_preview_jpeg()`，没人看网页时零绘制零编码；
> `test_preview_is_lease_gated_before_encoding` 用源码行号锁死，谁调换顺序立刻红。
> ③ **标注帧复用 `draw_debug()`**（与桌面 `--preview` 同源）：攻击盒 / 后手盒 / 怪物框 / `fence_lo|fence_hi` /
> 屏蔽区 / 锚点；实测 1366×768→1024×576、**77 KB / 13.4 ms**。`/api/frame` 优先转发它（`X-Live-Preview: 1`），
> 遥测或 JPEG 过期自动回落服务器抓屏（主程序没跑时行为与以前完全一样）。
> ④ **喝药不再是"读数即按"**：`src/engine/potion_guard.py` 10Hz 纯逻辑层，四道闸
> （override / dead / 快照过期 / 通道异常），通道连续 5 次异常悬挂、连续 3 次正常恢复；
> `config.grind.potions` **已启用**（`hp_threshold=0.6` / `mp_threshold=0.35` / `cooldown_sec=0.6`）。
> ⑤ **经验三指标**：`total_gain` / `avg_exp_per_hour` / `realtime_exp_per_hour`（窗口 300s，**只留窗口内样本**）。
> OCR 走 `src/engine/status_ocr.py`（1Hz daemon、帧龄 >0.5s 跳过、只认 EXP 行、`setNumThreads(1)`、
> 整图兜底 `full_ocr_fallback_sec=30`），失败不编造 0（`ok=false + reason`）。
> ⑥ 真机截图实测：EXP `1101614[25.30%]`、HP 52.8% / MP 75.2%（对照 UI 文本误差 ≤0.2%）、
> OCR ROI `(460,726,520,42)`。`tests/test_c280_{live_telemetry,potions_guard,exp_window}.py` 共 **55 项**；
> 全量 **Ran 184 / OK（55.3s，skip 7）**、`node --check` exit 0、`scan_boundaries` 8/8。
> ⑦ 顺带修 `tools/test_bounds_fence_sim.py` 的假红：长平台巡逻用例靠真实墙钟推 40 次，满载时全落在同一毫秒、
> 反应延迟永远没到 → `events=[]`；改假时钟每次 +0.6s。
>
> **C-279 / D-228 速览（人物模型只认角色目录）**：
> ① `models/player/`（旧 8maps 权重，本端实机帧零检出）**已按要求删除**，`models/` 下只剩 4 张地图的怪物模型；
> 墓碑（大小 / mtime / md5 / 训练来源）见 `logs/model_migration_20261206.md`，**不可恢复**，要对比实验只能重训。
> ② 人物模型今后只放 `assets/players/<角色名>/best.onnx`；`config.player_model_path` **置空**（= 不再有全局兜底，
> 角色没模型就走铭牌），`player_infer_imgsz` 416→**640**（新 ONNX 是静态 640，416 每帧都被钳回，留着误导）。
> ③ `tools/verify_player_stack.py` 改为调 `resolve_profile()`（原来自己拼 `player_model_path or models/player/...`，
> 自检一套运行一套）；角色无模型时打印提示跳过 YOLO 检查，不算失败。
> ④ **新模型实测可用**：`assets/players/龙港守法市民/best.onnx`（`nc=1 names={0:player}`，输入 `[1,3,640,640]`）
> 在合成帧上 `detect_split()` **players=1**、DML 11.6/14.0ms；旧模型在同一脚本上只"跑得通、不给出框"。
> 剩实机帧验收（conf≥0.5、锚点偏差≤15px，N-27 收尾）。
> ⑤ `tests/test_c279_model_source.py` 7 项锁死：旧目录不存在、config 非空即须真实存在、留空仍走角色目录、
> 四个运行时源码无 `models/player/best.onnx` 兜底、自检必须用 `resolve_profile`。全量单测 **Ran 129 / OK**。
>
> **C-278 / D-227 速览（多角色目录 + 分图地图缓存 + 野外图批量提取）**：
> ① **角色按目录走**：`assets/players/<角色名>/`（`player_nametag.png` 必需，`hat_*.png` 建议，
> `best.onnx` / `profile.json` 可选）。网页「玩家角色预设」下拉 = `config.player_profiles` ∪ 目录扫描，
> **只认带铭牌模板的目录**；切换时把相对路径 `template_dir` / `model` / `job` / `hat_to_feet` 补缺写回 config。
> ② **修了一个真 bug**：`--player-profile` 原来在 `DualDetector` 之后才解析 → 换角色只换模板、模型永远用
> `config.player_model_path`。现提前到检测器之前，角色目录的 `best.onnx` 优先（无则回退 config）。
> 命令：`python tools/run_grind.py --list-profiles`（看有哪些角色、各自模板与模型）。
> ③ **地图缓存一图一文件**：`assets/maps/<id>.json` 优先、`maps_offline.json` 兜底，分图损坏静默回退。
> 批量提取默认 `--split`；分图目录 40~60MB **不入库**（`.gitignore` + `sync_github.SKIP_DIRS`）。
> ④ **野外图过滤**：`--field-only` 要求 footholds + 小地图 + 刷怪。有 mobs 明细的源严格 `mobs>0`；
> **怀旧服 WZJS 只给 `life` 条目数**（值区未解码，D-227），所以城镇也会命中——这是已知限制，不是 bug。
> ⑤ 顺带修 `UnityMapReader` 对补零资源名（`001000000`）取不到的问题（`_alias_padded`），
> 否则首批 40 张里 26 张报「地图不存在」。
>
> **C-277 / D-226 速览（资源接入对齐：地图口径 / 铭牌模板 / 血蓝条 ROI / 双机边界门禁）**：
> ① **地图**：`assets/maps_offline.json` 5 张图**全部改怀旧服口径**（`_source=retro_unity`），
> `python tools/diff_map_sources.py --all-cached` → **5/5 一致**。改缓存后**必须**跑这个工具复核；
> `map_prefer_unity` 故意保持 `false`（缓存已同口径，`true` 会让每进程多付 ~11s 读 640MB bundle），
> `run_grind` 对「来源不是 retro_unity」会打警告并给重导命令。
> ② **铭牌**：旧 `player_nametag.png` 对本端 **永久零命中**（全帧最佳 NCC 0.346 < 阈值 0.55）——
> 实机是「白底圆角框 + 深色字」，与旧端「白字 + 暗绿底」是两套 UI；已从实机帧重裁 70×16，
> 3 帧 `score=1.000 / anchor=(810,449)`。**模板与角色名强相关，改名/换号必须重裁。**
> ③ **血蓝条**：`status_bars` 首次真正生效（此前 `VisionWorker` 用硬编码默认值，config 里那项被忽略）；
> 新增 `BarsConfig.from_dict()`，实机标定 `hp_rect=(465,747,167,16)` / `mp_rect=(633,747,167,16)`，
> MP 误差 -0.19→**-0.018**；HP 仍 **-0.079**（像素长度与百分比不严格线性）→ `grind.potions.enabled` 保持 false。
> ④ **双机边界门禁**：`python tools/scan_boundaries.py` → 8/8（零本地 Win32 合成输入 / 零本地抓屏 /
> 零 `ReadProcessMemory` / SHM `create=False` / `cv2.setNumThreads(1)` / HID `try-finally release_all`）；
> `tests/test_boundary_scan.py` 防回退。**任何改动 runtime 代码后都要重跑这条。**
> ⑤ **模型零检出 → 已换新模型（C-279）**：旧 `models/player/best.onnx` 实机帧零检出（conf 0.05 全档、裁剪放大 3x、
> 直喂 ONNX 都是 0），已删除；新权重落 `assets/players/龙港守法市民/best.onnx`，合成帧能给出 players=1，
> 实机帧验收仍欠（N-27 收尾）。
>
> **C-276 / D-225 速览（WZJS 解码 → 怀旧服成为新地图唯一来源）**：
> `src/vision/unity_map_reader.py` 已能直读 `D:\MXD\冒险岛online` 的 Addressables bundle——
> `list_map_ids()` = **1750 张**，`load_map(..., with_canvas=True)` 出 foothold/ladderRope/portal/miniMap(canvas)。
> **验证**：`211040000` 与测试客户端 img 逐条一致（170/11/7），小地图 209×91 与 D-222 表吻合。
> **新增地图就用这条**：`python tools/extract_retro_maps.py --source unity --map-id <ID>`
> （`config.unity_client_root = D:/MXD/冒险岛online`；给 `D:/MXD` 会自动下钻并打印 `[定位]`）。
> `run_grind` 在「离线缓存缺该图」时会自动走怀旧服（日志 `来源=怀旧服WZJS`）；`config.map_prefer_unity=true` 可无条件以怀旧服为准。
> 已知偏差：`104040000` 两端是同一张图的不同版本（几何一致、portal 被改过），要用怀旧服口径须显式 `--overwrite` 重导。
>
> **C-273 / C-274 速览（双客户端 + 补图）**：`config.client_root` = 测试客户端 `…\BeiDou-Client`（散装 img），
> `config.retro_client_root` = `D:\MXD`（→ `D:\MXD\mxd`，V229 打包 wz，**BMS** 字符串密钥，新增 `PackMapReader` 可读；
> 该目录已被所有者清理，仅剩 `Launcher3Configs`）。真正挂机的**怀旧服是 `D:\MXD\冒险岛online\mxdclassic`（Unity）**，
> 地图为 `WZJS` 二进制、小地图为 PNG，**已解码（D-225）**。
> `assets/maps_offline.json` 已补 211040000（测试客户端：170 foothold / canvas 203×95）与
> 101000000（1203 / 179×322）。
>
> **C-272 速览（新机迁移 + 双机链路）**：本目录是 2026-12-06 从旧机拷来的迁移包（见 `_bundle_meta.json`），
> `.venv` / `logs/` / `.secrets` 都是新机上重建的。**开工前先读 `STATUS.md` §6「本机环境基线」**——
> 那里写了三份客户端的区别、真实性能（DirectML 11.2ms vs CPU 35.6ms）与地图版本差异证据。
> 双机：游戏机只放 **`tools/host_agent.py` 一个文件**（`--token/--title/--inject`），控制机用
> `run_grind.py --capture-source tcp --input-sink tcp --net-host <IP> --net-token <口令>`；
> 本机回环已跑通（视觉帧 471 / 退出码 0）。**待确认**：挂机实际开 `Maplestory_Classic.exe` 还是 `BeiDou.exe`、
> 游戏机是否仍装 Interception、双机最终走网线还是采集卡。
>
> **C-196 速览（player 模型接入；C-279 起权重位置改到角色目录）**：`models/player/{best.onnx,model_meta.json}` 曾入库并接入主链路——
> `run_grind.py` 自动加载（`config.player_model_path`），怪物/player 两 ONNX 由 `DualDetector` 错帧轮值
> （全部 session `allow_spinning=0`），fusion 顺序 = 窗口→YOLO 引导→全图重建（节流 1s）→bbox 兜底。
> 真机 120s：31.3FPS、anchor 4~9ms、定位失败 0、0 围栏；铭牌仍是主锚点源，YOLO 只在遮挡时接管。
> 模型换版：改 `player_model_path` 即可；实机视频 `evaluate_video` 闭环仍欠（等视频）。
**C-209 速览（斜坡/窄台/扫绳四类方向性缺陷）**：`climb_fsm` 扫绳反向判据改为**同号才反转**
（旧代码 `-75→+164` 会朝反方向跑）；起跳前修正加三道护栏（`VIS_TRUST_PX 80→45`、世界已对齐时
时长上限 `180→80ms`、方向需留 ≥8px 台内空间且按空间压时长）；`path_fsm` 侧 `WALK_OFF_SEC 0.18→0.35`、
新增 `_walk_ramp_sibling`（高差 ≤40px 视为同一走位域）、`_clamp_takeoff` 窄台至少内缩 10px、
`JUMP_SETTLE 0.16→0.22`；`platform_resolve` 加 `to_id` 优先 + 斜坡滞回 45px。
离线 `tools/test_c209_fixes.py` 19 项 + 4 套回归全绿；真机 240s：180ms 修正 **0 次**、变号后反向 **0 次**、
`WALK 偏离` 3 次/240s。**遗留**：`#5→#19` 末段绳仍抓不住（抓取质量问题，非方向问题）。
**C-198 速览（寻路 Hop 分段闭环）**：`path_fsm.py` 不再"开环"执行边——
规划改 `find_path_from_position(cur, 当前 x, ...)`（跳跃动作带切层惩罚），WALK 每 tick 校验
`pid == edge.from_id`（偏离 ≥0.18s 立刻重规划、**不计边失败**；`prefer_pid` 粘性锁只挡量化抖动），
停滞第 1 次只"松键短停+轻退"、连续第 2 次才小跳，JUMP 落地后**提前**进 VERIFY（不死等 0.55s），
VERIFY 在错误平台上站稳 0.28s 就重规划（旧 1.2s），落到目标时按 `landing_x_range` 记落点偏差。
离线 31 项新单测 + 全套离线套件全绿；**真机跨层跑图验收待做**（命令见 §3 本轮验收）。

**C-199 速览（调试预览拆双窗口）**：`DebugViewer` 不再往右上角叠画中画——主窗只画屏幕空间
（HUD/屏蔽区/锚点/围栏/怪物框/attack_box，`draw_pip=False` 默认），物理拓扑另开
`topo [旁观] - q/esc 关闭` 窗：台阶真实线段 + 梯绳（橙/黄绿）+ `#id` + 当前/目标平台高亮 +
玩家世界坐标 + `PathFSM` 当前动作边 + `scrolled` 视口角标，静态底图只预渲染一次（动态层 0.35ms/帧）。
两窗同线程刷新、共用一次 `waitKey`、`_find_own_preview_windows()` 批量打 `WS_EX_NOACTIVATE|TOOLWINDOW`
（`need=2`，60 帧内等第二个窗口）。`graph=None` 时拓扑窗降级为小地图裁剪放大图。
离线 101 项全绿；**真机双窗验收待做**（命令见 §3「本轮验收（C-199）」）。
> 读完本文件 + 按第 1 节顺序读文档，你就能在 20 分钟内接手本项目。

---

## 0. 最近结论（2026-12-03）

0. **魔法密林底层爬升：`#1→#5` 首条边实机闭环打通（C-202 / D-151）**。命令
   `run_grind.py --no-yolo --map 101000000 --home-pid 5 --seconds 90`，成功证据：
   `起跳完成(y0=164.4) → HOLD t=1s rise=144px → 到顶(176px ≥ 194×0.85) → TOP_HOLD 1.06s
   到位(平台 #5) → VERIFY → 静置检查 1→5 ok=True → [pathfsm] 结束 ok=True 步数=1`。
   打通靠五处修复，**每一处都会单独让这件事失败**：
   ① 爬绳定位器换 `PlayerLocator`（`HeroLocator` 无 UI 禁区，真机锁死左下角状态栏 `(119,750)`）；
   ② `gap` 改用 `surface_y_at(rope_x)`（`#1` 是斜坡大平台，平均 y 算出 102px、真实只 33.6px）；
   ③ 抓空判据改用 `rise_now`（跳跃本身 79px，用 `rise` 会把"跳起又落回"当成"在爬"）；
   ④ 扫绳改单向大步（左右交替净位移≈0，178px 偏差永远覆盖不到）；
   ⑤ 到顶改相对量 `rise ≥ 绳长×0.85`（本图世界 y 偏差随 x 变化，绝对量不可用，见 D-151）。
   **未完成**：`#5→#87`（18 步）第一条边 `(5,4,'JUMP_RIGHT')` 走不出去——世界 x 恒定 -152
   而屏幕锚点正常移动；`tools/test_path_fsm.py` **能离线复现**，优先在离线修。
1. **调试预览已拆双窗口（C-199 / D-148）**：主窗（`debug [旁观]`）**不再画右上角画中画**，
   专心做屏幕空间标注；物理拓扑另开 `topo [旁观]` 窗（台阶/梯绳/`#id`/当前与目标平台/
   玩家世界坐标/`PathFSM` 当前动作边/`scrolled` 视口）。两窗同线程、共用一次 `waitKey`、
   批量 `WS_EX_NOACTIVATE|TOOLWINDOW`（`need=2`）。**主窗没东西可看 ≠ 坏了**：先确认
   `--preview` 且 `[debug] 2 个预览窗口已设为不抢焦点` 有打印；拓扑窗空则查 `graph` 是否传进
   `DebugViewer`。真机双窗验收尚未执行，命令见 §3「本轮验收（C-199）」。
1. **跨层寻路已改"Hop 分段闭环"（C-198 / D-147）**：`PathFSM` 四条边不再盲走——
   位置寻路 + 切层惩罚（规划）、WALK 平台偏离 0.18s 重规划 + 分级脱困（走位）、
   JUMP 提前 VERIFY + 落错平台 0.28s 快速失败 + `landing_x_range` 落点核对（跳跃）。
   真机跨层跑图验收尚未执行，命令与要盯的日志见 §3「本轮验收（C-198）」；
   若看到 `WALK 偏离原平台` 刷屏，先调大 `path_walk_off_sec` 再查该图 `foot_offset`。
2. **小地图颜色语义**：**黄色 = 本角色**，**红色 = 其他玩家**，青色 = 传送点图标。
   定位只认黄色（`player_dot.py`）；判平台要把黄点 y **+38px 下移到脚底**。
   详见 `DECISIONS.md` D-094（D-093 已被更正）。
3. **104040000 的世界坐标已闭环（C-191 / D-139）**：`x_offset=-7.8`、`foot_offset_px=55`，
   777 样本回归、斜率差 1.2%、残差 P95 12.4px。**D-133 的 `x_offset=-360` 是错的，别再引用**。
   只有新图/新分辨率才会看到"该图未标定"的告警，按 §2.7 三步重标。
4. **120s 带模型实跑通过（C-192）**：视觉帧 3257 / **定位失败 0**、`[wfence]` **0 条**、
   无掉层；`[control] tick` 均值 4.6~7.9ms、`>30ms` 4.7~6%。帧率瓶颈是 **YOLO 34.2ms**
   （≈27.5 FPS），`capture` 20.4ms 次之。
5. **血蓝/经验读数已挂起（D-140）**：测试端（北斗）与实际运行端底部 UI 不同，
   `status_bars` 的固定矩形读出**恒 16% 伪值**，122s 里盲按了 196 次 `1` 键。
   换端后必须重新标定矩形（并加"读数不变自动挂起"护栏）才允许再开 `potions.enabled`。
5. **上行路线**：`#1 --绳1--> #6 --绳4--> #12 --绳6--> #18 --跳--> #20 --绳8--> #23`，
   绳梯段全部实测通过；`#18→#20` 跳跃段用 `path_executor.py` 执行（带物理校验与重规划）。
6. **跨地图主角色模型已训好（C-195 / D-144）**：`player_8maps_v1`（yolo11n@640，8 图 800 张合成，
   player 单类），val mAP50=0.9984 / mAP50-95=0.907，ONNX 抽检正样本命中 98.3%、负样本 0 误检。
   模型在 `LXX/YOLOtrain/WZ_YOLO_Suite/2_YOLO_Trainer_Lab/runs/player_8maps_v1/weights/`
   （best.onnx + model_meta.json）→ N-24 已废止（C-279：`models/player/` 删除，权重只放 `assets/players/<角色名>/`）。
   注意：MCP `start_training` 的子进程会随 MCP 客户端退出被杀，长训练直接跑
   `2_YOLO_Trainer_Lab/app/yolo_trainer_lab/core/mcp_train_runner.py --job-file <job_spec.json>`。

## 0.5 同步到 GitHub（每次更新后执行）

**固定仓库**：`https://github.com/xiaoxinlxx/maple`（分支 `main`，公开仓库）。
双击 `同步到GitHub.cmd`（或 `python tools/sync_github.py -m "说明"`）。首次需粘贴一次 PAT
（保存在 `.secrets/github_token`，已 gitignore）。
本机 `git push` 被网络阻断，所以走 REST Git Data API，默认只上传变化文件。
仓库被清空 / 首次上传时加 `--full`（脚本发现远端空树会自动转全量）；`--jobs N` 控制并发上传线程数（默认 6）。
**默认只传必要文件**：代码、文档、配置、结构化数据、`logs/*.log|*.jsonl`；
驱动二进制（`drivers/`）、精灵帧/模板 png、录像、模型权重、压缩包**不入库**（`--all-files` 可强制全传）。

## 1. 阅读顺序（严格按此顺序，不要跳读）

| 顺序 | 文件 | 读它的目的 | 需要记住的东西 |
| :--- | :--- | :--- | :--- |
| 1 | `AGENTS.md` | 工作规则与红线 | 中文、结论先行、待确认不猜、四件套同步、四坐标不混算 |
| 2 | `HANDOFF.md`（本文件） | 现状与第一步 | 当前节点、卡点、下一步 |
| 3 | `STATUS.md` | 事实状态 | 哪些是"文档级完成"、哪些缺实测 |
| 4 | `PROJECT.md` | 目标与验收 | 11 条验收项、10 条冻结项、范围外 |
| 5 | `DECISIONS.md` | 已定与未定 | D-001~D-011、待决 Q-01~Q-05 |
| 6 | `参考/00_系统架构与数据流总览.md` | 全局骨架 | 五层架构、四坐标系与换算链、并发模型 |
| 7 | `参考/01_小地图定位与世界坐标解算.md` | 定位主线 | `inner_box`、黄点、卷轴逆解、吸附、Kalman |
| 8 | `参考/02_主视口人物识别与朝向判定.md` | 人物与朝向 | 名字牌指纹、攻击锁、攻击盒 |
| 9 | `参考/03_多尺度怪物识别与时序追踪.md` | 怪物与 MOT | 金字塔粗精、NMS、`obs_age`/`misses` 门控 |
| 10 | `参考/04_拓扑地图建模与路径规划.md` | 寻路 | Foothold 聚类、动作边、A*、跨图 `type=2` |
| 11 | `参考/05_战斗状态机与多层巡逻决策.md` | 决策执行 | 双层 FSM、优先级中断、防跌落、脱困 |
| 12 | `参考/08_梯绳图元提取与主视口视觉对齐设计.md` | 当前攻坚点 | 图元库、CAD 映射、视觉伺服 1~2px 对齐 |
| 13 | `参考/小地图显示不全情况的世界坐标转换伪代码.md` | 实现细节 | 三种尺寸、卷轴换算伪代码、`src/` 路径 |
| 14 | `YOLO_SUITE.md` | 外部训练套件接口 | 生成器参数、训练器 CLI、`best.onnx`+`model_meta.json` 契约、地图信息缺口 |
| 15 | `_unpacked/OUTLINE.txt` | 参考源码地图 | 110 个 py 的类/函数/常量索引（5.3 万行） |
| 15 | `_unpacked/edge/README.md` | 怪物检测双流方案 | HSV 轮廓 + 0.3x 灰度模板、双门槛 AND、GPU 2D-FFT |
| 16 | `PROJECT.md` 第 4 节 | 冻结项复核 | 任何改动前对照一遍 |

---

## 2. 当前状态（一句话版）

**平台边界已改为"地图文件优先、视觉兜底"（森林迷宫4 小地图 Y 被裁剪走视觉），并加了掉落自动回平台（RECOVER）。实测 nx 0.21~0.58、60 秒 EXP +820。**

展开：

- 平台来源：`platform_tracker.identify_platform` —— `graph.nodes` 的 `x_min/x_max` 为准；canvas 匹配不上就降级视觉扫区间，且必须通过"宽度 ≤1.25 屏宽 + 包含角色"校验。
- 掉落恢复：`home_pid` 锁定巡逻平台 → 换层时找连通梯绳爬回去，没有梯绳就走向原平台中心起跳；**只在有可信 world_x 时启用**。
- 已知卡点：105040304 没有世界坐标，所以该图的 RECOVER 实际不触发（等"全图寻怪模式"用绳梯导航解决）。
- 教训：没有合理性校验的平台边界会直接把角色锁死（曾给出 `[251,1407]` 越界区间）。
- 下一步：跑 10 分钟长测，统计 EXP/分钟、`[stuck]` 与 `[fence]` 频次，再决定 `dwell_sec`/`fence_margin_px` 是否调整。

### 2.1 2026-11-30 更新（与上面冲突时以本节为准）

- 当前实测图：**104040000 射手训练场**（23 平台 / 8 梯绳），`grind.mode=patrol`，10-30 的 C-144~C-161 已把
  PathFSM 跨层、DOWN_JUMP、掉层 RECOVER、日志入库、GitHub 同步全部落地（详见 `STATUS.md`）。
- **最优先缺陷（D-121 → 已按 D-122 修复）**：追怪越界掉层、掉层后 PathFSM 卡死已按 D-122 处理
  （删整屏兜底 / 平台误认按高度选 / 失败 3 次改 8s 冷却而非永久退视口）。**端到端掉层场景尚未复现**，
  接手第一件事建议：`--debug-video` 复现一次 #6→#1 掉层，看日志里 `[recover] ... path=` 与围栏是否还越界。
- **定点测试已可用（D-123 / C-164）**：`--home-pid N` 会先把角色走过去再巡逻；已经在 #6 上跑通
  **73s 零掉层零 RECOVER**。以后要测某一层直接 `--home-pid <id>`，不用等出生位置。
  两条旧账已按 D-124 处理（①长落差下跳提前松 `down`，真机 300px 一次完成；②判失败的边不再记成完成）。
  仍缺：**掉层回位的端到端闭环**（受控掉层 → 8s 冷却 → 回位）还没有一次完整复现。
- **跨层稳定性三项修复已生效（D-124 / C-165）**：DOWN_JUMP 补试耗尽改为**直接判失败**（不再进 VERIFY
  空等 1.2s，也不再虚记"边完成"）；穿层快判（落点低于目标 40px 持续 0.25s → 279ms 判失败）；
  长落差（≥150px）松 jump 后**立刻松 down**，实测 #6→#1（300px）一次完成。
- **定位冻结看门狗已上线但只算缓解**：`LocateFreezeWatchdog` 在 `world_x` 1.5s 不动 + 有"人在动"证据时
  清小地图缓存并打印 `[locate] 检测到世界坐标冻结，重置小地图缓存`；真机 80s 触发 2 次（修前 130s 内 10 次，
  含误触发）。**实测"只清偏移"解不了冻**（角色走了 336px，`world_x` 仍 813）：本图小地图纹理重复，
  全局匹配会落回同一歧义位置；滚动视口匹配分数只有 0.46~0.55，被 0.55 门控挡下 → 本轮**没有真正接管**。
- **C-166 / D-125 已按上面两条"下一步"改完（离线已验证，真机未复测）**：
  ①滚动匹配加了**灰度+梯度融合、多峰值候选、`hint_world_x`(±450px) 先验、平台站立面复排**，
  并新增 `margin`（区分度）/`hint_used` 两个字段；`VisionWorker` 冻结窗口内把上次**可信**滚动结果当 hint
  （<1.5s），门控改为「≥0.55 或 ≥0.48 且 margin≥0.10」且「与上帧一致或 margin≥0.15」，
  接管日志带 `margin/hint/stable`。合成图验证：唯一纹理 margin=1.0（真值误差 <25px）、
  周期纹理 margin≈0.002（歧义被如实暴露）、带 hint 能锁定真值 ±40px、离谱 hint 自动回退。
  ②角色锚点：全局搜索改**多峰值(≥0.65)+NMS+中心偏好**（同屏两个相同铭牌时锁中间那个，27 项断言全过）；
  新增 `AnchorTracker`：连续 6 次 miss 清空锚点强制重定位，>260px 跳变要 `score ≥0.78` 或连续 2 帧一致，
  6 次被拒后强制接受。
  **真机已验（19:01~19:31 共 11 轮 90~150s 定点）**：接管从 **0 次** 变成每轮 **17~91 次**
  （`[locate] 滚动视口匹配接管 ... margin≈score hint=Y stable=Y Δ=5~76px`）；联调中又按日志修了四处：
  看门狗加**垂直移动豁免**（爬绳/下跳不算冻结）、去掉"Δ>80px 才接管"（实际 Δ 只有 40~76px）、
  接管**只采纳横向修正**（y 用当前读数并重算 platform_id，否则平台判 None）、
  把 `(offset,scale)` **回灌**小地图快路径（冻结 13→5~7 次）。
  **仍未解**：同屏多玩家误锁只有合成图证据；11 轮里 2 轮结束 `平台=None`、1 轮掉到 #7（RECOVER 已启动），
  原因未定论；`SAME_PLACE_PX=480` 需真机标定。下一步建议 `--debug-video` 存帧，离线查地图纹理周期。
- **C-168~C-171 / D-126（离线已完成，真机未复测）**：上面三条"未解"都查到了根因：
  1. **`平台=None` / 假掉层**：`MinimapLocator._resolve_platform()` 与 `RopeClimber.platform_of()`
     是两套实现 —— 前者脚底 45px / 残差上限 60px / 超限 None，后者脚底 38px / **无上限** / 残差接近取最宽。
     而本图 `#6 (y=-85)` 与 `#7 (y=-149)` 在 x∈[1138,1337] 重叠、层高差 **64px**，阈值 60px 只差 4px：
     y 抖 5px 就判 None 或翻 #7。现统一到 `src/engine/platform_resolve.py`
     （accept 60 / hysteresis 25 / hold 110，残差接近按跨度决胜），两处调用方都带上一帧 pid 做滞回；
     平台判不出时用「上一帧平台地图边界 + 锚点投影」重建屏幕边界，不再直接停稳。
     新增日志：`[platform] pid a→b held cands=[…]`、`[locate] 接管平台 pid … world=(前)→(后) cands=[…]`、
     `[recover] … cands=[…]`、`[bounds] … 地图边界投影`。
  2. **`SAME_PLACE_PX` 已标定**：`tools/analyze_minimap_period.py` 实测 104040000 **无 NCC≥0.8 的重复周期**，
     最近竞争者恒在 **141 世界 px**（肩峰）→ 阈值 480→**240**（更严且安全）。105040304 的 canvas 是竖版
     83×177，比观测框还窄，`locate_scrolled` 在那张图上用不上（待确认）。
  3. **`#3→#1` / `#2→#1` 不是伪边**：`tools/audit_down_jump.py` 几何审计全图 29 条边 **0 条可疑**；
     真机日志也证明下跳确实成功（#3 起手 112 → 1s 后 178；#2 起手 112 → 177.96）。
     真因是确认窗太短（固定 0.30s / 30px，而 65px 浅落差 0.30s 只走 16px、甚至先上升 16px）→
     补跳时人已落地 → 记成"连续 2 次未下落"。已改为动态窗口（`0.30+min(0.30,dh/430)`，
     仍在垂直运动就 0.12s 续窗、上限 1.2s；有实质位移就交 VERIFY，不补跳）。**边保留，不剔除**。
- 诊断工具（只读探针）：`tools/whereami.py`（我在哪层 / 到目标怎么走）、
  `tools/move_probe.py`（按一次方向键，逐帧对照黄点与世界 X）、
  `tools/walk_trace.py`（按住方向键 N 秒，每 0.25s 打印 world(x,y)/平台/画面差分；**必须 ensure_focus**，
  否则驱动级按键会打到终端，看起来像"角色走不动"）。
- 回归命令（全部无需游戏窗口）：`tools/test_patrol_recover_sim.py`、`tools/test_bounds_fence_sim.py`、
  `tools/test_path_fsm_sim.py`、`tools/test_down_jump_sim.py`、`tools/test_path_fsm_downjump.py`、
  `tools/test_locate_watchdog.py`、`tools/test_anchor_locate.py`（27 项，锚点多峰值/防跳变）、
  `tools/test_scrolled_match.py`（17 项，滚动匹配区分度/hint）、
  `tools/test_platform_resolve.py`（18 项，平台滞回/沿用/层界/性能）。
  离线分析工具：`tools/analyze_minimap_period.py`（小地图重复周期标定）、
  `tools/audit_down_jump.py`（DOWN_JUMP 边几何审计，可直接回答"这条边是不是伪边"）。
  换向间隙断言已修（改确定性驱动 + 逐项打印），现稳定在 31~39ms。
  注：`test_patrol_recover_sim` / `test_bounds_fence_sim` 需要 `psutil`，必须用 `.venv/Scripts/python.exe` 跑。
- **控制环性能（D-128 / C-173，本轮）**：`tick 最大=344.51ms` 已定位到**四处同步阻塞**，
  全部移出 tick：①`ClimbFSM._sense()` 的 80ms TTL 同步抓帧 → 新增 `RopeSensor` 后台线程
  （10Hz，**复用 `vision.latest_frame()`**，不另起采集器）；②`_rope_above_head()` 每 tick 抓帧
  → 读 sensor 的 `cols_head`；③攻击 `press_key` 卡 50~120ms + `sleep(0.03)` → `_tap_async()` +
  时间戳门控；④`_check_stuck()` 的 `sleep(0.35)/0.12/0.35`（150s 触发 14 次）→ `_pending_actions`
  延迟队列；⑤爬绳抓空重试的 `sleep(0.12)+0.25` → 启用一直没用的 RECEDE 相位。
  离线实测：挂 sensor 时 `cap.capture_frame` **0 次**、单 tick 最大 **0.03ms**（对照组 300.5ms）。
  **真机 `[control] tick` 数字待验**。
- **竖版小地图（D-128 / C-174）**：`locate_scrolled()` 定标轴由固定高度改为
  `max(bh/ch, bw/cw)`，105040304 的 83×177 canvas 从"所有倍率被跳过、静默返 None"变成
  "按宽度定标 + 纵向滑动"；合成图实测 `score=1.00`、`world_x 712 vs 712`。真实渲染未验。
- **全图切层（D-128 / C-175）**：`auto_switch` 之前**只解析没实现**，现已落地
  （静默 idle → 轮转选层 → `start_path`）。`config.json` 默认 `enabled=false`，要测 map 模式先打开。
- **战斗防抖（D-129 / C-178）**：真机 2 分钟 47 次 `[human] 换向`（一秒内 right/left/right/left
  四次）。根因是目标选择没有时间维度 —— 左右各一只怪时"最近怪"每帧换边 → `dx` 变号 → 折返；
  出招后又立刻被反向移动打断。新增 `ChaseLock`（TTL 1.0s 锁侧 / 预算 2.5s 放弃 / 0.8s 冷却 /
  220ms 施法锁）+ 目标筛选阶段"同侧优先"（对侧要近 90px 才换边）。离线端到端：锁定后
  **2 次换向/3s**，不锁定 **40 次**。**真机换向频次待验**。
- **小地图 Kalman + Half-Up（D-129 / C-179 / C-180）**：`world_x` 走 1D 输入感知 Kalman
  （丢失时按 `cmd_dir` 外推、>300px 跳变直接吸附、爬绳吸附到绳位 26px）；缩放取整统一
  Half-Up（修 1.1×~1.5× 差 1px 的模板偏置）；入口 `cv2.setNumThreads(1)` 避免与 YOLO 抢核。
  离线 RMSE 55.8→27.5。**`cast_lock_ms=220` / `walk_speed_px_s=110` 都是估计值，待真机标定**。
- **人物模板统一为 3 张（D-131 / C-183）**：`assets/templates/` 只需
  **`player_nametag.png` + `hat_left.png` + `hat_right.png`**，`PlayerLocator`（主定位）
  与 `HeroLocator`（爬绳定位）读同一套，换客户端只裁一遍。其余 5 张已归档为 `*.png.bak`
  （`.gitignore` 忽略，不进仓库），要回滚直接去掉 `.bak`。
  裁切铁律：**模板顶边 = 角色脚底**（`h≤50` 时 `feet_offset_y=0`）；按窗口实际分辨率 1:1 截，
  不要缩放；存 PNG。帽子只作兜底，脚底 Y 靠 `config.json` 的 `player_hat_to_feet`（新号实测 38）。
  改完必须跑 `.venv\Scripts\python.exe tools\whereami.py --frames 10` 或直接看 `[锚点]` 命中率。
- **换客户端要改的路径**：`config.json` 的 `client_root` 必须指向**含 `Data\Map` 的那一层**。
  北斗实际是 `...\LXX\BeiDou_Shapes_v4_Release\BeiDou-Client`（比旧配置多一层
  `BeiDou_Shapes_v4_Release`）。指错了会报 `缺少本地地图 IMG：...\104040000.img`。
  仍有工具（`calibrate_x`/`check_keys`/`measure_jump`/`analyze_minimap_period` 等）硬编码旧路径，属待办。
- 基线数字：60s 平台巡逻 = 1941 帧 / 32.3fps / 动作 145 / 0 掉层（C-161）；
  #6 定点 150s = 4433 帧 / 29.6fps / 定位失败 0 / 动作 285 / 落地后 73s 零掉层（C-164）；
  patrol 80s = 2226 帧 / 定位失败 0 / 动作 490（C-165，冻结触发 2 次）。

---

### 本轮验收（C-185 / D-133）：只读内存对账**必须两段式**

真机限制（2026-12-01 实测，别再用单进程方案）：
- 管理员上下文里抓图，约 **45 帧**后进程原生崩溃（无 traceback）；
- 客户端反作弊约**每 5 秒**清一次持有游戏句柄的进程，单进程**活不过 5 秒**（第 2 段起 0.2s 内即死）。

所以"读内存"和"抓视觉"拆两个进程，靠时间戳对齐：

```powershell
# 1) 终端 A（普通权限）：视觉长窗口采样 150s
.venv\Scripts\python.exe tools\verify_vision_with_memory.py --duration 150 --hz 10 `
    --hwnd <HWND> --no-mem --out logs\vis_live.jsonl

# 2) 视觉已进采样 ~20s 后，另开管理员窗口跑 5s 真值（会弹 UAC，点"是"）
python tools\_elevated_run.py <PID> <HWND> 5 mem-only        # 需管理员，产出 logs\mem_live.jsonl

# 3) 离线对齐出报告（不抓图、不 attach）
.venv\Scripts\python.exe tools\verify_vision_with_memory.py --replay-vis logs\vis_live.jsonl `
    --mem-jsonl logs\mem_live.jsonl --mem-gap 0.35 --out logs\verify_pair.jsonl
```

**句柄别写死**：北斗每次重启 PID/HWND 都会变（本轮就由 18356/4524322 变成 22684/11666988），
跑之前先 `.venv\Scripts\python.exe tools\window_info.py` 现查 —— 它会按
`MapleStoryClass` + 客户区面积挑窗口，顺带核对 `config.client_size`。
不要用 `FindWindowW(None, "北斗")`：同族里有个隐藏的 **124×0** 辅助窗口，抓到它只会得到空帧。

真机结论（地图 104040000，北斗 PID 18356，1280×720，静止）：
- **世界 Y 通**：`dy` 中位 -14.5px、P95 -14.5；`world_y + 45` 与 `mem_y=215` 只差 7.5px。
- **世界 X 该图不可用**：`world_x` 出现 `-192.1`，`minimap_score` 0.57（健康应 ≥0.78）。
  根因见 D-133：该图小地图是**整图缩略图**（canvas 144×114 == inner 144×114），
  不是滚动视口；换算得 -40.2 而真值 320，需 `minimap_x_offset ≈ -360`，当前 config 是 0.0。
  （**该 -360 已被 C-191 / D-139 的 777 样本证伪，实测为 -7.8；这段保留作历史记录**。）
- **锚点 HUD 误锁已修**：不再锁到左下角 `(119,702)`；`prev` 被喂禁区坐标也能自愈回 `(609,440)`。

---

## 2.6 人物识别三模式（C-186 / D-134）

现在人物锚点有**三条来源**，由 `config.json: player_detector_mode` 决定：

| 模式 | 行为 | 何时用 |
|---|---|---|
| `opencv` | 只走铭牌（+帽子联合验证） | 现网模型无 `player` 类；先验收这条 |
| `yolo` | 只取最高置信度 `player` 框底边中心 | 单独验收 YOLO 分支用 |
| `fusion`（默认） | 铭牌 → YOLO 引导找回 → bbox 兜底 | 模型标了 `player` 之后 |

**重要**：`fusion` / `yolo` 在模型不含 `player_class_names` 类别时会**自动降级为 `opencv`**，
只打一行 `[anchor] ... 降级为 opencv 链路`，不报错、不影响怪物检测。所以现在
（`best.onnx` 只有怪物类）默认配置实际跑的就是优化后的 opencv 链路。

- 来源标识（`AnchorResult.source`，同时写进 `Snapshot.anchor_source`）：
  `nametag_fast` / `nametag_hat` / `nametag_peak` / `nametag` / `hat` / `yolo_guided` / `yolo`。
  `[vision] 均值/P95 ... 锚点源=nametag_fast:280,yolo:12` 每 300 帧一条，真机直接看这个。
- 三条路径实测（1366×768，单线程）：`prev` 0.43ms / 全局 6.9ms / `guide_roi` 0.64ms；
  全分辨率对照 20~28ms。
- 离线验收：`python tools/test_player_detector.py`（56 项，含性能基准）。

**下一步（按用户建议的顺序）**：
1. `player_detector_mode = "opencv"` → 跑 Benchmark + 真机，确认锚点耗时与"双人同屏不抢锁"；
2. 给 `best.onnx` 加 `player` 标注重训 → `player_detector_mode = "fusion"` → 真机验收
   `yolo_guided` 与 `yolo` 两种来源是否真的接上了（看 `锚点源=` 里有没这两个 key）。

---

## 2.7 小地图两种形态与按图标定（C-187 / D-135）

**先看这一行日志**：启动后每条 `[locate] 小地图形态=...` 会打出 `inner` 与 `canvas` 尺寸。

| 形态 | 判据 | 行为 |
|---|---|---|
| `full_thumb` | `|inner − canvas| ≤ 2px`（104040000 是 144×114 == 144×114） | 纯线性换算，**不跑**任何模板匹配 |
| `scrolled` | inner 明显小于 canvas（如 116×130 vs 144×114） | 走 `locate_scrolled()` 滑窗 + 冻结接管 |
| `unknown` | 没有 canvas 数据 | 保持旧行为 |

- 缩略图模式下 `locate_scrolled()` **直接返回 None**（`scrolled_skipped` 计数），
  `VisionWorker` 里"清偏移缓存"的两条护栏也会跳过 —— 它们对缩略图无意义。
- `[vision] ... 小地图=full_thumb(跳过慢匹配0)` 每 300 帧一条，可直接确认没在浪费慢路径。
- 真机 75 帧实测（北斗 1280×720）：`minimap_score` 0.57→1.00，
  `world_x` 从 `-192/41` 抖动 → 稳定 `1231.9`，`platform_id=2` 稳定。

### 世界 X 已按图标定（C-191 / D-139）

`world = dot × (W_wz/inner) − centerX − x_offset`。**104040000 已标定：`x_offset = -7.8`**
（`config.minimap_calibration["104040000"]`），启动日志应显示
`[locate] ... x_offset=-7.8（整图缩略图：跳过滑窗匹配，走线性换算）`，
**不再**出现"该图未标定 x_offset"那句告警。

真机 777 样本的标定结果（2026-12-02，1366×768）：黄点跨度 66px / 世界跨度 1063px、
斜率 15.901 对理论 16.090 差 1.2%、`dx` 中位 -7.8、标定后残差 P95 12.4px。
**D-133 的 -360.2 是错的，别再引用**（原因见 D-139：地图 `[-530,1787]` 恰好包住
平台 1 的 `[-489,1749]`，若真偏 -360，平台右端会跑到缩略图外面）。

重新标定（换分辨率/换图/换客户端后）按这三步：

```bat
:: 0) 先拿当前窗口句柄（北斗重启后 PID/HWND 必变，别复用上一轮的常量）
.venv\Scripts\python.exe tools\window_info.py

:: 1) 两段式并行采样：A=管理员终端跑真值，B=普通终端抓视觉（--no-mem 只抓图）
::    A: .venv\Scripts\python.exe tools\_elevated_run.py <PID> <HWND> 4 mem-loop 4 18
::    B:（A 起 5s 后开始）
.venv\Scripts\python.exe tools\verify_vision_with_memory.py --duration 120 --hz 15 ^
    --map 104040000 --hwnd <HWND> --no-mem --out logs\vis_calib.jsonl

:: 2) 离线按 ts 对齐 → 3) 分析 → 4) 判定通过再写盘
.venv\Scripts\python.exe tools\verify_vision_with_memory.py --replay-vis logs\vis_calib.jsonl ^
    --mem-jsonl logs\mem_truth.jsonl --mem-gap 0.35 --out logs\vis.jsonl ^
    --summary-out logs\vis_summary.json
.venv\Scripts\python.exe tools\calibrate_minimap.py --vis logs\vis.jsonl --map 104040000
.venv\Scripts\python.exe tools\calibrate_minimap.py --vis logs\vis.jsonl --map 104040000 --write
```

**走位要够宽**：1 个小地图像素 = 2317/144 = **16.09 世界px**，判据是黄点位移 ≥40px，
所以世界跨度至少要 **644px**；单程走 200px 只有 ~12px，必被判"跨度不足"。
建议单程 ≥500px、来回共 ~1000px，两端各站定 10s（静止样本同时用来定 `foot_offset_px`）。
站定时被怪击退不影响标定（击退只改位置，不改"位置 ↔ 真值"的对应关系，中位数也扛离群）。

工具会拒绝"样本 <8 / 黄点位移 <40px / 残差 P95 >25px / 斜率与 WZ 理论值差 >5%"的组合。

### 120s 带模型实跑：链路验收通过（C-192）

`logs/grind_20261202_104738.log`（122s，1366×768，hwnd 11666988）的关键数字，
下一轮改动后拿这几条做回归基线：

| 项 | 本轮值 | 说明 |
| :--- | :--- | :--- |
| 视觉帧 / 定位失败 | **3257 / 0** | 失败率 0%，最硬的一条 |
| 锚点源（750 帧） | `nametag_fast` 80.7% / `nametag` 14.1% / `hat` 3.1% / `none` 2.1% / `edge` 0 | 铭牌族 94.8%；edge 为 0 是**没走到贴边**，不算失效 |
| `[control] tick` | 均值 4.6~7.9ms，`>30ms` 14~18/300（4.7~6%），最大 640ms | 640ms 只在首段启动瞬态出现 |
| `[vision]` 环节 | loop 36.3ms(P95 72.7) / yolo **34.2ms** / capture 20.4 / anchor 6.9 | ≈27.5 FPS，**YOLO 是唯一瓶颈** |
| `[wfence]` / `[fence]` | **0 条** | 对比 C-181 时代的 60 次，`x_offset` 标定站住了 |
| 状态分布 | ATTACK 46 / APPROACH 47 / PATROL 2 / WAIT 1 | 全程有目标，没空转 |
| 追击 | 换边 29 次、超预算放弃 **1** 次、换向被挡 5、abort 1 | 放弃后正确进了 0.8s 冷却 |
| `[recover]` / PathFSM | 各 1 / 0 | **无掉层**，只在启动锁定平台 #1 |

**提速方向**（按性价比排）：`yolo 34.2ms` 决定帧率上限 → 换 GPU provider / 缩输入尺寸 /
降推理频率（怪物位置本来就有 Kalman 平滑）；`capture 20.4ms` 是 WGC 的固有开销，
`anchor 6.9ms` 与 `platform 8.8ms` 都还有余量但不是瓶颈。

### 自动喝药 / 经验检测**已挂起**（C-192 / D-140）

`config.grind.potions.enabled = false`。启动日志会出现：

```
[药水] 自动加血/加蓝=挂起（potions.enabled=false）：当前测试端血蓝条几何与实际端不同，
       读数为伪值；状态栏仍采样但不按键，实际端适配后再开
```

**为什么**：`status_bars.py` 的 `hp_rect=(466,747,178,16)` 是照 1366×768 某张截图写死的，
测试端（北斗）与实际要跑的端**底部 UI 不同**，同一矩形落在空处 → `hp_ratio` 恒 16%，
于是 122 秒里盲按了 196 次 `1` 键（1.6 次/秒）。这不是"血少"，是**读数伪造**。
伪值驱动真实按键的代价不可控（实际端 `1` 键未必是药水），所以宁可少一个自动功能。

**恢复顺序**（D-140 有完整版）：① 实际端满/半/空血三张截图 → HSV 定真实矩形（别照搬
1366 假设）；② 用 3 个已知血量点验单调性；③ 加"连续 120 帧比例完全不变 → 自动挂起并
打原因"的护栏；④ 再置 `enabled=true`。经验条按同样流程。

`_maybe_drink()` 首行就短路，**不按键、不打日志**；`read_bars` 仍在跑（0.3ms/帧）只是
为了 overlay 与诊断。已核对全仓 `hp_ratio` 只被喝药与 `debug_overlay` 读到，
不进寻路/攻击/围栏，所以挂起不影响任何决策链路。

### 屏蔽区与分辨率

`recognition_exclusion_regions` 仍是 **1366×768** 坐标，`recognition_exclusion_base_size`
显式声明了这个基准；运行时按帧尺寸等比缩放 + 贴右/贴底锚定（底栏至少 12% 帧高）。
1280×720 实测：`bottom_bar=(0,634,1280,86)`、`skill_grid=(1138,636,142,84)`。
**新增分辨率时不用改配置**，但换了布局（HUD 位置变了）仍要重标基准值。

### 一个容易踩的坑（已修）

`WindowManager` 过去会无条件把线程切到"输入桌面"。当系统处于屏保/锁屏
（输入桌面 = `Screen-saver`）时，本进程的 GDI 抓图会**全部返回空帧**，
表现为"窗口明明在、就是抓不到画面"。现在只在当前桌面不是 `Default` 时才切。

---

## 2.8 离线地图资产：没有客户端也能建图（C-188 / D-136）

`assets/maps_offline.json` 是按 `map_id` 索引的地图字典缓存（`footholds` /
`ladderRopes` / `portals` / `miniMap.canvas`），结构：

```json
{"_meta": {"count": 2, "map_ids": [104040000, 105040304]},
 "104040000": {"id": 104040000, "footholds": [...], "miniMap": {"canvas": "<base64 PNG>"}}}
```

- **写入**：每次跑 `python tools\map_pipeline.py --map <id> [--stage ...]`，只要
  `--client-root/Data/Map` 里有这张 `.img`，启动时就会 `WzMapReader.load_map()` 并
  **合并**写入（只覆盖同 `map_id` 一条，其它地图原样保留）。`--no-offline-export` 关闭，
  `--offline-out` 换路径。导出失败只告警，不会中断生成/训练。
- **读取**（`run_grind.py`）：候选根目录 = `--client-root` → `config.client_root` →
  仓库同级 `BeiDou-Client` → `BeiDou_Shapes_v4_Release/BeiDou-Client`；第一个有
  `Data/Map` 且含该 `.img` 的目录胜出，全落空就读离线 JSON。日志会明确打
  `[地图数据] 来源=WZ img 104040000.img` 或 `来源=离线JSON assets\maps_offline.json`。
- `--offline-only`：强制只读离线缓存（验证"无客户端"场景、排除 WZ 解析干扰）。
- 两级都没有时才报错，消息里逐个列出候选目录的状态（无 `Data/Map` / 缺 `xxx.img` /
  解析失败）并给出修复命令，不再是一句 `FileNotFoundError`。
- canvas 是 base64 PNG，`MinimapLocator` 直接吃它，所以离线建图的定位与形态判定
  （144×114 ⇒ `full_thumb`）跟走 WZ **完全一致**；真机交叉验证过：23 平台 / 8 梯绳两侧相同。

**当前已缓存**：104040000（23 平台 / 8 梯绳 / canvas 144×114）、105040304（83×177）。
新图必须在有客户端的机器上跑一次流水线才能进缓存；只拷仓库到别的机器时，
记得把 `assets/maps_offline.json` 一起带走。

---

## 2.9 超高地图（纵向滚动视口）——`world_y` 到底该听谁的（C-189 / D-137）

判据只有一条：**纵向有没有自由度**。日志里看 `[locate] 小地图形态=` 那一行：

| 情形 | canvas vs 视口 | 接管时 world_y |
|---|---|---|
| 整图缩略图 | 144×114 == 144×114 | 不跑滑窗匹配（`full_thumb`），线性换算 |
| 横版滚动 | 144×114，视口 116×130（纵向更矮不了） | **沿用当前读数**（y 是横向匹配副产品） |
| 超高纵向滚动 | 140×320，视口 140×150 | **采用匹配出来的 y**（这才是真观测量） |

- 第一次进入超高图会打一行
  `[locate] 小地图纵向可滚动（canvas 320px × 1.01 > 视口 150px）→ 接管时采用匹配出来的 world_y`。
- 纵向跳变 >600px/1.5s 会打
  `[locate] 滚动匹配纵向跳变 >600px（疑似纵向重复纹理/刚传送）→ 本次只采纳横向修正`
  —— 只影响这一帧，下一帧自动恢复（`_scrolled_prev` 已被新观测刷新）。
- 看门狗现在也看纵向：`[locate] 检测到世界坐标冻结…` 的证据里会带 `(纵向)`。
  如果角色在爬绳（`world_y` 真的在变）就不会触发；只有 X/Y 双双卡住 ≥1.5s 才触发。
- 贴图最上/最下时视口会滚出 canvas，`locate_scrolled()` 已给缩放画布补
  `BORDER_REPLICATE` 一圈 —— 现场若仍看到 `score` 掉到 0.3 以下，先确认
  `locator._scrolled_pad_px > 0`（配置 `minimap_default_pad_px` 为 0 时不会填充）。

离线回归：`python tools\test_tall_map_scroll.py`（47 项，覆盖层间移动、接管取舍、
连续性拒绝、贴边填充对照、纵向重复纹理的 margin/hint/平台复排、看门狗纵向冻结）。

---

## 2.10 人物锚点在漂？先看模板里的"字"占多少（C-190 / D-138）

**症状**：`[vision]` 日志里 `锚点源=nametag:12,nametag_fast:288`，也就是有一部分帧走了
碎片投票；`anchor_score` 时不时掉到 0.65~0.75，`anchor_x` 在一个区间里来回跳，而同一时刻
小地图 `world_x` 稳得很。**不是坐标链路的问题，是人物锚点在漂。**

**先量一件事**：模板里文字像素占多少。

```
.venv\Scripts\python.exe -c "import cv2,numpy as np; t=cv2.imdecode(np.fromfile('assets/templates/player_nametag.png',np.uint8),0); print('文字占比 %.1f%%'%((t>=150).mean()*100))"
```

104040000 这张是 **18.6%** —— 剩下 81% 是草地背景。这种情况下灰度匹配的分数必然跟着
背景走：同一段文字换个背景，灰度从 0.90 掉到 0.56（14 种背景实测）。

**现在怎么打的**：定位仍用灰度（快），**判定用文字掩码 NCC**（背景完全不参与）。
启动日志里 `[人物] 铭牌文字验证=开（文字像素 19%，阈值 0.60…）` 就是在说这个。

现场排查顺序：

| 现象 | 看哪里 | 结论 |
|---|---|---|
| `source=nametag_edge` | `anchor_x` 是否 > 1280-模板宽 | 角色贴屏幕右端、铭牌被裁，走裁剪模板兜底，**正常** |
| `source=nametag`（碎片投票） | `locator.last_vote_debug` | 整块文字没认出来 → 被遮挡，或名字不符 |
| `[人物] 连续 80 帧灰度≥0.90 但文字掩码<0.30…` | — | **模板里的名字和当前角色不一样**，重截 `player_nametag.png` |
| `score` 0.99 但位置明显不对 | 该点是不是纯色/白光 | 已加方差保护（`std>=6`），仍出现就把那一帧存下来看 |

**贴边这条要记住**：104040000 的地图右边界就在屏幕右缘，角色走到平台最右端时铭牌会被
裁掉一截。改前整块灰度只剩 0.32（连「浙CB888」都对不上），直接丢锁；现在走
`nametag_edge`，真机 679 帧 0.991、零抖动。

**上一轮实测的 y 偏差**（还没改，留作下一步）：`world_y` 中位 160.3，平台 1 站立面
`y=215`，`foot_offset_px=45` 算出 205.3，残差 **9.7px**；改成 55 就落在 215.3。
动这个值会牵动所有 y 相关的平台判定，**先单独跑一轮再改**。

离线回归：`python tools\test_player_detector.py`（79 项，组 I 覆盖掩码/贴边/降级）；
真机对照探针：`python tools\probe_nametag_motion.py --seconds 30 --hz 20 --save-jpeg 25`。


## 2.11 `--preview` 看什么、怎么开（C-193 / D-141；C-199 起是**两个窗口**）

```bat
:: 边跑边看（旁观窗口，不抢游戏焦点）
.venv\Scripts\python.exe tools\run_grind.py --seconds 60 --preview

:: 只在没人的时候录一段（不弹窗）
.venv\Scripts\python.exe tools\run_grind.py --seconds 60 --debug-video logs\dbg.mp4

::
:: 画中画倍数（只影响 draw_pip=True 的老路径；默认已关）
... --preview --debug-minimap-scale 1.6
```

**C-199 起是两个窗口**（同线程刷新、共用一次 `cv2.waitKey(1)`）：

| 标题 | 画什么 | 什么时候看 |
| :--- | :--- | :--- |
| `debug [旁观] - q/esc 关闭` | 屏幕空间：HUD、屏蔽区虚线、锚点、`bounds`/`fence`/`patrol`、怪物框、`attack_box`、`anchor→target` 连线 | 核对**判定框位置**是否贴合画面（右上角现在完全空出来了，正好看怪物框/屏蔽区上沿） |
| `topo [旁观] - q/esc 关闭` | 物理拓扑：台阶真实线段、梯（橙）/绳（黄绿）、`#id`、当前平台（黄）/目标平台（品红）、玩家世界坐标（白十字+圆点）、`PathFSM` 当前动作边（`T`/`L` + 动作名）、`scrolled` 视口角标、底部三行状态 | 核对**世界坐标/平台判定/寻路边**是否正确；`wx/wy` 黄点与台阶是否对齐 |

两个窗口都会在启动 1~3s 内批量打上 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`，日志打印
`[debug] 2 个预览窗口已设为不抢焦点（WS_EX_NOACTIVATE）` —— **如果没这行，说明时序没生效**
（第二个窗晚一两帧才映射出来，见 `_make_nonfocus(need=2)` 的 60 帧重试）。
跑之前先确认游戏窗口仍是前台（Interception 前台发键依赖焦点）。

画面左上角是 HUD，右上角**不再有小地图**。要看小地图就传 `DebugViewer(draw_pip=True)`
（`tools/run_grind.py` 没开这个开关）；拓扑窗的职责已经覆盖"看清拓扑"，画中画只留作
`graph` 缺失时的临时手段。

### 预览窗口的尺寸与字号（C-194 / D-142）

真机验收抓到三个显示问题，都已修，但**下次改绘制代码时别再踩**：

| 现象 | 根因 | 现在的行为 |
| :--- | :--- | :--- |
| 画面被拉长/压扁，字糊成一片 | `WINDOW_NORMAL` 之后不 `resizeWindow`，Win32 后端自己挑 **304×281** 装 **751×422** | `WINDOW_AUTOSIZE`，客户区严格 = 图像尺寸，日志打 `[debug] 预览窗口 751x422（图像 1:1…）` |
| 缩小到 0.55 后 HUD/底条文字读不出 | 画完再整幅缩小，字号一起被缩 | `ui_scale=1/scale` 预放大 UI（字号/线宽/面板/画中画），游戏坐标不动 |
| 画中画上行 `dot nx=…` 看不见 | 它画在信息条**之前**，被黑底条整条盖掉 | 先画底条再写两行：上行 `dot nx/ny`（有 `degraded` 时换橙色原因），下行 `mode/score/off/wx` |

两条硬约束：

1. **`cv2.putText` 画不了中文**（Hershey 无中文字形，只会出方框）。`_put()` 现在统一
   `ascii/replace`，中文会变成 `???`。叠加层上的文字**一律写英文/数字**，
   中文信息留在日志里（例：`hp: 16% mp: 38% (uncalibrated)`）。
2. **`ui_scale` 只放大 UI，不动游戏坐标**。新增绘制元素时，尺寸走 `_uix()`、文字走 `_put()`
   （它会自己乘系数），位置用原始像素——两者别混。

### `[control] tick` 读数要跟 `capture` 一起看（C-194 实测）

同一天两轮 120s 实跑，`tick` 与 `capture` 同向变化，差了一个数量级：

| 轮次 | `capture` 均值 | `tick` 均值中位 | `tick P95` 中位 | `>30ms` |
| :--- | :--- | :--- | :--- | :--- |
| C-192（10:47） | **20.4ms** | 4.6~7.9ms | 62~74ms | 4.7~6% |
| C-194（11:29 带预览） | **3.7ms** | 1.34ms | 1.70ms | 0.45% |
| C-194（11:32 无预览） | **3.5ms** | 2.29ms | 1.67ms | 1.52% |

事后单独测抓图 40 次：均值 **3.08ms**、p95 **3.73ms**、最大 8.93ms，**没有一次 >15ms**，
即 20ms 那种慢抓图**复现不出来**。所以：**看到 `tick P95` 上百毫秒，先看同一行 `[vision] capture=` 是不是也涨了**——
涨了就是抓图（GIL/窗口渲染）在拖，不是控制线程本身的问题。别直接把两天的 `tick` 数值放一起比。

### 诊断工具不再写死客户端路径（C-194 / D-143）

`move_probe / check_locator / replay_grind / walk_trace / live_static_test / export_mob_frames /
analyze_minimap_period / audit_down_jump` 过去都写死 `LXX\BeiDou-Client`（本机不存在），一跑就崩。
现在统一走 `offline_maps.first_client_root()` / `first_map_root()`（`cfg=None` 时读 `config.json: client_root`）。
**新加工具请直接调这两个函数，或 `load_map_dict()`**；`test_offline_map_load` 组 F 会扫描并拦住硬编码。

> 顺带确认：**非管理员**下 Interception 驱动仍能驱动角色（实测按住 right 0.8s 位移 116px），
> 所以普通权限终端就能实跑；但**游戏窗口必须是前台**（前台发键依赖焦点）。


| 位置 | 内容 | 什么时候看 |
| :--- | :--- | :--- |
| 左上 HUD | `state / fps`、`platform`、`world + locate_ok`、`hp/mp`、`minimap: <mode> score=… matched=… kf=…`、`anchor: <source> <score>`、`PATH`、`keys` | 一眼判断链路是否降级：`score` 掉到 0.6、`matched=0`、`kf=extrap` 三个都是坏信号 |
| 锚点旁 | `nametag_fast 0.96`（≥0.70 黄）／`hat 0.62`（<0.70 橙） | 橙色说明在使用帽子兜底或贴边兜底，不是正常铭牌 |
| 拓扑窗主体 | 绿色台阶线段（真实坡度）、橙色梯 / 黄绿绳 + `L#`/`R#`、中点 `#id` | 平台被合并/拆错、梯绳上下端连错，一眼可见 |
| 拓扑窗高亮 | 当前平台**黄**、目标平台**品红**、玩家**白十字+圆点**（旁边写 `wx,wy`） | 黄点不在黄线上的平台 = 平台判定/`foot_offset` 有问题 |
| 拓扑窗动作边 | 橙黄虚线箭头 `T`(trigger_x) → `L`(landing_x)，中点写 `JUMP_RIGHT` 等 | 判断"这条边是不是往反方向跳"、"落点是否在目标平台内" |
| 拓扑窗右上（仅 `scrolled`） | canvas 缩略 + 青色 `view` 视口框 | 超高地图（魔法密林 140×320）看视口是否跟着纵向滚动走 |
| 拓扑窗底部 | `mode/score/kf/deg`、`wx/wy/plat/target`、`PATH <state> <action> #a->#b T=… L=…` | 定位降级、世界坐标是否跳、`PathFSM` 卡在哪个动作 |
| 老画中画（`draw_pip=True`） | 小地图放大 + 黄点 + `dot nx/ny` + 视口框 | 只在没传 `graph` 时用；拓扑窗已覆盖它的大部分信息 |
| 全屏 | 灰色 `bounds` 竖线、品红 `fence_lo`/`fence_hi`、绿色 `patrol`、绿框 `attack_box`、青色 `锚点→目标` 连线 | 走位是否被围栏卡住、巡逻目标是否在安全带内 |
| 虚线框 | `P` 青 = 只屏蔽人物，`M` 橙红 = 只屏蔽怪物，`P M` 紫 = 都屏蔽 | 换分辨率后看屏蔽区有没有挪错位置 |

**性能**：预览**不再二次抓图**（D-141）。主循环复用 `vision.latest_frame()`
（C-173 就有那份引用），`latest_frame_age() > 0.5s` 才跳过提交。干跑 6s 对照：
无 viewer **135 帧** / 带 `--debug-video` **133 帧（-1.5%）**；
绘制本身 1366×768 中位 **4.5ms**（在独立 18FPS 线程里，不占视觉/控制线程）。

**排查"拓扑窗空/不出现"**：

| 现象 | 先查什么 |
| :--- | :--- |
| 根本没有 `topo` 窗 | `DebugViewer(topo=True)`（默认）且 `preview=True`；`stop()` 日志应有 `topo_frames>0` |
| 窗在但只有一行 `no PlatformGraph` | `DebugViewer(graph=...)` 没传（`tools/run_grind.py` 已传 `graph=graph`） |
| 窗在但台阶很少 / 位置错 | 该图 `maps_offline.json` 缺 `foothold` → 用 `tools/whereami.py` 对照 `#id` |
| 玩家点不画 | `snap.world_x/world_y` 为 None（`locate_ok=False`）或落在 `world_bounds` 外 |
| 底部 `mode=- score=0.00` | `Snapshot.minimap is None`：5Hz 定位分支没走到（`find_player_dot` 没找到点 / `inner_box` 判定失败），与叠加层无关 |

**排查"主窗右上角没有小地图了"**：这是 C-199 的**预期行为**（`draw_pip` 默认 False）。
需要时用 `DebugViewer(draw_pip=True)` 或 `extra={"draw_pip": True}` 显式打开。

## 3. 接手后的第一步

> 所有命令用 `.venv\Scripts\python.exe`，工作目录 = 项目根。游戏窗口必须**可见**（WGC 抓屏）。

### 第零步（2026-12-06 迁移到新机后先做）：确认环境没退化（约 3 分钟）
```powershell
.venv\Scripts\python.exe -V                                  # 必须是 3.12.x（不要用系统默认的 3.13）
.venv\Scripts\python.exe -m unittest discover -s tests       # 期望 Ran 129 / OK（skip 7；C-279 起）
node --check web\static\app.js                               # 期望 exit 0（旧机没装 Node，这一项一直没验过）
.venv\Scripts\python.exe tools\scan_boundaries.py            # 期望「结论：全部通过」8/8（C-277 起，Step 1 门禁）
```
- 三条门禁的含义：`unittest` 覆盖逻辑回归；`node --check` 管前端语法；`scan_boundaries` 管
  **双机架构边界**（零本地 Win32 合成输入 / 零本地抓屏 / 零 `ReadProcessMemory` /
  SHM 只 `create=False` / 采集与视觉入口 `cv2.setNumThreads(1)` / HID `try-finally release_all`）。
  **动了 runtime 代码就重跑 scan_boundaries**，`tests/test_boundary_scan.py` 也会顺带跑它。
- **地图口径复核（C-277）**：缓存 5 张图应全是怀旧服口径
```powershell
.venv\Scripts\python.exe tools\diff_map_sources.py --all-cached   # 期望 5/5 一致
```
- **角色/UI 冒烟（C-277）**：不需要游戏，喂一张实机帧即可
```powershell
.venv\Scripts\python.exe tools\grab_frame.py --out logs\_probe\shot.png      # 有游戏时抓一张
.venv\Scripts\python.exe tools\verify_player_stack.py --frame logs\_probe\shot.png
# 期望：铭牌 matched=True anchor=(…) score≈1.000；屏蔽区 ad_banner_and_quest→拒绝 / skill_grid→命中
.venv\Scripts\python.exe tools\calibrate_status_bars.py --frame logs\_probe\shot.png          # 只看
.venv\Scripts\python.exe tools\calibrate_status_bars.py --frame logs\_probe\shot.png --write  # 写回 config
```
- **多角色（C-278）**：
```powershell
.venv\Scripts\python.exe tools\run_grind.py --list-profiles          # config ∪ assets/players/
.venv\Scripts\python.exe tools\run_grind.py --player-profile <角色名> --seconds 30 --dry-run --preview
```
  新增角色 = 建目录 `assets/players/<角色名>/`，放 `player_nametag.png`（**必须用本端实机裁图**），
  可选 `hat_left.png` / `hat_right.png` / `best.onnx` / `profile.json`；网页下拉会自动出现。
- **地图分图缓存（C-278）**：`assets/maps/<id>.json` 优先、`maps_offline.json` 兜底
```powershell
.venv\Scripts\python.exe tools\extract_retro_maps.py --source unity --all --field-only --dry-run --limit 40   # 先核对数量
.venv\Scripts\python.exe tools\extract_retro_maps.py --source unity --all --field-only --split               # 全量写分图
.venv\Scripts\python.exe tools\extract_retro_maps.py --source unity --id-min 0 --id-max 199999999 --all `
    --field-only --split --no-name-index --names-dump logs\_names_part1.json                                 # 并行分片
```
- **三份客户端别混**（`STATUS.md` §6 / D-222）：`config.client_root` = 测试客户端 `…\BeiDou-Client`（散装 `.img`）；
  `config.retro_client_root` = `D:\MXD`（V229 打包 wz，**已被所有者清理**）；真正挂机的
  **怀旧服是 `D:\MXD\冒险岛online\mxdclassic`（Unity，地图为 `WZJS` 二进制，已解码）**。
- **新地图取元数据（唯一口径，D-225）**：
```powershell
.venv\Scripts\python.exe tools\extract_retro_maps.py --source unity --map-id 104040000
# 全量 / 限量：--all --limit 20 ；只看看不写：--dry-run ；强制覆盖缓存：--overwrite
```
- 补图命令（测试客户端/打包源，仅在需要 v83 改造版数据时才用；C-274 曾补 211040000 / 101000000）：
```powershell
.venv\Scripts\python.exe tools\extract_retro_maps.py --client-root "C:\Users\admin\Desktop\TLZ\BeiDou_Shapes_v4_Release\BeiDou-Client" --map-id 101000000
.venv\Scripts\python.exe tools\extract_retro_maps.py --client-root D:\MXD --source wz_pack --map-id 211040000   # 打包源
```
- 双机链路自检（不需要游戏）：先起 agent，再让控制机连它
```powershell
.venv\Scripts\python.exe tools\host_agent.py --source pattern --inject log --token t --port 8765 --seconds 30
.venv\Scripts\python.exe tools\run_grind.py --capture-source tcp --input-sink tcp --net-host 127.0.0.1 `
    --net-port 8765 --net-token t --dry-run --seconds 8 --map 104040000 --offline-only --no-yolo
```
  期望：`[双机] 帧源=tcp … 首帧=…`、`[输入] driver=tcp`、视觉帧数百、**退出码 0**、agent 侧逐条打印键事件。

### 第一步（2026-11-30 起，按这个走）：定点跑一次，确认链路没退化（约 3 分钟）
```powershell
.venv\Scripts\python.exe tools\whereami.py --target 6          # 只读：我在哪层 / 去 #6 几条边
.venv\Scripts\python.exe tools\run_grind.py --home-pid 6 --grind-mode patrol --seconds 120 --preview
```
期望：日志先出现 `[recover] 平台 #X ≠ #6 → PathFSM 回位`，上到 #6 后有 `已回到原平台 #6`，
之后整段 `末态 ATTACK / 平台=6`，**没有** `走位停滞` 刷屏、**没有**再次 `平台 #1 ≠ #6`。
出现 `走位停滞` 连续 3 次以上 → 用 `tools\move_probe.py --dir left|right` 先分清是"人没动"还是"坐标没变"。

**本轮（C-166 / D-125）要额外盯两行日志**（都要 `--debug-video` 留证）：
- `[anchor] ...`：正常只该偶发 `accept_jump`；若 `hold_jump` 或 `reset_miss` 频发，说明锚点在
  "锁错人 ↔ 丢失"之间来回，需要 dump 帧（铭牌 peaks 数 >1 的帧）再判是铭牌太像还是搜索窗太小。
- `[locate] 滚动视口匹配接管 ... score= margin= hint= stable=`：**第一次真接管**就靠这条线确认；
  `hint=Y` 表示是位移先验把歧义峰甩开的，`stable=Y` 表示靠连续一致确认，`margin≥0.15` 表示单帧就够稳。
- `[locate] 接管平台 pid a→b … cands=[…]`（C-168）：正常**不该**再出现 `a→None`；
  若出现 `（held 沿用）` 说明 y 暂时偏出 60~110px（跳跃/落地瞬间），属预期；
  若 `cands` 里 `#6` 与 `#7` 的 `r=` 都在 60 上下抖动，就是层距 64px 的边界效应，看 `held` 是否生效。
- `[platform] pid a→b`：`_platform_now` 的翻层记录。**掉层只认这一条**，`b` 必须是真的下一层；
  频繁 `6→7→6` 说明滞回没生效（把 `hold`/`hysteresis` 上报）。
- `[pathfsm] DOWN_JUMP 确认窗到期但已下移 …px → 交 VERIFY`：浅落差正常路径（以前这里是"补跳"）；
  若又看到 `连续 2 次未下落`，先用 `tools/audit_down_jump.py --only <from>` 确认边几何，
  再 `tools/whereami.py` 看真实 y。

**跑完后如果游戏还在"自己动"（某个键被一直按、鼠标一直点）**：先跑
```powershell
.venv\Scripts\python.exe tools\release_stuck_keys.py --check     # 只读：看哪个键是 down
.venv\Scripts\python.exe tools\release_stuck_keys.py             # 止血：全部键 + 鼠标发 KEYUP
```
- `--check` 显示"无卡键"但游戏还在动 → **不是粘键**，先 `Get-Process | ? {$_.ProcessName -match 'python|pythonw'}`
  确认没有残留进程；进程也没有就是游戏客户端内部状态（内挂/自动），按一次对应功能键或重启客户端。
- `--check` 显示某键 down，止血后仍 down → 有进程在持续按下它，按上面的进程命令找出来 kill。
- 事故成因与修法见 **D-127 / C-172**（全表 KEYUP 兜底 + `close()` + `finally` 逐段兜异常）。

### 本轮验收（C-207/C-208 / D-157/D-158）：四类核心缺陷闭环 + 低分定位死锁 + 弹窗自卫

**接手先读这一节**——上一轮（2026-12-04）把 `logs/_run_c205g.log` 点名的四类问题修完，
实机验收被两个新问题挡了两轮，最终 `logs/_run_c208b.log` 有效验收通过。

**改动一览**（细节见 STATUS C-207/C-208 与 DECISIONS D-157/D-158）：
- `platform_graph.py`：`seam_peers()` / `walk_siblings()`（接缝兄弟 = 同一可行走域）
- `path_fsm.py`：走位滞后补偿、起跳前刹车、起跳未触发确认+重按、落点兄弟容差
  `VERIFY_SIBLING_DY=26`、爬升落点辨识、寻路三层缓存（90ms→6.2ms）、相位耗时埋点
- `climb_fsm.py`：视野绳反锚定（`_world_bias`）三档互信、HOLD 丢帧容错（6s 盲收尾）
- `grind_bot.py`：绳索感知线程补绑 `_bind_climb_sensing()`、控制 tick 分段计时
- `minimap_locator.py`：低分 + prior + 平台残差 ≤60px → 低置信放行（**反闭环死锁**，C-208 核心）
- `tools/dialog_guard.py`：NPC 弹窗自动检测+ESC（游戏弹窗每约 2 分钟自动弹，80s 实测必中招）

**复测命令**：
```
.venv\Scripts\python.exe tools\dialog_guard.py --once --thr 200 --ratio 0.40
.venv\Scripts\python.exe tools\dialog_guard.py --thr 200 --ratio 0.40   # 常驻守护
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --map 101000000 --home-pid 87 --seconds 80 --preview
```

**验收基线（对照 `logs/_run_c208b.log`）**：
- 世界坐标全程可用：`位置=(-361,164) 平台=1`（不再是 `(0,0)` / 卡 RECOVER）
- 边完成 ≥5：`2→3`×3、`1→2`×2；`WALK 平台辨识抖动 #1↔#2↔#3 / #1↔#5` 不触发重规划
- `以视野绳为准并反锚定：世界 x 修正 -417px/+751px`（不再盲信漂移世界坐标）
- `落点偏差 … 起跳wx=(计划…) Δ=… 空中漂=…`：过冲从单向 -31~-48px 收敛为 -52~+37 双向小量
- `寻路耗时 8.6~13.5ms`（40Hz 预算 25ms）；tick 均值 ≤2.5ms、>30ms 仅启动期 ≤2 次/300
- 离线回归 8 套件 135 项全绿

**下一轮待办（按优先级）**：
1. `WALK 偏离 #3→#1`（x≈1011~1063 目标 920）：真偏离还是兄弟漏判待查（#3↔#1 dy=92 真台阶）。
2. `VERIFY_SIBLING_DY=26` 覆盖不了 `#2↔#3` 斜坡在某些 x 处表面差 29px——建议提到 32~36。
3. `JUMP_UP` 起跳未触发（Y幅度=0px）在 VERIFY 才暴露 1 次（stage5 应拦未拦）——查记录窗口。
4. 弹窗自卫正式集成：`dialog_guard.py` 检测逻辑并入 VisionWorker 或重连 FSM。

### 本轮验收（C-206 / D-156）：实时预览改成「配置驱动 + CLI 三态覆盖」

**背景**：测试阶段每轮都要手敲 `--preview` 才弹调试双窗，忘了就整轮无画面；而正式挂机 / 以后接 UI
又必须能一键关掉（多窗渲染抢帧、挡视线）。要求：默认弹、可被命令行临时覆盖、以后 UI 只改一项配置。

**改了什么**：
1. `config.json` 顶层新增 `"preview": true`（**唯一的默认值**；UI / 正式挂机改这一项即可）。
2. `run_grind.py`：`--preview` / `--no-preview` 进同一个 `argparse` 互斥组，
   `dest="preview"` + `store_true`/`store_false` + `default=None`（`None` = 两个都没传）；
   同传直接 `error: argument --no-preview: not allowed with argument --preview`（退出码 2）。
3. 新增 `resolve_preview(cli_preview, cfg) -> (enabled, 来源)`：`None` 走
   `bool(cfg.get("preview", True))`，否则 `CLI --preview` / `CLI --no-preview`。
   **不能写 `cfg.get(...) or True`** —— 显式 `false` 会被吞成 `true`。
4. 闸门 `if preview_enabled or args.debug_video:`，但 `DebugViewer(preview=bool(preview_enabled))`
   —— 「只录不弹」（`--no-preview --debug-video`）成为可用组合。
5. `[预览] 实时双窗预览=开/关（来源：…）` 前移到**读配置之后、任何初始化之前**：
   客户端没开时也会先打这一行（C-205 那轮 `没找到游戏窗口` 一退出，末尾日志根本看不到）。
6. 参数表从 `main()` 抽成 `build_parser()`，`main()` 只剩 `args = build_parser().parse_args()`
   —— 让单测断言**真实**参数表，而不是复制一份会漂移的 test parser。
7. `tools/start_grind.ps1`：`$GrindArgs`（`ValueFromRemainingArguments`）本就原样透传
   （已实测 `--no-preview` 不会被 PowerShell 当命名参数吃掉），补 `Get-PreviewText()` 在菜单和
   `[启动]` 后打印当前预览状态与来源，菜单加一行「想临时关掉预览就带 `--no-preview`」。

**离线（不需要游戏，约 3 秒）**：
```text
.venv\Scripts\python.exe tools\test_preview_switch.py    # 25 项 配置默认 / CLI 覆盖 / 互斥报错 / 闸门
```

**干跑（不需要按键；客户端窗口要开着才会走到建窗那一步）**：
```text
:: 1) 什么都不传 → 跟随 config.json（当前 true）→ 弹双预览窗
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --dry-run --seconds 10

:: 2) 强制关 → 静默不弹窗（日志「关（来源：CLI --no-preview）」）
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --dry-run --seconds 10 --no-preview

:: 3) 强制开（哪怕 config.json 改成 false）
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --dry-run --seconds 10 --preview

:: 4) 同传 → 直接报错退出 2
.venv\Scripts\python.exe tools\run_grind.py --preview --no-preview --dry-run
```
启动日志第一行应分别是：`[预览] 实时双窗预览=开（来源：config.json）` /
`关（来源：CLI --no-preview）` / `开（来源：CLI --preview）`。

**已验证（不需要游戏窗口的部分）**：上述 4 条在 `--no-yolo --dry-run` 下实测日志与退出码符合预期
（互斥用例 `run_grind.py: error: argument --no-preview: not allowed with argument --preview`）。

**未验收（需游戏窗口）**：「真的弹出两个窗（主界面 + 拓扑）」这一步——本轮客户端未开窗，
`run_grind` 在 `[失败] 没找到游戏窗口` 处 `return 2`。窗口恢复后跑上面第 1 条，肉眼看双窗即可。

### 本轮验收（C-205 / D-154 / D-155）：魔法密林底层循环已破 —— `边完成 0~1→4`，从 `#1` 爬到 `#11`（**已验收**）

**背景**：C-204 之后底层仍有两个死结。① 爬绳 `绳底差 34px ≤45 → 站立抓` 抓空后连抓 6 次
（24s 白烧）；② `5→4` 判"已落地"后 0.2s 又 `WALK 偏离原平台 #4 -> #1` —— 人还在空中。
进一步实测（`logs/_run_c205d.log`）发现第三层：`#5` 的 `takeoff_x=334` 距右沿 `359` 只有
25px，WALK 惯性还要滑 ~45px ⇒ 角色冲出边缘掉进 `#5`/`#4` 之间 17px 的缝；
而 `#5` 其实是 **834px 长、高差 181px 的斜坡**（节点 `y=87`，`surface_y_at(353)=268`），
规划层用节点 y 把"上跳 130px"看成"下跳 29px"，可跳跃顶点只有 **77px**。

**改了什么**：
1. `climb_fsm`：`stand_grab_gap` 45→**18**；抓空后**强制转起跳抓**；扫绳加 **40px 预算**
   + 越扫越远自动反向 + 预算耗尽 `abort`；`grab_retry` 6→3。
2. `path_fsm._land_diag()`：落地 = 平台 id + 贴面残差 ≤**45px** + Y 在 **0.30s** 窗内幅度
   ≤16px；`VERIFY` 里 `pid==want` **必须真落地**才算边完成，超时 1.6s 且带人话原因。
3. `path_fsm._next_edge()` / `_clamp_takeoff()`：起跳点夹进平台「边界内 **50px**」
   （DROP 边不夹、窄台不夹）。
4. `path_fsm._feasible()` / `_jump_reach_ok()`：可达性一律用**真实 `surface_y_at`**；
   起手前再复核一次，不可达就 `JUMP 起手取消` 立刻重规划。

**离线（不需要游戏，约 15 秒）**：
```text
.venv\Scripts\python.exe tools\test_climb_grab_mode.py   # 15 项 gap=34 必须起跳抓 / 抓空后强制起跳
.venv\Scripts\python.exe tools\test_land_confirm.py      # 12 项 空中不完成边 / 残差 & 0.30s 窗
.venv\Scripts\python.exe tools\test_dj_guard.py          # 12 项 下趴起手取消 + 不粘 down
.venv\Scripts\python.exe tools\test_takeoff_clamp.py     #  9 项 起跳点夹紧 / DROP 不夹 / 窄台不夹
.venv\Scripts\python.exe tools\test_jump_reach_guard.py  # 16 项 斜坡高差拦截 / landing_x 用 surface
.venv\Scripts\python.exe tools\test_climb_scan.py        # 18 项 扫绳预算 & 止损
```

**实机**（窗口在前台；跑完看这几行）：
```text
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --map 101000000 --home-pid 87 --seconds 80
```
- `[pathfsm] 边完成` **≥ 4**（本轮实测 `2→3` / `1→5` / `5→11` / `11→19`）；
- `[结束] 位置=` 的世界 y 应**明显小于 164**（本轮 `(622,-491) 平台=11`；改前一直卡在 164）；
- **不应再出现** `[pathfsm] 边完成 5→4` 紧跟 `WALK 偏离原平台 #4 -> #1`；
- **不应出现** `[climb] 扫绳 #6`（预算已收到 3 次，且会 `中止 扫绳 3 次仍未抓住`）；
- `[pathfsm] DOWN_JUMP` 系列应为 **0 行**（本轮 0 次，不再原地下趴）；
- 允许出现、但要看次数的：`JUMP 起手取消（目标高 …px > 跳跃顶点 77px）`（说明可达性拦截在干活）。

**仍未解决（下一轮）**：① 上层窄台 `#1/#2/#3` 之间走位连续偏离 4 次（`x=1151 目标=1100`
一类横跳，属走位阻尼）；② `19→25` 与 `11→21` 爬绳各失败 1 次（抓绳吸附，非定位问题）。

### 本轮验收（C-204 / D-153）：黄点冻结误判治理 —— 定位失败 84→0（**已验收**）

**背景**：C-203 的三层护栏上线后第一次实机跑就暴露"第 3 层反噬"——`[locate] 黄点冻结判定`
5 次全部发生在 `[climb] HOLD rise=0px`（爬绳抓空）与 `[pathfsm] 走位停滞`（撞墙）期间，
那一刻 `候选=1`（**整帧只有玩家自己那一个黄点**）。把唯一正确的点拉黑，只会让 dot 在
63/100 两个像素位之间跳（≈600 世界 px），爬绳子拿着这个坐标去对准不存在的绳位。

**改了什么（都在 C-204）**：
1. `find_player_dot` 新增 `last_candidate_count` / `last_candidates`（模块级，零开销）；
2. `VisionWorker._track_dot_freeze()`：`候选 < 2` 一律不判冻结、不写黑名单，并复位静止计时；
3. `VisionWorker.run()` 的「世界坐标连续 8 次相同 → 清偏移缓存 + 黄点先验」：加
   `_scene_diff ≥ 8` 前置条件；且**独苗时只清偏移缓存、不清 `prev_dot`**；
4. 日志补 `候选=N` / `全部候选坐标` / `scene_diff`，下次不必先写脚本；
5. `tools/diag_player_dot.py`：`cv2.imwrite` 在**中文路径**下静默失败 → 改 `imencode + tofile`。

**离线（不需要游戏，约 10 秒）**：
```text
.venv\Scripts\python.exe tools\test_loc_freeze.py       # 42 项（新增：独苗不拉黑 / 候选 0 / 多候选才拉黑）
.venv\Scripts\python.exe tools\test_minimap_modes.py    # 96 项
```

**实机**（窗口在前台；跑完看这四行即可）：
```text
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --map 101000000 --home-pid 87 --seconds 80
```
- `[结束] 定位失败=0` ← **本轮核心指标**（C-203 那次是 84）；
- 不应再出现 `[locate] 黄点冻结判定`（出现时必须看同行的 `候选=`：独苗不该判）；
- `[vision] 世界坐标连续 8 次` 只在 `scene_diff ≥ 8`（画面在滚）时才允许出现；
- `走位停滞` / `边 ... 拉黑` 应为 0。

**颜色事实（回答"要不要收紧 HSV"）**：本客户端小地图 玩家=**黄**(H≈30, BGR≈(3,223,205))、
NPC=**纯绿**(H≈60, BGR≈(0,217,1))、传送点=**青**(H≈96)，面积都是 24（5×5）。
现有 `[24,42]` 已天然排除 NPC，**不要收紧**；真正会骗人的是纯黄场景装饰（黄花/黄沙），
只能靠动态黑名单，而动态黑名单必须只在"确实不是角色"时启用（就是 C-204 这三道闸）。

**仍未解决**：爬绳抓空 —— `[climb] 绳底差 34px ≤45 → 站立抓` 之后 `rise=0px`，1.6s 后换下一条。
世界 y 来自滚动匹配（不依赖黄点）、`rise` 读数可信 ⇒ 属爬绳系统独立问题（不是定位）。
80s 结束停在平台 #1，`边完成 4`。

### 本轮验收（C-203 / D-152）：城镇 NPC 黄点导致的"定位锁死"——三层护栏

**背景**：`#5→#87` 卡住的真因不是拓扑，而是**世界 x 冻结**（真机 `-152` 卡 40s+，
屏幕锚点 674→754 正常移动）。城镇小地图把 NPC 也画成黄点（同色同尺寸），
`find_player_dot` 的 `prev` 连续性一旦粘上去就帧帧"成立"。

**先跑离线（不需要游戏，约 8 秒）**：
```text
.venv\Scripts\python.exe tools\test_minimap_modes.py    # 96 项（新增组 I/J：多黄点模拟 + NPC 投影）
.venv\Scripts\python.exe tools\test_loc_freeze.py       # 37 项（冻结检测 / 重置请求 / PathFSM 护栏 / life 坐标）
```

**实机（游戏窗口必须在前台、非最小化）**：
```text
.venv\Scripts\python.exe tools\diag_player_dot.py --map 101000000 --frames 3
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --map 101000000 --home-pid 87 --seconds 80
```

**看什么**：
1. `[小地图] 静态 NPC 排斥点=28 个（半径 4.0px，来自地图 life 节点）` —— 启动即确认源头接上了；
2. `[locate] 黄点冻结判定：有移动指令但 1.0s 零位移 dot=(x,y) → 加入排斥黑名单 TTL 8s`
   —— 这条出现的次数就是"假点被抓住"的次数，**理想是 0~2 次**（说明静态排斥已经挡掉大部分）；
3. `[pathfsm] 连续 N 条不同边都在 world=(x,y) 零位移失败 → 判为**定位冻结**，回滚这些假失败`
   —— 出现说明第 3 层兜底生效，**此时不应再有 `边 ... 拉黑`**；
4. `[locate] 收到重置定位请求（pathfsm 连续失败@x,y）→ 拉黑当前黄点` —— 与第 3 条成对出现；
5. ~~`diag_player_dot.py` 候选表的 HSV 对比~~ —— **已实测（见 C-204）**：本客户端 NPC 是纯绿
   `H≈60`、玩家是黄 `H≈30`，现有 `[24,42]` 窗口已天然排除 NPC，**不需要收紧阈值**。

**已确认的坑**：
- `_extract_life` 原来只返回 `{"id"}`，把 `life` 的 `x/y` 丢了 → 已修为 `{"id","x","y"}`；
  旧 `assets/maps_offline.json`（104040000 / 105040304）里仍是旧格式，**这两张图走离线 JSON
  时 NPC 排斥为空**（动态黑名单照常工作）；需要时重跑 `tools/map_pipeline.py` 重新导出。
- `scrolled` 投影依赖 `_last_offset`，首帧（尚未定位）不排斥，暴露窗口 ≤0.2s。

### 本轮验收（C-202 / D-151）：魔法密林底层爬升 —— 已通 `#1→#5`，卡在 `#5→#4`

**先跑离线（不需要游戏，约 5 秒）**：
```text
.venv\Scripts\python.exe tools\test_climb_scan.py           # 18 项：gap 口径/站立抓/单向扫绳/rise_now 回归
.venv\Scripts\python.exe tools\test_climb_visual_guard.py   # 10 项：视觉绳可信度/到顶判定
.venv\Scripts\python.exe tools\test_path_fsm.py             # 可离线复现 (5,4,'JUMP_RIGHT') 失败
```

**再跑真机（单边爬绳，90 秒）**：
```text
.venv\Scripts\python.exe tools\run_grind.py --no-yolo --map 101000000 --home-pid 5 --seconds 90
```

**成功长这样**（`logs/_live_to5i.txt`，11:19:01–11:19:04）：
```text
[climb] 起跳完成（y0_world=164.38...）→ HOLD
[climb] HOLD t=1s rise=144px（瞬时 +144）... wy=20.5
[climb] 到顶（爬升 176px ≥ 绳长 194×0.85）→ TOP_HOLD
[climb] TOP_HOLD 1.06s 到位（平台 #5，y 稳定）→ VERIFY
[climb] 静置检查：平台 1→5 ok=True
[pathfsm] 结束 ok=True 步数=1
```

**要盯的异常**：
- `[climb] 抓空（…）→ 扫绳 #N 单向（残差 ±NNNpx）往 left/right NNNms` 连续 6 次仍 `ok=False`
  → 该绳横向偏差超过 ±180px，调 `ClimbCfg.scan_step_sec` 的上限（现在夹 0.28s≈67px/步）。
- `[climb] HOLD t=…s rise=NNpx（瞬时 +0）` 一直不动且 `wy` 恒定 → 位置定位冻结，
  看有没有 `[vision] 世界坐标连续 8 次完全相同`；本图横向若冻结，`find_player_dot.max_jump`
  （现 10）要再收紧。
- `[pathfsm] 走位停滞第 N 次（x=… 目标=…）` 刷屏且 x 不变 → 世界 x 没更新，**当前未解决**。
- `[bounds] 长平台 2761px 超屏 → 裁到 [0,1366]` 是本图正常现象（`#1` 跨度 2762px），不是故障。

**已知未完成**：`#5→#87` 的第一步 `(5,4,'JUMP_RIGHT')` 走不出去。下一步排查顺序：
① `tools/test_path_fsm.py` 里复现（`失败计数 {"(5,4,'JUMP_RIGHT',None)":3}`）；
② 确认这张图的小地图横向是否真的无法定位（窗口宽 179 == canvas 宽 179，没有滑窗余量）；
③ 若确实无解，考虑用"屏幕锚点位移 + 平台边界投射"替代 world_x 做走位闭环。

### 本轮验收（C-199 / D-148）：双窗口 —— 不抢焦点 + 拓扑对齐 + 不拖帧

**先跑离线（不需要游戏，2 秒）**：
```text
.venv\Scripts\python.exe tools\test_debug_overlay.py   # 101 项：组 I 覆盖双窗/拓扑/降级/不抢焦点时序
```

**真机（游戏窗口可见，约 30 秒）**：
```text
# 1) 双窗同开：主窗看屏幕空间，topo 窗看拓扑
.venv\Scripts\python.exe tools\run_grind.py --preview --dry-run --seconds 20
# 2) 只录主窗（确认录像里没有 topo 窗、也没有右上角画中画）
.venv\Scripts\python.exe tools\run_grind.py --debug-video logs\dbg_dual.mp4 --seconds 20
```

**要盯的日志与画面**：
- `[debug] 拓扑底图预渲染 520xNNN（23 平台 / 8 梯绳，X.Xms）`：只应出现 **1 次**（换图/换 `graph` 才会再出现）。
  每帧重印 → `_topo_canvas()` 的失效键没命中。
- `[debug] 预览窗口 WxH ... + 拓扑窗 520xNNN`：两个窗都建出来了。
- `[debug] 2 个预览窗口已设为不抢焦点（WS_EX_NOACTIVATE）`：**这条必须出现**；
  只有 1 个 → 第二个窗没被枚举到（看是否有别的可见窗抢了 hint 匹配）。
- `[debug] 可视化线程结束 frames=… topo_frames=…`：`topo_frames` 应与 `frames` 同量级（差 1~2 帧正常）。
- 画面：主窗右上角**无画中画**，`attack_box`/怪物框/屏蔽区上沿完整；topo 窗里白十字压在当前平台（黄）线上，
  浅色 `#id` 与游戏里 `whereami` 报的平台一致；`PATH ... T=`/`L=` 与箭头落点对得上。
- 焦点：运行中鼠标点一下 topo 窗，游戏**不应**失去前台（`[control]` 仍在发键、角色仍在动）；
  Alt+Tab 列表里**不应**出现这两个窗（`WS_EX_TOOLWINDOW`）。
- 帧率：`--preview` 与不带预览各跑 20s，视觉 FPS 差应 < 3%（拓扑绘制在独立线程，实测 0.35ms/帧）。

### 本轮验收（C-198 / D-147）：跨层跑图 —— 位置寻路 + 落点核对是否真的闭环

**先跑离线（不需要游戏，30 秒）**：
```
.venv\Scripts\python.exe tools\test_path_fsm_hop.py        # 31 项：位置寻路/切层惩罚/偏离重规划/分级脱困/护栏/提前 VERIFY/快速失败/落点偏差
.venv\Scripts\python.exe tools\test_path_fsm_sim.py        # 旧仿真（含失败拉黑）
.venv\Scripts\python.exe tools\test_path_fsm_downjump.py   # 下跳闭环
```

**真机（游戏窗口可见，约 4 分钟）**：
```
# 1) 先确认"我在哪层 / 目标层几条边"
.venv\Scripts\python.exe tools\whereami.py --home-pid 1
# 2) 跨层跑图：任意目标平台（示例 #12，按 whereami 给出的可达目标换成实际值）
.venv\Scripts\python.exe tools\run_grind.py --home-pid 12 --grind-mode map --seconds 180 --preview --debug-video
# 3) 观察跨层往返（同一段路走两遍，第二遍应更快、无重复失败）
.venv\Scripts\python.exe tools\run_grind.py --home-pid 1  --grind-mode map --seconds 180
```

**要盯的日志（每行都对应一个新增的闭环规则）**：
- `[pathfsm] 规划 #a→#b：N 步 ...`：**边序列里不该出现"先上跳再下跳回同一层"**。
  出现 → 切层惩罚不够（`path_layer_switch_penalty` 调大 0.1~0.2 再看），或该图 `x_min/x_max` 有错。
- `[pathfsm] WALK 偏离原平台 #a -> #b（持续 0.1~0.3s）→ 立即重规划`：**正常偶发**（被打飞/真掉层）。
  同一段路刷屏 → ① 调大 `path_walk_off_sec`；② 查 `[platform] pid a→b` 是否也在抖（标定/滞回问题）。
- `[pathfsm] 走位停滞第 1 次 ... → 松键短停重对齐（不盲跳）`：可以出现；
  紧跟 `连续停滞 2 次 → 方向+小跳` 说明确实有障碍（箱子/台阶），**不该再出现"跳上箱子后继续走"**。
- `[pathfsm] 已落到目标平台 #x（0.xxs）→ 提前 VERIFY` / `已落到实体平台 #x 且 Y 站稳`：正常；
  期望 `JUMP_VERIFY` 的 0.55s 很少被等满。
- `[pathfsm] 边失败 ... 落点不符（期望 #a，实际 #b，Y 已站稳 0.2~0.3s）`：这条就是新的快速失败，
  **相邻两次之间应 <1s**（旧实现 ≥2.2s）。若频繁出现同一个 `#a→#b`，是边几何错
  （用 `tools\audit_down_jump.py --only <from>` / `tools\whereami.py` 核 x/y），不是阈值问题。
- `[pathfsm] 落点偏差 <act> #a→#b 预期 [lo,hi] 实际 wx=... 偏差=+Npx（仅诊断）`：
  **不判失败**，只说明 `landing_x` 估得偏；把 `logs/pathfsm_*.jsonl` 里的 `pathfsm_landing_dev`
  汇总后回填 `platform_graph` 的落点模型。
- 结束行 `[pathfsm] 结束 ok=... 偏离=.. 脱困=.. 快速失败=.. 落点偏差=..`：**这四项就是本轮的四条闭环指标**，
  跨层一次成功应为 `偏离 0~1 / 脱困 0~1 / 快速失败 0 / 落点偏差 = 跨层边数`。

**判据**：180s 内到达目标层 ≥1 次、`ok=True`；`tick 最大 < 25ms`（PathFSM 自身只有 0.1ms 级）；
返程不重复踩同一个失败边（`失败计数` 里没有 `>=2` 的同一条边）。

### 本轮验收（C-178~C-180 / D-129）：战斗防抖 + Kalman + Half-Up

先确认游戏窗口**没有最小化**（`IsIconic=1` 时抓不到画面，所有验证都是空的）：

```powershell
.venv\Scripts\python.exe tools\whereami.py --target 6
```

**A. 战斗防抖（目标：`[human] 换向` ≤3 次/10s，基线 47 次/2min）**
```powershell
.venv\Scripts\python.exe tools\run_grind.py --home-pid 6 --grind-mode patrol --seconds 180 --debug-video
```
- 期望 `[control] tick ... 换向被挡=N  lock=? switch=? abort=? cd=? cast=? reach=?`
  - `lock`（hold）应当明显 >0 —— 说明"对侧新怪想折返"被锁住了
  - `cast`（施法锁挡下的换向）在持续打怪时应当 >0
- 期望 `[human] 换向` 总数相比基线（47 次/2min）**下降 60% 以上**
- 期望偶尔出现 `[chase] 追击 right 超预算 2.5s 未进入攻击盒 → 放弃…`（怪在打不到的位置时）
- **失败特征**：`换向被挡` 一直为 0 且换向仍频繁 → 说明 `_approach()` 没进锁分支
  （检查 `config.json` 的 `grind.combat` 是否被覆盖成 0）；`abort` 频繁（>3 次/分钟）→
  预算 2.5s 太短或攻击盒太小，先看 `[state] ATTACK/APPROACH` 的 dx 分布再调

**B. Kalman / 爬绳吸附**
```powershell
.venv\Scripts\python.exe tools\run_grind.py --home-pid 6 --seconds 120 --debug-video
```
- 启动日志应有 `[init] OpenCV 线程数 = 1`（C-180）
- 黄点偶发丢失时 `world_x` 应当"顺着人物朝向缓慢推进"而不是完全冻结；
  日志里 `[locate] 滚动匹配试探` 之后若出现 `degraded=kf_extrap` 即外推生效
- 爬绳时 `world_x` 应当稳定在绳位（吸附半径 26px），不再随滤镜抖动 ±40px
- **失败特征**：`world_x` 在黄点丢失期间**倒退** → `cmd_dir` 没写进去
  （检查 `_publish_cmd_dir()` 是否被 `_hold_dir` 调用；`vision.cmd_dir` 应为 ±1/0）

**C. 回归（离线，改完代码先跑这个）**
```powershell
.venv\Scripts\python.exe tools\test_combat_kalman.py        # 53 项（新增）
.venv\Scripts\python.exe tools\test_perf_paths.py           # 37
.venv\Scripts\python.exe tools\test_platform_resolve.py     # 18
.venv\Scripts\python.exe tools\test_path_fsm_downjump.py    # 4 场景
.venv\Scripts\python.exe tools\test_anchor_locate.py        # 27
.venv\Scripts\python.exe tools\test_scrolled_match.py       # 17
.venv\Scripts\python.exe tools\test_locate_watchdog.py      # 12
```

### 本轮验收（C-184 / D-132）：只读内存对账工具（**仅 tools/，不改主链路**）

目的：把"视觉到底准不准"变成可量化数字 —— 内存里 `CUserLocal + 0x116C/0x1170` 是**精确脚底
世界坐标**，拿它当 ground truth 跟视觉解算比。

```powershell
# 0) 前提：客户端窗口必须已还原（最小化 IsIconic=1 抓不到画面）
#    并且本工具需要管理员权限（实测非管理员时 VM_READ 被拒，err=5）

# 1) 先单独确认内存偏移表对得上当前客户端（5 秒）
.venv\Scripts\python.exe tools\beidou_mem_reader.py --seconds 5 --hz 2
#    期望：x/y 会随走位变化、map=104040000、name=你的角色名、ok=1

# 2) 静止标定（角色站着别动 30s）→ 看 foot_offset_px 建议
.venv\Scripts\python.exe tools\verify_vision_with_memory.py --duration 30 --hz 10 `
    --out logs/mem_verify_static.jsonl

# 3) 走动对账（60s）→ 看移动帧 P95 / 丢锁率 / 慢路径占比
.venv\Scripts\python.exe tools\verify_vision_with_memory.py --duration 60 --hz 20 `
    --out logs/mem_verify_move.jsonl
```

判读：
- `dy` 的**中位数**（有符号）才是偏移量，目标 ≈ `-foot_offset_px`（当前 45）。绝对值那几列
  看的是抖动幅度。
- 报告会给出 `foot_offset_px` / `player_hat_to_feet` 建议值，**只打印不改配置**，人工确认后再改。
- 若内存地图 ≠ `--map`，误差统计直接作废（报告会单独提示）。
- 读不到内存（权限/保护）时视觉侧仍可用：`--no-mem` 只验视觉链路并照常写 JSONL。

**边界（硬性）**：`src/vision/*` 与 `src/engine/*` 永远不 import 读内存模块；
`tools/test_mem_verify.py` 里有扫描断言，谁违反谁测试红。

### 上轮验收（C-181 / C-182 / D-130）：真机第一轮 + 三处连锁 bug

**已经跑过的结果（2026-12-01，`#1` 巡逻 120s × 4 轮）**：

| 指标 | 修前 | 修后 |
|---|---|---|
| 位移（120s） | 230px | 600~1000px |
| `[bounds] 无边界` | 60 次 | 0（改打 `[bounds] 长平台 2237px 超屏 → 裁到 [0,1366]`） |
| `[fence] 目标在围栏外` | 29 次 | 0 |
| `[stuck] 黄点只移动 0.0000` | 6 次 | 0 |
| `[recover] 掉层回位` | 2 次 | 0 |
| chase `abort` | 4 次 | 0 |
| `[control] >30ms` | 1~8/300 | 常态 0/300（P95 1.6~2.2ms） |

**还没验完的（下次接手先做这个）**：
1. **换向次数** 仍 40~51 次/2min。`[chase] 换边 L→R（TTL 1.0s 已过，目标 X dx=...）`
   这行诊断日志是这次新加的，跑一轮数一下：若大多是同一只怪在两侧晃 → 该调
   `switch_margin_px`；若是"两侧真夹击" → 该调 `chase_lock_ttl_sec`，属正常行为不用改。
2. **控制环尖峰** 每 ~300 tick 仍有一次 70~100ms，与视觉线程
   `yolo=41ms + anchor=34ms` 的 GIL 争抢吻合。要真的压到 30ms 以内，得把推理移出
   主进程（multiprocessing），不是调参能解决的。
3. **角色跑出刷怪区**：本轮最后角色走到「冒险岛运营员」NPC 的黑暗区，小地图 UI 直接
   不显示 → `whereami.py` 定位全失败（3351/3351）。**这不是代码回归**，但说明
   "长平台裁剪 + 世界围栏"之后角色能走得更远，存在走出刷怪区的可能，需要回头看
   `_world_fence` 的 margin 是否够。

下次开跑前，先确认小地图还在：
```powershell
.venv\Scripts\python.exe tools\whereami.py --frames 12
```
输出 `[定位] 帧=12/12 失败=0` 才可以继续；若是 `[失败] 定位全部失败`，先把角色走回
刷怪地图再跑。

### 上轮验收（C-173~C-177 / D-128）：性能尖峰 + 慢路径 + 全图切层

先确认游戏窗口**没有最小化**（`IsIconic=1` 时抓不到画面，所有验证都是空的）：

```powershell
.venv\Scripts\python.exe tools\whereami.py --target 6
```

**A. 控制环 tick（目标：最大 <30ms）**
```powershell
.venv\Scripts\python.exe tools\run_grind.py --home-pid 6 --grind-mode patrol --seconds 120 --preview
```
- 期望 `[control] tick 均值=?ms P95=?ms 最大=?ms >30ms=0/N`（每 300 tick 一行）
- 期望 `[path] 绳索感知线程启动（10Hz，复用视觉帧）` 出现一次
- **失败特征**：`最大=300ms+` 且日志里有 `[path] 绳索感知线程启动失败` → sensor 没起来，
  退回同步抓帧；`最大` 只有 100ms 上下 → 只剩转身/跳跃/喝药的同步 tap（可接受）

**B. 慢路径占比（目标：slow <25%，基线 43%）**
```powershell
.venv\Scripts\python.exe tools\run_grind.py --home-pid 6 --grind-mode patrol --seconds 180 --debug-video
```
- 看 `[vision] 均值/P95 ... fast=? slow=? 慢路径占比=?% 提前退窗=?`
- 期望出现 `[locate] 快/慢路径连续 3 次一致（Δ=..px≤20）→ 提前退出滚动匹配窗口`
- 若 `提前退窗=0` 但 `慢路径占比` 仍高：说明快路径一直没和慢路径一致（冻结没真解除），
  这时该查 `[locate] 滚动匹配试探` 的 score/margin，而不是继续调窗口时长

**C. 全图切层（`grind.mode=map`）**
先把 `config.json` 的 `grind.auto_switch.enabled` 改成 `true`（`platforms: []` 表示按图里
长度 ≥120 的平台轮转），再跑：
```powershell
.venv\Scripts\python.exe tools\run_grind.py --grind-mode map --seconds 240 --preview
```
- 期望：打完一层后 `[switch] 12.0s 无目标（平台 #6）→ 走 PathFSM 去 #?`，随后 `[pathfsm] 启动`
- 期望 `[switch] 无可切换平台` **只出现一次**（说明候选池配错/图里只有一层）
- 进入切层后 `[control] tick 最大` 不应再出现 300ms+

**D. 竖版小地图（105040304）**
```powershell
.venv\Scripts\python.exe tools\run_grind.py --map 105040304 --seconds 90 --preview
```
- 只验证"不崩、不静默失败"：日志里 `[vision]` 行有 `slow=` 计数在涨即说明竖版滑窗生效
  （C-174 之前这里恒为 0，因为所有倍率都被宽度检查跳过）

**回归（离线，改完代码先跑这个）**
```powershell
.venv\Scripts\python.exe tools\test_perf_paths.py           # 37 项
.venv\Scripts\python.exe tools\test_platform_resolve.py     # 18
.venv\Scripts\python.exe tools\test_path_fsm_downjump.py    # 4 场景
.venv\Scripts\python.exe tools\test_anchor_locate.py        # 27
.venv\Scripts\python.exe tools\test_scrolled_match.py       # 17
.venv\Scripts\python.exe tools\test_locate_watchdog.py      # 12
```

### 历史步骤（已完成，保留作背景，不要再按它执行）
> 下面第一~第四步是 11-28 的计划，检测层与权重早已落地（见 STATUS C-43/C-146、`models/`）。
> 保留原文只为对照，**不要**当成当前任务。

### 第一步（历史）：确认定位在真机仍然健康（2 分钟）
```powershell
.venv\Scripts\python.exe tools\live_static_test.py 300
```
期望：`平台一致 OK | world_x 标准差 OK | 单帧 P95 OK`，即 300/300 命中、平台 100%、P95 ≤ 8ms。

### 第二步：让外部生成器产出第一份数据集（N-06 / N-16）
用 `YOLOtrain\WZ_YOLO_Suite_v1_7_1_win64\1_启动YOLO训练集生成器.cmd`：
1. `client_root` 先试**我们的** `C:\Users\56993\Desktop\LXX\BeiDou-Client`；失败再退回样例里的 `E:\mxdonline\mxdclassic`
2. 地图选 `103000805`（生成器样例配置就是这张，mobs 与本机一致：`[2110200, 1110100]`）
3. viewport 1366×768、render_scale 1.0、total_images ≥ 900、val_ratio 0.15
4. 产出在 `1_WZ_YOLO_Generator\outputs\`；**把 `data.yaml` 的 `names` 抄进 `YOLO_SUITE.md` §6**

### 第三步：训练（有显卡的机器或本机 CPU 先跑通）
```powershell
python -m yolo_trainer_lab.cli --data <data.yaml> --model yolo11n --profile maple_2d `
    --epochs 60 --imgsz 640 --batch 16 --workers 0 --device cuda:0
```
产物：`runs/<name>/weights/best.pt` + `best.onnx` + `model_meta.json`。

### 第四步：写检测层（N-13）
`src/vision/yolo_detector.py`：`onnxruntime`（默认 CPU，可选 `DmlExecutionProvider`），输出 `MonsterTarget`/`TrackedMob`，套 `config.json` 的 `recognition_exclusion_regions`。

---

## 4. 交接检查清单

- [ ] 已读 `AGENTS.md`，知道红线在哪
- [ ] 已找到或已确认缺失源码（Q-01 有结论）
- [ ] 已完成样本解包审计（`_unpacked/README.md` 存在）
- [ ] 已跑出至少一条真实测量数据（非文档引用）
- [ ] 已更新 `STATUS.md` 的"已完成/进行中/下一步"
- [ ] 新增决定已写入 `DECISIONS.md`
- [ ] 所有不确定项都标了"待确认"

---

## 5. 容易踩的坑（前人经验）

1. **别把设计文档当实现读**：`00`~`08` 里的代码块是伪代码，"为突出算法省略了类型检查、日志、锁和异常处理，不能直接复制运行"（`04` 开头已注明）。
2. **别用 `config.json` 默认值做结论**：运行时覆盖值可能不同，引用必须带来源。
3. **别为"顺滑"放宽时效门控**：那是空挥的根源，属于红线。
4. **别跨图套用生成器参数**：`map103000805` 的参数只对该图有效。
5. **别清空拓扑缓存求"重来"**：先确认失效条件，否则会掩盖真实 bug。
6. **小地图 1px 不是 1px**：换算成世界坐标是 15~40px，抓绳容差只有 ±6~8px。
- C-248：新地图接入走 `tools/extract_retro_maps.py --client-root <怀旧服根目录> --map-id <id>`（默认增量合并，保留既有 `x_offset`/围栏标定）；控制台「⑤ 怀旧服地图提取」是同一套逻辑的图形入口。
