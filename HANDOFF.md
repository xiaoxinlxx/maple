# HANDOFF.md — 项目接手说明

**更新时间：** 2026-11-28（Asia/Shanghai）  
**工作区：** 项目根目录  
**状态：** 原型持续开发；路线与爬绳仍待目标客户端验证。

## 阅读顺序

1. `AGENTS.md`：协作规则和红线。
2. `PROJECT.md`：目标、需求、验收边界和保护范围。
3. `STATUS.md`：当前节点、已完成项和下一步。
4. `DECISIONS.md`：用户决定和实现理由，包含待确认项。
5. 本文件：交接摘要和第一步。
6. `prototype/README.md`：当前原型功能、配置、诊断日记说明。
7. `prototype/import_hgb_map.py`：从 HGB 导出目录生成 minimap-to-render 标定与可走平台数据。
8. `prototype/map_route.py` 与 `prototype/app.py`：路线阶段执行、标定加载和巡逻恢复入口。
9. `参考/00_系统架构与数据流总览.md`，再读 `参考/01` 到 `参考/05` 及 `参考/小地图显示不全情况的世界坐标转换伪代码.md`。
10. 最近一次 `prototype/logs/diary_*/diary.log` 和对应 `frames/`；不要仅依据旧日志判断新代码行为。

## 项目当前状态

- 原型由 `prototype/` 承载；`reference/` 和 `参考/` 是只读材料。当前原型包含 YOLO 怪物定位、名片/帽子角色定位、小地图黄点/全景定位、路线预览、路线/平台巡逻控制和 Interception 输入。
- 当前默认地图已切换到 Cold Field II：`prototype/maps/Cold_Field_II/calibration.json`。地图输入来源为用户指定的 GPU 版护肝宝 `maps/Cold_Field_II`；地图资料已复制到本项目，原目录未修改。
- `prototype/import_hgb_map.py` 将内嵌 minimap canvas 与 `render.png` 做 SIFT/RANSAC 匹配，拟合矩阵 13 个内点、median 1.802 px、p90 3.218 px；已生成 `footholds_preview.png`，目视检查绿色平台线与地形表面大体相合。程序尚未启动验证加载和角色黄点。
- 新图资产统计：原始 Foothold 170 条，过滤竖直墙段后保留 76 条，62 条步行链接，11 条梯绳。`FootholdRoute` 现在可读取可选的 `world_to_image_matrix`，旧图格式仍保留平移回退。
- 2026-11-25 18:13 日记 `prototype/logs/diary_20261125_181344_route/diary.log` 显示黄点一直被检测到，但路线位置来源在 `nameplate_scene`/`minimap` 间切换；同一平台全景 Y 约 303 与 230，约差 73 px，导致 rope climb 和邻接 walk 边反复切换。用户反馈正是绳索入口附近左右徘徊。
- 按 `参考/01` 与 `参考/08` 已更新 `map_route.py`：平台附近只吸附 Y 到最近 Foothold、X 不吸附；距已选绳索入口 105 px 内锁定 climb 动作边，抑制 minimap 格点引起换边；如果主视口配准有效，逆变换算玩家脚点到 rope anchor 的 screen dx/dy 做入口局部伺服，失效时退回地图坐标。`app.py` 新增 `reg_inliers` 日志，并把对准误差写进绳索阶段诊断。
- 这是借用 08 的两阶段伺服思想，不是其官方 RGBA ladder sprite Alpha 模板实现；本项目尚无相应提取出的 Bundle 图元资产。所有新阈值待运行验证，未跑测试或游戏内测试。
- `app.py` 默认标定路径指向 Cold Field II；当用户指定 GPU 包的 `best.pt` 存在时会预填模型路径，程序仍用 CPU 推理。
- 平台巡逻以首次可靠定位的平台与位置为锚点。检测到稳定落在其他平台后，`prototype/app.py` 会用 `prototype/map_route.py` 规划回锚路线，当前恢复允许 `walk` 与 `climb`。
- 历史失败日记 `prototype/logs/diary_20261104_215914_route/diary.log` 曾显示首次爬绳成功、后续持续按 `up` 约 9.5 秒而 Y 近似不变；这促成仅用垂直进度的看门狗。当前较新的 2026-11-25 16:08 绳索日记及处理在下文记录。
- 本轮 `prototype/map_route.py` 改为只按垂直上升进度重置向上攀爬看门狗；增加阶段诊断字段；向上停滞/超时会计入失败重试预算。达到上限后将该边保持为失败并输出中性按键，直到目标或执行状态被重置。
- 新看门狗使用的进度步长 `10 px` 和停滞窗口 `1.5 s` 尚未实机校准。本轮未运行测试，也未做游戏内测试；不得将其称为已修复实机爬绳。
- 用户按参考文档要求再次反馈绳索误差。最新 `prototype/logs/diary_20261125_160858_route/diary.log`：R8 下行对齐后持续按 `down`，位置一段时间不变并有跳点；R6 下行出现一次脱绳；上绳多次在绳索附近只按 `up`，X 漂而 Y 不升。
- 之后用户补充上绳应可借助走路动量，在离绳约 15–25 px 时提前起跳；因此当前实现已改为 `rope_jump_trigger_distance=22px`，保留朝绳方向并点按跳跃+上，跳跃中方向固定。下绳仍先短暂松键稳定再按下。上下绳状态机都检查预期方向的垂直进度；下绳连续 2 秒无进度或边超时会松键并锁失败边。
- 这些控制阈值为待实测初值。未运行测试、未实机验证；新日志出现位置跳变时，需同时核对 `map_position_source`、名牌脚点和同步阶段截图，不要直接改 `footholds.json` 的绳索坐标。

## 接手后的第一步

### 最新定位节点（2026-11-28）

先阅读本节，再看 `STATUS.md` 的“定位来源冲突处理”。最新日记 `prototype/logs/diary_20261128_143726_route/diary.log` 显示小地图点 `(1243,262)` 与名牌场景投影 `(1707,330)` 长期相差约 469 px；旧逻辑未检查两者一致性，导致全景点采用错误场景映射。参考目录 `参考/01_小地图定位与世界坐标解算.md` 和压缩包 `参考/player_localization_standalone_withguide.zip`（尤其 `src/vision/player_location_guard.py`、`player_camera_prior.py`）给出小地图交叉校验/相机状态分离经验。

本轮 `prototype/app.py` 已增加 100 全景像素交叉核验门限。未运行测试或实机验证。接手后先确认程序是否重启到新代码，观察状态栏 `map source ...`：若差异大应显示 `minimap_disagreement`；然后看蓝点是否落回正确 Foothold。回传新日志时核对 `player_scene_map`、`source_disagreement_px`、`map_position_source`、`map_filter`。若仍错误，需同步提供稳定角色站立截图和全景定位截图，以判断小地图标定还是检测黄点有误；不得只调高配准内点阈值或直接改 calibration。

本次门限 100 px 是初值，待实机校准；蓝点修正不代表路线或爬绳通过。

最新补充：用户已确认 `map source minimap` 出现但蓝点仍略偏。日志原始点 `(1147,262)` 距最近平台面约28px（Foothold y≈290）。代码现在只在角色点距平台不超过45px且 X 位于该线段范围时，将全景预览点的 Y 显示吸附到平台；X、原始地图点和导航输入不变。日记字段 `player_map_display` / `display_snap_dy` 可核对。下一步请重启后静止站在平台观察蓝点是否落到脚下平台面；若横向仍偏，提供实际角色所在平台截图与新日志，不要改 calibration 直到确认同帧配对偏移稳定。

先用最新 `prototype/app.py` 做监督识别短跑，确认全景人物点静止时不漂、走动时连续；查看日记中的 `player_map_raw`、`player_map`、`map_filter` 和 `reg_inliers`。确认关闭重启后窗口标题关键词仍保留。若定位正常，再继续监督绳索路线：看 `screen_dx_to_rope` / `screen_dy_to_rope`、`climb up/down`、垂直进度和 `dismount rope`；上绳约离绳 22 px 保留动量跳抓，下绳入口先短脉冲微调。避免执行依赖未经验证跳跃的路线。

演练后请收集新生成的 `prototype/logs/diary_*/diary.log` 和对应 `frames/*.jpg`。重点看：

- `step`、`route_stage`、`edge_age_s`、`keys`、`pos` 是否持续反映同一绳索边；
- `vertical_progress` 是否随角色上升增加，`no_vertical_progress_s` 是否仅在无垂直进度时增长；
- 下行阶段也检查 `vertical_progress` 是否增加；若两秒不增，应看到 `climb down stalled` 并松键，而不是持续按下；
- 停滞后是否有限重试并释放输入，终点处是否切换到目标平台；
- 达到重试上限后是否保持松键，不会在同一目标下自动从零开始重试；
- 若掉落，是否先稳定识别当前平台，再沿可用步行/绳索边回锚点。

若失败，先区分识别/坐标误差、按键没有发出、抓绳未成功、攀爬中停滞或顶部脱绳失败，再改对应环节；不要一次性调多个阈值。

## 未完成与限制

### 2026-11-28 人物地图点稳定与标题记忆

- 用户报告全景人物蓝点在空中漂移。最近可读日记 `prototype/logs/diary_20261128_111749_route/diary.log` 初段小地图黄点丢失且配准为0内点；后段黄点恢复后 `hint_error_px` 约110 px、配准内点约31–43。漂移原因尚未唯一确认。
- `prototype/app.py` 当前增加时间稳定器，名牌场景映射仍优先，小地图映射回退；小幅变化平滑，孤立大跳点暂拒，连续两帧一致后确认跳变。路线和巡逻也使用稳定点。日记写入 `minimap_map`、`player_map_raw`、`player_map`、`map_filter`。
- 游戏窗口标题输入自动记忆到 `%LOCALAPPDATA%\\MapleStoryPrototype\\settings.json`。本轮只持久化标题关键词。
- 未运行测试或游戏实测，滤波门限和标题持久化行为待用户环境确认。
- 接手第一步：监督启动识别，确认重启后标题仍在输入框；在角色静止和走动状态观察全景点是否稳定。若仍漂移，提供最新 `prototype/logs/diary_*/diary.log` 及同一时刻识别预览/全景定位截图，检查 raw/stable/map_filter 与配准内点。

### 2026-11-28 静止漂点与路线失败排查进展

- 新日记 `prototype/logs/diary_20261128_120408_route/diary.log`：启动阶段黄点丢失、注册0内点，但模板人物位置发生大跳；后段小地图点保持 `(1243,454)`，nameplate scene 坐标从约 `(1223,443)` 漂到 `(1303,443)`。本次显示的是地图场景映射不稳，不只是预览滤波。
- `prototype/player_locator.py` 已收紧上一位置附近名牌 ROI，并加大屏幕位移的连续帧确认。第一次异常跳点返回 lost，不更新跟踪中心；新阈值未验证。
- `prototype/map_route.py` 的 `no route step` 现写 `last_route_debug`，包括原因、投影点、起/终点误差、允许动作和是否允许预览边；`app.py` 把这些字段写进 route 日记。跳抓启动帧 `jump_age` 诊断设置为0。
- 新日记曾在 `jump toward rope` 后返回 `no route step`，没有 `climb up`；不可据此说已抓绳后停爬。等待带新增字段的下一次监督运行。
- 未运行测试或实机验证。先监督角色静止识别10秒，再单独重跑上绳路线；提供新日记和同步截图。如果 `reason=start too far/goal too far`，检查误差/点击点；若 `path empty`，再按拓扑边审查地图连接。

### 最新截图与路线诊断异常修正

- 截图状态为 `hat only`、minimap dot found、panorama `(1211,262)`、scene match 41；全景环点视觉上靠近高平台树梢/上缘，尚无确定脚底真值，标记对齐仍待实测。
- `diary_20261128_140012_route` 起始阶段人物屏幕 X 由约834连续滑到565，纵坐标近似稳定；先前统一位移门限允许该错误候选。现拆为水平300 px/s、垂直650 px/s，异常仍需连续相近候选确认。
- 日记末尾错误 `name 'start_point' is not defined` 已修复：失败路线分支现在使用 `plan()` 返回的 `start_point/goal_point`。未运行测试或实机验证。
- 请重启后先保持角色静止识别约10秒，再观察蓝点；确认定位无明显飘移后再测试上绳。回传新日志，特别检查 `map_filter`、`player_map_raw`、`player_map`、`reason/start_error/goal_error`，确认无异常退出。

- 相邻 Foothold 造成的路线反向振荡尚未处理。
- Cold Field II 的坐标拟合只在导出 minimap/render 之间离线完成；实机黄点与全景的对应关系未验证。
- 新默认模型权重未在本原型环境中加载；CPU 加载兼容和 `hector` / `White_fang` 检测效果待确认。
- 绳索顶部退出、不同地图定位、掉落回原平台、Interception 实际输入均需实机验证。
- 本轮代码改动未经过测试；旧工作记录中的测试通过结果不能代表当前工作树。
- 参考文件中的性能/准确率数字和伪代码属于参考描述，不自动视作本项目事实。

### 2026-11-25 最新反馈补充：挂绳后没有向上爬

已核对最新两份运行记录：18:44 的 `diary_20261125_184422_route` 只有多次 `jump toward rope`，没有 `grab rope`/`climb up`；18:47 的 `diary_20261125_184707_route` 是一次成功的向下攀爬（`keys=down`，Y 303→457）并脱绳，也没有向上攀爬样本。因此目前日志与“挂上后停止上爬”的现场描述不匹配，控制逻辑尚未据此修改。

接手后请先让用户在全景路线预览中明确选绳索上端为目标，再短跑一次。检查日记是否出现 `step=grab rope`、`step=climb up`；若没有，请记录目标点和当前 route stage，若出现则核对 keys、`vertical_progress`、`no_vertical_progress_s`、`endpoint_reached`，并取同一时刻帧。确认是上爬阶段真实停滞后再改代码。

### 2026-11-25 18:55 新日志与跳抓修正

最新日志 `prototype/logs/diary_20261125_185554_route/diary.log` 在绳索入口附近反复跳跃/靠近，始终没有 `grab rope` 或 `climb up`。诊断中 `stage` 反复为 `new`/`approach rope`，`rise=None`，`attempts=0`；对应阶段帧可见角色跳过绳索附近。代码根因为锁定绳索边的阶段集合漏掉 `jump toward rope`，空中重规划可能清空 `_jump_start_y`。

已在 `prototype/map_route.py` 将 `jump toward rope` 纳入 climb edge commitment。接手后优先用同一绳索监督短跑，检查跳抓时 stage 是否保持、rise 是否计算并最终出现 `grab rope` / `climb up`。本次没有运行测试或实机验证。

### 2026-11-25 20:39 跳抓横向过冲修正

最新日记 `diary_20261125_203943_route` 有上端目标 `(1305,274)`，约13次跳抓/靠近循环，没有抓绳或向上攀爬状态。绳索附近 screen dx 落在约±22px，但旧逻辑会将跳跃开始时的固定方向持续按到跳弧结束；可能使角色经过绳列时继续横向移动并脱开。另一个风险是旧的105px边锁可能被较大跳跃弧位移突破。

已修改 `prototype/map_route.py`：跳抓阶段无条件锁定 climb edge；跳跃弧中依据实时 dx 横向纠偏，进入±22px对齐范围后只保持`up`。本轮未运行测试或实机验证；下次检查是否稳定出现 `grab rope` → `climb up`。

### 2026-11-28 下绳入口微步控制

最新日志 `diary_20261128_104407_route` 选中下降绳边，但始终未进入 `climb down`。入口 screen dx 反复跨过绳中轴（约 +51 至 -53 px），流程在 `align to rope` / `settle at rope` 反复切换，最后有大量 `no route step`。已在 `prototype/map_route.py` 只对下绳入口对齐加入 35ms 水平脉冲、120ms 最小重复周期与 6px 死区；上绳动量起跳逻辑未改。未运行测试/实机验证。下次检查是否能走到 `climb down`。
