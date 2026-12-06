# C-278 证据报告 · 多角色目录 + 分图地图缓存 + 野外图批量提取

> 生成时间：2026-12-06 13:15 ｜ 执行机：控制运行机（i5-12600KF / RTX 2060 / 32GB）
> 相关文档：`SKILL.md` Step 2b、`DECISIONS.md` D-227、`STATUS.md` C-278

---

## 1. 多角色目录（`assets/players/<角色名>/`）

### 1.1 已落地的角色

```text
assets/players/龙港守法市民/
├── player_nametag.png    70x16 RGBA（与 assets/templates 同源，本端实机裁图）
├── hat_left.png          27x27
├── hat_right.png         27x27
└── profile.json          {"job":"ice_lightning","player_hat_to_feet":38.0,"note":"…"}
```

### 1.2 扫描 / 合并 / 解析实测

```console
$ python tools/run_grind.py --list-profiles
可用角色预设（共 2 个）：
   default              模板=assets/templates  模型=models/player/best.onnx(config)  职业=ice_lightning  hat_to_feet=38.0
 * 龙港守法市民               模板=assets/players/龙港守法市民  模型=models/player/best.onnx(config)  职业=ice_lightning  hat_to_feet=38.0
```

- `default` 来自 `config.player_profiles`（`template_dir=assets/templates`，与旧行为一致）。
- `龙港守法市民` 来自**目录扫描**（`source=dir`），`job` / `player_hat_to_feet` 由 `profile.json` 提供。
- 该角色目录**没有** `best.onnx` → 模型回退到 `config.player_model_path`（实测输出 `(config)`），
  这条回退链已有单测（`test_falls_back_to_config_model_when_dir_has_none`）；
  反向的「角色目录优先」在临时目录里用假 onnx 验证（`test_character_model_beats_config_model`）。

### 1.3 网页端切换与持久化实测

```console
$ python -c "import web.runtime_engine as R; e=R.RuntimeEngine(); print(e.command('update_params',{'player_profile':'龙港守法市民'}))"
{'ok': True, 'changed': ['player_profile']}
```

写回的 `config.json`（**只补缺、只存相对路径**）：

```json
"player_profiles": {
  "default": {"template_dir": "assets/templates", "player_hat_to_feet": 38.0, "job": "ice_lightning"},
  "龙港守法市民": {
    "template_dir": "assets/players/龙港守法市民",
    "job": "ice_lightning",
    "player_hat_to_feet": 38.0,
    "note": "本端实机角色（铭牌「龙港守法市民」，70x16 白底深字）…"
  }
}
```

重启 `RuntimeEngine` 后 `snapshot()['player_profile']` 仍是 `龙港守法市民` → 持久化生效。
`snapshot()['player_profile_meta']` 同步返回每人的 `template_dir` / `template_dir_exists` /
`model` / `job` / `player_hat_to_feet` / `source`，前端用它填 `title` 与下拉框下方提示行。

### 1.4 顺带修掉的一个真 bug

旧代码把预设解析放在 `DualDetector` 初始化**之后**（`tools/run_grind.py`），
所以 `--player-profile` 只换模板目录，人物模型永远是 `config.player_model_path`。
现改为检测器之前解析，并把角色目录的 `best.onnx` 写进 `cfg["player_model_path"]`。
回归用**源码行号断言**保护：`resolve_profile(` 的行号必须小于 `DualDetector(`。

---

## 2. 怀旧服野外图批量提取

### 2.1 命令行

```console
$ python tools/extract_retro_maps.py --source unity --all --field-only --dry-run --limit 40
[定位] …（config.unity_client_root=D:/MXD/冒险岛online）
[扫描] D:\MXD\冒险岛online → 发现 1750 张地图（source=unity）
[筛选] 只保留野外图（footholds + 小地图 + 刷怪；数据源不给 mobs 时用 life_count>=1，D-227）
[提取] #100000000 Map_100000000 footholds=317 ropes=6 portals=33 mobs=0 life=26 canvas=有
…
[完成] 成功 21 / 失败 1 / 非野外跳过 18（dry-run，未写文件）
```

### 2.2 全量结果（实际执行）

```console
$ python -u tools/extract_retro_maps.py --source unity --all --field-only --split --no-name-index --names-dump logs/_names_part1.json
[完成] 成功 367 / 失败 1 / 非野外跳过 1382 / 已存在保留 357
[统计] 本次写入 10 个分图文件，共 0.6MB（旧聚合文件未改动）
```

| 指标 | 值 |
| :--- | :--- |
| bundle 里枚举到的地图 | **1750** |
| 通过 `--field-only` 写入 `assets/maps/` | **367** |
| 结构判据（life=0 / 无 foothold / 无小地图）跳过 | **1382** |
| 失败 | **1**（`#0`，bundle 里名字为 `000000000` 的伪对象，`normalize_map` 拒绝 id=0） |
| 分图总体积 | **19.4MB**（367 个文件，中位 45KB，最大 308KB） |
| 完整校验 `validate_entry()` | **367/367 通过**（footholds + canvas + canvasWidth/Height 齐备） |

数据特征（367 张）：

| 维度 | min | 中位 | max |
| :--- | ---: | ---: | ---: |
| `life_count`（怪 + NPC 条目数） | 1 | **23** | 120 |
| footholds | 21 | **171** | 1538 |
| `miniMap.canvas` base64 长度 | — | 12.1KB | — |

### 2.3 已知限制（必须一起读）

**怀旧服 WZJS 的 `life` 值区尚未解码**（D-227 / N-30）。能拿到的是 `life` 节点的
**子节点数**（`parse_wzjs_meta`，~1ms），拿不到每条的 `type`(m/n)、`id`、`x/y`、`rx0/rx1`。
因此：

- `--field-only` 在 unity 源上用 `life_count >= --min-life(默认1)` 近似，**城镇也会命中**
  （NPC 同样计入 life）；367 张里有 **77 张 life ≤ 2**，多为小图/单 NPC 图。
- `mobs` 明细仍为空（`mobs=0`），**不得**据此宣称"已识别刷怪点"，也不能用它选怪物权重。
- 有 mobs 明细的源（wz / wz_pack / xml / json）仍严格按 `mobs > 0` 过滤，不受影响。

### 2.4 顺带修的两个 bug

1. **补零资源名取不到**：bundle 里存在 `001000000` / `000020000` 这类补零到 9 位的资源名，
   `int()` 去零后按 `1000000` 回查必然失败 → 首批 40 张里 26 张报「地图不存在」。
   新增 `_alias_padded()`（地图与贴图表都做别名），修后同一批 40 张只剩 `#0` 一种失败。
2. **`--all` 逐图 merge 是 O(n²)**：每张图都重写整个 `maps_offline.json` 并各建一个 `.bak`。
   改为 `--split` 一图一文件 + 名表批量写一次（`.bak` 只建一次）。

---

## 3. 分图懒加载（`assets/maps/<id>.json` 优先）

```console
$ python -c "from src.vision.offline_maps import offline_map_ids; print(len(offline_map_ids()))"
367
$ python -c "
from src.vision.offline_maps import load_map_dict
from src.engine.platform_graph import PlatformGraphBuilder
for mid in (101000000, 211040000, 101010100, 105040310):
    d, src = load_map_dict(mid, [], allow_wz=False, allow_unity=False)
    g = PlatformGraphBuilder.build_from_map_dict(d)
    print(mid, src.split(':')[0], len(d['footholds']), d.get('life_count'), len(g.nodes), len(g.ladder_ropes))"
101000000 single 1237 23 92 37
211040000 single 170 35 14 11
101010100 single 247 43 246 8
105040310 single 207 1 54 7
```

- `source` 前缀变成 `single:`（分图命中），聚合命中时仍是 `offline:`；`run_grind` 日志已区分
  「分图JSON / 离线JSON」，并对非 `retro_unity` 来源继续告警。
- 4 张图「读文件 + 建拓扑」合计 **1.53s**（含 1237 foothold 的 101000000），启动不再解析整份大 JSON。
- 分图损坏 → 静默回退聚合（单测 `test_corrupt_single_falls_back`）。
- **不入库**：`assets/maps/` 19.4MB 进 `.gitignore` 与 `sync_github.SKIP_DIRS`（PROJECT §2.2
  "体积大的素材本地保留"）；聚合基线 `maps_offline.json` 仍入库。

---

## 4. 名表同步（`assets/map_name_index.json`）

```console
$ python tools/extract_retro_maps.py --sync-name-index
[名表] 缓存 367 张；能对上真名 309 张；占位别名 0 张
[名表] assets/map_name_index.json 新增 0 / 更新 0 / 共 2149 条（备份 map_name_index.json.bak.20261206_131343）
```

- 367 张分图里 **309 张**能在现有 2149 条真名表里反查到名字（如 `101000000 → 射手村`），
  同步结果 **0 变更** = 名表本来就与缓存一致（这是"校验通过"，不是"什么都没做"）。
- 剩下 58 张没有本地化名（WZJS 只有 `Map_<id>` 占位）。默认**不写** `Map_<id>` 别名，
  避免用占位噪声污染真名表；需要时可 `--index-alias`。

---

## 5. 门禁

```console
$ python -m unittest discover -s tests
Ran 121 tests in 55.0s
OK (skipped=7)

$ node --check web/static/app.js
node_exit=0

$ python tools/scan_boundaries.py
结论：全部通过          # 8/8（A~H 全过）
```

新增单测：`tests/test_c278_player_profiles.py`（18 项）、`tests/test_c278_map_split.py`（21 项）。

顺带修的两处旧自检（`tools/test_offline_map_load.py`）：

- 自检跑在临时文件上，却被真机分图目录命中 → 所有 `load_offline_entry/load_map_dict` 调用显式
  `single_dir=None` 隔离；`offline_map_ids` 断言同样隔离。
- `canvas 144x114` → **140×107**（C-277 统一怀旧服口径后的真实值）；`WZ vs 离线 canvas 一致`
  改为"只记录不判定"（两端本来就是两份不同口径的缩略图）。
- 结果：`PASS=49 / FAIL=1`，唯一失败是 `import map_pipeline` → `ModuleNotFoundError: mcp_probe`
  （该模块在 `_probe/` 下，迁移时未带过来；`map_pipeline` 是旧的 MCP 生成流水线，非本次链路）。

---

## 后续（C-279 / D-228，同日）

本报告第 1 节记录的「模型=models\player\best.onnx(config)」已作废：该模型对本端实机帧零检出，
已按用户要求删除，`config.player_model_path` 置空。现角色模型为
`assets/players/龙港守法市民/best.onnx`（`--list-profiles` 显示「(角色目录)」），
迁移记录与 md5 见 `logs/model_migration_20261206.md`。
