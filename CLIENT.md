# CLIENT.md — 单机版客户端事实档案（实测）

> 建立日期：2026-11-27 ｜ 探测方式：`_probe/probe_client.py`、`_probe/probe_skill_table.py`（可复现）
> 客户端路径：`C:\Users\56993\Desktop\LXX\BeiDou-Client`
> 本文只写**实测到的东西**；推测一律标"待确认"。

---

## 1. 客户端身份判定

| 项 | 判定 | 证据 |
| :--- | :--- | :--- |
| 名称 | 北斗（BeiDou）汉化客户端 | `BeiDou.exe`，`FileDescription = MapleStory`，`FileVersion 1.0.0.1` |
| 底板 | **GMS v83 系（Ezorsia 基线）** | `config.ini` 出现 `EzorsiaV2WzIncluded`、`UseVirtuProtect`；WZ region 探测返回 `GMS` |
| 数据形态 | 已解包的 `.img` 目录（非单文件 `.wz`） | `Data/Map/Map/Map1/*.img`、`Data/Mob/*.img`、`Data/Skill/212.img` |
| 数据规模 | Mob **2057** 个、Map **5725** 张、Skill 目录 **76** 个 img、`String/Skill.img` 含 **542** 条技能名 | 实测计数 |
| 总体积 | 2.56 GB | `Data/` 递归求和 |
| 服务端 | 本机 `ServerIP_Address=127.0.0.1:8484` | `config.ini` |
| 窗口模式 | `WindowedMode=true` | `config.ini` |
| 分辨率 | **`config.ini` 当前写 `width=1280, height=720`**，而你告知按 **1366×768** 跑 | `config.ini` vs 用户口述 —— **以运行时客户区实测为准**，代码禁止硬编码 |

### 1.1 与参考包同源（重要）
参考包 `src/vision/wz_skill_reader.py` 里写死的默认路径是：
```python
DEFAULT_SKILL_ROOT = 'E:\\BeiDou-Client\\Data\\Skill'
DEFAULT_STRING_ROOT = 'E:\\BeiDou-Client\\Data\\String'
```
即**参考作者用的就是这个北斗客户端**（只是装在 E 盘）。所以：坐标系、模板尺寸、技能判定框读法、WZ 解析器全部对得上 —— 摘取代码后只需把根路径改成本机路径，不用重写适配层。

### 1.2 版本结论（回答 Q-06）
**v83 系（GMS 83 底板）。不是 079。** 依据：region=GMS、`Data/` 提取结构与 v83 一致、Skill img 覆盖到 222/232 四转、String 表规模与 v83 相符。
但**技能名与数值被私服改过**（见 §3），所以：**不要拿官方 v83 wiki 的数值当依据，一切以本地 WZ 读出来的为准。**

---

## 2. WZ 读取通路（已实测打通）

```python
import sys
sys.path.insert(0, r"_unpacked\no_minimap\wz_python_tool")
from wzpy.wz_image import WzImage
from wzpy.crypto import WzKey

IV = bytes.fromhex("4D23C72B")          # GMS 字符串密钥，实测正确
img = WzImage.from_bytes(open(path, "rb").read(), key=WzKey(IV))
root = img.root                          # 注意：是属性，不是方法
kids = [c.name for c in root.children()]
```
实测结果：
- `Data/Mob/0100100.img` → `['info','move','stand','hit1','die1']`，`region=GMS`
- `Data/Skill/212.img` → `['info','skill']`，4.5 MB
- `Data/String/Mob.img` → 顶层直接是 MobID 列表

坑（已踩过，写死在这里）：
1. `WzImage.root` 是 **property**，写 `img.root()` 会报 `'WzSubProperty' object is not callable`。
2. `WzImage.from_bytes` 必须传 `key=`，否则 `TypeError: missing keyword-only argument 'key'`。
3. 读 Canvas/贴图需要 PIL；只读属性树不需要。

---

## 3. 职业与技能映射（纠正一处口径）

冒险岛职业 ID 分段是固定的：

| 分段 | 职业 |
| :--- | :--- |
| 210 / 211 / 212 | 法师 → **火毒**法师 → 火毒魔导师 |
| 220 / 221 / 222 | 法师 → **冰雷**法师 → 冰雷魔导师 |
| 230 / 231 / 232 | 牧师线 |

**所以冰雷法师 = 三转 `221`、四转 `222`**（不是 212，212 是火毒）。之前 STATUS 里我按 212 记过一次，此处以职业 ID 规则为准。

### 3.1 冰雷系群攻技能（从本地 `Data/Skill/221.img`、`222.img` 实读）

| 技能ID | 名称 | 最高级 | lt | rb | 判定框尺寸 | mobCount | mpCon | 备注 |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |
| 2211002 | 冰咆哮 | 30 | (-200,-150) | (200,150) | **400 × 300** | 6 | 50 | 三转主力群攻，判定框显式存在 |
| 2211004 | 封印术 | 20 | (-280,-150) | (280,150) | 560 × 300 | 6 | 30 | 控制，非输出 |
| 2211003 | 落雷枪 | 30 | — | — | **无显式 lt/rb** | — | 24 | 待确认（可能走 projectile 判定） |
| 2211006 | 冰雷合击 | 30 | — | — | **无显式 lt/rb** | — | 22 | 待确认 |
| 2221006 | 链环闪电 | 30 | — | — | **无显式 lt/rb** | 6 | 25 | 四转群攻，判定框待确认 |
| 2221007 | 落霜冰破 | 30 | (-400,-350) | (400,250) | **800 × 600** | 15 | 3500 | 全屏级，mpCon 极高 |
| 2221003 | 冰凤球 | 30 | (-300,-100) | (-15,0) | 285 × 100 | 6 | 34 | 召唤物类 |

> lt/rb 是 WZ 里的命中矩形左上/右下（相对角色锚点，右向为准，左向镜像）。**没有显式 lt/rb 的技能不许猜**，必须另找依据（`range`、`attackRange`、或实测框），否则攻击盒会算错 → 空挥。

### 3.2 未定的关键前提
- **等级上限 / 四转是否开放**：若同国服怀旧服（上限 120、无四转），冰雷只能用 `221` 的技能，主力是 **2211002 冰咆哮（400×300, 6 体）**；若开放四转才用 `2221006/2221007`。→ **待确认**，进游戏看技能面板即可定。
- 攻击动画时长（决定 `lock_facing_during_attack` 的 0.30~0.50s 取值）：冰咆哮施法约 0.6~0.9s（**待实测**）。

---

## 4. 对现有代码的影响

1. 参考代码里所有 `E:\BeiDou-Client` 硬编码路径，统一改成配置项 `client_root`，默认值指向本机路径。
2. 分辨率必须**运行时读客户区**（`WindowManager.get_client_rect()`），`config.ini` 的 1280×720 与口述 1366×768 冲突时以实测为准；所有像素参数按"客户区宽高比例"校验一次。
3. 怪物模板/画像可以从本地 `Data/Mob/<id>.img` 直接生成（参考 `asset_downloader._load_local_mob_frames` 已支持），**不需要联网下 maplestory.io**。
4. 地图数据同样本地读（`Data/Map/Map/Map1/<mapid>.img`），`wz_map_reader` 直接可用，跨图规划不需要网络。

---

## 5. 1366×768 实拍屏区标定（实测，`_probe/shot_1366.png`）

截图实测：**客户区就是 1366×768 全图**，顶部 0~15px 是游戏自己的小地图窗口标题（"小地图 / 大地图"按钮），**不是 Windows 窗口边框**。截图内角色：`Lv.56 法师(冰,雷)`，HP 1336/1338、MP 3418/3418，地图 迷宫 / 林中之城（MapID **105040300**）。

| 区域 | 坐标 (x, y, w, h) | 参与怪物检测 | 参与人物检测 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| `minimap_panel` | (0, 16, 186, 182) | ✅ | ❌ | 小地图窗口含标题与"大地图"按钮 |
| `quest_hint` | (1152, 20, 214, 42) | ❌ | ❌ | 右上"任务告知 0/5"与活动图标 |
| `bottom_bar` | (0, 700, 1366, 68) | ❌ | ❌ | 聊天行 + HP/MP/EXP 条 + 商城/拍卖/菜单/快捷入口按钮 |
| `skill_grid` | (1204, 606, 152, 90) | ❌ | ❌ | **右下技能格 2×4（参考包 `y=697` 的屏蔽区漏掉了这块）** |

- 屏蔽后可用于检测的像素占比 **85.8%**。
- 建议值已写入 `_probe/ui_masks.json`（可直接转成 `config.json` 的 `recognition_exclusion_regions`），叠加图见 `_probe/ui_masks_overlay.png`。
- **注意**：参考包 `config.json` 的 `{x:0,y:697,w:1366,h:71}` 只覆盖了聊天行与底栏，**漏掉右下技能格**。若直接照搬，技能图标极可能被 YOLO 误检为怪物/被模板匹配当成怪。

---

## 6. 小地图映射：canvas 匹配可用（本条已按 D-023 修正）

> **纠错记录**：本节初版（同日早些时候）曾写"canvas 像素匹配不可用、最佳相关 0.358"，**该结论作废**。原因是匹配方式错误：当时先把 canvas 缩放再匹配，且搜索范围限制在 canvas 高度内，视口滚出画布时必然失配。按正确方式（1:1 + 四周 replicate 填充 12px）重测后，四个样本匹配分 **0.78~0.92**，可用。

### 6.1 正确做法

1. `MinimapTracker.detect()` 拿当帧 `inner_box`；
2. 裁出视口灰度图，与 **canvas 灰度图 1:1** 做 `TM_CCOEFF_NORMED`；
3. canvas 四周 `BORDER_REPLICATE` 填充 ≥12px（因为视口可能滚出画布：勇士部落 `offset_y=101` + 视口高 112 > canvas_h 184）；
4. `(offset_x, offset_y)` 代入 `world = (offset + local) × world_px_per_canvas_px − center`；
5. 平台/梯绳吸附收口。

### 6.2 勇士部落（102000000）四点实测

| 样本 | 匹配分 | offset | world | 平台 | 残差 |
| :--- | ---: | :--- | :--- | ---: | ---: |
| 最左 | 0.785 | (0,101) | (-225, 1971) | 3 | 21px |
| 最右 | 0.823 | (0,84) | (3009, 1890) | 3 | **0px** |
| 平台1（中间层出口右） | 0.917 | (0,72) | (2817, 1280) | 45 / 48 相邻 | 25px |
| 平台2（武器店下台阶） | 0.924 | (0,49) | (2112, 910) | 69 | 10px |

关键佐证：`最右` 的 `world_y = 1890` 恰好 `= surface_y_at(x) − 45`，说明**小地图黄点 = 身体中心 = 站立面 − 45**，与参考 `01` 的吸附公式完全一致。

### 6.3 精度边界（实测已达标）

- canvas 1px ≈ **16 world px**（本图 `3378/211`、`2958/184`）。
- **必用浮点质心**：取 `TrackerResult.subpixel_pos`，不要用整数 `pixel_pos`。五点实测：
  | 方案 | 平均残差 | 最大残差 |
  | :--- | ---: | ---: |
  | 整数像素 + 1x 匹配 | 15~21px | 21px |
  | **浮点质心 + 1x 匹配** | **7.6px** | **12.8px** |
  | 浮点 + 2x/4x 上采样 | 7.6px | 12.8px（无收益） |
  | 浮点 + 抛物线插值 | 7.7px | 12.8px（无收益） |
- 残差定义：`|platform.surface_y_at(x) − (world_y + 45)|`（黄点=身体中心）。
- 结论：**走位够用（A16 均值达标）**；梯绳抓附容差 ±6~8px，仍建议叠加 `08` 的主视口视觉伺服。
- 平台消歧：两个相邻平台都覆盖 X 时，按上述残差最小者判定（D-025）。

回归样本：`assets/minimap_calibration/102000000.json`（仅测试用，offset 每帧变化，不可当运行时配置）。
