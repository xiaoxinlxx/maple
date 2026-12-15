"""Local Map.wz ``.img`` 与 ``assets/maps_offline.json`` 之间的统一入口（C-188）。

为什么需要这一层：

* `WzMapReader.load_map()` 只在**客户端目录存在且该图 `.img` 在包里**时可用。
  换机器、只把仓库拷走、或客户端被删掉做回归测试时，`run_grind.py` 会在
  `build_from_map_dict` 之前就抛 `FileNotFoundError`，连"只跑巡逻"都起不来。
* 地图字典（foothold / ladderRope / portal / miniMap.canvas）是纯静态数据，
  一旦解析出来就可以当资产缓存下来；导出成 JSON 后无需 WZ 解析器也能建图。

于是约定一条单向数据流：

    WZ .img  --WzMapReader.load_map-->  map dict  --merge-->  assets/maps_offline.json
                                                    |
    run_grind: 先试 WZ（client_root 可配），失败/缺失则读离线 JSON

离线 JSON 的结构就是「按 map_id 字符串索引的地图字典」：

    {
      "_meta": {"generated_at": "...", "count": 2},
      "104040000": {"id": 104040000, "footholds": [...], "miniMap": {"canvas": "..."}, ...},
      "105040304": {...}
    }

`miniMap.canvas` 是 base64 PNG —— `MinimapLocator` 直接吃它，所以离线建图的
定位精度与走 WZ 完全一致（缩略图形态判定也照旧依赖 canvasWidth/Height）。
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OFFLINE_PATH = os.path.join(PROJECT_ROOT, "assets", "maps_offline.json")
# C-278：分图缓存目录。全量提取时一张图一个 JSON，避免单文件几十 MB 拖慢启动。
DEFAULT_SINGLE_DIR = os.path.join(PROJECT_ROOT, "assets", "maps")
# C-288：中文地图名索引（`{地图名: map_id}`，OCR 反查表复用同一份资产）。
NAME_INDEX_PATH = os.path.join(PROJECT_ROOT, "assets", "map_name_index.json")
WZ_IV_HEX = "4D23C72B"

META_KEY = "_meta"


class MapSourceError(RuntimeError):
    """WZ 与离线 JSON 都拿不到该地图时抛出（消息里带全部已尝试路径）。"""


# ----------------------------------------------------------------- 路径
def map_root_of(client_root: str) -> str:
    """`<client_root>/Data/Map`；不是目录时返回空串（不抛错，便于批量试候选）。

    C-273：国服启动器布局是 `D:/MXD`（启动器根）下再放客户端本体 `mxd/`，
    所以除了 `<root>/Data/Map` 还试 `<root>/mxd/Data/Map` 与 `<root>/MXD/Data/Map`。
    """
    if not client_root:
        return ""
    root = os.path.abspath(client_root)
    for candidate in (
        os.path.join(root, "Data", "Map"),
        os.path.join(root, "mxd", "Data", "Map"),
        os.path.join(root, "MXD", "Data", "Map"),
    ):
        if os.path.isdir(candidate):
            return candidate
    return ""


def candidate_client_roots(
    cfg: Optional[Dict[str, Any]] = None,
    extra: Optional[Iterable[str]] = None,
) -> List[str]:
    """候选客户端根目录，按优先级去重。

    顺序：调用方显式给出（CLI `--client-root`）→ `config.json: client_root`
    → 仓库同级 `../BeiDou-Client` → 仓库同级 `../BeiDou_Shapes_v4_Release/BeiDou-Client`。
    只做"存在性排序"，不在这里判断有没有 Data/Map —— 交给 `map_root_of()`，
    这样 `load_map_dict()` 才能一次性把"目录缺 / .img 缺"分清并报给用户。
    """
    roots: List[str] = []

    def _add(path: Any) -> None:
        if not path:
            return
        text = str(path).strip().strip('"')
        if not text:
            return
        full = os.path.abspath(os.path.expanduser(text))
        if full not in roots:
            roots.append(full)

    for path in (extra or []):
        _add(path)
    _add((cfg or {}).get("client_root"))
    _add(os.path.join(PROJECT_ROOT, "..", "BeiDou-Client"))
    _add(os.path.join(PROJECT_ROOT, "..", "BeiDou_Shapes_v4_Release", "BeiDou-Client"))
    return roots


def _config_client_root() -> Optional[str]:
    """读 `config.json: client_root`（给不接收 cfg 的老工具兜底）；失败返回 None。"""
    try:
        with open(os.path.join(PROJECT_ROOT, "config.json"), encoding="utf-8-sig") as f:
            return json.load(f).get("client_root")
    except Exception:
        return None


def _config_value(key: str) -> Optional[str]:
    """读 `config.json` 的任意顶层字符串键；失败返回 None。"""
    try:
        with open(os.path.join(PROJECT_ROOT, "config.json"), encoding="utf-8-sig") as f:
            return json.load(f).get(key)
    except Exception:
        return None


# --------------------------------------------------- 怀旧服（Unity WZJS）来源
def unity_data_root_of(client_root: str) -> str:
    """怀旧服客户端里含 `StreamingAssets/aa/w` 的目录；不是则返回空串。

    实测布局（D-222）：启动器根 `D:/MXD/冒险岛online` 下是
    `mxdclassic/Maplestory_Classic_Data/StreamingAssets/aa/w`，
    所以除了直接给 `<root>/...` 还试 `<root>/mxdclassic/...`。
    """
    if not client_root:
        return ""
    root = os.path.abspath(client_root)
    for rel in (
        ("StreamingAssets", "aa", "w"),
        ("mxdclassic", "Maplestory_Classic_Data", "StreamingAssets", "aa", "w"),
        ("Maplestory_Classic_Data", "StreamingAssets", "aa", "w"),
        ("Data", "StreamingAssets", "aa", "w"),
    ):
        if os.path.isdir(os.path.join(root, *rel)):
            return os.path.abspath(root)
    return ""


def candidate_unity_roots(
    cfg: Optional[Dict[str, Any]] = None,
    extra: Optional[Iterable[str]] = None,
) -> List[str]:
    """怀旧服候选根目录：`--unity-root` → `config.json: unity_client_root` → `D:/MXD/冒险岛online`。"""
    roots: List[str] = []

    def _add(path: Any) -> None:
        if not path:
            return
        text = str(path).strip().strip('"')
        if not text:
            return
        full = os.path.abspath(os.path.expanduser(text))
        if full not in roots:
            roots.append(full)

    for path in (extra or []):
        _add(path)
    _add((cfg or {}).get("unity_client_root"))
    _add("D:/MXD/冒险岛online")
    return roots


def first_unity_root(cfg: Optional[Dict[str, Any]] = None,
                     extra: Optional[Iterable[str]] = None) -> str:
    """按候选顺序返回第一个真的含 `StreamingAssets/aa/w` 的怀旧服根目录；都没有返回空串。"""
    if cfg is None:
        cfg = {"unity_client_root": _config_value("unity_client_root")}
    for root in candidate_unity_roots(cfg, extra):
        found = unity_data_root_of(root)
        if found:
            return found
    return ""


_UNITY_READERS: Dict[str, Any] = {}


def _make_unity_reader(client_root: str):
    """按根目录复用 `UnityMapReader`：bundle 环境首载 ~10s，不能每次重建。"""
    from src.vision.unity_map_reader import UnityMapReader

    key = os.path.abspath(client_root)
    reader = _UNITY_READERS.get(key)
    if reader is None:
        reader = UnityMapReader(key)
        _UNITY_READERS[key] = reader
    return reader


def first_client_root(cfg: Optional[Dict[str, Any]] = None,
                      extra: Optional[Iterable[str]] = None) -> str:
    """按候选顺序返回第一个**真的有 `Data/`** 的客户端根目录；都没有返回空串。

    给 `tools/` 下的诊断脚本用：它们过去写死 `LXX\\BeiDou-Client`（本机不存在），
    一跑就 `FileNotFoundError`。`cfg=None` 时会去读 `config.json: client_root`，
    所以多机/换目录只要改配置，不用再改脚本。
    """
    if cfg is None:
        cfg = {"client_root": _config_client_root()}
    for root in candidate_client_roots(cfg, extra):
        if os.path.isdir(os.path.join(root, "Data")):
            return root
    return ""


def first_map_root(cfg: Optional[Dict[str, Any]] = None,
                   extra: Optional[Iterable[str]] = None) -> str:
    """`Data/Map` 目录（等价于 `map_root_of(first_client_root())`），没有则空串。"""
    root = first_client_root(cfg, extra)
    return map_root_of(root) if root else ""


# ----------------------------------------------------------------- 离线 JSON
def _read_json(path: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """读离线 JSON；返回 (数据, 损坏原因)。文件不存在是正常情况，原因返回 None。"""
    if not os.path.isfile(path):
        return {}, None
    try:
        with open(path, encoding="utf-8-sig") as fp:
            data = json.load(fp)
    except Exception as exc:                      # 半截文件 / 手改成非法 JSON
        return {}, f"{type(exc).__name__}: {exc}"
    return (data if isinstance(data, dict) else {}), None


def load_offline_entry(
    map_id: int,
    path: str = DEFAULT_OFFLINE_PATH,
    single_dir: Optional[str] = DEFAULT_SINGLE_DIR,
) -> Optional[Dict[str, Any]]:
    """从离线缓存取单个地图；没有/结构不对返回 None（不抛）。

    C-278：**分图文件优先**（`assets/maps/<id>.json`），没有再回退聚合 JSON。
    分图文件支持两种形态：单条地图字典，或 `{"<id>": {...}}`（导出器两种都写过）。
    分图文件损坏时不阻断启动——静默回退聚合 JSON，由 `load_map_dict` 的 source 体现。
    """
    entry, _ = load_offline_entry_ex(map_id, path, single_dir)
    return entry


def load_offline_entry_ex(
    map_id: int,
    path: str = DEFAULT_OFFLINE_PATH,
    single_dir: Optional[str] = DEFAULT_SINGLE_DIR,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """同 `load_offline_entry`，额外返回来源描述（`single:<相对路径>` / `offline:<…>` / ""）。"""
    map_id = int(map_id)
    entry = _read_single_entry(map_id, single_dir)
    if entry:
        return entry, f"single:{_display_path(single_map_path(map_id, single_dir))}"
    data, _ = _read_json(path)
    entry = data.get(str(map_id))
    if isinstance(entry, dict) and entry:
        return entry, f"offline:{_display_path(path)}"
    return None, ""


def single_map_path(map_id: int, folder: Optional[str] = DEFAULT_SINGLE_DIR) -> str:
    """分图缓存文件路径（`<folder>/<map_id>.json`）。"""
    base = os.path.abspath(folder) if folder else DEFAULT_SINGLE_DIR
    return os.path.join(base, f"{int(map_id)}.json")


def _read_single_entry(map_id: int, folder: Optional[str]) -> Optional[Dict[str, Any]]:
    if not folder:
        return None
    path = single_map_path(map_id, folder)
    if not os.path.isfile(path):
        return None
    data, broken = _read_json(path)
    if broken or not data:
        return None
    # 形态 1：直接是地图字典
    if data.get("footholds") is not None or data.get("miniMap") is not None:
        inner = data.get("id")
        if inner is None:
            data = dict(data)
            data["id"] = int(map_id)
        return data
    # 形态 2：{ "<map_id>": {...} }
    inner = data.get(str(int(map_id)))
    if isinstance(inner, dict) and inner:
        return inner
    return None


def offline_map_ids(
    path: str = DEFAULT_OFFLINE_PATH,
    single_dir: Optional[str] = DEFAULT_SINGLE_DIR,
) -> List[int]:
    """离线缓存里已有的地图 id（分图目录 ∪ 聚合 JSON，升序去重）。"""
    ids: set = set()
    data, _ = _read_json(path)
    for key in data:
        text = str(key)
        if text.startswith("_") or not text.isdigit():
            continue
        ids.add(int(text))
    if single_dir and os.path.isdir(single_dir):
        try:
            for name in os.listdir(single_dir):
                stem, ext = os.path.splitext(name)
                # C-278：怀旧服里存在 `001000000` 这类补零资源名，去零后是 7 位（`1000000`），
                # 所以这里不能只认 9 位文件名。
                if ext.lower() == ".json" and stem.isdigit() and int(stem) > 0:
                    ids.add(int(stem))
        except OSError:
            pass
    return sorted(ids)


# ------------------------------------------- C-288：Web 地图选择器用的轻量清单
# 目的：给网页下拉框提供 `id / name / street / has_model`，**不碰** WZ ·
# 不构造 `UnityMapReader`（首载 640MB bundle ~10s）· 不解码 `miniMap.canvas`。
#
# 取名字的顺序（宁缺毋滥，绝不编造）：
#   1. `assets/map_name_index.json`（`{中文名: map_id}`，反向索引一次得到 id→名）；
#   2. 单图 JSON 里导出器写的 `name`（`Map_211040000` 这种占位名视为没有）；
#   3. `street`（地区名）：优先导出器的 `streetName`（`UNITY` 这类占位跳过）→
#      「区域城镇名」启发式（`211040000 // 10^6 * 10^6 = 211000000` → 冰峰雪域，
#      要求该城镇 id 在名表里且不是自己）→ 空串。
#
# 为什么单图不整体 `json.load`：一张图含上万 foothold + base64 canvas（单文件
# 50~100KB，367 张共 21MB），全解析会白等几百毫秒；这里只从文本里正则挖
# `name` / `streetName` 两个字段，且**只对名表查不到的图**做（占少数）。
_LIST_TTL_SEC = 30.0
_REGION_MOD = 1_000_000
_MAP_NAME_RX = re.compile(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
_MAP_STREET_RX = re.compile(r'"streetName"\s*:\s*"((?:[^"\\]|\\.)*)"')
_PLACEHOLDER_NAMES = re.compile(r"^Map_\d+$")
_PLACEHOLDER_STREETS = {"", "unity", "none", "null", "mapleworld", "maple world", "local"}
_LIST_CACHE: Dict[str, Any] = {"key": None, "at": 0.0, "data": None}


def _read_name_index(path: Optional[str] = None) -> Dict[int, str]:
    """读 `map_name_index.json` 并反转为 `{map_id: 中文名}`；损坏/缺失返回空表。"""
    target = path or NAME_INDEX_PATH
    data, broken = _read_json(target)
    if broken or not isinstance(data, dict):
        return {}
    out: Dict[int, str] = {}
    for name, mid in data.items():
        text = str(name or "").strip()
        if not text:
            continue
        try:
            key = int(mid)
        except (TypeError, ValueError):
            continue
        # 同 id 多名时取最短的（"彩虹村" 优于 "彩虹村杂货店" 这类误配）
        if key not in out or len(text) < len(out[key]):
            out[key] = text
    return out


def _json_unescape(raw: str) -> str:
    """把正则挖出来的 JSON 字符串片段反转义（`\\uXXXX` / 引号）。"""
    try:
        return json.loads('"' + raw + '"')
    except Exception:                       # noqa: BLE001 - 宁可原样返回也不抛
        return raw


def _peek_map_meta(path: str) -> Tuple[str, str]:
    """从单图 JSON 文本里挖 `(name, streetName)`，不整体解析。"""
    try:
        with open(path, encoding="utf-8", errors="replace") as fp:
            text = fp.read()
    except OSError:
        return "", ""
    # 当前导出器每张图恰好各出现一次；万一将来 mobs/npcs 也带 `name`，
    # 正则就分不清层级了 —— 只有这种事发生时退回完整解析（少数文件，慢一点也无所谓）。
    if text.count('"name"') != 1 or text.count('"streetName"') != 1:
        try:
            payload = json.loads(text)
        except Exception:                   # noqa: BLE001 - 半截文件当没有元数据
            return "", ""
        if not isinstance(payload, dict):
            return "", ""
        return str(payload.get("name") or ""), str(payload.get("streetName") or "")
    m_name = _MAP_NAME_RX.search(text)
    m_street = _MAP_STREET_RX.search(text)
    return (_json_unescape(m_name.group(1)) if m_name else "",
            _json_unescape(m_street.group(1)) if m_street else "")


def _clean_map_name(name: Any, map_id: int) -> str:
    """过滤占位名（`Map_211040000` / 与 id 同字串），其余原样返回。"""
    text = str(name or "").strip()
    if not text or text == str(map_id) or _PLACEHOLDER_NAMES.match(text):
        return ""
    return text


def _clean_street(street: Any, name: str) -> str:
    """过滤占位街道名（`UNITY` 等），其余原样返回。"""
    text = str(street or "").strip()
    if not text or text.lower() in _PLACEHOLDER_STREETS or _PLACEHOLDER_NAMES.match(text):
        return ""
    return "" if text == name else text


def _region_town_name(map_id: int, names: Dict[int, str]) -> str:
    """区域城镇名启发式：`211040000 → 211000000`（冰峰雪域）。查不到就空串。"""
    town = (int(map_id) // _REGION_MOD) * _REGION_MOD
    if town <= 0 or town == int(map_id):
        return ""
    return names.get(town, "")


def _single_files(folder: Optional[str]) -> Dict[int, str]:
    """`assets/maps/*.json` → `{map_id: 绝对路径}`（文件名即 id，不读内容）。"""
    out: Dict[int, str] = {}
    if not folder or not os.path.isdir(folder):
        return out
    try:
        names = os.listdir(folder)
    except OSError:
        return out
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".json" or not stem.isdigit():
            continue
        mid = int(stem)
        if mid > 0:
            out[mid] = os.path.join(os.path.abspath(folder), name)
    return out


def _cache_signature(path: str, single_dir: Optional[str],
                     index_path: str, model_ids: Sequence[str]) -> Tuple:
    """清单缓存指纹：目录 mtime + 文件数 + 聚合/名表 mtime&大小 + 模型集合。"""
    def _stat(p: str) -> Tuple[float, int]:
        try:
            st = os.stat(p)
            return round(st.st_mtime, 3), int(st.st_size)
        except OSError:
            return 0.0, 0

    dir_mtime, dir_count = 0.0, 0
    if single_dir and os.path.isdir(single_dir):
        dir_mtime, _sz = _stat(single_dir)
        try:
            dir_count = sum(1 for n in os.listdir(single_dir) if n.endswith(".json"))
        except OSError:
            dir_count = 0
    return (os.path.abspath(path), _stat(path), dir_mtime, dir_count,
            index_path, _stat(index_path), tuple(sorted(str(m) for m in model_ids)))


def list_offline_maps(
    path: str = DEFAULT_OFFLINE_PATH,
    single_dir: Optional[str] = DEFAULT_SINGLE_DIR,
    name_index: Optional[str] = None,
    model_ids: Optional[Iterable[str]] = None,
    refresh: bool = False,
    ttl: float = _LIST_TTL_SEC,
) -> List[Dict[str, Any]]:
    """离线地图清单（轻量、可缓存）：`[{id, name, street, has_model}, …]`。

    与 `offline_map_ids()` 同源（分图目录 ∪ 聚合 JSON），额外补中文名/地区名。
    * 绝不构造 `UnityMapReader`、绝不读 WZ、绝不解码 canvas；
    * 缓存默认 30s（按目录 mtime + 文件数 + 名表指纹失效），`refresh=True` 强制重建；
    * 排序：有怪物模型的排前面（常用挂机图），其余按 id 升序。

    `name_index` / `model_ids` 显式传入便于单测与调用方（Web 侧读 config）。
    """
    ids_models = tuple(sorted(str(m) for m in (model_ids or [])))
    index_path = os.path.abspath(name_index or NAME_INDEX_PATH)
    key = _cache_signature(path, single_dir, index_path, ids_models)
    now = time.time()
    if not refresh:
        cached = _LIST_CACHE.get("data")
        if (cached is not None and _LIST_CACHE.get("key") == key
                and now - float(_LIST_CACHE.get("at") or 0.0) < max(1.0, float(ttl))):
            return [dict(item) for item in cached]

    names = _read_name_index(index_path)
    ids: set = set()
    agg_meta: Dict[int, Tuple[str, str]] = {}
    data, _broken = _read_json(path)
    for key_text, entry in data.items():
        text = str(key_text)
        if text.startswith("_") or not text.isdigit():
            continue
        mid = int(text)
        ids.add(mid)
        if isinstance(entry, dict):
            agg_meta[mid] = (str(entry.get("name") or ""),
                             str(entry.get("streetName") or ""))
    singles = _single_files(single_dir)
    ids.update(singles)

    model_set = {str(m) for m in ids_models}
    out: List[Dict[str, Any]] = []
    for mid in sorted(ids):
        name = names.get(mid, "")
        raw_street = agg_meta.get(mid, ("", ""))[1]
        if not name:
            # 名表查不到才去翻单图（只挖 name/streetName，不解析 foothold/canvas）
            fname, fstreet = _peek_map_meta(singles[mid]) if mid in singles else ("", "")
            name = _clean_map_name(fname or agg_meta.get(mid, ("", ""))[0], mid)
            if not raw_street:
                raw_street = fstreet
        street = _clean_street(raw_street, name)
        street_src = "street" if street else ""
        if not street:
            town = _region_town_name(mid, names)
            if town:
                # 按 id 前缀推的城镇名只是**推定**（个别训练场 id 段与城镇不同名），
                # 用 street_src 标出来，前端显示「推定」，不当事实用。
                street, street_src = town, "town"
        out.append({"id": str(mid), "name": name, "street": street,
                    "street_src": street_src,
                    "has_model": str(mid) in model_set})
    out.sort(key=lambda item: (0 if item["has_model"] else 1, int(item["id"])))

    _LIST_CACHE.update({"key": key, "at": now, "data": out})
    return [dict(item) for item in out]


def map_meta(
    map_id: Any,
    path: str = DEFAULT_OFFLINE_PATH,
    single_dir: Optional[str] = DEFAULT_SINGLE_DIR,
    name_index: Optional[str] = None,
    model_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """单张地图的轻量元数据（清单里没有也能给名表命中的未缓存 id 取名）。

    离线清单 + 名表都拿不到时返回 `{}` —— 调用方据此显示纯编号，绝不编造名字。
    """
    try:
        mid = int(str(map_id).strip())
    except (TypeError, ValueError):
        return {}
    ids_models = tuple(sorted(str(m) for m in (model_ids or [])))
    for item in list_offline_maps(path, single_dir, name_index, ids_models):
        if item.get("id") == str(mid):
            return dict(item)
    names = _read_name_index(name_index or NAME_INDEX_PATH)
    name = names.get(mid, "")
    if not name:
        return {}
    town = _region_town_name(mid, names)
    return {"id": str(mid), "name": name, "street": town,
            "street_src": "town" if town else "",
            "has_model": str(mid) in {str(m) for m in ids_models}}


def write_single_entry(
    map_id: int,
    map_dict: Dict[str, Any],
    folder: Optional[str] = DEFAULT_SINGLE_DIR,
    source: str = "",
) -> Dict[str, Any]:
    """把一张地图写成 `assets/maps/<id>.json`（原子写）；返回摘要。

    C-278：全量提取铺 1000+ 张图时用这个，而不是往 `maps_offline.json` 里堆。
    写前不生成 `.bak`（每图一个备份会淹没 `assets/`），保留手动标定由调用方
    决定「已存在则跳过」还是 `--overwrite` 覆盖。
    """
    map_id = int(map_id)
    if not isinstance(map_dict, dict) or not map_dict:
        raise ValueError(f"地图字典为空，拒绝写入：map_id={map_id}")
    inner = map_dict.get("id")
    if inner is not None and int(inner) != map_id:
        raise ValueError(f"地图字典 id={inner} 与 map_id={map_id} 不一致，拒绝写入")
    target = single_map_path(map_id, folder)
    payload = dict(map_dict)
    payload["_offline_exported_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if source:
        payload["_offline_source"] = source
    _atomic_write(target, payload)
    return {"path": os.path.abspath(target),
            "bytes": os.path.getsize(target) if os.path.isfile(target) else 0}


def _atomic_write(path: str, payload: Any) -> None:
    """同目录临时文件 + os.replace：写一半被打断不会毁掉旧资产。"""
    folder = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=1, sort_keys=True)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def write_offline_entry(
    map_id: int,
    map_dict: Dict[str, Any],
    path: str = DEFAULT_OFFLINE_PATH,
    source: str = "",
    backup_corrupt: bool = True,
) -> Dict[str, Any]:
    """把一张地图合并进离线 JSON（**保留**其它地图），返回摘要。

    - 只覆盖 `str(map_id)` 这一项，其余地图原样保留；
    - 原文件损坏时默认先改名 `<path>.bak` 再重建，避免静默丢掉别人的资产；
    - 地图字典里 `id` 与 map_id 不一致视为调用方 bug，直接拒绝。
    """
    map_id = int(map_id)
    if not isinstance(map_dict, dict) or not map_dict:
        raise ValueError(f"地图字典为空，拒绝写入：map_id={map_id}")
    inner = map_dict.get("id")
    if inner is not None and int(inner) != map_id:
        raise ValueError(f"地图字典 id={inner} 与 map_id={map_id} 不一致，拒绝写入")

    data, broken = _read_json(path)
    backup = ""
    if broken and backup_corrupt and os.path.isfile(path):
        backup = f"{path}.bak"
        try:
            os.replace(path, backup)
        except OSError:
            backup = ""
        data = {}

    old = data.get(str(map_id))
    entry = dict(map_dict)
    entry["_offline_exported_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if source:
        entry["_offline_source"] = source
    data[str(map_id)] = entry
    ids = sorted(int(k) for k in data if str(k).isdigit())
    data[META_KEY] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(ids),
        "map_ids": ids,
    }
    _atomic_write(path, data)
    return {
        "path": os.path.abspath(path),
        "map_id": map_id,
        "replaced": isinstance(old, dict),
        "maps": ids,
        "bytes": os.path.getsize(path) if os.path.isfile(path) else 0,
        "corrupt_backup": backup,
    }


# ----------------------------------------------------------------- 统一加载
def _display_path(path: str) -> str:
    """日志里用的短路径：仓库内用相对路径，仓库外直接给绝对路径（避免 `..\\..\\Temp`）。"""
    full = os.path.abspath(path)
    try:
        rel = os.path.relpath(full, PROJECT_ROOT)
    except ValueError:                            # 跨盘符
        return full
    return full if rel.startswith("..") else rel


def _make_reader(map_root: str):
    """散装 `.img` 优先、打包 `.wz` 兜底（C-273：实际运行客户端只有打包 wz）。"""
    from src.vision.wz_pack_reader import CombinedMapReader

    return CombinedMapReader(
        map_root,
        iv_hex=WZ_IV_HEX,
        parser_root=os.path.join(PROJECT_ROOT, "wz_python_tool"),
        pack_region="auto",
    )


def _is_retro_unity_cache(entry: Optional[Dict[str, Any]]) -> bool:
    """判定离线缓存条目是否源自实际运行的怀旧服 Unity 客户端（非测试端 WZ）。"""
    if not isinstance(entry, dict):
        return False
    if str(entry.get("_source") or "") == "retro_unity":
        return True
    return str(entry.get("_offline_source") or "").startswith(("retro_unity", "unity:"))


def load_map_dict(
    map_id: int,
    client_roots: Sequence[str] = (),
    offline_path: str = DEFAULT_OFFLINE_PATH,
    allow_wz: bool = True,
    unity_roots: Sequence[str] = (),
    allow_unity: bool = True,
    prefer_unity: bool = False,
    single_dir: Optional[str] = DEFAULT_SINGLE_DIR,
) -> Tuple[Dict[str, Any], str]:
    """取地图字典，返回 `(map_dict, source)`。

    取源顺序（D-225 / C-372）：
      1. `prefer_unity` 或**离线缓存里没有这张图**时：怀旧服 WZJS（实际在跑的那个端）
      2. 已导出的怀旧服 Unity 离线缓存（`assets/maps/<id>.json` 等 `_source=retro_unity`），
         严禁被 `allow_wz` 的测试端 WZ（如 BeiDou 179×322）覆盖
      3. 散装 `.img` 的 WZ（测试/对照客户端）
      4. 非怀旧服缓存兜底（`assets/maps_offline.json`）

    为什么不是无条件「怀旧服优先」：`UnityMapReader` 首次要读 640MB bundle（~11s）＋
    另一份 260MB 贴图 bundle，缓存已命中时没必要付这个代价。但**新地图必须走怀旧服**——
    否则会拿到对照客户端那份可能被改过的数据（`104040000` 的 portal 就是这样对不上的）。

    `source` 形如 `unity:104040000` / `wz:104040000.img` / `offline:assets/maps_offline.json`。
    全部拿不到时抛 `MapSourceError`，消息里列出每个候选根目录的状态，不靠猜。
    """
    map_id = int(map_id)
    tried: List[str] = []
    cached, cached_src = load_offline_entry_ex(map_id, offline_path, single_dir)

    use_unity = allow_unity and bool(unity_roots) and (prefer_unity or cached is None)
    if use_unity:
        for root in unity_roots:
            data_root = unity_data_root_of(root)
            if not data_root:
                tried.append(f"{root}: 无 StreamingAssets/aa/w")
                continue
            try:
                reader = _make_unity_reader(data_root)
                has = reader.has_map(map_id)
            except Exception as exc:
                tried.append(f"{root}: 怀旧服解析器不可用（{exc}）")
                continue
            if not has:
                tried.append(f"{root}: 怀旧服 bundle 里无该地图")
                continue
            try:
                payload = reader.load_map(map_id)
            except Exception as exc:
                tried.append(f"{root}: 怀旧服解析失败（{exc}）")
                continue
            if payload:
                return payload, f"unity:{map_id}"
    elif not allow_unity and unity_roots:
        tried.append("（--no-unity：本次已跳过怀旧服 WZJS）")

    # C-372：已有怀旧服 Unity 缓存时直接返回，防止测试端 WZ（如 BeiDou 179×322）覆盖
    if cached and _is_retro_unity_cache(cached):
        return cached, cached_src or f"offline:{_display_path(offline_path)}"

    if allow_wz:
        for root in client_roots:
            map_root = map_root_of(root)
            if not map_root:
                tried.append(f"{root}: 无 Data/Map")
                continue
            try:
                reader = _make_reader(map_root)
            except Exception as exc:
                tried.append(f"{root}: 解析器不可用（{exc}）")
                continue
            if not reader.has_map(map_id):
                tried.append(f"{root}: 缺 {reader.map_path(map_id)}")
                continue
            try:
                payload = reader.load_map(map_id)
            except Exception as exc:
                tried.append(f"{root}: 解析失败（{exc}）")
                continue
            if payload:
                return payload, f"wz:{os.path.basename(reader.map_path(map_id))}"

    if cached:
        return cached, cached_src or f"offline:{_display_path(offline_path)}"

    if not allow_wz:
        tried.append("（--offline-only：本次已跳过本地 WZ）")
    detail = "\n  ".join(tried) if tried else "（未提供客户端目录）"
    raise MapSourceError(
        f"地图 {map_id} 既不在本地客户端也不在离线缓存里。\n"
        f"  已尝试客户端：\n  {detail}\n"
        f"  离线缓存：{_display_path(offline_path)}"
        f"{'（文件不存在）' if not os.path.isfile(offline_path) else '（无该地图）'}\n"
        f"  修复：用 --unity-root 指向怀旧服（含 mxdclassic/…/StreamingAssets/aa/w，"
        f"推荐，新地图一律从这里出数据），或 --client-root 指向已解包的客户端（含 Data/Map），"
        f"或先跑 `python tools/extract_retro_maps.py --source unity --map-id {map_id} --split` 导出离线地图。"
    )
