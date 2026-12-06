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
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OFFLINE_PATH = os.path.join(PROJECT_ROOT, "assets", "maps_offline.json")
# C-278：分图缓存目录。全量提取时一张图一个 JSON，避免单文件几十 MB 拖慢启动。
DEFAULT_SINGLE_DIR = os.path.join(PROJECT_ROOT, "assets", "maps")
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

    取源顺序（D-225）：
      1. `prefer_unity` 或**离线缓存里没有这张图**时：怀旧服 WZJS（实际在跑的那个端）
      2. 散装 `.img` 的 WZ（测试/对照客户端）
      3. `assets/maps_offline.json`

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
