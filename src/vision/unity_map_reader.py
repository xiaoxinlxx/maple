"""怀旧服（Unity 客户端）`WZJS` 地图数据读取器。

背景（见 DECISIONS D-222 / D-227）：
本机实际运行的是 `Maplestory_Classic.exe`（Unity 6000.3），地图数据不是 WZ，
而是 Addressables bundle `StreamingAssets/aa/w/json_*.bundle` 里
`Assets/WzAssets/Json/Map/Map/MapN/{mapId}.wzjson` 的自定义二进制 `WZJS`。

`WZJS` 布局（实测 104040000 / 105040304 / 211040000 / 101000000 四张图一致）：

    0x00..0x2B   MonoBehaviour 头（m_Name = 地图 id 字符串）
    0x2C..0xBB   自定义头：一组相对「WZJS 起点(0xBC)」的偏移/计数
    0xBC         "WZJS" + u32 版本(5)
    0xC0 起      节点表：32 字节 × nodeCount，8 个 int32
                  [0] 节点 id            [1] 指向父 id
                  [2] 类型(2=容器 6=有值 11/18=…) [3] 名字索引(短名池)
                  [4] 值槽位             [5] ?   [6] ?   [7] 所属父的记录下标
    记录表后     值区：按节点顺序连续存放的定长值
                  foothold = 24 字节 (x1,y1,x2,y2,prev,next)
                  ladderRope = 24 字节 (x,y1,y2,page,uf,isLadder)
                  portal = 16 字节 (x,y,tm,pt)
                  小地图 = portal 区前 6 个 int (width,height,centerX,centerY,mag,0)
    …           短名池（去重后的节点名）+ 偏移表

约束：
- `UnityPy` 只在打开 bundle 时按需加载；本模块不进入 run_grind / VisionWorker 运行链路。
- 值区顺序由客户端的树序列化顺序决定，**不保证**每张图的 portal 都在 foothold 之后，
  因此三类值块都用「特征 + 首尾判定」在值区内独立定位，不依赖固定相对位置。
- foothold 记录**不带 id**，`prev/next` 引用的旧 id 空间与记录顺序无对应关系，
  导出时按几何衔接重建 prev/next（见 `_infer_links`）。
"""
from __future__ import annotations

import re
import os
import statistics
import struct
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

WZJS_MAGIC = b"WZJS"
WZJS_OFFSET = 0xBC
RECORD_SIZE = 32

# 短名池 / 值区在自定义头里的相对偏移位置（相对 WZJS 起点）
HDR_NODE_COUNT = 44
HDR_SHORTNAME_POOL = 152
HDR_SHORTNAME_COUNT_LEGACY = 148


class WzjsReadError(RuntimeError):
    """WZJS 数据无法解析。"""


def _u32(data: bytes, off: int) -> int:
    return struct.unpack_from("<I", data, off)[0]


def _i32(data: bytes, off: int) -> int:
    return struct.unpack_from("<i", data, off)[0]


def find_json_bundle(root: str) -> str:
    """在客户端根目录里找地图 JSON 的 Addressables bundle。

    `root` 可以是客户端根目录（含 `mxdclassic`）或 `mxdclassic` 本身。
    同一个 `aa/w` 下可能有多个 `json_*.bundle`（实测 18 个），只有
    `json_573635e1…` 装的是地图（2000 个 9 位数字名的 MonoBehaviour），
    其余是 NPC/物品等。所以**不能按体积挑**，要按"能不能扫出地图名"挑。
    """
    candidates: List[str] = []
    roots = [root]
    for sub in ("mxdclassic", "Maplestory_Classic", "冒险岛online/mxdclassic"):
        roots.append(os.path.join(root, sub.replace("/", os.sep)))
    for base in roots:
        aa = os.path.join(base, "Maplestory_Classic_Data", "StreamingAssets", "aa", "w")
        if not os.path.isdir(aa):
            continue
        for name in os.listdir(aa):
            if name.startswith("json_") and name.endswith(".bundle"):
                candidates.append(os.path.join(aa, name))
    if not candidates:
        raise FileNotFoundError(
            f"未找到 WZJS 地图 bundle：{root}/*/Maplestory_Classic_Data/StreamingAssets/aa/w/json_*.bundle")
    # 已知地图 bundle 优先（省一次全量扫描）
    known = "json_573635e18aaf09bb1af0a8f165b71c75.bundle"
    for path in candidates:
        if os.path.basename(path) == known:
            return path
    # 回退：逐个试，找能扫出 ≥100 个 9 位数字名的那个
    candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
    try:
        import UnityPy  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise WzjsReadError("缺少 UnityPy，无法识别地图 bundle") from exc
    for path in candidates:
        try:
            env = UnityPy.load(path)
        except Exception:  # noqa: BLE001
            continue
        hits = 0
        for obj in env.objects:
            if obj.type.name != "MonoBehaviour":
                continue
            try:
                name = obj.peek_name()
            except Exception:  # noqa: BLE001
                continue
            if name and name.isdigit() and len(name) == 9:
                hits += 1
                if hits >= 100:
                    return path
    raise FileNotFoundError(f"aa/w 下的 json_*.bundle 里没有地图数据：{root}")


def _find_spritesheet_bundle(root: str) -> Optional[str]:
    """小地图贴图在 `spritesheet_*.bundle` 里，对象名 `{mapId}_0`（Texture2D）。"""
    roots = [root]
    for sub in ("mxdclassic", "Maplestory_Classic", "冒险岛online/mxdclassic"):
        roots.append(os.path.join(root, sub.replace("/", os.sep)))
    best: Optional[Tuple[int, str]] = None
    for base in roots:
        aa = os.path.join(base, "Maplestory_Classic_Data", "StreamingAssets", "aa", "w")
        if not os.path.isdir(aa):
            continue
        for name in os.listdir(aa):
            if not (name.startswith("spritesheet_") and name.endswith(".bundle")):
                continue
            path = os.path.join(aa, name)
            size = os.path.getsize(path)
            if best is None or size > best[0]:
                best = (size, path)
    return best[1] if best else None


def parse_wzjs(data: bytes) -> Dict[str, Any]:
    """把一份 `WZJS` 原始字节解析成结构化字典。"""
    if len(data) < WZJS_OFFSET + 8 or data[WZJS_OFFSET:WZJS_OFFSET + 4] != WZJS_MAGIC:
        raise WzjsReadError("缺少 WZJS 魔数，不是地图 JSON")
    version = _u32(data, WZJS_OFFSET + 4)
    node_count = _u32(data, HDR_NODE_COUNT)
    if not (0 < node_count < 2_000_000):
        raise WzjsReadError(f"节点数异常：{node_count}")

    records_end = WZJS_OFFSET + RECORD_SIZE * node_count
    pool_off = _u32(data, HDR_SHORTNAME_POOL) + WZJS_OFFSET
    if not (records_end < pool_off <= len(data)):
        raise WzjsReadError(f"短名池偏移异常：{pool_off:#x}（记录区结束 {records_end:#x}）")

    records = [
        struct.unpack_from("<8i", data, WZJS_OFFSET + RECORD_SIZE * i)
        for i in range(node_count)
    ]
    names = _read_short_names(data, pool_off, _u32(data, 156) + WZJS_OFFSET)
    value_area = (records_end, pool_off)

    footholds, fh_span = _scan_footholds(data, *value_area)
    portals, pt_span = _scan_portals(data, *value_area)
    ropes, ld_span = _scan_ladders(data, *value_area)
    minimap = _read_minimap(data, pt_span[0] if pt_span else 0)
    roots = _find_root_nodes(records, names)

    return {
        "version": version,
        "node_count": node_count,
        "name_count": len(names),
        "names": names,
        "records": records,
        "value_area": value_area,
        "footholds": footholds,
        "portals": portals,
        "ladder_ropes": ropes,
        "mini_map": minimap,
        "roots": roots,
        "spans": {"foothold": fh_span, "portal": pt_span, "ladder": ld_span},
        "life_count": _life_count(records, names),
    }


def _life_count(records: List[Tuple[int, ...]], names: List[str]) -> int:
    """`life` 节点的子节点数 = 该图的刷怪/NPC 条目数。

    D-227（待确认）：WZJS 的 **值区** 尚未解码，所以拿不到每个条目的
    `type`（m/n）、`id`、`x/y`、`rx0/rx1` —— 只能拿到"有几条"。
    这对 `--field-only` 够用（野外图 life 必然 > 0），但**分不出怪和 NPC**，
    所以城镇也会命中；`mobs` 列表仍为空，不要拿它当刷怪点用。
    """
    if "life" not in names:
        return 0
    idx = names.index("life")
    for rec in records:
        if rec[3] == idx:
            try:
                return max(0, int(rec[6]))
            except (IndexError, TypeError, ValueError):
                return 0
    return 0


def parse_wzjs_meta(data: bytes) -> Dict[str, int]:
    """**只**读头 + 节点表 + 短名池，不扫值区（约 5~15ms，对比整图 0.9~2s）。

    给 `--field-only` 之类"还没决定要不要这张图"的场景做预筛：
    没有 `life` 节点的地图直接判掉，不必为它付整块 foothold/portal 扫描的代价。
    返回 `{"version", "node_count", "life_count", "foothold_children"}`。
    """
    if len(data) < WZJS_OFFSET + 8 or data[WZJS_OFFSET:WZJS_OFFSET + 4] != WZJS_MAGIC:
        raise WzjsReadError("缺少 WZJS 魔数，不是地图 JSON")
    node_count = _u32(data, HDR_NODE_COUNT)
    if not (0 < node_count < 2_000_000):
        raise WzjsReadError(f"节点数异常：{node_count}")
    records_end = WZJS_OFFSET + RECORD_SIZE * node_count
    pool_off = _u32(data, HDR_SHORTNAME_POOL) + WZJS_OFFSET
    if not (records_end < pool_off <= len(data)):
        raise WzjsReadError(f"短名池偏移异常：{pool_off:#x}（记录区结束 {records_end:#x}）")
    records = [
        struct.unpack_from("<8i", data, WZJS_OFFSET + RECORD_SIZE * i)
        for i in range(node_count)
    ]
    names = _read_short_names(data, pool_off, _u32(data, 156) + WZJS_OFFSET)
    roots = _find_root_nodes(records, names)
    return {
        "version": _u32(data, WZJS_OFFSET + 4),
        "node_count": node_count,
        "life_count": _life_count(records, names),
        "foothold_children": int((roots.get("foothold") or {}).get("children") or 0),
    }


def _find_root_nodes(records: List[Tuple[int, ...]], names: List[str]) -> Dict[str, Dict[str, int]]:
    """定位 foothold / portal / ladderRope / miniMap 这几个顶层节点。

    记录 8 个字段实测含义：
      [0] 节点 id  [1] 父 id  [2] 类型  [3] 名字索引
      [4] 值槽位   [5] 首子记录  [6] **子节点数**  [7] 所属父记录下标
    `children` 用来交叉校验扫描结果（portal 实测 = 子节点数 或 子节点数 - 1，
    其中额外的 1 个是随附的辅助节点）。
    """
    out: Dict[str, Dict[str, int]] = {}
    for key in ("foothold", "portal", "ladderRope", "miniMap"):
        if key not in names:
            continue
        idx = names.index(key)
        for ri, rec in enumerate(records):
            if rec[3] == idx:
                out[key] = {"record": ri, "id": rec[0], "children": rec[6], "slot": rec[4]}
                break
    return out


def _read_short_names(data: bytes, pool_off: int, tab_off: int) -> List[str]:
    """读短名池。

    布局：`[池字符串][偏移表]`。偏移表可能分两段（主表 + 以 0 分隔的尾表），
    两段合起来才是全部名字（104040000 实测 369 + 15 = 384）。
    """
    vals: List[int] = []
    p = tab_off
    if p + 4 > len(data):
        return []
    if _u32(data, p) != 0 and p + 8 <= len(data) and _u32(data, p + 4) == 0:
        p += 4          # 某些图在表前有 4 字节 pad
    while p + 4 <= len(data):
        v = _u32(data, p)
        if vals and v <= vals[-1]:
            break
        vals.append(v)
        p += 4
    # 尾表：主表后可能有 0 分隔的第二段
    if p + 4 <= len(data) and _u32(data, p) == 0:
        q = p + 4
        tail: List[int] = []
        while q + 4 <= len(data):
            v = _u32(data, q)
            if tail and v <= tail[-1]:
                break
            if v == 0:
                break
            tail.append(v)
            q += 4
        if tail and (not vals or tail[0] > vals[-1]):
            vals.extend(tail)
    if len(vals) < 2:
        return []
    names: List[str] = []
    for i, off in enumerate(vals):
        nxt = vals[i + 1] if i + 1 < len(vals) else off + 2
        raw = data[pool_off + off: pool_off + nxt]
        names.append(raw.decode("utf-8", "replace"))
    return names


def _foothold_valid(f: Sequence[int]) -> bool:
    x1, y1, x2, y2, pr, nx = f
    if not (-200000 <= x1 <= 200000 and -200000 <= y1 <= 200000):
        return False
    if not (-200000 <= x2 <= 200000 and -200000 <= y2 <= 200000):
        return False
    return 0 <= pr <= 1000000 and 0 <= nx <= 1000000


def _is_foothold_junk(f: Sequence[int]) -> bool:
    """首条垃圾判定：索引表/填充/单值被误当成 foothold 的典型形态。

    实测 211040000 块首条是 (-85, 1, 0, 0, 0, 0)，属于前一段数据的尾巴；
    真实 foothold 不会同时出现 `x2 = y2 = 0`。
    """
    x1, y1, x2, y2, pr, nx = f
    if pr == 0 and nx == 0 and x1 == 0 and y1 == 0 and abs(x2) + abs(y2) < 1000:
        return True
    if x2 == 0 and y2 == 0 and abs(x1) + abs(y1) < 1000:
        return True
    return False


def _scan_footholds(data: bytes, start: int, end: int) -> Tuple[List[Dict[str, int]], Tuple[int, int]]:
    """在值区里定位 foothold 块。

    判据：24 字节一组，坐标/链字段在合理范围；块内「段长」中位数 ≥ 15
    （真实 foothold 段长为 0 或 15 的倍数，索引表差值只有 1~2）。
    """
    best: Optional[Tuple[int, int]] = None   # (length, pos)
    for s in range(start, end - 24 * 8, 4):
        if _is_foothold_junk(struct.unpack_from("<6i", data, s)):
            continue
        n = 0
        p = s
        while p + 24 <= end:
            f = struct.unpack_from("<6i", data, p)
            if not _foothold_valid(f):
                break
            n += 1
            p += 24
        if n < 8:
            continue
        recs = [struct.unpack_from("<6i", data, s + 24 * i) for i in range(n)]
        med = statistics.median(max(abs(r[2] - r[0]), abs(r[3] - r[1])) for r in recs)
        if med < 15:
            continue
        if best is None or n > best[0]:
            best = (n, s)
    if best is None:
        return [], (0, 0)
    n, s = best
    out = []
    for i in range(n):
        x1, y1, x2, y2, pr, nx = struct.unpack_from("<6i", data, s + 24 * i)
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "prev": pr, "next": nx, "_order": i})
    return out, (s, s + 24 * n)


def _portal_valid(f: Sequence[int]) -> bool:
    x, y, tm, pt = f
    if not (-200000 <= x <= 200000 and -200000 <= y <= 200000):
        return False
    if not (0 <= pt <= 20):
        return False
    return tm == 999999999 or 100000000 <= tm <= 999999999


def _scan_portals(data: bytes, start: int, end: int) -> Tuple[List[Dict[str, int]], Tuple[int, int]]:
    best: Optional[Tuple[int, int]] = None
    for s in range(start, end - 16 * 3, 4):
        n = 0
        p = s
        while p + 16 <= end:
            if not _portal_valid(struct.unpack_from("<4i", data, p)):
                break
            n += 1
            p += 16
        if n >= 3 and (best is None or n > best[0]):
            best = (n, s)
    if best is None:
        return [], (0, 0)
    n, s = best
    out = []
    for i in range(n):
        x, y, tm, pt = struct.unpack_from("<4i", data, s + 16 * i)
        out.append({"x": x, "y": y, "tm": tm, "pt": pt, "_order": i})
    return out, (s, s + 16 * n)


def _ladder_valid(f: Sequence[int]) -> bool:
    x, y1, y2, page, _uf, _isl = f
    if not (-200000 <= x <= 200000 and -200000 <= y1 <= 200000 and -200000 <= y2 <= 200000):
        return False
    # page 实测出现 1..5（211040000 有 page=4/5），不是固定 1..3
    return 1 <= page <= 8 and abs(y2 - y1) >= 15


def _scan_ladders(data: bytes, start: int, end: int) -> Tuple[List[Dict[str, int]], Tuple[int, int]]:
    best: Optional[Tuple[int, int]] = None
    for s in range(start, end - 24 * 3, 4):
        n = 0
        p = s
        while p + 24 <= end:
            if not _ladder_valid(struct.unpack_from("<6i", data, p)):
                break
            n += 1
            p += 24
        if n >= 2 and (best is None or n > best[0]):
            best = (n, s)
    if best is None:
        return [], (0, 0)
    n, s = best
    out = []
    for i in range(n):
        x, y1, y2, page, uf, is_ladder = struct.unpack_from("<6i", data, s + 24 * i)
        out.append({"x": x, "y1": y1, "y2": y2, "page": page,
                    "uf": uf, "l": is_ladder, "_order": i})
    return out, (s, s + 24 * n)


def _read_minimap(data: bytes, portal_start: int) -> Dict[str, int]:
    """小地图元数据紧挨在 portal 值区之前：6 个 int (width,height,centerX,centerY,mag,pad)。"""
    if portal_start < 24:
        return {}
    vals = [_i32(data, portal_start - 24 + 4 * i) for i in range(6)]
    width, height, cx, cy, mag = vals[0], vals[1], vals[2], vals[3], vals[4]
    if not (0 < width <= 100000 and 0 < height <= 100000):
        return {}
    if not (0 < mag <= 64):
        return {}
    return {"width": width, "height": height,
            "centerX": cx, "centerY": cy, "magnification": mag}


def _infer_links(footholds: List[Dict[str, int]], tol: int = 20) -> None:
    """按几何衔接重建 prev/next。

    WZJS 不保存 foothold 的 id，`prev/next` 里的旧 id 空间与记录顺序无对应关系
    （实测 104040000 的互指率只有 2%），所以这里用端点衔接推断：
    右端点 (x2,y2) 与另一段左端点 (x1,y1) 距离 ≤ tol 就认为可续接。
    """
    n = len(footholds)
    for i, f in enumerate(footholds):
        f["id"] = i + 1
    for f in footholds:
        f["prev"] = 0
        f["next"] = 0
    for i, f in enumerate(footholds):
        best_nx = (tol + 1, 0)
        best_pr = (tol + 1, 0)
        for j, g in enumerate(footholds):
            if i == j:
                continue
            dn = max(abs(g["x1"] - f["x2"]), abs(g["y1"] - f["y2"]))
            dp = max(abs(g["x2"] - f["x1"]), abs(g["y2"] - f["y1"]))
            if dn <= tol and dn < best_nx[0]:
                best_nx = (dn, j + 1)
            if dp <= tol and dp < best_pr[0]:
                best_pr = (dn + 0, j + 1)
        f["next"] = best_nx[1]
        f["prev"] = best_pr[1]


def _alias_padded(table: Dict[str, Any]) -> Dict[str, Any]:
    """给"零填充的 9 位数字名"建一个去零别名（C-278）。

    实测：bundle 里除 `101000000` 这类标准 id，还存在 `001000000` / `000020000` 这种
    **补零到 9 位**的资源名。`int("001000000")` 会变成 `1000000`，若只按去零后的
    字符串回查就永远命中不到（本轮 40 张里 26 张"地图不存在"就是这么来的）。
    """
    for key in list(table.keys()):
        if len(key) == 9 and key.isdigit():
            alias = str(int(key))
            if alias != key:
                table.setdefault(alias, table[key])
    return table


class UnityMapReader:
    """从怀旧服（Unity）客户端读取地图，接口对齐 `WzMapReader`。"""

    def __init__(self, client_root: str):
        self.root = os.path.abspath(client_root)
        self.bundle_path = find_json_bundle(self.root)
        self._env = None
        self._objects: Optional[Dict[str, Any]] = None
        self._canvas_env = None
        self._canvas_objects: Optional[Dict[str, Any]] = None
        self._cache: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ---- bundle ----
    def _env_objects(self) -> Dict[str, Any]:
        if self._objects is not None:
            return self._objects
        try:
            import UnityPy  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - 只在缺少依赖时触发
            raise WzjsReadError("缺少 UnityPy，无法读取 Unity 客户端 bundle") from exc
        env = UnityPy.load(self.bundle_path)
        table: Dict[str, Any] = {}
        for obj in env.objects:
            if obj.type.name != "MonoBehaviour":
                continue
            try:
                name = obj.peek_name()
            except Exception:  # noqa: BLE001
                continue
            base = os.path.basename(name or "")
            if base and base not in table:
                table[base] = obj
        _alias_padded(table)
        self._env = env
        self._objects = table
        return table

    def list_map_ids(self) -> List[int]:
        ids = []
        for name in self._env_objects():
            if name.isdigit() and len(name) == 9:
                ids.append(int(name))
        return sorted(ids)

    def has_map(self, map_id: int) -> bool:
        return str(int(map_id)) in self._env_objects()

    def life_count(self, map_id: int) -> int:
        """该图 `life` 条目数（怪 + NPC）；**不扫值区**，约 10ms（D-227 / C-278）。"""
        map_id = int(map_id)
        cached = self._cache.get(map_id)
        if cached is not None:
            return int(cached.get("life_count") or 0)
        obj = self._env_objects().get(str(map_id))
        if obj is None:
            raise FileNotFoundError(f"怀旧服客户端里没有地图 {map_id}")
        return int(parse_wzjs_meta(bytes(obj.get_raw_data()))["life_count"])

    def load_map(self, map_id: int, with_canvas: bool = False) -> Dict[str, Any]:
        map_id = int(map_id)
        with self._lock:
            cached = self._cache.get(map_id)
            if cached is not None:
                if with_canvas and "canvas" not in cached.get("miniMap", {}):
                    canvas = self._load_canvas(map_id)
                    if canvas:
                        cached["miniMap"].update(canvas["meta"])
                        cached["miniMap"]["canvas"] = canvas["png_b64"]
                return cached
            obj = self._env_objects().get(str(map_id))
            if obj is None:
                raise FileNotFoundError(f"怀旧服客户端里没有地图 {map_id}")
            raw = obj.get_raw_data()
            parsed = parse_wzjs(bytes(raw))
            payload = _to_map_dict(parsed, map_id, self.bundle_path)
            if with_canvas:
                canvas = self._load_canvas(map_id)
                if canvas:
                    payload["miniMap"].update(canvas["meta"])
                    payload["miniMap"]["canvas"] = canvas["png_b64"]
            self._cache[map_id] = payload
            return payload

    # ---- C-341：Obj 放置（图层里的 oS/l0/l1/l2 + x/y/z）----
    OBJ_KEYS = ("oS", "l0", "l1", "l2", "x", "y", "z")

    def _record_children(self, records: List[Tuple[int, ...]], rid: int) -> List[int]:
        """按 [父记录下标] 取子记录（records[i][7] == rid）。"""
        out = []
        for i, r in enumerate(records):
            try:
                if int(r[7]) == int(rid):
                    out.append(i)
            except (IndexError, TypeError, ValueError):
                continue
        return out

    def _record_value(self, data: bytes, parsed: Dict[str, Any], rec) -> Any:
        """把一条记录的"值槽位"解出来：能当短名索引就当字符串，否则按 int32 读。"""
        names = parsed.get("names") or []
        va = parsed.get("value_area") or (0, 0)
        slot = int(rec[4])
        if slot < 0:
            return None
        # ① 短名池索引（字符串值：oS / l0 / l1 / l2）
        if 0 <= slot < len(names) and names[slot]:
            return names[slot]
        # ② 值区 int32（x / y / z）
        try:
            off = int(va[0]) + slot * 4
            if 0 <= off <= len(data) - 4:
                return struct.unpack_from("<i", data, off)[0]
        except Exception:
            return None
        return None

    def load_objects(self, map_id: int,
                     bounds: Optional[Tuple[float, float, float, float]] = None
                     ) -> List[Dict[str, Any]]:
        """解析该图的 Obj 放置列表：``[{oS,l0,l1,l2,x,y,z,raw}]``。

        只读 bundle 内存字节；节点树按 WZJS 记录的 `[名字索引] / [父记录下标]` 关系遍历。
        解析不出 `oS/l0/l1/l2` 的条目会被丢弃（宁可留空也不猜）。
        """
        map_id = int(map_id)
        obj = self._env_objects().get(str(map_id))
        if obj is None:
            return []
        try:
            data = bytes(obj.get_raw_data())
            parsed = parse_wzjs(data)
        except Exception:
            return []
        names = parsed.get("names") or []
        records = parsed.get("records") or []
        if "obj" not in names:
            return []
        obj_name_idx = names.index("obj")
        # 取"子节点最多"的 obj 记录作为图层容器
        cands = [ri for ri, r in enumerate(records) if int(r[3]) == obj_name_idx]
        if not cands:
            return []
        cands.sort(key=lambda ri: int(records[ri][6]), reverse=True)
        container = cands[0]
        out: List[Dict[str, Any]] = []
        for layer in self._record_children(records, container):
            item: Dict[str, Any] = {}
            # 图层节点自身的属性
            for ch in self._record_children(records, layer):
                try:
                    nm = names[int(records[ch][3])]
                except (IndexError, TypeError, ValueError):
                    continue
                if nm in self.OBJ_KEYS:
                    item[nm] = self._record_value(data, parsed, records[ch])
                elif nm in ("obj", "obj0", "obj1") and isinstance(item, dict):
                    pass
            # 没有 oS 的图层跳到下一层再找（obj 内可能再套一层）
            if "oS" not in item:
                for sub in self._record_children(records, layer):
                    for ch in self._record_children(records, sub):
                        try:
                            nm = names[int(records[ch][3])]
                        except (IndexError, TypeError, ValueError):
                            continue
                        if nm in self.OBJ_KEYS and nm not in item:
                            item[nm] = self._record_value(data, parsed, records[ch])
            if "oS" not in item:
                continue
            def _i(v, d=0):
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return d
            rec = {"oS": str(item.get("oS") or ""),
                   "l0": str(item.get("l0") or ""),
                   "l1": str(item.get("l1") or ""),
                   "l2": str(item.get("l2") or ""),
                   "x": _i(item.get("x")), "y": _i(item.get("y")),
                   "z": _i(item.get("z")), "layer": int(layer)}
            # C-341：**严格校验**。WZJS 的值编码还没完全解出来时，按名字索引猜出来的
            # 字符串/整数看着"像模像样"但其实是错的（实测把地图 ID 当成 oS）。
            # 宁可返回空（工具侧就留空走兜底），也绝不把错数据写进索引。
            if not self._obj_record_sane(rec, map_id, bounds):
                continue
            out.append(rec)
        if not out:
            self._last_obj_error = ("WZJS 值编码未解：obj 记录的 oS/x 不通过合理性校验"
                                    "（见 D-288，宁可留空）")
        else:
            self._last_obj_error = ""
        return out

    _OBJ_TOKEN_RE = re.compile(r"^[0-9A-Za-z_]{1,32}$")

    def _obj_record_sane(self, rec: Dict[str, Any], map_id: int,
                         bounds: Optional[Tuple[float, float, float, float]] = None) -> bool:
        """Obj 记录合理性：键是短 token、坐标在合理范围、oS 不等于地图 ID。"""
        try:
            for k in ("oS", "l0", "l1", "l2"):
                v = str(rec.get(k) or "")
                if not self._OBJ_TOKEN_RE.fullmatch(v):
                    return False
                if v.isdigit() and int(v) >= 10_000_000:      # 地图 ID 被误当 oS/l*
                    return False
            if str(rec.get("oS")) == str(int(map_id)):
                return False
            x, y = int(rec.get("x") or 0), int(rec.get("y") or 0)
            if not (-100_000 <= x <= 100_000 and -100_000 <= y <= 100_000):
                return False
            # 图上 Obj 的 x 分布应与 foothold 范围同量级（差太远说明解错）
            if abs(x) > 20_000 and abs(x) > 10 * max(1, abs(y)):
                return False
            # C-341：**包围盒校验**（最有效的一条）。Obj 必须落在这张图梯绳的
            # x/y 范围 ±400px 内；WZJS 值编码没解对时，解出来的坐标会散落在
            # 完全无关的位置（实测把 y=105 塞进 y∈[-755,-419] 的雪地图）。
            if bounds is not None:
                x0, x1, y0, y1 = bounds
                if not (x0 - 400 <= x <= x1 + 400):
                    return False
                if not (y0 - 400 <= y <= y1 + 400):
                    return False
            # 单字符 oS 基本是名字池错位（真实贴图键至少两位）
            if len(str(rec.get("oS") or "")) < 2:
                return False
        except (TypeError, ValueError):
            return False
        return True

    # ---- 小地图贴图（图集里按 alpha 裁边）----
    def _canvas_objects_map(self) -> Dict[str, Any]:
        if self._canvas_objects is not None:
            return self._canvas_objects
        try:
            import UnityPy  # noqa: PLC0415
        except ImportError:  # pragma: no cover
            return {}
        bundle = _find_spritesheet_bundle(self.root)
        if not bundle:
            self._canvas_objects = {}
            return self._canvas_objects
        env = UnityPy.load(bundle)
        table: Dict[str, Any] = {}
        for obj in env.objects:
            if obj.type.name != "Texture2D":
                continue
            try:
                name = obj.peek_name()
            except Exception:  # noqa: BLE001
                continue
            if name and name.endswith("_0") and name[:-2].isdigit():
                table[name[:-2]] = obj
        _alias_padded(table)
        self._canvas_env = env
        self._canvas_objects = table
        return table

    def _load_canvas(self, map_id: int) -> Optional[Dict[str, Any]]:
        obj = self._canvas_objects_map().get(str(int(map_id)))
        if obj is None:
            return None
        try:
            import base64  # noqa: PLC0415
            import io  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415

            tex = obj.read()
            img = tex.image
            if img.mode != "RGBA":
                img = img.convert("RGBA")
            bbox = img.getbbox()
            if not bbox:
                return None
            crop = img.crop(bbox)
            # 透明底合成到黑底：下游黄点/轮廓识别按 WZ 的黑底白线处理
            flat = Image.new("RGB", crop.size, (0, 0, 0))
            flat.paste(crop, mask=crop.split()[3])
            buf = io.BytesIO()
            flat.save(buf, format="PNG")
            return {
                "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                "meta": {"canvasWidth": flat.width, "canvasHeight": flat.height,
                         "_canvas_bbox": list(bbox)},
            }
        except Exception:  # noqa: BLE001
            return None


def _to_map_dict(parsed: Dict[str, Any], map_id: int, source: str) -> Dict[str, Any]:
    footholds = [dict(f) for f in parsed["footholds"]]
    _infer_links(footholds)
    for f in footholds:
        f.pop("_order", None)

    ropes = []
    for i, r in enumerate(parsed["ladder_ropes"]):
        ropes.append({"id": i + 1, "x": r["x"], "y1": r["y1"], "y2": r["y2"],
                      "page": r["page"], "uf": r["uf"], "l": r["l"],
                      "isLadder": bool(r["l"])})
    portals = []
    for i, p in enumerate(parsed["portals"]):
        portals.append({"id": i, "x": p["x"], "y": p["y"], "tm": p["tm"], "pt": p["pt"],
                        "pn": "", "tn": "", "toMap": p["tm"], "toName": "",
                        "portalName": "", "type": p["pt"]})

    mini = dict(parsed["mini_map"])
    mini.setdefault("canvasWidth", 0)
    mini.setdefault("canvasHeight", 0)

    return {
        "id": map_id,
        "name": f"Map_{map_id}",
        "streetName": "UNITY",
        "backgroundMusic": "",
        "returnMap": 999999999,
        "isReturnMap": False,
        "isTown": False,
        "mapMark": "",
        "mobRate": 1.0,
        "miniMap": mini,
        "vrBounds": None,
        "footholds": footholds,
        "ladderRopes": ropes,
        "portals": portals,
        "mobs": [],
        "npcs": [],
        # D-227：只有条目数，没有具体刷怪点（值区未解码）；见 `_life_count`
        "life_count": int(parsed.get("life_count") or 0),
        "_source": "unity_wzjs",
        "_source_path": source,
    }
