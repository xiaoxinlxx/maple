"""extract_retro_maps.py - 怀旧服地图数据提取与导入（C-248）

目标
----
把**怀旧服客户端**里的地图数据（footHold / ladderRope / portal / life / miniMap）
提取成项目现有 `assets/maps_offline.json` 的格式，让 `MinimapLocator` / `PathFSM`
在**没有客户端在线**时也能离线建图。

支持的数据源（`--source auto` 会自动判断）
-------------------------------------------
1. `wz`  —— 标准客户端 `Data/Map/**/xxx.img`（现成 `WzMapReader` 直接读）
2. `xml` —— Harepacker / HaRepacker 等工具"导出 XML"的目录（`<imgdir name="foothold">`）
3. `json`—— 同工具导出的 JSON 目录，或本项目自己导出的 offline 片段
4. `unity` —— **怀旧服（Unity）客户端**的 `StreamingAssets/aa/w` bundle（D-225）
   > **新地图一律用这个源**：`python tools/extract_retro_maps.py --source unity --map-id 104040000`
   > 它会自动从 `config.json: unity_client_root`（或 `--client-root`）找到客户端，
   > 解 `json_*.bundle` 里的 WZJS 二进制 + `spritesheet_*.bundle` 里的小地图贴图（自动裁边）。
   > 首载要读 640MB + 260MB 两个 bundle（约 11s），之后同一个进程内复用。

字段对齐（与 `assets/maps_offline.json` 100% 一致）
---------------------------------------------------
```
{
  "id": 211040000, "name": "...", "streetName": "...",
  "footholds":  [{"id","x1","y1","x2","y2","prev","next","groupId","layerId","piece"}],
  "ladderRopes":[{"id","x","y1","y2","l","isLadder","page","uf"}],
  "portals":   [{"id","pn","pt","x","y","tm","tn","portalName","toMap","toName","type"}],
  "mobs":      [{"id": 野怪ID}],
  "npcs":      [{"id": NPCID}],
  "miniMap":   {"canvas": "<base64 PNG>", "canvasWidth","canvasHeight",
                "width","height","centerX","centerY","magnification"},
  "vrBounds":  null | {"left","top","right","bottom"}
}
```
`miniMap.canvas` 必须是 **base64 PNG**（`MinimapLocator` 直接 `imdecode` 它）。

安全合并
--------
- 默认 `--merge`：写前自动 `.bak` 备份；**保留已存在的手动标定参数**
  （`x_offset` / `y_offset` / `minimap_x_offset` / `custom_fence*` / `fence_*` 等）。
- `--overwrite`：连手动参数一起覆盖（慎用）。

用法
----
```
python tools/extract_retro_maps.py --client-root "D:/Retro/Data/Map" --map-id 211040000
python tools/extract_retro_maps.py --client-root D:/Retro --source xml --map-name 冰原
python tools/extract_retro_maps.py --client-root D:/Retro --all --dry-run
```
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OFFLINE_PATH = os.path.join(ROOT, "assets", "maps_offline.json")
NAME_INDEX_PATH = os.path.join(ROOT, "assets", "map_name_index.json")

# 这些键属于“人工标定/实测参数”，merge 时必须保留旧值
MANUAL_KEYS = (
    "x_offset", "y_offset", "minimap_x_offset", "minimap_y_offset",
    "custom_fence", "custom_fence_bounds", "fence_margin_px",
    "fence_left_margin_px", "fence_right_margin_px", "fence_release_extra_px",
    "rope_x_bias", "foot_offset_px", "note",
)

# C-248：GBK 内容被 big5 解码会变成"貌似正常的中文"（`珧紿腔鍰芩`），
# 而 big5 内容被 gb18030 解码会产出**私用区字符**（\ue019 这类）——
# 所以按"私用区/罕见区字符罚分"挑最优解码，gb18030 优先于 big5。
TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5", "cp950", "cp932")


# ================================================================
#  通用小工具
# ================================================================
def _decode_score(text: str) -> float:
    """给一种解码结果打分：私用区/罕见区字符重罚，常见汉字加分。"""
    score = 0.0
    for ch in text:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF:
            score += 1.0
        elif 0xE000 <= o <= 0xF8FF or 0x3400 <= o <= 0x4DBF:
            score -= 8.0            # 私用区/扩展 A：几乎必然是解错
        elif o > 0xFFFF:
            score -= 4.0
        elif ch == "\ufffd":
            score -= 20.0
    return score


def decode_text(raw) -> str:
    """C-248：怀旧服名称表编码兼容（UTF-8 / GB18030 / GBK / Big5 / CP950 / Shift-JIS）。

    逐编码严格解码，取"私用区最少、常见汉字最多"的那个；同分按优先级
    （utf-8 → gb18030 → gbk → big5）。这样 `野猪的领土`(GBK) 与 `野豬的領土`(Big5)
    都能解对，不会互相串。
    """
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    try:
        data = bytes(raw)
    except (TypeError, ValueError):
        return str(raw)
    # ① UTF-8 先试：它是自校验编码，能严格解出就一定是对的
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    # ② 传统编码：按"私用区罚分"挑最优
    best, best_score = None, None
    for enc in TEXT_ENCODINGS:
        try:
            text = data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        sc = _decode_score(text)
        if best is None or sc > best_score:
            best, best_score = text, sc
    if best is not None:
        return best
    return data.decode("latin-1", errors="replace")


def _int(v, default=0) -> int:
    try:
        if isinstance(v, str):
            v = v.strip()
            if v.lower().startswith("0x"):
                return int(v, 16)
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _png_b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _norm_canvas_payload(text: str):
    """把 XML/JSON 里的 canvas 载荷转成 base64 PNG 字符串。

    支持：① 已是 base64 PNG；② 十六进制字节串；③ `data:image/png;base64,...`。
    """
    if not text:
        return None
    t = str(text).strip()
    if t.startswith("data:image"):
        t = t.split(",", 1)[-1]
    if t.startswith("iVBOR") or (len(t) > 40 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", t)):
        return re.sub(r"\s+", "", t)
    hx = re.sub(r"[^0-9a-fA-F]", "", t)
    if len(hx) >= 16 and len(hx) % 2 == 0:
        try:
            raw = bytes.fromhex(hx)
            if raw[:8] == b"\x89PNG\r\n\x1a\n":
                return _png_b64(raw)
        except ValueError:
            pass
    return None


# ================================================================
#  数据源：Harepacker XML
# ================================================================
def _xml_children(node, name=None):
    if node is None:
        return []
    if name is None:
        return list(node)
    return [c for c in node if str(c.get("name")) == name]


def _xml_imgdir(node, name=None):
    if node is None:
        return None
    for c in node:
        if c.tag == "imgdir" and (name is None or c.get("name") == name):
            return c
    return None


def _xml_int(node, name, default=0) -> int:
    for c in node or []:
        if c.get("name") == name:
            return _int(c.get("value"), default)
    return default


def _xml_str(node, name, default="") -> str:
    for c in node or []:
        if c.get("name") == name:
            return decode_text(c.get("value") or (c.text or ""))
    return default


def _xml_canvas(node, base_dir: str, hint: str = ""):
    """解析 Harepacker 的 `<canvas>` / `<extended name="png">` / 同名 PNG 文件。"""
    if node is None:
        return None
    for c in node:
        nm = str(c.get("name"))
        if c.tag == "extended" and "png" in nm.lower():
            got = _norm_canvas_payload(c.get("value") or (c.text or ""))
            if got:
                return got
            child = next(iter(list(c)), None)
            if child is not None:
                got = _norm_canvas_payload(child.get("value") or (child.text or ""))
                if got:
                    return got
        if c.tag in ("string", "binary", "vector") and "data" in nm.lower():
            got = _norm_canvas_payload(c.get("value") or (c.text or ""))
            if got:
                return got
    # 兜底：同名 png 文件（Harepacker 有时把 canvas 单独存成 <imgdir>/<name>.png）
    for cand in (f"{hint}.png", "canvas.png"):
        p = os.path.join(base_dir, cand)
        if os.path.isfile(p):
            try:
                with open(p, "rb") as f:
                    return _png_b64(f.read())
            except OSError:
                pass
    return None


def parse_harepacker_xml(path: str, map_id=None) -> dict:
    """解析 Harepacker 导出的单个地图 XML → 原始 dict（未 normalize）。"""
    with open(path, "rb") as f:
        root = ET.fromstring(f.read())
    img = root if root.tag == "imgdir" else _xml_imgdir(root, "imgdir") or root
    mid = map_id
    if mid is None:
        m = re.search(r"(\d{9})", os.path.basename(path))
        mid = int(m.group(1)) if m else None

    out = {"id": mid, "footholds": [], "ladderRopes": [], "portals": [],
           "mobs": [], "npcs": [], "miniMap": None}

    # foothold：<imgdir name="0"><imgdir name="112"> ... </imgdir></imgdir>
    fh_root = _xml_imgdir(img, "foothold")
    if fh_root is not None:
        for grp in fh_root:
            gid = _int(grp.get("name"), 0)
            for fh in grp:
                out["footholds"].append({
                    "id": _int(fh.get("name"), 0),
                    "groupId": gid,
                    "layerId": _xml_int(fh, "layer", 1),
                    "x1": _xml_int(fh, "x1"), "y1": _xml_int(fh, "y1"),
                    "x2": _xml_int(fh, "x2"), "y2": _xml_int(fh, "y2"),
                    "prev": _xml_int(fh, "prev"), "next": _xml_int(fh, "next"),
                    "piece": _xml_int(fh, "piece", _int(fh.get("name"), 0)),
                })

    lr_root = _xml_imgdir(img, "ladderRope")
    for lr in (lr_root or []):
        out["ladderRopes"].append({
            "id": _int(lr.get("name"), 0),
            "x": _xml_int(lr, "x"), "y1": _xml_int(lr, "y1"), "y2": _xml_int(lr, "y2"),
            "l": _xml_int(lr, "l", 1), "uf": _xml_int(lr, "uf", 1),
            "page": _xml_int(lr, "page", 0), "isLadder": bool(_xml_int(lr, "l", 1)),
        })

    portal_root = _xml_imgdir(img, "portal")
    for pt in (portal_root or []):
        out["portals"].append({
            "id": _int(pt.get("name"), 0),
            "pn": _xml_str(pt, "pn"), "pt": _xml_int(pt, "pt", 0),
            "x": _xml_int(pt, "x"), "y": _xml_int(pt, "y"),
            "tm": _xml_int(pt, "tm", 999999999), "tn": _xml_str(pt, "tn"),
            "portalName": _xml_str(pt, "pn"), "type": _xml_int(pt, "pt", 0),
            "toMap": _xml_int(pt, "tm", 999999999), "toName": _xml_str(pt, "tn"),
        })

    life_root = _xml_imgdir(img, "life")
    for lf in (life_root or []):
        typ = _xml_str(lf, "type").lower()
        rec = {"id": _xml_int(lf, "id"), "x": _xml_int(lf, "x"), "y": _xml_int(lf, "y")}
        if typ in ("m", "mob", "npc") and typ != "npc":
            out["mobs"].append({"id": rec["id"]})
        elif typ == "npc":
            out["npcs"].append({"id": rec["id"]})
        else:
            out["npcs"].append({"id": rec["id"]})

    mm_root = _xml_imgdir(img, "miniMap")
    if mm_root is not None:
        canvas = _xml_canvas(_xml_imgdir(mm_root, "canvas"), os.path.dirname(path), "canvas")
        out["miniMap"] = {
            "canvas": canvas,
            "canvasWidth": _xml_int(mm_root, "canvasWidth"),
            "canvasHeight": _xml_int(mm_root, "canvasHeight"),
            "width": _xml_int(mm_root, "width"),
            "height": _xml_int(mm_root, "height"),
            "centerX": _xml_int(mm_root, "centerX"),
            "centerY": _xml_int(mm_root, "centerY"),
            "magnification": _xml_int(mm_root, "mag", 1),
        }

    out["name"] = _xml_str(img, "mapName") or f"Map_{mid or ''}"
    out["streetName"] = _xml_str(img, "streetName") or ""
    _names = {str(c.get("name")) for c in img}
    if {"VRLeft", "VRRight"} <= _names:
        out["vrBounds"] = {"left": _xml_int(img, "VRLeft"), "top": _xml_int(img, "VRTop"),
                           "right": _xml_int(img, "VRRight"),
                           "bottom": _xml_int(img, "VRBottom")}
    return out


# ================================================================
#  数据源：JSON 目录
# ================================================================
def parse_json_map(path: str, map_id=None) -> dict:
    with open(path, "rb") as f:
        raw = json.loads(decode_text(f.read()))
    if isinstance(raw, dict) and "footholds" in raw:
        return raw                       # 已是本项目格式
    # 兼容 Harepacker/其它工具的扁平 JSON
    mid = map_id or _int(raw.get("id") or raw.get("mapId") or 0) or None
    out = {"id": mid, "footholds": [], "ladderRopes": [], "portals": [],
           "mobs": [], "npcs": [], "miniMap": None,
           "name": decode_text(raw.get("name") or raw.get("mapName") or ""),
           "streetName": decode_text(raw.get("streetName") or "")}
    for fh in raw.get("foothold") or raw.get("footholds") or []:
        if isinstance(fh, (list, tuple)) and len(fh) >= 6:
            out["footholds"].append({"id": _int(fh[0]), "x1": _int(fh[1]), "y1": _int(fh[2]),
                                     "x2": _int(fh[3]), "y2": _int(fh[4]),
                                     "prev": _int(fh[5]), "next": 0})
        elif isinstance(fh, dict):
            out["footholds"].append({k: _int(fh.get(k)) for k in
                                     ("id", "x1", "y1", "x2", "y2", "prev", "next")})
    for lr in raw.get("ladderRope") or raw.get("ladderRopes") or []:
        if isinstance(lr, (list, tuple)) and len(lr) >= 4:
            out["ladderRopes"].append({"id": 0, "x": _int(lr[0]), "y1": _int(lr[1]),
                                       "y2": _int(lr[2]), "l": _int(lr[3], 1),
                                       "uf": 1, "page": 0, "isLadder": True})
        elif isinstance(lr, dict):
            out["ladderRopes"].append({
                "id": _int(lr.get("id")), "x": _int(lr.get("x")),
                "y1": _int(lr.get("y1")), "y2": _int(lr.get("y2")),
                "l": _int(lr.get("l", 1)), "uf": _int(lr.get("uf", 1)),
                "page": _int(lr.get("page", 0)), "isLadder": bool(lr.get("l", 1))})
    for pt in raw.get("portal") or raw.get("portals") or []:
        if isinstance(pt, dict):
            out["portals"].append({
                "id": _int(pt.get("id")), "pn": decode_text(pt.get("pn") or ""),
                "pt": _int(pt.get("pt")), "x": _int(pt.get("x")), "y": _int(pt.get("y")),
                "tm": _int(pt.get("tm", 999999999)), "tn": decode_text(pt.get("tn") or ""),
                "portalName": decode_text(pt.get("pn") or ""),
                "toMap": _int(pt.get("tm", 999999999)),
                "toName": decode_text(pt.get("tn") or ""), "type": _int(pt.get("pt"))})
    for lf in raw.get("life") or []:
        if isinstance(lf, dict):
            typ = str(lf.get("type") or "").lower()
            (out["npcs"] if typ == "npc" else out["mobs"]).append({"id": _int(lf.get("id"))})
    mm = raw.get("miniMap") or raw.get("minimap")
    if isinstance(mm, dict):
        out["miniMap"] = {
            "canvas": _norm_canvas_payload(mm.get("canvas") or mm.get("png") or ""),
            "canvasWidth": _int(mm.get("canvasWidth")), "canvasHeight": _int(mm.get("canvasHeight")),
            "width": _int(mm.get("width")), "height": _int(mm.get("height")),
            "centerX": _int(mm.get("centerX")), "centerY": _int(mm.get("centerY")),
            "magnification": _int(mm.get("magnification") or mm.get("mag") or 1),
        }
    return out


# ================================================================
#  数据源：WZ（现成 WzMapReader）
# ================================================================
def load_wz_map(client_root: str, map_id: int) -> dict:
    """读 `Data/Map/**/xxx.img`；打包客户端（只有 `MapN.wz`）走 PackMapReader（C-273）。"""
    from src.vision.wz_pack_reader import CombinedMapReader
    map_root = os.path.join(client_root, "Data", "Map")
    if not os.path.isdir(map_root):
        map_root = client_root            # 允许直接给到 Data/Map
    cfg = {}
    try:
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except Exception:
        cfg = {}
    reader = CombinedMapReader(
        map_root,
        iv_hex=cfg.get("wz_iv_hex", "4D23C72B"),
        parser_root=os.path.join(ROOT, "wz_python_tool"),
        pack_region=str(cfg.get("wz_pack_region") or "auto"),
    )
    return reader.load_map(int(map_id))


# ================================================================
#  数据源：怀旧服 Unity WZJS（D-225）
# ================================================================
def unity_reader(client_root: str):
    """取/建怀旧服读取器（`offline_maps` 里按根目录复用，避免重复读 640MB bundle）。"""
    from src.vision.offline_maps import _make_unity_reader, unity_data_root_of

    data_root = unity_data_root_of(client_root) or client_root
    return _make_unity_reader(data_root)


def load_unity_map(client_root: str, map_id: int) -> dict:
    """从怀旧服 bundle 读单张地图（含小地图贴图裁边后的 base64 PNG）。"""
    return unity_reader(client_root).load_map(int(map_id), with_canvas=True)


# ================================================================
#  归一化 → 本项目 offline schema
# ================================================================
def normalize_map(raw: dict, map_id=None, name: str = "", street: str = "") -> dict:
    """把任意数据源的结果整理成 `assets/maps_offline.json` 的单条格式。"""
    if not isinstance(raw, dict):
        raise ValueError("地图数据必须是 dict")
    mid = map_id or raw.get("id") or raw.get("mapId")
    mid = _int(mid) if mid is not None else None
    if not mid:
        raise ValueError("缺少 map_id")

    fh = []
    for f in raw.get("footholds") or []:
        if not isinstance(f, dict):
            continue
        fid = _int(f.get("id"))
        fh.append({
            "id": fid, "groupId": _int(f.get("groupId")), "layerId": _int(f.get("layerId"), 1),
            "x1": _int(f.get("x1")), "y1": _int(f.get("y1")),
            "x2": _int(f.get("x2")), "y2": _int(f.get("y2")),
            "prev": _int(f.get("prev")), "next": _int(f.get("next")),
            "piece": _int(f.get("piece"), fid),
        })
    lr = []
    for r in raw.get("ladderRopes") or []:
        if not isinstance(r, dict):
            continue
        lr.append({
            "id": _int(r.get("id")), "x": _int(r.get("x")),
            "y1": _int(r.get("y1")), "y2": _int(r.get("y2")),
            "l": _int(r.get("l"), 1), "uf": _int(r.get("uf"), 1),
            "page": _int(r.get("page")), "isLadder": bool(r.get("isLadder", True)),
        })
    pt = []
    for p in raw.get("portals") or []:
        if not isinstance(p, dict):
            continue
        pn = decode_text(p.get("pn") or p.get("portalName") or "")
        tn = decode_text(p.get("tn") or p.get("toName") or "")
        pt.append({
            "id": _int(p.get("id")), "pn": pn, "portalName": pn,
            "pt": _int(p.get("pt") or p.get("type")),
            "x": _int(p.get("x")), "y": _int(p.get("y")),
            "tm": _int(p.get("tm") or p.get("toMap"), 999999999), "tn": tn,
            "toMap": _int(p.get("toMap") or p.get("tm"), 999999999), "toName": tn,
            "type": _int(p.get("type") or p.get("pt")),
        })
    mobs = [{"id": _int(m.get("id"))} for m in (raw.get("mobs") or []) if isinstance(m, dict)]
    npcs = [{"id": _int(m.get("id"))} for m in (raw.get("npcs") or []) if isinstance(m, dict)]

    mm_src = raw.get("miniMap") or {}
    mm = None
    if isinstance(mm_src, dict) and mm_src:
        canvas = mm_src.get("canvas")
        canvas = _norm_canvas_payload(canvas) if canvas else None
        mm = {
            "canvas": canvas,
            "canvasWidth": _int(mm_src.get("canvasWidth")),
            "canvasHeight": _int(mm_src.get("canvasHeight")),
            "width": _int(mm_src.get("width")),
            "height": _int(mm_src.get("height")),
            "centerX": _int(mm_src.get("centerX")),
            "centerY": _int(mm_src.get("centerY")),
            "magnification": _int(mm_src.get("magnification") or mm_src.get("mag") or 1),
        }

    entry = {
        "id": mid,
        "name": decode_text(name or raw.get("name") or f"Map_{mid}"),
        "streetName": decode_text(street or raw.get("streetName") or ""),
        "footholds": fh, "ladderRopes": lr, "portals": pt,
        "mobs": mobs, "npcs": npcs, "miniMap": mm,
        "vrBounds": raw.get("vrBounds"),
        "backgroundMusic": raw.get("backgroundMusic") or "",
        "isTown": bool(raw.get("isTown", False)),
        "isReturnMap": bool(raw.get("isReturnMap", False)),
        "returnMap": _int(raw.get("returnMap"), 0) or None,
        "mapMark": raw.get("mapMark") or "",
        "mobRate": raw.get("mobRate"),
        "npcs_detail": None,
    }
    entry.pop("npcs_detail", None)
    return entry


def validate_entry(entry: dict) -> list:
    """返回问题列表（空=通过）。用于阻止把"空壳"写进资产。"""
    bad = []
    if not isinstance(entry, dict):
        return ["entry 不是 dict"]
    if not entry.get("id"):
        bad.append("缺少 id")
    if not entry.get("footholds"):
        bad.append("footholds 为空")
    mm = entry.get("miniMap")
    if isinstance(mm, dict):
        if not mm.get("canvas"):
            bad.append("miniMap.canvas 为空（MinimapLocator 需要 base64 PNG）")
        if not (mm.get("canvasWidth") and mm.get("canvasHeight")):
            bad.append("miniMap 缺 canvasWidth/Height")
    return bad


# ================================================================
#  安全合并
# ================================================================
def _read_json(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8-sig") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _backup(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    bak = f"{path}.bak"
    try:
        if os.path.isfile(bak):
            bak = f"{path}.bak.{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copyfile(path, bak)
        return bak
    except OSError:
        return ""


def _atomic_write(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def merge_offline_entry(offline_path: str, entry: dict, overwrite: bool = False,
                        backup: bool = True) -> dict:
    """把一条地图写进 `maps_offline.json`（默认保留手动标定参数）。"""
    mid = str(_int(entry.get("id")))
    data = _read_json(offline_path)
    old = data.get(mid) if isinstance(data.get(mid), dict) else None
    bak = _backup(offline_path) if backup else ""
    kept = []
    new = dict(entry)
    if old and not overwrite:
        for k in MANUAL_KEYS:
            if k in old and old[k] is not None:
                new[k] = old[k]
                kept.append(k)
    new.setdefault("_offline_exported_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    if entry.get("_source_path"):
        new.setdefault("_source_path", entry["_source_path"])
        new.setdefault("_offline_source", f"retro:{os.path.basename(str(entry['_source_path']))}")
        new.setdefault("_source", "retro_client")
    data[mid] = new
    ids = sorted(int(k) for k in data if str(k).isdigit())
    data["_meta"] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "count": len(ids), "map_ids": ids}
    _atomic_write(offline_path, data)
    return {"map_id": int(mid), "replaced": old is not None, "kept_manual": kept,
            "backup": bak, "path": os.path.abspath(offline_path)}


def merge_name_index(index_path: str, names: dict, overwrite: bool = False,
                     backup: bool = True) -> dict:
    """`map_name_index.json` 是 `{地图名: map_id}`（反查表）。"""
    data = _read_json(index_path)
    bak = _backup(index_path) if backup else ""
    added, updated = 0, 0
    for nm, mid in (names or {}).items():
        nm = decode_text(nm).strip()
        if not nm or mid is None:
            continue
        mid = _int(mid)
        if not mid:
            continue
        if nm not in data:
            data[nm] = mid
            added += 1
        elif overwrite:
            data[nm] = mid
            updated += 1
    _atomic_write(index_path, data)
    return {"added": added, "updated": updated, "backup": bak,
            "count": len([k for k in data if not str(k).startswith("_")])}


# ================================================================
#  发现地图文件
# ================================================================
def discover_map_files(client_root: str, source: str = "auto") -> dict:
    """扫描客户端目录，返回 `{map_id: {"kind": "wz|wz_pack|xml|json|unity", "path": ...}}`。

    C-273：实际运行客户端（v229 / 国服启动器）没有散装 `.img`，地图都在
    `Data/Map/Map/MapN/MapN_000.wz` 里，这里额外把打包地图也算进来。
    D-225：怀旧服（Unity）没有 `.img`/`.wz`，地图全在一个 Addressables bundle 里，
    `--source unity` 时改由 `UnityMapReader.list_map_ids()` 枚举。
    """
    found = {}
    if source == "unity":
        return _discover_unity_maps(client_root)

    root = client_root
    for base in (os.path.join(root, "Data", "Map"), root, os.path.join(root, "Map")):
        if not os.path.isdir(base):
            continue
        for path in glob.glob(os.path.join(base, "**", "*"), recursive=True):
            if not os.path.isfile(path):
                continue
            low = path.lower()
            m = re.search(r"(\d{9})", os.path.basename(path))
            if not m:
                continue
            mid = int(m.group(1))
            kind = None
            if low.endswith(".img"):
                kind = "wz"
            elif low.endswith(".xml"):
                kind = "xml"
            elif low.endswith(".json"):
                kind = "json"
            if kind is None:
                continue
            if source != "auto" and kind != source:
                continue
            found.setdefault(mid, {"kind": kind, "path": path})

    if source in ("auto", "wz", "wz_pack"):
        for mid, path in _discover_pack_maps(root).items():
            if mid in found:
                continue
            found[mid] = {"kind": "wz_pack", "path": path}
    return found


def _discover_pack_maps(root: str) -> dict:
    """枚举打包客户端的地图：`Data/Map/Map/MapN/MapN_000.wz` 里的 9 位 img。"""
    try:
        from src.vision.offline_maps import map_root_of
        from src.vision.wz_pack_reader import PackMapReader
    except Exception:
        return {}
    map_root = map_root_of(root) or (root if os.path.isdir(root) else "")
    if not map_root:
        return {}
    out = {}
    reader = PackMapReader(map_root, parser_root=os.path.join(ROOT, "wz_python_tool"))
    try:
        for mid in reader.list_map_ids():
            out[int(mid)] = reader.map_path(int(mid))
    except Exception:
        return out
    return out


def _discover_unity_maps(client_root: str) -> dict:
    """枚举怀旧服 bundle 里的地图（1750 张量级，只列 id 不解析，约 10s）。"""
    try:
        reader = unity_reader(client_root)
        ids = reader.list_map_ids()
    except Exception as exc:                      # noqa: BLE001
        print(f"[失败] 怀旧服 bundle 枚举失败：{exc}")
        return {}
    return {int(mid): {"kind": "unity", "path": f"unity:{mid}"} for mid in ids}


def extract_one(mid: int, info: dict, client_root: str, name: str = "",
                street: str = "") -> dict:
    """按发现结果提取单张地图并 normalize。"""
    kind = info.get("kind")
    if kind in ("wz", "wz_pack"):
        raw = load_wz_map(client_root, mid)
    elif kind == "unity":
        raw = load_unity_map(client_root, mid)
    elif kind == "xml":
        raw = parse_harepacker_xml(info["path"], map_id=mid)
    elif kind == "json":
        raw = parse_json_map(info["path"], map_id=mid)
    else:
        raise ValueError(f"未知数据源类型：{kind}")
    entry = normalize_map(raw, map_id=mid, name=name, street=street)
    if info.get("path"):
        entry["_source_path"] = str(info["path"])
        entry["_source"] = f"retro_{kind}"
    return entry


# ================================================================
#  CLI
# ================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="怀旧服地图数据提取与导入（C-248 / D-225）")
    ap.add_argument("--client-root", default="",
                    help="怀旧服客户端根目录（含 Data/Map；--source unity 时给到 mxdclassic 那层也可）")
    ap.add_argument("--source", default="auto",
                    choices=("auto", "wz", "wz_pack", "xml", "json", "unity"),
                    help="数据源类型（默认 auto：散装 .img → 打包 .wz → xml/json；新地图用 unity）")
    ap.add_argument("--map-id", type=int, default=0, help="按地图 ID 提取")
    ap.add_argument("--map-name", default="", help="按地图名关键字提取（需名称索引）")
    ap.add_argument("--all", action="store_true", help="全量提取")
    ap.add_argument("--limit", type=int, default=0, help="全量时最多处理多少张（0=不限）")
    ap.add_argument("--overwrite", action="store_true",
                    help="强制覆盖（连 x_offset 等手动标定参数一起覆盖）")
    ap.add_argument("--no-merge", dest="merge", action="store_false", default=True,
                    help="关闭增量合并（等价 --overwrite 且不保留旧条目）")
    ap.add_argument("--offline", default=OFFLINE_PATH, help="maps_offline.json 路径")
    ap.add_argument("--name-index", default=NAME_INDEX_PATH, help="map_name_index.json 路径")
    ap.add_argument("--name-table", default="",
                    help="可选：名称表 JSON（{map_id: 名称} 或 {名称: map_id}）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写文件")
    return ap


def _load_name_table(path: str) -> dict:
    """返回 {map_id(int): 名称}。支持两种方向。"""
    if not path or not os.path.isfile(path):
        return {}
    data = _read_json(path)
    out = {}
    for k, v in data.items():
        if str(k).startswith("_"):
            continue
        if str(k).isdigit():
            out[int(k)] = decode_text(v)
        elif str(v).isdigit():
            out[int(v)] = decode_text(k)
    return out


def main() -> int:
    args = build_parser().parse_args()
    client_root = args.client_root.strip()
    if not client_root:
        cfg = _read_json(os.path.join(ROOT, "config.json"))
        client_root = str(cfg.get("retro_client_root") or "")
        if not client_root and args.source == "unity":
            # D-225：怀旧服默认路径（与新地图提取口径一致）
            client_root = str(cfg.get("unity_client_root") or "D:/MXD/冒险岛online")
    if not client_root or not os.path.isdir(client_root):
        print("[失败] 请用 --client-root 指定怀旧服客户端目录（或先在控制台里选一次）")
        return 2

    if args.source == "unity":
        # D-225：给的是启动器根（如 D:/MXD）时，往下找到真正含 StreamingAssets/aa/w 的那层，
        # 不靠 UnityMapReader 的递归扫描兜底（那在大目录上不可控）。
        from src.vision.offline_maps import first_unity_root, unity_data_root_of
        data_root = unity_data_root_of(client_root) or first_unity_root()
        if not data_root:
            print(f"[失败] {client_root} 里找不到 StreamingAssets/aa/w，"
                  f"请 --client-root 指到怀旧服客户端本体（含 mxdclassic 那层）")
            return 2
        if os.path.abspath(data_root) != os.path.abspath(client_root):
            print(f"[定位] {client_root} 无 StreamingAssets/aa/w，改用 {data_root}")
        client_root = data_root

    names = _load_name_table(args.name_table)
    found = discover_map_files(client_root, args.source)
    print(f"[扫描] {client_root} → 发现 {len(found)} 张地图（source={args.source}）")
    if not found:
        return 1

    targets = []
    if args.map_id:
        targets = [args.map_id] if args.map_id in found else []
        if not targets:
            # 允许 WZ 目录里存在但未被 glob 命中（例如散在子目录）
            targets = [args.map_id]
            found[args.map_id] = {"kind": "wz" if args.source in ("auto", "wz") else args.source,
                                  "path": ""}
    elif args.map_name:
        kw = args.map_name.strip()
        ids = [mid for mid, nm in names.items() if kw in str(nm)]
        if not ids:
            idx = _read_json(args.name_index)
            ids = [int(v) for k, v in idx.items() if kw in str(k) and str(v).isdigit()]
        targets = sorted(set(ids))
        print(f"[筛选] 关键字「{kw}」匹配 {len(targets)} 张：{targets[:12]}")
    elif args.all:
        targets = sorted(found)
    else:
        print("[提示] 未指定 --map-id / --map-name / --all")
        return 2

    if args.limit:
        targets = targets[:args.limit]

    ok, fail, merged = 0, 0, []
    for mid in targets:
        info = found.get(mid) or {}
        try:
            entry = extract_one(mid, info, client_root, name=names.get(mid, ""))
        except Exception as e:      # noqa: BLE001
            print(f"[失败] #{mid}: {e}")
            fail += 1
            continue
        bad = validate_entry(entry)
        if bad:
            print(f"[警告] #{mid} 校验问题：{bad}")
        print(f"[提取] #{mid} {entry.get('name')} footholds={len(entry['footholds'])} "
              f"ropes={len(entry['ladderRopes'])} portals={len(entry['portals'])} "
              f"mobs={len(entry['mobs'])} canvas={'有' if (entry.get('miniMap') or {}).get('canvas') else '无'}")
        if args.dry_run:
            ok += 1
            continue
        try:
            res = merge_offline_entry(args.offline, entry,
                                      overwrite=(args.overwrite or not args.merge))
            merged.append(res)
            nm = {str(entry.get("name") or f"Map_{mid}"): mid}
            merge_name_index(args.name_index, nm, overwrite=args.overwrite)
            print(f"[写入] #{mid} → {res['path']}"
                  + (f"（保留手动参数 {res['kept_manual']}）" if res["kept_manual"] else "")
                  + (f" 备份 {os.path.basename(res['backup'])}" if res["backup"] else ""))
            ok += 1
        except Exception as e:      # noqa: BLE001
            print(f"[失败] 写入 #{mid}: {e}")
            fail += 1

    print(f"\n[完成] 成功 {ok} / 失败 {fail}"
          + ("（dry-run，未写文件）" if args.dry_run else ""))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
