"""extract_rope_templates.py —— C-339：从客户端资源提取绳梯透明模板

做什么
------
1. 读地图的 `ladderRope` 坐标（`WzMapReader.load_map()`），拿到"这张图到底用了几条绳/梯、落在哪"；
2. 在客户端 WZ / 导出 XML 里扫 `Obj`（`ladder` / `rope` / `chain` / `vine` 类节点），
   按"绳梯 x 落点"交叉定位该图实际使用的贴图；
3. 导出**带 Alpha 的 PNG**（优先截中段可重复拼接的典型节段）到
   `assets/templates/ropes/<map_id>/`，并写 `assets/templates/ropes/index.json`
   （`map_id → [模板路径, is_ladder]`，运行时按图加载，不做全量遍历）。

用法
----
```powershell
# 1) 看这张图有哪些绳梯落点（不写文件）
.venv\\Scripts\\python.exe tools\\extract_rope_templates.py --map 211040000 --list

# 2) 正式提取（真实客户端资源）
.venv\\Scripts\\python.exe tools\\extract_rope_templates.py --map 211040000
.venv\\Scripts\\python.exe tools\\extract_rope_templates.py --maps 211040000,101000000 --out assets/templates/ropes

# 3) 客户端不在本机时：先跑 --list 确认坐标，再用 --synthetic 生成测试用占位模板
.venv\\Scripts\\python.exe tools\\extract_rope_templates.py --map 211040000 --synthetic

# 4) 校验产物
.venv\\Scripts\\python.exe tools\\extract_rope_templates.py --verify
```

产物
----
```
assets/templates/ropes/index.json           # {"version":1,"maps":{"211040000":[{path,is_ladder,map_ids,...}]},"common":[...]}
assets/templates/ropes/211040000/rope_0.png # 带 Alpha
```

约束：**只读**客户端离线资源，不碰进程内存；WZ 读不到时降级为 `--synthetic` 或跳过，绝不阻塞主程序。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DEFAULT_OUT = os.path.join(ROOT, "assets", "templates", "ropes")
KEYWORDS = ("ladder", "rope", "chain", "vine", "绳", "梯")


# ---------------------------------------------------------------- 一、地图落点
DATA_ROOT: Optional[str] = None      # `--client-root` 覆盖（含 Data/Map 的目录）


def candidate_map_roots() -> List[str]:
    """按 `offline_maps.candidate_client_roots()` 同口径推导"含 Map 的根目录"。"""
    roots: List[str] = []
    if DATA_ROOT:
        roots.append(DATA_ROOT)
    try:
        from src.engine.offline_maps import candidate_client_roots
        roots += list(candidate_client_roots())
    except Exception:
        pass
    try:
        cfg_path = os.path.join(ROOT, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as fp:
                cfg = json.load(fp)
            for k in ("client_root", "retro_client_root", "unity_client_root"):
                v = cfg.get(k)
                if v:
                    roots.append(str(v))
    except Exception:
        pass
    # WzMapReader(map_root) 内部的路径是 `<map_root>/Map/Map{cat>/xxx.img`，
    # 而 BeiDou 客户端实际布局是 `<root>/Data/Map/Map/Map2/xxx.img`
    # → 有效 map_root 是 `<root>/Data/Map`（也兼容 `<root>/Data`、`<root>`）。
    out: List[str] = []

    def _has_map_tree(cand: str) -> bool:
        base = os.path.join(cand, "Map")
        if not os.path.isdir(base):
            return False
        try:
            return any(d.lower().startswith("map") for d in os.listdir(base))
        except Exception:
            return False

    for r in roots:
        if not r:
            continue
        for cand in (os.path.join(r, "Data", "Map"), os.path.join(r, "Data"), r):
            if cand not in out and _has_map_tree(cand):
                out.append(cand)
    return out


def ladder_ropes_of(map_id: int) -> List[Dict]:
    """读地图 ladderRope 坐标（只读离线资产）。"""
    try:
        from src.vision.wz_map_reader import WzMapReader
        roots = candidate_map_roots()
        if not roots:
            print("  [警告] 找不到含 Data/Map 的客户端目录（用 --client-root 指定）")
            return []
        rd = None
        last_exc = None
        for root in roots:
            try:
                rd = WzMapReader(root)
                break
            except Exception as exc:                # noqa: BLE001
                last_exc = exc
        if rd is None:
            print(f"  [警告] WzMapReader 初始化失败：{last_exc}")
            return []
        data = rd.load_map(int(map_id))
    except Exception as exc:                        # noqa: BLE001
        print(f"  [警告] 读地图 {map_id} 失败：{exc}")
        return []
    out = []
    for lr in (data.get("ladderRopes") or []):
        try:
            out.append({"x": int(lr.get("x", 0)), "y1": int(lr.get("y1", 0)),
                        "y2": int(lr.get("y2", 0)), "l": int(lr.get("l", 0) or 0)})
        except (TypeError, ValueError):
            continue
    return out


# ---------------------------------------------------------------- 二、Obj 贴图扫描
def _make_reader():
    """按 candidate_map_roots 造一个 reader（失败返回 None）。"""
    try:
        from src.vision.wz_map_reader import WzMapReader
    except Exception:
        return None
    for root in candidate_map_roots():
        try:
            return WzMapReader(root)
        except Exception:
            continue
    return None


def _scan_obj_canvases(reader) -> List[Tuple[str, np.ndarray]]:
    """在客户端资源里扫 `Obj` 下名字像绳梯的 canvas（返回 [(名字, BGRA 图)])。"""
    found: List[Tuple[str, np.ndarray]] = []
    backend = None
    try:
        backend = reader._load_backend()             # noqa: SLF001（工具侧复用只读后端）
    except Exception:
        backend = None
    if not backend:
        return found
    root = backend[0] if isinstance(backend, (tuple, list)) else backend

    def _walk(node, depth=0):
        if depth > 6 or node is None:
            return
        name = ""
        try:
            name = str(getattr(node, "name", "") or (node.get("name") if hasattr(node, "get") else ""))
        except Exception:
            name = ""
        low = name.lower()
        if any(k in low for k in KEYWORDS):
            img = _canvas_png(node)
            if img is not None:
                found.append((name, img))
        try:
            children = list(reader._children(node))   # noqa: SLF001
        except Exception:
            children = []
        for c in children:
            _walk(c, depth + 1)

    try:
        _walk(root)
    except Exception:
        pass
    return found


def _canvas_png(node) -> Optional[np.ndarray]:
    """尽力把 canvas 节点转成 BGRA numpy（不同后端字段名不一致，逐个试）。"""
    for attr in ("png", "image", "data", "canvas"):
        try:
            v = getattr(node, attr, None)
        except Exception:
            v = None
        if v is None:
            continue
        if isinstance(v, np.ndarray) and v.size:
            return _to_bgra(v)
        if isinstance(v, (bytes, bytearray)):
            arr = cv2.imdecode(np.frombuffer(v, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is not None:
                return _to_bgra(arr)
        p = getattr(v, "png", None) if not isinstance(v, (bytes, bytearray)) else None
        if isinstance(p, (bytes, bytearray)):
            arr = cv2.imdecode(np.frombuffer(p, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is not None:
                return _to_bgra(arr)
    return None


def _to_bgra(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


# ---------------------------------------------------------------- 三、节段裁剪
def middle_segment(img: np.ndarray, target_h: int = 180) -> np.ndarray:
    """截中段可重复拼接的节段（上下各留 10%，避免端点装饰）。"""
    h = img.shape[0]
    if h <= target_h:
        return img
    y0 = int(h * 0.10)
    seg = img[y0:y0 + target_h]
    if seg.shape[0] < 40:
        seg = img[h // 2 - target_h // 2: h // 2 + target_h // 2]
    return seg


def synthetic_template(is_ladder: bool = False, w: int = 22, h: int = 180) -> np.ndarray:
    """测试用占位模板（带 Alpha）：绳=细长竖条，梯=两杆+横档。"""
    img = np.zeros((h, w, 4), np.uint8)
    if is_ladder:
        img[:, 3:6, :3] = (60, 70, 90); img[:, 3:6, 3] = 255
        img[:, w - 6:w - 3, :3] = (60, 70, 90); img[:, w - 6:w - 3, 3] = 255
        for y in range(8, h - 6, 22):
            img[y:y + 4, 3:w - 3, :3] = (70, 80, 100)
            img[y:y + 4, 3:w - 3, 3] = 255
    else:
        cx = w // 2
        img[:, cx - 3:cx + 3, :3] = (60, 70, 90)
        img[:, cx - 3:cx + 3, 3] = 255
    return img


# ---------------------------------------------------------------- 四、导出与索引
def save_png(path: str, img_bgra: np.ndarray) -> bool:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", img_bgra)
    if not ok:
        return False
    with open(path, "wb") as fp:
        fp.write(buf.tobytes())
    return True


def update_index(out_dir: str, map_id: int, entries: List[Dict]) -> str:
    idx_path = os.path.join(out_dir, "index.json")
    data = {"version": 1, "maps": {}, "common": []}
    if os.path.exists(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as fp:
                data = json.load(fp)
        except Exception:
            pass
    data.setdefault("maps", {})
    data.setdefault("common", [])
    data["maps"][str(int(map_id))] = entries
    os.makedirs(out_dir, exist_ok=True)
    with open(idx_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    return idx_path


# ---------------------------------------------------------------- 五、主流程
def _templates_from_png_dir(png_dir: str, map_id: int) -> List[Dict]:
    """从"已导出的 Obj PNG 目录"里挑绳梯贴图（Harepacker 导出路径最实用）。

    只按**文件名关键词**（ladder/rope/chain/vine）筛选，保留原始 Alpha；
    取中段可拼接节段后存到 `<out>/<map_id>/`。
    """
    entries: List[Dict] = []
    if not png_dir or not os.path.isdir(png_dir):
        return entries
    n = 0
    for base, _dirs, files in os.walk(png_dir):
        for fn in files:
            low = fn.lower()
            if not low.endswith(".png"):
                continue
            if not any(k in low for k in KEYWORDS):
                continue
            src = os.path.join(base, fn)
            img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            img = _to_bgra(img)
            if int((img[:, :, 3] > 128).sum()) < 40:
                continue
            seg = middle_segment(img)
            is_ladder = "ladder" in low
            _key = template_key_from_name(src)
            rel = os.path.join("assets", "templates", "ropes", "imgs", f"{_key}.png")
            n += 1
            if save_png(os.path.join(ROOT, rel), seg):
                entries.append({"path": rel.replace("\\", "/"), "template_id": _key,
                                "is_ladder": bool(is_ladder),
                                "map_ids": [int(map_id)],
                                "source": f"png:{os.path.basename(src)}",
                                "size": [int(seg.shape[1]), int(seg.shape[0])]})
            if n >= 6:
                return entries
    return entries


def _obj_list_for(map_id: int, trust: bool) -> tuple:
    """取该图的 Obj 放置。

    C-342：**优先真实 .wz / .img**（`WzMapReader.load_objects()`，字段与地图同源，可信）；
    只有拿不到 .img 时才考虑 Unity WZJS 那条未验证路径（需要 `--trust-obj`）。
    """
    for root in candidate_map_roots():
        try:
            from src.vision.wz_map_reader import WzMapReader
            rd = WzMapReader(root)
            objs = rd.load_objects(int(map_id))
            if objs:
                return objs, "wz"
        except Exception:
            continue
    if not trust:
        return [], "无可用 .img Obj（WZJS 值编码未验证，需 --trust-obj）→ 不做 Obj 绑定"
    try:
        from src.vision.offline_maps import first_unity_root, _make_unity_reader
        rd = _make_unity_reader(first_unity_root())
        m = rd.load_map(map_id)
        rops = m.get("ladderRopes") or []
        xs = [int(r["x"]) for r in rops]
        ys = [int(r["y1"]) for r in rops] + [int(r["y2"]) for r in rops]
        bounds = (min(xs), max(xs), min(ys), max(ys)) if rops else None
        objs = rd.load_objects(map_id, bounds=bounds)
        return objs, getattr(rd, "_last_obj_error", "") or ""
    except Exception as exc:                    # noqa: BLE001
        return [], f"Obj 读取失败：{exc}"


def extract_map(map_id: int, out_dir: str, synthetic: bool = False,
                list_only: bool = False, png_dir: Optional[str] = None,
                trust_obj: bool = False, overwrite: bool = False) -> int:
    ropes = ladder_ropes_of(map_id)
    print(f"[地图 {map_id}] ladderRope 落点 {len(ropes)} 条"
          + (f"：{[(r['x'], r['y1'], r['y2'], r['l']) for r in ropes[:6]]}" if ropes else ""))
    if list_only:
        return 0
    entries: List[Dict] = []
    src_desc = ""
    if png_dir:
        entries = _templates_from_png_dir(png_dir, map_id)
        if entries:
            src_desc = "png-dir"
        else:
            print(f"  [提示] {png_dir} 里没找到绳梯 PNG（关键词 {KEYWORDS}）")
    if not entries and not synthetic:
        try:
            reader = _make_reader()
            canvases = _scan_obj_canvases(reader) if reader is not None else []
        except Exception as exc:                    # noqa: BLE001
            canvases = []
            print(f"  [警告] 扫 Obj 贴图失败：{exc}")
        # 交叉定位：只保留与地图绳梯 x 落点接近的贴图（±200px 的"用途"证据不足，
        # 因此这里只做去重/筛选记录，不做硬性丢弃 —— 客户端 Obj 坐标与地图坐标不同源）
        if canvases:
            src_desc = "wz"
            for i, (name, img) in enumerate(canvases[:6]):
                seg = middle_segment(img)
                is_ladder = "ladder" in name.lower()
                rel = os.path.join("assets", "templates", "ropes", str(map_id),
                                   f"{'ladder' if is_ladder else 'rope'}_{i}.png")
                if save_png(os.path.join(ROOT, rel), seg):
                    entries.append({"path": rel.replace("\\", "/"),
                                    "is_ladder": bool(is_ladder),
                                    "map_ids": [int(map_id)],
                                    "source": f"wz:{name}",
                                    "size": [int(seg.shape[1]), int(seg.shape[0])]})
        else:
            print("  [提示] 客户端资源里没扫到绳梯 canvas（可能未安装/路径不同）→ 改用 --synthetic")
            synthetic = True
    if synthetic:
        src_desc = src_desc or "synthetic"
        for is_ladder in (False, True):
            seg = synthetic_template(is_ladder)
            rel = os.path.join("assets", "templates", "ropes", str(map_id),
                               f"{'ladder' if is_ladder else 'rope'}_syn.png")
            if save_png(os.path.join(ROOT, rel), seg):
                entries.append({"path": rel.replace("\\", "/"),
                                "is_ladder": bool(is_ladder),
                                "map_ids": [int(map_id)],
                                "source": "synthetic",
                                "size": [int(seg.shape[1]), int(seg.shape[0])]})
    _ = GEO_BEST.clear()
    if not entries:
        print("  [失败] 没有产出任何模板")
        return 2
    # C-340：写分级索引（templates / maps / regions），并去重到 imgs/
    _objs, _obj_why = _obj_list_for(int(map_id), trust_obj)
    if not _objs and _obj_why:
        print(f"  [Obj] {_obj_why} → ropes 留空（运行时走兜底）")
    idx = build_tiered_index(out_dir, {int(map_id): entries},
                             overwrite=overwrite,
                             objs_by_map={int(map_id): _objs})
    print(f"  [完成] {len(entries)} 个模板（来源 {src_desc}）→ {idx}")
    for e in entries:
        print(f"    · {e['path']}  is_ladder={e['is_ladder']}  {e['size']}")
    return 0


# ---------------------------------------------------------------- 六、C-340 分级索引
REGION_NAMES = {"211": "冰峰雪域", "102": "勇士部落", "100": "射手村",
                "101": "彩虹岛", "104": "明珠港", "103": "魔法密林", "120": "废弃都市"}


def template_key_from_name(name: str) -> str:
    """从贴图名/路径提取唯一键（`oS_l0_l1_l2` 形式优先，否则退化为清洗后的文件名）。"""
    base = os.path.splitext(os.path.basename(str(name)))[0]
    parts = [p for p in base.replace("-", "_").split("_") if p]
    # 客户端 Obj 键常见形式：<oS>_<l0>_<l1>_<l2>（保留完整键，避免截断撞车）
    if len(parts) >= 2:
        return "_".join(parts)
    return base or "tpl"


def region_of(map_id: int) -> str:
    s = str(int(map_id))
    return s[:3] if len(s) >= 3 else s


LAST_BIND_DETAIL: List[Dict] = []
GEO_BEST: Dict[int, Dict] = {}


def bind_ropes_to_templates(map_id: int, ropes: List[Dict],
                            tmpl_entries: List[Dict],
                            obj_list: Optional[List[Dict]] = None) -> Dict[str, str]:
    """把每根 ladderRope 绑到模板键（世界坐标交叉匹配的**可用近似**）。

    `WzMapReader` 目前不暴露 Obj 放置列表，因此按以下顺序推断：
      1. 若模板名里带 x 坐标（`..._x1234`），取与该绳落点最近的；
      2. 否则按"梯/绳类型 + 序号"轮流分配（保证同图每根绳都有确定模板，可复现）；
      3. 都不满足时不写 `ropes` 映射（运行时走 default_*）。
    """
    # C-341：**取消"类型+序号"假绑定**。只做真实交叉匹配：
    #   Obj 放置 ──(X 邻近 ≤ OBJ_X_TOL 且 Y 区间与 ladderRope[y1,y2] 重叠)──> 绳梯
    #   匹配成功后再按 oS_l0_l1_l2 去对模板键；对不上就**留空**（运行时走兜底）。
    mapping: Dict[str, str] = {}
    if not ropes or not tmpl_entries or not obj_list:
        return mapping
    by_key = {str(e.get("template_id")): e for e in tmpl_entries if e.get("template_id")}
    OBJ_X_TOL = 120          # 横向邻近阈值（客户端 Obj 锚点与绳心的常见偏差）
    for idx, r in enumerate(ropes):
        rx = int(r.get("x") or 0)
        ry1, ry2 = int(r.get("y1") or 0), int(r.get("y2") or 0)
        best = None
        best_dx = None
        for o in obj_list:
            try:
                ox, oy = int(o.get("x") or 0), int(o.get("y") or 0)
            except (TypeError, ValueError):
                continue
            dx = abs(ox - rx)
            if dx > OBJ_X_TOL:
                continue
            # Y 必须落在绳梯纵向区间附近（Obj 的 y 是顶部锚点，允许一个身位容差）
            lo, hi = min(ry1, ry2) - 60, max(ry1, ry2) + 60
            if not (lo <= oy <= hi):
                continue
            # 模板键两种写法都认：`<oS>_<l0>_<l1>_<l2>` 与 `oS_<oS>_<l0>_<l1>_<l2>`
            _parts = [str(o.get(k) or "") for k in ("oS", "l0", "l1", "l2")]
            _cands = ["_".join(_parts), "oS_" + "_".join(_parts)]
            _tid = next((c for c in _cands if c in by_key), None)
            # 几何匹配（Obj ↔ 绳梯）单独记一份：即使没有贴图，也要能把
            # "真实对应关系"打印出来核对（C-342 验证要求）。
            if best_dx is None or dx < best_dx:
                GEO_BEST[int(idx)] = {"rope": idx, "rope_x": rx,
                                      "key": "_".join(_parts), "dx": dx,
                                      "oy": int(o.get("y") or 0),
                                      "has_tpl": _tid is not None}
                if _tid is not None:
                    best, best_dx = by_key[_tid], dx
        if best is not None:
            mapping[str(idx)] = str(best["template_id"])
            try:
                LAST_BIND_DETAIL.append({"rope": idx, "rope_x": rx, "dx": best_dx,
                                         "key": best["template_id"]})
            except Exception:
                pass
    return mapping


def build_tiered_index(out_dir: str, per_map: Dict[int, List[Dict]],
                       overwrite: bool = False,
                       objs_by_map: Optional[Dict[int, List[Dict]]] = None) -> str:
    """写分级索引：templates / maps / regions。"""
    idx_path = os.path.join(out_dir, "index.json")
    data = {"version": 2, "templates": {}, "maps": {}, "regions": {}, "common": []}
    # C-341：**默认安全合并** —— 只更新本次提取到的地图/模板，不删已有映射与手动标定项。
    if overwrite:
        pass
    elif os.path.exists(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as fp:
                old = json.load(fp)
            data["templates"] = old.get("templates") or {}
            data["maps"] = old.get("maps") or {}
            data["regions"] = old.get("regions") or {}
            data["common"] = old.get("common") or []
        except Exception:
            pass

    for map_id, entries in per_map.items():
        map_id = int(map_id)
        ladd_ids, rope_ids = [], []
        for e in entries:
            tid = e.get("template_id") or template_key_from_name(e.get("path", ""))
            e["template_id"] = tid
            full = e.get("path") or ""
            absp = full if os.path.isabs(full) else os.path.join(ROOT, full)
            h = w = 0
            try:
                img = cv2.imdecode(np.fromfile(absp, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    h, w = int(img.shape[0]), int(img.shape[1])
            except Exception:
                pass
            data["templates"][tid] = {"path": e.get("path"),
                                      "is_ladder": bool(e.get("is_ladder")),
                                      "width": w, "height": h,
                                      "source": e.get("source", "")}
            (ladd_ids if e.get("is_ladder") else rope_ids).append(tid)
        _objs = (objs_by_map or {}).get(map_id)
        if _objs is None:
            _objs = []                       # 没给 Obj 数据 → 不绑定（留空）
        ropes_bind = bind_ropes_to_templates(map_id, ladder_ropes_of(map_id), entries,
                                             obj_list=_objs)
        _nrope = len(ladder_ropes_of(map_id))
        print(f"  [绑定] 平台 {map_id}: Obj {len(_objs)} 条，绳梯 {_nrope} 根"
              f" → 真实匹配 {len(ropes_bind)} 根" +
              ("（缺 Obj 放置数据 → 留空，运行时走兜底）" if not _objs else ""))
        for _d in LAST_BIND_DETAIL[-min(6, max(1, len(LAST_BIND_DETAIL))):]:
            print(f"    · rope#{_d['rope']} x={_d['rope_x']} ← {_d['key']}"
                  f"（Δx={_d['dx']}px）")
        LAST_BIND_DETAIL.clear()
        _geo = [GEO_BEST[k] for k in sorted(GEO_BEST)]
        if _geo:
            print(f"  [几何] Obj↔绳梯 几何命中 {len(_geo)} 根（贴图是否可得见下）：")
            for _g in _geo[:8]:
                print(f"    · rope#{_g['rope']} x={_g['rope_x']} ← {_g['key']}"
                      f"  Δx={_g['dx']}px  obj_y={_g['oy']}")
        data["maps"][str(map_id)] = {
            "ropes": ropes_bind,
            "obj_bind": {str(k): {"key": v["key"], "dx": v["dx"], "obj_y": v["oy"]}
                         for k, v in sorted(GEO_BEST.items())},
            "default_ladders": ladd_ids[:3],
            "default_ropes": rope_ids[:3],
        }
        reg = region_of(map_id)
        r = data["regions"].setdefault(reg, {"ladders": [], "ropes": []})
        for t in ladd_ids:
            if t not in r["ladders"]:
                r["ladders"].append(t)
        for t in rope_ids:
            if t not in r["ropes"]:
                r["ropes"].append(t)

    os.makedirs(out_dir, exist_ok=True)
    with open(idx_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    return idx_path


def dedup_imgs_dir(out_dir: str) -> str:
    """去重图片目录：`assets/templates/ropes/imgs/<template_id>.png`。"""
    d = os.path.join(out_dir, "imgs")
    os.makedirs(d, exist_ok=True)
    return d


def scan_all_maps(limit: int = 0) -> List[int]:
    """列出客户端里的所有地图 ID（`--all` 用）。"""
    from src.vision.wz_map_reader import WzMapReader
    for root in candidate_map_roots():
        try:
            rd = WzMapReader(root)
            ids = list(rd.list_map_ids())
            ids.sort()
            return ids[:limit] if limit else ids
        except Exception:
            continue
    return []


def verify(out_dir: str = DEFAULT_OUT) -> int:
    idx_path = os.path.join(out_dir, "index.json")
    if not os.path.exists(idx_path):
        print(f"[校验] 缺少 {idx_path}")
        return 2
    with open(idx_path, encoding="utf-8") as fp:
        data = json.load(fp)
    bad = 0
    # v2：templates 表
    tpls = data.get("templates") or {}
    for tid, t in tpls.items():
        p = t.get("path") or ""
        full = p if os.path.isabs(p) else os.path.join(ROOT, p)
        img = cv2.imdecode(np.fromfile(full, dtype=np.uint8), cv2.IMREAD_UNCHANGED) \
            if os.path.exists(full) else None
        ok = img is not None and img.ndim == 3 and img.shape[2] == 4 \
            and int((img[:, :, 3] > 128).sum()) >= 40
        print(f"  {'✓' if ok else '✗'} [tpl] {tid} {p} "
              f"{'' if img is None else f'{img.shape[1]}x{img.shape[0]} alpha={int((img[:, :, 3] > 128).sum())}'}")
        if not ok:
            bad += 1
    if tpls:
        print(f"[校验] 模板 {len(tpls)} 个，地图 {len(data.get('maps') or {})} 张，"
              f"地区 {len(data.get('regions') or {})} 个，异常 {bad} 个")
        return 0 if bad == 0 else 1
    for mid, entries in (data.get("maps") or {}).items():
        if isinstance(entries, dict):
            continue
        for e in entries:
            p = e.get("path") or ""
            full = p if os.path.isabs(p) else os.path.join(ROOT, p)
            img = cv2.imdecode(np.fromfile(full, dtype=np.uint8), cv2.IMREAD_UNCHANGED) \
                if os.path.exists(full) else None
            ok = img is not None and img.ndim == 3 and img.shape[2] == 4 \
                and int((img[:, :, 3] > 128).sum()) >= 40
            print(f"  {'✓' if ok else '✗'} {mid} {p} "
                  f"{'' if img is None else f'{img.shape[1]}x{img.shape[0]} alpha={int((img[:, :, 3] > 128).sum())}'}")
            if not ok:
                bad += 1
    print(f"[校验] 地图 {len(data.get('maps') or {})} 张，异常 {bad} 个")
    return 0 if bad == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从客户端资源提取绳梯透明模板（C-339）")
    ap.add_argument("--map", type=int, help="单张地图 ID")
    ap.add_argument("--maps", type=str, help="多张地图，逗号分隔")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT)
    ap.add_argument("--list", action="store_true", help="只列出 ladderRope 落点，不写文件")
    ap.add_argument("--synthetic", action="store_true", help="生成测试用占位模板（无客户端时）")
    ap.add_argument("--trust-obj", action="store_true",
                    help="采信 Obj 放置解析结果做真实绑定（默认不采信，见 D-288）")
    ap.add_argument("--overwrite", action="store_true",
                    help="全量重建 index.json（默认安全合并，只更新本次地图）")
    ap.add_argument("--all", action="store_true",
                    help="全服批量：扫描客户端所有地图（配合 --from-png-dir / --synthetic）")
    ap.add_argument("--limit-maps", type=int, default=0, help="--all 时最多扫描多少张图")
    ap.add_argument("--verify", action="store_true", help="校验 index.json 与产物")
    ap.add_argument("--from-png-dir", type=str, default=None,
                    help="从已导出的 Obj PNG 目录提取（Harepacker：Data/…/Obj/**/ladder/*.png）")
    ap.add_argument("--client-root", type=str, default=None,
                    help="客户端根目录（含 Data/Map；不填则按 config/offline_maps 推导）")
    args = ap.parse_args(argv)
    global DATA_ROOT
    if args.client_root:
        DATA_ROOT = args.client_root

    if args.verify:
        return verify(args.out)
    ids: List[int] = []
    if args.map:
        ids.append(int(args.map))
    if args.maps:
        ids += [int(x) for x in args.maps.split(",") if x.strip()]
    if args.all:
        ids = scan_all_maps(limit=int(args.limit_maps or 0))
        print(f"[全服] 待扫描地图 {len(ids)} 张")
    if not ids:
        ap.print_help()
        return 2
    rc = 0
    for mid in ids:
        rc = max(rc, extract_map(mid, args.out, synthetic=args.synthetic,
                                 list_only=args.list, png_dir=args.from_png_dir,
                                 trust_obj=args.trust_obj, overwrite=args.overwrite))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
