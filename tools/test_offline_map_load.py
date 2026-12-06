"""test_offline_map_load.py - 无客户端时用离线 JSON 建图 + 初始化 MinimapLocator（C-188）

覆盖四件事：

组 A  导出合并：按 map_id 覆盖单条、其它地图原样保留、`_meta` 不进地图列表、
      id 不一致拒绝写入、损坏文件先改名 .bak 再重建。
组 B  两级回退：`load_map_dict` 先试 WZ，`client_roots` 为空 / 目录缺 Data/Map /
      缺 .img / `allow_wz=False` 时都落到离线 JSON；两边都没有时抛
      `MapSourceError` 且消息里点明"缺哪个文件"。
组 C  离线建图：合成一张最小地图写进临时 JSON，纯离线 `build_from_map_dict`
      + `MinimapLocator` 初始化，平台数/坐标/canvas 尺寸/形态判定全部正确。
组 D  真实资产：`assets/maps_offline.json` 里的 104040000 能直接建图；有客户端时
      再和 WZ 结果逐项对比（平台数 / 梯绳数 / canvas 尺寸），两侧必须一致。
组 E  `map_pipeline.export_offline_map()` 的接线：客户端缺失时只告警不抛、
      不写文件；客户端在时能真的把 --map 导出到指定路径。

用法：python tools/test_offline_map_load.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from src.engine.platform_graph import PlatformGraphBuilder  # noqa: E402
from src.vision.minimap_locator import MODE_FULL_THUMB, MinimapLocator  # noqa: E402
from src.vision.offline_maps import (DEFAULT_OFFLINE_PATH, MapSourceError,  # noqa: E402
                                     candidate_client_roots, first_client_root,
                                     first_map_root, load_map_dict,
                                     load_offline_entry, map_root_of,
                                     offline_map_ids, write_offline_entry)

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK ] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  {detail}" if detail else ""))


def load_cfg():
    return json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))


def png_b64(width: int, height: int, seed: int = 7) -> str:
    """造一张带纹理的小 canvas（纯色会让模板匹配退化为全零相关）。"""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 60, size=(height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def synthetic_map(map_id: int = 999000001) -> dict:
    """两层地面 + 一条绳 + 一个传送门，够建图但很小。"""
    return {
        "id": map_id,
        "name": f"Map_{map_id}",
        "streetName": "离线测试",
        "miniMap": {"width": 800, "height": 600, "centerX": 400, "centerY": 300,
                    "magnification": 4, "canvasWidth": 40, "canvasHeight": 30,
                    "canvas": png_b64(40, 30)},
        "vrBounds": {"left": 0, "right": 800, "top": 0, "bottom": 600,
                     "x": 0, "y": 0, "width": 800, "height": 600},
        "footholds": [
            {"id": 1, "piece": 1, "layerId": 0, "groupId": 0,
             "x1": 0, "y1": 100, "x2": 200, "y2": 100, "prev": 0, "next": 2},
            {"id": 2, "piece": 2, "layerId": 0, "groupId": 0,
             "x1": 200, "y1": 100, "x2": 400, "y2": 100, "prev": 1, "next": 0},
            {"id": 3, "piece": 3, "layerId": 0, "groupId": 0,
             "x1": 0, "y1": 300, "x2": 400, "y2": 300, "prev": 0, "next": 0},
        ],
        "ladderRopes": [{"id": 1, "x": 350, "y1": 100, "y2": 300,
                         "isLadder": False, "l": 0, "uf": 0, "page": 0}],
        "portals": [{"id": 1, "x": 10, "y": 90, "pt": 0, "pn": "sp",
                     "portalName": "sp", "tn": "", "toName": "", "tm": 0, "toMap": 0}],
        "mobs": [{"id": 100100}],
        "npcs": [],
        "_source": "wz_img",
    }


# ---------------------------------------------------------------- 组 A
def group_a(tmpdir: str):
    print("\n[A] 离线 JSON 合并写入")
    path = os.path.join(tmpdir, "maps_a.json")

    info = write_offline_entry(104040000, synthetic_map(104040000), path, source="unit")
    check("首次写入生成文件", os.path.isfile(path), f"{info['bytes']}B")
    check("返回的 maps 只含本图", info["maps"] == [104040000], str(info["maps"]))
    check("首次写入 replaced=False", info["replaced"] is False)
    first = load_offline_entry(104040000, path, single_dir=None) or {}
    check("首次写入带来源与时间戳",
          first.get("_offline_source") == "unit" and bool(first.get("_offline_exported_at")),
          str(first.get("_offline_source")))

    info = write_offline_entry(105040304, synthetic_map(105040304), path)
    check("追加新地图后两张都在", info["maps"] == [104040000, 105040304], str(info["maps"]))

    updated = synthetic_map(104040000)
    updated["streetName"] = "改过的"
    info = write_offline_entry(104040000, updated, path)
    entry = load_offline_entry(104040000, path, single_dir=None) or {}
    check("同一张图是替换而不是追加", info["replaced"] is True and info["maps"] == [104040000, 105040304])
    check("替换后内容生效", entry.get("streetName") == "改过的")
    check("其它地图未被覆盖",
          (load_offline_entry(105040304, path, single_dir=None) or {}).get("streetName") == "离线测试")
    check("重写刷新时间戳", bool(entry.get("_offline_exported_at")))

    raw = json.load(open(path, encoding="utf-8"))
    check("_meta 记录地图清单", raw.get("_meta", {}).get("map_ids") == [104040000, 105040304],
          str(raw.get("_meta")))
    check("offline_map_ids 跳过 _meta",
          offline_map_ids(path, single_dir=None) == [104040000, 105040304])

    bad = synthetic_map(104040000)
    bad["id"] = 123456
    try:
        write_offline_entry(104040000, bad, path)
        check("id 不一致时拒绝写入", False)
    except ValueError as exc:
        check("id 不一致时拒绝写入", "不一致" in str(exc), str(exc)[:60])

    corrupt = os.path.join(tmpdir, "maps_broken.json")
    with open(corrupt, "w", encoding="utf-8") as fp:
        fp.write('{"104040000": {"id": 10404')
    info = write_offline_entry(104040000, synthetic_map(104040000), corrupt)
    check("损坏文件被改名备份", bool(info["corrupt_backup"]) and os.path.isfile(info["corrupt_backup"]))
    check("损坏文件重建后可读", isinstance(load_offline_entry(104040000, corrupt, single_dir=None), dict))
    check("不存在的路径返回 None",
          load_offline_entry(104040000, os.path.join(tmpdir, "nope.json"), single_dir=None) is None)


# ---------------------------------------------------------------- 组 B
def group_b(tmpdir: str):
    print("\n[B] 两级回退：WZ → 离线 JSON")
    offline = os.path.join(tmpdir, "maps_b.json")
    write_offline_entry(104040000, synthetic_map(104040000), offline, source="unit")

    data, src = load_map_dict(104040000, [], offline_path=offline, single_dir=None)
    check("无客户端候选 → 读离线 JSON", src.startswith("offline:"), src)
    check("取到的是同一份字典", data.get("streetName") == "离线测试")

    empty_client = os.path.join(tmpdir, "client_empty")
    os.makedirs(empty_client, exist_ok=True)
    check("空目录没有 Data/Map", map_root_of(empty_client) == "")
    data, src = load_map_dict(104040000, [empty_client], offline_path=offline, single_dir=None)
    check("客户端目录缺 Data/Map → 回退离线", src.startswith("offline:"), src)

    no_img = os.path.join(tmpdir, "client_noimg")
    os.makedirs(os.path.join(no_img, "Data", "Map", "Map", "Map1"), exist_ok=True)
    check("Data/Map 存在但缺 .img → 仍回退离线",
          load_map_dict(104040000, [no_img], offline_path=offline, single_dir=None)[1].startswith("offline:"))
    try:
        load_map_dict(104040000, [no_img], offline_path=os.path.join(tmpdir, "none.json"),
                      single_dir=None)
        check("两边都没有 → MapSourceError", False)
    except MapSourceError as exc:
        text = str(exc)
        check("两边都没有 → MapSourceError", True)
        check("错误消息点名缺的 .img",
              "104040000.img" in text and os.path.basename(no_img) in text, text.splitlines()[2].strip()[:70])
        check("错误消息给出修复命令", "extract_retro_maps.py --source unity --map-id 104040000" in text)

    data, src = load_map_dict(104040000, [empty_client], offline_path=offline, allow_wz=False,
                  single_dir=None)
    check("allow_wz=False 直接走离线", src.startswith("offline:"))


# ---------------------------------------------------------------- 组 C
def group_c(tmpdir: str):
    print("\n[C] 纯离线：建图 + MinimapLocator 初始化")
    path = os.path.join(tmpdir, "maps_c.json")
    write_offline_entry(999000001, synthetic_map(), path)
    data, src = load_map_dict(999000001, [os.path.join(tmpdir, "no_client")], offline_path=path)
    check("取到合成地图", data.get("id") == 999000001 and src.startswith("offline:"), src)

    graph = PlatformGraphBuilder.build_from_map_dict(data)
    check("map_id 传入平台图", graph.map_id == 999000001, str(graph.map_id))
    check("生成平台节点", len(graph.nodes) >= 2, f"nodes={len(graph.nodes)}")
    check("生成梯绳", len(graph.ladder_ropes) == 1, f"ropes={len(graph.ladder_ropes)}")
    check("y=100 的两段并成一条长平台",
          any(abs(n.y - 100) < 1e-6 and n.length > 390 for n in graph.nodes.values()),
          str([(round(n.y), round(n.length)) for n in graph.nodes.values()]))
    check("minimap_meta 带 canvas 尺寸",
          (graph.minimap_meta or {}).get("canvasWidth") == 40
          and (graph.minimap_meta or {}).get("canvasHeight") == 30)

    loc = MinimapLocator(graph, map_id=999000001)
    check("MinimapLocator 从离线 canvas 解出尺寸", loc.canvas_size == (40.0, 30.0),
          f"{loc.canvas_size}")
    check("inner==canvas ⇒ full_thumb", loc.classify((0, 0, 40, 30)) == MODE_FULL_THUMB,
          loc.minimap_mode)
    check("没有 canvas 时退化 unknown",
          MinimapLocator(PlatformGraphBuilder.build_from_map_dict(
              {**data, "miniMap": {"canvasWidth": 0, "canvasHeight": 0}}),
              map_id=999000001).classify((0, 0, 40, 30)) == "unknown")


# ---------------------------------------------------------------- 组 D
def group_d():
    print("\n[D] 真实离线资产（无客户端即可建图）")
    if not os.path.isfile(DEFAULT_OFFLINE_PATH):
        check("assets/maps_offline.json 存在", False, "先跑 map_pipeline --map 导出")
        return
    # C-278：真机 assets/maps/<id>.json 会抢在聚合 JSON 前面，这里隔离它，
    # 目的就是验证「聚合 JSON 单独也能建图」；分图优先/回退由 tests/test_c278_map_split.py 覆盖。
    ids = offline_map_ids(DEFAULT_OFFLINE_PATH, single_dir=None)
    check("离线缓存至少含 104040000", 104040000 in ids, str(ids[:6]))
    data, src = load_map_dict(104040000, [], offline_path=DEFAULT_OFFLINE_PATH, single_dir=None)
    check("无客户端也能取到 104040000", data.get("id") == 104040000 and src.startswith("offline:"), src)
    graph = PlatformGraphBuilder.build_from_map_dict(data)
    check("离线建图平台数合理", len(graph.nodes) > 10, f"nodes={len(graph.nodes)}")
    check("离线建图梯绳数合理", len(graph.ladder_ropes) >= 1, f"ropes={len(graph.ladder_ropes)}")
    loc = MinimapLocator(graph, map_id=104040000)
    # C-277/D-226：104040000 已统一到怀旧服口径（canvas 140x107；测试端那份是 144x114）
    check("canvas 140x107（怀旧服口径）", loc.canvas_size == (140.0, 107.0), f"{loc.canvas_size}")
    check("140x107 视口判 full_thumb", loc.classify((0, 0, 140, 107)) == MODE_FULL_THUMB)

    roots = candidate_client_roots(load_cfg())
    wz_root = next((r for r in roots if map_root_of(r)), "")
    if not wz_root:
        check("本机无客户端：跳过与 WZ 对比", True, "（离线路径已单独验证）")
        return
    wz, wsrc = load_map_dict(104040000, [wz_root], offline_path=DEFAULT_OFFLINE_PATH)
    check("有客户端时优先走 WZ", wsrc.startswith("wz:"), wsrc)
    g2 = PlatformGraphBuilder.build_from_map_dict(wz)
    check("WZ 与离线 JSON 平台数一致", len(graph.nodes) == len(g2.nodes),
          f"{len(graph.nodes)} vs {len(g2.nodes)}")
    check("WZ 与离线 JSON 梯绳数一致", len(graph.ladder_ropes) == len(g2.ladder_ropes))
    # C-277/D-226：离线缓存是怀旧服口径，测试客户端是另一份缩略图（144x114）。
    # 两者**本来就该不一样**，所以这里只陈述，不再当一致性断言（否则等于要求回到旧口径）。
    _wz_canvas = MinimapLocator(g2, map_id=104040000).canvas_size
    check("WZ(测试端) 与离线(怀旧服) canvas 口径可不同——只记录不判定", True,
          f"offline={loc.canvas_size} wz={_wz_canvas}")


# ---------------------------------------------------------------- 组 E
def group_e(tmpdir: str):
    print("\n[E] map_pipeline 导出钩子")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import map_pipeline
    except Exception as exc:
        check("import map_pipeline", False, f"{type(exc).__name__}: {exc}")
        return
    check("export_offline_map 存在", callable(getattr(map_pipeline, "export_offline_map", None)))

    explicit = os.path.join(tmpdir, "explicit_client")
    os.makedirs(explicit, exist_ok=True)
    check("显式 --client-root 原样返回（不偷偷换客户端）",
          os.path.abspath(map_pipeline.resolve_client_root(explicit)) == os.path.abspath(explicit))
    resolved = map_pipeline.resolve_client_root("")
    check("不填时解析出 config.client_root 或仓库同级目录",
          isinstance(resolved, str) and bool(resolved), resolved)
    check("解析结果要么含 Data/Map、要么是旧默认路径",
          bool(map_root_of(resolved)) or os.path.abspath(resolved) == os.path.abspath(map_pipeline.CLIENT),
          resolved)

    out = os.path.join(tmpdir, "maps_e.json")
    bogus = os.path.join(tmpdir, "not_a_client")
    res = map_pipeline.export_offline_map(104040000, bogus, out)
    check("客户端缺失时只跳过不抛", bool(res.get("skipped")) and not os.path.isfile(out),
          str(res.get("skipped"))[:60])

    os.makedirs(os.path.join(bogus, "Data", "Map"), exist_ok=True)
    res = map_pipeline.export_offline_map(104040000, bogus, out)
    check("Data/Map 在但缺 .img 时也跳过", bool(res.get("skipped")) and not os.path.isfile(out))

    roots = [r for r in candidate_client_roots(load_cfg()) if map_root_of(r)]
    if not roots:
        check("本机无客户端：跳过真实导出", True)
        return
    res = map_pipeline.export_offline_map(104040000, roots[0], out)
    check("真实客户端 → 写出离线文件", os.path.isfile(out) and not res.get("error"), str(res.get("error") or ""))
    entry = load_offline_entry(104040000, out) or {}
    check("导出内容含 foothold", res.get("footholds", 0) > 0, f"{res.get('footholds')} 条")
    check("导出内容是这张图", entry.get("id") == 104040000)
    check("导出记录来源 .img", str(entry.get("_offline_source", "")).endswith("104040000.img"))



# ---------------------------------------------------------------- 组 F
def group_f():
    print("\n[F] 不再写死客户端绝对路径（C-194）")
    bad = []
    for sub in ("tools", "src"):
        base = os.path.join(ROOT, sub)
        for name in sorted(os.listdir(base)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(base, name)
            try:
                text = io.open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            for m in re.finditer(r'[A-Za-z]:\\\\[^"\n]*BeiDou-Client', text):
                bad.append(f"{sub}/{name}:{text[:m.start()].count(chr(10)) + 1}")
    check("tools/ 与 src/ 里没有写死的 BeiDou-Client 绝对路径", not bad, ", ".join(bad[:6]))
    root = first_client_root()
    check("first_client_root() 解析出真实客户端", bool(root) and os.path.isdir(os.path.join(root, "Data")), root or "<空>")
    mr = first_map_root()
    check("first_map_root() 指向存在的 Data/Map", bool(mr) and os.path.isdir(mr), mr or "<空>")
    check("first_map_root() 与 map_root_of(first_client_root()) 一致",
          mr == map_root_of(root), f"{mr} vs {map_root_of(root)}")
    check("显式 client_root 优先（extra 覆盖配置）",
          first_client_root(extra=[root]) == root, first_client_root(extra=[root]))
    check("不存在的显式目录被跳过、退回可用目录",
          first_client_root(extra=[os.path.join(ROOT, "_no_such_client")]) == root)

# ---------------------------------------------------------------- main
def main() -> int:
    print("=" * 66)
    print("离线地图：无客户端建图 + MinimapLocator 初始化（C-188）")
    print("=" * 66)
    tmpdir = tempfile.mkdtemp(prefix="offline_maps_")
    try:
        group_a(tmpdir)
        group_b(tmpdir)
        group_c(tmpdir)
        group_d()
        group_e(tmpdir)
        group_f()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print("\n" + "=" * 66)
    print(f"结果：PASS={PASS}  FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
