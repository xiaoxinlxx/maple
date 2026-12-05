"""test_c248_extract_maps.py - C-248 怀旧服地图提取模块的离线单测

覆盖：
  A. 编码兼容：UTF-8 / Big5 / GBK 字节 → 正确中文
  B. Harepacker XML 解析：footholds / ladderRopes / portals / life / miniMap(含 base64 PNG)
  C. JSON 解析（扁平 + 本项目格式两种）+ canvas 载荷归一
  D. normalize_map 输出与 assets/maps_offline.json 字段 100% 对齐
  E. 增量合并：`.bak` 备份 + **保留 x_offset 等手动标定参数**；`--overwrite` 才覆盖
  F. 名称索引合并（只加不改 / overwrite 才改）

运行：python tests/test_c248_extract_maps.py
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


PNG_1x1 = base64.b64decode(
    b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def make_harepacker_xml(path, mid=211040000, name="\u7ed3\u51b0\u7684\u5e73\u539f\u2161",
                        street="\u51b0\u96ea", png=PNG_1x1):
    b64 = base64.b64encode(png).decode()
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<imgdir name="{mid}.img">
  <string name="mapName" value="{name}"/>
  <string name="streetName" value="{street}"/>
  <int name="VRLeft" value="-1030"/>
  <int name="VRRight" value="2110"/>
  <int name="VRTop" value="-757"/>
  <int name="VRBottom" value="-62"/>
  <imgdir name="foothold">
    <imgdir name="0">
      <imgdir name="101">
        <int name="x1" value="-1030"/><int name="y1" value="500"/>
        <int name="x2" value="-500"/><int name="y2" value="500"/>
        <int name="prev" value="0"/><int name="next" value="102"/>
        <int name="layer" value="1"/>
      </imgdir>
      <imgdir name="102">
        <int name="x1" value="-500"/><int name="y1" value="500"/>
        <int name="x2" value="0"/><int name="y2" value="520"/>
        <int name="prev" value="101"/><int name="next" value="0"/>
        <int name="layer" value="1"/>
      </imgdir>
    </imgdir>
  </imgdir>
  <imgdir name="ladderRope">
    <imgdir name="1">
      <int name="x" value="300"/><int name="y1" value="-200"/>
      <int name="y2" value="100"/><int name="l" value="1"/>
      <int name="uf" value="1"/><int name="page" value="2"/>
    </imgdir>
  </imgdir>
  <imgdir name="portal">
    <imgdir name="0">
      <string name="pn" value="sp"/><int name="pt" value="0"/>
      <int name="x" value="-400"/><int name="y" value="400"/>
      <int name="tm" value="999999999"/><string name="tn" value=""/>
    </imgdir>
    <imgdir name="1">
      <string name="pn" value="in00"/><int name="pt" value="2"/>
      <int name="x" value="1500"/><int name="y" value="380"/>
      <int name="tm" value="211040100"/><string name="tn" value="out00"/>
    </imgdir>
  </imgdir>
  <imgdir name="life">
    <imgdir name="0">
      <string name="type" value="m"/><int name="id" value="8140000"/>
      <int name="x" value="100"/><int name="y" value="450"/>
    </imgdir>
    <imgdir name="1">
      <string name="type" value="npc"/><int name="id" value="9000068"/>
      <int name="x" value="0"/><int name="y" value="450"/>
    </imgdir>
  </imgdir>
  <imgdir name="miniMap">
    <int name="width" value="3140"/><int name="height" value="695"/>
    <int name="centerX" value="540"/><int name="centerY" value="300"/>
    <int name="canvasWidth" value="196"/><int name="canvasHeight" value="43"/>
    <int name="mag" value="4"/>
    <imgdir name="canvas">
      <extended name="png"><string name="payload" value="{b64}"/></extended>
    </imgdir>
  </imgdir>
</imgdir>'''
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    return path


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 编码兼容 ---")
    import extract_retro_maps as X
    check("A1 UTF-8 中文", X.decode_text("结冰的平原Ⅱ".encode("utf-8")) == "结冰的平原Ⅱ")
    check("A2 Big5 繁体", X.decode_text("野豬的領土".encode("big5")) == "野豬的領土")
    check("A3 GBK 简体", X.decode_text("野猪的领土".encode("gbk")) == "野猪的领土")
    check("A4 UTF-8 BOM", X.decode_text(b"\xef\xbb\xbf" + "冰原".encode("utf-8")) == "冰原")
    check("A5 已 str 原样返回", X.decode_text("冰原") == "冰原")
    check("A6 None → 空串", X.decode_text(None) == "")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. Harepacker XML 解析 ---")
    import extract_retro_maps as X
    with tempfile.TemporaryDirectory() as td:
        p = make_harepacker_xml(os.path.join(td, "211040000.xml"))
        raw = X.parse_harepacker_xml(p)
        check("B1 map_id 从文件名推断", raw["id"] == 211040000, f"{raw['id']}")
        check("B2 中文地图名", raw["name"] == "结冰的平原Ⅱ", raw["name"])
        check("B3 街道名", raw["streetName"] == "冰雪", raw["streetName"])
        check("B4 footholds 2 段", len(raw["footholds"]) == 2, f"{len(raw['footholds'])}")
        f0 = raw["footholds"][0]
        check("B5 foothold 斜坡字段齐全",
              f0["x1"] == -1030 and f0["y1"] == 500 and f0["x2"] == -500
              and f0["y2"] == 500 and f0["next"] == 102 and f0["prev"] == 0,
              json.dumps(f0, ensure_ascii=False))
        check("B6 第二段是斜坡 y2!=y1", raw["footholds"][1]["y2"] == 520,
              raw['footholds'][1]['y2'])
        check("B7 ladderRope 1 条", len(raw["ladderRopes"]) == 1)
        r0 = raw["ladderRopes"][0]
        check("B8 ladderRope 字段", r0["x"] == 300 and r0["y1"] == -200
              and r0["y2"] == 100 and r0["l"] == 1, json.dumps(r0, ensure_ascii=False))
        check("B9 portal 2 个", len(raw["portals"]) == 2)
        check("B10 portal tm/tn 解析",
              raw["portals"][1]["tm"] == 211040100 and raw["portals"][1]["tn"] == "out00",
              json.dumps(raw["portals"][1], ensure_ascii=False))
        check("B11 life: 1 怪 + 1 NPC",
              len(raw["mobs"]) == 1 and len(raw["npcs"]) == 1,
              f"mobs={raw['mobs']} npcs={raw['npcs']}")
        mm = raw["miniMap"]
        check("B12 miniMap 元数据",
              mm["width"] == 3140 and mm["canvasWidth"] == 196
              and mm["magnification"] == 4, json.dumps({k: mm[k] for k in mm if k != "canvas"}))
        check("B13 canvas 是 base64 PNG",
              bool(mm["canvas"]) and base64.b64decode(mm["canvas"]).startswith(b"\x89PNG"),
              (mm["canvas"] or "")[:16])
        check("B14 vrBounds 解析",
              raw["vrBounds"]["left"] == -1030 and raw["vrBounds"]["bottom"] == -62,
              json.dumps(raw["vrBounds"]))


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. JSON 解析 + canvas 归一 ---")
    import extract_retro_maps as X
    with tempfile.TemporaryDirectory() as td:
        # 扁平（Harepacker/其它工具风格）
        flat = {
            "mapId": 211040000, "mapName": "结冰的平原Ⅱ",
            "foothold": [[101, -100, 500, 0, 500, 0], [102, 0, 500, 300, 520, 101]],
            "ladderRope": [[300, -200, 100, 1]],
            "portal": [{"id": 0, "pn": "sp", "pt": 0, "x": -400, "y": 400,
                        "tm": 999999999, "tn": ""}],
            "life": [{"type": "m", "id": 8140000, "x": 1, "y": 2},
                     {"type": "npc", "id": 9000068, "x": 3, "y": 4}],
            "miniMap": {"width": 3140, "height": 695, "canvasWidth": 196,
                        "canvasHeight": 43, "centerX": 540, "centerY": 300,
                        "mag": 4, "canvas": base64.b64encode(PNG_1x1).decode()},
        }
        p = os.path.join(td, "211040000.json")
        json.dump(flat, io.open(p, "w", encoding="utf-8"), ensure_ascii=False)
        raw = X.parse_json_map(p)
        check("C1 扁平 JSON footholds", len(raw["footholds"]) == 2, f"{len(raw['footholds'])}")
        check("C2 扁平 JSON ladderRopes", raw["ladderRopes"][0]["x"] == 300)
        check("C3 扁平 JSON portal", raw["portals"][0]["pn"] == "sp")
        check("C4 扁平 JSON life 分流",
              len(raw["mobs"]) == 1 and len(raw["npcs"]) == 1)
        check("C5 扁平 JSON miniMap", raw["miniMap"]["width"] == 3140)

        # 十六进制 canvas
        check("C6 十六进制 PNG 载荷归一",
              X._norm_canvas_payload(PNG_1x1.hex()) is not None)
        check("C7 data:image/png;base64 归一",
              X._norm_canvas_payload("data:image/png;base64," + base64.b64encode(PNG_1x1).decode())
              is not None)
        check("C8 空载荷 → None", X._norm_canvas_payload("") is None)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. normalize 与现有资产字段对齐 ---")
    import extract_retro_maps as X
    with tempfile.TemporaryDirectory() as td:
        p = make_harepacker_xml(os.path.join(td, "211040000.xml"))
        raw = X.parse_harepacker_xml(p)
        entry = X.normalize_map(raw, map_id=211040000)
        offline = json.load(io.open(os.path.join(ROOT, "assets", "maps_offline.json"),
                                    encoding="utf-8-sig"))
        sample = None
        for k, v in offline.items():
            if isinstance(v, dict) and v.get("footholds"):
                sample = v
                break
        need = {k for k in (sample.keys() if sample else set()) if not str(k).startswith("_")}
        got = set(entry.keys())
        missing = sorted(need - got)
        check("D1 关键字段无缺失", not missing, f"缺 {missing}")
        check("D2 foothold 结构与样本一致",
              set(sample["footholds"][0].keys()) <= set(entry["footholds"][0].keys())
              if sample else True,
              json.dumps(entry["footholds"][0], ensure_ascii=False))
        check("D3 ladderRope 结构与样本一致",
              set(sample["ladderRopes"][0].keys()) <= set(entry["ladderRopes"][0].keys())
              if sample and sample.get("ladderRopes") else True)
        check("D4 portal 结构与样本一致",
              set(sample["portals"][0].keys()) <= set(entry["portals"][0].keys())
              if sample and sample.get("portals") else True)
        check("D5 miniMap 元数据键一致",
              set(sample["miniMap"].keys()) <= set(entry["miniMap"].keys())
              if sample else True,
              sorted(entry["miniMap"].keys()))
        check("D6 validate 通过", X.validate_entry(entry) == [], f"{X.validate_entry(entry)}")
        bad = dict(entry); bad["miniMap"] = {"canvas": None}
        check("D7 缺 canvas 会被 validate 拦下",
              any("canvas" in m for m in X.validate_entry(bad)))


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 增量合并保留手动标定 ---")
    import extract_retro_maps as X
    with tempfile.TemporaryDirectory() as td:
        off = os.path.join(td, "maps_offline.json")
        old = {
            "211040000": {"id": 211040000, "name": "结冰的平原Ⅱ",
                          "x_offset": 6.5, "y_offset": -12, "minimap_x_offset": 3,
                          "custom_fence_bounds": {"6": [460, 960]},
                          "fence_margin_px": 65, "footholds": []},
            "_meta": {"count": 1, "map_ids": [211040000]},
        }
        json.dump(old, io.open(off, "w", encoding="utf-8"), ensure_ascii=False)

        entry = {"id": 211040000, "name": "结冰的平原Ⅱ（新）", "footholds": [{"id": 1}],
                 "ladderRopes": [], "portals": [], "mobs": [], "npcs": [],
                 "miniMap": {"canvas": "x", "canvasWidth": 1, "canvasHeight": 1}}
        res = X.merge_offline_entry(off, entry, overwrite=False)
        back = json.load(io.open(off, encoding="utf-8"))
        cur = back["211040000"]
        check("E1 生成了 .bak 备份", bool(res["backup"]) and os.path.isfile(res["backup"]),
              res["backup"])
        check("E2 x_offset 保留", cur.get("x_offset") == 6.5, f"{cur.get('x_offset')}")
        check("E3 y_offset 保留", cur.get("y_offset") == -12)
        check("E4 minimap_x_offset 保留", cur.get("minimap_x_offset") == 3)
        check("E5 custom_fence_bounds 保留",
              cur.get("custom_fence_bounds") == {"6": [460, 960]})
        check("E6 fence_margin_px 保留", cur.get("fence_margin_px") == 65)
        check("E7 新数据生效（footholds 被更新）",
              cur.get("footholds") == [{"id": 1}], f"{cur.get('footholds')}")
        check("E8 kept_manual 列表非空", bool(res["kept_manual"]), f"{res['kept_manual']}")
        check("E9 _meta 同步", back["_meta"]["map_ids"] == [211040000])

        # overwrite 才覆盖
        res2 = X.merge_offline_entry(off, entry, overwrite=True)
        cur2 = json.load(io.open(off, encoding="utf-8"))["211040000"]
        check("E10 overwrite 后 x_offset 被清掉", "x_offset" not in cur2, f"{cur2.keys()}")
        check("E11 overwrite 时 kept_manual 为空", res2["kept_manual"] == [])


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 名称索引合并 ---")
    import extract_retro_maps as X
    with tempfile.TemporaryDirectory() as td:
        idx = os.path.join(td, "map_name_index.json")
        json.dump({"结冰的平原Ⅱ": 211040000, "野猪的领土": 101040001},
                  io.open(idx, "w", encoding="utf-8"), ensure_ascii=False)
        res = X.merge_name_index(idx, {"结冰的平原Ⅱ": 999999999, "新图": 123456789})
        back = json.load(io.open(idx, encoding="utf-8"))
        check("F1 已存在的名字不被覆盖", back["结冰的平原Ⅱ"] == 211040000,
              f"{back['结冰的平原Ⅱ']}")
        check("F2 新名字被加入", back.get("新图") == 123456789)
        check("F3 added=1", res["added"] == 1, f"{res}")
        check("F4 生成了 .bak", bool(res["backup"]) and os.path.isfile(res["backup"]))

        X.merge_name_index(idx, {"结冰的平原Ⅱ": 999999999}, overwrite=True)
        back2 = json.load(io.open(idx, encoding="utf-8"))
        check("F5 overwrite 才覆盖已有名字", back2["结冰的平原Ⅱ"] == 999999999)




# ---------------------------------------------------------------- G
def group_g():
    print("\\n--- G. 控制台集成（纯函数部分）---")
    import grind_ui as G
    items = G.load_map_choices()
    check("G1 load_map_choices 返回排序列表",
          isinstance(items, list) and all(isinstance(x, tuple) and len(x) == 2 for x in items[:5]),
          f"n={len(items)}")
    if items:
        ids = [int(i) for i, _n in items]
        check("G2 按 map_id 升序", ids == sorted(ids), f"{ids[:5]}")
        check("G3 名称非空", all(str(n) for _i, n in items[:50]))
    check("G4 含 211040000（本图已提取）", any(int(i) == 211040000 for i, _n in items),
          "未找到 211040000")

if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
