"""怀旧服（Unity 客户端）WZJS 地图解析的回归测试。

夹具 `tests/fixtures/wzjs/*.wzjson` 是从
`D:/MXD/冒险岛online/mxdclassic/.../aa/w/json_573635e1….bundle` 里
`obj.get_raw_data()` 原样 dump 出来的，不再现场读 640MB bundle，
保证测试可离线跑。

参照值来自 `assets/maps_offline.json` 里由测试客户端（散装 img）导出的同族地图。

已知偏差（2026-12-06 实测确认，非解析缺陷）：
- `211040000`：foothold(170) 与 portal(7) 与测试客户端 **逐条一致**，这是「格式理解正确」的硬证据。
- `104040000`：foothold 181 条**集合一致**（记录顺序 ≠ WZ id 顺序，故比集合）；
  portal 18 条但**条目不同**——两端是同一张图的不同版本（几何未变、出生点被服务器改过）。
  验证依据：测试客户端 ref 的坐标如 `(-83,118)`、`(-77,-526)` 在整个 WZJS 文件里
  `raw.find()` 均不存在，且 `(-322,215)`/`(1625,216)` 两条带真实 tm 的门两端完全一致。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.vision.unity_map_reader import (  # noqa: E402
    WzjsReadError,
    _to_map_dict,
    parse_wzjs,
)

FIXTURES = os.path.join(PROJECT_ROOT, "tests", "fixtures", "wzjs")
OFFLINE = os.path.join(PROJECT_ROOT, "assets", "maps_offline.json")


def _load_raw(map_id: int) -> bytes:
    path = os.path.join(FIXTURES, f"{map_id}.wzjson")
    with open(path, "rb") as fh:
        return fh.read()


def _offline(map_id: int) -> dict:
    with open(OFFLINE, encoding="utf-8") as fh:
        return json.load(fh)[str(map_id)]


class ParseBasicTest(unittest.TestCase):
    def test_magic_and_counts(self):
        parsed = parse_wzjs(_load_raw(104040000))
        self.assertEqual(parsed["version"], 5)
        self.assertEqual(parsed["node_count"], 5163)
        self.assertGreater(parsed["name_count"], 300)
        for key in ("foothold", "portal", "ladderRope", "miniMap"):
            self.assertIn(key, parsed["roots"], f"顶层节点缺失：{key}")

    def test_not_a_map_raises(self):
        with self.assertRaises(WzjsReadError):
            parse_wzjs(b"\x00" * 400)

    def test_holloween_is_obj_not_map(self):
        """holloween 是 obj 文件而不是地图，不应解析出 foothold 块。"""
        raw = _load_raw(910340601)
        parsed = parse_wzjs(raw)
        self.assertNotIn("foothold", parsed["roots"])
        self.assertEqual(parsed["footholds"], [])


class FootholdRegressionTest(unittest.TestCase):
    """104040000：怀旧服与测试客户端 181 条逐条一致。"""

    @classmethod
    def setUpClass(cls):
        cls.parsed = parse_wzjs(_load_raw(104040000))
        cls.map = _to_map_dict(cls.parsed, 104040000, "fixture")
        cls.ref = _offline(104040000)

    def test_count(self):
        self.assertEqual(len(self.map["footholds"]), len(self.ref["footholds"]))
        self.assertEqual(len(self.map["footholds"]), 181)

    def test_foothold_endpoints_match_as_set(self):
        """181 条端点集合一致（WZJS 记录顺序 ≠ WZ id 顺序，故不比序列）。"""
        mine = {(f["x1"], f["y1"], f["x2"], f["y2"]) for f in self.map["footholds"]}
        theirs = {(f["x1"], f["y1"], f["x2"], f["y2"]) for f in self.ref["footholds"]}
        self.assertEqual(mine, theirs)
        self.assertEqual(len(mine), 181)

    def test_ladders_match(self):
        mine = [(r["x"], r["y1"], r["y2"]) for r in self.map["ladderRopes"]]
        theirs = [(r["x"], r["y1"], r["y2"]) for r in self.ref["ladderRopes"]]
        self.assertEqual(mine, theirs)

    def test_portals_same_count_and_targets(self):
        """portal 条目两端不同（同图不同版本），只校验条数与「带真实目标图的门」。"""
        self.assertEqual(len(self.map["portals"]), len(self.ref["portals"]))
        self.assertEqual(len(self.map["portals"]), 18)
        mine = {(p["x"], p["y"], p["tm"]) for p in self.map["portals"]}
        theirs = {(p["x"], p["y"], p["tm"]) for p in self.ref["portals"]}
        shared_targets = {t for t in (mine & theirs) if t[2] != 999999999}
        self.assertEqual(shared_targets, {(-322, 215, 104030000), (1625, 216, 100000000)})

    def test_minimap_meta(self):
        mine, theirs = self.map["miniMap"], self.ref["miniMap"]
        self.assertEqual(mine["width"], theirs["width"])
        self.assertEqual(mine["centerX"], theirs["centerX"])
        self.assertEqual(mine["centerY"], theirs["centerY"])
        self.assertEqual(mine["magnification"], theirs["magnification"])
        # 高度是打包裁边导致的差异（1832 -> 1892），单独标注不参与相等断言
        self.assertGreater(mine["height"], 0)

    def test_links_are_geometric(self):
        """WZJS 不带 foothold id，prev/next 必须重建为合法的块内下标。"""
        n = len(self.map["footholds"])
        for f in self.map["footholds"]:
            self.assertGreaterEqual(f["id"], 1)
            self.assertLessEqual(f["id"], n)
            self.assertTrue(0 <= f["prev"] <= n)
            self.assertTrue(0 <= f["next"] <= n)

    def test_value_area_spans_are_ordered(self):
        spans = self.parsed["spans"]
        for key in ("foothold", "portal", "ladder"):
            start, end = spans[key]
            self.assertLess(start, end, f"{key} 段非法")
            area_start, area_end = self.parsed["value_area"]
            self.assertTrue(area_start <= start < area_end, f"{key} 起点越界")


class OtherMapsTest(unittest.TestCase):
    def test_211040000_counts(self):
        parsed = parse_wzjs(_load_raw(211040000))
        m = _to_map_dict(parsed, 211040000, "fixture")
        # ladder 条数 == 顶层节点子节点数（11），portal 7，foothold 170
        self.assertEqual(len(m["ladderRopes"]), parsed["roots"]["ladderRope"]["children"])
        self.assertEqual(len(m["portals"]), parsed["roots"]["portal"]["children"])
        self.assertEqual(len(m["footholds"]), 170)

    def test_211040000_matches_img_export_exactly(self):
        """硬证据：foothold / portal / ladder 三类与测试客户端 img 导出**逐条一致**。

        这条用例证明 `104040000` 的 portal 差异来自地图版本，而不是解析错位。
        """
        parsed = parse_wzjs(_load_raw(211040000))
        mine = _to_map_dict(parsed, 211040000, "fixture")
        ref = _offline(211040000)

        self.assertEqual(
            {(f["x1"], f["y1"], f["x2"], f["y2"]) for f in mine["footholds"]},
            {(f["x1"], f["y1"], f["x2"], f["y2"]) for f in ref["footholds"]},
        )
        self.assertEqual(
            {(p["x"], p["y"], p["tm"]) for p in mine["portals"]},
            {(p["x"], p["y"], p["tm"]) for p in ref["portals"]},
        )
        self.assertEqual(
            {(r["x"], r["y1"], r["y2"]) for r in mine["ladderRopes"]},
            {(r["x"], r["y1"], r["y2"]) for r in ref["ladderRopes"]},
        )

    def test_portal_count_matches_children_or_minus_one(self):
        for map_id in (104040000, 211040000):
            parsed = parse_wzjs(_load_raw(map_id))
            n = len(parsed["portals"])
            expected = parsed["roots"]["portal"]["children"]
            self.assertIn(n, (expected, expected - 1), f"{map_id} portal 数不匹配")


class UnitySourceWiringTest(unittest.TestCase):
    """`offline_maps` 里怀旧服来源的路径识别与取源顺序（D-225）。"""

    def test_data_root_recognizes_launcher_layout(self):
        from src.vision.offline_maps import unity_data_root_of

        with tempfile.TemporaryDirectory() as tmp:
            deep = os.path.join(tmp, "mxdclassic", "Maplestory_Classic_Data",
                                "StreamingAssets", "aa", "w")
            os.makedirs(deep)
            self.assertEqual(os.path.abspath(unity_data_root_of(tmp)), os.path.abspath(tmp))
            self.assertEqual(unity_data_root_of(os.path.join(tmp, "nope")), "")

    def test_candidate_roots_priority(self):
        from src.vision.offline_maps import candidate_unity_roots

        roots = candidate_unity_roots({"unity_client_root": "X:/unity"}, extra=["Y:/given"])
        self.assertEqual(roots[0], os.path.abspath("Y:/given"))
        self.assertEqual(roots[1], os.path.abspath("X:/unity"))

    def test_load_map_dict_falls_back_to_offline(self):
        """没有怀旧服根目录时不得报错，照旧吃离线缓存，且 source 前缀正确。

        C-278：离线缓存现在有两条来源——分图 `assets/maps/<id>.json` 优先、
        聚合 `maps_offline.json` 兜底，所以 `source` 允许是 `single:` 或 `offline:`。
        """
        from src.vision.offline_maps import load_map_dict

        payload, src = load_map_dict(211040000, client_roots=(), unity_roots=(),
                                     offline_path=OFFLINE)
        self.assertTrue(src.startswith(("offline:", "single:")), src)
        self.assertEqual(len(payload["footholds"]), 170)

        # 只看聚合文件时（关掉分图目录）必须回到 `offline:`
        payload2, src2 = load_map_dict(211040000, client_roots=(), unity_roots=(),
                                       offline_path=OFFLINE, single_dir=None)
        self.assertTrue(src2.startswith("offline:"), src2)
        self.assertEqual(len(payload2["footholds"]), 170)


if __name__ == "__main__":
    unittest.main()
