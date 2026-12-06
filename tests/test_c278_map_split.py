"""C-278：野外图过滤 + 分图懒加载（`assets/maps/<id>.json`）的回归测试。

覆盖点（对应用户需求 ②）：
1. `is_field_entry`：有 mobs 明细时严格 `mobs>0`；怀旧服只有 `life_count` 时按阈值近似；
   缺 feasible footholds / 小地图一律不算野外图；
2. `field_prefilter`：不载贴图也能排除明显非野外的图；
3. `offline_maps` **分图优先**：`assets/maps/<id>.json` 命中就不读聚合 JSON，
   分图损坏则回退聚合；`offline_map_ids` 取并集；
4. `write_single_entry` 原子写入 + id 校验 + 目录自动创建；
5. `_alias_padded`：补零到 9 位的资源名（`001000000`）要能按 `1000000` 取到。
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
if os.path.join(PROJECT_ROOT, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "tools"))

from src.vision.offline_maps import (  # noqa: E402
    load_map_dict,
    load_offline_entry,
    load_offline_entry_ex,
    offline_map_ids,
    single_map_path,
    write_single_entry,
)
from src.vision.unity_map_reader import _alias_padded  # noqa: E402

import extract_retro_maps as X  # noqa: E402


def _entry(map_id: int, *, fh=3, canvas=True, mobs=(), life_count=0,
           source="retro_unity") -> dict:
    mm = {"canvas": "iVBORw0KGgo=" if canvas else None,
          "canvasWidth": 100 if canvas else 0, "canvasHeight": 80 if canvas else 0,
          "width": 1000, "height": 800}
    return {"id": map_id,
            "name": f"Map_{map_id}",
            "footholds": [{"id": i, "x1": 0, "y1": 0, "x2": 10, "y2": 0,
                           "prev": 0, "next": 0} for i in range(fh)],
            "ladderRopes": [], "portals": [],
            "mobs": [{"id": m} for m in mobs],
            "npcs": [],
            "life_count": life_count,
            "miniMap": mm,
            "_source": source}


class FieldFilterTest(unittest.TestCase):
    def test_requires_footholds(self):
        self.assertFalse(X.is_field_entry(_entry(1, fh=0, mobs=[1])))

    def test_requires_canvas(self):
        self.assertFalse(X.is_field_entry(_entry(1, canvas=False, mobs=[1])))

    def test_mobs_detail_source_is_strict(self):
        self.assertTrue(X.is_field_entry(_entry(1, mobs=[2110200], source="retro_wz")))
        # 能拿到 mobs 明细却是空的 → 不是刷怪图（哪怕 life_count 很大）
        self.assertFalse(X.is_field_entry(_entry(1, mobs=[], life_count=50, source="retro_wz")))

    def test_unity_source_uses_life_count(self):
        e = _entry(1, mobs=[], life_count=3)
        self.assertTrue(X.is_field_entry(e, min_life=1))
        self.assertFalse(X.is_field_entry(e, min_life=5))

    def test_life_count_zero_is_not_field(self):
        self.assertFalse(X.is_field_entry(_entry(1, mobs=[], life_count=0)))

    def test_prefilter_without_canvas(self):
        raw = _entry(1, life_count=2)
        raw["miniMap"] = {"width": 1000, "height": 800}
        self.assertTrue(X.field_prefilter(raw), "只有元数据（无贴图）也应通过预筛")
        self.assertFalse(X.field_prefilter({"footholds": [], "life_count": 9,
                                            "miniMap": {"width": 1000}}))
        self.assertFalse(X.field_prefilter({"footholds": [{}], "life_count": 9,
                                            "miniMap": {}}))

    def test_normalize_keeps_life_count(self):
        raw = {"id": 1, "footholds": [], "ladderRopes": [], "portals": [],
               "mobs": [], "npcs": [], "miniMap": None, "life_count": 7}
        e = X.normalize_map(raw, map_id=1)
        self.assertEqual(e["life_count"], 7)


class SplitCacheTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self._tmp.name, "maps")
        self.agg = os.path.join(self._tmp.name, "maps_offline.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_single_file_wins_over_aggregate(self):
        write_single_entry(100, _entry(100, fh=5), self.dir)
        with open(self.agg, "w", encoding="utf-8") as fh:
            json.dump({"100": _entry(100, fh=99)}, fh)
        entry, src = load_offline_entry_ex(100, self.agg, self.dir)
        self.assertEqual(len(entry["footholds"]), 5, "单图文件优先")
        self.assertTrue(src.startswith("single:"))

    def test_falls_back_to_aggregate(self):
        with open(self.agg, "w", encoding="utf-8") as fh:
            json.dump({"200": _entry(200, fh=4)}, fh)
        entry, src = load_offline_entry_ex(200, self.agg, self.dir)
        self.assertEqual(len(entry["footholds"]), 4)
        self.assertTrue(src.startswith("offline:"))

    def test_corrupt_single_falls_back(self):
        with open(self.agg, "w", encoding="utf-8") as fh:
            json.dump({"300": _entry(300, fh=7)}, fh)
        os.makedirs(self.dir, exist_ok=True)
        with open(single_map_path(300, self.dir), "w", encoding="utf-8") as fh:
            fh.write("{半截")
        entry = load_offline_entry(300, self.agg, self.dir)
        self.assertIsNotNone(entry, "分图损坏要静默回退聚合 JSON")
        self.assertEqual(len(entry["footholds"]), 7)

    def test_single_file_dict_shape_supported(self):
        """导出器也写过 `{"<id>": {...}}` 形态，要兼容。"""
        os.makedirs(self.dir, exist_ok=True)
        with open(single_map_path(400, self.dir), "w", encoding="utf-8") as fh:
            json.dump({"400": _entry(400, fh=6)}, fh)
        entry = load_offline_entry(400, self.agg, self.dir)
        self.assertEqual(len(entry["footholds"]), 6)

    def test_ids_union(self):
        with open(self.agg, "w", encoding="utf-8") as fh:
            json.dump({"500": _entry(500), "_meta": {"count": 1}}, fh)
        write_single_entry(600, _entry(600), self.dir)
        self.assertEqual(offline_map_ids(self.agg, self.dir), [500, 600])

    def test_write_rejects_id_mismatch(self):
        with self.assertRaises(ValueError):
            write_single_entry(700, _entry(701), self.dir)

    def test_write_creates_dir_and_is_readable(self):
        target_dir = os.path.join(self._tmp.name, "deep", "nested")
        res = write_single_entry(800, _entry(800), target_dir)
        self.assertTrue(os.path.isfile(res["path"]))
        self.assertGreater(res["bytes"], 0)
        self.assertTrue(load_offline_entry(800, self.agg, target_dir)["id"] == 800)

    def test_load_map_dict_reports_single_source(self):
        write_single_entry(900, _entry(900), self.dir)
        _d, src = load_map_dict(900, [], offline_path=self.agg, allow_wz=False,
                                allow_unity=False, single_dir=self.dir)
        self.assertTrue(src.startswith("single:"), src)


class PaddedNameTest(unittest.TestCase):
    def test_alias_padded_id(self):
        table = {"001000000": "map", "101000000": "other", "foo": "x"}
        _alias_padded(table)
        self.assertEqual(table["1000000"], "map")
        self.assertNotIn("100000000", table, "无前导零的名字不该被改")
        self.assertEqual(table["foo"], "x")


class MetaFastPathTest(unittest.TestCase):
    """`parse_wzjs_meta` 只读节点表（~1ms），必须与整图解析给出同一个 life 条目数。

    它是 `--field-only` 的唯一廉价判据：没有它，1750 张图每张都要付 1~2s 的整块扫描。
    """

    FIXTURES = os.path.join(PROJECT_ROOT, "tests", "fixtures", "wzjs")

    def _raw(self, map_id: int) -> bytes:
        with open(os.path.join(self.FIXTURES, f"{map_id}.wzjson"), "rb") as fh:
            return fh.read()

    def test_meta_matches_full_parse(self):
        from src.vision.unity_map_reader import parse_wzjs, parse_wzjs_meta
        for mid in (211040000, 104040000):
            raw = self._raw(mid)
            meta = parse_wzjs_meta(raw)
            full = parse_wzjs(raw)
            self.assertEqual(meta["node_count"], full["node_count"])
            self.assertEqual(meta["life_count"], full["life_count"])
            self.assertGreater(meta["life_count"], 0, f"{mid} 野外图应有 life 条目")

    def test_211040000_life_is_35(self):
        from src.vision.unity_map_reader import parse_wzjs_meta
        self.assertEqual(parse_wzjs_meta(self._raw(211040000))["life_count"], 35)

    def test_holloween_object_has_no_life(self):
        from src.vision.unity_map_reader import parse_wzjs_meta
        self.assertEqual(parse_wzjs_meta(self._raw(910340601))["life_count"], 0)

    def test_meta_rejects_non_wzjs(self):
        from src.vision.unity_map_reader import WzjsReadError, parse_wzjs_meta
        with self.assertRaises(WzjsReadError):
            parse_wzjs_meta(b"\x00" * 400)


class DryRunSmokeTest(unittest.TestCase):
    """CLI 参数存在性（不需要真客户端，避免 CI 依赖 D:/MXD）。"""

    def test_flags_declared(self):
        ap = X.build_parser()
        args = ap.parse_args(["--all", "--field-only", "--min-life", "2", "--no-split",
                              "--map-dir", "assets/maps", "--dry-run"])
        self.assertTrue(args.field_only)
        self.assertEqual(args.min_life, 2)
        self.assertFalse(args.split)
        self.assertTrue(args.dry_run)
        # 默认（不给 --split）应为 None，交给 main 按 --all 决定
        self.assertIsNone(ap.parse_args(["--map-id", "1"]).split)


if __name__ == "__main__":
    unittest.main(verbosity=2)
