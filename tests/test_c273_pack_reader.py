"""C-273：打包 wz 客户端读取器（PackMapReader / CombinedMapReader）。

打包客户端（`D:\\MXD\\mxd`：V229.3）没有散装 `.img`，`WzMapReader` 读不到；
这里覆盖三件事：
1. 字符串密钥探测（BMS 才解得出 9 位 img 名）；
2. 小地图 1×1 占位 canvas 的外链解析（必须拿到 >1×1 的真实尺寸）；
3. `CombinedMapReader` 的取舍：散装 img 存在时优先用它。

客户端不在本机时整组跳过（CI/游戏机上不该红）。
"""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.vision.offline_maps import map_root_of  # noqa: E402
from src.vision.wz_pack_reader import (  # noqa: E402
    CombinedMapReader,
    PackMapReader,
    REGION_ORDER,
)

PACK_CANDIDATES = (
    r"D:\MXD",
    r"D:\MXD\mxd",
)
LOOSE_CANDIDATES = (
    r"C:\Users\admin\Desktop\TLZ\BeiDou_Shapes_v4_Release\BeiDou-Client",
)


def _first_pack_map_root() -> str:
    for root in PACK_CANDIDATES:
        map_root = map_root_of(root)
        if map_root and os.path.isdir(os.path.join(map_root, "Map", "Map2")):
            return map_root
    return ""


def _first_loose_map_root() -> str:
    for root in LOOSE_CANDIDATES:
        map_root = map_root_of(root)
        if map_root and os.path.isdir(os.path.join(map_root, "Map", "Map2")):
            return map_root
    return ""


PACK_ROOT = _first_pack_map_root()
LOOSE_ROOT = _first_loose_map_root()


@unittest.skipUnless(PACK_ROOT, f"未找到打包客户端（候选 {PACK_CANDIDATES}）")
class TestPackMapReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = PackMapReader(PACK_ROOT, parser_root=os.path.join(ROOT, "wz_python_tool"))

    def test_region_probe_picks_a_known_region(self):
        region = self.reader._resolve_region(self.reader.pack_dir(211040000))
        self.assertIn(region, REGION_ORDER)

    def test_has_map_and_path(self):
        self.assertTrue(self.reader.has_map(211040000))
        path = self.reader.map_path(211040000)
        self.assertTrue(path.endswith("211040000.img"))
        self.assertIn(os.sep + "Map2", path)

    def test_load_map_structure(self):
        d = self.reader.load_map(211040000)
        self.assertEqual(d["id"], 211040000)
        self.assertGreater(len(d["footholds"]), 50)
        self.assertGreater(len(d["ladderRopes"]), 0)
        self.assertGreater(len(d["portals"]), 0)
        self.assertEqual(d["_source"], "wz_pack")

    def test_minimap_canvas_resolved_from_outlink(self):
        mm = self.reader.load_map(211040000)["miniMap"]
        # 占位节点是 1×1；解析失败就会停在 1×1
        self.assertGreater(int(mm.get("canvasWidth") or 0), 1)
        self.assertGreater(int(mm.get("canvasHeight") or 0), 1)
        self.assertTrue(mm.get("canvas"), "miniMap.canvas 应是 base64 PNG")

    def test_list_map_ids_includes_target(self):
        ids = set(self.reader.list_map_ids())
        self.assertIn(211040000, ids)
        self.assertGreater(len(ids), 100)


class TestCombinedMapReader(unittest.TestCase):
    def test_prefers_loose_img_when_present(self):
        """散装 img 与打包同时可能存在：优先散装（免开包、无密钥问题）。"""
        if not (PACK_ROOT and LOOSE_ROOT):
            self.skipTest("需要同时具备散装与打包两份客户端")
        combined = CombinedMapReader(LOOSE_ROOT, parser_root=os.path.join(ROOT, "wz_python_tool"))
        path = combined.map_path(211040000)
        self.assertTrue(os.path.isfile(path), path)
        self.assertTrue(path.lower().endswith(".img"))

    @unittest.skipUnless(PACK_ROOT, "未找到打包客户端")
    def test_falls_back_to_pack(self):
        combined = CombinedMapReader(PACK_ROOT, parser_root=os.path.join(ROOT, "wz_python_tool"))
        d = combined.load_map(211040000)
        self.assertEqual(d["_source"], "wz_pack")


if __name__ == "__main__":
    unittest.main(verbosity=2)
