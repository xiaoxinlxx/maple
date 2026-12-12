"""test_c288_map_picker.py - Web 地图选择器（清单 / 可搜索下拉 / 名称回填）（C-288）

对照 SKILL.md Phase 1（轻量只读，不构造重资源解析器）/ Phase 7（回环 + 动作白名单
+ 前端接管守卫）/ Phase 8（门禁）：

  A. `list_offline_maps()`：分图目录 ∪ 聚合 JSON 去重、中文名/地区名提取、
     占位名过滤、损坏 JSON 容错、has_model 标记、缓存/强制刷新、零重资源
  B. `GET /api/maps`：回环校验（Host/Origin/Sec-Fetch-Site）、JSON 结构、
     不触发 Unity/WZ 解析器、动作白名单未扩大
  C. `RuntimeEngine`：map_list 缓存、snapshot 回填 map_name/map_street、
     set_map 同步、查不到时绝不编造
  D. 前端静态检查：组合框元素、/api/maps 拉取、mapTouched 防覆盖、
     快捷键不抢输入框

全部离线：临时目录合成 JSON，不碰窗口/进程/WZ/Unity。
"""
from __future__ import annotations

import base64
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from src.vision import offline_maps as OM              # noqa: E402
import runtime_engine as RE                            # noqa: E402
import server as S                                     # noqa: E402

FIELD_KEYS = {"id", "name", "street", "street_src", "has_model"}


def _write(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False)


class _TmpMaps:
    """临时地图资产：`maps/<id>.json` + `maps_offline.json` + `map_name_index.json`。"""

    def __init__(self) -> None:
        self.dir = tempfile.mkdtemp(prefix="c288_maps_")
        self.maps = os.path.join(self.dir, "maps")
        self.offline = os.path.join(self.dir, "maps_offline.json")
        self.index = os.path.join(self.dir, "map_name_index.json")
        os.makedirs(self.maps, exist_ok=True)

    def add_single(self, map_id: int, name: str, street: str = "UNITY",
                   canvas: str = "") -> str:
        path = os.path.join(self.maps, f"{map_id}.json")
        payload = {"id": int(map_id), "name": name, "streetName": street,
                   "footholds": [{"id": 1, "x1": 0, "y1": 0, "x2": 10, "y2": 0}],
                   "miniMap": {"canvas": canvas, "width": 100, "height": 80}}
        _write(path, payload)
        return path

    def add_index(self, mapping) -> None:
        _write(self.index, mapping)

    def add_aggregate(self, mapping) -> None:
        _write(self.offline, mapping)

    def cleanup(self) -> None:
        for base, _dirs, files in os.walk(self.dir, topdown=False):
            for fn in files:
                try:
                    os.remove(os.path.join(base, fn))
                except OSError:
                    pass
            try:
                os.rmdir(base)
            except OSError:
                pass


class ListOfflineMapsTest(unittest.TestCase):
    """A. 轻量清单：去重 / 取名 / 容错 / 缓存 / 零重资源。"""

    def setUp(self) -> None:
        self.t = _TmpMaps()
        self.t.add_single(211040000, "Map_211040000")          # 占位名 → 用名表
        self.t.add_single(1000001, "彩虹村武器店", street="彩虹村")
        self.t.add_single(777777777, "神秘地图")                # 名表没有 → 用文件里的名字
        self.t.add_single(1000000, "彩虹村")                    # 城镇（自身即地区）
        # 损坏 JSON：只有文件名可用
        with open(os.path.join(self.t.maps, "888888888.json"), "w",
                  encoding="utf-8") as fp:
            fp.write('{"id": 888888888, "name": "半截')
        # 聚合 JSON：与分图重复的 211040000 + 只存在于聚合的 104040000
        self.t.add_aggregate({
            "_meta": {"count": 2},
            "211040000": {"id": 211040000, "name": "Map_211040000",
                          "streetName": "UNITY"},
            "104040000": {"id": 104040000, "name": "射手训练场Ⅰ",
                          "streetName": "明珠港"},
        })
        self.t.add_index({
            "结冰的平原Ⅱ": 211040000, "冰峰雪域": 211000000,
            "彩虹村": 1000000, "彩虹村武器店": 1000001,
            "射手训练场Ⅰ": 104040000, "明珠港": 104000000,
        })

    def tearDown(self) -> None:
        self.t.cleanup()

    def _list(self, **kw):
        return OM.list_offline_maps(self.t.offline, self.t.maps, self.t.index,
                                    refresh=True, **kw)

    def test_dedupe_and_fields(self):
        got = self._list()
        ids = [m["id"] for m in got]
        self.assertEqual(len(ids), len(set(ids)), "分图与聚合必须去重")
        self.assertIn("211040000", ids)
        self.assertIn("104040000", ids)
        self.assertIn("888888888", ids, "损坏 JSON 也要按文件名占位（不吞图）")
        for item in got:
            self.assertEqual(set(item), FIELD_KEYS, f"字段集合不对：{item}")

    def test_name_index_wins_over_placeholder(self):
        item = [m for m in self._list() if m["id"] == "211040000"][0]
        self.assertEqual(item["name"], "结冰的平原Ⅱ")
        self.assertEqual(item["street"], "冰峰雪域")
        self.assertEqual(item["street_src"], "town", "前缀推的地区必须标为推定")

    def test_real_street_name_kept(self):
        # 聚合 JSON 里真给了 streetName → 用真值，不标推定（比前缀启发式可信）
        item = [m for m in self._list() if m["id"] == "104040000"][0]
        self.assertEqual(item["street"], "明珠港")
        self.assertEqual(item["street_src"], "street", "导出器真给了 streetName 就不用推定")

    def test_file_name_when_index_missing(self):
        item = [m for m in self._list() if m["id"] == "777777777"][0]
        self.assertEqual(item["name"], "神秘地图", "名表没有时用单图 JSON 的 name")

    def test_placeholder_name_not_fabricated(self):
        # 名表查不到、文件里又是 Map_<id> 占位 → 名字必须为空，不冒充
        self.t.add_single(999000111, "Map_999000111")
        self.t.add_index({})
        item = [m for m in self._list() if m["id"] == "999000111"][0]
        self.assertEqual(item["name"], "")

    def test_has_model_flag_and_sort_first(self):
        got = self._list(model_ids=["104040000"])
        flagged = [m for m in got if m["has_model"]]
        self.assertEqual([m["id"] for m in flagged], ["104040000"])
        self.assertEqual(got[0]["id"], "104040000", "有模型的图排最前")

    def test_no_canvas_decode(self):
        with mock.patch.object(base64, "b64decode",
                               side_effect=AssertionError("不应解码 canvas")):
            got = self._list()
        self.assertTrue(got)
        for item in got:
            self.assertNotIn("canvas", item)

    def test_no_unity_reader(self):
        with mock.patch.object(OM, "_make_unity_reader",
                               side_effect=AssertionError("不应构造 UnityMapReader")):
            got = self._list()
        self.assertTrue(got)

    def test_cache_and_refresh(self):
        first = self._list()
        with mock.patch.object(OM, "_peek_map_meta",
                               side_effect=AssertionError("命中缓存不应重读文件")):
            second = OM.list_offline_maps(self.t.offline, self.t.maps, self.t.index,
                                          refresh=False, ttl=120)
        self.assertEqual(first, second, "命中缓存时结果必须与首次一致")
        # refresh=True 允许重扫（会重读名表查不到的图的元数据），结果必须一致
        self.assertEqual(self._list(), first)

    def test_map_meta_uncached_id_from_index(self):
        # 211000000 不在任何缓存里，但名表有 → 可以显示中文名（不编造）
        meta = OM.map_meta(211000000, self.t.offline, self.t.maps, self.t.index)
        self.assertEqual(meta["id"], "211000000")
        self.assertEqual(meta["name"], "冰峰雪域")
        self.assertEqual(meta["street"], "")

    def test_map_meta_unknown_returns_empty(self):
        self.assertEqual(OM.map_meta(123123123, self.t.offline, self.t.maps,
                                     self.t.index), {})
        self.assertEqual(OM.map_meta("not-a-number"), {})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port: int, path: str, headers=None, timeout: float = 20.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class ApiMapsTest(unittest.TestCase):
    """B. GET /api/maps：安全校验 + 结构 + 不触发重资源。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _free_port()
        cls.eng = RE.RuntimeEngine({"web_hotkey_enabled": False,
                                    "last_map_id": "211040000",
                                    "monster_models": {"211040000": "models/x/best.onnx"}})
        cls.httpd = S.make_server("127.0.0.1", cls.port, cls.eng)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        time.sleep(0.3)
        cls.host = f"127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_returns_map_list(self):
        st, body = _get(self.port, "/api/maps", {"Host": self.host})
        self.assertEqual(st, 200)
        data = json.loads(body)
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["count"], 1)
        self.assertEqual(data["count"], len(data["maps"]))
        item = data["maps"][0]
        self.assertEqual(set(item), FIELD_KEYS)
        self.assertTrue(str(item["id"]).isdigit())
        # 有模型的图（config.monster_models）必须被标出来
        self.assertIn("211040000", [m["id"] for m in data["maps"] if m["has_model"]])

    def test_refresh_flag(self):
        _get(self.port, "/api/maps", {"Host": self.host})
        st, body = _get(self.port, "/api/maps?refresh=1", {"Host": self.host})
        self.assertEqual(st, 200)
        self.assertFalse(json.loads(body)["cached"], "refresh=1 必须重建")

    def test_rejects_bad_host_and_cross_site(self):
        st, _b = _get(self.port, "/api/maps", {"Host": "evil.com"})
        self.assertEqual(st, 403)
        st, _b = _get(self.port, "/api/maps",
                      {"Host": self.host, "Origin": "https://evil.com"})
        self.assertEqual(st, 403)
        st, _b = _get(self.port, "/api/maps",
                      {"Host": self.host, "Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 403)

    def test_no_heavy_reader(self):
        eng = RE.RuntimeEngine({"web_hotkey_enabled": False})
        with mock.patch.object(OM, "_make_unity_reader",
                               side_effect=AssertionError("不应构造 UnityMapReader")):
            out = eng.map_list(refresh=True)
        self.assertTrue(out["ok"])
        self.assertGreater(out["count"], 0)

    def test_action_allowlist_unchanged(self):
        # 只读接口不进命令白名单；白名单本身不许扩大
        self.assertEqual(S.ALLOWED_ACTIONS, {
            "start", "stop", "update_params", "select_patrol", "set_skill",
            "key_test", "set_override", "set_map", "pause", "resume",
            "toggle_pause", "list_windows"})
        self.assertFalse(S.action_ok("maps"))
        ok, _ = S.params_ok({"seconds": float("nan")})
        self.assertFalse(ok, "NaN 校验保持不变")


class EngineMapStateTest(unittest.TestCase):
    """C. 引擎：清单缓存 / snapshot 回填 / set_map 同步 / 不编造。"""

    FAKE = [
        {"id": "211040000", "name": "结冰的平原Ⅱ", "street": "冰峰雪域",
         "street_src": "town", "has_model": True},
        {"id": "104040000", "name": "射手训练场Ⅰ", "street": "明珠港",
         "street_src": "town", "has_model": False},
    ]

    def setUp(self) -> None:
        # C-291：`set_map` 现在会把所选图写回 `config.json: last_map_id`，
        # 单测必须换成临时配置，绝不碰仓库里的真 config。
        self._cfg_dir = tempfile.mkdtemp(prefix="c288_cfg_")
        self._cfg_path = os.path.join(self._cfg_dir, "config.json")
        with open(self._cfg_path, "w", encoding="utf-8") as fp:
            json.dump({"last_map_id": "211040000"}, fp)
        self._p_load = mock.patch.object(RE, "load_config", self._load_cfg)
        self._p_save = mock.patch.object(RE, "save_config", self._save_cfg)
        self._p_load.start()
        self._p_save.start()
        # C-327：**必须屏蔽真实遥测合并**。`snapshot()` 会读 `logs/live_telemetry.json`
        # 覆盖 `map_id/map_name`，仓库里只要有一份实机跑出来的遥测，这两个用例就会
        # 变成"看心情红"（实测被 18:29 那轮实跑的 map_id=211040000 污染）。
        self._p_tm = mock.patch.object(RE.RuntimeEngine, "_merge_telemetry",
                                       lambda self, st: None)
        self._p_tm.start()
        self.eng = RE.RuntimeEngine({"web_hotkey_enabled": False,
                                     "last_map_id": "211040000",
                                     "monster_models": {"211040000": "x"}})

    def tearDown(self) -> None:
        self._p_load.stop()
        self._p_save.stop()
        self._p_tm.stop()

    def _load_cfg(self):
        with open(self._cfg_path, encoding="utf-8") as fp:
            return json.load(fp)

    def _save_cfg(self, cfg):
        with open(self._cfg_path, "w", encoding="utf-8") as fp:
            json.dump(cfg, fp)

    def test_map_list_cached_and_refresh(self):
        with mock.patch.object(OM, "list_offline_maps",
                               return_value=list(self.FAKE)) as fn:
            first = self.eng.map_list()
            second = self.eng.map_list()
            self.assertEqual(fn.call_count, 1, "30s 内必须走缓存")
            third = self.eng.map_list(refresh=True)
            self.assertEqual(fn.call_count, 2)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertFalse(third["cached"])
        self.assertEqual(second["count"], 2)

    def test_snapshot_backfills_name(self):
        with mock.patch.object(OM, "list_offline_maps", return_value=list(self.FAKE)), \
                mock.patch.object(OM, "map_meta",
                                  side_effect=lambda mid, *a, **kw: next(
                                      (dict(m) for m in self.FAKE if m["id"] == str(mid)), {})):
            st = self.eng.snapshot()
        self.assertEqual(st["map_id"], "211040000")
        self.assertEqual(st["map_name"], "结冰的平原Ⅱ")
        self.assertEqual(st["map_street"], "冰峰雪域")

    def test_set_map_updates_name(self):
        with mock.patch.object(OM, "map_meta",
                               side_effect=lambda mid, *a, **kw: next(
                                   (dict(m) for m in self.FAKE if m["id"] == str(mid)), {})):
            res = self.eng.command("set_map", {"map_id": "104040000"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["map_name"], "射手训练场Ⅰ")
        self.assertEqual(self.eng.state["map_id"], "104040000")
        self.assertEqual(self.eng.state["map_street"], "明珠港")

    def test_unknown_map_not_fabricated(self):
        # C-327：清掉真实 config.json 里的 last_map_id，避免"上一个图"污染本用例
        self.eng.cfg["last_map_id"] = ""
        with mock.patch.object(OM, "list_offline_maps", return_value=[]), \
                mock.patch.object(OM, "map_meta", return_value={}):
            res = self.eng.command("set_map", {"map_id": "999999999"})
            st = self.eng.snapshot()
        self.assertEqual(res["map_id"], "999999999")
        self.assertEqual(res["map_name"], "", "查不到就空，绝不编造")
        self.assertEqual(st["map_name"], "")
        self.assertEqual(st["map_id"], "999999999")

    def test_switch_map_drops_stale_name(self):
        # 先认识 A，再切到 B（B 无名） → 旧名字必须作废，不能挂在 B 上
        self.eng.cfg["last_map_id"] = ""      # C-327：隔离真实 config 的 last_map_id
        with mock.patch.object(OM, "map_meta",
                               side_effect=lambda mid, *a, **kw: next(
                                   (dict(m) for m in self.FAKE if m["id"] == str(mid)), {})):
            self.eng.command("set_map", {"map_id": "211040000"})
            self.assertEqual(self.eng.state["map_name"], "结冰的平原Ⅱ")
            self.eng.command("set_map", {"map_id": "555555555"})
            st = self.eng.snapshot()
        self.assertEqual(st["map_name"], "")
        self.assertEqual(self.eng.state["map_name"], "")


class FrontendStaticTest(unittest.TestCase):
    """D. 前端：组合框 / 拉取 / 防覆盖 / 快捷键不抢输入。"""

    @classmethod
    def setUpClass(cls) -> None:
        static = os.path.join(ROOT, "web", "static")

        def _read(name: str) -> str:
            with open(os.path.join(static, name), encoding="utf-8") as fp:
                return fp.read()

        cls.html = _read("index.html")
        cls.js = _read("app.js")
        cls.css = _read("styles.css")

    def test_combo_markup(self):
        for kw in ('id="inMap"', 'id="inMapList"', 'id="inMapName"',
                   'id="topoMap"', 'id="topoMapList"', 'id="topoMapName"'):
            self.assertIn(kw, self.html, kw)

    def test_fetch_map_list_with_guard(self):
        self.assertIn("/api/maps", self.js)
        self.assertIn("loadMapList", self.js)
        self.assertIn("life !== APP.life", self.js, "await 后必须查生命周期")

    def test_map_touched_guard(self):
        self.assertIn("mapTouched", self.js)
        self.assertIn("APP.mapTouched || document.activeElement === el", self.js,
                      "聚焦/刚改过时 pullState 不许覆盖输入")

    def test_standard_map_id_written_back(self):
        self.assertIn("function mapIdFromInput", self.js)
        # 纯数字原样保留（允许未缓存的新图），名字要解析成 id
        self.assertIn("/^\\d+$/", self.js)
        self.assertIn("map_id: pickMap", self.js, "btnStart 必须传解析后的 map_id")

    def test_keyboard_not_stolen(self):
        self.assertIn("tag === 'INPUT'", self.js)
        self.assertIn("tag === 'SELECT'", self.js)

    def test_css_combo_panel(self):
        self.assertIn(".combo-list", self.css)
        self.assertIn(".combo-item", self.css)

    def test_street_heuristic_labelled(self):
        self.assertIn("·推定", self.js, "推定的地区名必须在 UI 上标明，不能当事实")

    # ---------------- C-295：地图记忆被 HTML 默认值 / 拓扑载入污染 ----------------

    def test_topo_map_input_has_no_hardcoded_value(self):
        """`#topoMap` 不许写死编号（C-295）。

        写死 `value="211040000"` 时：首帧 `syncMapInputs` 看到 `cur` 非空、
        且 `cur !== prevMapId`（首帧 prevMapId 为空）、`cur !== id`（后端是记忆图），
        命中"拓扑页允许用户载入别的图"的保护 → `return`，于是拓扑页永远载入
        结冰的平原Ⅱ，记忆值一次都填不进来。
        """
        m = re.search(r'<input[^>]*id="topoMap"[^>]*>', self.html)
        self.assertIsNotNone(m, "找不到 #topoMap")
        tag = m.group(0)
        self.assertNotIn("value=", tag,
                         "#topoMap 不许写死 value；地图只能由记忆值/后端快照填")

    def test_topo_load_does_not_write_running_map_memory(self):
        """「载入地图」只切拓扑视图，不许写运行图记忆（C-295）。

        共用 `maple_last_map_id` 会让"在拓扑页看了一眼别的图"变成
        "下次启动的图"，再叠加 `maybeRestoreMapMemory` 的 localStorage 优先，
        就会把后端 `config.last_map_id` 顶掉 —— 用户看到的就是"记忆又失效"。
        """
        start = self.js.index("$('#btnTopoLoad')")
        block = self.js[start:start + 700]
        self.assertNotIn("if (_tid) rememberMapId", block,
                         "载入拓扑图 ≠ 选运行图；写进去会让下次启动跟着变")

    def test_first_frame_aligns_inputs_when_backend_matches(self):
        """后端已是记忆值时也要对齐输入框（C-295）。

        旧实现 `if (id === backId) return;` 直接跳过，输入框里残留的 HTML 默认值
        没人纠正 —— 这正是"后端明明是魔法密林、页面却显示结冰的平原Ⅱ"的成因。
        """
        self.assertIn("if (id === backId) {", self.js)
        seg = self.js[self.js.index("if (id === backId) {"):]
        seg = seg[:seg.index("}") + 1]
        self.assertIn("restoreRememberedMap(true)", seg,
                      "首帧必须把记忆值强写进两个输入框")

    def test_backend_real_value_beats_stale_memory(self):
        """后端非兜底值时，浏览器旧记忆必须被纠正（C-295）。

        旧代码「载入即记忆」把"在拓扑页看了一眼的图"写进了 `maple_last_map_id`，
        这些存量污染只能靠首帧自愈：后端 `config.last_map_id` 是用户明确设过的
        真值，比浏览器里的历史值权威。
        """
        seg = self.js[self.js.index("function maybeRestoreMapMemory"):]
        seg = seg[:seg.index("\n}") + 2]
        self.assertIn("backId !== MAP_FALLBACK_ID", seg)
        self.assertIn("rememberMapId(backId)", seg, "纠正记忆，别只改显示")

    def test_fallback_map_id_matches_backend(self):
        """`MAP_FALLBACK_ID` 必须与 runtime_engine 的兜底值一致（C-295）。

        前端靠它区分"后端是用户设过的真值"与"后端只是兜底默认"；
        两边不同步会让 C-292 的场景（默认值 vs 浏览器记忆）判错。
        """
        m = re.search(r"const MAP_FALLBACK_ID = '(\d+)';", self.js)
        self.assertIsNotNone(m, "找不到 MAP_FALLBACK_ID")
        with open(os.path.join(ROOT, "web", "runtime_engine.py"), encoding="utf-8") as fp:
            py = fp.read()
        m2 = re.search(r'get\("last_map_id"\) or "(\d+)"', py)
        self.assertIsNotNone(m2, "找不到后端兜底值")
        self.assertEqual(m.group(1), m2.group(1),
                         "前端 MAP_FALLBACK_ID 与后端兜底值必须一致")


if __name__ == "__main__":
    unittest.main(verbosity=2)
