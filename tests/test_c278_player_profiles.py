"""C-278：多角色目录扫描 / 合并 / 解析 / 持久化 的回归测试。

覆盖点（对应用户需求 ①）：
1. `assets/players/<名>/` **自动发现**：只认带 `player_nametag.png` 的目录；
2. 角色目录里的 `best.onnx` **优先于** `config.player_model_path`，没有才回退；
3. `profile.json` 的 `job` / `player_hat_to_feet` 生效，坏文件不炸扫描；
4. config 手写条目**优先**，目录只补缺省；
5. 网页端切换后**持久化**（相对路径、只补缺、不改用户手写值）；
6. `run_grind` 的预设解析确实**在 DualDetector 之前**（静态断言，防回退）。
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.core.player_profiles import (  # noqa: E402
    profile_names,
    merge_profiles,
    persist_profile,
    resolve_profile,
    sanitize_name,
    scan_player_dirs,
)

RUN_GRIND = os.path.join(PROJECT_ROOT, "tools", "run_grind.py")


def _mk_player(base: str, name: str, *, nametag: bool = True, hat: bool = True,
               model: bool = False, profile=None) -> str:
    folder = os.path.join(base, name)
    os.makedirs(folder, exist_ok=True)
    if nametag:
        with open(os.path.join(folder, "player_nametag.png"), "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\nfake")
    if hat:
        for fn in ("hat_left.png", "hat_right.png"):
            with open(os.path.join(folder, fn), "wb") as fh:
                fh.write(b"\x89PNG\r\n\x1a\nfake")
    if model:
        with open(os.path.join(folder, "best.onnx"), "wb") as fh:
            fh.write(b"\x00fake-onnx")
    if profile is not None:
        with open(os.path.join(folder, "profile.json"), "w", encoding="utf-8") as fh:
            if isinstance(profile, str):
                fh.write(profile)                     # 故意写坏
            else:
                json.dump(profile, fh, ensure_ascii=False)
    return folder


class ScanTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_discovers_only_real_character_dirs(self):
        _mk_player(self.root, "甲", model=True,
                   profile={"job": "archer", "player_hat_to_feet": 41.5})
        _mk_player(self.root, "乙", hat=False)
        _mk_player(self.root, "不是角色", nametag=False)      # 只有帽子 → 不算角色
        os.makedirs(os.path.join(self.root, "_cache"), exist_ok=True)   # 下划线开头 → 跳过

        found = scan_player_dirs(self.root, use_cache=False)
        self.assertEqual(sorted(found), ["乙", "甲"], "只认带铭牌模板的目录")
        self.assertEqual(found["甲"]["job"], "archer")
        self.assertAlmostEqual(found["甲"]["player_hat_to_feet"], 41.5)
        self.assertTrue(found["甲"]["model_abs"].endswith("best.onnx"))
        self.assertIn("hat_left.png", found["乙"]["templates_missing"])
        self.assertEqual(found["甲"]["source"], "dir")
        # 相对路径写进 config 时可移植（不含盘符）
        self.assertTrue(found["甲"]["template_dir"].startswith("assets/players/")
                        or os.path.isabs(found["甲"]["template_dir"]))

    def test_broken_profile_json_does_not_break_scan(self):
        _mk_player(self.root, "坏配置", profile="{不是 json")
        found = scan_player_dirs(self.root, use_cache=False)
        self.assertIn("坏配置", found)
        self.assertTrue(found["坏配置"]["profile_error"], "坏 profile.json 要记错误而不是抛")
        self.assertIsNone(found["坏配置"]["player_hat_to_feet"])

    def test_missing_root_is_empty_not_error(self):
        self.assertEqual(scan_player_dirs(os.path.join(self.root, "nope"), use_cache=False), {})


class MergeTest(unittest.TestCase):
    def test_config_wins_dir_fills_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            _mk_player(tmp, "甲", model=True, profile={"job": "archer",
                                                       "player_hat_to_feet": 41})
            disc = scan_player_dirs(tmp, use_cache=False)
            merged = merge_profiles({"甲": {"job": "ice_lightning"}}, disc)
            self.assertEqual(merged["甲"]["job"], "ice_lightning", "config 手写值优先")
            # hat_to_feet 在 config 里没写 → 由目录补
            self.assertAlmostEqual(merged["甲"]["player_hat_to_feet"], 41.0)
            self.assertTrue(merged["甲"]["template_dir_abs"])
            self.assertEqual(merged["甲"]["source"], "config+dir")

    def test_config_only_entry_kept_even_if_dir_missing(self):
        merged = merge_profiles({"别名": {"template_dir": "assets/players/不存在"}}, {})
        self.assertIn("别名", merged)
        self.assertFalse(merged["别名"]["template_dir_exists"])
        self.assertEqual(merged["别名"]["source"], "config")

    def test_order_config_first_then_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _mk_player(tmp, "乙")
            _mk_player(tmp, "甲")
            disc = scan_player_dirs(tmp, use_cache=False)
            names = list(merge_profiles({"default": {}}, disc))
            self.assertEqual(names, ["default", "乙", "甲"])

    def test_profile_names_union(self):
        names = profile_names({"default": {}}, os.path.join(PROJECT_ROOT, "assets", "players"))
        self.assertIn("default", names)
        self.assertEqual(len(names), len(set(names)), "去重")


class ResolveTest(unittest.TestCase):
    def test_character_model_beats_config_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = _mk_player(tmp, "有模型", model=True,
                                profile={"job": "archer", "player_hat_to_feet": 40})
            cfg = {"player_model_path": "models/_legacy_probe/best.onnx",
                   "player_profiles": {"有模型": {}}}
            r = resolve_profile("有模型", cfg, root=tmp)
            self.assertEqual(os.path.abspath(r["model_path"]),
                             os.path.abspath(os.path.join(folder, "best.onnx")))
            self.assertEqual(r["model_from"], "角色目录")
            self.assertEqual(r["job"], "archer")
            self.assertAlmostEqual(r["player_hat_to_feet"], 40.0)
            self.assertEqual(os.path.abspath(r["template_dir"]), os.path.abspath(folder))
            self.assertFalse(r["template_dir_is_default"])
            self.assertEqual(r["warnings"], [])

    def test_falls_back_to_config_model_when_dir_has_none(self):
        # C-279：config 里的相对路径按 PROJECT_ROOT 展开（可移植性规范），root=tmp 改不了它；
        # 且文件**必须真实存在**才算兜底（旧写法借用了仓库里真实存在的 models/player/best.onnx，
        # 那个目录已删 → 改成显式绝对路径，测试自包含）。
        with tempfile.TemporaryDirectory() as tmp:
            _mk_player(tmp, "无模型")
            cfg_model = os.path.join(tmp, "some_where", "best.onnx")
            os.makedirs(os.path.dirname(cfg_model), exist_ok=True)
            with open(cfg_model, "wb") as fh:
                fh.write(b"x")
            r = resolve_profile("无模型", {"player_model_path": cfg_model}, root=tmp)
            self.assertEqual(os.path.abspath(r["model_path"]), os.path.abspath(cfg_model))
            self.assertEqual(r["model_from"], "config")

    def test_missing_config_model_is_reported_not_silently_used(self):
        # 配置写了但文件不在 → 必须报出来并给空串（不能拿一个不存在的路径去喂 onnxruntime）
        with tempfile.TemporaryDirectory() as tmp:
            _mk_player(tmp, "无模型2")
            r = resolve_profile("无模型2", {"player_model_path": "models/不存在的/best.onnx"}, root=tmp)
            self.assertEqual(r["model_path"], "")
            self.assertTrue(any("player_model_path 不存在" in w for w in r["warnings"]), r["warnings"])

    def test_unknown_name_warns_and_uses_defaults(self):
        r = resolve_profile("查无此人", {"player_profiles": {}}, root=os.path.join(PROJECT_ROOT, "assets", "players"))
        self.assertTrue(any("未找到" in w for w in r["warnings"]))
        self.assertTrue(r["template_dir_is_default"], "落到 assets/templates 兜底")


class PersistTest(unittest.TestCase):
    def test_persist_fills_gaps_and_keeps_manual_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            _mk_player(tmp, "甲", model=True, profile={"job": "archer"})
            cfg = {"player_profiles": {"甲": {"job": "ice_lightning", "player_hat_to_feet": 38}}}
            res = persist_profile(cfg, "甲", root=tmp)
            self.assertTrue(res["found"])
            entry = cfg["player_profiles"]["甲"]
            self.assertEqual(entry["job"], "ice_lightning", "用户手写的职业不被覆盖")
            self.assertAlmostEqual(entry["player_hat_to_feet"], 38)
            self.assertIn("template_dir", entry)
            self.assertTrue(entry.get("model"), "目录里的 best.onnx 要写进 config")
            self.assertEqual(cfg["player_profile"], "甲")

    def test_rel_path_inside_repo_has_no_drive_letter(self):
        """可移植性：仓库内的路径必须写成相对路径（不带盘符）。"""
        from src.core.player_profiles import _rel
        inside = os.path.join(PROJECT_ROOT, "assets", "players", "某个角色")
        rel = _rel(inside)
        self.assertEqual(rel, "assets/players/某个角色")
        self.assertFalse(os.path.isabs(rel))
        self.assertNotIn(":", rel)

    def test_persist_unknown_name_allowed_but_reports_not_found(self):
        cfg = {}
        res = persist_profile(cfg, "别名", root=os.path.join(PROJECT_ROOT, "assets", "players"))
        self.assertFalse(res["found"])
        self.assertEqual(cfg["player_profile"], "别名")

    def test_sanitize_name_strips_path_chars(self):
        self.assertEqual(sanitize_name("a/b\\c:d*e"), "abcde")
        self.assertEqual(sanitize_name("  龙港守法市民  "), "龙港守法市民")


class RunGrindOrderTest(unittest.TestCase):
    """核心回归：`--player-profile` 必须在 `DualDetector` 初始化**之前**解析。

    旧代码把它放在检测器之后，结果模型永远用 `config.player_model_path`
    （换角色只换了模板）。这里用源码行号断言防止再次回退。
    """

    @classmethod
    def setUpClass(cls):
        with open(RUN_GRIND, encoding="utf-8") as fh:
            cls.src = fh.read()

    def _line_of(self, pattern: str) -> int:
        m = re.search(pattern, self.src)
        self.assertIsNotNone(m, f"run_grind.py 里找不到 {pattern}")
        return self.src[:m.start()].count("\n") + 1

    def test_resolve_profile_before_dual_detector(self):
        prof = self._line_of(r"resolve_profile\(")
        dual = self._line_of(r"DualDetector\(")
        self.assertLess(prof, dual,
                        f"角色预设解析（第 {prof} 行）必须在 DualDetector（第 {dual} 行）之前")

    def test_profile_model_overrides_config_model(self):
        self.assertIn('cfg["player_model_path"] = _prof["model_path"]', self.src,
                      "角色目录模型要做为 player_model_path 传给检测器")

    def test_list_profiles_cli_exists(self):
        self.assertIn("--list-profiles", self.src)


class WebSnapshotTest(unittest.TestCase):
    """网页端：`snapshot()` 要把 config 与目录合并后返回给下拉框。"""

    def test_snapshot_contains_dir_profiles(self):
        from web.runtime_engine import RuntimeEngine
        st = RuntimeEngine().snapshot()
        self.assertIsInstance(st.get("player_profiles"), list)
        self.assertIn("default", st["player_profiles"])
        meta = st.get("player_profile_meta") or {}
        self.assertTrue(meta, "player_profile_meta 不能为空")
        for name, m in meta.items():
            self.assertIn("template_dir", m, f"{name} 缺 template_dir")
            self.assertIn("template_dir_exists", m)
        self.assertIn(st["player_profile"], st["player_profiles"],
                      "当前选中的角色必须在候选列表里")


if __name__ == "__main__":
    unittest.main(verbosity=2)
