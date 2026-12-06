"""C-279 / D-228：人物模型只认角色目录（`models/player/` 已删除）的防回退测试。

背景：`models/player/best.onnx`（旧 8maps 训练产物）对本端实机帧零检出，已按用户要求删除；
人物 YOLO 今后只从 `assets/players/<角色名>/best.onnx` 加载。本文件锁三件事：

1. `config.player_model_path` 留空（或非空但文件必须真实存在），不再指向已删除目录；
2. `resolve_profile` 在 config 留空时仍能给出角色目录里的模型，来源标「角色目录」；
3. 运行时/自检脚本源码里不再出现 `models/player` 的兜底路径（防止有人手改回去）。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core.player_profiles import resolve_profile  # noqa: E402


def load_cfg() -> dict:
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
        return json.load(fh)


class DeletedLegacyModelTest(unittest.TestCase):
    """旧模型目录必须真的没了，配置不许再指它。"""

    def test_legacy_dir_is_gone(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "models", "player")),
                         "models/player/ 应已删除（C-279）；如要保留请改名到 _archive/ 并改写本测试")

    def test_config_model_path_is_blank_or_real(self):
        path = str(load_cfg().get("player_model_path") or "").strip()
        if not path:
            return                      # 留空 = 只用角色目录模型，合法
        self.assertFalse(path.replace("\\", "/").startswith("models/player"),
                         f"config.player_model_path 仍指向已删除目录：{path}")
        self.assertTrue(os.path.isfile(path if os.path.isabs(path) else os.path.join(ROOT, path)),
                        f"config.player_model_path 指向不存在的文件：{path}")


class ResolveWithoutConfigModelTest(unittest.TestCase):
    """config 留空时，模型仍要从角色目录来。"""

    def test_dir_model_wins_with_empty_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "角色甲")
            os.makedirs(folder)
            for f in ("player_nametag.png", "best.onnx"):
                with open(os.path.join(folder, f), "wb") as fh:
                    fh.write(b"x")
            r = resolve_profile("角色甲", {"player_model_path": ""}, root=tmp)
            self.assertEqual(os.path.abspath(r["model_path"]),
                             os.path.abspath(os.path.join(folder, "best.onnx")))
            self.assertEqual(r["model_from"], "角色目录")
            self.assertEqual(r["warnings"], [])

    def test_no_model_anywhere_is_not_an_error(self):
        """角色目录没模型 + config 留空 → 明确给空，而不是偷偷回退到别处。"""
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "角色乙")
            os.makedirs(folder)
            with open(os.path.join(folder, "player_nametag.png"), "wb") as fh:
                fh.write(b"x")
            r = resolve_profile("角色乙", {"player_model_path": ""}, root=tmp)
            self.assertEqual(r["model_path"], "")
            self.assertEqual(r["model_from"], "")

    def test_current_profile_resolves_to_character_dir(self):
        """真配置：当前角色必须解析到 assets/players/<名>/best.onnx（若该目录确有模型）。"""
        cfg = load_cfg()
        name = str(cfg.get("player_profile") or "default")
        r = resolve_profile(name, cfg)
        if r["model_path"]:
            self.assertIn(os.path.join("assets", "players"), os.path.abspath(r["model_path"]) + os.sep,
                          f"当前角色模型应来自 assets/players/，实际 {r['model_path']}")
            self.assertEqual(r["model_from"], "角色目录")


class NoHardcodedLegacyFallbackTest(unittest.TestCase):
    """源码里不许再有 `models/player/best.onnx` 兜底（注释里说明历史仍可提到目录名）。"""

    FILES = ("tools/verify_player_stack.py", "tools/run_grind.py",
             "src/vision/yolo_detector.py", "web/runtime_engine.py")
    BANNED = ("models/player/best.onnx", 'os.path.join("models", "player")',
              "os.path.join('models', 'player')")

    def test_no_legacy_path_in_runtime_sources(self):
        for rel in self.FILES:
            path = os.path.join(ROOT, rel)
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            for bad in self.BANNED:
                self.assertNotIn(bad, src,
                                 f"{rel} 里还有旧模型兜底 {bad}（C-279 已删该目录）")

    def test_verify_script_uses_resolve_profile(self):
        with open(os.path.join(ROOT, "tools", "verify_player_stack.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("resolve_profile(", src,
                      "自检脚本必须走与 run_grind 相同的解析链，不能自己拼 config.player_model_path")
        self.assertIn('prof_r["model_path"]', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
