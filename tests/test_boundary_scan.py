"""双机架构边界门禁：把 `tools/scan_boundaries.py` 接进 unittest。

SKILL.md Step 8 要求交付前有一条「静态隔离扫描」确认生产包没有
内存读取 / 本地合成输入 / 本地抓屏 / SHM 违规，这里用子进程跑同一份扫描器，
保证 `python -m unittest discover -s tests` 就能守住这条红线。
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCANNER = os.path.join(ROOT, "tools", "scan_boundaries.py")


class BoundaryScanTest(unittest.TestCase):
    def test_static_boundary_scan_passes(self):
        self.assertTrue(os.path.isfile(SCANNER), f"缺少扫描器：{SCANNER}")
        # C-329：**强制 UTF-8 解码**。Windows 默认按 cp936 解码子进程输出，
        # 而扫描器自身（以及 `PYTHONIOENCODING=utf-8` 的调用环境）输出的是 UTF-8，
        # 会炸 UnicodeDecodeError → output 变空 → 这条门禁"看心情红"。
        proc = subprocess.run(
            [sys.executable, SCANNER],
            cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        self.assertEqual(
            proc.returncode, 0,
            "双机边界扫描未通过：\n" + output[-4000:],
        )
        self.assertIn("结论：全部通过", output)


if __name__ == "__main__":
    unittest.main()
