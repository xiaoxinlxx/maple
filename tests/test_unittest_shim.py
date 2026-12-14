"""test_unittest_shim.py - 把 `tools/` 与 `tests/` 下的脚本式单测接入 unittest 发现

项目的单测是"脚本 + `__main__` + 退出码"风格（`PASS/FAIL` 计数、`sys.exit`），
`python -m unittest discover -s tests` 默认只会找 `TestCase`，会一个都发现不到。
这里给每个脚本生成一个 `TestCase`，断言它的退出码为 0 —— 这样：

    python -m unittest discover -s tests -v

就能把**全部 18 套**离线单测跑一遍，且失败时能定位到具体套件。
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

# (显示名, 脚本相对路径)
SUITES = [
    ("tests/test_c341_obj_binding_merge", "tests/test_c341_obj_binding_merge.py"),
    ("tests/test_c357_wecom_notify", "tests/test_c357_wecom_notify.py"),
    ("tests/test_c356_monster_models_wiring", "tests/test_c356_monster_models_wiring.py"),
    ("tests/test_c354_recover_direction", "tests/test_c354_recover_direction.py"),
    ("tests/test_c351_head_roi", "tests/test_c351_head_roi.py"),
    ("tests/test_c340_rope_index_tiers", "tests/test_c340_rope_index_tiers.py"),
    ("tests/test_c339_masked_rope_templates", "tests/test_c339_masked_rope_templates.py"),
    ("tests/test_c337_rope_sensor_anchor", "tests/test_c337_rope_sensor_anchor.py"),
    ("tests/test_c335_death_detect", "tests/test_c335_death_detect.py"),
    ("tests/test_c334_fingerprint", "tests/test_c334_fingerprint.py"),
    ("tests/test_c333_map_switch_stay", "tests/test_c333_map_switch_stay.py"),
    ("tests/test_c332_climb_first_jump", "tests/test_c332_climb_first_jump.py"),
    ("tests/test_c331_micro_timing", "tests/test_c331_micro_timing.py"),
    ("tests/test_c330_fence_fall", "tests/test_c330_fence_fall.py"),
    ("tests/test_c329_key_timing", "tests/test_c329_key_timing.py"),
    ("tests/test_c327_offset_drift", "tests/test_c327_offset_drift.py"),
    ("tests/test_c326_plan_recover", "tests/test_c326_plan_recover.py"),
    ("tests/test_c325_anchor_patrol", "tests/test_c325_anchor_patrol.py"),
    ("tests/test_c269_startup_quickexit", "tests/test_c269_startup_quickexit.py"),
    ("tests/test_c268_global_f9_window_fix", "tests/test_c268_global_f9_window_fix.py"),
    ("tests/test_c267_dedupe_keys", "tests/test_c267_dedupe_keys.py"),
    ("tests/test_c266_window_player_input", "tests/test_c266_window_player_input.py"),
    ("tests/test_c265_teleport_keys", "tests/test_c265_teleport_keys.py"),
    ("tests/test_c264_hotkeys_sync", "tests/test_c264_hotkeys_sync.py"),
    ("tests/test_c263_config_parity", "tests/test_c263_config_parity.py"),
    ("tests/test_c262_skill_boxes", "tests/test_c262_skill_boxes.py"),
    ("tests/test_c261_job_duration", "tests/test_c261_job_duration.py"),
    ("tests/test_c260_skills_hotkeys", "tests/test_c260_skills_hotkeys.py"),
    ("tests/test_c259_compute_device", "tests/test_c259_compute_device.py"),
    ("tests/test_c258_topo_pause", "tests/test_c258_topo_pause.py"),
    ("tests/test_c257_scan_closed_loop", "tests/test_c257_scan_closed_loop.py"),
    ("tests/test_c256_climb_fixes", "tests/test_c256_climb_fixes.py"),
    ("tests/test_c255_web_control_plane", "tests/test_c255_web_control_plane.py"),
    ("tests/test_c253_apple_web", "tests/test_c253_apple_web.py"),
    ("tests/test_c252_recover_nofight", "tests/test_c252_recover_nofight.py"),
    ("tests/test_c251_parabola_climb", "tests/test_c251_parabola_climb.py"),
    ("tests/test_c250_attack_fence", "tests/test_c250_attack_fence.py"),
    ("tests/test_c249_fence_clear", "tests/test_c249_fence_clear.py"),
    ("tests/test_c248_extract_maps", "tests/test_c248_extract_maps.py"),
    ("tests/test_c247_ui_theme", "tests/test_c247_ui_theme.py"),
    ("tests/test_c246_fence_bounds", "tests/test_c246_fence_bounds.py"),
    ("tests/test_c245_fence_route", "tests/test_c245_fence_route.py"),
    ("tests/test_c244_attack_lock", "tests/test_c244_attack_lock.py"),
    ("tests/test_c243_recover_clear", "tests/test_c243_recover_clear.py"),
    ("tests/test_c241_grind_ui", "tests/test_c241_grind_ui.py"),
    ("tests/test_c240_attack_hold", "tests/test_c240_attack_hold.py"),
    ("tests/test_c238_debug_overlay", "tests/test_c238_debug_overlay.py"),
    ("tests/test_c237_attack_box", "tests/test_c237_attack_box.py"),
    ("tests/test_c236_fixes", "tests/test_c236_fixes.py"),
    ("tests/test_c235_fixes", "tests/test_c235_fixes.py"),
    ("tests/test_c234_fixes", "tests/test_c234_fixes.py"),
    ("tests/test_c233_fixes", "tests/test_c233_fixes.py"),
    ("tests/test_c232_fixes", "tests/test_c232_fixes.py"),
    ("tests/test_c231_fixes", "tests/test_c231_fixes.py"),
    ("tests/test_c230_fixes", "tests/test_c230_fixes.py"),
    ("tests/test_c229_fixes", "tests/test_c229_fixes.py"),
    ("tests/test_c228_fixes", "tests/test_c228_fixes.py"),
    ("tests/test_c227_fixes", "tests/test_c227_fixes.py"),
    ("tests/test_c226_fixes", "tests/test_c226_fixes.py"),
    ("tests/test_c225_fixes", "tests/test_c225_fixes.py"),
    ("tests/test_c224_run_grind", "tests/test_c224_run_grind.py"),
    ("tests/test_c223_fixes", "tests/test_c223_fixes.py"),
    ("tests/test_c221_fixes", "tests/test_c221_fixes.py"),
    ("tools/test_c220_fixes", "tools/test_c220_fixes.py"),
    ("tools/test_c219_fixes", "tools/test_c219_fixes.py"),
    ("tools/test_c217_fixes", "tools/test_c217_fixes.py"),
    ("tools/test_c213_fixes", "tools/test_c213_fixes.py"),
    ("tools/test_c211_fixes", "tools/test_c211_fixes.py"),
    ("tools/test_c209_fixes", "tools/test_c209_fixes.py"),
    ("tools/test_climb_scan", "tools/test_climb_scan.py"),
    ("tools/test_climb_grab_mode", "tools/test_climb_grab_mode.py"),
    ("tools/test_climb_visual_guard", "tools/test_climb_visual_guard.py"),
    ("tools/test_tall_map_scroll", "tools/test_tall_map_scroll.py"),
    ("tools/test_bounds_fence_sim", "tools/test_bounds_fence_sim.py"),
    ("tools/test_down_jump_sim", "tools/test_down_jump_sim.py"),
]


def _run(path: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, os.path.join(ROOT, path)],
                          cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300)


class TestSuiteRunner(unittest.TestCase):
    maxDiff = None


def _make_test(path: str):
    def _t(self):
        proc = _run(path)
        if proc.returncode != 0:
            tail = (proc.stdout or "")[-2500:] + (proc.stderr or "")[-1500:]
            self.fail(f"{path} 退出码={proc.returncode}\n{tail}")
    return _t


for _name, _path in SUITES:
    _attr = "test_" + os.path.basename(_path).replace(".py", "")
    setattr(TestSuiteRunner, _attr, _make_test(_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
