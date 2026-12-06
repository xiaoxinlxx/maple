"""C-284：血条文字遮挡口径 + aoe_only 技能选择 + 网页文案（静态断言）。

三块：
  A. `status_bars._fill_ratio` / `read_bars`：
     - 血条上的白色数字遮挡列（位于最后一个有效彩色列之前）按已填充计，
       不再系统性偏低（实机 HP 读数偏低 ~0.08 的根因）；
     - 纯黑/无效切图帧返回 None（绝不伪造 0.0）；
     - 孤立彩色单列（特效/噪点）不把比例顶到虚高。
  B. `skill_select.choose_skill`：
     - `mode="aoe_only"`：1 只怪也必须选 aoe，且群攻冷却时返回 none（绝不回落 single）；
     - `coexist`：>= 2 只绝对优先群攻（D-230 回归锚点）。
  C. 网页：`setBar` 对 null 显示 '-' 不渲染 0%；射程文案标注"单侧半径"；
     index.html 明确"最少目标数仅在单群共存时生效"。

全部离线合成帧，零窗口、零游戏依赖（SKILL Step 1 / Phase 8）。
"""
import unittest

import numpy as np

from src.engine.attack_range import AttackParams
from src.engine.skill_select import choose_skill
from src.vision.status_bars import BarsConfig, read_bars


# ---------------------------------------------------------------- 合成怪
class _Mob:
    def __init__(self, x, y, w=40, h=40, name="mob"):
        self.bbox = (float(x), float(y), float(w), float(h))
        self.center = (float(x) + w / 2.0, float(y) + h / 2.0)
        self.name = name


AOE = AttackParams(front=150, back=150, up=100, down=100, two_way=True, min_targets=2)
SINGLE = AttackParams(front=320, back=320, up=100, down=100, two_way=True, min_targets=1)
AOE_CFG = {"key": "w", "cooldown": 0.6}


def _anchor():
    return (683.0, 400.0)


# ================================================================ A. 血条
class TestBarsOcclusion(unittest.TestCase):
    """合成 167x16 血条：红色填充 + 白色数字遮挡。"""

    W, H = 167, 16

    def _cfg(self):
        # 用画布内安全矩形，避免和默认 1366x768 几何耦合
        return BarsConfig(hp_rect=(50, 50, self.W, self.H),
                          mp_rect=(250, 50, self.W, self.H))

    def _frame(self):
        return np.zeros((300, 500, 3), np.uint8)

    def _draw_fill(self, frame, x0, cols):
        """从 x0 画 cols 列纯红（HSV hue 0 / S,V 255）。"""
        if cols <= 0:
            return
        frame[50:50 + self.H, x0:x0 + cols] = (0, 0, 255)

    def _draw_text(self, frame, x0, cols, rows=None):
        """画白色数字块（低饱和高亮度），rows 默认占条高 75%（>=40% 阈值）。"""
        r0 = 50 if rows is None else rows[0]
        r1 = 50 + self.H if rows is None else rows[1]
        frame[r0:r1, x0:x0 + cols] = (255, 255, 255)

    def test_a1_文字遮挡不偏低(self):
        # 填充 60%（100/167），数字盖住第 30..70 列：旧口径读 ~42.5%，新口径 ~60%
        f = self._frame()
        self._draw_fill(f, 50, 100)
        self._draw_text(f, 80, 41)          # 相对条起点 30..70
        hp, _ = read_bars(f, self._cfg())
        self.assertIsNotNone(hp)
        self.assertGreaterEqual(hp, 0.55, f"遮挡导致偏低：{hp:.3f}")
        self.assertLessEqual(hp, 0.66, f"遮挡口径虚高：{hp:.3f}")

    def test_a2_满条加文字仍接近满(self):
        f = self._frame()
        self._draw_fill(f, 50, self.W)
        self._draw_text(f, 100, 30)
        hp, _ = read_bars(f, self._cfg())
        self.assertIsNotNone(hp)
        self.assertGreaterEqual(hp, 0.95, f"满条被文字拉低：{hp:.3f}")

    def test_a3_空条有数字_读0(self):
        # 条在（有数字证据）但没有有效填充列 → 0.0（真排空）
        f = self._frame()
        self._draw_text(f, 90, 40)
        hp, _ = read_bars(f, self._cfg())
        self.assertEqual(hp, 0.0)

    def test_a4_纯黑帧返回None(self):
        hp, mp = read_bars(self._frame(), self._cfg())
        self.assertIsNone(hp)
        self.assertIsNone(mp)

    def test_a5_孤立彩色特效列不虚高(self):
        # 空条 + 数字 + 最右侧 1 列红色特效：前沿 guard 要求前一列也算填充
        f = self._frame()
        self._draw_text(f, 90, 40)
        f[55:60, 50 + self.W - 1] = (0, 0, 255)
        hp, _ = read_bars(f, self._cfg())
        self.assertIsNotNone(hp)
        self.assertLessEqual(hp, 0.05, f"孤立特效列顶高比例：{hp:.3f}")

    def test_a6_画布小于矩形返回None(self):
        f = np.zeros((60, 60, 3), np.uint8)
        hp, mp = read_bars(f, self._cfg())
        self.assertIsNone(hp)
        self.assertIsNone(mp)

    def test_a7_前沿后文字不算填充(self):
        # 填充 20%，数字画在条的右半（前沿之外）→ 不把空段计成填充
        f = self._frame()
        self._draw_fill(f, 50, 34)               # ~20%
        self._draw_text(f, 160, 30)              # 相对条起点 ~110..140
        hp, _ = read_bars(f, self._cfg())
        self.assertIsNotNone(hp)
        self.assertLessEqual(hp, 0.25, f"前沿外文字被计入：{hp:.3f}")


# ================================================================ B. 技能选择
class TestAoeOnlyMode(unittest.TestCase):
    def _run(self, mode, monsters, aoe_cd_until=0.0, now=10.0, aoe_min=2):
        return choose_skill(
            monsters=monsters, anchor=_anchor(), facing="right", frame_w=1366,
            band=70.0, aoe_params=AOE, aoe_cfg=AOE_CFG,
            single_params=SINGLE, single_key="q",
            mode=mode, now=now, aoe_cd_until=aoe_cd_until,
            aoe_min_targets=aoe_min, can_turn=True, current_kind="")

    def test_b1_aoe_only_1只必放群攻(self):
        ch = self._run("aoe_only", [_Mob(760, 380)])
        self.assertEqual(ch.kind, "aoe")
        self.assertEqual(ch.key, "w")
        self.assertEqual(ch.threshold, 1, "aoe_only 阈值必须固定 1")

    def test_b2_aoe_only_冷却时不回落单体(self):
        # 同一只怪在单体盒（reach 320）内、群攻冷却 → none，绝不 single
        ch = self._run("aoe_only", [_Mob(760, 380)], aoe_cd_until=100.0, now=10.0)
        self.assertEqual(ch.kind, "none")
        self.assertNotIn(ch.kind, ("single", "rear_single"))
        self.assertIn("不回落单体", ch.reason)

    def test_b3_aoe_only_单体盒内但群攻盒外_不单体(self):
        # 怪在 150~320 死区：aoe_only 下既不放也不单体 → none（等贴进或冷却）
        ch = self._run("aoe_only", [_Mob(980, 380)], aoe_cd_until=100.0, now=10.0)
        self.assertEqual(ch.kind, "none")

    def test_b4_aoe_only_阈值不受aoe_min_targets影响(self):
        ch = self._run("aoe_only", [_Mob(760, 380)], aoe_min=5)
        self.assertEqual(ch.kind, "aoe")
        self.assertEqual(ch.threshold, 1)

    def test_b5_coexist_2只绝对优先群攻(self):
        ch = self._run("coexist", [_Mob(760, 380), _Mob(800, 380)])
        self.assertEqual(ch.kind, "aoe")
        self.assertEqual(ch.aoe_count, 2)
        self.assertGreaterEqual(ch.threshold, 2)

    def test_b6_coexist_配1也抬到2(self):
        ch = self._run("coexist", [_Mob(760, 380)], aoe_min=1)
        self.assertEqual(ch.threshold, 2, "coexist 下 aoe_min_targets=1 必须抬到 2")
        # 1 只不够群攻阈值 → 单体兜底（不是群攻，也不允许两头都不出手）
        self.assertEqual(ch.kind, "single")

    def test_b7_coexist_群攻冷却回落单体1只(self):
        ch = self._run("coexist", [_Mob(760, 380)], aoe_cd_until=100.0, now=10.0)
        self.assertEqual(ch.kind, "single")

    def test_b8_aoe_only_转身侧1只也算覆盖(self):
        # 非 two_way 时转身侧达标即可；two_way=True 的 AOE 无身后盒，用朝向反例验证
        aoe = AttackParams(front=150, back=40, up=100, down=100,
                           two_way=False, min_targets=2)
        ch = choose_skill(
            monsters=[_Mob(500, 380)], anchor=_anchor(), facing="right",
            frame_w=1366, band=70.0, aoe_params=aoe, aoe_cfg=AOE_CFG,
            single_params=SINGLE, single_key="q",
            mode="aoe_only", now=10.0, aoe_cd_until=0.0,
            aoe_min_targets=2, can_turn=True, current_kind="")
        self.assertEqual(ch.kind, "aoe")
        self.assertEqual(ch.turn, "left")


# ================================================================ C. 网页静态断言
class TestWebSurface(unittest.TestCase):
    ROOT = "web/static/"

    def _read(self, p):
        with open(p, encoding="utf-8") as f:
            return f.read()

    def test_c1_setBar_null渲染横杠不渲染0(self):
        js = self._read(self.ROOT + "app.js")
        self.assertIn("isFinite(num)", js)
        self.assertNotIn("Number(ratio) || 0", js)
        self.assertIn("txt.textContent = '-'", js)

    def test_c2_射程文案标注单侧半径(self):
        js = self._read(self.ROOT + "app.js")
        self.assertIn("单侧半径", js)
        self.assertIn("总宽", js)
        self.assertIn("仅面朝前方", js)

    def test_c3_index最少目标数语义提示(self):
        html = self._read(self.ROOT + "index.html")
        self.assertIn("单侧半径", html)
        self.assertIn("仅在单群共存（coexist）时生效", html)
        self.assertIn("1 只即打", html)

    def test_c4_aoe勾选抬2仅限coexist(self):
        js = self._read(self.ROOT + "app.js")
        self.assertIn("APP.skills.mode === 'aoe_only'", js)


# ================================================================ D. 源码防回退
class TestSourceGuards(unittest.TestCase):
    def _read(self, p, encoding="utf-8"):
        with open(p, encoding=encoding) as f:
            return f.read()

    def test_d1_selector_aoe_only不回落单体(self):
        src = self._read("src/engine/skill_select.py")
        self.assertIn('if md == "aoe_only":\n        thr = 1', src)
        self.assertIn('if md != "aoe_only":', src)
        # 单体分支整体在 md != "aoe_only" 保护块内：保护块之后才允许 _single_min
        guard = src.index('if md != "aoe_only":')
        self.assertLess(guard, src.index("_single_min"))

    def test_d2_grind_bot死区贴进与统计节流(self):
        src = self._read("src/engine/grind_bot.py")
        self.assertIn("approach_for_aoe", src, "coexist 死区贴进分支缺失")
        self.assertIn("(ch.aoe_count + ch.rear_aoe_count) <= 0", src)
        self.assertIn("_skill_stats_log_at", src, "选择统计节流日志缺失")
        self.assertIn("aoe={ch.aoe_count} rear_aoe={ch.rear_aoe_count}", src)

    def test_d3_status_bars_none语义(self):
        src = self._read("src/vision/status_bars.py")
        self.assertIn("0.02 * w * h", src, "纯黑/无效帧证据阈值缺失")
        self.assertIn("return None", src)
        self.assertIn("filled[:last + 1].sum()", src, "前沿口径缺失")


if __name__ == "__main__":
    unittest.main()
