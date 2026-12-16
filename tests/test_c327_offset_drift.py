"""test_c327_offset_drift.py —— C-327：211040000 纵向标定 + WALK 漂移/单向死走保护

背景：`logs/grind_20261212_182829.log` 里掉层后 14 条 PLAN 全是
`wp=(x,y) 但未匹配到平台`，残差稳定 77~83px（卡在 accept=60 之外）；
实机还常出现"拓扑角色点明显偏离"+"WALK 朝错误方向单向死走"。

覆盖：
  A. 211040000 y_offset=-54 后 5 个实机采样点全部判定回正确平台（#6 不误判到别层，
     残差 ≤ LAND_RESID_PX=52）
  B. `jump_needs_confirm` 的两条规则：跨层（Y 跨度）与 X 物理不可能漂移
  C. `PathFSM._walk_drift_guard()`：速度异常 / 越走越远 → **松键 + 请求重定位 + 交回 PLAN**

运行：`.venv\\Scripts\\python.exe tests/test_c327_offset_drift.py`
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}" + (f"  [{detail}]" if detail else ""))
    else:
        FAIL += 1
        print(f"  ✗ {name}  <-- {detail}")


MAP_JSON = os.path.join(ROOT, "assets", "maps", "211040000.json")
# 实机采样：(world_x, world_y, 标签, 期望平台)
SAMPLES = [
    (789.0, -549.0, "#6 锁定点", 6),
    (572.0, -222.0, "卡死点1", 1),
    (55.0, -145.0, "卡死点2", 1),
    (-181.0, -147.0, "卡死点3", 1),
    (500.0, -207.0, "卡死点4", 1),
]
FOOT = 38.0
LAND_RESID_PX = 52.0     # PathFSM 落地残差口径


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 211040000 纵向标定（y_offset=-54）---")
    from src.engine.platform_graph import PlatformGraphBuilder
    from src.engine.platform_resolve import resolve_platform

    cfg = json.loads(open(os.path.join(ROOT, "config.json"), encoding="utf-8").read())
    cal = (cfg.get("minimap_calibration") or {}).get("211040000") or {}
    y_off = float(cal.get("y_offset") or 0.0)
    check("A1 config 里 211040000 有 y_offset=-4.0 (C-376 retro_unity 209x91)", abs(y_off + 4.0) < 1e-9, f"y_offset={y_off}")

    d = json.loads(open(MAP_JSON, encoding="utf-8").read())
    g = PlatformGraphBuilder().build_from_map_dict(d)

    # C-327 旧端采样对比保留使用 -54.0；同时验证 C-376 怀旧服 209x91 实机采样使用当前 config y_off=-4.0
    ok_all = True
    detail = []
    old_y_off = -54.0
    for x, wy, tag, want in SAMPLES:
        wy2 = wy - old_y_off                   # `_thumb_world` 是 `- resolve_y_offset()`
        hit = resolve_platform(g, x, wy2, foot_offset=FOOT)
        pid = None if hit is None else int(hit.pid)
        resid = None if hit is None else float(hit.resid)
        good = (pid == want and resid is not None and resid <= LAND_RESID_PX)
        ok_all = ok_all and good
        detail.append(f"{tag}:pid={pid},r={resid:.1f}")
    for x, raw_wy, tag, want in [(787.0, -190.5, "C376_#1", 1), (787.0, -497.1, "C376_#6", 6)]:
        hit = resolve_platform(g, x, raw_wy - y_off, foot_offset=FOOT)
        pid = None if hit is None else int(hit.pid)
        resid = None if hit is None else float(hit.resid)
        good = (pid == want and resid is not None and resid <= 8.0)
        ok_all = ok_all and good
        detail.append(f"{tag}:pid={pid},r={resid:.1f}")
    check("A2 旧端样本(-54)与 C-376 怀旧服样本(-4)均落回正确平台且后者残差 ≤8px", ok_all, " | ".join(detail))

    # 反例对照：不加 y_offset 时，卡死点必须判不出来（≤ accept）
    bad = []
    for x, wy, tag, want in SAMPLES[1:]:
        hit = resolve_platform(g, x, wy, foot_offset=FOOT)   # 旧口径（y_offset=0）
        bad.append(hit is None or float(hit.resid) > 60.0)
    check("A3 对照：不加 y_offset 时 4 个卡死点确实超 accept（复现原 bug）",
          all(bad), str(bad))

    # #6 不误判到别层
    hit6 = resolve_platform(g, 787.0, -497.1 - y_off, foot_offset=FOOT)
    check("A4 #6 采样点仍判成 #6（没有误判到其它层）",
          hit6 is not None and int(hit6.pid) == 6, f"pid={None if hit6 is None else hit6.pid}")


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 跨层 / X 漂移的二次确认 ---")
    from src.vision.minimap_locator import jump_needs_confirm as J

    prev, pts = (1000.0, -26.0), 100.0
    need, _ = J(prev, pts, (1010.0, -30.0), 100.2)
    check("B1 正常小位移不拦", need is False)
    need, pend = J(prev, pts, (2500.0, -726.0), 100.2)
    check("B2 跨层大跳（Δy=700）第一帧挂起", need is True and pend is not None)
    need2, pend2 = J(prev, pts, (2510.0, -730.0), 100.6, pending=pend)
    check("B3 第二帧一致 → 采信", need2 is False and pend2 is None)
    # X 物理不可能：0.2s 横移 900px（≈4500px/s，远超 110~180px/s）
    need, pend = J(prev, pts, (1900.0, -26.0), 100.2)
    check("B4 X 物理不可能漂移（0.2s 横移 900px）→ 挂起", need is True and pend is not None,
          f"{need}")
    # 同样横移但在 1.2s 内完成（≈750px/s 仍可疑但超出窗口）→ 本规则不拦
    need, _ = J(prev, pts, (1900.0, -26.0), 101.3)
    check("B5 超出 0.5s 窗口不按 X 规则拦", need is False, f"{need}")
    # 小横移（200px/0.2s=1000px/s）… 仍在阈值内
    need, _ = J(prev, pts, (1200.0, -26.0), 100.2)
    check("B6 200px/0.2s 在物理可达边缘 → 不拦", need is False, f"{need}")


# ---------------------------------------------------------------- C
class _Drv:
    def __init__(self):
        self.events = []

    def key_down(self, k):
        self.events.append(("down", k))

    def key_up(self, k):
        self.events.append(("up", k))

    def press_key(self, k, ms=None):
        self.events.append(("press", k))

    def ups(self):
        return [k for a, k in self.events if a == "up"]


class _StubFSM:
    """只装 `_walk_drift_guard` 需要的字段，直接绑定真方法。"""

    WALK_MAX_SPEED_PX_S = 700.0
    WALK_WRONG_WAY_SEC = 2.5
    WALK_WRONG_WAY_PX = 40.0

    def __init__(self, target=1000.0, direction="right"):
        from src.engine.path_fsm import PathFSM
        self._walk_drift_guard = PathFSM._walk_drift_guard.__get__(self, type(self))
        self._request_relocate = PathFSM._request_relocate.__get__(self, type(self))
        self.rc = type("RC", (), {"drv": _Drv()})()
        self._walk_dir = direction
        self._walk_target = target
        self._drift_last = None
        self._drift_fast = 0
        self._wrong_way_at = None
        self._wrong_way_dir = None
        self._wrong_way_d = None
        self.logs = []
        self.reloc = []
        self.failed = []
        self.log = lambda m, *a, **k: self.logs.append(str(m))
        self.on_loc_freeze = lambda reason: self.reloc.append(reason)
        self._fail_edge = lambda now, why: self.failed.append(why)

    def _release_walk_key(self):
        if self._walk_dir is not None:
            self.rc.drv.key_up(self._walk_dir)
            self._walk_dir = None


def group_c():
    print("\n--- C. WALK 漂移 / 越走越远保护 ---")
    # C1：速度异常（两次 900px/0.2s）
    f1 = _StubFSM(target=1000.0, direction="right")
    hit1 = f1._walk_drift_guard(1.0, (100.0, 0.0))
    hit2 = f1._walk_drift_guard(1.2, (1000.0, 0.0))     # Δ=900 in 0.2s → 4500px/s
    hit3 = f1._walk_drift_guard(1.4, (1900.0, 0.0))     # 再来一次 → 第 2 次
    check("C1 速度异常第一次不处理", hit1 is False and hit2 is False, f"{hit1},{hit2}")
    check("C2 连续第 2 次 → 处理", hit3 is True)
    check("C3 已松方向键", f1._walk_dir is None and "right" in f1.rc.drv.ups(),
          f"{f1._walk_dir},{f1.rc.drv.ups()}")
    check("C4 已请求全局重定位", any("漂移" in r for r in f1.reloc), str(f1.reloc))
    check("C5 已交回 PLAN（_fail_edge）", any("漂移" in w for w in f1.failed), str(f1.failed))

    # C6：越走越远（方向键一直按着，world_x 缓慢远离目标）
    f2 = _StubFSM(target=1000.0, direction="left")
    f2._walk_drift_guard(10.0, (500.0, 0.0))
    f2._walk_drift_guard(11.0, (480.0, 0.0))
    f2._walk_drift_guard(12.0, (460.0, 0.0))
    got = f2._walk_drift_guard(12.6, (400.0, 0.0))      # 12.6-10.0=2.6s，且比 500 更远 100px
    check("C7 单向按住 2.6s 且更远 100px → 处理", got is True, f"{got}")
    check("C8 已松键 + 重定位 + 交回",
          f2._walk_dir is None and any("越走越远" in r for r in f2.reloc)
          and any("越走越远" in w for w in f2.failed),
          f"{f2.reloc},{f2.failed}")

    # C9：正常靠近目标不应误触发
    f3 = _StubFSM(target=1000.0, direction="right")
    hits = []
    for i, x in enumerate((400.0, 420.0, 440.0, 460.0, 480.0, 500.0)):
        hits.append(f3._walk_drift_guard(20.0 + i * 0.5, (x, 0.0)))
    check("C9 正常走动（每 0.5s +20px）不误触发", not any(hits), str(hits))

    # C10：坐标突然消失/非法不抛
    f4 = _StubFSM()
    check("C10 非法坐标不抛异常", f4._walk_drift_guard(1.0, (None, 0.0)) is False)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 接线 ---")
    pf = open(os.path.join(ROOT, "src", "engine", "path_fsm.py"), encoding="utf-8").read()
    gb = open(os.path.join(ROOT, "src", "engine", "grind_bot.py"), encoding="utf-8").read()
    check("D1 WALK 入口调用漂移保护", "self._walk_drift_guard(now, wp)" in pf)
    check("D2 有松键/重定位/交回三步",
          "_release_walk_key()" in pf and "_request_relocate(" in pf)
    check("D3 常量存在",
          "WALK_MAX_SPEED_PX_S" in pf and "WALK_WRONG_WAY_SEC" in pf)
    check("D4 发布侧 X 漂移阈值下传", "jump_guard_x_px" in gb)


def main():
    print("=" * 74)
    print("C-327：211040000 纵向标定 + WALK 漂移保护")
    print("=" * 74)
    group_a(); group_b(); group_c(); group_d()
    print("\n" + "=" * 74)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("=" * 74)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
