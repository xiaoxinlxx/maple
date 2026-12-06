"""test_c236_fixes.py - C-236「单层打怪 + 掉层 RECOVER 回位」的离线单测

覆盖：
  A. `_same_level_targets`：有 `player_anchor` 时以**角色脚底 y** 为参考 + `level_band_px`；
     没有锚点时才退回"怪物 bottom 中位数"
  B. RECOVER 回位到 `home_pid` → 清理方向键 / ChaseLock / 目标锁
  C. 掉层防抖：平台不一致 <0.35s 不触发 RECOVER；≥0.35s 才触发
  D. 配置挂起项核对（potions=false / mode=patrol / auto_switch=false）

运行：python tests/test_c236_fixes.py
"""
from __future__ import annotations

import json
import os
import sys
import time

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


class Det:
    """假怪物检测（与 Detection 关键字段一致）。"""
    def __init__(self, cx, cy, w=40, h=40, name="mob"):
        self.bbox = (cx - w / 2, cy - h / 2, w, h)
        self.center = (cx, cy)
        self.name = name

    @property
    def bottom(self):
        return self.bbox[1] + self.bbox[3]


class Snap:
    def __init__(self, monsters=None, player_anchor=None, platform_id=None):
        self.monsters = monsters or []
        self.player_anchor = player_anchor
        self.platform_id = platform_id
        self.ts = time.perf_counter()
        self.world_x = 0.0
        self.world_y = 0.0


def make_worker(cfg=None):
    from src.engine.grind_bot import ControlWorker
    w = ControlWorker.__new__(ControlWorker)
    w.cfg = cfg or {"same_platform_band_px": 190, "level_band_px": 70,
                    "screen_center_x": 683}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w.dbg = {}
    w.home_pid = 11
    w._recover_active = False
    w._recover_since = None
    w._recover_fail = 0
    w._recover_cooldown_until = 0.0
    w._recover_tries = 0
    w._chase_side_empty_n = 3
    w._chase_cd_skips = 2
    w._target_lock = ("lock", 1)
    w._last_target = ("old", 2)
    w.path_fsm = None
    w._world_fn = None
    w.graph = None
    w._graph = None
    w._recover_use_viewport_fallback = False
    w.state = ""
    w.dbg_state = ""
    w._set_state = lambda st, detail="": setattr(w, "state", st)
    w._start_path = lambda pid: True
    w._released = 0

    def _rm():
        w._released += 1
    w._release_moves = _rm

    class _Chase:
        def __init__(self):
            self.aborted = 0
            self.cleared = 0

        def abort(self, now):
            self.aborted += 1

        def idle_clear(self):
            self.cleared += 1
    w._chase = _Chase()
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 同层怪筛选以角色脚底 y 为准 ---")
    w = make_worker()
    # 角色脚底在 y=500；同层怪 bottom≈500，上层怪 bottom≈300，下层怪 bottom≈700
    mobs = [Det(600, 500), Det(700, 505), Det(650, 300), Det(680, 700)]
    snap = Snap(monsters=mobs, player_anchor=(640, 500))
    keep = w._same_level_targets(snap)
    bots = sorted(round(m.bottom) for m in keep)
    # Det(cx, cy) 的 bottom = cy + h/2（h=40 → +20）
    check("A1 只保留同层怪", bots == [520, 525], f"bottoms={bots}")
    check("A2 排除了上下层", all(abs(m.bottom - 500) <= 70 for m in keep),
          f"keep={[round(m.bottom) for m in keep]}")

    # 无锚点 → 退回中位数（4 只怪 bottom: 300/500/505/700 → 中位偏 502.5）
    w2 = make_worker()
    snap2 = Snap(monsters=mobs, player_anchor=None)
    keep2 = w2._same_level_targets(snap2)
    check("A3 无锚点时退回中位数口径", len(keep2) >= 2, f"n={len(keep2)}")

    # 空怪
    w3 = make_worker()
    check("A4 无怪返回空", w3._same_level_targets(Snap(monsters=[])) == [])


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. RECOVER 回位清理残留状态 ---")
    w = make_worker()
    w._recover_active = True
    w._recover_since = time.perf_counter() - 5.0
    w._platform_now = lambda snap: 11          # 已回到 home_pid
    snap = Snap(platform_id=11)
    handled = w._recover_step(snap)
    check("B1 回位后不再接管本 tick", handled is False, f"handled={handled}")
    check("B2 _recover_active 清零", w._recover_active is False)
    check("B3 方向键已释放", w._released >= 1, f"released={w._released}")
    check("B4 ChaseLock 已 abort", w._chase.aborted >= 1, f"aborted={w._chase.aborted}")
    check("B5 目标锁已清", w._target_lock is None and w._last_target is None,
          f"lock={w._target_lock} last={w._last_target}")
    check("B6 侧空计数归零", w._chase_side_empty_n == 0 and w._chase_cd_skips == 0)


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. 掉层防抖 0.35s ---")
    w = make_worker()
    w._platform_now = lambda snap: 21          # 掉到别的平台
    snap = Snap(platform_id=21)
    t0 = time.perf_counter()
    # 第一次调用：只记 since，不动手
    r1 = w._recover_step(snap)
    check("C1 首次不同平台不立刻触发", r1 is False, f"r={r1}")
    check("C2 记录了防抖起点", w._recover_since is not None)
    # 手动把 since 拨到 0.5s 前 → 应触发
    w._recover_since = time.perf_counter() - 0.5
    w.path_fsm = None
    w._world_fn = None
    w.graph = None
    w._graph = None
    w._recover_use_viewport_fallback = False
    w.state = ""
    w.dbg_state = ""
    w._set_state = lambda st, detail="": setattr(w, "state", st)
    w._start_path = lambda pid: True
    r2 = w._recover_step(snap)
    check("C3 超过 0.35s 后接管", r2 is True, f"r={r2}")


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 配置挂起项核对 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind", {})
    # C-280：D-140 的"挂起"已解除（status_bars 按实际端标定），改为要求保护参数齐全。
    # 喝药本身的安全性由 src/engine/potion_guard.py 兜（读数异常/接管/死亡/过期不按键），
    # 单测见 tests/test_c280_potions_guard.py。
    _pot = g.get("potions") or {}
    check("D1 potions.enabled 已开且保护参数齐全",
          isinstance(_pot.get("enabled"), bool) and float(_pot.get("cooldown_sec", 0)) > 0
          and float(_pot.get("eval_hz", 0)) >= 1,
          f"enabled={_pot.get('enabled')} cd={_pot.get('cooldown_sec')} hz={_pot.get('eval_hz')}")
    check("D2 grind.mode = patrol", g.get("mode") == "patrol", f"={g.get('mode')}")
    check("D3 auto_switch.enabled = false",
          (g.get("auto_switch") or {}).get("enabled") is False,
          f"={(g.get('auto_switch') or {}).get('enabled')}")
    check("D4 attack_key 存在", bool(g.get("attack_key")), f"={g.get('attack_key')}")
    check("D5 jump_key 存在", bool(g.get("jump_key")), f"={g.get('jump_key')}")
    check("D6 level_band_px 已配置", "level_band_px" in g, f"={g.get('level_band_px')}")


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
