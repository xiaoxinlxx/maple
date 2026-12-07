"""test_c265_teleport_keys.py - C-265 统一键位 + 冰雷瞬移逼近

覆盖：
  A. 配置与引擎：`grind.teleport_key / teleport_trigger_dist / teleport_cooldown_sec`、
     `physics.teleport_distance`；`snapshot()` 回显；`_update_params()` 白名单与 NaN 拦截；
     `attack_key` ↔ `skills.single.key` 双向同步
  B. 桌面端：瞬移键/触发距离读写 + 单攻键同步
  C. `ControlWorker._teleport_cfg()`：职业/键位/距离三条件
  D. 瞬移执行：超距触发（非阻塞 tap + 冷却 + settle + 松攻击键）
  E. 近距切回步行（`abs(dx) <= trigger` 不瞬移）
  F. 贴边/跨台防坠落拦截
  G. settle 窗口：反向折返被抑制、`_check_stuck` 不判卡
  H. 弓手不触发瞬移；急停/暂停清零
  I. 前端：键位设置区块与保存逻辑

运行：python tests/test_c265_teleport_keys.py
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "web"))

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


class Node:
    def __init__(self, nid, x_min, x_max, y=500.0):
        self.id, self.x_min, self.x_max, self.y = nid, x_min, x_max, y
        self.length = float(x_max) - float(x_min)

    @property
    def center_x(self):
        return (self.x_min + self.x_max) / 2.0

    def surface_y_at(self, x):
        return self.y


class Graph:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.ladder_ropes = {}

    def get_edges_from(self, pid):
        return ()

    def walk_siblings(self, pid, wx):
        return {int(pid)}


class Snap:
    def __init__(self, world_x=700.0, pid=6, locate_ok=True, anchor=(400, 500), mobs=None):
        self.world_x = world_x
        self.world_y = 0.0
        self.platform_id = pid
        self.map_platform_id = pid
        self.locate_ok = locate_ok
        self.player_anchor = anchor
        self.monsters = mobs or []
        self.frame_hw = (768, 1366)
        self.platform_bounds = (100, 900, "map")
        self.dead = False
        self.dot_norm = (0.5, 0.5)


class Mob:
    def __init__(self, cx, cy=500, name="野狼"):
        self.bbox = (cx - 20, cy - 20, 40, 40)
        self.center = (cx, cy)
        self.name = name
        self.score = 0.9


def make_bot(job="ice_lightning", cfg_extra=None):
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams
    w = ControlWorker.__new__(ControlWorker)
    # 注意：键位与瞬移参数都在 `cfg["grind"]` 下（与 config.json 一致）
    w.cfg = {"grind": {"attack_key": "w", "jump_key": "alt", "attack_mode": "tap",
                       "attack_interval_sec": 0.65,
                       "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                                  "two_way": False, "min_targets": 1, "mode": "aabb"},
                       "level_band_px": 70, "job": job,
                       "teleport_key": "shift", "teleport_trigger_dist": 260,
                       "teleport_cooldown_sec": 0.55, "teleport_settle_sec": 0.39,
                       "custom_fence_bounds": {}, "fence_margin_px": 80,
                       "fence_release_extra_px": 70},
             "physics": {"teleport_distance": 180}}
    if cfg_extra:
        for k, v in cfg_extra.items():
            if k == "physics":
                w.cfg["physics"] = v
            else:
                w.cfg["grind"][k] = v
    w.job = job
    w.graph = Graph([Node(6, 372.0, 1061.0), Node(1, -1345.0, 1794.0)])
    w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
    w.fence_margin = 80
    w._fence_jitter = 0
    w.fence_left_margin = 0
    w.fence_right_margin = 0
    w._fence_override = None
    w._fence_override_pid = None
    w._wfence_active = False
    w._wfence_pid = None
    w._wfence_dir = None
    w._held_dir = None
    w.facing = "right"
    w.dbg = {}
    w.logs = []
    w.log = lambda m, *a, **k: w.logs.append(str(m))
    w._tp_cd_until = 0.0
    w._tp_settle_until = 0.0
    w._tp_total = 0
    w._tp_block_log_at = 0.0
    w._holding_attack = False
    w._held_attack_key = None
    w._released = []
    w.taps = []
    w._release_attack = lambda: (setattr(w, "_holding_attack", False),
                                 w._released.append("attack"))
    w._release_moves = lambda: setattr(w, "_held_dir", None)
    w._hold_dir = lambda d: setattr(w, "_held_dir", d)
    w._tap_nb = lambda k, ms=None: w.taps.append(k)
    w._set_state = lambda st, why="": setattr(w, "state", st)
    w._platform_now = lambda snap: snap.platform_id
    w._stuck_mark = ("old", 0.5)
    w.no_move_events = 0
    w._stuck_hits = 0
    w.dry_run = True                 # _check_stuck 里 dry_run 直接 return（本组只验证"不累计"）
    return w


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. 配置与引擎 ---")
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig"))
    g = cfg.get("grind") or {}
    check("A1 config 有 teleport_key", "teleport_key" in g, f"{g.get('teleport_key')!r}")
    check("A2 config 有 teleport_trigger_dist", "teleport_trigger_dist" in g,
          f"{g.get('teleport_trigger_dist')}")
    check("A3 config 有 teleport_cooldown_sec", "teleport_cooldown_sec" in g)
    check("A4 physics.teleport_distance 存在",
          "teleport_distance" in (cfg.get("physics") or {}),
          f"{(cfg.get('physics') or {}).get('teleport_distance')}")
    check("A5 jump_key 仍存在", "jump_key" in g)

    import runtime_engine as RE
    eng = RE.RuntimeEngine(cfg={"grind": {"jump_key": "alt", "teleport_key": "shift",
                                         "teleport_trigger_dist": 260,
                                         "teleport_cooldown_sec": 0.55,
                                         "attack_key": "w"},
                                "skills": {"single": {"key": "w"}},
                                "physics": {"teleport_distance": 180}})
    st = eng.snapshot()
    check("A6 snapshot 回显 jump_key", st.get("jump_key") == "alt")
    check("A7 snapshot 回显 teleport_key", st.get("teleport_key") == "shift")
    check("A8 snapshot 回显 teleport_trigger_dist",
          float(st.get("teleport_trigger_dist")) == 260.0)
    check("A9 snapshot 回显 teleport_distance",
          float(st.get("teleport_distance")) == 180.0)

    orig = RE.save_config
    RE.save_config = lambda c: None
    try:
        r = eng.command("update_params", {"jump_key": "Space"})
        check("A10 jump_key 归一为小写",
              r.get("changed") == ["jump_key"] and eng.cfg["grind"]["jump_key"] == "space",
              f"{eng.cfg['grind'].get('jump_key')}")
        r = eng.command("update_params", {"teleport_key": ""})
        check("A11 teleport_key 允许置空（关闭瞬移）",
              r.get("changed") == ["teleport_key"]
              and eng.cfg["grind"]["teleport_key"] == "", f"{r.get('changed')}")
        r = eng.command("update_params", {"teleport_trigger_dist": "NaN"})
        check("A12 teleport_trigger_dist 拒绝 NaN", r.get("changed") == [])
        r = eng.command("update_params", {"teleport_cooldown_sec": -1})
        check("A13 负冷却被拒", r.get("changed") == [])
        e2 = RE.RuntimeEngine(cfg={"grind": {"attack_key": "w"},
                                   "skills": {"single": {"key": "w"}}})
        r = e2.command("update_params", {"attack_key": "Q"})
        check("A14 attack_key → skills.single.key 同步",
              e2.cfg["grind"]["attack_key"] == "q"
              and e2.cfg["skills"]["single"]["key"] == "q",
              f"{e2.cfg['grind'].get('attack_key')}/{e2.cfg['skills']['single'].get('key')}")
    finally:
        RE.save_config = orig


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 桌面端键位 ---")
    import grind_ui as G
    cfg = {"grind": {"jump_key": "alt", "teleport_key": "shift",
                     "teleport_trigger_dist": 260, "attack_key": "w"},
           "skills": {}}
    G.apply_ui_config(cfg, {"teleport_key": "SHIFT", "teleport_trigger_dist": "300"})
    check("B1 瞬移键小写写入", cfg["grind"]["teleport_key"] == "shift")
    check("B2 触发距离转数值", float(cfg["grind"]["teleport_trigger_dist"]) == 300.0)
    cfg2 = {"grind": {"teleport_key": "shift", "teleport_trigger_dist": 260}}
    G.apply_ui_config(cfg2, {"teleport_key": "", "teleport_trigger_dist": "abc"})
    check("B3 空键位 = 关闭瞬移", cfg2["grind"]["teleport_key"] == "")
    check("B4 非法距离保持原值",
          float(cfg2["grind"]["teleport_trigger_dist"]) == 260.0,
          f"{cfg2['grind'].get('teleport_trigger_dist')}")
    try:
        app = G.GrindConsole()
        app.update_idletasks()
        check("B5 界面有瞬移键输入", hasattr(app, "e_tp_key"), f"{app.e_tp_key.get()!r}")
        check("B6 界面有触发距离输入", hasattr(app, "e_tp_trig"),
              f"{app.e_tp_trig.get()}")
        uiv = app._ui_values()
        check("B7 _ui_values 输出 teleport_key", "teleport_key" in uiv)
        check("B8 _ui_values 输出 teleport_trigger_dist", "teleport_trigger_dist" in uiv)
    finally:
        try:
            app.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. _teleport_cfg 三条件 ---")
    w = make_bot()
    cfg = w._teleport_cfg()
    check("C1 冰雷 + 键位 + 距离 → 启用", cfg is not None, f"{cfg}")
    if cfg:
        check("C2 返回五元组", len(cfg) == 5, f"{len(cfg)}")
        check("C3 触发距离来自配置", float(cfg[2]) == 260.0, f"{cfg[2]}")

    # C-290：job 不再是开关；改用显式 teleport_enabled=false 表达"这个角色不用瞬移"
    w2 = make_bot(job="archer", cfg_extra={"teleport_enabled": False})
    check("C4 显式关闭开关不启用", w2._teleport_cfg() is None)
    w3 = make_bot(cfg_extra={"teleport_key": ""})
    check("C5 空键位不启用", w3._teleport_cfg() is None)
    w4 = make_bot(cfg_extra={"physics": {"teleport_distance": 0}})
    check("C6 距离 0 不启用", w4._teleport_cfg() is None)


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 超距瞬移执行 ---")
    w = make_bot()
    w._holding_attack = True                  # 模拟正在长按
    snap = Snap(world_x=700.0)
    ok = w._maybe_teleport(400.0, snap, "right")
    check("D1 超距触发瞬移", ok is True)
    check("D2 先松攻击键", "attack" in w._released, f"{w._released}")
    check("D3 按下瞬移键（非阻塞 tap）", w.taps == ["shift"], f"{w.taps}")
    check("D4 朝目标方向按住", w._held_dir == "right", f"{w._held_dir}")
    now = time.perf_counter()
    check("D5 进入冷却", w._tp_cd_until > now, f"{w._tp_cd_until - now:.2f}s")
    check("D6 设置 settle 窗口（≈0.39s）",
          0.3 <= (w._tp_settle_until - now) <= 0.5, f"{w._tp_settle_until - now:.2f}s")
    check("D7 重置 stuck 基准", w._stuck_mark is None)
    check("D8 日志含 [teleport]", any("[teleport] 瞬移 right" in m for m in w.logs),
          f"{w.logs[-1:]}")
    check("D9 计数 +1", w._tp_total == 1)
    # 冷却内不重复
    check("D10 冷却内不重复瞬移",
          w._maybe_teleport(400.0, snap, "right") is False)


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 近距不瞬移 ---")
    w = make_bot()
    snap = Snap(world_x=700.0)
    check("E1 |dx|<=触发距离 → 不瞬移",
          w._maybe_teleport(200.0, snap, "right") is False)
    check("E2 没按瞬移键", w.taps == [], f"{w.taps}")
    check("E3 没进冷却", w._tp_cd_until == 0.0)


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 防坠落拦截 ---")
    # 角色贴右沿（#6 x_max=1061，围栏 hi≈981），往右瞬移 180 会出界
    w = make_bot()
    snap = Snap(world_x=1030.0)
    check("F1 贴右边不瞬移", w._maybe_teleport(400.0, snap, "right") is False)
    check("F2 打出拦截日志", any("落点不安全" in m for m in w.logs), f"{w.logs[-1:]}")
    # 贴左沿往左
    w2 = make_bot()
    snap2 = Snap(world_x=420.0)
    check("F3 贴左边不瞬移", w2._maybe_teleport(-400.0, snap2, "left") is False)
    # 定位不可信 → 不瞬移
    w3 = make_bot()
    snap3 = Snap(world_x=700.0, locate_ok=False)
    check("F4 定位不可信不瞬移", w3._maybe_teleport(400.0, snap3, "right") is False)
    # 中间位置 → 允许
    w4 = make_bot()
    check("F5 台中位置允许瞬移",
          w4._maybe_teleport(400.0, Snap(world_x=700.0), "right") is True)


# ---------------------------------------------------------------- G
def group_g():
    print("\n--- G. settle 窗口行为 ---")
    w = make_bot()
    w._tp_settle_until = time.perf_counter() + 5.0
    w._held_dir = "left"                  # 观测滞后导致的错误方向
    snap = Snap(world_x=700.0)
    w._check_stuck(snap)
    check("G1 settle 内不判卡（hits 未增）", w._stuck_hits == 0, f"{w._stuck_hits}")
    check("G2 settle 内重置 stuck 基准", w._stuck_mark is not None)


# ---------------------------------------------------------------- H
def group_h():
    print("\n--- H. 弓手 / 清理 ---")
    # C-290：不再靠 job 判定 —— 弓手**关闭开关**才彻底不用瞬移；
    # 开关开着且配了键位，任何职业都尊重配置（用户明确要求的语义）。
    w = make_bot(job="archer", cfg_extra={"teleport_enabled": False})
    check("H1 弓手关闭开关 → 不触发瞬移",
          w._maybe_teleport(400.0, Snap(world_x=700.0), "right") is False)
    check("H2 弓手关闭开关 → 没按瞬移键", w.taps == [])
    w1 = make_bot(job="archer", cfg_extra={"teleport_enabled": True})
    check("H1b 弓手开启开关 → 尊重配置（不再硬依赖 job）",
          w1._teleport_cfg() is not None, f"{w1._teleport_cfg()}")

    w2 = make_bot()
    w2._tp_cd_until = time.perf_counter() + 5.0
    w2._tp_settle_until = time.perf_counter() + 5.0
    w2._tp_reset("暂停")
    check("H3 _tp_reset 清零冷却", w2._tp_cd_until == 0.0)
    check("H4 _tp_reset 清零 settle", w2._tp_settle_until == 0.0)

    import inspect
    from src.engine.grind_bot import ControlWorker
    src_stop = inspect.getsource(ControlWorker.stop)
    check("H5 stop() 调 _tp_reset", "_tp_reset" in src_stop)
    src_pause = inspect.getsource(ControlWorker._poll_pause_hotkey)
    check("H6 暂停时调 _tp_reset", "_tp_reset" in src_pause)
    check("H7 瞬移实现无 time.sleep",
          "time.sleep" not in inspect.getsource(ControlWorker._maybe_teleport))


# ---------------------------------------------------------------- I
def group_i():
    print("\n--- I. 前端 ---")
    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    for el in ("inJumpKey", "inTeleportKey", "inTpTrigger", "inSingleKey",
               "inAoeKey", "inPushKey", "btnKeys"):
        check(f"I1 有 #{el}", f'id="{el}"' in html)
    check("I2 有键位设置标题", "键位设置" in html)
    check("I3 app.js 有 keysTouched 守卫", "keysTouched" in js)
    check("I4 保存键位调用 update_params",
          "update_params', {jump_key:" in js and "teleport_key:" in js)
    check("I5 单攻键同步 attack_key", "{attack_key: single}" in js)
    check("I6 群攻/推怪走 set_skill", "id: 'aoe', key: aoeKey" in js
          and "id: 'melee_push', key: pushKey" in js)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    group_g()
    group_h()
    group_i()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
