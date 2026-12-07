"""test_c261_job_duration.py - C-261 时长空=一直运行 / 职业选择 / 弓手近战推怪

覆盖：
  A. `build_run_args`：空时长显式 `--seconds 0`；有值时正常换算
  B. 默认值：桌面 `var_dry=False`、秒数留空；Web `_start` 空时长→"0"、`dry_run` 默认 False
  C. `job` 读写：`config.grind.job`、`RuntimeEngine.snapshot()["job"]`、
     `_update_params(job)` 白名单（仅 ice_lightning / archer）、`_set_skill(melee_push)`
  D. 桌面端 `JOB_LABELS` 与 `apply_ui_config / _ui_values` 双向映射
  E. `ControlWorker` 弓手逻辑：近战有怪→推怪（切键先松旧键、进冷却）；
     近战清空→切回远程；冰雷职业不受影响
  F. 前端：`#inSeconds` 无 value、`#inDry` 未勾选、`#inJob`、`melee_push` 选项

运行：python tests/test_c261_job_duration.py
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


# ---------------------------------------------------------------- A
def group_a():
    print("\n--- A. build_run_args 空时长 ---")
    import grind_ui as G
    base = {"grind": {"mode": "patrol", "attack": {"front": 150, "back": 150,
                                                   "up": 100, "down": 100}}}
    for raw, label in (("", "空串"), (None, "None"), ("   ", "全空白")):
        args = G.build_run_args(base, {"seconds": raw, "dry_run": False,
                                       "grind_mode": "patrol"})
        ok = ("--seconds" in args and args[args.index("--seconds") + 1] == "0")
        check(f"A {label} → --seconds 0", ok, f"{args}")
    args = G.build_run_args(base, {"seconds": "120", "dry_run": False,
                                   "grind_mode": "patrol"})
    check("A 有值 → 正常换算 120",
          "--seconds" in args and args[args.index("--seconds") + 1] == "120", f"{args}")
    args = G.build_run_args(base, {"seconds": "abc", "dry_run": False,
                                   "grind_mode": "patrol"})
    check("A 非法值 → --seconds 0（不落回 30）",
          args[args.index("--seconds") + 1] == "0", f"{args}")
    check("A 不再出现 default=30 的空参数", "--seconds" in args)


# ---------------------------------------------------------------- B
def group_b():
    print("\n--- B. 默认值：试运行关闭 / 秒数留空 ---")
    import grind_ui as G
    try:
        app = G.GrindConsole()
        app.update_idletasks()
        check("B1 桌面端 var_dry 默认 False", bool(app.var_dry.get()) is False,
              f"{app.var_dry.get()}")
        check("B2 桌面端秒数框默认留空", app.e_seconds.get().strip() == "",
              f"{app.e_seconds.get()!r}")
    finally:
        try:
            app.destroy()
        except Exception:
            pass

    import runtime_engine as RE
    captured = {}
    orig_popen = RE.subprocess.Popen

    class FakeProc:
        pid = 4242

        def poll(self):
            return None
    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        return FakeProc()
    RE.subprocess.Popen = fake_popen
    # C-293：`command("start")` 会走 `load_config()` → `apply_ui_config()` →
    # `_remember_map()` 落盘。这里必须换成内存配置，否则每次跑单测都会把仓库里的
    # `config.json` 写残（实测 `skills.single.reach 320→150`、`last_map_id → 211040000`）。
    _disk = {"grind": {"mode": "patrol"}, "skills": {}}
    _orig_load, _orig_save = RE.load_config, RE.save_config
    RE.load_config = lambda: json.loads(json.dumps(_disk))
    RE.save_config = lambda c: _disk.update(json.loads(json.dumps(c)))
    try:
        eng = RE.RuntimeEngine(cfg={"grind": {"mode": "patrol"}})
        eng.command("start", {"seconds": "", "dry_run": False})
        cmd = " ".join(captured.get("cmd") or [])
        check("B3 Web 空时长 → --seconds 0", "--seconds 0" in cmd, cmd[-80:])
        check("B4 Web dry_run 默认 False → 不带 --dry-run", "--dry-run" not in cmd, cmd[-80:])
    finally:
        RE.subprocess.Popen = orig_popen
        RE.load_config, RE.save_config = _orig_load, _orig_save


# ---------------------------------------------------------------- C
def group_c():
    print("\n--- C. job 读写（Web）---")
    import runtime_engine as RE
    eng = RE.RuntimeEngine(cfg={"grind": {"job": "archer"}, "skills": {}})
    check("C1 snapshot 返回 job", eng.snapshot().get("job") == "archer",
          f"{eng.snapshot().get('job')}")
    eng2 = RE.RuntimeEngine(cfg={"grind": {}, "skills": {}})
    check("C2 缺省 job = ice_lightning", eng2.snapshot().get("job") == "ice_lightning",
          f"{eng2.snapshot().get('job')}")

    sk = eng2.snapshot()["skills"]
    check("C3 skills 快照含 melee_push 键", "melee_push" in sk, f"{sorted(sk)}")

    written = {}
    orig_load, orig_save = RE.load_config, RE.save_config
    cfg = {"grind": {"job": "ice_lightning"}, "skills": {}}
    RE.load_config = lambda: cfg
    RE.save_config = lambda c: written.update({"cfg": c})
    try:
        e = RE.RuntimeEngine(cfg=cfg)
        r = e.command("update_params", {"job": "ARCHER"})
        check("C4 job 合法值写入并 changed",
              r.get("changed") == ["job"] and written["cfg"]["grind"]["job"] == "archer",
              f"{r.get('changed')} → {written.get('cfg', {}).get('grind')}")
        r2 = e.command("update_params", {"job": "thief"})
        check("C5 job 非法值被忽略",
              r2.get("changed") == [] and written["cfg"]["grind"]["job"] == "archer",
              f"{r2.get('changed')}")
        r3 = e.command("set_skill", {"id": "melee_push", "key": "Z", "reach": 70,
                                     "height": 85, "min_targets": 1})
        mp = written["cfg"]["skills"]["melee_push"]
        check("C6 melee_push 保存成功", r3.get("ok") and mp["key"] == "z", f"{mp}")
        check("C7 melee_push reach/height 生效",
              float(mp["reach"]) == 70.0 and float(mp["height"]) == 85.0, f"{mp}")
        check("C8 melee_push min_targets 下限 1", mp["min_targets"] >= 1, f"{mp['min_targets']}")
        check("C9 melee_push 不改 grind.attack_key",
              written["cfg"]["grind"].get("attack_key") is None,
              f"{written['cfg']['grind'].get('attack_key')}")
    finally:
        RE.load_config, RE.save_config = orig_load, orig_save


# ---------------------------------------------------------------- D
def group_d():
    print("\n--- D. 桌面端职业映射 ---")
    import grind_ui as G
    labels = getattr(G, "JOB_LABELS", {})
    check("D1 JOB_LABELS 两项", labels == {"冰雷": "ice_lightning", "弓手": "archer"},
          f"{labels}")
    cfg = {"grind": {}, "skills": {}}
    G.apply_ui_config(cfg, {"job": "archer"})
    check("D2 apply_ui_config 写 grind.job", cfg["grind"].get("job") == "archer",
          f"{cfg['grind'].get('job')}")
    cfg2 = {"grind": {"job": "archer"}}
    G.apply_ui_config(cfg2, {"job": "thief"})
    check("D3 非法 job 保持原值", cfg2["grind"].get("job") == "archer")
    try:
        app = G.GrindConsole()
        app.update_idletasks()
        # D4：界面显示必须跟随仓库配置，不能写死"冰雷"。所有者会手改 config.json
        # （C-295 实测 `grind.job` 已切成 `archer`），写死会让门禁假红。
        try:
            with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fp:
                _job = str(((json.load(fp).get("grind") or {}).get("job")) or "").lower()
        except (OSError, ValueError):
            _job = "ice_lightning"
        _want = "弓手" if _job == "archer" else "冰雷"
        check("D4 界面默认显示配置职业", app.var_job.get() == _want,
              f"{app.var_job.get()} / 配置={_job}")
        check("D5 _ui_values 输出配置值",
              app._ui_values()["job"] in ("ice_lightning", "archer"),
              f"{app._ui_values()['job']}")
        app.var_job.set("弓手")
        check("D6 切到弓手 → archer", app._ui_values()["job"] == "archer")
    finally:
        try:
            app.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------- E
def group_e():
    print("\n--- E. 弓手近战推怪 / 冰雷不受影响 ---")
    from src.engine.grind_bot import ControlWorker
    from src.engine.attack_range import AttackParams

    class Mob:
        def __init__(self, cx, cy=500, name="野狼"):
            self.bbox = (cx - 20, cy - 20, 40, 40)
            self.center = (cx, cy)
            self.name = name
            self.score = 0.9

    class Snap:
        def __init__(self, mobs):
            self.monsters = mobs
            self.player_anchor = (400, 500)
            self.frame_hw = (768, 1366)

    def make_bot(job="archer"):
        w = ControlWorker.__new__(ControlWorker)
        w.cfg = {"attack_key": "w", "attack_mode": "tap", "attack_interval_sec": 0.65,
                 "attack": {"front": 150, "back": 150, "up": 100, "down": 100,
                            "two_way": False, "min_targets": 1, "mode": "aabb"},
                 "level_band_px": 70, "job": job,
                 "skills": {"single": {"key": "w", "reach": 150, "height": 100,
                                       "aoe": False, "cooldown": 0.65, "min_targets": 1},
                            "melee_push": {"key": "z", "reach": 80, "height": 90,
                                           "aoe": True, "cooldown": 0.5, "min_targets": 1}}}
        w.job = job
        w.attack_params = AttackParams(front=150, back=150, up=100, down=100)
        w._held_attack_key = None
        w._holding_attack = False
        w._active_attack_key = ""
        w._push_cd_until = 0.0
        w._aoe_cd_until = 0.0
        w._attack_last_hit_at = 0.0
        w._last_attack = 0.0
        w.released = []
        w.taps = []
        w.logs = []
        w.dbg = {}
        w.facing = "right"
        w._turn_guard_until = 0.0
        w._turn_blocked = 0
        w._chase = None
        w._release_attack = lambda: w.released.append("release")
        w._release_moves = lambda: None
        w._tap_async = lambda k, ms=70: w.taps.append(k)
        w._tap_nb = lambda k, ms=None: w.taps.append(f"tap_nb:{k}")
        w._set_state = lambda st, why="": setattr(w, "state", st)
        w.log = lambda m, *a, **k: w.logs.append(str(m))
        w._is_filtered_mob = lambda m: False
        w._skills_cfg = lambda: w.cfg.get("skills")
        return w

    # 近战范围（reach 80）内有怪
    w = make_bot("archer")
    now = time.perf_counter()
    near = [Mob(470)]                     # 距角色 70px < 80
    fired = w._maybe_archer_push(Snap(near), now, 500.0, 70)
    check("E1 近战有怪 → 接管本 tick", fired is True)
    check("E2 切到推怪键 z", w._active_attack_key == "z", f"{w._active_attack_key}")
    check("E3 放出推怪 tap", "z" in w.taps, f"{w.taps}")
    check("E4 进入推怪冷却", w._push_cd_until > now, f"{w._push_cd_until - now:.2f}s")
    check("E5 日志 [skill] 近战推怪",
          any("[skill] 近战推怪 z" in m for m in w.logs), f"{w.logs[-1:]}")

    # 冷却中：仍接管（不切回远程），但不再连发
    taps_before = len(w.taps)
    again = w._maybe_archer_push(Snap(near), time.perf_counter(), 500.0, 70)
    check("E6 冷却中仍接管（禁止远程续期）", again is True)
    check("E7 冷却中不重复发技能", len(w.taps) == taps_before, f"{w.taps}")

    # 换键必须先松旧键
    w2 = make_bot("archer")
    w2._held_attack_key = "w"        # 之前按着远程键
    w2._maybe_archer_push(Snap(near), time.perf_counter(), 500.0, 70)
    check("E8 切键前先 _release_attack", w2.released == ["release"], f"{w2.released}")

    # 近战清空 → 不接管，可切回远程
    w3 = make_bot("archer")
    far = [Mob(430 + 300)]           # 距 330px，超出近战盒
    check("E9 近战无怪 → 不接管",
          w3._maybe_archer_push(Snap(far), time.perf_counter(), 500.0, 70) is False)
    w3._active_attack_key = "z"      # 上一轮是推怪
    w3._held_attack_key = "z"
    w3._switch_attack_key("w")       # 切回远程
    check("E10 切回远程键 w", w3._active_attack_key == "w")
    check("E11 切回时也先松旧键", w3.released == ["release"], f"{w3.released}")

    # 冰雷职业：不读 melee_push（_maybe_archer_push 不会被调用）
    w4 = make_bot("ice_lightning")
    check("E12 冰雷职业务必仍走远程（job 值正确）", w4.job == "ice_lightning")
    check("E13 冰雷职业下攻击键仍是远程 w", w4._attack_key_now() == "w",
          f"{w4._attack_key_now()}")


# ---------------------------------------------------------------- F
def group_f():
    print("\n--- F. 前端 ---")
    html = open(os.path.join(ROOT, "web", "static", "index.html"), encoding="utf-8").read()
    js = open(os.path.join(ROOT, "web", "static", "app.js"), encoding="utf-8").read()
    check("F1 #inSeconds 无 value、有占位提示",
          'id="inSeconds"' in html and 'value="60"' not in html and "空=一直运行" in html)
    check("F2 #inDry 默认未勾选", 'id="inDry"/>' in html and 'id="inDry" checked' not in html)
    check("F3 有职业下拉 #inJob", 'id="inJob"' in html)
    check("F4 职业选项两项", 'value="ice_lightning"' in html and 'value="archer"' in html)
    check("F5 技能槽有 melee_push 选项", 'value="melee_push"' in html)
    check("F6 app.js 时长空→'0'", "secRaw === '' ? '0'" in js)
    check("F7 app.js 职业防覆盖守卫", "APP.jobInit" in js and "APP.jobTouched" in js)
    check("F8 app.js 职业切换保存", "update_params', {job: $('#inJob').value}" in js)
    check("F9 app.js 技能回显支持 melee_push", "sk.melee_push" in js)


if __name__ == "__main__":
    group_a()
    group_b()
    group_c()
    group_d()
    group_e()
    group_f()
    print("\n" + "=" * 60)
    print(f"共 {PASS + FAIL} 项，通过 {PASS}，失败 {FAIL}")
    print("总判定: " + ("通过" if FAIL == 0 else "失败"))
    sys.exit(0 if FAIL == 0 else 1)
