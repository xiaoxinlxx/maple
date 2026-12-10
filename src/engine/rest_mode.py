"""rest_mode.py - C-314：模拟真人定期休息（Rest Mode）。

设计红线（AGENTS.md §5 / C-310）：
  * 40Hz 控制线程内**零 time.sleep**：所有计时 / 等待 / 按键驻留一律走时间戳；
  * 休息只在"正常打怪态"触发（非死亡 / 非回位 / 非围栏纠偏 / 定位可信）；
  * 休息期间暂停打怪、巡逻与卡死检测，但保留喝药（`_maybe_drink` 在本模块之前执行）
    与外部接管（`_poll_override` 在 `_tick` 之前执行）。

状态机（`RestMode.state`）：
    GRIND ──(时长到 / 经验到)──▶ REST_SEEK ──(到达 / 超时)──▶ RESTING
    RESTING ──(到期)──▶ [挂绳 → REST_EXIT 下绳] ──▶
        全图巡怪（auto_switch.enabled）：就近恢复（home_pid 改锁当前平台）→ GRIND
        固定平台：REST_RETURN（PathFSM 回 pre_rest_platform_id，带超时兜底）→ GRIND

坐标口径：只在**物理世界坐标**内运算（world_x/world_y + 拓扑节点）；怪物屏幕坐标
只用"相对角色锚点的像素差"换算到世界（主视口 1px = 世界 1px，同一相机帧内差分），
不把视口绝对坐标当世界坐标使用（AGENTS.md 红线 4）。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------- 配置
@dataclass
class RestCfg:
    enabled: bool = False
    grind_minutes_range: Tuple[float, float] = (25.0, 45.0)
    exp_gain_target_pct: float = 0.0
    rest_minutes_range: Tuple[float, float] = (3.0, 8.0)
    spot_preference: str = "auto"          # auto / rope / platform
    seek_timeout_sec: float = 15.0
    return_timeout_sec: float = 60.0       # 固定平台模式回原平台超时（超时交还 recover）

    @staticmethod
    def _range(v, fallback: Tuple[float, float], lo_min: float) -> Tuple[float, float]:
        try:
            a, b = float(v[0]), float(v[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return fallback
        if not (a == a and b == b):        # NaN
            return fallback
        a, b = max(lo_min, a), max(lo_min, b)
        if b < a:
            a, b = b, a
        return (a, b)

    @classmethod
    def from_dict(cls, raw: Optional[dict]) -> "RestCfg":
        cfg = cls()
        if not isinstance(raw, dict):
            return cfg
        cfg.enabled = bool(raw.get("enabled", False))
        cfg.grind_minutes_range = cls._range(raw.get("grind_minutes_range"),
                                             cfg.grind_minutes_range, 0.1)
        cfg.rest_minutes_range = cls._range(raw.get("rest_minutes_range"),
                                            cfg.rest_minutes_range, 0.05)
        try:
            cfg.exp_gain_target_pct = max(0.0, min(1000.0, float(raw.get("exp_gain_target_pct", 0.0) or 0.0)))
        except (TypeError, ValueError):
            cfg.exp_gain_target_pct = 0.0
        pref = str(raw.get("spot_preference", "auto") or "auto").strip().lower()
        cfg.spot_preference = pref if pref in ("auto", "rope", "platform") else "auto"
        for key in ("seek_timeout_sec", "return_timeout_sec"):
            try:
                v = float(raw.get(key, getattr(cfg, key)))
                if v == v and v > 0:
                    setattr(cfg, key, max(1.0, min(600.0, v)))
            except (TypeError, ValueError):
                pass
        return cfg


# ---------------------------------------------------------------- 经验累计
class ExpAccumulator:
    """EXP 比例 → 本轮累计经验（0~1 为一级）。

    防抖：
      * 读数 None（无效帧 / 未标定）不参与；
      * 新读数必须**连续 `confirm_n` 帧稳定**（相互差 ≤ `stable_tol`）才采纳；
      * 采纳值相对上一采纳值：0 < d ≤ `max_step` → 计入；
        上一值 > `levelup_hi` 且当前 < `levelup_lo` → **升级跨级**，按 (1-prev)+cur 计入；
        其余（小负抖动 / 死亡掉经验 / 大跳变）→ 只重定基准，不计入、不算负。
    """

    def __init__(self, confirm_n: int = 3, stable_tol: float = 0.012, max_step: float = 0.08,
                 levelup_hi: float = 0.85, levelup_lo: float = 0.25):
        self.confirm_n = max(1, int(confirm_n))
        self.stable_tol = float(stable_tol)
        self.max_step = float(max_step)
        self.levelup_hi = float(levelup_hi)
        self.levelup_lo = float(levelup_lo)
        self.gain = 0.0
        self.prev: Optional[float] = None
        self.levelups = 0
        self.rejected = 0
        self._cand: Optional[float] = None
        self._cand_n = 0

    def reset_gain(self) -> None:
        """新一轮：清累计，但保留上一采纳值作为基准（避免重新起算时丢一段）。"""
        self.gain = 0.0
        self.levelups = 0

    def update(self, ratio: Optional[float]) -> float:
        if ratio is None:
            self._cand, self._cand_n = None, 0
            return 0.0
        try:
            r = float(ratio)
        except (TypeError, ValueError):
            return 0.0
        if not (0.0 <= r <= 1.0):
            return 0.0
        if self._cand is None or abs(r - self._cand) > self.stable_tol:
            self._cand, self._cand_n = r, 1
        else:
            self._cand_n += 1
        if self._cand_n < self.confirm_n:
            return 0.0
        v = r
        if self.prev is None:
            self.prev = v
            return 0.0
        d = v - self.prev
        if abs(d) <= self.stable_tol * 0.5:
            return 0.0                              # 像素量化抖动：不动基准
        if 0.0 < d <= self.max_step:
            self.gain += d
            self.prev = v
            return d
        if d < 0.0 and self.prev > self.levelup_hi and v < self.levelup_lo:
            add = (1.0 - self.prev) + v
            self.gain += add
            self.levelups += 1
            self.prev = v
            return add
        # 死亡掉经验 / 遮挡结束的大跳变 / 误读：只重定基准
        self.rejected += 1
        self.prev = v
        return 0.0


# ---------------------------------------------------------------- 休息状态机
class RestMode:
    GRIND = "GRIND"
    SEEK = "REST_SEEK"
    RESTING = "RESTING"
    EXIT = "REST_EXIT"
    RETURN = "REST_RETURN"

    ARRIVE_TOL = 12.0           # 平台休息点到达容差（世界 px）
    ROPE_ALIGN_TOL = 6.0        # 走到绳下的对齐容差
    MOB_Y_TOL = 45.0            # 怪物归属平台的 y 容差

    def __init__(self, host: Any, raw_cfg: Optional[dict] = None, rng: Optional[random.Random] = None,
                 log=None):
        self.host = host
        self.cfg = RestCfg.from_dict(raw_cfg)
        self.rng = rng or random.Random()
        self.log = log or getattr(host, "log", None) or (lambda *_a, **_k: None)
        self.acc = ExpAccumulator()
        self.state = self.GRIND
        self.cycle_start_ts: Optional[float] = None
        self.next_grind_sec = 0.0
        self.exp_gain_accum = 0.0
        self.pre_rest_platform_id: Optional[int] = None
        self.trigger_reason = ""
        self.cycles = 0
        # seek
        self.seek_start = 0.0
        self.seek_kind: Optional[str] = None     # platform / rope / inplace
        self.target_pid: Optional[int] = None
        self.target_x: Optional[float] = None
        self._path_tried = False
        self.rope = None
        self.rope_phase = ""
        self._rope_t = 0.0
        self._rope_start_wy: Optional[float] = None
        self._rope_climb_px = 0.0
        self._rope_retry = 0
        self.on_rope = False
        self._held_vert: Optional[str] = None
        # resting / exit / return
        self.rest_sec = 0.0
        self.rest_end_ts = 0.0
        self.exit_start = 0.0
        self._exit_jumped = False
        self.return_target: Optional[int] = None
        self.return_start = 0.0
        self._return_retry_at = 0.0

    # ------------------------------------------------------------ 公共查询
    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    @property
    def active(self) -> bool:
        return self.enabled and self.state != self.GRIND

    def _map_mode(self) -> bool:
        return bool(getattr(self.host, "auto_switch_enabled", False))

    def _sample_minutes(self, rng_pair: Tuple[float, float]) -> float:
        lo, hi = rng_pair
        return float(self.rng.uniform(lo, hi)) * 60.0

    def start_cycle(self, now: float) -> None:
        self.cycle_start_ts = float(now)
        self.next_grind_sec = self._sample_minutes(self.cfg.grind_minutes_range)
        self.acc.reset_gain()
        self.exp_gain_accum = 0.0
        self.trigger_reason = ""

    def status(self, now: Optional[float] = None) -> Dict[str, Any]:
        now = time.perf_counter() if now is None else float(now)
        st: Dict[str, Any] = {"enabled": self.enabled, "state": self.state,
                              "cycles": int(self.cycles)}
        if not self.enabled:
            return st
        if self.cycle_start_ts is not None and self.state == self.GRIND:
            st["grind_left_sec"] = round(max(0.0, self.cycle_start_ts + self.next_grind_sec - now), 1)
        st["next_grind_sec"] = round(self.next_grind_sec, 1)
        st["exp_gain_pct"] = round(self.exp_gain_accum * 100.0, 3)
        st["exp_target_pct"] = float(self.cfg.exp_gain_target_pct)
        if self.state == self.RESTING:
            st["rest_left_sec"] = round(max(0.0, self.rest_end_ts - now), 1)
        st["rest_sec"] = round(self.rest_sec, 1)
        st["spot"] = self.seek_kind
        st["on_rope"] = bool(self.on_rope)
        st["pre_rest_platform_id"] = self.pre_rest_platform_id
        st["reason"] = self.trigger_reason
        return st

    # ------------------------------------------------------------ 每 tick 观测
    def observe(self, snap, now: float) -> None:
        """累计经验 + 初始化轮次（喝药之后、快照校验之前调用；纯计算无 IO）。"""
        if not self.enabled:
            return
        if self.cycle_start_ts is None:
            self.start_cycle(now)
        self.acc.update(getattr(snap, "exp_ratio", None))
        if self.state == self.GRIND:
            self.exp_gain_accum = float(self.acc.gain)

    def should_trigger(self, now: float) -> Optional[str]:
        if not self.enabled or self.state != self.GRIND or self.cycle_start_ts is None:
            return None
        if now - self.cycle_start_ts >= self.next_grind_sec:
            return f"打怪时长到 {(now - self.cycle_start_ts) / 60.0:.1f}min"
        tgt = float(self.cfg.exp_gain_target_pct)
        if tgt > 0.0 and self.exp_gain_accum * 100.0 >= tgt:
            return f"本轮经验 {self.exp_gain_accum * 100.0:.2f}% ≥ {tgt:.2f}%"
        return None

    def _host_safe(self, snap) -> bool:
        h = self.host
        if getattr(snap, "dead", False):
            return False
        if getattr(h, "_recover_active", False) or getattr(h, "_wfence_active", False):
            return False
        if getattr(h, "path_fsm", None) is not None or getattr(h, "climb_sess", None) is not None:
            return False
        return bool(getattr(snap, "locate_ok", False))

    # ------------------------------------------------------------ 键位工具（全部非阻塞）
    def _vert_down(self, key: str) -> None:
        if self._held_vert == key:
            return
        self._vert_up()
        try:
            self.host._key_down(key)
        except Exception:
            pass
        self._held_vert = key

    def _vert_up(self) -> None:
        if self._held_vert is None:
            return
        try:
            self.host._key_up(self._held_vert)
        except Exception:
            pass
        self._held_vert = None

    def release(self) -> None:
        """退出 / 急停兜底：松掉本模块按住的上下键。"""
        self._vert_up()

    def _release_all(self) -> None:
        self._vert_up()
        try:
            self.host._release_moves()
        except Exception:
            pass
        try:
            self.host._release_attack()
        except Exception:
            pass

    def _jump(self) -> None:
        h = self.host
        key = str((getattr(h, "cfg", {}) or {}).get("jump_key", "space") or "space")
        try:
            h._tap_nb(key, h._dwell_ms(65, 110))
        except Exception:
            try:
                h._tap_nb(key)
            except Exception:
                pass

    def _set_state(self, state: str, why: str = "") -> None:
        try:
            self.host._set_state(state, why)
        except Exception:
            pass

    # ------------------------------------------------------------ 主入口
    def tick(self, snap, now: float) -> bool:
        """返回 True = 本 tick 被休息模块接管，调用方必须直接 return。"""
        if not self.enabled:
            return False
        if self.state == self.GRIND:
            why = self.should_trigger(now)
            if why is None or not self._host_safe(snap):
                return False
            self._enter_seek(snap, now, why)
            return True
        if self.state == self.SEEK:
            return self._seek_tick(snap, now)
        if self.state == self.RESTING:
            return self._resting_tick(snap, now)
        if self.state == self.EXIT:
            return self._exit_tick(snap, now)
        if self.state == self.RETURN:
            return self._return_tick(snap, now)
        return False

    def intercept_path(self, now: float) -> bool:
        """PathFSM 进行中时由 `_tick` 调用：休息相关路径超时 → 中止并转入下一阶段。"""
        if not self.active:
            return False
        h = self.host
        pf = getattr(h, "path_fsm", None)
        if pf is None:
            return False
        if self.state == self.SEEK and now - self.seek_start >= self.cfg.seek_timeout_sec:
            self._abort_path("休息点寻路超时")
            self._enter_resting(now, f"寻路超时 {self.cfg.seek_timeout_sec:.0f}s → 就地休息")
            return True
        if self.state == self.RETURN and now - self.return_start >= self.cfg.return_timeout_sec:
            self._abort_path("回原平台超时")
            self._resume(now, f"回原平台超时 {self.cfg.return_timeout_sec:.0f}s → 交还回位逻辑")
            return True
        return False

    def _abort_path(self, why: str) -> None:
        h = self.host
        pf = getattr(h, "path_fsm", None)
        if pf is not None:
            try:
                pf.abort(why)
            except Exception:
                pass
            h.path_fsm = None

    # ------------------------------------------------------------ GRIND → SEEK
    def _enter_seek(self, snap, now: float, why: str) -> None:
        h = self.host
        cur = None
        try:
            cur = h._platform_now(snap)
        except Exception:
            cur = None
        self.pre_rest_platform_id = int(cur) if cur is not None else getattr(h, "home_pid", None)
        self.trigger_reason = why
        self.state = self.SEEK
        self.seek_start = float(now)
        self._path_tried = False
        self.target_pid = None
        self.target_x = None
        self.rope = None
        self.rope_phase = ""
        self.on_rope = False
        self._release_all()
        self.seek_kind = self._plan_spot(snap, cur)
        self.log(f"[rest] 触发休息：{why}（原平台 #{self.pre_rest_platform_id}，"
                 f"休息点={self.seek_kind} 目标平台={self.target_pid} "
                 f"x={None if self.target_x is None else round(self.target_x)}"
                 f"{'' if self.rope is None else ' 绳#' + str(getattr(self.rope, 'id', '?'))}）")
        self._set_state("REST_SEEK", why)
        if self.seek_kind == "inplace":
            self._enter_resting(now, "无可用拓扑/坐标 → 就地休息")

    # ------------------------------------------------------------ 选点
    def _nodes(self) -> Dict[int, Any]:
        g = getattr(self.host, "graph", None)
        return dict(getattr(g, "nodes", None) or {})

    def _mob_world_points(self, snap, cur_node) -> List[Tuple[float, float]]:
        """怪物脚底换算到世界坐标（锚点差分；返回 (wx, 世界表面 y 估计)）。"""
        anchor = getattr(snap, "player_anchor", None)
        if anchor is None or not getattr(snap, "locate_ok", False):
            return []
        try:
            ax, ay = float(anchor[0]), float(anchor[1])
            pwx = float(snap.world_x)
            p_surface = (float(cur_node.surface_y_at(pwx)) if cur_node is not None
                         else float(snap.world_y))
        except Exception:
            return []
        out: List[Tuple[float, float]] = []
        is_dead = getattr(self.host, "_is_dead_mob", None)
        for m in (getattr(snap, "monsters", None) or []):
            try:
                if callable(is_dead) and is_dead(m):
                    continue
                bx, by, bw, bh = m.bbox
                feet_y = float(by) + float(bh)
                mx = float(m.center[0])
            except Exception:
                continue
            out.append((pwx + (mx - ax), p_surface + (feet_y - ay)))
        return out

    def _mobs_on(self, node, mobs: List[Tuple[float, float]]) -> List[float]:
        xs = []
        for mx, my in mobs:
            if float(node.x_min) - 10.0 <= mx <= float(node.x_max) + 10.0:
                try:
                    sy = float(node.surface_y_at(mx))
                except Exception:
                    sy = float(node.y)
                if abs(sy - my) <= self.MOB_Y_TOL:
                    xs.append(mx)
        return xs

    def _safe_span(self, node) -> Tuple[float, float]:
        m = float(max(40, int(getattr(self.host, "fence_margin", 40) or 40)))
        lo, hi = float(node.x_min) + m, float(node.x_max) - m
        if hi < lo:
            c = (float(node.x_min) + float(node.x_max)) / 2.0
            lo = hi = c
        return lo, hi

    def _pick_x(self, node, mob_xs: List[float], near_x: Optional[float]) -> float:
        lo, hi = self._safe_span(node)
        if not mob_xs:
            if near_x is None:
                return (lo + hi) / 2.0
            return max(lo, min(hi, float(near_x)))
        best, best_key = lo, None
        for i in range(9):
            x = lo + (hi - lo) * i / 8.0 if hi > lo else lo
            d = min(abs(x - mx) for mx in mob_xs)
            key = (d, -abs(x - near_x) if near_x is not None else 0.0)
            if best_key is None or key > best_key:
                best, best_key = x, key
        return best

    def _plan_platform(self, snap, cur) -> bool:
        nodes = self._nodes()
        if cur is None or int(cur) not in nodes:
            return False
        cur_node = nodes[int(cur)]
        mobs = self._mob_world_points(snap, cur_node)
        cands = [int(cur)]
        g = getattr(self.host, "graph", None)
        try:
            for e in (g.get_edges_from(int(cur)) or []):
                tid = int(getattr(e, "to_id"))
                if tid in nodes and tid not in cands:
                    cands.append(tid)
        except Exception:
            pass
        scored = []
        for pid in cands:
            nd = nodes[pid]
            if pid != int(cur) and float(getattr(nd, "length", 0) or 0) < 120.0:
                continue
            n_mob = len(self._mobs_on(nd, mobs))
            scored.append(((n_mob, 0 if pid == int(cur) else 1, float(nd.y)), pid))
        if not scored:
            return False
        scored.sort()
        pid = scored[0][1]
        nd = nodes[pid]
        near = float(snap.world_x) if pid == int(cur) else None
        self.target_pid = int(pid)
        self.target_x = float(self._pick_x(nd, self._mobs_on(nd, mobs), near))
        return True

    def _plan_rope(self, snap, cur) -> bool:
        g = getattr(self.host, "graph", None)
        nodes = self._nodes()
        if g is None or cur is None or int(cur) not in nodes:
            return False
        node = nodes[int(cur)]
        ropes = getattr(g, "ladder_ropes", None) or {}
        ropes = ropes.values() if isinstance(ropes, dict) else ropes
        wx = float(getattr(snap, "world_x", 0.0))
        best, best_d = None, None
        for lr in ropes:
            try:
                rx = float(lr.x)
                length = abs(float(lr.y2) - float(lr.y1))
                if length < 60.0:
                    continue
                bottom_ok = (getattr(lr, "bottom_platform_id", None) == int(cur))
                if not bottom_ok:
                    if not (float(node.x_min) <= rx <= float(node.x_max)):
                        continue
                    if abs(max(float(lr.y1), float(lr.y2)) - float(node.surface_y_at(rx))) > 40.0:
                        continue
            except Exception:
                continue
            d = abs(rx - wx)
            if best_d is None or d < best_d:
                best, best_d = lr, d
        if best is None:
            return False
        self.rope = best
        self.target_pid = int(cur)
        self.target_x = float(best.x)
        self.rope_phase = "WALK"
        self._rope_retry = 0
        return True

    def _plan_spot(self, snap, cur) -> str:
        if not getattr(snap, "locate_ok", False) or getattr(self.host, "graph", None) is None:
            return "inplace"
        pref = self.cfg.spot_preference
        order = (("rope", "platform") if pref == "rope" else ("platform", "rope"))
        for kind in order:
            ok = self._plan_rope(snap, cur) if kind == "rope" else self._plan_platform(snap, cur)
            if ok:
                return kind
        return "inplace"

    # ------------------------------------------------------------ SEEK
    def _seek_tick(self, snap, now: float) -> bool:
        h = self.host
        if now - self.seek_start >= self.cfg.seek_timeout_sec:
            self._release_all()
            self._enter_resting(now, f"寻路超时 {self.cfg.seek_timeout_sec:.0f}s → 就地休息")
            return True
        if not getattr(snap, "locate_ok", False):
            self._release_all()
            self._set_state("REST_SEEK", "等待定位恢复")
            return True
        if self.seek_kind == "rope":
            return self._rope_seek_tick(snap, now)
        cur = None
        try:
            cur = h._platform_now(snap)
        except Exception:
            cur = None
        if self.target_pid is not None and cur is not None and int(cur) != int(self.target_pid):
            if not self._path_tried:
                self._path_tried = True
                h._release_moves()
                if h.start_path(int(self.target_pid)):
                    self._set_state("REST_SEEK", f"PathFSM → 休息平台 #{self.target_pid}")
                    return True
            # 寻路失败/落到别处 → 改在当前平台找安全点
            nodes = self._nodes()
            if int(cur) in nodes:
                self.target_pid = int(cur)
                nd = nodes[int(cur)]
                self.target_x = self._pick_x(nd, self._mobs_on(nd, self._mob_world_points(snap, nd)),
                                             float(snap.world_x))
            else:
                self._enter_resting(now, "休息平台不可达 → 就地休息")
                return True
        if self.target_x is None:
            self._enter_resting(now, "无休息点 → 就地休息")
            return True
        dx = float(self.target_x) - float(snap.world_x)
        if abs(dx) <= self.ARRIVE_TOL:
            h._release_moves()
            self._enter_resting(now, f"到达平台 #{cur} 安全点 x={self.target_x:.0f}")
            return True
        h._hold_dir("right" if dx > 0 else "left")
        self._set_state("REST_SEEK", f"走向休息点 dx={dx:.0f}")
        return True

    def _rope_seek_tick(self, snap, now: float) -> bool:
        h = self.host
        lr = self.rope
        wx, wy = float(snap.world_x), float(snap.world_y)
        if self.rope_phase == "WALK":
            dx = float(lr.x) - wx
            if abs(dx) > self.ROPE_ALIGN_TOL:
                h._hold_dir("right" if dx > 0 else "left")
                self._set_state("REST_SEEK", f"走向绳#{getattr(lr, 'id', '?')} dx={dx:.0f}")
                return True
            h._release_moves()
            self._rope_start_wy = wy
            length = abs(float(lr.y2) - float(lr.y1))
            self._rope_climb_px = max(30.0, length * self.rng.uniform(0.40, 0.60))
            self._vert_down("up")
            self._jump()
            try:
                h._set_vision_climb(float(lr.x))
            except Exception:
                pass
            self.rope_phase = "CLIMB"
            self._rope_t = now
            self._set_state("REST_SEEK", f"抓绳#{getattr(lr, 'id', '?')} 目标上爬 {self._rope_climb_px:.0f}px")
            return True
        # CLIMB：按住 ↑ 直到上爬到绳中段
        climbed = float(self._rope_start_wy or wy) - wy
        if climbed >= self._rope_climb_px:
            self._vert_up()
            self.on_rope = True
            self._enter_resting(now, f"挂绳#{getattr(lr, 'id', '?')} 中段（上爬 {climbed:.0f}px）")
            return True
        el = now - self._rope_t
        if el > 1.2 and climbed < 8.0:
            # 没抓上：松 ↑ 重试一次（非阻塞，下 tick 重走 WALK），仍失败就地休息
            self._vert_up()
            try:
                h._set_vision_climb(None)
            except Exception:
                pass
            if self._rope_retry < 1:
                self._rope_retry += 1
                self.rope_phase = "WALK"
                self._set_state("REST_SEEK", "抓绳未成功 → 重试")
                return True
            self._enter_resting(now, "抓绳失败 → 就地休息")
            return True
        if el > 4.0:
            self._vert_up()
            self.on_rope = climbed >= 8.0
            self._enter_resting(now, f"上爬超时（{climbed:.0f}px）→ 原地休息")
            return True
        self._set_state("REST_SEEK", f"爬绳中 {climbed:.0f}/{self._rope_climb_px:.0f}px")
        return True

    # ------------------------------------------------------------ RESTING
    def _enter_resting(self, now: float, why: str) -> None:
        self._release_all()
        self.state = self.RESTING
        self.rest_sec = self._sample_minutes(self.cfg.rest_minutes_range)
        self.rest_end_ts = float(now) + self.rest_sec
        try:
            self.host._stuck_mark = None
            self.host._stuck_hits = 0
        except Exception:
            pass
        self.log(f"[rest] 开始休息 {self.rest_sec / 60.0:.1f}min：{why}")
        self._set_state("REST", f"休息 {self.rest_sec:.0f}s")

    def _resting_tick(self, snap, now: float) -> bool:
        h = self.host
        # 幂等全松（_release_* 只在确有按住时才发 key_up，不会 40Hz 刷串口）
        self._release_all()
        try:
            h._stuck_mark = None
            h._stuck_hits = 0
        except Exception:
            pass
        if now < self.rest_end_ts:
            self._set_state("REST", "休息中")
            return True
        if self.on_rope:
            self.state = self.EXIT
            self.exit_start = float(now)
            self._exit_jumped = False
            self.log("[rest] 休息结束 → 先下绳站回平台")
            self._set_state("REST_EXIT", "下绳")
            return True
        self._finish_rest(snap, now)
        return True

    # ------------------------------------------------------------ EXIT（脱离绳梯）
    def _exit_tick(self, snap, now: float) -> bool:
        h = self.host
        el = now - self.exit_start
        wy = float(getattr(snap, "world_y", 0.0))
        base = self._rope_start_wy
        landed = (base is not None and getattr(snap, "locate_ok", False) and wy >= float(base) - 6.0)
        if landed or (self._exit_jumped and el > 5.6):
            self._vert_up()
            try:
                h._release_moves()
                h._set_vision_climb(None)
            except Exception:
                pass
            self.on_rope = False
            self._finish_rest(snap, now)
            return True
        if el <= 4.0:
            self._vert_down("down")
            self._set_state("REST_EXIT", "按住↓下绳")
            return True
        if not self._exit_jumped:
            # 下绳超时 → 侧跳脱绳（方向 + 跳，非阻塞）
            self._vert_up()
            side = "left" if self.rng.random() < 0.5 else "right"
            h._hold_dir(side)
            self._jump()
            self._exit_jumped = True
            self.log(f"[rest] 下绳超时 → 侧跳脱绳（{side}）")
            self._set_state("REST_EXIT", "侧跳脱绳")
            return True
        if el > 4.6:
            try:
                h._release_moves()
            except Exception:
                pass
        return True

    # ------------------------------------------------------------ 恢复分支
    def _finish_rest(self, snap, now: float) -> None:
        h = self.host
        cur = None
        try:
            cur = h._platform_now(snap)
        except Exception:
            cur = None
        if self._map_mode():
            if cur is not None:
                h.home_pid = int(cur)
            self._resume(now, f"全图巡怪 → 就近恢复（平台 #{cur}）")
            return
        target = self.pre_rest_platform_id
        if target is None:
            target = getattr(h, "home_pid", None)
        _pp = [int(x) for x in ((getattr(h, "cfg", {}) or {}).get("patrol_platforms") or [])]
        if target is None and _pp:
            target = _pp[0]
        if target is None or (cur is not None and int(cur) == int(target)
                              and (not _pp or int(cur) in _pp)):
            self._resume(now, f"固定平台 → 已在原平台 #{target}")
            return
        self.state = self.RETURN
        self.return_target = int(target)
        self.return_start = float(now)
        self._return_retry_at = 0.0
        self.log(f"[rest] 固定平台模式 → 先回原平台 #{target}（当前 #{cur}）")
        self._set_state("REST_RETURN", f"→ #{target}")
        self._return_tick(snap, now)

    def _return_tick(self, snap, now: float) -> bool:
        h = self.host
        cur = None
        try:
            cur = h._platform_now(snap)
        except Exception:
            cur = None
        if cur is not None and self.return_target is not None and int(cur) == int(self.return_target):
            self._resume(now, f"已回到原平台 #{cur}")
            return True
        if now - self.return_start >= self.cfg.return_timeout_sec:
            self._resume(now, f"回原平台超时 {self.cfg.return_timeout_sec:.0f}s → 交还回位逻辑")
            return True
        if getattr(h, "path_fsm", None) is None and now >= self._return_retry_at:
            self._return_retry_at = now + 2.0
            try:
                h._release_moves()
                h.start_path(int(self.return_target))
            except Exception:
                pass
        self._set_state("REST_RETURN", f"→ #{self.return_target}")
        return True

    def _resume(self, now: float, why: str) -> None:
        h = self.host
        self._release_all()
        try:
            h._set_vision_climb(None)
        except Exception:
            pass
        self.state = self.GRIND
        self.cycles += 1
        self.seek_kind = None
        self.rope = None
        self.on_rope = False
        self.start_cycle(now)
        try:
            h._last_target_at = now
            h._stuck_mark = None
            h._stuck_hits = 0
        except Exception:
            pass
        self.log(f"[rest] 恢复打怪：{why}（下一轮 {self.next_grind_sec / 60.0:.1f}min）")
        self._set_state("IDLE", "休息结束")
