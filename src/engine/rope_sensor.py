"""rope_sensor.py - 后台绳索感知线程（C-173）

问题：`ClimbFSM._sense()` / `RopeClimber._rope_above_head()` 原来直接在控制环
（40Hz）里 `cap.capture_frame()`，与 VisionWorker 抢同一把采集锁，实测一次
阻塞到 344.51ms（`logs/grind_20261130_192740.log` 的 `tick 最大`）。

做法：把这个"抓帧 → 铭牌定位 → 绳索列扫描"搬到独立线程（默认 10Hz），
控制环只读 `.latest` 这个不可变元组（赋值是原子的，无需加锁）。

注意：本模块**不自己抓屏**，帧来自 VisionWorker 的最新帧（`vision.latest_frame()`），
避免起第二个采集器把采集锁竞争放大。

latest = (ts, anchor, rope, world, cols_head)
    anchor    : 铭牌中心（视口像素）或 None
    rope      : 目标绳索列（有 .x）或 None
    world     : (world_x, world_y) 或 None（来自快照，非阻塞）
    cols_head : 头顶绳索列列表（供 _rope_above_head 直接比较），None 表示未算
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable, Optional


@dataclass
class HeadRopeHit:
    """头顶安全 ROI 命中结果（兼容下游 `.x` 协议与 `_visual_dx` 屏幕差计算）。"""
    x: float
    score: float
    delta_x: float
    source: str = "head_roi"


class RopeSensor(threading.Thread):
    # C-337：快照锚点的最大允许时差（VisionWorker 5Hz → 0.6s 覆盖 3 帧）
    SNAP_ANCHOR_TTL_SEC = 0.6

    def __init__(self, rc, frame_fn: Callable, world_fn: Optional[Callable] = None,
                 hz: float = 10.0, log=print, snapshot_fn: Optional[Callable] = None,
                 map_id_fn: Optional[Callable] = None,
                 rope_id_fn: Optional[Callable] = None):
        super().__init__(daemon=True, name="rope-sensor")
        self.rc = rc
        self.frame_fn = frame_fn
        self.world_fn = world_fn or getattr(rc, "world_fn", None)
        # C-337：`snapshot_fn()` → VisionWorker 的最新 Snapshot（含 player_anchor）。
        self.snapshot_fn = snapshot_fn
        # C-339：当前地图 ID（用于加载该图专属绳梯模板）
        self.map_id_fn = map_id_fn
        # C-340：当前目标绳 id（精确映射时只匹配那 1 张模板）
        self.rope_id_fn = rope_id_fn
        # C-354：头顶安全 ROI 的最近一次匹配结果 (score, delta_x, ts)
        self.last_head = None
        # C-377：经过单帧高分或连续多帧共识校验后的采信结果 (score, dx, ts, reason)
        self.last_head_accepted = None
        self._head_hist = []
        self._head_min_ts = 0.0
        self._head_tpl_available = None
        self.interval = 1.0 / max(2.0, float(hz))
        self.log = log
        self.latest = None
        self.samples = 0
        self.misses = 0
        self.hits_from_snapshot = 0     # C-337：复用快照锚点的次数
        self.hits_from_cv = 0           # 回退 OpenCV 铭牌的次数
        self.cost_ms = 0.0
        self._stopped = threading.Event()

    def stop(self):
        self._stopped.set()

    def run(self):
        from src.vision.rope_vision import find_rope_columns
        self._find_cols = find_rope_columns
        self._prev_anchor = None
        self._prev_world = None
        self._force_global = False
        self._last_global_at = 0.0
        locked = 0                          # 连续"世界在动、锚点不动"的次数
        while not self._stopped.is_set():
            t0 = time.perf_counter()
            try:
                f = self.frame_fn()
                if f is not None:
                    world = None
                    if self.world_fn is not None:
                        try:
                            world = self.world_fn()
                        except Exception:
                            world = None
                    # C-201：每 3s 强制一次全局重定位，防止 prev 窗口长期粘在
                    # 一个"像铭牌"的静态物体上（真机表现：anchor 恒为 (119,750)，
                    # 而角色实际在 (730,554)，导致抓绳视觉对齐全错）。
                    if t0 - self._last_global_at > 3.0:
                        self._force_global = True
                    use_prev = not self._force_global
                    # C-337：**优先复用 VisionWorker 的 player_anchor**。
                    # 爬绳期间 OpenCV 铭牌在雪地/滚动视口下经常整段检不到（anchor=None），
                    # 而 VisionWorker 的玩家模型一直有锚点 —— 直接用它的，省一次整帧检测。
                    anchor = self._anchor_from_snapshot(t0)
                    if anchor is not None:
                        self.hits_from_snapshot += 1
                        # 仍要拿"绳列"：用复用到的锚点裁上方区域，成本与原来一致
                        rope = self._rope_near_anchor(f, anchor)
                    else:
                        _f, anchor, rope = self.rc._frame_anchor_rope(
                            frame=f, use_prev=use_prev)
                        self.hits_from_cv += 1
                    if use_prev:
                        # 锁死检测：世界坐标在动（角色在走/在爬），锚点却像素级不动
                        # → 这次命中的是静态假目标，下一帧强制全局。
                        if (anchor is not None and self._prev_anchor is not None
                                and world is not None and self._prev_world is not None):
                            dw = max(abs(float(world[0]) - float(self._prev_world[0])),
                                     abs(float(world[1]) - float(self._prev_world[1])))
                            da = max(abs(float(anchor[0]) - float(self._prev_anchor[0])),
                                     abs(float(anchor[1]) - float(self._prev_anchor[1])))
                            if dw > 40.0 and da < 3.0:
                                locked += 1
                                if locked >= 2:
                                    self._force_global = True
                                    locked = 0
                                    self.log("[sensor] 世界在动但锚点不动 → 下一帧强制全局重定位")
                            else:
                                locked = 0
                    else:
                        self._force_global = False
                        self._last_global_at = t0
                        locked = 0
                    cols_head = None
                    if anchor is not None:
                        try:
                            cols_head = list(find_rope_columns(
                                f, y1=40, y2=max(120, int(anchor[1]) - 40), min_ratio=0.25))
                        except Exception:
                            cols_head = None
                        if cols_head is None:
                            cols_head = []
                    # 第 6 项：头顶 ROI 的 (score, ΔX)（C-354）
                    self.latest = (time.perf_counter(), anchor, rope, world, cols_head,
                                   self.last_head)
                    self._prev_anchor = anchor
                    self._prev_world = world
                    self.samples += 1
                    if anchor is None:
                        self.misses += 1
                else:
                    self.misses += 1
            except Exception:
                self.misses += 1
            self.cost_ms = (time.perf_counter() - t0) * 1000.0
            rest = self.interval - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)

    # ------------------------------------------------------------ C-337 助手
    def _anchor_from_snapshot(self, now: float) -> Optional[tuple]:
        """从 VisionWorker 最新快照取 `player_anchor`（新鲜度不足则返回 None）。"""
        fn = self.snapshot_fn
        if fn is None:
            return None
        try:
            snap = fn()
        except Exception:
            return None
        if snap is None:
            return None
        pa = getattr(snap, "player_anchor", None)
        if pa is None:
            return None
        try:
            ts = float(getattr(snap, "ts", 0.0) or 0.0)
        except (TypeError, ValueError):
            return None
        if ts > 0.0 and (now - ts) > self.SNAP_ANCHOR_TTL_SEC:
            return None
        try:
            return (float(pa[0]), float(pa[1]))
        except (TypeError, ValueError, IndexError):
            return None

    HEAD_SCORE_OK = 0.70      # ≥ 此分 → 单帧高分立即采信
    HEAD_CONSENSUS_MIN_SCORE = 0.64
    HEAD_CONSENSUS_FRAMES = 2
    HEAD_CONSENSUS_MAX_JITTER_PX = 6.0
    HEAD_CONSENSUS_WINDOW_SEC = 0.60

    def clear_head_consensus(self, min_ts: Optional[float] = None) -> None:
        """清空头顶 ROI 共识历史与采信缓存（移动脉冲后防旧帧连击过冲，C-378）。"""
        self._head_hist.clear()
        self.last_head_accepted = None
        cutoff = time.perf_counter() if min_ts is None else float(min_ts)
        self._head_min_ts = max(float(getattr(self, "_head_min_ts", 0.0) or 0.0), cutoff)

    def _record_head_sample(self, score: float, ddx: float, ts: float):
        """记录头顶 ROI 采样并执行单帧高分 / 多帧共识校验（C-377 / C-378）。"""
        s_val = float(score)
        dx_val = float(ddx)
        ts_val = float(ts)
        self.last_head = (s_val, dx_val, ts_val)

        if ts_val <= float(getattr(self, "_head_min_ts", 0.0) or 0.0):
            self._head_hist.clear()
            self.last_head_accepted = None
            return None

        if s_val < float(self.HEAD_CONSENSUS_MIN_SCORE):
            self._head_hist.clear()
            self.last_head_accepted = None
            return None

        if (
            self._head_hist
            and (ts_val - float(self._head_hist[-1][0])) > float(self.HEAD_CONSENSUS_WINDOW_SEC)
        ):
            self._head_hist.clear()

        self._head_hist.append((ts_val, s_val, dx_val))
        win = float(self.HEAD_CONSENSUS_WINDOW_SEC)
        keep_n = max(int(self.HEAD_CONSENSUS_FRAMES), 3)
        self._head_hist = [
            item for item in self._head_hist[-keep_n:]
            if (ts_val - float(item[0])) <= win
        ]

        if s_val >= float(self.HEAD_SCORE_OK):
            self.last_head_accepted = (s_val, dx_val, ts_val, "high")
            return self.last_head_accepted

        k = int(self.HEAD_CONSENSUS_FRAMES)
        if len(self._head_hist) >= k:
            recent = self._head_hist[-k:]
            scores = [float(item[1]) for item in recent]
            dxs = [float(item[2]) for item in recent]
            if (
                all(sc >= float(self.HEAD_CONSENSUS_MIN_SCORE) for sc in scores)
                and (max(dxs) - min(dxs)) <= float(self.HEAD_CONSENSUS_MAX_JITTER_PX)
            ):
                avg_dx = sum(dxs) / float(len(dxs))
                self.last_head_accepted = (s_val, float(avg_dx), ts_val, "consensus")
                return self.last_head_accepted

        self.last_head_accepted = None
        return None

    def is_head_accepted(self, now: Optional[float] = None, ttl: float = 0.6) -> Optional[bool]:
        """判断最近一次头顶 ROI 样本是否已被采信（TTL 内有效）。"""
        lh = getattr(self, "last_head", None)
        if not lh:
            return None
        try:
            _sc, _dx, ts = lh
            ts_f = float(ts)
        except (TypeError, ValueError):
            return None
        if ts_f <= float(getattr(self, "_head_min_ts", 0.0) or 0.0):
            return None
        cur = time.perf_counter() if now is None else float(now)
        if (cur - ts_f) > float(ttl):
            return None
        acc = getattr(self, "last_head_accepted", None)
        if acc is not None:
            try:
                if abs(float(acc[2]) - ts_f) <= 1e-6:
                    return True
            except (TypeError, ValueError, IndexError):
                pass
        return False

    def head_accepted_dx(self, now: Optional[float] = None, ttl: float = 0.6) -> Optional[float]:
        """返回最近一次通过校验的头顶 ROI `delta_x`；未采信返回 `None`。"""
        if self.is_head_accepted(now=now, ttl=ttl) is not True:
            return None
        acc = getattr(self, "last_head_accepted", None)
        if acc is None:
            return None
        try:
            return float(acc[1])
        except (TypeError, ValueError, IndexError):
            return None

    def head_roi_match(self, frame, anchor, expect_x=None):
        """C-354：**只在头顶安全 ROI 里**做掩码匹配（不再扫远处 x=150 的杆子）。

        返回 `(score, delta_x)`；`delta_x = ladder_vp_x - feet_x`。
        """
        if frame is None or anchor is None:
            return None
        try:
            from src.vision.masked_template import match_head_roi, templates_for
            _mid = None
            if self.map_id_fn is not None:
                try:
                    _mid = int(self.map_id_fn())
                except Exception:
                    _mid = None
            _rid = None
            if self.rope_id_fn is not None:
                try:
                    _rid = self.rope_id_fn()
                except Exception:
                    _rid = None
            tpls = templates_for(_mid, rope_id=_rid, limit=3)
            if not tpls:
                self._head_tpl_available = False
                return None
            self._head_tpl_available = True
            hit = match_head_roi(frame, tpls, (float(anchor[0]), float(anchor[1])),
                                 expected_x=expect_x, threshold=0.0)
            if hit is None:
                self._head_hist.clear()
                self.last_head_accepted = None
                return None
            score, _cx, ddx = hit
            self._record_head_sample(float(score), float(ddx), time.perf_counter())
            return float(score), float(ddx)
        except Exception:
            return None

    def _rope_near_anchor(self, frame, anchor):
        """用复用的锚点扫一次上方绳列（局部 ROI + 该图专属模板）。"""
        try:
            if frame is None or anchor is None:
                return None
            y2 = max(120, int(float(anchor[1]) - 40.0))
            _mid = None
            if self.map_id_fn is not None:
                try:
                    _mid = int(self.map_id_fn())
                except Exception:
                    _mid = None
            _rid = None
            if self.rope_id_fn is not None:
                try:
                    _rid = self.rope_id_fn()
                except Exception:
                    _rid = None
            # C-354 / C-377：先做**头顶安全 ROI** 掩码匹配（单帧高分或连续多帧共识采信）；
            # 未采信再退回原来的"锚点上方整列扫描"（保旧地图兼容）。
            _head = self.head_roi_match(frame, anchor, expect_x=int(float(anchor[0])))
            _acc = getattr(self, "last_head_accepted", None)
            if _head is not None and _acc is not None:
                return HeadRopeHit(
                    x=float(anchor[0]) + float(_acc[1]),
                    score=float(_acc[0]),
                    delta_x=float(_acc[1]),
                )
            if _head is not None and float(_head[0]) >= self.HEAD_SCORE_OK:
                return HeadRopeHit(
                    x=float(anchor[0]) + float(_head[1]),
                    score=float(_head[0]),
                    delta_x=float(_head[1]),
                )
            cols = list(self._find_cols(frame, 40, y2, expect_x=int(float(anchor[0])),
                                        map_id=_mid, rope_id=_rid))
            if not cols:
                return None
            ax = float(anchor[0])
            return min(cols, key=lambda c: abs(float(getattr(c, "x", ax)) - ax))
        except Exception:
            return None

    def stats(self) -> str:
        hit = 0.0 if not self.samples else (1.0 - self.misses / max(1, self.samples)) * 100.0
        return (f"[sensor] 绳索感知 {self.samples} 次 命中={hit:.0f}% "
                f"锚点来源=快照{self.hits_from_snapshot}/CV{self.hits_from_cv} "
                f"本帧耗时={self.cost_ms:.1f}ms 周期={self.interval * 1000:.0f}ms")
