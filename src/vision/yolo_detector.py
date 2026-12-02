"""yolo_detector.py - YOLO(ONNX) 怪物 + 人物检测层（本项目自研）

职责：
  - 加载训练器产出的 `best.onnx` + `model_meta.json`
  - 单帧推理（onnxruntime，CPU 默认；可切 DML/CUDA provider）
  - 推理后按 `recognition_exclusion_regions` 丢弃 UI 误检（D-031）
  - 输出与参考包一致的 `MonsterTarget` 列表，供 CombatFSM 直接消费
  - C-186：按 `player_class_names` 把结果**再拆一路人物候选框**（`detect_split()`），
    用于 fusion 模式的 `guide_roi` 引导与重度遮挡时的兜底锚点。
    人物框只经 `player=True` 的屏蔽区过滤，**不污染** `monsters` 列表。

约定：
  - 输入 BGR uint8 帧（客户区 1366x768 或其它分辨率均可，内部 letterbox 到 imgsz）
  - 输出坐标是**视口像素**（与 `main_view_detector` 同一坐标系）
  - `last_update_ts` 用 `time.perf_counter()`，供 `is_fresh_attack_observation` 判定
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.vision.exclusion import needs_rescale, scale_regions


@dataclass
class Detection:
    class_id: int
    name: str
    score: float
    bbox: Tuple[int, int, int, int]      # x, y, w, h（视口像素）
    center: Tuple[float, float]


class DualDetector:
    """C-196：怪物模型 + 独立 player 模型的组合适配器（完全错帧调度）。

    背景：per-map 怪物模型只含怪物类，跨地图 player 模型（models/player/）只含
    `player` 类 —— 两个 ONNX 无法合并。实测（1366x768@640，Ryzen 6800H）：

      - 单 session ~42-45ms；两个 spinning session 交替会互抢核 → 各涨到 ~80ms；
      - 两边都 `allow_spinning=0` 后交替恢复 ~41ms；单 tick 双推理 ~82ms
        会击穿视觉节奏（C-180 教训）。

    因此本适配器**每次调用只跑一个模型**：`player_every=2` 时怪物/player
    严格交替（各自 ~150ms 刷新一次）；不跑的那路返回缓存（超龄则本次强制
    补跑自愈）。怪物缓存回填让 `snap.monsters` 不出现"隔帧清空"，
    CombatFSM 的 `has_target` 不会抖动。

    对 `VisionWorker` 透明：透传 `has_player_class / player_ids / player_conf /
    detect_split() / last_infer_ms` 等。player 框**只**来自 player 模型
    （主模型的 player 输出忽略，避免同框双计）。

    C-197 按需触发（`on_demand=True`，默认 False 保持旧行为）：VisionWorker 通过
    `notify_anchor(source)` 回喂锚点源——nametag* 稳定锚定期间 player 模型完全不跑
    （YOLO 槽位全让给怪物，怪物刷新率翻倍）；铭牌连续 miss ≥
    `nametag_miss_threshold`（默认 2）才切入 player 兜底；恢复锚定立即停跑。
    """

    MONSTER_MAX_AGE = 0.40
    PLAYER_MAX_AGE = 0.45   # 略大于 VisionWorker._fresh_players 的 0.35s

    def __init__(self, monster_det: "YoloDetector", player_det: "YoloDetector",
                 player_every: int = 2, on_demand: bool = False,
                 nametag_miss_threshold: int = 2) -> None:
        self.monster_det = monster_det
        self.player_det = player_det
        self.player_every = max(1, int(player_every))
        # C-197：按需触发模式。铭牌（nametag*）稳定锚定期间完全不跑 player 模型，
        # YOLO 槽位全让给怪物模型（怪物刷新率翻倍）；铭牌连续 miss 达阈值才
        # 临时触发 player 兜底（yolo/yolo_guided），恢复锚定后立即停跑。
        self.on_demand = bool(on_demand)
        self.nametag_miss_threshold = max(1, int(nametag_miss_threshold))
        self._nametag_miss = int(self.nametag_miss_threshold)   # 启动期视为未锚定 → 首轮先跑 player 引导
        self._nametag_locked = False
        self._od_fallback_ticks = 0                             # 统计：本段兜底已跑 player 的 tick 数
        self._od_fallback_count = 0                             # 统计：进入兜底状态的次数
        self._call_idx = 0
        self._monsters_cache: List[Detection] = []
        self._monsters_ts = 0.0        # 缓存内容的落帧时间（有效性）
        self._monsters_run_ts = 0.0    # 上次实际跑怪物模型的时刻（自愈判定用）
        self._players_cache: List[Detection] = []
        self._players_ts = 0.0
        self._players_run_ts = 0.0
        self._last_ms = 0.0
        self._last_split = (0, 0)
        self.names: Dict[str, str] = dict(monster_det.names)
        for k, v in player_det.names.items():
            self.names.setdefault(k, v)

    # ---- 透传属性（与 YoloDetector 对齐） ----
    @property
    def has_player_class(self) -> bool:
        return bool(self.player_det.player_ids)

    @property
    def player_ids(self) -> frozenset:
        return self.player_det.player_ids

    @property
    def player_conf(self) -> float:
        return self.player_det.player_conf

    @property
    def provider(self) -> str:
        return f"{self.monster_det.provider}+{self.player_det.provider}"

    @property
    def last_infer_ms(self) -> float:
        return self._last_ms

    @property
    def last_split(self) -> Tuple[int, int]:
        return self._last_split

    @property
    def player_infer_ms(self) -> float:
        return self.player_det.last_infer_ms

    # ---- 推理 ----
    def _age(self, ts: float) -> float:
        return time.perf_counter() - ts

    # ---- 按需触发状态机（C-197）----
    def notify_anchor(self, source: str) -> None:
        """VisionWorker 在每个锚点 tick（n%4==1）把定位结果回喂给本状态机。

        - `source` 以 `nametag` 开头（nametag_fast/nametag/nametag_hat/nametag_edge）
          → 视为稳定锚定：清零 miss 计数、置锁定位，player 模型立即停跑；
        - 其它（hat / yolo* / none）或未命中 → miss +1，达到
          `nametag_miss_threshold` 后 detect_split 自动切入 player 兜底。
        没有反馈时（如 --no-yolo、纯 patrol），miss 维持初始值 ≥ 阈值 →
        行为退化为「player 每 tick 兜底」，与旧错帧模式的安全取向一致。
        """
        s = str(source or "").strip().lower()
        if s.startswith("nametag"):
            self._nametag_locked = True
            self._nametag_miss = 0
            # 注意：不清 _od_fallback_ticks/count —— 统计由日志消费方
            # （grind_bot 周期日志）读取后自行清零，这里清会丢掉本段数据。
        else:
            self._nametag_locked = False
            self._nametag_miss += 1

    @property
    def od_stats(self) -> Dict[str, float]:
        """按需触发运行统计（run_grind 周期日志用）。"""
        return {
            "locked": 1.0 if self._nametag_locked else 0.0,
            "miss": float(self._nametag_miss),
            "fallback_count": float(self._od_fallback_count),
            "fallback_ticks": float(self._od_fallback_ticks),
        }

    def detect_split(self, frame: np.ndarray, run_ts: Optional[float] = None
                     ) -> Tuple[List[Detection], List[Detection]]:
        if frame is None or frame.size == 0:
            return [], []
        t0 = time.perf_counter()
        self._call_idx += 1
        now = time.perf_counter()
        # 「过期」按**上次运行时间**判定，而不是按缓存是否非空：player 不在画面
        # 时输出为空是有效知识，不能因此让 player 每 tick 强跑、把怪物饿死。
        # run_ts==0（从未跑过）不算超期 —— 首个 player 推理交给周期轮值，
        # 否则 every=3 时启动期会多插一次 player、打乱稳态比例。
        mon_overdue = self._monsters_run_ts > 0 and (now - self._monsters_run_ts) > self.MONSTER_MAX_AGE
        pl_overdue = self._players_run_ts > 0 and (now - self._players_run_ts) > self.PLAYER_MAX_AGE
        if self.on_demand:
            # C-197 按需触发：nametag* 锁定 → 只跑怪物（怪物刷新率翻倍）；
            # miss ≥ 阈值 → 切入 player 兜底。兜底期**同样按 player_every
            # 交替**而不是 player 每 tick 强跑——否则怪物超期自愈会与 player
            # 叠加成单 tick 双推理（实机首跑 yolo P95 84~91ms 的来源），
            # 交替后怪物 150ms 刷新、player 150ms 刷新，P95 回到单推理水平。
            # 锁定优先级最高：超期自愈也不抢跑（锚定时根本用不到 player）。
            if self._nametag_locked:
                run_player = False
                self._od_in_fallback = False   # 恢复锚定 = 兜底段结束
            else:
                _need = (self._nametag_miss >= self.nametag_miss_threshold) or pl_overdue
                run_player = _need and (pl_overdue
                                        or self._call_idx % self.player_every == 0)
                if run_player and not getattr(self, "_od_in_fallback", False):
                    self._od_in_fallback = True
                    self._od_fallback_count += 1
        else:
            run_player = (self._call_idx % self.player_every == 0) or (pl_overdue and not mon_overdue)
        monsters: List[Detection] = []
        players: List[Detection] = []
        try:
            if run_player:
                _, players = self.player_det.detect_split(frame, run_ts)
                self._players_cache = list(players)
                self._players_ts = self._players_run_ts = time.perf_counter()
                if self.on_demand:
                    self._od_fallback_ticks += 1
                # 怪物用缓存回填；怪物模型也超期未跑则本 tick 补跑（双重超期，罕见）
                if mon_overdue:
                    monsters, _ = self.monster_det.detect_split(frame, run_ts)
                    self._monsters_cache = list(monsters)
                    self._monsters_ts = self._monsters_run_ts = time.perf_counter()
                else:
                    monsters = (list(self._monsters_cache)
                                if self._age(self._monsters_ts) <= self.MONSTER_MAX_AGE else [])
            else:
                monsters, _ = self.monster_det.detect_split(frame, run_ts)
                self._monsters_cache = list(monsters)
                self._monsters_ts = self._monsters_run_ts = time.perf_counter()
                players = (list(self._players_cache)
                           if self._age(self._players_ts) <= self.PLAYER_MAX_AGE else [])
        except Exception:
            pass
        self._last_ms = (time.perf_counter() - t0) * 1000.0
        self._last_split = (len(monsters), len(players))
        return monsters, players

    def detect(self, frame: np.ndarray, run_ts: Optional[float] = None) -> List[Detection]:
        return self.detect_split(frame, run_ts)[0]


class YoloDetector:
    def __init__(
        self,
        onnx_path: str,
        meta_path: Optional[str] = None,
        imgsz: Optional[int] = None,
        conf: float = 0.35,
        iou: float = 0.45,
        device: str = "cpu",
        exclusion_regions: Optional[Sequence[Dict[str, Any]]] = None,
        max_det: int = 100,
        intra_threads: int = 0,
        allow_spinning: bool = False,
        player_class_names: Optional[Sequence[str]] = None,
        player_conf: Optional[float] = None,
        regions_base_size: Optional[Sequence[int]] = None,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = onnx_path
        self.meta_path = meta_path or os.path.join(os.path.dirname(onnx_path), "model_meta.json")
        self.imgsz = int(imgsz or 0)
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.names: Dict[str, str] = {}
        if os.path.isfile(self.meta_path):
            payload = json.load(open(self.meta_path, encoding="utf-8-sig"))
            self.names = {str(k): str(v) for k, v in (payload.get("names") or {}).items()}
        w, h = self._meta_imgsz(self.meta_path)
        # C-197：显式传入的 imgsz 优先于 meta（以前 meta [640,640] 无条件覆盖，
        # 导致 `player_infer_imgsz=416/320` 完全不生效——基准测试 45.0ms 与
        # 640 完全相同即是此因）。默认（None/0）才回落 meta，再回落 640。
        if not int(imgsz or 0) and w and h and w == h:
            self.imgsz = w
        if self.imgsz <= 0:
            self.imgsz = 640
        self.imgsz_clamped: Optional[Tuple[int, int]] = None   # (配置值, 实际生效值)

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_threads or min(8, os.cpu_count() or 4))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # C-196：默认关线程自旋。实测（Ryzen 6800H, 1366x768@640）：
        #   - 单 session：spin on/off 差异在噪声内（44.6 vs 42.8ms）；
        #   - DualDetector 两 session 交替时 spinning 互抢核 → 各涨到 ~80ms，
        #     关自旋后恢复 ~41ms。默认 False 保证组合场景不被退化。
        if not allow_spinning:
            try:
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            except Exception:
                pass
        providers = ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        dev = (device or "auto").lower()
        if dev == "auto":
            # 架构要求：CUDA → DirectML → CPU 自动降级
            if "CUDAExecutionProvider" in avail:
                dev = "cuda"
            elif "DmlExecutionProvider" in avail:
                dev = "dml"
            else:
                dev = "cpu"
        if dev.startswith("cuda") and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif dev in ("dml", "directml") and "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, so, providers=providers)
        self.provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        # C-197：固定轴模型与 imgsz 不符时，ORT 会在 run 时抛 shape 错 →
        # 启动期直接钳回会话要求值并留痕（动态轴 dim_param 不受影响）。
        try:
            _in_hw = [v for v in self.session.get_inputs()[0].shape[-2:] if isinstance(v, int)]
            if len(_in_hw) == 2 and _in_hw[0] == _in_hw[1] and self.imgsz != _in_hw[0]:
                self.imgsz_clamped = (self.imgsz, _in_hw[0])
                self.imgsz = _in_hw[0]
        except Exception:
            pass

        self.exclusion_regions = [
            r for r in (exclusion_regions or [])
            if int(r.get("w", 0)) > 0 and int(r.get("h", 0)) > 0 and bool(r.get("monster", False))
        ]
        # C-186：人物候选（只在模型真含这些类别时生效，否则 player_ids 为空 →
        # 调用方会自动退化为纯 OpenCV 链路，不报错、不影响怪物检测）。
        self.player_class_names = [str(n).strip().lower()
                                   for n in (player_class_names or []) if str(n).strip()]
        self.player_ids = self._class_ids(self.names, self.player_class_names)
        self.player_conf = float(self.conf if player_conf is None else player_conf)
        self.player_regions = [
            r for r in (exclusion_regions or [])
            if int(r.get("w", 0)) > 0 and int(r.get("h", 0)) > 0 and bool(r.get("player", False))
        ]
        # C-187：屏蔽区按帧尺寸自适应。配置是按 1366×768 标的，实际 1280×720 时
        # `bottom_bar(y=700,h=68)` 只剩 20px 有效 → 首帧按实际尺寸重算一次并缓存。
        self.regions_base_size = (tuple(int(v) for v in regions_base_size[:2])
                                  if isinstance(regions_base_size, (list, tuple))
                                  and len(regions_base_size) >= 2 else None)
        self._monster_regions_raw = [dict(r) for r in self.exclusion_regions]
        self._player_regions_raw = [dict(r) for r in self.player_regions]
        self._regions_key: Optional[tuple] = None
        self._last_ms = 0.0
        self._last_split = (0, 0)

    # ---------- 类别 ----------
    @staticmethod
    def _class_ids(names: Dict[str, str], wanted: Sequence[str]) -> frozenset:
        """把 `{"0": "monster", "1": "player"}` + `["player","hero"]` 变成 {1}。"""
        want = {str(w).strip().lower() for w in (wanted or []) if str(w).strip()}
        if not want:
            return frozenset()
        return frozenset(int(k) for k, v in (names or {}).items()
                         if str(v).strip().lower() in want)

    @property
    def has_player_class(self) -> bool:
        return bool(self.player_ids)

    # ---------- 元信息 ----------
    @staticmethod
    def _meta_imgsz(meta_path: str) -> Tuple[int, int]:
        try:
            payload = json.load(open(meta_path, encoding="utf-8-sig"))
            size = payload.get("imgsz") or []
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                return int(size[0]), int(size[1])
        except Exception:
            pass
        return 0, 0

    # ---------- 预处理 ----------
    def _letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        s = self.imgsz
        r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, np.uint8)
        top, left = (s - nh) // 2, (s - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    # ---------- 推理 ----------
    def detect(self, frame: np.ndarray, run_ts: Optional[float] = None) -> List[Detection]:
        """只返回怪物检测（向后兼容的老接口）。人物候选请用 `detect_split()`。"""
        return self.detect_split(frame)[0]

    def detect_split(self, frame: np.ndarray, run_ts: Optional[float] = None
                     ) -> Tuple[List[Detection], List[Detection]]:
        """一次推理，返回 `(monsters, players)`。

        人物框只经 `player=True` 的屏蔽区过滤，与怪物列表完全隔离；模型不含
        `player_class_names` 里任何类别时 `players` 恒为空列表（向后兼容）。
        """
        if frame is None or frame.size == 0:
            return [], []
        t0 = time.perf_counter()
        self._sync_regions(frame.shape[0], frame.shape[1])
        canvas, r, lx, ty = self._letterbox(frame)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True, crop=False)
        out = self.session.run(None, {self.input_name: blob})[0]
        pred = np.squeeze(out)
        if pred.ndim != 2:
            return [], []
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        # 向量化后处理（逐行 Python 循环在 8400 候选下会吃掉 ~30ms）
        cls_scores = pred[:, 4:]
        cids = np.argmax(cls_scores, axis=1)
        scores_arr = cls_scores[np.arange(cls_scores.shape[0]), cids]
        # 阈值取两者较小值：人物阈值可能比怪物低（默认同为 0.50/0.35 中较大者）
        thr = min(self.conf, self.player_conf) if self.player_ids else self.conf
        keep_mask = scores_arr >= thr
        if not np.any(keep_mask):
            self._last_ms = (time.perf_counter() - t0) * 1000.0
            return [], []
        rows = pred[keep_mask]
        scores_arr = scores_arr[keep_mask]
        cids = cids[keep_mask]
        xy = rows[:, :2]
        wh = rows[:, 2:4]
        x1 = (xy[:, 0] - wh[:, 0] / 2 - lx) / r
        y1 = (xy[:, 1] - wh[:, 1] / 2 - ty) / r
        bw_arr = wh[:, 0] / r
        bh_arr = wh[:, 1] / r
        boxes = np.stack([x1, y1, bw_arr, bh_arr], axis=1)
        boxes_list = boxes.tolist()
        scores_list = scores_arr.tolist()
        dets: List[Detection] = []
        players: List[Detection] = []
        idx = cv2.dnn.NMSBoxes(boxes_list, scores_list, thr, self.iou)
        keep = np.array(idx).flatten() if len(idx) else []
        for i in keep[: self.max_det]:
            x, y, w, h = [int(round(v)) for v in boxes_list[i]]
            if w <= 1 or h <= 1:
                continue
            cid = int(cids[i])
            sc = float(scores_list[i])
            name = self.names.get(str(cid), f"cls{cid}")
            det = Detection(class_id=cid, name=name, score=sc, bbox=(x, y, w, h),
                            center=(x + w / 2.0, y + h / 2.0))
            if cid in self.player_ids:
                # 人物：走 player 屏蔽区 + 独立阈值
                if sc < self.player_conf:
                    continue
                if self._excluded(x, y, w, h, self.player_regions):
                    continue
                players.append(det)
                continue
            if sc < self.conf:
                continue
            if self._excluded(x, y, w, h, self.exclusion_regions):
                continue
            dets.append(det)
        self._last_ms = (time.perf_counter() - t0) * 1000.0
        self._last_split = (len(dets), len(players))
        return dets, players

    # ---------- UI 屏蔽 ----------
    def _sync_regions(self, frame_h: int, frame_w: int) -> None:
        """按当前帧尺寸重算屏蔽区（C-187）：只在首帧/分辨率变化时算一次。"""
        raw_m = getattr(self, "_monster_regions_raw", None)
        if raw_m is None:
            return
        key = (int(frame_w), int(frame_h))
        if key == getattr(self, "_regions_key", None):
            return
        self._regions_key = key
        base = getattr(self, "regions_base_size", None)
        if not needs_rescale(key[0], key[1], base):
            self.exclusion_regions = [dict(r) for r in raw_m]
            self.player_regions = [dict(r) for r in getattr(self, "_player_regions_raw", [])]
            return
        self.exclusion_regions = scale_regions(raw_m, key[0], key[1], base)
        self.player_regions = scale_regions(getattr(self, "_player_regions_raw", []),
                                           key[0], key[1], base)

    def _excluded(self, x: int, y: int, w: int, h: int,
                  regions: Optional[Sequence[Dict[str, Any]]] = None) -> bool:
        regs = self.exclusion_regions if regions is None else regions
        if not regs:
            return False
        cx, cy = x + w / 2.0, y + h / 2.0
        area = max(1, w * h)
        for r in regs:
            rx, ry, rw, rh = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
            if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                return True
            ix1, iy1 = max(x, rx), max(y, ry)
            ix2, iy2 = min(x + w, rx + rw), min(y + h, ry + rh)
            if ix2 > ix1 and iy2 > iy1:
                if (ix2 - ix1) * (iy2 - iy1) / area >= 0.5:
                    return True
        return False

    @property
    def last_split(self) -> Tuple[int, int]:
        """最近一次 `detect_split()` 的 (怪物数, 人物数)，供日志排查。"""
        return self._last_split

    # ---------- 便于下游消费 ----------
    def detect_targets(self, frame: np.ndarray, now: Optional[float] = None) -> List[Any]:
        """转成参考包的 MonsterTarget（字段与 main_view_detector 对齐）。"""
        ts = time.perf_counter() if now is None else float(now)
        targets = []
        for d in self.detect(frame):
            try:
                from src.vision.main_view_detector import MonsterTarget
                t = MonsterTarget(
                    name=d.name,
                    bbox=d.bbox,
                    center=(int(d.center[0]), int(d.center[1])),
                    score=float(d.score),
                )
            except Exception:
                t = _FallbackTarget(name=d.name, bbox=d.bbox,
                                    center=(int(d.center[0]), int(d.center[1])),
                                    score=float(d.score))
            for attr, val in (("last_update_ts", ts), ("is_fresh_for_attack", True)):
                try:
                    setattr(t, attr, val)
                except Exception:
                    pass
            targets.append(t)
        return targets

    @property
    def last_infer_ms(self) -> float:
        return self._last_ms


@dataclass
class _FallbackTarget:
    name: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    score: float
    distance: float = 0.0
    is_in_attack_range: bool = False
    relative_direction: str = "right"
    track_id: Optional[int] = None
    last_update_ts: float = 0.0
    consecutive_full_scan_misses: int = 0
    is_fresh_for_attack: bool = False
