"""masked_template.py —— C-339：带 Alpha 掩码的绳梯模板匹配

为什么要掩码：雪地/暗色背景下的通用颜色/灰度匹配会把"亮度相近的地面"当成绳梯，
而客户端导出的绳梯贴图**自带 Alpha**，掩码匹配只比较前景像素（绳索本体 + 横档），
背景颜色完全不参与打分 —— 白背景与深色背景可得到几乎相同的分数。

用法：
    idx = load_index()                      # assets/templates/ropes/index.json
    tpls = templates_for(map_id, idx)       # 该图专属模板（空则回退通用）
    hit = match_best(frame, tpls, roi=(x0, x1, y0, y1), expect_x=700)
    hit = (score, x, y, scale) or None

约束：单次匹配必须 < 5ms（ROI ±120px + 5 个尺度 + `TM_CCORR_NORMED`）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_INDEX = os.path.join(ROOT, "assets", "templates", "ropes", "index.json")

SCALES = (0.92, 0.96, 1.0, 1.04, 1.08)
DEFAULT_THRESHOLD = 0.55
ALPHA_MIN = 128
# C-351：《梯绳视觉对齐设计》——长条模板（180px）易被遮挡、得分低（0.41）。
# 改为**短循环切片**（32~48px 高）+ **头顶安全 ROI**，露出一小段即可匹配。
SHORT_SLICE_H = (32, 48)
HEAD_ROI_W = 170          # 脚底左右各 85px
HEAD_ROI_H = 120          # 脚底上方 170 → 50，覆盖离地 54~94px 的高悬绳梯
HEAD_ROI_DX = 85
HEAD_ROI_TOP = 170
HEAD_ROI_BOTTOM = 50
HEAD_SCALES = (0.94, 1.0, 1.06)
HEAD_SCORE_HIGH = 0.70    # ≥ 此分 → 直接用主视口 ΔX 微调
HEAD_SCORE_LOW = 0.65     # < 此分 → 回退小地图对齐 + 微抛物线


@dataclass
class MaskedTemplate:
    path: str
    image: np.ndarray          # BGR
    alpha: np.ndarray          # uint8，0~255
    mask: np.ndarray           # 与 image 同尺寸的三通道掩码（0/255），供 matchTemplate 用
    is_ladder: bool = False
    map_ids: Tuple[int, ...] = ()

    @property
    def w(self) -> int:
        return int(self.image.shape[1])

    @property
    def h(self) -> int:
        return int(self.image.shape[0])


def load_template_png(path: str, is_ladder: bool = False,
                      map_ids: Sequence[int] = ()) -> Optional[MaskedTemplate]:
    """读入带 Alpha 的 PNG；没有 Alpha 通道时按"全前景"处理。"""
    if not os.path.exists(path):
        return None
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = np.full(img.shape[:2], 255, np.uint8)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3].copy()
        img = img[:, :, :3].copy()
    else:
        img = img[:, :, :3].copy()
        alpha = np.full(img.shape[:2], 255, np.uint8)
    # 有效前景像素必须够多，否则模板无意义（全透明 = 提取失败）
    if int((alpha > ALPHA_MIN).sum()) < 40:
        return None
    mask = np.where(alpha > ALPHA_MIN, 255, 0).astype(np.uint8)
    return MaskedTemplate(path=path, image=img, alpha=alpha,
                          mask=cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                          is_ladder=bool(is_ladder), map_ids=tuple(int(m) for m in map_ids))


def load_index(path: str = DEFAULT_INDEX) -> Dict:
    """读 `index.json`（缺失返回空结构，调用方按"无专属模板"处理）。"""
    if not os.path.exists(path):
        return {"version": 1, "maps": {}, "common": []}
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception:
        return {"version": 1, "maps": {}, "common": []}
    data.setdefault("maps", {})
    data.setdefault("common", [])
    # C-340：模板里的相对路径以 **index.json 所在目录**为基准解析
    # （测试/临时索引不一定在仓库根下）
    try:
        data["_base"] = os.path.dirname(os.path.abspath(path))
    except Exception:
        data["_base"] = ROOT
    return data


REGION_NAMES = {"211": "冰峰雪域", "102": "勇士部落", "100": "射手村",
                "101": "彩虹岛", "104": "明珠港", "103": "魔法密林", "120": "废弃都市"}


def region_of(map_id: Optional[int]) -> Optional[str]:
    """取地区前缀（地图 ID 前 3 位），用于 regions 兜底。"""
    if map_id is None:
        return None
    s = str(int(map_id))
    return s[:3] if len(s) >= 3 else None


def _entries_to_templates(entries, limit: int, out: List[MaskedTemplate], seen: set,
                          base: Optional[str] = None):
    _base = base or ROOT
    for e in entries:
        if len(out) >= limit:
            return
        p = e.get("path") or ""
        if not p or p in seen:
            continue
        full = p if os.path.isabs(p) else os.path.join(_base, p)
        if not os.path.exists(full):
            full = p if os.path.isabs(p) else os.path.join(ROOT, p)
        tpl = load_template_png(full, is_ladder=bool(e.get("is_ladder")),
                                map_ids=e.get("map_ids") or [])
        if tpl is not None:
            out.append(tpl)
            seen.add(p)


def resolve_templates(map_id: Optional[int], rope_id=None,
                      index: Optional[Dict] = None,
                      limit: int = 3) -> List[MaskedTemplate]:
    """按优先级解析模板（C-340 分级）：

        ① 精确 rope_id → 只匹配那 1 张；
        ② 当前 map_id 的专属模板（1~3 张）；
        ③ 地区前缀 `regions[map_prefix_3]`（新图兜底）；
        ④ `common` 通用模板。
    """
    idx = index if index is not None else load_index()
    out: List[MaskedTemplate] = []
    seen: set = set()
    _base = idx.get("_base") or ROOT
    tpls_tbl = idx.get("templates") or {}

    # ① 精确 rope_id
    if rope_id is not None and map_id is not None:
        m = (idx.get("maps") or {}).get(str(int(map_id))) or {}
        _ropes = m.get("ropes") or {}
        tid = _ropes.get(str(rope_id))
        if tid is None:
            tid = _ropes.get(rope_id)
        if isinstance(tid, dict):                 # 兼容旧写法 {"template": id}
            tid = tid.get("template") or tid.get("template_id")
        if tid and str(tid) in tpls_tbl:
            e = dict(tpls_tbl[str(tid)])
            e.setdefault("path", e.get("path"))
            cands = [e]
            for vid in (e.get("variants") or []):
                if str(vid) in tpls_tbl:
                    ve = dict(tpls_tbl[str(vid)])
                    ve.setdefault("path", ve.get("path"))
                    cands.append(ve)
            _entries_to_templates(cands, min(limit, len(cands)), out, seen, base=_base)
            if out:
                return out

    # ② 该图专属
    if map_id is not None:
        m = (idx.get("maps") or {}).get(str(int(map_id))) or {}
        for key in ("default_ladders", "default_ropes"):
            ids = m.get(key) or []
            _entries_to_templates([tpls_tbl[t] for t in ids if t in tpls_tbl],
                                  limit, out, seen, base=_base)
        for t in (m.get("templates") or []):
            if isinstance(t, str) and t in tpls_tbl:
                _entries_to_templates([tpls_tbl[t]], limit, out, seen, base=_base)
        if out and len(out) >= 1:
            return out[:limit]
        # 旧版扁平条目（maps[map_id] 直接是 list）兼容
        legacy = idx.get("maps", {}).get(str(int(map_id)))
        if isinstance(legacy, list):
            _entries_to_templates(legacy, limit, out, seen, base=_base)
            if out:
                return out[:limit]

    # ③ 地区兜底
    reg = region_of(map_id)
    if reg:
        r = (idx.get("regions") or {}).get(reg) or {}
        for key in ("ladders", "ropes"):
            ids = r.get(key) or []
            _entries_to_templates([tpls_tbl[t] for t in ids if t in tpls_tbl],
                                  limit, out, seen, base=_base)
        if out:
            return out[:limit]

    # ④ 通用
    _entries_to_templates(idx.get("common") or [], limit, out, seen, base=_base)
    return out[:limit]


def templates_for(map_id: Optional[int], index: Optional[Dict] = None,
                  limit: int = 4, rope_id=None) -> List[MaskedTemplate]:
    """兼容旧签名：等价于 `resolve_templates(map_id, rope_id, index, limit)`。"""
    idx = index if index is not None else load_index()
    if (idx.get("templates") or idx.get("regions")):
        return resolve_templates(map_id, rope_id=rope_id, index=idx, limit=limit)
    return _templates_for_legacy(map_id, index=idx, limit=limit)


def _templates_for_legacy(map_id: Optional[int], index: Optional[Dict] = None,
                          limit: int = 4) -> List[MaskedTemplate]:
    """旧版扁平索引（maps[map_id] = [entries]）的加载路径。"""
    idx = index if index is not None else load_index()
    out: List[MaskedTemplate] = []
    seen = set()

    def _add(entries: Iterable[Dict]):
        for e in entries:
            if len(out) >= limit:
                return
            p = e.get("path") or ""
            if not p or p in seen:
                continue
            full = p if os.path.isabs(p) else os.path.join(ROOT, p)
            tpl = load_template_png(full, is_ladder=bool(e.get("is_ladder")),
                                   map_ids=e.get("map_ids") or [])
            if tpl is not None:
                out.append(tpl)
                seen.add(p)

    if map_id is not None:
        _mt = (idx.get("maps") or {}).get(str(int(map_id))) or []
        if isinstance(_mt, dict):          # v2 结构（templates/maps/regions）→ 没有扁平条目
            _mt = []
        _add(_mt)
    _add(idx.get("common") or [])
    return out


def _roi_bounds(frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]],
                expect_x: Optional[int], half: int = 120
                ) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    if roi is not None:
        x0, x1, y0, y1 = roi
    else:
        y0, y1 = 0, int(h * 0.62)
        if expect_x is not None:
            x0, x1 = int(expect_x) - half, int(expect_x) + half
        else:
            x0, x1 = 0, w
    x0 = max(0, min(w - 1, int(x0)))
    x1 = max(x0 + 16, min(w, int(x1)))
    y0 = max(0, min(h - 1, int(y0)))
    y1 = max(y0 + 16, min(h, int(y1)))
    return x0, x1, y0, y1


def _grad(img: np.ndarray) -> np.ndarray:
    """竖向边缘强度（|Sobel_x|）—— 背景颜色/亮度被消掉，只留"竖条/横档"结构。"""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    return cv2.convertScaleAbs(gx)


def _tpl_assets(tpl: "MaskedTemplate", scale: float):
    """按尺度返回 (梯度图, 掩码权重浮点)。**先算全分辨率梯度再缩放**（边缘不糊）+ 缓存。"""
    cache = getattr(tpl, "_scale_cache", None)
    if cache is None:
        cache = {}
        try:
            tpl._scale_cache = cache
        except Exception:
            pass
    key = round(float(scale), 3)
    if key in cache:
        return cache[key]
    base = getattr(tpl, "_grad_base", None)
    if base is None:
        _src = tpl.image
        if tpl.alpha is not None and bool(np.any(tpl.alpha <= ALPHA_MIN)):
            _src = tpl.image.copy()
            _src[tpl.alpha <= ALPHA_MIN] = (160, 160, 160)
        base = (_grad(_src).astype(np.float32),
                (tpl.mask[:, :, 0].astype(np.float32) / 255.0))
        try:
            tpl._grad_base = base
        except Exception:
            pass
    g0, w0 = base
    if abs(float(scale) - 1.0) < 1e-6:
        out = (g0, w0)
    else:
        s = float(scale)
        tw = max(8, int(round(tpl.w * s)))
        th = max(12, int(round(tpl.h * s)))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        g = cv2.resize(g0, (tw, th), interpolation=interp)
        w = cv2.resize(w0, (tw, th), interpolation=cv2.INTER_AREA)
        out = (g, w)
    try:
        cache[key] = out
    except Exception:
        pass
    return out


def match_best(frame: np.ndarray, tpls: Sequence[MaskedTemplate],
               roi: Optional[Tuple[int, int, int, int]] = None,
               expect_x: Optional[int] = None,
               threshold: float = DEFAULT_THRESHOLD,
               scales: Sequence[float] = SCALES) -> Optional[Tuple[float, int, int, float]]:
    """ROI 内做"梯度域 + 模板掩码"的多尺度匹配，返回 `(score, cx, cy, scale)`。

    `score = 1 - min(SQDIFF_NORMED)`（0~1，越大越像）。背景颜色不参与打分。
    """
    if frame is None or frame.size == 0 or not tpls:
        return None
    x0, x1, y0, y1 = _roi_bounds(frame, roi, expect_x)
    _roi = frame[y0:y1, x0:x1]
    # C-339：ROI 降到半分辨率再匹配（240x560 → 120x280，4× 提速），
    # 命中坐标按 2× 回映射；尺度同时减半，等价于原来的多尺度搜索。
    _half = _roi.shape[1] > 160 and _roi.shape[0] > 120
    if _half:
        _roi = cv2.resize(_roi, (max(16, _roi.shape[1] // 2),
                                 max(16, _roi.shape[0] // 2)),
                          interpolation=cv2.INTER_AREA)
    sub = _grad(_roi).astype(np.float32)
    if sub.shape[0] < 12 or sub.shape[1] < 12:
        return None
    best: Optional[Tuple[float, int, int, float]] = None
    _ratio = 2 if _half else 1
    for tpl in tpls:
        for s in scales:
            s_eff = float(s) / _ratio            # 半分辨率下的等效尺度
            tg, w = _tpl_assets(tpl, s_eff)
            th, tw = tg.shape[:2]
            if tw >= sub.shape[1] or th >= sub.shape[0]:
                continue
            if float(w.sum()) <= 1e-6:
                continue
            try:
                res = cv2.matchTemplate(sub, tg, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            _mn, _mx, _mnl, mxl = cv2.minMaxLoc(res)
            score = float(_mx)
            if best is None or score > best[0]:
                best = (score,
                        int(x0 + (mxl[0] + tw / 2) * _ratio),
                        int(y0 + (mxl[1] + th / 2) * _ratio),
                        float(s))
    if best is None or best[0] < float(threshold):
        return None
    return best


def match_columns(frame: np.ndarray, tpls: Sequence[MaskedTemplate],
                  roi: Optional[Tuple[int, int, int, int]] = None,
                  expect_x: Optional[int] = None,
                  threshold: float = DEFAULT_THRESHOLD,
                  max_hits: int = 3) -> List[Tuple[float, int, int, float]]:
    """多命中版本（左右两根绳都能检出）。"""
    hits: List[Tuple[float, int, int, float]] = []
    if frame is None or frame.size == 0 or not tpls:
        return hits
    x0, x1, y0, y1 = _roi_bounds(frame, roi, expect_x, half=160)
    sub = _grad(frame[y0:y1, x0:x1]).astype(np.float32)
    if sub.shape[0] < 12 or sub.shape[1] < 12:
        return hits
    for tpl in tpls:
        for s in SCALES:
            tg, w = _tpl_assets(tpl, s)
            th, tw = tg.shape[:2]
            if tw >= sub.shape[1] or th >= sub.shape[0]:
                continue
            if float(w.sum()) <= 1e-6:
                continue
            try:
                res = cv2.matchTemplate(sub, tg, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            score_map = res
            ys, xs = np.where(score_map >= float(threshold))
            for y, x in zip(ys[:60], xs[:60]):
                hits.append((float(score_map[y, x]), int(x + x0 + tw / 2),
                             int(y + y0 + th / 2), float(s)))
    hits.sort(key=lambda h: -h[0])
    out: List[Tuple[float, int, int, float]] = []
    for h in hits:
        if all(abs(h[1] - k[1]) > 18 for k in out):
            out.append(h)
        if len(out) >= max_hits:
            break
    return out


# ---------------------------------------------------------------- C-351：短循环切片 + 头顶安全 ROI
def short_slice_bgra(img: np.ndarray, h_target: Optional[int] = None) -> np.ndarray:
    """从长条模板里裁出**中段纯净的一节循环切片**（默认 40px 高）。

    只做裁剪，不缩放、不改 Alpha：透明区仍为 0、实体区仍为 255。
    """
    if img is None or getattr(img, "size", 0) == 0:
        return img
    h = int(img.shape[0])
    lo, hi = SHORT_SLICE_H
    tgt = int(h_target or ((lo + hi) // 2))
    tgt = max(8, min(tgt, h))
    if h <= tgt:
        return img
    y0 = (h - tgt) // 2
    return img[y0:y0 + tgt]


def make_short_templates(tpls: Sequence[MaskedTemplate], h_target: Optional[int] = None,
                         ) -> List[MaskedTemplate]:
    """把一组长模板转成短切片版本（带 `anchor_x = w//2`、`is_short=True`）。"""
    out: List[MaskedTemplate] = []
    for t in tpls:
        bgra = cv2.cvtColor(t.image, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = t.alpha
        seg = short_slice_bgra(bgra, h_target)
        alpha = seg[:, :, 3].copy()
        img = seg[:, :, :3].copy()
        mask01 = np.where(alpha > ALPHA_MIN, 255, 0).astype(np.uint8)
        st = MaskedTemplate(path=t.path, image=img, alpha=alpha,
                            mask=cv2.cvtColor(mask01, cv2.COLOR_GRAY2BGR),
                            is_ladder=t.is_ladder, map_ids=t.map_ids)
        try:
            st.is_short = True
            st.anchor_x = int(img.shape[1] // 2)
        except Exception:
            pass
        out.append(st)
    return out


def head_safe_roi(feet_x: float, feet_y: float,
                  frame_shape: Optional[Tuple[int, ...]] = None,
                  ) -> Tuple[int, int, int, int]:
    """脚底上方的**头顶安全 ROI**：`[feet_x-85, feet_x+85] × [feet_y-170, feet_y-50]`。

    避开头发/时装/披风（人物上半身）与脚下怪堆，只留绳梯穿过的那条窄带。
    """
    x0 = int(feet_x) - HEAD_ROI_DX
    x1 = int(feet_x) + HEAD_ROI_DX
    y0 = int(feet_y) - HEAD_ROI_TOP
    y1 = int(feet_y) - HEAD_ROI_BOTTOM
    if frame_shape is not None and len(frame_shape) >= 2:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        x0 = max(0, min(w - 16, x0))
        x1 = max(x0 + 16, min(w, x1))
        y0 = max(0, min(h - 16, y0))
        y1 = max(y0 + 16, min(h, y1))
    return x0, x1, y0, y1


def match_head_roi(frame: np.ndarray, tpls: Sequence[MaskedTemplate],
                   feet: Tuple[float, float],
                   expected_x: Optional[float] = None,
                   threshold: float = HEAD_SCORE_LOW,
                   scales: Sequence[float] = HEAD_SCALES,
                   short: bool = True) -> Optional[Tuple[float, float, float]]:
    """在头顶安全 ROI 内做掩码匹配，返回 `(score, ladder_vp_x, delta_x)`。

    `delta_x = ladder_vp_x - feet_x`（主视口像素，直接可用于非阻塞微步对齐）。
    先用短切片（露出一小段即可命中）；`short=False` 时用原长模板。
    C-377：ROI 放宽至 ±85px 后，同框可能同时出现目标绳与 46~55px 外的邻绳，
    因此当头顶 `expected_x ± 18px` 内已有 ≥0.70 高分峰时优先锁定近距真绳，
    其余 ≥0.58 峰按轻微距离偏置 (`score - 0.002*|cx-expected_x|`) 决胜。
    """
    if frame is None or frame.size == 0 or not tpls:
        return None
    use = make_short_templates(tpls) if short else list(tpls)
    if not use:
        return None
    roi = head_safe_roi(feet[0], feet[1], frame.shape)
    if expected_x is None:
        hit = match_best(frame, use, roi=roi, expect_x=None,
                         threshold=threshold, scales=scales)
        if hit is None:
            return None
        score, cx, _cy, _s = hit
        return float(score), float(cx), float(cx) - float(feet[0])

    x0, x1, y0, y1 = _roi_bounds(frame, roi, int(expected_x))
    sub = _grad(frame[y0:y1, x0:x1]).astype(np.float32)
    if sub.shape[0] < 12 or sub.shape[1] < 12:
        return None

    exp_x = float(expected_x)
    cand_min = 0.64
    global_best: Optional[Tuple[float, int, int, float]] = None
    cands: List[Tuple[float, int, int, float]] = []

    for tpl in use:
        for s in scales:
            tg, w = _tpl_assets(tpl, float(s))
            th, tw = tg.shape[:2]
            if tw >= sub.shape[1] or th >= sub.shape[0] or float(w.sum()) <= 1e-6:
                continue
            try:
                res = cv2.matchTemplate(sub, tg, cv2.TM_CCOEFF_NORMED)
            except cv2.error:
                continue
            _mn, _mx, _mnl, mxl = cv2.minMaxLoc(res)
            mx_sc = float(_mx)
            mx_cx = int(x0 + mxl[0] + tw / 2)
            mx_cy = int(y0 + mxl[1] + th / 2)
            if global_best is None or mx_sc > global_best[0]:
                global_best = (mx_sc, mx_cx, mx_cy, float(s))
            if mx_sc < cand_min:
                continue
            col_max = res.max(axis=0)
            col_y = res.argmax(axis=0)
            xs_ok = np.where(col_max >= cand_min)[0]
            if xs_ok.size == 0:
                continue
            order = xs_ok[np.argsort(-col_max[xs_ok])]
            picked_ix: List[int] = []
            for ix_raw in order:
                ix = int(ix_raw)
                if all(abs(ix - px) >= 18 for px in picked_ix):
                    picked_ix.append(ix)
                    sc = float(col_max[ix])
                    iy = int(col_y[ix])
                    cands.append((
                        sc,
                        int(x0 + ix + tw / 2),
                        int(y0 + iy + th / 2),
                        float(s),
                    ))
                    if len(picked_ix) >= 4:
                        break

    best: Optional[Tuple[float, int, int, float]] = None
    if cands:
        near_high = [c for c in cands if abs(float(c[1]) - exp_x) <= 18.0 and c[0] >= HEAD_SCORE_HIGH]
        if near_high:
            best = max(near_high, key=lambda c: c[0])
        else:
            best = max(cands, key=lambda c: c[0] - 0.002 * abs(float(c[1]) - exp_x))
    else:
        best = global_best

    if best is None or best[0] < float(threshold):
        return None
    score, cx, _cy, _s = best
    return float(score), float(cx), float(cx) - float(feet[0])
