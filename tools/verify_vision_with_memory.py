"""verify_vision_with_memory.py - 视觉 ↔ 内存真值对账 + 自动标定建议（仅本地验收用）

做的事
------
按 `config.json` 起一套**只读**管线（窗口采集 → 小地图定位 → 铭牌锚点 → 平台判定），
同时用 `tools/beidou_mem_reader.py` 读一帧内存真值，逐样本写 JSONL，跑完打印统计与
`config.json` 的偏移建议。

> 严格边界（D-132）：本脚本只在 `tools/` 下、只读内存；
> **不发送任何按键、不写 config.json、不进入 src/ 主挂机链路。**

字段约定
--------
 ``dx = vis_world_x - mem_x`` / ``dy = vis_world_y - mem_y``
视觉 `vis_world_y` 是**黄点（身体中心）**的世界 y，而内存 `mem_y` 是**脚底**，
因此静止时 `dy` 应约为 `-foot_offset_px`（当前 45 → 期望 ≈ -45）。

用法
----
    # 静止 30s（先站着不动，最干净的标定）
    .venv\\Scripts\\python.exe tools\\verify_vision_with_memory.py --duration 30 --hz 10

    # 走动 60s（看动态误差 / 丢锁率）
    .venv\\Scripts\\python.exe tools\\verify_vision_with_memory.py --duration 60 --hz 20 \\
        --out logs/mem_verify_move.jsonl

    # 只连内存不采视觉（快速确认偏移表是否对得上当前客户端）
    .venv\\Scripts\\python.exe tools\\verify_vision_with_memory.py --duration 5 --hz 2
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

BIG_JUMP_PX = 30.0          # 大跳变阈值
MOVE_EPS_PX = 1.0           # |Δmem| > 1px 判为移动


# --------------------------------------------------------------------------
# 统计工具（纯函数，离线单测直接 import）
# --------------------------------------------------------------------------
def p95(values: Sequence[float]) -> float:
    s = sorted(float(v) for v in values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return s[idx]


def describe(values: Sequence[float]) -> dict:
    s = [float(v) for v in values if v is not None]
    if not s:
        return {"n": 0}
    return {
        "n": len(s),
        "mean": statistics.fmean(s),
        "median": statistics.median(s),
        "p95": p95(s),
        "max": max(s),
    }


def compute_is_moving(rows: List[dict], eps: float = MOVE_EPS_PX) -> List[dict]:
    """就地填 `is_moving`：相邻样本 |Δmem_x|>eps 或 |Δmem_y|>eps 视为移动。

    第一个样本没有前值 → `is_moving=None`（统计时跳过，不当作静止）。
    """
    prev = None
    for row in rows:
        mx, my = row.get("mem_x"), row.get("mem_y")
        if mx is None or my is None:
            row["is_moving"] = None
            prev = None
            continue
        if prev is None:
            row["is_moving"] = None
        else:
            row["is_moving"] = bool(abs(mx - prev[0]) > eps or abs(my - prev[1]) > eps)
        prev = (mx, my)
    return rows


def _group_metrics(rows: Sequence[dict]) -> dict:
    both = [r for r in rows if r.get("dx") is not None and r.get("dy") is not None]
    dx = [abs(r["dx"]) for r in both]
    dy = [abs(r["dy"]) for r in both]
    return {
        "n": len(rows),
        "n_with_err": len(both),
        "abs_dx": describe(dx),
        "abs_dy": describe(dy),
        "signed_dx_median": statistics.median([r["dx"] for r in both]) if both else None,
        "signed_dy_median": statistics.median([r["dy"] for r in both]) if both else None,
    }


def summarize(rows: Sequence[dict], big_jump_px: float = BIG_JUMP_PX) -> dict:
    total = len(rows)
    valid = [r for r in rows if r.get("mem_x") is not None and r.get("vis_world_x") is not None]
    static = [r for r in valid if r.get("is_moving") is False]
    moving = [r for r in valid if r.get("is_moving") is True]
    unknown = [r for r in valid if r.get("is_moving") is None]

    lost = [r for r in rows if r.get("vis_world_x") is None]
    plat_none = [r for r in rows
                 if r.get("vis_world_x") is not None and r.get("platform_id") is None]
    # `dy` 有一个**系统性**固定分量（≈ -foot_offset_px），直接拿 |dy|>30 判定会把
    # 每一帧都算成大跳变。因此 dy 的跳变按"相对静止中位偏移"来算，dx 仍按绝对值
    # （dx 的期望值是 0）。
    static_dy = [float(r["dy"]) for r in valid
                 if r.get("is_moving") is False and r.get("dy") is not None]
    if len(static_dy) >= 3:
        dy_center, dy_center_src = statistics.median(static_dy), "static"
    else:
        # 全程都在动（或静止样本太少）：退回全体中位数。dx 的绝对值判定不受影响，
        # 这里只是给 dy 一个"固定偏移"的参照，避免把 -45px 的固有偏移全算成跳变。
        all_dy = [float(r["dy"]) for r in valid if r.get("dy") is not None]
        dy_center = statistics.median(all_dy) if all_dy else 0.0
        dy_center_src = "all" if all_dy else "none"
    big = [r for r in valid
           if (r.get("dx") is not None and abs(r["dx"]) > big_jump_px)
           or (r.get("dy") is not None and abs(r["dy"] - dy_center) > big_jump_px)]
    mem_bad = [r for r in rows if not r.get("mem_ok", False)]
    map_mismatch = [r for r in rows
                    if r.get("mem_map_id") is not None and r.get("target_map") is not None
                    and int(r["mem_map_id"]) != int(r["target_map"])]

    # 按 anchor_source 分组
    by_source: Dict[str, List[dict]] = {}
    for r in valid:
        by_source.setdefault(str(r.get("anchor_source") or "none"), []).append(r)
    src_stats = {}
    for name, group in sorted(by_source.items(), key=lambda kv: -len(kv[1])):
        m = _group_metrics(group)
        src_stats[name] = {
            "n": m["n"], "n_with_err": m["n_with_err"],
            "abs_dx_median": m["abs_dx"].get("median"),
            "abs_dx_mean": m["abs_dx"].get("mean"),
            "abs_dy_median": m["abs_dy"].get("median"),
            "abs_dy_mean": m["abs_dy"].get("mean"),
            "abs_dy_p95": m["abs_dy"].get("p95"),
        }

    def rate(n: int) -> Optional[float]:
        return (float(n) / total) if total else None

    return {
        "total": total,
        "valid": len(valid),
        "static": _group_metrics(static),
        "moving": _group_metrics(moving),
        "unknown_motion": len(unknown),
        "all": _group_metrics(valid),
        "dy_center": dy_center,
        "dy_center_source": dy_center_src,
        "lost": len(lost), "lost_rate": rate(len(lost)),
        "platform_none": len(plat_none), "platform_none_rate": rate(len(plat_none)),
        "big_jump": len(big), "big_jump_rate": rate(len(big)),
        "mem_bad": len(mem_bad), "mem_bad_rate": rate(len(mem_bad)),
        "map_mismatch": len(map_mismatch),
        "anchor_sources": src_stats,
        "locate_paths": _count_by(rows, "locate_path"),
    }


def _count_by(rows: Sequence[dict], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def suggest_offsets(rows: Sequence[dict], cfg: dict) -> dict:
    """按静止帧的中间值偏差给出两个偏移的建议值（只建议，不改配置）。

    * `foot_offset_px`：静止时 `dy = vis_world_y - mem_y ≈ -foot_offset`，
      故建议值 = `-median(dy)`。
    * `player_hat_to_feet`：**不给建议**。`vis_anchor_y` 是屏幕 y、`mem_y` 是世界 y，
      相减得到的差值里混着随镜头变化的常量（真机实测 +242px），反推会得到
      hat_to_feet=0 这种荒谬值。该参数只能在屏幕空间用同帧「帽底→脚底」样本标定。
    """
    cur_foot = float(cfg.get("foot_offset_px", 45) or 45)
    cur_h2f = float(cfg.get("player_hat_to_feet", 38) or 38)

    static = [r for r in rows
              if r.get("is_moving") is False
              and r.get("vis_world_y") is not None and r.get("mem_y") is not None]
    out: dict = {
        "samples_static": len(static),
        "foot_offset_px": {"current": cur_foot, "suggest": None, "delta": None,
                           "median_dy": None, "note": ""},
        "player_hat_to_feet": {"current": cur_h2f, "suggest": None, "delta": None,
                               "median_anchor_residual": None, "note": ""},
        "nametag_anchor_residual_median": None,
    }

    if len(static) >= 5:
        dy = [float(r["dy"]) for r in static if r.get("dy") is not None]
        med = statistics.median(dy)
        out["foot_offset_px"]["median_dy"] = med
        raw = -med
        new = float(max(20, min(80, int(round(raw)))))
        out["foot_offset_px"]["suggest"] = new
        out["foot_offset_px"]["delta"] = new - cur_foot
        note = ""
        if not (15.0 <= abs(med) <= 90.0):     # 期望量级 ≈ 20~80px
            note = "dy 中位数超出合理量级，先确认内存基址/地图是否匹配，别急着改配置"
        elif abs(new - cur_foot) < 2.0:
            note = "与当前值基本一致，无需调整"
        out["foot_offset_px"]["note"] = note
    else:
        out["foot_offset_px"]["note"] = f"静止样本不足（{len(static)} < 5），请站着不动重测"

    hat = [r for r in static
           if str(r.get("anchor_source")) == "hat"
           and r.get("vis_anchor_y") is not None and r.get("mem_y") is not None]
    if len(hat) >= 5:
        # 坐标系统一（C-191）：`vis_anchor_y` 是**屏幕** y，`mem_y` 是**世界** y，
        # 两者相差一个随镜头位置变化的常量（104040000 实测就是 +242px）。直接相减
        # 得到的"残差"里混着镜头常量，反推出的 hat_to_feet 会是 0 这种荒谬值。
        # 真机 777 样本那次就踩到了（见 C-191 记录），这里改成只诊断、不建议。
        resid = [float(r["vis_anchor_y"]) - float(r["mem_y"]) for r in hat]
        med = statistics.median(resid)
        out["player_hat_to_feet"]["median_anchor_residual"] = med
        out["player_hat_to_feet"]["residual_space"] = "screen_y - world_y（含镜头常量）"
        out["player_hat_to_feet"]["note"] = (
            f"无法从内存真值反推：vis_anchor_y 是屏幕坐标、mem_y 是世界坐标，"
            f"本批残差中位 {med:+.0f}px 其实是镜头常量，不能拿来改 hat_to_feet。"
            f"该值只能在屏幕空间用同帧「帽底→脚底」样本标定（待补采集）")
    else:
        out["player_hat_to_feet"]["note"] = (
            f"帽子兜底样本不足（{len(hat)} < 5）：铭牌正常时不会走帽子，"
            f"可遮挡铭牌后重测")

    nt = [r for r in static
          if str(r.get("anchor_source")).startswith("nametag")
          and r.get("vis_anchor_y") is not None and r.get("mem_y") is not None]
    if nt:
        out["nametag_anchor_residual_median"] = statistics.median(
            [float(r["vis_anchor_y"]) - float(r["mem_y"]) for r in nt])
    return out


def _fmt(v, nd: int = 1, width: int = 0) -> str:
    s = "-" if v is None else f"{v:.{nd}f}"
    return s.rjust(width) if width else s


def _dwidth(text: str) -> int:
    """终端显示宽度（中文按 2 列），用于让表头和数据对齐。"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align: str = "right") -> str:
    pad = max(0, width - _dwidth(text))
    if align == "left":
        return text + " " * pad
    if align == "center":
        left = pad // 2
        return " " * left + text + " " * (pad - left)
    return " " * pad + text


def _table(header: List[str], rows: List[List[str]], aligns: List[str]) -> List[str]:
    widths = [_dwidth(h) + 2 for h in header]      # +2 列间距
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _dwidth(cell) + 2)
    out = ["".join(_pad(h, widths[i], aligns[i]) for i, h in enumerate(header))]
    out.append("-" * sum(widths))
    for row in rows:
        out.append("".join(_pad(c, widths[i], aligns[i]) for i, c in enumerate(row)))
    return out


def format_report(summary: dict, suggestions: dict, cfg: dict, out_path: str) -> str:
    lines: List[str] = []
    add = lines.append
    add("=" * 78)
    add("视觉 ↔ 内存真值对账报告")
    add("=" * 78)
    add(f"样本总数 {summary['total']}  可用 {summary['valid']}  "
        f"（静止 {summary['static']['n']} / 移动 {summary['moving']['n']} / "
        f"运动未判定 {summary['unknown_motion']}）")
    add(f"输出文件 {out_path}")
    add("")
    add("误差定义：dx = vis_world_x - mem_x，dy = vis_world_y - mem_y"
        "（静止期望 dy ≈ -foot_offset_px）")
    add(f"dy 基准（静止中位）= {_fmt(summary.get('dy_center'), 1)}px"
        f"[{summary.get('dy_center_source', '-')}]；"
        f"大跳变判定：|dx|>{BIG_JUMP_PX:.0f} 或 |dy-基准|>{BIG_JUMP_PX:.0f}")
    add("")
    head = ["分组", "n", "|dx|均值", "|dx|中位", "|dx|P95", "|dx|最大",
            "|dy|均值", "|dy|中位", "|dy|P95", "|dy|最大"]
    trows: List[List[str]] = []
    for label, key in (("静止", "static"), ("移动", "moving"), ("合计", "all")):
        g = summary[key]
        if not g["n_with_err"]:
            trows.append([label, str(g["n"]), "无有效误差样本", "", "", "", "", "", "", ""])
            continue
        ax, ay = g["abs_dx"], g["abs_dy"]
        trows.append([label, str(g["n"]),
                      _fmt(ax["mean"]), _fmt(ax["median"]), _fmt(ax["p95"]), _fmt(ax["max"]),
                      _fmt(ay["mean"]), _fmt(ay["median"]), _fmt(ay["p95"]), _fmt(ay["max"])])
    lines.extend(_table(head, trows,
                        ["left", "right", "right", "right", "right", "right",
                         "right", "right", "right", "right"]))
    add("")
    add("有符号中位数：静止 dx=%s dy=%s ｜ 移动 dx=%s dy=%s" % (
        _fmt(summary["static"]["signed_dx_median"]),
        _fmt(summary["static"]["signed_dy_median"]),
        _fmt(summary["moving"]["signed_dx_median"]),
        _fmt(summary["moving"]["signed_dy_median"])))
    add("")
    add("【健康度】")
    add(f"  视觉丢锁       {summary['lost']:>5} 次 "
        f"({_fmt((summary['lost_rate'] or 0) * 100, 1)}%)")
    add(f"  平台识别为 None {summary['platform_none']:>5} 次 "
        f"({_fmt((summary['platform_none_rate'] or 0) * 100, 1)}%)")
    add(f"  大跳变 >{BIG_JUMP_PX:.0f}px   {summary['big_jump']:>5} 次 "
        f"({_fmt((summary['big_jump_rate'] or 0) * 100, 1)}%)"
        f"（dy 按'相对基准 {_fmt(summary.get('dy_center'), 1)}px'算）")
    add(f"  内存读取失败   {summary['mem_bad']:>5} 次 "
        f"({_fmt((summary['mem_bad_rate'] or 0) * 100, 1)}%)")
    if summary["map_mismatch"]:
        add(f"  ⚠ 地图 ID 不一致 {summary['map_mismatch']} 次：内存地图与 --map 不符，"
            f"误差统计无意义")
    if summary["locate_paths"]:
        add(f"  定位路径       {summary['locate_paths']}")
    add("")
    add("【按 anchor_source 分组】")
    src = summary["anchor_sources"]
    if not src:
        add("  （无有效样本）")
    else:
        head2 = ["source", "n", "|dx|中位", "|dx|均值", "|dy|中位", "|dy|均值", "|dy|P95"]
        rows2 = [[name, str(s["n"]),
                  _fmt(s["abs_dx_median"]), _fmt(s["abs_dx_mean"]),
                  _fmt(s["abs_dy_median"]), _fmt(s["abs_dy_mean"]),
                  _fmt(s["abs_dy_p95"])] for name, s in src.items()]
        for line in _table(head2, rows2,
                           ["left", "right", "right", "right", "right", "right", "right"]):
            add("  " + line)
    add("")
    add("【config.json 调参建议】（仅建议，不改文件）")
    f_ = suggestions["foot_offset_px"]
    add(f"  foot_offset_px：当前 {f_['current']:.0f} → 建议 "
        + (f"{f_['suggest']:.0f}（Δ{f_['delta']:+.0f}）" if f_["suggest"] is not None
           else "无法建议")
        + f"；静止 dy 中位={_fmt(f_['median_dy'])}")
    if f_["note"]:
        add(f"      说明：{f_['note']}")
    h_ = suggestions["player_hat_to_feet"]
    add(f"  player_hat_to_feet：当前 {h_['current']:.0f} → 建议 "
        + (f"{h_['suggest']:.0f}（Δ{h_['delta']:+.0f}）" if h_["suggest"] is not None
           else "无法建议")
        + f"；帽子锚点残差中位={_fmt(h_['median_anchor_residual'])}")
    if h_["note"]:
        add(f"      说明：{h_['note']}")
    nt_resid = suggestions.get("nametag_anchor_residual_median")
    if nt_resid is not None:
        # 同样是「屏幕 y − 世界 y」：数值本身没有判据意义，只作链路连通的粗诊断
        add(f"  铭牌锚点 Y 残差中位 = {nt_resid:+.1f}px"
            f"（屏幕 y − 世界 y，含镜头常量，**不可**当误差判据；只用于确认链路在动）")
    add("")
    add("判读提示：")
    add("  · dy 中位数稳定在 -20~-80px 说明坐标链路通，只是偏移量需要微调；")
    add("  · 静止 |dx| 中位数 > 20px 应先查 dx 是否有固定符号（=小地图 x 偏移），"
        "可用 tools/calibrate_x.py；")
    add("  · 移动帧误差明显大于静止帧属正常（镜头跟随 + 小地图量化），"
        "重点看 P95 而非均值。")
    add("=" * 78)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 管线
# --------------------------------------------------------------------------
def load_cfg() -> dict:
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8-sig") as fh:
        return json.load(fh)


def build_pipeline(cfg: dict, map_id: int, hz: float, kalman: bool,
                   hwnd: Optional[int] = None, window_process: Optional[str] = None):
    """按 config.json 装配采集 + 定位 + 锚点 + 平台判定（只读，不发按键）。"""
    sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

    import ctypes
    from src.core.window import WindowManager
    from src.vision.capture import ScreenCapture
    from src.vision.tracker import MinimapTracker
    from src.vision.minimap_locator import MinimapLocator
    from src.vision.player_locator import PlayerLocator
    from src.vision.wz_map_reader import WzMapReader
    from src.engine.platform_graph import PlatformGraphBuilder

    wm = WindowManager(target_process_name=window_process) if window_process else WindowManager()
    if hwnd:
        # 北斗客户端的窗口标题是"北斗"，默认按进程名/标题都匹配不到 → 允许直接绑句柄
        wm.hwnd = int(hwnd)
        pid = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        wm.pid = int(pid.value)
    else:
        hwnd = wm.find_game_window()
        if not hwnd:
            raise RuntimeError(
                "没找到游戏窗口（请确认客户端已启动、窗口已还原，"
                "或用 --hwnd 指定窗口句柄）")
    if ctypes.windll.user32.IsIconic(int(hwnd)):
        raise RuntimeError("游戏窗口处于最小化（IsIconic=1）：请先还原窗口再跑，"
                           "最小化时抓不到画面")
    rect = wm.get_client_rect()

    client_root = cfg.get("client_root")
    if not client_root or not os.path.isdir(client_root):
        raise RuntimeError(f"config.json 的 client_root 无效：{client_root}")
    reader = WzMapReader(os.path.join(client_root, "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(
        reader.load_map(int(map_id)), merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    locator = MinimapLocator(graph,
                             pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)),
                             kf_enabled=bool(kalman), map_id=int(map_id))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    locator.configure_from_config(cfg, map_id=int(map_id))   # C-187

    tpl_dir = os.path.join(ROOT, "assets", "templates")
    pl = PlayerLocator(tpl_dir,
                       hat_to_feet=float(cfg.get("player_hat_to_feet", 38) or 38),
                       exclusion_regions=cfg.get("recognition_exclusion_regions"),
                       regions_base_size=cfg.get("recognition_exclusion_base_size"),
                       nametag_masked=bool(cfg.get("player_nametag_masked", True)),
                       nametag_masked_thr=float(cfg.get("player_nametag_masked_thr", 0.60)))

    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True,
                        max_fps=max(10.0, hz * 2.0))
    return {
        "wm": wm, "hwnd": hwnd, "rect": rect, "graph": graph, "locator": locator,
        "tracker": MinimapTracker(), "player_locator": pl, "cap": cap,
        "map_id": int(map_id),
    }


class OfflineMem:
    """离线内存真值：读提权进程单独采的 JSONL，按 ts 最近邻取样本。

    为什么两段式：真机实测在**管理员上下文里抓图**会偶发原生崩溃（跑 45 帧左右
    进程直接消失、无 Python traceback）。拆成"普通权限抓视觉 + 管理员只读内存"，
    中间只靠时间戳对齐，两边都稳，而且提权进程只做 ReadProcessMemory，权限面更小。
    """

    def __init__(self, path: str, max_gap: float = 0.30):
        self.path = path
        self.rows: List[dict] = []
        self.ts: List[float] = []
        self.max_gap = float(max_gap)
        self.hits = 0
        self.misses = 0
        self._mtime = None
        self._size = -1
        self._reload()

    def _reload(self) -> None:
        """重读整份真值文件。

        内存真值是"短段滚动"写入的（反作弊约每 5 秒清一次持有句柄的进程，单进程
        活不过 5 秒），所以视觉侧必须一边采样一边反复重读，否则只看得到启动那一刻
        已经落盘的那一两段。
        """
        rows: List[dict] = []
        # 提权子进程的 stdout 是系统 locale 编码（cp936），日志头还混着中文提示，
        # 这里一律容错解码：坏字节只影响那些提示行，JSON 行本身是纯 ASCII 数字。
        with open(self.path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:        # noqa: BLE001  坏行跳过，不因此整趟失败
                    continue
                if r.get("ts") is None:
                    continue
                rows.append(r)
        rows.sort(key=lambda r: float(r["ts"]))
        self.rows = rows
        self.ts = [float(r["ts"]) for r in rows]

    def _check_reload(self) -> None:
        try:
            st = os.stat(self.path)
        except OSError:
            return
        if st.st_mtime != self._mtime or st.st_size != self._size:
            self._mtime, self._size = st.st_mtime, st.st_size
            try:
                self._reload()
            except OSError:
                pass

    def read_state(self) -> dict:
        self._check_reload()
        return self.read_at(time.time())

    def read_at(self, ts: float) -> dict:
        """按给定墙钟时间取最近邻真值（离线重放用）。"""
        import bisect

        now = float(ts)
        if not self.ts:
            self.misses += 1
            return {"mem_x": None, "mem_y": None, "mem_map_id": None,
                    "mem_ok": False, "mem_error": "offline: 空文件", "mem_read_ms": 0.0}
        i = bisect.bisect_left(self.ts, now)
        cands = [j for j in (i - 1, i) if 0 <= j < len(self.ts)]
        j = min(cands, key=lambda k: abs(self.ts[k] - now))
        gap = abs(self.ts[j] - now)
        if gap > self.max_gap:
            self.misses += 1
            return {"mem_x": None, "mem_y": None, "mem_map_id": None,
                    "mem_ok": False,
                    "mem_error": f"offline: 最近样本差 {gap:.2f}s > 容差 {self.max_gap:.2f}s",
                    "mem_read_ms": 0.0}
        self.hits += 1
        r = dict(self.rows[j])
        r["mem_ok"] = bool(r.get("mem_ok", True))
        r["mem_ts"] = self.ts[j]
        r["mem_read_ms"] = gap * 1000.0
        return r

    def close(self):
        return None


def replay_visual(vis_path: str, mem: "OfflineMem") -> List[dict]:
    """把已采好的视觉 JSONL 与离线内存真值按 ts 对齐，重新算 dx/dy。"""
    rows: List[dict] = []
    with open(vis_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:            # noqa: BLE001
                continue
            if r.get("ts") is None:
                continue
            m = mem.read_at(float(r["ts"]))
            r["mem_x"] = m.get("mem_x")
            r["mem_y"] = m.get("mem_y")
            r["mem_map_id"] = m.get("mem_map_id")
            r["mem_ts"] = m.get("mem_ts")
            r["mem_ok"] = bool(m.get("mem_ok"))
            r["mem_error"] = m.get("mem_error", "")
            if r.get("vis_world_x") is not None and r.get("mem_x") is not None:
                r["dx"] = round(float(r["vis_world_x"]) - float(r["mem_x"]), 2)
                r["dy"] = round(float(r["vis_world_y"]) - float(r["mem_y"]), 2)
            else:
                r["dx"] = None
                r["dy"] = None
            rows.append(r)
    return rows


def _read_state(reader, retries: int = 1) -> dict:
    """内存读失败时重试一次（切图瞬间常见撕裂缝），仍失败返回 ok=False 的行。"""
    if reader is None:                      # --no-mem：只验视觉链路
        return {"mem_x": None, "mem_y": None, "mem_map_id": None, "mem_ok": False,
                "mem_error": "disabled by --no-mem", "mem_read_ms": 0.0}
    last = None
    for _ in range(retries + 1):
        try:
            return reader.read_state()
        except Exception as exc:            # 不静默：错误写进 mem_error
            last = str(exc)
    return {"mem_x": None, "mem_y": None, "mem_map_id": None, "mem_ok": False,
            "mem_error": last or "unknown", "mem_read_ms": 0.0}


def sample_once(pipe: dict, reader, state: dict, args) -> dict:
    from src.vision.player_dot import find_player_dot
    from src.engine.platform_tracker import identify_platform

    cap = pipe["cap"]
    locator = pipe["locator"]
    t0 = time.perf_counter()
    frame = cap.capture_frame()
    mem = _read_state(reader)

    row: dict = {
        "ts": round(time.time(), 3),
        "mem_x": mem.get("mem_x"),
        "mem_y": mem.get("mem_y"),
        "mem_map_id": mem.get("mem_map_id"),
        "mem_ts": mem.get("mem_ts"),
        "vis_world_x": None,
        "vis_world_y": None,
        "vis_anchor_x": None,
        "vis_anchor_y": None,
        "anchor_source": "none",
        "minimap_score": None,
        "platform_id": None,
        "dx": None,
        "dy": None,
        "is_moving": None,
        # 以下为诊断附加字段（不在必需字段里，但排障时要用）
        "target_map": pipe["map_id"],
        "mem_facing": mem.get("mem_facing"),
        "mem_move_action": mem.get("mem_move_action"),
        "mem_climbing": mem.get("mem_climbing"),
        "mem_level": mem.get("mem_level"),
        "mem_ok": bool(mem.get("mem_ok")),
        "mem_error": mem.get("mem_error", ""),
        "locate_path": "none",
        "kalman_state": "",
        "anchor_score": None,
        "platform_source": "",
        # C-187：小地图形态与小地图观测几何（tools/calibrate_minimap.py 要用）
        "minimap_mode": "",
        "map_w": None,          # WZ 世界宽/高
        "map_h": None,
        "canvas_w": None,       # WZ canvas 尺寸
        "canvas_h": None,
        "inner_w": None,        # 小地图观测框尺寸
        "inner_h": None,
        "dot_x": None,          # 黄点在内框里的坐标（缩略图模式下即画布坐标）
        "dot_y": None,
    }
    if frame is None:
        row["frame_ok"] = False
        row["sample_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return row
    row["frame_ok"] = True

    # ---- 小地图定位 ----
    loc = None
    res = pipe["tracker"].detect(frame)
    box = getattr(res, "inner_box", None)
    dot = None
    if box:
        bx, by, bw, bh = box
        inner = frame[by:by + bh, bx:bx + bw]
        dot = find_player_dot(inner, prev=state.get("prev_dot")) if inner.size else None
        if dot is None and getattr(res, "is_detected", False) and res.pixel_pos:
            dot = (float(res.pixel_pos[0]), float(res.pixel_pos[1]))
        if dot is not None:
            state["prev_dot"] = dot
            row["inner_w"], row["inner_h"] = int(bw), int(bh)
            row["dot_x"], row["dot_y"] = round(float(dot[0]), 2), round(float(dot[1]), 2)
            _meta = getattr(locator, "_meta", {}) or {}
            row["map_w"] = _meta.get("width")
            row["map_h"] = _meta.get("height")
            _cs = getattr(locator, "canvas_size", (0.0, 0.0))
            row["canvas_w"] = round(float(_cs[0]), 1)
            row["canvas_h"] = round(float(_cs[1]), 1)
            try:
                loc = locator.locate_from_dot(frame, box, dot)
            except Exception:
                loc = None
            row["locate_path"] = "fast"
            if (loc is None or not getattr(loc, "matched", False)) and not args.no_scrolled:
                try:
                    alt = locator.locate_scrolled(frame, box, dot, min_score=0.45,
                                                 hint_world_x=state.get("last_wx"))
                except Exception:
                    alt = None
                if alt is not None and getattr(alt, "matched", False):
                    loc, row["locate_path"] = alt, "slow"
    if loc is not None:
        row["minimap_score"] = round(float(getattr(loc, "score", 0.0)), 4)
        row["kalman_state"] = getattr(loc, "kf_state", "") or ""
        row["minimap_mode"] = (getattr(loc, "mode", "")
                               or str(getattr(locator, "minimap_mode", "") or ""))
        if args.kalman:
            try:
                loc = locator.filter_world_x(loc, now=time.perf_counter())
            except Exception:
                pass
        if getattr(loc, "matched", False):
            row["vis_world_x"] = round(float(loc.world_x), 2)
            row["vis_world_y"] = round(float(loc.world_y), 2)
            state["last_wx"] = float(loc.world_x)

    # ---- 铭牌锚点 ----
    anchor = None
    try:
        ar = pipe["player_locator"].find(frame, prev=None if args.global_anchor
                                         else state.get("prev_anchor"))
        row["anchor_source"] = ar.source if ar.matched else "none"
        row["anchor_score"] = round(float(ar.score), 4)
        if ar.matched and ar.anchor is not None:
            anchor = (float(ar.anchor[0]), float(ar.anchor[1]))
            state["prev_anchor"] = anchor
            row["vis_anchor_x"] = round(anchor[0], 2)
            row["vis_anchor_y"] = round(anchor[1], 2)
    except Exception as exc:
        row["anchor_source"] = f"error:{type(exc).__name__}"

    # ---- 平台判定 ----
    if row["vis_world_x"] is not None:
        pid = None
        if anchor is not None:
            try:
                info = identify_platform(pipe["graph"], frame, anchor,
                                         float(row["vis_world_x"]),
                                         int(frame.shape[1]),
                                         prev_y=row["vis_world_y"])
            except Exception:
                info = None
            if info is not None:
                pid = info.platform_id
                row["platform_source"] = info.source
        if pid is None and getattr(loc, "platform_id", None) is not None:
            pid = int(loc.platform_id)       # 锚点缺失时回退到小地图平台判定
            row["platform_source"] = "minimap"
        row["platform_id"] = pid

    if row["vis_world_x"] is not None and row["mem_x"] is not None:
        row["dx"] = round(row["vis_world_x"] - float(row["mem_x"]), 2)
        row["dy"] = round(row["vis_world_y"] - float(row["mem_y"]), 2)
    row["sample_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return row


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="视觉↔内存真值对账（只读，不按键，不改配置）")
    ap.add_argument("--duration", type=float, default=60.0, help="采样秒数（0=直到 Ctrl-C）")
    ap.add_argument("--hz", type=float, default=20.0, help="采样频率")
    ap.add_argument("--out", default="logs/mem_verify.jsonl", help="JSONL 输出路径")
    ap.add_argument("--map", type=int, default=104040000, help="地图 ID（必须与游戏内一致）")
    ap.add_argument("--process", default="BeiDou.exe", help="客户端进程名")
    ap.add_argument("--pid", type=int, default=None, help="直接指定 PID")
    ap.add_argument("--kalman", action="store_true", help="对 vis_world_x 应用 1D Kalman")
    ap.add_argument("--no-scrolled", action="store_true", help="禁用滚动匹配慢路径")
    ap.add_argument("--global-anchor", action="store_true",
                    help="锚点每帧全局搜索（默认带上帧位置，贴近主链路）")
    ap.add_argument("--summary-out", default=None, help="把汇总 JSON 另存到该路径")
    ap.add_argument("--max-samples", type=int, default=0, help="达到样本数提前结束（0=不限）")
    ap.add_argument("--no-mem", action="store_true",
                    help="诊断用：完全不读内存，只验证视觉链路与 JSONL 输出"
                         "（此时误差统计必然为空）")
    ap.add_argument("--mem-jsonl", default=None,
                    help="离线内存真值 JSONL（提权进程单独采），给了就不 attach 进程："
                         "两段式对账，避开管理员上下文抓图的偶发原崩")
    ap.add_argument("--mem-gap", type=float, default=0.30,
                    help="离线真值最近邻容差（秒），超过则该帧按丢真值计（默认 0.30）")
    ap.add_argument("--replay-vis", default=None,
                    help="离线重放：对已采好的视觉 JSONL 重新对账（配合 --mem-jsonl），"
                         "不再抓图、不再 attach 进程")
    ap.add_argument("--hwnd", type=int, default=None,
                    help="直接绑定窗口句柄（北斗窗口标题是'北斗'，默认匹配不到时用）")
    ap.add_argument("--window-process", default=None,
                    help="覆盖窗口匹配用的进程名，例如 BeiDou.exe")
    args = ap.parse_args(argv)

    from tools.beidou_mem_reader import AccessDenied, BeiDouMemoryReader, MemError, ProcessNotFound

    cfg = load_cfg()
    reader = None
    if args.replay_vis:
        if not args.mem_jsonl:
            print("[失败] --replay-vis 必须同时给 --mem-jsonl（离线真值）")
            return 2
        try:
            memr = OfflineMem(args.mem_jsonl, max_gap=args.mem_gap)
        except Exception as exc:            # noqa: BLE001
            print(f"[失败] 读离线内存真值失败：{exc}")
            return 3
        if not memr.ts:
            print(f"[失败] 离线真值 {args.mem_jsonl} 没有可用样本")
            return 3
        print(f"[重放] 视觉 {args.replay_vis}")
        print(f"[内存] 离线真值 {os.path.basename(args.mem_jsonl)}：{len(memr.rows)} 条，"
              f"ts {memr.ts[0]:.1f}~{memr.ts[-1]:.1f}，最近邻容差 ±{memr.max_gap:.2f}s")
        rows = replay_visual(args.replay_vis, memr)
        if not rows:
            print("[失败] 视觉 JSONL 里没有可用样本")
            return 1
        tot = memr.hits + memr.misses
        print(f"[离线对齐] 命中 {memr.hits}/{tot}"
              + (f"（{memr.hits / tot * 100:.1f}%）" if tot else ""))
        compute_is_moving(rows)
        summary = summarize(rows)
        suggestions = suggest_offsets(rows, cfg)
        report = format_report(summary, suggestions, cfg, args.out)
        print()
        print(report)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[输出] 已把带真值的样本写到 {args.out}")
        if args.summary_out:
            with open(args.summary_out, "w", encoding="utf-8") as fh:
                json.dump({"summary": summary, "suggestions": suggestions},
                          fh, ensure_ascii=False, indent=2)
            print(f"[汇总] 已写入 {args.summary_out}")
        return 0

    if args.no_mem:
        print("[内存] 已禁用（--no-mem）：本趟只验证视觉链路，不做误差对账")
    elif args.mem_jsonl:
        try:
            reader = OfflineMem(args.mem_jsonl, max_gap=args.mem_gap)
        except Exception as exc:            # noqa: BLE001
            print(f"[失败] 读离线内存真值失败：{exc}")
            return 3
        if not reader.ts:
            print(f"[失败] 离线真值 {args.mem_jsonl} 没有可用样本")
            return 3
        print(f"[内存] 离线真值 {os.path.basename(args.mem_jsonl)}：{len(reader.rows)} 条，"
              f"覆改 ts {reader.ts[0]:.1f}~{reader.ts[-1]:.1f}，最近邻容差 {reader.max_gap:.2f}s")
        print("[提示] 两段式：提权进程只读内存，本进程只抓视觉，按 ts 对齐")
    else:
        try:
            reader = BeiDouMemoryReader(args.process, pid=args.pid).attach()
        except ProcessNotFound as exc:
            print(f"[失败] {exc}")
            return 2
        except AccessDenied as exc:
            print(f"[失败] {exc}")
            print("[提示] 读不到内存时视觉侧仍然可用：tools/whereami.py 不需要内存权限；"
                  "或先跑离线测试 tools/test_mem_verify.py；"
                  "确需只验视觉可用 --no-mem")
            return 3
        except MemError as exc:
            print(f"[失败] 内存读取不可用：{exc}")
            return 3

        print(f"[内存] {args.process} PID={reader.pid} 基址=0x{reader.module_base:X}"
              + ("（模块基址未取到，按 0x400000 兜底）" if reader._base_warned else ""))

        try:
            first = reader.read_state()
        except Exception as exc:              # 首读就炸（句柄失效/客户端切图）也不能崩
            first = {"mem_ok": False, "mem_error": str(exc)}
        if not first.get("mem_ok"):
            print(f"[警告] 首次读内存失败：{first.get('mem_error')}")
            print("       常见原因：还没进入游戏 / 角色未加载 / 基址与当前客户端版本不符")
        else:
            print(f"[真值] x={first.get('mem_x')} y={first.get('mem_y')} "
                  f"map={first.get('mem_map_id')} lv={first.get('mem_level')} "
                  f"name={first.get('mem_name') or '-'}")
            if first.get("mem_map_id") is not None and int(first["mem_map_id"]) != args.map:
                print(f"[警告] 内存地图 {first['mem_map_id']} ≠ --map {args.map}："
                      f"小地图 canvas 会套错，误差统计无效。确认地图后重跑。")

    try:
        pipe = build_pipeline(cfg, args.map, args.hz, args.kalman,
                              hwnd=args.hwnd, window_process=args.window_process)
    except Exception as exc:
        print(f"[失败] 初始化视觉管线失败：{exc}")
        if reader is not None:
            reader.close()
        return 4
    print(f"[视觉] 窗口 {pipe['rect']['width']}x{pipe['rect']['height']} "
          f"地图 #{args.map} 节点={len(pipe['graph'].nodes)} "
          f"模板可用={pipe['player_locator'].available}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    rows: List[dict] = []
    period = 1.0 / max(1.0, float(args.hz))
    start = time.perf_counter()
    next_at = start
    state: dict = {}
    print(f"[开始] duration={args.duration}s hz={args.hz} → {args.out}（Ctrl-C 可提前结束）")
    try:
        with open(args.out, "w", encoding="utf-8") as fh:
            while True:
                now = time.perf_counter()
                if args.duration > 0 and now - start >= args.duration:
                    break
                if args.max_samples and len(rows) >= args.max_samples:
                    break
                row = sample_once(pipe, reader, state, args)
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                next_at += period
                wait = next_at - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_at = time.perf_counter()   # 落后就不追，避免打满 CPU
    except KeyboardInterrupt:
        print("\n[中断] 已按 Ctrl-C 停止采样")
    finally:
        try:
            pipe["cap"].release()
        except Exception:
            pass
        if reader is not None:
            reader.close()

    compute_is_moving(rows)
    if isinstance(reader, OfflineMem):
        tot = reader.hits + reader.misses
        print(f"\n[离线对齐] 命中 {reader.hits}/{tot}"
              + (f"（{reader.hits / tot * 100:.1f}%）" if tot else "")
              + f"，容差 ±{reader.max_gap:.2f}s")
    summary = summarize(rows)
    suggestions = suggest_offsets(rows, cfg)
    report = format_report(summary, suggestions, cfg, args.out)
    print()
    print(report)
    if args.summary_out:
        with open(args.summary_out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "suggestions": suggestions},
                      fh, ensure_ascii=False, indent=2)
        print(f"[汇总] 已写入 {args.summary_out}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
