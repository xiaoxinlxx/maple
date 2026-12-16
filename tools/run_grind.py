"""run_grind.py - 自动打怪启动器

用法：
  # 干跑（只做决策与日志，不发按键）：最安全，先看它想干什么
  .venv\\Scripts\\python.exe tools\\run_grind.py --dry-run --seconds 20

  # 正式跑（真实发键）：F9 启动（控制台）· F10 暂停/恢复 · F12 急停 · F7 全松键
  .venv\\Scripts\\python.exe tools\\run_grind.py --seconds 600 --input-mode background

参数要点：
  --map <id>       不填则用 OCR 自动识别当前地图
  --model <onnx>   默认读 config.json 的 monster_models[map]
  --input-mode     background(PostMessage，不抢焦点) / foreground(SendInput)
"""
import argparse
import json
import os
import sys
import threading
import time
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

import cv2

# C-180：OpenCV 默认按 CPU 核数开线程（matchTemplate / resize 内部并行），
# 会与 ONNX Runtime 的 YOLO CPU 推理抢核 —— 真机实测视觉线程 P95 从 40ms 涨到 60ms+。
# 本项目靠"多帧流水"提吞吐，单帧不需要并行，入口统一压到 1 线程。
try:
    cv2.setNumThreads(1)
    _CV_THREADS = cv2.getNumThreads()
except Exception:
    _CV_THREADS = -1

from src.core.window import WindowManager
from src.core.input_driver import InputDriver
from src.core.player_profiles import resolve_profile, profile_names
from src.core.live_telemetry import PreviewLease, TelemetryWriter
from src.core.override_alert import OverrideAlert
from src.core.key_audit import KeyAuditSink
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator
from src.vision.yolo_detector import YoloDetector, DualDetector
from src.vision.offline_maps import (DEFAULT_OFFLINE_PATH, MapSourceError,
                                     candidate_client_roots, candidate_unity_roots,
                                     load_map_dict)
from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.grind_bot import VisionWorker, ControlWorker, Snapshot
from src.engine.status_ocr import StatusOcrWorker

# C-188：不再写死客户端绝对路径。候选目录由 `offline_maps.candidate_client_roots()`
# 统一给出（--client-root → config.client_root → 仓库同级 BeiDou-Client →
# BeiDou_Shapes_v4_Release/BeiDou-Client），全落空则读 assets/maps_offline.json。

LOG_DIR = os.path.join(ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, time.strftime("grind_%Y%m%d_%H%M%S.log"))
_log_fp = None            # 懒打开：参数错误 / 导入后立即退出时不再留下 0 字节日志（C-167）


def _log_file():
    """首次写日志时才真正建文件，并先写一行启动横幅。

    旧实现是在模块导入时就 `open()`，于是 `argparse` 报错（例如把 `--grind-mode`
    写成 `--grind-mode p`）或进程在进入 `main()` 前就退出时，`logs/` 里会留下一串
    0 字节 `grind_*.log`——历史上有 5 个这样的空文件被误以为是"同步失败"。
    """
    global _log_fp
    if _log_fp is None:
        _log_fp = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
        _log_fp.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + "===== 启动 "
                      + " ".join(sys.argv) + " =====\n")
    return _log_fp


def log(msg: str):
    line = time.strftime("[%H:%M:%S] ") + msg
    print(line, flush=True)
    try:
        _log_file().write(line + "\n")
    except Exception:
        pass


def _rel(path: str) -> str:
    """日志里只打印仓库内相对路径（可移植性规范：不暴露本机盘符）。"""
    try:
        p = os.path.abspath(str(path or ""))
        if p.startswith(ROOT + os.sep):
            return os.path.relpath(p, ROOT).replace(os.sep, "/")
        return str(path)
    except Exception:
        return str(path)


# ---------------- C-280：网页标注帧 + 遥测 ----------------
def _encode_preview_jpeg(frame, snap, control, held, fps, extra, lease) -> Optional[bytes]:
    """按租约生成一帧**带标注**的 JPEG（只有网页在看时才会被调用）。

    复用 `src/vision/debug_overlay.draw_debug()` 的既有标注（攻击盒 / 回身盒 /
    怪物框 / 围栏 / 屏蔽区 / 人物定位点），因此预览与桌面 `--preview` 窗口画的是
    同一套东西——不会出现"两个界面说法不一致"。
    """
    try:
        from src.vision.debug_overlay import draw_debug      # noqa: PLC0415
        img = frame
        if lease.draw:
            img = draw_debug(frame, snap, getattr(control, "state", ""),
                             getattr(control, "path_fsm", None), held, fps, extra)
        sc = float(getattr(lease, "scale", 1.0) or 1.0)
        if 0.1 < sc < 1.0:
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img,
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(getattr(lease, "quality", 70))])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _make_regions_resolver(raw, base_size):
    """返回 `f(shape) -> list`：把 config 的屏蔽区换算到当前帧尺寸（同一尺寸缓存）。

    与 `DebugViewer._regions_for` 同一逻辑，只是这边是函数式、无对象状态。
    """
    cache = {"key": None, "val": None}

    def resolve(shape):
        if not raw:
            return None
        try:
            key = (int(shape[1]), int(shape[0]))
        except (IndexError, TypeError, ValueError):
            return None
        if key == cache["key"]:
            return cache["val"]
        try:
            from src.vision.exclusion import scale_regions   # noqa: PLC0415
            cache["val"] = scale_regions(raw, key[0], key[1], base_size)
        except Exception:
            cache["val"] = None
        cache["key"] = key
        return cache["val"]

    return resolve


def _telemetry_payload(*, snap, control, fps, elapsed, map_id, lease_state,
                       ocr_state, extra, preview_stats) -> dict:
    """遥测快照：网页 `/api/state`、`/api/topology/live` 唯一的数据来源。"""
    _lease_ok, _override = lease_state
    box = extra.get("attack_box")
    payload = {
        "running": True,
        "elapsed": round(float(elapsed), 1),
        "map_id": str(map_id),
        "world_x": float(getattr(snap, "world_x", 0.0) or 0.0),
        "world_y": float(getattr(snap, "world_y", 0.0) or 0.0),
        "platform_id": getattr(snap, "map_platform_id", None),
        "locate_ok": bool(getattr(snap, "locate_ok", False)),
        "facing": str(getattr(control, "facing", "right") or "right"),
        "fsm_state": str(getattr(control, "state", "") or "-"),
        "fps": round(float(fps), 2),
        # C-359：死亡实锤信号（DeathDialogDetector 弹窗）—— 播报只看这个，不看 hp
    "dead": bool(getattr(snap, "dead", False)),
    "hp": getattr(snap, "hp_ratio", None),
        "mp": getattr(snap, "mp_ratio", None),
        "attack_box": [round(float(v), 1) for v in box] if isinstance(box, (list, tuple)) and len(box) >= 4 else None,
        "rear_box": extra.get("rear_box") if isinstance(extra.get("rear_box"), (list, tuple)) else None,
        "fence_lo": extra.get("fence_lo"),
        "fence_hi": extra.get("fence_hi"),
        # C-286：世界坐标围栏（拓扑图专用）+ 归属平台 + 新鲜度（秒）。
        # fence_lo/hi 保持屏幕 band 口径（视频叠加层/兼容旧字段）。
        "fence_world_lo": extra.get("fence_world_lo"),
        "anchor_center_x": extra.get("anchor_center_x"),
        "anchor_locked": extra.get("anchor_locked"),
        "patrol_range_mode": extra.get("patrol_range_mode"),
        "fence_world_hi": extra.get("fence_world_hi"),
        "fence_pid": extra.get("fence_pid"),
        "fence_world_age": extra.get("fence_world_age"),
        "fence_src": extra.get("fence_src"),
        "target_pid": extra.get("target_pid"),
        "targets": int(len(getattr(snap, "monsters", []) or [])),
        "attack_targets": int(len(extra.get("attack_targets") or []))
                          if isinstance(extra.get("attack_targets"), (list, tuple)) else None,
        "anchor_source": str(getattr(snap, "anchor_source", "") or ""),
        "infer_ms": round(float(getattr(snap, "infer_ms", 0.0) or 0.0), 1),
        "preview": {"lease": bool(_lease_ok), "override": bool(_override),
                    "encoded": int(preview_stats.get("encoded", 0))},
        "override_active": bool(_override),
        "override_game_type": str(extra.get("override_game_type") or ""),
        "override_phase": str(extra.get("override_phase") or ""),
        "override_started_at": float(extra.get("override_started_at") or 0.0),
    }
    guard = getattr(control, "_potion_guard", None)
    if guard is not None:
        try:
            payload["potions"] = guard.status()
        except Exception:
            pass
    rest = getattr(control, "_rest", None)
    if rest is not None:
        try:
            payload["rest"] = rest.status()
        except Exception:
            pass
    if ocr_state:
        ocr = dict(ocr_state)
        payload["exp_percent"] = ocr.get("exp_percent")
        payload["exp_current"] = ocr.get("exp_current")
        payload["total_gain"] = ocr.get("total_gain")
        payload["avg_exp_per_hour"] = ocr.get("avg_exp_per_hour")
        payload["realtime_exp_per_hour"] = ocr.get("realtime_exp_per_hour")
        payload["exp_hour"] = ocr.get("avg_exp_per_hour")
        payload["ocr"] = {k: ocr.get(k) for k in
                          ("ok", "reason", "ocr_ms", "ocr_confidence", "samples", "reads")}
        # 血/蓝优先用色条快读数；色条读不到时才回落到 OCR 文本值（并标注来源）
        if payload["hp"] is None and ocr.get("hp_percent") is not None:
            payload["hp"] = ocr.get("hp_percent")
            payload["hp_src"] = "ocr"
        if payload["mp"] is None and ocr.get("mp_percent") is not None:
            payload["mp"] = ocr.get("mp_percent")
            payload["mp_src"] = "ocr"
    return payload


def detect_map_id(frame) -> int:
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    roi = frame[14:72, 0:210]
    big = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(big)
    texts = [t[1].strip() for t in (res or []) if t and t[1]]
    log(f"小地图标题: {texts}")
    # 归一化：OCR 常把 "1" 认成 "！/!/l/I"，把全角标点带进来
    def _norm(x: str) -> str:
        table = {"！": "1", "!": "1", "ｌ": "1", "l": "1", "I": "1", "|": "1",
                 "Ⅰ": "1", "Ⅱ": "2", "Ⅲ": "3", "Ⅳ": "4", "Ⅴ": "5",
                 "０": "0", "Ｏ": "O"}
        out = "".join(table.get(ch, ch) for ch in x)
        return out.replace(" ", "").strip()
    texts = [_norm(t) for t in texts]
    cache = os.path.join(ROOT, "assets", "map_name_index.json")
    index = json.load(open(cache, encoding="utf-8-sig")) if os.path.isfile(cache) else {}
    index_norm = {_norm(k): v for k, v in index.items()}   # 索引也归一化后再比
    for t in texts:
        if t in index_norm:
            return int(index_norm[t])
    for t in texts:
        for name, mid in index_norm.items():
            if len(t) >= 3 and (t in name or name in t):
                return int(mid)
    # C-200：OCR 认错一个字很常见（实测把「魔法密林」认成「宽法密林」，于是
    # 精确/包含两轮全落空，整条链路只能靠人肉 --map）。这里对**长度接近**的
    # 名字做一次相似度兜底：3~5 字的地图名错一个字 ≈ 0.6~0.75，阈值 0.72
    # 只接受"基本就是它"的情况，宁可不认也不要认成隔壁地图。
    import difflib
    best = (0.0, 0)
    for t in texts:
        if len(t) < 2:
            continue
        for name, mid in index_norm.items():
            if abs(len(name) - len(t)) > 2:
                continue
            ratio = difflib.SequenceMatcher(None, t, name).ratio()
            if ratio > best[0]:
                best = (ratio, int(mid), name)
    if best[0] >= 0.72:
        log(f"小地图标题模糊匹配：{texts} ≈ 「{best[2]}」 ratio={best[0]:.2f}")
        return int(best[1])
    return 0


def resolve_preview(cli_preview, cfg: dict):
    """C-206：预览三态解析 —— CLI 显式值优先，否则跟随 config.json["preview"]。

    `cli_preview` 是 argparse 互斥组（`--preview` / `--no-preview`）的结果：
        True  → 传了 `--preview`；False → 传了 `--no-preview`；None → 两个都没传。
    返回 (是否开启, 来源说明)；来源会打进启动日志，排查"为什么没弹窗"时一眼看到。
    """
    if cli_preview is None:
        return bool(cfg.get("preview", True)), "config.json"
    return bool(cli_preview), ("CLI --preview" if cli_preview else "CLI --no-preview")


def should_stop_on_arrive(now, arrived_at, pid, target_pid, need_sec=0.5,
                          path_fsm=None):
    """C-224：是否已到达目标平台并站稳（纯函数，便于离线单测）。

    返回 `(stop, arrived_at)`：
      · `pid == target_pid` 起开始计时（`arrived_at` 为 None 时写入 now）；
      · 连续 `need_sec` 仍是同一平台 → `stop=True`；
      · PathFSM 已 `done and ok` 也算到达；
      · pid 一变就重置计时。
    """
    pf_ok = bool(path_fsm is not None and getattr(path_fsm, "done", False)
                 and getattr(path_fsm, "ok", False))
    if pf_ok:
        return True, arrived_at
    # C-305：正在爬绳/挂绳脱困时不得因穿过目标平台 Y 范围而半路提前退出（实测 101000000 #85 挂绳中途退）
    if path_fsm is not None and not getattr(path_fsm, "done", True):
        if str(getattr(path_fsm, "state", "") or "").upper() == "CLIMB" or getattr(path_fsm, "_plan_rope_key", None):
            return False, None
    if target_pid is None or pid is None or int(pid) != int(target_pid):
        return False, None
    if arrived_at is None:
        return False, now
    if (now - arrived_at) >= float(need_sec):
        return True, arrived_at
    return False, arrived_at


def parse_uvc_size(text: str) -> tuple:
    """解析 ``--uvc-size``（如 ``1920x1080``）→ ``(width, height)``。"""
    s = str(text or "").strip().lower().replace("×", "x").replace("*", "x").replace(",", "x")
    parts = [p.strip() for p in s.split("x") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"--uvc-size 格式应为 WxH（如 1920x1080，收到 {text!r}）")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"--uvc-size 宽高必须大于 0（收到 {w}x{h}）")
    return (w, h)


def resolve_uvc_options(args, cfg: dict) -> dict:
    """合并 CLI 与 ``config.uvc``（CLI 优先于 config，缺省使用默认值）。"""
    from src.net.frame_source import parse_crop, parse_output_size
    uvc_cfg = dict(cfg.get("uvc") or {})
    idx = getattr(args, "uvc_index", None)
    device_index = int(uvc_cfg.get("device_index", 0) if idx is None else idx)
    size_arg = str(getattr(args, "uvc_size", "") or "").strip()
    if size_arg:
        width, height = parse_uvc_size(size_arg)
    else:
        width = int(uvc_cfg.get("width", 1920) or 1920)
        height = int(uvc_cfg.get("height", 1080) or 1080)
    fps_arg = int(getattr(args, "uvc_fps", 0) or 0)
    fps = fps_arg if fps_arg > 0 else int(uvc_cfg.get("fps", 60) or 60)
    fourcc_arg = str(getattr(args, "uvc_fourcc", "") or "").strip()
    fourcc = (fourcc_arg or str(uvc_cfg.get("fourcc") or "MJPG")).strip().upper()
    crop_arg = str(getattr(args, "capture_crop", "") or "").strip()
    auto_crop = False
    if crop_arg.lower() == "auto":
        auto_crop = True
        crop = parse_crop(uvc_cfg.get("crop")) if str(uvc_cfg.get("crop") or "").strip().lower() != "auto" else None
    elif crop_arg:
        crop = parse_crop(crop_arg)
    else:
        raw_cfg_crop = uvc_cfg.get("crop")
        if isinstance(raw_cfg_crop, str) and raw_cfg_crop.strip().lower() == "auto":
            auto_crop = True
            crop = None
        else:
            crop = parse_crop(raw_cfg_crop)
            auto_crop = bool(uvc_cfg.get("auto_crop", False))
    out_arg = str(getattr(args, "uvc_output_size", "") or "").strip()
    output_size = parse_output_size(out_arg) if out_arg else parse_output_size(uvc_cfg.get("output_size"))
    if auto_crop and output_size is None:
        _cs = cfg.get("client_size") or [1366, 768]
        if isinstance(_cs, (list, tuple)) and len(_cs) >= 2:
            output_size = (int(_cs[0]), int(_cs[1]))
    buffersize = int(uvc_cfg.get("buffersize", 1) if uvc_cfg.get("buffersize") is not None else 1)
    reconnect_sec = float(uvc_cfg.get("reconnect_sec", 1.0) or 1.0)
    stale_sec = float(uvc_cfg.get("stale_sec", 1.0) or 1.0)
    return {
        "device_index": device_index,
        "width": width,
        "height": height,
        "fps": fps,
        "fourcc": fourcc,
        "crop": crop,
        "auto_crop": auto_crop,
        "output_size": output_size,
        "buffersize": buffersize,
        "reconnect_sec": reconnect_sec,
        "stale_sec": stale_sec,
    }


def assemble_grind_config(cfg: dict) -> dict:
    """组装传给 `ControlWorker` 的扁平 `grind` 子字典（C-290 / C-307）。

    `ControlWorker` 接收的是 `cfg["grind"]` 的副本而非完整 `config.json`，
    这里把其依赖的顶层配置节（`physics` 与 `skills`）通过 `setdefault` 挂入，
    既不覆盖 `grind` 内已显式配置的同名节，又确保 `_teleport_cfg()` 与
    `_skills_cfg()` / `_skills_mode()` / `_aoe_params()` / `_single_params()` /
    `_melee_push_cfg()` 都能正常读到顶层配置。
    """
    grind = dict((cfg or {}).get("grind") or {})
    if isinstance((cfg or {}).get("physics"), dict):
        grind.setdefault("physics", cfg.get("physics"))
    if isinstance((cfg or {}).get("skills"), dict):
        grind.setdefault("skills", cfg.get("skills"))
    if (cfg or {}).get("map_id") not in (None, "", 0, "0"):
        grind.setdefault("map_id", cfg.get("map_id"))
    return grind


def resolve_kvm_bridge_options(args, cfg: dict, cap_mode: str, sink_mode: str) -> dict:
    """C-309：解析双机测谎接管所需的共享内存供图（LocalKVM_Frame_v1）与回环接管服务参数。

    双机模式（`cap_mode in ('uvc', 'tcp')` 或 `sink_mode in ('serial', 'tcp')`）默认开启，
    便于测谎识别端零配置直连；也支持 CLI 与 `config.shm` / `config.override_server` 显式开关。
    """
    shm_cfg = dict((cfg or {}).get("shm") or {})
    ov_cfg = dict((cfg or {}).get("override_server") or {})
    is_remote_cap = str(cap_mode).strip().lower() in ("uvc", "tcp")
    is_dual = is_remote_cap or str(sink_mode).strip().lower() in ("serial", "tcp")

    raw_shm_name = str(getattr(args, "shm_name", "") or "").strip()
    no_shm = bool(getattr(args, "no_shm", False))
    if no_shm or raw_shm_name.lower() in ("off", "none", "false", "0"):
        shm_enabled = False
        shm_name = ""
    else:
        shm_name = raw_shm_name or str(shm_cfg.get("name") or "LocalKVM_Frame_v1").strip()
        if "enabled" in shm_cfg:
            shm_enabled = bool(shm_cfg.get("enabled")) and is_remote_cap
        else:
            shm_enabled = bool(is_remote_cap)
        if raw_shm_name:
            shm_enabled = True

    no_ov = bool(getattr(args, "no_override_server", False))
    cli_port = getattr(args, "override_port", None)
    if no_ov or cli_port == 0:
        ov_enabled = False
        ov_port = 0
    else:
        ov_port = int(cli_port if cli_port is not None else (ov_cfg.get("port") or 24910))
        if "enabled" in ov_cfg:
            ov_enabled = bool(ov_cfg.get("enabled"))
        else:
            ov_enabled = bool(is_dual)
        if cli_port is not None and ov_port > 0:
            ov_enabled = True

    return {
        "shm_enabled": bool(shm_enabled and shm_name),
        "shm_name": shm_name,
        "override_enabled": bool(ov_enabled and ov_port > 0),
        "override_host": "127.0.0.1",
        "override_port": int(ov_port),
    }


def build_parser() -> argparse.ArgumentParser:
    """C-206：把参数表独立出来，方便离线单测直接验证预览三态解析。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, default=0)
    ap.add_argument("--model", default="")
    ap.add_argument("--grind-mode", dest="grind_mode", choices=["patrol", "map"], default="",
                    help="patrol=单平台巡逻（默认）；map=全图寻怪（无怪时自动切层）")
    # C-290：瞬移三态覆盖（不传 = 跟随 config.json 的 grind.teleport_enabled）
    _tpg = ap.add_mutually_exclusive_group()
    _tpg.add_argument("--teleport", dest="teleport", action="store_true", default=None,
                      help="强制启用瞬移（覆盖 config: grind.teleport_enabled=true）")
    _tpg.add_argument("--no-teleport", dest="teleport", action="store_false", default=None,
                      help="强制关闭瞬移（覆盖 config: grind.teleport_enabled=false，无瞬移职业用）")
    # C-237：攻击盒范围支持命令行覆盖（不写死进代码，config.json 仍是默认值）
    for _k, _d, _h in (("attack-front", None, "攻击盒前向像素（默认取 config.json）"),
                       ("attack-back", None, "攻击盒身后像素"),
                       ("attack-up", None, "攻击盒上方像素"),
                       ("attack-down", None, "攻击盒下方像素")):
        ap.add_argument(f"--{_k}", type=int, default=_d, help=_h)
    ap.add_argument("--fence-bounds", default="",
                    help="当前平台的围栏世界坐标区间 xmin,xmax（实测微调用，会与真实平台边界取交集）")
    ap.add_argument("--seconds", type=float, default=30.0,
                    help="运行秒数；**<=0 表示不限时**（只受 F12 急停 / F10 暂停 / Ctrl+C / --stop-on-arrive 控制）")
    ap.add_argument("--stop-on-arrive", action="store_true",
                    help="到达 --home-pid 目标平台并站稳后自动退出（需配合 --home-pid）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--input-mode", default="foreground", choices=("background", "foreground"),
                    help="foreground=SendInput（推荐，需要窗口可聚焦）；background=PostMessage")
    _pg = ap.add_mutually_exclusive_group()
    # C-206：三态预览开关 —— 传了就是 CLI 覆盖，没传就跟随 config.json["preview"]
    _pg.add_argument("--preview", dest="preview", action="store_true", default=None,
                       help="强制开启实时预览（覆盖 config.json 的 preview）")
    _pg.add_argument("--no-preview", dest="preview", action="store_false", default=None,
                       help="强制关闭实时预览（覆盖 config.json 的 preview）")
    ap.add_argument("--debug-video", default="", help="把带标注的画面录成 mp4（默认 logs/）")
    ap.add_argument("--debug-scale", type=float, default=0.55, help="调试画面缩放")
    ap.add_argument("--debug-minimap-scale", type=float, default=2.0,
                    help="老画中画放大倍数（默认 2.0）。C-199 起画中画默认关闭，"
                         "只有 DebugViewer(draw_pip=True) 时才生效；拓扑看独立的 topo 窗")
    ap.add_argument("--input-driver", default="auto", choices=("auto", "win32", "interception"),
                    help="auto=有 Interception 驱动就用它（驱动级注入，绕过 UIPI），否则回退 Win32")
    # ---- 双机（控制机 / 游戏机分离）----
    ap.add_argument("--capture-source", default="", choices=("", "local", "tcp", "uvc"),
                    help="帧来源：local=本机窗口抓帧；tcp=从游戏机 agent 拉帧；"
                         "uvc=USB HDMI 采集卡直连（默认取 config.capture_source）")
    ap.add_argument("--uvc-index", type=int, default=None,
                    help="UVC 采集卡设备索引（默认取 config.uvc.device_index，缺省 0）")
    ap.add_argument("--uvc-size", default="",
                    help="UVC 采集卡分辨率，形如 1920x1080（默认取 config.uvc.width/height）")
    ap.add_argument("--uvc-fps", type=int, default=0,
                    help="UVC 采集卡目标帧率（默认取 config.uvc.fps，缺省 60）")
    ap.add_argument("--uvc-fourcc", default="",
                    help="UVC 采集卡像素格式 FourCC，如 MJPG（默认取 config.uvc.fourcc，缺省 MJPG）")
    ap.add_argument("--capture-crop", default="",
                    help="采集画面客户区裁剪 x,y,w,h 或 auto（首帧自动定位游戏框；默认取 config.uvc.crop/auto_crop）")
    ap.add_argument("--uvc-output-size", default="",
                    help="UVC 裁后还原输出尺寸 WxH（如 1366x768，用于 16:10 缩放镜像还原；默认取 config.uvc.output_size）")
    ap.add_argument("--input-sink", default="", choices=("", "local", "tcp", "serial"),
                    help="键鼠输出：local=本机驱动；tcp=游戏机 HID 网关；serial=串口硬件 HID 桥"
                         "（ESP32-S3，默认取 config.input_sink）")
    ap.add_argument("--serial-port", default="",
                    help="串口 HID 桥所在 COM 口（如 COM3；默认取 config.serial.port）")
    ap.add_argument("--serial-baud", type=int, default=0,
                    help="串口波特率（默认取 config.serial.baud，缺省 921600）")
    ap.add_argument("--net-host", default="", help="游戏机 IP（tcp 模式，默认取 config.net.host）")
    ap.add_argument("--net-port", type=int, default=0, help="游戏机 agent 端口（默认 8765）")
    ap.add_argument("--net-token", default="", help="与游戏机 agent --token 一致")
    ap.add_argument("--shm-name", default="",
                    help="LKVM v1 共享内存帧名（默认 LocalKVM_Frame_v1；填 off 禁用）")
    ap.add_argument("--no-shm", action="store_true",
                    help="禁用共享内存供图（不写 LocalKVM_Frame_v1）")
    ap.add_argument("--override-port", type=int, default=None,
                    help="本机回环接管 NDJSON 服务端口（默认 24910；0=禁用）")
    ap.add_argument("--no-override-server", action="store_true",
                    help="禁用 127.0.0.1:24910 测谎/小游戏接管服务")
    # C-320：接管瞬间的提示音（三态 CLI 覆盖 config.override_server.alert_enabled）
    _alert_grp = ap.add_mutually_exclusive_group()
    _alert_grp.add_argument("--override-alert", dest="override_alert", action="store_true",
                            default=None, help="进入接管时响提示音（覆盖配置为开）")
    _alert_grp.add_argument("--no-override-alert", dest="override_alert", action="store_false",
                            default=None, help="静音：进入接管时不再响")
    ap.add_argument("--override-alert-wav", default="",
                    help="自定义提示音 .wav（绝对路径或相对项目根；留空=系统 Beep 三连）")
    ap.add_argument("--attack-key", default="", help="攻击键（任意单键名，如 w / ctrl / a）")
    ap.add_argument("--jump-key", default="", help="跳跃键（默认 alt）")
    ap.add_argument("--list-keys", action="store_true", help="列出支持的键名后退出")
    # C-324：独立按键审计（默认关；开启后本次运行写 logs/key_audit_*.jsonl）
    ap.add_argument("--record-keys", action="store_true",
                    help="记录本次运行的真实按键序列到 logs/key_audit_*.jsonl（默认关，见 config.key_audit）")
    ap.add_argument("--key-audit-dir", default="",
                    help="按键审计输出目录（默认取 config.key_audit.dir，缺省 logs）")
    # C-325：锚点巡逻中点的热重设入口（文件请求 / stdin 指令，两者都只置标志位）
    ap.add_argument("--anchor-request-file", default="",
                    help="重设巡逻中点的请求文件（默认 logs/anchor_reset.req；网页写、挂机消费后删除）")
    ap.add_argument("--control-stdin", action="store_true",
                    help="从 stdin 读 NDJSON 控制指令（网页端 Popen 时使用；EOF 自动静默退出）")
    ap.add_argument("--no-yolo", action="store_true", help="只跑定位+巡逻，不做怪物检测")
    ap.add_argument("--home-pid", type=int, default=0,
                    help="把巡逻平台固定为指定 id（不填=按出生位置自动锁定）。"
                         "与出生平台不同时，先用 PathFSM 走过去再巡逻")
    ap.add_argument("--window-title", default="",
                    help="游戏窗口标题（默认取 config.window_title）")
    ap.add_argument("--window-process", default="",
                    help="游戏进程名（默认取 config.window_process）")
    ap.add_argument("--hwnd", type=int, default=0,
                    help="直接绑定窗口句柄（仅本次运行有效）")
    ap.add_argument("--player-profile", default="",
                    help="角色预设名（config.player_profiles 的键，或 assets/players/<名>/ 目录名）")
    ap.add_argument("--list-profiles", action="store_true",
                    help="列出可用角色预设（config ∪ assets/players/）后退出")
    ap.add_argument("--player-mode", default="",
                    choices=("", "fusion", "opencv", "yolo"),
                    help="人物识别模式覆盖（不填=读 config.player_detector_mode）；"
                         "用于 A/B 对比与单路验收，C-186")
    ap.add_argument("--client-root", default="",
                    help="客户端根目录（含 Data/Map）。不填则依次试 config.client_root "
                         "与仓库同级 BeiDou-Client；都不行就回退离线地图缓存，C-188")
    ap.add_argument("--offline-maps", default=DEFAULT_OFFLINE_PATH,
                    help="离线地图缓存（默认 assets/maps_offline.json）；"
                         "客户端/.img 缺失时自动用它建图，C-188")
    ap.add_argument("--offline-only", action="store_true",
                    help="只用离线缓存建图（跳过 WZ 解析，用于验证无客户端场景）")
    return ap


def _start_wecom_notifier(cfg, root: str, log) -> object:
    """C-357：启动企业微信旁路播报（独立守护线程，只读遥测，不参与控制/视觉循环）。"""
    try:
        from src.core.wecom_notify import WecomNotifier
        _n = WecomNotifier(cfg, root, log=log)
        _n.start()
        return _n
    except Exception as exc:                      # noqa: BLE001
        try:
            log(f"[notify] 启动失败（已忽略）：{type(exc).__name__}: {exc}")
        except Exception:
            pass
        return None


def main():
    # C-334：把系统定时器精度提到 1ms（Windows 默认 64Hz = 15.625ms 栅格，
    # 会让所有 sleep/定时松键抬到整数倍上，成为取证指纹）；进程退出时自动还原。
    try:
        import atexit

        from src.core.timer_res import TimerResolution

        if TimerResolution.acquire(1):
            atexit.register(TimerResolution.release)
    except Exception:
        pass
    args = build_parser().parse_args()

    cfg_path = os.path.join(ROOT, "config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8-sig"))
    # C-357：企业微信旁路播报（daemon 线程，只读 logs/live_telemetry.json 与 live_preview.jpg）
    wecom_notifier = _start_wecom_notifier(cfg, ROOT, print)
    if args.player_mode:
        cfg["player_detector_mode"] = args.player_mode
    if getattr(args, "list_profiles", False):
        # C-278：换角色前先看有哪些（config 手写条目 ∪ assets/players/ 目录）
        _names = profile_names(cfg.get("player_profiles"))
        print(f"可用角色预设（共 {len(_names)} 个）：")
        for _n in _names:
            _r = resolve_profile(_n, cfg)
            _mark = "*" if _n == str(cfg.get("player_profile") or "") else " "
            print(f" {_mark} {_n:<20s} 模板={_r['template_dir_rel'] or '(assets/templates)'}"
                  f"  模型={_r['model_path_rel'] or '-'}({_r.get('model_from') or '无'})"
                  f"  职业={_r['job'] or '-'}"
                  + (f"  hat_to_feet={_r['player_hat_to_feet']}"
                     if _r.get("player_hat_to_feet") is not None else ""))
            for _w in (_r.get("warnings") or []):
                print(f"       ! {_w}")
        return 0
    # C-206：预览开关 = CLI 三态覆盖 config.json（默认 true）。测试期默认弹双窗，
    # 后续接 UI 只需改配置项；正式挂机一键 `--no-preview` 或把 preview 置 false。
    # 放在最前面打印：窗口/地图之类的初始化失败时，也能一眼看到预览是开还是关。
    preview_enabled, preview_src = resolve_preview(getattr(args, "preview", None), cfg)
    log(f"[预览] 实时双窗预览={'开' if preview_enabled else '关'}（来源：{preview_src}）")
    log(f"[init] OpenCV 线程数 = {_CV_THREADS}（1=不与 YOLO 推理抢核，C-180）")
    # C-290/C-307：ControlWorker 收到的 cfg 是**扁平的 grind 子字典**（不是完整 config），
    # 而 `_teleport_cfg()` 要读 `physics.teleport_distance`、`_skills_cfg()` 要读顶层 `skills`
    # —— 统一由 `assemble_grind_config(cfg)` 挂入，避免漏传导致回退到 `grind.attack_key`。
    grind = assemble_grind_config(cfg)
    if getattr(args, "grind_mode", ""):
        grind["mode"] = args.grind_mode
        cfg["mode"] = args.grind_mode
        if str(args.grind_mode).lower() == "map":
            _sw = dict(grind.get("auto_switch") or {})
            if not _sw.get("enabled", False):
                _sw["enabled"] = True
                grind["auto_switch"] = _sw
                log(f"[全图] --grind-mode map → 自动开启评分切层调度"
                    f"（fast_leave={_sw.get('fast_leave_sec', 3.0)}s）")
    # C-246：--fence-bounds 覆盖当前平台围栏（与真实边界取交集，不会放出悬崖）
    if getattr(args, "fence_bounds", ""):
        try:
            _p = [float(x) for x in str(args.fence_bounds).replace("，", ",").split(",") if x.strip()]
            if len(_p) >= 2:
                grind["_fence_override_pending"] = [min(_p[0], _p[1]), max(_p[0], _p[1])]
                log(f"[围栏] CLI 覆盖当前平台围栏 = [{min(_p[0], _p[1]):.0f}, {max(_p[0], _p[1]):.0f}]")
        except (TypeError, ValueError):
            log("[围栏] --fence-bounds 解析失败（要形如 460,960）")
    if args.attack_key:
        grind["attack_key"] = args.attack_key.strip().lower()
    if args.jump_key:
        grind["jump_key"] = args.jump_key.strip().lower()
    # C-237：攻击盒范围可由 CLI 覆盖（`--attack-front 150 --attack-back 150 …`）
    _abox = dict(grind.get("attack") or {})
    _abox_changed = []
    for _name, _arg in (("front", getattr(args, "attack_front", None)),
                        ("back", getattr(args, "attack_back", None)),
                        ("up", getattr(args, "attack_up", None)),
                        ("down", getattr(args, "attack_down", None))):
        if _arg is not None:
            _abox[_name] = int(_arg)
            _abox_changed.append(f"{_name}={int(_arg)}")
    if _abox_changed:
        grind["attack"] = _abox
        log(f"[攻击盒] CLI 覆盖：{' '.join(_abox_changed)}"
            f"（其余取 config.json）")

    # 键名校验：直接用 InputDriver 的扫描码表，避免"配了但发不出去"
    try:
        from src.core.input_driver import SCAN_CODES as _SCAN, VK_MAP as _VK
    except Exception:
        try:
            import src.core.input_driver as _id
            _SCAN = getattr(_id, "SCAN_CODES", {})
            _VK = getattr(_id, "VK_MAP", {})
        except Exception:
            _SCAN, _VK = {}, {}
    supported = sorted(set(_SCAN) | set(_VK))
    if args.list_keys:
        print("支持的单键名（共 %d）：" % len(supported))
        print("  " + " ".join(supported))
        return 0
    for role in ("attack_key", "jump_key"):
        key = str(grind.get(role, "")).lower()
        if supported and key not in supported:
            print(f"[失败] {role}='{key}' 不在支持的键名里。可用 --list-keys 查看。")
            return 2
    log(f"[按键] 攻击={grind.get('attack_key')} 跳跃={grind.get('jump_key')}")
    _sk = grind.get("skills")
    if isinstance(_sk, dict) and _sk:
        _aoe_k = (_sk.get("aoe") or {}).get("key") or "-"
        _sgl_k = (_sk.get("single") or {}).get("key") or "-"
        _push_k = (_sk.get("melee_push") or {}).get("key") or "-"
        log(f"[技能] 模式={_sk.get('mode', 'coexist')} aoe={_aoe_k} single={_sgl_k} melee_push={_push_k}")

    # ---- 双机：先决定帧来源，再决定要不要绑本地窗口 ----
    _net = dict(cfg.get("net") or {})
    _cap_mode = (args.capture_source or str(cfg.get("capture_source") or "local")).strip().lower()
    _sink_mode = (args.input_sink or str(cfg.get("input_sink") or "local")).strip().lower()
    _net_host = args.net_host or str(_net.get("host") or "").strip()
    _net_port = int(args.net_port or _net.get("port") or 8765)
    _net_token = args.net_token or str(_net.get("token") or "")
    if _cap_mode not in ("local", "tcp", "uvc"):
        _cap_mode = "local"
    if _sink_mode not in ("local", "tcp", "serial"):
        _sink_mode = "local"
    if _cap_mode == "tcp" and not _net_host:
        log("[失败] capture_source=tcp 但没给游戏机地址（--net-host 或 config.net.host）")
        return 2
    # ---- 串口硬件 HID 桥（C-299）：控制机 → ESP32-S3 → 游戏机 ----
    _ser = dict(cfg.get("serial") or {})
    _serial_port = (args.serial_port or str(_ser.get("port") or "COM3")).strip()
    _serial_baud = int(args.serial_baud or _ser.get("baud") or 921600)
    if _sink_mode == "serial" and not _serial_port:
        log("[失败] input_sink=serial 但没给串口（--serial-port 或 config.serial.port）")
        return 2

    wm = None
    hwnd = 0
    remote_src = None
    _shm_writer = None
    _override_srv = None
    _kvm_opts = resolve_kvm_bridge_options(args, cfg, _cap_mode, _sink_mode)

    def _cleanup_early():
        if _override_srv is not None:
            try:
                _override_srv.stop()
            except Exception:
                pass
        if remote_src is not None:
            try:
                remote_src.close()
            except Exception:
                pass
        if _shm_writer is not None:
            try:
                _shm_writer.close()
            except Exception:
                pass

    if _kvm_opts["shm_enabled"] and _cap_mode in ("uvc", "tcp"):
        try:
            from src.net.shm_writer import LkvmShmWriter
            _shm_writer = LkvmShmWriter(
                name=_kvm_opts["shm_name"],
                max_width=1920, max_height=1080, max_bpp=3,
            )
            log(f"[SHM] LKVM v1 双缓冲供图已启动 name={_shm_writer.name} "
                f"slot={_shm_writer.slot_size}B pid={_shm_writer.pid}")
        except Exception as exc:      # noqa: BLE001
            _shm_writer = None
            log(f"[SHM] 共享内存供图初始化失败（不影响打怪）：{exc}")

    if _cap_mode == "uvc":
        from src.net.frame_source import UvcFrameSource, RemoteScreenCapture
        try:
            _uvc_opts = resolve_uvc_options(args, cfg)
        except ValueError as exc:
            log(f"[失败] UVC 参数错误：{exc}")
            _cleanup_early()
            return 2
        remote_src = UvcFrameSource(
            device_index=_uvc_opts["device_index"],
            width=_uvc_opts["width"],
            height=_uvc_opts["height"],
            fps=_uvc_opts["fps"],
            fourcc=_uvc_opts["fourcc"],
            crop=_uvc_opts["crop"],
            output_size=_uvc_opts["output_size"],
            auto_crop=_uvc_opts["auto_crop"],
            buffersize=_uvc_opts["buffersize"],
            reconnect_sec=_uvc_opts["reconnect_sec"],
            stale_sec=_uvc_opts["stale_sec"],
            shm_writer=_shm_writer,
            log=log,
        ).start()
        frame = remote_src.read_wait(6.0)
        if frame is None:
            log(f"[失败] 打开采集卡失败 device={_uvc_opts['device_index']}（{remote_src.last_error}）")
            _cleanup_early()
            return 2
        rect = {"width": int(frame.shape[1]), "height": int(frame.shape[0])}
        cap = RemoteScreenCapture(remote_src, log=log)
        log(f"[双机] 帧源=uvc dev={_uvc_opts['device_index']} "
            f"请求={_uvc_opts['width']}x{_uvc_opts['height']}@{_uvc_opts['fps']}({_uvc_opts['fourcc']}) "
            f"auto_crop={_uvc_opts['auto_crop']} crop={remote_src.crop} out={_uvc_opts['output_size']} "
            f"首帧={rect['width']}x{rect['height']} "
            f"输出={_sink_mode if _sink_mode in ('tcp', 'serial') else 'local'}")
    elif _cap_mode == "tcp":
        from src.net.frame_source import TcpFrameSource, RemoteScreenCapture
        remote_src = TcpFrameSource(
            _net_host, _net_port, _net_token,
            connect_timeout=float(_net.get("connect_timeout_sec", 2.0) or 2.0),
            reconnect_sec=float(_net.get("reconnect_sec", 0.5) or 0.5),
            stale_sec=float(_net.get("stale_sec", 1.0) or 1.0),
            shm_writer=_shm_writer,
            log=log).start()
        frame = remote_src.read_wait(6.0)
        if frame is None:
            log(f"[失败] 连不上游戏机帧源 {_net_host}:{_net_port}（{remote_src.last_error}）")
            _cleanup_early()
            return 2
        rect = {"width": int(frame.shape[1]), "height": int(frame.shape[0])}
        cap = RemoteScreenCapture(remote_src, log=log)
        log(f"[双机] 帧源=tcp {_net_host}:{_net_port} 首帧={rect['width']}x{rect['height']}"
            f" 输出={_sink_mode if _sink_mode in ('tcp', 'serial') else 'local'}")
    else:
        # C-266：窗口绑定 —— 优先 --hwnd，其次 --window-* / config
        _wtitle = args.window_title or str(cfg.get("window_title") or "冒险岛怀旧服")
        _wproc = args.window_process or str(cfg.get("window_process") or "Maplestory_Classic.exe")
        wm = WindowManager(target_process_name=_wproc, target_window_title=_wtitle)
        hwnd = 0
        if getattr(args, "hwnd", 0):
            try:
                hwnd = int(args.hwnd)
                ok = wm.select_window(hwnd)     # C-268：必须看返回值（句柄可能已失效）
                if ok is False:
                    log(f"[窗口] --hwnd {hwnd} 已失效，自动回退按标题/进程查找")
                    hwnd = 0
                    # C-269：顺手把过期的 window_hwnd 从 config 里清掉，下次不用再试错的句柄
                    try:
                        if int(cfg.get("window_hwnd") or 0):
                            cfg["window_hwnd"] = 0
                            save_config(cfg)
                            log("[窗口] 已清除 config.window_hwnd（下次自动按标题/进程查找）")
                    except Exception as _e:      # noqa: BLE001
                        log(f"[窗口] 清除 config.window_hwnd 失败（忽略）：{_e}")
                else:
                    log(f"[窗口] 按 --hwnd 绑定：{hwnd}")
            except Exception as e:      # noqa: BLE001
                log(f"[窗口] --hwnd 绑定失败（{e}），回退按标题/进程查找")
                hwnd = 0
        if not hwnd:
            hwnd = wm.find_game_window()
        if not hwnd:
            log(f"[失败] 没找到游戏窗口（title={_wtitle!r} process={_wproc!r}）")
            return 2
        rect = wm.get_client_rect()
        if not rect:
            # C-268：客户区取不到（窗口最小化/已关闭/权限不足）→ 明确报错退出 2
            log(f"[失败] 取不到游戏客户区（hwnd={hwnd}，窗口可能已关闭/最小化，"
                f"或与游戏不同权限级导致 UIPI 拦截）")
            return 2
        log(f"[窗口] hwnd={hwnd} 客户区={rect['width']}x{rect['height']}")

        cap = __import__("src.vision.capture", fromlist=["ScreenCapture"]).ScreenCapture(
            wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
        frame = cap.capture_frame()
        cap.release()
        if frame is None:
            log("[失败] 抓不到画面")
            return 2
    # C-187：config 里的 client_size 只是记录值，以实际客户区为准；不一致要说出来，
    # 因为屏蔽区/模板裁剪都是按分辨率标的（屏蔽区另有自动缩放兜底）。
    _cs = cfg.get("client_size") or []
    if len(_cs) >= 2 and (int(_cs[0]) != int(rect["width"])
                          or int(_cs[1]) != int(rect["height"])):
        log(f"[分辨率] config.client_size={list(_cs)[:2]} 与实际客户区 "
            f"{rect['width']}x{rect['height']} 不一致 → 屏蔽区按 "
            f"{cfg.get('recognition_exclusion_base_size') or [1366, 768]} 自动缩放；"
            f"建议同步改 client_size（模板裁剪仍按实际画面复核）")
    grind.setdefault("screen_center_x", rect["width"] / 2.0)

    map_id = args.map or detect_map_id(frame)
    if not map_id:
        log("[失败] 无法识别地图，请用 --map 指定")
        _cleanup_early()
        return 2
    log(f"[地图] {map_id}")
    # C-287：统一 feet_offset 口径——locator 的 FOOT_OFFSET_PX 改由 config
    # （minimap_feet_offset_world / player_hat_to_feet，实配 38）注入，
    # 与 climber / platform_resolve / PathFSM 同源。
    try:
        from src.vision.minimap_locator import configure_foot_offset
        log(f"[定位] feet_offset（黄点→脚底）= {configure_foot_offset(cfg):.1f}px（config 口径）")
    except Exception as _exc:
        log(f"[定位] feet_offset 配置注入失败（忽略，用默认 45）：{_exc}")
    try:
        cfg["map_id"] = int(map_id)          # C-246：供 custom_fence_bounds 查表
        grind["map_id"] = int(map_id)        # C-382：供 ControlWorker / RopeSensor 加载本图专属绳梯模板
    except Exception:
        pass

    # C-188：地图数据「本地 WZ .img → assets/maps_offline.json」两级回退。
    # 以前这里写死 `LXX\BeiDou-Client` + 直接 load_map()，客户端不在（或多机/换目录/
    # .img 未解包）就抛 FileNotFoundError，连"只跑巡逻"都起不来。现在候选根目录来自
    # `--client-root` 与 config.client_root；都没有就读 map_pipeline 导出的离线 JSON，
    # 两者都没有才报错，且错误消息里列清每个候选的具体状态。
    roots = candidate_client_roots(cfg, extra=[args.client_root])
    # D-225：新地图（离线缓存里没有）优先从怀旧服 WZJS 出数据——它才是实际在跑的那个端。
    # 缓存已命中时默认不动它，除非 config: map_prefer_unity=true（强制以怀旧服为准）。
    unity_roots = [] if args.offline_only else candidate_unity_roots(cfg)
    try:
        map_dict, map_source = load_map_dict(map_id, roots,
                                             offline_path=args.offline_maps,
                                             allow_wz=not args.offline_only,
                                             unity_roots=unity_roots,
                                             allow_unity=not args.offline_only,
                                             prefer_unity=bool(cfg.get("map_prefer_unity")))
    except MapSourceError as exc:
        log("[失败] 地图数据不可用：")
        for line in str(exc).splitlines():
            log("   " + line.strip())
        _cleanup_early()
        return 2
    # C-289：瞬移边（TELEPORT_*）按配置启用 —— 键位取 `grind.teleport_key`，
    # 施法距离取 `physics.teleport_distance`。没配键位时保持旧行为（不生成瞬移边），
    # 因为"生成了却按不出键"会规划出执行不了的路线（C-287 起 PathFSM 有自动过滤，
    # 但图上不留边更干净）。
    # C-290：再加一层**统一开关** `grind.teleport_enabled`（bool，默认 true），
    # CLI `--teleport / --no-teleport` 三态覆盖（不传就跟随 config）。
    _tp_key = str((cfg.get("grind") or {}).get("teleport_key") or "").strip().lower()
    _tp_dist = float((cfg.get("physics") or {}).get("teleport_distance", 0) or 0)
    _tp_cfg_on = bool((cfg.get("grind") or {}).get("teleport_enabled", True))
    _tp_sw = getattr(args, "teleport", None)
    _tp_enabled = _tp_cfg_on if _tp_sw is None else bool(_tp_sw)
    _tp_on = bool(_tp_enabled and _tp_key and _tp_dist > 0)
    _tp_src = ("CLI --teleport" if _tp_sw is True
               else "CLI --no-teleport" if _tp_sw is False
               else "config grind.teleport_enabled")
    graph = PlatformGraphBuilder.build_from_map_dict(
        map_dict, merge_short_platforms=True,
        enable_teleport=_tp_on,
        teleport_distance_px=(_tp_dist if _tp_on else 150.0),
        movement_speed_percent=float(cfg.get("movement_speed_percent", 100) or 100))
    _tp_why = ""
    if not _tp_on:
        _tp_why = ("；开关=关（来源：" + _tp_src + "）" if not _tp_enabled
                   else "；未配置 grind.teleport_key" if not _tp_key
                   else "；physics.teleport_distance ≤ 0")
    log(f"[拓扑] 瞬移边生成={'开' if _tp_on else '关'}"
        f"（键 {_tp_key or '-'}，距离 {_tp_dist:.0f}px，开关={_tp_src}"
        f"={_tp_enabled}{_tp_why}）")
    _kind = ("分图JSON" if map_source.startswith("single:")
             else "离线JSON" if map_source.startswith("offline:")
             else "怀旧服WZJS" if map_source.startswith("unity:") else "WZ img")
    log(f"[地图数据] 来源={_kind} {map_source.split(':', 1)[1]}")
    log(f"[拓扑] 平台={len(graph.nodes)} 梯绳={len(graph.ladder_ropes)}")
    if _kind in ("离线JSON", "分图JSON"):
        log("[地图数据] 用的是离线缓存（canvas 与 foothold 同源，定位不受影响）；"
            "新图请先跑 tools/extract_retro_maps.py --source unity --map-id <id>")
        # D-225：缓存若是别的客户端导出的（例如测试端 v83 改造版），与实机地形/小地图会悄悄不一致。
        # 这里只告警不阻断——真正的强制口径是 config.map_prefer_unity=true。
        src = str(map_dict.get("_source") or "")
        if src and src != "retro_unity":
            log(f"[地图数据][警告] 该缓存来源是 `{src}`，不是怀旧服口径（retro_unity）；"
                f"若地形或小地图与实机不符，跑 "
                f"`python tools/extract_retro_maps.py --source unity --map-id {map_id} --overwrite`，"
                f"或把 config.map_prefer_unity 设为 true")

    locator = MinimapLocator(graph, pad_px=int(cfg.get("minimap_default_pad_px", 12)),
                             min_score=float(cfg.get("minimap_match_min_score", 0.55)),
                             map_id=int(map_id))
    locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    # C-187：按图标定（minimap_calibration / 按图 minimap_x_offset）与形态覆盖
    locator.configure_from_config(cfg, map_id=int(map_id))
    # C-203：城镇小地图把 NPC 也画成黄点（与玩家同色同尺寸），黄点检测咬上去就会
    # 靠 `prev` 连续性锁死（真机 world_x 卡 -152 达 40s+）。这里把地图 `life` 里的
    # NPC 世界坐标登记给定位器，投影成观测框像素后作为静态排斥点。
    _npc_n = locator.set_static_npcs(
        map_dict.get("npcs") or [],
        radius=float(cfg.get("minimap_npc_exclude_radius", 4.0) or 4.0))
    if _npc_n:
        log(f"[小地图] 静态 NPC 排斥点={_npc_n} 个"
            f"（半径 {locator.npc_exclude_radius:.1f}px，来自地图 life 节点）")
    _trim_info = (f" 2^mag={locator._mag_scale:.0f} trim=({locator._trim_x:.1f},{locator._trim_y:.1f})[{locator._trim_score:.2f}]"
                  if getattr(locator, "_use_mag_scale", False) else "")
    log(f"[小地图] 形态={locator.minimap_mode or '待判定'} "
        f"canvas={locator.canvas_size[0]:.0f}x{locator.canvas_size[1]:.0f} "
        f"x_offset={locator.x_offset:.1f}{_trim_info}")
    tracker = MinimapTracker()

    # C-278：角色预设**必须**在 DualDetector 初始化之前解析 —— 它决定模板目录和
    # 「该角色专用 best.onnx」。旧代码把这段放在检测器之后，导致 --player-profile
    # 只换了模板、模型永远用 config.player_model_path（换角色就得手改配置）。
    _prof_name = (getattr(args, "player_profile", "") or str(cfg.get("player_profile") or "default")).strip()
    _prof = resolve_profile(_prof_name, cfg)
    _tpl_dir = str(_prof.get("template_dir") or "")
    if not _tpl_dir or not os.path.isdir(_tpl_dir):
        _tpl_dir = ""
    if _prof.get("player_hat_to_feet") is not None:
        cfg["player_hat_to_feet"] = float(_prof["player_hat_to_feet"])
    if _prof.get("job"):
        cfg.setdefault("grind", {})["job"] = str(_prof["job"]).strip().lower()
    if _prof.get("model_path"):
        # 角色目录里的 best.onnx 优先于 config.player_model_path（下方 _pm 直接读它）
        cfg["player_model_path"] = _prof["model_path"]
    log(f"[人物] 预设={_prof['name']}（来源={_prof.get('origin')}）"
        f" 模板目录={_prof.get('template_dir_rel') or '（默认 assets/templates）'}"
        f" 模型={_prof.get('model_path_rel') or '无'}"
        f"({_prof.get('model_from') or '-'})"
        f" hat_to_feet={cfg.get('player_hat_to_feet')}"
        f" 职业={cfg['grind'].get('job')}")
    for _w in (_prof.get("warnings") or []):
        log(f"[人物][警告] {_w}")

    model_path = args.model or (cfg.get("monster_models") or {}).get(str(map_id)) or ""
    if not model_path and map_id:
        _auto_model = os.path.join(ROOT, "models", str(map_id), "best.onnx")
        if os.path.isfile(_auto_model):
            model_path = _auto_model
            log(f"[检测] 自动发现本图权重 models/{map_id}/best.onnx")
    if model_path and not os.path.isabs(model_path):
        model_path = os.path.join(ROOT, model_path)
    detector = None
    _intra = int(cfg.get("infer_intra_threads", 0) or 0)   # 0=自动 min(8, cpu)
    if not args.no_yolo and model_path and os.path.isfile(model_path):
        detector = YoloDetector(
            model_path,
            imgsz=int(cfg.get("monster_infer_imgsz", 640)),
            conf=float(cfg.get("monster_confidence", 0.35)),
            device=str(cfg.get("compute_device", "cpu")),
            intra_threads=_intra,
            exclusion_regions=cfg.get("recognition_exclusion_regions"),
            player_class_names=cfg.get("player_class_names") or ["player", "hero"],
            player_conf=float(cfg.get("player_yolo_confidence", 0.50)),
            regions_base_size=cfg.get("recognition_exclusion_base_size"),
        )
        log(f"[检测] {os.path.basename(model_path)} classes={detector.names} provider={detector.provider}")
        # C-238：把类别名交给控制线程，供 dying/drop 等类别过滤与预览标灰
        try:
            cfg.setdefault("_detector_names", dict(detector.names))
        except Exception:
            pass
        if detector.has_player_class:
            log(f"[检测] 人物类别命中 → ids={sorted(detector.player_ids)} "
                f"conf={detector.player_conf:.2f}")
        else:
            log(f"[检测] 模型不含人物类别 {cfg.get('player_class_names')} → "
                f"人物识别走 opencv 链路（fusion/yolo 自动降级）")
    else:
        log("[检测] 未加载模型（该图无权重或 --no-yolo）：只跑巡逻")
        detector = None

    # C-196/C-279：独立人物模型（assets/players/<角色名>/best.onnx，由上面的预设解析填进
    # cfg["player_model_path"]；models/player/ 已删除）。怪物模型不含
    # player 类时接入 DualDetector；player 框只来自专用模型，错帧推理控耗时。
    if detector is not None and not detector.has_player_class:
        _pm = str(cfg.get("player_model_path") or "")
        if _pm and not os.path.isabs(_pm):
            _pm = os.path.join(ROOT, _pm)
        if _pm and os.path.isfile(_pm):
            _pdet = YoloDetector(
                _pm,
                imgsz=int(cfg.get("player_infer_imgsz", 640)),
                conf=float(cfg.get("player_yolo_confidence", 0.50)),
                device=str(cfg.get("compute_device", "cpu")),
                intra_threads=_intra,
                exclusion_regions=cfg.get("recognition_exclusion_regions"),
                player_class_names=cfg.get("player_class_names") or ["player", "hero"],
                player_conf=float(cfg.get("player_yolo_confidence", 0.50)),
                regions_base_size=cfg.get("recognition_exclusion_base_size"),
            )
            if _pdet.has_player_class:
                _every = max(1, int(cfg.get("player_model_every", 2)))
                _on_demand = bool(cfg.get("player_on_demand", False))
                _miss_thr = max(1, int(cfg.get("nametag_miss_threshold", 2)))
                detector = DualDetector(detector, _pdet, player_every=_every,
                                        on_demand=_on_demand,
                                        nametag_miss_threshold=_miss_thr)
                _od_txt = (f"按需触发(miss>={_miss_thr})" if _on_demand
                           else f"错帧 every_n={_every}")
                log(f"[检测] player 模型接入：{os.path.basename(_pm)} "
                    f"names={_pdet.names} conf={_pdet.player_conf:.2f} "
                    f"imgsz={_pdet.imgsz}"
                    + (f"（钳制自 {_pdet.imgsz_clamped[0]}）" if _pdet.imgsz_clamped else "")
                    + f" {_od_txt}")
            else:
                log(f"[检测] player 模型 {_pm} 不含人物类别，忽略")

    driver = None
    driver_kind = "win32"
    if _sink_mode == "serial":
        # 硬件 HID 桥（C-299）：本机不注入任何键，全部经串口交给 ESP32-S3
        from src.net.serial_hid import SerialHidSink
        driver = SerialHidSink(_serial_port, _serial_baud, log=log).start()
        driver_kind = "serial"
        log(f"[输入] 串口 HID 桥 → {_serial_port} @ {_serial_baud}"
            f"（游戏机侧应识别为普通键盘/鼠标；固件 firmware/esp32s3_hid）")
    elif _sink_mode == "tcp":
        # 双机：键鼠不发本机，全部转给游戏机 agent（本机不需要 Interception / 不需要游戏窗口）
        from src.net.hid_sink import TcpHidSink
        driver = TcpHidSink(_net_host, _net_port, _net_token,
                            connect_timeout=float(_net.get("connect_timeout_sec", 2.0) or 2.0),
                            reconnect_sec=float(_net.get("reconnect_sec", 0.5) or 0.5),
                            log=log).start()
        driver_kind = "tcp"
    if driver is None and args.input_driver in ("auto", "interception"):
        try:
            from src.core.interception_driver import InterceptionDriver, available as _icpt_ok
            if args.input_driver == "interception" or _icpt_ok():
                driver = InterceptionDriver(hwnd, window_mgr=wm)
                driver_kind = "interception"
            elif args.input_driver == "interception":
                log("[失败] 指定了 interception，但驱动/DLL 不可用")
                _cleanup_early()
                return 3
        except Exception as exc:
            if args.input_driver == "interception":
                log(f"[失败] Interception 初始化失败：{exc}")
                _cleanup_early()
                return 3
            log(f"[输入] Interception 不可用（{exc}），回退 Win32")
    if driver is None:
        driver = InputDriver(hwnd, input_mode=args.input_mode)

    # ---------------- C-324：独立按键审计（透明包装，零驱动改动） ----------------
    _ka_cfg = dict((cfg or {}).get("key_audit") or {})
    _ka_enabled = bool(getattr(args, "record_keys", False)) or bool(_ka_cfg.get("enabled", False))
    _ka_sink = None
    if _ka_enabled:
        try:
            _ka_dir = (getattr(args, "key_audit_dir", "") or str(_ka_cfg.get("dir") or "logs")).strip() or "logs"
            _ka_path = os.path.join(_ka_dir, "key_audit_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S"))
            _ka_sink = KeyAuditSink(
                driver, _ka_path,
                queue_max=int(_ka_cfg.get("queue_max", 8192) or 8192),
                flush_ms=int(_ka_cfg.get("flush_ms", 200) or 200),
                log=log,
            )
            driver = _ka_sink              # 之后 ControlWorker / vision._tap_driver / finally 全都走这里
            driver_kind = f"{driver_kind}+key-audit"
            log(f"[按键审计] 已开启 → {_ka_path}")
        except Exception as exc:           # noqa: BLE001
            _ka_sink = None
            log(f"[按键审计] 启动失败（不影响挂机）：{exc}")

    # ---------------- C-329：毫秒级发键调度（消除 40Hz 网格量化 / 超短脉冲 / dup） ----------------
    # 注意：`key_timing` 在 config 的 **grind 段**里（与 control_hz 同级）
    _kt_cfg = dict(((cfg or {}).get("grind") or {}).get("key_timing") or {})
    if bool(_kt_cfg.get("enabled", True)):
        try:
            from src.core.key_scheduler import KeyScheduler

            _mp = float(_kt_cfg.get("min_pulse_ms", 35) or 35)
            _mr = float(_kt_cfg.get("min_repress_ms", 35) or 35)
            driver = KeyScheduler(
                driver,
                min_pulse_ms=_mp,
                min_repress_ms=_mr,
                pulse_range_ms=tuple(_kt_cfg.get("pulse_range_ms") or (38, 58)),
                repress_range_ms=tuple(_kt_cfg.get("repress_range_ms") or (38, 58)),
                stagger_keep_p=float(_kt_cfg.get("stagger_keep_p", 0.05) or 0.05),
                stagger_ms=tuple(_kt_cfg.get("stagger_ms") or (5, 22)),
                jitter_ms=tuple(_kt_cfg.get("jitter_ms") or (0, 3)),
                log=log,
            )
            driver_kind = f"{driver_kind}+sched"
            log(f"[发键] 毫秒级调度已启用（最小脉宽 {_mp:.0f}ms / 重按间隔 {_mr:.0f}ms，"
                f"抖动 {tuple(_kt_cfg.get('jitter_ms') or (0, 3))}ms）")
        except Exception as exc:           # noqa: BLE001
            log(f"[发键] 调度器启动失败（退回直发）：{exc}")

    log(f"[输入] driver={driver_kind} mode={getattr(driver, 'input_mode', args.input_mode)} "
        f"dry_run={args.dry_run}")
    if driver_kind == "interception" and not args.dry_run:
        log("[输入] 使用驱动级注入：不受 UIPI 限制，可向管理员窗口发键")

    # 客户端若以管理员运行，非提升进程的模拟按键会被 UIPI 全部拦掉
    # （tcp 输出由游戏机本地 agent 注入，本机不涉及 UIPI，跳过该检查）
    if not args.dry_run and driver_kind not in ("interception", "tcp", "serial"):
        try:
            ok, why = driver.check_input_readiness()
        except Exception as exc:
            ok, why = True, f"（检查异常，跳过：{exc}）"
        if not ok:
            log(f"[失败] {why}")
            log("[提示] 装 Interception 驱动（drivers\\install-interception.exe /install）"
                "或改用管理员运行")
            _cleanup_early()
            return 3

    # C-278：角色预设已在检测器之前解析（`_prof` / `_tpl_dir`），这里不再重复读配置。
    vision = VisionWorker(wm, locator, detector, tracker,
                          frame_source=(cap.capture_frame if remote_src is not None else None),
                          template_dir=_tpl_dir,
                          yolo_every_n=int(cfg.get("monster_infer_interval_frames", 3)),
                          log=log, graph=graph,
                          hat_to_feet=float(cfg.get("player_hat_to_feet", 62.0) or 62.0),
                          player_mode=str(cfg.get("player_detector_mode", "fusion")),
                          player_class_names=cfg.get("player_class_names") or ["player", "hero"],
                          player_conf=float(cfg.get("player_yolo_confidence", 0.50)),
                          exclusion_regions=cfg.get("recognition_exclusion_regions"),
                          regions_base_size=cfg.get("recognition_exclusion_base_size"),
                          nametag_masked=bool(cfg.get("player_nametag_masked", True)),
                          nametag_masked_thr=float(cfg.get("player_nametag_masked_thr", 0.60)),
                          status_bars=cfg.get("status_bars"),
                          fill_cfg=cfg.get("frame_fill"),
                          facing_cfg=cfg.get("visual_facing"))
    if remote_src is not None:
        # 双机：把远程采集器挂到视觉线程上，RopeClimber / RopeSensor 也复用它
        vision.cap = cap
    # C-301（SKILL.md Phase 1/2）：把 HID 驱动与移速接给视觉线程，消费子帧点按脉冲进 Kalman
    vision._tap_driver = driver
    vision._walk_speed_px_s = 125.0 * float(cfg.get("movement_speed_percent", 100) or 100) / 100.0
    log(f"[人物] 模式={vision.player_mode}（生效={vision.effective_player_mode()}）"
        f" 类别={vision.player_class_names} conf={vision.player_conf:.2f}")
    _al = getattr(vision, "_anchor_locator", None)
    _nt = getattr(_al, "_nt", None) if _al is not None else None
    if _nt is not None and getattr(_al, "nametag_masked", False):
        log(f"[人物] 铭牌文字验证=开（文字像素 {_nt['coverage']:.0%}，阈值 "
            f"{_al.nametag_masked_thr:.2f}；背景换了不降分，别人的名字会被挡）")
    else:
        log("[人物] 铭牌文字验证=关（回退整块灰度匹配）")
    control = ControlWorker(vision, driver, graph, grind, dry_run=args.dry_run, log=log)
    if _ka_sink is not None:
        _ka_sink.state_fn = lambda: getattr(control, "state", "")
    _pot = getattr(control, "potions", {}) or {}
    if not _pot.get("enabled", True):
        log("[药水] 自动加血/加蓝=挂起（potions.enabled=false）："
            "当前测试端血蓝条几何与实际端不同，读数为伪值；"
            "状态栏仍采样但不按键，实际端适配后再开")
    else:
        log(f"[药水] 自动加血/加蓝=开（HP<{_pot.get('hp_threshold', 0)*100:.0f}% → {_pot.get('hp_key')}，"
            f"MP<{_pot.get('mp_threshold', 0)*100:.0f}% → {_pot.get('mp_key')}）")
    if args.home_pid:
        if args.home_pid not in graph.nodes:
            log(f"[失败] --home-pid {args.home_pid} 不在地图 {map_id} 的平台表里"
                f"（可选：{sorted(graph.nodes)[:40]}）")
            _cleanup_early()
            try:
                driver.release_all_keys()
                _c = getattr(driver, "close", None)
                if callable(_c):
                    _c()
            except Exception:
                pass
            return 2
        control.home_pid = int(args.home_pid)
        _n = graph.nodes[control.home_pid]
        log(f"[巡逻] 平台固定为 #{control.home_pid}"
            f"（y={_n.y:.0f} x=[{_n.x_min:.0f},{_n.x_max:.0f}] len={_n.length:.0f}）；"
            f"走不到就先 PathFSM 过去")
    _viewer = None
    if preview_enabled or args.debug_video:
        from src.vision.debug_overlay import DebugViewer
        from src.core.run_logger import RunLogger  # noqa: F401  (仅确保依赖可用)
        import time as _t
        vpath = args.debug_video
        if vpath and not os.path.isabs(vpath) and not vpath.endswith(".mp4"):
            vpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs",
                                 _t.strftime("debug_%Y%m%d_%H%M%S.mp4"))
        elif vpath and not vpath.endswith(".mp4"):
            vpath = vpath + ".mp4"
        # C-199：主界面窗 + 独立小地图/拓扑窗（graph 决定拓扑窗画台阶/绳梯还是退化小地图）
        _viewer = DebugViewer(preview=bool(preview_enabled), video_path=vpath or None,
                              scale=float(args.debug_scale), log=log,
                              exclusion_regions=cfg.get("recognition_exclusion_regions"),
                              regions_base_size=cfg.get("recognition_exclusion_base_size"),
                              minimap_scale=float(args.debug_minimap_scale),
                              graph=graph)
        _viewer.start()

    vision.start()
    control.start()

    # ---------------- C-280：遥测 / 网页标注帧 / EXP OCR ----------------
    # 三样都是旁路：初始化失败只降级，绝不让打怪起不来。
    _tel = None
    _lease = None
    _ocr = None
    _preview_stats = {"encoded": 0}
    _regions_for = _make_regions_resolver(
        cfg.get("recognition_exclusion_regions"),
        cfg.get("recognition_exclusion_base_size"))
    try:
        _tel = TelemetryWriter(cfg.get("live_telemetry"))
        log(f"[遥测] live_telemetry → {_rel(_tel.path)}（{_tel.hz:.1f}Hz，"
            f"{'开启' if _tel.enabled else '关闭'}）")
    except Exception as exc:                       # noqa: BLE001
        _tel = None
        log(f"[遥测] 初始化失败（不影响挂机）：{exc}")
    try:
        _lease = PreviewLease(cfg.get("live_telemetry"))
        if _lease.enabled:
            # 小游戏接管时网页会写 override=true → 主程序停画、喝药也停
            control.override_check = lambda: bool(_lease.state()[1])
        log(f"[遥测] 网页标注帧={'按需 ' + format(_lease.hz, '.1f') + 'Hz（租约 '
                                 + format(_lease.ttl, '.1f') + 's）' if _lease.enabled else '关闭'}"
            f" → {_rel(_lease.jpg_path)}；无租约时零绘制/零编码")
    except Exception as exc:                       # noqa: BLE001
        _lease = None
        log(f"[遥测] 标注帧初始化失败（不影响挂机）：{exc}")
    try:
        _ocr_cfg = cfg.get("status_bar_ocr") or {}
        if _ocr_cfg.get("enabled", True):
            _ocr = StatusOcrWorker(vision, bars_cfg=cfg.get("status_bars"),
                                   ocr_cfg=_ocr_cfg, log=log)
            _ocr.start()
            control._ocr_worker = _ocr   # C-301：小游戏接管期间同步休眠 OCR 线程
            _roi_src = "config.status_bar_ocr.roi" if _ocr_cfg.get("roi") else "status_bars 推导"
            log(f"[经验] EXP OCR 线程启动（{_ocr.hz:.1f}Hz，ROI={_roi_src}，"
                f"窗口={_ocr.tracker.window_sec:.0f}s；主循环不参与 OCR）")
        else:
            log("[经验] EXP OCR 关闭（status_bar_ocr.enabled=false）")
    except Exception as exc:                       # noqa: BLE001
        _ocr = None
        log(f"[经验] EXP OCR 启动失败（不影响挂机）：{exc}")

    # ---------------- C-309：本机回环 NDJSON 测谎接管服务（127.0.0.1:24910） ----------------
    if _kvm_opts["override_enabled"]:
        try:
            from src.net.override_server import OverrideServer

            # C-320：提示音参数 —— CLI 三态优先，其次 config.override_server.{alert_enabled,alert_wav}
            _ov_cfg = dict((cfg or {}).get("override_server") or {})
            _alert_enabled = (bool(args.override_alert) if args.override_alert is not None
                              else bool(_ov_cfg.get("alert_enabled", True)))
            _alert_wav = (args.override_alert_wav or str(_ov_cfg.get("alert_wav") or "")).strip()
            _alert = OverrideAlert(enabled=_alert_enabled, wav_path=_alert_wav, log=log)
            log(f"[接管] 提示音={'开' if _alert_enabled else '关'}"
                f"（{'wav: ' + _alert_wav if _alert_wav else '系统 Beep 三连'}）")

            def _on_override_change(active: bool, meta: dict) -> None:
                # 只做边沿判断 + 起 daemon 线程（微秒级），绝不在这里发声/阻塞
                try:
                    _alert.on_change(bool(active), meta)
                except Exception:
                    pass
                try:
                    vision.set_paused(bool(active))
                except Exception:
                    pass
                if _ocr is not None:
                    try:
                        _ocr.set_paused(bool(active))
                    except Exception:
                        pass
                log(f"[接管] {'激活' if active else '结束'} {meta}")

            _override_srv = OverrideServer(
                driver,
                host=_kvm_opts["override_host"],
                port=_kvm_opts["override_port"],
                on_override_change=_on_override_change,
                log=log,
            ).start()
            log(f"[接管] 回环 NDJSON 服务已启动 {_override_srv.host}:{_override_srv.bound_port} "
                f"（start/heartbeat/move_rel/mouse_button/click/end；看门狗自动恢复）")
        except Exception as exc:                   # noqa: BLE001
            _override_srv = None
            log(f"[接管] 回环接管服务启动失败（不影响挂机）：{exc}")

    # 合并网页租约 override 与回环 NDJSON 接管态，任一激活即冻结打怪与识别
    if (_lease is not None and _lease.enabled) or _override_srv is not None:
        control.override_check = lambda: bool(
            (_lease is not None and _lease.enabled and _lease.state()[1])
            or (_override_srv is not None and _override_srv.override_active)
        )

    # ---------------- C-325：锚点中点重设入口 ----------------
    # 两条入口都只做一件事：给控制线程置一个标志位（不阻塞、不触碰状态机）。
    _anchor_req = {"path": os.path.abspath(getattr(args, "anchor_request_file", "")
                                           or os.path.join("logs", "anchor_reset.req")),
                   "at": 0.0}

    def _poll_anchor_request(now_ts: float) -> None:
        """读请求文件（网页点「以当前位置设为中点」时写）。消费后立即删除。"""
        if now_ts - _anchor_req["at"] < 0.2:      # 5Hz 足够，避免 40Hz 下每帧 stat
            return
        _anchor_req["at"] = now_ts
        _p = _anchor_req["path"]
        try:
            if not os.path.isfile(_p):
                return
            try:
                os.remove(_p)
            except OSError:
                pass
            control.request_anchor_reset()
            log("[锚点] 收到请求文件 → 以当前位置重设巡逻中点")
        except Exception:
            pass

    if bool(getattr(args, "control_stdin", False)):
        def _ctl_stdin_reader() -> None:
            """读 stdin NDJSON 指令；EOF / 管道断开 → 静默退出（绝不刷日志）。"""
            try:
                for _line in sys.stdin:
                    _line = (_line or "").strip()
                    if not _line:
                        continue
                    try:
                        _msg = json.loads(_line)
                    except Exception:
                        continue
                    _cmd = str((_msg or {}).get("cmd") or "").strip().lower()
                    if _cmd in ("anchor_reset", "reset_anchor", "set_anchor_center"):
                        try:
                            control.request_anchor_reset()
                            log("[锚点] 收到 stdin 指令 → 以当前位置重设巡逻中点")
                        except Exception:
                            pass
            except Exception:
                return

        threading.Thread(target=_ctl_stdin_reader, name="ctl-stdin", daemon=True).start()

    t0 = time.time()
    samples = []
    try:
        _unlimited = float(args.seconds) <= 0.0
        _arrived_at = None
        while control.is_alive():
            _poll_anchor_request(time.time())
            if not _unlimited and (time.time() - t0) >= float(args.seconds):
                log(f"[停止] 到达时长上限 {args.seconds:.0f}s")
                break
            # C-224：到点自动停 —— 目标平台站稳（PathFSM 结束 ok=True 或已稳居 home_pid）
            if args.stop_on_arrive and getattr(args, "home_pid", None):
                _snap0 = vision.snapshot()
                _pid = getattr(_snap0, "map_platform_id", None)
                _tgt = int(args.home_pid)
                _pf = getattr(control, "path_fsm", None)
                _pf_done_ok = bool(_pf is not None and getattr(_pf, "done", False)
                                   and getattr(_pf, "ok", False))
                _stop, _arrived_at = should_stop_on_arrive(
                    time.time(), _arrived_at, _pid, _tgt, need_sec=0.5, path_fsm=_pf)
                _settled = bool(_stop and not _pf_done_ok)
                if _settled or _pf_done_ok:
                    _elapsed = time.time() - t0
                    _st = getattr(getattr(control, "path_fsm", None), "stats", None)
                    log(f"[到达] 已到目标平台 #{_tgt}（pid={_pid}，PathFSM ok={_pf_done_ok}）"
                        f"→ 自动退出，用时 {_elapsed:.1f}s"
                        + (f"，边完成={getattr(_st, 'edges_done', '?')}"
                           f"，重规划={getattr(_st, 'replans', '?')}" if _st else ""))
                    break
            time.sleep(0.05)
            # C-280：每轮只取一次快照 + 一次帧引用，供「桌面预览窗口」「网页标注帧」
            # 「遥测」三处复用 —— 任何一方都不许再单独抓屏（C-193 的教训）。
            try:
                _snap = vision.snapshot()
                _frame = vision.latest_frame()
                _age = vision.latest_frame_age()
                _frame_ok = _frame is not None and _age <= 0.5
                _held = list(getattr(driver, "active_keys", {}) or [])
                _fps = float(getattr(vision, "frames", 0)) / max(1e-3, time.time() - t0)
                _dbg = getattr(control, "dbg", None) or {}
                _band = _dbg.get("band")
                _fw_at = _dbg.get("fence_world_at")
                _extra = {
                    "attack_box": getattr(control, "last_box", None),
                    "target_pid": getattr(control, "home_pid", None),
                    "patrol_target": _dbg.get("patrol_target"),
                    "target_center": _dbg.get("target_center"),
                    # C-238：回身盒（two_way=false 时才有）+ 攻击盒命中集合 +
                    # 需过滤类别 + 当前生效的围栏来源（world=wfence / screen=sfence）
                    "rear_box": _dbg.get("rear_box"),
                    "attack_targets": _dbg.get("attack_targets"),
                    "filter_classes": _dbg.get("filter_classes"),
                    "fence_src": _dbg.get("fence_src"),
                    # C-286：**世界坐标围栏**（拓扑图专用，世界口径）——与下面的
                    # fence_lo/hi（屏幕 band，画面像素，视频叠加层用）严格解耦，
                    # 网页拓扑 px() 投影只许吃世界坐标，杜绝 77~1289 画到 #1 偏左。
                    "fence_world_lo": _dbg.get("fence_world_lo"),
            # C-325：锚点巡逻中点（拓扑/网页显示用）
            "anchor_center_x": _dbg.get("anchor_center_x"),
            "anchor_locked": _dbg.get("anchor_locked"),
            "patrol_range_mode": _dbg.get("patrol_range_mode"),
                    "fence_world_hi": _dbg.get("fence_world_hi"),
                    "fence_pid": _dbg.get("fence_pid"),
                    "fence_world_age": (round(time.perf_counter() - float(_fw_at), 2)
                                        if _fw_at else None),
                    # 血蓝条在测试端是伪值（D-140 挂起）：HUD 要标"未标定"，
                    # 否则全血时预览上写着 hp 16%，看的人会被带偏。
                    "bars_trusted": bool(
                        (getattr(control, "potions", {}) or {}).get("enabled", True)),
                }
                if _band:
                    _extra["fence_lo"], _extra["fence_hi"] = _band[0], _band[1]
                # ① 网页标注帧：只在「有活跃租约 + 未接管 + 到刷新节拍」时绘制与编码。
                #    没有网页在看时，这里只剩一次几十字节的租约文件读 —— 零绘制零编码。
                _lease_state = (False, False)
                _ov_st = _override_srv.status() if _override_srv is not None else None
                _srv_ov = bool(_ov_st and _ov_st.get("override_active"))
                if _srv_ov:
                    _extra["override_game_type"] = str(_ov_st.get("override_game_type") or "")
                    _extra["override_phase"] = str(_ov_st.get("override_phase") or "")
                    _extra["override_started_at"] = float(_ov_st.get("override_started_at") or 0.0)
                if _lease is not None:
                    _lease_state = _lease.state()
                    _ov_now = bool(_lease_state[1] or _srv_ov)
                    if _lease_state[0] and not _ov_now and _frame_ok and _lease.due():
                        # 屏蔽区按当前帧尺寸换算（同一尺寸只算一次），与桌面 --preview 一致
                        _excl = _regions_for(_frame.shape)
                        if _excl:
                            _extra["exclusion_regions"] = _excl
                        _jpg = _encode_preview_jpeg(_frame, _snap, control, _held, _fps, _extra, _lease)
                        if _jpg and _lease.publish_jpeg(_jpg):
                            _preview_stats["encoded"] += 1
                else:
                    _ov_now = _srv_ov
                _tel_lease_state = (_lease_state[0], _ov_now)
                # ② 桌面预览窗口（--preview）：与网页标注帧共用同一套 _extra
                if _viewer is not None and _frame_ok:
                    _viewer.submit(_frame, _snap, getattr(control, "state", ""),
                                   getattr(control, "path_fsm", None), _held, _fps, _extra)
                # ③ 遥测（自带节流，默认 5Hz）
                if _tel is not None:
                    _ocr_state = _ocr.snapshot() if _ocr is not None else None
                    _tel.publish(_telemetry_payload(
                        snap=_snap, control=control, fps=_fps,
                        elapsed=time.time() - t0, map_id=map_id,
                        lease_state=_tel_lease_state, ocr_state=_ocr_state,
                        extra=_extra, preview_stats=_preview_stats))
            except Exception:
                pass
            s = vision.snapshot()
            if s.dot_norm != (0.0, 0.0):
                samples.append((round(time.time() - t0, 1), round(s.dot_norm[0], 4),
                                len(s.monsters), control.state))
    except KeyboardInterrupt:
        log("[停止] Ctrl+C")
    finally:
        # C-172：每一段都单独兜住异常 —— 以前 _viewer.stop() 抛错会直接截断
        # finally，导致 driver.release_all_keys() 不执行 → 粘键。
        for _step in (
            (lambda: _override_srv.stop()) if _override_srv is not None else None,
            (lambda: _ocr.stop()) if _ocr is not None else None,
            (lambda: _viewer.stop()) if _viewer is not None else None,
            control.stop,
            vision.stop,
            lambda: control.join(timeout=2),
            lambda: vision.join(timeout=2),
            (lambda: remote_src.close()) if remote_src is not None else None,
            (lambda: _shm_writer.close()) if _shm_writer is not None else None,
            driver.release_all_keys,
        ):
            if _step is None:
                continue
            try:
                _step()
            except Exception:
                pass
        # C-172：Interception 上下文必须显式销毁，否则退出瞬间仍在 KEY_DOWN 的键
        # 会被系统自动重复（游戏里表现为"某个键一直按着"）。
        try:
            _closer = getattr(driver, "close", None)
            if callable(_closer):
                _closer()
        except Exception:
            pass

    if samples:
        xs = [s[1] for s in samples]
        log(f"[轨迹] 黄点 nx 采样 {len(samples)} 次  min={min(xs):.4f} max={max(xs):.4f} "
            f"跨度={max(xs) - min(xs):.4f}")
        for s in samples[::max(1, len(samples) // 8)]:
            log(f"   t={s[0]:>4}s nx={s[1]:.4f} 目标={s[2]} 状态={s[3]}")

    snap = vision.snapshot()
    _ocr_final = None
    try:
        _ocr_final = _ocr.snapshot() if _ocr is not None else None
        if _tel is not None:
            _end = _telemetry_payload(snap=snap, control=control, fps=0.0,
                                      elapsed=time.time() - t0, map_id=map_id,
                                      lease_state=(False, False), ocr_state=_ocr_final,
                                      extra={}, preview_stats=_preview_stats)
            _end.update(running=False, stopped=True)
            _tel.publish(_end, force=True)
    except Exception:
        pass
    log(f"[结束] 视觉帧={getattr(vision, 'frames', 0)} "
        f"定位失败={getattr(vision, 'locate_fail', 0)} "
        f"动作={control.actions} 最后状态={control.state}")
    log(f"[结束] 位置=({snap.world_x:.0f},{snap.world_y:.0f}) 平台={snap.platform_id} "
        f"目标={len(snap.monsters)} 推理={snap.infer_ms:.1f}ms")
    try:
        json.dump({"frames": getattr(vision, "frames", 0),
                   "locate_fail": getattr(vision, "locate_fail", 0),
                   "actions": control.actions, "state": control.state,
                   "dot_norm": snap.dot_norm, "targets": len(snap.monsters),
                   "infer_ms": snap.infer_ms, "log": LOG_PATH,
                   "exp": (_ocr_final or {})},
                  open(os.path.join(LOG_DIR, "last_run.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    except Exception:
        pass
    log(f"[结束] 日志: {LOG_PATH}")
    if args.dry_run:
        log("[提示] 本次是干跑：没有发送任何按键。实跑请在【管理员】命令行执行：")
        log(f"        .venv\\Scripts\\python.exe tools\\run_grind.py --seconds 120")
    return 0


class _NullVision(VisionWorker):
    """无检测器时的视觉线程（只看定位）。"""

    def __init__(self, window, locator, tracker, log):
        super().__init__(window, locator, detector=None, tracker=tracker, yolo_every_n=999, log=log)

    def run(self):
        if self.frame_source is not None:
            # 双机：帧来自游戏机，本机不建 ScreenCapture
            n = 0
            while not self._stopped.is_set():
                t0 = time.perf_counter()
                frame = self.frame_source()
                if frame is None:
                    time.sleep(0.05)
                    continue
                n += 1
                self.frames = n
                res = self.tracker.detect(frame)
                loc = self.locator.locate(frame, res) if getattr(res, "is_detected", False) else None
                with self._lock:
                    self._snapshot = Snapshot(ts=time.perf_counter(),
                                              world_x=float(loc.world_x) if loc else 0.0,
                                              world_y=float(loc.world_y) if loc else 0.0,
                                              platform_id=loc.platform_id if loc else None,
                                              frame_hw=frame.shape[:2])
                sleep = self.interval - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
            return
        from src.vision.capture import ScreenCapture as _SC
        self.cap = _SC(self.window, use_async_thread=False, prefer_wgc=True, max_fps=60)
        n = 0
        while not self._stopped.is_set():
            t0 = time.perf_counter()
            frame = self.cap.capture_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            n += 1
            self.frames = n
            res = self.tracker.detect(frame)
            loc = self.locator.locate(frame, res) if getattr(res, "is_detected", False) else None
            with self._lock:
                self._snapshot = Snapshot(ts=time.perf_counter(),
                                          world_x=float(loc.world_x) if loc else 0.0,
                                          world_y=float(loc.world_y) if loc else 0.0,
                                          platform_id=loc.platform_id if loc else None,
                                          frame_hw=frame.shape[:2])
            sleep = self.interval - (time.perf_counter() - t0)
            if sleep > 0:
                time.sleep(sleep)
        self.cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
