"""bench_rope_grab_dual.py - 双机全链路 50 轮闭环爬绳压测工具（C-374 / D-321）。

严禁在双机模式下使用单机旧脚本 `tools/test_rope_grab_rate.py`。
本工具全程走双机纯硬件链路：
  - 画面输入：`UvcFrameSource` / `TcpFrameSource` + `RemoteScreenCapture`
  - 键鼠输出：`SerialHidSink` / `TcpHidSink`（经 `KeyScheduler`）或 `--dry-run`
  - 状态感知：`VisionWorker` + `MinimapLocator` + `RopeSensor`（40px 纯绳段切片）+ `ClimbSession`

用法：
  1. 列出 211040000 可选目标绳（纯离线查看拓扑，零硬件依赖）：
     .venv\\Scripts\\python.exe tools\\bench_rope_grab_dual.py --map 211040000 --list-ropes
  2. 双机实机 50 轮闭环压测（带旁观预览窗）：
     .venv\\Scripts\\python.exe tools\\bench_rope_grab_dual.py --map 211040000 --rounds 50 --preview
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Optional

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core.player_profiles import resolve_profile
from src.engine.dual_rope_bench import (
    DualBenchConfig,
    DualRopeBenchFSM,
    format_bench_summary,
    list_bench_targets,
    select_bench_target,
    summarize_bench_records,
)
from src.engine.grind_bot import VisionWorker
from src.vision.offline_maps import (
    MapSourceError,
    candidate_client_roots,
    candidate_unity_roots,
    load_map_dict,
)
from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.rope_climber import RopeClimber
from src.engine.rope_sensor import RopeSensor
from src.vision.minimap_locator import MinimapLocator
from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import configure_foot_offset
from src.vision.x_kalman import NavState
from tools.run_grind import detect_map_id, resolve_uvc_options


def _load_cfg_json(path: str) -> dict:
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f) or {}
    return {}


class DryRunHidSink:
    """只记录不发真实按键的空输入桩（用于 `--dry-run` 验证链路）。"""

    input_mode = "dry_run"

    def __init__(self, log: Callable[[str], None] = print) -> None:
        self.log = log
        self.active_keys = {}

    def key_down(self, key: str) -> None:
        self.active_keys[str(key).lower()] = time.perf_counter()

    def key_up(self, key: str) -> None:
        self.active_keys.pop(str(key).lower(), None)

    def tap(self, key: str, duration: float = 0.05) -> None:
        _ = (key, duration)

    def release_all_keys(self) -> None:
        self.active_keys.clear()

    def close(self) -> None:
        self.release_all_keys()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="双机全链路闭环爬绳 50 轮压测工具")
    p.add_argument("--config", default=os.path.join(ROOT, "config.json"),
                   help="配置文件路径（默认 config.json）")
    p.add_argument("--map", type=int, default=211040000,
                   help="目标地图 ID（默认 211040000；传 0 则自动识别首帧小地图）")
    p.add_argument("--ladder-id", type=int, default=None,
                   help="指定测试绳 ladder_id（不指定则自动选择可往返的宽台绳）")
    p.add_argument("--list-ropes", action="store_true",
                   help="只列出该地图可用爬绳目标并退出（不连采集卡、不发键）")
    p.add_argument("--rounds", type=int, default=50, help="压测总轮数（默认 50）")
    p.add_argument("--offset-min", type=float, default=50.0, help="随机错位最小距离 px（默认 50）")
    p.add_argument("--offset-max", type=float, default=160.0, help="随机错位最大距离 px（默认 160）")
    p.add_argument("--max-consec-failures", type=int, default=5,
                   help="连续失败多少轮自动安全中止（默认 5）")
    p.add_argument("--seed", type=int, default=None, help="随机种子（可选，便于复现）")
    p.add_argument("--jsonl", default="", help="逐轮明细输出 JSONL 路径（默认 logs/rope_bench_*.jsonl）")
    p.add_argument("--dry-run", action="store_true", help="干跑（连接画面与识别，不输出真实按键）")
    p.add_argument("--preview", action="store_true", help="开启桌面旁观预览小窗（不抢焦点）")
    p.add_argument("--offline-only", action="store_true", help="仅使用本地分图/离线缓存")
    p.add_argument("--golden-diag", action="store_true",
                   help="对比实验：开启宽台行进间黄金斜跳（默认关闭）")
    p.add_argument("--no-golden-diag", action="store_true",
                   help="向后兼容开关：关闭宽台黄金斜跳（C-375 起默认即关闭）")
    p.add_argument("--player-profile", default="",
                   help="角色预设名（默认读 config.player_profile）")

    # 双机采集 / HID 参数（禁止本地抓屏与本地合成按键）
    p.add_argument("--capture-source", choices=("uvc", "tcp"), default="uvc",
                   help="双机帧源（uvc 或 tcp，默认 uvc）")
    p.add_argument("--uvc-index", type=int, default=None)
    p.add_argument("--uvc-size", default="")
    p.add_argument("--uvc-fps", type=int, default=0)
    p.add_argument("--uvc-fourcc", default="")
    p.add_argument("--capture-crop", default="")
    p.add_argument("--uvc-output-size", default="")

    p.add_argument("--input-sink", choices=("serial", "tcp"), default="serial",
                   help="双机键鼠输入输出（serial 或 tcp，默认 serial）")
    p.add_argument("--serial-port", default="")
    p.add_argument("--serial-baud", type=int, default=0)
    p.add_argument("--net-host", default="")
    p.add_argument("--net-port", type=int, default=0)
    p.add_argument("--net-token", default="")
    return p


def _load_map_and_graph(args, cfg: dict, map_id: int, log: Callable[[str], None]):
    roots = candidate_client_roots(cfg)
    unity_roots = [] if args.offline_only else candidate_unity_roots(cfg)
    map_dict, map_source = load_map_dict(
        int(map_id),
        roots,
        allow_wz=not args.offline_only,
        unity_roots=unity_roots,
        allow_unity=not args.offline_only,
        prefer_unity=bool(cfg.get("map_prefer_unity")),
    )
    _tp_key = str((cfg.get("grind") or {}).get("teleport_key") or "").strip().lower()
    _tp_dist = float((cfg.get("physics") or {}).get("teleport_distance", 0) or 0)
    _tp_on = bool(((cfg.get("grind") or {}).get("teleport_enabled", True)) and _tp_key and _tp_dist > 0)
    graph = PlatformGraphBuilder.build_from_map_dict(
        map_dict,
        merge_short_platforms=True,
        enable_teleport=_tp_on,
        teleport_distance_px=(_tp_dist if _tp_on else 150.0),
        movement_speed_percent=float(cfg.get("movement_speed_percent", 100) or 100),
    )
    log(f"[地图] id={map_id} 来源={map_source} 平台={len(graph.nodes)} 梯绳={len(graph.ladder_ropes)}")
    return map_dict, graph


def _build_climb_player_locator(cfg: dict, log: Callable[[str], None], template_dir: str = ""):
    tdir = template_dir or os.path.join(ROOT, "assets", "templates")
    if not os.path.isfile(os.path.join(tdir, "player_nametag.png")):
        tdir = os.path.join(ROOT, "assets", "templates")
    if not os.path.isfile(os.path.join(tdir, "player_nametag.png")):
        return None
    try:
        from src.vision.player_locator import PlayerLocator
        return PlayerLocator(
            tdir,
            hat_to_feet=float(cfg.get("player_hat_to_feet", 62.0) or 62.0),
            exclusion_regions=cfg.get("recognition_exclusion_regions"),
            regions_base_size=cfg.get("recognition_exclusion_base_size"),
            nametag_masked=bool(cfg.get("player_nametag_masked", True)),
            nametag_masked_thr=float(cfg.get("player_nametag_masked_thr", 0.60)),
        )
    except Exception as exc:
        log(f"[人物] PlayerLocator 初始化失败（退回默认）：{exc}")
        return None


def _active_keys_list(drv) -> list:
    if drv is None:
        return []
    if hasattr(drv, "active_keys"):
        return list(getattr(drv, "active_keys") or ())
    return list(getattr(drv, "_disp_held", None) or getattr(drv, "_held", None) or ())


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cv2.setNumThreads(1)
    cfg = _load_cfg_json(args.config)

    logs: list[str] = []
    _log_fh = None

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        logs.append(line)
        print(line, flush=True)
        if _log_fh is not None:
            try:
                _log_fh.write(line + "\n")
                _log_fh.flush()
            except Exception:
                pass

    if args.list_ropes:
        mid = int(args.map or 211040000)
        try:
            _md, graph = _load_map_and_graph(args, cfg, mid, log)
        except MapSourceError as exc:
            log(f"[失败] 地图 {mid} 加载失败：{exc}")
            return 2
        targets = list_bench_targets(graph)
        print(f"地图 {mid} 可用爬绳目标（共 {len(targets)} 条）：")
        for t in targets:
            span = (float(t.bottom_y) - float(t.top_y)) if (t.top_y is not None and t.bottom_y is not None) else 0.0
            rl = max(0.0, t.rope_x - t.low_x_min)
            rr = max(0.0, t.low_x_max - t.rope_x)
            print(
                f"  ladder_id={t.ladder_id:<2d} P#{t.bottom_pid}->P#{t.top_pid} "
                f"rope_x={t.rope_x:>7.1f} span={span:>5.0f}px "
                f"room=[L:{rl:>5.0f}, R:{rr:>5.0f}] "
                f"return={'OK' if t.return_ok else 'NO'}"
            )
        return 0

    remote_src = None
    driver = None
    sensor = None
    vision = None
    viewer = None
    raw_sink = None

    try:
        # 1) 打开双机采集源
        from src.net.frame_source import RemoteScreenCapture, TcpFrameSource, UvcFrameSource

        if args.capture_source == "uvc":
            uvc_opts = resolve_uvc_options(args, cfg)
            remote_src = UvcFrameSource(
                device_index=uvc_opts["device_index"],
                width=uvc_opts["width"],
                height=uvc_opts["height"],
                fps=uvc_opts["fps"],
                fourcc=uvc_opts["fourcc"],
                crop=uvc_opts["crop"],
                output_size=uvc_opts["output_size"],
                auto_crop=uvc_opts["auto_crop"],
                buffersize=uvc_opts["buffersize"],
                reconnect_sec=uvc_opts["reconnect_sec"],
                stale_sec=uvc_opts["stale_sec"],
                log=log,
            ).start()
        else:
            net = dict(cfg.get("net") or {})
            host = (args.net_host or str(net.get("host") or "")).strip()
            port = int(args.net_port or net.get("port") or 8765)
            token = args.net_token or str(net.get("token") or "")
            if not host:
                log("[失败] capture_source=tcp 需要 --net-host 或 config.net.host")
                return 2
            remote_src = TcpFrameSource(host, port, token, log=log).start()

        frame = remote_src.read_wait(6.0)
        if frame is None:
            log(f"[失败] 无法获取首帧（{remote_src.last_error}）")
            return 2
        cap = RemoteScreenCapture(remote_src, log=log)
        log(f"[采集] 源={args.capture_source} 首帧={frame.shape[1]}x{frame.shape[0]}")

        map_id = int(args.map or detect_map_id(frame) or 0)
        if not map_id:
            log("[失败] 无法识别地图，请通过 --map 指定")
            return 2
        try:
            configure_foot_offset(cfg)
        except Exception:
            pass
        map_dict, graph = _load_map_and_graph(args, cfg, map_id, log)

        locator = MinimapLocator(
            graph,
            pad_px=int(cfg.get("minimap_default_pad_px", 12)),
            min_score=float(cfg.get("minimap_match_min_score", 0.55)),
            map_id=map_id,
        )
        locator.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
        locator.configure_from_config(cfg, map_id=map_id)
        locator.set_static_npcs(
            map_dict.get("npcs") or [],
            radius=float(cfg.get("minimap_npc_exclude_radius", 4.0) or 4.0),
        )
        tracker = MinimapTracker()

        # 2) 初始化双机键鼠输出
        if args.dry_run:
            raw_sink = DryRunHidSink(log=log)
        elif args.input_sink == "serial":
            from src.net.serial_hid import SerialHidSink
            ser = dict(cfg.get("serial") or {})
            port = (args.serial_port or str(ser.get("port") or "COM3")).strip()
            baud = int(args.serial_baud or ser.get("baud") or 921600)
            raw_sink = SerialHidSink(port, baud, log=log).start()
            log(f"[输入] 串口 HID 桥 → {port} @ {baud}")
        else:
            from src.net.hid_sink import TcpHidSink
            net = dict(cfg.get("net") or {})
            host = (args.net_host or str(net.get("host") or "")).strip()
            port = int(args.net_port or net.get("port") or 8765)
            token = args.net_token or str(net.get("token") or "")
            raw_sink = TcpHidSink(host, port, token, log=log).start()

        driver = raw_sink
        _kt_cfg = dict(((cfg or {}).get("grind") or {}).get("key_timing") or {})
        if not args.dry_run and bool(_kt_cfg.get("enabled", True)):
            from src.core.key_scheduler import KeyScheduler
            driver = KeyScheduler(
                raw_sink,
                min_pulse_ms=float(_kt_cfg.get("min_pulse_ms", 35) or 35),
                min_repress_ms=float(_kt_cfg.get("min_repress_ms", 35) or 35),
                pulse_range_ms=tuple(_kt_cfg.get("pulse_range_ms") or (38, 58)),
                repress_range_ms=tuple(_kt_cfg.get("repress_range_ms") or (38, 58)),
                stagger_keep_p=float(_kt_cfg.get("stagger_keep_p", 0.05) or 0.05),
                stagger_ms=tuple(_kt_cfg.get("stagger_ms") or (5, 22)),
                jitter_ms=tuple(_kt_cfg.get("jitter_ms") or (0, 3)),
                log=log,
            )

        # 3) 解析角色预设 + 启动 VisionWorker 与 RopeSensor
        _prof_name = (getattr(args, "player_profile", "") or str(cfg.get("player_profile") or "default")).strip()
        _prof = resolve_profile(_prof_name, cfg)
        _tpl_dir = str(_prof.get("template_dir") or "")
        if not _tpl_dir or not os.path.isdir(_tpl_dir):
            _tpl_dir = ""
        if _prof.get("player_hat_to_feet") is not None:
            cfg["player_hat_to_feet"] = float(_prof["player_hat_to_feet"])
        _p_det = None
        _pm = str(_prof.get("model_path") or cfg.get("player_model_path") or "")
        if _pm and not os.path.isabs(_pm):
            _pm = os.path.join(ROOT, _pm)
        if _pm and os.path.isfile(_pm):
            try:
                from src.vision.yolo_detector import YoloDetector
                _cand = YoloDetector(
                    _pm,
                    imgsz=int(cfg.get("player_infer_imgsz", 640)),
                    conf=float(cfg.get("player_yolo_confidence", 0.50)),
                    device=str(cfg.get("compute_device", "cpu")),
                    intra_threads=int(cfg.get("infer_intra_threads", 0) or 0),
                    exclusion_regions=cfg.get("recognition_exclusion_regions"),
                    player_class_names=cfg.get("player_class_names") or ["player", "hero"],
                    player_conf=float(cfg.get("player_yolo_confidence", 0.50)),
                    regions_base_size=cfg.get("recognition_exclusion_base_size"),
                )
                if _cand.has_player_class:
                    _p_det = _cand
            except Exception as _exc:
                log(f"[人物] 专用人物模型加载失败（退回铭牌）：{_exc}")
        log(f"[人物] 预设={_prof.get('name')} 模板={_prof.get('template_dir_rel') or 'assets/templates'} "
            f"模型={_prof.get('model_path_rel') or '无'} hat_to_feet={cfg.get('player_hat_to_feet')}")

        vision = VisionWorker(
            None,
            locator,
            _p_det,
            tracker,
            frame_source=cap.capture_frame,
            template_dir=_tpl_dir,
            yolo_every_n=int(cfg.get("monster_infer_interval_frames", 3)),
            log=log,
            graph=graph,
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
            facing_cfg=cfg.get("visual_facing"),
        )
        vision.cap = cap
        vision._tap_driver = driver
        vision._walk_speed_px_s = 125.0 * float(cfg.get("movement_speed_percent", 100) or 100) / 100.0
        vision.start()

        # 等待首份定位快照确定当前所在平台（最多 3.0s）
        t_wait = time.perf_counter()
        init_snap = None
        while (time.perf_counter() - t_wait) < 3.0:
            s = vision.snapshot()
            if s is not None and getattr(s, "locate_ok", False):
                init_snap = s
                break
            time.sleep(0.05)

        cur_pid = getattr(init_snap, "map_platform_id", None) if init_snap else None
        cur_wx = float(getattr(init_snap, "world_x", 0.0) or 0.0) if init_snap else None
        target = select_bench_target(graph, ladder_id=args.ladder_id, cur_pid=cur_pid, cur_wx=cur_wx)
        log(
            f"[目标绳] ladder_id={target.ladder_id} P#{target.bottom_pid}->P#{target.top_pid} "
            f"x={target.rope_x:.1f} top_y={target.top_y} bottom_y={target.bottom_y} "
            f"return={'OK' if target.return_ok else 'NO'}"
        )

        jump_key = str((cfg.get("grind") or {}).get("jump_key") or "space")
        climber = RopeClimber(
            driver,
            cap,
            locator=_build_climb_player_locator(cfg, log, template_dir=_tpl_dir),
            jump_key=jump_key,
            log=log,
        )
        climber.graph = graph
        climber.frame_fn = vision.latest_frame
        climber.feet_offset_world = float(cfg.get("minimap_feet_offset_world", 38.0) or 38.0)
        climber.minimap_x_offset = float(locator.resolve_x_offset() if callable(getattr(locator, "resolve_x_offset", None)) else locator.x_offset)

        def _world_fn():
            s = vision.snapshot()
            if s is None or not getattr(s, "locate_ok", False):
                return None
            return float(s.world_x), float(s.world_y)

        climber.world_fn = _world_fn

        def _platform_fn() -> Optional[int]:
            s = vision.snapshot()
            if s is None or not getattr(s, "locate_ok", False):
                return None
            p = getattr(s, "map_platform_id", None)
            return None if p is None else int(p)

        def _nav_state_fn() -> Optional[NavState]:
            s = vision.snapshot()
            if s is None or not getattr(s, "locate_ok", False):
                return None
            reg = str(getattr(s, "nav_regime", "minimap_only") or "minimap_only")
            return NavState(
                world_x=float(getattr(s, "world_x", 0.0) or 0.0),
                world_y=float(getattr(s, "world_y", 0.0) or 0.0),
                vx=float(getattr(s, "world_vx", 0.0) or 0.0),
                confidence=float(getattr(s, "nav_confidence", 0.0) or 0.0),
                regime=reg,
                micro_active=reg in ("single_screen", "left_deadzone", "right_deadzone", "follow"),
                ts=float(getattr(s, "ts", 0.0) or 0.0),
            )

        sensor = RopeSensor(
            climber,
            vision.latest_frame,
            world_fn=_world_fn,
            hz=float(cfg.get("rope_sensor_hz", 10.0) or 10.0),
            log=log,
            snapshot_fn=vision.snapshot,
            map_id_fn=lambda: map_id,
            rope_id_fn=lambda: target.ladder_id,
        )
        sensor.start()
        climber.sensor = sensor

        if args.preview:
            from src.vision.debug_overlay import DebugViewer
            viewer = DebugViewer(
                preview=True,
                scale=float(cfg.get("debug_scale", 0.75) or 0.75),
                log=log,
                exclusion_regions=cfg.get("recognition_exclusion_regions"),
                regions_base_size=cfg.get("recognition_exclusion_base_size"),
                minimap_scale=float(cfg.get("debug_minimap_scale", 1.35) or 1.35),
                graph=graph,
            )
            viewer.start()

        _stamp = time.strftime('%Y%m%d_%H%M%S')
        jsonl_path = args.jsonl.strip() or os.path.join(
            ROOT, "logs", f"rope_bench_{map_id}_{_stamp}.jsonl"
        )
        _log_path = os.path.splitext(jsonl_path)[0] + ".log"
        os.makedirs(os.path.dirname(os.path.abspath(_log_path)), exist_ok=True)
        _log_fh = open(_log_path, "w", encoding="utf-8")
        if logs:
            _log_fh.write("\n".join(logs) + "\n")
            _log_fh.flush()
        bench_cfg = DualBenchConfig(
            rounds=int(args.rounds),
            ladder_id=target.ladder_id,
            offset_min_px=float(args.offset_min),
            offset_max_px=float(args.offset_max),
            max_consec_failures=int(args.max_consec_failures),
            seed=args.seed,
            golden_diag_approach=bool(args.golden_diag) and not bool(args.no_golden_diag),
            jsonl_path=jsonl_path,
        )
        fsm = DualRopeBenchFSM(
            graph,
            climber,
            target,
            cfg=bench_cfg,
            world_fn=_world_fn,
            platform_fn=_platform_fn,
            sensor=sensor,
            nav_state_fn=_nav_state_fn,
            log=log,
        ).start(time.perf_counter())

        dt = 1.0 / 40.0
        _t_loop0 = time.perf_counter()
        while not fsm.done:
            t_tick = time.perf_counter()
            fsm.tick(t_tick)
            _poll_fn = getattr(driver, "poll", None)
            if callable(_poll_fn):
                _poll_fn(t_tick)
            _ak = _active_keys_list(driver)
            try:
                _hd = (
                    getattr(fsm, "_held_dir", None)
                    or getattr(getattr(fsm, "_climb", None), "st", None) and getattr(fsm._climb.st, "held_dir", None)
                    or getattr(getattr(fsm, "_path_fsm", None), "_walk_dir", None)
                )
                if not _hd:
                    _hd = "right" if "right" in _ak else ("left" if "left" in _ak else None)
                vision.cmd_dir = 1 if _hd == "right" else (-1 if _hd == "left" else 0)
                _cs = getattr(fsm, "_climb", None)
                _on_r = bool(
                    fsm.state == "CLIMB"
                    and _cs is not None
                    and getattr(getattr(_cs, "st", None), "phase", "") in ("HOLD", "TOP_HOLD")
                    and (getattr(_cs, "_hold_verified", False) or getattr(_cs, "_on_rope", False))
                )
                vision.climbing = _on_r
                vision.climb_rope_x = float(target.rope_x) if _on_r else None
            except Exception:
                pass
            if viewer is not None:
                _s = vision.snapshot()
                _f = vision.latest_frame()
                _age = vision.latest_frame_age()
                if _f is not None and _s is not None and _age <= 0.5:
                    _fps = float(getattr(vision, "frames", 0)) / max(1e-3, t_tick - _t_loop0)
                    viewer.submit(
                        _f,
                        _s,
                        f"BENCH-{fsm.state}",
                        getattr(fsm, "_path_fsm", None),
                        _ak,
                        _fps,
                        {"target_pid": target.top_pid},
                    )
            spent = time.perf_counter() - t_tick
            if spent < dt:
                time.sleep(dt - spent)

        summary = summarize_bench_records(fsm.records, head_score_thr=bench_cfg.head_score_thr)
        report = format_bench_summary(summary)
        log("\n" + report)
        print(f"JSONL 明细已写入: {jsonl_path}", flush=True)
        print(f"运行日志已写入: {_log_path}", flush=True)
        return 0 if not fsm.aborted_reason else 1

    except KeyboardInterrupt:
        log("[中止] 用户 Ctrl+C 中断，正在安全松键退出")
        return 130
    finally:
        if _log_fh is not None:
            try:
                _log_fh.close()
            except Exception:
                pass
        for obj, meth in (
            (driver, "release_all_keys"),
            (driver, "close"),
            (raw_sink, "release_all_keys"),
            (raw_sink, "close"),
            (sensor, "stop"),
            (vision, "stop"),
            (viewer, "stop"),
            (remote_src, "close"),
        ):
            if obj is not None:
                fn = getattr(obj, meth, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass


if __name__ == "__main__":
    raise SystemExit(main())
