"""map_pipeline.py - 换图一键流水线：生成数据集 → 训练 → 导出 ONNX → 视频评估

全部通过外部套件的 MCP（`YOLO_Auto_MCP.exe`）驱动，不点 GUI。

用法示例：
  # 只生成数据集（900 张，本机客户端）
  python tools/map_pipeline.py --map 105040304 --images 900 --stage generate

  # 生成 + 训练（CPU，60 epoch）
  python tools/map_pipeline.py --map 105040304 --images 900 --stage all --epochs 60 --device cpu

  # 已有数据集，只训练 + 用现成录像评估
  python tools/map_pipeline.py --map 105040304 --stage train_eval \
      --data <data.yaml> --video datasets/videos/forest4_xxx.mp4

产物：控制台日志 + `pipeline/<map>_<时间戳>.json`（数据集路径 / 权重 / 指标 / 评估报告路径）

副产物（C-188）：只要 `--client-root/Data/Map` 里有这张图，启动时就会把地图字典
合并进 `assets/maps_offline.json`（保留其它地图），这样 `run_grind.py` 在没有
客户端或 `.img` 缺失时也能离线建图。`--no-offline-export` 可关闭。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_probe"))
from mcp_probe import McpClient, EXE, SUITE, MCP_CWD  # noqa: E402
from src.vision.offline_maps import (DEFAULT_OFFLINE_PATH,  # noqa: E402
                                     candidate_client_roots, map_root_of,
                                     write_offline_entry)

CLIENT = os.path.join(ROOT, "..", "BeiDou-Client")  # 默认同目录布局，可 --client-root 覆盖
CLIENT = os.path.abspath(CLIENT)


def parse_result(resp):
    """MCP 返回 -> dict（优先解析 content[0].text 里的 JSON）。"""
    if not resp:
        return {}
    result = resp.get("result", resp)
    if result.get("isError"):
        return {"error": result}
    for item in (result.get("content") or []):
        text = item.get("text") if isinstance(item, dict) else None
        if not text:
            continue
        try:
            return json.loads(text)
        except Exception:
            return {"raw": text}
    return result


class Pipeline:
    def __init__(self):
        self.c = McpClient(EXE, MCP_CWD)
        rid = self.c.send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                         "clientInfo": {"name": "dsh-pipeline", "version": "0.1"}})
        if not self.c.wait_for(rid, 20):
            raise RuntimeError("MCP initialize 超时")
        self.c.send("notifications/initialized", notify=True)

    def call(self, tool, args, timeout=3600.0):
        rid = self.c.send("tools/call", {"name": tool, "arguments": args})
        t0 = time.time()
        resp = self.c.wait_for(rid, timeout)
        if not resp:
            raise RuntimeError(f"{tool} 超时（{timeout:.0f}s）")
        data = parse_result(resp)
        print(f"[{tool}] {time.time() - t0:.1f}s -> {json.dumps(data, ensure_ascii=False)[:300]}")
        return data

    def close(self):
        self.c.close()


def resolve_client_root(explicit: str = "") -> str:
    """`--client-root` 未显式给出时，按 config.client_root → 仓库同级顺序找第一个含 Data/Map 的目录。

    历史默认值是仓库同级 `../BeiDou-Client`，但本机真实客户端在
    `../BeiDou_Shapes_v4_Release/BeiDou-Client`（`config.client_root` 里写对了）。
    不解析一下，生成器会拿一个不存在的目录、离线导出也会静默跳过。
    **显式指定时原样返回**：用户说用哪个客户端就用哪个，找不到就让它自己报错，
    不要悄悄换成另一个客户端（本机就同时存在两个布局，换错了很难发现）。
    """
    if explicit:
        return explicit
    cfg = {}
    cfg_path = os.path.join(ROOT, "config.json")
    if os.path.isfile(cfg_path):
        try:
            cfg = json.load(open(cfg_path, encoding="utf-8-sig"))
        except Exception:
            cfg = {}
    for root in candidate_client_roots(cfg):
        if map_root_of(root):
            return root
    return CLIENT


def export_offline_map(map_id, client_root, out_path=DEFAULT_OFFLINE_PATH):
    """把 `--map` 对应的 WZ 地图同步进 `assets/maps_offline.json`（C-188）。

    每次流水线运行都会做一次，因为数据集/训练之后紧接着就是真机验收，而真机
    阶段常常是"另一台机器只有一个客户端目录"或"客户端被临时移走"；先把地图
    字典落到仓库资产里，`run_grind.py` 就能在完全没有客户端时照样建图。

    刻意做成**永不抛异常**：导出失败只是一条降级告警，不该让花了几小时的
    数据生成 + 训练白跑。返回摘要 dict（失败时带 `error`），由调用方写进记录。
    """
    map_id = int(map_id)
    summary = {"map_id": map_id, "path": os.path.abspath(out_path)}
    if not client_root:
        summary["skipped"] = "未指定 --client-root"
        print("[离线地图] 跳过：未指定客户端目录")
        return summary
    map_root = map_root_of(client_root)
    if not map_root:
        summary["skipped"] = f"缺少 {os.path.join(client_root, 'Data', 'Map')}"
        print(f"[离线地图] 跳过：{summary['skipped']} 不存在（客户端未解包或路径不对）")
        return summary

    try:
        from src.vision.offline_maps import WZ_IV_HEX
        from src.vision.wz_map_reader import WzMapReader

        reader = WzMapReader(map_root, iv_hex=WZ_IV_HEX,
                             parser_root=os.path.join(ROOT, "wz_python_tool"))
        if not reader.has_map(map_id):
            summary["skipped"] = f"缺 {reader.map_path(map_id)}"
            print(f"[离线地图] 跳过：{summary['skipped']}")
            return summary
        payload = reader.load_map(map_id)
        merged = write_offline_entry(map_id, payload, out_path, source=reader.map_path(map_id))
    except Exception as exc:                      # 解析器缺失 / .img 损坏 / 磁盘只读
        summary["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[离线地图] 导出失败（不影响流水线）：{summary['error']}")
        return summary

    summary["maps"] = merged.get("maps") or []
    summary["bytes"] = merged.get("bytes")
    summary["footholds"] = len(payload.get("footholds") or [])
    # C-203：NPC 坐标（`life` 的 x/y）现在是定位器的"静态排斥点"来源，
    # 导出时把数量打出来，方便确认城镇图确实带上了 NPC。
    summary["npcs"] = len(payload.get("npcs") or [])
    summary["source"] = reader.map_path(map_id)
    print(f"[离线地图] 已同步 {map_id} → {merged['path']} "
          f"（平台线 {summary['footholds']} 条，NPC {summary['npcs']} 个，"
          f"共 {len(summary['maps'])} 张图，{summary['bytes'] / 1024:.0f}KB）")
    return summary


def ensure_ultralytics_font():
    """ultralytics 会在训练前下载 Arial.Unicode.ttf（22MB）。网络慢时会把训练卡死几十分钟。
    实测（2026-11-27）：下载速度 10~30KB/s，训练永远进不到 epoch 1。
    解决：用系统里的中文字体占位，既跳过下载，又能让中文类名正常绘制。"""
    import shutil

    home = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Ultralytics")
    os.makedirs(home, exist_ok=True)
    target = os.path.join(home, "Arial.Unicode.ttf")
    if os.path.isfile(target) and os.path.getsize(target) > 1024 * 1024:
        return target
    for src in (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\msyh.ttc"):
        if os.path.isfile(src):
            shutil.copyfile(src, target)
            print(f"[预检] 已用 {src} 占位 Arial.Unicode.ttf（跳过联网下载）")
            return target
    print("[预检] 警告：没找到可用系统字体，ultralytics 可能会尝试联网下载并卡住")
    return ""


def train_by_cli(trainer_py, trainer_root, data_yaml, args):
    """用训练器自带 venv 直接跑 CLI（比 MCP start_training 稳定，实测不会卡住）。"""
    import subprocess

    ensure_ultralytics_font()
    app_dir = os.path.join(trainer_root, "app")
    runs_dir = os.path.join(trainer_root, "runs")
    fixed = [
        data_yaml, args.model, args.epochs, args.imgsz, args.batch,
        args.device, args.workers, args.epochs,
    ]
    name = f"cli_{int(time.time())}"
    cmd = [trainer_py, "-m", "yolo_trainer_lab.core.cli",
           "--data", data_yaml, "--model", str(args.model), "--profile", "maple_2d",
           "--epochs", str(args.epochs), "--imgsz", str(args.imgsz), "--batch", str(args.batch),
           "--device", str(args.device), "--workers", str(args.workers),
           "--project", runs_dir, "--name", name, "--export-onnx"]
    env = dict(os.environ)
    env["PYTHONPATH"] = app_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    print(f"[训练] {' '.join(cmd[:6])} ... --name {name}")
    proc = subprocess.Popen(cmd, cwd=trainer_root, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > 400:
            tail.pop(0)
        if any(k in line for k in ("epochs completed", "it/s]", "Results saved", "Export", "ONNX", "Error", "Traceback")):
            print("   ", line[:180])
    code = proc.wait()
    print(f"[训练] 退出码 {code}")
    if code != 0:
        print("\n".join(tail[-25:]))
        raise SystemExit(f"训练失败（退出码 {code}）")
    run_dir = os.path.join(runs_dir, name)
    if not os.path.isdir(run_dir):
        candidates = sorted((os.path.join(runs_dir, d) for d in os.listdir(runs_dir)),
                            key=os.path.getmtime)
        run_dir = candidates[-1] if candidates else ""
    onnx = os.path.join(run_dir, "weights", "best.onnx")
    if not os.path.isfile(onnx):
        # 训练器也可能把 onnx 放在 run 根目录旁边
        alt = os.path.join(run_dir, "weights", "best.onnx")
        onnx = alt if os.path.isfile(alt) else ""
    print(f"[训练] 产物 {onnx or '(未找到 best.onnx)'}")
    return onnx, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=int, required=True)
    ap.add_argument("--images", type=int, default=900)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--base-config", default="", help="生成器 job config（沿用主角/掉落/特效设置）")
    ap.add_argument("--client-root", default="",
                    help="客户端根目录（含 Data/Map）。不填则按 config.client_root → 仓库同级兜底")
    ap.add_argument("--stage", default="all",
                    choices=("generate", "train", "train_eval", "all"))
    ap.add_argument("--data", default="", help="已有 data.yaml（stage=train/train_eval 时用）")
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--video", default="", help="用于 evaluate_video 的实机录像")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--allow-map-mismatch", action="store_true",
                    help="允许 base-config 里自带的 map_id 覆盖 --map（默认视为错误）")
    ap.add_argument("--mobs", default="", help="逗号分隔的怪物 ID；不填则用生成器默认选怪")
    ap.add_argument("--trainer-python", default="",
                    help="训练用的解释器（默认用套件自带的 2_YOLO_Trainer_Lab\\.venv）")
    ap.add_argument("--trainer-mode", default="cli", choices=("cli", "mcp"),
                    help="训练走训练器 CLI（默认，稳定）还是 MCP start_training")
    ap.add_argument("--offline-out", default=DEFAULT_OFFLINE_PATH,
                    help="离线地图缓存（默认 assets/maps_offline.json，按 map_id 合并）")
    ap.add_argument("--no-offline-export", action="store_true",
                    help="不把 --map 的 WZ 地图同步进离线缓存（默认每次都同步）")
    args = ap.parse_args()

    trainer_root = os.path.join(SUITE, "2_YOLO_Trainer_Lab")
    trainer_py = args.trainer_python or os.path.join(trainer_root, ".venv", "Scripts", "python.exe")

    # 提前拦截：base config 自带 map_id 时，生成器会用它的地图而不是 --map（实测 2026-11-27）
    if args.base_config and os.path.isfile(args.base_config):
        try:
            base_map = int(json.load(open(args.base_config, encoding="utf-8")).get("map_id") or 0)
        except Exception:
            base_map = 0
        if base_map and base_map != args.map and not args.allow_map_mismatch:
            raise SystemExit(
                f"base-config 里的 map_id={base_map} 与 --map={args.map} 冲突；"
                f"生成器会以 base-config 为准。要么去掉 --base-config，要么加 --allow-map-mismatch。")

    out_dir = os.path.join(ROOT, "pipeline")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    record = {"map_id": args.map, "started_at": stamp, "stages": {}}

    if not args.client_root:
        args.client_root = resolve_client_root()
        print(f"[客户端] 未指定 --client-root，解析为 {args.client_root}")

    # C-188：先做离线地图同步 —— 哪怕后面 MCP 连不上/训练炸了，
    # 这张图的 foothold 也已经进仓库，真机可以直接离线建图。
    record["offline_map"] = ({"skipped": "--no-offline-export"}
                             if args.no_offline_export
                             else export_offline_map(args.map, args.client_root,
                                                     args.offline_out))

    p = Pipeline()
    try:
        if args.stage in ("generate", "all"):
            gen_args = {
                "client_root": args.client_root,
                "map_id": args.map,
                "images_per_map": args.images,
                "val_ratio": args.val_ratio,
                "max_workers": 0,
            }
            if args.base_config:
                gen_args["base_job_config_path"] = args.base_config
            # 若指定了怪物 ID，或 base-config 的 map_id 与目标不一致，就生成一份改好的临时 job config
            if args.mobs or args.base_config:
                cfg_src = args.base_config
                cfg = {}
                if cfg_src and os.path.isfile(cfg_src):
                    cfg = json.load(open(cfg_src, encoding="utf-8"))
                cfg["map_id"] = args.map
                if args.mobs:
                    mob_ids = [int(x) for x in args.mobs.replace("，", ",").split(",") if x.strip()]
                    cfg["selected_mob_ids"] = mob_ids
                    for job in cfg.get("map_jobs") or []:
                        job["map_id"] = args.map
                        job["selected_mob_ids"] = mob_ids
                for job in cfg.get("map_jobs") or []:
                    job["map_id"] = args.map
                tmp_cfg = os.path.join(out_dir, f"jobcfg_{args.map}_{stamp}.json")
                json.dump(cfg, open(tmp_cfg, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                gen_args["base_job_config_path"] = tmp_cfg
                print(f"[生成] 使用临时 job config: {tmp_cfg} (map={args.map}, mobs={cfg.get('selected_mob_ids')})")
            gen = p.call("generate_dataset", gen_args, timeout=7200)
            record["stages"]["generate"] = gen
            data_yaml = gen.get("data_yaml") or gen.get("dataset_yaml") or ""
            if not data_yaml:
                ds = gen.get("dataset_dir") or gen.get("output_dir") or ""
                data_yaml = os.path.join(ds, "data.yaml") if ds else ""
            # 校验真的生成了请求的地图
            ds_dir = os.path.dirname(data_yaml) if data_yaml else ""
            man = os.path.join(ds_dir, "dataset_manifest.json") if ds_dir else ""
            if os.path.isfile(man):
                try:
                    got = int(json.load(open(man, encoding="utf-8")).get("map_id") or 0)
                except Exception:
                    got = 0
                record["generated_map_id"] = got
                if got and got != args.map:
                    raise SystemExit(f"生成的地图 {got} 与请求 {args.map} 不一致：{man}")
            record["data_yaml"] = data_yaml
        else:
            data_yaml = args.data
            record["data_yaml"] = data_yaml

        if args.stage in ("train", "train_eval", "all"):
            if not data_yaml:
                raise SystemExit("缺少 data.yaml：请用 --data 指定，或先跑 --stage generate")
            if args.trainer_mode == "cli":
                onnx, run_dir = train_by_cli(trainer_py, trainer_root, data_yaml, args)
                record["onnx"] = onnx
                record["run_dir"] = run_dir
            else:
                tr = p.call("start_training", {
                    "data_yaml": data_yaml, "model": args.model, "epochs": args.epochs,
                    "imgsz": args.imgsz, "batch": args.batch, "device": args.device,
                    "workers": args.workers, "profile": "maple_2d", "export_onnx": True,
                    "wait": False,
                }, timeout=600)
                record["stages"]["train_start"] = tr
                job_id = tr.get("job_id") or tr.get("job", {}).get("job_id")
                if not job_id:
                    raise SystemExit(f"没拿到 job_id: {tr}")
                deadline = time.time() + 8 * 3600
                status = {}
                while time.time() < deadline:
                    status = p.call("get_training_status", {"job_id": job_id, "wait_seconds": 60}, timeout=300)
                    state = str(status.get("state") or status.get("status") or "")
                    epoch = status.get("epoch") or status.get("current_epoch")
                    print(f"    训练中 state={state} epoch={epoch}")
                    if state in ("completed", "failed", "stopped", "cancelled"):
                        break
                record["stages"]["train_status"] = status
                onnx = status.get("best_onnx") or status.get("onnx_path") or ""
                run_dir = status.get("save_dir") or status.get("run_dir") or ""
                if not onnx and run_dir:
                    cand = os.path.join(run_dir, "weights", "best.onnx")
                    onnx = cand if os.path.isfile(cand) else ""
                record["onnx"] = onnx
                record["run_dir"] = run_dir

        if args.stage in ("train_eval", "all") and args.video:
            onnx = record.get("onnx") or ""
            if not onnx:
                raise SystemExit("没有 onnx 可评估")
            ev = p.call("evaluate_video", {
                "model_path": onnx, "video_path": os.path.abspath(args.video),
                "data_yaml": record.get("data_yaml") or None,
                "provider": "cpu", "frame_stride": 1,
                "out_dir": os.path.join(ROOT, "_probe", f"eval_map{args.map}"),
            }, timeout=3600)
            record["stages"]["evaluate"] = {
                k: ev.get(k) for k in
                ("stability_score", "miss_flicker_rate", "isolated_blip_rate",
                 "mean_conf", "high_conf_ratio", "multi_class_collision_count",
                 "sampled_frames", "eval_report_json")
            }
    finally:
        p.close()

    path = os.path.join(out_dir, f"{args.map}_{stamp}.json")
    json.dump(record, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[流水线完成] 记录: {path}")
    ev = (record.get("stages") or {}).get("evaluate") or {}
    if ev:
        print(f"稳定性 {ev.get('stability_score')} | miss_flicker {ev.get('miss_flicker_rate')} "
              f"| blip {ev.get('isolated_blip_rate')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
