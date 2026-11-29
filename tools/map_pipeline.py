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
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "_probe"))
from mcp_probe import McpClient, EXE, SUITE, MCP_CWD  # noqa: E402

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
    ap.add_argument("--client-root", default=CLIENT)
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
