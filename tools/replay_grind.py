"""replay_grind.py - 用录像回放验证打怪决策逻辑（不发任何按键）

把 mp4 帧喂给 VisionWorker（走真实定位 + 真实 YOLO），控制线程 dry-run，
输出状态切换统计与动作次数。用于没有游戏窗口时验证决策正确性。

用法：
  .venv\\Scripts\\python.exe tools\\replay_grind.py --video datasets/videos/forest4_xxx.mp4 --map 105040304
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402

import cv2

from src.vision.tracker import MinimapTracker
from src.vision.minimap_locator import MinimapLocator
from src.vision.yolo_detector import YoloDetector
from src.vision.wz_map_reader import WzMapReader
from src.engine.platform_graph import PlatformGraphBuilder
from src.engine.grind_bot import VisionWorker, ControlWorker

CLIENT = first_client_root()  # C-194：不再写死客户端路径


class FrameFeeder:
    """按 fps 节奏吐帧，模拟实时抓屏。"""

    def __init__(self, path, fps=15.0, loop=False):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"打不开视频 {path}")
        self.fps = fps
        self.loop = loop
        self.n = 0
        self.t0 = time.perf_counter()

    def __call__(self):
        ok, frame = self.cap.read()
        if not ok:
            if not self.loop:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                return None
        # 限速到 fps
        target = self.n / self.fps
        now = time.perf_counter() - self.t0
        if target > now:
            time.sleep(target - now)
        self.n += 1
        return frame

    def close(self):
        self.cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--map", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=0, help="0 = 整段视频")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    grind = dict(cfg.get("grind") or {})
    grind["screen_center_x"] = 683

    reader = WzMapReader(first_map_root(), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(
        reader.load_map(args.map), merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)

    model = (cfg.get("monster_models") or {}).get(str(args.map), "")
    model = os.path.join(ROOT, model) if model and not os.path.isabs(model) else model
    det = YoloDetector(model, imgsz=640, conf=float(cfg.get("monster_confidence", 0.35)),
                       exclusion_regions=cfg.get("recognition_exclusion_regions"),
                       player_class_names=cfg.get("player_class_names") or ["player", "hero"],
                       player_conf=float(cfg.get("player_yolo_confidence", 0.50)),
                       regions_base_size=cfg.get("recognition_exclusion_base_size")) if model else None
    if det is None:
        raise SystemExit("没有该地图的模型")

    states = Counter()
    feeder = FrameFeeder(args.video, fps=15.0)
    _loc = MinimapLocator(graph, map_id=int(args.map))
    _loc.x_offset = float(cfg.get("minimap_x_offset", 0.0) or 0.0)
    _loc.configure_from_config(cfg, map_id=int(args.map))      # C-187
    vision = VisionWorker(None, _loc, det, MinimapTracker(),
                          yolo_every_n=int(cfg.get("monster_infer_interval_frames", 3)),
                          capture_fps=30, frame_source=feeder, log=lambda m: None,
                          hat_to_feet=float(cfg.get("player_hat_to_feet", 62.0) or 62.0),
                          player_mode=str(cfg.get("player_detector_mode", "fusion")),
                          player_class_names=cfg.get("player_class_names") or ["player", "hero"],
                          player_conf=float(cfg.get("player_yolo_confidence", 0.50)),
                          exclusion_regions=cfg.get("recognition_exclusion_regions"),
                          regions_base_size=cfg.get("recognition_exclusion_base_size"),
                          nametag_masked=bool(cfg.get("player_nametag_masked", True)),
                          nametag_masked_thr=float(cfg.get("player_nametag_masked_thr", 0.60)))

    class RecordingControl(ControlWorker):
        def _set_state(self, state, why=""):
            if state != self.state:
                states[state] += 1
            super()._set_state(state, why)

    control = RecordingControl(vision, driver=None, graph=graph, cfg=grind, dry_run=True,
                               log=print)
    vision.start()
    control.start()
    dur = args.seconds or (feeder.cap.get(cv2.CAP_PROP_FRAME_COUNT) / 15.0)
    t_end = time.time() + dur
    while time.time() < t_end and control.is_alive():
        if not vision.is_alive():
            break
        time.sleep(0.2)
    control.stop(); vision.stop()
    control.join(timeout=2); vision.join(timeout=2)
    feeder.close()

    snap = vision.snapshot()
    total = sum(states.values()) or 1
    print("\n===== 回放结果 =====")
    print(f"视频 {os.path.basename(args.video)}  {feeder.n} 帧 / {dur:.1f}s")
    print(f"视觉帧={vision.frames} 定位失败={vision.locate_fail} 动作(按键模拟)={control.actions}")
    print(f"末帧：位置=({snap.world_x:.0f},{snap.world_y:.0f}) 平台={snap.platform_id} 目标={len(snap.monsters)}")
    print("状态分布：" + "  ".join(f"{k}={v} ({v/total*100:.0f}%)" for k, v in states.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
