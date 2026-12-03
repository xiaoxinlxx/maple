"""check_locator.py - 用已知样本验收 MinimapLocator

用法：
    .venv\\Scripts\\python.exe tools\\check_locator.py
退出码：0=全部达标（均值 ≤8px 且平台判定与样本一致），1=有偏差
"""
import json
import os

import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))

from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.tracker import MinimapTracker
from src.vision.wz_map_reader import WzMapReader
from src.vision.minimap_locator import MinimapLocator

CLIENT = first_client_root()  # C-194：不再写死客户端路径
SAMPLE_JSON = os.path.join(ROOT, "assets", "minimap_calibration", "102000000.json")


def main() -> int:
    if not os.path.isfile(SAMPLE_JSON):
        print("缺少样本文件:", SAMPLE_JSON)
        return 2
    samples = json.load(open(SAMPLE_JSON, encoding="utf-8"))
    map_id = samples["map_id"]

    reader = WzMapReader(os.path.join(CLIENT, "Data", "Map"), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    data = reader.load_map(map_id)
    graph = PlatformGraphBuilder.build_from_map_dict(
        data, merge_short_platforms=True, enable_teleport=False, teleport_distance_px=150)
    locator = MinimapLocator(graph)
    tracker = MinimapTracker()

    print(f"地图 {map_id} {graph.map_name}  canvas={locator.canvas_size}  平台={len(graph.nodes)}")
    print(f"{'样本':<8}{'score':>8}{'offset':>14}{'world':>18}{'platform':>9}{'want':>6}{'Δ':>8}")
    residuals = []
    bad = 0
    for s in samples["samples"]:
        path = os.path.join(ROOT, "_probe", f"client_{s['label']}.png")
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"缺图 {path}")
            bad += 1
            continue
        tr = tracker.detect(img)
        tracker.reset_map_calibration()
        r = locator.locate(img, tr)
        if r is None:
            print(f"{s['label']:<8} 定位失败")
            bad += 1
            continue
        want = s.get("platform")
        ok_plat = (r.platform_id == want)
        if r.residual_px is not None:
            residuals.append(r.residual_px)
        if not ok_plat or (r.residual_px or 0) > 60:
            bad += 1
        print(f"{s['label']:<8}{r.score:>8.4f}{f'({r.offset[0]:.0f},{r.offset[1]:.0f})':>14}"
              f"{f'({r.world_x:.0f},{r.world_y:.0f})':>18}{str(r.platform_id):>9}{str(want):>6}"
              f"{(r.residual_px if r.residual_px is not None else -1):>8.1f}"
              + ("" if ok_plat else "  <-平台不符"))

    if residuals:
        print(f"\n残差：均值 {sum(residuals)/len(residuals):.1f}px  最大 {max(residuals):.1f}px  样本 {len(residuals)}")
    ok = bad == 0 and residuals and (sum(residuals) / len(residuals)) <= 8.0
    print("结论：" + ("达标" if ok else "未达标"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
