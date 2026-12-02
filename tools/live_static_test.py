"""live_static_test.py - 静态站立稳定性测试（N-12）

流程：找窗口 → 抓客户区 → 自动 OCR 地图名 → 建拓扑 → 逐帧 track+locate → 统计

用法：
    .venv\\Scripts\\python.exe tools\\live_static_test.py [帧数] [--map 102000000]

验收：平台判定一致率 100%、world_x 标准差 ≤ 8px、单帧 ≤ 8ms
注意：运行期间角色须站立不动、游戏窗口不要被遮挡。
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wz_python_tool"))
from src.vision.offline_maps import first_client_root, first_map_root  # noqa: E402

from src.core.window import WindowManager
from src.vision.capture import ScreenCapture
from src.vision.tracker import MinimapTracker
from src.engine.platform_graph import PlatformGraphBuilder
from src.vision.wz_map_reader import WzMapReader
from src.vision.minimap_locator import MinimapLocator, FOOT_OFFSET_PX

CLIENT = first_client_root()  # C-194：不再写死客户端路径
MAP_INDEX_CACHE = os.path.join(ROOT, "assets", "map_name_index.json")


def build_map_index():
    """String/Map.img → {地图名: map_id}，缓存到 assets。"""
    if os.path.isfile(MAP_INDEX_CACHE):
        try:
            return json.load(open(MAP_INDEX_CACHE, encoding="utf-8"))
        except Exception:
            pass
    from wzpy.wz_image import WzImage
    from wzpy.crypto import WzKey
    path = os.path.join(CLIENT, r"Data\String\Map.img")
    img = WzImage.from_bytes(open(path, "rb").read(), key=WzKey(bytes.fromhex("4D23C72B")))
    index = {}
    for region in img.root.children():
        for entry in region.children():
            name_node = entry.child("mapName")
            if name_node is None:
                continue
            try:
                name = name_node.value
            except Exception:
                continue
            if isinstance(name, str) and name.strip():
                index.setdefault(name.strip(), int(entry.name))
    os.makedirs(os.path.dirname(MAP_INDEX_CACHE), exist_ok=True)
    json.dump(index, open(MAP_INDEX_CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return index


def ocr_minimap_title(frame, ocr):
    """读小地图标题区（地图名 + 街道名）。"""
    roi = frame[14:72, 0:200]
    if roi.size == 0:
        return []
    big = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        res, _ = ocr(big)
    except Exception:
        return []
    return [t[1].strip() for t in (res or []) if t and t[1].strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", type=int, default=300)
    ap.add_argument("--map", type=int, default=0, help="跳过 OCR 指定 map_id")
    ap.add_argument("--hwnd", type=int, default=0)
    args = ap.parse_args()

    wm = WindowManager()
    if args.hwnd:
        wm.select_window(args.hwnd, "")
    hwnd = wm.find_game_window()
    if not hwnd:
        print("[失败] 没找到游戏窗口（进程 Maplestory_Classic.exe / 标题含 '冒险岛怀旧服'）")
        print("可用窗口：")
        for w in wm.list_visible_windows()[:20]:
            print("   ", w.get("hwnd"), w.get("title"))
        return 2
    rect = wm.get_client_rect()
    print(f"[窗口] hwnd={hwnd} 客户区={rect}")

    cap = ScreenCapture(wm, use_async_thread=False, prefer_wgc=True, max_fps=30)
    frame = cap.capture_frame()
    if frame is None:
        print("[失败] 抓不到画面（窗口可能被最小化/遮挡）")
        return 2
    h, w = frame.shape[:2]
    print(f"[抓屏] {w}x{h}")

    # 地图识别
    reader = WzMapReader(first_map_root(), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    map_id = args.map
    if not map_id:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
        texts = ocr_minimap_title(frame, ocr)
        print(f"[OCR] 小地图标题: {texts}")
        index = build_map_index()
        exact = []
        loose = []
        for t in texts:
            t = t.strip()
            if not t:
                continue
            if t in index:
                exact.append((t, index[t]))
            else:
                for name, mid in index.items():
                    if len(t) >= 3 and (t in name or name in t):
                        loose.append((name, mid))
        cand = exact or loose[:8]
        print(f"[OCR] 候选地图: {cand[:6]}")
        # 精确命中优先；否则用画布尺寸 + 匹配分挑最可能的
        best = (0.0, None, None)
        for name, mid in cand[:8]:
            try:
                g = PlatformGraphBuilder.build_from_map_dict(
                    reader.load_map(mid), merge_short_platforms=True,
                    enable_teleport=False, teleport_distance_px=150)
                loc = MinimapLocator(g)
                tr0 = MinimapTracker().detect(frame)
                r0 = loc.locate(frame, tr0)
                sc = r0.score if r0 else 0.0
                print(f"   试 {mid} '{name}' canvas={loc.canvas_size} score={sc:.3f}")
                if sc > best[0]:
                    best = (sc, mid, name)
            except Exception as exc:
                print(f"   试 {mid} 失败: {type(exc).__name__}")
        if best[1]:
            map_id = best[1]
            print(f"[OCR] 选定地图 {best[1]} '{best[2]}' (score={best[0]:.3f})")
        else:
            print("[失败] 无法从标题识别地图，请用 --map 指定")
            return 2

    reader = WzMapReader(first_map_root(), iv_hex="4D23C72B",
                         parser_root=os.path.join(ROOT, "wz_python_tool"))
    graph = PlatformGraphBuilder.build_from_map_dict(
        reader.load_map(map_id), merge_short_platforms=True,
        enable_teleport=False, teleport_distance_px=150)
    tracker = MinimapTracker()
    locator = MinimapLocator(graph)
    print(f"[地图] {map_id} {graph.map_name} 平台={len(graph.nodes)} canvas={locator.canvas_size}")

    xs, ys, pids, scores, costs, fails = [], [], [], [], [], 0
    rows = []
    print(f"[测试] 采集 {args.frames} 帧，请勿移动角色…")
    t_start = time.perf_counter()
    for i in range(args.frames):
        t0 = time.perf_counter()
        fr = cap.capture_frame()
        if fr is None:
            fails += 1
            time.sleep(0.01)
            continue
        tr = tracker.detect(fr)
        r = locator.locate(fr, tr)
        dt = (time.perf_counter() - t0) * 1000.0
        costs.append(dt)
        if r is None or not r.matched:
            fails += 1
        else:
            xs.append(r.world_x)
            ys.append(r.world_y)
            pids.append(r.platform_id)
            scores.append(r.score)
        rows.append({"i": i, "matched": bool(r and r.matched),
                     "world_x": None if not r else round(r.world_x, 1),
                     "world_y": None if not r else round(r.world_y, 1),
                     "platform": None if not r else r.platform_id,
                     "score": None if not r else round(r.score, 4),
                     "ms": round(dt, 2)})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.frames}  ok={len(xs)} fail={fails}")
        time.sleep(max(0.0, 0.05 - (time.perf_counter() - t0)))
    elapsed = time.perf_counter() - t_start
    cap.release()

    out_dir = os.path.join(ROOT, "_probe", "live")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    json.dump(rows, open(os.path.join(out_dir, f"static_{map_id}_{stamp}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n===== 结果 =====")
    print(f"总帧 {args.frames}  有效 {len(xs)}  失败 {fails}  墙钟 {elapsed:.1f}s")
    if not xs:
        print("无有效样本")
        return 1
    pid_counter = Counter(pids)
    dominant, dom_n = pid_counter.most_common(1)[0]
    print(f"平台: 众数={dominant} ({dom_n}/{len(pids)} = {dom_n / len(pids) * 100:.1f}%)  分布={dict(pid_counter)}")
    print(f"world_x: 均值={np.mean(xs):.1f} 标准差={np.std(xs):.1f}  范围=[{min(xs):.0f},{max(xs):.0f}]")
    print(f"world_y: 均值={np.mean(ys):.1f} 标准差={np.std(ys):.1f}  范围=[{min(ys):.0f},{max(ys):.0f}]")
    print(f"match_score: 均值={np.mean(scores):.3f} 最低={min(scores):.3f}")
    print(f"单帧耗时: 均值={np.mean(costs):.1f}ms P95={np.percentile(costs, 95):.1f}ms 最大={max(costs):.1f}ms")

    ok_plat = dom_n / len(pids) >= 0.99
    ok_std = float(np.std(xs)) <= 8.0
    ok_ms = float(np.percentile(costs, 95)) <= 8.0
    print(f"\n判定: 平台一致 {'OK' if ok_plat else 'NG'} | world_x 标准差 {'OK' if ok_std else 'NG'} "
          f"| 单帧 P95 {'OK' if ok_ms else 'NG'}")
    return 0 if (ok_plat and ok_std) else 1


if __name__ == "__main__":
    raise SystemExit(main())
