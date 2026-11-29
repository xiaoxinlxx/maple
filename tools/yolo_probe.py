"""yolo_probe.py - 用本机 onnxruntime 跑训练产物，测速并看检测结果

用法：
  .venv\\Scripts\\python.exe tools\\yolo_probe.py --onnx <best.onnx> --meta <model_meta.json> `
      --images <img1> [img2 ...] [--runs 10] [--conf 0.35] [--imgsz 640]
输出：每张图的检测框（类名/置信度/像素坐标）+ 单帧耗时统计
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def letterbox(img, new_size=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, np.uint8)
    top, left = (new_size - nh) // 2, (new_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def nms(boxes, scores, iou_thr=0.45):
    if not len(boxes):
        return []
    idx = cv2.dnn.NMSBoxes([list(map(float, b)) for b in boxes],
                           [float(s) for s in scores], 0.0, iou_thr)
    return [int(i) for i in np.array(idx).flatten()] if len(idx) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--meta", default="")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    import onnxruntime as ort
    print("onnxruntime", ort.__version__, "providers:", ort.get_available_providers())

    so = ort.SessionOptions()
    so.intra_op_num_threads = min(8, os.cpu_count() or 4)
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print(f"input: {inp.name} {inp.shape} {inp.type}")

    names = {}
    if args.meta and os.path.isfile(args.meta):
        names = json.load(open(args.meta, encoding="utf-8")).get("names", {})
    print("classes:", names)

    for path in args.images:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[跳过] 读不到 {path}")
            continue
        padded, r, lx, ty = letterbox(img, args.imgsz)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True, crop=False)
        t0 = time.perf_counter()
        out = sess.run(None, {inp.name: blob})
        dt = (time.perf_counter() - t0) * 1000
        pred = np.squeeze(out[0])
        if pred.shape[0] < pred.shape[1]:      # (84, N) -> (N, 84)
            pred = pred.T
        boxes, scores, labels = [], [], []
        for row in pred:
            cls_scores = row[4:]
            cid = int(np.argmax(cls_scores))
            conf = float(cls_scores[cid])
            if conf < args.conf:
                continue
            cx, cy, w, h = row[:4]
            x1 = (cx - w / 2 - lx) / r
            y1 = (cy - h / 2 - ty) / r
            boxes.append([x1, y1, w / r, h / r])
            scores.append(conf)
            labels.append(cid)
        keep = nms(boxes, scores, args.iou)
        dets = [(names.get(str(labels[i]), str(labels[i])), round(scores[i], 3),
                 *[int(v) for v in boxes[i]]) for i in keep]
        print(f"\n{os.path.basename(path)}  推理 {dt:.1f}ms  检出 {len(dets)}")
        for d in dets[:12]:
            print(f"   {d[0]:<8} conf={d[1]:.3f}  box=({d[2]},{d[3]},{d[4]}x{d[5]})")

    # 稳态测速
    img = cv2.imdecode(np.fromfile(args.images[0], np.uint8), cv2.IMREAD_COLOR)
    padded, _, _, _ = letterbox(img, args.imgsz)
    blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True, crop=False)
    sess.run(None, {inp.name: blob})
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: blob})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print(f"\n[测速] imgsz={args.imgsz} 均值 {np.mean(times):.1f}ms  "
          f"P50 {times[len(times)//2]:.1f}ms  最小 {times[0]:.1f}ms  ({args.runs} 次)")


if __name__ == "__main__":
    main()
