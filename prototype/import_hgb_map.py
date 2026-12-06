"""Import a map folder exported by 护肝宝 into the prototype map format.

The minimap canvas is matched to render.png with SIFT/RANSAC. The resulting
affine transform is also composed with miniMap metadata to project Footholds
and rope coordinates into panorama pixels.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _decode_image(data: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Could not decode miniMap.canvas PNG")
    return image


def _gray_and_mask(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if image.ndim == 2:
        return image, None
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    if image.shape[2] == 4:
        gray = cv2.bitwise_and(gray, gray, mask=image[:, :, 3])
    return gray, None


def fit_minimap_to_render(minimap: np.ndarray, render: np.ndarray
                          ) -> tuple[np.ndarray, dict]:
    source_gray, source_mask = _gray_and_mask(minimap)
    target_gray, target_mask = _gray_and_mask(render)
    sift = cv2.SIFT_create(nfeatures=4000)
    source_points, source_desc = sift.detectAndCompute(source_gray, None)
    target_points, target_desc = sift.detectAndCompute(target_gray, None)
    if source_desc is None or target_desc is None:
        raise ValueError("Map images do not contain enough matchable features")

    pairs = cv2.BFMatcher().knnMatch(source_desc, target_desc, k=2)
    matches = [a for pair in pairs if len(pair) == 2
               for a, b in [pair] if a.distance < 0.72 * b.distance]
    if len(matches) < 8:
        raise ValueError(f"Only {len(matches)} minimap/render matches; need at least 8")

    src = np.float32([source_points[m.queryIdx].pt for m in matches])
    dst = np.float32([target_points[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0,
        maxIters=5000, confidence=0.999,
    )
    if matrix is None or inliers is None:
        raise ValueError("Could not fit an affine minimap-to-render transform")
    keep = inliers.ravel().astype(bool)
    inlier_src, inlier_dst = src[keep], dst[keep]
    if len(inlier_src) < 8:
        raise ValueError(f"Only {len(inlier_src)} RANSAC inliers; need at least 8")
    x_coverage = float(np.ptp(inlier_src[:, 0]) / max(1, source_gray.shape[1]))
    y_coverage = float(np.ptp(inlier_src[:, 1]) / max(1, source_gray.shape[0]))
    projected = cv2.transform(inlier_src[:, None, :], matrix).reshape(-1, 2)
    errors = np.linalg.norm(projected - inlier_dst, axis=1)
    scale = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
    if x_coverage < 0.60 or y_coverage < 0.25:
        raise ValueError(
            f"Matches are too localized (coverage x={x_coverage:.2f}, y={y_coverage:.2f})"
        )
    if not 10.0 <= scale <= 20.0:
        raise ValueError(f"Unexpected minimap/render scale: {scale:.3f}")
    quality = {
        "method": "SIFT + BF ratio 0.72 + RANSAC similarity affine",
        "candidate_matches": len(matches),
        "ransac_inliers": int(keep.sum()),
        "median_error_px": round(float(np.median(errors)), 3),
        "p90_error_px": round(float(np.percentile(errors, 90)), 3),
        "source_coverage_x": round(x_coverage, 4),
        "source_coverage_y": round(y_coverage, 4),
        "matrix_minimap_to_image": matrix.tolist(),
    }
    return matrix, quality


def _standable(raw: dict) -> bool:
    return abs(float(raw["x2"]) - float(raw["x1"])) >= 2.0


def _edge_gap(a: dict, b: dict) -> float:
    return min(math.hypot(float(xa) - float(xb), float(ya) - float(yb))
               for xa, ya in ((a["x1"], a["y1"]), (a["x2"], a["y2"]))
               for xb, yb in ((b["x1"], b["y1"]), (b["x2"], b["y2"])))


def _world_to_image_matrix(minimap_to_image: np.ndarray, minimap: dict,
                           canvas_size: tuple[int, int]) -> np.ndarray:
    cw, ch = canvas_size
    world_to_canvas = np.array([
        [cw / float(minimap["width"]), 0.0,
         float(minimap["centerX"]) * cw / float(minimap["width"])],
        [0.0, ch / float(minimap["height"]),
         float(minimap["centerY"]) * ch / float(minimap["height"])],
        [0.0, 0.0, 1.0],
    ])
    image_to_homogeneous = np.vstack([minimap_to_image, [0.0, 0.0, 1.0]])
    return (image_to_homogeneous @ world_to_canvas)[:2]


def _map_point(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
    point = matrix @ np.array([float(x), float(y), 1.0])
    return float(point[0]), float(point[1])


def import_map(source: Path, output: Path) -> dict:
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    map_path, render_path = source / "map.json", source / "render.png"
    if not map_path.is_file() or not render_path.is_file():
        raise FileNotFoundError("Source folder must contain map.json and render.png")
    data = json.loads(map_path.read_text(encoding="utf-8"))
    mini_meta = data["miniMap"]
    minimap = _decode_image(mini_meta["canvas"])
    render_bytes = np.fromfile(str(render_path), dtype=np.uint8)
    render = cv2.imdecode(render_bytes, cv2.IMREAD_UNCHANGED)
    if render is None:
        raise ValueError(f"Could not read {render_path}")
    minimap_to_image, quality = fit_minimap_to_render(minimap, render)
    canvas_size = (int(minimap.shape[1]), int(minimap.shape[0]))
    world_to_image = _world_to_image_matrix(minimap_to_image, mini_meta, canvas_size)

    raw_footholds = data["footholds"]
    raw_footholds = list(raw_footholds.values()) if isinstance(raw_footholds, dict) else list(raw_footholds)
    raw_by_id = {int(item["id"]): item for item in raw_footholds}
    standable = {ident: item for ident, item in raw_by_id.items() if _standable(item)}
    converted = []
    for ident, item in sorted(standable.items()):
        x1, y1 = _map_point(world_to_image, item["x1"], item["y1"])
        x2, y2 = _map_point(world_to_image, item["x2"], item["y2"])
        converted.append({
            "id": ident,
            "layer": int(item.get("layerId", item.get("layer", 0))),
            "group": int(item.get("groupId", item.get("group", 0))),
            "x1": float(item["x1"]), "y1": float(item["y1"]),
            "x2": float(item["x2"]), "y2": float(item["y2"]),
            "prev": int(item.get("prev", 0)), "next": int(item.get("next", 0)),
            "image": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        })

    links = set()
    rejected_links = 0
    for ident, item in standable.items():
        for neighbor_id in (int(item.get("prev", 0)), int(item.get("next", 0))):
            neighbor = standable.get(neighbor_id)
            if neighbor is None or neighbor_id == ident:
                continue
            if _edge_gap(item, neighbor) > 24.0:
                rejected_links += 1
                continue
            pair = tuple(sorted((ident, neighbor_id)))
            links.add(pair)
    raw_layers = {int(item["id"]):
                  (int(item.get("layerId", item.get("layer", 0))),
                   int(item.get("groupId", item.get("group", 0))))
                  for item in standable.values()}
    walk_links = [{"a": [*raw_layers[a], a], "b": [*raw_layers[b], b], "type": "walk"}
                  for a, b in sorted(links)]

    ropes = []
    for rope_id, item in enumerate(data.get("ladderRopes", []), start=1):
        ropes.append({"id": rope_id, "x": float(item["x"]),
                      "y1": float(item["y1"]), "y2": float(item["y2"]),
                      "isLadder": bool(item.get("isLadder", False))})

    world_x = [float(item[k]) for item in raw_footholds for k in ("x1", "x2")]
    world_y = [float(item[k]) for item in raw_footholds for k in ("y1", "y2")]
    coordinate_system = {
        "world_bounds": {"left": min(world_x), "top": min(world_y),
                         "right": max(world_x), "bottom": max(world_y)},
        "image_origin": "top-left",
        "world_to_image": "world_to_image_matrix",
        "world_to_image_matrix": world_to_image.tolist(),
        "image_size": {"width": int(render.shape[1]), "height": int(render.shape[0])},
    }
    footholds = {
        "map_id": str(data.get("id", "")),
        "name": str(data.get("name", "")),
        "source_file": str(map_path),
        "coordinate_system": coordinate_system,
        "foothold_count": len(converted),
        "footholds": converted,
        "walk_links": walk_links,
        "ladder_ropes": ropes,
        "portals": data.get("portals", []),
        "import_report": {
            "source_footholds": len(raw_footholds),
            "filtered_vertical_segments": len(raw_footholds) - len(converted),
            "accepted_walk_links": len(walk_links),
            "rejected_disconnected_links": rejected_links,
            "calibration_quality": quality,
        },
    }

    shutil.copy2(render_path, output / "render.png")
    shutil.copy2(render_path, output / "terrain.png")
    shutil.copy2(map_path, output / "map.json")
    if (source / "map.yaml").is_file():
        shutil.copy2(source / "map.yaml", output / "map.yaml")
    (output / "minimap.png").write_bytes(base64.b64decode(mini_meta["canvas"]))
    (output / "footholds.json").write_text(
        json.dumps(footholds, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    calibration = {
        "map_id": str(data.get("id", "")),
        "name": str(data.get("name", "")),
        "image": "terrain.png",
        "image_size": coordinate_system["image_size"],
        "coordinate_system": "terrain.png pixel coordinates, origin at top-left",
        "screen_to_image_scale": 1.0,
        "minimap_point_to_image": minimap_to_image.tolist(),
        "fit_quality": quality,
        "notes": ("Affine fit from the map's embedded full minimap canvas to render.png. "
                  "This is an offline asset alignment, not a live-game accuracy validation."),
        "footholds": "footholds.json",
    }
    (output / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_preview(output / "terrain.png", converted, output / "footholds_preview.png")
    quality.update({
        "source_footholds": len(raw_footholds),
        "standable_footholds": len(converted),
        "walk_links": len(walk_links),
        "ropes": len(ropes),
        "rejected_disconnected_links": rejected_links,
        "world_to_image_matrix": world_to_image.tolist(),
    })
    return quality


def _write_preview(terrain_path: Path, footholds: list[dict], output_path: Path) -> None:
    image = Image.open(terrain_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for item in footholds:
        line = item["image"]
        draw.line((line["x1"], line["y1"], line["x2"], line["y2"]),
                  fill=(40, 255, 90, 220), width=2)
    image.alpha_composite(overlay)
    image.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Folder containing map.json and render.png")
    parser.add_argument("--output", type=Path, required=True,
                        help="Prototype maps/<map_name> output folder")
    args = parser.parse_args()
    report = import_map(args.source, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
