"""Map minimap marker coordinates into a calibrated panorama image."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class MinimapMapTransform:
    """A 2D affine transform from minimap-local pixels to panorama pixels."""

    matrix: tuple[tuple[float, float, float], tuple[float, float, float]]
    image_size: tuple[int, int]
    image_path: Path
    screen_to_image_scale: float

    @classmethod
    def load(cls, path: str | Path) -> "MinimapMapTransform":
        config_path = Path(path)
        data = json.loads(config_path.read_text(encoding="utf-8"))
        rows = data["minimap_point_to_image"]
        if len(rows) != 2 or any(len(row) != 3 for row in rows):
            raise ValueError("minimap_point_to_image must be a 2x3 affine matrix")
        size = data["image_size"]
        return cls(
            tuple(tuple(float(value) for value in row) for row in rows),
            (int(size["width"]), int(size["height"])),
            (config_path.parent / data["image"]).resolve(),
            float(data.get("screen_to_image_scale", 1.0)),
        )

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        """Convert minimap-local (x, y) into floating panorama pixel coords."""
        a, b, c = self.matrix[0]
        d, e, f = self.matrix[1]
        return a * x + b * y + c, d * x + e * y + f

    def to_image_pixel(self, x: float, y: float) -> tuple[int, int]:
        """Convert to rounded pixel coords, clamped to the panorama bounds."""
        px, py = self.to_image(x, y)
        width, height = self.image_size
        return (
            min(max(int(round(px)), 0), width - 1),
            min(max(int(round(py)), 0), height - 1),
        )


class PanoramaRegistrar:
    """Estimate the current game-view to panorama transform from terrain features."""

    def __init__(self, image_path: str | Path, max_features: int = 5000,
                 feature_scale: float = 0.5) -> None:
        self.image_path = Path(image_path)
        if not 0.25 <= feature_scale <= 1.0:
            raise ValueError("feature_scale must be between 0.25 and 1.0")
        self.feature_scale = float(feature_scale)
        raw = np.fromfile(str(self.image_path), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot read panorama image: {self.image_path}")
        if image.ndim == 3 and image.shape[2] == 4:
            self.map_gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
            self.map_mask = image[:, :, 3]
        else:
            self.map_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            self.map_mask = None
        feature_size = (max(1, int(round(self.map_gray.shape[1] * self.feature_scale))),
                        max(1, int(round(self.map_gray.shape[0] * self.feature_scale))))
        feature_gray = cv2.resize(self.map_gray, feature_size, interpolation=cv2.INTER_AREA)
        feature_mask = (cv2.resize(self.map_mask, feature_size, interpolation=cv2.INTER_NEAREST)
                        if self.map_mask is not None else None)
        self.sift = cv2.SIFT_create(nfeatures=max_features)
        self.map_keypoints, self.map_descriptors = self.sift.detectAndCompute(
            feature_gray, feature_mask
        )
        if self.map_descriptors is None or len(self.map_keypoints) < 30:
            raise ValueError("Panorama has too few stable terrain features for registration.")
        self.matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5), dict(checks=48)
        )

    def register(self, frame: np.ndarray) -> tuple[np.ndarray, int] | None:
        """Return a 2x3 screen-to-panorama affine matrix and RANSAC inlier count."""
        if frame is None or frame.size == 0:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.feature_scale != 1.0:
            scaled_size = (max(1, int(round(gray.shape[1] * self.feature_scale))),
                           max(1, int(round(gray.shape[0] * self.feature_scale))))
            feature_gray = cv2.resize(gray, scaled_size, interpolation=cv2.INTER_AREA)
        else:
            feature_gray = gray
        keypoints, descriptors = self.sift.detectAndCompute(feature_gray, None)
        if descriptors is None or len(keypoints) < 30:
            return None
        pairs = self.matcher.knnMatch(descriptors, self.map_descriptors, k=2)
        good = [first for first, second in pairs
                if first.distance < 0.68 * second.distance]
        if len(good) < 30:
            return None
        # Detection is performed at reduced resolution to cut per-frame CPU
        # time. Restore feature coordinates before estimating the transform so
        # callers still receive screen-pixel → panorama-pixel coordinates.
        inv_scale = 1.0 / self.feature_scale
        source = np.float32([keypoints[m.queryIdx].pt for m in good]) * inv_scale
        target = np.float32([self.map_keypoints[m.trainIdx].pt for m in good]) * inv_scale
        matrix, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=5.0,
            maxIters=3000, confidence=0.99,
        )
        if matrix is None or inliers is None:
            return None
        inlier_count = int(inliers.sum())
        scale = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        rotation = abs(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
        if inlier_count < 30 or not 0.9 <= scale <= 1.1 or rotation > 3.0:
            return None
        return matrix, inlier_count

    @staticmethod
    def map_point(registration: tuple[np.ndarray, int],
                  x: float, y: float) -> tuple[float, float]:
        matrix, _inliers = registration
        mapped = matrix @ np.array([x, y, 1.0], dtype=np.float64)
        return float(mapped[0]), float(mapped[1])
