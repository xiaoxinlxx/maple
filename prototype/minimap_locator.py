"""Yellow player-dot detection in a user-selected minimap region."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MinimapDot:
    x: int
    y: int
    box: tuple[int, int, int, int]
    score: float


class MinimapRegionDetector:
    """Find the white-framed minimap in the upper-left HUD area.

    The HUD stacks several white-framed panels (minimap, info/party panels,
    quest trackers), so picking the largest frame per frame can jump between
    panels and produce garbage player positions. Prefer the candidate nearest
    the previous detection once one exists, and only fall back to the largest
    plausible frame when nothing is close.
    """

    def __init__(self, max_origin_drift: int = 16, max_size_drift: int = 24) -> None:
        self.last_region: tuple[int, int, int, int] | None = None
        self._max_origin_drift = max_origin_drift
        self._max_size_drift = max_size_drift

    def detect(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return None
        # The reference layout uses a thin pure-white frame. Restrict the search
        # to the upper-left HUD so other framed UI panels cannot win.
        h, w = frame.shape[:2]
        # Some maps use a wider minimap than the original 120 px fallback;
        # include the full upper-left HUD panel so its right border is not
        # clipped before connected-component validation.
        search = frame[:min(220, h), :min(320, w)]
        mask = cv2.inRange(search, np.array([255, 255, 255], np.uint8),
                           np.array([255, 255, 255], np.uint8))
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        candidates: list[tuple[int, tuple[int, int, int, int]]] = []
        for i in range(1, count):
            x, y, rw, rh, area = map(int, stats[i])
            if x > 60 or y > 200 or rw < 40 or rh < 30:
                continue
            x1, y1 = x + rw - 1, y + rh - 1
            if not (np.all(search[y, x:x + rw] == 255)
                    and np.all(search[y1, x:x + rw] == 255)
                    and np.all(search[y:y + rh, x] == 255)
                    and np.all(search[y:y + rh, x1] == 255)):
                continue
            inner = search[y:y + rh, x:x + rw]
            nonwhite = np.any(inner != 255, axis=2).astype(np.uint8)
            points = cv2.findNonZero(nonwhite)
            if points is None:
                continue
            ix, iy, iw, ih = cv2.boundingRect(points)
            if ix > 10 or iy > 10 or iw < 25 or ih < 18:
                continue
            candidates.append((area, (x + ix, y + iy, iw, ih)))
        if not candidates:
            return None
        plausible = [c for c in candidates
                     if 40 <= c[1][2] <= 180 and 30 <= c[1][3] <= 150
                     and 0.8 <= c[1][2] / c[1][3] <= 2.4]
        pool = plausible or candidates
        if self.last_region is not None:
            lx, ly, lw, lh = self.last_region
            nearby = [c for c in pool
                      if abs(c[1][0] - lx) <= self._max_origin_drift
                      and abs(c[1][1] - ly) <= self._max_origin_drift
                      and abs(c[1][2] - lw) <= self._max_size_drift
                      and abs(c[1][3] - lh) <= self._max_size_drift]
            if nearby:
                pool = nearby
        chosen = max(pool, key=lambda item: item[0])[1]
        self.last_region = chosen
        return chosen


class MinimapDotLocator:
    """Find a compact yellow marker and prefer its previous-frame location."""

    def __init__(self, hue_low: int = 18, hue_high: int = 42,
                 saturation_low: int = 105, value_low: int = 130,
                 min_area: int = 8, max_area: int = 90) -> None:
        self.lower = np.array([hue_low, saturation_low, value_low], dtype=np.uint8)
        self.upper = np.array([hue_high, 255, 255], dtype=np.uint8)
        self.min_area = min_area
        self.max_area = max_area
        self.previous: tuple[int, int] | None = None

    def locate(self, frame: np.ndarray,
               region: tuple[int, int, int, int]) -> MinimapDot | None:
        x0, y0, width, height = map(int, region)
        x1, y1 = x0 + width, y0 + height
        if x0 < 0 or y0 < 0 or width <= 0 or height <= 0:
            return None
        if x1 > frame.shape[1] or y1 > frame.shape[0]:
            return None

        crop = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        candidates: list[tuple[float, MinimapDot]] = []
        for i in range(1, count):
            bx, by, bw, bh, area = map(int, stats[i])
            if not self.min_area <= area <= self.max_area:
                continue
            if not (3 <= bw <= 14 and 3 <= bh <= 14):
                continue
            aspect = bw / bh
            if not 0.55 <= aspect <= 1.8:
                continue
            fill = area / (bw * bh)
            if fill < 0.28:
                continue
            cx, cy = centroids[i]
            cx, cy = int(round(cx)) + x0, int(round(cy)) + y0
            dot = MinimapDot(cx, cy, (x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh),
                             float(min(fill, 1.0)))
            # Favor a substantial, compact marker over tiny yellow terrain
            # fragments. Fill ratio alone over-ranked small fixed details.
            quality = fill * float(np.sqrt(area))
            candidates.append((quality, dot))

        if not candidates:
            self.previous = None
            return None
        if self.previous is not None:
            px, py = self.previous
            nearby = []
            for score, dot in candidates:
                distance = float(np.hypot(dot.x - px, dot.y - py))
                if distance <= 32:
                    # Movement continuity matters, while allowing fast steps
                    # and jumps without locking onto a nearby static fragment.
                    nearby.append((score * float(np.exp(-distance / 28.0)), dot))
            if nearby:
                candidates = nearby
        _, best = max(candidates, key=lambda item: item[0])
        self.previous = (best.x, best.y)
        return best
