"""Behavior tests for the minimap coordinate-frame fixes.

The calibration affine amplifies minimap pixels ~16x, so the runtime must
always measure dot coordinates against one locked reference frame and must
never silently clamp an out-of-range projection to a panorama corner.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import cv2

from minimap_locator import MinimapRegionDetector
from map_calibration import MinimapMapTransform
from app import minimap_dot_in_reference_frame, project_minimap_to_panorama


def _frame_with_panels(panels: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Build a dark HUD strip where each panel is a pure-white 1px frame.

    The inner map content fills the frame edge-to-edge (inset 1px), matching
    how the real detector sees minimaps: everything inside the white border
    that is not pure white counts as map content.
    """
    frame = np.zeros((220, 180, 3), dtype=np.uint8)
    for x0, y0, x1, y1 in panels:
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
        cv2.rectangle(frame, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), (120, 90, 60), -1)
    return frame


class MinimapRegionDetectorTests(unittest.TestCase):
    def test_temporal_lock_prefers_previous_panel_over_new_larger_one(self):
        detector = MinimapRegionDetector()
        first = _frame_with_panels([(10, 10, 90, 80), (10, 100, 70, 150)])
        region = detector.detect(first)
        self.assertIsNotNone(region)
        # First detection: largest plausible panel (the 80x70 one at y=10).
        self.assertLess(region[1], 90)

        second = _frame_with_panels(
            [(10, 10, 90, 80), (10, 100, 70, 150), (95, 10, 175, 90)])
        locked = detector.detect(second)
        # A new, larger panel appeared far away; the detector must stick with
        # the previously locked minimap instead of jumping panels.
        self.assertEqual(locked, region)

    def test_reanchors_when_previous_panel_disappears(self):
        detector = MinimapRegionDetector()
        detector.detect(_frame_with_panels([(10, 10, 90, 80), (10, 100, 70, 150)]))
        # The HUD only allows panels starting at x<=60; the minimap moved right
        # but stayed inside the search strip.
        moved = _frame_with_panels([(30, 10, 110, 80)])
        region = detector.detect(moved)
        self.assertIsNotNone(region)
        self.assertEqual(region[:2], (31, 11))

    def test_no_panels_returns_none(self):
        detector = MinimapRegionDetector()
        self.assertIsNone(detector.detect(np.zeros((220, 180, 3), dtype=np.uint8)))


class CoordinateFrameTests(unittest.TestCase):
    def _transform(self) -> MinimapMapTransform:
        path = (Path(__file__).resolve().parent.parent
                / "maps" / "101030106_ruins_grave_II" / "calibration.json")
        return MinimapMapTransform.load(path)

    def test_in_range_projection_returns_pixels(self):
        transform = self._transform()
        result = project_minimap_to_panorama(transform, (50, 50))
        self.assertIsNotNone(result)
        x, y = result
        width, height = transform.image_size
        self.assertTrue(0 <= x < width)
        self.assertTrue(0 <= y < height)

    def test_garbage_frame_projection_rejected_not_clamped(self):
        transform = self._transform()
        # Coordinates like those produced when the dot is found in a wrong
        # panel: far outside the real minimap frame.
        self.assertIsNone(project_minimap_to_panorama(transform, (300, 400)))
        self.assertIsNone(project_minimap_to_panorama(transform, (-80, -60)))

    def test_dot_in_reference_frame_boundaries(self):
        ref = (10, 20, 120, 100)
        self.assertTrue(minimap_dot_in_reference_frame(50, 60, ref))
        self.assertTrue(minimap_dot_in_reference_frame(15, 25, ref))   # near corner
        self.assertFalse(minimap_dot_in_reference_frame(0, 60, ref))  # left of frame
        self.assertFalse(minimap_dot_in_reference_frame(50, 200, ref)) # below frame
        self.assertFalse(minimap_dot_in_reference_frame(400, 60, ref)) # other panel


if __name__ == "__main__":
    unittest.main()
