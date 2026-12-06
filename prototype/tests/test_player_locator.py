"""Behavior tests for player identity locking and minimap projection hints."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app import player_screen_hint
from map_calibration import MinimapMapTransform
from player_locator import NameplateHatLocator


def _write_template(path: Path, width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pattern = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    rgba = np.concatenate([pattern, alpha], axis=2)
    ok, encoded = cv2.imencode(".png", rgba)
    assert ok
    encoded.tofile(str(path))
    return cv2.cvtColor(pattern, cv2.COLOR_BGR2GRAY)


def _make_locator(folder: Path, nameplate_gray: np.ndarray,
                  hat_gray: np.ndarray) -> NameplateHatLocator:
    """Write templates as RGBA PNGs the same way _read_rgba_template loads them."""
    def save(path: Path, gray: np.ndarray) -> None:
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        alpha = np.full((*gray.shape, 1), 255, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", np.concatenate([rgb, alpha], axis=2))
        assert ok
        encoded.tofile(str(path))

    save(folder / "nameplate.png", nameplate_gray)
    save(folder / "hat_left.png", hat_gray)
    save(folder / "hat_right.png", hat_gray)
    return NameplateHatLocator(folder)


class PlayerLocatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self.nameplate = _write_template(self.folder / "plate_seed.png", 40, 12, seed=7)
        self.hat = _write_template(self.folder / "hat_seed.png", 14, 10, seed=9)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _frame_with_plate(self, paste_x: int, paste_y: int,
                          plate: np.ndarray | None = None) -> np.ndarray:
        frame = np.zeros((400, 700), dtype=np.uint8)
        plate = self.nameplate if plate is None else plate
        h, w = plate.shape[:2]
        frame[paste_y:paste_y + h, paste_x:paste_x + w] = plate
        return frame

    def test_locates_plate_at_same_scale(self):
        locator = _make_locator(self.folder, self.nameplate, self.hat)
        frame = self._frame_with_plate(120, 200)
        match = locator.locate(frame)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertAlmostEqual(match.x, 120 + 20, delta=3)
        self.assertAlmostEqual(match.y, 200 - 3, delta=3)
        self.assertIn("nameplate", match.source)

    def test_locates_plate_at_larger_game_resolution(self):
        """Templates captured smaller than the current window still match."""
        locator = _make_locator(self.folder, self.nameplate, self.hat)
        scaled = cv2.resize(self.nameplate, (50, 15), interpolation=cv2.INTER_LINEAR)
        frame = self._frame_with_plate(300, 120, plate=scaled)
        match = locator.locate(frame)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertAlmostEqual(match.x, 300 + 25, delta=4)
        self.assertAlmostEqual(match.y, 120 - 3, delta=4)

    def test_hint_disambiguates_look_alike_plates(self):
        """A second identical plate elsewhere must not steal the lock."""
        locator = _make_locator(self.folder, self.nameplate, self.hat)
        frame = self._frame_with_plate(60, 150)
        frame[150:162, 500:540] = self.nameplate
        # No hint yet: first acquisition may grab either plate.
        first = locator.locate(frame)
        self.assertIsNotNone(first)
        # Hint near the second plate re-anchors identity onto it.
        hint = (520, 147)  # feet ≈ nameplate top - 3
        match = locator.locate(frame, hint=hint)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertAlmostEqual(match.x, 520, delta=30)
        self.assertAlmostEqual(match.y, 147, delta=10)

    def test_hint_ignored_when_plate_absent(self):
        locator = _make_locator(self.folder, self.nameplate, self.hat)
        frame = np.zeros((400, 700), dtype=np.uint8)
        frame[150:162, 60:100] = self.nameplate
        match = locator.locate(frame, hint=(600, 300))
        self.assertIsNone(match)

    def test_anchor_dy_shifts_reported_position(self):
        locator = _make_locator(self.folder, self.nameplate, self.hat)
        locator.anchor_dy = 8
        frame = self._frame_with_plate(120, 200)
        match = locator.locate(frame)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertAlmostEqual(match.y, 200 - 3 + 8, delta=3)
        # X stays centered on the plate.
        self.assertAlmostEqual(match.x, 140, delta=3)


class PlayerScreenHintTests(unittest.TestCase):
    def _transform(self) -> MinimapMapTransform:
        return MinimapMapTransform(
            matrix=((2.0, 0.0, 100.0), (0.0, 2.0, 50.0)),
            image_size=(2000, 2000),
            image_path=Path("unused.png"),
            screen_to_image_scale=1.0,
        )

    def test_projects_minimap_dot_back_to_screen(self):
        # screen->panorama: pano = screen + (30, -20); inverse maps back.
        registration = (np.array([[1.0, 0.0, 30.0], [0.0, 1.0, -20.0]]), 100)
        hint = player_screen_hint(self._transform(), registration, 10, 20, 0, 0)
        # minimap local (10,20) -> image (120,90); screen = (120-30, 90+20)
        self.assertEqual(hint, (90, 110))

    def test_accounts_for_minimap_region_origin(self):
        registration = (np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 100)
        hint = player_screen_hint(self._transform(), registration, 16, 26, 6, 6)
        self.assertEqual(hint, (2 * 10 + 100, 2 * 20 + 50))

    def test_returns_none_without_inputs(self):
        registration = (np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 100)
        self.assertIsNone(player_screen_hint(None, registration, 0, 0, 0, 0))
        self.assertIsNone(player_screen_hint(self._transform(), None, 0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
