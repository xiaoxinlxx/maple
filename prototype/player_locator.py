"""Lock onto our own character using nameplate identity plus left/right hat templates."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import time


@dataclass(frozen=True)
class TemplateMatch:
    score: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class PlayerMatch:
    x: int
    y: int
    nameplate_score: float | None
    hat_score: float | None
    nameplate_box: tuple[int, int, int, int] | None
    hat_box: tuple[int, int, int, int] | None
    source: str


def _read_rgba_template(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.fromfile(str(path), dtype=np.uint8)
    rgba = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.size == 0:
        raise ValueError(f"Cannot read player template: {path}")
    if rgba.ndim == 3 and rgba.shape[2] == 4:
        gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask = (rgba[:, :, 3] > 8).astype(np.uint8) * 255
    elif rgba.ndim == 3:
        gray = cv2.cvtColor(rgba, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, dtype=np.uint8)
    else:
        gray = rgba
        mask = np.full(gray.shape, 255, dtype=np.uint8)
    if np.count_nonzero(mask) < 8:
        raise ValueError(f"Template has too few visible pixels: {path}")
    return gray, mask


def _match(gray: np.ndarray, template: np.ndarray, mask: np.ndarray,
           threshold: float, roi: tuple[int, int, int, int] | None = None,
           scales: tuple[float, ...] = (1.0, 0.92, 1.08, 0.85, 1.15, 0.78, 1.25)
           ) -> TemplateMatch | None:
    """Best template match over a small scale pyramid.

    Player templates are captured once, but the game window may later run at
    a different resolution; matching a fixed scale would silently fail or
    latch onto the wrong look-alike plate.
    """
    ox = oy = 0
    search = gray
    if roi is not None:
        x0, y0, x1, y1 = roi
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            return None
        ox, oy = x0, y0
        search = gray[y0:y1, x0:x1]
    best: TemplateMatch | None = None
    base_h, base_w = template.shape[:2]
    for scale in scales:
        if abs(scale - 1.0) < 1e-3:
            tpl, msk = template, mask
            tw, th = base_w, base_h
        else:
            tw = max(4, int(round(base_w * scale)))
            th = max(4, int(round(base_h * scale)))
            if (tw, th) == (base_w, base_h):
                tpl, msk = template, mask
            else:
                interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                tpl = cv2.resize(template, (tw, th), interpolation=interpolation)
                msk = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
        if search.shape[0] < th or search.shape[1] < tw:
            continue
        response = cv2.matchTemplate(search, tpl, cv2.TM_CCORR_NORMED, mask=msk)
        response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
        _, score, _, loc = cv2.minMaxLoc(response)
        if score < threshold:
            continue
        if best is None or score > best.score:
            best = TemplateMatch(float(score), (ox + loc[0], oy + loc[1],
                                                ox + loc[0] + tw, oy + loc[1] + th))
    return best


class NameplateHatLocator:
    """Locate the character from either its nameplate or either hat template.

    If both cues match, the hat determines the position and the nameplate
    narrows its search. If either cue is occluded, use the remaining cue.
    """

    def __init__(self, template_dir: str | Path, nameplate_threshold: float = 0.92,
                 hat_threshold: float = 0.76, require_hat: bool = False,
                 anchor_dy: int = 0) -> None:
        folder = Path(template_dir)
        nameplates = sorted(folder.glob("nameplate*.png"))
        if not nameplates:
            raise ValueError(f"No nameplate*.png found in {folder}")
        self.nameplate, self.nameplate_mask = _read_rgba_template(nameplates[0])
        self.hats: list[tuple[np.ndarray, np.ndarray]] = []
        for name in ("hat_left.png", "hat_right.png"):
            path = folder / name
            if path.is_file():
                self.hats.append(_read_rgba_template(path))
        if not self.hats:
            raise ValueError(f"No hat_left.png or hat_right.png found in {folder}")
        self.nameplate_threshold = nameplate_threshold
        self.hat_threshold = hat_threshold
        self.require_hat = require_hat
        # Vertical correction of the reported anchor (nameplate top - 3).
        # Uneven terrain can bias the perceived foot position slightly; the
        # app adjusts this live. Mutable on purpose.
        self.anchor_dy = anchor_dy
        self._last_position: tuple[int, int] | None = None
        self._hat_offset: tuple[float, float] | None = None
        self._track_radius = 90
        self._last_observed_at: float | None = None
        self._pending_position: tuple[int, int] | None = None
        self._pending_count = 0

    def locate(self, frame: np.ndarray,
               hint: tuple[int, int] | None = None) -> PlayerMatch | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        observed_at = time.monotonic()
        # The character's nameplate is the primary cue. Continue from the
        # last confirmed screen position first; use the minimap projection as
        # a secondary reacquisition window only when local nameplate matching
        # fails (the projection can be offset by scene-registration error).
        name = None
        if self._last_position is not None:
            px0, py0 = self._last_position
            # Nameplates are close to the previous foot anchor. A wide ROI
            # repeatedly latched onto unrelated UI/name text in the last run.
            previous_roi = (px0 - 115, py0 - 48, px0 + 115, py0 + 52)
            name = _match(gray, self.nameplate, self.nameplate_mask,
                          self.nameplate_threshold, previous_roi)
            if hint is not None:
                hx, hy = hint
                search_hint = name is None
                if name is not None:
                    lx0, ly0, lx1, _ = name.box
                    last_anchor = ((lx0 + lx1) / 2, ly0 - 3 + self.anchor_dy)
                    search_hint = np.hypot(last_anchor[0] - hx,
                                           last_anchor[1] - hy) > 150
                if search_hint:
                    hint_roi = (hx - 220, hy - 70, hx + 220, hy + 150)
                    hinted_name = _match(gray, self.nameplate, self.nameplate_mask,
                                         self.nameplate_threshold, hint_roi)
                    if hinted_name is not None and (
                            name is None or hinted_name.score >= name.score - 0.06):
                        name = hinted_name
        elif hint is not None:
            hx, hy = hint
            hint_roi = (hx - 220, hy - 70, hx + 220, hy + 150)
            name = _match(gray, self.nameplate, self.nameplate_mask,
                          self.nameplate_threshold, hint_roi)
            if name is None:
                # Nameplate identity remains the source of truth at startup;
                # use a full-frame pass only if the projected window missed it.
                name = _match(gray, self.nameplate, self.nameplate_mask,
                              self.nameplate_threshold)
        else:
            name = _match(gray, self.nameplate, self.nameplate_mask,
                          self.nameplate_threshold)
        # The nameplate appears beneath the character. Search a narrow area
        # above it to associate the head/hat with that card.
        if name is not None:
            x0, y0, x1, _y1 = name.box
            center_x = (x0 + x1) // 2
            foot_x, foot_y = center_x, y0 - 3
            if self._hat_offset is None:
                # Bootstrap the hat-to-player geometry from one paired match.
                hat_roi = (center_x - 60, y0 - 145, center_x + 60, y0 + 8)
            else:
                dx, dy = self._hat_offset
                th, tw = self.hats[0][0].shape[:2]
                expected_cx = foot_x + dx
                expected_bottom = foot_y + dy
                hat_roi = (int(expected_cx - tw / 2 - 28),
                           int(expected_bottom - th - 28),
                           int(expected_cx + tw / 2 + 28),
                           int(expected_bottom + 28))
            hat_matches = [m for tpl, mask in self.hats
                           if (m := _match(gray, tpl, mask, self.hat_threshold, hat_roi)) is not None]
            hat = max(hat_matches, key=lambda item: item.score) if hat_matches else None
            # In the supplied client screenshot the nameplate starts just
            # below the character's feet, so it is the more stable foot anchor.
            # anchor_dy shifts the reported anchor; the learned hat offset is
            # captured relative to the shifted anchor, so the hat-only path
            # reconstructs the shifted anchor without re-adding the correction.
            px, py = foot_x, foot_y + self.anchor_dy
            source = "nameplate+hat" if hat is not None else "nameplate only"
            if self.require_hat and hat is None:
                return None
            new_hat_offset = None
            if hat is not None:
                hx0, hy0, hx1, hy1 = hat.box
                new_hat_offset = (((hx0 + hx1) / 2) - px, hy1 - py)
        if name is None:
            # Do not bootstrap a player from an arbitrary full-screen hat match:
            # rock textures can look similar. A nameplate must first establish
            # the player's location; then track the hat near the last confirmed
            # screen position. A minimap projection is only a secondary search
            # window when local hat tracking fails.
            if self._last_position is None:
                return None
            dx, dy = self._hat_offset or (0.0, 0.0)
            th, tw = self.hats[0][0].shape[:2]
            radius = self._track_radius

            def find_hat_near(anchor_x: float, anchor_y: float) -> TemplateMatch | None:
                hat_roi = (int(anchor_x + dx - tw / 2 - radius),
                           int(anchor_y + dy - th - radius),
                           int(anchor_x + dx + tw / 2 + radius),
                           int(anchor_y + dy + radius))
                matches = [m for tpl, mask in self.hats
                           if (m := _match(gray, tpl, mask, self.hat_threshold, hat_roi)) is not None]
                return max(matches, key=lambda item: item.score) if matches else None

            px0, py0 = self._last_position
            hat = find_hat_near(px0, py0)
            # Keep the previous-position match when available. The map hint is
            # a recovery aid, not a hard gate, because its screen projection
            # can drift while the nameplate is still correctly tracked.
            if hat is None and hint is not None:
                hat = find_hat_near(hint[0], hint[1])
            if hat is None:
                return None
            hx0, hy0, hx1, hy1 = hat.box
            px = round((hx0 + hx1) / 2 - dx)
            py = round(hy1 - dy)
            source = "hat only"
            new_hat_offset = None

        if self._last_position is not None and self._last_observed_at is not None:
            elapsed = max(0.02, observed_at - self._last_observed_at)
            last_x, last_y = self._last_position
            # Horizontal walking is much slower than an arbitrary template
            # sliding across the frame; vertical jumps/falls need a wider cap.
            max_dx = max(35.0, 300.0 * elapsed)
            max_dy = max(50.0, 650.0 * elapsed)
            if abs(px - last_x) > max_dx or abs(py - last_y) > max_dy:
                candidate = (int(px), int(py))
                if (self._pending_position is not None
                        and np.hypot(candidate[0] - self._pending_position[0],
                                     candidate[1] - self._pending_position[1]) <= 35.0):
                    self._pending_count += 1
                else:
                    self._pending_position = candidate
                    self._pending_count = 1
                if self._pending_count < 2:
                    self._last_observed_at = observed_at
                    return None
            self._pending_position = None
            self._pending_count = 0
        self._last_position = (int(px), int(py))
        self._last_observed_at = observed_at
        if new_hat_offset is not None:
            self._hat_offset = new_hat_offset
        return PlayerMatch(px, py, name.score if name else None,
                           hat.score if hat else None, name.box if name else None,
                           hat.box if hat else None, source)
