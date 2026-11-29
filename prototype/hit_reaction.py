"""CPU-only HP and hit-signal fusion for optional defensive retaliation."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HitEvent:
    direction: str
    score: int
    hp_loss: bool
    knockback: bool
    nearby_monster: bool


class HitReactionDetector:
    """Fuse HP loss, movement-corrected knockback, and nearby-monster evidence."""

    HP_LOSS_WEIGHT = 3
    KNOCKBACK_WEIGHT = 2
    NEARBY_MONSTER_WEIGHT = 1
    CONFIRM_SCORE = 4

    def __init__(self, hp_drop_threshold: float = 1.2,
                 hit_cooldown_seconds: float = 0.8,
                 sample_timeout_seconds: float = 1.0,
                 evidence_ttl_seconds: float = 0.6) -> None:
        self.hp_drop_threshold = hp_drop_threshold
        self.hit_cooldown_seconds = hit_cooldown_seconds
        self.sample_timeout_seconds = max(0.1, float(sample_timeout_seconds))
        self.evidence_ttl_seconds = max(0.1, float(evidence_ttl_seconds))
        self.last_hp: float | None = None
        self.last_position: tuple[float, float] | None = None
        self.last_position_kind: str | None = None
        self.last_update_at: float | None = None
        self.last_event_at = float("-inf")
        self.last_score = 0
        self._hp_loss_at: float | None = None
        self._knockback_at: float | None = None
        self._knockback_direction: str | None = None
        self._nearby_monster_at: float | None = None
        self._nearby_monster_direction: str | None = None

    def _clear_evidence(self) -> None:
        self._hp_loss_at = None
        self._knockback_at = None
        self._knockback_direction = None
        self._nearby_monster_at = None
        self._nearby_monster_direction = None

    def reset(self) -> None:
        """Rebuild sampling baselines after focus loss, map change, or pause."""
        self.last_hp = None
        self.last_position = None
        self.last_position_kind = None
        self.last_update_at = None
        self.last_event_at = float("-inf")
        self.last_score = 0
        self._clear_evidence()

    def _evidence_fresh(self, timestamp: float | None, now: float) -> bool:
        return timestamp is not None and 0 <= now - timestamp <= self.evidence_ttl_seconds

    def update(self, *, hp_percent: float | None,
               player_screen: tuple[float, float] | None,
               minimap_position: tuple[float, float] | None,
               monster_screen_x: float | None,
               movement_direction: str | None,
               now: float) -> HitEvent | None:
        # A large gap means the previous baseline spans a pause or map change;
        # rebuild it instead of treating the accumulated change as one frame.
        if (self.last_update_at is not None
                and (now < self.last_update_at
                     or now - self.last_update_at > self.sample_timeout_seconds)):
            self.reset()
        self.last_update_at = now

        if hp_percent is not None:
            if self.last_hp is not None and self.last_hp - hp_percent >= self.hp_drop_threshold:
                self._hp_loss_at = now
            self.last_hp = hp_percent

        # Prefer minimap coordinates: screen coordinates can move when the camera scrolls.
        position_kind = "minimap" if minimap_position is not None else "screen"
        position = (tuple(map(float, minimap_position)) if minimap_position is not None
                    else tuple(map(float, player_screen)) if player_screen is not None else None)
        if (position is not None and self.last_position is not None
                and position_kind == self.last_position_kind):
            dx = position[0] - self.last_position[0]
            minimum = 2.5 if position_kind == "minimap" else 18.0
            movement_sign = (1 if movement_direction == "right" else
                             -1 if movement_direction == "left" else 0)
            # Self-propelled movement in the held direction is deliberately ignored.
            # A strong displacement opposite that direction is evidence of knockback.
            knockback = (abs(dx) >= minimum and dx * movement_sign <= -minimum
                         if movement_sign else abs(dx) >= minimum)
            if knockback and abs(dx) >= 1.0:
                self._knockback_at = now
                self._knockback_direction = "right" if dx < 0 else "left"
        self.last_position = position
        self.last_position_kind = position_kind if position is not None else None

        if monster_screen_x is not None:
            self._nearby_monster_at = now
            if player_screen is not None:
                self._nearby_monster_direction = (
                    "left" if monster_screen_x < player_screen[0] else "right"
                )

        hp_loss = self._evidence_fresh(self._hp_loss_at, now)
        knockback = self._evidence_fresh(self._knockback_at, now)
        nearby_monster = self._evidence_fresh(self._nearby_monster_at, now)
        score = (self.HP_LOSS_WEIGHT if hp_loss else 0)
        score += self.KNOCKBACK_WEIGHT if knockback else 0
        score += self.NEARBY_MONSTER_WEIGHT if nearby_monster else 0
        self.last_score = score
        if score < self.CONFIRM_SCORE or now - self.last_event_at < self.hit_cooldown_seconds:
            return None

        direction = None
        if knockback:
            direction = self._knockback_direction
        if direction is None and nearby_monster:
            direction = self._nearby_monster_direction
        if direction is None:
            return None

        self.last_event_at = now
        self._clear_evidence()
        return HitEvent(direction, score, hp_loss, knockback, nearby_monster)


def read_hp_percent(frame_bgr: np.ndarray) -> float | None:
    """Read the red HP fill from the reference project's 1366x768 HUD layout.

    The game's bar is fixed-width in that client layout and anchored at the bottom.
    Return None when the capture is too small or the bar is in a flash/invalid frame.
    """
    height, width = frame_bgr.shape[:2]
    x1, x2 = 466, 631
    y1, y2 = height - 22, height - 4
    if width < x2 or y1 < 0 or y2 > height:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 150, 150), dtype=np.uint8),
                       np.array((10, 255, 255), dtype=np.uint8))
    filled_columns = int(np.count_nonzero(np.any(mask > 0, axis=0)))
    if filled_columns < 4:
        return None
    return max(0.0, min(100.0, filled_columns / 165.0 * 100.0))
