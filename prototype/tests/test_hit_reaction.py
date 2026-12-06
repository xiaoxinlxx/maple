import unittest

import numpy as np

from hit_reaction import HitReactionDetector, read_hp_percent


class HitReactionTests(unittest.TestCase):
    def test_first_sample_only_builds_baseline(self):
        detector = HitReactionDetector()
        self.assertIsNone(detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.0,
        ))
        self.assertEqual(detector.last_score, 1)

    def test_hp_loss_and_monster_can_fuse_across_adjacent_frames(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.1,
        )
        event = detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.2,
        )
        self.assertIsNotNone(event)
        self.assertEqual(event.score, 4)
        self.assertTrue(event.hp_loss)
        self.assertTrue(event.nearby_monster)
        self.assertEqual(event.direction, "right")

    def test_hit_evidence_expires(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.1,
        )
        self.assertIsNone(detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.71,
        ))
        self.assertEqual(detector.last_score, 1)

    def test_long_pause_rebases_instead_of_fusing_old_samples(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.1,
        )
        self.assertIsNone(detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=1.21,
        ))
        self.assertIsNone(detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=1.31,
        ))

    def test_knockback_has_direction_weight_and_cooldown(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=100, player_screen=(70, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.1,
        )
        event = detector.update(
            hp_percent=90, player_screen=(70, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.2,
        )
        self.assertIsNotNone(event)
        self.assertEqual(event.score, 6)
        self.assertTrue(event.knockback)
        self.assertEqual(event.direction, "right")
        self.assertIsNone(detector.update(
            hp_percent=90, player_screen=(70, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.5,
        ))

    def test_self_propelled_movement_is_not_knockback(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=100, player_screen=(120, 400), minimap_position=None,
            monster_screen_x=None, movement_direction="right", now=0.1,
        )
        self.assertFalse(detector.last_hp is not None and detector._knockback_at is not None)

    def test_invalid_hp_does_not_replace_previous_baseline(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=None, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.1,
        )
        detector.update(
            hp_percent=80, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.2,
        )
        self.assertEqual(detector.last_hp, 80)
        self.assertEqual(detector.last_score, 4)

    def test_reset_discards_baseline_and_pending_evidence(self):
        detector = HitReactionDetector()
        detector.update(
            hp_percent=100, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.0,
        )
        detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=None, movement_direction=None, now=0.1,
        )
        detector.reset()
        self.assertIsNone(detector.last_hp)
        self.assertIsNone(detector._hp_loss_at)
        self.assertIsNone(detector.update(
            hp_percent=90, player_screen=(100, 400), minimap_position=None,
            monster_screen_x=120, movement_direction=None, now=0.2,
        ))


class HpReaderTests(unittest.TestCase):
    def test_read_hp_fill_percentage(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        frame[-22:-4, 466:531] = (0, 0, 200)
        percent = read_hp_percent(frame)
        self.assertIsNotNone(percent)
        self.assertAlmostEqual(percent, 65 / 165 * 100, places=1)

    def test_read_hp_returns_none_when_bar_is_missing(self):
        frame = np.zeros((768, 1366, 3), dtype=np.uint8)
        self.assertIsNone(read_hp_percent(frame))


if __name__ == "__main__":
    unittest.main()
