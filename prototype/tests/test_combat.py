import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app import App


GENERAL = "通用（按数量选择）"
SUSTAINED = "群攻持续（无怪延迟松开）"


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeBoxes:
    def __init__(self, boxes):
        self.xyxy = FakeTensor(boxes)

    def __len__(self):
        return len(self.xyxy.values)


class FakeResult:
    def __init__(self, boxes):
        self.boxes = FakeBoxes(boxes)


class FakePauseController:
    def __init__(self):
        self.events = []

    def release_all(self):
        self.events.append("release_all")

    def update(self, keys):
        self.events.append(("update", keys))


def make_app(style=GENERAL):
    app = App.__new__(App)
    app.action_key_value = "ctrl"
    app.aoe_attack_key_value = "shift"
    app._attack_style_live = style
    app._attack_style_state = style
    app._attack_mob_threshold_live = 2
    app._attack_interval_min_live = 0.8
    app._attack_interval_max_live = 1.0
    app._aoe_release_min_live = 0.5
    app._aoe_release_max_live = 0.5
    app._attack_next_at = 0.0
    app._attack_pulse_until = 0.0
    app._attack_pulse_key = None
    app._aoe_hold_active = False
    app._aoe_release_at = None
    app._search_bounds_live = (100, 100, 100, 100)
    app._attack_bounds_live = (100, 100, 100, 100)
    app._attack_center_offset_live = 0
    app._discovery_expand_live = 50
    app._attack_overlap_min_live = 1500
    app.foothold_route = None
    return app


def select_target(boxes, **overrides):
    player = SimpleNamespace(x=500, y=400)
    arguments = {
        "search_bounds": (100, 100, 100, 100),
        "attack_bounds": (100, 100, 100, 100),
        "attack_center_offset": 0,
        "discovery_expand": 50,
        "attack_overlap_min": 1500,
    }
    arguments.update(overrides)
    return App._select_monster_target(FakeResult(boxes), player, **arguments)


class CombatStateTests(unittest.TestCase):
    def test_general_threshold_is_at_least_n(self):
        for count, expected in ((1, {"ctrl"}), (2, {"shift"}), (3, {"shift"})):
            with self.subTest(count=count):
                app = make_app()
                with patch("app.random.uniform", return_value=0.9):
                    self.assertEqual(app._combat_action_keys(count, 0.0), expected)

    def test_general_pulse_and_cooldown(self):
        app = make_app()
        with patch("app.random.uniform", return_value=0.9):
            self.assertEqual(app._combat_action_keys(1, 0.0), {"ctrl"})
            self.assertEqual(app._combat_action_keys(0, 0.04), {"ctrl"})
            self.assertEqual(app._combat_action_keys(1, 0.08), set())
            self.assertEqual(app._combat_action_keys(1, 0.89), set())
            self.assertEqual(app._combat_action_keys(2, 0.90), {"shift"})

    def test_sustained_hold_and_delayed_release(self):
        app = make_app(SUSTAINED)
        with patch("app.random.uniform", return_value=0.5) as sample:
            self.assertEqual(app._combat_action_keys(1, 0.0), {"shift"})
            self.assertEqual(app._combat_action_keys(1, 0.1), {"shift"})
            self.assertEqual(app._combat_action_keys(0, 0.2), {"shift"})
            self.assertEqual(app._combat_action_keys(0, 0.69), {"shift"})
            self.assertEqual(sample.call_count, 1)
            self.assertEqual(app._combat_action_keys(0, 0.70), set())
            self.assertEqual(app._combat_action_keys(0, 1.0), set())

    def test_sustained_reacquire_cancels_pending_release(self):
        app = make_app(SUSTAINED)
        with patch("app.random.uniform", return_value=0.5) as sample:
            app._combat_action_keys(1, 0.0)
            app._combat_action_keys(0, 0.1)
            self.assertEqual(app._combat_action_keys(1, 0.2), {"shift"})
            self.assertEqual(app._combat_action_keys(0, 0.3), {"shift"})
            self.assertEqual(app._combat_action_keys(0, 0.79), {"shift"})
            self.assertEqual(app._combat_action_keys(0, 0.80), set())
            self.assertEqual(sample.call_count, 2)

    def test_pause_clears_state_before_resume(self):
        for release_all in (False, True):
            with self.subTest(release_all=release_all):
                app = make_app(SUSTAINED)
                controller = FakePauseController()
                route = Mock()
                hit_detector = Mock()
                app.foothold_route = route
                self.assertEqual(app._combat_action_keys(1, 0.0), {"shift"})
                app._pause_action_output(
                    controller, release_all=release_all, hit_detector=hit_detector
                )
                self.assertFalse(app._aoe_hold_active)
                self.assertIsNone(app._aoe_release_at)
                self.assertEqual(app._combat_action_keys(0, 100.0), set())
                route.reset_execution.assert_called_once_with()
                hit_detector.reset.assert_called_once_with()
                expected = "release_all" if release_all else ("update", set())
                self.assertEqual(controller.events, [expected])

    def test_attack_style_change_drops_previous_state(self):
        app = make_app()
        app._combat_action_keys(1, 0.0)
        app._attack_style_live = SUSTAINED
        self.assertEqual(app._combat_action_keys(0, 0.01), set())
        self.assertEqual(app._attack_pulse_key, None)


class TargetSelectionTests(unittest.TestCase):
    def test_overlap_exactly_at_threshold_is_attackable(self):
        target = select_target([(500, 350, 515, 450)])
        self.assertTrue(target[2])
        self.assertEqual(target[3], 1)

    def test_overlap_one_pixel_below_threshold_is_not_attackable(self):
        # Total box area is above 1500, but attack-region overlap is only 1499.
        target = select_target([(500, 299, 514.99, 400)])
        self.assertFalse(target[2])
        self.assertEqual(target[3], 0)

    def test_center_outside_attack_box_can_still_overlap_enough(self):
        target = select_target([(590, 300, 630, 500)])
        self.assertTrue(target[2])

    def test_center_inside_does_not_replace_overlap_requirement(self):
        target = select_target([(545, 255, 555, 355)])
        self.assertFalse(target[2])

    def test_small_box_requires_complete_overlap(self):
        fully_inside = select_target([(545, 350, 555, 450)])
        partly_outside = select_target([(545, 250, 555, 350)])
        self.assertTrue(fully_inside[2])
        self.assertFalse(partly_outside[2])

    def test_center_offset_gap_does_not_attack(self):
        target = select_target([(490, 350, 510, 450)], attack_center_offset=20)
        self.assertFalse(target[2])
        self.assertEqual(target[3], 0)

    def test_far_targets_do_not_count_toward_group_threshold(self):
        target = select_target([
            (500, 350, 515, 450),
            (520, 350, 535, 450),
            (600, 350, 615, 450),
        ])
        self.assertTrue(target[2])
        self.assertEqual(target[3], 2)

    def test_far_target_is_approach_only(self):
        target = select_target([(600, 350, 615, 450)])
        self.assertFalse(target[2])
        self.assertEqual(target[3], 0)

    def test_base_envelope_alone_is_not_an_approach_target(self):
        target = select_target(
            [(600, 350, 615, 450)],
            search_bounds=(500, 500, 100, 100),
            discovery_expand=0,
        )
        self.assertIsNone(target)

    def test_zero_area_box_is_ignored(self):
        self.assertIsNone(select_target([(550, 350, 550, 450)]))

    def test_choose_action_moves_without_attacking_far_target(self):
        app = make_app()
        player = SimpleNamespace(x=500, y=400)
        result = FakeResult([(600, 350, 615, 450)])
        self.assertEqual(app._choose_action(result, player, now=0.0), {"right"})


if __name__ == "__main__":
    unittest.main()
