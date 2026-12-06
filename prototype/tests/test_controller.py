import unittest
from unittest.mock import patch

from controller import KeyboardController, normalize_key


class FakeInterception:
    def __init__(self):
        self.events = []
        self.key_up_failures = {}
        self.key_down_failures = {}

    def key_down(self, key):
        self.events.append(("down", key))
        if self.key_down_failures.get(key, 0) > 0:
            self.key_down_failures[key] -= 1
            raise RuntimeError("key_down failed")

    def key_up(self, key):
        self.events.append(("up", key))
        if self.key_up_failures.get(key, 0) > 0:
            self.key_up_failures[key] -= 1
            raise RuntimeError("key_up failed")


class KeyboardControllerTests(unittest.TestCase):
    def setUp(self):
        self.driver = FakeInterception()
        self.controller = KeyboardController()
        self.controller._interception = self.driver
        self.controller._initialized = True

    def test_normalize_key_aliases(self):
        self.assertEqual(normalize_key(" Control "), "ctrl")
        self.assertEqual(normalize_key("PGDOWN"), "pgdn")
        self.assertEqual(normalize_key("ins"), "insert")
        self.assertEqual(normalize_key("shift"), "shift")

    def test_alias_update_does_not_repeat_key_down(self):
        self.controller.update({"control"})
        self.controller.update({"ctrl"})
        self.assertEqual(self.driver.events, [("down", "ctrl")])
        self.assertEqual(self.controller.held, {"ctrl"})

    def test_update_only_changes_keys_which_differ(self):
        self.controller.update({"ctrl", "right"})
        self.controller.update({"ctrl", "left"})
        self.assertCountEqual(self.driver.events, [
            ("down", "ctrl"), ("down", "right"),
            ("up", "right"), ("down", "left"),
        ])
        self.assertEqual(self.controller.held, {"ctrl", "left"})

    def test_release_all_retries_only_failed_keys(self):
        self.controller.held = {"ctrl", "shift"}
        self.driver.key_up_failures["shift"] = 1

        self.controller.release_all()
        self.assertEqual(self.controller.held, {"shift"})
        self.assertCountEqual(self.driver.events, [("up", "ctrl"), ("up", "shift")])

        self.controller.release_all()
        self.assertEqual(self.controller.held, set())
        self.assertEqual(self.driver.events[-1], ("up", "shift"))

    def test_release_all_retains_keys_when_initialization_fails(self):
        self.controller._initialized = False
        self.controller.held = {"ctrl"}
        with patch.object(self.controller, "initialize", side_effect=RuntimeError("no driver")):
            self.controller.release_all()
        self.assertEqual(self.controller.held, {"ctrl"})

    def test_failed_update_release_remains_held(self):
        self.controller.held = {"ctrl"}
        self.driver.key_up_failures["ctrl"] = 1
        with self.assertRaises(RuntimeError):
            self.controller.update(set())
        self.assertEqual(self.controller.held, {"ctrl"})

    def test_failed_key_down_is_not_marked_held(self):
        self.driver.key_down_failures["ctrl"] = 1
        with self.assertRaises(RuntimeError):
            self.controller.update({"ctrl"})
        self.assertEqual(self.controller.held, set())


if __name__ == "__main__":
    unittest.main()
