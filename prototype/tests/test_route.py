import json
import tempfile
import unittest
from pathlib import Path

from controller import KeyboardController
from map_route import FootholdRoute, MapRoute, Node


def foothold_route_data(footholds, walk_links=None, ladder_ropes=None):
    return {
        "coordinate_system": {
            "world_bounds": {"left": 0, "top": 0, "right": 300, "bottom": 300},
            "image_size": {"width": 300, "height": 300},
        },
        "footholds": footholds,
        "walk_links": walk_links or [],
        "ladder_ropes": ladder_ropes or [],
    }


def make_foothold_route(footholds, walk_links=None, ladder_ropes=None):
    return FootholdRoute(foothold_route_data(footholds, walk_links, ladder_ropes))


def platform(fh_id, x1, y1, x2, y2):
    return {
        "id": fh_id, "layer": 0, "group": 0,
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "image": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def two_platform_route():
    return make_foothold_route(
        [platform(1, 0, 100, 100, 100), platform(2, 150, 100, 250, 100)],
        walk_links=[{"a": [0, 0, 1], "b": [0, 0, 2]}],
    )


class MapGraphTests(unittest.TestCase):
    def test_generic_path_attaches_actions_to_entered_nodes(self):
        nodes = {
            "A": Node("A", 0, 0),
            "B": Node("B", 50, 0),
            "C": Node("C", 50, 50),
        }
        graph = MapRoute(nodes, {
            "A": [("B", "walk")],
            "B": [("C", "drop")],
            "C": [],
        })
        self.assertEqual(graph.shortest_path("A", "B"), [("A", "start"), ("B", "walk")])
        self.assertEqual(
            graph.shortest_path("A", "C"),
            [("A", "start"), ("B", "walk"), ("C", "drop")],
        )

    def test_generic_load_does_not_reverse_directed_actions_by_default(self):
        data = {
            "nodes": [{"id": "A", "x": 0, "y": 0}, {"id": "B", "x": 1, "y": 0}],
            "edges": [{"from": "A", "to": "B", "action": "drop"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            graph = MapRoute.load(path)
        self.assertEqual(graph.shortest_path("B", "A"), [])

    def test_generic_explicit_reversal_flips_jump_direction(self):
        data = {
            "nodes": [{"id": "A", "x": 0, "y": 0}, {"id": "B", "x": 100, "y": 0}],
            "edges": [{"from": "A", "to": "B", "action": "jump_right", "bidirectional": True}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            graph = MapRoute.load(path)
        self.assertEqual(graph.shortest_path("B", "A"), [("B", "start"), ("A", "jump_left")])


class FootholdRouteTests(unittest.TestCase):
    def test_direct_walk_plan_and_control_execute_final_edge(self):
        route = two_platform_route()
        path, *_errors = route.plan((10, 100), (200, 100), allowed_actions={"walk"})
        self.assertEqual(path, [("0:0:1", "start"), ("0:0:2", "walk")])
        self.assertEqual(
            route.next_control_keys((10, 100), (200, 100), allowed_actions={"walk"}),
            ({"right"}, "walk"),
        )

    def test_climb_plan_draws_and_names_the_last_transition(self):
        route = make_foothold_route(
            [platform(1, 0, 100, 100, 100), platform(2, 0, 0, 100, 0)],
            ladder_ropes=[{"id": 7, "x": 50, "y1": 0, "y2": 100}],
        )
        path, *_errors = route.plan((50, 100), (50, 0), allowed_actions={"climb"})
        self.assertEqual(path, [("0:0:1", "start"), ("0:0:2", "climb")])
        draw_data = route.path_draw_data(path, (50, 100), (50, 0))
        self.assertEqual(len(draw_data["transitions"]), 1)
        self.assertEqual(draw_data["transitions"][0]["action"], "climb")
        self.assertIn("R7", route.next_action_text(path))

    def test_climbing_stays_on_rope_until_landing_endpoint(self):
        route = make_foothold_route(
            [platform(1, 0, 100, 100, 100), platform(2, 0, 0, 100, 0)],
            ladder_ropes=[{"id": 7, "x": 50, "y1": 0, "y2": 100}],
        )
        goal = (50, 0)
        self.assertEqual(
            route.next_control_keys((50, 100), goal, allowed_actions={"climb"}),
            ({"up"}, "grab rope"),
        )
        self.assertEqual(
            route.next_control_keys((50, 25), goal, allowed_actions={"climb"}),
            ({"up"}, "climb up"),
        )
        keys, step = route.next_control_keys((50, 5), goal, allowed_actions={"climb"})
        self.assertEqual(keys, set())
        self.assertEqual(step, "no route step")

    def _climb_down_route(self):
        return make_foothold_route(
            [platform(1, 0, 0, 100, 0), platform(2, 0, 100, 100, 100)],
            ladder_ropes=[{"id": 7, "x": 50, "y1": 0, "y2": 100}],
        )

    def test_climb_down_completes_within_projection_tolerance(self):
        """Minimap projection error (~12px median) exceeds the old 6px threshold."""
        route = self._climb_down_route()
        goal = (50, 100)
        self.assertEqual(
            route.next_control_keys((50, 0), goal, allowed_actions={"climb"}, now=100.0),
            ({"down"}, "climb down"),
        )
        # 12 px above the landing endpoint: old code held "down" forever here.
        keys, step = route.next_control_keys((50, 88), goal, allowed_actions={"climb"}, now=100.2)
        self.assertEqual((keys, step), ({"alt"}, "dismount rope"))

    def test_climb_down_completes_on_frame_overshoot(self):
        """A fast descent can sample past the endpoint between frames."""
        route = self._climb_down_route()
        goal = (50, 100)
        route.next_control_keys((50, 0), goal, allowed_actions={"climb"}, now=100.0)
        keys, step = route.next_control_keys((50, 130), goal, allowed_actions={"climb"}, now=100.1)
        self.assertEqual((keys, step), ({"alt"}, "dismount rope"))

    def test_climb_down_times_out_instead_of_hanging(self):
        route = self._climb_down_route()
        goal = (50, 100)
        route.next_control_keys((50, 0), goal, allowed_actions={"climb"}, now=100.0)
        keys, step = route.next_control_keys((50, 60), goal, allowed_actions={"climb"}, now=111.0)
        self.assertEqual((keys, step), ({"alt"}, "dismount rope"))

    def test_climb_up_completes_within_projection_tolerance(self):
        route = make_foothold_route(
            [platform(1, 0, 100, 100, 100), platform(2, 0, 0, 100, 0)],
            ladder_ropes=[{"id": 7, "x": 50, "y1": 0, "y2": 100}],
        )
        goal = (50, 0)
        route.next_control_keys((50, 100), goal, allowed_actions={"climb"}, now=100.0)
        keys, step = route.next_control_keys((50, 12), goal, allowed_actions={"climb"}, now=100.2)
        self.assertEqual(keys, set())
        self.assertNotEqual(step, "climb up")

    def test_walk_does_not_deadlock_at_edge_with_same_nearest_distance(self):
        route = make_foothold_route(
            [platform(1, 0, 0, 100, 0), platform(2, 100, 0, 110, 0),
             platform(3, 110, 0, 120, 0)],
            walk_links=[
                {"a": [0, 0, 1], "b": [0, 0, 2]},
                {"a": [0, 0, 2], "b": [0, 0, 3]},
            ],
        )
        keys, step = route.next_control_keys((96, 0), (115, 0), allowed_actions={"walk"})
        self.assertEqual((keys, step), ({"right"}, "walk"))

    def test_each_drop_edge_restarts_the_jump_transition(self):
        route = make_foothold_route(
            [platform(1, 40, 0, 60, 0), platform(2, 40, 100, 60, 100),
             platform(3, 40, 200, 60, 200), platform(4, 40, 300, 60, 300)]
        )
        goal = (50, 300)
        allowed = {"drop"}
        # New semantics: tap {down, jump} exactly once per edge, then hands
        # off ("dropping") so a held "down" cannot leave the character prone
        # on the lower platform. A new edge re-taps.
        self.assertEqual(
            route.next_control_keys((50, 0), goal, allowed_actions=allowed),
            ({"down", "alt"}, "drop"),
        )
        self.assertEqual(
            route.next_control_keys((50, 0), goal, allowed_actions=allowed),
            (set(), "dropping"),
        )
        self.assertEqual(
            route.next_control_keys((50, 100), goal, allowed_actions=allowed),
            ({"down", "alt"}, "drop"),
        )
        self.assertEqual(
            route.next_control_keys((50, 100), goal, allowed_actions=allowed),
            (set(), "dropping"),
        )

    def test_route_state_produces_new_keyboard_jump_edges(self):
        route = make_foothold_route(
            [platform(1, 40, 0, 60, 0), platform(2, 40, 100, 60, 100),
             platform(3, 40, 200, 60, 200)]
        )
        controller = KeyboardController()
        controller._interception = type("FakeDriver", (), {
            "__init__": lambda self: setattr(self, "events", []),
            "key_down": lambda self, key: self.events.append(("down", key)),
            "key_up": lambda self, key: self.events.append(("up", key)),
        })()
        controller._initialized = True
        for position in ((50, 0), (50, 0), (50, 100), (50, 100)):
            keys, _step = route.next_control_keys(position, (50, 200), "alt", {"drop"})
            controller.update(keys)
        # Each drop edge taps jump exactly once: two key-downs of "alt", each
        # released the following frame; "down" is tapped too and never held
        # past its frame (a held "down" leaves the character prone on land).
        events = sorted(controller._interception.events, key=str)
        self.assertEqual(
            events,
            [("down", "alt"), ("down", "alt"),
             ("down", "down"), ("down", "down"),
             ("up", "alt"), ("up", "alt"),
             ("up", "down"), ("up", "down")],
        )

    def test_geometry_inferred_edges_preview_but_do_not_run_by_default(self):
        route = make_foothold_route([
            platform(1, 0, 0, 10, 0),
            platform(2, 100, 100, 200, 100),
        ])
        path, *_errors = route.plan((5, 0), (150, 100))
        self.assertTrue(path)
        self.assertGreater(len(path), 1)
        self.assertIn(path[1][1], ("jump_right", "drop"))
        self.assertEqual(
            route.next_control_keys((5, 0), (150, 100)),
            (set(), "no route step"),
        )
        keys, _step = route.next_control_keys(
            (5, 0), (150, 100), allow_preview_only=True
        )
        # First frame of a preview-only action edge is the jump tap.
        self.assertEqual(
            keys,
            ({"right", "alt"} if path[1][1] == "jump_right" else {"down", "alt"}),
        )

    def test_empty_map_has_explicit_no_foothold_error(self):
        route = make_foothold_route([])
        with self.assertRaisesRegex(ValueError, "No footholds"):
            route.nearest_foothold(10, 10)


class RopeMountTests(unittest.TestCase):
    """Climb-up entry: approach clamping, tapped jump-grab, miss retries."""

    def rope_route(self):
        # Ground platform ends at x=70; the rope attaches just past its right
        # edge, so a naive walk-to-rope would stroll off the platform. The
        # rope reaches down to ground level: plain "up" grabs it.
        return make_foothold_route(
            [platform(1, 0, 0, 100, 0), platform(2, 0, 150, 70, 150)],
            ladder_ropes=[{"id": 3, "x": 75, "y1": 10, "y2": 150}],
        )

    def hanging_rope_route(self):
        # Rope bottom hangs 48 px above the platform — the maximum the edge
        # builder still accepts — and the projected character sits a few px
        # below the platform line (minimap noise), putting the rope end just
        # over the 50 px "hanging" threshold: only a jump-grab can reach it.
        return make_foothold_route(
            [platform(1, 0, 0, 100, 0), platform(2, 0, 150, 100, 150)],
            ladder_ropes=[{"id": 4, "x": 90, "y1": 10, "y2": 102}],
        )

    def test_approach_walk_stops_at_platform_edge_then_jump_grabs(self):
        route = self.rope_route()
        goal = (50, 0)
        keys, step = route.next_control_keys(
            (10, 150), goal, "alt", {"climb"}, now=0.0)
        self.assertEqual((keys, step), ({"right"}, "approach rope"))
        # At the clamp point (x=62, the platform edge minus margin) the bot
        # must jump-grab in place instead of walking into the void.
        keys, step = route.next_control_keys(
            (56, 150), goal, "alt", {"climb"}, now=0.1)
        self.assertEqual(keys, {"right", "alt", "up"})
        self.assertEqual(step, "jump toward rope")

    def test_jump_is_tapped_once_with_up_held_through_the_arc(self):
        """Reference bot recipe: one jump tap, then direction+up only — the
        game grabs the rope when the arc crosses the column while "up" is
        held, so the jump key must NOT stay held (it would re-fire on
        landing and drift the character past the rope)."""
        route = self.hanging_rope_route()
        goal = (50, 0)
        keys, step = route.next_control_keys(
            (85, 155), goal, "alt", {"climb"}, now=0.0)
        self.assertEqual((keys, step), ({"right", "alt", "up"}, "jump toward rope"))
        # Arc in progress, not grabbed yet: the jump key is already released,
        # direction+up stay held for the crossing.
        keys, step = route.next_control_keys(
            (86, 150), goal, "alt", {"climb"}, now=0.2)
        self.assertEqual((keys, step), ({"right", "up"}, "jump toward rope"))
        # Risen well above the take-off point while staying on the column:
        # the grab registered, climb takes over.
        keys, step = route.next_control_keys(
            (88, 110), goal, "alt", {"climb"}, now=0.3)
        self.assertEqual((keys, step), ({"up"}, "grab rope"))
        keys, step = route.next_control_keys(
            (89, 60), goal, "alt", {"climb"}, now=0.4)
        self.assertEqual((keys, step), ({"up"}, "climb up"))

    def test_missed_arc_retries_then_gives_up_with_budget(self):
        route = self.hanging_rope_route()
        route.max_rope_mount_attempts = 2
        goal = (50, 0)
        keys, step = route.next_control_keys(
            (85, 155), goal, "alt", {"climb"}, now=0.0)
        self.assertEqual((keys, step), ({"right", "alt", "up"}, "jump toward rope"))
        # Arc over without a grab: miss is reported, keys released.
        keys, step = route.next_control_keys(
            (95, 155), goal, "alt", {"climb"}, now=1.5)
        self.assertEqual((keys, step), (set(), "grab missed, re-approach"))
        # Walked back under the rope: tap again (attempt 2 of 2).
        keys, step = route.next_control_keys(
            (85, 155), goal, "alt", {"climb"}, now=2.0)
        self.assertEqual((keys, step), ({"right", "alt", "up"}, "jump toward rope"))
        # Second miss exhausts the per-edge budget.
        keys, step = route.next_control_keys(
            (95, 155), goal, "alt", {"climb"}, now=3.5)
        self.assertEqual((keys, step), (set(), "rope mount failed"))

    def test_missed_grab_recovers_instead_of_holding_up_forever(self):
        route = make_foothold_route(
            [platform(1, 0, 0, 100, 0), platform(2, 0, 100, 100, 100)],
            ladder_ropes=[{"id": 5, "x": 50, "y1": 0, "y2": 100}],
        )
        route.max_rope_mount_attempts = 2
        goal = (50, 0)
        keys, step = route.next_control_keys(
            (50, 100), goal, "alt", {"climb"}, now=0.0)
        self.assertEqual((keys, step), ({"up"}, "grab rope"))
        # Character never moved: the stall guard must give up, not hold "up".
        keys, step = route.next_control_keys(
            (50, 100), goal, "alt", {"climb"}, now=2.0)
        self.assertEqual(keys, set())
        self.assertEqual(step, "grab missed, re-approach")
        # Back at the rope base: a fresh grab is attempted; after the second
        # stall the mount is declared failed and all keys are released.
        keys, step = route.next_control_keys(
            (50, 100), goal, "alt", {"climb"}, now=2.1)
        self.assertEqual((keys, step), ({"up"}, "grab rope"))
        keys, step = route.next_control_keys(
            (50, 100), goal, "alt", {"climb"}, now=4.5)
        self.assertEqual((keys, step), (set(), "rope mount failed"))


class ClimbDownEntryGuardTests(unittest.TestCase):
    def rope_route(self):
        return make_foothold_route(
            [platform(1, 0, 0, 100, 0), platform(2, 0, 150, 100, 150)],
            ladder_ropes=[{"id": 9, "x": 90, "y1": 10, "y2": 150}],
        )

    def test_at_rope_entrance_starts_descent(self):
        route = self.rope_route()
        keys, step = route.next_control_keys(
            (90, 2), (50, 150), "alt", {"climb"}, now=0.0)
        self.assertEqual((keys, step), ({"down"}, "climb down"))

    def test_below_rope_entrance_never_presses_down(self):
        route = self.rope_route()
        # The character dropped below the upper platform, but the projection
        # still snaps to it: the plan's first edge is a climb-down. Pressing
        # "down" here would just leave the character lying prone on the ground.
        keys, step = route.next_control_keys(
            (30, 30), (50, 150), "alt", {"climb"}, now=0.0)
        self.assertNotIn("down", keys)
        # It must walk toward the rope instead, clamped to the upper platform.
        self.assertEqual((keys, step), ({"right"}, "align to rope"))


if __name__ == "__main__":
    unittest.main()
