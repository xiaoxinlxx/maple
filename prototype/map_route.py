"""Small graph-based map navigation primitives, independent of the UI/input."""
from __future__ import annotations

import heapq
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Node:
    id: str
    x: float
    y: float


def _reconstruct_path(previous: dict[str, tuple[str, str]], start: str, goal: str) -> list[tuple[str, str]]:
    """Attach each action to the node it enters, with only the root marked start."""
    nodes = [goal]
    while nodes[-1] != start:
        nodes.append(previous[nodes[-1]][0])
    nodes.reverse()
    return [(node, "start" if index == 0 else previous[node][1])
            for index, node in enumerate(nodes)]


class MapRoute:
    """Map nodes are in minimap/map coordinates; edges may carry action labels."""

    def __init__(self, nodes: dict[str, Node], edges: dict[str, list[tuple[str, str]]]) -> None:
        self.nodes = nodes
        self.edges = edges

    @classmethod
    def load(cls, path: str | Path) -> "MapRoute":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        nodes = {str(n["id"]): Node(str(n["id"]), float(n["x"]), float(n["y"])) for n in data["nodes"]}
        edges: dict[str, list[tuple[str, str]]] = {node_id: [] for node_id in nodes}
        for edge in data["edges"]:
            a, b = str(edge["from"]), str(edge["to"])
            action = str(edge.get("action", "walk"))
            if a not in nodes or b not in nodes:
                raise ValueError(f"Route edge references unknown node: {a} -> {b}")
            edges[a].append((b, action))
            one_way = action in {"drop", "jump_left", "jump_right"}
            if edge.get("bidirectional", not one_way):
                reverse_action = {"jump_left": "jump_right", "jump_right": "jump_left"}.get(action, action)
                edges[b].append((a, reverse_action))
        return cls(nodes, edges)

    def nearest_node(self, x: float, y: float) -> str:
        if not self.nodes:
            raise ValueError("Map graph has no nodes")
        return min(self.nodes, key=lambda key: (self.nodes[key].x - x) ** 2 + (self.nodes[key].y - y) ** 2)

    def shortest_path(self, start: str, goal: str) -> list[tuple[str, str]]:
        """Return (node_id, action-to-enter-node); Euclidean edge weights."""
        if start not in self.nodes or goal not in self.nodes:
            raise KeyError("Unknown start or goal node")
        queue = [(0.0, start)]
        cost = {start: 0.0}
        previous: dict[str, tuple[str, str]] = {}
        while queue:
            _, current = heapq.heappop(queue)
            if current == goal:
                break
            for nxt, action in self.edges[current]:
                a, b = self.nodes[current], self.nodes[nxt]
                new_cost = cost[current] + ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
                if new_cost < cost.get(nxt, float("inf")):
                    cost[nxt] = new_cost
                    previous[nxt] = (current, action)
                    heapq.heappush(queue, (new_cost, nxt))
        if goal not in previous and start != goal:
            return []
        return _reconstruct_path(previous, start, goal)


@dataclass(frozen=True)
class Foothold:
    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    image_x1: float
    image_y1: float
    image_x2: float
    image_y2: float
    layer: int
    group: int


class FootholdRoute:
    """Preview-only navigation graph derived from exported footholds and ropes."""

    def __init__(self, data: dict) -> None:
        self.footholds: dict[str, Foothold] = {}
        self.edges: dict[str, list[tuple[str, str, float]]] = {}
        self.edge_geometry: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
        self.edge_labels: dict[tuple[str, str, str], str] = {}
        self.preview_only_edges: set[tuple[str, str, str]] = set()
        self._execution_goal: tuple[float, float] | None = None
        self._execution_edge: tuple[str, str, str] | None = None
        self._execution_stage: str | None = None
        self._execution_edge_started_at: float | None = None
        # Completion guards for rope edges. The minimap projection has a
        # median error around 12 px (p90 near 18 px), far above the old 6 px
        # threshold, and a fast descent can sample past the endpoint between
        # frames — without these guards a climb edge never completes and the
        # bot holds "down" on the rope forever.
        self.climb_endpoint_tolerance = 24.0
        self.climb_overshoot_tolerance = 24.0
        self.climb_edge_timeout = 10.0
        # Rope-mount (climb-up entry) tuning, modeled on the reference bots'
        # battle-tested recipe (护肝宝 waypoint routes + the open-source
        # MapleStoryAutoLevelUp ladder logic):
        #   · walk until roughly under the rope, clamped to the platform;
        #   · TAP the jump key once — never hold it (a held jump re-fires on
        #     landing and turns the mount into a bouncing drift);
        #   · hold direction+up through the whole arc: the game grabs the rope
        #     when the jump parabola crosses the rope column while "up" is
        #     held, so the grab needs no precise landing;
        #   · cool down between physical jumps (reference uses ~1.0 s) and
        #     retry a missed grab a bounded number of times.
        # Begin the jump mount just before the rope so horizontal walking
        # momentum helps carry the character into the rope column.
        self.rope_jump_trigger_distance = 22.0
        self.rope_align_tolerance = self.rope_jump_trigger_distance
        self.rope_approach_commit_radius = 105.0
        self.foothold_y_snap_tolerance = 90.0
        self.rope_settle_time = 0.25
        # Short alignment taps avoid holding a direction across the full
        # capture/inference interval, which was causing rope-edge overshoot.
        self.rope_align_deadband = 6.0
        self.rope_align_pulse_sec = 0.035
        self.rope_align_period_sec = 0.12
        self._rope_align_pulse_until = 0.0
        self._rope_align_next_pulse_at = 0.0
        self._rope_align_pulse_direction: str | None = None
        self.rope_jump_cooldown = 0.9
        self.rope_arc_hold = 1.2
        self.rope_grab_min_rise = 12.0
        self.rope_grab_x_tolerance = 40.0
        self.max_rope_mount_attempts = 6
        # Climb-down may only start when the character is actually at the
        # rope's upper entrance; pressing "down" on solid ground just leaves
        # the character lying prone for the whole edge timeout.
        self.rope_top_tolerance = 40.0
        self.grab_stall_timeout = 1.5
        # A rope edge is only considered active while the corresponding
        # vertical motion is observable. This prevents stale position fixes
        # from holding up/down indefinitely on solid ground.
        self.climb_no_progress_timeout = 2.0
        self.drop_edge_timeout = 4.0
        self._jump_tap_at = -1e9
        self._jump_start_y: float | None = None
        self._jump_toward_direction: str | None = None
        self._rope_settle_since: float | None = None
        self._climb_start_pos: tuple[float, float] | None = None
        self._climb_best_y: float | None = None
        self._climb_last_progress_at: float | None = None
        self.climb_progress_step = 10.0
        self.rope_mount_attempts = 0
        self._mount_attempt_edge: tuple[str, str, str] | None = None
        self._failed_climb_edge: tuple[str, str, str] | None = None
        # Diagnostic snapshot of the last climb-up decision, read by the
        # run diary (app.py) to explain rope-mount failures post-hoc.
        self.last_climb_debug: dict = {}
        self.last_route_debug: dict = {}
        self.world_bounds = data["coordinate_system"]["world_bounds"]
        self.world_to_image_matrix = data["coordinate_system"].get("world_to_image_matrix")
        self.image_size = (int(data["coordinate_system"]["image_size"]["width"]),
                           int(data["coordinate_system"]["image_size"]["height"]))
        self.ropes = [dict(item) for item in data.get("ladder_ropes", [])]
        for item in data["footholds"]:
            key = self._key(item["layer"], item["group"], item["id"])
            image = item["image"]
            self.footholds[key] = Foothold(
                key, float(item["x1"]), float(item["y1"]),
                float(item["x2"]), float(item["y2"]),
                float(image["x1"]), float(image["y1"]),
                float(image["x2"]), float(image["y2"]),
                int(item["layer"]), int(item["group"]),
            )
        self.edges = {key: [] for key in self.footholds}
        if not self.footholds:
            return
        for link in data.get("walk_links", []):
            a, b = self._tuple_key(link["a"]), self._tuple_key(link["b"])
            if a in self.footholds and b in self.footholds:
                self._connect(a, b, "walk", self._node_distance(a, b), bidirectional=True)
        self._add_rope_links(data.get("ladder_ropes", []))
        self._add_drop_candidates()
        self._add_jump_candidates()

    @classmethod
    def load(cls, path: str | Path) -> "FootholdRoute":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def _key(layer: int, group: int, ident: int) -> str:
        return f"{int(layer)}:{int(group)}:{int(ident)}"

    @classmethod
    def _tuple_key(cls, value) -> str:
        return cls._key(*value)

    def _connect(self, a: str, b: str, action: str, weight: float,
                 *, bidirectional: bool,
                 geometry: list[tuple[float, float]] | None = None) -> None:
        self.edges[a].append((b, action, weight))
        if geometry:
            self.edge_geometry[(a, b, action)] = geometry
        if bidirectional:
            self.edges[b].append((a, action, weight))
            if geometry:
                self.edge_geometry[(b, a, action)] = list(reversed(geometry))

    def _node_distance(self, a: str, b: str) -> float:
        fa, fb = self.footholds[a], self.footholds[b]
        ax, ay = (fa.x1 + fa.x2) / 2, (fa.y1 + fa.y2) / 2
        bx, by = (fb.x1 + fb.x2) / 2, (fb.y1 + fb.y2) / 2
        return math.hypot(bx - ax, by - ay)

    @staticmethod
    def _project(x: float, y: float, x1: float, y1: float,
                 x2: float, y2: float) -> tuple[float, float, float]:
        dx, dy = x2 - x1, y2 - y1
        denom = dx * dx + dy * dy
        t = 0.0 if denom == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / denom))
        px, py = x1 + t * dx, y1 + t * dy
        return px, py, math.hypot(x - px, y - py)

    def nearest_foothold(self, image_x: float, image_y: float) -> tuple[str, tuple[int, int], float]:
        """Snap a panorama pixel to the closest platform segment."""
        best = None
        for key, item in self.footholds.items():
            x, y, distance = self._project(image_x, image_y, item.image_x1, item.image_y1,
                                           item.image_x2, item.image_y2)
            if best is None or distance < best[2]:
                best = (key, (int(round(x)), int(round(y))), distance)
        if best is None:
            raise ValueError("No footholds are loaded for this map.")
        return best

    def _nearest_world_foothold(self, x: float, y: float) -> tuple[str, float]:
        key, _px, _py, distance = self._nearest_world_projection(x, y)
        return key, distance

    def _nearest_world_projection(self, x: float, y: float
                                  ) -> tuple[str, float, float, float]:
        best_key, best_distance = "", float("inf")
        best_point = (x, y)
        for key, item in self.footholds.items():
            px, py, distance = self._project(x, y, item.x1, item.y1, item.x2, item.y2)
            if distance < best_distance:
                best_key, best_distance = key, distance
                best_point = (px, py)
        return best_key, best_point[0], best_point[1], best_distance

    def _world_to_image(self, x: float, y: float) -> tuple[float, float]:
        if self.world_to_image_matrix is not None:
            a, b, c = self.world_to_image_matrix[0]
            d, e, f = self.world_to_image_matrix[1]
            return a * x + b * y + c, d * x + e * y + f
        return (x - float(self.world_bounds["left"]),
                y - float(self.world_bounds["top"]))

    def _add_rope_links(self, ropes: list[dict]) -> None:
        for rope in ropes:
            ends = [self._nearest_world_projection(float(rope["x"]), float(rope[y]))
                    for y in ("y1", "y2")]
            (a, ax, ay, da), (b, bx, by, db) = ends
            # Keep only ropes whose ends actually meet walkable surfaces.
            if a != b and da <= 48 and db <= 48:
                rope_x = float(rope["x"])
                geometry = [self._world_to_image(ax, ay),
                            self._world_to_image(rope_x, float(rope["y1"])),
                            self._world_to_image(rope_x, float(rope["y2"])),
                            self._world_to_image(bx, by)]
                self._connect(a, b, "climb", da + db + 25,
                              bidirectional=True, geometry=geometry)
                self.edge_labels[(a, b, "climb")] = f"R{rope['id']}"
                self.edge_labels[(b, a, "climb")] = f"R{rope['id']}"

    def _walk_components(self) -> dict[str, int]:
        component: dict[str, int] = {}
        index = 0
        for start in self.footholds:
            if start in component:
                continue
            component[start] = index
            stack = [start]
            while stack:
                current = stack.pop()
                for nxt, action, _weight in self.edges[current]:
                    if action in ("walk", "climb") and nxt not in component:
                        component[nxt] = index
                        stack.append(nxt)
            index += 1
        return component

    def platform_patrol_geometry(self, image_x: float, image_y: float,
                                 edge_margin: float = 12.0
                                 ) -> tuple[str, float, float, tuple[int, int], float]:
        """Return the walk-connected platform id, safe x bounds, projection and error."""
        key, projected, distance = self.nearest_foothold(image_x, image_y)
        members = {key}
        stack = [key]
        while stack:
            current = stack.pop()
            for nxt, action, _weight in self.edges[current]:
                if action == "walk" and nxt not in members:
                    members.add(nxt)
                    stack.append(nxt)
        left = min(min(self.footholds[node].image_x1, self.footholds[node].image_x2)
                   for node in members)
        right = max(max(self.footholds[node].image_x1, self.footholds[node].image_x2)
                    for node in members)
        margin = min(max(0.0, float(edge_margin)), max(0.0, (right - left) / 2))
        return min(members), left + margin, right - margin, projected, distance

    @staticmethod
    def _y_at_x(item: Foothold, x: float) -> float:
        dx = item.x2 - item.x1
        if abs(dx) < 1e-6:
            return (item.y1 + item.y2) / 2
        t = max(0.0, min(1.0, (x - item.x1) / dx))
        return item.y1 + t * (item.y2 - item.y1)

    def _drop_is_clear(self, x: float, start_y: float, landing_y: float,
                       source: str, target: str) -> bool:
        low, high = sorted((start_y, landing_y))
        for key, item in self.footholds.items():
            if key in (source, target):
                continue
            left, right = sorted((item.x1, item.x2))
            if x < left - 1 or x > right + 1:
                continue
            if abs(item.x2 - item.x1) < 1e-6:
                blocked = (abs(x - item.x1) <= 4 and
                           max(low + 8, min(item.y1, item.y2)) <
                           min(high - 8, max(item.y1, item.y2)))
            else:
                obstacle_y = self._y_at_x(item, x)
                blocked = low + 8 < obstacle_y < high - 8
            if blocked:
                return False
        return True

    def _add_drop_candidates(self) -> None:
        """Add one-way drops, plus inferred routes to the map's bottom floor."""
        component = self._walk_components()
        options: dict[tuple[str, str], tuple[str, str, float, tuple[float, float],
                                             tuple[float, float]]] = {}
        keys = list(self.footholds)
        for source in keys:
            a = self.footholds[source]
            ax1, ax2 = sorted((a.x1, a.x2))
            for target in keys:
                # A foothold may be reachable by walking or a rope and still
                # support a down+jump drop to another foothold in that same
                # connected area, so compare nodes rather than components.
                if source == target:
                    continue
                b = self.footholds[target]
                bx1, bx2 = sorted((b.x1, b.x2))
                left, right = max(ax1, bx1), min(ax2, bx2)
                if right - left < 8:
                    continue
                # Sample the overlap so a blocker at one point does not hide a clear drop nearby.
                inset = min(6.0, (right - left) / 4)
                candidates = sorted({left + inset, (left + right) / 2, right - inset})
                for x in candidates:
                    start_y, landing_y = self._y_at_x(a, x), self._y_at_x(b, x)
                    drop = landing_y - start_y
                    if drop < 24 or not self._drop_is_clear(x, start_y, landing_y, source, target):
                        continue
                    start = (x, start_y)
                    landing = (x, landing_y)
                    a_center = (a.x1 + a.x2) / 2
                    cost = abs(x - a_center) + drop + 20
                    pair = (source, target)
                    old = options.get(pair)
                    if old is None or cost < old[2]:
                        options[pair] = (source, target, cost, start, landing)

        # The exported geometry does not encode collision rules around every ledge.
        # Treat the lowest floor as a valid destination from every upper walk
        # component, even if a straight vertical ray intersects other footholds.
        # This is deliberately an inferred preview edge, not a guaranteed path.
        inferred_pairs: set[tuple[str, str]] = set()
        floor_y = max(max(item.y1, item.y2) for item in self.footholds.values())
        floor_keys = [key for key, item in self.footholds.items()
                      if abs(item.y1 - floor_y) <= 2 and abs(item.y2 - floor_y) <= 2]
        floor_components = {component[key] for key in floor_keys}
        if floor_keys:
            base_component = min(floor_components)
            component_ids = set(component.values())
            for source_component in component_ids - {base_component}:
                best = None
                for source in keys:
                    if component[source] != source_component:
                        continue
                    item = self.footholds[source]
                    for sx, sy in ((item.x1, item.y1), (item.x2, item.y2)):
                        for target in floor_keys:
                            floor = self.footholds[target]
                            tx = max(min(sx, max(floor.x1, floor.x2)),
                                     min(floor.x1, floor.x2))
                            ty = self._y_at_x(floor, tx)
                            drop = ty - sy
                            if drop < 24:
                                continue
                            cost = abs(tx - sx) + drop + 80
                            candidate = (cost, source, target, (sx, sy), (tx, ty))
                            if best is None or cost < best[0]:
                                best = candidate
                if best is not None:
                    cost, source, target, start, landing = best
                    pair = (source, target)
                    if pair not in options:
                        inferred_pairs.add(pair)
                    options.setdefault(pair, (source, target, cost, start, landing))
        for source, target, cost, start, landing in options.values():
            geometry = [self._world_to_image(*start), self._world_to_image(*landing)]
            self._connect(source, target, "drop", cost,
                          bidirectional=False, geometry=geometry)
            if (source, target) in inferred_pairs:
                self.preview_only_edges.add((source, target, "drop"))

    def _add_jump_candidates(self) -> None:
        """Add conservative, labeled visual-only transitions between nearby ledges."""
        component = self._walk_components()
        # Use endpoints to avoid suggesting jumps between distant parts of one ledge.
        options: dict[tuple[int, int], tuple[str, str, float, str,
                                             tuple[float, float], tuple[float, float]]] = {}
        keys = list(self.footholds)
        for a in keys:
            fa = self.footholds[a]
            endpoints_a = ((fa.x1, fa.y1), (fa.x2, fa.y2))
            for b in keys:
                if component[a] == component[b]:
                    continue
                fb = self.footholds[b]
                endpoints_b = ((fb.x1, fb.y1), (fb.x2, fb.y2))
                for ax, ay in endpoints_a:
                    for bx, by in endpoints_b:
                        dx, dy = bx - ax, by - ay
                        if abs(dx) > 135 or dy < -90 or dy > 130:
                            continue
                        pair = (component[a], component[b])
                        cost = math.hypot(dx, dy) + 100
                        old = options.get(pair)
                        if old is None or cost < old[2]:
                            options[pair] = (a, b, cost,
                                             "jump_right" if dx >= 0 else "jump_left",
                                             (ax, ay), (bx, by))
        for a, b, cost, action, source, target in options.values():
            geometry = [self._world_to_image(*source), self._world_to_image(*target)]
            self._connect(a, b, action, cost, bidirectional=False, geometry=geometry)
            self.preview_only_edges.add((a, b, action))

    def plan(self, start_xy: tuple[float, float], goal_xy: tuple[float, float],
             allowed_actions: set[str] | None = None,
             include_preview_only: bool = True
             ) -> tuple[list[tuple[str, str]], tuple[int, int], tuple[int, int], float, float]:
        start, start_point, start_error = self.nearest_foothold(*start_xy)
        goal, goal_point, goal_error = self.nearest_foothold(*goal_xy)
        queue = [(0.0, start)]
        cost = {start: 0.0}
        previous: dict[str, tuple[str, str]] = {}
        while queue:
            score, current = heapq.heappop(queue)
            if score != cost[current]:
                continue
            if current == goal:
                break
            for nxt, action, edge_cost in self.edges[current]:
                if allowed_actions is not None and action not in allowed_actions:
                    continue
                if not include_preview_only and (current, nxt, action) in self.preview_only_edges:
                    continue
                new_cost = score + edge_cost
                if new_cost < cost.get(nxt, float("inf")):
                    cost[nxt] = new_cost
                    previous[nxt] = (current, action)
                    heapq.heappush(queue, (new_cost, nxt))
        if goal not in cost:
            return [], start_point, goal_point, start_error, goal_error
        path = _reconstruct_path(previous, start, goal)
        return path, start_point, goal_point, start_error, goal_error

    def path_draw_data(self, path: list[tuple[str, str]],
                       start_point: tuple[int, int], goal_point: tuple[int, int]) -> dict:
        """Return platform surface strokes and explicit climb/jump transitions."""
        surfaces = []
        transitions = []
        for key, _action in path:
            item = self.footholds[key]
            surfaces.append((item.image_x1, item.image_y1, item.image_x2, item.image_y2))
        for index in range(1, len(path)):
            source = path[index - 1][0]
            target, action = path[index]
            if action == "walk":
                continue
            geometry = self.edge_geometry.get((source, target, action))
            if geometry:
                transitions.append({"action": action, "points": geometry})
        return {"surfaces": surfaces, "transitions": transitions,
                "start": start_point, "goal": goal_point}

    def next_action_text(self, path: list[tuple[str, str]]) -> str:
        if len(path) < 2:
            return "角色已在目标平台"
        source = path[0][0]
        target, action = path[1]
        if action == "walk":
            return "沿当前平台步行"
        if action == "climb":
            rope = self.edge_labels.get((source, target, action), "未知绳索")
            return f"沿{rope}攀爬"
        if action == "drop":
            floor_y = max(max(item.y1, item.y2) for item in self.footholds.values())
            if abs(self.footholds[target].y1 - floor_y) <= 2 and abs(self.footholds[target].y2 - floor_y) <= 2:
                return "按住“下 + 跳跃”下落到底层（地图推测）"
            return "按住“下 + 跳跃”落到下层平台"
        if action == "jump_left":
            return "推测向左跳跃"
        if action == "jump_right":
            return "推测向右跳跃"
        return action

    def _clear_execution_edge(self) -> None:
        self._execution_edge = None
        self._execution_stage = None
        self._execution_edge_started_at = None
        self._jump_start_y = None
        self._jump_toward_direction = None
        self._rope_settle_since = None
        self._climb_start_pos = None
        self._climb_best_y = None
        self._climb_last_progress_at = None

    def reset_execution(self) -> None:
        """Discard route execution state after a pause, mode change, or error."""
        self._execution_goal = None
        self.rope_mount_attempts = 0
        self._mount_attempt_edge = None
        self._failed_climb_edge = None
        self._clear_execution_edge()

    def next_control_keys(self, start_xy: tuple[float, float],
                          goal_xy: tuple[float, float],
                          jump_key: str = "alt",
                          allowed_actions: set[str] | None = None,
                          allow_preview_only: bool = False,
                          player_screen_xy: tuple[float, float] | None = None,
                          screen_to_image=None,
                          now: float | None = None) -> tuple[set[str], str]:
        """Return one frame of input while preserving action-edge state across frames."""
        now = time.monotonic() if now is None else now
        goal = (float(goal_xy[0]), float(goal_xy[1]))
        if self._execution_goal != goal:
            self.reset_execution()
            self._execution_goal = goal

        # Minimap observations are quantized and may sit away from the actual
        # foothold Y. Snap only Y when clearly on a platform, per the topology
        # rule; preserve X and raw coordinates while jumping or on a rope.
        if self._execution_stage not in {"climb up", "climb down", "jump toward rope"}:
            _key, projected, distance = self.nearest_foothold(*start_xy)
            if distance <= self.foothold_y_snap_tolerance:
                start_xy = (float(start_xy[0]), float(projected[1]))

        # Once a rope has actually been grabbed, keep the same climbing edge until
        # its landing endpoint is reached. Minimap projection alone is not a
        # completion signal because the player can be closer to the destination
        # platform while still suspended on the rope.
        if self._execution_stage in {"climb up", "climb down"}:
            edge = self._execution_edge or ("", "", "")
            geometry = self.edge_geometry.get(edge, [])
            if geometry:
                # Climb edges are bidirectional and share one geometry list
                # ordered upper-end → lower-end; the landing endpoint is the
                # end nearest the TARGET foothold, not always geometry[-1].
                endpoint = geometry[-1]
                target = self.footholds.get(edge[1])
                if target is not None:
                    tx = (target.image_x1 + target.image_x2) / 2
                    ty = (target.image_y1 + target.image_y2) / 2
                    if (math.hypot(geometry[0][0] - tx, geometry[0][1] - ty)
                            <= math.hypot(geometry[-1][0] - tx,
                                          geometry[-1][1] - ty)):
                        endpoint = geometry[0]
                # Completion is judged on the VERTICAL level only. The endpoint
                # is the platform midpoint, which can sit far horizontally from
                # the rope (rope at a platform edge), so a Euclidean distance
                # check never fires there; the character's y is reliable even
                # with the projection noise.
                dy = start_xy[1] - endpoint[1]
                if self._execution_stage == "climb up":
                    arrived = dy <= self.climb_endpoint_tolerance
                    if not arrived:
                        # Frame sampling can skip past a small tolerance while
                        # the character keeps moving: treat clearly passing the
                        # landing level as arrival as well.
                        arrived = dy < -self.climb_overshoot_tolerance
                else:
                    # Descent completes once the rope's lower end (within
                    # tolerance ABOVE the landing level) is reached; hanging
                    # at the rope end stops there, so "below the level" would
                    # never happen without a dismount.
                    arrived = dy >= -self.climb_endpoint_tolerance
                    if not arrived:
                        arrived = dy > self.climb_overshoot_tolerance
                started_at = self._execution_edge_started_at
                timed_out = (started_at is not None
                             and now - started_at > self.climb_edge_timeout)
                grab_stalled = False
                if (self._execution_stage in {"climb up", "climb down"}
                        and self._climb_start_pos is not None):
                    # Minimap/panorama X can jitter while stationary. Count
                    # only vertical movement in the expected direction so X
                    # noise cannot disguise a missed grab or stalled descent.
                    if self._climb_best_y is None:
                        self._climb_best_y = self._climb_start_pos[1]
                    moved_in_expected_direction = (
                        start_xy[1] <= self._climb_best_y - self.climb_progress_step
                        if self._execution_stage == "climb up"
                        else start_xy[1] >= self._climb_best_y + self.climb_progress_step
                    )
                    if moved_in_expected_direction:
                        self._climb_best_y = start_xy[1]
                        self._climb_last_progress_at = now
                    last_progress = (self._climb_last_progress_at
                                     if self._climb_last_progress_at is not None
                                     else started_at)
                    no_progress = (now - last_progress
                                   if last_progress is not None else 0.0)
                    stall_limit = (self.grab_stall_timeout
                                   if self._execution_stage == "climb up"
                                   else self.climb_no_progress_timeout)
                    grab_stalled = (started_at is not None
                                    and now - started_at > stall_limit
                                    and no_progress > stall_limit)
                    self.last_climb_debug = {
                        "stage": self._execution_stage,
                        "x": round(start_xy[0], 1),
                        "y": round(start_xy[1], 1),
                        "climb_start_y": round(self._climb_start_pos[1], 1),
                        "best_y": (round(self._climb_best_y, 1)
                                   if self._climb_best_y is not None else None),
                        "vertical_progress": round(
                            (self._climb_start_pos[1] - start_xy[1])
                            if self._execution_stage == "climb up"
                            else (start_xy[1] - self._climb_start_pos[1]), 1),
                        "no_vertical_progress_s": round(no_progress, 2),
                        "climb_stalled": grab_stalled,
                        "endpoint_reached": arrived,
                        "edge_timed_out": timed_out,
                    }
                if not arrived and not timed_out and not grab_stalled:
                    hold_key = "up" if self._execution_stage == "climb up" else "down"
                    return {hold_key}, self._execution_stage
                stage = self._execution_stage
                climb_failed = grab_stalled or timed_out
                self._clear_execution_edge()
                if climb_failed and stage == "climb up":
                    self.rope_mount_attempts += 1
                    if self.rope_mount_attempts >= self.max_rope_mount_attempts:
                        self._failed_climb_edge = edge
                        return set(), "rope mount failed"
                    return set(), "grab missed, re-approach"
                if climb_failed:
                    self._failed_climb_edge = edge
                    return set(), "climb down stalled"
                if stage == "climb up" and arrived:
                    self.rope_mount_attempts = 0
                if stage == "climb down":
                    # While descending, the character hangs on the rope and
                    # clips through platforms; jump once to land on the target
                    # platform instead of holding "down" toward the rope end.
                    return {jump_key}, "dismount rope"
            else:
                self._clear_execution_edge()

        # Commit to a selected rope edge while approaching it. A quantized
        # minimap X step can otherwise switch to an adjacent walk segment and
        # make the character oscillate around the rope entrance.
        active_edge = self._execution_edge
        preclimb_stages = {"approach rope", "align to rope", "settling at rope",
                           "waiting at rope", "waiting jump cooldown",
                           # Keep the selected climb edge through the jump arc.
                           # Replanning midair can switch to a neighboring walk
                           # edge and clear _jump_start_y before grab detection.
                           "jump toward rope"}
        keep_climb_edge = False
        if (active_edge and active_edge[2] == "climb"
                and self._execution_stage in preclimb_stages):
            # A jump arc is one committed action: do not let vertical arc
            # displacement exceed the approach radius and trigger a new path
            # search before grab detection has finished.
            if self._execution_stage == "jump toward rope":
                keep_climb_edge = True
            else:
                active_geometry = self.edge_geometry.get(active_edge, [])
                if len(active_geometry) >= 3:
                    keep_climb_edge = (
                        math.hypot(start_xy[0] - active_geometry[1][0],
                                   start_xy[1] - active_geometry[1][1])
                        <= self.rope_approach_commit_radius
                    )
        if keep_climb_edge:
            path = [(active_edge[0], "start"), (active_edge[1], "climb")]
            start_error = goal_error = 0.0
        else:
            path, start_point, goal_point, start_error, goal_error = self.plan(
                start_xy, goal_xy, allowed_actions=allowed_actions,
                include_preview_only=allow_preview_only,
            )
        if not path or start_error > 75 or goal_error > 65 or len(path) < 2:
            self.last_route_debug = {
                "reason": ("path empty" if not path else
                           "start too far" if start_error > 75 else
                           "goal too far" if goal_error > 65 else "path too short"),
                "start_projection": start_point,
                "goal_projection": goal_point,
                "start_error": round(float(start_error), 1),
                "goal_error": round(float(goal_error), 1),
                "allowed": ",".join(sorted(allowed_actions)) if allowed_actions else "all",
                "preview_edges": int(allow_preview_only),
            }
            self._clear_execution_edge()
            return set(), "no route step"

        self.last_route_debug = {"reason": "ok", "start_error": round(float(start_error), 1),
                                 "goal_error": round(float(goal_error), 1)}

        source_key = path[0][0]
        target_key, action = path[1]
        edge = (source_key, target_key, action)
        if edge == self._failed_climb_edge:
            return set(), "climb edge failed"
        if edge != self._execution_edge:
            if edge != self._mount_attempt_edge:
                # Retry budget is per edge, not per entry: a failed mount
                # re-enters the same edge and must keep its attempt count.
                self.rope_mount_attempts = 0
                self._mount_attempt_edge = edge
            self._execution_edge = edge
            self._execution_stage = "new"
            self._execution_edge_started_at = now

        source, target = self.footholds[source_key], self.footholds[target_key]
        source_x = (source.image_x1 + source.image_x2) / 2
        source_y = (source.image_y1 + source.image_y2) / 2
        target_x = (target.image_x1 + target.image_x2) / 2
        target_y = (target.image_y1 + target.image_y2) / 2
        if action == "walk":
            delta = target_x - start_xy[0]
            if abs(delta) < 0.5:
                delta = target_x - source_x
            if abs(delta) < 0.5:
                return set(), "walk: aligned"
            self._execution_stage = "walking"
            return ({"right"} if delta > 0 else {"left"}), "walk"
        if action == "climb":
            geometry = self.edge_geometry.get(edge, [])
            if len(geometry) >= 3:
                # Per-direction geometry is ordered source → target:
                # [source_point, near rope end, far rope end, target_point].
                rope_near_x, rope_near_y = geometry[1]
            else:
                rope_near_x = (source_x + target_x) / 2
                rope_near_y = source_y
            delta_to_rope = rope_near_x - start_xy[0]
            screen_delta = self._screen_delta_to_point(
                (rope_near_x, rope_near_y), player_screen_xy, screen_to_image
            )
            if target_y < source_y:
                return self._climb_up_controls(
                    start_xy, delta_to_rope, rope_near_x, rope_near_y,
                    source, jump_key, now,
                    screen_dx=(screen_delta[0] if screen_delta else None))
            return self._climb_down_controls(
                start_xy, delta_to_rope, rope_near_x, rope_near_y, source, now,
                screen_delta=screen_delta)

        if action == "drop":
            if self._execution_stage != "drop tapped":
                self._execution_stage = "drop tapped"
                return {"down", jump_key}, "drop"
            # The tap is done: hands off so the character falls through the
            # platform. Holding "down" past the tap leaves the character
            # lying prone the moment it lands on the lower platform.
            if now - (self._execution_edge_started_at or now) > self.drop_edge_timeout:
                self._clear_execution_edge()
                return set(), "drop timeout"
            return set(), "dropping"
        if action in ("jump_left", "jump_right"):
            desired = ({"left", jump_key} if action == "jump_left"
                       else {"right", jump_key})
            if self._execution_stage != "jump tapped":
                self._execution_stage = "jump tapped"
                return desired, action
            if now - (self._execution_edge_started_at or now) > self.drop_edge_timeout:
                self._clear_execution_edge()
                return set(), "jump timeout"
            # Tap the jump exactly once; afterwards steer without the jump
            # key so a held key cannot re-fire the jump on landing.
            return desired - {jump_key}, action
        self._clear_execution_edge()
        return set(), action

    @staticmethod
    def _screen_delta_to_point(image_point: tuple[float, float],
                               player_screen_xy: tuple[float, float] | None,
                               screen_to_image
                               ) -> tuple[float, float] | None:
        """Invert the current screen-to-panorama registration for local alignment."""
        if player_screen_xy is None or screen_to_image is None:
            return None
        a, b, c = (float(v) for v in screen_to_image[0])
        d, e, f = (float(v) for v in screen_to_image[1])
        determinant = a * e - b * d
        if abs(determinant) < 1e-8:
            return None
        dx, dy = image_point[0] - c, image_point[1] - f
        rope_screen_x = (e * dx - b * dy) / determinant
        rope_screen_y = (-d * dx + a * dy) / determinant
        return (rope_screen_x - player_screen_xy[0],
                rope_screen_y - player_screen_xy[1])

    def _enter_climb_stage(self, stage: str, start_xy: tuple[float, float],
                           now: float) -> None:
        self._execution_stage = stage
        self._execution_edge_started_at = now
        self._climb_start_pos = start_xy
        self._climb_best_y = start_xy[1]
        self._climb_last_progress_at = now

    def _rope_align_keys(self, direction: str, now: float) -> set[str]:
        """Emit a brief horizontal correction, then allow a fresh observation."""
        if (direction == self._rope_align_pulse_direction
                and now < self._rope_align_pulse_until):
            return {direction}
        if now < self._rope_align_next_pulse_at:
            return set()
        self._rope_align_pulse_direction = direction
        self._rope_align_pulse_until = now + self.rope_align_pulse_sec
        self._rope_align_next_pulse_at = now + self.rope_align_period_sec
        return {direction}

    def _climb_up_controls(self, start_xy: tuple[float, float],
                           delta_to_rope: float, rope_x: float,
                           rope_near_y: float, source: "Foothold",
                           jump_key: str, now: float,
                           screen_dx: float | None = None) -> tuple[set[str], str]:
        """Committed rope-mount sequence, modeled on the reference bots'
        battle-tested recipe (护肝宝 rope_jump steps + the open-source
        MapleStoryAutoLevelUp ladder logic):

          1. walk to 22 px before the rope, clamped to the platform, preserving
             horizontal momentum into the jump;
          2. TAP the jump key exactly once — a held jump re-fires on landing
             and turns the mount into a bouncing horizontal drift;
          3. hold direction+up through the whole arc: the game grabs the rope
             when the jump parabola crosses the rope column while "up" is
             held, so the grab needs no precise landing point;
          4. if the arc ends without a grab, cool down (~1 s, reference
             default) and retry, bounded per edge.
        """
        hanging = (start_xy[1] - rope_near_y) > 50
        control_dx = screen_dx if screen_dx is not None else delta_to_rope
        near_rope = abs(control_dx) <= self.rope_align_tolerance
        direction = ("right" if control_dx > 0 else "left") if abs(control_dx) > 2 else None
        grabbed = (self._execution_stage == "jump toward rope"
                   and self._jump_start_y is not None
                   and self._jump_start_y - start_xy[1] >= self.rope_grab_min_rise
                   and abs(screen_dx if screen_dx is not None
                           else start_xy[0] - rope_x) <= self.rope_grab_x_tolerance)
        self.last_climb_debug = {
            "stage": self._execution_stage,
            "x": round(start_xy[0], 1), "y": round(start_xy[1], 1),
            "rope_x": round(rope_x, 1),
            "dx_to_rope": round(delta_to_rope, 1),
            "screen_dx_to_rope": (round(screen_dx, 1)
                                  if screen_dx is not None else None),
            "near_rope": near_rope, "hanging": hanging,
            "attempts": self.rope_mount_attempts,
            "jump_age": round(now - self._jump_tap_at, 2),
            "rise": (round(self._jump_start_y - start_xy[1], 1)
                     if self._jump_start_y is not None else None),
            "x_off": round(start_xy[0] - rope_x, 1),
            "grabbed": grabbed,
        }

        if self._execution_stage == "jump toward rope":
            # The jump key was tapped once and is already released; keep
            # steering toward the rope with "up" held so the parabola grabs
            # on crossing. A grab shows as a real rise while staying on the
            # rope column; landing and walking away breaks the x check.
            grabbed = (self._jump_start_y is not None
                       and self._jump_start_y - start_xy[1] >= self.rope_grab_min_rise
                       and abs(screen_dx if screen_dx is not None
                               else start_xy[0] - rope_x) <= self.rope_grab_x_tolerance)
            if grabbed:
                self._enter_climb_stage("climb up", start_xy, now)
                return {"up"}, "grab rope"
            if now - self._jump_tap_at <= self.rope_arc_hold:
                keys = {"up"}
                # Keep steering toward the rope while outside its alignment
                # corridor, but release horizontal input once aligned. Holding
                # left/right through the whole arc can carry the character
                # past the rope and detach immediately after a brief grab.
                if abs(control_dx) > self.rope_align_tolerance:
                    keys.add("right" if control_dx > 0 else "left")
                return keys, "jump toward rope"
            # Arc over without a grab: cool down, re-approach, retry.
            self.rope_mount_attempts += 1
            failed_edge = self._execution_edge
            self._clear_execution_edge()
            if self.rope_mount_attempts >= self.max_rope_mount_attempts:
                self._failed_climb_edge = failed_edge
                return set(), "rope mount failed"
            return set(), "grab missed, re-approach"

        if not near_rope:
            # Walk toward the rope but never past the source platform edge:
            # overshoot drops the character off the platform instead.
            walk_target = rope_x
            lo, hi = source.image_x1 + 8.0, source.image_x2 - 8.0
            if lo < hi:
                walk_target = min(max(walk_target, lo), hi)
            walk_delta = (screen_dx if screen_dx is not None
                          and abs(walk_target - rope_x) < 1.0
                          else walk_target - start_xy[0])
            if abs(walk_delta) > 6:
                self._execution_stage = "approach rope"
                return ({"right"} if walk_delta > 0 else {"left"}), "approach rope"
            # Standing at the platform edge under a hanging rope: jump toward
            # it once the jump cooldown allows.

        if now - self._jump_tap_at < self.rope_jump_cooldown:
            self._execution_stage = "waiting jump cooldown"
            return set(), "jump cooldown"
        self._execution_stage = "jump toward rope"
        self._jump_tap_at = now
        self._jump_start_y = start_xy[1]
        self._jump_toward_direction = direction
        self.last_climb_debug.update({
            "stage": "jump toward rope", "jump_age": 0.0,
            "rise": 0.0, "attempts": self.rope_mount_attempts,
        })
        keys = {jump_key, "up"}
        if direction:
            keys.add(direction)
        return keys, "jump toward rope"

    def _climb_down_controls(self, start_xy: tuple[float, float],
                             delta_to_rope: float, rope_top_x: float,
                             rope_top_y: float, source: "Foothold",
                             now: float,
                             screen_delta: tuple[float, float] | None = None
                             ) -> tuple[set[str], str]:
        """Climb-down entry with an entrance guard.

        The projection can snap to the upper platform while the character has
        already fallen below it; pressing "down" in that state just leaves the
        character lying prone on the ground. Only start the descent when
        actually at the rope's upper entrance.
        """
        control_dx = screen_delta[0] if screen_delta is not None else delta_to_rope
        control_dy = (screen_delta[1] if screen_delta is not None
                      else start_xy[1] - rope_top_y)
        near_top = math.hypot(control_dx, control_dy) <= self.rope_top_tolerance
        self.last_climb_debug = {
            "stage": self._execution_stage,
            "x": round(start_xy[0], 1), "y": round(start_xy[1], 1),
            "rope_x": round(rope_top_x, 1),
            "dx_to_rope": round(delta_to_rope, 1),
            "screen_dx_to_rope": (round(control_dx, 1)
                                  if screen_delta is not None else None),
            "screen_dy_to_rope": (round(control_dy, 1)
                                  if screen_delta is not None else None),
            "near_rope": near_top,
        }
        if not near_top:
            if abs(control_dx) > self.rope_align_deadband:
                # Walk toward the rope, clamped to the current platform.
                direction = "right" if control_dx > 0 else "left"
                walk_target = rope_top_x
                lo, hi = source.image_x1 + 8.0, source.image_x2 - 8.0
                if lo < hi:
                    walk_target = min(max(walk_target, lo), hi)
                walk_delta = (control_dx if screen_delta is not None
                              and abs(walk_target - rope_top_x) < 1.0
                              else walk_target - start_xy[0])
                if abs(walk_delta) > 6:
                    self._execution_stage = "align to rope"
                    direction = "right" if walk_delta > 0 else "left"
                    return self._rope_align_keys(direction, now), "align to rope"
            self._execution_stage = "waiting at rope"
            return set(), "not at rope entrance"
        if abs(control_dx) > self.rope_align_deadband:
            self._execution_stage = "align to rope"
            direction = "right" if control_dx > 0 else "left"
            return self._rope_align_keys(direction, now), "align to rope"
        if self._execution_stage != "settling at rope":
            self._execution_stage = "settling at rope"
            self._rope_settle_since = now
            return set(), "settle at rope"
        if (self._rope_settle_since is not None
                and now - self._rope_settle_since < self.rope_settle_time):
            return set(), "settle at rope"
        self._enter_climb_stage("climb down", start_xy, now)
        return {"down"}, "climb down"
