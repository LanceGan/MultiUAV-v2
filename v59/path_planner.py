"""Risk-aware on-demand grid path planning for V5.9 validation."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np

from .micro_validation import Polyline, first_circle_entry_distance
from .motion import TimedPolyline
from .radio import V59RadioMap


@dataclass(frozen=True)
class MovementAction:
    """One primitive A* movement action and its exact continuous interval."""

    start_m: tuple[float, float]
    stop_m: tuple[float, float]
    length_m: float
    start_time_s: float
    stop_time_s: float
    source_node: tuple[int, int] | None = None
    target_node: tuple[int, int] | None = None


@dataclass(frozen=True)
class PlannedLeg:
    points_m: tuple[tuple[float, float], ...]
    length_m: float
    approximate_outage_s: float
    target: tuple[float, float]
    actions: tuple[MovementAction, ...]
    entry_distance_m: float | None = None


def _build_actions(
    points: list[np.ndarray],
    *,
    speed_m_s: float,
    start_time_s: float,
    node_ids: list[tuple[int, int] | None] | None = None,
) -> tuple[MovementAction, ...]:
    if len(points) < 2:
        return ()
    actions: list[MovementAction] = []
    elapsed = float(start_time_s)
    for index in range(len(points) - 1):
        start = np.asarray(points[index], dtype=float)
        stop = np.asarray(points[index + 1], dtype=float)
        length = float(np.linalg.norm(stop - start))
        if length <= 1e-12:
            continue
        duration = length / speed_m_s
        source_node = None if node_ids is None else node_ids[index]
        target_node = None if node_ids is None else node_ids[index + 1]
        actions.append(
            MovementAction(
                start_m=(float(start[0]), float(start[1])),
                stop_m=(float(stop[0]), float(stop[1])),
                length_m=length,
                start_time_s=elapsed,
                stop_time_s=elapsed + duration,
                source_node=source_node,
                target_node=target_node,
            )
        )
        elapsed += duration
    return tuple(actions)


def _truncate_actions(
    actions: tuple[MovementAction, ...],
    *,
    distance_m: float,
    speed_m_s: float,
) -> tuple[tuple[MovementAction, ...], np.ndarray]:
    if not actions:
        raise ValueError("cannot truncate an empty action sequence")
    target_distance = float(distance_m)
    if target_distance < -1e-9:
        raise ValueError("truncation distance must be nonnegative")
    retained: list[MovementAction] = []
    cumulative = 0.0
    for action in actions:
        if cumulative + action.length_m <= target_distance + 1e-9:
            retained.append(action)
            cumulative += action.length_m
            continue
        remaining = max(0.0, target_distance - cumulative)
        if remaining > 1e-9:
            start = np.asarray(action.start_m, dtype=float)
            stop = np.asarray(action.stop_m, dtype=float)
            fraction = remaining / action.length_m
            entry = start + fraction * (stop - start)
            retained.append(
                MovementAction(
                    start_m=action.start_m,
                    stop_m=(float(entry[0]), float(entry[1])),
                    length_m=remaining,
                    start_time_s=action.start_time_s,
                    stop_time_s=action.start_time_s + remaining / speed_m_s,
                    source_node=action.source_node,
                    target_node=None,
                )
            )
        else:
            entry = np.asarray(
                retained[-1].stop_m if retained else action.start_m,
                dtype=float,
            )
        return tuple(retained), entry
    entry = np.asarray(retained[-1].stop_m, dtype=float)
    return tuple(retained), entry


class RiskAwareGridPlanner:
    """Approximate G2A-risk A* used to obtain initial feasible trajectories."""

    def __init__(
        self,
        radio: V59RadioMap,
        *,
        step_m: float = 10.0,
        speed_m_s: float = 20.0,
        risk_weight_m_per_outage_s: float = 1000.0,
        peak_weight: float = 100.0,
    ):
        self.radio = radio
        self.step_m = float(step_m)
        self.speed_m_s = float(speed_m_s)
        self.risk_weight = float(risk_weight_m_per_outage_s)
        self.peak_weight = float(peak_weight)
        self.nx = int(round((radio.x_m[-1] - radio.x_m[0]) / self.step_m)) + 1
        self.ny = int(round((radio.y_m[-1] - radio.y_m[0]) / self.step_m)) + 1
        grid_x = radio.x_m[0] + np.arange(self.nx) * self.step_m
        grid_y = radio.y_m[0] + np.arange(self.ny) * self.step_m
        grid_xx, grid_yy = np.meshgrid(grid_x, grid_y, indexing="xy")
        grid_points = np.column_stack([grid_xx.ravel(), grid_yy.ravel()])
        self._outage_nodes = radio.g2a_outage_many(grid_points).reshape(
            self.ny, self.nx
        )
        self._edge_cache: dict[tuple[int, int, int, int], tuple[float, float, float]] = {}

    def _coords(self, node: tuple[int, int]) -> np.ndarray:
        return np.asarray(
            [self.radio.x_m[0] + node[0] * self.step_m,
             self.radio.y_m[0] + node[1] * self.step_m],
            dtype=float,
        )

    def _nearest_node(self, point_m) -> tuple[int, int]:
        point = np.asarray(point_m, dtype=float)
        ix = int(round((point[0] - self.radio.x_m[0]) / self.step_m))
        iy = int(round((point[1] - self.radio.y_m[0]) / self.step_m))
        return (
            min(max(ix, 0), self.nx - 1),
            min(max(iy, 0), self.ny - 1),
        )

    def _edge(self, node_a, node_b) -> tuple[float, float, float]:
        key = (node_a[0], node_a[1], node_b[0], node_b[1])
        cached = self._edge_cache.get(key)
        if cached is not None:
            return cached
        point_a = self._coords(node_a)
        point_b = self._coords(node_b)
        length = float(np.linalg.norm(point_b - point_a))
        outage_a = float(self._outage_nodes[node_a[1], node_a[0]])
        outage_b = float(self._outage_nodes[node_b[1], node_b[0]])
        outage_s = length * 0.5 * (outage_a + outage_b) / self.speed_m_s
        seconds = length / self.speed_m_s
        weak_penalty = max(outage_a, outage_b, 0.0)
        weak_penalty = max(0.0, weak_penalty - 0.5) * seconds
        self._edge_cache[key] = (length, outage_s, weak_penalty)
        return length, outage_s, weak_penalty

    def plan_leg(
        self,
        start_m,
        target_m,
        *,
        target_radius_m: float,
        exact_target: bool,
        reserved_trajectories: tuple[TimedPolyline, ...] = (),
        start_time_s: float = 0.0,
        safety_distance_m: float = 10.0,
        initial_exemption_s: float = 3.0,
        collision_margin_m: float = 3.0,
        time_bucket_s: float = 5.0,
        max_expansions: int = 200_000,
    ) -> PlannedLeg:
        if max_expansions < 1:
            raise ValueError("max_expansions must be positive")
        start_actual = np.asarray(start_m, dtype=float)
        start = self._nearest_node(start_actual)
        target = np.asarray(target_m, dtype=float)
        if exact_target:
            goal_node = self._nearest_node(target)
            if np.linalg.norm(self._coords(goal_node) - target) > 1e-6:
                raise ValueError("exact target is not on the planning grid")
        else:
            goal_node = None

        def distance_to_goal(node) -> float:
            point = self._coords(node)
            if exact_target:
                return float(np.linalg.norm(point - target))
            return max(0.0, float(np.linalg.norm(point - target)) - target_radius_m)

        def collision_free_edge(point_a, point_b, time_a, time_b) -> bool:
            if not reserved_trajectories or time_b <= initial_exemption_s:
                return True
            fractions = {0.0, 0.25, 0.5, 0.75, 1.0}
            threshold_fraction = (
                (initial_exemption_s - time_a) / (time_b - time_a)
                if time_a < initial_exemption_s < time_b
                else None
            )
            if threshold_fraction is not None and 0.0 < threshold_fraction < 1.0:
                fractions.add(threshold_fraction)
            for fraction in sorted(fractions):
                time_s = time_a + fraction * (time_b - time_a)
                if time_s < initial_exemption_s - 1e-9:
                    continue
                point = point_a + fraction * (point_b - point_a)
                for trajectory in reserved_trajectories:
                    if (
                        trajectory.start_time_s - 1e-9
                        <= time_s
                        <= trajectory.end_time_s + 1e-9
                    ):
                        other = trajectory.point_at_time(
                            min(max(time_s, trajectory.start_time_s), trajectory.end_time_s)
                        )
                        if (
                            np.linalg.norm(point - other)
                            < safety_distance_m + collision_margin_m
                        ):
                            return False
            return True

        start_state = (start, 0)
        frontier = [(distance_to_goal(start), 0.0, 0.0, start, start_state, 0)]
        cost_so_far = {start_state: 0.0}
        predecessor: dict[
            tuple[tuple[int, int], int],
            tuple[tuple[int, int], int] | None,
        ] = {start_state: None}
        distance_so_far = {start_state: 0.0}
        serial = 0
        directions = [
            (-1, -1), (0, -1), (1, -1),
            (-1, 0), (1, 0),
            (-1, 1), (0, 1), (1, 1),
        ]
        found = None
        expansions = 0
        while frontier:
            expansions += 1
            if expansions > max_expansions:
                raise RuntimeError(
                    "risk-aware path search exceeded expansion budget"
                )
            (
                _,
                current_cost,
                current_distance,
                current,
                current_state,
                _,
            ) = heapq.heappop(frontier)
            if current_cost > cost_so_far.get(current_state, math.inf) + 1e-12:
                continue
            current_point = self._coords(current)
            if exact_target:
                if current == goal_node:
                    found = current_state
                    break
            elif np.linalg.norm(current_point - target) <= target_radius_m + 1e-9:
                found = current_state
                break

            for dx, dy in directions:
                neighbor = (current[0] + dx, current[1] + dy)
                if not (0 <= neighbor[0] < self.nx and 0 <= neighbor[1] < self.ny):
                    continue
                length, outage_s, weak_penalty = self._edge(current, neighbor)
                edge_cost = (
                    length
                    + self.risk_weight * outage_s
                    + self.peak_weight * weak_penalty
                )
                new_cost = current_cost + edge_cost
                new_distance = current_distance + length
                time_a = start_time_s + current_distance / self.speed_m_s
                time_b = start_time_s + new_distance / self.speed_m_s
                if not collision_free_edge(
                    current_point,
                    self._coords(neighbor),
                    time_a,
                    time_b,
                ):
                    continue
                time_bucket = (
                    int(math.floor(time_b / time_bucket_s))
                    if reserved_trajectories
                    else 0
                )
                neighbor_state = (neighbor, time_bucket)
                if new_cost + 1e-12 >= cost_so_far.get(neighbor_state, math.inf):
                    continue
                cost_so_far[neighbor_state] = new_cost
                distance_so_far[neighbor_state] = new_distance
                predecessor[neighbor_state] = current_state
                serial += 1
                heapq.heappush(
                    frontier,
                    (
                        new_cost + distance_to_goal(neighbor),
                        new_cost,
                        new_distance,
                        neighbor,
                        neighbor_state,
                        serial,
                    ),
                )

        if found is None:
            raise RuntimeError("risk-aware path search exhausted the grid")
        nodes = []
        cursor = found
        while cursor is not None:
            nodes.append(cursor[0])
            cursor = predecessor[cursor]
        nodes.reverse()
        start_node_point = self._coords(start)
        raw_points: list[np.ndarray] = []
        node_ids: list[tuple[int, int] | None] = []
        if np.linalg.norm(start_node_point - start_actual) > 1e-9:
            raw_points.extend([start_actual, start_node_point])
            node_ids.extend([None, start])
        else:
            raw_points.append(start_actual)
            node_ids.append(start)
        for node in nodes[1:]:
            raw_points.append(self._coords(node))
            node_ids.append(node)
        actions = _build_actions(
            raw_points,
            speed_m_s=self.speed_m_s,
            start_time_s=start_time_s,
            node_ids=node_ids,
        )
        if not actions:
            entry_distance = 0.0
            points = [tuple(float(value) for value in start_actual)]
        else:
            full_polyline = Polyline.from_vertices(np.asarray(raw_points, dtype=float))
            if exact_target:
                entry_distance = full_polyline.total_length_m
            else:
                entry_distance = first_circle_entry_distance(
                    full_polyline,
                    target,
                    target_radius_m,
                )
                if entry_distance is None:
                    raise RuntimeError("planned leg never enters the target circle")
            actions, _entry = _truncate_actions(
                actions,
                distance_m=entry_distance,
                speed_m_s=self.speed_m_s,
            )
            points_array = [np.asarray(actions[0].start_m, dtype=float)]
            points_array.extend(
                np.asarray(action.stop_m, dtype=float) for action in actions
            )
            points = [
                (float(point[0]), float(point[1]))
                for point in points_array
            ]
        length = float(sum(action.length_m for action in actions))
        approximate_outage = sum(
            self._edge(nodes[i], nodes[i + 1])[1]
            for i in range(len(nodes) - 1)
        )
        return PlannedLeg(
            points_m=tuple(points),
            length_m=length,
            approximate_outage_s=approximate_outage,
            target=(float(target[0]), float(target[1])),
            actions=actions,
            entry_distance_m=float(entry_distance),
        )


def simplify_polyline(points_m) -> np.ndarray:
    points = np.asarray(points_m, dtype=float)
    if len(points) <= 2:
        return points
    keep = [points[0]]
    previous_direction = None
    for index in range(1, len(points)):
        direction = points[index] - points[index - 1]
        direction = direction / np.linalg.norm(direction)
        if previous_direction is None or not np.allclose(direction, previous_direction):
            if index > 1:
                keep.append(points[index - 1])
            previous_direction = direction
    keep.append(points[-1])
    dedup = [keep[0]]
    for point in keep[1:]:
        if not np.allclose(point, dedup[-1]):
            dedup.append(point)
    return np.asarray(dedup)


def actions_from_polyline(
    points_m,
    *,
    speed_m_s: float,
    start_time_s: float = 0.0,
    max_action_length_m: float = 10.0,
) -> tuple[MovementAction, ...]:
    """Rebuild explicit action boundaries for a repaired or custom geometry."""
    if speed_m_s <= 0 or max_action_length_m <= 0:
        raise ValueError("speed and action length must be positive")
    points = np.asarray(points_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return ()
    dense_points: list[np.ndarray] = [points[0]]
    for start, stop in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(stop - start))
        if length <= 1e-12:
            continue
        subdivisions = max(
            1,
            int(math.ceil(length / max_action_length_m - 1e-12)),
        )
        for index in range(1, subdivisions + 1):
            dense_points.append(start + (stop - start) * index / subdivisions)
    return _build_actions(
        dense_points,
        speed_m_s=speed_m_s,
        start_time_s=start_time_s,
    )


def plan_closed_task_route(
    planner: RiskAwareGridPlanner,
    *,
    depot_xy_m,
    task_xy_m,
    acceptance_radius_m: float,
    task_ids,
    reserved_trajectories: tuple[TimedPolyline, ...] = (),
    safety_distance_m: float = 10.0,
    initial_exemption_s: float = 3.0,
    collision_margin_m: float = 3.0,
    time_bucket_s: float = 5.0,
    max_expansions_per_leg: int = 200_000,
) -> dict:
    depot = np.asarray(depot_xy_m, dtype=float)
    current = depot
    all_actions: list[MovementAction] = []
    legs: list[dict] = []
    collection_distances_m: list[float] = []
    cumulative_length_m = 0.0
    for task_id in task_ids:
        target = np.asarray(task_xy_m[int(task_id)], dtype=float)
        leg = planner.plan_leg(
            current,
            target,
            target_radius_m=acceptance_radius_m,
            exact_target=False,
            reserved_trajectories=reserved_trajectories,
            start_time_s=cumulative_length_m / planner.speed_m_s,
            safety_distance_m=safety_distance_m,
            initial_exemption_s=initial_exemption_s,
            collision_margin_m=collision_margin_m,
            time_bucket_s=time_bucket_s,
            max_expansions=max_expansions_per_leg,
        )
        if leg.entry_distance_m is None:
            raise RuntimeError("planned leg never enters the task circle")
        local_entry = float(leg.entry_distance_m)
        collection_distances_m.append(cumulative_length_m + local_entry)
        all_actions.extend(leg.actions)
        cumulative_length_m += leg.length_m
        if leg.actions:
            current = np.asarray(leg.actions[-1].stop_m, dtype=float)
        legs.append(
            {
                "task_id": int(task_id),
                "length_m": leg.length_m,
                "approximate_outage_s": leg.approximate_outage_s,
                "action_count": len(leg.actions),
                "entry_distance_m": local_entry,
                "end_point_m": current.tolist(),
            }
        )
    return_leg = planner.plan_leg(
        current,
        depot,
        target_radius_m=0.0,
        exact_target=True,
        reserved_trajectories=reserved_trajectories,
        start_time_s=cumulative_length_m / planner.speed_m_s,
        safety_distance_m=safety_distance_m,
        initial_exemption_s=initial_exemption_s,
        collision_margin_m=collision_margin_m,
        time_bucket_s=time_bucket_s,
        max_expansions=max_expansions_per_leg,
    )
    if return_leg.actions:
        if (
            np.linalg.norm(
                np.asarray(return_leg.actions[0].start_m, dtype=float) - current
            )
            > 1e-9
        ):
            raise RuntimeError("return leg is not spatially continuous")
        all_actions.extend(return_leg.actions)
        current = np.asarray(return_leg.actions[-1].stop_m, dtype=float)
    if np.linalg.norm(current - depot) > 1e-7:
        raise RuntimeError("return leg does not end at the exact depot")
    if all_actions:
        geometry_points = np.vstack(
            [
                np.asarray(all_actions[0].start_m, dtype=float),
                *[
                    np.asarray(action.stop_m, dtype=float)
                    for action in all_actions
                ],
            ]
        )
    else:
        geometry_points = depot.reshape(1, 2)
    polyline = simplify_polyline(geometry_points)
    return {
        "task_ids": [int(value) for value in task_ids],
        "points_m": polyline,
        "geometry_points_m": geometry_points,
        "actions": tuple(all_actions),
        "collection_distances_m": collection_distances_m,
        "legs": legs
        + [
            {
                "task_id": None,
                "length_m": return_leg.length_m,
                "approximate_outage_s": return_leg.approximate_outage_s,
                "action_count": len(return_leg.actions),
                "entry_distance_m": return_leg.entry_distance_m,
                "end_point_m": depot.tolist(),
            }
        ],
    }
