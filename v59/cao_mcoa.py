"""Cao-style multiple-constraint-outage A* on the frozen G2A map.

This module implements the path-planning core described by Cao et al.:

* eight-neighbour 10 m grid motion;
* state ``(x, y, discretized cumulative outage duration)``;
* cumulative outage is extended only when the edge-average outage
  probability is at least ``kappa_th`` and is reset otherwise;
* A* cost is horizontal distance and the heuristic is Euclidean distance;
* a state is rejected when cumulative outage exceeds ``T_max``.

The implementation is deliberately independent of the service-aware Q
fallback used by the proposed V5.9 planner.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .micro_validation import (
    Polyline,
    first_circle_entry_distance,
    g2a_continuous_risk,
)
from .path_planner import MovementAction, PlannedLeg, actions_from_polyline
from .radio import V59RadioMap


@dataclass(frozen=True)
class CaoMCOAConfig:
    """Algorithm parameters for the Cao MCO-A* core."""

    step_m: float = 10.0
    outage_threshold: float = 0.5
    max_contiguous_outage_s: float = 5.0
    outage_bucket_s: float = 0.5
    max_expansions: int = 500_000
    max_time_s: float = float("inf")
    risk_integration: str = "paper_average"

    def validate(self) -> None:
        if self.step_m <= 0:
            raise ValueError("MCO-A* grid step must be positive")
        if not 0.0 <= self.outage_threshold <= 1.0:
            raise ValueError("MCO-A* outage threshold must be in [0, 1]")
        if self.max_contiguous_outage_s <= 0:
            raise ValueError("MCO-A* outage limit must be positive")
        if self.outage_bucket_s <= 0:
            raise ValueError("MCO-A* outage bucket must be positive")
        if self.max_expansions < 1:
            raise ValueError("MCO-A* expansion limit must be positive")
        if self.max_time_s <= 0:
            raise ValueError("MCO-A* time limit must be positive")
        if self.risk_integration not in {
            "paper_average",
            "v59_continuous",
        }:
            raise ValueError(
                "risk integration must be paper_average or v59_continuous"
            )


@dataclass(frozen=True)
class CaoMCOALeg:
    status: str
    points_m: tuple[tuple[float, float], ...]
    actions: tuple[MovementAction, ...]
    length_m: float
    outage_duration_s: float
    entry_distance_m: float | None
    expansions: int
    cache_hit: bool = False

    @property
    def feasible(self) -> bool:
        return self.status == "OK"

    @property
    def as_planned_leg(self) -> PlannedLeg:
        target = (
            self.points_m[-1]
            if self.points_m
            else (float("nan"), float("nan"))
        )
        return PlannedLeg(
            points_m=self.points_m,
            length_m=self.length_m,
            approximate_outage_s=self.outage_duration_s,
            target=target,
            actions=self.actions,
            entry_distance_m=self.entry_distance_m,
        )


def _truncate_actions(
    actions: tuple[MovementAction, ...],
    *,
    distance_m: float,
    speed_m_s: float,
) -> tuple[tuple[MovementAction, ...], np.ndarray]:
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
    if not retained:
        raise ValueError("cannot truncate an empty action sequence")
    return tuple(retained), np.asarray(retained[-1].stop_m, dtype=float)


class CaoMCOAStarPlanner:
    """Precomputable directed MCO-A* planner for fixed-altitude flight."""

    def __init__(
        self,
        radio: V59RadioMap,
        *,
        speed_m_s: float,
        config: CaoMCOAConfig | None = None,
    ):
        self.radio = radio
        self.speed_m_s = float(speed_m_s)
        self.config = config or CaoMCOAConfig()
        self.config.validate()
        if self.speed_m_s <= 0:
            raise ValueError("UAV speed must be positive")

        self.step_m = float(self.config.step_m)
        self.nx = int(
            round((radio.x_m[-1] - radio.x_m[0]) / self.step_m)
        ) + 1
        self.ny = int(
            round((radio.y_m[-1] - radio.y_m[0]) / self.step_m)
        ) + 1
        grid_x = radio.x_m[0] + np.arange(self.nx) * self.step_m
        grid_y = radio.y_m[0] + np.arange(self.ny) * self.step_m
        grid_xx, grid_yy = np.meshgrid(grid_x, grid_y, indexing="xy")
        grid_points = np.column_stack([grid_xx.ravel(), grid_yy.ravel()])
        self.outage_nodes = radio.g2a_outage_many(grid_points).reshape(
            self.ny, self.nx
        )
        if not np.isfinite(self.outage_nodes).all():
            raise ValueError("MCO-A* outage grid contains nonfinite values")
        self._leg_cache: dict[
            tuple[float, float, float, float, float, bool], CaoMCOALeg
        ] = {}
        self._continuous_edge_profiles: dict[
            tuple[tuple[int, int], tuple[int, int]],
            tuple[float, float, float, bool, bool],
        ] = {}
        self._directions = (
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        )

    def _coords(self, node: tuple[int, int]) -> np.ndarray:
        return np.asarray(
            [
                self.radio.x_m[0] + node[0] * self.step_m,
                self.radio.y_m[0] + node[1] * self.step_m,
            ],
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

    def _outage_after_segment(
        self,
        current_outage_s: float,
        start_m,
        stop_m,
    ) -> float:
        start = np.asarray(start_m, dtype=float)
        stop = np.asarray(stop_m, dtype=float)
        distance = float(np.linalg.norm(stop - start))
        if distance <= 1e-12:
            return float(current_outage_s)
        probabilities = self.radio.g2a_outage_many(
            np.asarray([start, stop], dtype=float)
        )
        average_probability = float(np.mean(probabilities))
        duration = distance / self.speed_m_s
        if average_probability >= self.config.outage_threshold:
            return float(
                current_outage_s + average_probability * duration
            )
        return 0.0

    def _continuous_edge_profile(
        self,
        node_a: tuple[int, int],
        node_b: tuple[int, int],
    ) -> tuple[float, float, float, bool, bool]:
        """Return (final0, max0, first-run sum, reset-before-first, has-gap)."""
        key = (node_a, node_b)
        cached = self._continuous_edge_profiles.get(key)
        if cached is not None:
            return cached
        start = self._coords(node_a)
        stop = self._coords(node_b)
        risk = g2a_continuous_risk(
            self.radio,
            Polyline.from_vertices(np.asarray([start, stop], dtype=float)),
            speed_m_s=self.speed_m_s,
            stable_threshold=self.config.outage_threshold,
            max_expected_outage_s=self.config.max_contiguous_outage_s,
            initial_theta_s=0.0,
        )
        intervals = risk["weak_intervals"]
        reset_before_first = bool(
            not intervals or float(intervals[0]["start_s"]) > 1e-9
        )
        first_gap_index = len(intervals)
        for index, (previous, current) in enumerate(
            zip(intervals[:-1], intervals[1:]),
            start=1,
        ):
            if float(current["start_s"]) > float(previous["stop_s"]) + 1e-9:
                first_gap_index = index
                break
        has_gap = first_gap_index < len(intervals)
        first_run_sum = sum(
            float(interval["expected_outage_s"])
            for interval in intervals[:first_gap_index]
        )
        profile = (
            float(risk["final_theta_s"]),
            float(risk["max_theta_s"]),
            float(first_run_sum),
            reset_before_first,
            has_gap,
        )
        self._continuous_edge_profiles[key] = profile
        return profile

    def _next_outage_for_edge(
        self,
        current_outage_s: float,
        node_a: tuple[int, int],
        node_b: tuple[int, int],
    ) -> tuple[float, float] | None:
        """Return next/final and peak outage, or None if the edge is infeasible."""
        if self.config.risk_integration == "paper_average":
            current_probability = float(
                self.outage_nodes[node_a[1], node_a[0]]
            )
            neighbor_probability = float(
                self.outage_nodes[node_b[1], node_b[0]]
            )
            average_probability = 0.5 * (
                current_probability + neighbor_probability
            )
            distance = float(
                np.linalg.norm(self._coords(node_b) - self._coords(node_a))
            )
            duration = distance / self.speed_m_s
            if average_probability >= self.config.outage_threshold:
                next_outage = (
                    current_outage_s + average_probability * duration
                )
            else:
                next_outage = 0.0
            peak = max(current_outage_s, next_outage)
            if next_outage > self.config.max_contiguous_outage_s + 1e-9:
                return None
            return float(next_outage), float(peak)

        final0, max0, first_run_sum, reset_before_first, has_gap = (
            self._continuous_edge_profile(node_a, node_b)
        )
        if reset_before_first:
            next_outage = final0
            peak = max0
        elif has_gap:
            # The carried outage lasts only until the first weak/no-weak gap.
            next_outage = final0
            peak = max(max0, current_outage_s + first_run_sum)
        else:
            next_outage = current_outage_s + final0
            peak = current_outage_s + final0
        if peak > self.config.max_contiguous_outage_s + 1e-9:
            return None
        return float(next_outage), float(peak)

    def _bucket(self, outage_s: float) -> float:
        return (
            math.floor(
                max(0.0, outage_s) / self.config.outage_bucket_s + 1e-12
            )
            * self.config.outage_bucket_s
        )

    def _cache_key(
        self,
        start_m,
        target_m,
        target_radius_m: float,
        exact_target: bool,
    ) -> tuple[float, float, float, float, float, bool]:
        start = np.asarray(start_m, dtype=float)
        target = np.asarray(target_m, dtype=float)
        return (
            round(float(start[0]), 6),
            round(float(start[1]), 6),
            round(float(target[0]), 6),
            round(float(target[1]), 6),
            round(float(target_radius_m), 6),
            bool(exact_target),
        )

    def _replay_actions_outage(
        self,
        actions: Sequence[MovementAction],
    ) -> float:
        outage = 0.0
        for action in actions:
            probabilities = self.radio.g2a_outage_many(
                np.asarray([action.start_m, action.stop_m], dtype=float)
            )
            average_probability = float(np.mean(probabilities))
            if average_probability >= self.config.outage_threshold:
                outage += (
                    average_probability
                    * action.length_m
                    / self.speed_m_s
                )
            else:
                outage = 0.0
        return float(outage)

    def plan_leg(
        self,
        start_m,
        target_m,
        *,
        target_radius_m: float,
        exact_target: bool,
        start_time_s: float = 0.0,
        max_expansions: int | None = None,
    ) -> CaoMCOALeg:
        """Plan one directed leg with the Cao cumulative-outage A* state."""
        cache_key = self._cache_key(
            start_m,
            target_m,
            target_radius_m,
            exact_target,
        )
        cached = self._leg_cache.get(cache_key)
        if cached is not None:
            return CaoMCOALeg(
                status=cached.status,
                points_m=cached.points_m,
                actions=tuple(
                    MovementAction(
                        start_m=action.start_m,
                        stop_m=action.stop_m,
                        length_m=action.length_m,
                        start_time_s=action.start_time_s + start_time_s,
                        stop_time_s=action.stop_time_s + start_time_s,
                        source_node=action.source_node,
                        target_node=action.target_node,
                    )
                    for action in cached.actions
                ),
                length_m=cached.length_m,
                outage_duration_s=cached.outage_duration_s,
                entry_distance_m=cached.entry_distance_m,
                expansions=cached.expansions,
                cache_hit=True,
            )

        start_actual = np.asarray(start_m, dtype=float)
        target = np.asarray(target_m, dtype=float)
        start_node = self._nearest_node(start_actual)
        start_grid = self._coords(start_node)
        goal_node = self._nearest_node(target)

        initial_outage = self._outage_after_segment(
            0.0, start_actual, start_grid
        )
        if initial_outage > self.config.max_contiguous_outage_s + 1e-9:
            result = self._failure(
                "OUTAGE_LIMIT",
                expansions=0,
                entry_distance_m=None,
            )
            self._leg_cache[cache_key] = result
            return result

        start_distance = float(np.linalg.norm(start_grid - start_actual))

        def heuristic(node: tuple[int, int]) -> float:
            point = self._coords(node)
            if exact_target:
                return float(np.linalg.norm(point - target))
            return max(
                0.0,
                float(np.linalg.norm(point - target)) - target_radius_m,
            )

        start_state = (start_node, self._bucket(initial_outage))
        frontier: list[
            tuple[float, float, float, int, tuple[tuple[int, int], float]]
        ] = []
        serial = 0
        heapq.heappush(
            frontier,
            (
                start_distance + heuristic(start_node),
                start_distance,
                initial_outage,
                serial,
                start_state,
            ),
        )
        best_cost: dict[tuple[tuple[int, int], float], float] = {
            start_state: start_distance
        }
        outage_at: dict[tuple[tuple[int, int], float], float] = {
            start_state: initial_outage
        }
        predecessor: dict[
            tuple[tuple[int, int], float],
            tuple[tuple[int, int], float] | None,
        ] = {start_state: None}
        closed: set[tuple[tuple[int, int], float]] = set()
        found_state = None
        expansions = 0
        expansion_limit = (
            self.config.max_expansions
            if max_expansions is None
            else int(max_expansions)
        )

        while frontier:
            _f, current_distance, current_outage, _serial, current_state = (
                heapq.heappop(frontier)
            )
            if current_state in closed:
                continue
            if current_distance > best_cost.get(current_state, math.inf) + 1e-12:
                continue
            current_node, _bucket_value = current_state
            if current_node == goal_node:
                found_state = current_state
                break
            closed.add(current_state)
            expansions += 1
            if expansions > expansion_limit:
                result = self._failure(
                    "BUDGET_EXHAUSTED",
                    expansions=expansions,
                    entry_distance_m=None,
                )
                self._leg_cache[cache_key] = result
                return result

            for dx, dy in self._directions:
                neighbor = (
                    current_node[0] + dx,
                    current_node[1] + dy,
                )
                if not (
                    0 <= neighbor[0] < self.nx
                    and 0 <= neighbor[1] < self.ny
                ):
                    continue
                current_point = self._coords(current_node)
                neighbor_point = self._coords(neighbor)
                length = float(np.linalg.norm(neighbor_point - current_point))
                transition = self._next_outage_for_edge(
                    current_outage,
                    current_node,
                    neighbor,
                )
                if transition is None:
                    continue
                next_outage, _peak = transition
                next_distance = current_distance + length
                if next_distance > self.speed_m_s * self.config.max_time_s:
                    continue
                next_state = (neighbor, self._bucket(next_outage))
                if next_distance + 1e-12 >= best_cost.get(
                    next_state, math.inf
                ):
                    continue
                best_cost[next_state] = next_distance
                outage_at[next_state] = next_outage
                predecessor[next_state] = current_state
                serial += 1
                heapq.heappush(
                    frontier,
                    (
                        next_distance + heuristic(neighbor),
                        next_distance,
                        next_outage,
                        serial,
                        next_state,
                    ),
                )

        if found_state is None:
            result = self._failure(
                "NO_PATH",
                expansions=expansions,
                entry_distance_m=None,
            )
            self._leg_cache[cache_key] = result
            return result

        node_states: list[tuple[tuple[int, int], float]] = []
        cursor = found_state
        while cursor is not None:
            node_states.append(cursor)
            cursor = predecessor[cursor]
        node_states.reverse()

        raw_points = [start_actual]
        for node, _bucket_value in node_states:
            point = self._coords(node)
            if np.linalg.norm(point - raw_points[-1]) > 1e-9:
                raw_points.append(point)
        if exact_target:
            if np.linalg.norm(target - raw_points[-1]) > 1e-9:
                raw_points.append(target)

        actions = actions_from_polyline(
            np.asarray(raw_points, dtype=float),
            speed_m_s=self.speed_m_s,
            start_time_s=float(start_time_s),
            max_action_length_m=self.step_m * math.sqrt(2.0),
        )
        if not actions:
            result = self._failure(
                "NO_PATH",
                expansions=expansions,
                entry_distance_m=None,
            )
            self._leg_cache[cache_key] = result
            return result

        full_polyline = Polyline.from_vertices(
            np.asarray(raw_points, dtype=float)
        )
        if exact_target:
            entry_distance = full_polyline.total_length_m
        else:
            entry_distance = first_circle_entry_distance(
                full_polyline,
                target,
                target_radius_m,
            )
            if entry_distance is None:
                result = self._failure(
                    "NO_PATH",
                    expansions=expansions,
                    entry_distance_m=None,
                )
                self._leg_cache[cache_key] = result
                return result
            actions, entry_point = _truncate_actions(
                actions,
                distance_m=float(entry_distance),
                speed_m_s=self.speed_m_s,
            )

        if self.config.risk_integration == "v59_continuous":
            final_risk = g2a_continuous_risk(
                self.radio,
                Polyline.from_vertices(
                    np.asarray(
                        [
                            np.asarray(actions[0].start_m, dtype=float),
                            *[
                                np.asarray(action.stop_m, dtype=float)
                                for action in actions
                            ],
                        ],
                        dtype=float,
                    )
                ),
                speed_m_s=self.speed_m_s,
                stable_threshold=self.config.outage_threshold,
                max_expected_outage_s=(
                    self.config.max_contiguous_outage_s
                ),
            )
            final_outage = float(final_risk["final_theta_s"])
            peak_outage = float(final_risk["max_theta_s"])
        else:
            final_outage = self._replay_actions_outage(actions)
            peak_outage = final_outage
        if peak_outage > self.config.max_contiguous_outage_s + 1e-9:
            result = self._failure(
                "OUTAGE_LIMIT",
                expansions=expansions,
                entry_distance_m=None,
            )
            self._leg_cache[cache_key] = result
            return result

        points = tuple(
            (float(action.stop_m[0]), float(action.stop_m[1]))
            for action in actions
        )
        if actions:
            points = (actions[0].start_m, *points)
        canonical_actions = tuple(
            MovementAction(
                start_m=action.start_m,
                stop_m=action.stop_m,
                length_m=action.length_m,
                start_time_s=action.start_time_s - float(start_time_s),
                stop_time_s=action.stop_time_s - float(start_time_s),
                source_node=action.source_node,
                target_node=action.target_node,
            )
            for action in actions
        )
        canonical_points = tuple(
            (float(action.stop_m[0]), float(action.stop_m[1]))
            for action in canonical_actions
        )
        if canonical_actions:
            canonical_points = (
                canonical_actions[0].start_m,
                *canonical_points,
            )
        result = CaoMCOALeg(
            status="OK",
            points_m=canonical_points,
            actions=canonical_actions,
            length_m=float(
                sum(action.length_m for action in canonical_actions)
            ),
            outage_duration_s=float(final_outage),
            entry_distance_m=float(entry_distance),
            expansions=int(expansions),
        )
        self._leg_cache[cache_key] = result
        if abs(float(start_time_s)) > 1e-12:
            return CaoMCOALeg(
                status=result.status,
                points_m=result.points_m,
                actions=tuple(
                    MovementAction(
                        start_m=action.start_m,
                        stop_m=action.stop_m,
                        length_m=action.length_m,
                        start_time_s=action.start_time_s + float(start_time_s),
                        stop_time_s=action.stop_time_s + float(start_time_s),
                        source_node=action.source_node,
                        target_node=action.target_node,
                    )
                    for action in result.actions
                ),
                length_m=result.length_m,
                outage_duration_s=result.outage_duration_s,
                entry_distance_m=result.entry_distance_m,
                expansions=result.expansions,
            )
        return result

    @staticmethod
    def _failure(
        status: str,
        *,
        expansions: int,
        entry_distance_m: float | None,
    ) -> CaoMCOALeg:
        return CaoMCOALeg(
            status=status,
            points_m=(),
            actions=(),
            length_m=math.inf,
            outage_duration_s=math.inf,
            entry_distance_m=entry_distance_m,
            expansions=int(expansions),
        )

    def precompute_all_pairs(
        self,
        *,
        coordinates: Mapping[int, Sequence[float]],
        depot_xy_m: Sequence[float],
        task_ids: Sequence[int],
        target_radius_m: float,
        progress_callback: Callable[[dict], None] | None = None,
    ) -> dict[tuple[int, int], CaoMCOALeg]:
        """Precompute the Cao D/T matrices for depot and all directed pairs."""
        points: dict[int, tuple[float, float]] = {
            0: (float(depot_xy_m[0]), float(depot_xy_m[1]))
        }
        points.update(
            {
                int(task_id): (
                    float(coordinates[int(task_id)][0]),
                    float(coordinates[int(task_id)][1]),
                )
                for task_id in task_ids
            }
        )
        ordered_ids = [0, *[int(task_id) for task_id in task_ids]]
        matrix: dict[tuple[int, int], CaoMCOALeg] = {}
        for source in ordered_ids:
            for target in ordered_ids:
                if source == target:
                    continue
                leg = self.plan_leg(
                    points[source],
                    points[target],
                    target_radius_m=0.0,
                    exact_target=True,
                    start_time_s=0.0,
                )
                matrix[(source, target)] = leg
                if progress_callback is not None:
                    progress_callback(
                        {
                            "event": "mcoa_pair",
                            "source": source,
                            "target": target,
                            "status": leg.status,
                            "length_m": (
                                None
                                if not math.isfinite(leg.length_m)
                                else leg.length_m
                            ),
                            "outage_s": (
                                None
                                if not math.isfinite(leg.outage_duration_s)
                                else leg.outage_duration_s
                            ),
                            "expansions": leg.expansions,
                        }
                    )
        return matrix

    def plan_closed_route(
        self,
        *,
        depot_xy_m: Sequence[float],
        task_xy_m: Mapping[int, Sequence[float]],
        task_ids: Sequence[int],
        acceptance_radius_m: float,
    ) -> dict:
        """Plan one closed multi-task route from C MCO-A* legs."""
        current = np.asarray(depot_xy_m, dtype=float)
        all_actions: list[MovementAction] = []
        collection_distances_m: list[float] = []
        legs: list[dict] = []
        cumulative_length = 0.0
        for task_id in task_ids:
            target = np.asarray(task_xy_m[int(task_id)], dtype=float)
            leg = self.plan_leg(
                current,
                target,
                target_radius_m=0.0,
                exact_target=True,
                start_time_s=cumulative_length / self.speed_m_s,
            )
            if not leg.feasible:
                raise RuntimeError(
                    f"Cao MCO-A* leg {task_id} failed: {leg.status}"
                )
            entry_distance = first_circle_entry_distance(
                Polyline.from_vertices(np.asarray(leg.points_m, dtype=float)),
                target,
                float(acceptance_radius_m),
            )
            if entry_distance is None:
                raise RuntimeError("Cao MCO-A* leg never entered task radius")
            collection_distances_m.append(
                cumulative_length + float(entry_distance)
            )
            all_actions.extend(leg.actions)
            cumulative_length += leg.length_m
            if leg.actions:
                current = np.asarray(leg.actions[-1].stop_m, dtype=float)
            legs.append(
                {
                    "task_id": int(task_id),
                    "length_m": float(leg.length_m),
                    "outage_duration_s": float(leg.outage_duration_s),
                    "action_count": len(leg.actions),
                    "entry_distance_m": leg.entry_distance_m,
                    "expansions": leg.expansions,
                    "end_point_m": current.tolist(),
                }
            )

        return_leg = self.plan_leg(
            current,
            depot_xy_m,
            target_radius_m=0.0,
            exact_target=True,
            start_time_s=cumulative_length / self.speed_m_s,
        )
        if not return_leg.feasible:
            raise RuntimeError(
                f"Cao MCO-A* return leg failed: {return_leg.status}"
            )
        all_actions.extend(return_leg.actions)
        if return_leg.actions:
            current = np.asarray(return_leg.actions[-1].stop_m, dtype=float)
        if np.linalg.norm(current - np.asarray(depot_xy_m, dtype=float)) > 1e-7:
            raise RuntimeError("Cao MCO-A* return leg does not end at depot")
        legs.append(
            {
                "task_id": None,
                "length_m": float(return_leg.length_m),
                "outage_duration_s": float(return_leg.outage_duration_s),
                "action_count": len(return_leg.actions),
                "entry_distance_m": return_leg.entry_distance_m,
                "expansions": return_leg.expansions,
                "end_point_m": list(depot_xy_m),
            }
        )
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
            geometry_points = np.asarray(depot_xy_m, dtype=float).reshape(1, 2)
        return {
            "task_ids": [int(task_id) for task_id in task_ids],
            "points_m": geometry_points,
            "geometry_points_m": geometry_points,
            "actions": tuple(all_actions),
            "collection_distances_m": collection_distances_m,
            "legs": legs,
            "fallback_count": 0,
            "feedback_retry_count": 0,
            "feedback_policy": "CAO_G2A_MCOA",
        }
