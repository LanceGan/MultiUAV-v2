"""Continuous G2A resource MCO-A* for the V5.9 proposed planner.

Unlike the Cao-native matrix planner, this search carries the actual terminal
``Theta`` across task legs. The state is ``(grid position, Theta_in)`` and is
maintained as a nondominated label set per grid node. G2A is a hard constraint;
it is not included as an optimization penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable, Sequence

import numpy as np

from .edge_hold import HoldAction, fixed_sector_capacity_profiles_all
from .micro_validation import (
    Polyline,
    first_circle_entry_distance,
    g2a_continuous_risk,
)
from .path_planner import (
    MovementAction,
    actions_from_polyline,
)
from .radio import V59RadioMap


@dataclass(frozen=True)
class ResourceMCOAConfig:
    step_m: float = 10.0
    speed_m_s: float = 20.0
    energy_per_m: float = 8.915013334359898
    stable_outage_threshold: float = 0.5
    max_contiguous_outage_s: float = 5.0
    max_expansions: int = 500_000
    max_labels_per_node: int = 256

    def validate(self) -> None:
        if self.step_m <= 0 or self.speed_m_s <= 0:
            raise ValueError("grid step and speed must be positive")
        if self.energy_per_m <= 0:
            raise ValueError("energy per metre must be positive")
        if not 0.0 <= self.stable_outage_threshold <= 1.0:
            raise ValueError("stable outage threshold must be in [0,1]")
        if self.max_contiguous_outage_s <= 0:
            raise ValueError("outage limit must be positive")
        if self.max_expansions < 1 or self.max_labels_per_node < 1:
            raise ValueError("search limits must be positive")


@dataclass(frozen=True)
class QAwareResourceMCOAConfig(ResourceMCOAConfig):
    buffer_limit_bits: float = 4_000_000_000.0
    upload_interval_s: float = 0.05

    def validate(self) -> None:
        super().validate()
        if self.buffer_limit_bits <= 0:
            raise ValueError("buffer limit must be positive")
        if self.upload_interval_s <= 0:
            raise ValueError("upload interval must be positive")


@dataclass(frozen=True)
class ResourceMCOALeg:
    status: str
    actions: tuple[MovementAction, ...]
    points_m: tuple[tuple[float, float], ...]
    length_m: float
    energy_J: float
    theta_in_s: float
    theta_out_s: float
    theta_peak_s: float
    expansions: int
    labels_created: int
    labels_pruned: int
    diagnostic: str | None = None

    @property
    def feasible(self) -> bool:
        return self.status == "OK"


@dataclass(frozen=True)
class QAwareResourceMCOALeg:
    status: str
    actions: tuple[MovementAction, ...]
    points_m: tuple[tuple[float, float], ...]
    length_m: float
    energy_J: float
    theta_in_s: float
    theta_out_s: float
    theta_peak_s: float
    cache_in_bits: float
    cache_out_bits: float
    predicted_service_bits: float
    selected_sectors: tuple[int | None, ...]
    expansions: int
    labels_created: int
    labels_pruned: int
    level: str
    qaware_triggered: bool
    diagnostic: str | None = None

    @property
    def feasible(self) -> bool:
        return self.status == "OK"


def resource_label_dominates(
    energy_a: float,
    theta_a: float,
    energy_b: float,
    theta_b: float,
) -> bool:
    """Return whether label A Pareto-dominates label B at the same node."""
    return bool(
        energy_a <= energy_b + 1e-9
        and theta_a <= theta_b + 1e-12
    )


@dataclass
class _ResourceLabel:
    serial: int
    node: tuple[int, int]
    point: tuple[float, float]
    energy_J: float
    distance_m: float
    theta_end_s: float
    theta_peak_s: float
    parent: int | None
    action: MovementAction | None
    active: bool = True


@dataclass
class _QAwareLabel:
    serial: int
    node: tuple[int, int]
    point: tuple[float, float]
    energy_J: float
    distance_m: float
    time_s: float
    theta_end_s: float
    theta_peak_s: float
    cache_bits: float
    parent: int | None
    action: MovementAction | None
    sector_id: int | None
    service_bits: float
    active: bool = True


class ResourceMCOAStarPlanner:
    """Pareto-label MCO-A* with ``(q, Theta)`` resource state."""

    def __init__(
        self,
        radio: V59RadioMap,
        *,
        config: ResourceMCOAConfig,
    ):
        config.validate()
        self.radio = radio
        self.config = config
        self.step_m = float(config.step_m)
        self.nx = int(
            round((radio.x_m[-1] - radio.x_m[0]) / self.step_m)
        ) + 1
        self.ny = int(
            round((radio.y_m[-1] - radio.y_m[0]) / self.step_m)
        ) + 1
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

    def _risk_for_segment(
        self,
        start_m,
        stop_m,
        *,
        initial_theta_s: float,
    ) -> dict:
        start = np.asarray(start_m, dtype=float)
        stop = np.asarray(stop_m, dtype=float)
        length = float(np.linalg.norm(stop - start))
        if length <= 1e-12:
            return {
                "peak_theta_s": float(initial_theta_s),
                "final_theta_s": float(initial_theta_s),
                "feasible": True,
            }
        risk = g2a_continuous_risk(
            self.radio,
            Polyline.from_vertices(np.asarray([start, stop], dtype=float)),
            speed_m_s=self.config.speed_m_s,
            stable_threshold=self.config.stable_outage_threshold,
            max_expected_outage_s=self.config.max_contiguous_outage_s,
            initial_theta_s=float(initial_theta_s),
        )
        return {
            **risk,
            "peak_theta_s": float(risk["max_theta_s"]),
        }

    def plan_leg(
        self,
        start_m,
        target_m,
        *,
        target_radius_m: float,
        exact_target: bool,
        initial_theta_s: float = 0.0,
        start_time_s: float = 0.0,
    ) -> ResourceMCOALeg:
        if initial_theta_s < -1e-9:
            raise ValueError("initial theta must be nonnegative")
        start_actual = np.asarray(start_m, dtype=float)
        target = np.asarray(target_m, dtype=float)
        start_node = self._nearest_node(start_actual)
        start_grid = self._coords(start_node)
        start_risk = self._risk_for_segment(
            start_actual,
            start_grid,
            initial_theta_s=float(initial_theta_s),
        )
        if not start_risk["feasible"]:
            return self._failure(
                "INFEASIBLE_START_CONNECTOR",
                theta_in=float(initial_theta_s),
                diagnostic="Theta exceeds limit on start connector",
            )

        labels: list[_ResourceLabel] = []
        active_by_node: dict[tuple[int, int], list[int]] = {}
        expansions = 0
        labels_pruned = 0
        truncated = False

        def add_label(**kwargs) -> _ResourceLabel:
            label = _ResourceLabel(serial=len(labels), **kwargs)
            labels.append(label)
            return label

        connector_distance = float(np.linalg.norm(start_grid - start_actual))
        root = add_label(
            node=start_node,
            point=(float(start_grid[0]), float(start_grid[1])),
            energy_J=connector_distance * self.config.energy_per_m,
            distance_m=connector_distance,
            theta_end_s=float(start_risk["final_theta_s"]),
            theta_peak_s=float(start_risk["peak_theta_s"]),
            parent=None,
            action=None,
        )
        active_by_node[start_node] = [root.serial]

        def distance_lower_bound(point) -> float:
            point_array = np.asarray(point, dtype=float)
            if exact_target:
                return float(np.linalg.norm(target - point_array))
            return max(
                0.0,
                float(np.linalg.norm(target - point_array)) - target_radius_m,
            )

        frontier: list[tuple[float, float, int]] = []
        heapq.heappush(
            frontier,
            (
                root.energy_J
                + self.config.energy_per_m
                * distance_lower_bound(root.point),
                root.energy_J,
                root.serial,
            ),
        )
        best_goal: _ResourceLabel | None = None
        best_goal_connector: tuple[tuple[float, float], ...] = ()
        best_goal_risk: dict | None = None

        def goal_connection(label: _ResourceLabel):
            current = np.asarray(label.point, dtype=float)
            remaining_distance = (
                float(np.linalg.norm(target - current))
                if exact_target
                else max(
                    0.0,
                    float(np.linalg.norm(target - current)) - target_radius_m,
                )
            )
            if (
                remaining_distance
                > 3.0 * self.step_m * math.sqrt(2.0) + 1e-9
            ):
                return None
            if exact_target:
                connector_points = (tuple(current), tuple(target))
                connector_length = float(np.linalg.norm(target - current))
                risk = self._risk_for_segment(
                    current,
                    target,
                    initial_theta_s=label.theta_end_s,
                )
                return connector_points, connector_length, risk

            full_polyline = Polyline.from_vertices(
                np.asarray([current, target], dtype=float)
            )
            entry_distance = first_circle_entry_distance(
                full_polyline,
                target,
                target_radius_m,
            )
            if entry_distance is None:
                return None
            entry = full_polyline.points_at([entry_distance])[0]
            connector_length = float(entry_distance)
            risk = self._risk_for_segment(
                current,
                entry,
                initial_theta_s=label.theta_end_s,
            )
            return (
                (tuple(current), (float(entry[0]), float(entry[1]))),
                connector_length,
                risk,
            )

        def node_dominated(node, energy_J: float, theta_end_s: float) -> bool:
            return any(
                labels[index].active
                and resource_label_dominates(
                    labels[index].energy_J,
                    labels[index].theta_end_s,
                    energy_J,
                    theta_end_s,
                )
                for index in active_by_node.get(node, ())
            )

        def prune_dominated(node, candidate: _ResourceLabel) -> None:
            nonlocal labels_pruned
            kept = []
            for index in active_by_node.get(node, ()):
                label = labels[index]
                if not label.active:
                    continue
                if resource_label_dominates(
                    candidate.energy_J,
                    candidate.theta_end_s,
                    label.energy_J,
                    label.theta_end_s,
                ):
                    label.active = False
                    labels_pruned += 1
                    continue
                kept.append(index)
            kept.append(candidate.serial)
            active_by_node[node] = kept

        while frontier:
            _f, _energy, serial = heapq.heappop(frontier)
            current = labels[serial]
            if not current.active:
                continue
            if (
                best_goal is not None
                and current.energy_J + self.config.energy_per_m
                * distance_lower_bound(current.point)
                >= best_goal.energy_J - 1e-9
            ):
                continue

            expansions += 1
            if expansions > self.config.max_expansions:
                return self._failure(
                    "NOT_FOUND",
                    theta_in=float(initial_theta_s),
                    diagnostic="MCO-A* expansion budget exhausted",
                )

            connection = goal_connection(current)
            if connection is not None:
                _points, connector_length, risk = connection
                if risk["feasible"]:
                    goal_energy = (
                        current.energy_J
                        + connector_length * self.config.energy_per_m
                    )
                    if best_goal is None or goal_energy < best_goal.energy_J - 1e-9:
                        best_goal = _ResourceLabel(
                            serial=len(labels),
                            node=current.node,
                            point=current.point,
                            energy_J=goal_energy,
                            distance_m=current.distance_m + connector_length,
                            theta_end_s=float(risk["final_theta_s"]),
                            theta_peak_s=max(
                                current.theta_peak_s,
                                float(risk["peak_theta_s"]),
                            ),
                            parent=current.serial,
                            action=None,
                        )
                        best_goal_connector = _points
                        best_goal_risk = risk

            for dx, dy in self._directions:
                neighbor = (
                    current.node[0] + dx,
                    current.node[1] + dy,
                )
                if not (
                    0 <= neighbor[0] < self.nx
                    and 0 <= neighbor[1] < self.ny
                ):
                    continue
                neighbor_point = self._coords(neighbor)
                risk = self._risk_for_segment(
                    current.point,
                    neighbor_point,
                    initial_theta_s=current.theta_end_s,
                )
                if not risk["feasible"]:
                    continue
                length = float(
                    np.linalg.norm(
                        neighbor_point - np.asarray(current.point, dtype=float)
                    )
                )
                energy = current.energy_J + length * self.config.energy_per_m
                theta_end = float(risk["final_theta_s"])
                if node_dominated(neighbor, energy, theta_end):
                    continue
                action = MovementAction(
                    start_m=current.point,
                    stop_m=(float(neighbor_point[0]), float(neighbor_point[1])),
                    length_m=length,
                    start_time_s=(
                        start_time_s + current.distance_m / self.config.speed_m_s
                    ),
                    stop_time_s=(
                        start_time_s
                        + (current.distance_m + length) / self.config.speed_m_s
                    ),
                    source_node=current.node,
                    target_node=neighbor,
                )
                candidate = add_label(
                    node=neighbor,
                    point=(float(neighbor_point[0]), float(neighbor_point[1])),
                    energy_J=energy,
                    distance_m=current.distance_m + length,
                    theta_end_s=theta_end,
                    theta_peak_s=max(
                        current.theta_peak_s,
                        float(risk["peak_theta_s"]),
                    ),
                    parent=current.serial,
                    action=action,
                )
                prune_dominated(neighbor, candidate)
                if candidate.serial not in active_by_node[neighbor]:
                    continue
                if (
                    len(active_by_node[neighbor])
                    > self.config.max_labels_per_node
                ):
                    # A fixed per-node cap is only a search safeguard. Report it
                    # as NOT_FOUND rather than silently claiming completeness.
                    truncated = True
                    break
                heapq.heappush(
                    frontier,
                    (
                        candidate.energy_J
                        + self.config.energy_per_m
                        * distance_lower_bound(candidate.point),
                        candidate.energy_J,
                        candidate.serial,
                    ),
                )
            if truncated:
                break

        if truncated:
            return self._failure(
                "NOT_FOUND",
                theta_in=float(initial_theta_s),
                diagnostic="per-node Pareto label cap exceeded",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        if best_goal is None or best_goal_risk is None:
            return self._failure(
                "NOT_FOUND",
                theta_in=float(initial_theta_s),
                diagnostic="no feasible G2A resource path",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )

        chain: list[_ResourceLabel] = []
        cursor = best_goal.parent
        while cursor is not None:
            chain.append(labels[cursor])
            cursor = labels[cursor].parent
        chain.reverse()
        raw_points = [tuple(start_actual)]

        def append_unique(point) -> None:
            point_tuple = (float(point[0]), float(point[1]))
            if np.linalg.norm(
                np.asarray(point_tuple, dtype=float)
                - np.asarray(raw_points[-1], dtype=float)
            ) > 1e-9:
                raw_points.append(point_tuple)

        start_connector = (
            np.asarray(chain[0].point, dtype=float)
            if chain
            else np.asarray(start_grid, dtype=float)
        )
        append_unique(start_connector)
        for label in chain:
            append_unique(label.point)
        if exact_target:
            append_unique(target)
        elif best_goal_connector:
            append_unique(best_goal_connector[-1])

        actions = actions_from_polyline(
            np.asarray(raw_points, dtype=float),
            speed_m_s=self.config.speed_m_s,
            start_time_s=float(start_time_s),
            max_action_length_m=self.step_m * math.sqrt(2.0),
        )
        if not actions:
            return self._failure(
                "NOT_FOUND",
                theta_in=float(initial_theta_s),
                diagnostic="resource path produced no movement actions",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        final_polyline = Polyline.from_vertices(
            np.asarray(raw_points, dtype=float)
        )
        final_risk = g2a_continuous_risk(
            self.radio,
            final_polyline,
            speed_m_s=self.config.speed_m_s,
            stable_threshold=self.config.stable_outage_threshold,
            max_expected_outage_s=self.config.max_contiguous_outage_s,
            initial_theta_s=float(initial_theta_s),
        )
        if not final_risk["feasible"]:
            return self._failure(
                "INFEASIBLE",
                theta_in=float(initial_theta_s),
                diagnostic="reconstructed leg violates G2A Theta limit",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        return ResourceMCOALeg(
            status="OK",
            actions=actions,
            points_m=tuple(raw_points),
            length_m=float(final_polyline.total_length_m),
            energy_J=(
                float(final_polyline.total_length_m)
                * self.config.energy_per_m
            ),
            theta_in_s=float(initial_theta_s),
            theta_out_s=float(final_risk["final_theta_s"]),
            theta_peak_s=float(final_risk["max_theta_s"]),
            expansions=int(expansions),
            labels_created=int(len(labels)),
            labels_pruned=int(labels_pruned),
        )

    @staticmethod
    def _failure(
        status: str,
        *,
        theta_in: float,
        diagnostic: str,
        expansions: int = 0,
        labels_created: int = 0,
        labels_pruned: int = 0,
    ) -> ResourceMCOALeg:
        return ResourceMCOALeg(
            status=status,
            actions=(),
            points_m=(),
            length_m=math.inf,
            energy_J=math.inf,
            theta_in_s=float(theta_in),
            theta_out_s=math.inf,
            theta_peak_s=math.inf,
            expansions=int(expansions),
            labels_created=int(labels_created),
            labels_pruned=int(labels_pruned),
            diagnostic=diagnostic,
        )

    def plan_closed_route(
        self,
        *,
        depot_xy_m: Sequence[float],
        task_xy_m: dict[int, Sequence[float]],
        task_ids: Sequence[int],
        acceptance_radius_m: float,
    ) -> dict:
        current = np.asarray(depot_xy_m, dtype=float)
        theta = 0.0
        cumulative_length = 0.0
        all_actions: list[MovementAction] = []
        collection_distances_m: list[float] = []
        legs: list[dict] = []
        for task_id in task_ids:
            target = np.asarray(task_xy_m[int(task_id)], dtype=float)
            leg = self.plan_leg(
                current,
                target,
                target_radius_m=float(acceptance_radius_m),
                exact_target=False,
                initial_theta_s=theta,
                start_time_s=cumulative_length / self.config.speed_m_s,
            )
            if not leg.feasible:
                raise RuntimeError(
                    f"resource MCO-A* leg {task_id} failed: "
                    f"{leg.status}: {leg.diagnostic}"
                )
            if not leg.actions:
                raise RuntimeError("resource MCO-A* leg has no actions")
            collection_distances_m.append(
                cumulative_length + leg.length_m
            )
            all_actions.extend(leg.actions)
            cumulative_length += leg.length_m
            current = np.asarray(leg.actions[-1].stop_m, dtype=float)
            legs.append(
                {
                    "task_id": int(task_id),
                    "length_m": float(leg.length_m),
                    "energy_J": float(leg.energy_J),
                    "theta_in_s": float(leg.theta_in_s),
                    "theta_out_s": float(leg.theta_out_s),
                    "theta_peak_s": float(leg.theta_peak_s),
                    "expansions": int(leg.expansions),
                    "labels_created": int(leg.labels_created),
                    "labels_pruned": int(leg.labels_pruned),
                    "end_point_m": current.tolist(),
                }
            )
            theta = leg.theta_out_s

        return_leg = self.plan_leg(
            current,
            depot_xy_m,
            target_radius_m=0.0,
            exact_target=True,
            initial_theta_s=theta,
            start_time_s=cumulative_length / self.config.speed_m_s,
        )
        if not return_leg.feasible:
            raise RuntimeError(
                "resource MCO-A* return leg failed: "
                f"{return_leg.status}: {return_leg.diagnostic}"
            )
        all_actions.extend(return_leg.actions)
        legs.append(
            {
                "task_id": None,
                "length_m": float(return_leg.length_m),
                "energy_J": float(return_leg.energy_J),
                "theta_in_s": float(return_leg.theta_in_s),
                "theta_out_s": float(return_leg.theta_out_s),
                "theta_peak_s": float(return_leg.theta_peak_s),
                "expansions": int(return_leg.expansions),
                "labels_created": int(return_leg.labels_created),
                "labels_pruned": int(return_leg.labels_pruned),
                "end_point_m": list(depot_xy_m),
            }
        )
        geometry_points = np.vstack(
            [
                np.asarray(all_actions[0].start_m, dtype=float),
                *[
                    np.asarray(action.stop_m, dtype=float)
                    for action in all_actions
                ],
            ]
        )
        return {
            "task_ids": [int(task_id) for task_id in task_ids],
            "points_m": geometry_points,
            "geometry_points_m": geometry_points,
            "actions": tuple(all_actions),
            "collection_distances_m": collection_distances_m,
            "legs": legs,
            "fallback_count": 0,
            "feedback_retry_count": 0,
            "feedback_policy": "RESOURCE_MCOA_G2A",
        }


class QAwareResourceMCOAStarPlanner(ResourceMCOAStarPlanner):
    """Level-1 G2A path with a Level-2 ``(q,Theta,Q)`` service fallback."""

    def __init__(
        self,
        radio: V59RadioMap,
        *,
        config: QAwareResourceMCOAConfig,
        service_fn: Callable[[MovementAction], tuple[float, int | None]] | None = None,
        allow_level2: bool = True,
        service_margin_bits_by_uav: dict[int, float] | None = None,
    ):
        super().__init__(radio, config=config)
        self.q_config = config
        self.service_fn = service_fn
        self.allow_level2 = bool(allow_level2)
        self.service_margin_bits_by_uav = {
            int(uav): max(0.0, float(value))
            for uav, value in (service_margin_bits_by_uav or {}).items()
        }
        self._service_cache: dict[
            tuple[tuple[float, float], tuple[float, float]], tuple[float, int | None]
        ] = {}
        self._profile_cache: dict[
            tuple[tuple[float, float], tuple[float, float]],
            dict[int, object],
        ] = {}

    def _service_for_action(
        self,
        action: MovementAction,
        *,
        queue_bits: float = 0.0,
        reserved_sector_intervals=None,
    ) -> tuple[float, int | None]:
        if action.length_m <= 1e-12:
            return 0.0, None
        if self.service_fn is not None:
            return self.service_fn(action)
        has_reservations = bool(
            reserved_sector_intervals
            and any(reserved_sector_intervals.values())
        )
        key = (
            (round(action.start_m[0], 6), round(action.start_m[1], 6)),
            (round(action.stop_m[0], 6), round(action.stop_m[1], 6)),
        )
        cached = self._service_cache.get(key)
        if cached is not None and not has_reservations:
            return cached
        profiles = self._profile_cache.get(key)
        if profiles is None:
            hold = HoldAction(
                uav_index=0,
                action_index=0,
                start_m=action.start_m,
                stop_m=action.stop_m,
                start_time_s=action.start_time_s,
                stop_time_s=action.stop_time_s,
            )
            profiles = fixed_sector_capacity_profiles_all(
                self.radio,
                hold,
                integration_interval_s=self.q_config.upload_interval_s,
            )
            self._profile_cache[key] = profiles
        candidates = []
        reservations = reserved_sector_intervals or {}
        for sector, profile in profiles.items():
            if queue_bits > 1e-9 and has_reservations:
                occupation_stop = action.start_time_s + profile.clear_time_s(
                    float(queue_bits)
                )
                conflict = any(
                    min(occupation_stop, float(stop_s))
                    > max(action.start_time_s, float(start_s)) + 1e-9
                    for start_s, stop_s in reservations.get(int(sector), ())
                )
                if conflict:
                    continue
            candidates.append(
                (float(profile.total_bits), -int(sector), int(sector))
            )
        if not candidates:
            return 0.0, None
        capacity, _tie, sector_id = max(candidates)
        result = (float(capacity), sector_id)
        if not has_reservations:
            self._service_cache[key] = result
        return result

    def _service_for_actions(
        self,
        actions: Sequence[MovementAction],
        *,
        initial_cache_bits: float,
        reserved_sector_intervals=None,
    ) -> tuple[float, float, tuple[int | None, ...]]:
        cache = float(initial_cache_bits)
        service_total = 0.0
        sectors = []
        for action in actions:
            if cache <= 1e-9:
                sectors.append(None)
                continue
            capacity, sector_id = self._service_for_action(
                action,
                queue_bits=cache,
                reserved_sector_intervals=reserved_sector_intervals,
            )
            uploaded = min(cache, capacity)
            cache -= uploaded
            service_total += uploaded
            sectors.append(sector_id)
        return cache, service_total, tuple(sectors)

    def _q_label_dominates(
        self,
        energy_a: float,
        theta_a: float,
        cache_a: float,
        energy_b: float,
        theta_b: float,
        cache_b: float,
        *,
        time_a: float | None = None,
        time_b: float | None = None,
    ) -> bool:
        dominates = bool(
            energy_a <= energy_b + 1e-9
            and theta_a <= theta_b + 1e-12
            and cache_a <= cache_b + 1e-6
        )
        if not dominates:
            return False
        if time_a is not None and time_b is not None:
            return bool(abs(time_a - time_b) <= 1e-9)
        return True

    def _level1_leg(
        self,
        start_m,
        target_m,
        *,
        target_radius_m: float,
        exact_target: bool,
        initial_theta_s: float,
        initial_cache_bits: float,
        target_cache_bits: float,
        start_time_s: float,
        reserved_sector_intervals=None,
    ) -> QAwareResourceMCOALeg | None:
        leg = super().plan_leg(
            start_m,
            target_m,
            target_radius_m=target_radius_m,
            exact_target=exact_target,
            initial_theta_s=initial_theta_s,
            start_time_s=start_time_s,
        )
        if not leg.feasible:
            return None
        (
            cache_out,
            predicted_service,
            sectors,
        ) = self._service_for_actions(
            leg.actions,
            initial_cache_bits=initial_cache_bits,
            reserved_sector_intervals=reserved_sector_intervals,
        )
        if cache_out > target_cache_bits + 1e-6:
            return None
        return QAwareResourceMCOALeg(
            status="OK",
            actions=leg.actions,
            points_m=leg.points_m,
            length_m=leg.length_m,
            energy_J=leg.energy_J,
            theta_in_s=leg.theta_in_s,
            theta_out_s=leg.theta_out_s,
            theta_peak_s=leg.theta_peak_s,
            cache_in_bits=float(initial_cache_bits),
            cache_out_bits=float(cache_out),
            predicted_service_bits=float(predicted_service),
            selected_sectors=sectors,
            expansions=leg.expansions,
            labels_created=leg.labels_created,
            labels_pruned=leg.labels_pruned,
            level="LEVEL_1",
            qaware_triggered=False,
        )

    def plan_q_leg(
        self,
        start_m,
        target_m,
        *,
        target_radius_m: float,
        exact_target: bool,
        initial_theta_s: float,
        initial_cache_bits: float,
        target_cache_bits: float,
        start_time_s: float = 0.0,
        reserved_sector_intervals=None,
    ) -> QAwareResourceMCOALeg:
        if initial_cache_bits < -1e-9:
            raise ValueError("initial cache must be nonnegative")
        if target_cache_bits < -1e-9:
            return QAwareResourceMCOALeg(
                status="INSUFFICIENT_SERVICE",
                actions=(),
                points_m=(),
                length_m=math.inf,
                energy_J=math.inf,
                theta_in_s=float(initial_theta_s),
                theta_out_s=math.inf,
                theta_peak_s=math.inf,
                cache_in_bits=float(initial_cache_bits),
                cache_out_bits=float(initial_cache_bits),
                predicted_service_bits=0.0,
                selected_sectors=(),
                expansions=0,
                labels_created=0,
                labels_pruned=0,
                level="LEVEL_1",
                qaware_triggered=False,
                diagnostic="target cache threshold is negative",
            )
        level1 = self._level1_leg(
            start_m,
            target_m,
            target_radius_m=target_radius_m,
            exact_target=exact_target,
            initial_theta_s=initial_theta_s,
            initial_cache_bits=initial_cache_bits,
            target_cache_bits=target_cache_bits,
            start_time_s=start_time_s,
            reserved_sector_intervals=reserved_sector_intervals,
        )
        if level1 is not None:
            return level1
        if not self.allow_level2:
            return QAwareResourceMCOALeg(
                status="INSUFFICIENT_SERVICE",
                actions=(),
                points_m=(),
                length_m=math.inf,
                energy_J=math.inf,
                theta_in_s=float(initial_theta_s),
                theta_out_s=math.inf,
                theta_peak_s=math.inf,
                cache_in_bits=float(initial_cache_bits),
                cache_out_bits=float(initial_cache_bits),
                predicted_service_bits=0.0,
                selected_sectors=(),
                expansions=0,
                labels_created=0,
                labels_pruned=0,
                level="LEVEL_1",
                qaware_triggered=True,
                diagnostic="Level 1 cannot meet target cache; Level 2 disabled",
            )
        return self._plan_qaware_search(
            start_m,
            target_m,
            target_radius_m=target_radius_m,
            exact_target=exact_target,
            initial_theta_s=initial_theta_s,
            initial_cache_bits=initial_cache_bits,
            target_cache_bits=target_cache_bits,
            start_time_s=start_time_s,
            reserved_sector_intervals=reserved_sector_intervals,
        )

    def _plan_qaware_search(
        self,
        start_m,
        target_m,
        *,
        target_radius_m: float,
        exact_target: bool,
        initial_theta_s: float,
        initial_cache_bits: float,
        target_cache_bits: float,
        start_time_s: float,
        reserved_sector_intervals=None,
    ) -> QAwareResourceMCOALeg:
        start_actual = np.asarray(start_m, dtype=float)
        target = np.asarray(target_m, dtype=float)
        start_node = self._nearest_node(start_actual)
        start_grid = self._coords(start_node)
        connector_length = float(np.linalg.norm(start_grid - start_actual))
        start_action = None
        if connector_length > 1e-9:
            start_action = MovementAction(
                start_m=tuple(start_actual),
                stop_m=(float(start_grid[0]), float(start_grid[1])),
                length_m=connector_length,
                start_time_s=float(start_time_s),
                stop_time_s=(
                    float(start_time_s)
                    + connector_length / self.config.speed_m_s
                ),
                source_node=None,
                target_node=start_node,
            )
        start_risk = self._risk_for_segment(
            start_actual,
            start_grid,
            initial_theta_s=initial_theta_s,
        )
        if not start_risk["feasible"]:
            return self._q_failure(
                "INFEASIBLE",
                initial_theta_s,
                initial_cache_bits,
                "start connector violates G2A",
            )
        start_cache = float(initial_cache_bits)
        start_service = 0.0
        start_sector = None
        if start_action is not None and start_cache > 1e-9:
            capacity, start_sector = self._service_for_action(
                start_action,
                queue_bits=start_cache,
                reserved_sector_intervals=reserved_sector_intervals,
            )
            start_service = min(start_cache, capacity)
            start_cache -= start_service

        labels: list[_QAwareLabel] = []
        active_by_node: dict[tuple[int, int], list[int]] = {}
        labels_pruned = 0
        truncated = False

        def add_label(**kwargs) -> _QAwareLabel:
            label = _QAwareLabel(serial=len(labels), **kwargs)
            labels.append(label)
            return label

        root = add_label(
            node=start_node,
            point=(float(start_grid[0]), float(start_grid[1])),
            energy_J=connector_length * self.config.energy_per_m,
            distance_m=connector_length,
            time_s=(
                float(start_time_s)
                + connector_length / self.config.speed_m_s
            ),
            theta_end_s=float(start_risk["final_theta_s"]),
            theta_peak_s=float(start_risk["peak_theta_s"]),
            cache_bits=start_cache,
            parent=None,
            action=start_action,
            sector_id=start_sector,
            service_bits=start_service,
        )
        active_by_node[start_node] = [root.serial]

        def h_value(point) -> float:
            point_array = np.asarray(point, dtype=float)
            d = (
                float(np.linalg.norm(target - point_array))
                if exact_target
                else max(
                    0.0,
                    float(np.linalg.norm(target - point_array))
                    - target_radius_m,
                )
            )
            return self.config.energy_per_m * d

        frontier = [(root.energy_J + h_value(root.point), root.energy_J, root.serial)]
        best_goal: _QAwareLabel | None = None
        expansions = 0

        def dominates(candidate: _QAwareLabel, node_labels) -> bool:
            time_conditioned = bool(
                reserved_sector_intervals
                and any(reserved_sector_intervals.values())
            )
            return any(
                labels[index].active
                and self._q_label_dominates(
                    labels[index].energy_J,
                    labels[index].theta_end_s,
                    labels[index].cache_bits,
                    candidate.energy_J,
                    candidate.theta_end_s,
                    candidate.cache_bits,
                    time_a=(
                        labels[index].time_s
                        if time_conditioned
                        else None
                    ),
                    time_b=(
                        candidate.time_s
                        if time_conditioned
                        else None
                    ),
                )
                for index in node_labels
            )

        while frontier:
            _f, energy, serial = heapq.heappop(frontier)
            current = labels[serial]
            if not current.active or current.energy_J > energy + 1e-9:
                continue
            if best_goal is not None and energy + h_value(current.point) >= best_goal.energy_J - 1e-9:
                continue
            expansions += 1
            if expansions > self.config.max_expansions:
                return self._q_failure(
                    "NOT_FOUND",
                    initial_theta_s,
                    initial_cache_bits,
                    "Q-aware expansion budget exhausted",
                    expansions=expansions,
                    labels_created=len(labels),
                    labels_pruned=labels_pruned,
                )

            current_point = np.asarray(current.point, dtype=float)
            goal_distance = float(np.linalg.norm(target - current_point))
            remaining = (
                goal_distance
                if exact_target
                else max(0.0, goal_distance - target_radius_m)
            )
            if remaining <= 3.0 * self.step_m * math.sqrt(2.0) + 1e-9:
                if exact_target:
                    goal_stop = target
                else:
                    full_polyline = Polyline.from_vertices(
                        np.asarray([current_point, target], dtype=float)
                    )
                    entry_distance = first_circle_entry_distance(
                        full_polyline,
                        target,
                        target_radius_m,
                    )
                    goal_stop = (
                        None
                        if entry_distance is None
                        else full_polyline.points_at([entry_distance])[0]
                    )
                if goal_stop is not None:
                    goal_length = float(np.linalg.norm(goal_stop - current_point))
                    goal_action = MovementAction(
                        start_m=current.point,
                        stop_m=(float(goal_stop[0]), float(goal_stop[1])),
                        length_m=goal_length,
                        start_time_s=(
                            start_time_s
                            + current.distance_m / self.config.speed_m_s
                        ),
                        stop_time_s=(
                            start_time_s
                            + (current.distance_m + goal_length)
                            / self.config.speed_m_s
                        ),
                        source_node=current.node,
                        target_node=None,
                    )
                    goal_risk = self._risk_for_segment(
                        current_point,
                        goal_stop,
                        initial_theta_s=current.theta_end_s,
                    )
                    if goal_risk["feasible"]:
                        cache_after = current.cache_bits
                        service = 0.0
                        sector_id = None
                        if cache_after > 1e-9:
                            capacity, sector_id = self._service_for_action(
                                goal_action,
                                queue_bits=cache_after,
                                reserved_sector_intervals=reserved_sector_intervals,
                            )
                            service = min(cache_after, capacity)
                            cache_after -= service
                        if cache_after <= target_cache_bits + 1e-6:
                            candidate = _QAwareLabel(
                                serial=len(labels),
                                node=current.node,
                                point=current.point,
                                energy_J=(
                                    current.energy_J
                                    + goal_length * self.config.energy_per_m
                                ),
                                distance_m=current.distance_m + goal_length,
                                time_s=(
                                    float(start_time_s)
                                    + (
                                        current.distance_m + goal_length
                                    )
                                    / self.config.speed_m_s
                                ),
                                theta_end_s=float(
                                    goal_risk["final_theta_s"]
                                ),
                                theta_peak_s=max(
                                    current.theta_peak_s,
                                    float(goal_risk["peak_theta_s"]),
                                ),
                                cache_bits=float(cache_after),
                                parent=current.serial,
                                action=goal_action,
                                sector_id=sector_id,
                                service_bits=float(service),
                            )
                            if best_goal is None or candidate.energy_J < best_goal.energy_J - 1e-9:
                                best_goal = candidate

            for dx, dy in self._directions:
                neighbor = (
                    current.node[0] + dx,
                    current.node[1] + dy,
                )
                if not (
                    0 <= neighbor[0] < self.nx
                    and 0 <= neighbor[1] < self.ny
                ):
                    continue
                neighbor_point = self._coords(neighbor)
                risk = self._risk_for_segment(
                    current_point,
                    neighbor_point,
                    initial_theta_s=current.theta_end_s,
                )
                if not risk["feasible"]:
                    continue
                length = float(np.linalg.norm(neighbor_point - current_point))
                action = MovementAction(
                    start_m=current.point,
                    stop_m=(float(neighbor_point[0]), float(neighbor_point[1])),
                    length_m=length,
                    start_time_s=(
                        start_time_s
                        + current.distance_m / self.config.speed_m_s
                    ),
                    stop_time_s=(
                        start_time_s
                        + (current.distance_m + length) / self.config.speed_m_s
                    ),
                    source_node=current.node,
                    target_node=neighbor,
                )
                cache_after = current.cache_bits
                service = 0.0
                sector_id = None
                if cache_after > 1e-9:
                    capacity, sector_id = self._service_for_action(
                        action,
                        queue_bits=cache_after,
                        reserved_sector_intervals=reserved_sector_intervals,
                    )
                    service = min(cache_after, capacity)
                    cache_after -= service
                candidate = add_label(
                    node=neighbor,
                    point=(float(neighbor_point[0]), float(neighbor_point[1])),
                    energy_J=(
                        current.energy_J
                        + length * self.config.energy_per_m
                    ),
                    distance_m=current.distance_m + length,
                    time_s=(
                        float(start_time_s)
                        + (current.distance_m + length)
                        / self.config.speed_m_s
                    ),
                    theta_end_s=float(risk["final_theta_s"]),
                    theta_peak_s=max(
                        current.theta_peak_s,
                        float(risk["peak_theta_s"]),
                    ),
                    cache_bits=float(cache_after),
                    parent=current.serial,
                    action=action,
                    sector_id=sector_id,
                    service_bits=float(service),
                )
                node_labels = active_by_node.setdefault(neighbor, [])
                if dominates(candidate, node_labels):
                    labels.pop()
                    continue
                for index in list(node_labels):
                    label = labels[index]
                    if not label.active:
                        continue
                    if self._q_label_dominates(
                        candidate.energy_J,
                        candidate.theta_end_s,
                        candidate.cache_bits,
                        label.energy_J,
                        label.theta_end_s,
                        label.cache_bits,
                        time_a=(
                            candidate.time_s
                            if (
                                reserved_sector_intervals
                                and any(reserved_sector_intervals.values())
                            )
                            else None
                        ),
                        time_b=(
                            label.time_s
                            if (
                                reserved_sector_intervals
                                and any(reserved_sector_intervals.values())
                            )
                            else None
                        ),
                    ):
                        label.active = False
                        labels_pruned += 1
                active_by_node[neighbor] = [
                    index
                    for index in node_labels
                    if labels[index].active
                ] + [candidate.serial]
                if len(active_by_node[neighbor]) > self.config.max_labels_per_node:
                    truncated = True
                    break
                heapq.heappush(
                    frontier,
                    (
                        candidate.energy_J + h_value(candidate.point),
                        candidate.energy_J,
                        candidate.serial,
                    ),
                )
            if truncated:
                break

        if truncated:
            return self._q_failure(
                "NOT_FOUND",
                initial_theta_s,
                initial_cache_bits,
                "Q-aware per-node label cap exceeded",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        if best_goal is None:
            return self._q_failure(
                "INSUFFICIENT_SERVICE",
                initial_theta_s,
                initial_cache_bits,
                "no path meets target cache under G2A and energy ordering",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        chain = []
        cursor = best_goal.serial
        while cursor is not None:
            label = best_goal if cursor == best_goal.serial else labels[cursor]
            chain.append(label)
            cursor = label.parent
        chain.reverse()
        actions = tuple(
            label.action
            for label in chain
            if label.action is not None and label.action.length_m > 1e-12
        )
        if not actions:
            return self._q_failure(
                "NOT_FOUND",
                initial_theta_s,
                initial_cache_bits,
                "Q-aware path has no actions",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        raw_vertices = [
            np.asarray(actions[0].start_m, dtype=float),
            *[np.asarray(action.stop_m, dtype=float) for action in actions],
        ]
        vertices_list = [raw_vertices[0]]
        for point in raw_vertices[1:]:
            if np.linalg.norm(point - vertices_list[-1]) > 1e-9:
                vertices_list.append(point)
        vertices = np.asarray(vertices_list, dtype=float)
        final_risk = g2a_continuous_risk(
            self.radio,
            Polyline.from_vertices(vertices),
            speed_m_s=self.config.speed_m_s,
            stable_threshold=self.config.stable_outage_threshold,
            max_expected_outage_s=self.config.max_contiguous_outage_s,
            initial_theta_s=float(initial_theta_s),
        )
        if not final_risk["feasible"]:
            return self._q_failure(
                "INFEASIBLE",
                initial_theta_s,
                initial_cache_bits,
                "reconstructed Q-aware path violates G2A",
                expansions=expansions,
                labels_created=len(labels),
                labels_pruned=labels_pruned,
            )
        return QAwareResourceMCOALeg(
            status="OK",
            actions=actions,
            points_m=tuple(tuple(action.stop_m) for action in actions),
            length_m=float(sum(action.length_m for action in actions)),
            energy_J=float(best_goal.energy_J),
            theta_in_s=float(initial_theta_s),
            theta_out_s=float(final_risk["final_theta_s"]),
            theta_peak_s=float(final_risk["max_theta_s"]),
            cache_in_bits=float(initial_cache_bits),
            cache_out_bits=float(best_goal.cache_bits),
            predicted_service_bits=float(
                initial_cache_bits - best_goal.cache_bits
            ),
            selected_sectors=tuple(
                label.sector_id for label in chain
            ),
            expansions=int(expansions),
            labels_created=int(len(labels)),
            labels_pruned=int(labels_pruned),
            level="LEVEL_2",
            qaware_triggered=True,
        )

    @staticmethod
    def _q_failure(
        status: str,
        theta_in: float,
        cache_in: float,
        diagnostic: str,
        *,
        expansions: int = 0,
        labels_created: int = 0,
        labels_pruned: int = 0,
    ) -> QAwareResourceMCOALeg:
        return QAwareResourceMCOALeg(
            status=status,
            actions=(),
            points_m=(),
            length_m=math.inf,
            energy_J=math.inf,
            theta_in_s=float(theta_in),
            theta_out_s=math.inf,
            theta_peak_s=math.inf,
            cache_in_bits=float(cache_in),
            cache_out_bits=float(cache_in),
            predicted_service_bits=0.0,
            selected_sectors=(),
            expansions=int(expansions),
            labels_created=int(labels_created),
            labels_pruned=int(labels_pruned),
            level="LEVEL_2",
            qaware_triggered=True,
            diagnostic=diagnostic,
        )

    def plan_closed_route(
        self,
        *,
        depot_xy_m: Sequence[float],
        task_xy_m: dict[int, Sequence[float]],
        task_ids: Sequence[int],
        acceptance_radius_m: float,
        payload_bits: dict[int, int],
        reserved_sector_intervals=None,
        uav_index: int = 0,
    ) -> dict:
        current = np.asarray(depot_xy_m, dtype=float)
        theta = 0.0
        cache = 0.0
        cumulative_length = 0.0
        all_actions: list[MovementAction] = []
        collection_distances_m: list[float] = []
        legs: list[dict] = []
        trigger_count = 0
        success_count = 0
        service_margin_bits = float(
            self.service_margin_bits_by_uav.get(int(uav_index), 0.0)
        )
        for task_id in task_ids:
            payload = float(payload_bits[int(task_id)])
            target_cache = (
                self.q_config.buffer_limit_bits
                - payload
                - service_margin_bits
            )
            target = np.asarray(task_xy_m[int(task_id)], dtype=float)
            cache_start_bits = float(cache)
            leg = self.plan_q_leg(
                current,
                target,
                target_radius_m=float(acceptance_radius_m),
                exact_target=False,
                initial_theta_s=theta,
                initial_cache_bits=cache,
                target_cache_bits=target_cache,
                start_time_s=cumulative_length / self.config.speed_m_s,
                reserved_sector_intervals=reserved_sector_intervals,
            )
            if not leg.feasible:
                raise RuntimeError(
                    f"Q-aware leg {task_id} failed: {leg.status}: {leg.diagnostic}"
                )
            trigger_count += int(leg.qaware_triggered)
            success_count += int(leg.level == "LEVEL_2")
            action_start_index = len(all_actions)
            all_actions.extend(leg.actions)
            action_end_index = len(all_actions)
            cumulative_length += leg.length_m
            collection_distances_m.append(cumulative_length)
            current = np.asarray(leg.actions[-1].stop_m, dtype=float)
            theta = leg.theta_out_s
            cache = leg.cache_out_bits + payload
            if cache > self.q_config.buffer_limit_bits + 1e-6:
                raise RuntimeError("collection exceeds buffer capacity")
            legs.append(
                {
                    "task_id": int(task_id),
                    "length_m": float(leg.length_m),
                    "energy_J": float(leg.energy_J),
                    "theta_in_s": float(leg.theta_in_s),
                    "theta_out_s": float(leg.theta_out_s),
                    "theta_peak_s": float(leg.theta_peak_s),
                    "cache_before_collection_bits": float(
                        leg.cache_out_bits
                    ),
                    "cache_at_leg_start_bits": cache_start_bits,
                    "payload_bits": payload,
                    "cache_after_collection_bits": float(cache),
                    "predicted_service_bits": float(
                        leg.predicted_service_bits
                    ),
                    "qaware_triggered": bool(leg.qaware_triggered),
                    "level": leg.level,
                    "expansions": int(leg.expansions),
                    "labels_created": int(leg.labels_created),
                    "labels_pruned": int(leg.labels_pruned),
                    "end_point_m": current.tolist(),
                    "action_start_index": int(action_start_index),
                    "action_end_index": int(action_end_index),
                }
            )
        return_leg = self.plan_q_leg(
            current,
            depot_xy_m,
            target_radius_m=0.0,
            exact_target=True,
            initial_theta_s=theta,
            initial_cache_bits=cache,
            target_cache_bits=0.0,
            start_time_s=cumulative_length / self.config.speed_m_s,
            reserved_sector_intervals=reserved_sector_intervals,
        )
        if not return_leg.feasible:
            raise RuntimeError(
                "Q-aware return leg failed: "
                f"{return_leg.status}: {return_leg.diagnostic}"
            )
        trigger_count += int(return_leg.qaware_triggered)
        success_count += int(return_leg.level == "LEVEL_2")
        action_start_index = len(all_actions)
        all_actions.extend(return_leg.actions)
        action_end_index = len(all_actions)
        legs.append(
            {
                "task_id": None,
                "length_m": float(return_leg.length_m),
                "energy_J": float(return_leg.energy_J),
                "theta_in_s": float(return_leg.theta_in_s),
                "theta_out_s": float(return_leg.theta_out_s),
                "theta_peak_s": float(return_leg.theta_peak_s),
                "cache_before_collection_bits": float(cache),
                "cache_at_leg_start_bits": float(cache),
                "payload_bits": 0.0,
                "cache_after_collection_bits": float(
                    return_leg.cache_out_bits
                ),
                "predicted_service_bits": float(
                    return_leg.predicted_service_bits
                ),
                "qaware_triggered": bool(return_leg.qaware_triggered),
                "level": return_leg.level,
                "expansions": int(return_leg.expansions),
                "labels_created": int(return_leg.labels_created),
                "labels_pruned": int(return_leg.labels_pruned),
                "end_point_m": list(depot_xy_m),
                "action_start_index": int(action_start_index),
                "action_end_index": int(action_end_index),
            }
        )
        geometry_points = np.vstack(
            [
                np.asarray(all_actions[0].start_m, dtype=float),
                *[
                    np.asarray(action.stop_m, dtype=float)
                    for action in all_actions
                ],
            ]
        )
        return {
            "task_ids": [int(task_id) for task_id in task_ids],
            "points_m": geometry_points,
            "geometry_points_m": geometry_points,
            "actions": tuple(all_actions),
            "collection_distances_m": collection_distances_m,
            "legs": legs,
            "fallback_count": trigger_count,
            "feedback_retry_count": trigger_count,
            "feedback_policy": "Q_AWARE_LEVEL_1_LEVEL_2",
            "qaware_trigger_count": trigger_count,
            "qaware_success_count": success_count,
            "final_cache_bits": float(return_leg.cache_out_bits),
        }
