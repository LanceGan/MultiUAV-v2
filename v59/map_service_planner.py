"""Real-map corridor resource A* with fixed-sector edge service."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Mapping, Sequence

import numpy as np

from .micro_validation import Polyline, first_circle_entry_distance, g2a_continuous_risk
from .path_planner import MovementAction, PlannedLeg, RiskAwareGridPlanner


@dataclass(frozen=True)
class MapServiceLegResult:
    status: str
    actions: tuple[MovementAction, ...]
    sector_ids: tuple[int | None, ...]
    energy_J: float
    time_s: float
    theta_end_s: float
    theta_peak_s: float
    initial_cache_bits: float
    final_cache_bits: float
    uploaded_bits: float
    expansions: int
    corridor_m: float
    budget_exhausted: bool


@dataclass(frozen=True)
class _MapLabel:
    node: object
    point: tuple[float, float]
    cache_bits: float
    energy_J: float
    time_s: float
    theta_end_s: float
    theta_peak_s: float
    serial: int
    parent: int | None
    action: MovementAction | None
    sector_id: int | None


def _point_to_polyline_distance(point, polyline: Polyline) -> float:
    point = np.asarray(point, dtype=float)
    minimum = math.inf
    for start, stop in zip(polyline.vertices_m[:-1], polyline.vertices_m[1:]):
        delta = stop - start
        length_sq = float(np.dot(delta, delta))
        if length_sq <= 1e-18:
            distance = float(np.linalg.norm(point - start))
        else:
            fraction = float(
                np.clip(np.dot(point - start, delta) / length_sq, 0.0, 1.0)
            )
            distance = float(np.linalg.norm(point - (start + fraction * delta)))
        minimum = min(minimum, distance)
    return minimum


class CorridorMapServicePlanner:
    """Resource A* constrained to a finite corridor around a G2A base leg."""

    def __init__(
        self,
        base_planner: RiskAwareGridPlanner,
        *,
        energy_per_m: float,
        stable_outage_threshold: float,
        max_expected_outage_s: float,
    ):
        self.base_planner = base_planner
        self.radio = base_planner.radio
        self.energy_per_m = float(energy_per_m)
        self.speed_m_s = float(base_planner.speed_m_s)
        self.stable_outage_threshold = float(stable_outage_threshold)
        self.max_expected_outage_s = float(max_expected_outage_s)
        self.step_m = float(base_planner.step_m)
        self._edge_cache: dict[
            tuple[tuple[float, float], tuple[float, float]],
            tuple[float, tuple[float, ...], float, float],
        ] = {}

    def _grid_point(self, node: tuple[int, int]) -> tuple[float, float]:
        point = self.base_planner._coords(node)
        return float(point[0]), float(point[1])

    def _edge_data(
        self,
        start: tuple[float, float],
        stop: tuple[float, float],
        theta_in: float,
    ) -> tuple[float, tuple[float, ...], float, float]:
        key = (start, stop)
        cached = self._edge_cache.get(key)
        if cached is None:
            start_array = np.asarray(start, dtype=float)
            stop_array = np.asarray(stop, dtype=float)
            length = float(np.linalg.norm(stop_array - start_array))
            duration = length / self.speed_m_s
            lower_snr, _upper_snr = self.radio.sector_snr_bounds_along_segment(
                start_array,
                stop_array,
            )
            capacities = tuple(
                float(rate) * duration
                for rate in self.radio.rate_bps(lower_snr)
            )
            cached = (length, capacities, length * self.energy_per_m, duration)
            self._edge_cache[key] = cached
        length, capacities, energy, duration = cached
        risk = g2a_continuous_risk(
            self.radio,
            Polyline.from_vertices(np.asarray([start, stop], dtype=float)),
            speed_m_s=self.speed_m_s,
            stable_threshold=self.stable_outage_threshold,
            max_expected_outage_s=self.max_expected_outage_s,
            initial_theta_s=theta_in,
        )
        return energy, capacities, float(risk["final_theta_s"]), float(
            risk["max_theta_s"]
        )

    def plan_leg(
        self,
        base_leg: PlannedLeg,
        *,
        start_time_s: float,
        initial_cache_bits: float,
        initial_theta_s: float = 0.0,
        min_service_bits: float,
        target_m,
        target_radius_m: float,
        exact_target: bool,
        corridor_m: float = 100.0,
        max_expansions: int = 20_000,
        max_labels_per_node: int = 32,
        time_limit_s: float = float("inf"),
        energy_limit_J: float = float("inf"),
        reserved_sector_intervals: Mapping[
            int, Sequence[tuple[float, float]]
        ] | None = None,
    ) -> MapServiceLegResult:
        if not base_leg.actions:
            return self._failure("NO_BASE_ACTIONS", corridor_m, initial_cache_bits)
        if corridor_m <= 0 or max_expansions < 1 or max_labels_per_node < 1:
            raise ValueError("corridor and search limits must be positive")
        reservations = {
            int(sector_id): tuple(
                (float(start), float(stop))
                for start, stop in intervals
                if stop > start
            )
            for sector_id, intervals in (
                reserved_sector_intervals or {}
            ).items()
        }
        base_polyline = Polyline.from_vertices(
            np.asarray(
                [base_leg.actions[0].start_m]
                + [action.stop_m for action in base_leg.actions],
                dtype=float,
            )
        )
        start = np.asarray(base_leg.actions[0].start_m, dtype=float)
        goal = np.asarray(base_leg.actions[-1].stop_m, dtype=float)
        target = np.asarray(target_m, dtype=float)

        def allowed(point) -> bool:
            return _point_to_polyline_distance(point, base_polyline) <= corridor_m + 1e-9

        labels: list[_MapLabel] = []

        def add_label(**kwargs) -> _MapLabel:
            label = _MapLabel(serial=len(labels), **kwargs)
            labels.append(label)
            return label

        root = add_label(
            node="S",
            point=(float(start[0]), float(start[1])),
            cache_bits=float(initial_cache_bits),
            energy_J=0.0,
            time_s=0.0,
            theta_end_s=float(initial_theta_s),
            theta_peak_s=float(initial_theta_s),
            parent=None,
            action=None,
            sector_id=None,
        )
        frontier = [
            (
                float(np.linalg.norm(goal - start)) * self.energy_per_m,
                0.0,
                root.serial,
            )
        ]
        active: dict[object, list[int]] = {"S": [root.serial]}
        best_goal: _MapLabel | None = None
        expansions = 0
        exhausted = False
        nearest = self.base_planner._nearest_node(start)

        def connector_nodes() -> list[tuple[int, int]]:
            nodes = []
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    if dx == 0 and dy == 0:
                        continue
                    node = (nearest[0] + dx, nearest[1] + dy)
                    if not (
                        0 <= node[0] < self.base_planner.nx
                        and 0 <= node[1] < self.base_planner.ny
                    ):
                        continue
                    point = self._grid_point(node)
                    if allowed(point) and np.linalg.norm(
                        np.asarray(point) - start
                    ) <= 2.5 * self.step_m:
                        nodes.append(node)
            return nodes

        start_connectors = connector_nodes()
        directions = (
            (-1, -1), (0, -1), (1, -1),
            (-1, 0), (1, 0),
            (-1, 1), (0, 1), (1, 1),
        )

        def direct_goal_ok(label_point: np.ndarray) -> bool:
            distance = float(np.linalg.norm(goal - label_point))
            if distance > 3.0 * self.step_m * math.sqrt(2.0) + 1e-9:
                return False
            if exact_target:
                return True
            entry = first_circle_entry_distance(
                Polyline.from_vertices(np.asarray([label_point, goal])),
                target,
                target_radius_m,
            )
            return entry is not None and entry >= distance - 1e-6

        while frontier:
            _f, energy, key = heapq.heappop(frontier)
            current = labels[key]
            if best_goal is not None and energy >= best_goal.energy_J - 1e-9:
                continue
            node_active = active.get(current.node, ())
            if key not in node_active:
                continue
            if any(
                other != key
                and labels[other].energy_J <= current.energy_J + 1e-9
                and labels[other].time_s <= current.time_s + 1e-9
                and labels[other].theta_end_s <= current.theta_end_s + 1e-9
                and labels[other].cache_bits <= current.cache_bits + 1e-9
                for other in node_active
            ):
                continue

            expansions += 1
            if expansions > max_expansions:
                exhausted = True
                break
            current_point = np.asarray(current.point, dtype=float)

            candidate_stops: list[tuple[object, tuple[float, float]]] = []
            if current.node == "S":
                candidate_stops.extend(
                    (node, self._grid_point(node)) for node in start_connectors
                )
            elif isinstance(current.node, tuple):
                for dx, dy in directions:
                    neighbor = (current.node[0] + dx, current.node[1] + dy)
                    if not (
                        0 <= neighbor[0] < self.base_planner.nx
                        and 0 <= neighbor[1] < self.base_planner.ny
                    ):
                        continue
                    point = self._grid_point(neighbor)
                    if allowed(point):
                        candidate_stops.append((neighbor, point))
            if current.node != "G" and direct_goal_ok(current_point):
                candidate_stops.append(("G", (float(goal[0]), float(goal[1]))))

            for next_node, next_point in candidate_stops:
                if not exact_target:
                    edge_length = float(
                        np.linalg.norm(
                            np.asarray(next_point, dtype=float) - current_point
                        )
                    )
                    entry = first_circle_entry_distance(
                        Polyline.from_vertices(
                            np.asarray([current.point, next_point], dtype=float)
                        ),
                        target,
                        target_radius_m,
                    )
                    if entry is not None and (
                        next_node != "G" or entry < edge_length - 1e-6
                    ):
                        continue
                (
                    edge_energy,
                    capacities,
                    next_theta,
                    next_peak,
                ) = self._edge_data(
                    current.point,
                    next_point,
                    current.theta_end_s,
                )
                if next_peak > self.max_expected_outage_s + 1e-9:
                    continue
                if current.energy_J + edge_energy > energy_limit_J + 1e-9:
                    continue
                if current.cache_bits > 1e-9:
                    action_start_abs = start_time_s + current.time_s
                    available = []
                    for sector_index, capacity in enumerate(capacities):
                        rate = (
                            capacity
                            / max(
                                np.linalg.norm(
                                    np.asarray(next_point, dtype=float)
                                    - current_point
                                )
                                / self.speed_m_s,
                                1e-12,
                            )
                        )
                        if rate <= 0:
                            occupation_stop = (
                                action_start_abs
                                + np.linalg.norm(
                                    np.asarray(next_point, dtype=float)
                                    - current_point
                                )
                                / self.speed_m_s
                            )
                        else:
                            occupation_stop = action_start_abs + min(
                                current.cache_bits / rate,
                                np.linalg.norm(
                                    np.asarray(next_point, dtype=float)
                                    - current_point
                                )
                                / self.speed_m_s,
                            )
                        conflict = any(
                            min(occupation_stop, reserved_stop)
                            > max(action_start_abs, reserved_start) + 1e-9
                            for reserved_start, reserved_stop in reservations.get(
                                sector_index, ()
                            )
                        )
                        if not conflict:
                            available.append((capacity, -sector_index, sector_index))
                    if not available:
                        continue
                    _capacity, _tie, sector_id = max(available)
                    capacity = capacities[sector_id]
                    uploaded = min(current.cache_bits, capacities[sector_id])
                else:
                    sector_id = None
                    uploaded = 0.0
                child_cache = current.cache_bits - uploaded
                length = float(
                    np.linalg.norm(
                        np.asarray(next_point, dtype=float) - current_point
                    )
                )
                child_time = current.time_s + length / self.speed_m_s
                if start_time_s + child_time > time_limit_s + 1e-9:
                    continue
                start_action_time = start_time_s + current.time_s
                action = MovementAction(
                    start_m=current.point,
                    stop_m=next_point,
                    length_m=length,
                    start_time_s=start_action_time,
                    stop_time_s=start_action_time + length / self.speed_m_s,
                )
                child = add_label(
                    node=next_node,
                    point=next_point,
                    cache_bits=child_cache,
                    energy_J=current.energy_J + edge_energy,
                    time_s=child_time,
                    theta_end_s=next_theta,
                    theta_peak_s=max(current.theta_peak_s, next_peak),
                    parent=current.serial,
                    action=action,
                    sector_id=sector_id,
                )
                if next_node == "G":
                    uploaded_total = initial_cache_bits - child_cache
                    if uploaded_total + 1e-9 >= min_service_bits:
                        if best_goal is None or child.energy_J < best_goal.energy_J - 1e-9:
                            best_goal = child
                    continue
                node_labels = active.setdefault(next_node, [])
                if any(
                    labels[other].energy_J <= child.energy_J + 1e-9
                    and labels[other].time_s <= child.time_s + 1e-9
                    and labels[other].theta_end_s <= child.theta_end_s + 1e-9
                    and labels[other].cache_bits <= child.cache_bits + 1e-9
                    for other in node_labels
                ):
                    labels.pop()
                    continue
                node_labels = [
                    other
                    for other in node_labels
                    if not (
                        child.energy_J <= labels[other].energy_J + 1e-9
                        and child.time_s <= labels[other].time_s + 1e-9
                        and child.theta_end_s <= labels[other].theta_end_s + 1e-9
                        and child.cache_bits <= labels[other].cache_bits + 1e-9
                    )
                ]
                node_labels.append(child.serial)
                if len(node_labels) > max_labels_per_node:
                    node_labels.sort(
                        key=lambda index: (
                            labels[index].energy_J,
                            labels[index].cache_bits,
                            labels[index].theta_end_s,
                        )
                    )
                    node_labels = node_labels[:max_labels_per_node]
                active[next_node] = node_labels
                distance_goal = float(
                    np.linalg.norm(goal - np.asarray(next_point, dtype=float))
                )
                heapq.heappush(
                    frontier,
                    (
                        child.energy_J + distance_goal * self.energy_per_m,
                        child.energy_J,
                        child.serial,
                    ),
                )

        if best_goal is None:
            return self._failure(
                "BUDGET_EXHAUSTED" if exhausted else "NO_PATH",
                corridor_m,
                initial_cache_bits,
                expansions=expansions,
                budget_exhausted=exhausted,
            )
        chain: list[_MapLabel] = []
        cursor = best_goal.serial
        while labels[cursor].parent is not None:
            chain.append(labels[cursor])
            cursor = int(labels[cursor].parent)
        chain.reverse()
        return MapServiceLegResult(
            status="OK",
            actions=tuple(label.action for label in chain if label.action is not None),
            sector_ids=tuple(label.sector_id for label in chain),
            energy_J=best_goal.energy_J,
            time_s=best_goal.time_s,
            theta_end_s=best_goal.theta_end_s,
            theta_peak_s=best_goal.theta_peak_s,
            initial_cache_bits=float(initial_cache_bits),
            final_cache_bits=best_goal.cache_bits,
            uploaded_bits=float(initial_cache_bits - best_goal.cache_bits),
            expansions=expansions,
            corridor_m=float(corridor_m),
            budget_exhausted=False,
        )

    @staticmethod
    def _failure(
        status: str,
        corridor_m: float,
        initial_cache_bits: float,
        *,
        expansions: int = 0,
        budget_exhausted: bool = False,
    ) -> MapServiceLegResult:
        return MapServiceLegResult(
            status=status,
            actions=(),
            sector_ids=(),
            energy_J=math.inf,
            time_s=math.inf,
            theta_end_s=math.nan,
            theta_peak_s=math.nan,
            initial_cache_bits=float(initial_cache_bits),
            final_cache_bits=float(initial_cache_bits),
            uploaded_bits=0.0,
            expansions=expansions,
            corridor_m=float(corridor_m),
            budget_exhausted=budget_exhausted,
        )


def _base_actions_service(
    radio,
    actions: tuple[MovementAction, ...],
    *,
    initial_cache_bits: float,
) -> tuple[float, tuple[int | None, ...], tuple[float, ...]]:
    queue = float(initial_cache_bits)
    sectors: list[int | None] = []
    capacities: list[float] = []
    for action in actions:
        if queue <= 1e-9:
            sectors.append(None)
            capacities.append(0.0)
            continue
        start = np.asarray(action.start_m, dtype=float)
        stop = np.asarray(action.stop_m, dtype=float)
        lower_snr, _upper_snr = radio.sector_snr_bounds_along_segment(start, stop)
        sector_capacity = (
            radio.rate_bps(lower_snr)
            * (action.stop_time_s - action.start_time_s)
        )
        sector_index = int(np.argmax(sector_capacity))
        capacity = float(sector_capacity[sector_index])
        uploaded = min(queue, capacity)
        queue -= uploaded
        sectors.append(sector_index)
        capacities.append(capacity)
    return queue, tuple(sectors), tuple(capacities)


def _plan_service_aware_closed_task_route_once(
    *,
    base_planner: RiskAwareGridPlanner,
    service_planner: CorridorMapServicePlanner,
    depot_xy_m,
    task_xy_m,
    task_ids,
    payload_bits,
    acceptance_radius_m: float,
    buffer_limit_bits: int,
    corridor_widths_m=(50.0, 100.0, 200.0),
    max_expansions_per_search: int = 20_000,
    deadline_s: float = 1000.0,
    energy_limit_J: float = 500_000.0,
    reserved_sector_intervals=None,
    preupload_fraction: float = 0.0,
    planning_stats: dict | None = None,
) -> dict:
    """Plan a closed six-task-style route while carrying conditional cache Q."""
    speed = float(base_planner.speed_m_s)
    preupload_fraction = float(np.clip(preupload_fraction, 0.0, 1.0))
    current = np.asarray(depot_xy_m, dtype=float)
    queue = 0.0
    theta = 0.0
    cumulative_length = 0.0
    all_actions: list[MovementAction] = []
    collection_distances: list[float] = []
    leg_records = []
    fallback_count = 0

    def choose_leg(target, payload, *, exact, radius):
        nonlocal queue, theta, cumulative_length, current, fallback_count
        required = queue if exact else max(
            0.0,
            queue + float(payload) - buffer_limit_bits,
            preupload_fraction * queue,
        )
        if planning_stats is not None:
            planning_stats["base_astar_calls"] = (
                planning_stats.get("base_astar_calls", 0) + 1
            )
        base_leg = base_planner.plan_leg(
            current,
            target,
            target_radius_m=radius,
            exact_target=exact,
            start_time_s=cumulative_length / speed,
        )
        base_queue, base_sectors, base_capacities = _base_actions_service(
            service_planner.radio,
            base_leg.actions,
            initial_cache_bits=queue,
        )
        base_uploaded = queue - base_queue
        chosen = None
        chosen_queue = base_queue
        chosen_sectors = base_sectors
        chosen_capacities = base_capacities
        fallback_reason = None
        if base_uploaded + 1e-9 < required:
            fallback_reason = "BASE_PATH_SERVICE_DEFICIT"
            for corridor_m in corridor_widths_m:
                if planning_stats is not None:
                    planning_stats["qaware_astar_attempts"] = (
                        planning_stats.get("qaware_astar_attempts", 0) + 1
                    )
                result = service_planner.plan_leg(
                    base_leg,
                    start_time_s=cumulative_length / speed,
                    initial_cache_bits=queue,
                    initial_theta_s=theta,
                    min_service_bits=required,
                    target_m=target,
                    target_radius_m=radius,
                    exact_target=exact,
                    corridor_m=corridor_m,
                    max_expansions=max_expansions_per_search,
                    time_limit_s=deadline_s,
                    energy_limit_J=(
                        energy_limit_J
                        - cumulative_length * service_planner.energy_per_m
                    ),
                    reserved_sector_intervals=reserved_sector_intervals,
                )
                if result.status == "OK":
                    if planning_stats is not None:
                        planning_stats["qaware_astar_successes"] = (
                            planning_stats.get("qaware_astar_successes", 0)
                            + 1
                        )
                    chosen = result
                    chosen_queue = result.final_cache_bits
                    chosen_sectors = result.sector_ids
                    chosen_capacities = tuple()
                    fallback_count += 1
                    break
            if chosen is None:
                raise RuntimeError("service-aware resource search failed")
        actions = (
            base_leg.actions
            if chosen is None
            else tuple(chosen.actions)
        )
        if not actions:
            raise RuntimeError("chosen leg contains no actions")
        polyline = Polyline.from_vertices(
            np.asarray(
                [actions[0].start_m] + [action.stop_m for action in actions],
                dtype=float,
            )
        )
        risk = g2a_continuous_risk(
            service_planner.radio,
            polyline,
            speed_m_s=speed,
            stable_threshold=service_planner.stable_outage_threshold,
            max_expected_outage_s=service_planner.max_expected_outage_s,
            initial_theta_s=theta,
        )
        length = float(sum(action.length_m for action in actions))
        if chosen is not None:
            length = float(chosen.energy_J / service_planner.energy_per_m)
            queue = chosen.final_cache_bits
        else:
            queue = chosen_queue
        if (
            cumulative_length + length
        ) * service_planner.energy_per_m > energy_limit_J + 1e-6:
            raise RuntimeError("service-aware route exceeds the energy limit")
        if (cumulative_length + length) / speed > deadline_s + 1e-9:
            raise RuntimeError("service-aware route exceeds the deadline")
        if not exact:
            queue += float(payload)
            if queue > buffer_limit_bits + 1e-6:
                raise RuntimeError("conditional cache violates buffer bound")
            collection_distances.append(cumulative_length + length)
        elif queue > 1e-6:
            raise RuntimeError("return leg did not clear the cache")
        theta = float(risk["final_theta_s"])
        cumulative_length += length
        current = np.asarray(actions[-1].stop_m, dtype=float)
        all_actions.extend(actions)
        leg_records.append(
            {
                "fallback_reason": fallback_reason,
                "fallback_used": chosen is not None,
                "entry_distance_m": length,
                "queue_pre_bits": float(chosen_queue if chosen is None else chosen.initial_cache_bits),
                "queue_post_bits": float(queue),
                "sector_ids": list(chosen_sectors),
                "fixed_capacities_bits": list(chosen_capacities),
                "theta_peak_s": float(risk["max_theta_s"]),
                "theta_end_s": float(risk["final_theta_s"]),
            }
        )

    for task_id in task_ids:
        choose_leg(
            np.asarray(task_xy_m[int(task_id)], dtype=float),
            payload_bits[int(task_id)],
            exact=False,
            radius=acceptance_radius_m,
        )
    choose_leg(
        np.asarray(depot_xy_m, dtype=float),
        0,
        exact=True,
        radius=0.0,
    )
    geometry_points = np.asarray(
        [all_actions[0].start_m] + [action.stop_m for action in all_actions],
        dtype=float,
    )
    return {
        "task_ids": [int(value) for value in task_ids],
        "actions": tuple(all_actions),
        "points_m": geometry_points,
        "geometry_points_m": geometry_points,
        "collection_distances_m": collection_distances,
        "legs": leg_records,
        "fallback_count": fallback_count,
        "preupload_fraction": preupload_fraction,
        "final_cache_bits": queue,
        "theta_end_s": theta,
    }


def plan_service_aware_closed_task_route(
    *,
    base_planner: RiskAwareGridPlanner,
    service_planner: CorridorMapServicePlanner,
    depot_xy_m,
    task_xy_m,
    task_ids,
    payload_bits,
    acceptance_radius_m: float,
    buffer_limit_bits: int,
    corridor_widths_m=(50.0, 100.0, 200.0),
    max_expansions_per_search: int = 20_000,
    deadline_s: float = 1000.0,
    energy_limit_J: float = 500_000.0,
    reserved_sector_intervals=None,
    planning_stats: dict | None = None,
) -> dict:
    """Plan a route; retry earlier-leg preupload when later service fails."""
    errors = []
    for retry_index, fraction in enumerate((0.0, 0.5, 1.0)):
        try:
            if planning_stats is not None:
                planning_stats["route_planning_attempts"] = (
                    planning_stats.get("route_planning_attempts", 0) + 1
                )
            result = _plan_service_aware_closed_task_route_once(
                base_planner=base_planner,
                service_planner=service_planner,
                depot_xy_m=depot_xy_m,
                task_xy_m=task_xy_m,
                task_ids=task_ids,
                payload_bits=payload_bits,
                acceptance_radius_m=acceptance_radius_m,
                buffer_limit_bits=buffer_limit_bits,
                corridor_widths_m=corridor_widths_m,
                max_expansions_per_search=max_expansions_per_search,
                deadline_s=deadline_s,
                energy_limit_J=energy_limit_J,
                reserved_sector_intervals=reserved_sector_intervals,
                preupload_fraction=fraction,
                planning_stats=planning_stats,
            )
            result["feedback_retry_count"] = retry_index
            result["feedback_policy"] = (
                "D0_ONLY"
                if retry_index == 0
                else "PREUPLOAD_HALF"
                if retry_index == 1
                else "PREUPLOAD_ALL_AVAILABLE"
            )
            return result
        except RuntimeError as error:
            errors.append(str(error))
    raise RuntimeError(
        "service-aware closed-route planning failed after Phase-I retries: "
        + " | ".join(errors)
    )
