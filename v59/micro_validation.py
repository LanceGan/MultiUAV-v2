"""Single-UAV closed-route micro validation for V5.9."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .radio import V59RadioMap
from .scenario import Task


@dataclass(frozen=True)
class Polyline:
    vertices_m: np.ndarray
    segment_lengths_m: np.ndarray
    cumulative_m: np.ndarray
    total_length_m: float

    @classmethod
    def from_vertices(cls, vertices_m) -> "Polyline":
        vertices = np.asarray(vertices_m, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 2:
            raise ValueError("polyline vertices must have shape [N,2], N>=2")
        lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
        if np.any(lengths <= 0):
            raise ValueError("polyline contains a zero-length segment")
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        return cls(
            vertices_m=vertices,
            segment_lengths_m=lengths,
            cumulative_m=cumulative,
            total_length_m=float(cumulative[-1]),
        )

    def points_at(self, distances_m) -> np.ndarray:
        distances = np.atleast_1d(np.asarray(distances_m, dtype=float))
        if np.any(distances < -1e-9) or np.any(
            distances > self.total_length_m + 1e-9
        ):
            raise ValueError("path distance outside polyline")
        distances = np.clip(distances, 0.0, self.total_length_m)
        segment = np.searchsorted(self.cumulative_m, distances, side="right") - 1
        segment = np.clip(segment, 0, len(self.segment_lengths_m) - 1)
        local = (
            distances - self.cumulative_m[segment]
        ) / self.segment_lengths_m[segment]
        starts = self.vertices_m[segment]
        deltas = np.diff(self.vertices_m, axis=0)[segment]
        return starts + local[:, None] * deltas

    def point_at(self, distance_m: float) -> np.ndarray:
        return self.points_at(distance_m)[0]


def first_circle_entry_distance(
    polyline: Polyline,
    center_m,
    radius_m: float,
) -> float | None:
    center = np.asarray(center_m, dtype=float)
    radius_sq = float(radius_m) ** 2
    for index, length in enumerate(polyline.segment_lengths_m):
        start = polyline.vertices_m[index]
        delta = polyline.vertices_m[index + 1] - start
        if np.dot(start - center, start - center) <= radius_sq:
            return float(polyline.cumulative_m[index])
        quadratic = float(np.dot(delta, delta))
        linear = float(2.0 * np.dot(start - center, delta))
        constant = float(np.dot(start - center, start - center) - radius_sq)
        discriminant = linear * linear - 4.0 * quadratic * constant
        if discriminant < 0:
            continue
        root = math.sqrt(max(discriminant, 0.0))
        candidates = [
            (-linear - root) / (2.0 * quadratic),
            (-linear + root) / (2.0 * quadratic),
        ]
        for parameter in sorted(candidates):
            if -1e-12 <= parameter <= 1.0 + 1e-12:
                parameter = min(max(parameter, 0.0), 1.0)
                probe = start + parameter * delta
                if np.dot(probe - center, probe - center) <= radius_sq + 1e-9:
                    return float(polyline.cumulative_m[index] + parameter * length)
    return None


def _grid_crossing_distances(
    polyline: Polyline,
    grid_spacing_m: float,
) -> np.ndarray:
    distances = list(polyline.cumulative_m)
    for index, segment_length in enumerate(polyline.segment_lengths_m):
        start = polyline.vertices_m[index]
        delta = polyline.vertices_m[index + 1] - start
        for axis in range(2):
            if np.isclose(delta[axis], 0.0):
                continue
            first_grid = math.ceil(min(start[axis], start[axis] + delta[axis]) / grid_spacing_m)
            last_grid = math.floor(max(start[axis], start[axis] + delta[axis]) / grid_spacing_m)
            for grid_index in range(first_grid, last_grid + 1):
                parameter = (grid_index * grid_spacing_m - start[axis]) / delta[axis]
                if 1e-12 < parameter < 1.0 - 1e-12:
                    distances.append(
                        float(polyline.cumulative_m[index] + parameter * segment_length)
                    )
    return np.asarray(sorted(set(distances)), dtype=float)


def _integrate_piecewise(
    function,
    polyline: Polyline,
    start_m: float,
    stop_m: float,
    grid_spacing_m: float,
    *,
    epsabs: float,
    epsrel: float,
) -> float:
    if stop_m <= start_m:
        return 0.0
    boundaries = _grid_crossing_distances(polyline, grid_spacing_m)
    boundaries = boundaries[(boundaries >= start_m) & (boundaries <= stop_m)]
    boundaries = np.unique(np.concatenate(([start_m], boundaries, [stop_m])))
    return float(
        sum(
            quad(
                function,
                float(left),
                float(right),
                epsabs=epsabs,
                epsrel=epsrel,
                limit=100,
            )[0]
            for left, right in zip(boundaries[:-1], boundaries[1:])
            if right > left
        )
    )


def _quadratic_from_samples(p0: float, pm: float, p1: float) -> tuple[float, float, float]:
    return (
        2.0 * p0 - 4.0 * pm + 2.0 * p1,
        -3.0 * p0 + 4.0 * pm - p1,
        p0,
    )


def _quadratic_roots(quadratic: float, linear: float, constant: float) -> list[float]:
    if abs(quadratic) <= 1e-14:
        if abs(linear) <= 1e-14:
            return []
        return [-constant / linear]
    discriminant = linear * linear - 4.0 * quadratic * constant
    if discriminant < 0:
        return []
    root = math.sqrt(max(discriminant, 0.0))
    return [
        (-linear - root) / (2.0 * quadratic),
        (-linear + root) / (2.0 * quadratic),
    ]


def _integrate_quadratic(coefficients, start: float, stop: float) -> float:
    quadratic, linear, constant = coefficients
    return (
        quadratic * (stop**3 - start**3) / 3.0
        + linear * (stop**2 - start**2) / 2.0
        + constant * (stop - start)
    )


def g2a_continuous_risk(
    radio: V59RadioMap,
    polyline: Polyline,
    *,
    speed_m_s: float,
    stable_threshold: float,
    max_expected_outage_s: float,
    initial_theta_s: float = 0.0,
) -> dict:
    if initial_theta_s < -1e-9:
        raise ValueError("initial theta must be nonnegative")
    theta = float(initial_theta_s)
    max_theta = float(initial_theta_s)
    peak_weak_interval_s = 0.0
    intervals = []
    grid_boundaries = _grid_crossing_distances(polyline, radio.grid_spacing_m)
    for left, right in zip(grid_boundaries[:-1], grid_boundaries[1:]):
        cell_length = right - left
        if cell_length <= 1e-12:
            continue
        midpoint = 0.5 * (left + right)
        points = polyline.points_at([left, midpoint, right])
        p0, pm, p1 = (float(value) for value in radio.g2a_outage_many(points))
        coefficients = _quadratic_from_samples(p0, pm, p1)
        relative_roots = [
            root
            for root in _quadratic_roots(
                coefficients[0],
                coefficients[1],
                coefficients[2] - stable_threshold,
            )
            if 1e-10 < root < 1.0 - 1e-10
        ]
        sub_boundaries = np.unique(
            np.concatenate(([0.0], np.asarray(relative_roots), [1.0]))
        )
        for relative_start, relative_stop in zip(
            sub_boundaries[:-1], sub_boundaries[1:]
        ):
            if relative_stop - relative_start <= 1e-12:
                continue
            local_midpoint = 0.5 * (relative_start + relative_stop)
            midpoint_outage = (
                coefficients[0] * local_midpoint**2
                + coefficients[1] * local_midpoint
                + coefficients[2]
            )
            if midpoint_outage < stable_threshold:
                theta = 0.0
                continue
            integral = cell_length * _integrate_quadratic(
                coefficients, relative_start, relative_stop
            )
            interval_outage_s = integral / speed_m_s
            theta += interval_outage_s
            max_theta = max(max_theta, theta)
            peak_weak_interval_s = max(peak_weak_interval_s, interval_outage_s)
            intervals.append(
                {
                    "start_s": (left + relative_start * cell_length) / speed_m_s,
                    "stop_s": (left + relative_stop * cell_length) / speed_m_s,
                    "length_s": (relative_stop - relative_start) * cell_length / speed_m_s,
                    "expected_outage_s": interval_outage_s,
                }
            )
    return {
        "max_theta_s": max_theta,
        "final_theta_s": theta,
        "peak_weak_interval_s": peak_weak_interval_s,
        "weak_intervals": intervals,
        "feasible": max_theta <= max_expected_outage_s + 1e-9,
    }


def validate_single_task_closed_route(
    radio: V59RadioMap,
    *,
    depot_xy_m,
    task: Task,
    system_config: dict,
) -> dict:
    depot = np.asarray(depot_xy_m, dtype=float)
    target = np.asarray([task.x_m, task.y_m], dtype=float)
    route = Polyline.from_vertices(np.asarray([depot, target, depot]))
    if np.linalg.norm(route.vertices_m[-1] - route.vertices_m[0]) > 1e-9:
        raise ValueError("validation route must be closed")

    speed = float(system_config["uav"]["cruise_speed_m_s"])
    deadline = float(system_config["uav"]["deadline_s"])
    energy_limit = float(system_config["uav"]["usable_propulsion_energy_J"])
    cruise_energy_per_m = float(system_config["propulsion"]["e_cruise_J_m"])
    buffer_limit_bits = int(system_config["data"]["buffer_capacity_bit"])
    stable_threshold = float(
        system_config["communication"]["stable_outage_probability_strictly_below"]
    )
    max_expected_outage_s = float(
        system_config["communication"]["max_contiguous_expected_outage_s"]
    )

    collection_distance = first_circle_entry_distance(
        route,
        target,
        float(system_config["scenario"]["task_acceptance_radius_m"]),
    )
    if collection_distance is None:
        raise ValueError("route never enters the task acceptance circle")

    collection_point = route.point_at(collection_distance)
    query = radio.query(float(collection_point[0]), float(collection_point[1]))
    association_index = radio.sector_ids.index(query.best_sector_id)

    def upload_density(distance_m: float) -> float:
        point = route.point_at(distance_m)
        snr = float(radio.sector_snr_many(point)[0, association_index])
        return float(radio.rate_bps(snr) / speed)

    total_capacity_bits = _integrate_piecewise(
        upload_density,
        route,
        collection_distance,
        route.total_length_m,
        radio.grid_spacing_m,
        epsabs=1e-6,
        epsrel=1e-10,
    )
    required_bits = float(task.payload_bits)
    buffer_feasible = task.payload_bits <= buffer_limit_bits
    upload_feasible = total_capacity_bits + 1e-6 >= required_bits
    if upload_feasible:
        clear_distance = brentq(
            lambda distance_m: (
                _integrate_piecewise(
                    upload_density,
                    route,
                    collection_distance,
                    distance_m,
                    radio.grid_spacing_m,
                    epsabs=1e-6,
                    epsrel=1e-10,
                )
                - required_bits
            ),
            collection_distance,
            route.total_length_m,
            xtol=1e-8,
        )
        uploaded_bits = required_bits
        remaining_bits = 0.0
    else:
        clear_distance = None
        uploaded_bits = total_capacity_bits
        remaining_bits = max(required_bits - total_capacity_bits, 0.0)

    g2a = g2a_continuous_risk(
        radio,
        route,
        speed_m_s=speed,
        stable_threshold=stable_threshold,
        max_expected_outage_s=max_expected_outage_s,
    )
    mission_time_s = route.total_length_m / speed
    energy_j = route.total_length_m * cruise_energy_per_m
    checks = {
        "closed_route": True,
        "single_task_collected": True,
        "buffer_limit": buffer_feasible,
        "a2g_uploads_full_payload": upload_feasible,
        "buffer_empty_on_return": remaining_bits <= 1e-6,
        "g2a_risk": g2a["feasible"],
        "deadline": mission_time_s <= deadline + 1e-9,
        "battery": energy_j <= energy_limit + 1e-9,
    }
    return {
        "validation_scope": "single UAV, one task, closed route, no hover, fixed A2G sector after collection",
        "task_id": task.task_id,
        "route_vertices_m": route.vertices_m.tolist(),
        "route_length_m": route.total_length_m,
        "mission_time_s": mission_time_s,
        "energy_J": energy_j,
        "collection_distance_m": collection_distance,
        "collection_time_s": collection_distance / speed,
        "payload_MB": task.payload_mb,
        "payload_bits": task.payload_bits,
        "collection_point_m": collection_point.tolist(),
        "collection_g2a_outage": query.g2a_outage_probability,
        "a2g_sector": query.best_sector_id,
        "a2g_sector_rate_at_collection_MB_s": query.best_rate_bps / 8_000_000,
        "uploaded_MB": uploaded_bits / 8_000_000,
        "remaining_buffer_MB": remaining_bits / 8_000_000,
        "buffer_clear_distance_m": clear_distance,
        "buffer_clear_time_s": (
            None if clear_distance is None else (clear_distance - collection_distance) / speed
        ),
        "g2a": g2a,
        "checks": checks,
        "feasible": all(checks.values()),
    }
