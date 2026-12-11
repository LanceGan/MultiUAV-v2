"""Continuous motion and multi-UAV separation checks for V5.9."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .micro_validation import Polyline


@dataclass(frozen=True)
class TimedPolyline:
    polyline: Polyline
    speed_m_s: float
    start_time_s: float = 0.0

    @property
    def end_time_s(self) -> float:
        return self.start_time_s + self.polyline.total_length_m / self.speed_m_s

    def point_at_time(self, time_s: float) -> np.ndarray:
        if time_s < self.start_time_s - 1e-9 or time_s > self.end_time_s + 1e-9:
            raise ValueError("time outside timed trajectory")
        distance = min(
            max((time_s - self.start_time_s) * self.speed_m_s, 0.0),
            self.polyline.total_length_m,
        )
        return self.polyline.point_at(distance)


def _segment_at_time(trajectory: TimedPolyline, time_s: float):
    distance = min(
        max((time_s - trajectory.start_time_s) * trajectory.speed_m_s, 0.0),
        trajectory.polyline.total_length_m,
    )
    index = min(
        int(np.searchsorted(trajectory.polyline.cumulative_m, distance, side="right") - 1),
        len(trajectory.polyline.segment_lengths_m) - 1,
    )
    index = max(index, 0)
    start = trajectory.polyline.vertices_m[index]
    delta = trajectory.polyline.vertices_m[index + 1] - start
    direction = delta / trajectory.polyline.segment_lengths_m[index]
    return start + direction * (distance - trajectory.polyline.cumulative_m[index]), direction


def minimum_separation(
    trajectory_a: TimedPolyline,
    trajectory_b: TimedPolyline,
    *,
    safety_distance_m: float,
    initial_exemption_s: float,
) -> dict:
    overlap_start = max(
        0.0,
        trajectory_a.start_time_s,
        trajectory_b.start_time_s,
        initial_exemption_s,
    )
    overlap_end = min(trajectory_a.end_time_s, trajectory_b.end_time_s)
    if overlap_end <= overlap_start:
        return {
            "minimum_distance_m": None,
            "time_at_minimum_s": None,
            "feasible": True,
            "overlap_start_s": overlap_start,
            "overlap_end_s": overlap_end,
        }

    times = {
        overlap_start,
        overlap_end,
        *(
            trajectory_a.start_time_s
            + trajectory_a.polyline.cumulative_m[:-1] / trajectory_a.speed_m_s
        ),
        *(
            trajectory_b.start_time_s
            + trajectory_b.polyline.cumulative_m[:-1] / trajectory_b.speed_m_s
        ),
    }
    times = sorted(time for time in times if overlap_start <= time <= overlap_end)
    minimum = math.inf
    minimum_time = overlap_start
    for left, right in zip(times[:-1], times[1:]):
        if right - left <= 1e-12:
            continue
        point_a, direction_a = _segment_at_time(trajectory_a, left)
        point_b, direction_b = _segment_at_time(trajectory_b, left)
        relative = point_a - point_b
        velocity = trajectory_a.speed_m_s * direction_a - trajectory_b.speed_m_s * direction_b
        velocity_sq = float(np.dot(velocity, velocity))
        if velocity_sq > 1e-18:
            tau = float(np.clip(-np.dot(relative, velocity) / velocity_sq, 0.0, right - left))
        else:
            tau = 0.0
        distance = float(np.linalg.norm(relative + velocity * tau))
        if distance < minimum:
            minimum = distance
            minimum_time = left + tau

    return {
        "minimum_distance_m": minimum,
        "time_at_minimum_s": minimum_time,
        "feasible": minimum + 1e-9 >= safety_distance_m,
        "overlap_start_s": overlap_start,
        "overlap_end_s": overlap_end,
    }
