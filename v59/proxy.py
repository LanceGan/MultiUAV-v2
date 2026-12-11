"""Dual-radio-map surrogate cost for V5.9 outer GA ordering."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .radio import V59RadioMap


@dataclass(frozen=True)
class ProxyBreakdown:
    energy_J: float
    expected_outage_s: float
    a2g_capacity_bits: float
    payload_bits: float
    capacity_deficit_bits: float
    risk_penalty_J: float
    service_penalty_J: float
    deadline_penalty_J: float
    proxy_cost_J: float


class DualRadioMapRouteProxy:
    """Cheap route-order surrogate using both frozen radio maps.

    This is an ordering heuristic, not a feasibility or optimality certificate.
    """

    def __init__(
        self,
        radio: V59RadioMap,
        *,
        coordinates: Mapping[int, Sequence[float]],
        depot_xy: Sequence[float],
        payload_bits: Mapping[int, int],
        energy_per_m: float,
        speed_m_s: float,
        deadline_s: float,
        buffer_limit_bits: int,
        stable_outage_threshold: float,
        max_expected_outage_s: float,
        segment_sample_length_m: float = 500.0,
        risk_weight_J_per_s: float = 2000.0,
        risk_violation_penalty_J: float = 1_000_000.0,
        service_weight_J_per_MB: float = 1000.0,
    ):
        if segment_sample_length_m <= 0:
            raise ValueError("segment_sample_length_m must be positive")
        self.radio = radio
        self.coordinates = {
            int(task_id): np.asarray(value, dtype=float)
            for task_id, value in coordinates.items()
        }
        self.depot = np.asarray(depot_xy, dtype=float)
        self.payload_bits = {
            int(task_id): int(value) for task_id, value in payload_bits.items()
        }
        self.energy_per_m = float(energy_per_m)
        self.speed_m_s = float(speed_m_s)
        self.deadline_s = float(deadline_s)
        self.buffer_limit_bits = int(buffer_limit_bits)
        self.stable_outage_threshold = float(stable_outage_threshold)
        self.max_expected_outage_s = float(max_expected_outage_s)
        self.segment_sample_length_m = float(segment_sample_length_m)
        self.risk_weight = float(risk_weight_J_per_s)
        self.risk_violation_penalty = float(risk_violation_penalty_J)
        self.service_weight = float(service_weight_J_per_MB)
        self._cache: dict[tuple[int, ...], ProxyBreakdown] = {}
        self._edge_cache: dict[tuple[int, int], tuple[float, float, float, float]] = {}

    def _leg_metrics(
        self,
        source_id: int,
        target_id: int,
    ) -> tuple[float, float, float, float]:
        key = (int(source_id), int(target_id))
        cached = self._edge_cache.get(key)
        if cached is not None:
            return cached
        start = self.depot if source_id == 0 else self.coordinates[source_id]
        stop = self.depot if target_id == 0 else self.coordinates[target_id]
        length = float(np.linalg.norm(stop - start))
        duration = length / self.speed_m_s
        energy = length * self.energy_per_m
        capacity = 0.0
        expected_outage = 0.0
        subdivisions = max(1, int(math.ceil(length / self.segment_sample_length_m)))
        for index in range(subdivisions):
            left = start + (stop - start) * index / subdivisions
            midpoint = start + (stop - start) * (index + 0.5) / subdivisions
            right = start + (stop - start) * (index + 1) / subdivisions
            samples = np.vstack([left, midpoint, right])
            snr = self.radio.sector_snr_many(samples)
            outage = self.radio.g2a_outage_many(samples)
            rates = self.radio.rate_bps(snr).max(axis=1)
            piece_length = length / subdivisions
            capacity += (
                piece_length
                * (rates[0] + 4.0 * rates[1] + rates[2])
                / 6.0
                / self.speed_m_s
            )
            expected_outage += (
                piece_length
                * (outage[0] + 4.0 * outage[1] + outage[2])
                / 6.0
                / self.speed_m_s
            )
        result = (
            float(energy),
            float(duration),
            float(capacity),
            float(expected_outage),
        )
        self._edge_cache[key] = result
        return result

    def explain(self, route: Sequence[int]) -> ProxyBreakdown:
        route = tuple(int(task_id) for task_id in route)
        if not route:
            raise ValueError("route proxy requires a nonempty route")
        cached = self._cache.get(route)
        if cached is not None:
            return cached
        if any(task_id not in self.coordinates for task_id in route):
            raise KeyError("route contains an unknown task ID")

        energy = 0.0
        duration = 0.0
        capacity_bits = 0.0
        expected_outage_s = 0.0
        source_id = 0
        for task_id in route:
            leg_energy, leg_duration, leg_capacity, leg_outage = self._leg_metrics(
                source_id, task_id
            )
            energy += leg_energy
            duration += leg_duration
            capacity_bits += leg_capacity
            expected_outage_s += leg_outage
            source_id = task_id
        leg_energy, leg_duration, leg_capacity, leg_outage = self._leg_metrics(
            source_id, 0
        )
        energy += leg_energy
        duration += leg_duration
        capacity_bits += leg_capacity
        expected_outage_s += leg_outage
        payload_bits = float(sum(self.payload_bits[task_id] for task_id in route))
        deficit_bits = max(0.0, payload_bits - capacity_bits)
        risk_penalty = self.risk_weight * expected_outage_s
        if expected_outage_s > self.max_expected_outage_s:
            risk_penalty += self.risk_violation_penalty
        service_penalty = (
            deficit_bits / 8_000_000.0 * self.service_weight
        )
        deadline_penalty = (
            max(0.0, duration - self.deadline_s) * 10_000.0
        )
        if any(self.payload_bits[task_id] > self.buffer_limit_bits for task_id in route):
            service_penalty += self.risk_violation_penalty
        breakdown = ProxyBreakdown(
            energy_J=float(energy),
            expected_outage_s=float(expected_outage_s),
            a2g_capacity_bits=float(capacity_bits),
            payload_bits=float(payload_bits),
            capacity_deficit_bits=float(deficit_bits),
            risk_penalty_J=float(risk_penalty),
            service_penalty_J=float(service_penalty),
            deadline_penalty_J=float(deadline_penalty),
            proxy_cost_J=float(
                energy + risk_penalty + service_penalty + deadline_penalty
            ),
        )
        self._cache[route] = breakdown
        return breakdown

    def __call__(self, route: Sequence[int]) -> float:
        return self.explain(route).proxy_cost_J
