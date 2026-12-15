"""Tests for the continuous G2A resource MCO-A*."""

from __future__ import annotations

import numpy as np

from v59.micro_validation import Polyline, g2a_continuous_risk
from v59.resource_mcoa import (
    ResourceMCOAConfig,
    ResourceMCOAStarPlanner,
    resource_label_dominates,
)


class _SyntheticContinuousRadio:
    def __init__(self, outage_fn, max_m=40.0):
        self.x_m = np.arange(0.0, max_m + 0.1, 10.0)
        self.y_m = np.arange(0.0, max_m + 0.1, 10.0)
        self.grid_spacing_m = 10.0
        self._outage_fn = outage_fn

    def g2a_outage_many(self, points_m):
        points = np.atleast_2d(np.asarray(points_m, dtype=float))
        return np.asarray(
            [self._outage_fn(float(x), float(y)) for x, y in points],
            dtype=float,
        )


def _planner(
    outage_fn,
    *,
    max_theta=5.0,
    energy_per_m=2.0,
    max_m=40.0,
    max_expansions=100_000,
    max_labels_per_node=256,
):
    return ResourceMCOAStarPlanner(
        _SyntheticContinuousRadio(outage_fn, max_m=max_m),
        config=ResourceMCOAConfig(
            step_m=10.0,
            speed_m_s=20.0,
            energy_per_m=energy_per_m,
            stable_outage_threshold=0.5,
            max_contiguous_outage_s=max_theta,
            max_expansions=max_expansions,
            max_labels_per_node=max_labels_per_node,
        ),
    )


def test_resource_mcoa_zero_risk_uses_distance_as_energy_cost():
    planner = _planner(lambda x, y: 0.0, energy_per_m=2.0)
    leg = planner.plan_leg(
        (0.0, 0.0),
        (30.0, 30.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible
    assert abs(leg.length_m - (30.0**2 + 30.0**2) ** 0.5) < 1e-6
    assert abs(leg.energy_J - 2.0 * leg.length_m) < 1e-6
    assert leg.theta_peak_s == 0.0


def test_resource_mcoa_rejects_edge_when_peak_exceeds_theta_limit():
    planner = _planner(lambda x, y: 0.9, max_theta=1.0)
    leg = planner.plan_leg(
        (0.0, 0.0),
        (10.0, 0.0),
        target_radius_m=0.0,
        exact_target=True,
        initial_theta_s=0.8,
    )
    assert not leg.feasible
    assert leg.status in {"NOT_FOUND", "INFEASIBLE"}


def test_resource_mcoa_carries_theta_between_task_legs():
    def outage(x, y):
        return 0.8 if x <= 20.0 and y <= 2.0 else 0.0

    planner = _planner(outage, max_theta=1.1)
    route = planner.plan_closed_route(
        depot_xy_m=(0.0, 0.0),
        task_xy_m={1: (10.0, 0.0), 2: (20.0, 0.0)},
        task_ids=(1, 2),
        acceptance_radius_m=1.0,
    )
    legs = route["legs"]
    assert legs
    assert abs(legs[1]["theta_in_s"] - legs[0]["theta_out_s"]) < 1e-9
    assert all(
        float(leg["theta_peak_s"]) <= 1.1 + 1e-9 for leg in legs
    )


def test_resource_mcoa_detours_around_high_outage_corridor():
    def outage(x, y):
        if 5.0 < x < 35.0 and 15.0 < y < 25.0:
            return 0.9
        return 0.0

    planner = _planner(outage, max_theta=0.8)
    leg = planner.plan_leg(
        (0.0, 20.0),
        (40.0, 20.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible
    assert leg.length_m > 40.0
    assert leg.theta_peak_s <= 0.8 + 1e-9


def test_resource_mcoa_prefers_shorter_high_risk_path_when_still_feasible():
    def outage(x, y):
        if 5.0 < x < 35.0 and 15.0 < y < 25.0:
            return 0.9
        return 0.0

    planner = _planner(outage, max_theta=1.2)
    leg = planner.plan_leg(
        (0.0, 20.0),
        (40.0, 20.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible
    assert abs(leg.length_m - 40.0) < 1e-6
    assert 0.0 < leg.theta_peak_s <= 1.2 + 1e-9


def test_resource_mcoa_keeps_energy_theta_tradeoff_labels():
    # Cheap/high-Theta and expensive/low-Theta labels must both remain.
    assert not resource_label_dominates(10.0, 4.0, 12.0, 2.0)
    assert not resource_label_dominates(12.0, 2.0, 10.0, 4.0)
    # A label that is no worse in both resources strictly dominates.
    assert resource_label_dominates(10.0, 2.0, 12.0, 3.0)


def test_resource_mcoa_rejects_temporary_peak_even_if_edge_recovers():
    def outage(x, y):
        return 0.9 if x < 6.0 else 0.0

    planner = _planner(outage, max_theta=0.2)
    risk = planner._risk_for_segment(
        (0.0, 0.0),
        (10.0, 0.0),
        initial_theta_s=0.1,
    )
    assert risk["final_theta_s"] == 0.0
    assert risk["peak_theta_s"] > 0.2
    assert not risk["feasible"]


def test_resource_mcoa_matches_exhaustive_small_grid_reference():
    def outage(x, y):
        if 5.0 < x < 15.0 and 5.0 < y < 15.0:
            return 0.9
        return 0.0

    planner = _planner(outage, max_theta=0.3, max_m=20.0)
    start = (0.0, 10.0)
    target = (20.0, 10.0)
    leg = planner.plan_leg(
        start,
        target,
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible

    directions = (
        (-1, -1), (0, -1), (1, -1),
        (-1, 0), (1, 0),
        (-1, 1), (0, 1), (1, 1),
    )
    start_node = (0, 1)
    goal_node = (2, 1)
    best_length = float("inf")

    def visit(node, visited, length, theta):
        nonlocal best_length
        if length >= best_length - 1e-9:
            return
        if node == goal_node:
            best_length = length
            return
        current_point = np.asarray([node[0] * 10.0, node[1] * 10.0])
        for dx, dy in directions:
            neighbor = (node[0] + dx, node[1] + dy)
            if neighbor in visited or not (0 <= neighbor[0] <= 2 and 0 <= neighbor[1] <= 2):
                continue
            neighbor_point = np.asarray(
                [neighbor[0] * 10.0, neighbor[1] * 10.0]
            )
            risk = planner._risk_for_segment(
                current_point,
                neighbor_point,
                initial_theta_s=theta,
            )
            if not risk["feasible"]:
                continue
            edge_length = float(np.linalg.norm(neighbor_point - current_point))
            visit(
                neighbor,
                visited | {neighbor},
                length + edge_length,
                float(risk["final_theta_s"]),
            )

    visit(start_node, {start_node}, 0.0, 0.0)
    assert abs(leg.length_m - best_length) < 1e-6


def test_resource_mcoa_uses_multiple_legal_start_connectors():
    def outage(x, y):
        return 0.9 if x < 15.0 and abs(x - y) < 2.0 else 0.0

    planner = _planner(outage, max_theta=0.2)
    leg = planner.plan_leg(
        (5.0, 5.0),
        (30.0, 30.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible
    assert leg.start_connector_count >= 2


def test_resource_mcoa_stops_at_first_target_circle_entry():
    planner = _planner(lambda x, y: 0.0)
    leg = planner.plan_leg(
        (0.0, 10.0),
        (20.0, 10.0),
        target_radius_m=5.0,
        exact_target=False,
    )
    assert leg.feasible
    assert leg.first_entry_enforced
    assert abs(leg.points_m[-1][0] - 15.0) < 1e-6
    assert abs(leg.length_m - 15.0) < 1e-6


def test_resource_mcoa_start_inside_target_disk_is_absorbed_immediately():
    planner = _planner(lambda x, y: 0.0)
    leg = planner.plan_leg(
        (19.0, 10.0),
        (20.0, 10.0),
        target_radius_m=5.0,
        exact_target=False,
    )
    assert leg.feasible
    assert leg.first_entry_enforced
    assert leg.length_m == 0.0
    assert len(leg.actions) == 1


def test_cached_segment_profile_matches_direct_theta_composition():
    def outage(x, y):
        if 3.0 < x < 17.0:
            return 0.85
        if 22.0 < x < 28.0:
            return 0.7
        return 0.0

    planner = _planner(outage, max_theta=5.0)
    start = (0.0, 10.0)
    stop = (30.0, 10.0)
    cached = planner._risk_for_segment(
        start,
        stop,
        initial_theta_s=0.9,
    )
    direct = g2a_continuous_risk(
        planner.radio,
        Polyline.from_vertices(
            np.asarray([start, stop], dtype=float)
        ),
        speed_m_s=planner.config.speed_m_s,
        stable_threshold=planner.config.stable_outage_threshold,
        max_expected_outage_s=planner.config.max_contiguous_outage_s,
        initial_theta_s=0.9,
    )
    assert abs(cached["final_theta_s"] - direct["final_theta_s"]) < 1e-12
    assert abs(cached["max_theta_s"] - direct["max_theta_s"]) < 1e-12
    assert cached["feasible"] == direct["feasible"]


def test_weighted_feasibility_fallback_returns_nonoptimal_witness():
    class _BarrierRadio:
        def __init__(self):
            self.x_m = np.arange(0.0, 101.0, 10.0)
            self.y_m = np.arange(0.0, 101.0, 10.0)
            self.grid_spacing_m = 10.0

        def g2a_outage_many(self, points_m):
            points = np.atleast_2d(points_m)
            return np.asarray(
                [
                    0.9 if 4.0 < x < 80.0 and abs(y) < 12.0 else 0.0
                    for x, y in points
                ],
                dtype=float,
            )

    planner = ResourceMCOAStarPlanner(
        _BarrierRadio(),
        config=ResourceMCOAConfig(
            step_m=10.0,
            speed_m_s=20.0,
            energy_per_m=1.0,
            max_contiguous_outage_s=0.2,
            max_expansions=10,
            max_labels_per_node=128,
            feasible_fallback_weight=3.0,
        ),
    )
    leg = planner.plan_leg(
        (0.0, 0.0),
        (100.0, 0.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible
    assert leg.best_goal_found
    assert not leg.search_complete
    assert not leg.optimality_certified
    assert (
        leg.truncation_reason
        == "exact_search_truncated_weighted_fallback"
    )
