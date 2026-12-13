"""Tests for Level-1/Level-2 Q-aware resource MCO-A*."""

from __future__ import annotations

import numpy as np
import pytest

from v59.resource_mcoa import (
    QAwareResourceMCOAConfig,
    QAwareResourceMCOAStarPlanner,
)


MB = 8_000_000


class _SyntheticRadio:
    def __init__(self):
        self.x_m = np.arange(0.0, 21.0, 10.0)
        self.y_m = np.arange(0.0, 21.0, 10.0)
        self.grid_spacing_m = 10.0

    def g2a_outage_many(self, points_m):
        return np.zeros(len(np.atleast_2d(points_m)), dtype=float)


def _planner(
    *,
    allow_level2=True,
    max_theta=5.0,
    max_expansions=100_000,
    max_labels_per_node=256,
    level2_max_expansions=None,
    level2_max_labels_per_node=None,
    radio=None,
):
    def service_fn(action):
        midpoint_y = 0.5 * (action.start_m[1] + action.stop_m[1])
        megabytes = 50.0 if abs(midpoint_y - 10.0) < 1e-9 else 54.0
        return megabytes * MB, 0

    return QAwareResourceMCOAStarPlanner(
        radio or _SyntheticRadio(),
        config=QAwareResourceMCOAConfig(
            step_m=10.0,
            speed_m_s=20.0,
            energy_per_m=1.0,
            stable_outage_threshold=0.5,
            max_contiguous_outage_s=max_theta,
            max_expansions=max_expansions,
            max_labels_per_node=max_labels_per_node,
            level2_max_expansions=level2_max_expansions,
            level2_max_labels_per_node=level2_max_labels_per_node,
            buffer_limit_bits=500 * MB,
            upload_interval_s=0.05,
        ),
        service_fn=service_fn,
        allow_level2=allow_level2,
    )


def test_level1_keeps_short_path_when_service_is_sufficient():
    planner = _planner()
    leg = planner.plan_q_leg(
        (0.0, 10.0),
        (20.0, 10.0),
        target_radius_m=0.0,
        exact_target=True,
        initial_theta_s=0.0,
        initial_cache_bits=370 * MB,
        target_cache_bits=300 * MB,
    )
    assert leg.feasible
    assert leg.level == "LEVEL_1"
    assert not leg.qaware_triggered
    assert leg.length_m == 20.0
    assert leg.cache_out_bits == 270 * MB


def test_level2_detours_only_when_short_path_service_is_insufficient():
    planner = _planner()
    leg = planner.plan_q_leg(
        (0.0, 10.0),
        (20.0, 10.0),
        target_radius_m=0.0,
        exact_target=True,
        initial_theta_s=0.0,
        initial_cache_bits=450 * MB,
        target_cache_bits=300 * MB,
    )
    assert leg.feasible
    assert leg.level == "LEVEL_2"
    assert leg.qaware_triggered
    assert leg.length_m > 20.0
    assert leg.predicted_service_bits >= 150 * MB
    assert leg.cache_out_bits <= 300 * MB


def test_level1_only_reports_insufficient_service_without_detour():
    planner = _planner(allow_level2=False)
    leg = planner.plan_q_leg(
        (0.0, 10.0),
        (20.0, 10.0),
        target_radius_m=0.0,
        exact_target=True,
        initial_theta_s=0.0,
        initial_cache_bits=450 * MB,
        target_cache_bits=300 * MB,
    )
    assert not leg.feasible
    assert leg.status == "INSUFFICIENT_SERVICE"
    assert leg.qaware_triggered


def test_route_propagates_cache_across_task_collection_and_return():
    planner = _planner()
    plan = planner.plan_closed_route(
        depot_xy_m=(0.0, 10.0),
        task_xy_m={1: (10.0, 10.0), 2: (20.0, 10.0)},
        task_ids=(1, 2),
        acceptance_radius_m=1.0,
        payload_bits={1: 200 * MB, 2: 200 * MB},
    )
    assert plan["final_cache_bits"] == 0.0
    assert plan["qaware_trigger_count"] >= 1
    assert plan["qaware_success_count"] >= 1
    assert all(
        leg["cache_after_collection_bits"] <= 500 * MB + 1e-6
        for leg in plan["legs"]
    )


def test_qaware_energy_cache_tradeoff_labels_are_nondominated():
    planner = _planner()
    assert not planner._q_label_dominates(
        10.0,
        0.0,
        40.0,
        12.0,
        0.0,
        20.0,
    )
    assert not planner._q_label_dominates(
        12.0,
        0.0,
        20.0,
        10.0,
        0.0,
        40.0,
    )
    assert planner._q_label_dominates(
        10.0,
        0.0,
        20.0,
        12.0,
        0.0,
        30.0,
    )
    assert not planner._q_label_dominates(
        10.0,
        0.0,
        20.0,
        12.0,
        0.0,
        30.0,
        time_a=1.0,
        time_b=1.5,
    )


def test_level1_search_failure_does_not_trigger_level2(monkeypatch):
    class _HighOutageRadio(_SyntheticRadio):
        def g2a_outage_many(self, points_m):
            return np.full(len(np.atleast_2d(points_m)), 0.9)

    planner = _planner(radio=_HighOutageRadio(), max_theta=0.1)
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Level 2 must not run after a Level-1 search failure")

    monkeypatch.setattr(planner, "_plan_qaware_search", fail_if_called)
    leg = planner.plan_q_leg(
        (0.0, 10.0),
        (20.0, 10.0),
        target_radius_m=0.0,
        exact_target=True,
        initial_theta_s=0.0,
        initial_cache_bits=450 * MB,
        target_cache_bits=300 * MB,
    )
    assert not leg.feasible
    assert leg.level1_outcome == "SEARCH_FAILED"
    assert not leg.qaware_triggered
    assert not called


def test_closed_route_preserves_failed_leg_trigger_diagnostics():
    planner = _planner(allow_level2=False)
    plan = planner.plan_closed_route(
        depot_xy_m=(0.0, 10.0),
        task_xy_m={1: (10.0, 10.0), 2: (20.0, 10.0)},
        task_ids=(1, 2),
        acceptance_radius_m=0.0,
        payload_bits={1: 450 * MB, 2: 0},
    )
    assert plan["planning_status"] == "NOT_FOUND"
    assert plan["qaware_trigger_count"] == 1
    assert plan["qaware_success_count"] == 0
    assert len(plan["leg_diagnostics"]) == 3
    failed = plan["leg_diagnostics"][-1]
    assert failed["task_id"] is None
    assert failed["level1_outcome"] == "SERVICE_SHORT"
    assert failed["trigger_reason"] == "A2G_SERVICE_SHORT"
    assert failed["qaware_triggered"]


def test_level1_and_level2_budget_configuration_is_independent():
    planner = _planner(
        max_expansions=11,
        max_labels_per_node=13,
        level2_max_expansions=17,
        level2_max_labels_per_node=19,
    )
    assert planner.config.max_expansions == 11
    assert planner.config.max_labels_per_node == 13
    assert planner.config.effective_level2_max_expansions == 17
    assert planner.config.effective_level2_max_labels_per_node == 19
    assert planner._q_label_dominates(
        10.0,
        0.0,
        20.0,
        12.0,
        0.0,
        30.0,
        time_a=1.5,
        time_b=1.5,
    )
