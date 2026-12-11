"""Tests for real-map corridor service-aware A*."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from v59.map_service_planner import (
    CorridorMapServicePlanner,
    _plan_service_aware_closed_task_route_once,
    plan_service_aware_closed_task_route,
)
from v59.path_planner import RiskAwareGridPlanner
from v59.radio import V59RadioMap


ROOT = Path(__file__).resolve().parents[1]
MB = 8_000_000


@pytest.fixture(scope="module")
def planners():
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    base = RiskAwareGridPlanner(radio, step_m=10.0, speed_m_s=20.0)
    service = CorridorMapServicePlanner(
        base,
        energy_per_m=8.915013334359898,
        stable_outage_threshold=0.5,
        max_expected_outage_s=5.0,
    )
    return base, service


def test_corridor_service_astar_reaches_exact_task_boundary(planners):
    base, service = planners
    target = (2100.0, 1700.0)
    base_leg = base.plan_leg(
        (2000.0, 1700.0),
        target,
        target_radius_m=10.0,
        exact_target=False,
    )
    result = service.plan_leg(
        base_leg,
        start_time_s=0.0,
        initial_cache_bits=0.0,
        min_service_bits=0.0,
        target_m=target,
        target_radius_m=10.0,
        exact_target=False,
        corridor_m=50.0,
        max_expansions=5_000,
    )
    assert result.status == "OK"
    assert result.actions
    assert np.linalg.norm(
        np.asarray(result.actions[-1].stop_m) - np.asarray(target)
    ) == pytest.approx(10.0, abs=0.2)
    assert result.theta_peak_s <= 5.0 + 1e-9
    for previous, current in zip(result.actions[:-1], result.actions[1:]):
        assert current.start_time_s == pytest.approx(previous.stop_time_s)
        assert current.start_m == pytest.approx(previous.stop_m)


def test_corridor_service_astar_tracks_cache_q(planners):
    base, service = planners
    target = (2100.0, 1700.0)
    base_leg = base.plan_leg(
        (2000.0, 1700.0),
        target,
        target_radius_m=10.0,
        exact_target=False,
    )
    result = service.plan_leg(
        base_leg,
        start_time_s=0.0,
        initial_cache_bits=2.0 * MB,
        min_service_bits=1.0 * MB,
        target_m=target,
        target_radius_m=10.0,
        exact_target=False,
        corridor_m=50.0,
        max_expansions=5_000,
    )
    assert result.status == "OK"
    assert result.uploaded_bits >= 1.0 * MB
    assert result.final_cache_bits == pytest.approx(
        2.0 * MB - result.uploaded_bits
    )
    assert any(sector is not None for sector in result.sector_ids)


def test_service_aware_closed_route_keeps_q_across_tasks(planners):
    base, service = planners
    task_xy = {
        1: (1679.0, 1576.0),
        2: (1039.0, 1493.0),
    }
    result = plan_service_aware_closed_task_route(
        base_planner=base,
        service_planner=service,
        depot_xy_m=(2000.0, 1700.0),
        task_xy_m=task_xy,
        task_ids=(1, 2),
        payload_bits={1: 190 * MB, 2: 225 * MB},
        acceptance_radius_m=10.0,
        buffer_limit_bits=500 * MB,
        corridor_widths_m=(50.0,),
        max_expansions_per_search=5_000,
    )
    assert result["actions"]
    assert len(result["collection_distances_m"]) == 2
    assert result["final_cache_bits"] == pytest.approx(0.0)
    assert result["theta_end_s"] <= 5.0 + 1e-9
    assert result["feedback_policy"] == "D0_ONLY"


def test_preupload_retry_policy_is_recorded(planners):
    base, service = planners
    task_xy = {1: (1679.0, 1576.0), 2: (1039.0, 1493.0)}
    result = _plan_service_aware_closed_task_route_once(
        base_planner=base,
        service_planner=service,
        depot_xy_m=(2000.0, 1700.0),
        task_xy_m=task_xy,
        task_ids=(1, 2),
        payload_bits={1: 190 * MB, 2: 225 * MB},
        acceptance_radius_m=10.0,
        buffer_limit_bits=500 * MB,
        corridor_widths_m=(50.0,),
        max_expansions_per_search=5_000,
        preupload_fraction=1.0,
    )
    assert result["preupload_fraction"] == 1.0
    assert np.linalg.norm(
        np.asarray(result["actions"][-1].stop_m) - np.asarray([2000.0, 1700.0])
    ) <= 1e-6


def test_corridor_service_astar_respects_conditional_sector_reservations(
    planners,
):
    base, service = planners
    target = (2100.0, 1700.0)
    base_leg = base.plan_leg(
        (2000.0, 1700.0),
        target,
        target_radius_m=10.0,
        exact_target=False,
    )
    allowed_sector = base.radio.query(2050.0, 1700.0).best_sector_id
    reservations = {
        sector_id: ((0.0, 100.0),)
        for sector_id in range(21)
        if sector_id != allowed_sector
    }
    result = service.plan_leg(
        base_leg,
        start_time_s=0.0,
        initial_cache_bits=0.5 * MB,
        min_service_bits=0.1 * MB,
        target_m=target,
        target_radius_m=10.0,
        exact_target=False,
        corridor_m=50.0,
        max_expansions=5_000,
        reserved_sector_intervals=reservations,
    )
    assert result.status == "OK"
    assert all(
        sector_id == allowed_sector
        for sector_id in result.sector_ids
        if sector_id is not None
    )
