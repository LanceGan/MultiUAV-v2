"""Tests for the V5.9-adapted Cao EEAP-PSO baseline."""

from __future__ import annotations

import math
from pathlib import Path

from v59.assignment import PartitionCandidate
from v59.cao_pso import EEAPPSOConfig, _decode_with_dp, run_cao_eeap_pso


ROOT = Path(__file__).resolve().parents[1]


def test_cao_pso_dp_decodes_all_tasks_into_requested_route_count():
    permutation = (1, 2, 3, 4, 5, 6)
    coordinates = {
        task_id: (float(task_id), float((task_id % 2) * 2))
        for task_id in permutation
    }

    def route_cost(route):
        points = [(0.0, 0.0), *(coordinates[task_id] for task_id in route), (0.0, 0.0)]
        return sum(
            math.dist(points[index], points[index + 1])
            for index in range(len(points) - 1)
        )

    candidate = _decode_with_dp(
        permutation,
        uav_count=2,
        route_size=None,
        route_proxy_cost=route_cost,
    )
    assert len(candidate.routes) == 2
    assert all(candidate.routes)
    assert sorted(task for route in candidate.routes for task in route) == list(
        permutation
    )


def test_cao_pso_enforces_shared_inner_budget_and_logs_progress():
    task_ids = tuple(range(1, 9))
    coordinates = {
        task_id: (float(task_id * 10), float((task_id % 2) * 10))
        for task_id in task_ids
    }
    config = EEAPPSOConfig(
        particles=6,
        iterations=4,
        n_opt=2,
        initial_full_candidates=2,
        ordinary_full_candidates=1,
        local_full_candidates=1,
        local_max_rounds=2,
    )
    progress = []

    def route_cost(route):
        return float(sum(route))

    def evaluate(candidate: PartitionCandidate):
        return {
            "status": "FEASIBLE",
            "energy_J": float(candidate.proxy_cost),
            "makespan_s": 100.0,
        }

    result = run_cao_eeap_pso(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=2,
        energy_per_m=1.0,
        seed=17,
        route_proxy_cost=route_cost,
        evaluate_partition=evaluate,
        config=config,
        max_inner_calls=5,
        route_size=4,
        progress_callback=progress.append,
    )
    assert result.inner_calls == 5
    assert result.termination_reason == "inner_budget_exhausted"
    assert result.best_inner is not None
    assert result.best_inner["status"] == "FEASIBLE"
    assert result.evaluated
    assert any(event["event"] == "candidate" for event in progress)
    assert any(event["event"] == "iteration" for event in progress)
    assert all(
        len(route) == 4
        for record in result.evaluated
        for route in record["routes"]
    )
