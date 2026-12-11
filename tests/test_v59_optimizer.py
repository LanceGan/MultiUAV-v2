"""Tests for the V5.9 bounded outer optimizer integration."""

from pathlib import Path

from v59.assignment import PartitionCandidate, load_assignment_config
from v59.optimizer import run_outer_ga


ROOT = Path(__file__).resolve().parents[1]


def test_outer_ga_integrates_proxy_and_inner_budget():
    task_ids = tuple(range(1, 7))
    coordinates = {
        task_id: (float(task_id * 100), float((task_id % 2) * 200))
        for task_id in task_ids
    }
    config = load_assignment_config(
        ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    )

    def evaluate(candidate: PartitionCandidate):
        return {
            "status": "FEASIBLE",
            "energy_J": float(candidate.proxy_cost),
            "makespan_s": 100.0,
        }

    progress_events = []
    result = run_outer_ga(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=2,
        energy_per_m=1.0,
        config=config,
        seed=17,
        evaluate_partition=evaluate,
        max_generations=2,
        max_inner_calls=5,
        local_candidates_max=2,
        progress_callback=progress_events.append,
    )
    assert 0 < result.inner_calls <= 5
    assert result.best_inner is not None
    assert result.best_partition is not None
    assert result.best_inner["energy_J"] == result.best_partition.proxy_cost
    assert len(result.history) <= 2
    assert result.feasible_archive
    assert len(result.feasible_archive) <= 3
    assert result.termination_reason in {
        "inner_budget_exhausted",
        "generation_budget_exhausted",
    }
    assert result.wall_time_s >= 0.0
    assert result.evaluated
    assert {
        "candidate_ordinal",
        "cumulative_inner_calls",
        "failure_reason",
        "source",
        "proxy_rank_all_unique",
    } <= set(result.evaluated[0])
    assert result.history
    assert {
        "unique_population_chromosomes",
        "duplicate_population_chromosome_rate",
        "operator_attempts",
        "operator_acceptances",
        "archive_routes_in_population",
        "immigrants_injected",
    } <= set(result.history[0])
    assert any(event["event"] == "candidate" for event in progress_events)
    assert any(event["event"] == "generation" for event in progress_events)


def test_outer_ga_enforces_equal_task_counts_without_warm_start():
    task_ids = tuple(range(1, 7))
    coordinates = {
        task_id: (float(task_id * 100), float((task_id % 2) * 200))
        for task_id in task_ids
    }
    config = load_assignment_config(
        ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    )

    def evaluate(candidate: PartitionCandidate):
        return {
            "status": "FEASIBLE",
            "energy_J": float(candidate.proxy_cost),
            "makespan_s": 100.0,
        }

    result = run_outer_ga(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=2,
        energy_per_m=1.0,
        config=config,
        seed=18,
        evaluate_partition=evaluate,
        max_generations=1,
        max_inner_calls=4,
        exact_route_size=True,
        local_candidates_max=2,
    )
    assert result.evaluated
    assert all(
        len(route) == 3
        for record in result.evaluated
        for route in record["routes"]
    )


def test_outer_ga_runs_phase_one_local_repair_after_failed_candidate():
    task_ids = tuple(range(1, 7))
    coordinates = {
        task_id: (float(task_id * 100), float((task_id % 2) * 200))
        for task_id in task_ids
    }
    config = load_assignment_config(
        ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    )

    def evaluate(_candidate: PartitionCandidate):
        return {"status": "INFEASIBLE", "energy_J": 100.0}

    result = run_outer_ga(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=2,
        energy_per_m=1.0,
        config=config,
        seed=19,
        evaluate_partition=evaluate,
        max_generations=1,
        max_inner_calls=6,
        exact_route_size=True,
        local_candidates_max=3,
    )
    assert any(
        record["source"] == "phase1_local" for record in result.evaluated
    )


def test_outer_ga_diversity_injection_reaches_new_cached_partitions():
    task_ids = tuple(range(1, 9))
    coordinates = {
        task_id: (float(task_id * 100), float((task_id % 3) * 150))
        for task_id in task_ids
    }
    config = load_assignment_config(
        ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    )

    def evaluate(candidate: PartitionCandidate):
        return {
            "status": "FEASIBLE",
            "energy_J": float(candidate.proxy_cost),
            "makespan_s": 100.0,
        }

    result = run_outer_ga(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=2,
        energy_per_m=1.0,
        config=config,
        seed=23,
        evaluate_partition=evaluate,
        max_generations=6,
        max_inner_calls=10,
        exact_route_size=True,
    )
    assert result.history[-1]["unique_cache_size"] > result.history[0]["unique_cache_size"]
    assert any(item["proxy_stagnation"] >= 1 for item in result.history)
