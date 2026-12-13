"""Tests for full-fitness generational GA and PSO modes."""

from __future__ import annotations

from pathlib import Path

from v59.assignment import GeneticConfig, load_assignment_config
from v59.full_fitness import (
    FullFitnessConfig,
    build_shared_initial_population,
    fitness_key,
    run_full_fitness_ga,
    run_full_fitness_pso,
)
from v59.parallel_eval import compact_inner_result


ROOT = Path(__file__).resolve().parents[1]


def _genetic_config() -> GeneticConfig:
    return load_assignment_config(
        ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    )


def _fake_batch(batch):
    output = []
    for routes in batch:
        output.append(
            {
                "status": "FEASIBLE",
                "energy_J": float(sum(task for route in routes for task in route)),
                "makespan_s": 10.0,
                "checks": {
                    "g2a": True,
                    "separation": True,
                    "upload": True,
                    "deadline": True,
                    "battery": True,
                },
                "failure_reason": None,
                "service_deficit_bits": 0.0,
                "timings_s": {},
                "evaluation_runtime_s": 0.0,
            }
        )
    return output


def test_ga_and_pso_full_fitness_share_initial_pool_and_evaluate_all_children():
    task_ids = tuple(range(1, 9))
    coordinates = {
        task_id: (float(task_id * 10), float((task_id % 2) * 10))
        for task_id in task_ids
    }
    genetic = _genetic_config()

    def route_cost(route):
        return float(sum(route))

    initial = build_shared_initial_population(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        genetic_config=genetic,
        seed=23,
        route_proxy_cost=route_cost,
    )
    config = FullFitnessConfig(
        population_size=genetic.population_size,
        generations=1,
        local_candidates=0,
    )
    ga = run_full_fitness_ga(
        run_id="test-ga",
        method="ga",
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=4,
        route_size=2,
        seed=23,
        route_proxy_cost=route_cost,
        evaluate_batch=_fake_batch,
        genetic_config=genetic,
        config=config,
        initial_population=initial,
    )
    pso = run_full_fitness_pso(
        run_id="test-pso",
        method="pso",
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=4,
        route_size=2,
        seed=23,
        route_proxy_cost=route_cost,
        evaluate_batch=_fake_batch,
        genetic_config=genetic,
        config=config,
        initial_population=initial,
    )
    assert ga.initial_population_hash == pso.initial_population_hash
    assert len(ga.history) == 2
    assert len(pso.history) == 2
    assert ga.full_evaluations >= genetic.population_size
    assert pso.full_evaluations >= genetic.population_size
    assert ga.best_inner is not None
    assert pso.best_inner is not None
    assert all(
        record["full_eval_requested"] for record in ga.evaluated
    )
    assert all(
        record["full_eval_requested"] for record in pso.evaluated
    )
    assert len(pso.final_population) == genetic.population_size
    assert all(isinstance(record, dict) for record in pso.final_population)
    assert all(
        row["mean_pairwise_genome_distance"] is not None
        for row in ga.history
    )
    assert all(
        row["mean_pairwise_genome_distance"] is not None
        for row in pso.history
    )


def test_ga_full_fitness_uses_configured_local_period():
    task_ids = tuple(range(1, 9))
    coordinates = {
        task_id: (float(task_id * 10), float((task_id % 2) * 10))
        for task_id in task_ids
    }
    genetic = _genetic_config()

    def route_cost(route):
        return float(sum(route))

    result = run_full_fitness_ga(
        run_id="test-local-period",
        method="ga",
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=(0.0, 0.0),
        uav_count=4,
        route_size=2,
        seed=31,
        route_proxy_cost=route_cost,
        evaluate_batch=_fake_batch,
        genetic_config=genetic,
        config=FullFitnessConfig(
            population_size=genetic.population_size,
            generations=2,
            local_candidates=1,
            local_period_generations=2,
        ),
    )
    assert result.history[1]["local_attempts"] == 0
    assert result.history[2]["local_attempts"] >= 1


def test_unknown_service_deficit_is_not_ranked_as_zero():
    unknown_compact = compact_inner_result(
        {
            "status": "NOT_FOUND",
            "upload": {},
            "diagnostics": {},
        }
    )
    known_zero = {
        "status": "NOT_FOUND",
        "service_deficit_bits": 0.0,
        "service_deficit_known": True,
    }
    known_positive = {
        "status": "NOT_FOUND",
        "service_deficit_bits": 10.0,
        "service_deficit_known": True,
    }
    unknown = dict(unknown_compact)
    assert unknown["service_deficit_bits"] is None
    assert unknown["service_deficit_known"] is False
    assert fitness_key(known_zero) < fitness_key(known_positive)
    assert fitness_key(known_positive) < fitness_key(unknown)
