"""Run full-fitness generational GA or PSO on the frozen V5.9 problem."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.assignment import load_assignment_config
from v59.full_fitness import (
    FullFitnessConfig,
    build_shared_initial_population,
    run_full_fitness_ga,
    run_full_fitness_pso,
)
from v59.inner_evaluator import evaluate_route_partition
from v59.parallel_eval import ParallelJointEvaluator
from v59.qaware_feedback import run_with_upload_feedback
from v59.proxy import DualRadioMapRouteProxy
from v59.radio import V59RadioMap
from v59.resource_mcoa import (
    QAwareResourceMCOAConfig,
    QAwareResourceMCOAStarPlanner,
)
from v59.scenario import load_task_scenarios


def _json_safe(value):
    import numpy as np

    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows, fieldnames=None):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames or list(rows[0]),
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            transformed = {}
            for key in writer.fieldnames:
                value = row.get(key)
                if isinstance(value, (list, tuple, dict)):
                    value = json.dumps(
                        _json_safe(value),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                transformed[key] = value
            writer.writerow(transformed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ga", "pso"), required=True)
    parser.add_argument("--uav-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--population-size", type=int, default=24)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--local-candidates", type=int, default=4)
    parser.add_argument("--local-period", type=int, default=5)
    parser.add_argument("--pso-n-opt", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--planner-mode",
        choices=(
            "service_aware",
            "risk_astar",
            "resource_mcoa",
            "qaware_resource_mcoa",
        ),
        default="qaware_resource_mcoa",
    )
    parser.add_argument("--disable-level2", action="store_true")
    parser.add_argument("--level1-max-expansions", type=int, default=10_000)
    parser.add_argument(
        "--level1-max-labels-per-node",
        type=int,
        default=128,
    )
    parser.add_argument("--level2-max-expansions", type=int, default=10_000)
    parser.add_argument(
        "--level2-max-labels-per-node",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--feasible-fallback-weight",
        type=float,
        default=1.0,
        help=(
            "heuristic weight for feasibility fallback after an exact "
            "budgeted search misses; 1.0 disables fallback"
        ),
    )
    parser.add_argument(
        "--max-full-evaluations",
        type=int,
        default=0,
        help="0 means no resource guard; otherwise stop as budget-truncated.",
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    algorithm_path = ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    map_manifest = ROOT / "configs/v59/radio_map_manifest.json"
    system = json.loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    scenario = scenarios.scenario_for_u(args.uav_count)
    task_ids = [task.task_id for task in scenario.tasks]
    coordinates = {
        task.task_id: (task.x_m, task.y_m) for task in scenario.tasks
    }
    radio = V59RadioMap.from_manifest(map_manifest, root=ROOT)
    proxy_config_path = ROOT / "configs/v59/formal_protocol.json"
    protocol = json.loads(proxy_config_path.read_text(encoding="utf-8"))
    proxy_config = protocol["dual_map_proxy"]
    proxy = DualRadioMapRouteProxy(
        radio,
        coordinates=coordinates,
        depot_xy=scenarios.depot_xy_m,
        payload_bits={
            task.task_id: task.payload_bits for task in scenario.tasks
        },
        energy_per_m=float(system["propulsion"]["e_cruise_J_m"]),
        speed_m_s=float(system["uav"]["cruise_speed_m_s"]),
        deadline_s=float(system["uav"]["deadline_s"]),
        buffer_limit_bits=int(system["data"]["buffer_capacity_bit"]),
        stable_outage_threshold=float(
            system["communication"]["stable_outage_probability_strictly_below"]
        ),
        max_expected_outage_s=float(
            system["communication"]["max_contiguous_expected_outage_s"]
        ),
        segment_sample_length_m=float(proxy_config["segment_sample_length_m"]),
        risk_weight_J_per_s=float(
            proxy_config["risk_weight_J_per_outage_s"]
        ),
        risk_violation_penalty_J=float(
            proxy_config["risk_violation_penalty_J"]
        ),
        service_weight_J_per_MB=float(
            proxy_config["service_weight_J_per_MB"]
        ),
    )
    genetic = replace(
        load_assignment_config(algorithm_path),
        population_size=args.population_size,
    )
    route_size = int(protocol["assignment"]["tasks_per_uav"])
    initial_population = build_shared_initial_population(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=scenarios.depot_xy_m,
        genetic_config=genetic,
        seed=args.seed,
        route_proxy_cost=proxy,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = (
        f"full-{args.method}-u{args.uav_count}-"
        f"n{args.population_size}-g{args.generations}-seed{args.seed}"
    )
    events_path = out_dir / f"{run_id}_events.jsonl"
    events_path.write_text("", encoding="utf-8")

    def progress(event):
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(_json_safe(event), ensure_ascii=False) + "\n"
            )
        if event["event"] == "candidate":
            print(
                "  candidate %04d | gen %02d | %-12s | status=%-10s | "
                "energy=%s | cache=%s | eval=%d"
                % (
                    event["candidate_ordinal"],
                    event["generation"],
                    event["source"],
                    event["status"],
                    (
                        "NA"
                        if event["energy_J"] is None
                        else "%.3f" % event["energy_J"]
                    ),
                    event["cache_hit"],
                    event["full_eval_id"],
                ),
                flush=True,
            )
        else:
            print(
                "  generation %02d | requests=%d | new eval=%d | "
                "feasible=%d | best=%s"
                % (
                    event["generation"],
                    event["evaluated_requests"],
                    event["new_full_evaluations"],
                    event["feasible_count"],
                    (
                        "NA"
                        if event["best_feasible_energy_J"] is None
                        else "%.3f J" % event["best_feasible_energy_J"]
                    ),
                ),
                flush=True,
            )

    config = FullFitnessConfig(
        population_size=args.population_size,
        generations=args.generations,
        elite_count=genetic.proxy_elites,
        tournament_size=genetic.tournament_size,
        crossover_probability=genetic.crossover_probability,
        mutation_probability=genetic.mutation_probability,
        swap_probability_given_mutation=genetic.swap_probability_given_mutation,
        local_candidates=args.local_candidates,
        local_period_generations=args.local_period,
        pso_n_opt=(
            args.local_period
            if args.pso_n_opt is None
            else args.pso_n_opt
        ),
        max_full_evaluations=(
            None if args.max_full_evaluations == 0 else args.max_full_evaluations
        ),
    )
    evaluator = ParallelJointEvaluator(
        root=ROOT,
        uav_count=args.uav_count,
        upload_interval_s=float(
            protocol["evaluation"]["edge_integration_substep_max_s"]
        ),
        service_lp_interval_s=float(
            protocol["evaluation"]["legacy_service_lp_interval_s"]
        ),
        workers=args.workers,
        planner_mode=args.planner_mode,
        allow_level2=not args.disable_level2,
        level1_max_expansions=args.level1_max_expansions,
        level1_max_labels_per_node=args.level1_max_labels_per_node,
        level2_max_expansions=args.level2_max_expansions,
        level2_max_labels_per_node=args.level2_max_labels_per_node,
        feasible_fallback_weight=args.feasible_fallback_weight,
    )
    started_at = time.perf_counter()
    try:
        runner = run_full_fitness_ga if args.method == "ga" else run_full_fitness_pso
        result = runner(
            run_id=run_id,
            method=args.method,
            task_ids=task_ids,
            coordinates=coordinates,
            depot_xy=scenarios.depot_xy_m,
            uav_count=args.uav_count,
            route_size=route_size,
            seed=args.seed,
            route_proxy_cost=proxy,
            evaluate_batch=evaluator.evaluate_many,
            genetic_config=genetic,
            config=config,
            initial_population=initial_population,
            progress_callback=progress,
        )
    finally:
        evaluator.close()

    refined_best = None
    if result.best_routes is not None:
        if args.planner_mode == "qaware_resource_mcoa":
            def evaluate_with_margins(service_margins):
                planner = QAwareResourceMCOAStarPlanner(
                    radio,
                    config=QAwareResourceMCOAConfig(
                        step_m=10.0,
                        speed_m_s=float(
                            system["uav"]["cruise_speed_m_s"]
                        ),
                        energy_per_m=float(
                            system["propulsion"]["e_cruise_J_m"]
                        ),
                        stable_outage_threshold=float(
                            system["communication"][
                                "stable_outage_probability_strictly_below"
                            ]
                        ),
                        max_contiguous_outage_s=float(
                            system["communication"][
                                "max_contiguous_expected_outage_s"
                            ]
                        ),
                        max_expansions=args.level1_max_expansions,
                        max_labels_per_node=args.level1_max_labels_per_node,
                        level2_max_expansions=args.level2_max_expansions,
                        level2_max_labels_per_node=(
                            args.level2_max_labels_per_node
                        ),
                        feasible_fallback_weight=(
                            args.feasible_fallback_weight
                        ),
                        buffer_limit_bits=int(
                            system["data"]["buffer_capacity_bit"]
                        ),
                        upload_interval_s=float(
                            protocol["evaluation"][
                                "edge_integration_substep_max_s"
                            ]
                        ),
                    ),
                    allow_level2=not args.disable_level2,
                    service_margin_bits_by_uav=service_margins,
                )
                return evaluate_route_partition(
                    radio,
                    scenarios,
                    system,
                    uav_count=args.uav_count,
                    routes=result.best_routes,
                    upload_interval_s=float(
                        protocol["evaluation"][
                            "edge_integration_substep_max_s"
                        ]
                    ),
                    service_lp_interval_s=float(
                        protocol["evaluation"][
                            "legacy_service_lp_interval_s"
                        ]
                    ),
                    planner_mode="qaware_resource_mcoa",
                    qaware_resource_mcoa_planner=planner,
                )

            certificate = run_with_upload_feedback(
                evaluate_with_margins,
                max_attempts=3,
            )
            refined_best = dict(certificate["inner"])
            refined_best["qaware_feedback"] = {
                "status": certificate["status"],
                "attempts": certificate["attempts"],
                "final_service_margins_bits": certificate[
                    "final_service_margins_bits"
                ],
            }
        else:
            refined_best = evaluate_route_partition(
                radio,
                scenarios,
                system,
                uav_count=args.uav_count,
                routes=result.best_routes,
                upload_interval_s=float(
                    protocol["evaluation"][
                        "edge_integration_substep_max_s"
                    ]
                ),
                service_lp_interval_s=float(
                    protocol["evaluation"][
                        "legacy_service_lp_interval_s"
                    ]
                ),
                planner_mode=args.planner_mode,
            )
    total_wall_time_s = time.perf_counter() - started_at
    candidates_path = out_dir / f"{run_id}_candidates.csv"
    candidate_fields = [
        "run_id",
        "method",
        "seed",
        "generation",
        "source",
        "sequence",
        "routes",
        "candidate_key",
        "proxy_score",
        "full_eval_requested",
        "cache_hit",
        "full_eval_executed",
        "full_eval_id",
        "status",
        "energy_J",
        "makespan_s",
        "failure_reason",
        "service_deficit_bits",
        "service_deficit_known",
        "max_contiguous_expected_outage_s",
        "minimum_safety_distance_m",
        "base_astar_calls",
        "qaware_astar_attempts",
        "qaware_astar_successes",
        "route_planning_attempts",
        "edge_hold_scheduling_calls",
        "edge_hold_greedy_trials",
        "collision_repair_attempts",
        "qaware_resource_mcoa_calls",
        "qaware_resource_mcoa_expansions",
        "qaware_resource_mcoa_triggers",
        "qaware_resource_mcoa_successes",
        "qaware_resource_mcoa_leg_attempts",
        "qaware_resource_mcoa_l1_search_failures",
        "qaware_resource_mcoa_l2_successes",
        "qaware_resource_mcoa_truncated_feasible_legs",
        "qaware_resource_mcoa_truncated_no_goal_legs",
        "qaware_resource_mcoa_heuristic_target_invalid",
        "qaware_leg_diagnostics",
        "qaware_feedback_attempts",
        "qaware_feedback_replans",
        "qaware_feedback_final_margins_bits",
        "qaware_level1_legs",
        "qaware_level2_legs",
        "qaware_positive_d_req_legs",
        "qaware_total_d_req_bits",
        "qaware_predicted_service_bits",
        "qaware_minimum_service_margin_bits",
        "payload_total_bits",
        "buffer_limit_bits",
        "peak_queue_bits",
        "final_queue_bits",
        "total_uploaded_bits",
        "timings_s",
        "evaluation_runtime_s",
        "selected_as_parent",
        "selected_as_pbest",
        "selected_as_gbest",
        "selected_as_elite",
    ]
    _write_csv(candidates_path, result.evaluated, candidate_fields)
    history_fields = [
        "generation",
        "evaluated_requests",
        "unique_evaluated_candidates",
        "duplicate_evaluation_rate",
        "population_size",
        "unique_population",
        "duplicate_population_rate",
        "new_full_evaluations",
        "new_cache_hits",
        "cumulative_full_evaluations",
        "cache_hits_cumulative",
        "feasible_count",
        "feasible_rate",
        "executed_feasible_count",
        "executed_feasible_rate",
        "best_feasible_energy_J",
        "elapsed_s",
        "inertia_weight",
        "local_attempts",
        "local_accepted",
        "qaware_trigger_candidates",
        "qaware_level2_successes",
        "qaware_leg_attempts",
        "qaware_l1_search_failures",
        "qaware_truncated_feasible_legs",
        "qaware_truncated_no_goal_legs",
        "qaware_feedback_replans",
        "qaware_minimum_service_margin_bits",
        "peak_queue_bits_max",
    ]
    history_path = out_dir / f"{run_id}_history.csv"
    _write_csv(history_path, result.history, history_fields)
    initial_hash = hashlib.sha256(
        json.dumps(
            [list(sequence) for sequence in initial_population],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    report = {
        "run_id": run_id,
        "method": args.method,
        "mode": "full-fitness-generational",
        "uav_count": args.uav_count,
        "seed": args.seed,
        "population_size": args.population_size,
        "generations": args.generations,
        "local_candidates": args.local_candidates,
        "local_period_generations": config.local_period_generations,
        "pso_n_opt": config.pso_n_opt,
        "workers": args.workers,
        "planner_mode": args.planner_mode,
        "allow_level2": not args.disable_level2,
        "level1_max_expansions": args.level1_max_expansions,
        "level1_max_labels_per_node": args.level1_max_labels_per_node,
        "level2_max_expansions": args.level2_max_expansions,
        "level2_max_labels_per_node": args.level2_max_labels_per_node,
        "feasible_fallback_weight": args.feasible_fallback_weight,
        "max_full_evaluations": config.max_full_evaluations,
        "full_evaluations": result.full_evaluations,
        "cache_hits": sum(bool(record["cache_hit"]) for record in result.evaluated),
        "termination_reason": result.termination_reason,
        "search_wall_time_s": result.wall_time_s,
        "total_wall_time_s": total_wall_time_s,
        "initial_population_hash": initial_hash,
        "engine_initial_population_hash": result.initial_population_hash,
        "initial_population": [list(sequence) for sequence in initial_population],
        "history": result.history,
        "evaluated": result.evaluated,
        "final_population": result.final_population,
        "best_routes": result.best_routes,
        "best_compact": result.best_inner,
        "best_energy_J": (
            None if result.best_inner is None else result.best_inner["energy_J"]
        ),
        "best_makespan_s": (
            None
            if result.best_inner is None
            else result.best_inner["makespan_s"]
        ),
        "refined_best": refined_best,
        "status": (
            "FEASIBLE" if refined_best is not None else "NO_FEASIBLE_FOUND"
        ),
        "source_sha256": {
            "system": _sha256(system_path),
            "tasks": _sha256(task_path),
            "algorithm": _sha256(algorithm_path),
            "map_manifest": _sha256(map_manifest),
            "protocol": _sha256(proxy_config_path),
        },
    }
    profile_path = out_dir / f"{run_id}_profile.json"
    profile_path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("V5.9 full-fitness run")
    print(
        "  method=%s U=%d population=%d generations=%d workers=%d"
        % (
            args.method,
            args.uav_count,
            args.population_size,
            args.generations,
            args.workers,
        )
    )
    print(
        "  full evaluations=%d cache hits=%d"
        % (result.full_evaluations, report["cache_hits"])
    )
    print("  status=%s" % report["status"])
    print("  best energy=%s J" % report["best_energy_J"])
    print("  profile=%s" % profile_path)
    print("  candidates=%s" % candidates_path)
    print("  history=%s" % history_path)
    print("  events=%s" % events_path)
    return 0 if report["status"] == "FEASIBLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
