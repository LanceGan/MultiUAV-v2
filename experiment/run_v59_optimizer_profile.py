"""Run a bounded V5.9 R5 edge-hold GA scale profile."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.assignment import load_assignment_config
from v59.inner_evaluator import evaluate_route_partition
from v59.optimizer import run_outer_ga
from v59.proxy import DualRadioMapRouteProxy
from v59.radio import V59RadioMap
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default=str(ROOT / "configs/v59/formal_protocol.json"),
    )
    parser.add_argument("--uav-count", type=int, default=2)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--max-inner-calls", type=int)
    parser.add_argument("--local-candidates", type=int)
    parser.add_argument("--local-period", type=int)
    parser.add_argument("--archive-capacity", type=int)
    parser.add_argument(
        "--require-equal-task-count",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--upload-interval", type=float)
    parser.add_argument("--refinement-interval", type=float)
    parser.add_argument("--service-lp-interval", type=float)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/v59_validation/20261205_edge_hold_profile"),
    )
    args = parser.parse_args(argv)

    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    optimizer_protocol = protocol["optimizer"]
    evaluation_protocol = protocol["evaluation"]
    args.generations = (
        args.generations
        if args.generations is not None
        else int(optimizer_protocol["max_generations"])
    )
    args.max_inner_calls = (
        args.max_inner_calls
        if args.max_inner_calls is not None
        else int(optimizer_protocol["max_inner_calls"])
    )
    args.local_candidates = (
        args.local_candidates
        if args.local_candidates is not None
        else int(optimizer_protocol["local_candidates_max"])
    )
    args.local_period = (
        args.local_period
        if args.local_period is not None
        else int(optimizer_protocol["local_search_period_generations"])
    )
    args.archive_capacity = (
        args.archive_capacity
        if args.archive_capacity is not None
        else int(optimizer_protocol["feasible_archive_capacity"])
    )
    args.seed = args.seed if args.seed is not None else int(protocol["seed"])
    args.upload_interval = (
        args.upload_interval
        if args.upload_interval is not None
        else float(evaluation_protocol["edge_integration_substep_max_s"])
    )
    args.refinement_interval = (
        args.refinement_interval
        if args.refinement_interval is not None
        else float(evaluation_protocol["edge_integration_substep_max_s"])
    )
    args.service_lp_interval = (
        args.service_lp_interval
        if args.service_lp_interval is not None
        else float(evaluation_protocol["legacy_service_lp_interval_s"])
    )
    args.require_equal_task_count = (
        args.require_equal_task_count
        if args.require_equal_task_count is not None
        else bool(protocol["assignment"]["require_exact_equal_task_counts"])
    )

    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    algorithm_path = ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json"
    system = json.loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    scenario = scenarios.scenario_for_u(args.uav_count)
    task_ids = [task.task_id for task in scenario.tasks]
    coordinates = {
        task.task_id: (task.x_m, task.y_m) for task in scenario.tasks
    }
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    proxy_config = protocol["dual_map_proxy"]
    route_proxy = DualRadioMapRouteProxy(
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

    def evaluate(candidate):
        return evaluate_route_partition(
            radio,
            scenarios,
            system,
            uav_count=args.uav_count,
            routes=candidate.routes,
            upload_interval_s=args.upload_interval,
            service_lp_interval_s=args.service_lp_interval,
        )

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    events_path = outdir / (
        "v59_u%d_ga_events.jsonl" % args.uav_count
    )

    def progress(event):
        with events_path.open("a", encoding="utf-8") as events_file:
            events_file.write(
                json.dumps(_json_safe(event), ensure_ascii=False) + "\n"
            )
        if event["event"] == "candidate":
            print(
                "  candidate %03d | gen %02d | %-12s | proxy=%12.3f | "
                "status=%-10s | energy=%s | calls=%d/%d"
                % (
                    int(event["candidate_ordinal"]),
                    int(event["generation"]),
                    event["source"],
                    float(event["proxy_cost"]),
                    event["inner_status"],
                    (
                        "NA"
                        if event["inner_energy_J"] is None
                        else "%.3f" % float(event["inner_energy_J"])
                    ),
                    int(event["cumulative_inner_calls"]),
                    args.max_inner_calls,
                ),
                flush=True,
            )
        else:
            print(
                "  generation %02d | selected=%d | phase1=%d/%d | "
                "local=%d/%d | calls=%d/%d | best=%s"
                % (
                    int(event["generation"]),
                    int(event["selected_candidates"]),
                    int(event["phase1_evaluated"]),
                    int(event["phase1_proposals_generated"]),
                    int(event["local_evaluated"]),
                    int(event["local_proposals_generated"]),
                    int(event["inner_calls"]),
                    args.max_inner_calls,
                    (
                        "NA"
                        if event["best_feasible_energy_J"] is None
                        else "%.3f J" % float(event["best_feasible_energy_J"])
                    ),
                ),
                flush=True,
            )

    events_path.write_text("", encoding="utf-8")
    result = run_outer_ga(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=scenarios.depot_xy_m,
        uav_count=args.uav_count,
        energy_per_m=float(system["propulsion"]["e_cruise_J_m"]),
        config=load_assignment_config(algorithm_path),
        seed=args.seed,
        evaluate_partition=evaluate,
        max_generations=args.generations,
        max_inner_calls=args.max_inner_calls,
        local_candidates_max=args.local_candidates,
        local_search_period_generations=args.local_period,
        feasible_archive_capacity=args.archive_capacity,
        exact_route_size=args.require_equal_task_count,
        route_proxy_cost=route_proxy,
        progress_callback=progress,
    )
    refined_best = None
    if result.best_partition is not None:
        refined_best = evaluate_route_partition(
            radio,
            scenarios,
            system,
            uav_count=args.uav_count,
            routes=result.best_partition.routes,
            upload_interval_s=args.refinement_interval,
            service_lp_interval_s=args.service_lp_interval,
        )
    report = {
        "scope": "edge_hold_dualmap bounded scale probe; no warm start",
        "uav_count": args.uav_count,
        "protocol_path": str(Path(args.protocol).relative_to(ROOT)),
        "protocol_version": protocol["protocol_version"],
        "generations_requested": args.generations,
        "max_inner_calls": args.max_inner_calls,
        "local_candidates_max": args.local_candidates,
        "local_search_period_generations": args.local_period,
        "archive_capacity": args.archive_capacity,
        "require_equal_task_count": args.require_equal_task_count,
        "seed": args.seed,
        "upload_interval_s": args.upload_interval,
        "refinement_interval_s": args.refinement_interval,
        "service_lp_interval_s": args.service_lp_interval,
        "proxy_mode": "dual_radio_map",
        "inner_calls": result.inner_calls,
        "termination_reason": result.termination_reason,
        "wall_time_s": result.wall_time_s,
        "configured_stall_generations_after_first_feasible": int(
            optimizer_protocol["stall_generations_after_first_feasible"]
        ),
        "stall_stop_implemented": False,
        "history": result.history,
        "evaluated": [
            {
                key: value
                for key, value in record.items()
                if key != "inner"
            }
            for record in result.evaluated
        ],
        "best_routes": (
            None if result.best_partition is None else result.best_partition.routes
        ),
        "best_energy_J": (
            None if result.best_inner is None else result.best_inner["energy_J"]
        ),
        "best_makespan_s": (
            None if result.best_inner is None else result.best_inner["makespan_s"]
        ),
        "best_inner": result.best_inner,
        "feasible_archive": result.feasible_archive,
        "refined_best": refined_best,
        "status": "FEASIBLE" if result.best_inner is not None else "NO_FEASIBLE_FOUND",
    }
    json_path = outdir / ("v59_u%d_ga_profile.json" % args.uav_count)
    json_path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    candidate_csv_path = outdir / (
        "v59_u%d_ga_candidates.csv" % args.uav_count
    )
    candidate_fields = [
        "generation",
        "candidate_ordinal",
        "generation_candidate_ordinal",
        "source",
        "operator",
        "population_origin",
        "proxy_rank_all_unique",
        "selection_rank",
        "proposal_rank",
        "proxy_cost",
        "inner_status",
        "inner_energy_J",
        "inner_makespan_s",
        "inner_runtime_s",
        "failure_reason",
        "checks",
        "cache_hit",
        "cumulative_inner_calls",
        "elapsed_s",
        "accepted_global_best",
        "actual_energy_rank_within_generation",
        "routes",
        "parent_routes",
        "collision_repair_status",
    ]
    with candidate_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        for record in result.evaluated:
            row = {
                field: record.get(field)
                for field in candidate_fields
            }
            for field in ("checks", "routes", "parent_routes"):
                if row[field] is not None:
                    row[field] = json.dumps(
                        _json_safe(row[field]),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            writer.writerow(row)
    generation_csv_path = outdir / (
        "v59_u%d_ga_generations.csv" % args.uav_count
    )
    generation_fields = [
        "generation",
        "population_chromosomes",
        "unique_population_chromosomes",
        "duplicate_population_chromosome_rate",
        "decoded_partitions",
        "unique_decoded_partitions",
        "duplicate_decoded_partition_rate",
        "selected_candidates",
        "cache_hits",
        "evaluated",
        "phase1_proposals_generated",
        "phase1_evaluated",
        "phase1_accepted_best",
        "local_proposals_generated",
        "local_evaluated",
        "local_accepted_best",
        "operator_attempts",
        "operator_acceptances",
        "population_origin_counts",
        "evaluated_population_origin_counts",
        "proxy_best_J",
        "proxy_stagnation_before_update",
        "proxy_stagnation_after_update",
        "actual_best_stagnation",
        "archive_size",
        "archive_routes_in_population",
        "archive_routes_selected",
        "archive_candidates_evaluated",
        "random_immigrant_candidates_evaluated",
        "local_triggered",
        "generation_new_best",
        "immigrants_injected",
        "random_immigrants_injected",
        "archive_permutations_injected",
        "inner_calls",
        "best_feasible_energy_J",
        "elapsed_s",
        "next_population_generated",
        "termination_reason",
    ]
    with generation_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=generation_fields)
        writer.writeheader()
        for record in result.history:
            row = {
                field: record.get(field)
                for field in generation_fields
            }
            for field in (
                "operator_attempts",
                "operator_acceptances",
                "population_origin_counts",
                "evaluated_population_origin_counts",
            ):
                if row[field] is not None:
                    row[field] = json.dumps(
                        row[field],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            writer.writerow(row)
    md_path = json_path.with_suffix(".md")
    lines = [
        "# V5.9 Edge-Hold Bounded GA Profile",
        "",
        "- U: `%d`." % args.uav_count,
        "- Protocol: `%s`." % protocol["protocol_version"],
        "- Generations executed: `%d`." % len(result.history),
        "- Full inner calls: `%d` / `%d`." % (result.inner_calls, args.max_inner_calls),
        "- Termination reason: `%s`." % result.termination_reason,
        "- Wall time: `%.3f s`." % result.wall_time_s,
        "- Local candidates per trigger: `%d`." % args.local_candidates,
        "- Feasible archive capacity: `%d`." % args.archive_capacity,
        "- Equal task counts per UAV: `%s`." % args.require_equal_task_count,
        "- Edge integration substep max: `%.3f s`."
        % min(0.05, args.upload_interval),
        "- Refinement integration substep max: `%.3f s`."
        % min(0.05, args.refinement_interval),
        "- Legacy service LP interval: `%.3f s` (diagnostic only)."
        % args.service_lp_interval,
        "- Route proxy: dual G2A/A2G maps.",
        "- Configured stall limit: `%d` generations (currently diagnostic-only)."
        % optimizer_protocol["stall_generations_after_first_feasible"],
        "- Status: `%s`." % report["status"],
        "",
        "## Evaluated partitions",
        "",
        "| Generation | Source | Operator | Repair | Status | Routes | Energy (J) |",
        "|---:|---|---|---|---|---|---:|",
    ]
    for record in result.evaluated:
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s |"
            % (
                record["generation"],
                record.get("source", "ordinary"),
                record.get("operator") or "-",
                record.get("collision_repair_status") or "-",
                record["inner_status"],
                " / ".join(",".join(str(v) for v in route) for route in record["routes"]),
                "NA" if record["inner_energy_J"] is None else "%.3f" % record["inner_energy_J"],
            )
        )
    lines.extend(
        [
            "",
            "## Outer-loop history",
            "",
            "| Generation | Evaluated | Phase-I local | Local | Inner calls | Best feasible (J) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in result.history:
        lines.append(
            "| %d | %d | %d | %d | %d | %s |"
            % (
                item["generation"],
                item["evaluated"],
                item.get("phase1_evaluated", 0),
                item.get("local_evaluated", 0),
                item["inner_calls"],
                "NA"
                if item["best_feasible_energy_J"] is None
                else "%.3f" % item["best_feasible_energy_J"],
            )
        )
    lines.extend(["", "## Feasible archive", ""])
    if result.feasible_archive:
        for elite in result.feasible_archive:
            lines.append(
                "- `%s`: `%.3f J`."
                % (elite["routes"], elite["energy_J"])
            )
    else:
        lines.append("- None.")
    if refined_best is not None:
        lines.extend(
            [
                "",
                "## Refined best",
                "",
                "- Routes: `%s`." % (result.best_partition.routes,),
                "- Status: `%s`." % refined_best["status"],
                "- Energy: `%.3f J`." % refined_best["energy_J"],
                "- Makespan: `%.3f s`." % refined_best["makespan_s"],
        "- Legacy service LP: `%s` (not an executable edge-hold certificate)."
                % (
                    refined_best["service_lp"]["status"],
                ),
                "- Checks: `%s`." % refined_best["checks"],
            ]
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("V5.9 edge-hold bounded GA profile")
    print(
        "  U=%d, generations=%d, inner calls=%d"
        % (args.uav_count, len(result.history), result.inner_calls)
    )
    for record in result.evaluated:
        print(
            "  generation %d: %s, routes=%s, energy=%s"
            % (
                record["generation"],
                record["inner_status"],
                record["routes"],
                record["inner_energy_J"],
            )
        )
    print("  status: %s" % report["status"])
    print("  best routes: %s" % (report["best_routes"],))
    print("  best energy: %s J" % report["best_energy_J"])
    print("  JSON: %s" % json_path)
    print("  Candidate CSV: %s" % candidate_csv_path)
    print("  Generation CSV: %s" % generation_csv_path)
    print("  Event log: %s" % events_path)
    print("  Markdown: %s" % md_path)
    return 0 if report["status"] == "FEASIBLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
