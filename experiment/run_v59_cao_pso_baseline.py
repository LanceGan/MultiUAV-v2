"""Run the budget-matched Cao EEAP-PSO baseline on frozen V5.9 data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.cao_pso import EEAPPSOConfig, run_cao_eeap_pso
from v59.inner_evaluator import evaluate_route_partition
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
    parser.add_argument("--uav-count", type=int, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-inner-calls", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--particles", type=int)
    parser.add_argument("--n-opt", type=int)
    parser.add_argument(
        "--protocol",
        default=str(ROOT / "configs/v59/formal_protocol.json"),
    )
    parser.add_argument(
        "--baseline-config",
        default=str(ROOT / "configs/v59/cao_eeap_pso_baseline.json"),
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    baseline_config = json.loads(
        Path(args.baseline_config).read_text(encoding="utf-8")
    )
    paper_hp = baseline_config["paper_hyperparameters"]
    adaptation = baseline_config["adaptation"]
    seed = int(protocol["seed"] if args.seed is None else args.seed)
    max_inner_calls = int(
        adaptation["max_inner_calls"]
        if args.max_inner_calls is None
        else args.max_inner_calls
    )
    iterations = int(
        paper_hp["iterations"]
        if args.iterations is None
        else args.iterations
    )
    particles = int(
        paper_hp["particles"] if args.particles is None else args.particles
    )
    n_opt = int(paper_hp["n_opt"] if args.n_opt is None else args.n_opt)
    config = EEAPPSOConfig(
        particles=particles,
        iterations=iterations,
        n_opt=n_opt,
        w_max=float(paper_hp["w_max"]),
        w_min=float(paper_hp["w_min"]),
        alpha_p=float(paper_hp["alpha_p"]),
        c1=float(paper_hp["c1"]),
        c2=float(paper_hp["c2"]),
        initial_full_candidates=int(
            adaptation["initial_full_candidates"]
        ),
        ordinary_full_candidates=int(
            adaptation["ordinary_full_candidates"]
        ),
        local_full_candidates=int(adaptation["local_full_candidates"]),
        local_max_rounds=int(adaptation["local_max_rounds"]),
    )

    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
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

    def evaluate(candidate):
        return evaluate_route_partition(
            radio,
            scenarios,
            system,
            uav_count=args.uav_count,
            routes=candidate.routes,
            upload_interval_s=float(
                protocol["evaluation"]["edge_integration_substep_max_s"]
            ),
            service_lp_interval_s=float(
                protocol["evaluation"]["legacy_service_lp_interval_s"]
            ),
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / f"v59_u{args.uav_count}_cao_pso_events.jsonl"
    events_path.write_text("", encoding="utf-8")

    def progress(event):
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(_json_safe(event), ensure_ascii=False) + "\n"
            )
        if event["event"] == "candidate":
            print(
                "  candidate %03d | iter %02d | %-14s | proxy=%12.3f | "
                "status=%-10s | energy=%s | calls=%d/%d"
                % (
                    event["candidate_ordinal"],
                    event["iteration"],
                    event["source"],
                    event["proxy_cost"],
                    event["inner_status"],
                    (
                        "NA"
                        if event["inner_energy_J"] is None
                        else "%.3f" % event["inner_energy_J"]
                    ),
                    event["inner_calls"],
                    max_inner_calls,
                ),
                flush=True,
            )
        else:
            print(
                "  iteration %02d | w=%.4f | ordinary=%d | local=%d | "
                "calls=%d/%d | best=%s"
                % (
                    event["iteration"],
                    event["inertia_weight"],
                    event["ordinary_evaluated"],
                    event["local_evaluated"],
                    event["inner_calls"],
                    max_inner_calls,
                    (
                        "NA"
                        if event["best_feasible_energy_J"] is None
                        else "%.3f J" % event["best_feasible_energy_J"]
                    ),
                ),
                flush=True,
            )

    result = run_cao_eeap_pso(
        task_ids=task_ids,
        coordinates=coordinates,
        depot_xy=scenarios.depot_xy_m,
        uav_count=args.uav_count,
        energy_per_m=float(system["propulsion"]["e_cruise_J_m"]),
        seed=seed,
        route_proxy_cost=proxy,
        evaluate_partition=evaluate,
        config=config,
        max_inner_calls=max_inner_calls,
        route_size=(
            int(protocol["assignment"]["tasks_per_uav"])
            if bool(protocol["assignment"]["require_exact_equal_task_counts"])
            else None
        ),
        progress_callback=progress,
    )

    refined_best = None
    if result.best_routes is not None:
        refined_best = evaluate_route_partition(
            radio,
            scenarios,
            system,
            uav_count=args.uav_count,
            routes=result.best_routes,
            upload_interval_s=float(
                protocol["evaluation"]["edge_integration_substep_max_s"]
            ),
            service_lp_interval_s=float(
                protocol["evaluation"]["legacy_service_lp_interval_s"]
            ),
        )
    report = {
        "baseline": baseline_config["name"],
        "baseline_config_path": str(Path(args.baseline_config).relative_to(ROOT)),
        "source_algorithm": baseline_config["source_algorithm"],
        "adaptation": "same frozen maps, tasks, exact-six protocol, route proxy and V5.9 joint evaluator",
        "uav_count": args.uav_count,
        "seed": seed,
        "config": {
            "particles": config.particles,
            "iterations_requested": config.iterations,
            "n_opt": config.n_opt,
            "w_max": config.w_max,
            "w_min": config.w_min,
            "alpha_p": config.alpha_p,
            "c1": config.c1,
            "c2": config.c2,
            "max_inner_calls": max_inner_calls,
            "route_size": (
                int(protocol["assignment"]["tasks_per_uav"])
                if bool(protocol["assignment"]["require_exact_equal_task_counts"])
                else None
            ),
        },
        "inner_calls": result.inner_calls,
        "termination_reason": result.termination_reason,
        "wall_time_s": result.wall_time_s,
        "history": result.history,
        "evaluated": result.evaluated,
        "best_routes": result.best_routes,
        "best_energy_J": (
            None if result.best_inner is None else result.best_inner["energy_J"]
        ),
        "best_makespan_s": (
            None
            if result.best_inner is None
            else result.best_inner["makespan_s"]
        ),
        "best_inner": result.best_inner,
        "refined_best": refined_best,
        "status": (
            "FEASIBLE"
            if result.best_inner is not None
            else "NO_FEASIBLE_FOUND"
        ),
    }
    json_path = out_dir / f"v59_u{args.uav_count}_cao_pso_profile.json"
    json_path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    candidate_fields = [
        "iteration",
        "candidate_ordinal",
        "source",
        "candidate_rank",
        "proxy_cost",
        "inner_status",
        "inner_energy_J",
        "inner_makespan_s",
        "failure_reason",
        "cache_hit",
        "inner_calls",
        "runtime_s",
        "elapsed_s",
        "routes",
    ]
    candidate_csv = out_dir / f"v59_u{args.uav_count}_cao_pso_candidates.csv"
    with candidate_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        for record in result.evaluated:
            row = {field: record.get(field) for field in candidate_fields}
            row["routes"] = json.dumps(
                _json_safe(row["routes"]),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            writer.writerow(row)

    history_fields = [
        "iteration",
        "inertia_weight",
        "proxy_best_J",
        "ordinary_evaluated",
        "local_evaluated",
        "inner_calls",
        "best_feasible_energy_J",
        "elapsed_s",
    ]
    history_csv = out_dir / f"v59_u{args.uav_count}_cao_pso_history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(result.history)

    md_path = out_dir / f"v59_u{args.uav_count}_cao_pso_profile.md"
    lines = [
        "# Cao EEAP-PSO baseline - V5.9 adaptation",
        "",
        f"- UAV count: `{args.uav_count}`.",
        f"- Particles: `{config.particles}`.",
        f"- Requested iterations: `{config.iterations}`.",
        f"- Inner calls: `{result.inner_calls}/{max_inner_calls}`.",
        f"- Termination: `{result.termination_reason}`.",
        f"- Status: `{report['status']}`.",
        f"- Best energy: `{report['best_energy_J']}` J.",
        f"- Best makespan: `{report['best_makespan_s']}` s.",
        "",
        "The source paper is single-UAV/multi-trip. This run keeps its EEAP-PSO",
        "selection, dynamic inertia, pBest/gBest, OX crossover and 2-opt",
        "structure, while decoding exactly U routes under the current equal-six",
        "protocol and using the unchanged V5.9 joint evaluator.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("Cao EEAP-PSO baseline")
    print(
        "  U=%d, iterations=%d, inner calls=%d"
        % (args.uav_count, len(result.history), result.inner_calls)
    )
    print("  status: %s" % report["status"])
    print("  best routes: %s" % (report["best_routes"],))
    print("  best energy: %s J" % report["best_energy_J"])
    print("  JSON: %s" % json_path)
    print("  Candidate CSV: %s" % candidate_csv)
    print("  History CSV: %s" % history_csv)
    print("  Event log: %s" % events_path)
    return 0 if report["status"] == "FEASIBLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
