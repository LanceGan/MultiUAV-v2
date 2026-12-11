"""Run the native Cao MCO-A* + EEAP-PSO baseline on V5.9 multi-UAV data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.cao_mcoa import CaoMCOAConfig, CaoMCOAStarPlanner
from v59.cao_native import CaoEEAPPSOConfig, run_native_cao_eeap_pso
from v59.inner_evaluator import evaluate_route_partition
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


def _paper_contract_feasible(inner: dict) -> bool:
    """Feasible under Cao G2A semantics plus all non-G2A common constraints."""
    checks = inner.get("checks")
    if not isinstance(checks, dict) or not checks:
        return False
    return all(
        bool(passed)
        for name, passed in checks.items()
        if name != "g2a"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uav-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--particles", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--n-opt", type=int)
    parser.add_argument("--outage-bucket-s", type=float)
    parser.add_argument(
        "--risk-integration",
        choices=("paper_average", "v59_continuous"),
    )
    parser.add_argument("--max-expansions", type=int, default=500_000)
    parser.add_argument("--final-full-candidates", type=int, default=10)
    parser.add_argument(
        "--baseline-config",
        default=str(ROOT / "configs/v59/cao_native_mcoa_pso.json"),
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    protocol_path = ROOT / "configs/v59/formal_protocol.json"
    baseline_config_path = Path(args.baseline_config)
    system = json.loads(system_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    baseline_config = json.loads(
        baseline_config_path.read_text(encoding="utf-8")
    )
    paper_hyperparameters = baseline_config["paper_hyperparameters"]
    current_adaptation = baseline_config["current_problem_adaptation"]
    particles = int(
        paper_hyperparameters["particles"]
        if args.particles is None
        else args.particles
    )
    iterations = int(
        paper_hyperparameters["iterations"]
        if args.iterations is None
        else args.iterations
    )
    n_opt = int(
        paper_hyperparameters["n_opt"]
        if args.n_opt is None
        else args.n_opt
    )
    outage_bucket_s = float(
        current_adaptation["outage_bucket_s"]
        if args.outage_bucket_s is None
        else args.outage_bucket_s
    )
    risk_integration = str(
        current_adaptation["risk_integration"]
        if args.risk_integration is None
        else args.risk_integration
    )
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    scenario = scenarios.scenario_for_u(args.uav_count)
    task_ids = tuple(task.task_id for task in scenario.tasks)
    route_size = int(protocol["assignment"]["tasks_per_uav"])
    if len(task_ids) != args.uav_count * route_size:
        raise ValueError("task count does not match U x tasks_per_uav")
    coordinates = {
        task.task_id: (task.x_m, task.y_m) for task in scenario.tasks
    }
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    mcoa_config = CaoMCOAConfig(
        step_m=float(current_adaptation["mcoa_grid_step_m"]),
        outage_threshold=float(
            system["communication"][
                "stable_outage_probability_strictly_below"
            ]
        ),
        max_contiguous_outage_s=float(
            system["communication"]["max_contiguous_expected_outage_s"]
        ),
        outage_bucket_s=outage_bucket_s,
        max_expansions=int(args.max_expansions),
        risk_integration=risk_integration,
    )
    planner = CaoMCOAStarPlanner(
        radio,
        speed_m_s=float(system["uav"]["cruise_speed_m_s"]),
        config=mcoa_config,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"v59_u{args.uav_count}_cao_native"
    events_path = out_dir / f"{prefix}_events.jsonl"
    events_path.write_text("", encoding="utf-8")

    def emit(event):
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(_json_safe(event), ensure_ascii=False) + "\n"
            )

    precompute_started = time.perf_counter()
    pair_count = 0

    def pair_progress(event):
        nonlocal pair_count
        pair_count += 1
        emit(event)
        if pair_count % 25 == 0:
            print(
                "  MCO-A* pairs %d/%d | latest %s->%s %s"
                % (
                    pair_count,
                    (len(task_ids) + 1) * len(task_ids),
                    event["source"],
                    event["target"],
                    event["status"],
                ),
                flush=True,
            )

    matrix = planner.precompute_all_pairs(
        coordinates=coordinates,
        depot_xy_m=scenarios.depot_xy_m,
        task_ids=task_ids,
        target_radius_m=0.0,
        progress_callback=pair_progress,
    )
    precompute_wall_s = time.perf_counter() - precompute_started
    matrix_rows = []
    for (source, target), leg in sorted(matrix.items()):
        matrix_rows.append(
            {
                "source": source,
                "target": target,
                "status": leg.status,
                "length_m": (
                    None if not math.isfinite(leg.length_m) else leg.length_m
                ),
                "outage_duration_s": (
                    None
                    if not math.isfinite(leg.outage_duration_s)
                    else leg.outage_duration_s
                ),
                "expansions": leg.expansions,
            }
        )
    matrix_csv = out_dir / f"{prefix}_mcoa_matrix.csv"
    with matrix_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix_rows[0]))
        writer.writeheader()
        writer.writerows(matrix_rows)

    pso_config = CaoEEAPPSOConfig(
        particles=particles,
        iterations=iterations,
        n_opt=n_opt,
        w_max=float(paper_hyperparameters["w_max"]),
        w_min=float(paper_hyperparameters["w_min"]),
        alpha_p=float(paper_hyperparameters["alpha_p"]),
        c1=float(paper_hyperparameters["c1"]),
        c2=float(paper_hyperparameters["c2"]),
    )

    def pso_progress(event):
        emit(event)
        print(
            "  iteration %03d | particles=%d | local=%d/%d | "
            "best=%.3f J | t=%.1f s"
            % (
                event["iteration"],
                event["particles_evaluated"],
                event["two_opt_accepted"],
                event["two_opt_neighbor_evaluations"],
                event["best_energy_J"],
                event["elapsed_s"],
            ),
            flush=True,
        )

    result = run_native_cao_eeap_pso(
        task_ids=task_ids,
        uav_count=args.uav_count,
        route_size=route_size,
        matrix=matrix,
        energy_per_m=float(system["propulsion"]["e_cruise_J_m"]),
        seed=int(args.seed),
        config=pso_config,
        progress_callback=pso_progress,
    )

    ranked_sequences = sorted(
        set((result.best_sequence, *result.pbest_sequences)),
        key=lambda sequence: (
            next(
                (
                    result.pbest_energies_J[index]
                    for index, value in enumerate(result.pbest_sequences)
                    if value == sequence
                ),
                math.inf,
            ),
            sequence,
        ),
    )
    full_candidates = []
    for sequence in ranked_sequences[: max(1, args.final_full_candidates)]:
        routes = tuple(
            tuple(sequence[index : index + route_size])
            for index in range(0, len(sequence), route_size)
        )
        matrix_energy = next(
            (
                result.pbest_energies_J[index]
                for index, value in enumerate(result.pbest_sequences)
                if value == sequence
            ),
            (
                result.best_energy_J
                if sequence == result.best_sequence
                else math.inf
            ),
        )
        inner = evaluate_route_partition(
            radio,
            scenarios,
            system,
            uav_count=args.uav_count,
            routes=routes,
            upload_interval_s=float(
                protocol["evaluation"]["edge_integration_substep_max_s"]
            ),
            service_lp_interval_s=float(
                protocol["evaluation"]["legacy_service_lp_interval_s"]
            ),
            cao_mcoa_planner=planner,
        )
        paper_contract_feasible = bool(
            mcoa_config.risk_integration == "paper_average"
            and _paper_contract_feasible(inner)
        )
        full_candidates.append(
            {
                "sequence": sequence,
                "routes": routes,
                "matrix_energy_J": matrix_energy,
                "inner": inner,
                "full_v59_feasible": inner.get("status") == "FEASIBLE",
                "cao_paper_contract_feasible": paper_contract_feasible,
            }
        )
        print(
            "  full certificate | status=%s | energy=%s"
            % (
                inner.get("status"),
                inner.get("energy_J"),
            ),
            flush=True,
        )
    feasible_candidates = [
        candidate
        for candidate in full_candidates
        if candidate["full_v59_feasible"]
    ]
    paper_feasible_candidates = [
        candidate
        for candidate in full_candidates
        if candidate["cao_paper_contract_feasible"]
    ]
    certified = (
        min(
            feasible_candidates,
            key=lambda candidate: float(candidate["inner"]["energy_J"]),
        )
        if feasible_candidates
        else (
            min(
                paper_feasible_candidates,
                key=lambda candidate: float(candidate["inner"]["energy_J"]),
            )
            if paper_feasible_candidates
            else None
        )
    )
    status = (
        "FEASIBLE"
        if feasible_candidates
        else (
            "FEASIBLE_CAO_PAPER_G2A"
            if paper_feasible_candidates
            else "NO_FEASIBLE_FOUND"
        )
    )

    history_csv = out_dir / f"{prefix}_history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(result.history[0]),
        )
        writer.writeheader()
        writer.writerows(result.history)

    report = {
        "name": "native Cao MCO-A* + EEAP-PSO",
        "source_adaptation": {
            "single_uav_multiple_trips_mapped_to": (
                "U UAVs with one fixed-six-task route per UAV"
            ),
            "paper_mcoa_state": (
                "grid x, grid y, discretized cumulative outage duration"
            ),
            "outage_threshold": mcoa_config.outage_threshold,
            "max_contiguous_outage_s": (
                mcoa_config.max_contiguous_outage_s
            ),
            "outage_bucket_s": mcoa_config.outage_bucket_s,
            "risk_integration": mcoa_config.risk_integration,
            "paper_particles": pso_config.particles,
            "paper_iterations": pso_config.iterations,
            "paper_n_opt": pso_config.n_opt,
            "selection_objective": (
                "sum of precomputed MCO-A* directed-leg propulsion energy"
            ),
        },
        "uav_count": args.uav_count,
        "task_count": len(task_ids),
        "route_size": route_size,
        "seed": args.seed,
        "mcoa_precompute_wall_time_s": precompute_wall_s,
        "mcoa_pairs": len(matrix),
        "mcoa_pair_status_counts": {
            status: sum(leg.status == status for leg in matrix.values())
            for status in sorted({leg.status for leg in matrix.values()})
        },
        "pso_wall_time_s": result.wall_time_s,
        "matrix_evaluations": result.matrix_evaluations,
        "two_opt_neighbor_evaluations": (
            result.two_opt_neighbor_evaluations
        ),
        "two_opt_accepted": result.two_opt_accepted,
        "best_sequence": list(result.best_sequence),
        "best_routes": result.best_routes,
        "best_matrix_energy_J": result.best_energy_J,
        "history": result.history,
        "final_full_candidates": full_candidates,
        "certified_best": certified,
        "status": status,
        "feasibility_semantics": {
            "algorithm_g2a": (
                "Cao paper: 10 m edge-average outage probability; "
                "each directed leg starts with zero cumulative outage"
            ),
            "v59_continuous_g2a": (
                "0.05 s continuous route-level risk; reported as a "
                "cross-model audit only"
            ),
            "official_baseline_feasible_when": (
                "Cao paper G2A contract passes and every non-G2A "
                "common V5.9 constraint passes"
            ),
        },
    }
    profile_path = out_dir / f"{prefix}_profile.json"
    profile_path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Native Cao MCO-A* + EEAP-PSO",
        "",
        f"- U={args.uav_count}, K={len(task_ids)}, fixed route size={route_size}",
        f"- Particles={pso_config.particles}, iterations={pso_config.iterations}",
        f"- Nopt={pso_config.n_opt}",
        f"- MCO-A* pairs={len(matrix)}, precompute={precompute_wall_s:.1f} s",
        f"- PSO wall time={result.wall_time_s:.1f} s",
        f"- Matrix objective best={result.best_energy_J:.3f} J",
        f"- Certified status={report['status']}",
        (
            "- Certified full energy="
            + (
                "NA"
                if certified is None
                else f"{certified['inner']['energy_J']:.3f} J"
            )
        ),
        (
            "- V5.9 continuous diagnostic status="
            + (
                "NA"
                if certified is None
                else str(certified["inner"].get("status"))
            )
        ),
        (
            "- Non-G2A common checks="
            + (
                "NA"
                if certified is None
                else str(
                    {
                        name: passed
                        for name, passed in (
                            certified["inner"].get("checks") or {}
                        ).items()
                        if name != "g2a"
                    }
                )
            )
        ),
        "",
        "## Paper-to-current adaptation",
        "",
        "- MCO-A* keeps the paper's cumulative-outage A* state and G2A map.",
        "- One single-UAV multi-trip sequence maps to U equal-six UAV routes.",
        "- All particles are evaluated in every generation by the precomputed"
        " MCO-A* energy matrix.",
        "- pBest/gBest, dynamic inertia, OX crossover and full 2-opt follow"
        " the paper's EEAP-PSO flow.",
        "- Full joint A2G/edge-hold/collision evaluation is used only to certify"
        " the top final candidates under the common V5.9 constraints.",
        "- Official Cao baseline feasibility uses the paper's 10 m edge-average"
        " G2A rule; the V5.9 continuous route risk is retained only as an"
        " audit diagnostic and does not redefine the Cao algorithm.",
    ]
    report_path = out_dir / f"{prefix}_profile.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Native Cao baseline")
    print("  status=%s" % report["status"])
    print("  matrix best=%.3f J" % result.best_energy_J)
    if certified is not None:
        print(
            "  certified energy=%.3f J | v59_status=%s | paper_feasible=%s"
            % (
                certified["inner"]["energy_J"],
                certified["inner"].get("status"),
                certified["cao_paper_contract_feasible"],
            )
        )
    print("  profile=%s" % profile_path)
    return (
        0
        if report["status"] in {"FEASIBLE", "FEASIBLE_CAO_PAPER_G2A"}
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
