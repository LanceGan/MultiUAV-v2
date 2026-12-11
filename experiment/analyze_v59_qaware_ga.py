"""Analyze a Q-aware full-fitness GA run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = (
    ROOT / "results/v59_gate_c/20261211_u4_n24_g5_qaware"
)


def _failure_category(record: dict) -> str | None:
    if record.get("status") == "FEASIBLE":
        return None
    reason = str(record.get("failure_reason") or "")
    if "expansion budget exhausted" in reason:
        return "not_found_expansion_budget"
    if "per-node label cap exceeded" in reason:
        return "not_found_label_cap"
    if "no feasible G2A resource path" in reason:
        return "not_found_no_g2a_path"
    if record.get("status") == "NOT_FOUND":
        return "not_found_other"
    if record.get("status") == "INFEASIBLE":
        return "infeasible"
    return str(record.get("status") or "unknown").lower()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN))
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    profiles = sorted(run_dir.glob("*_profile.json"))
    if len(profiles) != 1:
        raise ValueError(f"expected one profile in {run_dir}, found {len(profiles)}")
    profile = json.loads(profiles[0].read_text(encoding="utf-8"))
    history = profile["history"]
    evaluated = profile["evaluated"]
    out_dir = run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    history_path = out_dir / "qaware_ga_generations.csv"
    _write_csv(history_path, history)

    feasible = [
        record for record in evaluated if record.get("status") == "FEASIBLE"
    ]
    level2_candidates = [
        record
        for record in evaluated
        if int(record.get("qaware_resource_mcoa_triggers", 0) or 0) > 0
    ]
    feedback_candidates = [
        record
        for record in evaluated
        if int(record.get("qaware_feedback_replans", 0) or 0) > 0
    ]
    peak_queues = [
        max(map(float, record.get("peak_queue_bits") or ()))
        for record in evaluated
        if record.get("peak_queue_bits")
    ]
    service_margins = [
        float(record["qaware_minimum_service_margin_bits"])
        for record in evaluated
        if record.get("qaware_minimum_service_margin_bits") is not None
    ]
    service_margins = [
        0.0 if abs(value) <= 1e-6 else value
        for value in service_margins
    ]
    failure_rows = []
    for category in sorted(
        {
            _failure_category(record)
            for record in evaluated
            if _failure_category(record) is not None
        }
    ):
        matching = [
            record
            for record in evaluated
            if _failure_category(record) == category
        ]
        failure_rows.append(
            {
                "category": category,
                "count": len(matching),
                "generations": sorted(
                    {int(record["generation"]) for record in matching}
                ),
                "example_failure_reason": (
                    matching[0].get("failure_reason")
                    if matching
                    else None
                ),
            }
        )
    failure_path = out_dir / "qaware_failure_summary.csv"
    _write_csv(failure_path, failure_rows)

    refined = profile.get("refined_best") or {}
    route_results = refined.get("route_results") or []
    upload = refined.get("upload") or {}
    sector_switches = upload.get("sector_switch_count") or []
    communication_rows = []
    for uav_index, route in enumerate(route_results):
        communication_rows.append(
            {
                "uav_index": uav_index,
                "task_ids": json.dumps(
                    route.get("task_ids") or [],
                    separators=(",", ":"),
                ),
                "energy_J": route.get("energy_J"),
                "length_m": route.get("length_m"),
                "end_time_s": route.get("end_time_s"),
                "max_contiguous_expected_outage_s": (
                    (route.get("g2a") or {}).get("max_theta_s")
                ),
                "peak_queue_MB": (
                    float(upload["peak_queue_bits"][uav_index]) / 8_000_000
                    if upload.get("peak_queue_bits")
                    else None
                ),
                "total_uploaded_MB": (
                    float(upload["total_uploaded_bits"][uav_index]) / 8_000_000
                    if upload.get("total_uploaded_bits")
                    else None
                ),
                "final_queue_MB": (
                    float(upload["final_queue_bits"][uav_index]) / 8_000_000
                    if upload.get("final_queue_bits")
                    else None
                ),
                "sector_switch_count": (
                    int(sector_switches[uav_index])
                    if uav_index < len(sector_switches)
                    else None
                ),
            }
        )
    communication_path = out_dir / "qaware_final_communication_summary.csv"
    _write_csv(communication_path, communication_rows)

    best_compact = profile.get("best_compact") or {}
    total_d_req_bits = float(
        best_compact.get("qaware_total_d_req_bits") or 0.0
    )
    predicted_service_bits = float(
        best_compact.get("qaware_predicted_service_bits") or 0.0
    )
    peak_queue_bits_max = max(peak_queues) if peak_queues else None
    total_uploaded_bits = sum(
        float(value) for value in upload.get("total_uploaded_bits", ())
    )
    eval_runtimes = [
        float(record["evaluation_runtime_s"])
        for record in evaluated
        if record.get("evaluation_runtime_s") is not None
    ]
    certificate_runtime_s = (
        float(refined["runtime_s"])
        if refined.get("runtime_s") is not None
        else None
    )
    feasible_parent_count = sum(
        bool(record.get("selected_as_parent"))
        for record in feasible
    )
    feasible_elite_count = sum(
        bool(record.get("selected_as_elite"))
        for record in feasible
    )
    summary = {
        "run_id": profile["run_id"],
        "planner_mode": profile.get("planner_mode"),
        "allow_level2": profile.get("allow_level2"),
        "generations": profile["generations"],
        "population_size": profile["population_size"],
        "full_evaluations": profile["full_evaluations"],
        "cache_hits": profile["cache_hits"],
        "termination_reason": profile["termination_reason"],
        "total_wall_time_s": profile["total_wall_time_s"],
        "search_wall_time_s": profile["search_wall_time_s"],
        "final_certificate_runtime_s": certificate_runtime_s,
        "observed_end_to_end_lower_bound_s": (
            float(profile["search_wall_time_s"]) + certificate_runtime_s
            if certificate_runtime_s is not None
            else float(profile["search_wall_time_s"])
        ),
        "feasible_records": len(feasible),
        "executed_feasible_rate": (
            len(feasible) / len(evaluated) if evaluated else None
        ),
        "feasible_selected_as_parent": feasible_parent_count,
        "feasible_selected_as_elite": feasible_elite_count,
        "local_attempts": sum(
            int(row.get("local_attempts", 0) or 0) for row in history
        ),
        "local_accepted": sum(
            int(row.get("local_accepted", 0) or 0) for row in history
        ),
        "level2_trigger_candidates": len(level2_candidates),
        "level2_success_candidates": sum(
            int(record.get("qaware_resource_mcoa_successes", 0) or 0) > 0
            for record in level2_candidates
        ),
        "level2_failed_trigger_candidates": (
            len(level2_candidates)
            - sum(
                int(record.get("qaware_resource_mcoa_successes", 0) or 0) > 0
                for record in level2_candidates
            )
        ),
        "feedback_trigger_candidates": len(feedback_candidates),
        "feedback_replans_total": sum(
            int(record.get("qaware_feedback_replans", 0) or 0)
            for record in evaluated
        ),
        "peak_queue_bits_max": peak_queue_bits_max,
        "peak_queue_MB_max": (
            peak_queue_bits_max / 8_000_000
            if peak_queue_bits_max is not None
            else None
        ),
        "buffer_limit_bits": upload.get("buffer_limit_bits"),
        "buffer_limit_MB": (
            float(upload["buffer_limit_bits"]) / 8_000_000
            if upload.get("buffer_limit_bits") is not None
            else None
        ),
        "total_uploaded_bits": total_uploaded_bits,
        "total_uploaded_MB": total_uploaded_bits / 8_000_000,
        "required_service_bits": total_d_req_bits,
        "required_service_MB": total_d_req_bits / 8_000_000,
        "predicted_service_bits": predicted_service_bits,
        "predicted_service_MB": predicted_service_bits / 8_000_000,
        "aggregate_service_margin_bits": (
            predicted_service_bits - total_d_req_bits
        ),
        "aggregate_service_margin_MB": (
            predicted_service_bits - total_d_req_bits
        )
        / 8_000_000,
        "sum_full_eval_runtime_s": sum(eval_runtimes),
        "mean_full_eval_runtime_s": (
            sum(eval_runtimes) / len(eval_runtimes)
            if eval_runtimes
            else None
        ),
        "max_full_eval_runtime_s": max(eval_runtimes) if eval_runtimes else None,
        "minimum_service_margin_bits": (
            min(service_margins) if service_margins else None
        ),
        "best_energy_J": profile["best_energy_J"],
        "best_makespan_s": profile["best_makespan_s"],
        "best_routes": profile["best_routes"],
        "best_checks": (
            None
            if profile.get("refined_best") is None
            else profile["refined_best"].get("checks")
        ),
    }
    summary_path = out_dir / "qaware_ga_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# Q-aware full-fitness GA diagnostic",
        "",
        f"- Planner mode: `{summary['planner_mode']}`",
        f"- Population: `{summary['population_size']}`",
        f"- Generations: `{summary['generations']}`",
        f"- Full evaluations: `{summary['full_evaluations']}`",
        f"- Cache hits: `{summary['cache_hits']}`",
        f"- Search wall time: `{summary['search_wall_time_s']:.3f}` s",
        f"- Final certificate runtime: `{summary['final_certificate_runtime_s']:.3f}` s",
        f"- Observed end-to-end lower bound: "
        f"`{summary['observed_end_to_end_lower_bound_s']:.3f}` s",
        f"- Executed feasible rate: `{summary['executed_feasible_rate'] * 100:.3f}%`",
        f"- Feasible records selected as parents: `{feasible_parent_count}`",
        f"- Feasible records selected as elites: `{feasible_elite_count}`",
        f"- Local attempts/accepted: `{summary['local_attempts']}/{summary['local_accepted']}`",
        f"- Best energy: `{summary['best_energy_J']}` J",
        f"- Best makespan: `{summary['best_makespan_s']}` s",
        f"- Level-2 trigger candidates: `{summary['level2_trigger_candidates']}`",
        f"- Level-2 failed trigger candidates: `{summary['level2_failed_trigger_candidates']}`",
        f"- Feedback trigger candidates: `{summary['feedback_trigger_candidates']}`",
        f"- Feedback replans: `{summary['feedback_replans_total']}`",
        f"- Peak queue max: `{summary['peak_queue_MB_max']:.3f}` MB",
        f"- Buffer limit: `{summary['buffer_limit_MB']:.3f}` MB",
        f"- Total uploaded: `{summary['total_uploaded_MB']:.3f}` MB",
        f"- Required service: `{summary['required_service_MB']:.3f}` MB",
        f"- Aggregate predicted service margin: `{summary['aggregate_service_margin_MB']:.3f}` MB",
        f"- Minimum q-aware service margin: `{summary['minimum_service_margin_bits']}` bits",
        f"- Mean/max single-candidate evaluation runtime: "
        f"`{summary['mean_full_eval_runtime_s']:.3f}` / "
        f"`{summary['max_full_eval_runtime_s']:.3f}` s",
        "",
        "| Gen | New evals | Feasible/executed | Unique candidates | Best energy J | Level-2 trigger candidates | Feedback replans | Peak queue bits |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        lines.append(
            "| {generation} | {new_full_evaluations} | "
            "{executed_feasible_count}/{new_full_evaluations} | "
            "{unique_evaluated_candidates} | {best_feasible_energy_J} | "
            "{qaware_trigger_candidates} | {qaware_feedback_replans} | "
            "{peak_queue_bits_max} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Failure categories",
            "",
            "`NOT_FOUND` is treated as unresolved search, not mathematical infeasibility.",
            "",
            "| Category | Count | Generations |",
            "|---|---:|---|",
        ]
    )
    for row in failure_rows:
        lines.append(
            f"| {row['category']} | {row['count']} | "
            f"{','.join(str(value) for value in row['generations'])} |"
        )
    report_path = out_dir / "qaware_ga_summary.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary_path)
    print(history_path)
    print(failure_path)
    print(communication_path)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
