"""Audit V5.9 GA candidate logs, proxy ranking and budget allocation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy.stats import kendalltau, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILES = {
    "u2_060": ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u2/v59_u2_ga_profile.json",
    "u3_060": ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u3/v59_u3_ga_profile.json",
    "u4_060": ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u4/v59_u4_ga_profile.json",
}


def _parse_profile_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    label, path = value.split("=", 1)
    return label, Path(path)


def _json_cell(value) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _failure_reason(record: dict) -> str:
    existing = record.get("failure_reason")
    if existing:
        return str(existing)
    status = record.get("inner_status")
    if status == "FEASIBLE":
        return ""
    checks = record.get("checks")
    if isinstance(checks, dict):
        failed = [key for key, passed in checks.items() if not passed]
        if failed:
            return "failed_checks:" + ",".join(failed)
    if status == "NOT_FOUND":
        return "edge_hold_upload_not_found"
    repair = record.get("collision_repair_status")
    if status == "INFEASIBLE" and repair not in {None, "FEASIBLE", "NOT_ATTEMPTED"}:
        return "collision_" + str(repair)
    if status == "INFEASIBLE":
        return "non_upload_constraint_infeasible"
    return "status_" + str(status)


def _canonical_routes(routes) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(tuple(int(v) for v in route) for route in routes))


def _build_candidate_rows(profile: dict) -> list[dict]:
    records = list(profile.get("evaluated", ()))
    cumulative_calls = 0
    best_so_far = math.inf
    rows = []
    per_generation = defaultdict(list)
    for ordinal, record in enumerate(records, start=1):
        per_generation[int(record["generation"])].append((ordinal, record))

    actual_rank = {}
    proxy_rank = {}
    for generation, items in per_generation.items():
        feasible = sorted(
            (
                (ordinal, record)
                for ordinal, record in items
                if record.get("inner_status") == "FEASIBLE"
                and record.get("inner_energy_J") is not None
            ),
            key=lambda item: (float(item[1]["inner_energy_J"]), ordinal),
        )
        for rank, (ordinal, _record) in enumerate(feasible, start=1):
            actual_rank[ordinal] = rank
        if all("proxy_rank_all_unique" in record for _ordinal, record in items):
            for ordinal, record in items:
                proxy_rank[ordinal] = record.get("proxy_rank_all_unique")
        else:
            proxy_sorted = sorted(
                items,
                key=lambda item: (
                    float(item[1].get("proxy_cost", math.inf)),
                    item[0],
                ),
            )
            for rank, (ordinal, _record) in enumerate(proxy_sorted, start=1):
                proxy_rank[ordinal] = rank

    for ordinal, record in enumerate(records, start=1):
        cache_hit = bool(record.get("cache_hit", False))
        if not cache_hit:
            cumulative_calls += 1
        energy = record.get("inner_energy_J")
        accepted = bool(record.get("accepted_global_best", False))
        if "accepted_global_best" not in record and energy is not None:
            accepted = float(energy) < best_so_far - 1.0
            if accepted:
                best_so_far = float(energy)
        rows.append(
            {
                "uav_count": int(profile["uav_count"]),
                "generation": int(record["generation"]),
                "candidate_ordinal": int(
                    record.get("candidate_ordinal", ordinal)
                ),
                "source": record.get("source", "ordinary"),
                "population_origin": record.get("population_origin", ""),
                "operator": record.get("operator") or "",
                "candidate_key": _json_cell(
                    [list(route) for route in _canonical_routes(record["routes"])]
                ),
                "proxy_cost": record.get("proxy_cost"),
                "proxy_rank_within_generation": proxy_rank.get(ordinal),
                "actual_energy_rank_within_generation": actual_rank.get(ordinal),
                "inner_status": record.get("inner_status"),
                "inner_energy_J": energy,
                "inner_makespan_s": record.get("inner_makespan_s"),
                "failure_reason": _failure_reason(record),
                "cumulative_inner_calls": int(
                    record.get("cumulative_inner_calls", cumulative_calls)
                ),
                "cache_hit": cache_hit,
                "accepted_global_best": accepted,
                "collision_repair_status": record.get(
                    "collision_repair_status"
                )
                or "",
                "inner_runtime_s": record.get("inner_runtime_s", ""),
                "elapsed_s": record.get("elapsed_s", ""),
                "routes": _json_cell(record["routes"]),
                "parent_routes": _json_cell(record.get("parent_routes")),
                "checks": _json_cell(record.get("checks")),
            }
        )
    return rows


def _correlation(rows: list[dict]) -> dict:
    pairs = [
        (float(row["proxy_cost"]), float(row["inner_energy_J"]))
        for row in rows
        if row["inner_status"] == "FEASIBLE"
        and row["proxy_cost"] is not None
        and row["inner_energy_J"] is not None
    ]
    if len(pairs) < 3 or len({proxy for proxy, _actual in pairs}) < 2:
        return {
            "n_feasible": len(pairs),
            "spearman": None,
            "kendall_tau": None,
            "top1_agreement_rate": None,
            "actual_best_in_proxy_top2_rate": None,
        }
    proxy = np.asarray([pair[0] for pair in pairs], dtype=float)
    actual = np.asarray([pair[1] for pair in pairs], dtype=float)
    spearman = spearmanr(proxy, actual)
    kendall = kendalltau(proxy, actual)
    top1 = []
    top2 = []
    by_generation = defaultdict(list)
    for row in rows:
        if (
            row["inner_status"] == "FEASIBLE"
            and row["proxy_cost"] is not None
            and row["inner_energy_J"] is not None
        ):
            by_generation[int(row["generation"])].append(row)
    for generation_rows in by_generation.values():
        if len(generation_rows) < 2:
            continue
        proxy_best = min(
            generation_rows,
            key=lambda row: (float(row["proxy_cost"]), row["candidate_ordinal"]),
        )
        actual_best = min(
            generation_rows,
            key=lambda row: (
                float(row["inner_energy_J"]),
                row["candidate_ordinal"],
            ),
        )
        top1.append(
            proxy_best["candidate_ordinal"] == actual_best["candidate_ordinal"]
        )
        proxy_ranked = sorted(
            generation_rows,
            key=lambda row: (float(row["proxy_cost"]), row["candidate_ordinal"]),
        )
        top2.append(
            actual_best["candidate_ordinal"]
            in {
                row["candidate_ordinal"]
                for row in proxy_ranked[: min(2, len(proxy_ranked))]
            }
        )
    return {
        "n_feasible": len(pairs),
        "spearman": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "kendall_tau": float(kendall.statistic),
        "kendall_p": float(kendall.pvalue),
        "top1_agreement_rate": (
            sum(top1) / len(top1) if top1 else None
        ),
        "actual_best_in_proxy_top2_rate": (
            sum(top2) / len(top2) if top2 else None
        ),
        "comparable_generations": len(top1),
    }


def _profile_summary(label: str, path: Path, profile: dict, rows: list[dict]) -> dict:
    source_counts = Counter(row["source"] for row in rows)
    status_counts = Counter(row["inner_status"] for row in rows)
    source_status = Counter(
        (row["source"], row["inner_status"]) for row in rows
    )
    by_generation = defaultdict(list)
    for row in rows:
        by_generation[int(row["generation"])].append(row)
    generation_rows = []
    for generation in sorted(by_generation):
        items = by_generation[generation]
        feasible = [
            row for row in items if row["inner_status"] == "FEASIBLE"
        ]
        generation_rows.append(
            {
                "uav_count": int(profile["uav_count"]),
                "generation": generation,
                "evaluated": len(items),
                "unique_candidates": len(
                    {row["candidate_key"] for row in items}
                ),
                "duplicate_rate": (
                    1.0 - len({row["candidate_key"] for row in items}) / len(items)
                    if items
                    else 0.0
                ),
                "ordinary": sum(row["source"] == "ordinary" for row in items),
                "phase1": sum(row["source"] == "phase1_local" for row in items),
                "local": sum(row["source"] == "local" for row in items),
                "feasible": len(feasible),
                "infeasible": len(items) - len(feasible),
                "accepted_best": sum(
                    bool(row["accepted_global_best"]) for row in items
                ),
                "best_energy_J": (
                    min(float(row["inner_energy_J"]) for row in feasible)
                    if feasible
                    else None
                ),
                "inner_calls_end": (
                    items[-1]["cumulative_inner_calls"] if items else None
                ),
            }
        )
    total_calls = int(profile.get("inner_calls", len(rows)))
    failed_phase1_calls = source_status.get(("phase1_local", "NOT_FOUND"), 0) + (
        source_status.get(("phase1_local", "INFEASIBLE"), 0)
    )
    history = list(profile.get("history", ()))
    return {
        "label": label,
        "path": str(path),
        "uav_count": int(profile["uav_count"]),
        "status": profile.get("status"),
        "seed": int(profile["seed"]),
        "inner_calls": total_calls,
        "termination_reason": profile.get(
            "termination_reason", "not_logged_in_legacy_profile"
        ),
        "generations_executed": len(profile.get("history", ())),
        "best_energy_J": profile.get("best_energy_J"),
        "evaluated_records": len(rows),
        "source_counts": dict(source_counts),
        "status_counts": dict(status_counts),
        "source_status_counts": {
            f"{source}:{status}": count
            for (source, status), count in sorted(source_status.items())
        },
        "phase1_failed_budget_share": (
            failed_phase1_calls / total_calls if total_calls else None
        ),
        "accepted_candidates": sum(
            bool(row["accepted_global_best"]) for row in rows
        ),
        "local_trigger_count": sum(
            bool(item.get("local_triggered")) for item in history
        ),
        "local_proposals_generated": sum(
            int(item.get("local_proposals_generated", 0)) for item in history
        ),
        "local_calls": sum(
            int(item.get("local_evaluated", 0)) for item in history
        ),
        "local_accepted_best": sum(
            int(item.get("local_accepted_best", 0)) for item in history
        ),
        "phase1_proposals_generated": sum(
            int(item.get("phase1_proposals_generated", 0)) for item in history
        ),
        "archive_candidates_evaluated": sum(
            int(item.get("archive_candidates_evaluated", 0))
            for item in history
        ),
        "random_immigrant_candidates_evaluated": sum(
            int(item.get("random_immigrant_candidates_evaluated", 0))
            for item in history
        ),
        "random_immigrants_injected": sum(
            int(item.get("random_immigrants_injected", 0))
            for item in history
        ),
        "max_actual_best_stagnation": max(
            (int(item.get("actual_best_stagnation", 0)) for item in history),
            default=0,
        ),
        "proxy_correlation": _correlation(rows),
        "generation_rows": generation_rows,
    }


def _write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames or list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value, digits=3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_report(path: Path, summaries: list[dict]) -> None:
    lines = [
        "# V5.9 GA stagnation diagnostic",
        "",
        "## Budget allocation",
        "",
        "| Profile | Calls | Ordinary | Phase-I repair | Local | Feasible | Infeasible | Failed Phase-I share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        source = summary["source_counts"]
        status = summary["status_counts"]
        lines.append(
            "| "
            f"{summary['label']} | {summary['inner_calls']} | "
            f"{source.get('ordinary', 0)} | "
            f"{source.get('phase1_local', 0)} | "
            f"{source.get('local', 0)} | "
            f"{status.get('FEASIBLE', 0)} | "
            f"{status.get('INFEASIBLE', 0) + status.get('NOT_FOUND', 0)} | "
            f"{_fmt(summary['phase1_failed_budget_share'] * 100, 1)}% |"
        )
    lines.extend(
        [
            "",
            "## Proxy versus true energy ranking",
            "",
            "| Profile | Feasible n | Spearman | Kendall tau | Top-1 agreement | Actual best in proxy top-2 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        corr = summary["proxy_correlation"]
        lines.append(
            "| "
            f"{summary['label']} | {corr['n_feasible']} | "
            f"{_fmt(corr['spearman'])} | "
            f"{_fmt(corr['kendall_tau'])} | "
            f"{_fmt(corr['top1_agreement_rate'])} | "
            f"{_fmt(corr['actual_best_in_proxy_top2_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## Search mechanics",
            "",
            "| Profile | Local triggers | Local proposals / calls / accepted | Phase-I proposals | Archive evaluated | Random immigrants injected / evaluated | Max actual stagnation |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        lines.append(
            "| "
            f"{summary['label']} | {summary['local_trigger_count']} | "
            f"{summary['local_proposals_generated']} / "
            f"{summary['local_calls']} / {summary['local_accepted_best']} | "
            f"{summary['phase1_proposals_generated']} | "
            f"{summary['archive_candidates_evaluated']} | "
            f"{summary['random_immigrants_injected']} / "
            f"{summary['random_immigrant_candidates_evaluated']} | "
            f"{summary['max_actual_best_stagnation']} |"
        )
    lines.extend(
        [
            "",
            "## Per-profile observations",
            "",
        ]
    )
    for summary in summaries:
        source = summary["source_counts"]
        status = summary["status_counts"]
        lines.extend(
            [
                f"### {summary['label']}",
                "",
                f"- Best energy: `{_fmt(summary['best_energy_J'], 6)} J`.",
                f"- Generations: `{summary['generations_executed']}`.",
                f"- Ordinary / Phase-I / Local calls: "
                f"`{source.get('ordinary', 0)} / {source.get('phase1_local', 0)} / {source.get('local', 0)}`.",
                f"- Feasible / INFEASIBLE / NOT_FOUND: "
                f"`{status.get('FEASIBLE', 0)} / {status.get('INFEASIBLE', 0)} / {status.get('NOT_FOUND', 0)}`.",
                f"- Accepted candidates that improved the global incumbent: "
                f"`{summary['accepted_candidates']}`.",
                f"- Recorded termination reason: `{summary['termination_reason']}`.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        action="append",
        default=None,
        help="PATH or LABEL=PATH; repeat for multiple profiles.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/v59_diagnostics/20261205_analysis"),
    )
    args = parser.parse_args(argv)
    profile_items = (
        DEFAULT_PROFILES.items()
        if not args.profile
        else (_parse_profile_arg(value) for value in args.profile)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    all_generation_rows = []
    summaries = []
    for label, path in profile_items:
        profile = json.loads(path.read_text(encoding="utf-8"))
        rows = _build_candidate_rows(profile)
        for row in rows:
            row["profile"] = label
        all_rows.extend(rows)
        summary = _profile_summary(label, path, profile, rows)
        summaries.append(summary)
        all_generation_rows.extend(summary.pop("generation_rows"))

    candidate_csv = out_dir / "v59_ga_candidate_diagnostics.csv"
    generation_csv = out_dir / "v59_ga_generation_diagnostics.csv"
    summary_json = out_dir / "v59_ga_stagnation_summary.json"
    report_md = out_dir / "v59_ga_stagnation_report.md"
    _write_csv(candidate_csv, all_rows)
    _write_csv(generation_csv, all_generation_rows)
    summary_json.write_text(
        json.dumps(
            {
                "profiles": summaries,
                "outputs": {
                    "candidate_csv": str(candidate_csv),
                    "generation_csv": str(generation_csv),
                    "report": str(report_md),
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _write_report(report_md, summaries)
    print(candidate_csv)
    print(generation_csv)
    print(summary_json)
    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
