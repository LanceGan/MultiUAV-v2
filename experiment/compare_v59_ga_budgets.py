"""Compare V5.9 U=4 GA runs at 60, 120 and 240 inner-call budgets."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILES = {
    60: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_060/v59_u4_ga_profile.json",
    120: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_120/v59_u4_ga_profile.json",
    240: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_240/v59_u4_ga_profile.json",
}


def _summary(budget: int, path: Path, profile: dict) -> dict:
    records = profile["evaluated"]
    feasible = [
        record
        for record in records
        if record.get("inner_status") == "FEASIBLE"
        and record.get("inner_energy_J") is not None
    ]
    best = None
    best_record = None
    improvements = []
    for record in feasible:
        energy = float(record["inner_energy_J"])
        if best is None or energy < best - 1e-9:
            best = energy
            best_record = record
            improvements.append(record)
    first_feasible = feasible[0] if feasible else None
    source_counts = Counter(record.get("source", "ordinary") for record in records)
    status_counts = Counter(record.get("inner_status") for record in records)
    return {
        "budget": int(budget),
        "path": str(path),
        "status": profile.get("status"),
        "termination_reason": profile.get("termination_reason"),
        "wall_time_s": profile.get("wall_time_s"),
        "inner_calls": profile.get("inner_calls"),
        "generations": len(profile.get("history", ())),
        "best_energy_J": (
            None if best_record is None else float(best_record["inner_energy_J"])
        ),
        "best_generation": (
            None if best_record is None else int(best_record["generation"])
        ),
        "best_cumulative_inner_calls": (
            None
            if best_record is None
            else int(best_record["cumulative_inner_calls"])
        ),
        "best_elapsed_s": (
            None if best_record is None else float(best_record.get("elapsed_s"))
        ),
        "first_feasible_generation": (
            None if first_feasible is None else int(first_feasible["generation"])
        ),
        "first_feasible_cumulative_inner_calls": (
            None
            if first_feasible is None
            else int(first_feasible["cumulative_inner_calls"])
        ),
        "first_feasible_elapsed_s": (
            None
            if first_feasible is None
            else float(first_feasible.get("elapsed_s"))
        ),
        "improvement_count": len(improvements),
        "last_improvement_cumulative_inner_calls": (
            None
            if best_record is None
            else int(best_record["cumulative_inner_calls"])
        ),
        "calls_after_last_improvement": (
            None
            if best_record is None
            else int(profile["inner_calls"])
            - int(best_record["cumulative_inner_calls"])
        ),
        "source_counts": dict(source_counts),
        "status_counts": dict(status_counts),
        "improvement_events": [
            {
                "generation": int(record["generation"]),
                "cumulative_inner_calls": int(record["cumulative_inner_calls"]),
                "elapsed_s": record.get("elapsed_s"),
                "energy_J": float(record["inner_energy_J"]),
                "source": record.get("source"),
            }
            for record in improvements
        ],
    }


def _fmt(value, digits=3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/v59_diagnostics/20261205_budget_curves"),
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for budget, path in sorted(DEFAULT_PROFILES.items()):
        profile = json.loads(path.read_text(encoding="utf-8"))
        summaries.append(_summary(budget, path, profile))

    baseline = next(
        (item for item in summaries if item["budget"] == 60),
        None,
    )
    for item in summaries:
        item["relative_to_60_percent"] = (
            None
            if baseline is None
            or baseline["best_energy_J"] in {None, 0}
            or item["best_energy_J"] is None
            else (
                (baseline["best_energy_J"] - item["best_energy_J"])
                / baseline["best_energy_J"]
                * 100.0
            )
        )

    csv_path = out_dir / "v59_u4_ga_budget_sensitivity.csv"
    fields = [
        "budget",
        "inner_calls",
        "generations",
        "termination_reason",
        "wall_time_s",
        "best_energy_J",
        "best_generation",
        "best_cumulative_inner_calls",
        "best_elapsed_s",
        "first_feasible_generation",
        "first_feasible_cumulative_inner_calls",
        "first_feasible_elapsed_s",
        "improvement_count",
        "calls_after_last_improvement",
        "relative_to_60_percent",
        "source_counts",
        "status_counts",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in summaries:
            row = {field: item.get(field) for field in fields}
            for field in ("source_counts", "status_counts"):
                row[field] = json.dumps(
                    row[field], ensure_ascii=False, separators=(",", ":")
                )
            writer.writerow(row)

    json_path = out_dir / "v59_u4_ga_budget_sensitivity.json"
    json_path.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path = out_dir / "v59_u4_ga_budget_sensitivity.md"
    lines = [
        "# U=4 inner-call budget sensitivity",
        "",
        "| Budget | Calls used | Generations | Best energy (kJ) | Best at call | Calls after last improvement | Wall time (s) | Termination |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in summaries:
        lines.append(
            "| "
            f"{item['budget']} | {item['inner_calls']} | {item['generations']} | "
            f"{_fmt((item['best_energy_J'] or 0.0) / 1000.0)} | "
            f"{_fmt(item['best_cumulative_inner_calls'], 0)} | "
            f"{_fmt(item['calls_after_last_improvement'], 0)} | "
            f"{_fmt(item['wall_time_s'], 1)} | "
            f"{item['termination_reason']} |"
        )
    lines.extend(
        [
            "",
            "The three runs use the same frozen task, map, trajectory evaluator, "
            "GA seed and initialization rule. They were executed concurrently "
            "on one 12-core machine, so wall time is actual but is not a "
            "single-job benchmark.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(csv_path)
    print(json_path)
    print(md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
