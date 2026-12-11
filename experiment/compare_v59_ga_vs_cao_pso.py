"""Compare the current GA with the budget-matched Cao EEAP-PSO baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CURRENT = {
    2: ROOT
    / "results/v59_diagnostics/20261205_u2_budget_060/v59_u2_ga_profile.json",
    3: ROOT
    / "results/v59_diagnostics/20261205_u3_budget_060/v59_u3_ga_profile.json",
    4: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_060/v59_u4_ga_profile.json",
}
BASELINE = {
    2: ROOT
    / "results/v59_baseline/20261205_cao_eeap_pso/u2/v59_u2_cao_pso_profile.json",
    3: ROOT
    / "results/v59_baseline/20261205_cao_eeap_pso/u3/v59_u3_cao_pso_profile.json",
    4: ROOT
    / "results/v59_baseline/20261205_cao_eeap_pso/u4/v59_u4_cao_pso_profile.json",
}


def _canonical(routes) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(tuple(int(task) for task in route) for route in routes))


def _row(method: str, uav_count: int, path: Path, payload: dict) -> dict:
    best = payload["refined_best"]
    return {
        "method": method,
        "uav_count": uav_count,
        "status": payload["status"],
        "inner_calls": payload["inner_calls"],
        "wall_time_s": payload["wall_time_s"],
        "energy_J": payload["best_energy_J"],
        "makespan_s": payload["best_makespan_s"],
        "max_contiguous_expected_outage_s": max(
            route["g2a"]["max_theta_s"] for route in best["route_results"]
        ),
        "min_safety_distance_m": min(
            item["minimum_distance_m"] for item in best["separation"]
        ),
        "qos": bool(all(best["checks"].values())),
        "routes": payload["best_routes"],
        "profile": str(path.relative_to(ROOT)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/v59_baseline/20261205_comparison"),
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    current_payloads = {
        u: json.loads(path.read_text(encoding="utf-8"))
        for u, path in CURRENT.items()
    }
    baseline_payloads = {
        u: json.loads(path.read_text(encoding="utf-8"))
        for u, path in BASELINE.items()
    }
    rows = []
    for uav_count in (2, 3, 4):
        rows.append(
            _row("Current GA", uav_count, CURRENT[uav_count], current_payloads[uav_count])
        )
        rows.append(
            _row(
                "Cao EEAP-PSO",
                uav_count,
                BASELINE[uav_count],
                baseline_payloads[uav_count],
            )
        )
    by_key = {(row["method"], row["uav_count"]): row for row in rows}
    comparison_rows = []
    for uav_count in (2, 3, 4):
        current = by_key[("Current GA", uav_count)]
        baseline = by_key[("Cao EEAP-PSO", uav_count)]
        comparison_rows.append(
            {
                "uav_count": uav_count,
                "current_energy_J": current["energy_J"],
                "baseline_energy_J": baseline["energy_J"],
                "baseline_minus_current_J": (
                    baseline["energy_J"] - current["energy_J"]
                ),
                "baseline_energy_increase_percent": (
                    (baseline["energy_J"] - current["energy_J"])
                    / current["energy_J"]
                    * 100.0
                ),
                "current_makespan_s": current["makespan_s"],
                "baseline_makespan_s": baseline["makespan_s"],
                "same_canonical_partition": (
                    _canonical(current["routes"])
                    == _canonical(baseline["routes"])
                ),
                "current_qos": current["qos"],
                "baseline_qos": baseline["qos"],
                "current_inner_calls": current["inner_calls"],
                "baseline_inner_calls": baseline["inner_calls"],
            }
        )

    csv_path = out_dir / "v59_ga_vs_cao_eeap_pso.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparison_csv = out_dir / "v59_ga_vs_cao_eeap_pso_summary.csv"
    with comparison_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(comparison_rows[0]),
        )
        writer.writeheader()
        writer.writerows(comparison_rows)
    summary_json = out_dir / "v59_ga_vs_cao_eeap_pso.json"
    summary_json.write_text(
        json.dumps(
            {
                "scope": (
                    "Same frozen maps/tasks, exact-six-task protocol, route "
                    "surrogate, joint edge-hold evaluator, seed and 60-call budget."
                ),
                "baseline_adaptation": (
                    "Cao EEAP-PSO dynamics and 2-opt adapted to multi-UAV "
                    "decoding; the original single-UAV cargo/payload model is "
                    "not transplanted."
                ),
                "rows": rows,
                "comparison": comparison_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    md_path = out_dir / "v59_ga_vs_cao_eeap_pso.md"
    lines = [
        "# Current GA versus Cao EEAP-PSO baseline",
        "",
        "| U | Current energy (kJ) | Baseline energy (kJ) | Baseline increase | Current makespan (s) | Baseline makespan (s) | Same canonical partition | QoS |",
        "|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in comparison_rows:
        lines.append(
            "| "
            f"{row['uav_count']} | "
            f"{row['current_energy_J'] / 1000.0:.3f} | "
            f"{row['baseline_energy_J'] / 1000.0:.3f} | "
            f"{row['baseline_energy_increase_percent']:.3f}% | "
            f"{row['current_makespan_s']:.3f} | "
            f"{row['baseline_makespan_s']:.3f} | "
            f"{'yes' if row['same_canonical_partition'] else 'no'} | "
            f"{'PASS' if row['current_qos'] and row['baseline_qos'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "Both methods use 60 real inner calls and report only complete feasible solutions.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(csv_path)
    print(comparison_csv)
    print(summary_json)
    print(md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
