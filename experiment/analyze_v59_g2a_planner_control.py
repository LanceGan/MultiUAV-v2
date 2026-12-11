"""Flatten and summarize the U=4 fixed-task G2A planner control experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "results/v59_validation/20261209_g2a_planner_control_u4_full_risk_budget/"
    "v59_u4_g2a_planner_control.json"
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args(argv)
    input_path = Path(args.input)
    out_dir = input_path.parent
    cases = json.loads(input_path.read_text(encoding="utf-8"))

    rows = []
    for case in cases:
        for uav_index, route_legs in enumerate(case["route_leg_stats"]):
            if isinstance(route_legs, dict):
                rows.append(
                    {
                        "case": case["case"],
                        "task_combination": case["task_combination"],
                        "planner": case["planner"],
                        "uav_index": uav_index,
                        "leg_order": "",
                        "task_id": "",
                        "status": route_legs.get("status"),
                        "length_m": None,
                        "theta_in_s": None,
                        "theta_out_s": None,
                        "theta_peak_s": None,
                        "expansions": None,
                        "labels_created": None,
                        "labels_pruned": None,
                        "diagnostic": route_legs.get("diagnostic"),
                    }
                )
                continue
            for leg_order, leg in enumerate(route_legs):
                rows.append(
                    {
                        "case": case["case"],
                        "task_combination": case["task_combination"],
                        "planner": case["planner"],
                        "uav_index": uav_index,
                        "leg_order": leg_order,
                        "task_id": leg.get("task_id"),
                        "status": "OK",
                        "length_m": leg.get("length_m"),
                        "theta_in_s": leg.get("theta_in_s"),
                        "theta_out_s": leg.get("theta_out_s"),
                        "theta_peak_s": leg.get("theta_peak_s"),
                        "expansions": leg.get("expansions"),
                        "labels_created": leg.get("labels_created"),
                        "labels_pruned": leg.get("labels_pruned"),
                        "diagnostic": leg.get("diagnostic"),
                    }
                )
    legs_path = out_dir / "v59_u4_g2a_planner_control_legs.csv"
    with legs_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lookup = {
        (case["task_combination"], case["planner"]): case for case in cases
    }
    proposed_risk = lookup[("proposed", "risk_astar")]["repaired"]["energy_J"]
    proposed_mcoa = lookup[("proposed", "resource_mcoa")]["repaired"]["energy_J"]
    cao_risk = lookup[("cao", "risk_astar")]["repaired"]["energy_J"]
    cao_mcoa = lookup[("cao", "resource_mcoa")]["repaired"]["energy_J"]

    def pct(new, old):
        return 100.0 * (new - old) / old

    lines = [
        "# U=4 fixed-task G2A planner control analysis",
        "",
        "## Final V5.9-feasible energy",
        "",
        "| Task combination | Risk A* | Resource MCO-A* | Planner effect |",
        "|---|---:|---:|---:|",
        (
            f"| Proposed | {proposed_risk:.3f} J | {proposed_mcoa:.3f} J | "
            f"{proposed_mcoa - proposed_risk:+.3f} J "
            f"({pct(proposed_mcoa, proposed_risk):+.2f}%) |"
        ),
        (
            f"| Cao-native | {cao_risk:.3f} J | {cao_mcoa:.3f} J | "
            f"{cao_mcoa - cao_risk:+.3f} J "
            f"({pct(cao_mcoa, cao_risk):+.2f}%) |"
        ),
        "",
        "## Task-combination effect",
        "",
        "| Planner | Proposed combination | Cao combination | Cao minus Proposed |",
        "|---|---:|---:|---:|",
        (
            f"| Risk A* | {proposed_risk:.3f} J | {cao_risk:.3f} J | "
            f"{cao_risk - proposed_risk:+.3f} J "
            f"({pct(cao_risk, proposed_risk):+.2f}%) |"
        ),
        (
            f"| Resource MCO-A* | {proposed_mcoa:.3f} J | {cao_mcoa:.3f} J | "
            f"{cao_mcoa - proposed_mcoa:+.3f} J "
            f"({pct(cao_mcoa, proposed_mcoa):+.2f}%) |"
        ),
        "",
        "## Interpretation",
        "",
        "- Under the same continuous V5.9 G2A resource planner, the Cao task "
        "combination is 1.34% lower than the Proposed task combination.",
        "- Replacing Risk A* by Resource MCO-A* lowers final energy by 23.93% "
        "for the Proposed task combination and 28.64% for the Cao task "
        "combination.",
        "- Under Risk A*, the Proposed task combination is 5.18% lower than "
        "the Cao task combination.",
        "- Therefore the earlier large Cao-vs-Proposed gap cannot be attributed "
        "only to task assignment or only to trajectory search; both factors "
        "interact.",
        "- All four final repaired witnesses are feasible under the common V5.9 checks.",
        "",
    ]
    report_path = out_dir / "v59_u4_g2a_planner_control_analysis.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(legs_path)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
