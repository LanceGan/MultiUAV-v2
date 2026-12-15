"""Run selective budget sensitivity on candidates from the Gate-C diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.parallel_eval import ParallelJointEvaluator


DEFAULT_PROFILE = (
    ROOT
    / "results/v59_gate_c/20261211_u4_n24_g5_qaware_v4/"
    "full-ga-u4-n24-g5-seed20261204_profile.json"
)
DEFAULT_OUT = (
    ROOT
    / "results/v59_gate_c_p0b/20261213_budget_sensitivity"
)

INITIAL_BUDGET = {
    "level1_max_expansions": 10_000,
    "level1_max_labels_per_node": 128,
    "level2_max_expansions": 10_000,
    "level2_max_labels_per_node": 128,
    "feasible_fallback_weight": 1.0,
}
BUDGET_FIELDS = (
    "level1_max_expansions",
    "level1_max_labels_per_node",
    "level2_max_expansions",
    "level2_max_labels_per_node",
)


def _select_evenly(records: list[dict], count: int) -> list[dict]:
    if len(records) <= count:
        return list(records)
    indices = {
        round(index * (len(records) - 1) / (count - 1))
        for index in range(count)
    }
    return [records[index] for index in sorted(indices)]


def _failure_kind(record: dict) -> str:
    reason = str(record.get("failure_reason") or "")
    if "expansion budget exhausted" in reason:
        return "expansion_budget"
    if "per-node label cap exceeded" in reason:
        return "label_cap"
    if record.get("status") == "FEASIBLE":
        return "feasible_control"
    return "other"


def _leg_number(record: dict) -> str:
    reason = str(record.get("failure_reason") or "")
    if "return leg" in reason:
        return "return"
    match = re.search(r"Q-aware leg (\d+)", reason)
    return match.group(1) if match else "unknown"


def _select_candidates(profile: dict) -> list[dict]:
    evaluated = list(profile["evaluated"])
    expansions = [
        record
        for record in evaluated
        if _failure_kind(record) == "expansion_budget"
    ]
    caps = [
        record
        for record in evaluated
        if _failure_kind(record) == "label_cap"
    ]
    feasible = [
        record
        for record in evaluated
        if record.get("status") == "FEASIBLE"
    ]

    expansions.sort(
        key=lambda record: (
            int(record["generation"]),
            _leg_number(record) == "return",
            _leg_number(record),
            record["candidate_key"],
        )
    )
    return_failures = [
        record
        for record in expansions
        if _leg_number(record) == "return"
    ]
    task_failures = [
        record
        for record in expansions
        if _leg_number(record) != "return"
    ]
    selected_expansion = [
        *_select_evenly(return_failures, 4),
        *_select_evenly(task_failures, 8),
    ]
    selected_expansion = _select_evenly(
        sorted(
            selected_expansion,
            key=lambda record: (
                int(record["generation"]),
                _leg_number(record),
                record["candidate_key"],
            ),
        ),
        12,
    )

    feasible.sort(
        key=lambda record: (
            float(record["energy_J"]),
            record["candidate_key"],
        )
    )
    controls = []
    if feasible:
        control_indices = {
            0,
            min(1, len(feasible) - 1),
            len(feasible) // 2,
            len(feasible) - 1,
        }
        controls = [
            feasible[index] for index in sorted(control_indices)
        ]

    selected = []
    seen = set()
    for group, records in (
        ("expansion", selected_expansion),
        ("label_cap", caps),
        ("control", controls),
    ):
        for record in records:
            key = record["candidate_key"]
            if key in seen:
                continue
            seen.add(key)
            selected.append(
                {
                    "selection_group": group,
                    "original_status": record["status"],
                    "original_failure_reason": record.get("failure_reason"),
                    "original_failure_kind": _failure_kind(record),
                    "original_failure_leg": _leg_number(record),
                    "original_generation": int(record["generation"]),
                    "original_source": record["source"],
                    "original_energy_J": record.get("energy_J"),
                    "candidate_key": key,
                    "routes": [
                        [int(task) for task in route]
                        for route in record["routes"]
                    ],
                }
            )
    return selected


def _budget_key(budget: dict) -> tuple[int, int, int, int]:
    return (
        int(budget["level1_max_expansions"]),
        int(budget["level1_max_labels_per_node"]),
        int(budget["level2_max_expansions"]),
        int(budget["level2_max_labels_per_node"]),
    )


def _compact_attempt(
    candidate: dict,
    budget: dict,
    result: dict,
    *,
    round_index: int,
) -> dict:
    return {
        "round": round_index,
        "selection_group": candidate["selection_group"],
        "candidate_key": candidate["candidate_key"],
        "routes": candidate["routes"],
        "original_status": candidate["original_status"],
        "original_failure_reason": candidate["original_failure_reason"],
        "original_failure_kind": candidate["original_failure_kind"],
        "original_failure_leg": candidate["original_failure_leg"],
        **_budget_key_dict(budget),
        **result,
    }


def _budget_key_dict(budget: dict) -> dict:
    return {
        "level1_max_expansions": int(budget["level1_max_expansions"]),
        "level1_max_labels_per_node": int(
            budget["level1_max_labels_per_node"]
        ),
        "level2_max_expansions": int(budget["level2_max_expansions"]),
        "level2_max_labels_per_node": int(
            budget["level2_max_labels_per_node"]
        ),
        "feasible_fallback_weight": float(
            budget.get("feasible_fallback_weight", 1.0)
        ),
    }


def _evaluate_group(
    candidates: list[dict],
    budget: dict,
    *,
    workers: int,
    round_index: int,
) -> list[dict]:
    evaluator = ParallelJointEvaluator(
        root=ROOT,
        uav_count=4,
        upload_interval_s=0.05,
        service_lp_interval_s=0.5,
        workers=workers,
        planner_mode="qaware_resource_mcoa",
        allow_level2=True,
        **budget,
    )
    started = time.perf_counter()
    try:
        results = evaluator.evaluate_many(
            candidate["routes"] for candidate in candidates
        )
    finally:
        evaluator.close()
    elapsed = time.perf_counter() - started
    assert len(results) == len(candidates)
    attempts = []
    for candidate, result in zip(candidates, results):
        attempt = _compact_attempt(
            candidate,
            budget,
            result,
            round_index=round_index,
        )
        attempt["batch_wall_time_s"] = float(elapsed)
        attempts.append(attempt)
    return attempts


def _first_failed_leg(attempt: dict) -> dict | None:
    for leg in attempt.get("qaware_leg_diagnostics") or ():
        if not leg.get("feasible"):
            return leg
    failure = attempt.get("qaware_planning_failure") or {}
    return failure or None


def _next_budget(attempt: dict) -> tuple[dict | None, str | None]:
    leg = _first_failed_leg(attempt)
    if leg is None:
        return None, None
    level1_search_failed = leg.get("level1_outcome") == "SEARCH_FAILED"
    level2_triggered = bool(leg.get("level2_triggered"))
    if level1_search_failed:
        level = "level1"
    elif level2_triggered:
        level = "level2"
    else:
        return None, "no_level_classified"

    current_expansions = int(attempt[f"{level}_max_expansions"])
    current_labels = int(attempt[f"{level}_max_labels_per_node"])
    reason = leg.get("truncation_reason")
    budget = {
        key: int(attempt[key])
        for key in BUDGET_FIELDS
    }
    budget["feasible_fallback_weight"] = float(
        attempt.get("feasible_fallback_weight", 1.0)
    )

    if reason == "expansion_budget_exhausted":
        for value in (20_000, 50_000, 100_000):
            if value > current_expansions:
                budget[f"{level}_max_expansions"] = value
                return budget, f"{level}_expansion_{value}"
    if reason == "per_node_label_cap_exceeded":
        for value in (256, 512):
            if value > current_labels:
                budget[f"{level}_max_labels_per_node"] = value
                return budget, f"{level}_label_cap_{value}"

    # If expansion alone did not explain the failure, test the label cap at
    # the current expansion level. This is selective, not a Cartesian sweep.
    if current_expansions >= 100_000 and current_labels < 512:
        budget[f"{level}_max_labels_per_node"] = (
            256 if current_labels < 256 else 512
        )
        return (
            budget,
            f"{level}_label_cap_{budget[f'{level}_max_labels_per_node']}",
        )
    return None, "budget_hypothesis_exhausted"


def _write_csv(path: Path, rows: list[dict]) -> None:
    scalar_rows = []
    for row in rows:
        scalar_rows.append(
            {
                key: (
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(value, (dict, list, tuple))
                    else value
                )
                for key, value in row.items()
            }
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar_rows[0]))
        writer.writeheader()
        writer.writerows(scalar_rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--feasible-fallback-weight", type=float, default=1.0)
    args = parser.parse_args(argv)

    profile_path = Path(args.profile)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    selected = _select_candidates(profile)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selection_path = out_dir / "selected_candidates.json"
    selection_path.write_text(
        json.dumps(selected, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    all_attempts: list[dict] = []
    decisions: list[dict] = []
    initial_budget = dict(INITIAL_BUDGET)
    initial_budget["feasible_fallback_weight"] = float(
        args.feasible_fallback_weight
    )
    assignments = {
        _budget_key(initial_budget): (initial_budget, list(selected))
    }
    for round_index in range(args.max_rounds + 1):
        if not assignments:
            break
        next_assignments: dict[
            tuple[int, int, int, int],
            tuple[dict, list[dict]],
        ] = {}
        for (_key, (budget, candidates)) in sorted(assignments.items()):
            attempts = _evaluate_group(
                candidates,
                budget,
                workers=args.workers,
                round_index=round_index,
            )
            all_attempts.extend(attempts)
            selected_by_key = {
                item["candidate_key"]: item for item in selected
            }
            for attempt in attempts:
                if attempt.get("status") == "FEASIBLE":
                    decisions.append(
                        {
                            "candidate_key": attempt["candidate_key"],
                            "round": round_index,
                            "decision": "feasible",
                            "next_budget_reason": None,
                        }
                    )
                    continue
                next_budget, reason = _next_budget(attempt)
                decisions.append(
                    {
                        "candidate_key": attempt["candidate_key"],
                        "round": round_index,
                        "decision": (
                            "retry" if next_budget is not None else "stop"
                        ),
                        "next_budget_reason": reason,
                        "first_failed_leg": _first_failed_leg(attempt),
                    }
                )
                if next_budget is None:
                    continue
                next_key = _budget_key(next_budget)
                _budget, grouped = next_assignments.setdefault(
                    next_key,
                    (next_budget, []),
                )
                grouped.append(
                    selected_by_key[attempt["candidate_key"]]
                )
        assignments = next_assignments

    attempts_path = out_dir / "attempts.jsonl"
    attempts_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in all_attempts
        ),
        encoding="utf-8",
    )
    _write_csv(out_dir / "attempts.csv", all_attempts)
    (out_dir / "decisions.json").write_text(
        json.dumps(decisions, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    latest_by_candidate = {}
    for attempt in all_attempts:
        latest_by_candidate[attempt["candidate_key"]] = attempt
    summary = {
        "profile": str(profile_path),
        "selected": len(selected),
        "selected_by_group": {
            group: sum(
                item["selection_group"] == group for item in selected
            )
            for group in ("expansion", "label_cap", "control")
        },
        "attempts": len(all_attempts),
        "final_feasible": sum(
            attempt.get("status") == "FEASIBLE"
            for attempt in latest_by_candidate.values()
        ),
        "final_not_found": sum(
            attempt.get("status") == "NOT_FOUND"
            for attempt in latest_by_candidate.values()
        ),
        "results": [
            {
                "candidate_key": item["candidate_key"],
                "selection_group": item["selection_group"],
                "original_status": item["original_status"],
                "original_failure_reason": item["original_failure_reason"],
                "final_status": latest_by_candidate[item["candidate_key"]].get(
                    "status"
                ),
                "final_energy_J": latest_by_candidate[item["candidate_key"]].get(
                    "energy_J"
                ),
                "final_failure_reason": latest_by_candidate[
                    item["candidate_key"]
                ].get("failure_reason"),
                "final_budget": {
                    key: latest_by_candidate[item["candidate_key"]][key]
                    for key in INITIAL_BUDGET
                },
            }
            for item in selected
        ],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(out_dir / "summary.json")
    print(attempts_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
