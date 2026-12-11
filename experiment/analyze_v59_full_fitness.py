"""Analyze V5.9 full-fitness GA/PSO logs and proxy ranking quality."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GA = ROOT / "results/v59_full_fitness/20261206_u4_n24_g10/ga_uniform_local_period"
DEFAULT_PSO = ROOT / "results/v59_full_fitness/20261206_u4_n24_g10/pso"


def _profile(root: Path) -> Path:
    matches = sorted(root.glob("*_profile.json"))
    if len(matches) != 1:
        raise ValueError(f"expected one profile in {root}, found {len(matches)}")
    return matches[0]


def _fitness_key(record):
    if record["status"] == "FEASIBLE" and record.get("energy_J") is not None:
        return (0, float(record["energy_J"]))
    if record["status"] == "INFEASIBLE":
        energy = record.get("energy_J")
        return (
            1,
            float(energy) if energy is not None else float("inf"),
        )
    if record["status"] == "NOT_FOUND":
        return (2, float(record.get("service_deficit_bits") or 0.0))
    return (3, float("inf"))


def _rank_quality(records: list[dict]) -> dict:
    feasible = [
        record
        for record in records
        if record["status"] == "FEASIBLE"
        and record.get("energy_J") is not None
    ]
    if len(feasible) < 3:
        return {
            "n_feasible": len(feasible),
            "spearman": None,
            "kendall_tau": None,
            "top1_agreement": None,
            "top2_recall": None,
            "top4_recall": None,
            "best_actual_proxy_rank": None,
        }
    proxy = np.asarray([float(record["proxy_score"]) for record in feasible])
    actual = np.asarray([float(record["energy_J"]) for record in feasible])
    spearman = spearmanr(proxy, actual)
    kendall = kendalltau(proxy, actual)
    by_generation = defaultdict(list)
    for record in feasible:
        by_generation[int(record["generation"])].append(record)
    top1 = []
    top2 = []
    top4 = []
    feasible_outside_top2 = 0
    feasible_outside_top4 = 0
    excluded_energies = []
    for generation_records in by_generation.values():
        if len(generation_records) < 2:
            continue
        proxy_ranked = sorted(
            generation_records,
            key=lambda record: (
                float(record["proxy_score"]),
                record["candidate_key"],
            ),
        )
        actual_best = min(generation_records, key=_fitness_key)
        actual_best_id = actual_best["candidate_ordinal"]
        top1.append(proxy_ranked[0]["candidate_ordinal"] == actual_best_id)
        top2.append(
            actual_best_id
            in {
                record["candidate_ordinal"]
                for record in proxy_ranked[: min(2, len(proxy_ranked))]
            }
        )
        top4.append(
            actual_best_id
            in {
                record["candidate_ordinal"]
                for record in proxy_ranked[: min(4, len(proxy_ranked))]
            }
        )
        top2_ids = {
            record["candidate_ordinal"]
            for record in proxy_ranked[: min(2, len(proxy_ranked))]
        }
        top4_ids = {
            record["candidate_ordinal"]
            for record in proxy_ranked[: min(4, len(proxy_ranked))]
        }
        outside_two = [
            record
            for record in generation_records
            if record["candidate_ordinal"] not in top2_ids
        ]
        outside_four = [
            record
            for record in generation_records
            if record["candidate_ordinal"] not in top4_ids
        ]
        feasible_outside_top2 += len(outside_two)
        feasible_outside_top4 += len(outside_four)
        excluded_energies.extend(
            float(record["energy_J"]) for record in outside_two
        )
    global_proxy_ranked = sorted(
        feasible,
        key=lambda record: (
            float(record["proxy_score"]),
            record["candidate_key"],
        ),
    )
    global_actual_best = min(feasible, key=_fitness_key)
    return {
        "n_feasible": len(feasible),
        "spearman": float(spearman.statistic),
        "kendall_tau": float(kendall.statistic),
        "top1_agreement": sum(top1) / len(top1) if top1 else None,
        "top2_recall": sum(top2) / len(top2) if top2 else None,
        "top4_recall": sum(top4) / len(top4) if top4 else None,
        "feasible_outside_proxy_top2": feasible_outside_top2,
        "feasible_outside_proxy_top4": feasible_outside_top4,
        "minimum_energy_outside_proxy_top2_J": (
            min(excluded_energies) if excluded_energies else None
        ),
        "best_actual_proxy_rank": (
            next(
                index
                for index, record in enumerate(global_proxy_ranked)
                if record["candidate_ordinal"]
                == global_actual_best["candidate_ordinal"]
            )
            + 1
        ),
    }


def _summary(label: str, root: Path) -> dict:
    path = _profile(root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload["evaluated"]
    request_status_counts = Counter(record["status"] for record in records)
    source_counts = Counter(record["source"] for record in records)
    executed = [
        record for record in records if record.get("full_eval_executed")
    ]
    executed_status_counts = Counter(record["status"] for record in executed)
    timings = defaultdict(float)
    for record in executed:
        for stage, seconds in (record.get("timings_s") or {}).items():
            timings[stage] += float(seconds)
    best = payload.get("best_compact")
    feasible_records = [
        record for record in executed if record["status"] == "FEASIBLE"
    ]
    best_record = (
        min(feasible_records, key=lambda record: float(record["energy_J"]))
        if feasible_records
        else None
    )
    history = [dict(row) for row in payload["history"]]
    if payload["method"] == "pso":
        records_by_generation = defaultdict(list)
        for record in records:
            records_by_generation[int(record["generation"])].append(record)
        cumulative_best = None
        for row in history:
            generation = int(row["generation"])
            generation_records = records_by_generation[generation]
            particle_records = [
                record
                for record in generation_records
                if record["source"] == ("initialization" if generation == 0 else "particle")
            ]
            unique_particles = len(
                {record["candidate_key"] for record in particle_records}
            )
            row["population_size"] = len(particle_records)
            row["unique_population"] = unique_particles
            row["duplicate_population_rate"] = (
                1.0 - unique_particles / len(particle_records)
                if particle_records
                else 0.0
            )
            current_records = [
                record
                for record in generation_records
                if record["source"] != "2-opt"
            ]
            for record in current_records:
                if (
                    record["status"] == "FEASIBLE"
                    and record.get("energy_J") is not None
                    and (
                        cumulative_best is None
                        or float(record["energy_J"]) < cumulative_best
                    )
                ):
                    cumulative_best = float(record["energy_J"])
            local_records = [
                record
                for record in generation_records
                if record["source"] == "2-opt"
            ]
            local_best = min(
                (
                    float(record["energy_J"])
                    for record in local_records
                    if record["status"] == "FEASIBLE"
                    and record.get("energy_J") is not None
                ),
                default=None,
            )
            row["local_attempts"] = len(local_records)
            row["local_accepted"] = int(
                local_best is not None
                and (cumulative_best is None or local_best < cumulative_best)
            )
            if local_best is not None and (
                cumulative_best is None or local_best < cumulative_best
            ):
                cumulative_best = local_best

    return {
        "label": label,
        "profile": str(path),
        "method": payload["method"],
        "population_size": payload["population_size"],
        "generations": payload["generations"],
        "workers": payload["workers"],
        "full_evaluations": payload["full_evaluations"],
        "cache_hits": payload["cache_hits"],
        "termination_reason": payload["termination_reason"],
        "search_wall_time_s": payload["search_wall_time_s"],
        "total_wall_time_s": payload["total_wall_time_s"],
        "initial_population_hash": payload["initial_population_hash"],
        "best_energy_J": payload["best_energy_J"],
        "best_makespan_s": payload["best_makespan_s"],
        "status": payload["status"],
        "request_status_counts": dict(request_status_counts),
        "executed_status_counts": dict(executed_status_counts),
        "source_counts": dict(source_counts),
        "feasible_rate": (
            executed_status_counts.get("FEASIBLE", 0) / len(executed)
            if executed
            else None
        ),
        "astar_calls": sum(
            int(record.get("base_astar_calls") or 0)
            for record in executed
        ),
        "qaware_astar_attempts": sum(
            int(record.get("qaware_astar_attempts") or 0)
            for record in executed
        ),
        "edge_hold_scheduling_calls": sum(
            int(record.get("edge_hold_scheduling_calls") or 0)
            for record in executed
        ),
        "collision_repair_attempts": sum(
            int(record.get("collision_repair_attempts") or 0)
            for record in executed
        ),
        "timings_s": dict(timings),
        "proxy_rank": _rank_quality(executed),
        "best_record": {
            "generation": None if best_record is None else best_record["generation"],
            "source": None if best_record is None else best_record["source"],
            "energy_J": None if best_record is None else best_record["energy_J"],
            "full_eval_id": (
                None if best_record is None else best_record["full_eval_id"]
            ),
        },
        "history": history,
        "best": best,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ga-dir", default=str(DEFAULT_GA))
    parser.add_argument("--pso-dir", default=str(DEFAULT_PSO))
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/v59_full_fitness/20261206_u4_n24_g10/analysis_uniform"),
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = [
        _summary("GA", Path(args.ga_dir)),
        _summary("PSO", Path(args.pso_dir)),
    ]
    json_path = out_dir / "full_fitness_analysis.json"
    json_path.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    csv_path = out_dir / "full_fitness_analysis.csv"
    generation_csv_path = out_dir / "full_fitness_generations.csv"
    fields = [
        "label",
        "population_size",
        "generations",
        "full_evaluations",
        "cache_hits",
        "feasible_rate",
        "best_energy_J",
        "best_makespan_s",
        "search_wall_time_s",
        "astar_calls",
        "qaware_astar_attempts",
        "edge_hold_scheduling_calls",
        "collision_repair_attempts",
        "termination_reason",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({field: summary.get(field) for field in fields})
    generation_rows = []
    for summary in summaries:
        for row in summary["history"]:
            generation_rows.append({"method": summary["label"], **row})
    generation_fields = list(
        dict.fromkeys(
            field
            for row in generation_rows
            for field in row
        )
    )
    with generation_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=generation_fields,
        )
        writer.writeheader()
        writer.writerows(generation_rows)
    report_path = out_dir / "full_fitness_analysis.md"
    lines = [
        "# U=4 full-fitness generational diagnostic",
        "",
        "| Method | Full evals | Cache hits | Feasible rate | Best energy (kJ) | Wall time (s) | A* calls | Q-aware attempts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| "
            f"{summary['label']} | {summary['full_evaluations']} | "
            f"{summary['cache_hits']} | "
            f"{summary['feasible_rate'] * 100:.1f}% | "
            f"{summary['best_energy_J'] / 1000.0:.3f} | "
            f"{summary['total_wall_time_s']:.1f} | "
            f"{summary['astar_calls']} | "
            f"{summary['qaware_astar_attempts']} |"
        )
    lines.extend(
        [
            "",
            "| Method | Spearman | Kendall tau | Top-1 agreement | Top-2 recall | Top-4 recall | Best actual proxy rank |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        rank = summary["proxy_rank"]
        lines.append(
            "| "
            f"{summary['label']} | {rank['spearman']:.3f} | "
            f"{rank['kendall_tau']:.3f} | "
            f"{rank['top1_agreement'] * 100:.1f}% | "
            f"{rank['top2_recall'] * 100:.1f}% | "
            f"{rank['top4_recall'] * 100:.1f}% | "
            f"{rank['best_actual_proxy_rank']} |"
        )
    lines.extend(
        [
            "",
            "| Method | Best found at generation | Source | Full eval ID |",
            "|---|---|---|---:|",
        ]
    )
    for summary in summaries:
        best_record = summary["best_record"]
        lines.append(
            "| "
            f"{summary['label']} | {best_record['generation']} | "
            f"{best_record['source']} | {best_record['full_eval_id']} |"
        )
    lines.extend(
        [
            "",
            "## Per-generation records",
            "",
            "| Method | Gen | New eval | Cache hit | Feasible / executed | Feasible rate | Best energy (kJ) | Local attempts / accepted |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        for row in summary["history"]:
            executed = row.get("new_full_evaluations", 0)
            feasible = row.get("executed_feasible_count", 0)
            rate = row.get("executed_feasible_rate")
            best_energy = row.get("best_feasible_energy_J")
            lines.append(
                "| "
                f"{summary['label']} | {row['generation']} | "
                f"{executed} | {row.get('new_cache_hits', 0)} | "
                f"{feasible}/{executed} | "
                f"{'NA' if rate is None else f'{rate * 100:.1f}%'} | "
                f"{'NA' if best_energy is None else f'{best_energy / 1000.0:.3f}'} | "
                f"{row.get('local_attempts', 0)} / {row.get('local_accepted', 0)} |"
            )
    lines.extend(
        [
            "",
            "Initial population hashes: "
            + ", ".join(
                f"{summary['label']}={summary['initial_population_hash']}"
                for summary in summaries
            ),
            "",
            "Initial population hashes are identical: "
            + (
                "yes"
                if len({summary["initial_population_hash"] for summary in summaries})
                == 1
                else "no"
            ),
            "",
            "Timing is the sum of recorded planning, collision-repair and "
            "edge-hold stage times inside successful full evaluations; it is "
            "CPU-stage time across parallel workers, not wall time.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path)
    print(generation_csv_path)
    print(json_path)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
