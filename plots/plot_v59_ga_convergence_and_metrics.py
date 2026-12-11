"""Plot V5.9 GA convergence and export the U=2/3/4 final-result table."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SKILL_SCRIPTS = Path(
    os.environ.get(
        "NATURE_FIGURE_SCRIPTS",
        str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"),
    )
)
sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment

from v59.edge_hold import (
    HoldAction,
    fixed_sector_capacity_profile,
    schedule_edge_hold_multistart,
)
from v59.radio import V59RadioMap


PROFILES = {
    2: ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u2/v59_u2_ga_profile.json",
    3: ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u3/v59_u3_ga_profile.json",
    4: ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u4/v59_u4_ga_profile.json",
}
SYSTEM_CONFIG = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
TASK_FILE = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
MAP_MANIFEST = ROOT / "configs/v59/radio_map_manifest.json"
DEFAULT_OUTDIR = ROOT / "results/figs_v59_ga_convergence_and_summary_20261205"

UAV_COLORS = {
    2: "#0072B2",
    3: "#D55E00",
    4: "#009E73",
}
INK = "#202020"
GRID = "#D8D8D8"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.4,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-ga-convergence-and-final-metrics",
        }
    )


def _load_scenarios() -> dict[int, dict]:
    payload = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    return {
        int(scenario["U"]): scenario
        for scenario in payload["scenarios"]
    }


def _to_hold_actions(uav_index: int, route: dict) -> tuple[HoldAction, ...]:
    return tuple(
        HoldAction(
            uav_index=uav_index,
            action_index=index,
            start_m=(float(action["start_m"][0]), float(action["start_m"][1])),
            stop_m=(float(action["stop_m"][0]), float(action["stop_m"][1])),
            start_time_s=float(action["start_time_s"]),
            stop_time_s=float(action["stop_time_s"]),
        )
        for index, action in enumerate(route["actions"])
    )


def _reconstruct_upload_trace(
    report: dict,
    scenario: dict,
    radio: V59RadioMap,
    system_config: dict,
) -> dict:
    """Recover effective-upload occupancy from the frozen final route.

    The profile stores the scheduler totals but omits its large action trace.
    Re-running the exact deterministic edge-hold scheduler recovers the actual
    release/stop times needed for an honest effective-rate denominator.
    """
    task_payload_bits = {
        int(task["task_id"]): int(task["payload_MB"]) * 8_000_000
        for task in scenario["tasks"]
    }
    actions_by_uav = tuple(
        _to_hold_actions(uav_index, route)
        for uav_index, route in enumerate(report["route_results"])
    )
    collection_events = tuple(
        tuple(
            (
                float(event["time_s"]),
                int(event["task_id"]),
                task_payload_bits[int(event["task_id"])],
            )
            for event in route["collection_events_s"]
        )
        for route in report["route_results"]
    )
    cache: dict[tuple[int, int, int], object] = {}

    def profile_for(action: HoldAction, sector_id: int):
        key = (action.uav_index, action.action_index, int(sector_id))
        profile = cache.get(key)
        if profile is None:
            profile = fixed_sector_capacity_profile(
                radio,
                action,
                int(sector_id),
                integration_interval_s=min(
                    0.05, float(report["upload"]["integration_interval_s"])
                ),
            )
            cache[key] = profile
        return profile

    def capacity_for(action: HoldAction, sector_id: int) -> float:
        return float(profile_for(action, sector_id).total_bits)

    trace = schedule_edge_hold_multistart(
        actions_by_uav=actions_by_uav,
        collection_events=collection_events,
        buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
        capacity_fn=capacity_for,
        capacity_profile_fn=profile_for,
        sector_ids=radio.sector_ids,
        max_trials=8,
    )
    expected_uploaded = np.asarray(
        report["upload"]["total_uploaded_bits"], dtype=float
    )
    observed_uploaded = np.asarray(trace["total_uploaded_bits"], dtype=float)
    if not np.allclose(expected_uploaded, observed_uploaded, rtol=1e-10, atol=1.0):
        raise RuntimeError(
            "reconstructed upload total disagrees with frozen profile"
        )
    if not trace["feasible"]:
        raise RuntimeError("reconstructed edge-hold schedule is infeasible")
    return trace


def _summary_for_u(
    uav_count: int,
    *,
    scenario: dict,
    radio: V59RadioMap,
    system_config: dict,
) -> tuple[dict, dict]:
    profile_path = PROFILES[uav_count]
    report = json.loads(profile_path.read_text(encoding="utf-8"))
    if int(report["uav_count"]) != uav_count:
        raise ValueError(f"{profile_path} is not a U={uav_count} profile")
    best = report["refined_best"]
    if best.get("status") != "FEASIBLE":
        raise ValueError(f"{profile_path} has no feasible refined solution")

    trace = _reconstruct_upload_trace(best, scenario, radio, system_config)
    records = [
        record
        for record in trace["records"]
        if record["record_type"] == "action"
        and float(record["uploaded_bits"]) > 1e-9
    ]

    per_uav = []
    for uav_index, route in enumerate(best["route_results"]):
        uav_records = [
            record for record in records if int(record["uav_index"]) == uav_index
        ]
        uploaded_bits = sum(float(record["uploaded_bits"]) for record in uav_records)
        upload_time_s = sum(
            max(0.0, float(record["actual_stop_s"]) - float(record["start_s"]))
            for record in uav_records
        )
        if uploaded_bits <= 0.0 or upload_time_s <= 0.0:
            raise RuntimeError(f"U={uav_count}, UAV={uav_index} has no upload time")
        per_uav.append(
            {
                "uav_count": uav_count,
                "uav_index": uav_index,
                "task_ids": route["task_ids"],
                "energy_J": float(route["energy_J"]),
                "end_time_s": float(route["end_time_s"]),
                "max_contiguous_expected_outage_s": float(
                    route["g2a"]["max_theta_s"]
                ),
                "peak_queue_MB": float(
                    best["upload"]["peak_queue_bits"][uav_index] / 8_000_000
                ),
                "total_uploaded_MB": uploaded_bits / 8_000_000,
                "effective_upload_time_s": upload_time_s,
                "average_effective_upload_rate_MB_s": (
                    uploaded_bits / upload_time_s / 8_000_000
                ),
                "sector_switch_count": int(
                    best["upload"]["sector_switch_count"][uav_index]
                ),
            }
        )

    uploaded_bits = sum(
        float(record["uploaded_bits"]) for record in records
    )
    upload_time_s = sum(
        max(0.0, float(record["actual_stop_s"]) - float(record["start_s"]))
        for record in records
    )
    checks = dict(best["checks"])
    max_outage_s = max(
        float(route["g2a"]["max_theta_s"])
        for route in best["route_results"]
    )
    min_separation_m = min(
        float(item["minimum_distance_m"]) for item in best["separation"]
    )
    summary = {
        "uav_count": uav_count,
        "task_count": int(scenario["K"]),
        "seed": int(report["seed"]),
        "total_payload_MB": sum(
            int(task["payload_MB"]) for task in scenario["tasks"]
        ),
        "fleet_energy_J": float(best["energy_J"]),
        "makespan_s": float(best["makespan_s"]),
        "max_contiguous_expected_outage_s": max_outage_s,
        "average_effective_upload_rate_MB_s": (
            uploaded_bits / upload_time_s / 8_000_000
        ),
        "effective_upload_time_s": upload_time_s,
        "min_safety_distance_m": min_separation_m,
        "sector_switch_count": int(sum(best["upload"]["sector_switch_count"])),
        "inner_calls": int(report["inner_calls"]),
        "generations_executed": int(len(report["history"])),
        "g2a_qos_pass": bool(checks["g2a"] and max_outage_s <= 5.0),
        "upload_qos_pass": bool(checks["upload"]),
        "separation_pass": bool(checks["separation"]),
        "deadline_pass": bool(checks["deadline"]),
        "battery_pass": bool(checks["battery"]),
        "all_qos_pass": bool(all(checks.values()) and max_outage_s <= 5.0),
        "source_profile": str(profile_path.relative_to(ROOT)),
        "source_profile_sha256": _sha256(profile_path),
    }
    return summary, per_uav


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_convergence_source(path: Path, profiles: dict[int, dict]) -> None:
    rows = []
    for uav_count in sorted(profiles):
        for item in profiles[uav_count]["history"]:
            rows.append(
                {
                    "uav_count": uav_count,
                    "generation": int(item["generation"]),
                    "inner_calls": int(item["inner_calls"]),
                    "best_feasible_energy_J": item["best_feasible_energy_J"],
                    "proxy_best_J": item["proxy_best_J"],
                }
            )
    _write_csv(path, rows)


def _write_markdown(path: Path, summaries: list[dict]) -> None:
    lines = [
        "# V5.9 U=2/U=3/U=4 final metrics",
        "",
        "平均有效传输速率 = 实际上传总数据量 / 实际正速率上传占用时间。",
        "",
        "| U | K | Total energy (kJ) | Makespan (s) | Max contiguous expected outage (s) | Avg effective uplink (MB/s) | Min separation (m) | QoS |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in summaries:
        lines.append(
            "| "
            f"{row['uav_count']} | {row['task_count']} | "
            f"{row['fleet_energy_J'] / 1000.0:.3f} | "
            f"{row['makespan_s']:.3f} | "
            f"{row['max_contiguous_expected_outage_s']:.3f} | "
            f"{row['average_effective_upload_rate_MB_s']:.3f} | "
            f"{row['min_safety_distance_m']:.3f} | "
            f"{'PASS' if row['all_qos_pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "QoS checks include G2A (maximum accumulated expected outage <= 5 s), "
            "edge-hold upload, continuous separation >= 10 m, deadline <= 1000 s, "
            "and per-UAV energy <= 500 kJ.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_convergence(profiles: dict[int, dict], out_dir: Path) -> Path:
    _style()
    fig = plt.figure(figsize=(180 / 25.4, 92 / 25.4), facecolor="white")
    ax = fig.add_axes([0.105, 0.19, 0.855, 0.73])

    improvements = {}
    for uav_count in sorted(profiles):
        history = profiles[uav_count]["history"]
        generations = np.asarray(
            [item["generation"] for item in history], dtype=float
        )
        energy_kj = np.asarray(
            [item["best_feasible_energy_J"] / 1000.0 for item in history],
            dtype=float,
        )
        color = UAV_COLORS[uav_count]
        ax.step(
            generations,
            energy_kj,
            where="post",
            color=color,
            linewidth=1.55,
            solid_capstyle="round",
            zorder=3,
        )
        ax.scatter(
            generations,
            energy_kj,
            s=11,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            zorder=4,
        )
        ax.scatter(
            [generations[-1]],
            [energy_kj[-1]],
            s=34,
            facecolor="white",
            edgecolor=color,
            linewidth=1.1,
            zorder=5,
        )
        ax.annotate(
            f"U = {uav_count}: {energy_kj[-1]:.1f} kJ",
            xy=(generations[-1], energy_kj[-1]),
            xytext=(6, 4),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6.2,
            color=color,
            fontweight="bold",
        )
        improvements[uav_count] = (
            (energy_kj[-1] - energy_kj[0]) / energy_kj[0] * 100.0
        )

    max_generation = max(
        int(profiles[uav_count]["history"][-1]["generation"])
        for uav_count in profiles
    )
    ax.set_xlim(-0.35, max_generation + 2.4)
    all_energy = [
        item["best_feasible_energy_J"] / 1000.0
        for profile in profiles.values()
        for item in profile["history"]
    ]
    ax.set_ylim(
        np.floor(min(all_energy) / 5.0) * 5.0 - 2.0,
        np.ceil(max(all_energy) / 5.0) * 5.0 + 2.0,
    )
    ax.set_xticks(np.arange(0, max_generation + 1, 2))
    ax.set_xlabel("GA generation")
    ax.set_ylabel("Best feasible fleet energy (kJ)")

    improvement_text = "  |  ".join(
        f"U={uav_count}: {improvements[uav_count]:+.1f}%"
        for uav_count in sorted(improvements)
    )
    ax.text(
        0.015,
        0.76,
        f"Initial-to-final objective change: {improvement_text}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.0,
        color=INK,
    )

    base = out_dir / "v59_u234_ga_convergence"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax],
        panel_ids=["a"],
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    return base.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    system_config = json.loads(SYSTEM_CONFIG.read_text(encoding="utf-8"))
    scenarios = _load_scenarios()
    radio = V59RadioMap.from_manifest(MAP_MANIFEST, root=ROOT)
    profiles = {
        uav_count: json.loads(path.read_text(encoding="utf-8"))
        for uav_count, path in PROFILES.items()
    }

    summaries = []
    per_uav_rows = []
    for uav_count in sorted(PROFILES):
        print(f"Computing final metrics for U={uav_count}...", flush=True)
        summary, per_uav = _summary_for_u(
            uav_count,
            scenario=scenarios[uav_count],
            radio=radio,
            system_config=system_config,
        )
        summaries.append(summary)
        per_uav_rows.extend(per_uav)

    summary_csv = out_dir / "v59_u234_final_metrics.csv"
    per_uav_csv = out_dir / "v59_u234_per_uav_metrics.csv"
    convergence_csv = out_dir / "v59_u234_ga_convergence.source-data.csv"
    markdown_path = out_dir / "v59_u234_final_metrics.md"
    _write_csv(summary_csv, summaries)
    _write_csv(per_uav_csv, per_uav_rows)
    _write_convergence_source(convergence_csv, profiles)
    _write_markdown(markdown_path, summaries)
    convergence_png = _plot_convergence(profiles, out_dir)

    report = {
        "figure_claim": (
            "The fixed-budget dual-map edge-hold optimizer reaches verified "
            "feasible fleet-energy incumbents for U=2, U=3 and U=4 while "
            "satisfying the implemented communication and safety QoS checks."
        ),
        "backend": "python/matplotlib",
        "archetype": "quantitative grid (single-panel convergence + tabular summary)",
        "metric_definitions": {
            "max_contiguous_expected_outage_s": (
                "maximum of max_theta_s over all UAV routes; threshold <= 5 s"
            ),
            "average_effective_upload_rate_MB_s": (
                "sum(uploaded_bits) / sum(actual positive upload occupancy time) / 8e6"
            ),
            "fleet_energy_J": "sum of per-UAV propulsion energy",
            "makespan_s": "maximum per-UAV route end time",
        },
        "summary": summaries,
        "source_paths": {
            "profiles": {
                str(uav_count): str(path.relative_to(ROOT))
                for uav_count, path in PROFILES.items()
            },
            "system_config": str(SYSTEM_CONFIG.relative_to(ROOT)),
            "task_file": str(TASK_FILE.relative_to(ROOT)),
            "map_manifest": str(MAP_MANIFEST.relative_to(ROOT)),
        },
        "source_sha256": {
            "system_config": _sha256(SYSTEM_CONFIG),
            "task_file": _sha256(TASK_FILE),
            "map_manifest": _sha256(MAP_MANIFEST),
            "profiles": {
                str(uav_count): _sha256(path)
                for uav_count, path in PROFILES.items()
            },
        },
        "outputs": {
            "convergence_png": str(convergence_png.relative_to(ROOT)),
            "summary_csv": str(summary_csv.relative_to(ROOT)),
            "per_uav_csv": str(per_uav_csv.relative_to(ROOT)),
            "convergence_source_data_csv": str(convergence_csv.relative_to(ROOT)),
            "summary_markdown": str(markdown_path.relative_to(ROOT)),
        },
        "statistics": {
            "n": "one frozen task/map/method seed per UAV count",
            "uncertainty": "not applicable; deterministic single-seed scale probe",
        },
    }
    (out_dir / "v59_u234_summary.provenance.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(convergence_png)
    print(summary_csv)
    print(markdown_path)


if __name__ == "__main__":
    main()
