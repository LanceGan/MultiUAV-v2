"""V5.9 map/task query validation and report generation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .radio import V59RadioMap
from .scenario import ScenarioData


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_radio_audit(
    radio: V59RadioMap,
    scenario_data: ScenarioData,
    *,
    system_config: dict,
    manifest_path: Path,
    task_path: Path,
) -> dict:
    stable_outage = float(
        system_config["communication"]["stable_outage_probability_strictly_below"]
    )
    max_expected_outage_s = float(
        system_config["communication"]["max_contiguous_expected_outage_s"]
    )
    scenario_membership = {
        task.task_id: {
            "U%d" % scenario.uav_count: task.task_id in {item.task_id for item in scenario.tasks}
            for scenario in scenario_data.scenarios
        }
        for task in scenario_data.unique_tasks
    }

    points = [("DEPOT", 0, scenario_data.depot_xy_m[0], scenario_data.depot_xy_m[1], 0)]
    points.extend(
        ("TASK", task.task_id, task.x_m, task.y_m, task.payload_mb)
        for task in scenario_data.unique_tasks
    )

    rows: list[dict] = []
    for point_type, point_id, x_m, y_m, payload_mb in points:
        query = radio.query(x_m, y_m)
        order = query.sector_order
        best = int(order[0])
        second = int(order[1])
        third = int(order[2])
        second_snr = float(query.sector_snr_linear[second])
        margin_ratio = (
            float(query.sector_snr_linear[best] / second_snr)
            if second_snr > 0
            else float("inf")
        )
        membership = (
            {"U2": False, "U3": False, "U4": False}
            if point_type == "DEPOT"
            else scenario_membership[int(point_id)]
        )
        weak_dwell_limit_s = (
            None
            if query.g2a_outage_probability < stable_outage
            else (
                max_expected_outage_s / query.g2a_outage_probability
                if query.g2a_outage_probability > 0
                else None
            )
        )
        upload_time_lower_bound_s = (
            float(payload_mb) / float(query.best_rate_bps / 8_000_000)
            if payload_mb > 0
            else 0.0
        )
        rows.append(
            {
                "point_type": point_type,
                "point_id": int(point_id),
                "x_m": float(x_m),
                "y_m": float(y_m),
                "payload_MB": int(payload_mb),
                "in_U2": membership["U2"],
                "in_U3": membership["U3"],
                "in_U4": membership["U4"],
                "g2a_outage": query.g2a_outage_probability,
                "g2a_coverage": query.g2a_coverage_probability,
                "g2a_stable": query.g2a_outage_probability < stable_outage,
                "g2a_zero_state_weak_dwell_limit_s": weak_dwell_limit_s,
                "a2g_best_sector": int(radio.sector_ids[best]),
                "a2g_best_snr_linear": float(query.sector_snr_linear[best]),
                "a2g_best_snr_db": float(query.sector_snr_db[best]),
                "a2g_best_rate_MB_s": float(query.sector_rates_bps[best] / 8_000_000),
                "a2g_second_sector": int(radio.sector_ids[second]),
                "a2g_second_snr_linear": second_snr,
                "a2g_second_rate_MB_s": float(query.sector_rates_bps[second] / 8_000_000),
                "a2g_best_to_second_snr_ratio": margin_ratio,
                "a2g_third_sector": int(radio.sector_ids[third]),
                "a2g_third_rate_MB_s": float(query.sector_rates_bps[third] / 8_000_000),
                "point_upload_time_lower_bound_s": upload_time_lower_bound_s,
                "point_only_full_upload_exceeds_g2a_dwell_limit": (
                    weak_dwell_limit_s is not None
                    and upload_time_lower_bound_s > weak_dwell_limit_s
                ),
            }
        )

    def _subset_rows(membership_key: str):
        return [row for row in rows if row["point_type"] == "DEPOT" or row[membership_key]]

    scenario_summaries = {}
    for scenario in scenario_data.scenarios:
        key = "in_U%d" % scenario.uav_count
        subset = _subset_rows(key)
        best_rates = np.asarray([row["a2g_best_rate_MB_s"] for row in subset])
        coverages = np.asarray([row["g2a_coverage"] for row in subset])
        unstable = [row for row in subset if not row["g2a_stable"]]
        scenario_summaries["U%d" % scenario.uav_count] = {
            "task_count": scenario.task_count,
            "total_payload_MB": scenario.total_payload_mb,
            "point_count_including_depot": len(subset),
            "g2a_coverage_min": float(coverages.min()),
            "g2a_coverage_median": float(np.median(coverages)),
            "g2a_unstable_points": [
                "%s%s" % (row["point_type"], row["point_id"]) for row in unstable
            ],
            "point_only_full_upload_conflict_points": [
                "%s%s" % (row["point_type"], row["point_id"])
                for row in subset
                if row["point_only_full_upload_exceeds_g2a_dwell_limit"]
            ],
            "a2g_best_rate_MB_s_min": float(best_rates.min()),
            "a2g_best_rate_MB_s_median": float(np.median(best_rates)),
            "a2g_best_rate_MB_s_max": float(best_rates.max()),
        }

    task_rows = [row for row in rows if row["point_type"] == "TASK"]
    depot = rows[0]
    system_bandwidth_hz = float(system_config["communication"]["bandwidth_Hz"])
    warnings: list[str] = []
    if not np.isclose(system_bandwidth_hz, radio.bandwidth_ul_hz):
        warnings.append(
            "V5.9 system config bandwidth %.0f Hz differs from the frozen map %.0f Hz; "
            "the frozen map value is authoritative for rate queries."
            % (system_bandwidth_hz, radio.bandwidth_ul_hz)
        )
    unstable_tasks = [row["point_id"] for row in task_rows if not row["g2a_stable"]]
    if unstable_tasks:
        warnings.append("tasks with G2A outage >= 0.5: %r" % unstable_tasks)
    if not depot["g2a_stable"]:
        warnings.append("depot has G2A outage >= 0.5")

    return {
        "spec_version": "V5.9",
        "validation_scope": "map and task-point query only; no route or optimizer run",
        "stable_outage_threshold": stable_outage,
        "max_contiguous_expected_outage_s": max_expected_outage_s,
        "frozen_bandwidth_ul_hz": radio.bandwidth_ul_hz,
        "frozen_bandwidth_dl_hz": radio.bandwidth_dl_hz,
        "system_config_bandwidth_hz": system_bandwidth_hz,
        "geometry_sha256": radio.geometry_sha256,
        "manifest_sha256": _sha256(manifest_path),
        "task_file_sha256": _sha256(task_path),
        "point_count": len(rows),
        "depot": depot,
        "scenario_summaries": scenario_summaries,
        "warnings": warnings,
        "interface_checks": {
            "point_count": len(rows) == 25,
            "all_g2a_in_probability_range": all(
                0.0 <= row["g2a_outage"] <= 1.0 for row in rows
            ),
            "all_a2g_have_21_finite_sectors": all(
                np.isfinite(radio.query(row["x_m"], row["y_m"]).sector_snr_linear).all()
                for row in rows
            ),
            "all_best_rates_positive": all(row["a2g_best_rate_MB_s"] > 0 for row in rows),
        },
        "rows": rows,
    }


def write_radio_audit(report: dict, out_dir: str | Path) -> tuple[Path, Path]:
    csv_path, json_path, _ = write_radio_audit_bundle(report, out_dir)
    return csv_path, json_path


def write_radio_audit_bundle(
    report: dict, out_dir: str | Path
) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "v59_task_depot_radio_query.csv"
    json_path = out_dir / "v59_task_depot_radio_query.json"
    md_path = out_dir / "v59_task_depot_radio_query.md"
    fieldnames = list(report["rows"][0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["rows"])
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# V5.9 Gate 1: Map and Task Query Validation",
        "",
        "- Scope: map/task-point query only; no route or optimizer was run.",
        "- Frozen G2A/A2G bandwidth: %.1f MHz." % (report["frozen_bandwidth_ul_hz"] / 1e6),
        "- System-config bandwidth: %.1f MHz." % (report["system_config_bandwidth_hz"] / 1e6),
        "- G2A stable threshold: outage < %.3f." % report["stable_outage_threshold"],
        "- Maximum contiguous expected outage: %.3f s."
        % report["max_contiguous_expected_outage_s"],
        "- `point-only upload conflict` is a conservative diagnostic: it means the full payload cannot be uploaded while remaining at that point under the G2A dwell limit. It does not imply task infeasibility because buffered upload may occur elsewhere.",
        "",
        "## Interface checks",
        "",
    ]
    for name, passed in report["interface_checks"].items():
        lines.append("- `%s`: %s" % (name, "PASS" if passed else "FAIL"))
    lines.extend(["", "## Warnings", ""])
    if report["warnings"]:
        lines.extend("- %s" % warning for warning in report["warnings"])
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Scenario summaries",
            "",
            "| Scenario | K | Data (MB) | Min G2A coverage | Weak points | Point-only full-upload conflicts | A2G rate min/median (MB/s) |",
            "|---|---:|---:|---:|---|---|---:|",
        ]
    )
    for name, summary in report["scenario_summaries"].items():
        lines.append(
            "| %s | %d | %d | %.4f | %s | %s | %.3f / %.3f |"
            % (
                name,
                summary["task_count"],
                summary["total_payload_MB"],
                summary["g2a_coverage_min"],
                ", ".join(summary["g2a_unstable_points"]) or "none",
                ", ".join(summary["point_only_full_upload_conflict_points"]) or "none",
                summary["a2g_best_rate_MB_s_min"],
                summary["a2g_best_rate_MB_s_median"],
            )
        )
    lines.extend(
        [
            "",
            "## Point results",
            "",
            "| Point | Position | Payload | G2A cov. | Best G2A | Best A2G sector | Best rate | Second sector | Point-only full upload vs G2A dwell |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report["rows"]:
        dwell = row["g2a_zero_state_weak_dwell_limit_s"]
        conflict = row["point_only_full_upload_exceeds_g2a_dwell_limit"]
        upload_note = "stable G2A" if dwell is None else (
            "conflict" if conflict else "compatible"
        )
        lines.append(
            "| %s%d | (%g, %g) | %d MB | %.4f | %s | %d | %.3f MB/s | %d | %s |"
            % (
                row["point_type"],
                row["point_id"],
                row["x_m"],
                row["y_m"],
                row["payload_MB"],
                row["g2a_coverage"],
                "stable" if row["g2a_stable"] else "weak",
                row["a2g_best_sector"],
                row["a2g_best_rate_MB_s"],
                row["a2g_second_sector"],
                upload_note,
            )
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path
