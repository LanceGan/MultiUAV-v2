"""Run V5.9 Gate 2 single-UAV closed-route micro validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.micro_validation import validate_single_task_closed_route
from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", type=int, default=4)
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "configs/v59/radio_map_manifest.json"),
    )
    parser.add_argument(
        "--tasks",
        default=str(ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"),
    )
    parser.add_argument(
        "--system-config",
        default=str(ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"),
    )
    parser.add_argument(
        "--outdir",
        default=str(ROOT / "results/v59_validation/20261204_single_uav_micro"),
    )
    args = parser.parse_args(argv)

    system = json.loads(Path(args.system_config).read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(
        args.tasks,
        system_config_path=args.system_config,
    )
    task = next(
        task for task in scenarios.unique_tasks if task.task_id == args.task_id
    )
    radio = V59RadioMap.from_manifest(args.manifest, root=ROOT)
    result = validate_single_task_closed_route(
        radio,
        depot_xy_m=scenarios.depot_xy_m,
        task=task,
        system_config=system,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / ("v59_single_uav_task%d_closed_route.json" % task.task_id)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = path.with_suffix(".md")
    lines = [
        "# V5.9 Gate 2: Single-UAV Closed-Route Micro Validation",
        "",
        "- Task: `%d`, payload `%d MB`." % (task.task_id, task.payload_mb),
        "- Route: depot -> task acceptance circle -> depot; no hover.",
        "- Route length: `%.3f m`." % result["route_length_m"],
        "- Mission time: `%.3f s`." % result["mission_time_s"],
        "- Propulsion energy: `%.3f J`." % result["energy_J"],
        "- Collection time: `%.3f s`; G2A outage `%.6f`; A2G sector `%d`."
        % (
            result["collection_time_s"],
            result["collection_g2a_outage"],
            result["a2g_sector"],
        ),
        "- Uploaded: `%.3f / %.3f MB`." % (result["uploaded_MB"], result["payload_MB"]),
        "- Remaining buffer: `%.6f MB`." % result["remaining_buffer_MB"],
        "- G2A maximum Theta: `%.6f s`; peak weak interval: `%.6f s`."
        % (
            result["g2a"]["max_theta_s"],
            result["g2a"]["peak_weak_interval_s"],
        ),
        "",
        "## Checks",
        "",
    ]
    lines.extend(
        "- `%s`: %s" % (name, "PASS" if passed else "FAIL")
        for name, passed in result["checks"].items()
    )
    lines.extend(["", "## G2A weak intervals", ""])
    if result["g2a"]["weak_intervals"]:
        lines.extend(
            [
                "| Start (s) | Stop (s) | Length (s) | Expected outage (s) |",
                "|---:|---:|---:|---:|",
            ]
        )
        for interval in result["g2a"]["weak_intervals"]:
            lines.append(
                "| %.6f | %.6f | %.6f | %.6f |"
                % (
                    interval["start_s"],
                    interval["stop_s"],
                    interval["length_s"],
                    interval["expected_outage_s"],
                )
            )
    else:
        lines.append("- None.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("V5.9 single-UAV closed-route micro validation")
    print("  task: %d, payload=%d MB" % (task.task_id, task.payload_mb))
    print(
        "  route/time/energy: %.3f m / %.3f s / %.3f J"
        % (result["route_length_m"], result["mission_time_s"], result["energy_J"])
    )
    print(
        "  collection: %.3f s, G2A outage=%.4f, A2G sector=%d"
        % (
            result["collection_time_s"],
            result["collection_g2a_outage"],
            result["a2g_sector"],
        )
    )
    print(
        "  upload: %.3f/%.3f MB, clear time=%s s, max Theta=%.6f s"
        % (
            result["uploaded_MB"],
            result["payload_MB"],
            "NA" if result["buffer_clear_time_s"] is None else "%.3f" % result["buffer_clear_time_s"],
            result["g2a"]["max_theta_s"],
        )
    )
    for name, passed in result["checks"].items():
        print("  %s: %s" % (name, "PASS" if passed else "FAIL"))
    print("  result: %s" % ("PASS" if result["feasible"] else "FAIL"))
    print("  JSON: %s" % path)
    print("  Markdown: %s" % md_path)
    return 0 if result["feasible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
