"""Revalidate one explicit V5.9 route partition at the finest upload interval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.inner_evaluator import evaluate_route_partition
from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios


def _json_safe(value):
    import numpy as np

    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uav-count", type=int, default=2)
    parser.add_argument(
        "--routes",
        default="10,12,11,6,5,3;4,2,1,8,9,7",
        help="semicolon-separated comma-separated task IDs",
    )
    parser.add_argument("--upload-interval", type=float, default=0.05)
    parser.add_argument("--service-lp-interval", type=float, default=0.5)
    args = parser.parse_args(argv)

    routes = tuple(
        tuple(int(value) for value in route.split(",") if value)
        for route in args.routes.split(";")
    )
    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    system = json.loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    result = evaluate_route_partition(
        radio,
        scenarios,
        system,
        uav_count=args.uav_count,
        routes=routes,
        upload_interval_s=args.upload_interval,
        service_lp_interval_s=args.service_lp_interval,
    )
    outdir = ROOT / "results/v59_validation/20261204_optimizer_profile"
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / (
        "v59_u%d_balanced_best_validation.json" % args.uav_count
    )
    json_path.write_text(
        json.dumps(_json_safe(result), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path = json_path.with_suffix(".md")
    lines = [
        "# V5.9 Balanced Best Partition Validation",
        "",
        "- Routes: `%s`." % (routes,),
        "- Status: `%s`." % result["status"],
        "- Energy: `%.3f J`." % result["energy_J"],
        "- Makespan: `%.3f s`." % result["makespan_s"],
        "- Fixed upload interval: `%.3f s`." % args.upload_interval,
        "- Service LP interval: `%.3f s`." % args.service_lp_interval,
        "- Service LP: `%s`, deficit `%.6f bit`."
        % (
            result["service_lp"]["status"],
            result["service_lp"]["objective_deficit_bits"],
        ),
        "- BvN intervals: `%d`, slices: `%d`, max residual: `%.3g`."
        % (
            result["service_lp"]["bvn_interval_count"],
            result["service_lp"]["bvn_association_slice_count"],
            result["service_lp"]["bvn_max_residual"],
        ),
        "",
        "## Checks",
        "",
    ]
    lines.extend(
        "- `%s`: %s" % (name, "PASS" if passed else "FAIL")
        for name, passed in result["checks"].items()
    )
    lines.extend(["", "## Routes", ""])
    for route in result["route_results"]:
        lines.append(
            "- UAV %d: tasks `%s`, length `%.3f m`, end `%.3f s`, "
            "energy `%.3f J`, max G2A Theta `%.6f s`."
            % (
                route["uav_index"],
                route["task_ids"],
                route["length_m"],
                route["end_time_s"],
                route["energy_J"],
                route["g2a"]["max_theta_s"],
            )
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("V5.9 balanced partition validation")
    print("  routes: %s" % (routes,))
    print("  status: %s" % result["status"])
    print("  energy: %.3f J, makespan: %.3f s" % (result["energy_J"], result["makespan_s"]))
    print("  service LP: %s" % result["service_lp"]["status"])
    print("  BvN residual: %s" % result["service_lp"]["bvn_max_residual"])
    print("  JSON: %s" % json_path)
    print("  Markdown: %s" % md_path)
    return 0 if result["status"] == "FEASIBLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
