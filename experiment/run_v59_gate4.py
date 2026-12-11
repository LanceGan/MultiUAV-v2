"""Run the V5.9 Gate 4 U=2 integration bootstrap."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.gate4 import run_gate4_u2, write_gate4_report
from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios


def main() -> int:
    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    system = json.loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    result = run_gate4_u2(radio, scenarios, system)
    json_path, md_path = write_gate4_report(
        result,
        ROOT / "results/v59_validation/20261204_gate4_u2",
    )
    print("V5.9 Gate 4 U=2 integration bootstrap")
    print("  route 0: %s" % result["routes"][0]["task_ids"])
    print("  route 1: %s" % result["routes"][1]["task_ids"])
    print(
        "  makespan=%.3f s, fleet energy=%.3f J, min separation=%.3f m"
        % (
            result["makespan_s"],
            result["fleet_energy_J"],
            result["separation"]["minimum_distance_m"],
        )
    )
    for run in result["upload_interval_convergence"]:
        print(
            "  interval %.3f s: %s, peak queues=%s MB"
            % (
                run["interval_s"],
                "PASS" if run["feasible"] else "FAIL",
                ", ".join("%.3f" % value for value in run["peak_queue_MB"]),
            )
        )
    for name, passed in result["checks"].items():
        print("  %s: %s" % (name, "PASS" if passed else "FAIL"))
    print("  result: %s" % ("PASS" if result["feasible"] else "FAIL"))
    print("  JSON: %s" % json_path)
    print("  Markdown: %s" % md_path)
    return 0 if result["feasible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
