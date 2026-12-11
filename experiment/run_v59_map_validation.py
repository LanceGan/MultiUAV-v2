"""Run the first V5.9 validation gate on frozen maps and fixed tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios
from v59.validation import build_radio_audit, write_radio_audit_bundle


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
        default=str(ROOT / "results/v59_validation/20261204_map_task_query"),
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    task_path = Path(args.tasks)
    system_config = json.loads(Path(args.system_config).read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(
        task_path,
        system_config_path=args.system_config,
    )
    radio = V59RadioMap.from_manifest(manifest_path, root=ROOT)
    report = build_radio_audit(
        radio,
        scenarios,
        system_config=system_config,
        manifest_path=manifest_path,
        task_path=task_path,
    )
    csv_path, json_path, md_path = write_radio_audit_bundle(report, args.outdir)

    print("V5.9 map/task query validation")
    print("  points: %d" % report["point_count"])
    print(
        "  frozen bandwidth: %.1f MHz (system config: %.1f MHz)"
        % (
            report["frozen_bandwidth_ul_hz"] / 1e6,
            report["system_config_bandwidth_hz"] / 1e6,
        )
    )
    for name, summary in report["scenario_summaries"].items():
        print(
            "  %s: K=%d, data=%d MB, G2A coverage min=%.4f, "
            "A2G best-rate min/median=%.3f/%.3f MB/s"
            % (
                name,
                summary["task_count"],
                summary["total_payload_MB"],
                summary["g2a_coverage_min"],
                summary["a2g_best_rate_MB_s_min"],
                summary["a2g_best_rate_MB_s_median"],
            )
        )
    for warning in report["warnings"]:
        print("  WARNING: %s" % warning)
    print("  CSV: %s" % csv_path)
    print("  JSON: %s" % json_path)
    print("  Markdown: %s" % md_path)
    return 0 if all(report["interface_checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
