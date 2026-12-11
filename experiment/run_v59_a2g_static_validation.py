"""Run two-UAV A2G exclusive-sector validation on frozen map points."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.a2g import assign_exclusive_sectors
from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios


def main() -> int:
    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    tasks_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    system = json.loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(tasks_path, system_config_path=system_path)
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )

    task5 = next(task for task in scenarios.unique_tasks if task.task_id == 5)
    task21 = next(task for task in scenarios.unique_tasks if task.task_id == 21)
    query5 = radio.query(task5.x_m, task5.y_m)
    query21 = radio.query(task21.x_m, task21.y_m)
    if query5.best_sector_id != query21.best_sector_id:
        raise RuntimeError("selected validation tasks no longer contend for one best sector")

    points = [[task5.x_m, task5.y_m], [task21.x_m, task21.y_m]]
    buffers = [task5.payload_bits, task21.payload_bits]
    assignments, summary = assign_exclusive_sectors(
        radio,
        points_m=points,
        buffer_bits=buffers,
        duration_s=1.0,
    )
    if not summary["exclusive"]:
        raise RuntimeError("A2G assignment was not exclusive")

    empty_release_assignments, empty_summary = assign_exclusive_sectors(
        radio,
        points_m=points,
        buffer_bits=[0, task21.payload_bits],
        duration_s=1.0,
    )
    if empty_release_assignments[0] is not None:
        raise RuntimeError("empty buffer did not release its A2G sector")

    result = {
        "validation_scope": "static one-interval exclusive A2G assignment; not the full scheduler",
        "contended_best_sector": query5.best_sector_id,
        "task5_point": points[0],
        "task21_point": points[1],
        "assignments": [
            None
            if item is None
            else {
                "uav_index": item.uav_index,
                "sector_id": item.sector_id,
                "rate_bps": item.rate_bps,
                "uploaded_bits": item.uploaded_bits,
                "remaining_buffer_bits": item.remaining_buffer_bits,
            }
            for item in assignments
        ],
        "summary": summary,
        "empty_buffer_release_check": {
            "assignments": [item is None for item in empty_release_assignments],
            "summary": empty_summary,
            "pass": empty_release_assignments[0] is None,
        },
    }
    outdir = ROOT / "results/v59_validation/20261204_a2g_exclusive"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "v59_a2g_exclusive_static.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("V5.9 A2G exclusive-sector static validation")
    print("  contended best sector: %d" % result["contended_best_sector"])
    for assignment in assignments:
        if assignment is not None:
            print(
                "  U%d -> sector %d, %.3f Mbit/s"
                % (
                    assignment.uav_index,
                    assignment.sector_id,
                    assignment.rate_bps / 1e6,
                )
            )
    print("  exclusive: %s" % summary["exclusive"])
    print("  empty buffer release: %s" % result["empty_buffer_release_check"]["pass"])
    print("  JSON: %s" % path)
    return 0 if summary["exclusive"] and result["empty_buffer_release_check"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
