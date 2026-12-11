"""Run fixed-U4 Level-1 and Level-1+2 Q-aware resource controls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v59.inner_evaluator import evaluate_route_partition
from v59.qaware_feedback import run_with_upload_feedback
from v59.radio import V59RadioMap
from v59.resource_mcoa import (
    QAwareResourceMCOAConfig,
    QAwareResourceMCOAStarPlanner,
)
from v59.scenario import load_task_scenarios


PROPOSED_PROFILE = (
    ROOT
    / "results/v59_full_fitness/20261206_u4_n24_g10/pso/"
    "full-pso-u4-n24-g10-seed20261204_profile.json"
)
CAO_PROFILE = (
    ROOT
    / "results/v59_baseline/20261206_cao_native_mcoa_pso/"
    "u4_paper_average_leg_reset/v59_u4_cao_native_profile.json"
)
SYSTEM_PATH = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
TASK_PATH = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
PROTOCOL_PATH = ROOT / "configs/v59/formal_protocol.json"
MAP_PATH = ROOT / "configs/v59/radio_map_manifest.json"
DEFAULT_OUT = ROOT / "results/v59_validation/20261210_qaware_planner_control_u4"


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _routes(profile_path: Path, key: str):
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    inner = (
        profile["refined_best"]
        if key == "proposed"
        else profile["certified_best"]["inner"]
    )
    return tuple(
        tuple(int(task) for task in route["task_ids"])
        for route in inner["route_results"]
    )


def _actual_upload_by_leg(inner: dict) -> list[list[float]]:
    records = inner.get("upload", {}).get("records", ())
    action_records = [
        record
        for record in records
        if record.get("record_type") == "action"
    ]
    result = []
    for route in inner["route_results"]:
        uploaded = []
        for leg in route.get("service_legs", ()):
            start = int(leg.get("action_start_index", 0))
            stop = int(leg.get("action_end_index", start))
            value = sum(
                float(record.get("uploaded_bits", 0.0))
                for record in action_records
                if record.get("uav_index") == int(route["uav_index"])
                and start <= int(record.get("action_index", -1)) < stop
            )
            uploaded.append(value)
        result.append(uploaded)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    system = json.loads(SYSTEM_PATH.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(TASK_PATH, system_config_path=SYSTEM_PATH)
    scenario = scenarios.scenario_for_u(4)
    payload_bits = {
        task.task_id: int(task.payload_bits) for task in scenario.tasks
    }
    radio = V59RadioMap.from_manifest(MAP_PATH, root=ROOT)
    task_combinations = {
        "proposed": _routes(PROPOSED_PROFILE, "proposed"),
        "cao": _routes(CAO_PROFILE, "cao"),
    }

    cases = []
    leg_rows = []
    for task_name, routes in task_combinations.items():
        for mode_name, allow_level2 in (
            ("level1_only", False),
            ("level1_plus_2", True),
        ):
            print(f"running {task_name} x {mode_name}", flush=True)
            started = time.perf_counter()

            def evaluate_with_margins(service_margins):
                planner = QAwareResourceMCOAStarPlanner(
                    radio,
                    config=QAwareResourceMCOAConfig(
                        step_m=10.0,
                        speed_m_s=float(
                            system["uav"]["cruise_speed_m_s"]
                        ),
                        energy_per_m=float(
                            system["propulsion"]["e_cruise_J_m"]
                        ),
                        stable_outage_threshold=float(
                            system["communication"][
                                "stable_outage_probability_strictly_below"
                            ]
                        ),
                        max_contiguous_outage_s=float(
                            system["communication"][
                                "max_contiguous_expected_outage_s"
                            ]
                        ),
                        max_expansions=500_000,
                        buffer_limit_bits=int(
                            system["data"]["buffer_capacity_bit"]
                        ),
                        upload_interval_s=float(
                            protocol["evaluation"][
                                "edge_integration_substep_max_s"
                            ]
                        ),
                    ),
                    allow_level2=allow_level2,
                    service_margin_bits_by_uav=service_margins,
                )
                return evaluate_route_partition(
                    radio,
                    scenarios,
                    system,
                    uav_count=4,
                    routes=routes,
                    upload_interval_s=float(
                        protocol["evaluation"][
                            "edge_integration_substep_max_s"
                        ]
                    ),
                    service_lp_interval_s=float(
                        protocol["evaluation"][
                            "legacy_service_lp_interval_s"
                        ]
                    ),
                    collision_repair=True,
                    planner_mode="qaware_resource_mcoa",
                    qaware_resource_mcoa_planner=planner,
                    expose_upload_records=True,
                )

            feedback = run_with_upload_feedback(
                evaluate_with_margins,
                max_attempts=3,
            )
            inner = feedback["inner"]
            elapsed = time.perf_counter() - started
            actual_by_leg = _actual_upload_by_leg(inner)
            cases.append(
                {
                    "case": f"{task_name}__{mode_name}",
                    "task_combination": task_name,
                    "mode": mode_name,
                    "allow_level2": allow_level2,
                    "routes": routes,
                    "status": inner.get("status"),
                    "energy_J": inner.get("energy_J"),
                    "makespan_s": inner.get("makespan_s"),
                    "checks": inner.get("checks"),
                    "planning": inner.get("diagnostics", {}).get(
                        "planning", {}
                    ),
                    "upload": {
                        key: value
                        for key, value in inner.get("upload", {}).items()
                        if key != "records"
                    },
                    "elapsed_s": elapsed,
                    "feedback_attempts": feedback["attempts"],
                    "final_service_margins_bits": feedback[
                        "final_service_margins_bits"
                    ],
                    "inner": inner,
                }
            )
            for uav_index, route in enumerate(inner.get("route_results", ())):
                for leg_order, leg in enumerate(route.get("service_legs", ())):
                    cache_start = float(
                        leg.get("cache_at_leg_start_bits", 0.0)
                    )
                    payload = float(leg.get("payload_bits", 0.0))
                    buffer_limit = float(
                        system["data"]["buffer_capacity_bit"]
                    )
                    d_req = (
                        max(0.0, cache_start + payload - buffer_limit)
                        if leg.get("task_id") is not None
                        else cache_start
                    )
                    leg_rows.append(
                        {
                            "case": f"{task_name}__{mode_name}",
                            "task_combination": task_name,
                            "mode": mode_name,
                            "uav_index": uav_index,
                            "leg_order": leg_order,
                            "task_id": leg.get("task_id"),
                            "level": leg.get("level"),
                            "length_m": leg.get("length_m"),
                            "energy_J": leg.get("energy_J"),
                            "theta_in_s": leg.get("theta_in_s"),
                            "theta_out_s": leg.get("theta_out_s"),
                            "theta_peak_s": leg.get("theta_peak_s"),
                            "cache_at_leg_start_bits": cache_start,
                            "d_req_bits": d_req,
                            "predicted_service_bits": leg.get(
                                "predicted_service_bits"
                            ),
                            "actual_joint_upload_bits": (
                                actual_by_leg[uav_index][leg_order]
                                if uav_index < len(actual_by_leg)
                                and leg_order < len(actual_by_leg[uav_index])
                                else None
                            ),
                            "cache_before_collection_bits": leg.get(
                                "cache_before_collection_bits"
                            ),
                            "cache_after_collection_bits": leg.get(
                                "cache_after_collection_bits"
                            ),
                            "qaware_triggered": leg.get(
                                "qaware_triggered"
                            ),
                        }
                    )

    profile_path = out_dir / "v59_u4_qaware_planner_control.json"
    profile_path.write_text(
        json.dumps(_json_safe(cases), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary_path = out_dir / "v59_u4_qaware_planner_control.csv"
    summary_rows = [
        {
            "case": case["case"],
            "task_combination": case["task_combination"],
            "mode": case["mode"],
            "status": case["status"],
            "energy_J": case["energy_J"],
            "makespan_s": case["makespan_s"],
            "qaware_triggers": case["planning"].get(
                "qaware_resource_mcoa_triggers", 0
            ),
            "qaware_successes": case["planning"].get(
                "qaware_resource_mcoa_successes", 0
            ),
            "feedback_attempts": len(case["feedback_attempts"]),
            "final_service_margins_bits": json.dumps(
                case["final_service_margins_bits"],
                separators=(",", ":"),
            ),
            "runtime_s": case["elapsed_s"],
            "checks": json.dumps(
                case["checks"], ensure_ascii=False, separators=(",", ":")
            ),
        }
        for case in cases
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    legs_path = out_dir / "v59_u4_qaware_planner_control_legs.csv"
    with legs_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leg_rows[0]))
        writer.writeheader()
        writer.writerows(leg_rows)
    print(summary_path)
    print(legs_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
