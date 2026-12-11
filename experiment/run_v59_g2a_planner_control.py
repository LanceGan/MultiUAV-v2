"""Run the fixed-U4 2x2 G2A trajectory-planner control experiment."""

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
from v59.micro_validation import Polyline, g2a_continuous_risk
from v59.path_planner import RiskAwareGridPlanner
from v59.radio import V59RadioMap
from v59.resource_mcoa import ResourceMCOAConfig, ResourceMCOAStarPlanner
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
DEFAULT_OUT = ROOT / "results/v59_validation/20261209_g2a_planner_control_u4"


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
    if key == "proposed":
        inner = profile["refined_best"]
    else:
        inner = profile["certified_best"]["inner"]
    return tuple(tuple(int(task) for task in route["task_ids"]) for route in inner["route_results"])


def _risk_route_stats(
    *,
    planner: RiskAwareGridPlanner,
    depot,
    task_xy,
    route,
    acceptance_radius_m,
    stable_threshold,
    max_theta_s,
):
    current = np.asarray(depot, dtype=float)
    theta = 0.0
    cumulative_length = 0.0
    legs = []
    for task_id in route:
        target = np.asarray(task_xy[int(task_id)], dtype=float)
        leg = planner.plan_leg(
            current,
            target,
            target_radius_m=acceptance_radius_m,
            exact_target=False,
            reserved_trajectories=(),
            start_time_s=cumulative_length / planner.speed_m_s,
            max_expansions=200_000,
        )
        points = np.asarray(leg.points_m, dtype=float)
        risk = g2a_continuous_risk(
            planner.radio,
            Polyline.from_vertices(points),
            speed_m_s=planner.speed_m_s,
            stable_threshold=stable_threshold,
            max_expected_outage_s=max_theta_s,
            initial_theta_s=theta,
        )
        legs.append(
            {
                "task_id": int(task_id),
                "length_m": float(leg.length_m),
                "theta_in_s": float(theta),
                "theta_out_s": float(risk["final_theta_s"]),
                "theta_peak_s": float(risk["max_theta_s"]),
                "risk_feasible": bool(risk["feasible"]),
            }
        )
        theta = float(risk["final_theta_s"])
        cumulative_length += leg.length_m
        current = np.asarray(leg.actions[-1].stop_m, dtype=float)
    return_leg = planner.plan_leg(
        current,
        depot,
        target_radius_m=0.0,
        exact_target=True,
        reserved_trajectories=(),
        start_time_s=cumulative_length / planner.speed_m_s,
        max_expansions=200_000,
    )
    points = np.asarray(return_leg.points_m, dtype=float)
    risk = g2a_continuous_risk(
        planner.radio,
        Polyline.from_vertices(points),
        speed_m_s=planner.speed_m_s,
        stable_threshold=stable_threshold,
        max_expected_outage_s=max_theta_s,
        initial_theta_s=theta,
    )
    legs.append(
        {
            "task_id": None,
            "length_m": float(return_leg.length_m),
            "theta_in_s": float(theta),
            "theta_out_s": float(risk["final_theta_s"]),
            "theta_peak_s": float(risk["max_theta_s"]),
            "risk_feasible": bool(risk["feasible"]),
        }
    )
    return legs


def _resource_route_stats(resource_planner, *, depot, task_xy, route, acceptance_radius_m):
    plan = resource_planner.plan_closed_route(
        depot_xy_m=depot,
        task_xy_m=task_xy,
        task_ids=route,
        acceptance_radius_m=acceptance_radius_m,
    )
    return plan["legs"]


def _run_case(
    *,
    combo_name: str,
    route_name: str,
    routes,
    planner_name: str,
    radio,
    scenarios,
    system,
    protocol,
    state,
    task_xy,
):
    started = time.perf_counter()
    planner_mode = "risk_astar" if planner_name == "risk_astar" else "resource_mcoa"
    resource_planner = None
    if planner_name == "resource_mcoa":
        resource_planner = ResourceMCOAStarPlanner(
            radio,
            config=ResourceMCOAConfig(
                step_m=10.0,
                speed_m_s=float(system["uav"]["cruise_speed_m_s"]),
                energy_per_m=float(system["propulsion"]["e_cruise_J_m"]),
                stable_outage_threshold=float(state["stable_threshold"]),
                max_contiguous_outage_s=float(state["max_theta_s"]),
                max_expansions=500_000,
            ),
        )
    route_leg_stats = []
    if planner_name == "risk_astar":
        risk_planner = RiskAwareGridPlanner(
            radio,
            step_m=10.0,
            speed_m_s=float(system["uav"]["cruise_speed_m_s"]),
            risk_weight_m_per_outage_s=1000.0,
        )
        for route in routes:
            try:
                route_leg_stats.append(
                    _risk_route_stats(
                        planner=risk_planner,
                        depot=scenarios.depot_xy_m,
                        task_xy=task_xy,
                        route=route,
                        acceptance_radius_m=float(
                            system["scenario"]["task_acceptance_radius_m"]
                        ),
                        stable_threshold=float(state["stable_threshold"]),
                        max_theta_s=float(state["max_theta_s"]),
                    )
                )
            except RuntimeError as error:
                route_leg_stats.append(
                    {
                        "status": "NOT_FOUND",
                        "diagnostic": str(error),
                        "route": route,
                    }
                )
    raw = evaluate_route_partition(
        radio,
        scenarios,
        system,
        uav_count=4,
        routes=routes,
        upload_interval_s=float(
            protocol["evaluation"]["edge_integration_substep_max_s"]
        ),
        service_lp_interval_s=float(
            protocol["evaluation"]["legacy_service_lp_interval_s"]
        ),
        collision_repair=False,
        planner_mode=planner_mode,
        resource_mcoa_planner=resource_planner,
    )
    repaired = evaluate_route_partition(
        radio,
        scenarios,
        system,
        uav_count=4,
        routes=routes,
        upload_interval_s=float(
            protocol["evaluation"]["edge_integration_substep_max_s"]
        ),
        service_lp_interval_s=float(
            protocol["evaluation"]["legacy_service_lp_interval_s"]
        ),
        collision_repair=True,
        planner_mode=planner_mode,
        resource_mcoa_planner=resource_planner,
    )
    if planner_name == "resource_mcoa":
        route_leg_stats = [
            result.get("service_legs", [])
            for result in raw.get("route_results", [])
        ]
    elapsed = time.perf_counter() - started

    if raw.get("status") == "NOT_FOUND" or repaired.get("status") == "NOT_FOUND":
        failure_class = "SEARCH_NOT_FOUND"
    elif repaired.get("status") == "INFEASIBLE":
        failure_class = "FIXED_WITNESS_VIOLATION"
    elif repaired.get("status") == "FEASIBLE":
        failure_class = None
    else:
        failure_class = str(repaired.get("status"))
    return {
        "case": f"{route_name}__{planner_name}",
        "task_combination": route_name,
        "planner": planner_name,
        "routes": routes,
        "raw": raw,
        "repaired": repaired,
        "route_leg_stats": route_leg_stats,
        "failure_class": failure_class,
        "elapsed_s": elapsed,
    }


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
    task_xy = {
        task.task_id: (task.x_m, task.y_m) for task in scenario.tasks
    }
    radio = V59RadioMap.from_manifest(MAP_PATH, root=ROOT)
    state = {
        "stable_threshold": float(
            system["communication"][
                "stable_outage_probability_strictly_below"
            ]
        ),
        "max_theta_s": float(
            system["communication"]["max_contiguous_expected_outage_s"]
        ),
    }
    acceptance_radius_m = float(
        system["scenario"]["task_acceptance_radius_m"]
    )
    task_combinations = {
        "proposed": _routes(PROPOSED_PROFILE, "proposed"),
        "cao": _routes(CAO_PROFILE, "cao"),
    }

    cases = []
    for route_name, routes in task_combinations.items():
        for planner_name in ("risk_astar", "resource_mcoa"):
            print(f"running {route_name} x {planner_name}", flush=True)
            cases.append(
                _run_case(
                    combo_name=route_name,
                    route_name=route_name,
                    routes=routes,
                    planner_name=planner_name,
                    radio=radio,
                    scenarios=scenarios,
                    system=system,
                    protocol=protocol,
                    state=state,
                    task_xy=task_xy,
                )
            )

    rows = []
    for case in cases:
        repaired = case["repaired"]
        rows.append(
            {
                "task_combination": case["task_combination"],
                "planner": case["planner"],
                "raw_status": case["raw"].get("status"),
                "final_status": repaired.get("status"),
                "failure_class": case["failure_class"] or "",
                "raw_energy_J": case["raw"].get("energy_J"),
                "final_energy_J": repaired.get("energy_J"),
                "final_makespan_s": repaired.get("makespan_s"),
                "runtime_s": case["elapsed_s"],
                "final_checks": json.dumps(
                    repaired.get("checks"),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            }
        )
    csv_path = out_dir / "v59_u4_g2a_planner_control.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    profile_path = out_dir / "v59_u4_g2a_planner_control.json"
    profile_path.write_text(
        json.dumps(_json_safe(cases), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_lines = [
        "# U=4 fixed-task G2A planner control",
        "",
        "| Task combination | Planner | Raw | Final | Failure class | Raw energy J | Final energy J | Makespan s | Runtime s |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            "| {task_combination} | {planner} | {raw_status} | {final_status} | "
            "{failure_class} | {raw_energy_J} | {final_energy_J} | "
            "{final_makespan_s} | {runtime_s:.2f} |".format(**row)
        )
    (out_dir / "v59_u4_g2a_planner_control.md").write_text(
        "\n".join(md_lines) + "\n",
        encoding="utf-8",
    )
    print(csv_path)
    print(profile_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
