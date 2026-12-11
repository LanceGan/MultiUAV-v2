"""Unified V5.9 partition evaluation for Algorithm 1 inner calls."""

from __future__ import annotations

import numpy as np

from .a2g import simulate_interval_exclusive_uploads
from .micro_validation import Polyline, g2a_continuous_risk
from .motion import TimedPolyline, minimum_separation
from .path_planner import RiskAwareGridPlanner, plan_closed_task_route
from .radio import V59RadioMap
from .scenario import ScenarioData


def evaluate_partition(
    radio: V59RadioMap,
    scenarios: ScenarioData,
    system_config: dict,
    *,
    uav_count: int,
    routes: tuple[tuple[int, ...], ...],
    planner: RiskAwareGridPlanner | None = None,
    upload_interval_s: float = 0.25,
    risk_weight_m_per_outage_s: float = 1000.0,
) -> dict:
    """Evaluate one explicit nonempty closed-route partition."""
    scenario = scenarios.scenario_for_u(uav_count)
    task_by_id = {task.task_id: task for task in scenario.tasks}
    flat = [task_id for route in routes for task_id in route]
    if len(routes) != uav_count:
        raise ValueError("partition must contain exactly U routes")
    if any(not route for route in routes):
        raise ValueError("V5.9 requires every route to be nonempty")
    if len(flat) != len(set(flat)):
        raise ValueError("partition contains a duplicated task")
    if set(flat) != set(task_by_id):
        raise ValueError("partition does not cover all scenario tasks")

    speed = float(system_config["uav"]["cruise_speed_m_s"])
    if planner is None:
        planner = RiskAwareGridPlanner(
            radio,
            step_m=10.0,
            speed_m_s=speed,
            risk_weight_m_per_outage_s=risk_weight_m_per_outage_s,
        )
    task_xy = {
        task_id: np.asarray([task.x_m, task.y_m], dtype=float)
        for task_id, task in task_by_id.items()
    }
    trajectories = []
    collection_events = []
    route_results = []
    for uav_index, task_ids in enumerate(routes):
        planned = plan_closed_task_route(
            planner,
            depot_xy_m=scenarios.depot_xy_m,
            task_xy_m=task_xy,
            acceptance_radius_m=float(
                system_config["scenario"]["task_acceptance_radius_m"]
            ),
            task_ids=task_ids,
        )
        polyline = Polyline.from_vertices(planned["points_m"])
        trajectory = TimedPolyline(polyline, speed)
        g2a = g2a_continuous_risk(
            radio,
            polyline,
            speed_m_s=speed,
            stable_threshold=float(
                system_config["communication"][
                    "stable_outage_probability_strictly_below"
                ]
            ),
            max_expected_outage_s=float(
                system_config["communication"]["max_contiguous_expected_outage_s"]
            ),
        )
        events = [
            (
                float(collection_distance) / speed,
                int(task_id),
                int(task_by_id[int(task_id)].payload_bits),
            )
            for collection_distance, task_id in zip(
                planned["collection_distances_m"], task_ids
            )
        ]
        trajectories.append(trajectory)
        collection_events.append(events)
        route_results.append(
            {
                "uav_index": uav_index,
                "task_ids": list(task_ids),
                "points_m": planned["points_m"],
                "route_length_m": polyline.total_length_m,
                "end_time_s": trajectory.end_time_s,
                "energy_J": polyline.total_length_m
                * float(system_config["propulsion"]["e_cruise_J_m"]),
                "g2a": g2a,
                "collection_events_s": [
                    {"task_id": int(task_id), "time_s": float(time_s)}
                    for time_s, task_id, _payload in events
                ],
            }
        )

    separations = []
    for left in range(uav_count):
        for right in range(left + 1, uav_count):
            separations.append(
                minimum_separation(
                    trajectories[left],
                    trajectories[right],
                    safety_distance_m=float(
                        system_config["uav"]["min_safety_distance_m"]
                    ),
                    initial_exemption_s=float(
                        system_config["uav"]["initial_safety_exemption_s"]
                    ),
                )
            )
    separation_feasible = all(item["feasible"] for item in separations)

    upload = simulate_interval_exclusive_uploads(
        radio,
        trajectories=trajectories,
        collection_events=collection_events,
        buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
        interval_s=upload_interval_s,
        rate_bound_mode="lower_bound",
    )
    checks = {
        "g2a": all(route["g2a"]["feasible"] for route in route_results),
        "separation": separation_feasible,
        "communication": upload["feasible"],
        "deadline": all(
            route["end_time_s"] <= float(system_config["uav"]["deadline_s"])
            for route in route_results
        ),
        "battery": all(
            route["energy_J"]
            <= float(system_config["uav"]["usable_propulsion_energy_J"])
            for route in route_results
        ),
    }
    feasible = all(checks.values())
    fleet_energy = float(sum(route["energy_J"] for route in route_results))
    return {
        "status": "FEASIBLE" if feasible else "INFEASIBLE_FIXED_ROUTES",
        "uav_count": uav_count,
        "tasks": [list(route) for route in routes],
        "checks": checks,
        "feasible": feasible,
        "energy_J": fleet_energy if feasible else None,
        "proxy_energy_J": fleet_energy,
        "makespan_s": float(max(route["end_time_s"] for route in route_results)),
        "routes": route_results,
        "separations": separations,
        "upload": {
            key: upload[key]
            for key in (
                "feasible",
                "rate_bound_mode",
                "interval_s",
                "interval_count",
                "peak_queue_bits",
                "final_queue_bits",
                "sector_switch_count",
            )
        },
    }
