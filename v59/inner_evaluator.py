"""Unified V5.9 inner evaluator for explicit route partitions."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .cao_mcoa import CaoMCOAStarPlanner
from .conflict_repair import repair_collision_window
from .edge_hold import (
    HoldAction,
    evaluate_independent_fixed_sector_service,
    fixed_sector_capacity_profiles_all,
    independent_sector_reservations,
    schedule_edge_hold_multistart,
)
from .map_service_planner import (
    CorridorMapServicePlanner,
    plan_service_aware_closed_task_route,
)
from .micro_validation import Polyline, g2a_continuous_risk
from .motion import TimedPolyline, minimum_separation
from .path_planner import (
    MovementAction,
    RiskAwareGridPlanner,
    actions_from_polyline,
    plan_closed_task_route,
    simplify_polyline,
)
from .radio import V59RadioMap
from .resource_mcoa import QAwareResourceMCOAStarPlanner, ResourceMCOAStarPlanner
from .scenario import ScenarioData


def _to_hold_actions(
    uav_index: int,
    actions: tuple[MovementAction, ...] | list[MovementAction],
) -> tuple[HoldAction, ...]:
    return tuple(
        HoldAction(
            uav_index=uav_index,
            action_index=action_index,
            start_m=action.start_m,
            stop_m=action.stop_m,
            start_time_s=action.start_time_s,
            stop_time_s=action.stop_time_s,
        )
        for action_index, action in enumerate(actions)
    )


def _serialize_actions(actions) -> list[dict]:
    return [
        {
            "action_index": index,
            "start_m": [float(action.start_m[0]), float(action.start_m[1])],
            "stop_m": [float(action.stop_m[0]), float(action.stop_m[1])],
            "length_m": float(action.length_m),
            "start_time_s": float(action.start_time_s),
            "stop_time_s": float(action.stop_time_s),
            "source_node": action.source_node,
            "target_node": action.target_node,
        }
        for index, action in enumerate(actions)
    ]


def evaluate_route_partition(
    radio: V59RadioMap,
    scenarios: ScenarioData,
    system_config: dict,
    *,
    uav_count: int,
    routes,
    risk_weight_m_per_outage_s: float = 1000.0,
    upload_interval_s: float = 0.25,
    service_lp_interval_s: float = 0.5,
    collision_repair: bool = True,
    cao_mcoa_planner: CaoMCOAStarPlanner | None = None,
    resource_mcoa_planner: ResourceMCOAStarPlanner | None = None,
    qaware_resource_mcoa_planner: QAwareResourceMCOAStarPlanner | None = None,
    planner_mode: str = "service_aware",
    expose_upload_records: bool = False,
) -> dict:
    """Construct and verify one fixed partition without calling the outer GA."""
    started = time.perf_counter()
    planning_stats = {
        "base_astar_calls": 0,
        "qaware_astar_attempts": 0,
        "qaware_astar_successes": 0,
        "route_planning_attempts": 0,
        "cao_mcoa_calls": 0,
        "cao_mcoa_expansions": 0,
        "resource_mcoa_calls": 0,
        "resource_mcoa_expansions": 0,
        "resource_mcoa_labels_created": 0,
        "resource_mcoa_labels_pruned": 0,
        "qaware_resource_mcoa_calls": 0,
        "qaware_resource_mcoa_expansions": 0,
        "qaware_resource_mcoa_leg_attempts": 0,
        "qaware_resource_mcoa_triggers": 0,
        "qaware_resource_mcoa_successes": 0,
        "qaware_resource_mcoa_l1_search_failures": 0,
        "qaware_resource_mcoa_l2_successes": 0,
        "qaware_resource_mcoa_truncated_feasible_legs": 0,
        "qaware_resource_mcoa_truncated_no_goal_legs": 0,
        "qaware_resource_mcoa_heuristic_target_invalid": 0,
    }
    if planner_mode not in {
        "service_aware",
        "risk_astar",
        "resource_mcoa",
        "qaware_resource_mcoa",
        "cao_mcoa",
    }:
        raise ValueError("unknown route planner mode")
    planning_started_at = time.perf_counter()
    qaware_leg_diagnostics: list[dict] = []

    def planning_failure_response(planned: dict) -> dict:
        diagnostics_legs = list(
            planned.get("leg_diagnostics")
            or planned.get("legs")
            or ()
        )
        failure = dict(planned.get("planning_failure") or {})
        message = str(
            failure.get("diagnostic")
            or planned.get("diagnostic")
            or "route planning failed"
        )
        return {
            "status": "NOT_FOUND",
            "diagnostic": message,
            "runtime_s": time.perf_counter() - started,
            "diagnostics": {
                "timings_s": {
                    "planning": time.perf_counter() - planning_started_at,
                    "collision_repair": 0.0,
                    "edge_hold": 0.0,
                },
                "planning": dict(planning_stats),
                "qaware_leg_diagnostics": diagnostics_legs,
                "qaware_planning_failure": failure or None,
                "edge_hold_scheduling_calls": 0,
                "edge_hold_greedy_trials": 0,
                "collision_repair_attempts": 0,
            },
        }
    scenario = scenarios.scenario_for_u(uav_count)
    task_by_id = {task.task_id: task for task in scenario.tasks}
    routes = tuple(tuple(int(task_id) for task_id in route) for route in routes)
    if len(routes) != uav_count or any(len(route) == 0 for route in routes):
        return {
            "status": "INVALID_INPUT",
            "diagnostic": "route count or nonempty-route convention violated",
        }
    flat = [task_id for route in routes for task_id in route]
    if len(flat) != len(set(flat)) or set(flat) != set(task_by_id):
        return {
            "status": "INVALID_INPUT",
            "diagnostic": "routes must cover the U-specific task set exactly once",
        }

    speed = float(system_config["uav"]["cruise_speed_m_s"])
    planner = RiskAwareGridPlanner(
        radio,
        step_m=10.0,
        speed_m_s=speed,
        risk_weight_m_per_outage_s=risk_weight_m_per_outage_s,
    )
    service_planner = CorridorMapServicePlanner(
        planner,
        energy_per_m=float(system_config["propulsion"]["e_cruise_J_m"]),
        stable_outage_threshold=float(
            system_config["communication"][
                "stable_outage_probability_strictly_below"
            ]
        ),
        max_expected_outage_s=float(
            system_config["communication"][
                "max_contiguous_expected_outage_s"
            ]
        ),
    )
    task_xy = {
        task_id: np.asarray([task.x_m, task.y_m], dtype=float)
        for task_id, task in task_by_id.items()
    }
    trajectories = []
    collection_events = []
    route_results = []
    planned_actions_by_uav: list[tuple[MovementAction, ...]] = []
    reserved_sector_intervals: dict[int, list[tuple[float, float]]] = {
        int(sector_id): [] for sector_id in radio.sector_ids
    }
    try:
        for uav_index, task_ids in enumerate(routes):
            if planner_mode == "qaware_resource_mcoa":
                if qaware_resource_mcoa_planner is None:
                    raise ValueError(
                        "qaware_resource_mcoa mode requires a planner"
                    )
                planned = qaware_resource_mcoa_planner.plan_closed_route(
                    depot_xy_m=scenarios.depot_xy_m,
                    task_xy_m=task_xy,
                    task_ids=task_ids,
                    acceptance_radius_m=float(
                        system_config["scenario"]["task_acceptance_radius_m"]
                    ),
                    payload_bits={
                        task_id: task.payload_bits
                        for task_id, task in task_by_id.items()
                    },
                    reserved_sector_intervals=reserved_sector_intervals,
                    uav_index=uav_index,
                )
                leg_diagnostics = list(
                    planned.get("leg_diagnostics")
                    or planned.get("legs")
                    or ()
                )
                qaware_leg_diagnostics.extend(leg_diagnostics)
                planning_stats["qaware_resource_mcoa_calls"] += len(
                    leg_diagnostics
                )
                planning_stats["qaware_resource_mcoa_leg_attempts"] += len(
                    leg_diagnostics
                )
                planning_stats["qaware_resource_mcoa_expansions"] += sum(
                    int(leg.get("expansions", 0) or 0)
                    for leg in leg_diagnostics
                )
                planning_stats["qaware_resource_mcoa_triggers"] += int(
                    planned.get("qaware_trigger_count", 0) or 0
                )
                planning_stats["qaware_resource_mcoa_successes"] += int(
                    planned.get("qaware_success_count", 0) or 0
                )
                planning_stats[
                    "qaware_resource_mcoa_l2_successes"
                ] += sum(
                    bool(leg.get("feasible"))
                    and bool(leg.get("level2_triggered"))
                    for leg in leg_diagnostics
                )
                planning_stats[
                    "qaware_resource_mcoa_l1_search_failures"
                ] += sum(
                    leg.get("level1_outcome") == "SEARCH_FAILED"
                    for leg in leg_diagnostics
                )
                planning_stats[
                    "qaware_resource_mcoa_truncated_feasible_legs"
                ] += sum(
                    bool(leg.get("best_goal_found"))
                    and not bool(leg.get("search_complete"))
                    for leg in leg_diagnostics
                )
                planning_stats[
                    "qaware_resource_mcoa_truncated_no_goal_legs"
                ] += sum(
                    not bool(leg.get("best_goal_found"))
                    and leg.get("truncation_reason") is not None
                    for leg in leg_diagnostics
                )
                planning_stats[
                    "qaware_resource_mcoa_heuristic_target_invalid"
                ] += sum(
                    leg.get("level1_outcome")
                    == "HEURISTIC_TARGET_INVALID"
                    for leg in leg_diagnostics
                )
                if planned.get("planning_status", "OK") != "OK":
                    return planning_failure_response(planned)
            elif planner_mode == "resource_mcoa":
                if resource_mcoa_planner is None:
                    raise ValueError(
                        "resource_mcoa planner mode requires a planner"
                    )
                planned = resource_mcoa_planner.plan_closed_route(
                    depot_xy_m=scenarios.depot_xy_m,
                    task_xy_m=task_xy,
                    task_ids=task_ids,
                    acceptance_radius_m=float(
                        system_config["scenario"]["task_acceptance_radius_m"]
                    ),
                )
                planning_stats["resource_mcoa_calls"] += len(task_ids) + 1
                planning_stats["resource_mcoa_expansions"] += sum(
                    int(leg.get("expansions", 0))
                    for leg in planned.get("legs", ())
                )
                planning_stats["resource_mcoa_labels_created"] += sum(
                    int(leg.get("labels_created", 0))
                    for leg in planned.get("legs", ())
                )
                planning_stats["resource_mcoa_labels_pruned"] += sum(
                    int(leg.get("labels_pruned", 0))
                    for leg in planned.get("legs", ())
                )
            elif planner_mode == "risk_astar":
                planned = plan_closed_task_route(
                    planner,
                    depot_xy_m=scenarios.depot_xy_m,
                    task_xy_m=task_xy,
                    acceptance_radius_m=float(
                        system_config["scenario"]["task_acceptance_radius_m"]
                    ),
                    task_ids=task_ids,
                    reserved_trajectories=(),
                    safety_distance_m=float(
                        system_config["uav"]["min_safety_distance_m"]
                    ),
                    initial_exemption_s=float(
                        system_config["uav"]["initial_safety_exemption_s"]
                    ),
                    max_expansions_per_leg=200_000,
                )
                planning_stats["base_astar_calls"] += len(task_ids) + 1
                planning_stats["route_planning_attempts"] += (
                    len(task_ids) + 1
                )
            elif planner_mode == "cao_mcoa":
                if cao_mcoa_planner is None:
                    raise ValueError(
                        "cao_mcoa planner mode requires a planner"
                    )
                planned = cao_mcoa_planner.plan_closed_route(
                    depot_xy_m=scenarios.depot_xy_m,
                    task_xy_m=task_xy,
                    task_ids=task_ids,
                    acceptance_radius_m=float(
                        system_config["scenario"]["task_acceptance_radius_m"]
                    ),
                )
                planning_stats["cao_mcoa_calls"] += len(task_ids) + 1
                planning_stats["cao_mcoa_expansions"] += sum(
                    int(leg.get("expansions", 0))
                    for leg in planned.get("legs", ())
                )
            else:
                planned = plan_service_aware_closed_task_route(
                    base_planner=planner,
                    service_planner=service_planner,
                    depot_xy_m=scenarios.depot_xy_m,
                    task_xy_m=task_xy,
                    payload_bits={
                        task_id: task.payload_bits
                        for task_id, task in task_by_id.items()
                    },
                    acceptance_radius_m=float(
                        system_config["scenario"]["task_acceptance_radius_m"]
                    ),
                    task_ids=task_ids,
                    buffer_limit_bits=int(
                        system_config["data"]["buffer_capacity_bit"]
                    ),
                    corridor_widths_m=(50.0, 100.0, 200.0),
                    max_expansions_per_search=5_000,
                    deadline_s=float(system_config["uav"]["deadline_s"]),
                    energy_limit_J=float(
                        system_config["uav"]["usable_propulsion_energy_J"]
                    ),
                    reserved_sector_intervals=reserved_sector_intervals,
                    planning_stats=planning_stats,
                )
            geometry_points = np.asarray(
                planned["geometry_points_m"], dtype=float
            )
            polyline = Polyline.from_vertices(geometry_points)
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
                    system_config["communication"][
                        "max_contiguous_expected_outage_s"
                    ]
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
            planned_actions_by_uav.append(tuple(planned["actions"]))
            planned_hold_actions = _to_hold_actions(
                uav_index, planned["actions"]
            )
            reservation_profile_cache: dict[
                tuple[int, int], dict[int, object]
            ] = {}

            def reservation_profile(action, sector_id):
                action_key = (action.uav_index, action.action_index)
                profiles = reservation_profile_cache.get(action_key)
                if profiles is None:
                    profiles = fixed_sector_capacity_profiles_all(
                        radio,
                        action,
                        integration_interval_s=min(0.05, upload_interval_s),
                    )
                    reservation_profile_cache[action_key] = profiles
                return profiles[int(sector_id)]

            route_reservations = independent_sector_reservations(
                uav_index=uav_index,
                actions=planned_hold_actions,
                collection_events=events,
                buffer_limit_bits=int(
                    system_config["data"]["buffer_capacity_bit"]
                ),
                sector_ids=radio.sector_ids,
                capacity_fn=lambda action, sector_id: reservation_profile(
                    action, sector_id
                ).total_bits,
                capacity_profile_fn=reservation_profile,
            )
            for sector_id, intervals in route_reservations.items():
                reserved_sector_intervals[sector_id].extend(intervals)
            route_results.append(
                {
                    "uav_index": uav_index,
                    "task_ids": list(task_ids),
                    "points_m": np.asarray(
                        planned["points_m"], dtype=float
                    ).tolist(),
                    "geometry_points_m": geometry_points.tolist(),
                    "actions": _serialize_actions(planned["actions"]),
                    "action_count": len(planned["actions"]),
                    "service_fallback_count": int(
                        planned.get("fallback_count", 0)
                    ),
                    "feedback_retry_count": int(
                        planned.get("feedback_retry_count", 0)
                    ),
                    "feedback_policy": planned.get(
                        "feedback_policy", "D0_ONLY"
                    ),
                    "service_legs": planned.get("legs", []),
                    "length_m": polyline.total_length_m,
                    "end_time_s": trajectory.end_time_s,
                    "energy_J": polyline.total_length_m
                    * float(system_config["propulsion"]["e_cruise_J_m"]),
                    "g2a": g2a,
                    "collection_distances_m": list(
                        planned["collection_distances_m"]
                    ),
                    "collection_events_s": [
                        {"task_id": task_id, "time_s": time_s}
                        for time_s, task_id, _payload in events
                    ],
                }
            )
    except (RuntimeError, ValueError) as error:
        return {
            "status": "NOT_FOUND",
            "diagnostic": str(error),
            "runtime_s": time.perf_counter() - started,
            "diagnostics": {
                "timings_s": {
                    "planning": time.perf_counter() - planning_started_at,
                    "collision_repair": 0.0,
                    "edge_hold": 0.0,
                },
                "planning": dict(planning_stats),
                "edge_hold_scheduling_calls": 0,
                "edge_hold_greedy_trials": 0,
                "collision_repair_attempts": 0,
            },
        }
    planning_runtime_s = time.perf_counter() - planning_started_at

    separation = []
    for first in range(uav_count):
        for second in range(first + 1, uav_count):
            separation.append(
                minimum_separation(
                    trajectories[first],
                    trajectories[second],
                    safety_distance_m=float(
                        system_config["uav"]["min_safety_distance_m"]
                    ),
                    initial_exemption_s=float(
                        system_config["uav"]["initial_safety_exemption_s"]
                    ),
                )
            )
    repair_started_at = time.perf_counter()
    repair_report = {"status": "NOT_ATTEMPTED", "attempts": []}
    if collision_repair and not all(item["feasible"] for item in separation):
        pre_repair_route_results = list(route_results)
        original_points = [
            np.asarray(route["geometry_points_m"], dtype=float)
            for route in route_results
        ]
        original_collection_distances = [
            list(route["collection_distances_m"])
            for route in route_results
        ]
        repair_report = repair_collision_window(
            radio,
            routes_points=original_points,
            collection_distances_m=original_collection_distances,
            task_ids=[list(route) for route in routes],
            payload_bits={
                task_id: task.payload_bits
                for task_id, task in task_by_id.items()
            },
            task_xy_m=task_xy,
            acceptance_radius_m=float(
                system_config["scenario"]["task_acceptance_radius_m"]
            ),
            speed_m_s=speed,
            safety_distance_m=float(
                system_config["uav"]["min_safety_distance_m"]
            ),
            initial_exemption_s=float(
                system_config["uav"]["initial_safety_exemption_s"]
            ),
            deadline_s=float(system_config["uav"]["deadline_s"]),
            energy_limit_J=float(
                system_config["uav"]["usable_propulsion_energy_J"]
            ),
            energy_per_m=float(system_config["propulsion"]["e_cruise_J_m"]),
            buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
            stable_outage_threshold=float(
                system_config["communication"][
                    "stable_outage_probability_strictly_below"
                ]
            ),
            max_expected_outage_s=float(
                system_config["communication"][
                    "max_contiguous_expected_outage_s"
                ]
            ),
            upload_interval_s=upload_interval_s,
        )
        if repair_report["status"] == "FEASIBLE":
            best = repair_report["best"]
            adjusted_uav = int(best["adjusted_uav"])
            trajectories = best["trajectories"]
            all_collection_distances = best["collection_distances_m"]
            repaired_points = list(original_points)
            repaired_points[adjusted_uav] = np.asarray(
                best["points_m"], dtype=float
            )
            repaired_actions = list(planned_actions_by_uav)
            repaired_actions[adjusted_uav] = actions_from_polyline(
                repaired_points[adjusted_uav],
                speed_m_s=speed,
                max_action_length_m=10.0,
            )
            planned_actions_by_uav = repaired_actions
            route_results = []
            collection_events = []
            for uav_index, task_ids in enumerate(routes):
                polyline = trajectories[uav_index].polyline
                events = [
                    (
                        float(collection_distance) / speed,
                        int(task_id),
                        int(task_by_id[int(task_id)].payload_bits),
                    )
                    for collection_distance, task_id in zip(
                        all_collection_distances[uav_index], task_ids
                    )
                ]
                collection_events.append(events)
                metadata = (
                    {
                        "service_fallback_count": 0,
                        "feedback_retry_count": 0,
                        "feedback_policy": "COLLISION_REPAIRED_PATH",
                        "service_legs": [],
                    }
                    if uav_index == adjusted_uav
                    else {
                        "service_fallback_count": int(
                            pre_repair_route_results[uav_index].get(
                                "service_fallback_count", 0
                            )
                        ),
                        "feedback_retry_count": int(
                            pre_repair_route_results[uav_index].get(
                                "feedback_retry_count", 0
                            )
                        ),
                        "feedback_policy": pre_repair_route_results[
                            uav_index
                        ].get("feedback_policy", "D0_ONLY"),
                        "service_legs": pre_repair_route_results[
                            uav_index
                        ].get("service_legs", []),
                    }
                )
                route_results.append(
                    {
                        "uav_index": uav_index,
                        "task_ids": list(task_ids),
                        "points_m": simplify_polyline(
                            repaired_points[uav_index]
                        ).tolist(),
                        "geometry_points_m": repaired_points[uav_index].tolist(),
                        "actions": _serialize_actions(
                            planned_actions_by_uav[uav_index]
                        ),
                        "action_count": len(
                            planned_actions_by_uav[uav_index]
                        ),
                        **metadata,
                        "length_m": polyline.total_length_m,
                        "end_time_s": trajectories[uav_index].end_time_s,
                        "energy_J": polyline.total_length_m
                        * float(system_config["propulsion"]["e_cruise_J_m"]),
                        "g2a": best["g2a"][uav_index],
                        "collection_distances_m": list(
                            all_collection_distances[uav_index]
                        ),
                        "collection_events_s": [
                            {"task_id": task_id, "time_s": time_s}
                            for time_s, task_id, _payload in events
                        ],
                    }
                )
            separation = []
            for first in range(uav_count):
                for second in range(first + 1, uav_count):
                    separation.append(
                        minimum_separation(
                            trajectories[first],
                            trajectories[second],
                            safety_distance_m=float(
                                system_config["uav"]["min_safety_distance_m"]
                            ),
                            initial_exemption_s=float(
                                system_config["uav"]["initial_safety_exemption_s"]
                            ),
                        )
                    )
            repair_report = {
                "status": "FEASIBLE",
                "attempts": repair_report["attempts"],
                "selected": {
                    key: value
                    for key, value in best.items()
                    if key
                    not in {
                        "points_m",
                        "collection_distances_m",
                        "trajectories",
                        "g2a",
                        "upload",
                    }
                },
            }
    collision_repair_runtime_s = time.perf_counter() - repair_started_at
    scheduling_started_at = time.perf_counter()
    edge_hold_actions = [
        _to_hold_actions(uav_index, actions)
        for uav_index, actions in enumerate(planned_actions_by_uav)
    ]
    capacity_cache: dict[tuple[int, int], dict[int, object]] = {}

    def profile_for(action: HoldAction, sector_id: int):
        action_key = (action.uav_index, action.action_index)
        profiles = capacity_cache.get(action_key)
        if profiles is None:
            profiles = fixed_sector_capacity_profiles_all(
                radio,
                action,
                integration_interval_s=min(0.05, upload_interval_s),
            )
            capacity_cache[action_key] = profiles
        return profiles[int(sector_id)]

    def capacity_for(action: HoldAction, sector_id: int) -> float:
        return float(profile_for(action, sector_id).total_bits)

    planning_service = evaluate_independent_fixed_sector_service(
        actions_by_uav=edge_hold_actions,
        collection_events=collection_events,
        buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
        capacity_fn=capacity_for,
        sector_ids=radio.sector_ids,
    )
    upload = schedule_edge_hold_multistart(
        actions_by_uav=edge_hold_actions,
        collection_events=collection_events,
        buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
        capacity_fn=capacity_for,
        capacity_profile_fn=profile_for,
        sector_ids=radio.sector_ids,
        max_trials=8,
    )
    edge_hold_runtime_s = time.perf_counter() - scheduling_started_at
    deadline = float(system_config["uav"]["deadline_s"])
    energy_limit = float(system_config["uav"]["usable_propulsion_energy_J"])
    checks = {
        "g2a": all(route["g2a"]["feasible"] for route in route_results),
        "separation": all(item["feasible"] for item in separation),
        "upload": bool(upload["feasible"] and planning_service["feasible"]),
        "deadline": all(route["end_time_s"] <= deadline for route in route_results),
        "battery": all(route["energy_J"] <= energy_limit for route in route_results),
    }
    if not upload["feasible"]:
        overall_status = "NOT_FOUND"
    elif all(checks.values()):
        overall_status = "FEASIBLE"
    else:
        overall_status = "INFEASIBLE"
    return {
        "status": overall_status,
        "uav_count": uav_count,
        "routes": [list(route) for route in routes],
        "route_results": route_results,
        "separation": separation,
        "upload": {
            "feasible": upload["feasible"],
            "model": upload["model"],
            "status": upload["status"],
            "integration_interval_s": min(0.05, upload_interval_s),
            "rate_bound_mode": "lower_bound",
            "action_count": sum(
                len(actions) for actions in planned_actions_by_uav
            ),
            "buffer_limit_bits": int(
                system_config["data"]["buffer_capacity_bit"]
            ),
            "peak_queue_bits": upload["peak_queue_bits"],
            "final_queue_bits": upload["final_queue_bits"],
            "total_uploaded_bits": upload["total_uploaded_bits"],
            "sector_switch_count": upload["sector_switch_count"],
            "connection_count": upload["connection_count"],
            "release_count": upload["release_count"],
            "exclusive_reservations": upload["exclusive_reservations"],
            "multistart_trial": upload.get("multistart_trial"),
            "planning_service_feasible": planning_service["feasible"],
            "planning_peak_queue_bits": [
                item["peak_queue_bits"]
                for item in planning_service["uav_results"]
            ],
            "planning_final_queue_bits": [
                item["final_queue_bits"]
                for item in planning_service["uav_results"]
            ],
            **(
                {"records": upload.get("records", ())}
                if expose_upload_records
                else {}
            ),
        },
        "service_lp": {
            "status": "NOT_RUN",
            "role": (
                "legacy interval-switching LP/BvN is not an executable "
                "certificate under edge-hold"
            ),
            "interval_s": service_lp_interval_s,
        },
        "energy_J": float(sum(route["energy_J"] for route in route_results)),
        "makespan_s": float(max(route["end_time_s"] for route in route_results)),
        "checks": checks,
        "runtime_s": time.perf_counter() - started,
        "collision_repair": repair_report,
        "diagnostics": {
            "timings_s": {
                "planning": planning_runtime_s,
                "collision_repair": collision_repair_runtime_s,
                "edge_hold": edge_hold_runtime_s,
            },
            "planning": dict(planning_stats),
            "edge_hold_scheduling_calls": 1,
            "edge_hold_greedy_trials": int(
                upload.get("multistart_trial", 0)
            )
            + 1,
            "collision_repair_attempts": len(
                repair_report.get("attempts", ())
            ),
                "qaware_leg_diagnostics": qaware_leg_diagnostics,
        },
    }
