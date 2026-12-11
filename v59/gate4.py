"""V5.9 Gate 4 integration bootstrap for one complete U=2 instance."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .a2g import simulate_interval_exclusive_uploads
from .micro_validation import Polyline, g2a_continuous_risk
from .motion import TimedPolyline, minimum_separation
from .path_planner import RiskAwareGridPlanner, plan_closed_task_route
from .radio import V59RadioMap
from .scenario import ScenarioData


INITIAL_ROUTES = (
    (4, 2, 1, 3, 5, 6),
    (9, 7, 8, 10, 12, 11),
)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_gate4_u2(
    radio: V59RadioMap,
    scenarios: ScenarioData,
    system_config: dict,
    *,
    risk_weight_m_per_outage_s: float = 1000.0,
    interval_refinement_s: tuple[float, ...] = (
        1.0,
        0.5,
        0.25,
        0.125,
        0.05,
    ),
) -> dict:
    scenario = scenarios.scenario_for_u(2)
    task_by_id = {task.task_id: task for task in scenario.tasks}
    expected_ids = set(task_by_id)
    used_ids = [task_id for route in INITIAL_ROUTES for task_id in route]
    if len(used_ids) != len(set(used_ids)) or set(used_ids) != expected_ids:
        raise ValueError("initial routes must cover U=2 tasks exactly once")
    if any(len(route) == 0 for route in INITIAL_ROUTES):
        raise ValueError("V5.9 requires nonempty routes")

    speed = float(system_config["uav"]["cruise_speed_m_s"])
    depot = scenarios.depot_xy_m
    task_xy = {
        task_id: np.asarray([task.x_m, task.y_m], dtype=float)
        for task_id, task in task_by_id.items()
    }
    planner = RiskAwareGridPlanner(
        radio,
        step_m=10.0,
        speed_m_s=speed,
        risk_weight_m_per_outage_s=risk_weight_m_per_outage_s,
    )

    trajectories = []
    collection_events = []
    route_results = []
    for uav_index, task_ids in enumerate(INITIAL_ROUTES):
        planned = plan_closed_task_route(
            planner,
            depot_xy_m=depot,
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
        events = []
        for collection_distance, task_id in zip(
            planned["collection_distances_m"], task_ids
        ):
            events.append(
                (
                    float(collection_distance) / speed,
                    int(task_id),
                    int(task_by_id[int(task_id)].payload_bits),
                )
            )
        collection_events.append(events)
        trajectories.append(trajectory)
        route_results.append(
            {
                "uav_index": uav_index,
                "task_ids": list(task_ids),
                "points_m": planned["points_m"].tolist(),
                "route_length_m": polyline.total_length_m,
                "end_time_s": trajectory.end_time_s,
                "energy_J": polyline.total_length_m
                * float(system_config["propulsion"]["e_cruise_J_m"]),
                "collection_events_s": [
                    {
                        "task_id": int(task_id),
                        "time_s": float(time_s),
                    }
                    for time_s, task_id, _payload in events
                ],
                "g2a": g2a,
            }
        )

    separation = minimum_separation(
        trajectories[0],
        trajectories[1],
        safety_distance_m=float(system_config["uav"]["min_safety_distance_m"]),
        initial_exemption_s=float(
            system_config["uav"]["initial_safety_exemption_s"]
        ),
    )
    upload_runs = []
    for interval_s in interval_refinement_s:
        upload = simulate_interval_exclusive_uploads(
            radio,
            trajectories=trajectories,
            collection_events=collection_events,
            buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
            interval_s=float(interval_s),
        )
        upload_runs.append(
            {
                "interval_s": float(interval_s),
                "feasible": upload["feasible"],
                "rate_bound_mode": upload["rate_bound_mode"],
                "interval_count": upload["interval_count"],
                "peak_queue_MB": [
                    value / 8_000_000 for value in upload["peak_queue_bits"]
                ],
                "final_queue_MB": [
                    value / 8_000_000 for value in upload["final_queue_bits"]
                ],
            }
        )
    final_upload = simulate_interval_exclusive_uploads(
        radio,
        trajectories=trajectories,
        collection_events=collection_events,
        buffer_limit_bits=int(system_config["data"]["buffer_capacity_bit"]),
        interval_s=float(min(interval_refinement_s)),
    )

    deadline = float(system_config["uav"]["deadline_s"])
    energy_limit = float(system_config["uav"]["usable_propulsion_energy_J"])
    checks = {
        "all_tasks_once_nonempty_routes": True,
        "all_routes_return_to_depot": all(
            np.linalg.norm(
                np.asarray(route["points_m"][-1], dtype=float)
                - np.asarray(depot, dtype=float)
            )
            <= 1e-9
            for route in route_results
        ),
        "g2a_feasible": all(route["g2a"]["feasible"] for route in route_results),
        "continuous_separation": separation["feasible"],
        "buffers_cleared": final_upload["feasible"],
        "deadlines": all(route["end_time_s"] <= deadline for route in route_results),
        "battery": all(route["energy_J"] <= energy_limit for route in route_results),
    }
    return {
        "validation_scope": (
            "Gate 4 integration bootstrap: fixed balanced route order, risk-aware "
            "A* trajectories, greedy exclusive-sector uploads; not the final GA result"
        ),
        "uav_count": 2,
        "task_count": len(expected_ids),
        "routes": route_results,
        "separation": separation,
        "upload_interval_convergence": upload_runs,
        "final_upload_interval_s": float(min(interval_refinement_s)),
        "final_upload": final_upload,
        "fleet_energy_J": float(sum(route["energy_J"] for route in route_results)),
        "makespan_s": float(max(route["end_time_s"] for route in route_results)),
        "checks": checks,
        "feasible": all(checks.values()),
    }


def write_gate4_report(result: dict, out_dir: str | Path) -> tuple[Path, Path]:
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "v59_gate4_u2_integration.json"
    md_path = out_dir / "v59_gate4_u2_integration.md"
    json_path.write_text(
        json.dumps(_json_safe(result), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# V5.9 Gate 4: U=2 Integration Validation",
        "",
        "- Scope: fixed balanced task order, risk-aware A* trajectories and greedy exclusive-sector uploads.",
        "- This is an integration bootstrap, not the final GA/Algorithm 4 result.",
        "- A2G upload uses exact per-cell lower-bound rates in each finite interval; association may change at interval boundaries.",
        "- Fleet energy: `%.3f J`." % result["fleet_energy_J"],
        "- Makespan: `%.3f s`." % result["makespan_s"],
        "- Minimum separation after exemption: `%.3f m`."
        % result["separation"]["minimum_distance_m"],
        "- A2G sector switches in the 0.05 s witness: `%s`."
        % ", ".join(
            "%d" % value for value in result["final_upload"]["sector_switch_count"]
        ),
        "",
        "## Routes",
        "",
        "| UAV | Tasks | Length (m) | End (s) | Energy (J) | Max G2A Theta (s) |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for route in result["routes"]:
        lines.append(
            "| %d | %s | %.3f | %.3f | %.3f | %.6f |"
            % (
                route["uav_index"],
                ",".join(str(value) for value in route["task_ids"]),
                route["route_length_m"],
                route["end_time_s"],
                route["energy_J"],
                route["g2a"]["max_theta_s"],
            )
        )
    lines.extend(
        [
            "",
            "## Upload interval convergence",
            "",
            "| Interval (s) | Rate bound | Intervals | Feasible | Peak queue (MB) | Final queue (MB) |",
            "|---:|---|---:|---|---:|---:|",
        ]
    )
    for run in result["upload_interval_convergence"]:
        lines.append(
            "| %.3f | %s | %d | %s | %s | %s |"
            % (
                run["interval_s"],
                run["rate_bound_mode"],
                run["interval_count"],
                "PASS" if run["feasible"] else "FAIL",
                ", ".join("%.3f" % value for value in run["peak_queue_MB"]),
                ", ".join("%.6f" % value for value in run["final_queue_MB"]),
            )
        )
    lines.extend(["", "## Checks", ""])
    lines.extend(
        "- `%s`: %s" % (name, "PASS" if passed else "FAIL")
        for name, passed in result["checks"].items()
    )
    lines.extend(
        [
            "",
            "## Result",
            "",
            "**%s**" % ("PASS" if result["feasible"] else "FAIL"),
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
