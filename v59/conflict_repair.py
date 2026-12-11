"""Bounded conflict-window detour repair for V5.9 trajectories."""

from __future__ import annotations

import numpy as np

from .a2g import simulate_interval_exclusive_uploads
from .edge_hold import (
    HoldAction,
    fixed_sector_capacity_profiles_all,
    schedule_edge_hold_multistart,
)
from .micro_validation import Polyline, g2a_continuous_risk
from .motion import TimedPolyline, minimum_separation
from .path_planner import actions_from_polyline
from .radio import V59RadioMap


def _segment_for_distance(polyline: Polyline, distance_m: float):
    distance = min(max(distance_m, 0.0), polyline.total_length_m)
    index = min(
        int(np.searchsorted(polyline.cumulative_m, distance, side="right") - 1),
        len(polyline.segment_lengths_m) - 1,
    )
    index = max(index, 0)
    segment_start = polyline.vertices_m[index]
    segment_end = polyline.vertices_m[index + 1]
    direction = (segment_end - segment_start) / polyline.segment_lengths_m[index]
    return index, segment_start, segment_end, direction


def insert_detour(
    points_m,
    *,
    conflict_distance_m: float,
    amplitude_m: float,
    side: int,
) -> np.ndarray:
    original = np.asarray(points_m, dtype=float)
    polyline = Polyline.from_vertices(original)
    index, start, stop, direction = _segment_for_distance(
        polyline, conflict_distance_m
    )
    segment_length = polyline.segment_lengths_m[index]
    if segment_length <= 1e-6:
        raise ValueError("cannot insert a detour into a zero-length segment")
    along = np.clip(
        conflict_distance_m - polyline.cumulative_m[index],
        0.0,
        segment_length,
    )
    center = start + direction * along
    offset = min(10.0, segment_length / 4.0)
    before = center - direction * offset
    after = center + direction * offset
    normal = np.asarray([-direction[1], direction[0]]) * float(side)
    inserted = np.asarray(
        [
            start,
            before,
            before + normal * amplitude_m,
            after + normal * amplitude_m,
            after,
            stop,
        ],
        dtype=float,
    )
    points = np.vstack([original[:index], inserted, original[index + 2 :]])
    dedup = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - dedup[-1]) > 1e-9:
            dedup.append(point)
    return np.asarray(dedup)


def repair_collision_window(
    radio: V59RadioMap,
    *,
    routes_points,
    collection_distances_m,
    task_ids,
    payload_bits,
    task_xy_m,
    acceptance_radius_m: float,
    speed_m_s: float,
    safety_distance_m: float,
    initial_exemption_s: float,
    deadline_s: float,
    energy_limit_J: float,
    energy_per_m: float,
    buffer_limit_bits: int,
    stable_outage_threshold: float,
    max_expected_outage_s: float,
    upload_interval_s: float = 0.25,
    max_edge_hold_candidates: int = 4,
    amplitudes_m=(20.0, 40.0, 60.0, 80.0),
    lead_distances_m=(5.0, 20.0, 40.0, 80.0),
) -> dict:
    if max_edge_hold_candidates < 1:
        raise ValueError("max_edge_hold_candidates must be positive")
    routes = [np.asarray(points, dtype=float) for points in routes_points]
    polylines = [Polyline.from_vertices(points) for points in routes]
    trajectories = [TimedPolyline(polyline, speed_m_s) for polyline in polylines]
    worst_pair = None
    worst = None
    for first in range(len(routes)):
        for second in range(first + 1, len(routes)):
            separation = minimum_separation(
                trajectories[first],
                trajectories[second],
                safety_distance_m=safety_distance_m,
                initial_exemption_s=initial_exemption_s,
            )
            if not separation["feasible"] and (
                worst_sep := separation["minimum_distance_m"]
            ) < (worst if worst is not None else float("inf")):
                worst = worst_sep
                worst_pair = (first, second, separation)
    if worst_pair is None:
        return {"status": "NOT_NEEDED", "attempts": []}

    _, adjusted, separation = worst_pair
    conflict_time = float(separation["time_at_minimum_s"])
    attempts = []
    geometric_candidates = []
    for lead_distance in lead_distances_m:
        conflict_distance = max(0.0, conflict_time * speed_m_s - lead_distance)
        for amplitude in amplitudes_m:
            for side in (-1, 1):
                try:
                    changed_points = insert_detour(
                        routes[adjusted],
                        conflict_distance_m=conflict_distance,
                        amplitude_m=float(amplitude),
                        side=side,
                    )
                except ValueError:
                    continue
                if np.any(changed_points < 0) or np.any(changed_points > 4000):
                    continue
                changed_polyline = Polyline.from_vertices(changed_points)
                delta_length = (
                    changed_polyline.total_length_m
                    - polylines[adjusted].total_length_m
                )
                changed_collections = list(collection_distances_m[adjusted])
                for index, distance in enumerate(changed_collections):
                    if distance >= conflict_distance:
                        changed_collections[index] = distance + delta_length
                valid_collections = True
                for distance, task_id in zip(
                    changed_collections, task_ids[adjusted]
                ):
                    point = changed_polyline.point_at(distance)
                    target = np.asarray(task_xy_m[int(task_id)], dtype=float)
                    if np.linalg.norm(point - target) > acceptance_radius_m + 1e-6:
                        valid_collections = False
                        break
                if not valid_collections:
                    continue

                candidate_polylines = list(polylines)
                candidate_polylines[adjusted] = changed_polyline
                candidate_trajectories = [
                    TimedPolyline(polyline, speed_m_s)
                    for polyline in candidate_polylines
                ]
                pair_checks = []
                for first in range(len(routes)):
                    for second in range(first + 1, len(routes)):
                        pair_checks.append(
                            minimum_separation(
                                candidate_trajectories[first],
                                candidate_trajectories[second],
                                safety_distance_m=safety_distance_m,
                                initial_exemption_s=initial_exemption_s,
                            )
                        )
                minimum_separation_m = min(
                    item["minimum_distance_m"]
                    for item in pair_checks
                    if item["minimum_distance_m"] is not None
                )
                separation_ok = all(
                    item["feasible"] for item in pair_checks
                )
                if not separation_ok:
                    attempts.append(
                        {
                            "adjusted_uav": adjusted,
                            "lead_distance_m": float(lead_distance),
                            "amplitude_m": float(amplitude),
                            "side": side,
                            "delta_length_m": float(delta_length),
                            "minimum_separation_m": minimum_separation_m,
                            "checks": {"separation": False},
                            "feasible": False,
                        }
                    )
                    continue
                all_collections = [
                    list(values) for values in collection_distances_m
                ]
                all_collections[adjusted] = changed_collections
                energies = [
                    polyline.total_length_m * energy_per_m
                    for polyline in candidate_polylines
                ]
                geometric_candidates.append(
                    {
                        "adjusted_uav": adjusted,
                        "lead_distance_m": float(lead_distance),
                        "amplitude_m": float(amplitude),
                        "side": side,
                        "delta_length_m": float(delta_length),
                        "minimum_separation_m": minimum_separation_m,
                        "energy_J": float(sum(energies)),
                        "points_m": changed_points,
                        "collection_distances_m": all_collections,
                        "trajectories": candidate_trajectories,
                        "polylines": candidate_polylines,
                        "deadline": all(
                            trajectory.end_time_s <= deadline_s
                            for trajectory in candidate_trajectories
                        ),
                        "battery": all(
                            energy <= energy_limit_J for energy in energies
                        ),
                    }
                )
    ordered_candidates = sorted(
        geometric_candidates,
        key=lambda item: (
            item["energy_J"],
            item["amplitude_m"],
            item["side"],
        ),
    )
    best = None
    for candidate in ordered_candidates[:max_edge_hold_candidates]:
        g2a_checks = [
            g2a_continuous_risk(
                radio,
                polyline,
                speed_m_s=speed_m_s,
                stable_threshold=stable_outage_threshold,
                max_expected_outage_s=max_expected_outage_s,
            )
            for polyline in candidate["polylines"]
        ]
        events = [
            [
                (
                    distance / speed_m_s,
                    int(task_id),
                    int(payload_bits[int(task_id)]),
                )
                for distance, task_id in zip(
                    candidate["collection_distances_m"][index],
                    task_ids[index],
                )
            ]
            for index in range(len(candidate["polylines"]))
        ]
        upload_precheck = simulate_interval_exclusive_uploads(
            radio,
            trajectories=candidate["trajectories"],
            collection_events=events,
            buffer_limit_bits=buffer_limit_bits,
            interval_s=max(0.05, upload_interval_s),
            rate_bound_mode="lower_bound",
        )
        hard_checks = {
            "separation": True,
            "g2a": all(item["feasible"] for item in g2a_checks),
            "deadline": candidate["deadline"],
            "battery": candidate["battery"],
        }
        attempts.append(
            {
                "adjusted_uav": candidate["adjusted_uav"],
                "lead_distance_m": candidate["lead_distance_m"],
                "amplitude_m": candidate["amplitude_m"],
                "side": candidate["side"],
                "delta_length_m": candidate["delta_length_m"],
                "minimum_separation_m": candidate["minimum_separation_m"],
                "energy_J": candidate["energy_J"],
                "checks": {
                    **hard_checks,
                    "legacy_upload_precheck": bool(
                        upload_precheck["feasible"]
                    ),
                },
                "feasible": False,
            }
        )
        if not all(hard_checks.values()):
            continue
        candidate_actions = [
            actions_from_polyline(
                polyline.vertices_m,
                speed_m_s=speed_m_s,
                max_action_length_m=10.0,
            )
            for polyline in candidate["polylines"]
        ]
        hold_actions = [
            tuple(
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
            for uav_index, actions in enumerate(candidate_actions)
        ]
        profile_cache: dict[tuple[int, int], dict[int, object]] = {}

        def profile_for(action, sector_id):
            action_key = (action.uav_index, action.action_index)
            profiles = profile_cache.get(action_key)
            if profiles is None:
                profiles = fixed_sector_capacity_profiles_all(
                    radio,
                    action,
                    integration_interval_s=min(0.05, upload_interval_s),
                )
                profile_cache[action_key] = profiles
            return profiles[int(sector_id)]

        def capacity_for(action, sector_id):
            return profile_for(action, sector_id).total_bits

        upload = schedule_edge_hold_multistart(
            actions_by_uav=hold_actions,
            collection_events=events,
            buffer_limit_bits=buffer_limit_bits,
            capacity_fn=capacity_for,
            capacity_profile_fn=profile_for,
            sector_ids=radio.sector_ids,
            max_trials=8,
        )
        matching = next(
            item
            for item in attempts
            if item["lead_distance_m"] == candidate["lead_distance_m"]
            and item["amplitude_m"] == candidate["amplitude_m"]
            and item["side"] == candidate["side"]
        )
        matching["checks"]["upload"] = bool(upload["feasible"])
        matching["feasible"] = bool(
            all(
                value
                for key, value in matching["checks"].items()
                if key != "legacy_upload_precheck"
            )
        )
        if matching["feasible"]:
            best = {
                **candidate,
                "checks": {
                    key: value
                    for key, value in matching["checks"].items()
                    if key != "legacy_upload_precheck"
                },
                "feasible": True,
                "upload": upload,
                "g2a": g2a_checks,
                "events": events,
            }
            break

    if best is None:
        return {
            "status": "NOT_FOUND",
            "attempts": [
                {
                    key: value
                    for key, value in item.items()
                    if key
                    not in {
                        "points_m",
                        "trajectories",
                        "upload",
                        "g2a",
                        "collection_distances_m",
                    }
                }
                for item in attempts
            ],
        }
    best.pop("polylines", None)
    best.pop("events", None)
    best.pop("legacy_upload_precheck", None)
    return {
        "status": "FEASIBLE",
        "best": best,
        "attempts": [
            {
                key: value
                for key, value in item.items()
                if key
                not in {
                    "points_m",
                    "trajectories",
                    "upload",
                    "g2a",
                    "collection_distances_m",
                }
            }
            for item in attempts
        ],
    }
