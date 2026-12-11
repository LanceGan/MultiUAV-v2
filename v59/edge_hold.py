"""Asynchronous action-aligned edge-hold A2G scheduling for V5.9-R5."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .radio import V59RadioMap


@dataclass(frozen=True)
class HoldAction:
    """One primitive movement or hover action."""

    uav_index: int
    action_index: int
    start_m: tuple[float, float]
    stop_m: tuple[float, float]
    start_time_s: float
    stop_time_s: float

    @property
    def duration_s(self) -> float:
        duration = float(self.stop_time_s - self.start_time_s)
        if duration <= 0:
            raise ValueError("an edge-hold action must have positive duration")
        return duration


SectorCapacityFn = Callable[[HoldAction, int], float]
SectorCapacityProfileFn = Callable[[HoldAction, int], "FixedSectorCapacityProfile"]


@dataclass(frozen=True)
class FixedSectorCapacityProfile:
    durations_s: tuple[float, ...]
    rates_bps: tuple[float, ...]

    @property
    def total_bits(self) -> float:
        return float(
            sum(
                duration * rate
                for duration, rate in zip(self.durations_s, self.rates_bps)
            )
        )

    def clear_time_s(self, queue_bits: float) -> float:
        if queue_bits <= 0.0:
            return 0.0
        remaining = float(queue_bits)
        elapsed = 0.0
        for duration, rate in zip(self.durations_s, self.rates_bps):
            capacity = duration * rate
            if capacity <= 0:
                elapsed += duration
                continue
            if remaining <= capacity + 1e-9:
                return elapsed + duration * remaining / capacity
            remaining -= capacity
            elapsed += duration
        return elapsed


def fixed_sector_capacity_profile(
    radio: V59RadioMap,
    action: HoldAction,
    sector_id: int,
    *,
    integration_interval_s: float = 0.05,
) -> FixedSectorCapacityProfile:
    if integration_interval_s <= 0:
        raise ValueError("integration interval must be positive")
    sector_ids = list(radio.sector_ids)
    if sector_id not in sector_ids:
        raise KeyError("unknown sector id")
    sector_index = sector_ids.index(int(sector_id))
    subdivisions = max(
        1,
        int(math.ceil(action.duration_s / integration_interval_s - 1e-12)),
    )
    start = np.asarray(action.start_m, dtype=float)
    stop = np.asarray(action.stop_m, dtype=float)
    sub_duration = action.duration_s / subdivisions
    rates = []
    for index in range(subdivisions):
        left = start + (stop - start) * index / subdivisions
        right = start + (stop - start) * (index + 1) / subdivisions
        lower_snr, _upper_snr = radio.sector_snr_bounds_along_segment(left, right)
        rates.append(float(radio.rate_bps(lower_snr)[sector_index]))
    return FixedSectorCapacityProfile(
        durations_s=tuple(sub_duration for _ in range(subdivisions)),
        rates_bps=tuple(rates),
    )


def fixed_sector_capacity_bits(
    radio: V59RadioMap,
    action: HoldAction,
    sector_id: int,
    *,
    integration_interval_s: float = 0.05,
) -> float:
    """Conservative upload capacity while holding one sector for one action.

    The action is divided into numerical subintervals of at most
    ``integration_interval_s``. The association remains fixed to
    ``sector_id`` for every subinterval.
    """
    return fixed_sector_capacity_profile(
        radio,
        action,
        sector_id,
        integration_interval_s=integration_interval_s,
    ).total_bits


def fixed_sector_capacity_profiles_all(
    radio: V59RadioMap,
    action: HoldAction,
    *,
    integration_interval_s: float = 0.05,
) -> dict[int, FixedSectorCapacityProfile]:
    """Compute every sector profile with one radio-map geometry pass.

    A scheduler normally asks for all 21 sectors of an action. Calling
    ``fixed_sector_capacity_profile`` separately repeats segment/grid analysis
    21 times. This helper preserves the same lower-bound SNR and 0.05 s
    integration semantics while sharing that geometry work.
    """
    if integration_interval_s <= 0:
        raise ValueError("integration interval must be positive")
    subdivisions = max(
        1,
        int(math.ceil(action.duration_s / integration_interval_s - 1e-12)),
    )
    start = np.asarray(action.start_m, dtype=float)
    stop = np.asarray(action.stop_m, dtype=float)
    sub_duration = action.duration_s / subdivisions
    rates_by_sector = np.empty(
        (subdivisions, len(radio.sector_ids)),
        dtype=float,
    )
    for index in range(subdivisions):
        left = start + (stop - start) * index / subdivisions
        right = start + (stop - start) * (index + 1) / subdivisions
        lower_snr, _upper_snr = radio.sector_snr_bounds_along_segment(left, right)
        rates_by_sector[index] = radio.rate_bps(lower_snr)
    return {
        int(sector_id): FixedSectorCapacityProfile(
            durations_s=tuple(sub_duration for _ in range(subdivisions)),
            rates_bps=tuple(
                float(value)
                for value in rates_by_sector[:, sector_index]
            ),
        )
        for sector_index, sector_id in enumerate(radio.sector_ids)
    }


def _validate_actions(actions_by_uav: Sequence[Sequence[HoldAction]]) -> None:
    for uav_index, actions in enumerate(actions_by_uav):
        previous_stop = None
        for action in actions:
            if action.uav_index != uav_index:
                raise ValueError("action uav_index does not match its route list")
            if action.start_time_s < -1e-9:
                raise ValueError("action times must be nonnegative")
            if previous_stop is not None and action.start_time_s < previous_stop - 1e-9:
                raise ValueError("actions for one UAV must not overlap")
            previous_stop = action.stop_time_s


def _overlaps(
    reservations: Sequence[dict],
    *,
    start_s: float,
    stop_s: float,
) -> bool:
    return any(
        min(stop_s, item["stop_s"]) > max(start_s, item["start_s"]) + 1e-9
        for item in reservations
    )


def _sector_occupation_stop(
    action: HoldAction,
    *,
    queue_bits: float,
    capacity_bits: float,
    profile: FixedSectorCapacityProfile | None = None,
) -> float:
    if profile is not None:
        return float(
            action.start_time_s + profile.clear_time_s(queue_bits)
        )
    if capacity_bits <= 0:
        return float(action.stop_time_s)
    if queue_bits >= capacity_bits - 1e-9:
        return float(action.stop_time_s)
    fraction = max(0.0, float(queue_bits) / float(capacity_bits))
    return float(action.start_time_s + fraction * action.duration_s)


def _bias_unit(
    action: HoldAction,
    sector_id: int,
    seed: int,
) -> float:
    value = (
        1103515245
        * (int(seed) + 1)
        + 12345
        + 7919 * (action.uav_index + 1)
        + 104729 * (action.action_index + 1)
        + 15485863 * (sector_id + 1)
    ) & 0x7FFFFFFF
    return value / float(0x7FFFFFFF) - 0.5


def _assign_simultaneous_actions(
    *,
    actions: Sequence[HoldAction],
    queues: np.ndarray,
    capacity_fn: SectorCapacityFn,
    capacity_profile_fn: SectorCapacityProfileFn | None,
    sector_ids: Sequence[int],
    reservations: dict[int, list[dict]],
    sector_bias_seed: int | None,
    sector_bias_strength: float,
) -> tuple[list[tuple[HoldAction, int, float, float]], bool]:
    if not actions:
        return [], True
    if len(actions) > len(sector_ids):
        return [], False
    weights = np.full((len(actions), len(sector_ids)), -1.0e30, dtype=float)
    stops = np.full_like(weights, np.nan)
    for row, action in enumerate(actions):
        queue = float(queues[action.uav_index])
        for column, sector_id in enumerate(sector_ids):
            capacity = float(capacity_fn(action, int(sector_id)))
            profile = (
                None
                if capacity_profile_fn is None
                else capacity_profile_fn(action, int(sector_id))
            )
            if capacity < -1e-9:
                raise ValueError("edge capacity must be nonnegative")
            stop = _sector_occupation_stop(
                action,
                queue_bits=queue,
                capacity_bits=capacity,
                profile=profile,
            )
            if _overlaps(
                reservations.get(int(sector_id), ()),
                start_s=action.start_time_s,
                stop_s=stop,
            ):
                continue
            bias = (
                0.0
                if sector_bias_seed is None or sector_bias_strength <= 0
                else capacity
                * sector_bias_strength
                * _bias_unit(action, int(sector_id), sector_bias_seed)
            )
            weights[row, column] = capacity + bias
            stops[row, column] = stop
    row_ind, column_ind = linear_sum_assignment(-weights)
    selected = []
    for row, column in zip(row_ind, column_ind):
        if weights[row, column] < -1.0e29:
            return [], False
        selected.append(
            (
                actions[int(row)],
                int(sector_ids[int(column)]),
                float(capacity_fn(actions[int(row)], int(sector_ids[int(column)]))),
                float(stops[row, column]),
            )
        )
    return selected, True


def schedule_edge_hold_greedy(
    *,
    actions_by_uav: Sequence[Sequence[HoldAction]],
    collection_events: Sequence[Sequence[tuple[float, int, int]]],
    buffer_limit_bits: int,
    capacity_fn: SectorCapacityFn,
    capacity_profile_fn: SectorCapacityProfileFn | None = None,
    sector_ids: Sequence[int],
    sector_bias_seed: int | None = None,
    sector_bias_strength: float = 0.0,
) -> dict:
    """Schedule fixed-sector actions with asynchronous event-driven greedy matching.

    A sector choice is made only when one UAV action starts. An action keeps its
    sector until the action ends or its queue becomes empty. Another UAV may use
    a released sector only from its own later action boundary.
    """
    actions_by_uav = tuple(
        tuple(actions) for actions in actions_by_uav
    )
    collection_events = tuple(
        tuple(sorted(events, key=lambda item: (item[0], item[1])))
        for events in collection_events
    )
    if len(actions_by_uav) != len(collection_events):
        raise ValueError("one collection-event list is required per UAV")
    if buffer_limit_bits <= 0:
        raise ValueError("buffer limit must be positive")
    if not sector_ids:
        raise ValueError("at least one sector is required")
    _validate_actions(actions_by_uav)

    uav_count = len(actions_by_uav)
    queues = np.zeros(uav_count, dtype=float)
    peak_queues = np.zeros(uav_count, dtype=float)
    total_uploaded = np.zeros(uav_count, dtype=float)
    event_index = [0] * uav_count
    action_records: list[dict] = []
    reservations: dict[int, list[dict]] = {
        int(sector_id): [] for sector_id in sector_ids
    }
    all_collection_processed = True
    buffer_feasible = True

    starts: dict[float, list[HoldAction]] = {}
    for actions in actions_by_uav:
        for action in actions:
            starts.setdefault(float(action.start_time_s), []).append(action)
    collection_times = {
        float(time_s)
        for events in collection_events
        for time_s, _task_id, _payload_bits in events
    }
    event_times = sorted(set(starts) | collection_times)

    for time_s in event_times:
        for uav_index, events in enumerate(collection_events):
            while (
                event_index[uav_index] < len(events)
                and events[event_index[uav_index]][0] <= time_s + 1e-9
            ):
                event_time, task_id, payload_bits = events[event_index[uav_index]]
                queues[uav_index] += float(payload_bits)
                peak_queues[uav_index] = max(
                    peak_queues[uav_index], queues[uav_index]
                )
                action_records.append(
                    {
                        "record_type": "collection",
                        "uav_index": int(uav_index),
                        "task_id": int(task_id),
                        "time_s": float(event_time),
                        "queue_bits": float(queues[uav_index]),
                    }
                )
                event_index[uav_index] += 1
        if np.any(queues > buffer_limit_bits + 1e-6):
            buffer_feasible = False

        action_group = sorted(
            starts.get(float(time_s), ()),
            key=lambda action: (action.uav_index, action.action_index),
        )
        active_group = [
            action for action in action_group if queues[action.uav_index] > 1e-9
        ]
        assigned, assigned_ok = _assign_simultaneous_actions(
            actions=active_group,
            queues=queues,
            capacity_fn=capacity_fn,
            capacity_profile_fn=capacity_profile_fn,
            sector_bias_seed=sector_bias_seed,
            sector_bias_strength=sector_bias_strength,
            sector_ids=tuple(int(value) for value in sector_ids),
            reservations=reservations,
        )
        if not assigned_ok:
            return {
                "model": "asynchronous action-aligned edge-hold",
                "status": "NO_ASSIGNMENT",
                "feasible": False,
                "peak_queue_bits": peak_queues.tolist(),
                "final_queue_bits": queues.tolist(),
                "total_uploaded_bits": total_uploaded.tolist(),
                "assignments": action_records,
                "sector_switch_count": [0] * uav_count,
                "connection_count": [0] * uav_count,
                "release_count": [0] * uav_count,
                "exclusive_reservations": False,
                "all_collection_events_processed": all(
                    event_index[index] == len(events)
                    for index, events in enumerate(collection_events)
                ),
            }

        assigned_lookup = {
            (action.uav_index, action.action_index): (
                sector_id,
                capacity,
                stop,
            )
            for action, sector_id, capacity, stop in assigned
        }
        for action in action_group:
            queue_before = float(queues[action.uav_index])
            if queue_before <= 1e-9:
                action_records.append(
                    {
                        "record_type": "action",
                        "uav_index": action.uav_index,
                        "action_index": action.action_index,
                        "start_s": action.start_time_s,
                        "stop_s": action.stop_time_s,
                        "sector_id": None,
                        "capacity_bits": 0.0,
                        "uploaded_bits": 0.0,
                        "queue_before_bits": 0.0,
                        "queue_after_bits": 0.0,
                        "actual_stop_s": action.start_time_s,
                    }
                )
                continue
            sector_id, capacity, occupation_stop = assigned_lookup[
                (action.uav_index, action.action_index)
            ]
            uploaded = min(queue_before, capacity)
            queues[action.uav_index] = max(0.0, queue_before - uploaded)
            total_uploaded[action.uav_index] += uploaded
            reservations[sector_id].append(
                {
                    "uav_index": action.uav_index,
                    "action_index": action.action_index,
                    "start_s": float(action.start_time_s),
                    "stop_s": float(occupation_stop),
                }
            )
            action_records.append(
                {
                    "record_type": "action",
                    "uav_index": action.uav_index,
                    "action_index": action.action_index,
                    "start_s": action.start_time_s,
                    "stop_s": action.stop_time_s,
                    "sector_id": int(sector_id),
                    "capacity_bits": float(capacity),
                    "uploaded_bits": float(uploaded),
                    "queue_before_bits": queue_before,
                    "queue_after_bits": float(queues[action.uav_index]),
                    "actual_stop_s": float(occupation_stop),
                }
            )

    all_collection_processed = all(
        event_index[index] == len(events)
        for index, events in enumerate(collection_events)
    )
    overlap_free = True
    for sector_id, items in reservations.items():
        ordered = sorted(items, key=lambda item: (item["start_s"], item["stop_s"]))
        for previous, current in zip(ordered[:-1], ordered[1:]):
            if current["start_s"] < previous["stop_s"] - 1e-9:
                overlap_free = False

    switch_counts = [0] * uav_count
    connection_counts = [0] * uav_count
    release_counts = [0] * uav_count
    action_assignments = [
        record
        for record in action_records
        if record["record_type"] == "action"
    ]
    for uav_index in range(uav_count):
        previous = None
        for record in action_assignments:
            if record["uav_index"] != uav_index:
                continue
            sector = record["sector_id"]
            if sector is not None:
                if previous is None or previous["queue_after_bits"] <= 1e-9:
                    connection_counts[uav_index] += 1
                elif previous["sector_id"] != sector:
                    switch_counts[uav_index] += 1
            if sector is not None and record["queue_after_bits"] <= 1e-9:
                release_counts[uav_index] += 1
            previous = record

    feasible = bool(
        all_collection_processed
        and buffer_feasible
        and overlap_free
        and np.all(queues <= 1e-6)
    )
    return {
        "model": "asynchronous action-aligned edge-hold",
        "status": "FEASIBLE" if feasible else "INFEASIBLE",
        "feasible": feasible,
        "all_collection_events_processed": all_collection_processed,
        "buffer_limit_respected": buffer_feasible,
        "exclusive_reservations": overlap_free,
        "peak_queue_bits": peak_queues.tolist(),
        "final_queue_bits": queues.tolist(),
        "total_uploaded_bits": total_uploaded.tolist(),
        "sector_switch_count": switch_counts,
        "connection_count": connection_counts,
        "release_count": release_counts,
        "records": action_records,
    }


def schedule_edge_hold_multistart(
    *,
    actions_by_uav: Sequence[Sequence[HoldAction]],
    collection_events: Sequence[Sequence[tuple[float, int, int]]],
    buffer_limit_bits: int,
    capacity_fn: SectorCapacityFn,
    capacity_profile_fn: SectorCapacityProfileFn | None,
    sector_ids: Sequence[int],
    max_trials: int = 8,
) -> dict:
    """Try deterministic sector-order perturbations after the base greedy fails."""
    if max_trials < 1:
        raise ValueError("max_trials must be positive")
    strengths = (0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.20)
    last = None
    for trial in range(max_trials):
        result = schedule_edge_hold_greedy(
            actions_by_uav=actions_by_uav,
            collection_events=collection_events,
            buffer_limit_bits=buffer_limit_bits,
            capacity_fn=capacity_fn,
            capacity_profile_fn=capacity_profile_fn,
            sector_ids=sector_ids,
            sector_bias_seed=None if trial == 0 else 1009 + trial,
            sector_bias_strength=strengths[trial % len(strengths)],
        )
        result["multistart_trial"] = trial
        last = result
        if result.get("feasible"):
            return result
    assert last is not None
    return last


def evaluate_independent_fixed_sector_service(
    *,
    actions_by_uav: Sequence[Sequence[HoldAction]],
    collection_events: Sequence[Sequence[tuple[float, int, int]]],
    buffer_limit_bits: int,
    capacity_fn: SectorCapacityFn,
    sector_ids: Sequence[int],
) -> dict:
    """Propagate Q using the best fixed sector on each action without exclusivity.

    This is a planning-time service diagnostic. It is an upper bound on the
    service available under multi-UAV exclusivity and never replaces the final
    edge-hold schedule.
    """
    actions_by_uav = tuple(tuple(actions) for actions in actions_by_uav)
    collection_events = tuple(
        tuple(sorted(events, key=lambda item: (item[0], item[1])))
        for events in collection_events
    )
    if len(actions_by_uav) != len(collection_events):
        raise ValueError("one collection-event list is required per UAV")
    _validate_actions(actions_by_uav)
    sector_ids = tuple(int(value) for value in sector_ids)
    if not sector_ids:
        raise ValueError("at least one sector is required")

    per_uav = []
    feasible = True
    for uav_index, actions in enumerate(actions_by_uav):
        queue = 0.0
        peak_queue = 0.0
        event_index = 0
        records = []
        for action in actions:
            events = collection_events[uav_index]
            while (
                event_index < len(events)
                and events[event_index][0] <= action.start_time_s + 1e-9
            ):
                event_time, task_id, payload_bits = events[event_index]
                queue += float(payload_bits)
                peak_queue = max(peak_queue, queue)
                if queue > buffer_limit_bits + 1e-6:
                    feasible = False
                records.append(
                    {
                        "record_type": "collection",
                        "task_id": int(task_id),
                        "time_s": float(event_time),
                        "queue_bits": float(queue),
                    }
                )
                event_index += 1
            queue_before = queue
            if queue_before > 1e-9:
                sector_values = [
                    (
                        float(capacity_fn(action, sector_id)),
                        -sector_id,
                        sector_id,
                    )
                    for sector_id in sector_ids
                ]
                capacity, _tie, sector_id = max(sector_values)
                uploaded = min(queue_before, capacity)
                queue -= uploaded
            else:
                capacity = 0.0
                sector_id = None
                uploaded = 0.0
            records.append(
                {
                    "record_type": "action",
                    "action_index": action.action_index,
                    "start_s": action.start_time_s,
                    "stop_s": action.stop_time_s,
                    "sector_id": sector_id,
                    "capacity_bits": float(capacity),
                    "uploaded_bits": float(uploaded),
                    "queue_before_bits": float(queue_before),
                    "queue_after_bits": float(queue),
                }
            )
        events = collection_events[uav_index]
        while event_index < len(events):
            event_time, task_id, payload_bits = events[event_index]
            queue += float(payload_bits)
            peak_queue = max(peak_queue, queue)
            if queue > buffer_limit_bits + 1e-6:
                feasible = False
            records.append(
                {
                    "record_type": "collection",
                    "task_id": int(task_id),
                    "time_s": float(event_time),
                    "queue_bits": float(queue),
                }
            )
            event_index += 1
        if queue > 1e-6:
            feasible = False
        per_uav.append(
            {
                "uav_index": uav_index,
                "feasible": queue <= 1e-6 and peak_queue <= buffer_limit_bits + 1e-6,
                "peak_queue_bits": float(peak_queue),
                "final_queue_bits": float(queue),
                "records": records,
            }
        )
    return {
        "model": "independent best fixed-sector service diagnostic",
        "feasible": bool(feasible),
        "uav_results": per_uav,
    }


def independent_sector_reservations(
    *,
    uav_index: int,
    actions: Sequence[HoldAction],
    collection_events: Sequence[tuple[float, int, int]],
    buffer_limit_bits: int,
    sector_ids: Sequence[int],
    capacity_fn: SectorCapacityFn,
    capacity_profile_fn: SectorCapacityProfileFn,
) -> dict[int, list[tuple[float, float]]]:
    """Build conditional reservations from one UAV's independent edge schedule."""
    previous_stop = None
    for action in actions:
        if action.uav_index != uav_index:
            raise ValueError("action uav_index does not match the reservation route")
        if previous_stop is not None and action.start_time_s < previous_stop - 1e-9:
            raise ValueError("reservation actions must not overlap")
        previous_stop = action.stop_time_s
    sector_ids = tuple(int(value) for value in sector_ids)
    events = tuple(sorted(collection_events, key=lambda item: (item[0], item[1])))
    event_index = 0
    queue = 0.0
    reservations: dict[int, list[tuple[float, float]]] = {
        sector_id: [] for sector_id in sector_ids
    }
    for action in actions:
        while (
            event_index < len(events)
            and events[event_index][0] <= action.start_time_s + 1e-9
        ):
            queue += float(events[event_index][2])
            if queue > buffer_limit_bits + 1e-6:
                raise ValueError("independent reservation schedule violates buffer")
            event_index += 1
        if queue <= 1e-9:
            continue
        profiles = []
        for sector_id in sector_ids:
            profile = capacity_profile_fn(action, sector_id)
            profiles.append((profile.total_bits, -sector_id, sector_id, profile))
        capacity, _tie, sector_id, profile = max(profiles)
        clear_time = profile.clear_time_s(queue)
        if clear_time > 0:
            reservations[sector_id].append(
                (
                    float(action.start_time_s),
                    float(action.start_time_s + clear_time),
                )
            )
        queue -= min(queue, float(capacity))
    if queue > 1e-6:
        raise ValueError("independent reservation schedule does not clear cache")
    return reservations
