"""V5.9 static A2G exclusive-assignment validation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .motion import TimedPolyline
from .radio import V59RadioMap


@dataclass(frozen=True)
class A2GAssignment:
    uav_index: int
    sector_id: int
    rate_bps: float
    uploadable_bits: float
    uploaded_bits: float
    remaining_buffer_bits: float


def event_interval_boundaries(
    trajectories: list[TimedPolyline],
    collection_events: list[list[tuple[float, int, int]]],
    interval_s: float,
) -> np.ndarray:
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    if len(trajectories) != len(collection_events):
        raise ValueError("one collection-event list is required per UAV")
    max_end = max(trajectory.end_time_s for trajectory in trajectories)
    critical = {0.0, max_end}
    for trajectory in trajectories:
        critical.add(trajectory.end_time_s)
    for events in collection_events:
        critical.update(time_s for time_s, _task_id, _payload_bits in events)
    critical.update(np.arange(0.0, max_end + interval_s, interval_s).tolist())
    return np.asarray(
        sorted(value for value in critical if value <= max_end + 1e-9),
        dtype=float,
    )


def assign_exclusive_sectors(
    radio: V59RadioMap,
    *,
    points_m,
    buffer_bits,
    duration_s: float,
) -> tuple[list[A2GAssignment | None], dict]:
    """Assign at most one sector per active UAV for one constant-rate interval."""
    points = np.asarray(points_m, dtype=float)
    buffers = np.asarray(buffer_bits, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_m must have shape [U,2]")
    if buffers.shape != (len(points),):
        raise ValueError("buffer_bits must have shape [U]")
    if np.any(buffers < 0):
        raise ValueError("buffer_bits must be nonnegative")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if len(points) > len(radio.sector_ids):
        raise ValueError("more UAVs than available A2G sectors")

    active_rows = np.flatnonzero(buffers > 0)
    assignments: list[A2GAssignment | None] = [None] * len(points)
    if len(active_rows) == 0:
        return assignments, {
            "active_uavs": [],
            "exclusive": True,
            "total_uploaded_bits": 0.0,
        }

    sector_snr = radio.sector_snr_many(points[active_rows])
    rates = radio.rate_bps(sector_snr)
    active_rates = rates
    transferable = np.minimum(
        active_rates * duration_s,
        buffers[active_rows, None],
    )
    tie_scale = max(float(np.max(transferable)), 1.0)
    sector_tie_break = (
        np.arange(len(radio.sector_ids) - 1, -1, -1, dtype=float)
        * 1e-12
        * tie_scale
    )
    row_ind, col_ind = linear_sum_assignment(
        -(transferable + sector_tie_break[None, :])
    )

    used_sectors: set[int] = set()
    for local_row, sector_index in zip(row_ind, col_ind):
        uav_index = int(active_rows[local_row])
        sector_id = int(radio.sector_ids[int(sector_index)])
        if sector_id in used_sectors:
            raise RuntimeError("exclusive-sector assignment reused a sector")
        used_sectors.add(sector_id)
        uploaded_bits = float(transferable[local_row, sector_index])
        assignments[uav_index] = A2GAssignment(
            uav_index=uav_index,
            sector_id=sector_id,
            rate_bps=float(active_rates[local_row, sector_index]),
            uploadable_bits=float(active_rates[local_row, sector_index] * duration_s),
            uploaded_bits=uploaded_bits,
            remaining_buffer_bits=float(buffers[uav_index] - uploaded_bits),
        )

    return assignments, {
        "active_uavs": [int(value) for value in active_rows],
        "exclusive": len(used_sectors) == len(active_rows),
        "total_uploaded_bits": float(
            sum(item.uploaded_bits for item in assignments if item is not None)
        ),
    }


def _assign_exclusive_rates(
    radio: V59RadioMap,
    *,
    rates: np.ndarray,
    buffers: np.ndarray,
    duration_s: float,
) -> tuple[list[A2GAssignment | None], dict]:
    active_rows = np.flatnonzero(buffers > 0)
    assignments: list[A2GAssignment | None] = [None] * len(buffers)
    if len(active_rows) == 0:
        return assignments, {
            "active_uavs": [],
            "exclusive": True,
            "total_uploaded_bits": 0.0,
        }
    active_rates = rates[active_rows]
    transferable = np.minimum(
        active_rates * duration_s,
        buffers[active_rows, None],
    )
    tie_scale = max(float(np.max(transferable)), 1.0)
    sector_tie_break = (
        np.arange(len(radio.sector_ids) - 1, -1, -1, dtype=float)
        * 1e-12
        * tie_scale
    )
    row_ind, col_ind = linear_sum_assignment(
        -(transferable + sector_tie_break[None, :])
    )
    used_sectors: set[int] = set()
    for local_row, sector_index in zip(row_ind, col_ind):
        uav_index = int(active_rows[local_row])
        sector_id = int(radio.sector_ids[int(sector_index)])
        if sector_id in used_sectors:
            raise RuntimeError("exclusive-sector assignment reused a sector")
        used_sectors.add(sector_id)
        uploaded_bits = float(transferable[local_row, sector_index])
        assignments[uav_index] = A2GAssignment(
            uav_index=uav_index,
            sector_id=sector_id,
            rate_bps=float(active_rates[local_row, sector_index]),
            uploadable_bits=float(active_rates[local_row, sector_index] * duration_s),
            uploaded_bits=uploaded_bits,
            remaining_buffer_bits=float(buffers[uav_index] - uploaded_bits),
        )
    return assignments, {
        "active_uavs": [int(value) for value in active_rows],
        "exclusive": len(used_sectors) == len(active_rows),
        "total_uploaded_bits": float(
            sum(item.uploaded_bits for item in assignments if item is not None)
        ),
    }


def simulate_interval_exclusive_uploads(
    radio: V59RadioMap,
    *,
    trajectories: list[TimedPolyline],
    collection_events: list[list[tuple[float, int, int]]],
    buffer_limit_bits: int,
    interval_s: float = 0.25,
    rate_bound_mode: str = "lower_bound",
) -> dict:
    """Event-aligned finite-interval upload simulation for integration validation."""
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    if len(trajectories) != len(collection_events):
        raise ValueError("one collection-event list is required per UAV")
    if rate_bound_mode not in {"midpoint", "lower_bound"}:
        raise ValueError("rate_bound_mode must be midpoint or lower_bound")

    boundaries = event_interval_boundaries(
        trajectories,
        collection_events,
        interval_s,
    )

    queues = np.zeros(len(trajectories), dtype=float)
    peak_queue = np.zeros(len(trajectories), dtype=float)
    total_uploaded = np.zeros(len(trajectories), dtype=float)
    arrivals = []
    interval_records = []
    event_index = [0] * len(trajectories)
    protocol_violation = False

    for left, right in zip(boundaries[:-1], boundaries[1:]):
        duration = float(right - left)
        for uav_index, events in enumerate(collection_events):
            while (
                event_index[uav_index] < len(events)
                and events[event_index[uav_index]][0] <= left + 1e-9
            ):
                time_s, task_id, payload_bits = events[event_index[uav_index]]
                queues[uav_index] += payload_bits
                arrivals.append(
                    {
                        "uav_index": uav_index,
                        "task_id": int(task_id),
                        "time_s": float(time_s),
                        "queued_after_arrival_bits": float(queues[uav_index]),
                    }
                )
                event_index[uav_index] += 1
            peak_queue[uav_index] = max(peak_queue[uav_index], queues[uav_index])
        if np.any(queues > buffer_limit_bits + 1e-6):
            protocol_violation = True

        active = [
            index
            for index, trajectory in enumerate(trajectories)
            if left < trajectory.end_time_s - 1e-9
        ]
        if not active:
            continue
        active_buffers = queues[active]
        if rate_bound_mode == "midpoint":
            midpoint = 0.5 * (left + right)
            points = [
                trajectories[index].point_at_time(
                    min(midpoint, trajectories[index].end_time_s - 1e-9)
                )
                for index in active
            ]
            assignments, _summary = assign_exclusive_sectors(
                radio,
                points_m=points,
                buffer_bits=active_buffers,
                duration_s=duration,
            )
        else:
            lower_rates = []
            for index in active:
                trajectory = trajectories[index]
                start = trajectory.point_at_time(
                    max(left, trajectory.start_time_s)
                )
                stop = trajectory.point_at_time(
                    min(right, trajectory.end_time_s)
                )
                lower_snr, _upper_snr = radio.sector_snr_bounds_along_segment(
                    start, stop
                )
                lower_rates.append(radio.rate_bps(lower_snr))
            assignments, _summary = _assign_exclusive_rates(
                radio,
                rates=np.asarray(lower_rates),
                buffers=active_buffers,
                duration_s=duration,
            )
        for local_index, assignment in enumerate(assignments):
            if assignment is None:
                continue
            uav_index = active[local_index]
            uploaded = assignment.uploaded_bits
            queues[uav_index] = max(0.0, queues[uav_index] - uploaded)
            total_uploaded[uav_index] += uploaded
            interval_records.append(
                {
                    "start_s": float(left),
                    "stop_s": float(right),
                    "uav_index": uav_index,
                    "sector_id": assignment.sector_id,
                    "rate_bps": assignment.rate_bps,
                    "uploaded_bits": uploaded,
                    "remaining_bits": float(queues[uav_index]),
                }
            )

    completed_events = [
        event_index[index] == len(events)
        for index, events in enumerate(collection_events)
    ]
    sector_switch_counts = []
    for uav_index in range(len(trajectories)):
        sectors = [
            record["sector_id"]
            for record in interval_records
            if record["uav_index"] == uav_index
        ]
        sector_switch_counts.append(
            sum(
                current != previous
                for previous, current in zip(sectors[:-1], sectors[1:])
            )
        )
    return {
        "model": "event-aligned finite-interval upload simulation",
        "interval_s": interval_s,
        "rate_bound_mode": rate_bound_mode,
        "interval_count": int(len(boundaries) - 1),
        "all_collection_events_processed": all(completed_events),
        "buffer_limit_respected": not protocol_violation,
        "peak_queue_bits": peak_queue.tolist(),
        "final_queue_bits": queues.tolist(),
        "total_uploaded_bits": total_uploaded.tolist(),
        "sector_switch_count": sector_switch_counts,
        "arrivals": arrivals,
        "intervals": interval_records,
        "feasible": bool(
            all(completed_events)
            and not protocol_violation
            and np.all(queues <= 1e-6)
        ),
    }
