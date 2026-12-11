"""Limited exact MILP fallback for asynchronous action-aligned edge-hold."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .edge_hold import HoldAction, SectorCapacityFn


@dataclass(frozen=True)
class EdgeHoldMilpResult:
    status: str
    feasible: bool
    selected_sector_by_action: dict[tuple[int, int], int | None]
    final_queue_bits: tuple[float, ...]
    total_uploaded_bits: tuple[float, ...]
    interval_records: tuple[dict, ...]
    message: str


def schedule_edge_hold_milp(
    *,
    actions_by_uav: Sequence[Sequence[HoldAction]],
    collection_events: Sequence[Sequence[tuple[float, int, int]]],
    buffer_limit_bits: int,
    capacity_fn: SectorCapacityFn,
    sector_ids: Sequence[int],
    max_actions: int = 200,
    max_intervals: int = 500,
    time_limit_s: float = 30.0,
) -> EdgeHoldMilpResult:
    """Solve the fixed-action edge-hold feasibility model with HiGHS MILP.

    Interval capacities use each action's average fixed-sector lower-bound rate.
    This is a conservative finite model suitable for fallback and small-instance
    certification, not a replacement for the full greedy schedule on large runs.
    """
    actions_by_uav = tuple(tuple(actions) for actions in actions_by_uav)
    collection_events = tuple(
        tuple(sorted(events, key=lambda item: (item[0], item[1])))
        for events in collection_events
    )
    if len(actions_by_uav) != len(collection_events):
        raise ValueError("one collection-event list is required per UAV")
    sector_ids = tuple(int(value) for value in sector_ids)
    if not sector_ids:
        raise ValueError("at least one sector is required")
    actions = tuple(action for route in actions_by_uav for action in route)
    if not actions:
        return EdgeHoldMilpResult(
            status="INFEASIBLE",
            feasible=False,
            selected_sector_by_action={},
            final_queue_bits=tuple(0.0 for _ in actions_by_uav),
            total_uploaded_bits=tuple(0.0 for _ in actions_by_uav),
            interval_records=(),
            message="no actions",
        )
    if len(actions) > max_actions:
        return EdgeHoldMilpResult(
            status="SKIPPED_TOO_LARGE",
            feasible=False,
            selected_sector_by_action={},
            final_queue_bits=tuple(math.nan for _ in actions_by_uav),
            total_uploaded_bits=tuple(math.nan for _ in actions_by_uav),
            interval_records=(),
            message="action limit exceeded",
        )

    boundaries = {0.0}
    for action in actions:
        boundaries.add(float(action.start_time_s))
        boundaries.add(float(action.stop_time_s))
    for events in collection_events:
        boundaries.update(float(item[0]) for item in events)
    boundaries = sorted(boundaries)
    intervals = list(zip(boundaries[:-1], boundaries[1:]))
    intervals = [item for item in intervals if item[1] > item[0] + 1e-12]
    if len(intervals) > max_intervals:
        return EdgeHoldMilpResult(
            status="SKIPPED_TOO_LARGE",
            feasible=False,
            selected_sector_by_action={},
            final_queue_bits=tuple(math.nan for _ in actions_by_uav),
            total_uploaded_bits=tuple(math.nan for _ in actions_by_uav),
            interval_records=(),
            message="interval limit exceeded",
        )

    uav_count = len(actions_by_uav)
    sector_count = len(sector_ids)
    action_list = list(actions)
    action_index = {
        (action.uav_index, action.action_index): index
        for index, action in enumerate(action_list)
    }
    n_intervals = len(intervals)

    y_keys = []
    for interval_index, (left, right) in enumerate(intervals):
        midpoint = 0.5 * (left + right)
        for uav_index, route in enumerate(actions_by_uav):
            covering = next(
                (
                    action
                    for action in route
                    if action.start_time_s <= midpoint < action.stop_time_s
                ),
                None,
            )
            if covering is None:
                continue
            for sector_id in sector_ids:
                y_keys.append((uav_index, sector_id, interval_index, covering))
    if not y_keys:
        return EdgeHoldMilpResult(
            status="INFEASIBLE",
            feasible=False,
            selected_sector_by_action={},
            final_queue_bits=tuple(0.0 for _ in actions_by_uav),
            total_uploaded_bits=tuple(0.0 for _ in actions_by_uav),
            interval_records=(),
            message="no active action intervals",
        )

    x_start = 0
    x_count = len(action_list) * sector_count
    y_start = x_start + x_count
    y_count = len(y_keys)
    b_start = y_start + y_count
    b_count = y_count
    s_start = b_start + b_count
    s_count = uav_count * (n_intervals + 1)
    n_variables = s_start + s_count

    def x_index(action_pos: int, sector_pos: int) -> int:
        return x_start + action_pos * sector_count + sector_pos

    def y_index(position: int) -> int:
        return y_start + position

    def b_index(position: int) -> int:
        return b_start + position

    def s_index(uav_index: int, interval_index: int) -> int:
        return s_start + uav_index * (n_intervals + 1) + interval_index

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    def add_constraint(terms, lb, ub):
        row = len(lower)
        for column, value in terms:
            columns.append(column)
            rows.append(row)
            values.append(float(value))
        lower.append(float(lb))
        upper.append(float(ub))

    action_pos = {
        (action.uav_index, action.action_index): index
        for index, action in enumerate(action_list)
    }
    for action in action_list:
        position = action_pos[(action.uav_index, action.action_index)]
        add_constraint(
            [
                (x_index(position, sector_position), 1.0)
                for sector_position in range(sector_count)
            ],
            0.0,
            1.0,
        )

    arrivals = np.zeros((uav_count, n_intervals + 1), dtype=float)
    for uav_index, events in enumerate(collection_events):
        for interval_index, left in enumerate(boundaries):
            arrivals[uav_index, interval_index] = sum(
                payload for time_s, _task_id, payload in events
                if time_s <= left + 1e-9
            )

    y_by_key = {
        (uav_index, sector_id, interval_index): position
        for position, (
            uav_index,
            sector_id,
            interval_index,
            _action,
        ) in enumerate(y_keys)
    }
    interval_y: dict[tuple[int, int], list[int]] = {}
    for position, (uav_index, sector_id, interval_index, action) in enumerate(y_keys):
        action_position = action_pos[(action.uav_index, action.action_index)]
        sector_position = sector_ids.index(sector_id)
        add_constraint(
            [
                (y_index(position), 1.0),
                (x_index(action_position, sector_position), -1.0),
            ],
            -math.inf,
            0.0,
        )
        interval_y.setdefault((uav_index, interval_index), []).append(position)

    for uav_index in range(uav_count):
        for interval_index in range(n_intervals):
            positions = interval_y.get((uav_index, interval_index), [])
            if positions:
                add_constraint(
                    [(y_index(position), 1.0) for position in positions],
                    0.0,
                    1.0,
                )

    for interval_index in range(n_intervals):
        for sector_id in sector_ids:
            positions = [
                position
                for uav_index in range(uav_count)
                if (
                    position := y_by_key.get(
                        (uav_index, sector_id, interval_index)
                    )
                ) is not None
            ]
            if positions:
                add_constraint(
                    [(y_index(position), 1.0) for position in positions],
                    -math.inf,
                    1.0,
                )

    for uav_index in range(uav_count):
        add_constraint([(s_index(uav_index, 0), 1.0)], 0.0, 0.0)
        for interval_index, (left, right) in enumerate(intervals):
            duration = right - left
            next_terms = [(s_index(uav_index, interval_index + 1), 1.0)]
            next_terms.append((s_index(uav_index, interval_index), -1.0))
            positions = interval_y.get((uav_index, interval_index), [])
            covering = next(
                (
                    action
                    for action in actions_by_uav[uav_index]
                    if action.start_time_s <= 0.5 * (left + right) < action.stop_time_s
                ),
                None,
            )
            for position in positions:
                uav, sector_id, interval, action = y_keys[position]
                total_capacity = float(capacity_fn(action, sector_id))
                interval_capacity = (
                    total_capacity * duration / action.duration_s
                )
                add_constraint(
                    [
                        (b_index(position), 1.0),
                        (y_index(position), -interval_capacity),
                    ],
                    -math.inf,
                    0.0,
                )
                next_terms.append((b_index(position), -1.0))
            add_constraint(next_terms, 0.0, 0.0)
            cumulative_arrival = arrivals[uav_index, interval_index]
            add_constraint(
                [
                    (s_index(uav_index, interval_index + 1), 1.0),
                ],
                -math.inf,
                cumulative_arrival,
            )
            add_constraint(
                [
                    (s_index(uav_index, interval_index), 1.0),
                ],
                max(0.0, cumulative_arrival - buffer_limit_bits),
                math.inf,
            )
        final_total = arrivals[uav_index, -1]
        add_constraint(
            [(s_index(uav_index, n_intervals), 1.0)],
            final_total,
            final_total,
        )

    # Q_n <= Qmax * sum(y_n) for each active action interval.
    for uav_index in range(uav_count):
        for interval_index in range(n_intervals):
            positions = interval_y.get((uav_index, interval_index), [])
            if not positions:
                continue
            cumulative_arrival = arrivals[uav_index, interval_index]
            terms = [(s_index(uav_index, interval_index), 1.0)]
            terms.extend(
                (y_index(position), buffer_limit_bits)
                for position in positions
            )
            add_constraint(terms, cumulative_arrival, math.inf)

    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(len(lower), n_variables),
    ).tocsr()
    objective = np.zeros(n_variables, dtype=float)
    integrality = np.zeros(n_variables, dtype=int)
    integrality[x_start:y_start] = 1
    integrality[y_start:b_start] = 1
    variable_lower = np.zeros(n_variables, dtype=float)
    variable_upper = np.full(n_variables, math.inf, dtype=float)
    variable_upper[x_start:y_start] = 1.0
    variable_upper[y_start:b_start] = 1.0
    solution = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(variable_lower, variable_upper),
        constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
        options={"time_limit": float(time_limit_s)},
    )
    if not solution.success or solution.x is None:
        return EdgeHoldMilpResult(
            status="INFEASIBLE" if solution.status == 2 else "UNKNOWN",
            feasible=False,
            selected_sector_by_action={},
            final_queue_bits=tuple(math.nan for _ in actions_by_uav),
            total_uploaded_bits=tuple(math.nan for _ in actions_by_uav),
            interval_records=(),
            message=str(solution.message),
        )

    selected: dict[tuple[int, int], int | None] = {}
    for action in action_list:
        position = action_pos[(action.uav_index, action.action_index)]
        chosen = [
            sector_id
            for sector_position, sector_id in enumerate(sector_ids)
            if solution.x[x_index(position, sector_position)] > 0.5
        ]
        selected[(action.uav_index, action.action_index)] = (
            chosen[0] if chosen else None
        )
    final_upload = tuple(
        float(solution.x[s_index(uav_index, n_intervals)])
        for uav_index in range(uav_count)
    )
    final_arrival = tuple(float(arrivals[index, -1]) for index in range(uav_count))
    records = []
    for uav_index, sector_id, interval_index, action in y_keys:
        position = y_by_key[(uav_index, sector_id, interval_index)]
        upload = float(solution.x[b_index(position)])
        occupied = float(solution.x[y_index(position)])
        if upload > 1e-9 or occupied > 0.5:
            records.append(
                {
                    "uav_index": uav_index,
                    "action_index": action.action_index,
                    "sector_id": sector_id,
                    "start_s": intervals[interval_index][0],
                    "stop_s": intervals[interval_index][1],
                    "occupied": occupied > 0.5,
                    "uploaded_bits": upload,
                }
            )
    return EdgeHoldMilpResult(
        status="FEASIBLE",
        feasible=True,
        selected_sector_by_action=selected,
        final_queue_bits=tuple(
            final_arrival[index] - final_upload[index]
            for index in range(uav_count)
        ),
        total_uploaded_bits=final_upload,
        interval_records=tuple(records),
        message=str(solution.message),
    )
