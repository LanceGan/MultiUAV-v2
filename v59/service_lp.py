"""V5.9 cumulative A2G service LP and Phase-I deficit diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .a2g import event_interval_boundaries
from .bvn import recover_bvn_schedule
from .motion import TimedPolyline
from .radio import V59RadioMap


@dataclass(frozen=True)
class ServiceLPResult:
    status: str
    objective_deficit_bits: float
    uploaded_bits: np.ndarray
    queue_start_bits: np.ndarray
    queue_end_bits: np.ndarray
    buffer_slack_bits: np.ndarray
    final_slack_bits: np.ndarray
    uploads_bits: np.ndarray
    solver_status: int | None
    message: str
    bvn_schedule: tuple = ()
    bvn_max_residual: float | None = None
    bvn_interval_count: int = 0


def solve_cumulative_service_lp(
    *,
    interval_s,
    rates_bps,
    arrivals_at_start_bits,
    final_total_bits,
    buffer_limit_bits: float,
    tolerance_bits: float = 1e-6,
) -> ServiceLPResult:
    """Solve the finite-interval cumulative service Phase-I LP.

    ``rates_bps`` has shape [U,M,N], where each value must be a lower bound
    over the full interval. ``arrivals_at_start_bits`` has shape [U,N].
    """
    interval_s = np.asarray(interval_s, dtype=float)
    rates = np.asarray(rates_bps, dtype=float)
    arrivals = np.asarray(arrivals_at_start_bits, dtype=float)
    final_total = np.asarray(final_total_bits, dtype=float)
    if rates.ndim != 3:
        raise ValueError("rates_bps must have shape [U,M,N]")
    uav_count, sector_count, interval_count = rates.shape
    if arrivals.shape != (uav_count, interval_count):
        raise ValueError("arrivals_at_start_bits shape must match [U,N]")
    if final_total.shape != (uav_count,):
        raise ValueError("final_total_bits must have shape [U]")
    if interval_s.shape != (interval_count,):
        raise ValueError("interval_s must have shape [N]")
    if np.any(interval_s <= 0) or np.any(rates < 0) or np.any(arrivals < 0):
        raise ValueError("intervals, rates and arrivals must be nonnegative")
    if np.any(np.diff(np.cumsum(arrivals, axis=1), axis=1) < -1e-9):
        raise ValueError("arrivals_at_start_bits must be cumulative and nondecreasing")
    if buffer_limit_bits <= 0:
        raise ValueError("buffer_limit_bits must be positive")

    # Variable blocks: x[U,M,N], S[U,N], qslack[U,N], fslack[U].
    x_count = uav_count * sector_count * interval_count
    s_offset = x_count
    q_offset = s_offset + uav_count * interval_count
    f_offset = q_offset + uav_count * interval_count
    variable_count = f_offset + uav_count

    def x_index(u, m, n):
        return (u * sector_count + m) * interval_count + n

    def s_index(u, n):
        return s_offset + u * interval_count + n

    def q_index(u, n):
        return q_offset + u * interval_count + n

    def f_index(u):
        return f_offset + u

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    ub_rhs: list[float] = []
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    eq_rhs: list[float] = []

    def add_ub(terms, rhs):
        row = len(ub_rhs)
        for column, value in terms:
            ub_rows.append(row)
            ub_cols.append(column)
            ub_data.append(float(value))
        ub_rhs.append(float(rhs))

    def add_eq(terms, rhs):
        row = len(eq_rhs)
        for column, value in terms:
            eq_rows.append(row)
            eq_cols.append(column)
            eq_data.append(float(value))
        eq_rhs.append(float(rhs))

    for u in range(uav_count):
        for n in range(interval_count):
            add_ub(
                [
                    (x_index(u, m, n), 1.0 / rates[u, m, n])
                    for m in range(sector_count)
                    if rates[u, m, n] > 0
                ],
                interval_s[n],
            )
    for m in range(sector_count):
        for n in range(interval_count):
            add_ub(
                [
                    (x_index(u, m, n), 1.0 / rates[u, m, n])
                    for u in range(uav_count)
                    if rates[u, m, n] > 0
                ],
                interval_s[n],
            )
    for u in range(uav_count):
        for n in range(interval_count):
            add_ub([(s_index(u, n), 1.0)], arrivals[u, n])
            is_arrival_boundary = n == 0 or (
                arrivals[u, n] > arrivals[u, n - 1] + 1e-9
            )
            if is_arrival_boundary:
                required_cleared = max(0.0, arrivals[u, n] - buffer_limit_bits)
                terms = [(q_index(u, n), -1.0)]
                if n > 0:
                    terms.append((s_index(u, n - 1), -1.0))
                add_ub(terms, -required_cleared)

    for u in range(uav_count):
        for n in range(interval_count):
            terms = [(s_index(u, n), 1.0)]
            if n > 0:
                terms.append((s_index(u, n - 1), -1.0))
            terms.extend(
                (x_index(u, m, n), -1.0)
                for m in range(sector_count)
                if rates[u, m, n] > 0
            )
            add_eq(terms, 0.0)
        add_eq(
            [(s_index(u, interval_count - 1), 1.0), (f_index(u), 1.0)],
            final_total[u],
        )

    c = np.zeros(variable_count, dtype=float)
    c[q_offset : q_offset + uav_count * interval_count] = 1.0
    c[f_offset : f_offset + uav_count] = 1.0
    bounds = [(0.0, None)] * variable_count
    for u in range(uav_count):
        for m in range(sector_count):
            for n in range(interval_count):
                if rates[u, m, n] <= 0:
                    bounds[x_index(u, m, n)] = (0.0, 0.0)

    a_ub = coo_matrix(
        (ub_data, (ub_rows, ub_cols)),
        shape=(len(ub_rhs), variable_count),
    ).tocsr()
    a_eq = coo_matrix(
        (eq_data, (eq_rows, eq_cols)),
        shape=(len(eq_rhs), variable_count),
    ).tocsr()
    solution = linprog(
        c,
        A_ub=a_ub,
        b_ub=np.asarray(ub_rhs),
        A_eq=a_eq,
        b_eq=np.asarray(eq_rhs),
        bounds=bounds,
        method="highs",
    )
    if solution.x is None:
        return ServiceLPResult(
            status="FAILED",
            objective_deficit_bits=math.inf,
            uploaded_bits=np.full(uav_count, np.nan),
            queue_start_bits=np.full((uav_count, interval_count), np.nan),
            queue_end_bits=np.full((uav_count, interval_count), np.nan),
            buffer_slack_bits=np.full((uav_count, interval_count), np.nan),
            final_slack_bits=np.full(uav_count, np.nan),
            uploads_bits=np.full(rates.shape, np.nan),
            solver_status=solution.status,
            message=str(solution.message),
            bvn_schedule=(),
            bvn_max_residual=None,
            bvn_interval_count=0,
        )

    x = np.asarray(
        [
            [
                [
                    solution.x[x_index(u, m, n)]
                    for n in range(interval_count)
                ]
                for m in range(sector_count)
            ]
            for u in range(uav_count)
        ],
        dtype=float,
    )
    s_end = np.asarray(
        [
            [solution.x[s_index(u, n)] for n in range(interval_count)]
            for u in range(uav_count)
        ]
    )
    qslack = np.asarray(
        [
            [solution.x[q_index(u, n)] for n in range(interval_count)]
            for u in range(uav_count)
        ]
    )
    fslack = np.asarray([solution.x[f_index(u)] for u in range(uav_count)])
    queue_end = arrivals - s_end
    queue_start = np.empty_like(queue_end)
    queue_start[:, 0] = arrivals[:, 0]
    queue_start[:, 1:] = arrivals[:, 1:] - s_end[:, :-1]
    deficit = float(np.sum(qslack) + np.sum(fslack))
    status = (
        "FEASIBLE"
        if solution.success and deficit <= tolerance_bits
        else "INFEASIBLE"
        if solution.success
        else "FAILED"
    )
    bvn = (
        recover_bvn_schedule(
            uploads_bits=x,
            rates_bps=rates,
            interval_s=interval_s,
        )
        if status == "FEASIBLE"
        else None
    )
    return ServiceLPResult(
        status=status,
        objective_deficit_bits=deficit,
        uploaded_bits=s_end[:, -1].copy(),
        queue_start_bits=queue_start,
        queue_end_bits=queue_end,
        buffer_slack_bits=qslack,
        final_slack_bits=fslack,
        uploads_bits=x,
        solver_status=solution.status,
        message=str(solution.message),
        bvn_schedule=tuple(bvn["schedule"]) if bvn is not None else (),
        bvn_max_residual=(
            float(bvn["max_decomposition_residual"])
            if bvn is not None
            else None
        ),
        bvn_interval_count=(
            int(bvn["interval_count"]) if bvn is not None else 0
        ),
    )


def solve_service_lp_for_trajectories(
    radio: V59RadioMap,
    *,
    trajectories: list[TimedPolyline],
    collection_events: list[list[tuple[float, int, int]]],
    buffer_limit_bits: float,
    interval_s: float,
) -> ServiceLPResult:
    """Build exact per-cell rate lower bounds and solve the cumulative service LP."""
    boundaries = event_interval_boundaries(
        trajectories,
        collection_events,
        interval_s,
    )
    interval_lengths = np.diff(boundaries)
    interval_count = len(interval_lengths)
    uav_count = len(trajectories)
    sector_count = len(radio.sector_ids)
    rates = np.zeros((uav_count, sector_count, interval_count), dtype=float)
    arrivals = np.zeros((uav_count, interval_count), dtype=float)
    final_total = np.zeros(uav_count, dtype=float)

    for u, trajectory in enumerate(trajectories):
        sorted_events = sorted(collection_events[u])
        event_index = 0
        cumulative = 0.0
        for n, left in enumerate(boundaries[:-1]):
            while (
                event_index < len(sorted_events)
                and sorted_events[event_index][0] <= left + 1e-9
            ):
                cumulative += sorted_events[event_index][2]
                event_index += 1
            arrivals[u, n] = cumulative
            right = boundaries[n + 1]
            if left < trajectory.end_time_s - 1e-9 and right > left:
                start = trajectory.point_at_time(
                    min(max(left, trajectory.start_time_s), trajectory.end_time_s - 1e-9)
                )
                stop = trajectory.point_at_time(
                    min(right, trajectory.end_time_s)
                )
                if np.linalg.norm(stop - start) > 1e-12:
                    lower_snr, _upper_snr = radio.sector_snr_bounds_along_segment(
                        start, stop
                    )
                    rates[u, :, n] = radio.rate_bps(lower_snr)
        final_total[u] = sum(event[2] for event in sorted_events)

    return solve_cumulative_service_lp(
        interval_s=interval_lengths,
        rates_bps=rates,
        arrivals_at_start_bits=arrivals,
        final_total_bits=final_total,
        buffer_limit_bits=buffer_limit_bits,
    )
