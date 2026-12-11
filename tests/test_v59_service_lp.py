"""Tests for the V5.9 cumulative service LP."""

import numpy as np

from v59.service_lp import solve_cumulative_service_lp


def test_service_lp_handles_two_uav_exclusive_conflict():
    # Two UAVs each demand 4/1 Mbit. Total one-second sector capacity is 5 Mbit.
    rates = np.asarray(
        [
            [[4e6], [1e6]],
            [[4e6], [1e6]],
        ]
    )
    arrivals = np.asarray([[4e6], [1e6]])
    result = solve_cumulative_service_lp(
        interval_s=[1.0],
        rates_bps=rates,
        arrivals_at_start_bits=arrivals,
        final_total_bits=np.asarray([4e6, 1e6]),
        buffer_limit_bits=10e6,
    )
    assert result.status == "FEASIBLE"
    assert result.objective_deficit_bits == 0.0
    assert np.allclose(result.uploaded_bits, [4e6, 1e6])


def test_service_lp_enforces_collection_buffer_before_arrival():
    # 4 Mbit is queued at t=0 and one more arrives at t=1.
    # Uploading 3 Mbit before t=1 keeps the queue at the 5 Mbit cap.
    rates = np.asarray([[[3e6, 2e6]]])
    arrivals = np.asarray([[4e6, 5e6]])
    result = solve_cumulative_service_lp(
        interval_s=[1.0, 1.0],
        rates_bps=rates,
        arrivals_at_start_bits=arrivals,
        final_total_bits=np.asarray([5e6]),
        buffer_limit_bits=5e6,
    )
    assert result.status == "FEASIBLE"
    assert result.queue_start_bits[0, 1] <= 5e6 + 1e-6
    assert result.final_slack_bits[0] <= 1e-6


def test_service_lp_reports_phase_one_deficit():
    rates = np.asarray([[[1e6]], [[1e6]]])
    arrivals = np.asarray([[1e6], [1e6]])
    result = solve_cumulative_service_lp(
        interval_s=[1.0],
        rates_bps=rates,
        arrivals_at_start_bits=arrivals,
        final_total_bits=np.asarray([1e6, 1e6]),
        buffer_limit_bits=10e6,
    )
    assert result.status == "INFEASIBLE"
    assert result.objective_deficit_bits > 0


def test_phase_one_does_not_repeat_buffer_slack_without_new_arrivals():
    rates = np.zeros((1, 1, 3))
    arrivals = np.asarray([[4e6, 4e6, 4e6]])
    result = solve_cumulative_service_lp(
        interval_s=[1.0, 1.0, 1.0],
        rates_bps=rates,
        arrivals_at_start_bits=arrivals,
        final_total_bits=np.asarray([4e6]),
        buffer_limit_bits=3e6,
    )
    assert result.status == "INFEASIBLE"
    assert result.objective_deficit_bits == 5e6
