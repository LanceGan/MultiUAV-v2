"""Tests for A2G service-matrix BvN recovery."""

import numpy as np

from v59.bvn import recover_bvn_schedule


def test_bvn_recovers_exclusive_fractional_assignment():
    # Both UAVs use a shared sector for half the interval and separate sectors
    # for the other half.
    fraction = np.asarray(
        [
            [[0.5], [0.5]],
            [[0.5], [0.0]],
        ]
    )
    rates = np.full(fraction.shape, 8_000_000.0)
    uploads = fraction * rates * 1.0
    result = recover_bvn_schedule(
        uploads_bits=uploads,
        rates_bps=rates,
        interval_s=[1.0],
    )
    assert result["max_decomposition_residual"] <= 1e-10
    assert result["schedule"]
    for time_s in np.linspace(0.0, 1.0, 101, endpoint=False):
        active = [
            item
            for item in result["schedule"]
            if item.start_s <= time_s < item.stop_s
        ]
        assert len({item.sector_index for item in active}) == len(active)
        assert len({item.uav_index for item in active}) == len(active)


def test_bvn_rejects_over_capacity():
    rates = np.full((2, 1, 1), 1_000_000.0)
    uploads = np.asarray([[[700_000.0]], [[700_000.0]]])
    try:
        recover_bvn_schedule(
            uploads_bits=uploads,
            rates_bps=rates,
            interval_s=[1.0],
        )
    except ValueError as error:
        assert "capacity" in str(error)
    else:
        raise AssertionError("over-capacity matrix was accepted")


def test_bvn_offsets_later_intervals_on_global_time_axis():
    uploads = np.asarray([[[500_000.0], [500_000.0]]])
    rates = np.asarray([[[1_000_000.0], [1_000_000.0]]])
    result = recover_bvn_schedule(
        uploads_bits=np.repeat(uploads, 2, axis=2),
        rates_bps=np.repeat(rates, 2, axis=2),
        interval_s=[1.0, 2.0],
    )
    assert result["schedule"]
    assert any(item.start_s >= 1.0 for item in result["schedule"])
    assert max(item.stop_s for item in result["schedule"]) <= 3.0 + 1e-9
