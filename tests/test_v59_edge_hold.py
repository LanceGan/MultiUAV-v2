"""Tests for asynchronous action-aligned edge-hold scheduling."""

from __future__ import annotations

import numpy as np
import pytest

from v59.edge_hold import (
    FixedSectorCapacityProfile,
    HoldAction,
    evaluate_independent_fixed_sector_service,
    fixed_sector_capacity_bits,
    fixed_sector_capacity_profiles_all,
    independent_sector_reservations,
    schedule_edge_hold_greedy,
    schedule_edge_hold_multistart,
)


MB = 8_000_000


class _FakeRadio:
    sector_ids = (0, 1)

    def sector_snr_bounds_along_segment(self, start, stop):
        midpoint_x = 0.5 * (float(start[0]) + float(stop[0]))
        if midpoint_x < 10.0:
            return np.asarray([4.0 * MB, 0.0]), np.asarray([4.0 * MB, 0.0])
        return np.asarray([0.0, 4.0 * MB]), np.asarray([0.0, 4.0 * MB])

    def rate_bps(self, snr_linear):
        return np.asarray(snr_linear, dtype=float)


def _action(
    uav_index: int,
    action_index: int,
    start_s: float,
    stop_s: float,
    *,
    x0: float = 0.0,
    x1: float = 20.0,
) -> HoldAction:
    return HoldAction(
        uav_index=uav_index,
        action_index=action_index,
        start_m=(x0, 0.0),
        stop_m=(x1, 0.0),
        start_time_s=start_s,
        stop_time_s=stop_s,
    )


def test_eh01_one_action_holds_one_sector_not_pointwise_max():
    action = _action(0, 0, 0.0, 1.0)
    capacity_0 = fixed_sector_capacity_bits(
        _FakeRadio(),
        action,
        sector_id=0,
        integration_interval_s=0.05,
    )
    capacity_1 = fixed_sector_capacity_bits(
        _FakeRadio(),
        action,
        sector_id=1,
        integration_interval_s=0.05,
    )
    assert capacity_0 == pytest.approx(2.0 * MB)
    assert capacity_1 == pytest.approx(2.0 * MB)
    assert max(capacity_0, capacity_1) < 4.0 * MB


def test_all_sector_profiles_match_individual_profiles():
    radio = _FakeRadio()
    action = _action(0, 0, 0.0, 1.0)
    profiles = fixed_sector_capacity_profiles_all(
        radio,
        action,
        integration_interval_s=0.05,
    )
    for sector_id in radio.sector_ids:
        single = fixed_sector_capacity_bits(
            radio,
            action,
            sector_id=sector_id,
            integration_interval_s=0.05,
        )
        assert profiles[sector_id].total_bits == pytest.approx(single)


def test_eh02_overlapping_positive_actions_use_distinct_sectors():
    first = _action(0, 0, 0.0, 1.0)
    second = _action(1, 0, 0.0, 1.0)
    result = schedule_edge_hold_greedy(
        actions_by_uav=((first,), (second,)),
        collection_events=(((0.0, 1, 2 * MB),), ((0.0, 2, 2 * MB),)),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2.0 * MB,
        sector_ids=(0, 1),
    )
    assignments = [
        record for record in result["records"]
        if record["record_type"] == "action"
    ]
    assert result["feasible"] is True
    assert {record["sector_id"] for record in assignments} == {0, 1}


def test_eh03_released_sector_can_be_reused_at_later_action_boundary():
    first = _action(0, 0, 0.0, 1.0)
    second = _action(1, 0, 0.5, 1.5)
    result = schedule_edge_hold_greedy(
        actions_by_uav=((first,), (second,)),
        collection_events=(((0.0, 1, 1 * MB),), ((0.5, 2, 1 * MB),)),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2.0 * MB,
        sector_ids=(0,),
    )
    actions = [
        record for record in result["records"]
        if record["record_type"] == "action"
    ]
    assert result["feasible"] is True
    assert all(record["sector_id"] == 0 for record in actions)
    assert actions[0]["actual_stop_s"] == pytest.approx(0.5)
    assert actions[1]["start_s"] == pytest.approx(0.5)


def test_eh04_active_action_cannot_switch_or_start_new_sector_mid_edge():
    first = _action(0, 0, 0.0, 1.0)
    second = _action(1, 0, 0.0, 1.0)
    result = schedule_edge_hold_greedy(
        actions_by_uav=((first,), (second,)),
        collection_events=(((0.0, 1, 1 * MB),), ((0.0, 2, 1 * MB),)),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2.0 * MB,
        sector_ids=(0,),
    )
    assert result["feasible"] is False
    assert result["status"] == "NO_ASSIGNMENT"


def test_eh05_same_sector_across_actions_does_not_count_as_switch():
    first = _action(0, 0, 0.0, 0.5)
    second = _action(0, 1, 0.5, 1.0)
    result = schedule_edge_hold_greedy(
        actions_by_uav=((first, second),),
        collection_events=(((0.0, 1, 5 * MB),),),
        buffer_limit_bits=10 * MB,
        capacity_fn=lambda _action, sector: 1.0 * MB if sector == 0 else 0.0,
        sector_ids=(0, 1),
    )
    assert result["sector_switch_count"] == [0]
    assert result["connection_count"] == [1]


def test_eh06_zero_queue_has_no_association_and_collection_is_causal():
    first = _action(0, 0, 0.0, 0.5)
    second = _action(0, 1, 0.5, 1.0)
    result = schedule_edge_hold_greedy(
        actions_by_uav=((first, second),),
        collection_events=(((0.5, 1, 2 * MB),),),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2.0 * MB,
        sector_ids=(0,),
    )
    actions = [
        record for record in result["records"]
        if record["record_type"] == "action"
    ]
    assert actions[0]["sector_id"] is None
    assert actions[1]["sector_id"] == 0
    assert result["feasible"] is True


def test_eh09_insufficient_service_fails_without_losing_data():
    action = _action(0, 0, 0.0, 0.5)
    result = schedule_edge_hold_greedy(
        actions_by_uav=((action,),),
        collection_events=(((0.0, 1, 3 * MB),),),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 1.0 * MB,
        sector_ids=(0,),
    )
    assert result["feasible"] is False
    assert result["final_queue_bits"] == [pytest.approx(2 * MB)]


def test_independent_service_diagnostic_propagates_q_across_tasks():
    first = _action(0, 0, 0.0, 0.5)
    second = _action(0, 1, 0.5, 1.0)
    result = evaluate_independent_fixed_sector_service(
        actions_by_uav=((first, second),),
        collection_events=(((0.5, 1, 2 * MB),),),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2.0 * MB,
        sector_ids=(0,),
    )
    assert result["feasible"] is True
    assert result["uav_results"][0]["peak_queue_bits"] == pytest.approx(2 * MB)
    assert result["uav_results"][0]["final_queue_bits"] == pytest.approx(0.0)


def test_fixed_sector_profile_locates_actual_clear_time():
    profile = FixedSectorCapacityProfile(
        durations_s=(0.5, 0.5),
        rates_bps=(4.0 * MB, 0.0),
    )
    assert profile.total_bits == pytest.approx(2.0 * MB)
    assert profile.clear_time_s(3.0 * MB) == pytest.approx(1.0)
    assert profile.clear_time_s(1.0 * MB) == pytest.approx(0.25)


def test_independent_sector_reservations_follow_clear_time():
    action = _action(0, 0, 1.0, 1.5)
    profile = FixedSectorCapacityProfile(
        durations_s=(0.5,),
        rates_bps=(4.0 * MB,),
    )
    reservations = independent_sector_reservations(
        uav_index=0,
        actions=(action,),
        collection_events=((0.0, 1, 1.0 * MB),),
        buffer_limit_bits=2 * MB,
        sector_ids=(0,),
        capacity_fn=lambda _action, _sector: profile.total_bits,
        capacity_profile_fn=lambda _action, _sector: profile,
    )
    assert len(reservations[0]) == 1
    assert reservations[0][0][0] == pytest.approx(1.0)
    assert reservations[0][0][1] == pytest.approx(1.25)
