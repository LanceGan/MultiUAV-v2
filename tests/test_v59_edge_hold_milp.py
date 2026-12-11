"""Tests for the limited exact edge-hold MILP fallback."""

from __future__ import annotations

import pytest

from v59.edge_hold import HoldAction
from v59.edge_hold_milp import schedule_edge_hold_milp


MB = 8_000_000


def _action(uav: int, index: int, start: float, stop: float) -> HoldAction:
    return HoldAction(
        uav_index=uav,
        action_index=index,
        start_m=(0.0, 0.0),
        stop_m=(1.0, 0.0),
        start_time_s=start,
        stop_time_s=stop,
    )


def test_edge_hold_milp_assigns_overlapping_actions_distinct_sectors():
    result = schedule_edge_hold_milp(
        actions_by_uav=(
            (_action(0, 0, 0.0, 1.0),),
            (_action(1, 0, 0.0, 1.0),),
        ),
        collection_events=(((0.0, 1, 2 * MB),), ((0.0, 2, 2 * MB),)),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2 * MB,
        sector_ids=(0, 1),
    )
    assert result.feasible is True
    assert set(result.selected_sector_by_action.values()) == {0, 1}
    assert result.final_queue_bits == pytest.approx((0.0, 0.0))


def test_edge_hold_milp_rejects_two_active_uavs_with_one_sector():
    result = schedule_edge_hold_milp(
        actions_by_uav=(
            (_action(0, 0, 0.0, 1.0),),
            (_action(1, 0, 0.0, 1.0),),
        ),
        collection_events=(((0.0, 1, 1 * MB),), ((0.0, 2, 1 * MB),)),
        buffer_limit_bits=4 * MB,
        capacity_fn=lambda _action, _sector: 2 * MB,
        sector_ids=(0,),
    )
    assert result.feasible is False


def test_edge_hold_milp_recovers_top_u_counterexample():
    long_action = _action(0, 0, 0.0, 2 ** -0.5)
    first_short = _action(1, 0, 0.0, 0.5)
    second_short = _action(1, 1, 0.5, 1.0)

    def capacity(action, sector):
        if action.uav_index == 0:
            return (6.0, 6.0, 5.0)[sector] * MB * action.duration_s
        if action.action_index == 0:
            return (8.0, 0.0, 0.0)[sector] * MB * action.duration_s
        return (0.0, 8.0, 0.0)[sector] * MB * action.duration_s

    result = schedule_edge_hold_milp(
        actions_by_uav=(
            (long_action,),
            (first_short, second_short),
        ),
        collection_events=(
            ((0.0, 1, int(3.5 * MB)),),
            ((0.0, 2, 8 * MB),),
        ),
        buffer_limit_bits=10 * MB,
        capacity_fn=capacity,
        sector_ids=(0, 1, 2),
    )
    assert result.feasible is True
    assert result.selected_sector_by_action[(0, 0)] == 2
    assert result.selected_sector_by_action[(1, 0)] == 0
    assert result.selected_sector_by_action[(1, 1)] == 1
