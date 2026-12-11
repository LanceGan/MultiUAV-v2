"""Tests for A* primitive action boundaries used by edge-hold scheduling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from v59.path_planner import (
    RiskAwareGridPlanner,
    _build_actions,
    _truncate_actions,
)
from v59.radio import V59RadioMap


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def planner():
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    return RiskAwareGridPlanner(radio, step_m=10.0, speed_m_s=20.0)


def test_orthogonal_and_diagonal_actions_have_exact_durations():
    points = [
        np.asarray([0.0, 0.0]),
        np.asarray([10.0, 0.0]),
        np.asarray([20.0, 10.0]),
    ]
    actions = _build_actions(
        points,
        speed_m_s=20.0,
        start_time_s=0.0,
        node_ids=[(0, 0), (1, 0), (2, 1)],
    )
    assert len(actions) == 2
    assert actions[0].stop_time_s - actions[0].start_time_s == pytest.approx(0.5)
    assert actions[1].stop_time_s - actions[1].start_time_s == pytest.approx(
        math.sqrt(2.0) / 2.0
    )
    assert actions[1].source_node == (1, 0)
    assert actions[1].target_node == (2, 1)


def test_action_truncation_creates_exact_task_entry_boundary():
    actions = _build_actions(
        [
            np.asarray([0.0, 0.0]),
            np.asarray([10.0, 0.0]),
            np.asarray([20.0, 0.0]),
        ],
        speed_m_s=20.0,
        start_time_s=0.0,
    )
    truncated, entry = _truncate_actions(actions, distance_m=12.0, speed_m_s=20.0)
    assert len(truncated) == 2
    assert truncated[-1].length_m == pytest.approx(2.0)
    assert entry == pytest.approx([12.0, 0.0])
    assert truncated[-1].stop_time_s == pytest.approx(0.6)


def test_non_grid_start_adds_explicit_connector_action(planner):
    leg = planner.plan_leg(
        (2005.0, 1700.0),
        (2020.0, 1700.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.actions
    assert leg.actions[0].length_m == pytest.approx(5.0)
    assert leg.actions[0].source_node is None
    assert leg.length_m == pytest.approx(25.0)
    assert leg.entry_distance_m == pytest.approx(25.0)


def test_plan_leg_action_times_are_continuous(planner):
    leg = planner.plan_leg(
        (2005.0, 1700.0),
        (2030.0, 1720.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    for previous, current in zip(leg.actions[:-1], leg.actions[1:]):
        assert current.start_time_s == pytest.approx(previous.stop_time_s)
        assert current.start_m == pytest.approx(previous.stop_m)
    assert sum(action.length_m for action in leg.actions) == pytest.approx(
        leg.length_m
    )
