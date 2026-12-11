"""Tests for finite actual-upload feedback."""

from __future__ import annotations

import numpy as np

from v59.qaware_feedback import (
    FEEDBACK_SAFETY_MARGIN_BITS,
    run_with_upload_feedback,
    update_service_margins,
    upload_deficits,
)
from v59.resource_mcoa import (
    QAwareResourceMCOAConfig,
    QAwareResourceMCOAStarPlanner,
)


MB = 8_000_000


class _SyntheticRadio:
    def __init__(self):
        self.x_m = np.arange(0.0, 21.0, 10.0)
        self.y_m = np.arange(0.0, 21.0, 10.0)
        self.grid_spacing_m = 10.0

    def g2a_outage_many(self, points_m):
        return np.zeros(len(np.atleast_2d(points_m)), dtype=float)


def _qaware_planner(service_margins):
    def service_fn(action):
        midpoint_y = 0.5 * (action.start_m[1] + action.stop_m[1])
        megabytes = 50.0 if abs(midpoint_y - 10.0) < 1e-9 else 54.0
        return megabytes * MB, 0

    return QAwareResourceMCOAStarPlanner(
        _SyntheticRadio(),
        config=QAwareResourceMCOAConfig(
            step_m=10.0,
            speed_m_s=20.0,
            energy_per_m=1.0,
            stable_outage_threshold=0.5,
            max_contiguous_outage_s=5.0,
            max_expansions=100_000,
            buffer_limit_bits=500 * MB,
            upload_interval_s=0.05,
        ),
        service_fn=service_fn,
        service_margin_bits_by_uav=service_margins,
    )


def _inner(*, status: str, queues):
    return {
        "status": status,
        "energy_J": 100.0,
        "upload": {
            "status": "INFEASIBLE" if status != "FEASIBLE" else "FEASIBLE",
            "final_queue_bits": list(queues),
        },
    }


def test_feedback_margin_uses_actual_terminal_deficit_once():
    initial = {0: 5.0}
    deficits = upload_deficits(_inner(status="NOT_FOUND", queues=[10.0, 0.0]))
    updated = update_service_margins(deficits, initial)
    assert updated[0] == 5.0 + 10.0 + FEEDBACK_SAFETY_MARGIN_BITS
    assert 1 not in updated


def test_feedback_retries_same_evaluator_until_feasible():
    calls = []

    def evaluate(margins):
        calls.append(dict(margins))
        if len(calls) == 1:
            return _inner(status="NOT_FOUND", queues=[12.0, 0.0])
        assert margins[0] >= 12.0 + FEEDBACK_SAFETY_MARGIN_BITS
        return _inner(status="FEASIBLE", queues=[0.0, 0.0])

    result = run_with_upload_feedback(evaluate, max_attempts=3)
    assert result["status"] == "FEASIBLE"
    assert len(calls) == 2
    assert result["attempts"][0]["deficits_bits"] == {0: 12.0}


def test_feedback_stops_after_finite_attempts_when_gap_persists():
    calls = []

    def evaluate(margins):
        calls.append(dict(margins))
        return _inner(status="NOT_FOUND", queues=[8.0, 0.0])

    result = run_with_upload_feedback(evaluate, max_attempts=3)
    assert result["status"] == "NOT_FOUND"
    assert len(calls) == 3
    assert result["attempts"][-1]["deficits_bits"] == {0: 8.0}


def test_feedback_does_not_loop_without_an_upload_deficit():
    def evaluate(_margins):
        return _inner(status="NOT_FOUND", queues=[0.0, 0.0])

    result = run_with_upload_feedback(evaluate, max_attempts=3)
    assert result["status"] == "NOT_FOUND"
    assert len(result["attempts"]) == 1


def test_feedback_detects_intermediate_collection_buffer_overflow():
    inner = {
        "status": "NOT_FOUND",
        "upload": {
            "status": "INFEASIBLE",
            "buffer_limit_bits": 500.0,
            "final_queue_bits": [0.0],
            "records": [
                {
                    "record_type": "collection",
                    "uav_index": 0,
                    "queue_bits": 560.0,
                }
            ],
        },
    }
    assert upload_deficits(inner) == {0: 60.0}


def test_feedback_replans_to_different_qaware_path_after_scheduling_deficit():
    calls = []

    def evaluate_with_margins(margins):
        calls.append(dict(margins))
        planner = _qaware_planner(margins)
        target_cache = 350 * MB - margins.get(0, 0.0)
        leg = planner.plan_q_leg(
            (0.0, 10.0),
            (20.0, 10.0),
            target_radius_m=0.0,
            exact_target=True,
            initial_theta_s=0.0,
            initial_cache_bits=450 * MB,
            target_cache_bits=target_cache,
        )
        assert leg.feasible
        if len(calls) == 1:
            # Actual exclusive scheduling loses 20 MB relative to prediction.
            return {
                "status": "NOT_FOUND",
                "energy_J": leg.energy_J,
                "upload": {
                    "status": "INFEASIBLE",
                    "buffer_limit_bits": 500 * MB,
                    "final_queue_bits": [20 * MB],
                    "records": [],
                },
                "checks": {
                    "g2a": True,
                    "separation": True,
                    "upload": False,
                    "deadline": True,
                    "battery": True,
                },
                "_leg_length": leg.length_m,
                "_level": leg.level,
            }
        return {
            "status": "FEASIBLE",
            "energy_J": leg.energy_J,
            "upload": {
                "status": "FEASIBLE",
                "buffer_limit_bits": 500 * MB,
                "final_queue_bits": [0.0],
                "records": [],
            },
            "checks": {
                "g2a": True,
                "separation": True,
                "upload": True,
                "deadline": True,
                "battery": True,
            },
            "_leg_length": leg.length_m,
            "_level": leg.level,
        }

    result = run_with_upload_feedback(
        evaluate_with_margins,
        max_attempts=3,
    )
    assert result["status"] == "FEASIBLE"
    assert len(result["attempts"]) == 2
    assert result["attempts"][0]["deficits_bits"] == {0: 20 * MB}
    assert result["inner"]["_level"] == "LEVEL_2"
    assert result["inner"]["_leg_length"] > 20.0
    assert all(result["inner"]["checks"].values())
