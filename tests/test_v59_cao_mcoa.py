"""Tests for the native Cao MCO-A* and EEAP-PSO core."""

from __future__ import annotations

import math

import numpy as np

from v59.cao_mcoa import CaoMCOAConfig, CaoMCOAStarPlanner
from v59.cao_native import CaoEEAPPSOConfig, run_native_cao_eeap_pso
from v59.path_planner import MovementAction


class _SyntheticRadio:
    def __init__(self, outage_fn):
        self.x_m = np.arange(0.0, 41.0, 10.0)
        self.y_m = np.arange(0.0, 41.0, 10.0)
        self._outage_fn = outage_fn

    def g2a_outage_many(self, points_m):
        points = np.asarray(points_m, dtype=float)
        return np.asarray(
            [self._outage_fn(float(x), float(y)) for x, y in points],
            dtype=float,
        )


def _leg(task_id, length):
    return type(
        "SyntheticLeg",
        (),
        {
            "feasible": math.isfinite(length),
            "length_m": float(length),
        },
    )()


def test_mcoa_state_avoids_high_outage_region_and_caches():
    def outage(x, y):
        if 5.0 < x < 35.0 and 15.0 < y < 25.0:
            return 0.9
        return 0.0

    radio = _SyntheticRadio(outage)
    planner = CaoMCOAStarPlanner(
        radio,
        speed_m_s=20.0,
        config=CaoMCOAConfig(
            step_m=10.0,
            outage_threshold=0.5,
            max_contiguous_outage_s=0.5,
            outage_bucket_s=0.1,
        ),
    )
    leg = planner.plan_leg(
        (0.0, 20.0),
        (40.0, 20.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert leg.feasible
    assert leg.length_m > 40.0
    assert leg.outage_duration_s <= 0.5 + 1e-9
    assert any(
        not (5.0 < action.stop_m[0] < 35.0 and 15.0 < action.stop_m[1] < 25.0)
        for action in leg.actions
    )
    cached = planner.plan_leg(
        (0.0, 20.0),
        (40.0, 20.0),
        target_radius_m=0.0,
        exact_target=True,
    )
    assert cached.cache_hit
    assert cached.length_m == leg.length_m


def test_native_eeap_pso_evaluates_all_particles_and_uses_true_matrix_cost():
    points = {
        0: (0.0, 0.0),
        1: (10.0, 0.0),
        2: (10.0, 10.0),
        3: (0.0, 10.0),
        4: (20.0, 0.0),
        5: (20.0, 10.0),
        6: (30.0, 0.0),
        7: (30.0, 10.0),
    }
    matrix = {}
    for source, source_xy in points.items():
        for target, target_xy in points.items():
            if source == target:
                continue
            length = math.dist(source_xy, target_xy)
            matrix[(source, target)] = _leg(
                target,
                length,
            )
    result = run_native_cao_eeap_pso(
        task_ids=tuple(range(1, 7)),
        uav_count=2,
        route_size=3,
        matrix=matrix,
        energy_per_m=1.0,
        seed=3,
        config=CaoEEAPPSOConfig(
            particles=5,
            iterations=3,
            n_opt=2,
            w_max=1.2,
            w_min=0.3,
            alpha_p=0.2,
            c1=0.8,
            c2=2.2,
        ),
    )
    assert len(result.history) == 4
    assert all(
        row["particles_evaluated"] == 5 for row in result.history
    )
    assert result.history[-1]["matrix_evaluations"] >= 5 * 4
    assert result.best_energy_J <= result.history[0]["best_energy_J"] + 1e-9
    assert len(result.best_routes) == 2
    assert all(len(route) == 3 for route in result.best_routes)


def test_mcoa_closed_route_rebases_cached_action_times():
    radio = _SyntheticRadio(lambda x, y: 0.0)
    planner = CaoMCOAStarPlanner(
        radio,
        speed_m_s=20.0,
        config=CaoMCOAConfig(step_m=10.0),
    )
    plan = planner.plan_closed_route(
        depot_xy_m=(0.0, 0.0),
        task_xy_m={1: (20.0, 0.0), 2: (20.0, 20.0)},
        task_ids=(1, 2),
        acceptance_radius_m=10.0,
    )
    actions = plan["actions"]
    assert actions
    assert actions[0].start_time_s == 0.0
    assert all(
        left.stop_time_s <= right.start_time_s + 1e-9
        for left, right in zip(actions[:-1], actions[1:])
    )
