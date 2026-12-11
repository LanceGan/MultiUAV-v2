"""Tests for the V5.9 fixed-partition inner evaluator."""

from pathlib import Path

import pytest

from v59.gate4 import INITIAL_ROUTES
from v59.inner_evaluator import evaluate_route_partition
from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evaluator_inputs():
    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    system = __import__("json").loads(system_path.read_text(encoding="utf-8"))
    return radio, scenarios, system


def test_inner_evaluator_accepts_gate4_reference_route_with_edge_hold(
    evaluator_inputs,
):
    radio, scenarios, system = evaluator_inputs
    result = evaluate_route_partition(
        radio,
        scenarios,
        system,
        uav_count=2,
        routes=INITIAL_ROUTES,
        upload_interval_s=0.25,
    )
    assert result["status"] == "FEASIBLE"
    assert result["checks"] == {
        "g2a": True,
        "separation": True,
        "upload": True,
        "deadline": True,
        "battery": True,
    }
    assert result["upload"]["model"] == "asynchronous action-aligned edge-hold"
    assert result["upload"]["exclusive_reservations"] is True
    assert result["service_lp"]["status"] == "NOT_RUN"
    assert result["energy_J"] > 0


def test_inner_evaluator_rejects_invalid_task_coverage(evaluator_inputs):
    radio, scenarios, system = evaluator_inputs
    result = evaluate_route_partition(
        radio,
        scenarios,
        system,
        uav_count=2,
        routes=((1, 2, 3, 4, 5, 6), (6, 7, 8, 9, 10, 11)),
    )
    assert result["status"] == "INVALID_INPUT"


def test_inner_evaluator_repairs_collision_window_by_bounded_detour(
    evaluator_inputs,
):
    radio, scenarios, system = evaluator_inputs
    result = evaluate_route_partition(
        radio,
        scenarios,
        system,
        uav_count=2,
        routes=((4, 2, 7, 9, 10, 12), (11, 6, 5, 3, 1, 8)),
        upload_interval_s=0.5,
    )
    assert result["status"] == "FEASIBLE"
    assert result["collision_repair"]["status"] == "FEASIBLE"
    assert result["checks"]["separation"] is True
    assert result["collision_repair"]["selected"]["delta_length_m"] > 0
