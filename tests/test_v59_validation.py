"""Tests for the first V5.9 validation gate."""

from pathlib import Path

import numpy as np
import pytest

from v59.radio import V59RadioMap
from v59.micro_validation import (
    Polyline,
    first_circle_entry_distance,
    validate_single_task_closed_route,
)
from v59.a2g import assign_exclusive_sectors
from v59.gate4 import run_gate4_u2
from v59.scenario import BITS_PER_MB, load_task_scenarios
from v59.validation import build_radio_audit


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/v59/radio_map_manifest.json"
TASKS = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
SYSTEM = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"


@pytest.fixture(scope="module")
def radio():
    return V59RadioMap.from_manifest(MANIFEST, root=ROOT)


def test_v59_tasks_are_nested_and_have_frozen_totals():
    scenarios = load_task_scenarios(TASKS, system_config_path=SYSTEM)
    assert [scenario.uav_count for scenario in scenarios.scenarios] == [2, 3, 4]
    assert [
        (scenario.task_count, scenario.total_payload_mb)
        for scenario in scenarios.scenarios
    ] == [(12, 2273), (18, 3408), (24, 4574)]
    assert scenarios.depot_xy_m == (2000.0, 1700.0)
    assert all(task.payload_bits == task.payload_mb * BITS_PER_MB for task in scenarios.unique_tasks)


def test_v59_radio_query_matches_frozen_grid_node(radio):
    row = 317
    col = 403
    x_m = float(radio.x_m[col])
    y_m = float(radio.y_m[row])
    query = radio.query(x_m, y_m)
    assert np.isclose(query.g2a_outage_probability, radio.outage_nodes[row, col])
    assert np.allclose(query.sector_snr_linear, radio.sector_snr_nodes[row, col])
    assert query.best_sector_id == int(np.argmax(radio.sector_snr_nodes[row, col]))
    assert np.isclose(radio.bandwidth_ul_hz, 10e6)


def test_v59_radio_query_uses_bilinear_linear_domains(radio):
    row = 10
    col = 20
    x_m = 0.5 * (radio.x_m[col] + radio.x_m[col + 1])
    y_m = 0.5 * (radio.y_m[row] + radio.y_m[row + 1])
    query = radio.query(x_m, y_m)
    expected_outage = np.mean(
        radio.outage_nodes[row : row + 2, col : col + 2]
    )
    expected_snr = np.mean(
        radio.sector_snr_nodes[row : row + 2, col : col + 2, :],
        axis=(0, 1),
    )
    assert np.isclose(query.g2a_outage_probability, expected_outage)
    assert np.allclose(query.sector_snr_linear, expected_snr)


def test_v59_radio_query_rejects_out_of_bounds(radio):
    with pytest.raises(ValueError, match="outside"):
        radio.query(-0.01, 2000.0)
    with pytest.raises(ValueError, match="outside"):
        radio.query(2000.0, 4000.01)


def test_v59_sector_bounds_contain_dense_segment_samples(radio):
    start = np.asarray([1987.5, 1693.25])
    stop = np.asarray([2034.75, 1747.5])
    lower, upper = radio.sector_snr_bounds_along_segment(start, stop)
    parameters = np.linspace(0.0, 1.0, 257)
    points = start + parameters[:, None] * (stop - start)
    samples = radio.sector_snr_many(points)
    assert np.all(samples.min(axis=0) + 1e-9 >= lower)
    assert np.all(samples.max(axis=0) - 1e-9 <= upper)


def test_v59_validation_covers_depot_and_full_nested_task_pool(radio):
    scenarios = load_task_scenarios(TASKS, system_config_path=SYSTEM)
    system = __import__("json").loads(SYSTEM.read_text(encoding="utf-8"))
    report = build_radio_audit(
        radio,
        scenarios,
        system_config=system,
        manifest_path=MANIFEST,
        task_path=TASKS,
    )
    assert report["point_count"] == 25
    assert report["interface_checks"]["point_count"] is True
    assert all(report["interface_checks"].values())
    assert report["depot"]["point_type"] == "DEPOT"
    assert report["scenario_summaries"]["U2"]["task_count"] == 12
    assert report["scenario_summaries"]["U2"]["g2a_unstable_points"] == ["TASK7"]
    assert report["scenario_summaries"]["U3"]["g2a_unstable_points"] == [
        "TASK7",
        "TASK15",
    ]
    assert report["scenario_summaries"]["U4"]["g2a_unstable_points"] == [
        "TASK7",
        "TASK15",
        "TASK21",
        "TASK24",
    ]
    assert report["scenario_summaries"]["U4"]["total_payload_MB"] == 4574
    task7 = next(row for row in report["rows"] if row["point_type"] == "TASK" and row["point_id"] == 7)
    assert task7["g2a_stable"] is False
    assert task7["point_only_full_upload_exceeds_g2a_dwell_limit"] is True


def test_v59_circle_entry_and_single_task_closed_route(radio):
    task = load_task_scenarios(TASKS, system_config_path=SYSTEM).unique_tasks[3]
    route = Polyline.from_vertices(
        np.asarray([[2000.0, 1700.0], [task.x_m, task.y_m], [2000.0, 1700.0]])
    )
    entry = first_circle_entry_distance(route, [task.x_m, task.y_m], 10.0)
    assert entry is not None
    assert 0 < entry < route.total_length_m / 2
    system = __import__("json").loads(SYSTEM.read_text(encoding="utf-8"))
    result = validate_single_task_closed_route(
        radio,
        depot_xy_m=(2000.0, 1700.0),
        task=task,
        system_config=system,
    )
    assert result["feasible"] is True
    assert result["uploaded_MB"] == pytest.approx(task.payload_mb)
    assert result["remaining_buffer_MB"] == pytest.approx(0.0)
    assert result["g2a"]["max_theta_s"] < 5.0


def test_v59_weak_task_route_accumulates_g2a_risk_but_still_completes(radio):
    scenarios = load_task_scenarios(TASKS, system_config_path=SYSTEM)
    task7 = scenarios.unique_tasks[6]
    system = __import__("json").loads(SYSTEM.read_text(encoding="utf-8"))
    result = validate_single_task_closed_route(
        radio,
        depot_xy_m=scenarios.depot_xy_m,
        task=task7,
        system_config=system,
    )
    assert result["feasible"] is True
    assert 4.0 < result["g2a"]["max_theta_s"] < 5.0
    assert result["g2a"]["weak_intervals"]
    assert result["uploaded_MB"] == pytest.approx(task7.payload_mb)


def test_v59_a2g_assignment_is_exclusive_and_empty_buffer_releases(radio):
    scenarios = load_task_scenarios(TASKS, system_config_path=SYSTEM)
    task5 = scenarios.unique_tasks[4]
    task21 = scenarios.unique_tasks[20]
    query5 = radio.query(task5.x_m, task5.y_m)
    query21 = radio.query(task21.x_m, task21.y_m)
    assert query5.best_sector_id == query21.best_sector_id

    assignments, summary = assign_exclusive_sectors(
        radio,
        points_m=[[task5.x_m, task5.y_m], [task21.x_m, task21.y_m]],
        buffer_bits=[task5.payload_bits, task21.payload_bits],
        duration_s=1.0,
    )
    assert summary["exclusive"] is True
    assert len({item.sector_id for item in assignments if item is not None}) == 2

    empty_assignments, empty_summary = assign_exclusive_sectors(
        radio,
        points_m=[[task5.x_m, task5.y_m], [task21.x_m, task21.y_m]],
        buffer_bits=[0, task21.payload_bits],
        duration_s=1.0,
    )
    assert empty_assignments[0] is None
    assert empty_summary["active_uavs"] == [1]


def test_v59_gate4_produces_one_complete_u2_feasible_bootstrap(radio):
    scenarios = load_task_scenarios(TASKS, system_config_path=SYSTEM)
    system = __import__("json").loads(SYSTEM.read_text(encoding="utf-8"))
    result = run_gate4_u2(radio, scenarios, system)
    assert result["feasible"] is True
    assert result["task_count"] == 12
    assert [len(route["task_ids"]) for route in result["routes"]] == [6, 6]
    assert result["separation"]["minimum_distance_m"] >= 10.0
    assert result["makespan_s"] <= system["uav"]["deadline_s"]
    assert all(
        route["g2a"]["max_theta_s"] <= 5.0 for route in result["routes"]
    )
    assert all(run["feasible"] for run in result["upload_interval_convergence"])
