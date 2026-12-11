"""Tests for the dual-radio-map route proxy."""

from pathlib import Path

import numpy as np

from v59.proxy import DualRadioMapRouteProxy
from v59.radio import V59RadioMap
from v59.scenario import load_task_scenarios


ROOT = Path(__file__).resolve().parents[1]


def test_dual_map_proxy_is_finite_cached_and_order_sensitive():
    system_path = ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json"
    task_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    system = __import__("json").loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(task_path, system_config_path=system_path)
    tasks = {task.task_id: task for task in scenarios.scenario_for_u(2).tasks}
    radio = V59RadioMap.from_manifest(
        ROOT / "configs/v59/radio_map_manifest.json",
        root=ROOT,
    )
    proxy = DualRadioMapRouteProxy(
        radio,
        coordinates={task_id: (task.x_m, task.y_m) for task_id, task in tasks.items()},
        depot_xy=scenarios.depot_xy_m,
        payload_bits={task_id: task.payload_bits for task_id, task in tasks.items()},
        energy_per_m=system["propulsion"]["e_cruise_J_m"],
        speed_m_s=system["uav"]["cruise_speed_m_s"],
        deadline_s=system["uav"]["deadline_s"],
        buffer_limit_bits=system["data"]["buffer_capacity_bit"],
        stable_outage_threshold=0.5,
        max_expected_outage_s=5.0,
    )
    route = (10, 12, 11, 6, 5, 3)
    first = proxy.explain(route)
    second = proxy.explain(route)
    reordered = proxy.explain((10, 6, 12, 11, 5, 3))
    assert np.isfinite(first.proxy_cost_J)
    assert first == second
    assert first.a2g_capacity_bits > 0
    assert first.payload_bits > 0
    assert first.proxy_cost_J != reordered.proxy_cost_J
