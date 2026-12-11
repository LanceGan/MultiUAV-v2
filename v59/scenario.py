"""Load and validate the frozen V5.9 task scenarios."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


BITS_PER_MB = 8_000_000


@dataclass(frozen=True)
class Task:
    task_id: int
    x_m: float
    y_m: float
    payload_mb: int

    @property
    def payload_bits(self) -> int:
        return self.payload_mb * BITS_PER_MB


@dataclass(frozen=True)
class TaskScenario:
    uav_count: int
    tasks: tuple[Task, ...]

    @property
    def task_count(self) -> int:
        return len(self.tasks)

    @property
    def total_payload_mb(self) -> int:
        return sum(task.payload_mb for task in self.tasks)

    @property
    def total_payload_bits(self) -> int:
        return sum(task.payload_bits for task in self.tasks)


@dataclass(frozen=True)
class ScenarioData:
    region_x_m: tuple[float, float]
    region_y_m: tuple[float, float]
    depot_xy_m: tuple[float, float]
    return_to_start: bool
    scenarios: tuple[TaskScenario, ...]
    unique_tasks: tuple[Task, ...]

    def scenario_for_u(self, uav_count: int) -> TaskScenario:
        for scenario in self.scenarios:
            if scenario.uav_count == uav_count:
                return scenario
        raise KeyError("no task scenario for U=%d" % uav_count)


def _inside_region(x_m: float, y_m: float, bounds_x, bounds_y) -> bool:
    return bounds_x[0] <= x_m <= bounds_x[1] and bounds_y[0] <= y_m <= bounds_y[1]


def load_task_scenarios(
    path: str | Path,
    *,
    system_config_path: str | Path | None = None,
) -> ScenarioData:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    region = tuple(float(value) for value in payload["region_m"])
    if len(region) != 2:
        raise ValueError("region_m must contain two dimensions")
    if payload.get("payload_unit") != "MB (1 MB=1e6 bytes)":
        raise ValueError("unexpected V5.9 payload unit")

    bounds_x = (0.0, region[0])
    bounds_y = (0.0, region[1])
    depot = tuple(float(value) for value in payload["start_m"])
    end = tuple(float(value) for value in payload["end_m"])
    if depot != end:
        raise ValueError("V5.9 currently requires a closed route")
    if not payload.get("return_to_start", False):
        raise ValueError("V5.9 currently requires return_to_start=true")
    if not _inside_region(depot[0], depot[1], bounds_x, bounds_y):
        raise ValueError("depot lies outside the region")

    scenarios: list[TaskScenario] = []
    previous_ids: list[int] = []
    for raw_scenario in payload["scenarios"]:
        uav_count = int(raw_scenario["U"])
        expected_k = int(raw_scenario["K"])
        tasks = tuple(
            Task(
                task_id=int(item["task_id"]),
                x_m=float(item["x_m"]),
                y_m=float(item["y_m"]),
                payload_mb=int(item["payload_MB"]),
            )
            for item in raw_scenario["tasks"]
        )
        if len(tasks) != expected_k:
            raise ValueError("U=%d declares K=%d but has %d tasks" % (uav_count, expected_k, len(tasks)))
        ids = [task.task_id for task in tasks]
        if ids != list(range(1, expected_k + 1)):
            raise ValueError("U=%d task IDs must be exactly 1..K" % uav_count)
        if previous_ids and ids[: len(previous_ids)] != previous_ids:
            raise ValueError("task scenarios must be strictly nested")
        for task in tasks:
            if not 100 <= task.payload_mb <= 300:
                raise ValueError("task payload must be an integer in [100, 300] MB")
            if not _inside_region(task.x_m, task.y_m, bounds_x, bounds_y):
                raise ValueError("task %d lies outside the region" % task.task_id)
        scenarios.append(TaskScenario(uav_count=uav_count, tasks=tasks))
        previous_ids = ids

    if [scenario.uav_count for scenario in scenarios] != [2, 3, 4]:
        raise ValueError("V5.9 scenarios must be U=2, 3, 4")

    if system_config_path is not None:
        system_config = json.loads(Path(system_config_path).read_text(encoding="utf-8"))
        expected = [
            (int(item["U"]), int(item["K"]))
            for item in system_config["scenario"]["uav_task_counts"]
        ]
        actual = [(scenario.uav_count, scenario.task_count) for scenario in scenarios]
        if actual != expected:
            raise ValueError("task JSON disagrees with the V5.9 system config")

    unique_tasks = tuple(scenarios[-1].tasks)
    return ScenarioData(
        region_x_m=bounds_x,
        region_y_m=bounds_y,
        depot_xy_m=depot,
        return_to_start=True,
        scenarios=tuple(scenarios),
        unique_tasks=unique_tasks,
    )
