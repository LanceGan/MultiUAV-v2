"""Parallel full-fitness evaluation for V5.9 outer-search experiments."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

from .inner_evaluator import evaluate_route_partition
from .qaware_feedback import run_with_upload_feedback
from .radio import V59RadioMap
from .resource_mcoa import QAwareResourceMCOAConfig, QAwareResourceMCOAStarPlanner
from .scenario import load_task_scenarios


_WORKER_CONTEXT = None


def _init_worker(
    root: str,
    uav_count: int,
    upload_interval_s: float,
    service_lp_interval_s: float,
    planner_mode: str,
    allow_level2: bool,
    level1_max_expansions: int,
    level1_max_labels_per_node: int,
    level2_max_expansions: int,
    level2_max_labels_per_node: int,
    feasible_fallback_weight: float,
) -> None:
    global _WORKER_CONTEXT
    root_path = Path(root)
    system_path = root_path / "configs/v59/MultiUAV_System_Config_V5_9.json"
    system = json.loads(system_path.read_text(encoding="utf-8"))
    scenarios = load_task_scenarios(
        root_path / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json",
        system_config_path=system_path,
    )
    radio = V59RadioMap.from_manifest(
        root_path / "configs/v59/radio_map_manifest.json",
        root=root_path,
    )
    _WORKER_CONTEXT = {
        "radio": radio,
        "scenarios": scenarios,
        "system": system,
        "uav_count": int(uav_count),
        "upload_interval_s": float(upload_interval_s),
        "service_lp_interval_s": float(service_lp_interval_s),
        "planner_mode": planner_mode,
        "allow_level2": bool(allow_level2),
        "level1_max_expansions": int(level1_max_expansions),
        "level1_max_labels_per_node": int(level1_max_labels_per_node),
        "level2_max_expansions": int(level2_max_expansions),
        "level2_max_labels_per_node": int(level2_max_labels_per_node),
        "feasible_fallback_weight": float(feasible_fallback_weight),
    }


def _failure_reason(inner: dict) -> str | None:
    if inner.get("status") == "FEASIBLE":
        return None
    if inner.get("diagnostic"):
        return str(inner["diagnostic"])
    checks = inner.get("checks")
    if isinstance(checks, dict):
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            return "failed_checks:" + ",".join(failed)
    upload = inner.get("upload")
    if isinstance(upload, dict):
        status = upload.get("status")
        if status and status != "FEASIBLE":
            return "upload_" + str(status)
        if upload.get("planning_service_feasible") is False:
            return "planning_service_infeasible"
    repair = inner.get("collision_repair")
    if isinstance(repair, dict):
        status = repair.get("status")
        if status and status not in {"FEASIBLE", "NOT_ATTEMPTED"}:
            return "collision_" + str(status)
    return "status_" + str(inner.get("status", "UNKNOWN"))


def compact_inner_result(inner: dict) -> dict:
    upload = inner.get("upload") or {}
    diagnostics = inner.get("diagnostics") or {}
    route_results = inner.get("route_results") or ()
    separation = inner.get("separation") or ()
    final_queues = upload.get("final_queue_bits") or ()
    planning_final_queues = upload.get("planning_final_queue_bits") or ()
    deficits = [
        float(value)
        for value in (*final_queues, *planning_final_queues)
        if value is not None
    ]
    service_deficit_known = bool(deficits)
    service_deficit_bits = max(deficits) if deficits else None
    qaware_feedback = inner.get("qaware_feedback") or {}
    feedback_attempts = qaware_feedback.get("attempts") or ()
    buffer_limit_bits = upload.get("buffer_limit_bits")
    qaware_legs = [
        leg
        for route in route_results
        for leg in route.get("service_legs", ())
    ]
    qaware_leg_diagnostics = list(
        diagnostics.get("qaware_leg_diagnostics") or ()
    )
    d_req_values = []
    for leg in qaware_legs:
        cache_start = float(leg.get("cache_at_leg_start_bits", 0.0))
        payload = float(leg.get("payload_bits", 0.0))
        if leg.get("task_id") is not None and buffer_limit_bits is not None:
            d_req_values.append(
                max(
                    0.0,
                    cache_start + payload - float(buffer_limit_bits),
                )
            )
        else:
            d_req_values.append(cache_start)
    predicted_service_values = [
        float(leg.get("predicted_service_bits", 0.0))
        for leg in qaware_legs
    ]
    service_margins = [
        predicted - required
        for predicted, required in zip(
            predicted_service_values,
            d_req_values,
        )
    ]
    payload_total = sum(
        float(leg.get("payload_bits", 0.0)) for leg in qaware_legs
    )
    return {
        "status": inner.get("status", "UNKNOWN"),
        "energy_J": inner.get("energy_J"),
        "makespan_s": inner.get("makespan_s"),
        "checks": inner.get("checks"),
        "failure_reason": _failure_reason(inner),
        "service_deficit_bits": service_deficit_bits,
        "service_deficit_known": service_deficit_known,
        "max_contiguous_expected_outage_s": (
            max(
                float(route["g2a"]["max_theta_s"])
                for route in route_results
            )
            if route_results
            else None
        ),
        "minimum_safety_distance_m": (
            min(
                float(item["minimum_distance_m"])
                for item in separation
            )
            if separation
            else None
        ),
        "route_energy_J": [
            float(route["energy_J"]) for route in route_results
        ],
        "route_length_m": [
            float(route["length_m"]) for route in route_results
        ],
        "action_count": sum(
            int(route.get("action_count", 0)) for route in route_results
        ),
        "service_fallback_count": sum(
            int(route.get("service_fallback_count", 0))
            for route in route_results
        ),
        "feedback_retry_count": sum(
            int(route.get("feedback_retry_count", 0))
            for route in route_results
        ),
        "base_astar_calls": int(
            diagnostics.get("planning", {}).get("base_astar_calls", 0)
        ),
        "qaware_astar_attempts": int(
            diagnostics.get("planning", {}).get(
                "qaware_astar_attempts", 0
            )
        ),
        "qaware_astar_successes": int(
            diagnostics.get("planning", {}).get(
                "qaware_astar_successes", 0
            )
        ),
        "route_planning_attempts": int(
            diagnostics.get("planning", {}).get(
                "route_planning_attempts", 0
            )
        ),
        "cao_mcoa_calls": int(
            diagnostics.get("planning", {}).get("cao_mcoa_calls", 0)
        ),
        "cao_mcoa_expansions": int(
            diagnostics.get("planning", {}).get(
                "cao_mcoa_expansions", 0
            )
        ),
        "resource_mcoa_calls": int(
            diagnostics.get("planning", {}).get(
                "resource_mcoa_calls", 0
            )
        ),
        "resource_mcoa_expansions": int(
            diagnostics.get("planning", {}).get(
                "resource_mcoa_expansions", 0
            )
        ),
        "resource_mcoa_labels_created": int(
            diagnostics.get("planning", {}).get(
                "resource_mcoa_labels_created", 0
            )
        ),
        "resource_mcoa_labels_pruned": int(
            diagnostics.get("planning", {}).get(
                "resource_mcoa_labels_pruned", 0
            )
        ),
        "qaware_resource_mcoa_calls": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_calls", 0
            )
        ),
        "qaware_resource_mcoa_expansions": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_expansions", 0
            )
        ),
        "qaware_resource_mcoa_triggers": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_triggers", 0
            )
        ),
        "qaware_resource_mcoa_successes": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_successes", 0
            )
        ),
        "qaware_resource_mcoa_leg_attempts": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_leg_attempts", 0
            )
        ),
        "qaware_resource_mcoa_l1_search_failures": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_l1_search_failures", 0
            )
        ),
        "qaware_resource_mcoa_l2_successes": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_l2_successes", 0
            )
        ),
        "qaware_resource_mcoa_truncated_feasible_legs": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_truncated_feasible_legs", 0
            )
        ),
        "qaware_resource_mcoa_truncated_no_goal_legs": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_truncated_no_goal_legs", 0
            )
        ),
        "qaware_resource_mcoa_heuristic_target_invalid": int(
            diagnostics.get("planning", {}).get(
                "qaware_resource_mcoa_heuristic_target_invalid", 0
            )
        ),
        "qaware_leg_diagnostics": qaware_leg_diagnostics,
        "qaware_planning_failure": (
            diagnostics.get("qaware_planning_failure")
        ),
        "qaware_feedback_attempts": len(feedback_attempts),
        "qaware_feedback_replans": max(0, len(feedback_attempts) - 1),
        "qaware_feedback_final_margins_bits": (
            qaware_feedback.get("final_service_margins_bits") or {}
        ),
        "qaware_feedback_history": list(feedback_attempts),
        "qaware_level1_legs": sum(
            leg.get("level") == "LEVEL_1" for leg in qaware_legs
        ),
        "qaware_level2_legs": sum(
            leg.get("level") == "LEVEL_2" for leg in qaware_legs
        ),
        "qaware_positive_d_req_legs": sum(
            required > 1e-6 for required in d_req_values
        ),
        "qaware_total_d_req_bits": sum(d_req_values),
        "qaware_predicted_service_bits": sum(predicted_service_values),
        "qaware_minimum_service_margin_bits": (
            min(service_margins) if service_margins else None
        ),
        "payload_total_bits": payload_total,
        "buffer_limit_bits": buffer_limit_bits,
        "peak_queue_bits": list(upload.get("peak_queue_bits", ())),
        "final_queue_bits": list(upload.get("final_queue_bits", ())),
        "total_uploaded_bits": list(upload.get("total_uploaded_bits", ())),
        "edge_hold_scheduling_calls": int(
            diagnostics.get("edge_hold_scheduling_calls", 0)
        ),
        "edge_hold_greedy_trials": int(
            diagnostics.get("edge_hold_greedy_trials", 0)
        ),
        "collision_repair_attempts": int(
            diagnostics.get("collision_repair_attempts", 0)
        ),
        "timings_s": dict(diagnostics.get("timings_s") or {}),
        "evaluation_runtime_s": float(inner.get("runtime_s", 0.0)),
    }


def _evaluate_worker(routes: tuple[tuple[int, ...], ...]) -> dict:
    if _WORKER_CONTEXT is None:
        raise RuntimeError("parallel evaluator worker was not initialized")
    radio = _WORKER_CONTEXT["radio"]
    scenarios = _WORKER_CONTEXT["scenarios"]
    system = _WORKER_CONTEXT["system"]
    planner_mode = _WORKER_CONTEXT["planner_mode"]
    if planner_mode == "qaware_resource_mcoa":
        def evaluate_with_margins(service_margins):
            planner = QAwareResourceMCOAStarPlanner(
                radio,
                config=QAwareResourceMCOAConfig(
                    step_m=10.0,
                    speed_m_s=float(system["uav"]["cruise_speed_m_s"]),
                    energy_per_m=float(
                        system["propulsion"]["e_cruise_J_m"]
                    ),
                    stable_outage_threshold=float(
                        system["communication"][
                            "stable_outage_probability_strictly_below"
                        ]
                    ),
                    max_contiguous_outage_s=float(
                        system["communication"][
                            "max_contiguous_expected_outage_s"
                        ]
                    ),
                    max_expansions=int(
                        _WORKER_CONTEXT["level1_max_expansions"]
                    ),
                    max_labels_per_node=int(
                        _WORKER_CONTEXT["level1_max_labels_per_node"]
                    ),
                    level2_max_expansions=int(
                        _WORKER_CONTEXT["level2_max_expansions"]
                    ),
                    level2_max_labels_per_node=int(
                        _WORKER_CONTEXT["level2_max_labels_per_node"]
                    ),
                    feasible_fallback_weight=float(
                        _WORKER_CONTEXT["feasible_fallback_weight"]
                    ),
                    buffer_limit_bits=int(
                        system["data"]["buffer_capacity_bit"]
                    ),
                    upload_interval_s=float(
                        _WORKER_CONTEXT["upload_interval_s"]
                    ),
                ),
                allow_level2=_WORKER_CONTEXT["allow_level2"],
                service_margin_bits_by_uav=service_margins,
            )
            return evaluate_route_partition(
                radio,
                scenarios,
                system,
                uav_count=_WORKER_CONTEXT["uav_count"],
                routes=routes,
                upload_interval_s=_WORKER_CONTEXT["upload_interval_s"],
                service_lp_interval_s=_WORKER_CONTEXT["service_lp_interval_s"],
                planner_mode="qaware_resource_mcoa",
                qaware_resource_mcoa_planner=planner,
            )

        feedback = run_with_upload_feedback(
            evaluate_with_margins,
            max_attempts=3,
        )
        inner = dict(feedback["inner"])
        inner["qaware_feedback"] = {
            "status": feedback["status"],
            "attempts": feedback["attempts"],
            "final_service_margins_bits": feedback[
                "final_service_margins_bits"
            ],
        }
    else:
        inner = evaluate_route_partition(
            radio,
            scenarios,
            system,
            uav_count=_WORKER_CONTEXT["uav_count"],
            routes=routes,
            upload_interval_s=_WORKER_CONTEXT["upload_interval_s"],
            service_lp_interval_s=_WORKER_CONTEXT["service_lp_interval_s"],
            planner_mode=planner_mode,
        )
    return compact_inner_result(inner)


@dataclass
class ParallelJointEvaluator:
    root: Path
    uav_count: int
    upload_interval_s: float = 0.05
    service_lp_interval_s: float = 0.5
    workers: int = 1
    planner_mode: str = "service_aware"
    allow_level2: bool = True
    level1_max_expansions: int = 10_000
    level1_max_labels_per_node: int = 128
    level2_max_expansions: int = 10_000
    level2_max_labels_per_node: int = 128
    feasible_fallback_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValueError("workers must be positive")
        self._executor = None
        if self.workers == 1:
            _init_worker(
                root=str(self.root),
                uav_count=self.uav_count,
                upload_interval_s=self.upload_interval_s,
                service_lp_interval_s=self.service_lp_interval_s,
                planner_mode=self.planner_mode,
                allow_level2=self.allow_level2,
                level1_max_expansions=self.level1_max_expansions,
                level1_max_labels_per_node=self.level1_max_labels_per_node,
                level2_max_expansions=self.level2_max_expansions,
                level2_max_labels_per_node=self.level2_max_labels_per_node,
                feasible_fallback_weight=self.feasible_fallback_weight,
            )
        else:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_init_worker,
                initargs=(
                    str(self.root),
                    self.uav_count,
                    self.upload_interval_s,
                    self.service_lp_interval_s,
                    self.planner_mode,
                    self.allow_level2,
                    self.level1_max_expansions,
                    self.level1_max_labels_per_node,
                    self.level2_max_expansions,
                    self.level2_max_labels_per_node,
                    self.feasible_fallback_weight,
                ),
            )

    def evaluate_many(
        self,
        routes_batch: Iterable[Sequence[Sequence[int]]],
    ) -> list[dict]:
        normalized = [
            tuple(tuple(int(task) for task in route) for route in routes)
            for routes in routes_batch
        ]
        if self.workers == 1:
            return [_evaluate_worker(routes) for routes in normalized]
        assert self._executor is not None
        return list(self._executor.map(_evaluate_worker, normalized))

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
