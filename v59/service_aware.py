"""Service-aware resource-label A* for fixed-sector V5.9 edge actions."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    x_m: float
    y_m: float


@dataclass(frozen=True)
class ServiceEdge:
    """One movement edge with exact duration and per-sector fixed-edge capacity."""

    edge_id: str
    source: str
    target: str
    energy_J: float
    duration_s: float
    capacity_bits_by_sector: tuple[float, ...]
    theta_peak_increment_s: float = 0.0
    theta_end_increment_s: float = 0.0
    theta_resets: bool = False


@dataclass(frozen=True)
class ServicePathResult:
    status: str
    node_id: str
    edge_ids: tuple[str, ...]
    sector_ids: tuple[int | None, ...]
    energy_J: float
    time_s: float
    theta_end_s: float
    theta_peak_s: float
    initial_cache_bits: float
    final_cache_bits: float
    uploaded_bits: float
    expansions: int
    budget_exhausted: bool


@dataclass(frozen=True)
class _Label:
    node_id: str
    cache_bits: float
    energy_J: float
    time_s: float
    theta_end_s: float
    theta_peak_s: float
    serial: int
    parent: int | None
    edge: ServiceEdge | None
    sector_id: int | None


TransitionGuard = Callable[[_Label, ServiceEdge, float, float], bool]


def _edge_return(
    edges: Mapping[int, _Label],
    key: int,
) -> tuple[tuple[str, ...], tuple[int | None, ...], float, float, float]:
    labels: list[_Label] = []
    cursor = key
    while edges[cursor].parent is not None:
        labels.append(edges[cursor])
        cursor = int(edges[cursor].parent)
    labels.reverse()
    return (
        tuple(label.edge.edge_id for label in labels if label.edge is not None),
        tuple(label.sector_id for label in labels),
        float(sum(label.edge.energy_J for label in labels if label.edge is not None)),
        float(sum(label.edge.duration_s for label in labels if label.edge is not None)),
        max((label.theta_peak_s for label in labels), default=0.0),
    )


def plan_service_aware_path(
    *,
    nodes: Mapping[str, GraphNode],
    edges: Sequence[ServiceEdge],
    start_node: str,
    goal_node: str,
    initial_cache_bits: float = 0.0,
    buffer_limit_bits: float = 4_000_000_000.0,
    min_service_bits: float = 0.0,
    initial_theta_s: float = 0.0,
    theta_limit_s: float = 5.0,
    energy_limit_J: float = float("inf"),
    time_limit_s: float = float("inf"),
    heuristic_J: Callable[[str], float] | None = None,
    transition_guard: TransitionGuard | None = None,
    max_expansions: int = 100_000,
) -> ServicePathResult:
    """Find a minimum-energy path with fixed-sector service and exact Q propagation.

    This first implementation is single-UAV/independent-service mode. It selects
    at most one sector per edge and keeps that sector for the whole edge. Final
    multi-UAV exclusivity is deliberately left to the edge-hold scheduler.
    """
    if start_node not in nodes or goal_node not in nodes:
        raise KeyError("start or goal node is missing")
    if initial_cache_bits < -1e-9 or initial_cache_bits > buffer_limit_bits + 1e-9:
        raise ValueError("initial cache violates the buffer bound")
    if min_service_bits < -1e-9 or min_service_bits > initial_cache_bits + 1e-9:
        raise ValueError("minimum service must be within the current cache")
    if max_expansions < 1:
        raise ValueError("max_expansions must be positive")
    if any(edge.duration_s <= 0 or edge.energy_J < 0 for edge in edges):
        raise ValueError("edge energy must be nonnegative and duration positive")
    if edges and any(len(edge.capacity_bits_by_sector) == 0 for edge in edges):
        raise ValueError("edge sector capacity cannot be empty")

    outgoing: dict[str, list[ServiceEdge]] = {}
    for edge in edges:
        if edge.source not in nodes or edge.target not in nodes:
            raise KeyError("edge endpoint is missing")
        outgoing.setdefault(edge.source, []).append(edge)

    heuristic = heuristic_J or (lambda _node_id: 0.0)
    labels: list[_Label] = []

    def new_label(**kwargs) -> _Label:
        label = _Label(serial=len(labels), **kwargs)
        labels.append(label)
        return label

    root = new_label(
        node_id=start_node,
        cache_bits=float(initial_cache_bits),
        energy_J=0.0,
        time_s=0.0,
        theta_end_s=float(initial_theta_s),
        theta_peak_s=float(initial_theta_s),
        parent=None,
        edge=None,
        sector_id=None,
    )
    frontier: list[tuple[float, float, int]] = [
        (heuristic(start_node), 0.0, root.serial)
    ]
    active_by_node: dict[str, list[int]] = {start_node: [root.serial]}
    best_goal: _Label | None = None
    expansions = 0
    budget_exhausted = False

    while frontier:
        f_value, energy, key = heapq.heappop(frontier)
        current = labels[key]
        if best_goal is not None and f_value >= best_goal.energy_J - 1e-9:
            continue
        if current.energy_J > energy + 1e-9:
            continue
        active = active_by_node.get(current.node_id, ())
        if key not in active:
            continue
        if any(
            other != key
            and labels[other].energy_J <= current.energy_J + 1e-9
            and labels[other].time_s <= current.time_s + 1e-9
            and labels[other].theta_end_s <= current.theta_end_s + 1e-9
            and labels[other].cache_bits <= current.cache_bits + 1e-9
            for other in active
        ):
            continue

        if current.node_id == goal_node:
            uploaded = initial_cache_bits - current.cache_bits
            if uploaded + 1e-9 >= min_service_bits:
                if best_goal is None or (
                    current.energy_J,
                    current.time_s,
                    current.serial,
                ) < (
                    best_goal.energy_J,
                    best_goal.time_s,
                    best_goal.serial,
                ):
                    best_goal = current
            continue

        expansions += 1
        if expansions > max_expansions:
            budget_exhausted = True
            break

        for edge in outgoing.get(current.node_id, ()):
            capacities = edge.capacity_bits_by_sector
            if current.cache_bits > 1e-9:
                sector_id = min(
                    range(len(capacities)),
                    key=lambda index: (-capacities[index], index),
                )
                fixed_capacity = float(capacities[sector_id])
                uploaded = min(current.cache_bits, fixed_capacity)
            else:
                sector_id = None
                uploaded = 0.0
            next_cache = max(0.0, current.cache_bits - uploaded)
            if edge.theta_resets:
                next_theta = 0.0
                next_peak = max(
                    current.theta_peak_s,
                    edge.theta_peak_increment_s,
                )
            else:
                next_theta = current.theta_end_s + edge.theta_end_increment_s
                next_peak = max(
                    current.theta_peak_s,
                    current.theta_end_s + edge.theta_peak_increment_s,
                )
            next_energy = current.energy_J + edge.energy_J
            next_time = current.time_s + edge.duration_s
            if next_peak > theta_limit_s + 1e-9:
                continue
            if next_energy > energy_limit_J + 1e-9:
                continue
            if next_time > time_limit_s + 1e-9:
                continue
            child = new_label(
                node_id=edge.target,
                cache_bits=next_cache,
                energy_J=next_energy,
                time_s=next_time,
                theta_end_s=next_theta,
                theta_peak_s=next_peak,
                parent=current.serial,
                edge=edge,
                sector_id=sector_id,
            )
            if transition_guard is not None and not transition_guard(
                current,
                edge,
                next_theta,
                next_peak,
            ):
                labels.pop()
                continue
            node_active = active_by_node.setdefault(child.node_id, [])
            if any(
                labels[other].energy_J <= child.energy_J + 1e-9
                and labels[other].time_s <= child.time_s + 1e-9
                and labels[other].theta_end_s <= child.theta_end_s + 1e-9
                and labels[other].cache_bits <= child.cache_bits + 1e-9
                for other in node_active
            ):
                labels.pop()
                continue
            active_by_node[child.node_id] = [
                other
                for other in node_active
                if not (
                    child.energy_J <= labels[other].energy_J + 1e-9
                    and child.time_s <= labels[other].time_s + 1e-9
                    and child.theta_end_s <= labels[other].theta_end_s + 1e-9
                    and child.cache_bits <= labels[other].cache_bits + 1e-9
                )
            ]
            active_by_node[child.node_id].append(child.serial)
            heapq.heappush(
                frontier,
                (
                    child.energy_J + float(heuristic(child.node_id)),
                    child.energy_J,
                    child.serial,
                ),
            )

    if best_goal is None:
        return ServicePathResult(
            status="BUDGET_EXHAUSTED" if budget_exhausted else "NO_PATH",
            node_id=goal_node,
            edge_ids=(),
            sector_ids=(),
            energy_J=math.inf,
            time_s=math.inf,
            theta_end_s=math.nan,
            theta_peak_s=math.nan,
            initial_cache_bits=float(initial_cache_bits),
            final_cache_bits=float(initial_cache_bits),
            uploaded_bits=0.0,
            expansions=expansions,
            budget_exhausted=budget_exhausted,
        )

    edge_ids, sector_ids, path_energy, path_time, path_peak = _edge_return(
        labels,
        best_goal.serial,
    )
    return ServicePathResult(
        status="OK",
        node_id=best_goal.node_id,
        edge_ids=edge_ids,
        sector_ids=sector_ids,
        energy_J=path_energy,
        time_s=path_time,
        theta_end_s=best_goal.theta_end_s,
        theta_peak_s=max(best_goal.theta_peak_s, path_peak),
        initial_cache_bits=float(initial_cache_bits),
        final_cache_bits=best_goal.cache_bits,
        uploaded_bits=float(initial_cache_bits - best_goal.cache_bits),
        expansions=expansions,
        budget_exhausted=False,
    )
