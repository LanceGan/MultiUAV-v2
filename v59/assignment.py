"""Deterministic V5.9 Algorithm 1 assignment and Split-DP primitives.

This module is deliberately independent of radio maps and trajectory search.
It operates on task IDs and additive route-cost callbacks so the expensive
joint evaluator can be plugged in by the orchestration layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Callable, Iterable, Mapping, Sequence


TaskId = int
Route = tuple[TaskId, ...]
RouteCostFn = Callable[[Route], float]


@dataclass(frozen=True)
class PartitionCandidate:
    """One U-route partition decoded from a task permutation."""

    routes: tuple[Route, ...]
    proxy_cost: float
    cuts: tuple[int, ...]

    @property
    def canonical_key(self) -> tuple[Route, ...]:
        return tuple(sorted(self.routes))


@dataclass(frozen=True)
class GeneticConfig:
    population_size: int
    tournament_size: int
    crossover_probability: float
    mutation_probability: float
    swap_probability_given_mutation: float
    proxy_elites: int
    top_b_split: int
    diversity_shortlist: int
    initial_nn: int
    initial_dual_map: int
    initial_random: int
    initial_shortlist: int

    @classmethod
    def from_dict(cls, payload: Mapping) -> "GeneticConfig":
        algorithm = payload["algorithm_1"]
        initialization = algorithm["initialization"]
        return cls(
            population_size=int(algorithm["population_size"]),
            tournament_size=int(algorithm["tournament_size"]),
            crossover_probability=float(algorithm["OX_probability"]),
            mutation_probability=float(
                algorithm["mutation_probability_per_child"]
            ),
            swap_probability_given_mutation=float(
                algorithm["swap_mutation_probability_given_mutation"]
            ),
            proxy_elites=int(algorithm["proxy_elites"]),
            top_b_split=int(algorithm["top_B_split"]),
            diversity_shortlist=int(algorithm["diversity_shortlist"]),
            initial_nn=int(initialization["geometric_NN"]),
            initial_dual_map=int(initialization["dual_map_greedy"]),
            initial_random=int(initialization["random"]),
            initial_shortlist=int(initialization["greedy_nearest_shortlist"]),
        )


def load_assignment_config(
    path: str | Path = "configs/v59/MultiUAV_Algorithm_Config_V5_9.json",
) -> GeneticConfig:
    return GeneticConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_additive_cost_table(
    permutation: Sequence[TaskId],
    cost_fn: RouteCostFn,
) -> tuple[tuple[float, ...], ...]:
    """Return contiguous closed-route costs indexed by [start, end)."""
    permutation = tuple(permutation)
    size = len(permutation)
    table = [[math.inf] * size for _ in range(size)]
    for start in range(size):
        for stop in range(start + 1, size + 1):
            cost = float(cost_fn(permutation[start:stop]))
            if math.isfinite(cost):
                table[start][stop - 1] = cost
    return tuple(tuple(row) for row in table)


def geometric_closed_route_cost(
    route: Sequence[TaskId],
    *,
    coordinates: Mapping[TaskId, Sequence[float]],
    depot_xy: Sequence[float],
    energy_per_m: float,
) -> float:
    if not route:
        return math.inf
    depot = tuple(float(value) for value in depot_xy)
    points = [depot] + [
        tuple(float(value) for value in coordinates[task_id]) for task_id in route
    ] + [depot]
    distance = sum(
        math.dist(points[index], points[index + 1])
        for index in range(len(points) - 1)
    )
    return distance * float(energy_per_m)


def top_b_split_dp(
    permutation: Sequence[TaskId],
    uav_count: int,
    cost_table: Sequence[Sequence[float]],
    top_b: int,
    *,
    route_size: int | None = None,
) -> tuple[PartitionCandidate, ...]:
    """Exact top-B nonempty consecutive split partitions for one permutation."""
    permutation = tuple(permutation)
    task_count = len(permutation)
    if uav_count < 1 or task_count < uav_count:
        return ()
    if top_b < 1:
        raise ValueError("top_b must be positive")
    if route_size is not None:
        if route_size < 1:
            raise ValueError("route_size must be positive")
        if uav_count * route_size != task_count:
            raise ValueError("uav_count * route_size must equal task count")
    if len(cost_table) != task_count or any(len(row) != task_count for row in cost_table):
        raise ValueError("cost table shape does not match permutation")

    states: dict[tuple[int, int], tuple[tuple[float, tuple[int, ...]], ...]] = {
        (0, 0): ((0.0, (0,)),)
    }
    for route_index in range(1, uav_count + 1):
        for consumed in range(route_index, task_count + 1):
            candidates: list[tuple[float, tuple[int, ...]]] = []
            for previous_end in range(route_index - 1, consumed):
                if route_size is not None and consumed - previous_end != route_size:
                    continue
                previous = states.get((route_index - 1, previous_end), ())
                route_cost = float(cost_table[previous_end][consumed - 1])
                if not previous or not math.isfinite(route_cost):
                    continue
                for prefix_cost, prefix_cuts in previous:
                    candidates.append(
                        (prefix_cost + route_cost, prefix_cuts + (consumed,))
                    )
            candidates.sort(key=lambda item: (item[0], item[1]))
            states[(route_index, consumed)] = tuple(candidates[:top_b])

    results = []
    for cost, cuts in states.get((uav_count, task_count), ()):
        routes = tuple(
            permutation[cuts[index] : cuts[index + 1]]
            for index in range(uav_count)
        )
        if any(not route for route in routes):
            continue
        results.append(
            PartitionCandidate(routes=routes, proxy_cost=float(cost), cuts=cuts)
        )
    return tuple(results)


def canonical_partition_key(routes: Sequence[Sequence[TaskId]]) -> tuple[Route, ...]:
    return tuple(sorted(tuple(route) for route in routes))


def deduplicate_partitions(
    candidates: Iterable[PartitionCandidate],
) -> tuple[PartitionCandidate, ...]:
    best: dict[tuple[Route, ...], PartitionCandidate] = {}
    for candidate in candidates:
        key = candidate.canonical_key
        current = best.get(key)
        if current is None or (
            candidate.proxy_cost,
            candidate.routes,
            candidate.cuts,
        ) < (
            current.proxy_cost,
            current.routes,
            current.cuts,
        ):
            best[key] = candidate
    return tuple(sorted(best.values(), key=lambda item: (item.proxy_cost, item.cuts)))


def directed_route_edge_set(routes: Sequence[Sequence[TaskId]]) -> frozenset[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for route in routes:
        previous = 0
        for task_id in route:
            edges.add((previous, int(task_id)))
            previous = int(task_id)
        edges.add((previous, 0))
    return frozenset(edges)


def route_edge_jaccard(
    first: Sequence[Sequence[TaskId]],
    second: Sequence[Sequence[TaskId]],
) -> float:
    pool = directed_route_edge_set(first) | directed_route_edge_set(second)
    if not pool:
        return 0.0
    intersection = directed_route_edge_set(first) & directed_route_edge_set(second)
    return 1.0 - len(intersection) / len(pool)


def select_diverse_partitions(
    candidates: Iterable[PartitionCandidate],
    *,
    max_count: int,
    shortlist_size: int,
    archive: Sequence[PartitionCandidate] = (),
) -> tuple[PartitionCandidate, ...]:
    if max_count < 1:
        return ()
    unique = list(deduplicate_partitions(candidates))
    if not unique:
        return ()
    shortlist = unique[: max(1, shortlist_size)]
    selected: list[PartitionCandidate] = [shortlist[0]]
    reference = list(archive) + selected
    while len(selected) < min(max_count, len(shortlist)):
        remaining = [
            candidate
            for candidate in shortlist
            if candidate.canonical_key not in {item.canonical_key for item in selected}
        ]
        if not remaining:
            break
        candidate = min(
            remaining,
            key=lambda item: (
                -max(
                    route_edge_jaccard(item.routes, other.routes)
                    for other in reference
                ),
                item.proxy_cost,
                item.cuts,
            ),
        )
        selected.append(candidate)
        reference.append(candidate)
    return tuple(selected)


def ordered_crossover(
    first_parent: Sequence[TaskId],
    second_parent: Sequence[TaskId],
    rng: random.Random,
) -> tuple[TaskId, ...]:
    if len(first_parent) != len(second_parent) or len(first_parent) < 2:
        raise ValueError("parents must have equal length >= 2")
    size = len(first_parent)
    left, right = sorted(rng.sample(range(size), 2))
    child: list[TaskId | None] = [None] * size
    child[left : right + 1] = list(first_parent[left : right + 1])
    used = {task_id for task_id in child if task_id is not None}
    fill = [
        task_id
        for task_id in list(second_parent[right + 1 :]) + list(second_parent[: right + 1])
        if task_id not in used
    ]
    positions = list(range(right + 1, size)) + list(range(0, right + 1))
    for position, task_id in zip(positions, fill):
        child[position] = task_id
    if any(task_id is None for task_id in child) or len(set(child)) != size:
        raise RuntimeError("ordered crossover produced an invalid permutation")
    return tuple(int(task_id) for task_id in child)


def mutate_permutation(
    permutation: Sequence[TaskId],
    *,
    rng: random.Random,
    probability: float,
    swap_probability: float,
) -> tuple[TaskId, ...]:
    result = list(permutation)
    if rng.random() >= probability:
        return tuple(result)
    left, right = sorted(rng.sample(range(len(result)), 2))
    if rng.random() < swap_probability:
        result[left], result[right] = result[right], result[left]
    else:
        result[left : right + 1] = reversed(result[left : right + 1])
    return tuple(result)


def tournament_select(
    scored_population: Sequence[tuple[tuple[TaskId, ...], float]],
    *,
    tournament_size: int,
    rng: random.Random,
) -> tuple[TaskId, ...]:
    if not scored_population:
        raise ValueError("population is empty")
    competitors = rng.sample(
        list(scored_population),
        k=min(tournament_size, len(scored_population)),
    )
    return min(competitors, key=lambda item: (item[1], item[0]))[0]


def next_generation(
    scored_population: Sequence[tuple[tuple[TaskId, ...], float]],
    *,
    config: GeneticConfig,
    rng: random.Random,
) -> tuple[tuple[TaskId, ...], ...]:
    if not scored_population:
        raise ValueError("population is empty")
    elites = sorted(scored_population, key=lambda item: (item[1], item[0]))
    population = [tasks for tasks, _cost in elites[: config.proxy_elites]]
    seen = set(population)
    attempts = 0
    while len(population) < config.population_size:
        attempts += 1
        if attempts > config.population_size * 100:
            raise RuntimeError("could not fill next generation")
        parent_a = tournament_select(
            scored_population, tournament_size=config.tournament_size, rng=rng
        )
        parent_b = tournament_select(
            scored_population, tournament_size=config.tournament_size, rng=rng
        )
        child = (
            ordered_crossover(parent_a, parent_b, rng)
            if rng.random() < config.crossover_probability
            else parent_a
        )
        child = mutate_permutation(
            child,
            rng=rng,
            probability=config.mutation_probability,
            swap_probability=config.swap_probability_given_mutation,
        )
        if child not in seen:
            seen.add(child)
            population.append(child)
    return tuple(population)


def _nearest_neighbor_route(
    task_ids: Sequence[TaskId],
    *,
    coordinates: Mapping[TaskId, Sequence[float]],
    depot_xy: Sequence[float],
    first_task: TaskId | None = None,
    shortlist: int = 1,
    rng: random.Random | None = None,
) -> Route:
    remaining = set(task_ids)
    current = tuple(float(value) for value in depot_xy)
    route: list[TaskId] = []
    if first_task is not None and first_task in remaining:
        route.append(first_task)
        remaining.remove(first_task)
        current = tuple(float(value) for value in coordinates[first_task])
    while remaining:
        ranked = sorted(
            remaining,
            key=lambda task_id: (
                math.dist(current, coordinates[task_id]),
                int(task_id),
            ),
        )
        choices = ranked[: min(max(shortlist, 1), len(ranked))]
        chosen = rng.choice(choices) if rng is not None and len(choices) > 1 else choices[0]
        route.append(chosen)
        remaining.remove(chosen)
        current = tuple(float(value) for value in coordinates[chosen])
    return tuple(route)


def initialize_population(
    task_ids: Sequence[TaskId],
    *,
    coordinates: Mapping[TaskId, Sequence[float]],
    depot_xy: Sequence[float],
    config: GeneticConfig,
    seed: int,
    dual_map_proxy: RouteCostFn | None = None,
) -> tuple[tuple[TaskId, ...], ...]:
    task_ids = tuple(int(task_id) for task_id in task_ids)
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("task IDs must be unique")
    rng = random.Random(int(seed))
    candidates: list[Route] = []

    by_depot_distance = sorted(
        task_ids,
        key=lambda task_id: (math.dist(depot_xy, coordinates[task_id]), task_id),
    )
    for index in range(config.initial_nn):
        candidates.append(
            _nearest_neighbor_route(
                task_ids,
                coordinates=coordinates,
                depot_xy=depot_xy,
                first_task=by_depot_distance[index % len(by_depot_distance)],
            )
        )

    proxy = dual_map_proxy or (
        lambda route: geometric_closed_route_cost(
            route,
            coordinates=coordinates,
            depot_xy=depot_xy,
            energy_per_m=1.0,
        )
    )
    for index in range(config.initial_dual_map):
        remaining = set(task_ids)
        current = tuple(float(value) for value in depot_xy)
        route: list[TaskId] = []
        while remaining:
            shortlist = sorted(
                remaining,
                key=lambda task_id: (
                    math.dist(current, coordinates[task_id]),
                    task_id,
                ),
            )[:4]
            chosen = min(
                shortlist,
                key=lambda task_id: (
                    float(proxy(tuple(route + [task_id]))),
                    task_id,
                ),
            )
            route.append(chosen)
            remaining.remove(chosen)
            current = tuple(float(value) for value in coordinates[chosen])
        candidates.append(tuple(route))

    for _ in range(config.initial_random):
        permutation = list(task_ids)
        rng.shuffle(permutation)
        candidates.append(tuple(permutation))

    for _ in range(config.initial_shortlist):
        candidates.append(
            _nearest_neighbor_route(
                task_ids,
                coordinates=coordinates,
                depot_xy=depot_xy,
                shortlist=4,
                rng=rng,
            )
        )

    population: list[Route] = []
    seen: set[Route] = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            population.append(candidate)
        if len(population) == config.population_size:
            break
    while len(population) < config.population_size:
        permutation = list(task_ids)
        rng.shuffle(permutation)
        candidate = tuple(permutation)
        if candidate not in seen:
            seen.add(candidate)
            population.append(candidate)
    return tuple(population)
