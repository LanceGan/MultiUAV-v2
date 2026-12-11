"""Budget-matched EEAP-PSO baseline adapted from Cao et al.

The source paper uses one cargo UAV with several trips and a precomputed
MCO-A* distance/trajectory matrix. In V5.9 the same scheduler is adapted to
the frozen multi-UAV inspection protocol:

- one decoded route per UAV;
- the current exact-six-task protocol can be enforced;
- the dual-radio-map route surrogate is the cheap decision-layer cost;
- candidate trajectories and feasibility are always checked by the unchanged
  V5.9 joint evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Callable, Mapping, Sequence

from .assignment import (
    PartitionCandidate,
    canonical_partition_key,
    geometric_closed_route_cost,
    ordered_crossover,
)
from .equal_block import decode_equal_blocks


@dataclass(frozen=True)
class EEAPPSOConfig:
    particles: int = 50
    iterations: int = 100
    n_opt: int = 20
    w_max: float = 1.2
    w_min: float = 0.3
    alpha_p: float = 0.2
    c1: float = 0.8
    c2: float = 2.2
    initial_full_candidates: int = 4
    ordinary_full_candidates: int = 2
    local_full_candidates: int = 4
    local_max_rounds: int = 6

    def validate(self) -> None:
        if self.particles < 2:
            raise ValueError("at least two particles are required")
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        if self.n_opt < 1:
            raise ValueError("n_opt must be positive")
        if self.w_min < 0 or self.w_max < self.w_min:
            raise ValueError("invalid inertia-weight bounds")
        if self.c1 < 0 or self.c2 < 0:
            raise ValueError("learning factors must be nonnegative")
        for value in (
            self.initial_full_candidates,
            self.ordinary_full_candidates,
            self.local_full_candidates,
            self.local_max_rounds,
        ):
            if value < 1:
                raise ValueError("candidate and round limits must be positive")


@dataclass(frozen=True)
class CaoPSOResult:
    best_routes: tuple[tuple[int, ...], ...] | None
    best_inner: dict | None
    evaluated: tuple[dict, ...]
    history: tuple[dict, ...]
    inner_calls: int
    termination_reason: str
    wall_time_s: float
    final_particle_count: int


def _decode_with_dp(
    permutation: Sequence[int],
    *,
    uav_count: int,
    route_size: int | None,
    route_proxy_cost: Callable[[Sequence[int]], float],
) -> PartitionCandidate:
    """Decode one sequence by exact DP into exactly ``uav_count`` routes.

    This is the V5.9 multi-UAV adaptation of Cao Eq. (60)-(61). With
    ``route_size`` supplied, the current equal-six protocol is enforced.
    """
    permutation = tuple(int(task_id) for task_id in permutation)
    n = len(permutation)
    if uav_count < 1 or n < uav_count:
        raise ValueError("permutation is too short for the requested routes")
    if route_size is not None:
        if n != uav_count * route_size:
            raise ValueError("equal-route DP has an inconsistent task count")
        return PartitionCandidate(
            routes=decode_equal_blocks(permutation, uav_count),
            proxy_cost=float(
                sum(
                    route_proxy_cost(route)
                    for route in decode_equal_blocks(permutation, uav_count)
                )
            ),
            cuts=tuple(
                route_size * (index + 1) for index in range(uav_count)
            ),
        )

    # states[(used, consumed)] = (cost, cuts)
    states: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {
        (0, 0): (0.0, ())
    }
    for used in range(1, uav_count + 1):
        min_remaining = uav_count - used
        for consumed in range(used, n - min_remaining + 1):
            best = None
            for split in range(used - 1, consumed):
                previous = states.get((used - 1, split))
                if previous is None:
                    continue
                route = permutation[split:consumed]
                if not route:
                    continue
                raw_cost = float(route_proxy_cost(route))
                if not math.isfinite(raw_cost):
                    continue
                value = previous[0] + raw_cost
                candidate = (value, previous[1] + (consumed,))
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                states[(used, consumed)] = best
    final = states.get((uav_count, n))
    if final is None:
        return PartitionCandidate(
            routes=(),
            proxy_cost=math.inf,
            cuts=(),
        )
    cuts = final[1]
    routes = tuple(
        permutation[cuts[index - 1] if index else 0 : cuts[index]]
        for index in range(uav_count)
    )
    return PartitionCandidate(
        routes=routes,
        proxy_cost=float(final[0]),
        cuts=cuts,
    )


def _nearest_neighbor_permutation(
    task_ids: Sequence[int],
    *,
    coordinates: Mapping[int, Sequence[float]],
    depot_xy: Sequence[float],
) -> tuple[int, ...]:
    remaining = set(int(task_id) for task_id in task_ids)
    current = tuple(float(value) for value in depot_xy)
    route = []
    while remaining:
        task_id = min(
            remaining,
            key=lambda value: (
                math.dist(current, coordinates[value]),
                value,
            ),
        )
        route.append(int(task_id))
        remaining.remove(task_id)
        current = tuple(float(value) for value in coordinates[task_id])
    return tuple(route)


def _initial_population(
    task_ids: Sequence[int],
    *,
    coordinates: Mapping[int, Sequence[float]],
    depot_xy: Sequence[float],
    particles: int,
    rng: random.Random,
) -> tuple[tuple[int, ...], ...]:
    first = _nearest_neighbor_permutation(
        task_ids,
        coordinates=coordinates,
        depot_xy=depot_xy,
    )
    seen = {first}
    population = [first]
    basis = list(int(task_id) for task_id in task_ids)
    while len(population) < particles:
        candidate = list(basis)
        rng.shuffle(candidate)
        candidate_tuple = tuple(candidate)
        if candidate_tuple in seen:
            continue
        seen.add(candidate_tuple)
        population.append(candidate_tuple)
    return tuple(population)


def _second_parent(
    *,
    current: tuple[int, ...],
    personal_best: tuple[int, ...],
    global_best: tuple[int, ...],
    inertia: float,
    c1: float,
    c2: float,
    rng: random.Random,
) -> tuple[int, ...]:
    total = inertia + c1 + c2
    if total <= 0:
        return personal_best
    draw = rng.random() * total
    if draw <= inertia:
        return tuple(reversed(current))
    if draw <= inertia + c1:
        return personal_best
    return global_best


def run_cao_eeap_pso(
    *,
    task_ids: Sequence[int],
    coordinates: Mapping[int, Sequence[float]],
    depot_xy: Sequence[float],
    uav_count: int,
    energy_per_m: float,
    seed: int,
    route_proxy_cost: Callable[[Sequence[int]], float],
    evaluate_partition: Callable[[PartitionCandidate], dict],
    config: EEAPPSOConfig,
    max_inner_calls: int,
    route_size: int | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> CaoPSOResult:
    """Run budget-matched Cao EEAP-PSO and retain every real evaluation."""
    config.validate()
    if max_inner_calls < 1:
        raise ValueError("max_inner_calls must be positive")
    started_at = time.perf_counter()
    task_ids = tuple(int(task_id) for task_id in task_ids)
    rng = random.Random(int(seed))
    population = list(_initial_population(
        task_ids,
        coordinates=coordinates,
        depot_xy=depot_xy,
        particles=config.particles,
        rng=rng,
    ))
    partitions = [
        _decode_with_dp(
            permutation,
            uav_count=uav_count,
            route_size=route_size,
            route_proxy_cost=route_proxy_cost,
        )
        for permutation in population
    ]
    pbest_sequences = list(population)
    pbest_costs = [candidate.proxy_cost for candidate in partitions]
    gbest_proxy_index = min(
        range(len(partitions)),
        key=lambda index: (partitions[index].proxy_cost, population[index]),
    )
    gbest_proxy_sequence = population[gbest_proxy_index]
    gbest_proxy_cost = partitions[gbest_proxy_index].proxy_cost

    evaluated: list[dict] = []
    history: list[dict] = []
    cache: dict[tuple[tuple[int, ...], ...], dict] = {}
    inner_calls = 0
    best_partition = None
    best_inner = None
    termination_reason = "iteration_budget_exhausted"

    def update_best(candidate: PartitionCandidate, inner: dict) -> bool:
        nonlocal best_partition, best_inner
        if inner.get("status") != "FEASIBLE":
            return False
        energy = float(inner["energy_J"])
        if best_inner is None or energy < float(best_inner["energy_J"]) - 1e-9:
            best_partition = candidate
            best_inner = inner
            return True
        return False

    def evaluate_candidate(
        candidate: PartitionCandidate,
        *,
        iteration: int,
        source: str,
        candidate_rank: int | None,
    ) -> tuple[dict, bool]:
        nonlocal inner_calls
        key = candidate.canonical_key
        cache_hit = key in cache
        if cache_hit:
            inner = cache[key]
            runtime_s = 0.0
        else:
            if inner_calls >= max_inner_calls:
                raise RuntimeError("inner-call budget exhausted before evaluation")
            inner_calls += 1
            candidate_started = time.perf_counter()
            inner = evaluate_partition(candidate)
            runtime_s = time.perf_counter() - candidate_started
            cache[key] = inner
        record = {
            "iteration": iteration,
            "candidate_ordinal": len(evaluated) + 1,
            "source": source,
            "candidate_rank": candidate_rank,
            "routes": candidate.routes,
            "proxy_cost": candidate.proxy_cost,
            "inner_status": inner.get("status"),
            "inner_energy_J": inner.get("energy_J"),
            "inner_makespan_s": inner.get("makespan_s"),
            "failure_reason": _failure_reason(inner),
            "cache_hit": cache_hit,
            "inner_calls": inner_calls,
            "runtime_s": runtime_s,
            "elapsed_s": time.perf_counter() - started_at,
        }
        evaluated.append(record)
        accepted = update_best(candidate, inner)
        if progress_callback is not None:
            progress_callback({"event": "candidate", **record})
        return record, accepted

    def evaluate_ranked(
        ranked_partitions: Sequence[PartitionCandidate],
        *,
        limit: int,
        iteration: int,
        source: str,
    ) -> tuple[int, bool]:
        count = 0
        any_new_best = False
        for rank, candidate in enumerate(ranked_partitions, start=1):
            if count >= limit or inner_calls >= max_inner_calls:
                break
            if candidate.canonical_key in cache:
                continue
            _record, accepted = evaluate_candidate(
                candidate,
                iteration=iteration,
                source=source,
                candidate_rank=rank,
            )
            count += 1
            any_new_best = any_new_best or accepted
        return count, any_new_best

    def unique_ranked(
        candidates: Sequence[PartitionCandidate],
    ) -> tuple[PartitionCandidate, ...]:
        unique: dict[tuple[tuple[int, ...], ...], PartitionCandidate] = {}
        for candidate in candidates:
            if not candidate.routes:
                continue
            current = unique.get(candidate.canonical_key)
            if current is None or (
                candidate.proxy_cost,
                candidate.routes,
            ) < (
                current.proxy_cost,
                current.routes,
            ):
                unique[candidate.canonical_key] = candidate
        return tuple(
            sorted(
                unique.values(),
                key=lambda item: (item.proxy_cost, item.routes),
            )
        )

    def run_two_opt_rounds(iteration: int) -> int:
        nonlocal best_partition
        if best_partition is None:
            return 0
        local_calls = 0
        rounds = 0
        while (
            rounds < config.local_max_rounds
            and inner_calls < max_inner_calls
            and best_partition is not None
        ):
            rounds += 1
            base = tuple(
                task_id
                for route in best_partition.routes
                for task_id in route
            )
            proposals = []
            for left in range(len(base) - 1):
                for right in range(left + 1, len(base)):
                    candidate_sequence = (
                        base[:left]
                        + tuple(reversed(base[left : right + 1]))
                        + base[right + 1 :]
                    )
                    if candidate_sequence == base:
                        continue
                    proposals.append(
                        _decode_with_dp(
                            candidate_sequence,
                            uav_count=uav_count,
                            route_size=route_size,
                            route_proxy_cost=route_proxy_cost,
                        )
                    )
            ranked = unique_ranked(proposals)
            added, improved = evaluate_ranked(
                ranked,
                limit=config.local_full_candidates,
                iteration=iteration,
                source="2-opt",
            )
            local_calls += added
            if not improved or added == 0:
                break
        return local_calls

    initial_count, _ = evaluate_ranked(
        unique_ranked(partitions),
        limit=config.initial_full_candidates,
        iteration=0,
        source="initialization",
    )
    history.append(
        {
            "iteration": 0,
            "inertia_weight": config.w_max,
            "proxy_best_J": float(gbest_proxy_cost),
            "ordinary_evaluated": initial_count,
            "local_evaluated": 0,
            "inner_calls": inner_calls,
            "best_feasible_energy_J": (
                None if best_inner is None else float(best_inner["energy_J"])
            ),
            "elapsed_s": time.perf_counter() - started_at,
        }
    )
    if progress_callback is not None:
        progress_callback({"event": "iteration", **history[-1]})

    for iteration in range(1, config.iterations + 1):
        inertia = config.w_min + (config.w_max - config.w_min) * math.exp(
            -iteration / (config.alpha_p * config.iterations)
        )
        new_partitions = []
        global_best_sequence = (
            tuple(
                task_id
                for route in best_partition.routes
                for task_id in route
            )
            if best_partition is not None
            else gbest_proxy_sequence
        )
        for index, current in enumerate(population):
            parent_two = _second_parent(
                current=current,
                personal_best=pbest_sequences[index],
                global_best=global_best_sequence,
                inertia=inertia,
                c1=config.c1,
                c2=config.c2,
                rng=rng,
            )
            child = ordered_crossover(current, parent_two, rng)
            decoded = _decode_with_dp(
                child,
                uav_count=uav_count,
                route_size=route_size,
                route_proxy_cost=route_proxy_cost,
            )
            population[index] = child
            new_partitions.append(decoded)
            if decoded.proxy_cost < pbest_costs[index] - 1e-9:
                pbest_costs[index] = decoded.proxy_cost
                pbest_sequences[index] = child

        proxy_ranked = unique_ranked(new_partitions)
        if proxy_ranked and proxy_ranked[0].proxy_cost < gbest_proxy_cost - 1e-9:
            gbest_proxy_cost = proxy_ranked[0].proxy_cost
            gbest_proxy_sequence = min(
                population,
                key=lambda sequence: (
                    _decode_with_dp(
                        sequence,
                        uav_count=uav_count,
                        route_size=route_size,
                        route_proxy_cost=route_proxy_cost,
                    ).proxy_cost,
                    sequence,
                ),
            )

        ordinary_calls, ordinary_best = evaluate_ranked(
            proxy_ranked,
            limit=config.ordinary_full_candidates,
            iteration=iteration,
            source="pso",
        )
        local_calls = 0
        if ordinary_best or iteration % config.n_opt == 0:
            local_calls = run_two_opt_rounds(iteration)
        partitions = new_partitions

        history_record = {
            "iteration": iteration,
            "inertia_weight": inertia,
            "proxy_best_J": (
                None
                if not proxy_ranked
                else float(proxy_ranked[0].proxy_cost)
            ),
            "ordinary_evaluated": ordinary_calls,
            "local_evaluated": local_calls,
            "inner_calls": inner_calls,
            "best_feasible_energy_J": (
                None if best_inner is None else float(best_inner["energy_J"])
            ),
            "elapsed_s": time.perf_counter() - started_at,
        }
        history.append(history_record)
        if progress_callback is not None:
            progress_callback({"event": "iteration", **history_record})
        if inner_calls >= max_inner_calls:
            termination_reason = "inner_budget_exhausted"
            break

    return CaoPSOResult(
        best_routes=None if best_partition is None else best_partition.routes,
        best_inner=best_inner,
        evaluated=tuple(evaluated),
        history=tuple(history),
        inner_calls=inner_calls,
        termination_reason=termination_reason,
        wall_time_s=time.perf_counter() - started_at,
        final_particle_count=len(population),
    )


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
