"""V5.9 outer GA for fixed equal blocks or legacy variable partitions."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Callable

from .assignment import (
    GeneticConfig,
    PartitionCandidate,
    build_additive_cost_table,
    deduplicate_partitions,
    geometric_closed_route_cost,
    initialize_population,
    next_generation,
    select_diverse_partitions,
    top_b_split_dp,
)
from .archive import FeasibleArchive, SharedBudget
from .equal_block import decode_equal_blocks, generate_equal_block_proposals
from .local_search import generate_local_proposals


@dataclass(frozen=True)
class OuterResult:
    best_partition: PartitionCandidate | None
    best_inner: dict | None
    evaluated: tuple[dict, ...]
    history: tuple[dict, ...]
    inner_calls: int
    feasible_archive: tuple[dict, ...]
    termination_reason: str
    wall_time_s: float


def _failure_reason(inner: dict) -> str | None:
    status = inner.get("status")
    if status == "FEASIBLE":
        return None
    if inner.get("diagnostic"):
        return str(inner["diagnostic"])
    checks = inner.get("checks")
    if isinstance(checks, dict):
        failed = [name for name, passed in checks.items() if not bool(passed)]
        if failed:
            return "failed_checks:" + ",".join(failed)
    upload = inner.get("upload")
    if isinstance(upload, dict):
        upload_status = upload.get("status")
        if upload_status and upload_status != "FEASIBLE":
            return f"upload_{upload_status}"
        if upload.get("planning_service_feasible") is False:
            return "planning_service_infeasible"
    repair = inner.get("collision_repair")
    if isinstance(repair, dict):
        repair_status = repair.get("status")
        if repair_status and repair_status not in {"FEASIBLE", "NOT_ATTEMPTED"}:
            return f"collision_{repair_status}"
    return f"status_{status}" if status else "status_UNKNOWN"


def _public_record(record: dict) -> dict:
    return {
        key: value
        for key, value in record.items()
        if key != "inner"
    }


def _proxy_partition(
    permutation,
    *,
    uav_count: int,
    coordinates,
    depot_xy,
    energy_per_m: float,
    config: GeneticConfig,
    route_size: int | None,
    route_proxy_cost: Callable | None,
) -> tuple[float, tuple[PartitionCandidate, ...]]:
    cost_fn = route_proxy_cost or (
        lambda route: geometric_closed_route_cost(
            route,
            coordinates=coordinates,
            depot_xy=depot_xy,
            energy_per_m=energy_per_m,
        )
    )
    if route_size is not None:
        routes = decode_equal_blocks(permutation, uav_count)
        if any(len(route) != route_size for route in routes):
            raise ValueError("equal-block decoder produced a wrong route size")
        route_costs = [float(cost_fn(route)) for route in routes]
        if not all(math.isfinite(cost) for cost in route_costs):
            return math.inf, ()
        cuts = tuple(
            sum(len(route) for route in routes[: index + 1])
            for index in range(uav_count)
        )
        partitions = (
            PartitionCandidate(
                routes=routes,
                proxy_cost=float(sum(route_costs)),
                cuts=cuts,
            ),
        )
    else:
        costs = build_additive_cost_table(
            permutation,
            cost_fn,
        )
        partitions = top_b_split_dp(
            permutation,
            uav_count,
            costs,
            config.top_b_split,
            route_size=None,
        )
    score = partitions[0].proxy_cost if partitions else math.inf
    return score, partitions


def _generate_local_route_candidates(
    routes,
    *,
    cost_fn: Callable,
    max_count: int,
    route_size: int | None,
) -> tuple[tuple[PartitionCandidate, str], ...]:
    if max_count <= 0:
        return ()
    if route_size is None:
        proposals = generate_local_proposals(
            routes,
            cost_fn=cost_fn,
            max_count=max_count,
        )
        return tuple(
            (
                PartitionCandidate(
                    routes=proposal.routes,
                    proxy_cost=proposal.proxy_cost,
                    cuts=proposal.cuts,
                ),
                proposal.operator,
            )
            for proposal in proposals
        )

    scored: list[tuple[PartitionCandidate, str]] = []
    for proposal in generate_equal_block_proposals(routes):
        route_costs = [float(cost_fn(route)) for route in proposal.routes]
        if not all(math.isfinite(cost) for cost in route_costs):
            continue
        scored.append(
            (
                PartitionCandidate(
                    routes=proposal.routes,
                    proxy_cost=float(sum(route_costs)),
                    cuts=tuple(
                        sum(len(route) for route in proposal.routes[: index + 1])
                        for index in range(len(proposal.routes))
                    ),
                ),
                proposal.operator,
            )
        )
    best_by_partition: dict[tuple, tuple[PartitionCandidate, str]] = {}
    for candidate, operator in scored:
        current = best_by_partition.get(candidate.canonical_key)
        if current is None or (
            candidate.proxy_cost,
            operator,
            candidate.routes,
        ) < (
            current[0].proxy_cost,
            current[1],
            current[0].routes,
        ):
            best_by_partition[candidate.canonical_key] = (candidate, operator)
    ordered = sorted(
        best_by_partition.values(),
        key=lambda item: (
            item[0].proxy_cost,
            item[0].canonical_key,
            item[1],
        ),
    )
    return tuple(ordered[:max_count])


def _inject_diverse_immigrants(
    *,
    task_ids,
    scored_population,
    feasible_archive: FeasibleArchive,
    config: GeneticConfig,
    seed: int,
    generation: int,
) -> tuple[tuple[int, ...], ...]:
    rng = random.Random(seed + 1009 * (generation + 1))
    initial = [
        permutation
        for permutation, _score in sorted(
            scored_population, key=lambda item: (item[1], item[0])
        )[: config.proxy_elites]
    ]
    initial.extend(
        tuple(task_id for route in elite["routes"] for task_id in route)
        for elite in feasible_archive.snapshot()
    )
    injected = []
    seen = set()
    for permutation in initial:
        if permutation not in seen:
            seen.add(permutation)
            injected.append(permutation)
    while len(injected) < config.population_size:
        permutation = list(task_ids)
        rng.shuffle(permutation)
        candidate = tuple(permutation)
        if candidate not in seen:
            seen.add(candidate)
            injected.append(candidate)
    return tuple(injected[: config.population_size])


def run_outer_ga(
    *,
    task_ids,
    coordinates,
    depot_xy,
    uav_count: int,
    energy_per_m: float,
    config: GeneticConfig,
    seed: int,
    evaluate_partition: Callable[[PartitionCandidate], dict],
    max_generations: int,
    max_inner_calls: int,
    local_candidates_max: int = 0,
    local_search_period_generations: int = 5,
    feasible_archive_capacity: int = 3,
    exact_route_size: bool = False,
    route_proxy_cost: Callable | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> OuterResult:
    if max_generations < 1 or max_inner_calls < 1:
        raise ValueError("generation and inner-call budgets must be positive")
    started_at = time.perf_counter()
    task_ids = tuple(int(task_id) for task_id in task_ids)
    route_size = None
    if exact_route_size:
        if len(task_ids) % uav_count != 0:
            raise ValueError("equal task counts require K divisible by U")
        route_size = len(task_ids) // uav_count
    rng = random.Random(int(seed))
    population = initialize_population(
        task_ids,
        coordinates=coordinates,
        depot_xy=depot_xy,
        config=config,
        seed=seed,
        dual_map_proxy=route_proxy_cost,
    )
    population = tuple(dict.fromkeys(population))
    if len(population) < config.population_size:
        raise RuntimeError("initial population contains duplicates")
    population_origins = {
        permutation: "initialization" for permutation in population
    }

    evaluated = []
    history = []
    cache: dict[tuple[tuple[tuple[int, ...], ...], ...], dict] = {}
    best_partition = None
    best_inner = None
    budget = SharedBudget(max_inner_calls=max_inner_calls)
    feasible_archive = FeasibleArchive(capacity=feasible_archive_capacity)
    last_proxy_best = None
    proxy_stagnation = 0
    actual_best_stagnation = 0
    termination_reason = "generation_budget_exhausted"

    def update_best(record, candidate):
        nonlocal best_partition, best_inner
        inner = record["inner"]
        if inner.get("status") != "FEASIBLE":
            return False
        energy = float(inner["energy_J"])
        improved = False
        if best_inner is None or energy < float(best_inner["energy_J"]) - 1e-9:
            best_inner = inner
            best_partition = candidate
            improved = True
        feasible_archive.update(candidate.routes, inner)
        return improved

    def make_record(
        candidate,
        inner,
        *,
        generation: int,
        source: str,
        operator: str | None,
        selection_rank: int | None,
        proposal_rank: int | None,
        cache_hit: bool,
        parent_routes,
        population_origin: str | None,
        proxy_rank_all_unique: int | None,
        runtime_s: float,
    ) -> dict:
        return {
            "generation": generation,
            "candidate_ordinal": len(evaluated) + 1,
            "generation_candidate_ordinal": (
                int(history[-1]["evaluated"]) + 1 if history else 1
            ),
            "routes": candidate.routes,
            "proxy_cost": float(candidate.proxy_cost),
            "proxy_rank_all_unique": proxy_rank_all_unique,
            "selection_rank": selection_rank,
            "proposal_rank": proposal_rank,
            "inner_status": inner.get("status"),
            "inner_energy_J": inner.get("energy_J"),
            "inner_makespan_s": inner.get("makespan_s"),
            "inner_runtime_s": runtime_s,
            "failure_reason": _failure_reason(inner),
            "checks": inner.get("checks"),
            "source": source,
            "operator": operator,
            "parent_routes": parent_routes,
            "population_origin": population_origin,
            "cache_hit": bool(cache_hit),
            "cumulative_inner_calls": budget.inner_calls,
            "elapsed_s": time.perf_counter() - started_at,
            "collision_repair_status": inner.get(
                "collision_repair", {}
            ).get("status"),
            "inner": inner,
        }

    def emit_progress(event: dict) -> None:
        if progress_callback is not None:
            progress_callback(_public_record(event))

    for generation in range(max_generations):
        best_energy_before_generation = (
            None if best_inner is None else float(best_inner["energy_J"])
        )
        proxy_stagnation_before_update = proxy_stagnation
        proxy_rows = []
        all_partitions = []
        for permutation in population:
            score, partitions = _proxy_partition(
                permutation,
                uav_count=uav_count,
                coordinates=coordinates,
                depot_xy=depot_xy,
                energy_per_m=energy_per_m,
                config=config,
                route_size=route_size,
                route_proxy_cost=route_proxy_cost,
            )
            proxy_rows.append((permutation, score))
            all_partitions.extend(partitions)

        unique = deduplicate_partitions(all_partitions)
        unique_proxy_rank = {
            candidate.canonical_key: index + 1
            for index, candidate in enumerate(unique)
        }
        partition_origin = {}
        if route_size is not None:
            for permutation in population:
                routes = decode_equal_blocks(permutation, uav_count)
                partition_origin.setdefault(
                    tuple(sorted(tuple(route) for route in routes)),
                    population_origins.get(permutation, "unknown"),
                )
        population_chromosome_set = set(population)
        population_partition_keys = {
            candidate.canonical_key for candidate in all_partitions
        }
        archive_partition_keys = {
            tuple(sorted(tuple(route) for route in elite["routes"]))
            for elite in feasible_archive.snapshot()
        }
        archive_permutation_keys = {
            tuple(
                int(task_id)
                for route in elite["routes"]
                for task_id in route
            )
            for elite in feasible_archive.snapshot()
        }
        max_candidates = (
            config.initial_shortlist if generation == 0 else config.proxy_elites
        )
        remaining_budget_before_selection = (
            max_inner_calls - budget.inner_calls
        )
        selection_limit = min(
            max_candidates,
            remaining_budget_before_selection,
        )
        selection_pool = unique
        unseen = tuple(
            candidate
            for candidate in unique
            if (candidate.canonical_key,) not in cache
        )
        if len(unseen) >= min(
            max_candidates,
            max_inner_calls - budget.inner_calls,
        ):
            selection_pool = unseen
        selected = select_diverse_partitions(
            selection_pool,
            max_count=selection_limit,
            shortlist_size=config.diversity_shortlist,
        )
        generation_evals = []
        failed_ordinary = []
        selected_keys = {candidate.canonical_key for candidate in selected}
        cache_hits = 0
        for selection_rank, candidate in enumerate(selected, start=1):
            cache_key = (candidate.canonical_key,)
            cache_hit = cache_key in cache
            if cache_key in cache:
                inner = cache[cache_key]
                runtime_s = 0.0
            else:
                if not budget.reserve_inner_call():
                    break
                candidate_started = time.perf_counter()
                inner = evaluate_partition(candidate)
                runtime_s = time.perf_counter() - candidate_started
                cache[cache_key] = inner
            cache_hits += int(cache_hit)
            record = make_record(
                candidate,
                inner,
                generation=generation,
                source="ordinary",
                operator=None,
                selection_rank=selection_rank,
                proposal_rank=None,
                cache_hit=cache_hit,
                parent_routes=None,
                population_origin=partition_origin.get(
                    candidate.canonical_key, "unknown"
                ),
                proxy_rank_all_unique=unique_proxy_rank.get(
                    candidate.canonical_key
                ),
                runtime_s=runtime_s,
            )
            evaluated.append(record)
            generation_evals.append(record)
            record["generation_candidate_ordinal"] = len(generation_evals)
            record["accepted_global_best"] = bool(
                update_best(record, candidate)
            )
            emit_progress({"event": "candidate", **record})
            if record["inner_status"] != "FEASIBLE":
                failed_ordinary.append(record)

        phase1_evaluated = 0
        phase1_proposals_generated = 0
        phase1_accepted_best = 0
        for failed in failed_ordinary[:1]:
            if budget.inner_calls >= max_inner_calls:
                break
            proposals = _generate_local_route_candidates(
                failed["routes"],
                cost_fn=lambda route: geometric_closed_route_cost(
                    route,
                    coordinates=coordinates,
                    depot_xy=depot_xy,
                    energy_per_m=energy_per_m,
                )
                if route_proxy_cost is None
                else route_proxy_cost(route),
                max_count=min(3, local_candidates_max or 3),
                route_size=route_size,
            )
            phase1_proposals_generated += len(proposals)
            for proposal_rank, (candidate, operator) in enumerate(
                proposals, start=1
            ):
                if budget.inner_calls >= max_inner_calls:
                    break
                cache_key = (candidate.canonical_key,)
                if cache_key in cache:
                    continue
                if not budget.reserve_inner_call():
                    break
                candidate_started = time.perf_counter()
                inner = evaluate_partition(candidate)
                runtime_s = time.perf_counter() - candidate_started
                cache[cache_key] = inner
                record = make_record(
                    candidate,
                    inner,
                    generation=generation,
                    source="phase1_local",
                    operator=operator,
                    selection_rank=None,
                    proposal_rank=proposal_rank,
                    cache_hit=False,
                    parent_routes=failed["routes"],
                    population_origin="derived_from_failed_candidate",
                    proxy_rank_all_unique=unique_proxy_rank.get(
                        candidate.canonical_key
                    ),
                    runtime_s=runtime_s,
                )
                evaluated.append(record)
                generation_evals.append(record)
                record["generation_candidate_ordinal"] = len(generation_evals)
                phase1_evaluated += 1
                accepted = bool(update_best(record, candidate))
                record["accepted_global_best"] = accepted
                phase1_accepted_best += int(accepted)
                emit_progress({"event": "candidate", **record})

        local_evaluated = 0
        local_proposals_generated = 0
        local_accepted_best = 0
        ordinary_new_best = (
            best_inner is not None
            and (
                best_energy_before_generation is None
                or float(best_inner["energy_J"])
                < best_energy_before_generation - 1.0
            )
        )
        should_local_search = (
            best_partition is not None
            and local_candidates_max > 0
            and (
                generation == 0
                or generation % max(local_search_period_generations, 1) == 0
                or ordinary_new_best
            )
        )
        if should_local_search and budget.inner_calls < max_inner_calls:
            parent_routes = best_partition.routes
            proposals = _generate_local_route_candidates(
                parent_routes,
                cost_fn=lambda route: geometric_closed_route_cost(
                    route,
                    coordinates=coordinates,
                    depot_xy=depot_xy,
                    energy_per_m=energy_per_m,
                )
                if route_proxy_cost is None
                else route_proxy_cost(route),
                max_count=local_candidates_max,
                route_size=route_size,
            )
            local_proposals_generated = len(proposals)
            for proposal_rank, (candidate, operator) in enumerate(
                proposals, start=1
            ):
                cache_key = (candidate.canonical_key,)
                if cache_key in cache:
                    continue
                if not budget.reserve_inner_call():
                    break
                candidate_started = time.perf_counter()
                inner = evaluate_partition(candidate)
                runtime_s = time.perf_counter() - candidate_started
                cache[cache_key] = inner
                record = make_record(
                    candidate,
                    inner,
                    generation=generation,
                    source="local",
                    operator=operator,
                    selection_rank=None,
                    proposal_rank=proposal_rank,
                    cache_hit=False,
                    parent_routes=parent_routes,
                    population_origin="local_neighbor_of_best",
                    proxy_rank_all_unique=unique_proxy_rank.get(
                        candidate.canonical_key
                    ),
                    runtime_s=runtime_s,
                )
                evaluated.append(record)
                record["generation_candidate_ordinal"] = (
                    len(generation_evals) + 1
                )
                generation_evals.append(record)
                local_evaluated += 1
                accepted = bool(update_best(record, candidate))
                record["accepted_global_best"] = accepted
                local_accepted_best += int(accepted)
                emit_progress({"event": "candidate", **record})

        feasible_rows = sorted(
            (
                row
                for row in generation_evals
                if row["inner_status"] == "FEASIBLE"
                and row["inner_energy_J"] is not None
            ),
            key=lambda row: (float(row["inner_energy_J"]), row["routes"]),
        )
        for rank, row in enumerate(feasible_rows, start=1):
            row["actual_energy_rank_within_generation"] = rank

        operator_attempts: dict[str, int] = {}
        operator_acceptances: dict[str, int] = {}
        population_origin_counts: dict[str, int] = {}
        evaluated_population_origin_counts: dict[str, int] = {}
        for row in generation_evals:
            origin = row.get("population_origin") or "unknown"
            evaluated_population_origin_counts[origin] = (
                evaluated_population_origin_counts.get(origin, 0) + 1
            )
            operator = row.get("operator")
            if row["source"] in {"phase1_local", "local"} and operator:
                operator_attempts[operator] = operator_attempts.get(operator, 0) + 1
                operator_acceptances[operator] = (
                    operator_acceptances.get(operator, 0)
                    + int(bool(row.get("accepted_global_best")))
                )
        for origin in population_origins.values():
            population_origin_counts[origin] = (
                population_origin_counts.get(origin, 0) + 1
            )

        best_energy_after_generation = (
            None if best_inner is None else float(best_inner["energy_J"])
        )
        if (
            best_energy_after_generation is not None
            and (
                best_energy_before_generation is None
                or best_energy_after_generation
                < best_energy_before_generation - 1.0
            )
        ):
            actual_best_stagnation = 0
        elif best_energy_after_generation is not None:
            actual_best_stagnation += 1

        archive_routes_in_population = sum(
            tuple(int(task_id) for task_id in permutation)
            in archive_permutation_keys
            for permutation in population
        )
        history_record = {
            "generation": generation,
            "proxy_best_J": min(score for _permutation, score in proxy_rows),
            "population_chromosomes": len(population),
            "unique_population_chromosomes": len(population_chromosome_set),
            "duplicate_population_chromosome_rate": (
                1.0
                - len(population_chromosome_set) / max(len(population), 1)
            ),
            "decoded_partitions": len(all_partitions),
            "unique_decoded_partitions": len(population_partition_keys),
            "duplicate_decoded_partition_rate": (
                1.0
                - len(population_partition_keys) / max(len(all_partitions), 1)
            ),
            "selected_candidates": len(selected),
            "selection_budget_clipped": bool(
                len(selected) < selection_limit
            ),
            "cache_hits": cache_hits,
            "evaluated": len(generation_evals),
            "phase1_proposals_generated": phase1_proposals_generated,
            "phase1_evaluated": phase1_evaluated,
            "phase1_accepted_best": phase1_accepted_best,
            "local_proposals_generated": local_proposals_generated,
            "local_evaluated": local_evaluated,
            "local_accepted_best": local_accepted_best,
            "operator_attempts": operator_attempts,
            "operator_acceptances": operator_acceptances,
            "population_origin_counts": population_origin_counts,
            "evaluated_population_origin_counts": (
                evaluated_population_origin_counts
            ),
            "proxy_stagnation": proxy_stagnation,
            "proxy_stagnation_before_update": proxy_stagnation_before_update,
            "actual_best_stagnation": actual_best_stagnation,
            "unique_cache_size": len(cache),
            "archive_size": len(feasible_archive.snapshot()),
            "archive_routes_in_population": int(archive_routes_in_population),
            "archive_routes_selected": sum(
                routes in archive_partition_keys for routes in selected_keys
            ),
            "archive_candidates_evaluated": sum(
                row.get("population_origin") == "archive"
                for row in generation_evals
            ),
            "random_immigrant_candidates_evaluated": sum(
                row.get("population_origin") == "random_immigrant"
                for row in generation_evals
            ),
            "local_triggered": bool(should_local_search),
            "ordinary_new_best": bool(ordinary_new_best),
            "generation_new_best": bool(
                best_energy_after_generation is not None
                and (
                    best_energy_before_generation is None
                    or best_energy_after_generation
                    < best_energy_before_generation - 1.0
                )
            ),
            "inner_calls": budget.inner_calls,
            "best_feasible_energy_start_J": best_energy_before_generation,
            "best_feasible_energy_J": best_energy_after_generation,
            "elapsed_s": time.perf_counter() - started_at,
            "immigrants_injected": 0,
            "random_immigrants_injected": 0,
            "archive_permutations_injected": 0,
            "proxy_stagnation_after_update": None,
            "next_population_generated": False,
            "termination_reason": None,
        }
        history.append(history_record)
        if budget.inner_calls >= max_inner_calls:
            termination_reason = "inner_budget_exhausted"
            history_record["termination_reason"] = termination_reason
            history_record["next_population_generated"] = False
            emit_progress({"event": "generation", **history_record})
            break
        proxy_best = min(score for _permutation, score in proxy_rows)
        if (
            last_proxy_best is not None
            and abs(proxy_best - last_proxy_best) <= 1e-9
        ):
            proxy_stagnation += 1
        else:
            proxy_stagnation = 0
        last_proxy_best = proxy_best
        ordinary_population = next_generation(
            proxy_rows,
            config=config,
            rng=rng,
        )
        proxy_elite_permutations = {
            permutation
            for permutation, _score in sorted(
                proxy_rows, key=lambda item: (item[1], item[0])
            )[: config.proxy_elites]
        }
        population_origins = {
            permutation: (
                "proxy_elite"
                if permutation in proxy_elite_permutations
                else "offspring"
            )
            for permutation in ordinary_population
        }
        population = ordinary_population
        immigrants_injected = 0
        if proxy_stagnation >= 2:
            injected_population = _inject_diverse_immigrants(
                task_ids=task_ids,
                scored_population=proxy_rows,
                feasible_archive=feasible_archive,
                config=config,
                seed=seed,
                generation=generation,
            )
            ordinary_population_set = set(ordinary_population)
            archive_permutations = {
                tuple(task_id for route in elite["routes"] for task_id in route)
                for elite in feasible_archive.snapshot()
            }
            retained_source_set = (
                ordinary_population_set
                | archive_permutations
                | proxy_elite_permutations
            )
            immigrants_injected = len(
                set(injected_population) - ordinary_population_set
            )
            random_immigrants = sum(
                permutation not in retained_source_set
                for permutation in injected_population
            )
            history_record["random_immigrants_injected"] = int(
                random_immigrants
            )
            history_record["archive_permutations_injected"] = sum(
                permutation in archive_permutations
                for permutation in injected_population
            )
            population = injected_population
            population_origins = {
                permutation: (
                    "archive"
                    if permutation in archive_permutations
                    else (
                        "proxy_elite"
                        if permutation in proxy_elite_permutations
                        else "random_immigrant"
                    )
                )
                for permutation in injected_population
            }
        history_record["immigrants_injected"] = int(immigrants_injected)
        history_record["proxy_stagnation_after_update"] = proxy_stagnation
        history_record["termination_reason"] = None
        emit_progress({"event": "generation", **history_record})

    return OuterResult(
        best_partition=best_partition,
        best_inner=best_inner,
        evaluated=tuple(evaluated),
        history=tuple(history),
        inner_calls=budget.inner_calls,
        feasible_archive=tuple(feasible_archive.snapshot()),
        termination_reason=termination_reason,
        wall_time_s=time.perf_counter() - started_at,
    )
