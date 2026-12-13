"""Full-fitness generational GA/PSO modes for V5.9 outer search."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
import time
from typing import Callable, Mapping, Sequence

from .assignment import (
    GeneticConfig,
    PartitionCandidate,
    initialize_population,
    mutate_permutation,
    ordered_crossover,
)
from .equal_block import (
    EQUAL_BLOCK_OPERATORS,
    decode_equal_blocks,
    generate_equal_block_proposals,
)


@dataclass(frozen=True)
class FullFitnessConfig:
    population_size: int = 24
    generations: int = 10
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.9
    mutation_probability: float = 0.2
    swap_probability_given_mutation: float = 0.5
    local_candidates: int = 4
    local_period_generations: int = 5
    pso_n_opt: int = 5
    pso_w_max: float = 1.2
    pso_w_min: float = 0.3
    pso_alpha_p: float = 0.2
    pso_c1: float = 0.8
    pso_c2: float = 2.2
    max_full_evaluations: int | None = None

    def validate(self) -> None:
        if self.population_size < 2:
            raise ValueError("population size must be at least two")
        if self.generations < 1:
            raise ValueError("at least one evolving generation is required")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("elite count must be in [1, population_size)")
        if self.local_candidates < 0:
            raise ValueError("local candidate count must be nonnegative")
        if self.local_period_generations < 1:
            raise ValueError("local period must be positive")
        if self.max_full_evaluations is not None and self.max_full_evaluations < 1:
            raise ValueError("evaluation guard must be positive")


@dataclass(frozen=True)
class FullFitnessResult:
    method: str
    best_routes: tuple[tuple[int, ...], ...] | None
    best_inner: dict | None
    final_population: tuple[dict, ...]
    evaluated: tuple[dict, ...]
    history: tuple[dict, ...]
    full_evaluations: int
    termination_reason: str
    wall_time_s: float
    initial_population_hash: str


def _routes_key(routes: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    # Order is significant: swapping UAV indices can change collision/upload
    # scheduling, so it is not treated as a safe cache equivalence.
    return tuple(tuple(int(task) for task in route) for route in routes)


def _decode(
    permutation: Sequence[int],
    *,
    uav_count: int,
    route_size: int,
    route_proxy_cost: Callable[[Sequence[int]], float],
) -> PartitionCandidate:
    routes = decode_equal_blocks(permutation, uav_count)
    if any(len(route) != route_size for route in routes):
        raise ValueError("fixed-six decoder produced an invalid route length")
    return PartitionCandidate(
        routes=routes,
        proxy_cost=float(sum(route_proxy_cost(route) for route in routes)),
        cuts=tuple(route_size * (index + 1) for index in range(uav_count)),
    )


def fitness_key(record: dict) -> tuple:
    """Lexicographic feasible-first key using only full-evaluation results."""
    status = record.get("status")
    if status == "FEASIBLE":
        return (
            0,
            float(record["energy_J"]),
            x_key(record),
        )
    if status == "INFEASIBLE":
        energy = record.get("energy_J")
        return (
            1,
            0 if energy is not None else 1,
            float(energy) if energy is not None else math.inf,
            float(record.get("service_deficit_bits") or 0.0),
            x_key(record),
        )
    if status == "NOT_FOUND":
        deficit_known = bool(record.get("service_deficit_known"))
        return (
            2,
            0 if deficit_known else 1,
            (
                float(record["service_deficit_bits"])
                if deficit_known
                and record.get("service_deficit_bits") is not None
                else math.inf
            ),
            x_key(record),
        )
    return (
        3,
        x_key(record),
    )


def x_key(record: dict) -> tuple:
    return (
        float(record.get("proxy_score", math.inf)),
        json.dumps(
            record.get("routes"),
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def build_shared_initial_population(
    *,
    task_ids: Sequence[int],
    coordinates: Mapping[int, Sequence[float]],
    depot_xy: Sequence[float],
    genetic_config: GeneticConfig,
    seed: int,
    route_proxy_cost: Callable[[Sequence[int]], float],
) -> tuple[tuple[int, ...], ...]:
    population = initialize_population(
        task_ids,
        coordinates=coordinates,
        depot_xy=depot_xy,
        config=genetic_config,
        seed=seed,
        dual_map_proxy=route_proxy_cost,
    )
    unique = tuple(dict.fromkeys(population))
    if len(unique) != genetic_config.population_size:
        raise RuntimeError("shared initial population contains duplicates")
    return unique


class _FullEvaluationStore:
    def __init__(
        self,
        *,
        run_id: str,
        method: str,
        seed: int,
        evaluate_batch: Callable[[Sequence[Sequence[Sequence[int]]]], list[dict]],
        max_full_evaluations: int | None,
        progress_callback: Callable[[dict], None] | None = None,
    ):
        self.run_id = run_id
        self.method = method
        self.seed = int(seed)
        self.evaluate_batch = evaluate_batch
        self.max_full_evaluations = max_full_evaluations
        self.progress_callback = progress_callback
        self.cache: dict[tuple[tuple[int, ...], ...], dict] = {}
        self.records: list[dict] = []
        self.full_evaluations = 0
        self.cache_hits = 0

    def can_evaluate(self, count: int) -> bool:
        return (
            self.max_full_evaluations is None
            or self.full_evaluations + count <= self.max_full_evaluations
        )

    def evaluate(
        self,
        partitions: Sequence[PartitionCandidate],
        *,
        generation: int,
        source: str,
    ) -> list[dict]:
        if not partitions:
            return []
        keys = [_routes_key(candidate.routes) for candidate in partitions]
        pending_routes = []
        pending_seen = set()
        cache_before = set(self.cache)
        for key in keys:
            if key in self.cache:
                continue
            if key in pending_seen:
                continue
            pending_seen.add(key)
            pending_routes.append(key)
        if not self.can_evaluate(len(pending_routes)):
            raise RuntimeError("full-evaluation guard exceeded")
        compact_results = self.evaluate_batch(pending_routes)
        if len(compact_results) != len(pending_routes):
            raise RuntimeError("parallel evaluator returned the wrong batch size")
        for route_key, compact in zip(pending_routes, compact_results):
            self.full_evaluations += 1
            compact = dict(compact)
            compact["full_eval_id"] = self.full_evaluations
            self.cache[route_key] = compact

        output = []
        returned_keys = set()
        for candidate, key in zip(partitions, keys):
            compact = self.cache[key]
            cache_hit = key in cache_before or key in returned_keys
            self.cache_hits += int(cache_hit)
            returned_keys.add(key)
            record = {
                "run_id": self.run_id,
                "method": self.method,
                "seed": self.seed,
                "candidate_ordinal": len(self.records) + 1,
                "generation": int(generation),
                "source": source,
                "sequence": tuple(
                    task_id
                    for route in candidate.routes
                    for task_id in route
                ),
                "routes": candidate.routes,
                "candidate_key": json.dumps(
                    [list(route) for route in key],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "proxy_score": float(candidate.proxy_cost),
                "full_eval_requested": True,
                "cache_hit": cache_hit,
                "full_eval_executed": not cache_hit,
                **compact,
            }
            output.append(record)
            self.records.append(record)
            if self.progress_callback is not None:
                self.progress_callback({"event": "candidate", **record})
        return output


def _ranked(records: Sequence[dict]) -> list[dict]:
    return sorted(records, key=fitness_key)


def _tournament(
    records: Sequence[dict],
    *,
    tournament_size: int,
    rng: random.Random,
) -> dict:
    competitors = rng.sample(
        list(records),
        k=min(tournament_size, len(records)),
    )
    return min(competitors, key=fitness_key)


def _unique_sequences(
    sequences: Sequence[tuple[int, ...]],
) -> tuple[tuple[int, ...], ...]:
    return tuple(dict.fromkeys(tuple(int(v) for v in seq) for seq in sequences))


def _mean_pairwise_genome_distance(records: Sequence[dict]) -> float | None:
    sequences = [
        tuple(int(task) for task in record["sequence"])
        for record in records
    ]
    if len(sequences) < 2:
        return 0.0
    values = []
    for index, left in enumerate(sequences):
        if len(left) != len(sequences[0]):
            raise ValueError("population genomes must have equal length")
        for right in sequences[index + 1 :]:
            values.append(
                sum(a != b for a, b in zip(left, right)) / len(left)
            )
    return sum(values) / len(values) if values else 0.0


def _balanced_local_partitions(
    best_routes: Sequence[Sequence[int]],
    *,
    uav_count: int,
    route_size: int,
    route_proxy_cost: Callable[[Sequence[int]], float],
    max_candidates: int,
    rng: random.Random,
) -> tuple[PartitionCandidate, ...]:
    if max_candidates <= 0:
        return ()
    proposals = list(generate_equal_block_proposals(best_routes))
    by_operator: dict[str, list] = {
        operator: [] for operator in EQUAL_BLOCK_OPERATORS
    }
    for proposal in proposals:
        by_operator.setdefault(proposal.operator, []).append(proposal)
    selected = []
    seen = set()
    for operator in EQUAL_BLOCK_OPERATORS:
        operator_proposals = list(by_operator.get(operator, ()))
        rng.shuffle(operator_proposals)
        for proposal in operator_proposals:
            key = tuple(tuple(route) for route in proposal.routes)
            if key in seen:
                continue
            selected.append(proposal)
            seen.add(key)
            break
    remaining = [
        proposal
        for proposal in proposals
        if tuple(tuple(route) for route in proposal.routes) not in seen
    ]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, max_candidates - len(selected))])
    return tuple(
        PartitionCandidate(
            routes=proposal.routes,
            proxy_cost=float(
                sum(route_proxy_cost(route) for route in proposal.routes)
            ),
            cuts=tuple(
                sum(len(route) for route in proposal.routes[: index + 1])
                for index in range(len(proposal.routes))
            ),
        )
        for proposal in selected[:max_candidates]
    )


def _pso_local_sequences(
    base: Sequence[int],
    *,
    max_candidates: int,
    rng: random.Random,
) -> tuple[tuple[int, ...], ...]:
    if max_candidates <= 0:
        return ()
    proposals = []
    for left in range(len(base) - 1):
        for right in range(left + 1, len(base)):
            proposals.append(
                tuple(base[:left])
                + tuple(reversed(base[left : right + 1]))
                + tuple(base[right + 1 :])
            )
    rng.shuffle(proposals)
    return _unique_sequences(proposals)[:max_candidates]


def _history_row(
    *,
    generation: int,
    evaluated_candidates: Sequence[dict],
    final_population: Sequence[dict],
    store: _FullEvaluationStore,
    new_full_evaluations: int,
    new_cache_hits: int,
    best: dict | None,
    local_attempts: int,
    local_accepted: int,
    elapsed_s: float,
) -> dict:
    executed_candidates = [
        record
        for record in evaluated_candidates
        if record.get("full_eval_executed")
    ]
    feasible = sum(
        record["status"] == "FEASIBLE" for record in evaluated_candidates
    )
    executed_feasible = sum(
        record["status"] == "FEASIBLE" for record in executed_candidates
    )
    unique_evaluated = len(
        {
            record["candidate_key"]
            for record in evaluated_candidates
        }
    )
    unique_population = len(
        {record["candidate_key"] for record in final_population}
    )
    qaware_trigger_candidates = sum(
        int(record.get("qaware_resource_mcoa_triggers", 0) or 0) > 0
        for record in evaluated_candidates
    )
    qaware_level2_successes = sum(
        int(record.get("qaware_resource_mcoa_successes", 0) or 0)
        for record in evaluated_candidates
    )
    feedback_replans = sum(
        int(record.get("qaware_feedback_replans", 0) or 0)
        for record in evaluated_candidates
    )
    qaware_leg_attempts = sum(
        int(record.get("qaware_resource_mcoa_leg_attempts", 0) or 0)
        for record in evaluated_candidates
    )
    qaware_l1_search_failures = sum(
        int(
            record.get("qaware_resource_mcoa_l1_search_failures", 0)
            or 0
        )
        for record in evaluated_candidates
    )
    qaware_truncated_feasible_legs = sum(
        int(
            record.get(
                "qaware_resource_mcoa_truncated_feasible_legs",
                0,
            )
            or 0
        )
        for record in evaluated_candidates
    )
    qaware_truncated_no_goal_legs = sum(
        int(
            record.get(
                "qaware_resource_mcoa_truncated_no_goal_legs",
                0,
            )
            or 0
        )
        for record in evaluated_candidates
    )
    service_margins = [
        float(record["qaware_minimum_service_margin_bits"])
        for record in evaluated_candidates
        if record.get("qaware_minimum_service_margin_bits") is not None
    ]
    peak_queues = [
        float(value)
        for record in evaluated_candidates
        for value in (record.get("peak_queue_bits") or ())
    ]
    return {
        "generation": generation,
        "evaluated_requests": len(evaluated_candidates),
        "unique_evaluated_candidates": unique_evaluated,
        "duplicate_evaluation_rate": (
            1.0 - unique_evaluated / len(evaluated_candidates)
            if evaluated_candidates
            else 0.0
        ),
        "population_size": len(final_population),
        "unique_population": unique_population,
        "duplicate_population_rate": (
            1.0 - unique_population / len(final_population)
            if final_population
            else 0.0
        ),
        "mean_pairwise_genome_distance": _mean_pairwise_genome_distance(
            final_population
        ),
        "new_full_evaluations": new_full_evaluations,
        "new_cache_hits": new_cache_hits,
        "cumulative_full_evaluations": store.full_evaluations,
        "cache_hits_cumulative": store.cache_hits,
        "feasible_count": feasible,
        "feasible_rate": (
            feasible / len(evaluated_candidates)
            if evaluated_candidates
            else None
        ),
        "executed_feasible_count": executed_feasible,
        "executed_feasible_rate": (
            executed_feasible / len(executed_candidates)
            if executed_candidates
            else None
        ),
        "local_attempts": local_attempts,
        "local_accepted": local_accepted,
        "qaware_trigger_candidates": qaware_trigger_candidates,
        "qaware_level2_successes": qaware_level2_successes,
        "qaware_leg_attempts": qaware_leg_attempts,
        "qaware_l1_search_failures": qaware_l1_search_failures,
        "qaware_truncated_feasible_legs": qaware_truncated_feasible_legs,
        "qaware_truncated_no_goal_legs": qaware_truncated_no_goal_legs,
        "qaware_feedback_replans": feedback_replans,
        "qaware_minimum_service_margin_bits": (
            min(service_margins) if service_margins else None
        ),
        "peak_queue_bits_max": max(peak_queues) if peak_queues else None,
        "best_feasible_energy_J": (
            None if best is None else best.get("energy_J")
        ),
        "elapsed_s": elapsed_s,
    }


def _mark_roles(
    records: Sequence[dict],
    *,
    parent_keys: set[str] | None = None,
    elite_keys: set[str] | None = None,
    pbest_keys: set[str] | None = None,
    gbest_key: str | None = None,
) -> None:
    parent_keys = parent_keys or set()
    elite_keys = elite_keys or set()
    pbest_keys = pbest_keys or set()
    for record in records:
        key = record["candidate_key"]
        record["selected_as_parent"] = key in parent_keys
        record["selected_as_elite"] = key in elite_keys
        record["selected_as_pbest"] = key in pbest_keys
        record["selected_as_gbest"] = key == gbest_key


def _maybe_best_feasible(records: Sequence[dict]) -> dict | None:
    feasible = [record for record in records if record["status"] == "FEASIBLE"]
    return min(feasible, key=fitness_key) if feasible else None


def run_full_fitness_ga(
    *,
    run_id: str,
    method: str,
    task_ids: Sequence[int],
    coordinates: Mapping[int, Sequence[float]],
    depot_xy: Sequence[float],
    uav_count: int,
    route_size: int,
    seed: int,
    route_proxy_cost: Callable[[Sequence[int]], float],
    evaluate_batch: Callable[[Sequence[Sequence[Sequence[int]]]], list[dict]],
    genetic_config: GeneticConfig,
    config: FullFitnessConfig,
    initial_population: Sequence[Sequence[int]] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> FullFitnessResult:
    config.validate()
    started_at = time.perf_counter()
    rng = random.Random(int(seed) + 7001)
    population_sequences = (
        tuple(tuple(int(task) for task in sequence) for sequence in initial_population)
        if initial_population is not None
        else build_shared_initial_population(
            task_ids=task_ids,
            coordinates=coordinates,
            depot_xy=depot_xy,
            genetic_config=genetic_config,
            seed=seed,
            route_proxy_cost=route_proxy_cost,
        )
    )
    if len(population_sequences) != config.population_size:
        raise ValueError("initial population size does not match configuration")
    population_sequences = _unique_sequences(population_sequences)
    if len(population_sequences) != config.population_size:
        raise ValueError("shared initial population contains duplicates")
    initial_hash = hashlib.sha256(
        json.dumps(
            [list(sequence) for sequence in population_sequences],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    store = _FullEvaluationStore(
        run_id=run_id,
        method=method,
        seed=seed,
        evaluate_batch=evaluate_batch,
        max_full_evaluations=config.max_full_evaluations,
        progress_callback=progress_callback,
    )

    def decode(sequence):
        return _decode(
            sequence,
            uav_count=uav_count,
            route_size=route_size,
            route_proxy_cost=route_proxy_cost,
        )

    initial_partitions = [decode(sequence) for sequence in population_sequences]
    evaluations_before_initial = store.full_evaluations
    cache_hits_before_initial = store.cache_hits
    population = store.evaluate(
        initial_partitions,
        generation=0,
        source="initialization",
    )
    initial_best = _maybe_best_feasible(population)
    if initial_best is not None:
        _mark_roles(
            population,
            gbest_key=initial_best["candidate_key"],
        )
    history = [
        _history_row(
            generation=0,
            evaluated_candidates=population,
            final_population=population,
            store=store,
            new_full_evaluations=(
                store.full_evaluations - evaluations_before_initial
            ),
            new_cache_hits=store.cache_hits - cache_hits_before_initial,
            best=_maybe_best_feasible(population),
            local_attempts=0,
            local_accepted=0,
            elapsed_s=time.perf_counter() - started_at,
        )
    ]
    if progress_callback is not None:
        progress_callback({"event": "generation", **history[-1]})
    termination_reason = "generation_limit"

    for generation in range(1, config.generations + 1):
        evaluations_before_generation = store.full_evaluations
        cache_hits_before_generation = store.cache_hits
        ranked_population = _ranked(population)
        elite = ranked_population[: config.elite_count]
        elite_sequences = [tuple(record["sequence"]) for record in elite]
        seen = set(population_sequences)
        child_sequences = []
        parent_keys = set()
        attempts = 0
        while len(child_sequences) < config.population_size - len(elite_sequences):
            attempts += 1
            if attempts > config.population_size * 100:
                raise RuntimeError("could not fill full-fitness GA generation")
            parent_a = _tournament(
                population,
                tournament_size=config.tournament_size,
                rng=rng,
            )
            parent_b = _tournament(
                population,
                tournament_size=config.tournament_size,
                rng=rng,
            )
            parent_keys.add(parent_a["candidate_key"])
            parent_keys.add(parent_b["candidate_key"])
            child = (
                ordered_crossover(
                    tuple(parent_a["sequence"]),
                    tuple(parent_b["sequence"]),
                    rng,
                )
                if rng.random() < config.crossover_probability
                else tuple(parent_a["sequence"])
            )
            child = mutate_permutation(
                child,
                rng=rng,
                probability=config.mutation_probability,
                swap_probability=config.swap_probability_given_mutation,
            )
            if child in seen:
                continue
            seen.add(child)
            child_sequences.append(child)
        child_records = store.evaluate(
            [decode(sequence) for sequence in child_sequences],
            generation=generation,
            source="offspring",
        )
        combined = population + child_records
        best_before_local = _maybe_best_feasible(combined)
        local_records = []
        if (
            best_before_local is not None
            and config.local_candidates > 0
            and (
                generation % config.local_period_generations == 0
                or (
                    _maybe_best_feasible(population) is None
                    or fitness_key(best_before_local)
                    < fitness_key(_maybe_best_feasible(population))
                )
            )
        ):
            proposals = _balanced_local_partitions(
                tuple(tuple(route) for route in best_before_local["routes"]),
                uav_count=uav_count,
                route_size=route_size,
                route_proxy_cost=route_proxy_cost,
                max_candidates=config.local_candidates,
                rng=rng,
            )
            local_records = store.evaluate(
                proposals,
                generation=generation,
                source="local",
            )
        combined = combined + local_records
        next_population = _ranked(combined)[: config.population_size]
        elite_keys = {record["candidate_key"] for record in next_population[: config.elite_count]}
        _mark_roles(
            combined,
            parent_keys=parent_keys,
            elite_keys=elite_keys,
            gbest_key=(
                None
                if _maybe_best_feasible(combined) is None
                else _maybe_best_feasible(combined)["candidate_key"]
            ),
        )
        best_after = _maybe_best_feasible(combined)
        best_from_local = _maybe_best_feasible(local_records)
        local_accepted = int(
            best_from_local is not None
            and (
                best_before_local is None
                or fitness_key(best_from_local)
                < fitness_key(best_before_local)
            )
        )
        population_sequences = _unique_sequences(
            [tuple(record["sequence"]) for record in next_population]
        )
        population = next_population
        history.append(
            _history_row(
                generation=generation,
                evaluated_candidates=[*child_records, *local_records],
                final_population=next_population,
                store=store,
                new_full_evaluations=(
                    store.full_evaluations - evaluations_before_generation
                ),
                new_cache_hits=(
                    store.cache_hits - cache_hits_before_generation
                ),
                best=best_after,
                local_attempts=len(local_records),
                local_accepted=local_accepted,
                elapsed_s=time.perf_counter() - started_at,
            )
        )
        if progress_callback is not None:
            progress_callback({"event": "generation", **history[-1]})
        if config.max_full_evaluations is not None and (
            store.full_evaluations >= config.max_full_evaluations
        ):
            termination_reason = "full_evaluation_guard_exhausted"
            break

    best = _maybe_best_feasible(population)
    return FullFitnessResult(
        method="full-fitness-GA",
        best_routes=None if best is None else best["routes"],
        best_inner=best,
        final_population=tuple(population),
        evaluated=tuple(store.records),
        history=tuple(history),
        full_evaluations=store.full_evaluations,
        termination_reason=termination_reason,
        wall_time_s=time.perf_counter() - started_at,
        initial_population_hash=initial_hash,
    )


def run_full_fitness_pso(
    *,
    run_id: str,
    method: str,
    task_ids: Sequence[int],
    coordinates: Mapping[int, Sequence[float]],
    depot_xy: Sequence[float],
    uav_count: int,
    route_size: int,
    seed: int,
    route_proxy_cost: Callable[[Sequence[int]], float],
    evaluate_batch: Callable[[Sequence[Sequence[Sequence[int]]]], list[dict]],
    genetic_config: GeneticConfig,
    config: FullFitnessConfig,
    initial_population: Sequence[Sequence[int]] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> FullFitnessResult:
    config.validate()
    started_at = time.perf_counter()
    rng = random.Random(int(seed) + 9001)
    particles = (
        tuple(tuple(int(task) for task in sequence) for sequence in initial_population)
        if initial_population is not None
        else build_shared_initial_population(
            task_ids=task_ids,
            coordinates=coordinates,
            depot_xy=depot_xy,
            genetic_config=genetic_config,
            seed=seed,
            route_proxy_cost=route_proxy_cost,
        )
    )
    if len(particles) != config.population_size:
        raise ValueError("initial particle count does not match configuration")
    particles = _unique_sequences(particles)
    if len(particles) != config.population_size:
        raise ValueError("shared initial particle pool contains duplicates")
    initial_hash = hashlib.sha256(
        json.dumps(
            [list(sequence) for sequence in particles],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    store = _FullEvaluationStore(
        run_id=run_id,
        method=method,
        seed=seed,
        evaluate_batch=evaluate_batch,
        max_full_evaluations=config.max_full_evaluations,
        progress_callback=progress_callback,
    )

    def decode(sequence):
        return _decode(
            sequence,
            uav_count=uav_count,
            route_size=route_size,
            route_proxy_cost=route_proxy_cost,
        )

    evaluations_before_initial = store.full_evaluations
    cache_hits_before_initial = store.cache_hits
    initial_records = store.evaluate(
        [decode(sequence) for sequence in particles],
        generation=0,
        source="initialization",
    )
    particle_records = initial_records
    pbest_records = list(initial_records)
    gbest_record = min(pbest_records, key=fitness_key)
    _mark_roles(
        initial_records,
        pbest_keys={record["candidate_key"] for record in pbest_records},
        gbest_key=gbest_record["candidate_key"],
    )
    history = [
        _history_row(
            generation=0,
            evaluated_candidates=initial_records,
            final_population=particle_records,
            store=store,
            new_full_evaluations=(
                store.full_evaluations - evaluations_before_initial
            ),
            new_cache_hits=store.cache_hits - cache_hits_before_initial,
            best=_maybe_best_feasible(initial_records),
            local_attempts=0,
            local_accepted=0,
            elapsed_s=time.perf_counter() - started_at,
        )
    ]
    if progress_callback is not None:
        progress_callback({"event": "generation", **history[-1]})
    termination_reason = "generation_limit"

    for generation in range(1, config.generations + 1):
        evaluations_before_generation = store.full_evaluations
        cache_hits_before_generation = store.cache_hits
        inertia = config.pso_w_min + (
            config.pso_w_max - config.pso_w_min
        ) * math.exp(
            -generation / (config.pso_alpha_p * config.generations)
        )
        child_sequences = []
        for index, current in enumerate(particles):
            pbest = tuple(pbest_records[index]["sequence"])
            gbest = tuple(gbest_record["sequence"])
            total = inertia + config.pso_c1 + config.pso_c2
            draw = rng.random() * total if total > 0 else 0.0
            if draw <= inertia:
                parent_two = tuple(reversed(current))
            elif draw <= inertia + config.pso_c1:
                parent_two = pbest
            else:
                parent_two = gbest
            child_sequences.append(ordered_crossover(current, parent_two, rng))
        child_records = store.evaluate(
            [decode(sequence) for sequence in child_sequences],
            generation=generation,
            source="particle",
        )
        particles = list(child_sequences)
        particle_records = child_records
        for index, child in enumerate(child_records):
            if fitness_key(child) < fitness_key(pbest_records[index]):
                pbest_records[index] = child
        previous_gbest = gbest_record
        gbest_record = min(pbest_records, key=fitness_key)

        local_records = []
        best_before_local = gbest_record
        if (
            config.local_candidates > 0
            and (
                gbest_record["candidate_key"] != previous_gbest["candidate_key"]
                or generation % config.pso_n_opt == 0
            )
        ):
            local_sequences = _pso_local_sequences(
                tuple(gbest_record["sequence"]),
                max_candidates=config.local_candidates,
                rng=rng,
            )
            local_records = store.evaluate(
                [decode(sequence) for sequence in local_sequences],
                generation=generation,
                source="2-opt",
            )
            for local in local_records:
                if fitness_key(local) < fitness_key(gbest_record):
                    gbest_record = local
        pbest_keys = {record["candidate_key"] for record in pbest_records}
        _mark_roles(
            [*child_records, *local_records],
            pbest_keys=pbest_keys,
            gbest_key=gbest_record["candidate_key"],
        )
        history.append(
            _history_row(
                generation=generation,
                evaluated_candidates=[*child_records, *local_records],
                final_population=particle_records,
                store=store,
                new_full_evaluations=(
                    store.full_evaluations - evaluations_before_generation
                ),
                new_cache_hits=(
                    store.cache_hits - cache_hits_before_generation
                ),
                best=(
                    gbest_record
                    if gbest_record["status"] == "FEASIBLE"
                    else None
                ),
                local_attempts=len(local_records),
                local_accepted=int(
                    bool(local_records)
                    and (
                        _maybe_best_feasible(local_records) is not None
                        and (
                            best_before_local["status"] != "FEASIBLE"
                            or fitness_key(_maybe_best_feasible(local_records))
                            < fitness_key(best_before_local)
                        )
                    )
                ),
                elapsed_s=time.perf_counter() - started_at,
            )
        )
        if progress_callback is not None:
            progress_callback({"event": "generation", **history[-1]})
        if config.max_full_evaluations is not None and (
            store.full_evaluations >= config.max_full_evaluations
        ):
            termination_reason = "full_evaluation_guard_exhausted"
            break
    history[0]["inertia_weight"] = config.pso_w_max
    for row in history[1:]:
        row["inertia_weight"] = config.pso_w_min + (
            config.pso_w_max - config.pso_w_min
        ) * math.exp(
            -row["generation"] / (config.pso_alpha_p * config.generations)
        )

    best = (
        gbest_record if gbest_record["status"] == "FEASIBLE" else None
    )
    return FullFitnessResult(
        method="full-fitness-PSO",
        best_routes=None if best is None else best["routes"],
        best_inner=best,
        final_population=tuple(particle_records),
        evaluated=tuple(store.records),
        history=tuple(history),
        full_evaluations=store.full_evaluations,
        termination_reason=termination_reason,
        wall_time_s=time.perf_counter() - started_at,
        initial_population_hash=initial_hash,
    )
