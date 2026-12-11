"""Native Cao EEAP-PSO adapted from one UAV/multiple trips to U UAVs.

The paper optimizes one global visitation sequence and decodes it into
payload-feasible trips with dynamic programming. The current V5.9 protocol
permits no cross-UAV task migration and requires exactly six tasks per UAV.
Therefore one paper "trip" maps to one current UAV route, and a global
sequence is decoded into ``U`` consecutive six-task blocks.

Unlike the earlier budget-matched baseline, this implementation follows the
paper's algorithm flow:

* one nearest-neighbour particle and ``Np - 1`` random particles;
* all particles are evaluated in every iteration;
* pBest/gBest use the MCO-A* route-energy matrix;
* dynamic inertia, Eq. (62) parent selection and OX crossover;
* periodic/new-gBest 2-opt refinement until no further matrix improvement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Mapping, Sequence

from .assignment import ordered_crossover
from .cao_mcoa import CaoMCOALeg


@dataclass(frozen=True)
class CaoEEAPPSOConfig:
    particles: int = 50
    iterations: int = 100
    n_opt: int = 20
    w_max: float = 1.2
    w_min: float = 0.3
    alpha_p: float = 0.2
    c1: float = 0.8
    c2: float = 2.2

    def validate(self) -> None:
        if self.particles < 2:
            raise ValueError("EEAP-PSO requires at least two particles")
        if self.iterations < 1:
            raise ValueError("EEAP-PSO iterations must be positive")
        if self.n_opt < 1:
            raise ValueError("EEAP-PSO Nopt must be positive")
        if not 0.0 <= self.w_min <= self.w_max:
            raise ValueError("invalid EEAP-PSO inertia bounds")
        if self.alpha_p <= 0 or self.c1 < 0 or self.c2 < 0:
            raise ValueError("invalid EEAP-PSO learning parameters")


@dataclass(frozen=True)
class CaoEEAPPSOResult:
    best_sequence: tuple[int, ...]
    best_routes: tuple[tuple[int, ...], ...]
    best_energy_J: float
    population: tuple[tuple[int, ...], ...]
    pbest_sequences: tuple[tuple[int, ...], ...]
    pbest_energies_J: tuple[float, ...]
    history: tuple[dict, ...]
    wall_time_s: float
    matrix_evaluations: int
    two_opt_neighbor_evaluations: int
    two_opt_accepted: int


def _block_routes(
    sequence: Sequence[int],
    *,
    uav_count: int,
    route_size: int,
) -> tuple[tuple[int, ...], ...]:
    if len(sequence) != uav_count * route_size:
        raise ValueError("sequence length does not match U x route_size")
    return tuple(
        tuple(int(task) for task in sequence[index : index + route_size])
        for index in range(0, len(sequence), route_size)
    )


def _route_matrix_energy(
    sequence: Sequence[int],
    *,
    uav_count: int,
    route_size: int,
    matrix: Mapping[tuple[int, int], CaoMCOALeg],
    energy_per_m: float,
) -> tuple[float, tuple[tuple[int, ...], ...]]:
    routes = _block_routes(
        sequence,
        uav_count=uav_count,
        route_size=route_size,
    )
    total_energy = 0.0
    for route in routes:
        previous = 0
        legs = [*route, 0]
        for task_id in legs:
            leg = matrix.get((previous, int(task_id)))
            if leg is None or not leg.feasible:
                return math.inf, routes
            total_energy += float(leg.length_m) * float(energy_per_m)
            previous = int(task_id)
    return float(total_energy), routes


def _nearest_neighbour_sequence(
    task_ids: Sequence[int],
    *,
    matrix: Mapping[tuple[int, int], CaoMCOALeg],
) -> tuple[int, ...]:
    remaining = set(int(task_id) for task_id in task_ids)
    current = 0
    sequence = []
    while remaining:
        task_id = min(
            remaining,
            key=lambda value: (
                (
                    math.inf
                    if (current, value) not in matrix
                    or not matrix[(current, value)].feasible
                    else float(matrix[(current, value)].length_m)
                ),
                value,
            ),
        )
        sequence.append(int(task_id))
        remaining.remove(task_id)
        current = int(task_id)
    return tuple(sequence)


def _initial_population(
    task_ids: Sequence[int],
    *,
    particles: int,
    matrix: Mapping[tuple[int, int], CaoMCOALeg],
    rng: random.Random,
) -> tuple[tuple[int, ...], ...]:
    first = _nearest_neighbour_sequence(task_ids, matrix=matrix)
    population = [first]
    seen = {first}
    basis = [int(task_id) for task_id in task_ids]
    while len(population) < particles:
        candidate = list(basis)
        rng.shuffle(candidate)
        sequence = tuple(candidate)
        if sequence in seen:
            continue
        population.append(sequence)
        seen.add(sequence)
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
    draw = rng.random() * (inertia + c1 + c2)
    if draw <= inertia:
        return tuple(reversed(current))
    if draw <= inertia + c1:
        return personal_best
    return global_best


def _two_opt_improvement(
    sequence: tuple[int, ...],
    *,
    uav_count: int,
    route_size: int,
    matrix: Mapping[tuple[int, int], CaoMCOALeg],
    energy_per_m: float,
) -> tuple[tuple[int, ...], float, int, int]:
    """Run 2-opt until local convergence on the MCO-A* route matrix."""
    current = sequence
    current_energy, _routes = _route_matrix_energy(
        current,
        uav_count=uav_count,
        route_size=route_size,
        matrix=matrix,
        energy_per_m=energy_per_m,
    )
    neighbor_evaluations = 0
    accepted = 0
    while True:
        best_sequence = current
        best_energy = current_energy
        for left in range(len(current) - 1):
            for right in range(left + 1, len(current)):
                candidate = (
                    current[:left]
                    + tuple(reversed(current[left : right + 1]))
                    + current[right + 1 :]
                )
                if candidate == current:
                    continue
                neighbor_evaluations += 1
                energy, _candidate_routes = _route_matrix_energy(
                    candidate,
                    uav_count=uav_count,
                    route_size=route_size,
                    matrix=matrix,
                    energy_per_m=energy_per_m,
                )
                if energy < best_energy - 1e-9:
                    best_sequence = candidate
                    best_energy = energy
        if best_sequence == current:
            break
        current = best_sequence
        current_energy = best_energy
        accepted += 1
    return current, current_energy, neighbor_evaluations, accepted


def run_native_cao_eeap_pso(
    *,
    task_ids: Sequence[int],
    uav_count: int,
    route_size: int,
    matrix: Mapping[tuple[int, int], CaoMCOALeg],
    energy_per_m: float,
    seed: int,
    config: CaoEEAPPSOConfig,
    progress_callback=None,
) -> CaoEEAPPSOResult:
    """Run the Cao EEAP-PSO flow on the multi-UAV fixed-six adaptation."""
    config.validate()
    task_ids = tuple(int(task_id) for task_id in task_ids)
    if len(task_ids) != uav_count * route_size:
        raise ValueError("task count must equal U x route_size")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("task ids must be unique")
    started_at = time.perf_counter()
    rng = random.Random(int(seed) + 44)
    population = list(
        _initial_population(
            task_ids,
            particles=config.particles,
            matrix=matrix,
            rng=rng,
        )
    )
    population_energies = []
    matrix_evaluations = 0
    for sequence in population:
        energy, _routes = _route_matrix_energy(
            sequence,
            uav_count=uav_count,
            route_size=route_size,
            matrix=matrix,
            energy_per_m=energy_per_m,
        )
        population_energies.append(energy)
        matrix_evaluations += 1
    pbest_sequences = list(population)
    pbest_energies = list(population_energies)
    gbest_index = min(
        range(config.particles),
        key=lambda index: (pbest_energies[index], pbest_sequences[index]),
    )
    gbest_sequence = pbest_sequences[gbest_index]
    gbest_energy = pbest_energies[gbest_index]
    history: list[dict] = [
        {
            "iteration": 0,
            "inertia_weight": config.w_max,
            "particles_evaluated": config.particles,
            "matrix_evaluations": matrix_evaluations,
            "new_global_best": True,
            "two_opt_triggered": False,
            "two_opt_neighbor_evaluations": 0,
            "two_opt_accepted": 0,
            "population_unique": len(set(population)),
            "population_duplicate_rate": (
                1.0 - len(set(population)) / len(population)
            ),
            "best_energy_J": gbest_energy,
            "elapsed_s": time.perf_counter() - started_at,
        }
    ]
    if progress_callback is not None:
        progress_callback({"event": "iteration", **history[-1]})

    two_opt_neighbor_evaluations = 0
    two_opt_accepted = 0
    for iteration in range(1, config.iterations + 1):
        inertia = config.w_min + (
            config.w_max - config.w_min
        ) * math.exp(
            -iteration / (config.alpha_p * config.iterations)
        )
        new_global_best = False
        for index, current in enumerate(population):
            parent_two = _second_parent(
                current=current,
                personal_best=pbest_sequences[index],
                global_best=gbest_sequence,
                inertia=inertia,
                c1=config.c1,
                c2=config.c2,
                rng=rng,
            )
            child = ordered_crossover(current, parent_two, rng)
            energy, _routes = _route_matrix_energy(
                child,
                uav_count=uav_count,
                route_size=route_size,
                matrix=matrix,
                energy_per_m=energy_per_m,
            )
            matrix_evaluations += 1
            population[index] = child
            population_energies[index] = energy
            if energy < pbest_energies[index] - 1e-9:
                pbest_sequences[index] = child
                pbest_energies[index] = energy
                if energy < gbest_energy - 1e-9:
                    gbest_sequence = child
                    gbest_energy = energy
                    new_global_best = True

        two_opt_triggered = bool(
            iteration % config.n_opt == 0 or new_global_best
        )
        iteration_neighbors = 0
        iteration_accepted = 0
        if two_opt_triggered:
            for index in range(config.particles):
                (
                    refined,
                    refined_energy,
                    neighbor_evaluations,
                    accepted_rounds,
                ) = _two_opt_improvement(
                    pbest_sequences[index],
                    uav_count=uav_count,
                    route_size=route_size,
                    matrix=matrix,
                    energy_per_m=energy_per_m,
                )
                iteration_neighbors += neighbor_evaluations
                iteration_accepted += accepted_rounds
                two_opt_neighbor_evaluations += neighbor_evaluations
                two_opt_accepted += accepted_rounds
                if refined_energy < pbest_energies[index] - 1e-9:
                    pbest_sequences[index] = refined
                    pbest_energies[index] = refined_energy
                if refined_energy < gbest_energy - 1e-9:
                    gbest_sequence = refined
                    gbest_energy = refined_energy
                    new_global_best = True

        history.append(
            {
                "iteration": iteration,
                "inertia_weight": inertia,
                "particles_evaluated": config.particles,
                "matrix_evaluations": matrix_evaluations,
                "new_global_best": new_global_best,
                "two_opt_triggered": two_opt_triggered,
                "two_opt_neighbor_evaluations": iteration_neighbors,
                "two_opt_accepted": iteration_accepted,
                "population_unique": len(set(population)),
                "population_duplicate_rate": (
                    1.0 - len(set(population)) / len(population)
                ),
                "best_energy_J": gbest_energy,
                "elapsed_s": time.perf_counter() - started_at,
            }
        )
        if progress_callback is not None:
            progress_callback({"event": "iteration", **history[-1]})

    final_routes = _block_routes(
        gbest_sequence,
        uav_count=uav_count,
        route_size=route_size,
    )
    return CaoEEAPPSOResult(
        best_sequence=tuple(gbest_sequence),
        best_routes=final_routes,
        best_energy_J=float(gbest_energy),
        population=tuple(population),
        pbest_sequences=tuple(pbest_sequences),
        pbest_energies_J=tuple(pbest_energies),
        history=tuple(history),
        wall_time_s=time.perf_counter() - started_at,
        matrix_evaluations=matrix_evaluations,
        two_opt_neighbor_evaluations=two_opt_neighbor_evaluations,
        two_opt_accepted=two_opt_accepted,
    )
