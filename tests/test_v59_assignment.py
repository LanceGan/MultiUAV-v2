"""Tests for V5.9 assignment and Split-DP primitives."""

from itertools import combinations
import random

import pytest

from v59.assignment import (
    PartitionCandidate,
    build_additive_cost_table,
    canonical_partition_key,
    deduplicate_partitions,
    initialize_population,
    load_assignment_config,
    mutate_permutation,
    ordered_crossover,
    route_edge_jaccard,
    select_diverse_partitions,
    top_b_split_dp,
    tournament_select,
)


def _exhaustive_partitions(permutation, uav_count, cost_table):
    cuts = combinations(range(1, len(permutation)), uav_count - 1)
    results = []
    for interior in cuts:
        boundaries = (0,) + interior + (len(permutation),)
        cost = sum(
            cost_table[boundaries[index]][boundaries[index + 1] - 1]
            for index in range(uav_count)
        )
        results.append((float(cost), boundaries))
    return sorted(results, key=lambda item: (item[0], item[1]))


def test_top_b_split_matches_exhaustive_small_case():
    permutation = (7, 4, 9, 1, 3, 8)
    cost_table = [
        [((row + 1) * 11 + (column + 2) * 7) % 29 + 1 for column in range(6)]
        for row in range(6)
    ]
    result = top_b_split_dp(permutation, 2, cost_table, top_b=3)
    exhaustive = _exhaustive_partitions(permutation, 2, cost_table)
    assert [(item.proxy_cost, item.cuts) for item in result] == exhaustive[:3]


def test_top_b_split_enforces_exact_route_size():
    permutation = (5, 1, 4, 2, 6, 3)
    cost_table = [
        [float((row + 1) * 10 + column) for column in range(6)]
        for row in range(6)
    ]
    result = top_b_split_dp(
        permutation,
        2,
        cost_table,
        top_b=8,
        route_size=3,
    )
    assert result
    assert all(len(route) == 3 for candidate in result for route in candidate.routes)
    assert all(candidate.cuts == (0, 3, 6) for candidate in result)


@pytest.mark.parametrize(
    "seed,task_count,uav_count",
    [
        (11, 7, 2),
        (12, 8, 3),
        (13, 9, 4),
    ],
)
def test_top_b_split_matches_random_exhaustive_cases(seed, task_count, uav_count):
    rng = random.Random(seed)
    permutation = list(range(1, task_count + 1))
    rng.shuffle(permutation)
    cost_table = [
        [
            rng.randint(1, 100)
            if column >= row
            else 10**9
            for column in range(task_count)
        ]
        for row in range(task_count)
    ]
    result = top_b_split_dp(permutation, uav_count, cost_table, top_b=5)
    exhaustive = _exhaustive_partitions(permutation, uav_count, cost_table)
    assert [(item.proxy_cost, item.cuts) for item in result] == exhaustive[:5]


def test_cost_table_uses_contiguous_route_callback():
    calls = []

    def cost_fn(route):
        calls.append(route)
        return float(sum(route))

    table = build_additive_cost_table((4, 1, 3), cost_fn)
    assert table[0][0] == 4
    assert table[1][2] == 4
    assert table[0][2] == 8
    assert (1, 3) in calls


def test_ordered_crossover_and_mutation_preserve_permutations():
    rng = random.Random(19)
    first = (1, 2, 3, 4, 5, 6, 7, 8)
    second = (8, 6, 4, 2, 7, 5, 3, 1)
    child = ordered_crossover(first, second, rng)
    assert sorted(child) == list(range(1, 9))
    mutated = mutate_permutation(
        child,
        rng=rng,
        probability=1.0,
        swap_probability=0.5,
    )
    assert sorted(mutated) == list(range(1, 9))
    assert mutated != child


def test_canonical_dedup_and_diversity_selection():
    candidates = [
        PartitionCandidate(((1, 2, 3), (4, 5, 6)), 10.0, (0, 3, 6)),
        PartitionCandidate(((4, 5, 6), (1, 2, 3)), 10.0, (0, 3, 6)),
        PartitionCandidate(((1, 3, 5), (2, 4, 6)), 11.0, (0, 3, 6)),
        PartitionCandidate(((1, 2, 6), (3, 4, 5)), 12.0, (0, 3, 6)),
    ]
    unique = deduplicate_partitions(candidates)
    assert len(unique) == 3
    selected = select_diverse_partitions(
        candidates,
        max_count=2,
        shortlist_size=3,
    )
    assert len(selected) == 2
    assert selected[0].proxy_cost == 10.0
    assert route_edge_jaccard(selected[0].routes, selected[1].routes) > 0


def test_initial_population_is_seeded_and_complete():
    task_ids = tuple(range(1, 13))
    coordinates = {
        task_id: (
            200.0 + 300.0 * ((task_id - 1) % 4),
            300.0 + 350.0 * ((task_id - 1) // 4),
        )
        for task_id in task_ids
    }
    config = load_assignment_config()
    first = initialize_population(
        task_ids,
        coordinates=coordinates,
        depot_xy=(2000.0, 1700.0),
        config=config,
        seed=20261204,
    )
    second = initialize_population(
        task_ids,
        coordinates=coordinates,
        depot_xy=(2000.0, 1700.0),
        config=config,
        seed=20261204,
    )
    assert first == second
    assert len(first) == config.population_size
    assert len(set(first)) == len(first)
    assert all(sorted(permutation) == list(task_ids) for permutation in first)


def test_tournament_select_is_deterministic():
    scored = [
        ((1, 2, 3), 5.0),
        ((1, 3, 2), 4.0),
        ((2, 1, 3), 3.0),
        ((2, 3, 1), 2.0),
    ]
    first = tournament_select(scored, tournament_size=3, rng=random.Random(77))
    second = tournament_select(scored, tournament_size=3, rng=random.Random(77))
    assert first == second
