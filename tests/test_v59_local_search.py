"""Tests for V5.9 deterministic local route proposals."""

from v59.local_search import LOCAL_OPERATORS, generate_local_proposals


def _proxy(route):
    return float(sum(task_id * task_id for task_id in route))


def test_all_local_operators_preserve_tasks_and_nonempty_routes():
    routes = ((1, 2, 3), (4, 5, 6))
    proposals = generate_local_proposals(
        routes,
        cost_fn=_proxy,
        max_count=1000,
    )
    assert {proposal.operator for proposal in proposals} == set(LOCAL_OPERATORS)
    for proposal in proposals:
        assert all(proposal.routes)
        flat = [task_id for route in proposal.routes for task_id in route]
        assert sorted(flat) == [1, 2, 3, 4, 5, 6]


def test_local_proposals_do_not_mutate_input():
    routes = ((1, 2, 3), (4, 5, 6))
    original = tuple(tuple(route) for route in routes)
    _ = generate_local_proposals(routes, cost_fn=_proxy, max_count=20)
    assert routes == original


def test_local_proposals_are_deduplicated_and_ranked():
    routes = ((1, 2, 3), (4, 5, 6))
    proposals = generate_local_proposals(
        routes,
        cost_fn=_proxy,
        max_count=100,
    )
    canonical = [proposal.canonical_key for proposal in proposals]
    assert len(canonical) == len(set(canonical))
    costs = [proposal.proxy_cost for proposal in proposals]
    assert costs == sorted(costs)


def test_local_proposals_are_deterministic_and_capped():
    routes = ((1, 2, 3, 4), (5, 6, 7, 8))
    first = generate_local_proposals(routes, cost_fn=_proxy, max_count=7)
    second = generate_local_proposals(routes, cost_fn=_proxy, max_count=7)
    assert first == second
    assert len(first) == 7


def test_selected_operator_can_be_limited():
    routes = ((1, 2, 3), (4, 5, 6))
    proposals = generate_local_proposals(
        routes,
        cost_fn=_proxy,
        max_count=20,
        operators=("swap",),
    )
    assert proposals
    assert {proposal.operator for proposal in proposals} == {"swap"}


def test_exact_route_size_filters_relocate_and_keeps_equal_counts():
    routes = ((1, 2, 3), (4, 5, 6))
    proposals = generate_local_proposals(
        routes,
        cost_fn=_proxy,
        max_count=100,
        route_size=3,
    )
    assert proposals
    assert all(len(route) == 3 for item in proposals for route in item.routes)
    assert all(item.operator != "relocate" for item in proposals)
