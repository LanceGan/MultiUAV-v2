from __future__ import annotations

import pytest

from v59.equal_block import (
    EQUAL_BLOCK_OPERATORS,
    decode_equal_blocks,
    encode_routes_to_permutation,
    generate_equal_block_proposals,
)


def _assert_valid_partition(routes, expected_size: int) -> None:
    assert len({len(route) for route in routes}) == 1
    assert all(len(route) == expected_size for route in routes)
    flat = [task for route in routes for task in route]
    assert len(flat) == len(set(flat))
    assert sorted(flat) == list(range(1, len(flat) + 1))


def test_decode_equal_blocks_jointly_represents_assignment_and_order():
    permutation = (7, 12, 1, 4, 5, 9, 3, 2, 11, 8, 6, 10)
    routes = decode_equal_blocks(permutation, 2)

    assert routes == ((7, 12, 1, 4, 5, 9), (3, 2, 11, 8, 6, 10))
    assert encode_routes_to_permutation(routes) == permutation


@pytest.mark.parametrize(
    "permutation,uav_count,message",
    [
        ((1, 2, 3), 2, "divisible"),
        ((1, 2, 2, 3), 2, "unique"),
        ((), 2, "nonempty"),
        ((1, 2), 0, "positive"),
    ],
)
def test_decode_rejects_invalid_inputs(permutation, uav_count, message):
    with pytest.raises(ValueError, match=message):
        decode_equal_blocks(permutation, uav_count)


def test_encode_rejects_unequal_or_invalid_routes():
    with pytest.raises(ValueError, match="equal task counts"):
        encode_routes_to_permutation(((1, 2, 3), (4, 5)))
    with pytest.raises(ValueError, match="exactly once"):
        encode_routes_to_permutation(((1, 2, 3), (3, 4, 5)))
    with pytest.raises(ValueError, match="nonempty"):
        encode_routes_to_permutation(((1, 2, 3), ()))


def test_all_operators_preserve_tasks_and_equal_counts():
    routes = ((1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12))

    for operator in EQUAL_BLOCK_OPERATORS:
        proposals = generate_equal_block_proposals(
            routes,
            operators=(operator,),
        )
        assert proposals
        for proposal in proposals:
            assert proposal.operator == operator
            _assert_valid_partition(proposal.routes, 6)


def test_paired_relocate_changes_membership_without_changing_route_sizes():
    routes = ((1, 2), (3, 4))
    proposals = generate_equal_block_proposals(
        routes,
        operators=("paired-relocate",),
    )

    assert proposals
    assert all(len(proposal.routes[0]) == 2 for proposal in proposals)
    assert all(len(proposal.routes[1]) == 2 for proposal in proposals)
    assert any(
        set(proposal.routes[0]) != {1, 2}
        for proposal in proposals
    )


def test_generation_is_deterministic_and_respects_max_count():
    routes = ((1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12))

    first = generate_equal_block_proposals(routes)
    second = generate_equal_block_proposals(routes)
    limited = generate_equal_block_proposals(routes, max_count=5)

    assert first == second
    assert limited == first[:5]
    assert tuple(proposal.canonical_key for proposal in first) == tuple(
        sorted({proposal.canonical_key for proposal in first})
    )
