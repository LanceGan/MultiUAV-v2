"""Equal-size task-block decoding and deterministic local neighborhoods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .assignment import Route, canonical_partition_key


EQUAL_BLOCK_OPERATORS = (
    "2-opt",
    "swap",
    "paired-relocate",
    "2-opt*",
)


@dataclass(frozen=True)
class EqualBlockProposal:
    routes: tuple[Route, ...]
    operator: str
    description: str

    @property
    def canonical_key(self) -> tuple[Route, ...]:
        return canonical_partition_key(self.routes)


def _normalize_routes(routes: Sequence[Sequence[int]]) -> tuple[Route, ...]:
    normalized = tuple(
        tuple(int(task_id) for task_id in route) for route in routes
    )
    if not normalized or any(not route for route in normalized):
        raise ValueError("routes must be nonempty")
    sizes = {len(route) for route in normalized}
    if len(sizes) != 1:
        raise ValueError("all routes must have equal task counts")
    flat = [task_id for route in normalized for task_id in route]
    if len(flat) != len(set(flat)):
        raise ValueError("each task must occur exactly once")
    return normalized


def decode_equal_blocks(
    permutation: Sequence[int],
    uav_count: int,
) -> tuple[Route, ...]:
    """Split a complete task permutation into equal consecutive UAV blocks."""
    if uav_count < 1:
        raise ValueError("uav_count must be positive")
    permutation = tuple(int(task_id) for task_id in permutation)
    if not permutation:
        raise ValueError("permutation must be nonempty")
    if len(permutation) % uav_count:
        raise ValueError("task count must be divisible by uav_count")
    if len(set(permutation)) != len(permutation):
        raise ValueError("permutation tasks must be unique")
    block_size = len(permutation) // uav_count
    return tuple(
        permutation[index * block_size : (index + 1) * block_size]
        for index in range(uav_count)
    )


def encode_routes_to_permutation(routes: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Flatten an equal-size route partition into the unique ordered permutation."""
    normalized = _normalize_routes(routes)
    return tuple(task_id for route in normalized for task_id in route)


def _two_opt(routes: tuple[Route, ...]) -> Iterable[EqualBlockProposal]:
    for route_index, route in enumerate(routes):
        for left in range(len(route) - 1):
            for right in range(left + 1, len(route)):
                changed = list(route)
                changed[left : right + 1] = reversed(changed[left : right + 1])
                candidate = list(routes)
                candidate[route_index] = tuple(changed)
                yield EqualBlockProposal(
                    routes=tuple(candidate),
                    operator="2-opt",
                    description=(
                        f"reverse route {route_index} positions "
                        f"{left}:{right + 1}"
                    ),
                )


def _cross_swap(routes: tuple[Route, ...]) -> Iterable[EqualBlockProposal]:
    for first_index in range(len(routes)):
        for second_index in range(first_index + 1, len(routes)):
            first = routes[first_index]
            second = routes[second_index]
            for first_task_index, first_task in enumerate(first):
                for second_task_index, second_task in enumerate(second):
                    changed_first = list(first)
                    changed_second = list(second)
                    changed_first[first_task_index] = second_task
                    changed_second[second_task_index] = first_task
                    candidate = list(routes)
                    candidate[first_index] = tuple(changed_first)
                    candidate[second_index] = tuple(changed_second)
                    yield EqualBlockProposal(
                        routes=tuple(candidate),
                        operator="swap",
                        description=(
                            f"swap route {first_index} position {first_task_index} "
                            f"with route {second_index} position {second_task_index}"
                        ),
                    )


def _paired_relocate(
    routes: tuple[Route, ...],
) -> Iterable[EqualBlockProposal]:
    """Exchange one task from each route while preserving equal route sizes."""
    for first_index in range(len(routes)):
        for second_index in range(first_index + 1, len(routes)):
            first = routes[first_index]
            second = routes[second_index]
            for first_task_index, first_task in enumerate(first):
                for second_task_index, second_task in enumerate(second):
                    first_remaining = (
                        first[:first_task_index] + first[first_task_index + 1 :]
                    )
                    second_remaining = (
                        second[:second_task_index] + second[second_task_index + 1 :]
                    )
                    for first_insertion in range(len(first_remaining) + 1):
                        changed_first = (
                            first_remaining[:first_insertion]
                            + (second_task,)
                            + first_remaining[first_insertion:]
                        )
                        for second_insertion in range(len(second_remaining) + 1):
                            changed_second = (
                                second_remaining[:second_insertion]
                                + (first_task,)
                                + second_remaining[second_insertion:]
                            )
                            candidate = list(routes)
                            candidate[first_index] = changed_first
                            candidate[second_index] = changed_second
                            yield EqualBlockProposal(
                                routes=tuple(candidate),
                                operator="paired-relocate",
                                description=(
                                    f"exchange route {first_index} task position "
                                    f"{first_task_index} with route {second_index} "
                                    f"task position {second_task_index}; "
                                    f"insert at {first_insertion}/{second_insertion}"
                                ),
                            )


def _two_opt_star(routes: tuple[Route, ...]) -> Iterable[EqualBlockProposal]:
    """Exchange equal-length suffixes while preserving each route size."""
    route_size = len(routes[0])
    for first_index in range(len(routes)):
        for second_index in range(first_index + 1, len(routes)):
            first = routes[first_index]
            second = routes[second_index]
            for cut in range(1, route_size):
                changed_first = first[:cut] + second[cut:]
                changed_second = second[:cut] + first[cut:]
                candidate = list(routes)
                candidate[first_index] = changed_first
                candidate[second_index] = changed_second
                yield EqualBlockProposal(
                    routes=tuple(candidate),
                    operator="2-opt*",
                    description=(
                        f"exchange equal suffixes after cut {cut} between "
                        f"routes {first_index} and {second_index}"
                    ),
                )


_GENERATORS = {
    "2-opt": _two_opt,
    "swap": _cross_swap,
    "paired-relocate": _paired_relocate,
    "2-opt*": _two_opt_star,
}


def generate_equal_block_proposals(
    routes: Sequence[Sequence[int]],
    *,
    operators: Sequence[str] = EQUAL_BLOCK_OPERATORS,
    max_count: int | None = None,
) -> tuple[EqualBlockProposal, ...]:
    """Return deterministic, deduplicated equal-count local proposals."""
    base_routes = _normalize_routes(routes)
    unknown = set(operators) - set(_GENERATORS)
    if unknown:
        raise ValueError("unknown equal-block operators: %r" % sorted(unknown))
    if max_count is not None and max_count < 0:
        raise ValueError("max_count must be nonnegative")
    if max_count == 0:
        return ()

    base_key = canonical_partition_key(base_routes)
    unique: dict[tuple[Route, ...], EqualBlockProposal] = {}
    for operator in operators:
        for proposal in _GENERATORS[operator](base_routes):
            if proposal.canonical_key == base_key:
                continue
            unique.setdefault(proposal.canonical_key, proposal)

    ordered = sorted(
        unique.values(),
        key=lambda item: (
            item.canonical_key,
            item.routes,
            item.operator,
            item.description,
        ),
    )
    if max_count is not None:
        ordered = ordered[:max_count]
    return tuple(ordered)
