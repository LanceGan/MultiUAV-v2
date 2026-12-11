"""Deterministic local-neighborhood generation for V5.9 route partitions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence

from .assignment import Route, RouteCostFn, canonical_partition_key


LOCAL_OPERATORS = ("2-opt", "relocate", "swap", "2-opt*")


@dataclass(frozen=True)
class LocalProposal:
    routes: tuple[Route, ...]
    proxy_cost: float
    cuts: tuple[int, ...]
    operator: str

    @property
    def canonical_key(self) -> tuple[Route, ...]:
        return canonical_partition_key(self.routes)


def _normalize_routes(routes: Sequence[Sequence[int]]) -> tuple[Route, ...]:
    normalized = tuple(
        tuple(int(task_id) for task_id in route) for route in routes
    )
    if not normalized or any(len(route) == 0 for route in normalized):
        raise ValueError("all routes must be nonempty")
    flat = [task_id for route in normalized for task_id in route]
    if len(flat) != len(set(flat)):
        raise ValueError("each task must occur exactly once")
    return normalized


def _cuts(routes: Sequence[Route]) -> tuple[int, ...]:
    cuts = []
    total = 0
    for route in routes:
        total += len(route)
        cuts.append(total)
    return tuple(cuts)


def _proposal(
    routes: Sequence[Sequence[int]],
    *,
    cost_fn: RouteCostFn,
    operator: str,
) -> LocalProposal | None:
    normalized = _normalize_routes(routes)
    costs = [float(cost_fn(route)) for route in normalized]
    if not all(math.isfinite(value) for value in costs):
        return None
    return LocalProposal(
        routes=normalized,
        proxy_cost=float(sum(costs)),
        cuts=_cuts(normalized),
        operator=operator,
    )


def _two_opt(routes: tuple[Route, ...]) -> Iterable[tuple[Route, ...]]:
    for route_index, route in enumerate(routes):
        for left in range(len(route) - 1):
            for right in range(left + 1, len(route)):
                changed = list(route)
                changed[left : right + 1] = reversed(changed[left : right + 1])
                candidate = list(routes)
                candidate[route_index] = tuple(changed)
                yield tuple(candidate)


def _relocate(routes: tuple[Route, ...]) -> Iterable[tuple[Route, ...]]:
    for source_index, source in enumerate(routes):
        if len(source) <= 1:
            continue
        for task_index, task_id in enumerate(source):
            remaining = source[:task_index] + source[task_index + 1 :]
            for target_index, target in enumerate(routes):
                if target_index == source_index:
                    continue
                for insertion in range(len(target) + 1):
                    candidate = list(routes)
                    candidate[source_index] = remaining
                    candidate[target_index] = (
                        target[:insertion] + (task_id,) + target[insertion:]
                    )
                    yield tuple(candidate)


def _swap(routes: tuple[Route, ...]) -> Iterable[tuple[Route, ...]]:
    for first_route_index in range(len(routes)):
        for second_route_index in range(first_route_index + 1, len(routes)):
            first_route = routes[first_route_index]
            second_route = routes[second_route_index]
            for first_task_index, first_task in enumerate(first_route):
                for second_task_index, second_task in enumerate(second_route):
                    changed_first = list(first_route)
                    changed_second = list(second_route)
                    changed_first[first_task_index] = second_task
                    changed_second[second_task_index] = first_task
                    candidate = list(routes)
                    candidate[first_route_index] = tuple(changed_first)
                    candidate[second_route_index] = tuple(changed_second)
                    yield tuple(candidate)


def _two_opt_star(routes: tuple[Route, ...]) -> Iterable[tuple[Route, ...]]:
    for first_route_index in range(len(routes)):
        for second_route_index in range(first_route_index + 1, len(routes)):
            first_route = routes[first_route_index]
            second_route = routes[second_route_index]
            for first_cut in range(1, len(first_route)):
                for second_cut in range(1, len(second_route)):
                    candidate = list(routes)
                    candidate[first_route_index] = (
                        first_route[:first_cut] + second_route[second_cut:]
                    )
                    candidate[second_route_index] = (
                        second_route[:second_cut] + first_route[first_cut:]
                    )
                    yield tuple(candidate)


_GENERATORS: dict[str, Callable[[tuple[Route, ...]], Iterable[tuple[Route, ...]]]] = {
    "2-opt": _two_opt,
    "relocate": _relocate,
    "swap": _swap,
    "2-opt*": _two_opt_star,
}


def generate_local_proposals(
    routes: Sequence[Sequence[int]],
    *,
    cost_fn: RouteCostFn,
    max_count: int,
    operators: Sequence[str] = LOCAL_OPERATORS,
    route_size: int | None = None,
) -> tuple[LocalProposal, ...]:
    """Return ranked, deduplicated local proposals without mutating ``routes``."""
    if max_count < 0:
        raise ValueError("max_count must be nonnegative")
    base_routes = _normalize_routes(routes)
    unknown = set(operators) - set(_GENERATORS)
    if unknown:
        raise ValueError("unknown local operators: %r" % sorted(unknown))
    if max_count == 0:
        return ()
    if route_size is not None:
        if route_size < 1:
            raise ValueError("route_size must be positive")
        if any(len(route) != route_size for route in base_routes):
            raise ValueError("input routes do not satisfy route_size")

    best_by_partition: dict[tuple[Route, ...], LocalProposal] = {}
    for operator in operators:
        for candidate_routes in _GENERATORS[operator](base_routes):
            proposal = _proposal(
                candidate_routes,
                cost_fn=cost_fn,
                operator=operator,
            )
            if proposal is None:
                continue
            if route_size is not None and any(
                len(route) != route_size for route in proposal.routes
            ):
                continue
            current = best_by_partition.get(proposal.canonical_key)
            if current is None or (
                proposal.proxy_cost,
                proposal.operator,
                proposal.routes,
            ) < (
                current.proxy_cost,
                current.operator,
                current.routes,
            ):
                best_by_partition[proposal.canonical_key] = proposal

    ranked = sorted(
        best_by_partition.values(),
        key=lambda item: (
            item.proxy_cost,
            item.canonical_key,
            item.routes,
            item.operator,
        ),
    )
    return tuple(ranked[:max_count])
