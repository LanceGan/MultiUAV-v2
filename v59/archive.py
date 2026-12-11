"""Feasible-elite archive and hard shared-budget counters for V5.9."""

from __future__ import annotations

from dataclasses import dataclass

from .assignment import canonical_partition_key, route_edge_jaccard


@dataclass(frozen=True)
class FeasibleElite:
    routes: tuple[tuple[int, ...], ...]
    energy_J: float
    inner_result: dict


class FeasibleArchive:
    def __init__(self, capacity: int = 3):
        if capacity < 1:
            raise ValueError("archive capacity must be positive")
        self.capacity = int(capacity)
        self._elites: tuple[FeasibleElite, ...] = ()

    @property
    def best(self) -> FeasibleElite | None:
        return self._elites[0] if self._elites else None

    @property
    def elites(self) -> tuple[FeasibleElite, ...]:
        return self._elites

    def update(
        self,
        routes,
        inner_result: dict,
    ) -> bool:
        if inner_result.get("status") != "FEASIBLE":
            return False
        if "energy_J" not in inner_result:
            raise ValueError("feasible result must include energy_J")
        routes = tuple(tuple(int(value) for value in route) for route in routes)
        candidate = FeasibleElite(
            routes=routes,
            energy_J=float(inner_result["energy_J"]),
            inner_result=inner_result,
        )
        by_key = {
            canonical_partition_key(elite.routes): elite
            for elite in self._elites
        }
        key = canonical_partition_key(routes)
        current = by_key.get(key)
        if current is None or (
            candidate.energy_J,
            candidate.routes,
        ) < (
            current.energy_J,
            current.routes,
        ):
            by_key[key] = candidate
        pool = list(by_key.values())
        if not pool:
            self._elites = ()
            return False
        ordered = sorted(pool, key=lambda item: (item.energy_J, item.routes))
        selected = [ordered[0]]
        while len(selected) < min(self.capacity, len(ordered)):
            remaining = [item for item in ordered[1:] if item not in selected]
            if not remaining:
                break
            candidate = min(
                remaining,
                key=lambda item: (
                    -max(
                        route_edge_jaccard(item.routes, chosen.routes)
                        for chosen in selected
                    ),
                    item.energy_J,
                    item.routes,
                ),
            )
            selected.append(candidate)
        new_elites = tuple(selected)
        changed = new_elites != self._elites
        self._elites = new_elites
        return changed

    def snapshot(self) -> list[dict]:
        return [
            {
                "routes": [list(route) for route in elite.routes],
                "energy_J": elite.energy_J,
            }
            for elite in self._elites
        ]


class SharedBudget:
    def __init__(
        self,
        *,
        max_inner_calls: int = 60,
        max_allocation_attempts: int = 40,
    ):
        if max_inner_calls < 0 or max_allocation_attempts < 0:
            raise ValueError("budget limits must be nonnegative")
        self.max_inner_calls = int(max_inner_calls)
        self.max_allocation_attempts = int(max_allocation_attempts)
        self.inner_calls = 0
        self.allocation_attempts = 0

    def reserve_inner_call(self) -> bool:
        if self.inner_calls >= self.max_inner_calls:
            return False
        self.inner_calls += 1
        return True

    def reserve_allocation_attempt(self) -> bool:
        if self.allocation_attempts >= self.max_allocation_attempts:
            return False
        self.allocation_attempts += 1
        return True

    def snapshot(self) -> dict:
        return {
            "inner_calls": self.inner_calls,
            "max_inner_calls": self.max_inner_calls,
            "allocation_attempts": self.allocation_attempts,
            "max_allocation_attempts": self.max_allocation_attempts,
        }
