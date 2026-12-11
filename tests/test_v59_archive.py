"""Tests for feasible archive and shared budget controls."""

from v59.archive import FeasibleArchive, SharedBudget


def test_archive_rejects_infeasible_and_preserves_best():
    archive = FeasibleArchive(capacity=3)
    assert archive.update(((1, 2), (3, 4)), {"status": "INFEASIBLE"}) is False
    assert archive.update(
        ((1, 2), (3, 4)),
        {"status": "FEASIBLE", "energy_J": 20.0},
    )
    assert archive.update(
        ((2, 1), (3, 4)),
        {"status": "FEASIBLE", "energy_J": 10.0},
    )
    assert archive.best is not None
    assert archive.best.energy_J == 10.0
    assert archive.update(
        ((1, 2), (3, 4)),
        {"status": "INFEASIBLE", "energy_J": 1.0},
    ) is False
    assert archive.best.energy_J == 10.0


def test_archive_deduplicates_and_keeps_diverse_alternatives():
    archive = FeasibleArchive(capacity=2)
    archive.update(((1, 2, 3), (4, 5, 6)), {"status": "FEASIBLE", "energy_J": 9.0})
    archive.update(((1, 2, 3), (4, 5, 6)), {"status": "FEASIBLE", "energy_J": 8.0})
    archive.update(((1, 4, 5), (2, 3, 6)), {"status": "FEASIBLE", "energy_J": 10.0})
    assert len(archive.elites) == 2
    assert archive.best.energy_J == 8.0
    assert archive.elites[1].energy_J == 10.0


def test_shared_budget_refuses_overrun():
    budget = SharedBudget(max_inner_calls=2, max_allocation_attempts=1)
    assert budget.reserve_inner_call()
    assert budget.reserve_inner_call()
    assert not budget.reserve_inner_call()
    assert budget.reserve_allocation_attempt()
    assert not budget.reserve_allocation_attempt()
    assert budget.snapshot() == {
        "inner_calls": 2,
        "max_inner_calls": 2,
        "allocation_attempts": 1,
        "max_allocation_attempts": 1,
    }
