"""Tests for service-aware resource-label A* semantics."""

from __future__ import annotations

import pytest

from v59.service_aware import (
    GraphNode,
    ServiceEdge,
    plan_service_aware_path,
)


MB = 8_000_000


def _nodes(count: int):
    return {
        f"N{index}": GraphNode(f"N{index}", float(index), 0.0)
        for index in range(count)
    }


def _edge(
    edge_id: str,
    source: str,
    target: str,
    energy_j: float,
    *,
    capacities,
    duration_s: float = 1.0,
    theta_end: float = 0.0,
    theta_peak: float | None = None,
    theta_resets: bool = False,
) -> ServiceEdge:
    capacities = tuple(float(value) for value in capacities)
    return ServiceEdge(
        edge_id=edge_id,
        source=source,
        target=target,
        energy_J=float(energy_j),
        duration_s=float(duration_s),
        capacity_bits_by_sector=capacities,
        theta_end_increment_s=float(theta_end),
        theta_peak_increment_s=(
            float(theta_end) if theta_peak is None else float(theta_peak)
        ),
        theta_resets=theta_resets,
    )


def test_t01_shorter_adequate_path_beats_longer_high_service_path():
    result = plan_service_aware_path(
        nodes=_nodes(3),
        edges=(
            _edge("short", "N0", "N2", 5.0, capacities=(100 * MB, 0)),
            _edge("long", "N0", "N1", 4.0, capacities=(162 * MB, 0)),
            _edge("long2", "N1", "N2", 4.0, capacities=(0, 0)),
        ),
        start_node="N0",
        goal_node="N2",
        initial_cache_bits=370 * MB,
        min_service_bits=70 * MB,
    )
    assert result.status == "OK"
    assert result.edge_ids == ("short",)
    assert result.final_cache_bits == pytest.approx(270 * MB)


def test_t02_service_shortage_forces_longer_service_path():
    result = plan_service_aware_path(
        nodes=_nodes(3),
        edges=(
            _edge("short", "N0", "N2", 5.0, capacities=(100 * MB, 0)),
            _edge("long", "N0", "N1", 4.0, capacities=(162 * MB, 0)),
            _edge("long2", "N1", "N2", 4.0, capacities=(0, 0)),
        ),
        start_node="N0",
        goal_node="N2",
        initial_cache_bits=450 * MB,
        min_service_bits=150 * MB,
    )
    assert result.status == "OK"
    assert result.edge_ids == ("long", "long2")
    assert result.final_cache_bits == pytest.approx(288 * MB)


def test_t03_insufficient_service_returns_no_path_without_data_loss():
    result = plan_service_aware_path(
        nodes=_nodes(2),
        edges=(
            _edge("a", "N0", "N1", 5.0, capacities=(100 * MB, 0)),
        ),
        start_node="N0",
        goal_node="N1",
        initial_cache_bits=500 * MB,
        min_service_bits=300 * MB,
    )
    assert result.status == "NO_PATH"
    assert result.uploaded_bits == pytest.approx(0.0)
    assert result.final_cache_bits == pytest.approx(500 * MB)


def test_t04_same_node_labels_with_different_q_are_not_collapsed():
    result = plan_service_aware_path(
        nodes=_nodes(3),
        edges=(
            _edge("cheap_no_service", "N0", "N1", 1.0, capacities=(0, 0)),
            _edge("direct_no_service", "N0", "N2", 5.0, capacities=(0, 0)),
            _edge("expensive_service", "N1", "N2", 9.0, capacities=(200 * MB, 0)),
        ),
        start_node="N0",
        goal_node="N2",
        initial_cache_bits=200 * MB,
        min_service_bits=100 * MB,
    )
    assert result.status == "OK"
    assert result.edge_ids == ("cheap_no_service", "expensive_service")
    assert result.energy_J == pytest.approx(10.0)


def test_t05_zero_cache_has_no_upload_or_sector_choice():
    result = plan_service_aware_path(
        nodes=_nodes(2),
        edges=(
            _edge("move", "N0", "N1", 3.0, capacities=(100 * MB, 200 * MB)),
        ),
        start_node="N0",
        goal_node="N1",
        initial_cache_bits=0.0,
        min_service_bits=0.0,
    )
    assert result.status == "OK"
    assert result.sector_ids == (None,)
    assert result.uploaded_bits == pytest.approx(0.0)


def test_t06_queue_is_propagated_across_leg_calls():
    first = plan_service_aware_path(
        nodes=_nodes(2),
        edges=(
            _edge("leg1", "N0", "N1", 1.0, capacities=(100 * MB, 0)),
        ),
        start_node="N0",
        goal_node="N1",
        initial_cache_bits=300 * MB,
        min_service_bits=50 * MB,
    )
    second = plan_service_aware_path(
        nodes=_nodes(2),
        edges=(
            _edge("leg2", "N0", "N1", 2.0, capacities=(150 * MB, 0)),
        ),
        start_node="N0",
        goal_node="N1",
        initial_cache_bits=first.final_cache_bits,
        min_service_bits=100 * MB,
    )
    assert first.status == "OK"
    assert second.status == "OK"
    assert second.final_cache_bits == pytest.approx(50 * MB)


def test_t07_high_service_cannot_override_theta_peak_violation():
    result = plan_service_aware_path(
        nodes=_nodes(2),
        edges=(
            _edge(
                "unsafe",
                "N0",
                "N1",
                1.0,
                capacities=(500 * MB,),
                theta_end=1.0,
                theta_peak=6.0,
            ),
        ),
        start_node="N0",
        goal_node="N1",
        initial_cache_bits=300 * MB,
        min_service_bits=100 * MB,
    )
    assert result.status == "NO_PATH"


def test_t10_a_star_matches_dijkstra_on_small_finite_graph():
    nodes = _nodes(4)
    edges = (
        _edge("a", "N0", "N1", 2.0, capacities=(0, 0)),
        _edge("b", "N1", "N3", 2.0, capacities=(100 * MB, 0)),
        _edge("c", "N0", "N2", 3.0, capacities=(80 * MB, 0)),
        _edge("d", "N2", "N3", 2.0, capacities=(20 * MB, 0)),
    )
    result = plan_service_aware_path(
        nodes=nodes,
        edges=edges,
        start_node="N0",
        goal_node="N3",
        initial_cache_bits=100 * MB,
        min_service_bits=80 * MB,
        heuristic_J=lambda node_id: 0.0,
    )
    assert result.status == "OK"
    assert result.edge_ids == ("a", "b")
    assert result.energy_J == pytest.approx(4.0)
