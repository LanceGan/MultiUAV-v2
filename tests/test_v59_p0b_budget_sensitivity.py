"""Tests for selective P0b budget-adaptation helpers."""

from __future__ import annotations

import json
from pathlib import Path

from experiment.run_v59_p0b_budget_sensitivity import (
    DEFAULT_PROFILE,
    INITIAL_BUDGET,
    _next_budget,
    _select_candidates,
)


def test_p0b_selection_matches_r18_sample_plan():
    profile = json.loads(Path(DEFAULT_PROFILE).read_text(encoding="utf-8"))
    selected = _select_candidates(profile)
    groups = {
        group: sum(
            record["selection_group"] == group for record in selected
        )
        for group in ("expansion", "label_cap", "control")
    }
    assert groups == {
        "expansion": 12,
        "label_cap": 7,
        "control": 4,
    }


def test_p0b_retries_level1_expansion_before_label_cap():
    attempt = {
        **INITIAL_BUDGET,
        "qaware_leg_diagnostics": [
            {
                "feasible": False,
                "level1_outcome": "SEARCH_FAILED",
                "level2_triggered": False,
                "truncation_reason": "expansion_budget_exhausted",
            }
        ],
    }
    budget, reason = _next_budget(attempt)
    assert reason == "level1_expansion_20000"
    assert budget["level1_max_expansions"] == 20_000
    assert budget["level1_max_labels_per_node"] == 128
    assert budget["level2_max_expansions"] == 10_000


def test_p0b_retries_level2_label_cap_independently():
    attempt = {
        **INITIAL_BUDGET,
        "qaware_leg_diagnostics": [
            {
                "feasible": False,
                "level1_outcome": "SERVICE_SHORT",
                "level2_triggered": True,
                "truncation_reason": "per_node_label_cap_exceeded",
            }
        ],
    }
    budget, reason = _next_budget(attempt)
    assert reason == "level2_label_cap_256"
    assert budget["level2_max_expansions"] == 10_000
    assert budget["level2_max_labels_per_node"] == 256
    assert budget["level1_max_expansions"] == 10_000

