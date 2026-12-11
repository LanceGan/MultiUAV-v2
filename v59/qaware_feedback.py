"""Finite actual-upload feedback for Q-aware resource evaluation."""

from __future__ import annotations

import math
from typing import Callable


FEEDBACK_SAFETY_MARGIN_BITS = 8_000_000.0


def upload_deficits(inner: dict) -> dict[int, float]:
    upload = inner.get("upload") or {}
    queues = upload.get("final_queue_bits") or ()
    deficits = {
        int(uav_index): float(queue)
        for uav_index, queue in enumerate(queues)
        if float(queue) > 1e-6
    }
    buffer_limit = upload.get("buffer_limit_bits")
    if buffer_limit is not None:
        for record in upload.get("records", ()):
            if record.get("record_type") != "collection":
                continue
            uav = int(record.get("uav_index", -1))
            queue = float(record.get("queue_bits", 0.0))
            overflow = max(0.0, queue - float(buffer_limit))
            if overflow > 1e-6:
                deficits[uav] = max(deficits.get(uav, 0.0), overflow)
    return deficits


def update_service_margins(
    deficits: dict[int, float],
    previous: dict[int, float],
) -> dict[int, float]:
    margins = {
        int(uav): max(0.0, float(value))
        for uav, value in previous.items()
    }
    for uav, deficit in deficits.items():
        if deficit <= 1e-6:
            continue
        increment = float(math.ceil(deficit + FEEDBACK_SAFETY_MARGIN_BITS))
        margins[int(uav)] = margins.get(int(uav), 0.0) + increment
    return margins


def run_with_upload_feedback(
    evaluate_with_margins: Callable[[dict[int, float]], dict],
    *,
    max_attempts: int = 3,
) -> dict:
    """Retry the same Q-aware evaluator with actual terminal deficits."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    margins: dict[int, float] = {}
    attempts = []
    last_inner = None
    for attempt in range(max_attempts):
        inner = evaluate_with_margins(dict(margins))
        last_inner = inner
        deficits = upload_deficits(inner)
        attempts.append(
            {
                "attempt": attempt,
                "service_margins_bits": dict(margins),
                "status": inner.get("status"),
                "energy_J": inner.get("energy_J"),
                "final_queues_bits": list(
                    (inner.get("upload") or {}).get("final_queue_bits", ())
                ),
                "deficits_bits": dict(deficits),
            }
        )
        if inner.get("status") == "FEASIBLE":
            return {
                "status": "FEASIBLE",
                "inner": inner,
                "attempts": attempts,
                "final_service_margins_bits": dict(margins),
            }
        next_margins = update_service_margins(deficits, margins)
        if not deficits or next_margins == margins:
            return {
                "status": str(inner.get("status") or "NOT_FOUND"),
                "inner": inner,
                "attempts": attempts,
                "final_service_margins_bits": dict(margins),
            }
        margins = next_margins
    assert last_inner is not None
    return {
        "status": str(last_inner.get("status") or "NOT_FOUND"),
        "inner": last_inner,
        "attempts": attempts,
        "final_service_margins_bits": dict(margins),
    }
