"""Birkhoff-von Neumann recovery for V5.9 A2G service matrices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


@dataclass(frozen=True)
class AssociationSlice:
    uav_index: int
    sector_index: int
    start_s: float
    stop_s: float
    fraction: float


def _complete_stochastic_matrix(matrix: np.ndarray) -> np.ndarray:
    uav_count, sector_count = matrix.shape
    row_sum = matrix.sum(axis=1)
    col_sum = matrix.sum(axis=0)
    completed = np.zeros(
        (uav_count + sector_count, uav_count + sector_count),
        dtype=float,
    )
    completed[:uav_count, :sector_count] = matrix
    completed[:uav_count, sector_count:] = np.diag(1.0 - row_sum)
    completed[uav_count:, :sector_count] = np.diag(1.0 - col_sum)
    completed[uav_count:, sector_count:] = matrix.T
    return completed


def recover_bvn_schedule(
    *,
    uploads_bits,
    rates_bps,
    interval_s,
    tolerance: float = 1e-10,
) -> dict:
    uploads = np.asarray(uploads_bits, dtype=float)
    rates = np.asarray(rates_bps, dtype=float)
    interval_s = np.asarray(interval_s, dtype=float)
    if uploads.ndim != 3 or uploads.shape != rates.shape:
        raise ValueError("uploads_bits and rates_bps must share [U,M,N] shape")
    uav_count, sector_count, interval_count = uploads.shape
    if interval_s.shape != (interval_count,):
        raise ValueError("interval_s must have shape [N]")

    schedule: list[AssociationSlice] = []
    residuals: list[float] = []
    components: list[int] = []
    global_start_s = 0.0
    for n in range(interval_count):
        fraction = np.zeros((uav_count, sector_count), dtype=float)
        valid = rates[:, :, n] > 0
        fraction[valid] = uploads[:, :, n][valid] / (
            rates[:, :, n][valid] * interval_s[n]
        )
        if np.any(fraction < -tolerance):
            raise ValueError("negative upload fraction")
        if np.any(fraction.sum(axis=1) > 1.0 + tolerance):
            raise ValueError("UAV upload-time capacity exceeded")
        if np.any(fraction.sum(axis=0) > 1.0 + tolerance):
            raise ValueError("sector upload-time capacity exceeded")
        completed = _complete_stochastic_matrix(fraction)
        residual = completed.copy()
        component_count = 0
        offset = 0.0
        while True:
            support = residual > tolerance
            if not np.any(support):
                break
            matching = maximum_bipartite_matching(
                csr_matrix(support.astype(np.int8)),
                perm_type="column",
            )
            if np.any(matching < 0):
                raise RuntimeError("positive stochastic support has no perfect matching")
            rows = np.arange(len(matching))
            weight = float(np.min(residual[rows, matching]))
            if weight <= tolerance:
                raise RuntimeError("BvN matching selected a zero residual")
            duration = weight * interval_s[n]
            for u in range(uav_count):
                sector = int(matching[u])
                if sector < sector_count and weight > tolerance:
                    schedule.append(
                        AssociationSlice(
                            uav_index=u,
                            sector_index=sector,
                            start_s=global_start_s + offset,
                            stop_s=global_start_s + offset + duration,
                            fraction=weight,
                        )
                    )
            residual[rows, matching] -= weight
            residual[np.abs(residual) <= tolerance] = 0.0
            offset += duration
            component_count += 1
        residuals.append(float(np.max(np.abs(residual))))
        components.append(component_count)
        global_start_s += interval_s[n]

    return {
        "schedule": schedule,
        "max_decomposition_residual": max(residuals, default=0.0),
        "components_per_interval": components,
        "interval_count": interval_count,
    }
