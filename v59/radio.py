"""V5.9 frozen-map reader with per-sector linear-SNR queries."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass(frozen=True)
class RadioQuery:
    x_m: float
    y_m: float
    g2a_outage_probability: float
    sector_snr_linear: np.ndarray
    sector_snr_db: np.ndarray
    sector_rates_bps: np.ndarray
    sector_order: np.ndarray
    best_sector_id: int
    best_snr_linear: float
    best_snr_db: float
    best_rate_bps: float

    @property
    def g2a_coverage_probability(self) -> float:
        return 1.0 - self.g2a_outage_probability


class V59RadioMap:
    """Read the frozen V5.9 map manifest and query both radio links."""

    def __init__(self, manifest_path: str | Path, *, root: str | Path):
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "ACTUAL_FROZEN_MAP":
            raise ValueError("radio-map manifest is not an actual frozen map")

        g2a_path = self._resolve(self.manifest["g2a"]["outage_probability_map_path"])
        a2g_path = self._resolve(self.manifest["a2g"]["per_sector_mean_snr_path"])
        with np.load(g2a_path, allow_pickle=False) as g2a, np.load(
            a2g_path, allow_pickle=False
        ) as a2g:
            self.x_m = np.array(g2a[self.manifest["x_axis_m"]], dtype=float, copy=True)
            self.y_m = np.array(g2a[self.manifest["y_axis_m"]], dtype=float, copy=True)
            self.outage_nodes = np.array(
                g2a[self.manifest["g2a"]["array_key"]], dtype=float, copy=True
            )
            self.coverage_nodes = np.array(
                g2a[self.manifest["g2a"]["coverage_probability_array_key"]],
                dtype=float,
                copy=True,
            )
            self.g2a_selected_sector_nodes = np.array(
                g2a[self.manifest["g2a"]["selected_sector_id_key"]],
                dtype=np.int16,
                copy=True,
            )
            self.sector_snr_nodes = np.array(
                a2g[self.manifest["a2g"]["array_key"]], dtype=float, copy=True
            )
            g2a_metadata = json.loads(str(g2a["metadata_json"]))
            a2g_x_m = np.array(a2g[self.manifest["x_axis_m"]], dtype=float)
            a2g_y_m = np.array(a2g[self.manifest["y_axis_m"]], dtype=float)
            a2g_metadata = json.loads(str(a2g["metadata_json"]))

        if not np.array_equal(self.y_m, a2g_y_m):
            raise ValueError("G2A and A2G y axes differ")
        if not np.array_equal(self.x_m, a2g_x_m):
            raise ValueError("G2A and A2G x axes differ")
        if not np.all(np.diff(self.x_m) > 0) or not np.all(np.diff(self.y_m) > 0):
            raise ValueError("map axes must be strictly increasing")
        x_spacing = np.diff(self.x_m)
        y_spacing = np.diff(self.y_m)
        if not (
            np.allclose(x_spacing, x_spacing[0])
            and np.allclose(y_spacing, y_spacing[0])
            and np.isclose(x_spacing[0], y_spacing[0])
        ):
            raise ValueError("V5.9 reader requires a uniform square grid")
        self.grid_spacing_m = float(x_spacing[0])

        expected_shape = (len(self.y_m), len(self.x_m))
        if self.outage_nodes.shape != expected_shape:
            raise ValueError("G2A outage map shape is inconsistent with its axes")
        if self.coverage_nodes.shape != expected_shape:
            raise ValueError("G2A coverage map shape is inconsistent with its axes")
        if self.sector_snr_nodes.shape != expected_shape + (21,):
            raise ValueError("A2G sector map must have shape [y, x, 21]")
        if not np.isfinite(self.outage_nodes).all():
            raise ValueError("G2A outage contains nonfinite values")
        if not np.isfinite(self.sector_snr_nodes).all():
            raise ValueError("A2G per-sector SNR contains nonfinite values")
        if np.any(self.sector_snr_nodes < 0):
            raise ValueError("A2G linear SNR must be nonnegative")
        if not np.allclose(self.outage_nodes + self.coverage_nodes, 1.0, atol=1e-6):
            raise ValueError("coverage must equal one minus outage")

        self.sector_ids = tuple(int(value) for value in self.manifest["a2g"]["sector_ids"])
        if self.sector_ids != tuple(range(21)):
            raise ValueError("V5.9 requires zero-based sector IDs 0..20")

        self.bandwidth_ul_hz = float(a2g_metadata["config"]["bandwidth_ul_hz"])
        self.bandwidth_dl_hz = float(a2g_metadata["config"]["bandwidth_dl_hz"])
        self.map_metadata = {"g2a": g2a_metadata, "a2g": a2g_metadata}
        self.geometry_sha256 = str(self.manifest["geometry_sha256"])
        if (
            str(g2a_metadata["geometry_sha256"]) != self.geometry_sha256
            or str(a2g_metadata["geometry_sha256"]) != self.geometry_sha256
        ):
            raise ValueError("map geometry hash disagrees with manifest")

        self._g2a_interp = RegularGridInterpolator(
            (self.y_m, self.x_m),
            self.outage_nodes,
            method="linear",
            bounds_error=True,
        )
        self._a2g_interp = RegularGridInterpolator(
            (self.y_m, self.x_m),
            self.sector_snr_nodes,
            method="linear",
            bounds_error=True,
        )

    @classmethod
    def from_manifest(cls, manifest_path: str | Path, *, root: str | Path):
        return cls(manifest_path, root=root)

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def _validated_yx(self, points_m) -> np.ndarray:
        points = np.asarray(points_m, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 2)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points_m must have shape [N,2]")

        tolerance = 1e-9
        lower = np.asarray([self.x_m[0], self.y_m[0]], dtype=float)
        upper = np.asarray([self.x_m[-1], self.y_m[-1]], dtype=float)
        if np.any(points < lower - tolerance) or np.any(points > upper + tolerance):
            raise ValueError("query point lies outside the frozen map")
        points = np.clip(points, lower, upper)
        return np.column_stack([points[:, 1], points[:, 0]])

    def g2a_outage_many(self, points_m) -> np.ndarray:
        yx = self._validated_yx(points_m)
        return np.clip(self._g2a_interp(yx), 0.0, 1.0)

    def sector_snr_many(self, points_m) -> np.ndarray:
        yx = self._validated_yx(points_m)
        return np.maximum(self._a2g_interp(yx), 0.0)

    def sector_snr_bounds_along_segment(
        self,
        start_m,
        stop_m,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact per-cell min/max linear SNR along one straight segment."""
        start = np.asarray(start_m, dtype=float)
        stop = np.asarray(stop_m, dtype=float)
        if start.shape != (2,) or stop.shape != (2,):
            raise ValueError("segment endpoints must have shape [2]")
        delta = stop - start
        parameters = [0.0, 1.0]
        for axis in range(2):
            if np.isclose(delta[axis], 0.0):
                continue
            low = min(start[axis], stop[axis])
            high = max(start[axis], stop[axis])
            first = math.ceil(low / self.grid_spacing_m)
            last = math.floor(high / self.grid_spacing_m)
            for grid_index in range(first, last + 1):
                parameter = (
                    grid_index * self.grid_spacing_m - start[axis]
                ) / delta[axis]
                if 1e-12 < parameter < 1.0 - 1e-12:
                    parameters.append(float(parameter))
        parameters = sorted(set(parameters))

        minimum = np.full(len(self.sector_ids), np.inf, dtype=float)
        maximum = np.zeros(len(self.sector_ids), dtype=float)
        for left, right in zip(parameters[:-1], parameters[1:]):
            if right - left <= 1e-12:
                continue
            midpoint = 0.5 * (left + right)
            positions = np.asarray(
                [
                    start + left * delta,
                    start + midpoint * delta,
                    start + right * delta,
                ]
            )
            snr = self.sector_snr_many(positions)
            p0, pm, p1 = snr[0], snr[1], snr[2]
            quadratic = 2.0 * p0 - 4.0 * pm + 2.0 * p1
            linear = -3.0 * p0 + 4.0 * pm - p1
            constant = p0
            local_min = np.minimum(p0, p1)
            local_max = np.maximum(p0, p1)
            curved = np.abs(quadratic) > 1e-14
            vertex = np.full_like(quadratic, np.nan)
            vertex[curved] = -linear[curved] / (2.0 * quadratic[curved])
            inside = curved & (vertex > 0.0) & (vertex < 1.0)
            if np.any(inside):
                value = (
                    quadratic[inside] * vertex[inside] ** 2
                    + linear[inside] * vertex[inside]
                    + constant[inside]
                )
                local_min[inside] = np.minimum(local_min[inside], value)
                local_max[inside] = np.maximum(local_max[inside], value)
            minimum = np.minimum(minimum, local_min)
            maximum = np.maximum(maximum, local_max)
        return (
            np.maximum(minimum, 0.0),
            np.maximum(maximum, 0.0),
        )

    def _query_array(self, points_m) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points_m, dtype=float)
        outage = self.g2a_outage_many(points)
        sector_snr = self.sector_snr_many(points)
        return outage, sector_snr

    def rate_bps(self, snr_linear) -> np.ndarray:
        return self.bandwidth_ul_hz * np.log2(1.0 + np.asarray(snr_linear, dtype=float))

    def query(self, x_m: float, y_m: float) -> RadioQuery:
        outage, sector_snr = self._query_array(np.asarray([[x_m, y_m]], dtype=float))
        snr = np.asarray(sector_snr[0], dtype=float)
        rates = self.rate_bps(snr)
        order = np.argsort(-snr, kind="stable")
        best = int(order[0])
        best_snr = float(snr[best])
        return RadioQuery(
            x_m=float(x_m),
            y_m=float(y_m),
            g2a_outage_probability=float(outage[0]),
            sector_snr_linear=snr,
            sector_snr_db=10.0 * np.log10(np.maximum(snr, np.finfo(float).tiny)),
            sector_rates_bps=rates,
            sector_order=order,
            best_sector_id=self.sector_ids[best],
            best_snr_linear=best_snr,
            best_snr_db=float(10.0 * np.log10(max(best_snr, np.finfo(float).tiny))),
            best_rate_bps=float(rates[best]),
        )

    def query_many(self, points_m) -> tuple[np.ndarray, np.ndarray]:
        return self._query_array(points_m)
