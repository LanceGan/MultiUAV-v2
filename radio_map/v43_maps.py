"""V4.3 dual electromagnetic-map generator.

The propagation, antenna, fading, and obstruction structure is adapted from
the validated ``Single_UAV_new/journal/radio_map_v6.py`` implementation.  This
module generalizes it to the V4.3 fixed 4 km, seven-GBS, 21-sector scenario and
the updated 10–60 m building-height range.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class V43MapConfig:
    area_m: float = 4000.0
    grid_m: float = 5.0
    uav_height_m: float = 100.0
    bs_height_m: float = 25.0
    fc_dl_ghz: float = 2.0
    fc_ul_ghz: float = 2.0
    bandwidth_dl_hz: float = 10e6
    bandwidth_ul_hz: float = 10e6
    bs_sector_dbm: float = 46.0
    uav_dbm: float = 20.0
    nf_uav_db: float = 9.0
    nf_bs_db: float = 5.0
    noise_psd_dbm_hz: float = -174.0
    sinr_threshold_db: float = 0.0
    downtilt_deg: float = 12.0
    array_elements: int = 8
    spacing_m: float = 0.075
    element_gain_dbi: float = 8.0
    beamwidth_deg: float = 65.0
    max_element_attenuation_db: float = 30.0
    uav_gain_dbi: float = 0.0
    rician_k_db: float = 15.0
    building_fraction: float = 0.25
    building_density_km2: int = 150
    building_rayleigh_scale_m: float = 30.0
    building_min_m: float = 10.0
    building_max_m: float = 60.0
    building_seed: int = 1
    fading_seed: int = 20261203
    samples: int = 10000
    bs_xy_m: tuple[tuple[float, float], ...] = (
        (2000.0, 2000.0),
        (3212.44, 2700.0),
        (2000.0, 3400.0),
        (787.56, 2700.0),
        (787.56, 1300.0),
        (2000.0, 600.0),
        (3212.44, 1300.0),
    )
    sector_boresight_deg: tuple[float, ...] = (-120.0, 0.0, 120.0)

    def validate(self) -> None:
        if self.area_m <= 0 or self.grid_m <= 0:
            raise ValueError("area_m and grid_m must be positive")
        if not math.isclose(self.area_m / self.grid_m, round(self.area_m / self.grid_m)):
            raise ValueError("grid_m must divide area_m exactly")
        if self.uav_height_m <= max(self.bs_height_m, self.building_max_m):
            raise ValueError("UAV height must exceed BS and building heights")
        if not 0 <= self.building_fraction < 1:
            raise ValueError("building_fraction must be in [0, 1)")
        if self.building_density_km2 < 0:
            raise ValueError("building_density_km2 must be non-negative")
        if not 0 <= self.building_min_m <= self.building_max_m:
            raise ValueError("building height range is invalid")
        if len(self.bs_xy_m) == 0 or len(self.sector_boresight_deg) == 0:
            raise ValueError("at least one GBS and sector boresight are required")
        if self.samples < 2:
            raise ValueError("at least two fading samples are required")
        if self.array_elements < 1:
            raise ValueError("array_elements must be positive")
        if self.bandwidth_dl_hz <= 0 or self.bandwidth_ul_hz <= 0:
            raise ValueError("bandwidths must be positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "V43MapConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if "bs_xy_m" in payload:
            payload["bs_xy_m"] = tuple(tuple(row) for row in payload["bs_xy_m"])
        if "sector_boresight_deg" in payload:
            payload["sector_boresight_deg"] = tuple(payload["sector_boresight_deg"])
        config = cls(**payload)
        config.validate()
        return config

    @property
    def n_bs(self) -> int:
        return len(self.bs_xy_m)

    @property
    def n_sectors(self) -> int:
        return self.n_bs * len(self.sector_boresight_deg)

    def metadata(self) -> dict:
        return asdict(self)


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "v43" / "dual_radio_maps.json"
)


def dbm_to_w(value):
    return 10.0 ** ((np.asarray(value, dtype=float) - 30.0) / 10.0)


def noise_w(bandwidth_hz: float, nf_db: float, psd_dbm_hz: float = -174.0) -> float:
    return float(dbm_to_w(psd_dbm_hz + 10.0 * math.log10(bandwidth_hz) + nf_db))


def linear_to_db(value):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.asarray(value, dtype=float))


def build_environment(config: V43MapConfig) -> tuple[np.ndarray, np.ndarray]:
    """Generate flat terrain, non-overlapping square buildings, and GBS sites."""
    config.validate()
    area_km2 = (config.area_m / 1000.0) ** 2
    n_buildings = int(round(config.building_density_km2 * area_km2))
    bs_xy = np.asarray(config.bs_xy_m, dtype=float)
    bs = np.column_stack([bs_xy, np.full(len(bs_xy), config.bs_height_m)])
    if n_buildings == 0:
        return bs, np.empty((0, 5), dtype=float)

    side = math.sqrt(config.building_fraction * config.area_m ** 2 / n_buildings)
    rng = np.random.default_rng(config.building_seed)
    heights = np.clip(
        rng.rayleigh(config.building_rayleigh_scale_m, n_buildings),
        config.building_min_m,
        config.building_max_m,
    )
    boxes = np.empty((n_buildings, 5), dtype=float)
    count = 0
    attempts = 0
    max_attempts = max(200000, n_buildings * 500)
    while count < n_buildings and attempts < max_attempts:
        attempts += 1
        low = rng.uniform(0.0, config.area_m - side, size=2)
        high = low + side
        if np.any(np.all((bs_xy >= low) & (bs_xy <= high), axis=1)):
            continue
        if count and np.any(
            np.all((boxes[:count, :2] < high) & (boxes[:count, 2:4] > low), axis=1)
        ):
            continue
        boxes[count] = [low[0], low[1], high[0], high[1], heights[count]]
        count += 1
    if count != n_buildings:
        raise RuntimeError(
            "could not place all non-overlapping buildings: %d/%d after %d attempts"
            % (count, n_buildings, attempts)
        )
    return bs, boxes


def line_of_sight(points, bs, boxes: np.ndarray) -> np.ndarray:
    """Exact segment/rectangular-prism obstruction test."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    bs = np.asarray(bs, dtype=float)
    if not len(boxes):
        return np.ones(len(points), dtype=bool)
    diff = points - bs
    lo = np.zeros((len(points), len(boxes)), dtype=float)
    hi = np.ones_like(lo)
    for j in range(2):
        d = diff[:, j, None]
        parallel = d == 0
        safe = np.where(parallel, 1.0, d)
        t1 = (boxes[None, :, j] - bs[j]) / safe
        t2 = (boxes[None, :, j + 2] - bs[j]) / safe
        inside = (bs[j] >= boxes[None, :, j]) & (
            bs[j] <= boxes[None, :, j + 2]
        )
        lo = np.maximum(
            lo,
            np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)),
        )
        hi = np.minimum(
            hi,
            np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)),
        )
    hit = lo <= hi
    entry = np.clip(lo, 0.0, 1.0)
    exit_ = np.clip(hi, 0.0, 1.0)
    zmin = bs[2] + np.minimum(entry * diff[:, 2, None], exit_ * diff[:, 2, None])
    zmax = bs[2] + np.maximum(entry * diff[:, 2, None], exit_ * diff[:, 2, None])
    return ~np.any(
        hit & (zmin <= boxes[None, :, 4]) & (zmax >= 0.0), axis=1
    )


def rma_av_pathloss_db(distance_m, height_m, fc_ghz: float, los):
    distance = np.asarray(distance_m, dtype=float)
    height = np.asarray(height_m, dtype=float)
    if np.any(distance <= 0.0) or np.any((height <= 10.0) | (height > 300.0)):
        raise ValueError("invalid RMa-AV distance or height")
    base = 20.0 * np.log10(40.0 * np.pi * fc_ghz / 3.0)
    pl_los = np.maximum(23.9 - 1.8 * np.log10(height), 20.0) * np.log10(
        distance
    ) + base
    pl_nlos = np.maximum(
        pl_los,
        -12.0 + (35.0 - 5.3 * np.log10(height)) * np.log10(distance) + base,
    )
    return np.where(los, pl_los, pl_nlos)


def antenna_gain_linear(theta_deg, phi_deg, boresight_deg, fc_ghz, config):
    theta = np.atleast_1d(theta_deg)
    phi = np.atleast_1d(phi_deg)
    boresight = np.asarray(boresight_deg, dtype=float)
    relative = (phi[:, None] - boresight[None, :] + 180.0) % 360.0 - 180.0
    ah = -np.minimum(
        12.0 * (relative / config.beamwidth_deg) ** 2,
        config.max_element_attenuation_db,
    )
    av = -np.minimum(
        12.0 * ((theta[:, None] - 90.0) / config.beamwidth_deg) ** 2,
        config.max_element_attenuation_db,
    )
    element = 10.0 ** (
        (
            config.element_gain_dbi
            - np.minimum(-(ah + av), config.max_element_attenuation_db)
        )
        / 10.0
    )
    kz = (
        2.0
        * np.pi
        * fc_ghz
        * 1e9
        / 3e8
        * np.arange(config.array_elements)
        * config.spacing_m
    )
    phase = (
        np.cos(np.deg2rad(theta))[:, None]
        - np.cos(np.deg2rad(90.0 + config.downtilt_deg))
    ) * kz
    array = np.abs(np.exp(-1j * phase).sum(axis=1)) ** 2 / config.array_elements
    return element * array[:, None] * 10.0 ** (config.uav_gain_dbi / 10.0)


def channel_gain(points, bs, boxes, fc_ghz, config):
    points = np.atleast_2d(np.asarray(points, dtype=float))
    gains = []
    los_fields = []
    for base_station in bs:
        diff = points - base_station
        horizontal = np.hypot(diff[:, 0], diff[:, 1])
        distance = np.linalg.norm(diff, axis=1)
        if np.any(horizontal > 10000.0):
            raise ValueError("point outside RMa-AV horizontal range")
        los = line_of_sight(points, base_station, boxes)
        pathloss = rma_av_pathloss_db(distance, points[:, 2], fc_ghz, los)
        theta = np.rad2deg(np.arctan2(horizontal, diff[:, 2]))
        phi = np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0]))
        gain = antenna_gain_linear(
            theta, phi, config.sector_boresight_deg, fc_ghz, config
        ) * 10.0 ** (-pathloss[:, None] / 10.0)
        gains.append(gain.astype(np.float32))
        los_fields.append(
            np.repeat(los[:, None], len(config.sector_boresight_deg), axis=1)
        )
    return np.concatenate(gains, axis=1), np.concatenate(los_fields, axis=1)


def fading_bank(samples, sectors, k_db, seed):
    rng = np.random.default_rng(seed)
    z = (
        rng.standard_normal((samples, sectors))
        + 1j * rng.standard_normal((samples, sectors))
    ) / np.sqrt(2.0)
    k = 10.0 ** (k_db / 10.0)
    rayleigh = np.abs(z) ** 2
    rician = np.abs(np.sqrt(k / (k + 1.0)) + z / np.sqrt(k + 1.0)) ** 2
    return rayleigh.astype(np.float32), rician.astype(np.float32)


def g2a_statistics(gain, los, config, pilot_bank, evaluation_bank):
    power = gain * dbm_to_w(config.bs_sector_dbm)
    noise = noise_w(config.bandwidth_dl_hz, config.nf_uav_db, config.noise_psd_dbm_hz)
    threshold = 10.0 ** (config.sinr_threshold_db / 10.0)

    def outage(bank):
        rayleigh, rician = bank
        sampled = power[:, None, :] * np.where(
            los[:, None, :], rician[None, :, :], rayleigh[None, :, :]
        )
        interference = np.maximum(
            sampled.sum(axis=2, keepdims=True) - sampled, 0.0
        )
        return (sampled <= threshold * (interference + noise)).mean(axis=1)

    pilot = outage(pilot_bank)
    evaluation = outage(evaluation_bank)
    mean_sinr_bound = power / (
        np.maximum(power.sum(axis=1, keepdims=True) - power, 0.0) + noise
    )
    selected = np.argmax(
        np.where(
            pilot == pilot.min(axis=1, keepdims=True),
            mean_sinr_bound,
            -np.inf,
        ),
        axis=1,
    )
    best_outage = evaluation[np.arange(len(power)), selected]
    return {
        "outage_probability": best_outage.astype(np.float32),
        "coverage_probability": (1.0 - best_outage).astype(np.float32),
        "selected_sector": selected.astype(np.int16),
        "sector_outage_pilot": pilot.astype(np.float32),
        "sector_outage_evaluation": evaluation.astype(np.float32),
        "sector_sinr_lower_bound_linear": mean_sinr_bound.astype(np.float32),
        "sector_mean_received_power_w": power.astype(np.float32),
    }


def a2g_statistics(gain, los, config):
    noise = noise_w(config.bandwidth_ul_hz, config.nf_bs_db, config.noise_psd_dbm_hz)
    snr = gain * dbm_to_w(config.uav_dbm) / noise
    selected = np.argmax(snr, axis=1)
    best = snr[np.arange(len(snr)), selected]
    rate = config.bandwidth_ul_hz * np.log2(1.0 + best)
    return {
        "mean_snr_linear": best.astype(np.float32),
        "mean_snr_db": linear_to_db(best).astype(np.float32),
        "selected_sector": selected.astype(np.int16),
        "sector_mean_snr_linear": snr.astype(np.float32),
        "sector_mean_snr_db": linear_to_db(snr).astype(np.float32),
        "sector_los": los.astype(bool),
        "shannon_rate_from_mean_snr_bps": rate.astype(np.float32),
    }


_WORKER_CONFIG = None
_WORKER_BS = None
_WORKER_BOXES = None
_WORKER_KIND = None
_WORKER_AXIS = None
_WORKER_BANKS = None


def _worker_init(config, bs, boxes, kind, axis):
    global _WORKER_CONFIG, _WORKER_BS, _WORKER_BOXES, _WORKER_KIND, _WORKER_AXIS
    global _WORKER_BANKS
    _WORKER_CONFIG = config
    _WORKER_BS = bs
    _WORKER_BOXES = boxes
    _WORKER_KIND = kind
    _WORKER_AXIS = axis
    sectors = config.n_sectors
    if kind == "G2A":
        _WORKER_BANKS = (
            fading_bank(
                config.samples,
                sectors,
                config.rician_k_db,
                np.random.SeedSequence([config.fading_seed, 0]),
            ),
            fading_bank(
                config.samples,
                sectors,
                config.rician_k_db,
                np.random.SeedSequence([config.fading_seed, 1]),
            ),
        )
    else:
        _WORKER_BANKS = None


def _worker_batch(bounds):
    start, stop = bounds
    n = len(_WORKER_AXIS)
    yy, xx = divmod(np.arange(start, stop), n)
    points = np.column_stack(
        [
            _WORKER_AXIS[xx],
            _WORKER_AXIS[yy],
            np.full(stop - start, _WORKER_CONFIG.uav_height_m),
        ]
    )
    frequency = (
        _WORKER_CONFIG.fc_dl_ghz
        if _WORKER_KIND == "G2A"
        else _WORKER_CONFIG.fc_ul_ghz
    )
    gain, los = channel_gain(
        points, _WORKER_BS, _WORKER_BOXES, frequency, _WORKER_CONFIG
    )
    if _WORKER_KIND == "G2A":
        stats = g2a_statistics(
            gain, los, _WORKER_CONFIG, _WORKER_BANKS[0], _WORKER_BANKS[1]
        )
    else:
        stats = a2g_statistics(gain, los, _WORKER_CONFIG)
    return start, stop, stats


def _shape_for(key: str, n_points: int, config: V43MapConfig):
    if key in (
        "sector_outage_pilot",
        "sector_outage_evaluation",
        "sector_sinr_lower_bound_linear",
        "sector_mean_received_power_w",
        "sector_mean_snr_linear",
        "sector_mean_snr_db",
        "sector_los",
    ):
        return (n_points, config.n_sectors)
    return (n_points,)


def generate_map(
    kind: str,
    config: V43MapConfig,
    out_dir: str | Path,
    *,
    batch_size: int = 32,
    workers: int = 1,
) -> Path:
    kind = kind.upper()
    if kind not in {"G2A", "A2G"}:
        raise ValueError("kind must be G2A or A2G")
    config.validate()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / ("RadioMap_%s.npz" % kind)
    if destination.exists():
        raise FileExistsError("%s already exists" % destination)

    bs, boxes = build_environment(config)
    axis = np.linspace(0.0, config.area_m, int(config.area_m / config.grid_m) + 1)
    grid_n = len(axis)
    n_points = grid_n * grid_n
    bounds = [(start, min(start + batch_size, n_points)) for start in range(0, n_points, batch_size)]
    results = {}
    use_workers = max(1, int(workers))
    if use_workers == 1:
        _worker_init(config, bs, boxes, kind, axis)
        iterator: Iterable = map(_worker_batch, bounds)
        executor = None
    else:
        executor = ProcessPoolExecutor(
            max_workers=use_workers,
            initializer=_worker_init,
            initargs=(config, bs, boxes, kind, axis),
        )
        iterator = executor.map(_worker_batch, bounds, chunksize=1)

    try:
        for processed, (start, stop, stats) in enumerate(iterator, 1):
            for key, value in stats.items():
                if key not in results:
                    results[key] = np.empty(
                        _shape_for(key, n_points, config),
                        dtype=np.asarray(value).dtype,
                    )
                results[key][start:stop] = value
            if processed == 1 or processed % 100 == 0 or stop == n_points:
                print(
                    "%s batch %d/%d (%.1f%%), points=%d"
                    % (
                        kind,
                        processed,
                        len(bounds),
                        100.0 * stop / n_points,
                        stop,
                    ),
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    grid_shape = (grid_n, grid_n)
    reshaped = {}
    for key, value in results.items():
        reshaped[key] = value.reshape(grid_shape + value.shape[1:])
    metadata = {
        "version": "V4.3-map-v1",
        "kind": kind,
        "config": config.metadata(),
        "config_sha256": hashlib.sha256(
            json.dumps(config.metadata(), sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
        "geometry_sha256": hashlib.sha256(
            np.ascontiguousarray(bs, dtype="<f8").tobytes()
            + np.ascontiguousarray(boxes, dtype="<f8").tobytes()
        ).hexdigest(),
        "array_axes": "y,x[,sector]; sector index=3*GBS index+boresight index",
        "units": "metres, watts, bit/s, probability",
        "terrain": "flat",
        "building_height_range_m": [config.building_min_m, config.building_max_m],
        "propagation": (
            "Explicit rectangular-building obstruction plus TR 36.777 "
            "Table B-2 RMa-AV aerial path loss"
        ),
        "g2a": (
            "Pilot-selected outage sector with independent evaluation samples; "
            "all other sectors treated as co-channel interference"
        ),
        "a2g": "Noise-limited mean-power SNR; one best mean-SNR sector per location",
    }
    reshaped.update(
        x_m=axis,
        y_m=axis,
        bs_xyz_m=bs,
        building_boxes_m=boxes,
        sector_boresight_deg=np.asarray(config.sector_boresight_deg, dtype=float),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
    )
    tmp = destination.with_name(destination.stem + ".tmp.npz")
    np.savez_compressed(tmp, **reshaped)
    tmp.replace(destination)
    (out_dir / ("RadioMap_%s.metadata.json" % kind)).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return destination


def summarize_map(kind: str, path: str | Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as payload:
        if kind.upper() == "G2A":
            values = payload["outage_probability"]
            return {
                "min": float(values.min()),
                "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "max": float(values.max()),
                "fraction_ge_0_5": float(np.mean(values >= 0.5)),
            }
        values = payload["mean_snr_db"]
        return {
            "min": float(values.min()),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }
