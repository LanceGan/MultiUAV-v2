"""Tests for the V4.3 dual radio-map generator."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from radio_map.v43_maps import (
    DEFAULT_CONFIG_PATH,
    V43MapConfig,
    build_environment,
    generate_map,
    line_of_sight,
    noise_w,
)


def test_v43_frozen_configuration_updates():
    config = V43MapConfig.from_json(DEFAULT_CONFIG_PATH)
    assert config.area_m == 4000.0
    assert config.grid_m == 5.0
    assert config.n_bs == 7
    assert config.n_sectors == 21
    assert config.bandwidth_dl_hz == 10e6
    assert config.bandwidth_ul_hz == 10e6
    assert config.building_fraction == 0.25
    assert config.building_density_km2 == 150
    assert config.building_min_m == 10.0
    assert config.building_max_m == 60.0
    assert np.isclose(
        10.0 * np.log10(noise_w(10e6, 9.0)) + 30.0, -95.0
    )
    assert np.isclose(
        10.0 * np.log10(noise_w(10e6, 5.0)) + 30.0, -99.0
    )


def test_v43_building_geometry_is_nonoverlapping_and_complete():
    config = V43MapConfig.from_json(DEFAULT_CONFIG_PATH)
    bs, boxes = build_environment(config)
    assert bs.shape == (7, 3)
    assert boxes.shape == (2400, 5)
    assert np.isclose(boxes[:, 4].min(), 10.0)
    assert np.isclose(boxes[:, 4].max(), 60.0)
    side_lengths = boxes[:, 2] - boxes[:, 0]
    assert np.allclose(side_lengths, np.sqrt(0.25 * 4000.0 ** 2 / 2400.0))
    actual_fraction = np.sum(
        (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    ) / config.area_m ** 2
    assert np.isclose(actual_fraction, config.building_fraction)

    overlap = np.all(
        (boxes[:, None, :2] < boxes[None, :, 2:4])
        & (boxes[:, None, 2:4] > boxes[None, :, :2]),
        axis=2,
    )
    np.fill_diagonal(overlap, False)
    assert not overlap.any()

    inside_bs = np.any(
        np.all(
            (bs[:, None, :2] >= boxes[None, :, :2])
            & (bs[:, None, :2] <= boxes[None, :, 2:4]),
            axis=2,
        )
    )
    assert not inside_bs


def test_v43_line_of_sight_detects_single_building():
    bs = np.asarray([0.0, 0.0, 25.0])
    boxes = np.asarray([[40.0, -10.0, 60.0, 10.0, 60.0]])
    points = np.asarray([[100.0, 0.0, 100.0], [0.0, 100.0, 100.0]])
    los = line_of_sight(points, bs, boxes)
    assert not los[0]
    assert los[1]


def test_v43_tiny_map_pair_has_expected_fields(tmp_path: Path):
    config = replace(
        V43MapConfig.from_json(DEFAULT_CONFIG_PATH),
        area_m=500.0,
        grid_m=50.0,
        bs_xy_m=((100.0, 100.0), (400.0, 100.0), (250.0, 400.0)),
        samples=32,
    )
    g2a = generate_map(
        "G2A", config, tmp_path, batch_size=8, workers=1
    )
    a2g = generate_map(
        "A2G", config, tmp_path, batch_size=8, workers=1
    )

    with np.load(g2a, allow_pickle=False) as payload:
        assert payload["outage_probability"].shape == (11, 11)
        assert payload["sector_outage_evaluation"].shape == (11, 11, 9)
        assert payload["building_boxes_m"].shape[1] == 5
        metadata = json.loads(str(payload["metadata_json"]))
        assert metadata["kind"] == "G2A"
        assert metadata["config"]["bandwidth_dl_hz"] == 10e6

    with np.load(a2g, allow_pickle=False) as payload:
        assert payload["mean_snr_db"].shape == (11, 11)
        assert payload["sector_mean_snr_linear"].shape == (11, 11, 9)
        assert np.isfinite(payload["mean_snr_db"]).all()
        metadata = json.loads(str(payload["metadata_json"]))
        assert metadata["kind"] == "A2G"
