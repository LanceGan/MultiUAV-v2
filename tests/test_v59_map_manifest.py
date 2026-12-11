"""Validate the V5.9 interface against the frozen radio-map products."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "v59" / "radio_map_manifest.json"


def test_v59_manifest_binds_frozen_per_sector_map_data():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["status"] == "ACTUAL_FROZEN_MAP"
    assert manifest["grid_shape"] == [801, 801]
    assert manifest["grid_spacing_m"] == 5
    assert manifest["a2g"]["sector_axis"] == 2
    assert manifest["a2g"]["sector_ids"] == list(range(21))
    assert np.asarray(manifest["actual_sector_azimuth_deg"]).shape == (7, 3)

    g2a_path = ROOT / manifest["g2a"]["outage_probability_map_path"]
    a2g_path = ROOT / manifest["a2g"]["per_sector_mean_snr_path"]
    with np.load(g2a_path, allow_pickle=False) as g2a, np.load(
        a2g_path, allow_pickle=False
    ) as a2g:
        assert np.array_equal(g2a["x_m"], a2g["x_m"])
        assert np.array_equal(g2a["y_m"], a2g["y_m"])
        assert g2a[manifest["g2a"]["array_key"]].shape == (801, 801)
        assert g2a[manifest["g2a"]["selected_sector_id_key"]].shape == (801, 801)
        assert np.allclose(
            g2a[manifest["g2a"]["array_key"]]
            + g2a[manifest["g2a"]["coverage_probability_array_key"]],
            1.0,
        )

        sector_snr = a2g[manifest["a2g"]["array_key"]]
        sector_snr_db = a2g["sector_mean_snr_db"]
        assert sector_snr.shape == (801, 801, 21)
        assert np.isfinite(sector_snr).all()
        assert np.all(sector_snr > 0)
        assert np.allclose(
            10.0 * np.log10(sector_snr),
            sector_snr_db,
            equal_nan=False,
            atol=1e-5,
        )

        expected_best = np.max(sector_snr, axis=2)
        expected_sector = np.argmax(sector_snr, axis=2)
        assert np.allclose(
            expected_best,
            a2g[manifest["a2g"]["maximum_snr_linear_key"]],
        )
        assert np.array_equal(
            expected_sector,
            a2g[manifest["a2g"]["best_sector_id_key"]],
        )

        g2a_metadata = json.loads(str(g2a["metadata_json"]))
        a2g_metadata = json.loads(str(a2g["metadata_json"]))
        assert (
            g2a_metadata["geometry_sha256"]
            == a2g_metadata["geometry_sha256"]
            == manifest["geometry_sha256"]
        )
