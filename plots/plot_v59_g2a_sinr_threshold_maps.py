"""Plot G2A coverage maps for the -2 dB, 0 dB and +2 dB SINR thresholds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.transforms import ScaledTranslation
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SKILL_SCRIPTS = Path(
    os.environ.get(
        "NATURE_FIGURE_SCRIPTS",
        str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"),
    )
)
sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment


DEFAULT_MINUS2 = (
    ROOT / "results/v43_g2a_sinr_threshold_sweep_20261206/minus2db"
)
DEFAULT_ZERO = (
    ROOT / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m"
)
DEFAULT_PLUS2 = (
    ROOT / "results/v43_g2a_sinr_threshold_sweep_20261206/plus2db"
)
DEFAULT_OUTDIR = ROOT / "results/figs_v59_g2a_sinr_threshold_sweep_20261206"

INK = "#202020"
BUILDING = "#E4E4E4"
GBS_EDGE = "#202020"
BORESIGHT = "#D55E00"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 6.7,
            "axes.labelsize": 6.8,
            "xtick.labelsize": 5.9,
            "ytick.labelsize": 5.9,
            "legend.fontsize": 5.9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-g2a-sinr-threshold-sweep",
        }
    )


def _panel_label(ax, label: str) -> None:
    offset = ScaledTranslation(-6 / 72, 4 / 72, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=INK,
    )


def _building_segments(boxes: np.ndarray) -> list[list[tuple[float, float]]]:
    segments: list[list[tuple[float, float]]] = []
    for x0, y0, x1, y1, _height in boxes:
        segments.extend(
            [
                [(float(x0), float(y0)), (float(x1), float(y0))],
                [(float(x1), float(y0)), (float(x1), float(y1))],
                [(float(x1), float(y1)), (float(x0), float(y1))],
                [(float(x0), float(y1)), (float(x0), float(y0))],
            ]
        )
    return segments


def _load_map(map_dir: Path) -> dict:
    path = map_dir / "RadioMap_G2A.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"]))
        return {
            "path": path,
            "x_m": np.asarray(payload["x_m"], dtype=float),
            "y_m": np.asarray(payload["y_m"], dtype=float),
            "coverage": np.asarray(
                payload["coverage_probability"], dtype=float
            ),
            "outage": np.asarray(payload["outage_probability"], dtype=float),
            "bs_xyz_m": np.asarray(payload["bs_xyz_m"], dtype=float),
            "building_boxes_m": np.asarray(
                payload["building_boxes_m"], dtype=float
            ),
            "sector_boresight_deg": np.asarray(
                payload["sector_boresight_deg"], dtype=float
            ),
            "metadata": metadata,
            "threshold_db": float(
                metadata["config"]["sinr_threshold_db"]
            ),
        }


def _decorate(ax, data: dict) -> None:
    boxes = data["building_boxes_m"]
    ax.add_collection(
        LineCollection(
            _building_segments(boxes),
            colors=BUILDING,
            linewidths=0.10,
            alpha=0.34,
            rasterized=True,
            zorder=3,
        )
    )
    bs = data["bs_xyz_m"]
    ax.scatter(
        bs[:, 0],
        bs[:, 1],
        marker="^",
        s=34,
        facecolor="white",
        edgecolor=GBS_EDGE,
        linewidth=0.75,
        zorder=6,
    )
    arrow_length = 145.0
    for base_station in bs:
        for angle in data["sector_boresight_deg"]:
            theta = np.deg2rad(angle)
            ax.quiver(
                base_station[0],
                base_station[1],
                arrow_length * np.cos(theta),
                arrow_length * np.sin(theta),
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color=BORESIGHT,
                alpha=0.75,
                width=0.0022,
                zorder=5,
            )


def _set_map_axes(ax, data: dict) -> None:
    x = data["x_m"]
    y = data["y_m"]
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylim(float(y[0]), float(y[-1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ticks = np.arange(0.0, float(x[-1]) + 1.0, 1000.0)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["%g" % (value / 1000.0) for value in ticks])
    ax.set_yticklabels(["%g" % (value / 1000.0) for value in ticks])


def _summary(data: dict) -> dict:
    coverage = data["coverage"]
    return {
        "sinr_threshold_db": data["threshold_db"],
        "minimum_coverage": float(coverage.min()),
        "p05_coverage": float(np.percentile(coverage, 5)),
        "median_coverage": float(np.median(coverage)),
        "p95_coverage": float(np.percentile(coverage, 95)),
        "maximum_coverage": float(coverage.max()),
        "mean_coverage": float(coverage.mean()),
        "fraction_coverage_ge_0_5": float(np.mean(coverage >= 0.5)),
    }


def _save(fig, base: Path, *, axes, panel_ids, row_groups, colorbar_axes, labels):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=panel_ids,
        row_groups=row_groups,
        column_groups=[],
        exclude_axes=colorbar_axes,
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=labels,
        strict=True,
    )
    fig.savefig(
        base.with_suffix(".png"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(
        base.with_suffix(".pdf"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        base.with_suffix(".svg"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def _plot_individual(data: dict, out_dir: Path) -> Path:
    _style()
    fig = plt.figure(figsize=(89 / 25.4, 84 / 25.4), facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 0.045],
        left=0.12,
        right=0.91,
        bottom=0.14,
        top=0.92,
        wspace=0.07,
    )
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[0, 1])
    image = ax.pcolormesh(
        data["x_m"],
        data["y_m"],
        data["coverage"],
        shading="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        rasterized=True,
        zorder=0,
    )
    _decorate(ax, data)
    _set_map_axes(ax, data)
    summary = _summary(data)
    ax.set_title(
        (
            f"SINR threshold = {data['threshold_db']:g} dB\n"
            f"median coverage {summary['median_coverage']:.3f}"
            f" | cov>=0.5 {100 * summary['fraction_coverage_ge_0_5']:.1f}%"
        ),
        fontsize=7.0,
        fontweight="bold",
        linespacing=1.25,
        pad=4,
    )
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label("G2A coverage probability", labelpad=4)
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    threshold_slug = {
        -2.0: "minus2db",
        0.0: "0db",
        2.0: "plus2db",
    }[float(data["threshold_db"])]
    base = out_dir / f"v59_G2A_coverage_sinr_{threshold_slug}"
    _save(
        fig,
        base,
        axes=[ax],
        panel_ids=["G2A"],
        row_groups=[],
        colorbar_axes=[colorbar.ax],
        labels=False,
    )
    return base.with_suffix(".png")


def _plot_combined(maps: list[dict], out_dir: Path) -> Path:
    _style()
    fig = plt.figure(figsize=(180 / 25.4, 83 / 25.4), facecolor="white")
    grid = fig.add_gridspec(
        1,
        3,
        left=0.06,
        right=0.91,
        bottom=0.14,
        top=0.86,
        wspace=0.17,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    image = None
    for ax, data, panel in zip(axes, maps, ("a", "b", "c")):
        image = ax.pcolormesh(
            data["x_m"],
            data["y_m"],
            data["coverage"],
            shading="nearest",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            rasterized=True,
            zorder=0,
        )
        _decorate(ax, data)
        _set_map_axes(ax, data)
        summary = _summary(data)
        ax.text(
            0.0,
            1.018,
            (
                f"SINR threshold = {data['threshold_db']:g} dB\n"
                f"median {summary['median_coverage']:.3f}"
                f" | cov>=0.5 {100 * summary['fraction_coverage_ge_0_5']:.1f}%"
            ),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=INK,
            linespacing=1.2,
        )
        _panel_label(ax, panel)
    cax = fig.add_axes([0.928, 0.14, 0.016, 0.72])
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label("G2A coverage probability", labelpad=5)
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    fig.text(
        0.06,
        0.035,
        (
            "Same 4 km map, 7 GBS / 21 sectors, 100 m UAV height, "
            "geometry identifier 1, fading realization 20261203, "
            "10000 samples"
        ),
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=INK,
    )
    base = out_dir / "v59_G2A_coverage_sinr_threshold_sweep"
    _save(
        fig,
        base,
        axes=axes,
        panel_ids=["a", "b", "c"],
        row_groups=[["a", "b", "c"]],
        colorbar_axes=[colorbar.ax],
        labels=True,
    )
    return base.with_suffix(".png")


def plot(
    *,
    minus2_dir: Path,
    zero_dir: Path,
    plus2_dir: Path,
    out_dir: Path,
) -> list[Path]:
    maps = [
        _load_map(minus2_dir),
        _load_map(zero_dir),
        _load_map(plus2_dir),
    ]
    if [item["threshold_db"] for item in maps] != [-2.0, 0.0, 2.0]:
        raise ValueError("map thresholds are not -2, 0 and +2 dB")
    geometry_hashes = {item["metadata"]["geometry_sha256"] for item in maps}
    if len(geometry_hashes) != 1:
        raise ValueError("threshold maps do not share the same geometry")
    out_dir.mkdir(parents=True, exist_ok=True)

    individual = [_plot_individual(item, out_dir) for item in maps]

    summary_rows = [_summary(item) for item in maps]
    summary_path = out_dir / "v59_G2A_coverage_sinr_threshold_sweep.summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    provenance = {
        "figure_claim": (
            "Changing only the G2A SINR threshold changes spatial coverage "
            "while preserving the exact physical map geometry."
        ),
        "threshold_changed_only": True,
        "geometry_sha256": next(iter(geometry_hashes)),
        "maps": [
            {
                "threshold_db": item["threshold_db"],
                "path": str(item["path"].relative_to(ROOT)),
                "sha256": _sha256(item["path"]),
                "summary": _summary(item),
            }
            for item in maps
        ],
        "source": "V4.3 G2A map generator",
        "samples": 10000,
        "deterministic_inputs": {
            "building_identifier": 1,
            "fading_realization": 20261203,
        },
        "summary_csv": str(summary_path.relative_to(ROOT)),
    }
    provenance["output_files"] = {
        f"{item['threshold_db']:g} dB": str(path.relative_to(ROOT))
        for item, path in zip(maps, individual)
    }
    (out_dir / "v59_G2A_coverage_sinr_threshold_sweep.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return individual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minus2-dir", default=str(DEFAULT_MINUS2))
    parser.add_argument("--zero-dir", default=str(DEFAULT_ZERO))
    parser.add_argument("--plus2-dir", default=str(DEFAULT_PLUS2))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args()
    for output in plot(
        minus2_dir=Path(args.minus2_dir).resolve(),
        zero_dir=Path(args.zero_dir).resolve(),
        plus2_dir=Path(args.plus2_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
    ):
        print(output)


if __name__ == "__main__":
    main()
