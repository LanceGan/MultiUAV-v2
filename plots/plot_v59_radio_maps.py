"""Export title-free V5.9 G2A and A2G electromagnetic maps."""

from __future__ import annotations

import argparse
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


COLORS = {
    "building": "#555555",
    "bs": "#FFFFFF",
    "bs_edge": "#222222",
    "boresight": "#D55E00",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _traceable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.frameon": False,
    })


def _panel_label(ax, label: str) -> None:
    offset = ScaledTranslation(-5 / 72, 4 / 72, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, label, transform=ax.transAxes + offset,
        fontsize=8, fontweight="bold", ha="left", va="bottom",
    )


def _building_segments(boxes):
    segments = []
    for x0, y0, x1, y1, _height in boxes:
        segments.extend([
            [(x0, y0), (x1, y0)],
            [(x1, y0), (x1, y1)],
            [(x1, y1), (x0, y1)],
            [(x0, y1), (x0, y0)],
        ])
    return segments


def _decorate(ax, x, y, bs, boxes, boresight):
    collection = LineCollection(
        _building_segments(boxes),
        colors=COLORS["building"],
        linewidths=0.16,
        alpha=0.32,
        zorder=3,
    )
    ax.add_collection(collection)
    ax.scatter(
        bs[:, 0], bs[:, 1], marker="^", s=42,
        facecolor=COLORS["bs"], edgecolor=COLORS["bs_edge"],
        linewidth=0.8, zorder=5, label="GBS",
    )
    arrow_length = 180.0
    for base_station in bs:
        for angle in boresight:
            theta = np.deg2rad(angle)
            ax.quiver(
                base_station[0], base_station[1],
                arrow_length * np.cos(theta), arrow_length * np.sin(theta),
                angles="xy", scale_units="xy", scale=1.0,
                color=COLORS["boresight"], alpha=0.72, width=0.0024, zorder=4,
            )
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ticks = np.arange(x[0], x[-1] + 1.0, 1000.0)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["%g" % (value / 1000.0) for value in ticks])
    ax.set_yticklabels(["%g" % (value / 1000.0) for value in ticks])
    ax.grid(color="#D8D8D8", linewidth=0.38, alpha=0.45, zorder=1)
    ax.set_axisbelow(True)


def _save_figure(
    fig,
    base: Path,
    *,
    axes,
    panel_ids,
    row_groups,
    exclude_axes,
    require_panel_labels: bool,
) -> None:
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=panel_ids,
        row_groups=row_groups,
        column_groups=[],
        exclude_axes=exclude_axes,
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=require_panel_labels,
        strict=True,
    )
    fig.savefig(
        base.with_suffix(".png"), dpi=600, facecolor="white",
        bbox_inches="tight", pad_inches=0.02,
    )
    fig.savefig(
        base.with_suffix(".tiff"), dpi=600, facecolor="white",
        bbox_inches="tight", pad_inches=0.02,
    )
    fig.savefig(
        base.with_suffix(".pdf"), facecolor="white",
        bbox_inches="tight", pad_inches=0.02,
    )
    fig.savefig(
        base.with_suffix(".svg"), facecolor="white",
        bbox_inches="tight", pad_inches=0.02,
    )
    plt.close(fig)


def _single_map_axes():
    fig = plt.figure(figsize=(3.5, 3.15), facecolor="white")
    grid = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 0.045],
        left=0.14, right=0.92, bottom=0.15, top=0.98, wspace=0.08,
    )
    return fig, fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])


def plot_maps(map_dir: Path, out_dir: Path) -> dict[str, Path]:
    g2a_path = map_dir / "RadioMap_G2A.npz"
    a2g_path = map_dir / "RadioMap_A2G.npz"
    if not g2a_path.is_file() or not a2g_path.is_file():
        raise FileNotFoundError("expected RadioMap_G2A.npz and RadioMap_A2G.npz")

    with np.load(g2a_path, allow_pickle=False) as g2a:
        x = np.asarray(g2a["x_m"], dtype=float)
        y = np.asarray(g2a["y_m"], dtype=float)
        coverage = np.asarray(g2a["coverage_probability"], dtype=float)
        bs = np.asarray(g2a["bs_xyz_m"], dtype=float)
        boxes = np.asarray(g2a["building_boxes_m"], dtype=float)
        boresight = np.asarray(g2a["sector_boresight_deg"], dtype=float)
        g2a_meta = json.loads(str(g2a["metadata_json"]))
    with np.load(a2g_path, allow_pickle=False) as a2g:
        snr_db = np.asarray(a2g["mean_snr_db"], dtype=float)
        a2g_meta = json.loads(str(a2g["metadata_json"]))

    if coverage.shape != snr_db.shape or coverage.shape != (len(y), len(x)):
        raise ValueError("map arrays do not share [y, x] axes")
    if g2a_meta["geometry_sha256"] != a2g_meta["geometry_sha256"]:
        raise ValueError("A2G and G2A map geometries differ")

    out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    fig_g2a, ax_g2a, cax_g2a = _single_map_axes()
    im_g2a = ax_g2a.pcolormesh(
        x, y, coverage, shading="nearest", cmap="viridis",
        vmin=0.0, vmax=1.0, rasterized=True,
    )
    _decorate(ax_g2a, x, y, bs, boxes, boresight)
    cbar_g2a = fig_g2a.colorbar(im_g2a, cax=cax_g2a)
    cbar_g2a.set_label("Coverage probability", labelpad=5)
    base_g2a = out_dir / "v59_G2A_coverage_probability"
    _save_figure(
        fig_g2a, base_g2a,
        axes=[ax_g2a], panel_ids=["G2A"], row_groups=[],
        exclude_axes=[cax_g2a], require_panel_labels=False,
    )

    vmin, vmax = np.percentile(snr_db, [1.0, 99.0])
    fig_a2g, ax_a2g, cax_a2g = _single_map_axes()
    im_a2g = ax_a2g.pcolormesh(
        x, y, snr_db, shading="nearest", cmap="cividis",
        vmin=float(vmin), vmax=float(vmax), rasterized=True,
    )
    _decorate(ax_a2g, x, y, bs, boxes, boresight)
    cbar_a2g = fig_a2g.colorbar(im_a2g, cax=cax_a2g)
    cbar_a2g.set_label("Mean-power SNR (dB)", labelpad=5)
    base_a2g = out_dir / "v59_A2G_mean_power_snr"
    _save_figure(
        fig_a2g, base_a2g,
        axes=[ax_a2g], panel_ids=["A2G"], row_groups=[],
        exclude_axes=[cax_a2g], require_panel_labels=False,
    )

    fig_pair = plt.figure(figsize=(7.09, 4.05), facecolor="white")
    grid = fig_pair.add_gridspec(
        1, 2, left=0.065, right=0.90, bottom=0.15, top=0.96, wspace=0.28,
    )
    ax_pair_g2a = fig_pair.add_subplot(grid[0, 0])
    ax_pair_a2g = fig_pair.add_subplot(grid[0, 1])
    im_pair_g2a = ax_pair_g2a.pcolormesh(
        x, y, coverage, shading="nearest", cmap="viridis",
        vmin=0.0, vmax=1.0, rasterized=True,
    )
    _decorate(ax_pair_g2a, x, y, bs, boxes, boresight)
    cbar_pair_g2a = fig_pair.colorbar(
        im_pair_g2a, ax=ax_pair_g2a, orientation="vertical",
        fraction=0.046, pad=0.03, aspect=22,
    )
    cbar_pair_g2a.set_label("Coverage probability", labelpad=5)
    _panel_label(ax_pair_g2a, "a")

    im_pair_a2g = ax_pair_a2g.pcolormesh(
        x, y, snr_db, shading="nearest", cmap="cividis",
        vmin=float(vmin), vmax=float(vmax), rasterized=True,
    )
    _decorate(ax_pair_a2g, x, y, bs, boxes, boresight)
    cbar_pair_a2g = fig_pair.colorbar(
        im_pair_a2g, ax=ax_pair_a2g, orientation="vertical",
        fraction=0.046, pad=0.03, aspect=22,
    )
    cbar_pair_a2g.set_label("Mean-power SNR (dB)", labelpad=5)
    _panel_label(ax_pair_a2g, "b")

    fig_pair.text(
        0.065, 0.035,
        "G2A median=%.3f, P(coverage≥0.5)=%.1f%%  |  "
        "A2G median=%.1f dB\n"
        "7 GBS, 21 sectors, 10 MHz links  |  "
        "150 buildings/km², 25%% footprint, height 10–60 m"
        % (
            float(np.median(coverage)),
            100.0 * float(np.mean(coverage >= 0.5)),
            float(np.median(snr_db)),
        ),
        ha="left", va="bottom", fontsize=6.1, linespacing=1.25,
    )
    base_pair = out_dir / "v59_dual_radio_maps"
    _save_figure(
        fig_pair, base_pair,
        axes=[ax_pair_g2a, ax_pair_a2g], panel_ids=["a", "b"],
        row_groups=[["a", "b"]],
        exclude_axes=[cbar_pair_g2a.ax, cbar_pair_a2g.ax],
        require_panel_labels=True,
    )

    provenance = {
        "figure_claim": (
            "The frozen V5.9 maps expose spatially distinct G2A coverage "
            "reliability and A2G uplink-capacity patterns."
        ),
        "figure_titles": False,
        "source_maps": {
            "G2A": {
                "path": _traceable_path(g2a_path),
                "sha256": _sha256(g2a_path),
            },
            "A2G": {
                "path": _traceable_path(a2g_path),
                "sha256": _sha256(a2g_path),
            },
        },
        "output_files": {
            "G2A": str(base_g2a.relative_to(ROOT)),
            "A2G": str(base_a2g.relative_to(ROOT)),
            "combined": str(base_pair.relative_to(ROOT)),
        },
        "G2A_statistics": {
            "min_coverage": float(coverage.min()),
            "median_coverage": float(np.median(coverage)),
            "p5_coverage": float(np.percentile(coverage, 5)),
            "max_coverage": float(coverage.max()),
            "fraction_coverage_ge_0_5": float(np.mean(coverage >= 0.5)),
        },
        "A2G_statistics_db": {
            "min": float(snr_db.min()),
            "median": float(np.median(snr_db)),
            "p95": float(np.percentile(snr_db, 95)),
            "max": float(snr_db.max()),
            "color_limits_p1_p99": [float(vmin), float(vmax)],
        },
        "configuration": g2a_meta["config"],
        "geometry_sha256": g2a_meta["geometry_sha256"],
    }
    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "G2A": base_g2a.with_suffix(".png"),
        "A2G": base_a2g.with_suffix(".png"),
        "combined": base_pair.with_suffix(".png"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map-dir",
        default=str(
            ROOT
            / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/figs_v59_radio_maps_20261204"),
    )
    args = parser.parse_args()
    for name, path in plot_maps(Path(args.map_dir), Path(args.out_dir)).items():
        print("%s=%s" % (name, path))


if __name__ == "__main__":
    main()
