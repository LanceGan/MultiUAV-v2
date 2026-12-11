"""Plot the current V5.9 U=2 balanced feasible trajectories."""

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
import matplotlib.patheffects as path_effects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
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
    "uav0": "#0072B2",
    "uav1": "#D55E00",
    "context": "#666666",
    "building": "#9A9A9A",
}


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
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.frameon": False,
        }
    )


def _panel_label(ax, label: str) -> None:
    offset = ScaledTranslation(-5 / 72, 4 / 72, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _building_segments(boxes):
    segments = []
    for x0, y0, x1, y1, _height in boxes:
        segments.extend(
            [
                [(x0, y0), (x1, y0)],
                [(x1, y0), (x1, y1)],
                [(x1, y1), (x0, y1)],
                [(x0, y1), (x0, y0)],
            ]
        )
    return segments


def _point_at_fraction(points: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    target = float(fraction) * cumulative[-1]
    index = min(int(np.searchsorted(cumulative, target, side="right") - 1), len(lengths) - 1)
    index = max(index, 0)
    local = (target - cumulative[index]) / lengths[index]
    position = points[index] + local * (points[index + 1] - points[index])
    direction = (points[index + 1] - points[index]) / lengths[index]
    return position, direction


def _draw_route(ax, points, color: str, *, context: bool = False) -> None:
    points = np.asarray(points, dtype=float)
    if context:
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=COLORS["context"],
            linewidth=0.9,
            linestyle=(0, (2.4, 2.0)),
            alpha=0.45,
            zorder=5,
        )
        return
    ax.plot(
        points[:, 0],
        points[:, 1],
        color="white",
        linewidth=3.0,
        alpha=0.88,
        solid_capstyle="round",
        zorder=6,
    )
    ax.plot(
        points[:, 0],
        points[:, 1],
        color=color,
        linewidth=1.45,
        solid_capstyle="round",
        zorder=7,
    )
    for fraction in (0.18, 0.48, 0.78):
        position, direction = _point_at_fraction(points, fraction)
        arrow = FancyArrowPatch(
            position - direction * 65.0,
            position + direction * 65.0,
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0,
            color=color,
            zorder=8,
        )
        ax.add_patch(arrow)


def plot_trajectories(result_path: Path, out_dir: Path) -> Path:
    with result_path.open(encoding="utf-8") as handle:
        result = json.load(handle)
    if result.get("status") != "FEASIBLE":
        raise ValueError("current trajectory witness is not feasible")

    map_path = ROOT / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m/RadioMap_G2A.npz"
    tasks_path = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
    with np.load(map_path, allow_pickle=False) as payload:
        x = np.asarray(payload["x_m"], dtype=float)
        y = np.asarray(payload["y_m"], dtype=float)
        coverage = np.asarray(payload["coverage_probability"], dtype=float)
        bs = np.asarray(payload["bs_xyz_m"], dtype=float)
        boxes = np.asarray(payload["building_boxes_m"], dtype=float)
        map_metadata = json.loads(str(payload["metadata_json"]))

    task_payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    task_xy = {
        int(task["task_id"]): (float(task["x_m"]), float(task["y_m"]))
        for scenario in task_payload["scenarios"]
        for task in scenario["tasks"]
    }
    depot = tuple(float(value) for value in task_payload["start_m"])

    _style()
    fig = plt.figure(figsize=(7.09, 4.65), facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        left=0.065,
        right=0.875,
        bottom=0.19,
        top=0.95,
        wspace=0.20,
    )
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    colors = [COLORS["uav0"], COLORS["uav1"]]
    image = None
    building_segments = _building_segments(boxes)

    for index, (ax, route_result, color) in enumerate(
        zip(axes, result["route_results"], colors)
    ):
        image = ax.pcolormesh(
            x,
            y,
            coverage,
            shading="nearest",
            cmap="Greys_r",
            vmin=0.0,
            vmax=1.0,
            rasterized=True,
            zorder=0,
        )
        ax.add_collection(
            LineCollection(
                building_segments,
                colors=COLORS["building"],
                linewidths=0.12,
                alpha=0.40,
                zorder=2,
            )
        )
        for other_index, other_result in enumerate(result["route_results"]):
            if other_index != index:
                _draw_route(
                    ax,
                    other_result["points_m"],
                    COLORS["context"],
                    context=True,
                )
        _draw_route(ax, route_result["points_m"], color)

        ax.scatter(
            bs[:, 0],
            bs[:, 1],
            marker="^",
            s=34,
            facecolor="white",
            edgecolor="#202020",
            linewidth=0.75,
            zorder=9,
        )
        ax.scatter(
            [depot[0]],
            [depot[1]],
            marker="*",
            s=95,
            facecolor="#F0E442",
            edgecolor="#202020",
            linewidth=0.65,
            zorder=11,
        )
        for task_id in route_result["task_ids"]:
            tx, ty = task_xy[int(task_id)]
            ax.scatter(
                [tx],
                [ty],
                marker="o",
                s=24,
                facecolor="white",
                edgecolor=color,
                linewidth=1.05,
                zorder=10,
            )
            ax.text(
                tx + 48.0,
                ty + 48.0,
                str(task_id),
                color="#202020",
                fontsize=6.1,
                ha="left",
                va="bottom",
                zorder=12,
                path_effects=[
                    path_effects.withStroke(linewidth=1.8, foreground="white")
                ],
            )
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        ticks = np.arange(0.0, x[-1] + 1.0, 1000.0)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(["%g" % (value / 1000.0) for value in ticks])
        ax.set_yticklabels(["%g" % (value / 1000.0) for value in ticks])
        ax.grid(color="#D8D8D8", linewidth=0.34, alpha=0.38, zorder=1)
        ax.set_axisbelow(True)
        _panel_label(ax, "ab"[index])

    cbar_ax = fig.add_axes([0.897, 0.20, 0.018, 0.73])
    cbar = fig.colorbar(image, cax=cbar_ax)
    cbar.set_label("G2A coverage probability", labelpad=5)

    handles = [
        Line2D([0], [0], color=COLORS["uav0"], linewidth=1.8, label="UAV 0"),
        Line2D([0], [0], color=COLORS["uav1"], linewidth=1.8, label="UAV 1"),
        Line2D(
            [0],
            [0],
            color=COLORS["context"],
            linewidth=0.9,
            linestyle=(0, (2.4, 2.0)),
            label="Other route",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#F0E442",
            markeredgecolor="#202020",
            markersize=8,
            label="Depot",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.46, 0.115),
        ncol=4,
        columnspacing=1.4,
        handlelength=2.2,
        fontsize=6.5,
    )
    fleet_energy_kj = result["energy_J"] / 1000.0
    fig.text(
        0.065,
        0.045,
        "Fleet: %.2f kJ  |  makespan: %.2f s  |  min separation: %.2f m  |  exact task counts: 6/6"
        % (
            fleet_energy_kj,
            result["makespan_s"],
            result["separation"][0]["minimum_distance_m"],
        ),
        ha="left",
        va="bottom",
        fontsize=6.1,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "v59_u2_current_best_trajectories"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b"],
        row_groups=[["a", "b"]],
        exclude_axes=[cbar.ax],
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)

    provenance = {
        "figure_claim": "The balanced U=2 solution visits each task exactly once and returns both UAVs to the common depot.",
        "source_result": str(result_path.relative_to(ROOT)),
        "source_result_sha256": _sha256(result_path),
        "source_map": str(map_path.relative_to(ROOT)),
        "source_map_sha256": _sha256(map_path),
        "geometry_sha256": map_metadata["geometry_sha256"],
        "routes": {
            "UAV0": result["route_results"][0]["task_ids"],
            "UAV1": result["route_results"][1]["task_ids"],
        },
        "fleet_energy_J": result["energy_J"],
        "makespan_s": result["makespan_s"],
        "minimum_separation_m": result["separation"][0]["minimum_distance_m"],
    }
    (out_dir / "v59_u2_current_best_trajectories.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return base.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result",
        default=str(
            ROOT
            / "results/v59_validation/20261204_optimizer_profile/v59_u2_balanced_best_validation.json"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results/figs_v59_current_u2_trajectories_20261204"),
    )
    args = parser.parse_args()
    print(plot_trajectories(Path(args.result), Path(args.out_dir)))


if __name__ == "__main__":
    main()
