"""Compare U=4 Proposed and native Cao trajectories on the frozen G2A map."""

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
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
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


DEFAULT_PROPOSED = (
    ROOT
    / "results/v59_full_fitness/20261206_u4_n24_g10/pso/"
    "full-pso-u4-n24-g10-seed20261204_profile.json"
)
DEFAULT_CAO = (
    ROOT
    / "results/v59_baseline/20261206_cao_native_mcoa_pso/"
    "u4_paper_average_leg_reset/v59_u4_cao_native_profile.json"
)
DEFAULT_TASKS = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
DEFAULT_MAP = (
    ROOT
    / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m/"
    "RadioMap_G2A.npz"
)
DEFAULT_OUTDIR = ROOT / "results/figs_v59_u4_proposed_vs_cao_20261206"

UAV_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
INK = "#202020"
BUILDING = "#8A8A8A"
GRID = "#D5D5D5"
DEPOT_FACE = "#F0E442"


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
            "font.size": 6.8,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.1,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-u4-proposed-vs-cao",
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


def _point_at_fraction(
    points: np.ndarray,
    fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    target = float(fraction) * cumulative[-1]
    index = min(
        int(np.searchsorted(cumulative, target, side="right") - 1),
        len(lengths) - 1,
    )
    index = max(index, 0)
    if lengths[index] <= 1e-12:
        return points[index], np.asarray([1.0, 0.0])
    local = (target - cumulative[index]) / lengths[index]
    position = points[index] + local * (points[index + 1] - points[index])
    direction = (points[index + 1] - points[index]) / lengths[index]
    return position, direction


def _draw_routes(ax, route_results: list[dict]) -> None:
    polylines = [
        np.asarray(route["points_m"], dtype=float)
        for route in route_results
    ]
    for points in polylines:
        ax.plot(
            points[:, 0],
            points[:, 1],
            color="white",
            linewidth=2.9,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=6,
        )
    for uav_index, points in enumerate(polylines):
        color = UAV_COLORS[uav_index]
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=color,
            linewidth=1.35,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=7,
        )
        for fraction in (0.27, 0.72):
            position, direction = _point_at_fraction(points, fraction)
            arrow = FancyArrowPatch(
                position - direction * 50.0,
                position + direction * 50.0,
                arrowstyle="-|>",
                mutation_scale=6.7,
                linewidth=0,
                color=color,
                zorder=8,
            )
            ax.add_patch(arrow)


def _draw_tasks(
    ax,
    route_results: list[dict],
    task_xy: dict[int, tuple[float, float]],
) -> None:
    halo = [
        path_effects.withStroke(linewidth=1.7, foreground="white"),
    ]
    for uav_index, route in enumerate(route_results):
        for task_id in route["task_ids"]:
            x_m, y_m = task_xy[int(task_id)]
            ax.scatter(
                [x_m],
                [y_m],
                marker="o",
                s=21,
                facecolor="white",
                edgecolor=UAV_COLORS[uav_index],
                linewidth=1.0,
                zorder=10,
            )
            ax.text(
                x_m + 43.0,
                y_m + 43.0,
                str(int(task_id)),
                color=INK,
                fontsize=5.2,
                ha="left",
                va="bottom",
                zorder=11,
                path_effects=halo,
            )


def _draw_scale_bar(ax) -> None:
    x0, y0 = 150.0, 155.0
    length_m = 500.0
    halo = [path_effects.withStroke(linewidth=2.8, foreground="white")]
    ax.plot(
        [x0, x0 + length_m],
        [y0, y0],
        color=INK,
        linewidth=1.25,
        zorder=13,
        path_effects=halo,
    )
    for x_m in (x0, x0 + length_m):
        ax.plot(
            [x_m, x_m],
            [y0 - 30.0, y0 + 30.0],
            color=INK,
            linewidth=1.0,
            zorder=13,
            path_effects=halo,
        )
    ax.text(
        x0 + 0.5 * length_m,
        y0 + 48.0,
        "500 m",
        ha="center",
        va="bottom",
        fontsize=5.6,
        zorder=14,
        path_effects=[path_effects.withStroke(linewidth=1.6, foreground="white")],
    )


def _load_data(proposed_path: Path, cao_path: Path, task_path: Path):
    proposed = json.loads(proposed_path.read_text(encoding="utf-8"))
    cao = json.loads(cao_path.read_text(encoding="utf-8"))
    proposed_inner = proposed.get("refined_best")
    cao_inner = (cao.get("certified_best") or {}).get("inner")
    if not isinstance(proposed_inner, dict):
        raise ValueError("Proposed profile has no refined_best")
    if not isinstance(cao_inner, dict):
        raise ValueError("Cao profile has no certified_best.inner")
    if proposal_u := proposed_inner.get("uav_count"):
        if int(proposal_u) != 4:
            raise ValueError("Proposed profile is not U=4")
    if int(cao.get("uav_count", 0)) != 4:
        raise ValueError("Cao profile is not U=4")
    task_payload = json.loads(task_path.read_text(encoding="utf-8"))
    task_xy = {
        int(task["task_id"]): (float(task["x_m"]), float(task["y_m"]))
        for scenario in task_payload["scenarios"]
        for task in scenario["tasks"]
    }
    return proposed, proposed_inner, cao, cao_inner, task_payload, task_xy


def _write_source_data(
    path: Path,
    proposed_inner: dict,
    cao_inner: dict,
    task_xy: dict[int, tuple[float, float]],
):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "record_type",
                "method",
                "uav_index",
                "task_order",
                "task_id",
                "point_order",
                "x_m",
                "y_m",
                "energy_J",
                "makespan_s",
                "status",
                "g2a_feasible",
                "separation_feasible",
                "upload_feasible",
                "deadline_feasible",
                "battery_feasible",
            ]
        )
        for method, inner in (
            ("Proposed", proposed_inner),
            ("Cao", cao_inner),
        ):
            checks = inner.get("checks") or {}
            for uav_index, route in enumerate(inner["route_results"]):
                for point_order, (x_m, y_m) in enumerate(route["points_m"]):
                    writer.writerow(
                        [
                            "trajectory",
                            method,
                            uav_index,
                            "",
                            "",
                            point_order,
                            f"{float(x_m):.6f}",
                            f"{float(y_m):.6f}",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                        ]
                    )
                for task_order, task_id in enumerate(route["task_ids"]):
                    x_m, y_m = task_xy[int(task_id)]
                    writer.writerow(
                        [
                            "route_summary",
                            method,
                            uav_index,
                            task_order,
                            int(task_id),
                            0,
                            f"{float(x_m):.6f}",
                            f"{float(y_m):.6f}",
                            (
                                f"{float(inner['energy_J']):.9f}"
                                if task_order == 0
                                else ""
                            ),
                            (
                                f"{float(inner['makespan_s']):.9f}"
                                if task_order == 0
                                else ""
                            ),
                            inner.get("status", "") if task_order == 0 else "",
                            (
                                bool(checks.get("g2a"))
                                if task_order == 0
                                else ""
                            ),
                            (
                                bool(checks.get("separation"))
                                if task_order == 0
                                else ""
                            ),
                            (
                                bool(checks.get("upload"))
                                if task_order == 0
                                else ""
                            ),
                            (
                                bool(checks.get("deadline"))
                                if task_order == 0
                                else ""
                            ),
                            (
                                bool(checks.get("battery"))
                                if task_order == 0
                                else ""
                            ),
                        ]
                    )


def plot(
    *,
    proposed_path: Path,
    cao_path: Path,
    task_path: Path,
    map_path: Path,
    out_dir: Path,
) -> Path:
    (
        proposed_profile,
        proposed_inner,
        cao_profile,
        cao_inner,
        task_payload,
        task_xy,
    ) = _load_data(proposed_path, cao_path, task_path)
    depot = np.asarray(task_payload["start_m"], dtype=float)
    with np.load(map_path, allow_pickle=False) as payload:
        x_m = np.asarray(payload["x_m"], dtype=float)
        y_m = np.asarray(payload["y_m"], dtype=float)
        coverage = np.asarray(payload["coverage_probability"], dtype=float)
        gbs_xyz = np.asarray(payload["bs_xyz_m"], dtype=float)
        building_boxes = np.asarray(payload["building_boxes_m"], dtype=float)
        map_metadata = json.loads(str(payload["metadata_json"]))

    _style()
    fig = plt.figure(figsize=(180 / 25.4, 108 / 25.4), facecolor="white")
    grid = fig.add_gridspec(
        1,
        2,
        left=0.075,
        right=0.865,
        bottom=0.205,
        top=0.885,
        wspace=0.16,
    )
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    image = None
    buildings = _building_segments(building_boxes)

    panels = [
        (
            "a",
            "Proposed Method",
            proposed_inner,
        ),
        (
            "b",
            "Cao native MCO-A* + EEAP-PSO",
            cao_inner,
        ),
    ]
    for ax, (panel, title, inner) in zip(axes, panels):
        image = ax.pcolormesh(
            x_m,
            y_m,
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
                buildings,
                colors=BUILDING,
                linewidths=0.10,
                alpha=0.30,
                rasterized=True,
                zorder=1,
            )
        )
        _draw_routes(ax, inner["route_results"])
        _draw_tasks(ax, inner["route_results"], task_xy)
        ax.scatter(
            gbs_xyz[:, 0],
            gbs_xyz[:, 1],
            marker="^",
            s=31,
            facecolor="white",
            edgecolor=INK,
            linewidth=0.75,
            zorder=12,
        )
        ax.scatter(
            [depot[0]],
            [depot[1]],
            marker="*",
            s=92,
            facecolor=DEPOT_FACE,
            edgecolor=INK,
            linewidth=0.65,
            zorder=13,
        )
        ax.set_xlim(float(x_m[0]), float(x_m[-1]))
        ax.set_ylim(float(y_m[0]), float(y_m[-1]))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        ticks = np.arange(0.0, float(x_m[-1]) + 1.0, 1000.0)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(["%g" % (value / 1000.0) for value in ticks])
        ax.set_yticklabels(["%g" % (value / 1000.0) for value in ticks])
        ax.grid(color=GRID, linewidth=0.30, alpha=0.34, zorder=2)
        ax.text(
            0.0,
            1.018,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color=INK,
        )
        _panel_label(ax, panel)

    _draw_scale_bar(axes[0])
    cbar_ax = fig.add_axes([0.882, 0.205, 0.016, 0.68])
    colorbar = fig.colorbar(image, cax=cbar_ax)
    colorbar.set_label("G2A coverage probability", labelpad=5)
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))

    handles = [
        Line2D(
            [0],
            [0],
            color=UAV_COLORS[index],
            linewidth=1.5,
            label=f"UAV {index}",
        )
        for index in range(4)
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor=INK,
                markersize=5,
                label="Task",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="white",
                markeredgecolor=INK,
                markersize=5.8,
                label="GBS",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor=DEPOT_FACE,
                markeredgecolor=INK,
                markersize=7.6,
                label="Depot",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.46, 0.118),
        ncol=7,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.5,
    )

    proposed_checks = proposed_inner.get("checks") or {}
    cao_checks = cao_inner.get("checks") or {}
    min_sep = min(
        item["minimum_distance_m"] for item in proposed_inner["separation"]
    )
    fig.text(
        0.075,
        0.067,
        (
            f"Proposed: {proposed_inner['energy_J'] / 1000.0:.2f} kJ"
            f" | makespan {proposed_inner['makespan_s']:.2f} s"
            f" | V5.9 checks: {'pass' if all(proposed_checks.values()) else 'fail'}"
            f" | min separation {min_sep:.2f} m"
        ),
        ha="left",
        va="bottom",
        fontsize=5.7,
        color=INK,
    )
    fig.text(
        0.075,
        0.035,
        (
            f"Cao native: {cao_inner['energy_J'] / 1000.0:.2f} kJ"
            f" | makespan {cao_inner['makespan_s']:.2f} s"
            f" | paper G2A: {'pass' if cao_profile['status'] == 'FEASIBLE_CAO_PAPER_G2A' else 'fail'}"
            f" | V5.9 continuous G2A: {'pass' if cao_checks.get('g2a') else 'fail'}"
        ),
        ha="left",
        va="bottom",
        fontsize=5.7,
        color=INK,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "v59_u4_proposed_vs_cao_trajectories"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b"],
        row_groups=[["a", "b"]],
        exclude_axes=[colorbar.ax],
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)

    source_path = out_dir / "v59_u4_proposed_vs_cao_trajectories.source-data.csv"
    _write_source_data(source_path, proposed_inner, cao_inner, task_xy)
    provenance = {
        "figure_claim": (
            "Under identical tasks and depot, the Proposed Method and native "
            "Cao planner visit all tasks but produce different fleet routes and "
            "energy-time outcomes."
        ),
        "comparability_note": (
            "Cao is feasible under the paper's per-leg 10 m edge-average G2A "
            "contract and passes all non-G2A V5.9 checks; its V5.9 route-level "
            "continuous G2A diagnostic remains separate and fails."
        ),
        "sources": {
            "proposed_profile": {
                "path": str(proposed_path.relative_to(ROOT)),
                "sha256": _sha256(proposed_path),
            },
            "cao_profile": {
                "path": str(cao_path.relative_to(ROOT)),
                "sha256": _sha256(cao_path),
            },
            "tasks": {
                "path": str(task_path.relative_to(ROOT)),
                "sha256": _sha256(task_path),
            },
            "map": {
                "path": str(map_path.relative_to(ROOT)),
                "sha256": _sha256(map_path),
                "geometry_sha256": map_metadata["geometry_sha256"],
            },
            "source_data": str(source_path.relative_to(ROOT)),
        },
        "proposed": {
            "energy_J": float(proposed_inner["energy_J"]),
            "makespan_s": float(proposed_inner["makespan_s"]),
            "checks": proposed_checks,
            "routes": {
                f"UAV{index}": route["task_ids"]
                for index, route in enumerate(proposed_inner["route_results"])
            },
        },
        "cao": {
            "status": cao_profile["status"],
            "energy_J": float(cao_inner["energy_J"]),
            "makespan_s": float(cao_inner["makespan_s"]),
            "checks": cao_checks,
            "routes": {
                f"UAV{index}": route["task_ids"]
                for index, route in enumerate(cao_inner["route_results"])
            },
        },
    }
    provenance_path = (
        out_dir / "v59_u4_proposed_vs_cao_trajectories.provenance.json"
    )
    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return base.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposed", default=str(DEFAULT_PROPOSED))
    parser.add_argument("--cao", default=str(DEFAULT_CAO))
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS))
    parser.add_argument("--map", default=str(DEFAULT_MAP))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args()
    output = plot(
        proposed_path=Path(args.proposed).resolve(),
        cao_path=Path(args.cao).resolve(),
        task_path=Path(args.tasks).resolve(),
        map_path=Path(args.map).resolve(),
        out_dir=Path(args.out_dir).resolve(),
    )
    print(output)


if __name__ == "__main__":
    main()
