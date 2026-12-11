"""Plot V5.9 edge-hold fleet trajectories over the frozen G2A coverage map."""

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
import matplotlib.patheffects as path_effects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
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


DEFAULT_PROFILES = {
    2: ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u2/v59_u2_ga_profile.json",
    3: ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u3/v59_u3_ga_profile.json",
    4: ROOT
    / "results/v59_validation/20261205_edge_hold_formal_u4/v59_u4_ga_profile.json",
}
TASK_FILE = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
MAP_FILE = (
    ROOT
    / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m"
    / "RadioMap_G2A.npz"
)
DEFAULT_OUTDIR = ROOT / "results/figs_v59_edge_hold_trajectories_on_g2a_20261205"

UAV_COLORS = (
    "#D62728",  # red
    "#56B4E9",  # sky blue
    "#E7298A",  # magenta
    "#6A3D9A",  # deep purple
)
INK = "#202020"
BUILDING = "#8E8E8E"
GRID = "#D8D8D8"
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
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.4,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-uav-g2a-trajectory-figures",
        }
    )


def _load_scenario(uav_count: int) -> dict:
    payload = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    for scenario in payload["scenarios"]:
        if int(scenario["U"]) == int(uav_count):
            return scenario
    raise ValueError(f"task scenario for U={uav_count} not found")


def _load_profile(path: Path, uav_count: int) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if int(report["uav_count"]) != int(uav_count):
        raise ValueError(f"{path} does not contain U={uav_count}")
    best = report.get("refined_best")
    if not isinstance(best, dict) or best.get("status") != "FEASIBLE":
        raise ValueError(f"{path} has no feasible refined_best")
    if len(best["route_results"]) != uav_count:
        raise ValueError("route_results count does not match U")
    return report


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
        direction = np.asarray([1.0, 0.0])
        return points[index], direction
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
            linewidth=3.2,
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
            linewidth=1.45,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=7,
        )
        for fraction in (0.23, 0.68):
            position, direction = _point_at_fraction(points, fraction)
            arrow = FancyArrowPatch(
                position - direction * 52.0,
                position + direction * 52.0,
                arrowstyle="-|>",
                mutation_scale=7.5,
                linewidth=0,
                color=color,
                zorder=8,
            )
            ax.add_patch(arrow)


def _draw_task_markers(
    ax,
    route_results: list[dict],
    task_xy: dict[int, tuple[float, float]],
) -> None:
    label_effects = [
        path_effects.withStroke(linewidth=1.9, foreground="white"),
    ]
    for uav_index, route in enumerate(route_results):
        color = UAV_COLORS[uav_index]
        for task_id in route["task_ids"]:
            x_m, y_m = task_xy[int(task_id)]
            ax.scatter(
                [x_m],
                [y_m],
                marker="o",
                s=25,
                facecolor="white",
                edgecolor=color,
                linewidth=1.05,
                zorder=10,
            )
            ax.text(
                x_m + 48.0,
                y_m + 48.0,
                str(int(task_id)),
                color=INK,
                fontsize=5.9,
                ha="left",
                va="bottom",
                zorder=11,
                path_effects=label_effects,
            )


def _draw_scale_bar(ax) -> None:
    x0, y0 = 150.0, 165.0
    length_m = 500.0
    line_effects = [
        path_effects.withStroke(linewidth=3.0, foreground="white"),
    ]
    ax.plot(
        [x0, x0 + length_m],
        [y0, y0],
        color=INK,
        linewidth=1.4,
        solid_capstyle="butt",
        zorder=13,
        path_effects=line_effects,
    )
    for x in (x0, x0 + length_m):
        ax.plot(
            [x, x],
            [y0 - 35.0, y0 + 35.0],
            color=INK,
            linewidth=1.1,
            zorder=13,
            path_effects=line_effects,
        )
    ax.text(
        x0 + length_m / 2.0,
        y0 + 55.0,
        "500 m",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=INK,
        zorder=14,
        path_effects=[path_effects.withStroke(linewidth=1.8, foreground="white")],
    )


def _write_source_data(
    path: Path,
    *,
    uav_count: int,
    task_count: int,
    route_results: list[dict],
    task_xy: dict[int, tuple[float, float]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "record_type",
                "uav_count",
                "task_count",
                "uav_index",
                "task_order",
                "task_id",
                "point_order",
                "x_m",
                "y_m",
            ]
        )
        for uav_index, route in enumerate(route_results):
            for point_order, (x_m, y_m) in enumerate(route["points_m"]):
                writer.writerow(
                    [
                        "trajectory",
                        uav_count,
                        task_count,
                        uav_index,
                        "",
                        "",
                        point_order,
                        f"{float(x_m):.6f}",
                        f"{float(y_m):.6f}",
                    ]
                )
            for task_order, task_id in enumerate(route["task_ids"]):
                x_m, y_m = task_xy[int(task_id)]
                writer.writerow(
                    [
                        "task",
                        uav_count,
                        task_count,
                        uav_index,
                        task_order,
                        int(task_id),
                        0,
                        f"{float(x_m):.6f}",
                        f"{float(y_m):.6f}",
                    ]
                )


def plot_one(
    *,
    profile_path: Path,
    uav_count: int,
    out_dir: Path,
) -> Path:
    report = _load_profile(profile_path, uav_count)
    best = report["refined_best"]
    route_results = best["route_results"]
    scenario = _load_scenario(uav_count)
    task_count = int(scenario["K"])
    task_xy = {
        int(task["task_id"]): (float(task["x_m"]), float(task["y_m"]))
        for task in scenario["tasks"]
    }

    with np.load(MAP_FILE, allow_pickle=False) as payload:
        x_m = np.asarray(payload["x_m"], dtype=float)
        y_m = np.asarray(payload["y_m"], dtype=float)
        coverage = np.asarray(payload["coverage_probability"], dtype=float)
        gbs_xyz = np.asarray(payload["bs_xyz_m"], dtype=float)
        building_boxes = np.asarray(payload["building_boxes_m"], dtype=float)
        map_metadata = json.loads(str(payload["metadata_json"]))

    depot = np.asarray(
        json.loads(TASK_FILE.read_text(encoding="utf-8"))["start_m"],
        dtype=float,
    )

    _style()
    fig = plt.figure(figsize=(180 / 25.4, 180 / 25.4), facecolor="white")
    ax = fig.add_axes([0.07, 0.19, 0.76, 0.76])
    cbar_ax = fig.add_axes([0.86, 0.19, 0.018, 0.76])

    image = ax.pcolormesh(
        x_m,
        y_m,
        coverage,
        shading="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        rasterized=True,
        zorder=0,
    )
    ax.add_collection(
        LineCollection(
            _building_segments(building_boxes),
            colors=BUILDING,
            linewidths=0.11,
            alpha=0.26,
            rasterized=True,
            zorder=1,
        )
    )

    _draw_routes(ax, route_results)
    _draw_task_markers(ax, route_results, task_xy)

    ax.scatter(
        gbs_xyz[:, 0],
        gbs_xyz[:, 1],
        marker="^",
        s=35,
        facecolor="white",
        edgecolor=INK,
        linewidth=0.8,
        zorder=12,
    )
    ax.scatter(
        [depot[0]],
        [depot[1]],
        marker="*",
        s=105,
        facecolor=DEPOT_FACE,
        edgecolor=INK,
        linewidth=0.7,
        zorder=13,
    )
    _draw_scale_bar(ax)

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
    ax.set_axisbelow(False)
    ax.text(
        0.0,
        1.018,
        f"U = {uav_count}  |  K = {task_count}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=INK,
    )

    colorbar = fig.colorbar(image, cax=cbar_ax)
    colorbar.set_label("G2A coverage probability", labelpad=6)
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))

    handles = [
        Line2D(
            [0],
            [0],
            color=UAV_COLORS[index],
            linewidth=1.6,
            label=f"UAV {index}",
        )
        for index in range(uav_count)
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
                markeredgewidth=1.0,
                markersize=5.2,
                label="Task",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="white",
                markeredgecolor=INK,
                markersize=6.0,
                label="GBS",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor=DEPOT_FACE,
                markeredgecolor=INK,
                markersize=8.0,
                label="Depot",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.46, 0.072),
        ncol=min(7, len(handles)),
        columnspacing=1.25,
        handlelength=1.9,
        handletextpad=0.55,
        fontsize=6.3,
    )

    task_balance = "/".join(
        str(len(route["task_ids"])) for route in route_results
    )
    footer = (
        f"Seed {report['seed']}  |  Fleet energy {best['energy_J'] / 1000.0:.2f} kJ"
        f"  |  Makespan {best['makespan_s']:.2f} s"
        f"  |  Minimum separation {min(item['minimum_distance_m'] for item in best['separation']):.2f} m"
        f"  |  Tasks per UAV {task_balance}"
    )
    fig.text(
        0.07,
        0.022,
        footer,
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=INK,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"v59_u{uav_count}_trajectories_on_g2a"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax],
        panel_ids=["a"],
        exclude_axes=[colorbar.ax],
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(
        base.with_suffix(".png"),
        dpi=600,
        facecolor="white",
    )
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    plt.close(fig)

    source_data_path = out_dir / f"v59_u{uav_count}_trajectories_on_g2a.source-data.csv"
    _write_source_data(
        source_data_path,
        uav_count=uav_count,
        task_count=task_count,
        route_results=route_results,
        task_xy=task_xy,
    )
    provenance = {
        "figure_claim": (
            f"The U={uav_count} fleet completes all {task_count} tasks exactly once "
            "and returns to the common depot while satisfying the implemented constraints."
        ),
        "source_profile": str(profile_path.relative_to(ROOT)),
        "source_profile_sha256": _sha256(profile_path),
        "source_task_file": str(TASK_FILE.relative_to(ROOT)),
        "source_task_file_sha256": _sha256(TASK_FILE),
        "source_map": str(MAP_FILE.relative_to(ROOT)),
        "source_map_sha256": _sha256(MAP_FILE),
        "geometry_sha256": map_metadata["geometry_sha256"],
        "uav_count": uav_count,
        "task_count": task_count,
        "seed": int(report["seed"]),
        "routes": {
            f"UAV{index}": route["task_ids"]
            for index, route in enumerate(route_results)
        },
        "fleet_energy_J": float(best["energy_J"]),
        "makespan_s": float(best["makespan_s"]),
        "minimum_separation_m": float(
            min(item["minimum_distance_m"] for item in best["separation"])
        ),
        "checks": best["checks"],
        "source_data_csv": str(source_data_path.relative_to(ROOT)),
    }
    (out_dir / f"v59_u{uav_count}_trajectories_on_g2a.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return base.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUTDIR),
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=[
            str(DEFAULT_PROFILES[2]),
            str(DEFAULT_PROFILES[3]),
            str(DEFAULT_PROFILES[4]),
        ],
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    outputs = []
    for profile in args.profiles:
        profile_path = Path(profile).resolve()
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
        uav_count = int(payload["uav_count"])
        outputs.append(
            plot_one(
                profile_path=profile_path,
                uav_count=uav_count,
                out_dir=out_dir,
            )
        )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
