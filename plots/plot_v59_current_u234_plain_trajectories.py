"""Plot current U=2/3/4 trajectories on plain white backgrounds."""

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


DEFAULT_PROFILES = {
    2: (
        ROOT
        / "results/v59_validation/20261205_edge_hold_formal_u2/"
        "v59_u2_ga_profile.json"
    ),
    3: (
        ROOT
        / "results/v59_validation/20261205_edge_hold_formal_u3/"
        "v59_u3_ga_profile.json"
    ),
    4: (
        ROOT
        / "results/v59_full_fitness/20261206_u4_n24_g10/pso/"
        "full-pso-u4-n24-g10-seed20261204_profile.json"
    ),
}
TASK_FILE = ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json"
DEFAULT_OUTDIR = ROOT / "results/figs_v59_current_u234_plain_trajectories_20261206"

UAV_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
INK = "#202020"
GRID = "#D6D6D6"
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
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.3,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-current-u234-plain-trajectories",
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
    for uav_index, route in enumerate(route_results):
        points = np.asarray(route["points_m"], dtype=float)
        color = UAV_COLORS[uav_index]
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=color,
            linewidth=1.45,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4,
        )
        for fraction in (0.27, 0.72):
            position, direction = _point_at_fraction(points, fraction)
            arrow = FancyArrowPatch(
                position - direction * 55.0,
                position + direction * 55.0,
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0,
                color=color,
                zorder=5,
            )
            ax.add_patch(arrow)


def _draw_tasks(
    ax,
    route_results: list[dict],
    task_xy: dict[int, tuple[float, float]],
) -> None:
    halo = [path_effects.withStroke(linewidth=1.7, foreground="white")]
    for uav_index, route in enumerate(route_results):
        for task_id in route["task_ids"]:
            x_m, y_m = task_xy[int(task_id)]
            ax.scatter(
                [x_m],
                [y_m],
                marker="o",
                s=22,
                facecolor="white",
                edgecolor=UAV_COLORS[uav_index],
                linewidth=1.0,
                zorder=7,
            )
            ax.text(
                x_m + 44.0,
                y_m + 44.0,
                str(int(task_id)),
                color=INK,
                fontsize=5.3,
                ha="left",
                va="bottom",
                zorder=8,
                path_effects=halo,
            )


def _load_profile(path: Path, uav_count: int) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    if int(profile["uav_count"]) != int(uav_count):
        raise ValueError(f"{path} is not U={uav_count}")
    best = profile.get("refined_best")
    if not isinstance(best, dict) or best.get("status") != "FEASIBLE":
        raise ValueError(f"{path} has no feasible refined_best")
    return profile


def _load_tasks() -> tuple[dict[int, tuple[float, float]], np.ndarray]:
    payload = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    task_xy = {
        int(task["task_id"]): (float(task["x_m"]), float(task["y_m"]))
        for scenario in payload["scenarios"]
        for task in scenario["tasks"]
    }
    depot = np.asarray(payload["start_m"], dtype=float)
    return task_xy, depot


def _write_source_data(
    path: Path,
    *,
    uav_count: int,
    inner: dict,
    task_xy: dict[int, tuple[float, float]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "record_type",
                "uav_count",
                "uav_index",
                "task_order",
                "task_id",
                "point_order",
                "x_m",
                "y_m",
            ]
        )
        for uav_index, route in enumerate(inner["route_results"]):
            for point_order, (x_m, y_m) in enumerate(route["points_m"]):
                writer.writerow(
                    [
                        "trajectory",
                        uav_count,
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
    profile = _load_profile(profile_path, uav_count)
    best = profile["refined_best"]
    route_results = best["route_results"]
    task_xy, depot = _load_tasks()

    _style()
    fig = plt.figure(figsize=(89 / 25.4, 110 / 25.4), facecolor="white")
    ax = fig.add_axes([0.17, 0.35, 0.75, 0.59])
    _draw_routes(ax, route_results)
    _draw_tasks(ax, route_results, task_xy)
    ax.scatter(
        [depot[0]],
        [depot[1]],
        marker="*",
        s=105,
        facecolor=DEPOT_FACE,
        edgecolor=INK,
        linewidth=0.7,
        zorder=9,
    )
    ax.set_xlim(0.0, 4000.0)
    ax.set_ylim(0.0, 4000.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ticks = np.arange(0.0, 4001.0, 1000.0)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["%g" % (value / 1000.0) for value in ticks])
    ax.set_yticklabels(["%g" % (value / 1000.0) for value in ticks])
    ax.grid(color=GRID, linewidth=0.40, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(
        f"U = {uav_count}  |  K = {sum(len(route['task_ids']) for route in route_results)}",
        fontsize=8.0,
        fontweight="bold",
        pad=6,
    )
    _panel_label(ax, f"U{uav_count}")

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
                markersize=5,
                label="Task",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor=DEPOT_FACE,
                markeredgecolor=INK,
                markersize=7.8,
                label="Depot",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.175),
        ncol=4 if uav_count == 2 else 3,
        columnspacing=1.15,
        handlelength=1.8,
        handletextpad=0.5,
    )
    min_separation = min(
        item["minimum_distance_m"] for item in best["separation"]
    )
    fig.text(
        0.14,
        0.028,
        (
            f"Fleet energy {best['energy_J'] / 1000.0:.2f} kJ"
            f" | makespan {best['makespan_s']:.2f} s"
            f" | min separation {min_separation:.2f} m"
        ),
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=INK,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"v59_u{uav_count}_current_trajectories_plain"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=[ax],
        panel_ids=[f"U{uav_count}"],
        row_groups=[],
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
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

    source_path = out_dir / f"v59_u{uav_count}_current_trajectories_plain.source-data.csv"
    _write_source_data(
        source_path,
        uav_count=uav_count,
        inner=best,
        task_xy=task_xy,
    )
    provenance = {
        "figure_claim": (
            f"The current U={uav_count} method visits every task exactly once "
            "and returns every UAV to the common depot under all implemented checks."
        ),
        "background": "plain white; no G2A map or building layer",
        "source_profile": str(profile_path.relative_to(ROOT)),
        "source_profile_sha256": _sha256(profile_path),
        "source_task_file": str(TASK_FILE.relative_to(ROOT)),
        "source_task_file_sha256": _sha256(TASK_FILE),
        "uav_count": uav_count,
        "task_count": sum(len(route["task_ids"]) for route in route_results),
        "routes": {
            f"UAV{index}": route["task_ids"]
            for index, route in enumerate(route_results)
        },
        "energy_J": float(best["energy_J"]),
        "makespan_s": float(best["makespan_s"]),
        "minimum_separation_m": float(min_separation),
        "checks": best["checks"],
        "source_data_csv": str(source_path.relative_to(ROOT)),
    }
    (out_dir / f"v59_u{uav_count}_current_trajectories_plain.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return base.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=[str(DEFAULT_PROFILES[2]), str(DEFAULT_PROFILES[3]), str(DEFAULT_PROFILES[4])],
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir).resolve()
    outputs = []
    for value in args.profiles:
        profile_path = Path(value).resolve()
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        uav_count = int(profile["uav_count"])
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
