"""Plot V5.9 full-fitness GA/PSO short generational experiment."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SKILL_SCRIPTS = Path(
    os.environ.get(
        "NATURE_FIGURE_SCRIPTS",
        str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"),
    )
)
sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment


GA_DIR = ROOT / "results/v59_full_fitness/20261206_u4_n24_g10/ga_uniform_local_period"
PSO_DIR = ROOT / "results/v59_full_fitness/20261206_u4_n24_g10/pso"
DEFAULT_OUTDIR = ROOT / "results/v59_full_fitness/20261206_u4_n24_g10/analysis_uniform"
COLORS = {"GA": "#0072B2", "PSO": "#D55E00"}


def _profile(root: Path) -> dict:
    paths = sorted(root.glob("*_profile.json"))
    if len(paths) != 1:
        raise ValueError(f"expected one profile in {root}")
    return json.loads(paths[0].read_text(encoding="utf-8"))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 6.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 6.9,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.9,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-u4-full-fitness",
        }
    )


def _history_curve(history: list[dict], x_field: str):
    rows = [
        row for row in history
        if row.get("best_feasible_energy_J") is not None
    ]
    return (
        np.asarray([float(row[x_field]) for row in rows]),
        np.asarray([float(row["best_feasible_energy_J"]) / 1000.0 for row in rows]),
    )


def _full_evaluation_curve(profile: dict):
    executed = sorted(
        (
            record
            for record in profile["evaluated"]
            if record.get("full_eval_executed")
        ),
        key=lambda record: int(record["full_eval_id"]),
    )
    x_values = []
    y_values = []
    best = None
    for record in executed:
        if record["status"] != "FEASIBLE" or record.get("energy_J") is None:
            continue
        energy = float(record["energy_J"])
        if best is None or energy < best:
            best = energy
            x_values.append(float(record["full_eval_id"]))
            y_values.append(best / 1000.0)
    return np.asarray(x_values), np.asarray(y_values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ga-dir", default=str(GA_DIR))
    parser.add_argument("--pso-dir", default=str(PSO_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = {
        "GA": _profile(Path(args.ga_dir)),
        "PSO": _profile(Path(args.pso_dir)),
    }

    _style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(180 / 25.4, 72 / 25.4),
        sharey=True,
        gridspec_kw={"wspace": 0.20},
    )
    for ax, panel, x_field, x_label in zip(
        axes,
        ("a", "b", "c"),
        ("generation", "full_eval_id", "elapsed_s"),
        ("Generation", "Cumulative full evaluations", "Wall-clock time (s)"),
    ):
        for method, profile in profiles.items():
            if x_field == "full_eval_id":
                x_values, y_values = _full_evaluation_curve(profile)
            else:
                x_values, y_values = _history_curve(profile["history"], x_field)
            ax.step(
                x_values,
                y_values,
                where="post",
                color=COLORS[method],
                linewidth=1.35,
                label=method,
            )
            ax.scatter(
                x_values,
                y_values,
                s=11,
                color=COLORS[method],
                edgecolor="white",
                linewidth=0.3,
                zorder=3,
            )
            if len(x_values):
                ax.scatter(
                    x_values[-1],
                    y_values[-1],
                    s=26,
                    facecolor="white",
                    edgecolor=COLORS[method],
                    linewidth=0.9,
                    zorder=4,
                )
        ax.set_xlabel(x_label)
        ax.text(
            0.01,
            1.02,
            panel,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    axes[0].set_ylabel("Best feasible fleet energy (kJ)")
    all_energy = [
        float(row["best_feasible_energy_J"]) / 1000.0
        for profile in profiles.values()
        for row in profile["history"]
        if row.get("best_feasible_energy_J") is not None
    ]
    energy_min = min(all_energy)
    energy_max = max(all_energy)
    padding = max(0.02, (energy_max - energy_min) * 0.15)
    axes[0].set_ylim(energy_min - padding, energy_max + padding)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        handlelength=2.0,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.18)
    fig.canvas.draw()
    base = out_dir / "v59_u4_full_fitness_generational"
    require_matplotlib_panel_alignment(
        fig,
        axes=list(axes),
        panel_ids=["a", "b", "c"],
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

    rows = []
    for method, profile in profiles.items():
        for x_field, x_axis in (
            ("generation", "generation"),
            ("full_eval_id", "full_evaluations"),
            ("elapsed_s", "wall_time_s"),
        ):
            if x_field == "full_eval_id":
                x_values, y_values = _full_evaluation_curve(profile)
            else:
                x_values, y_values = _history_curve(profile["history"], x_field)
            for x_value, y_value in zip(x_values, y_values):
                rows.append(
                    {
                        "method": method,
                        "x_axis": x_axis,
                        "x_value": x_value,
                        "best_feasible_energy_J": y_value * 1000.0,
                    }
                )
    source_path = out_dir / "v59_u4_full_fitness_generational.source-data.csv"
    with source_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "figure_claim": (
            "U=4 ten-generation full-fitness GA and PSO trajectories show the "
            "actual feasible-energy incumbent under the shared initial pool."
        ),
        "worker_note": (
            "Both methods used four independent evaluation workers. Wall-clock "
            "values are observed end-to-end runtimes and should not be treated "
            "as isolated accelerator benchmarks."
        ),
        "profiles": {
            method: str(
                sorted((Path(args.ga_dir) if method == "GA" else Path(args.pso_dir)).glob("*_profile.json"))[0]
            )
            for method in profiles
        },
        "source_data": str(source_path),
    }
    (out_dir / "v59_u4_full_fitness_generational.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(base.with_suffix(".png"))
    print(source_path)
    return 0


if __name__ == "__main__":
    main()
