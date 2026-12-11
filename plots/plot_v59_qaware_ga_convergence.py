"""Plot Q-aware full-fitness GA convergence against three diagnostic axes."""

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
from matplotlib.ticker import MultipleLocator


SKILL_SCRIPTS = Path(
    os.environ.get(
        "NATURE_FIGURE_SCRIPTS",
        str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"),
    )
)
sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment


DEFAULT_RUN_DIR = (
    ROOT
    / "results/v59_gate_c/20261211_u4_n24_g5_qaware_v4"
)
COLOR = "#1F5A94"


def _load_profile(run_dir: Path) -> dict:
    profiles = sorted(run_dir.glob("*_profile.json"))
    if len(profiles) != 1:
        raise ValueError(
            f"expected exactly one profile in {run_dir}, found {len(profiles)}"
        )
    return json.loads(profiles[0].read_text(encoding="utf-8"))


def _history_curve(profile: dict, x_field: str):
    rows = [
        row
        for row in profile["history"]
        if row.get("best_feasible_energy_J") is not None
    ]
    return (
        np.asarray([float(row[x_field]) for row in rows]),
        np.asarray(
            [float(row["best_feasible_energy_J"]) / 1000.0 for row in rows]
        ),
    )


def _evaluation_curve(profile: dict):
    records = sorted(
        profile["evaluated"],
        key=lambda row: int(row["full_eval_id"]),
    )
    x_values = []
    y_values = []
    best = None
    for record in records:
        if (
            record.get("status") == "FEASIBLE"
            and record.get("energy_J") is not None
        ):
            energy = float(record["energy_J"])
            if best is None or energy < best - 1e-9:
                best = energy
        if best is not None:
            x_values.append(float(record["full_eval_id"]))
            y_values.append(best / 1000.0)
    return np.asarray(x_values), np.asarray(y_values)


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
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 6.9,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "axes.unicode_minus": False,
        }
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--out-dir")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    profile = _load_profile(run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(183 / 25.4, 64 / 25.4),
        sharey=True,
        gridspec_kw={"wspace": 0.20},
    )
    evaluation_curve = _evaluation_curve(profile)
    panel_specs = (
        (
            "a",
            "Generation",
            _history_curve(profile, "generation"),
        ),
        (
            "b",
            "Cumulative full evaluations",
            evaluation_curve,
        ),
        (
            "c",
            "Search wall-clock time (s)",
            _history_curve(profile, "elapsed_s"),
        ),
    )
    for ax, panel, x_label, (x_values, y_values) in zip(
        axes,
        (item[0] for item in panel_specs),
        (item[1] for item in panel_specs),
        (item[2] for item in panel_specs),
    ):
        ax.step(
            x_values,
            y_values,
            where="post",
            color=COLOR,
            linewidth=1.45,
            label="Best feasible energy",
        )
        if panel == "b":
            marker_indices = np.concatenate(
                (
                    np.asarray([0], dtype=int),
                    np.flatnonzero(np.diff(y_values) > 1e-9) + 1,
                )
            )
        else:
            marker_indices = np.arange(len(x_values))
        ax.scatter(
            x_values[marker_indices],
            y_values[marker_indices],
            s=13,
            color=COLOR,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        ax.scatter(
            x_values[-1],
            y_values[-1],
            s=30,
            facecolor="white",
            edgecolor=COLOR,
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
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.35, alpha=0.8)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Best feasible fleet energy (kJ)")
    history_energy = [
        float(row["best_feasible_energy_J"]) / 1000.0
        for row in profile["history"]
        if row.get("best_feasible_energy_J") is not None
    ]
    energy_min = min(history_energy + evaluation_curve[1].tolist())
    energy_max = max(history_energy + evaluation_curve[1].tolist())
    padding = max(0.03, (energy_max - energy_min) * 0.16)
    axes[0].set_ylim(energy_min - padding, energy_max + padding)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.1))
    axes[0].set_xticks(profile["history"][0]["generation"] + np.arange(6))
    axes[1].set_xlim(0, max(profile["full_evaluations"], 1) + 2)
    axes[2].set_xlim(0, profile["search_wall_time_s"] * 1.02)

    fig.suptitle(
        "U=4, K=24, population=24, 5 generations: "
        "no improvement after generation 0",
        fontsize=7.2,
        y=0.985,
    )
    fig.subplots_adjust(left=0.105, right=0.992, top=0.815, bottom=0.19)
    fig.canvas.draw()

    base = out_dir / "v59_u4_qaware_ga_convergence"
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
    for axis_name, x_label, (x_values, y_values) in panel_specs:
        for x_value, y_value in zip(x_values, y_values):
            rows.append(
                {
                    "x_axis": axis_name,
                    "x_label": x_label,
                    "x_value": float(x_value),
                    "best_feasible_energy_J": float(y_value) * 1000.0,
                }
            )
    source_path = out_dir / "v59_u4_qaware_ga_convergence.source-data.csv"
    with source_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        "figure_claim": (
            "Under the frozen U=4, K=24 problem and full-fitness Q-aware GA, "
            "the incumbent feasible energy does not improve after generation 0."
        ),
        "planner_mode": profile["planner_mode"],
        "allow_level2": profile["allow_level2"],
        "full_evaluations": profile["full_evaluations"],
        "search_wall_time_s": profile["search_wall_time_s"],
        "profile": str(sorted(run_dir.glob("*_profile.json"))[0]),
        "source_data": str(source_path),
        "statistics_note": (
            "One deterministic seed and one run; curves are cumulative incumbent "
            "values, not confidence intervals across seeds."
        ),
    }
    (out_dir / "v59_u4_qaware_ga_convergence.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(base.with_suffix(".png"))
    print(source_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
