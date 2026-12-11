"""Plot U=2/3/4 verified incumbent curves on three real effort axes."""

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


DEFAULT_PROFILES = {
    2: ROOT
    / "results/v59_diagnostics/20261205_u2_budget_060/v59_u2_ga_profile.json",
    3: ROOT
    / "results/v59_diagnostics/20261205_u3_budget_060/v59_u3_ga_profile.json",
    4: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_060/v59_u4_ga_profile.json",
}
DEFAULT_OUTDIR = ROOT / "results/v59_diagnostics/20261205_current_curves"
COLORS = {
    2: "#0072B2",
    3: "#D55E00",
    4: "#009E73",
}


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
            "svg.hashsalt": "v59-u234-ga-diagnostics",
        }
    )


def _generation_curve(profile: dict) -> tuple[np.ndarray, np.ndarray]:
    x_values = []
    y_values = []
    for item in profile["history"]:
        energy = item.get("best_feasible_energy_J")
        if energy is None:
            continue
        x_values.append(float(item["generation"]))
        y_values.append(float(energy) / 1000.0)
    return np.asarray(x_values), np.asarray(y_values)


def _candidate_curve(profile: dict, x_field: str) -> tuple[np.ndarray, np.ndarray]:
    x_values = []
    y_values = []
    best = None
    for record in profile["evaluated"]:
        if record.get("cache_hit"):
            continue
        energy = record.get("inner_energy_J")
        if record.get("inner_status") == "FEASIBLE" and energy is not None:
            energy = float(energy)
            if best is None or energy < best - 1e-9:
                best = energy
        if best is not None:
            x_values.append(float(record[x_field]))
            y_values.append(best / 1000.0)
    return np.asarray(x_values), np.asarray(y_values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        uav_count: json.loads(path.read_text(encoding="utf-8"))
        for uav_count, path in DEFAULT_PROFILES.items()
    }

    _style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(180 / 25.4, 72 / 25.4),
        gridspec_kw={"wspace": 0.22},
    )
    for ax, panel_id, x_label in zip(
        axes,
        ("a", "b", "c"),
        ("GA generation", "Cumulative inner calls", "GA wall-clock time (s)"),
    ):
        for uav_count, profile in sorted(payloads.items()):
            if x_label == "GA generation":
                x_values, y_values = _generation_curve(profile)
            elif x_label == "Cumulative inner calls":
                x_values, y_values = _candidate_curve(
                    profile, "cumulative_inner_calls"
                )
            else:
                x_values, y_values = _candidate_curve(profile, "elapsed_s")
            ax.step(
                x_values,
                y_values,
                where="post",
                color=COLORS[uav_count],
                linewidth=1.3,
                label=f"U = {uav_count}",
            )
            ax.scatter(
                x_values[-1],
                y_values[-1],
                s=18,
                facecolor="white",
                edgecolor=COLORS[uav_count],
                linewidth=0.9,
                zorder=4,
            )
        ax.set_xlabel(x_label)
        ax.text(
            0.01,
            1.02,
            panel_id,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    axes[1].set_ylabel("Best verified feasible energy (kJ)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        columnspacing=1.5,
        handlelength=2.0,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.18)
    fig.canvas.draw()

    base = out_dir / "v59_u234_ga_current_diagnostics"
    require_matplotlib_panel_alignment(
        fig,
        axes=[*axes],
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
    for uav_count, profile in sorted(payloads.items()):
        for x_axis, curve in (
            ("ga_generation", _generation_curve(profile)),
            (
                "cumulative_inner_calls",
                _candidate_curve(profile, "cumulative_inner_calls"),
            ),
            ("ga_wall_time_s", _candidate_curve(profile, "elapsed_s")),
        ):
            for x_value, y_value in zip(*curve):
                rows.append(
                    {
                        "uav_count": uav_count,
                        "x_axis": x_axis,
                        "x_value": x_value,
                        "best_feasible_energy_J": y_value * 1000.0,
                    }
                )
    source_csv = out_dir / "v59_u234_ga_current_diagnostics.source-data.csv"
    with source_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(base.with_suffix(".png"))
    print(source_csv)
    return 0


if __name__ == "__main__":
    main()
