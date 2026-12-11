"""Plot current GA versus the Cao EEAP-PSO baseline under matched budgets."""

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
from matplotlib.lines import Line2D
import numpy as np


SKILL_SCRIPTS = Path(
    os.environ.get(
        "NATURE_FIGURE_SCRIPTS",
        str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"),
    )
)
sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment


CURRENT = {
    2: ROOT
    / "results/v59_diagnostics/20261205_u2_budget_060/v59_u2_ga_profile.json",
    3: ROOT
    / "results/v59_diagnostics/20261205_u3_budget_060/v59_u3_ga_profile.json",
    4: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_060/v59_u4_ga_profile.json",
}
BASELINE = {
    2: ROOT
    / "results/v59_baseline/20261205_cao_eeap_pso/u2/v59_u2_cao_pso_profile.json",
    3: ROOT
    / "results/v59_baseline/20261205_cao_eeap_pso/u3/v59_u3_cao_pso_profile.json",
    4: ROOT
    / "results/v59_baseline/20261205_cao_eeap_pso/u4/v59_u4_cao_pso_profile.json",
}
DEFAULT_OUTDIR = ROOT / "results/v59_baseline/20261205_comparison"
COLORS = {2: "#0072B2", 3: "#D55E00", 4: "#009E73"}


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
            "legend.fontsize": 5.8,
            "legend.frameon": False,
            "axes.unicode_minus": False,
            "svg.hashsalt": "v59-ga-vs-cao-pso",
        }
    )


def _curve(profile: dict) -> tuple[np.ndarray, np.ndarray]:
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
            x_values.append(
                float(
                    record.get(
                        "cumulative_inner_calls",
                        record.get("inner_calls"),
                    )
                )
            )
            y_values.append(best / 1000.0)
    return np.asarray(x_values), np.asarray(y_values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    current = {
        u: json.loads(path.read_text(encoding="utf-8"))
        for u, path in CURRENT.items()
    }
    baseline = {
        u: json.loads(path.read_text(encoding="utf-8"))
        for u, path in BASELINE.items()
    }

    _style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 78 / 25.4),
        gridspec_kw={"width_ratios": [1.05, 1.55], "wspace": 0.28},
    )
    bar_ax, curve_ax = axes
    positions = np.arange(3, dtype=float)
    width = 0.34
    current_energy = [
        current[u]["best_energy_J"] / 1000.0 for u in (2, 3, 4)
    ]
    baseline_energy = [
        baseline[u]["best_energy_J"] / 1000.0 for u in (2, 3, 4)
    ]
    bar_ax.bar(
        positions - width / 2,
        current_energy,
        width,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.4,
        label="Current GA",
    )
    bar_ax.bar(
        positions + width / 2,
        baseline_energy,
        width,
        color="#B279A2",
        edgecolor="white",
        linewidth=0.4,
        label="Cao EEAP-PSO",
    )
    bar_ax.set_xticks(positions)
    bar_ax.set_xticklabels(["U = 2", "U = 3", "U = 4"])
    bar_ax.set_ylabel("Best feasible fleet energy (kJ)")
    bar_ax.set_ylim(
        0.0,
        max(current_energy + baseline_energy) * 1.25,
    )
    bar_ax.legend(
        loc="upper left",
        ncol=2,
        handlelength=1.5,
        columnspacing=0.9,
    )

    for uav_count in (2, 3, 4):
        for payload, linestyle in (
            (current[uav_count], "-"),
            (baseline[uav_count], "--"),
        ):
            x_values, y_values = _curve(payload)
            curve_ax.step(
                x_values,
                y_values,
                where="post",
                color=COLORS[uav_count],
                linestyle=linestyle,
                linewidth=1.25,
            )
    curve_ax.set_xlim(0, 60)
    curve_ax.set_ylim(140.0, 287.0)
    curve_ax.set_xlabel("Cumulative inner calls")
    curve_ax.set_ylabel("Best feasible fleet energy (kJ)")
    uav_handles = [
        Line2D([0], [0], color=COLORS[u], linewidth=1.5, label=f"U = {u}")
        for u in (2, 3, 4)
    ]
    method_handles = [
        Line2D([0], [0], color="#444444", linestyle="-", linewidth=1.2, label="Current GA"),
        Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.2, label="Cao EEAP-PSO"),
    ]
    curve_ax.legend(
        handles=uav_handles + method_handles,
        loc="lower left",
        ncol=3,
        handlelength=1.8,
        columnspacing=1.0,
    )
    for ax, label in zip(axes, ("a", "b")):
        ax.text(
            0.01,
            1.02,
            label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.18)
    fig.canvas.draw()

    base = out_dir / "v59_ga_vs_cao_eeap_pso"
    require_matplotlib_panel_alignment(
        fig,
        axes=list(axes),
        panel_ids=["a", "b"],
        json_out=str(base) + ".alignment.json",
        overlay_svg=str(base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
        exemptions=[
            {
                "panels": ["b"],
                "checks": ["panel-width"],
                "reason": "convergence panel uses the wider hero position",
            }
        ],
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

    source_csv = out_dir / "v59_ga_vs_cao_eeap_pso_curves.csv"
    rows = []
    for method, payloads in (("Current GA", current), ("Cao EEAP-PSO", baseline)):
        for uav_count, payload in payloads.items():
            x_values, y_values = _curve(payload)
            for call, energy in zip(x_values, y_values):
                rows.append(
                    {
                        "method": method,
                        "uav_count": uav_count,
                        "cumulative_inner_calls": call,
                        "best_feasible_energy_J": energy * 1000.0,
                    }
                )
    with source_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(base.with_suffix(".png"))
    print(source_csv)
    return 0


if __name__ == "__main__":
    main()
