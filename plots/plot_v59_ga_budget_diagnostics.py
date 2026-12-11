"""Plot U=4 GA incumbent curves against iterations, calls and wall time."""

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
    60: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_060/v59_u4_ga_profile.json",
    120: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_120/v59_u4_ga_profile.json",
    240: ROOT
    / "results/v59_diagnostics/20261205_u4_budget_240/v59_u4_ga_profile.json",
}
DEFAULT_OUTDIR = ROOT / "results/v59_diagnostics/20261205_budget_curves"
COLORS = {
    60: "#0072B2",
    120: "#D55E00",
    240: "#009E73",
}
INK = "#202020"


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
            "svg.hashsalt": "v59-u4-ga-budget-diagnostics",
        }
    )


def _payloads() -> dict[int, dict]:
    return {
        budget: json.loads(path.read_text(encoding="utf-8"))
        for budget, path in DEFAULT_PROFILES.items()
    }


def _candidate_curve(profile: dict, x_field: str) -> tuple[np.ndarray, np.ndarray]:
    x_values = [0.0]
    y_values = []
    best = None
    for record in profile["evaluated"]:
        if record.get("cache_hit"):
            continue
        if record.get("inner_status") == "FEASIBLE" and record.get(
            "inner_energy_J"
        ) is not None:
            energy = float(record["inner_energy_J"])
            if best is None or energy < best:
                best = energy
        if best is not None:
            x = float(record[x_field])
            if x_values and x <= x_values[-1]:
                x = x_values[-1] + 1e-9
            x_values.append(x)
            y_values.append(best / 1000.0)
    if not y_values:
        return np.asarray([]), np.asarray([])
    x_values[0] = 0.0
    y_values.insert(0, y_values[0])
    return np.asarray(x_values), np.asarray(y_values)


def _generation_curve(profile: dict) -> tuple[np.ndarray, np.ndarray]:
    history = profile["history"]
    x_values = []
    y_values = []
    best = None
    for item in history:
        if item.get("best_feasible_energy_J") is None:
            continue
        energy = float(item["best_feasible_energy_J"])
        if best is None or energy < best:
            best = energy
        x_values.append(float(item["generation"]))
        y_values.append(best / 1000.0)
    return np.asarray(x_values), np.asarray(y_values)


def _write_source_data(
    path: Path,
    payloads: dict[int, dict],
) -> None:
    rows = []
    for budget, profile in sorted(payloads.items()):
        x_gen, y_gen = _generation_curve(profile)
        for x, y in zip(x_gen, y_gen):
            rows.append(
                {
                    "budget_inner_calls": budget,
                    "x_axis": "ga_generation",
                    "x_value": x,
                    "best_feasible_energy_J": y * 1000.0,
                }
            )
        for x_field, x_axis in (
            ("cumulative_inner_calls", "cumulative_inner_calls"),
            ("elapsed_s", "wall_time_s"),
        ):
            x_values, y_values = _candidate_curve(profile, x_field)
            for x, y in zip(x_values, y_values):
                rows.append(
                    {
                        "budget_inner_calls": budget,
                        "x_axis": x_axis,
                        "x_value": x,
                        "best_feasible_energy_J": y * 1000.0,
                    }
                )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTDIR))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = _payloads()

    _style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(180 / 25.4, 72 / 25.4),
        sharey=True,
        gridspec_kw={"wspace": 0.22},
    )
    for ax, panel_id, x_label in zip(
        axes,
        ("a", "b", "c"),
        ("GA generation", "Cumulative inner calls", "Wall-clock time (s)"),
    ):
        for budget, profile in sorted(payloads.items()):
            if x_label == "GA generation":
                x_values, y_values = _generation_curve(profile)
            elif x_label == "Cumulative inner calls":
                x_values, y_values = _candidate_curve(
                    profile, "cumulative_inner_calls"
                )
            else:
                x_values, y_values = _candidate_curve(profile, "elapsed_s")
            if not len(x_values):
                continue
            ax.step(
                x_values,
                y_values,
                where="post",
                color=COLORS[budget],
                linewidth=1.35,
                label=f"Budget {budget}",
            )
            ax.scatter(
                x_values[-1],
                y_values[-1],
                s=20,
                facecolor="white",
                edgecolor=COLORS[budget],
                linewidth=0.95,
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
    axes[0].set_ylabel("Best feasible fleet energy (kJ)")
    all_energy = [
        float(item["best_feasible_energy_J"]) / 1000.0
        for profile in payloads.values()
        for item in profile["history"]
        if item.get("best_feasible_energy_J") is not None
    ]
    lower = np.floor(min(all_energy) / 5.0) * 5.0 - 2.0
    upper = np.ceil(max(all_energy) / 5.0) * 5.0 + 2.0
    axes[0].set_ylim(lower, upper)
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
    fig.subplots_adjust(left=0.095, right=0.985, top=0.84, bottom=0.18)
    fig.canvas.draw()

    base = out_dir / "v59_u4_ga_budget_curves"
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

    source_csv = out_dir / "v59_u4_ga_budget_curves.source-data.csv"
    _write_source_data(source_csv, payloads)
    summary = {
        budget: {
            "max_inner_calls": profile["max_inner_calls"],
            "inner_calls": profile["inner_calls"],
            "generations": len(profile["history"]),
            "best_energy_J": profile["best_energy_J"],
            "wall_time_s": profile.get("wall_time_s"),
            "termination_reason": profile.get("termination_reason"),
        }
        for budget, profile in payloads.items()
    }
    (out_dir / "v59_u4_ga_budget_curves.provenance.json").write_text(
        json.dumps(
            {
                "figure_claim": (
                    "Additional inner-call budgets are diagnosed on absolute "
                    "generation, cumulative-call and wall-time axes."
                ),
                "profiles": {str(k): str(v) for k, v in DEFAULT_PROFILES.items()},
                "summary": summary,
                "wall_time_note": (
                    "The three budget runs were executed concurrently on one "
                    "12-core machine; wall time is actual but not a controlled "
                    "single-job benchmark."
                ),
                "source_data": str(source_csv),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(base.with_suffix(".png"))
    print(source_csv)
    return 0


if __name__ == "__main__":
    main()
