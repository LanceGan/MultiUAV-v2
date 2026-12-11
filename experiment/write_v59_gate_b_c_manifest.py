"""Seal Gate B/C source, configuration, regression and result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path, *, relative_to: Path = ROOT) -> dict:
    return {
        "path": str(path.relative_to(relative_to)),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-commit",
        default="d3daa45f6a014a75477bdb0c5af01f50829c974e",
    )
    parser.add_argument("--tests-passed", type=int, required=True)
    parser.add_argument("--tests-collected", type=int, required=True)
    parser.add_argument("--test-duration-s", type=float, required=True)
    parser.add_argument(
        "--out-dir",
        default=str(
            ROOT / "results/v59_validation/20261211_gate_b_c_closure"
        ),
    )
    args = parser.parse_args(argv)

    source_paths = [
        ROOT / "v59/qaware_feedback.py",
        ROOT / "v59/resource_mcoa.py",
        ROOT / "v59/inner_evaluator.py",
        ROOT / "v59/parallel_eval.py",
        ROOT / "v59/full_fitness.py",
        ROOT / "tests/test_v59_qaware_resource_mcoa.py",
        ROOT / "tests/test_v59_qaware_feedback.py",
        ROOT / "tests/test_v59_full_fitness.py",
        ROOT / "experiment/run_v59_qaware_planner_control.py",
        ROOT / "experiment/run_v59_full_fitness.py",
        ROOT / "experiment/analyze_v59_qaware_ga.py",
        ROOT / "experiment/write_v59_gate_b_c_manifest.py",
        ROOT / "plots/plot_v59_qaware_ga_convergence.py",
        ROOT / "plots/plot_v59_current_u234_plain_trajectories.py",
        ROOT
        / "docs/v59/GATE_B_Q_AWARE_IMPLEMENTATION_AND_CONTROL_20261210.md",
        ROOT / "docs/v59/GATE_C_Q_AWARE_FULL_FITNESS_20261211.md",
    ]
    config_paths = [
        ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json",
        ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json",
        ROOT / "configs/v59/MultiUAV_Algorithm_Config_V5_9.json",
        ROOT / "configs/v59/formal_protocol.json",
        ROOT / "configs/v59/radio_map_manifest.json",
    ]
    map_paths = [
        ROOT
        / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m/"
        "RadioMap_G2A.npz",
        ROOT
        / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m/"
        "RadioMap_A2G.npz",
    ]
    result_dirs = [
        ROOT
        / "results/v59_validation/"
        "20261210_qaware_planner_control_u4_feedback",
        ROOT
        / "results/v59_gate_c/"
        "20261211_u4_n24_g5_qaware_v4",
    ]
    required_files = [*source_paths, *config_paths, *map_paths]
    missing = [str(path) for path in required_files if not path.is_file()]
    missing.extend(
        str(path) for path in result_dirs if not path.is_dir()
    )
    if missing:
        raise FileNotFoundError(
            "missing Gate B/C closure artifacts: " + ", ".join(missing)
        )

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise FileExistsError(
            f"closure directory already exists: {out_dir}"
        )
    out_dir.mkdir(parents=True)

    source_snapshot = out_dir / "source_snapshot"
    result_snapshot = out_dir / "result_snapshot"
    for source in source_paths:
        destination = source_snapshot / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    for result_dir in result_dirs:
        shutil.copytree(
            result_dir,
            result_snapshot / result_dir.name,
        )

    test_summary = {
        "command": "./.venv/bin/python -m pytest tests/ -q",
        "passed": int(args.tests_passed),
        "collected": int(args.tests_collected),
        "duration_s": float(args.test_duration_s),
        "final_source_state": True,
        "note": (
            "This is the final full-suite result after moving total-wall-time "
            "measurement to include the final Q-aware certificate."
        ),
    }
    test_summary_path = out_dir / "test_summary.json"
    test_summary_path.write_text(
        json.dumps(test_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    readme_path = out_dir / "README.md"
    readme_path.write_text(
        "\n".join(
            [
                "# Gate B/C closure snapshot",
                "",
                "This directory preserves the source, frozen configuration, maps,",
                "Gate B control result and Gate C full-fitness diagnostic result.",
                "",
                "The original 60-call result was not overwritten.",
                "",
                "Gate C is a single-seed diagnostic, not a convergence claim.",
                "All unresolved search outcomes remain NOT_FOUND.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    manifest = {
        "gate": "Gate B closure + Gate C diagnostic",
        "date": "2026-12-11",
        "base_commit": args.base_commit,
        "branch": subprocess.check_output(
            ["git", "-C", str(ROOT), "branch", "--show-current"],
            text=True,
        ).strip(),
        "head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "working_tree_commit_created": False,
        "working_tree_commit_note": (
            "The Git index is not writable in this session. Exact working-tree "
            "source files and result artifacts are preserved in snapshots."
        ),
        "tests": test_summary,
        "source_files": [_file_record(path) for path in source_paths],
        "source_snapshot_files": [
            _file_record(path, relative_to=out_dir)
            for path in sorted(source_snapshot.rglob("*"))
            if path.is_file()
        ],
        "configuration_files": [
            _file_record(path) for path in config_paths
        ],
        "map_files": [_file_record(path) for path in map_paths],
        "result_snapshot_files": [
            _file_record(path, relative_to=out_dir)
            for path in sorted(result_snapshot.rglob("*"))
            if path.is_file()
        ],
        "test_summary_file": _file_record(
            test_summary_path,
            relative_to=out_dir,
        ),
        "closure_readme": _file_record(readme_path, relative_to=out_dir),
        "gate_b": {
            "terminal_and_intermediate_upload_feedback": True,
            "synthetic_end_to_end_feedback_test": True,
            "collision_repaired_path_rescheduled": True,
            "collision_repaired_path_recomputes_time_theta_q_upload": True,
            "real_u4_level2_triggers": 0,
            "real_u4_feedback_replans": 0,
        },
        "gate_c": {
            "uav_count": 4,
            "task_count": 24,
            "population_size": 24,
            "generations": 5,
            "full_evaluations": 138,
            "termination_reason": "generation_limit",
            "best_energy_J": 213598.33019301604,
            "best_makespan_s": 323.61866388996253,
            "all_checks_pass": True,
            "search_wall_time_s": 1215.4466339999926,
            "final_certificate_runtime_s": 39.414742499997374,
            "status": "FEASIBLE",
        },
        "physical_model_changed": False,
        "map_changed": False,
        "task_data_changed": False,
        "system_constraints_changed": False,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(manifest_path)
    print(test_summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
