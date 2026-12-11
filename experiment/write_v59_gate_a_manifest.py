"""Write a reproducible Gate A source/configuration/certificate manifest."""

from __future__ import annotations

import argparse
import difflib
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


def _file_record(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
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
    parser.add_argument(
        "--out-dir",
        default=str(
            ROOT / "results/v59_validation/20261210_gate_a_closure"
        ),
    )
    args = parser.parse_args(argv)

    source_paths = [
        ROOT / "v59/path_planner.py",
        ROOT / "v59/resource_mcoa.py",
        ROOT / "v59/inner_evaluator.py",
        ROOT / "v59/parallel_eval.py",
        ROOT / "v59/micro_validation.py",
        ROOT / "tests/test_v59_resource_mcoa.py",
        ROOT / "experiment/run_v59_g2a_planner_control.py",
        ROOT / "experiment/analyze_v59_g2a_planner_control.py",
        ROOT / "experiment/write_v59_gate_a_manifest.py",
        ROOT / "docs/v59/GATE_A_G2A_MCOA_IMPLEMENTATION_AND_CONTROL_20261209.md",
    ]
    config_paths = [
        ROOT / "configs/v59/MultiUAV_System_Config_V5_9.json",
        ROOT / "configs/v59/MultiUAV_Task_Scenarios_V5_1.json",
        ROOT / "configs/v59/formal_protocol.json",
        ROOT / "configs/v59/radio_map_manifest.json",
    ]
    map_path = (
        ROOT
        / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m/"
        "RadioMap_G2A.npz"
    )
    a2g_path = (
        ROOT
        / "results/v43_radio_maps_20261203_d150_f025_dlul10mhz_h10_60m/"
        "RadioMap_A2G.npz"
    )
    certificate_dir = (
        ROOT
        / "results/v59_validation/"
        "20261209_g2a_planner_control_u4_full_risk_budget"
    )
    certificate_paths = [
        certificate_dir / "v59_u4_g2a_planner_control.json",
        certificate_dir / "v59_u4_g2a_planner_control.csv",
        certificate_dir / "v59_u4_g2a_planner_control_legs.csv",
        certificate_dir / "v59_u4_g2a_planner_control_analysis.md",
    ]
    missing = [
        str(path)
        for path in [
            *source_paths,
            *config_paths,
            map_path,
            a2g_path,
            *certificate_paths,
        ]
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing Gate A artifacts: " + ", ".join(missing))

    out_dir = Path(args.out_dir)
    snapshot_dir = out_dir / "source_snapshot"
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True)
    snapshot_records = []
    diff_chunks = []
    for source in source_paths:
        relative = source.relative_to(ROOT)
        destination = snapshot_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        snapshot_records.append(_file_record(destination))
        diff_chunks.extend(
            difflib.unified_diff(
                [],
                source.read_text(encoding="utf-8").splitlines(keepends=True),
                fromfile="/dev/null",
                tofile=str(relative),
            )
        )
    diff_path = out_dir / "gate_a_source.diff"
    diff_path.write_text("".join(diff_chunks), encoding="utf-8")
    closure_readme = out_dir / "README.md"

    manifest = {
        "gate": "Gate A",
        "date": "2026-12-10",
        "base_commit": args.base_commit,
        "working_tree_commit_created": False,
        "working_tree_commit_note": (
            "Git index write was not available; exact source files are "
            "preserved in source_snapshot and gate_a_source.diff."
        ),
        "branch": subprocess.check_output(
            ["git", "-C", str(ROOT), "branch", "--show-current"],
            text=True,
        ).strip(),
        "tests": {
            "passed": int(args.tests_passed),
            "collected": int(args.tests_collected),
            "command": "./.venv/bin/python -m pytest tests/ -q",
        },
        "source_files": [_file_record(path) for path in source_paths],
        "source_snapshot_files": snapshot_records,
        "source_diff": _file_record(diff_path),
        "closure_readme": (
            _file_record(closure_readme)
            if closure_readme.is_file()
            else None
        ),
        "configuration_files": [_file_record(path) for path in config_paths],
        "map_files": [
            _file_record(map_path),
            _file_record(a2g_path),
        ],
        "control_certificates": [_file_record(path) for path in certificate_paths],
        "default_planner_mode": "service_aware",
        "gate_a_planner_mode": "resource_mcoa",
        "physical_model_changed": False,
        "map_changed": False,
        "task_data_changed": False,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(manifest_path)
    print(diff_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
