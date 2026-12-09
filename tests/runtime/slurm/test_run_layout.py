# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`slurm_scripts/lib/run_layout.sh`: the run directory layout the Slurm launch scripts
resolve, run through bash as the launcher does (no Slurm needed)."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUN_LAYOUT = REPO_ROOT / "slurm_scripts" / "lib" / "run_layout.sh"


def _run_layout(
    hydra_args: list[str],
    *,
    env: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], list[str]]:
    args_shell = " ".join(shlex.quote(item) for item in hydra_args)
    script = f"""
set -euo pipefail
source {shlex.quote(str(RUN_LAYOUT))}
hydra_args=({args_shell})
neurde_prepare_run_layout hydra_args
neurde_run_layout_hydra_extras hydra_args
printf 'NEURDE_RUN_DIR=%s\\n' "${{NEURDE_RUN_DIR:-}}"
printf 'STAMP=%s\\n' "${{STAMP:-}}"
printf 'NEURDE_RESUME_FROM=%s\\n' "${{NEURDE_RESUME_FROM:-}}"
for item in "${{hydra_args[@]}}"; do
  printf 'HYDRA_ARG_ITEM=%s\\n' "$item"
done
"""
    merged = os.environ.copy()
    if env:
        merged.update(env)
    completed = subprocess.run(
        ["bash", "-c", script],
        cwd=REPO_ROOT,
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )
    out: dict[str, str] = {}
    hydra_out: list[str] = []
    for line in completed.stdout.splitlines():
        if line.startswith("NEURDE_RUN_DIR="):
            out["NEURDE_RUN_DIR"] = line.split("=", 1)[1]
        elif line.startswith("STAMP="):
            out["STAMP"] = line.split("=", 1)[1]
        elif line.startswith("NEURDE_RESUME_FROM="):
            out["NEURDE_RESUME_FROM"] = line.split("=", 1)[1]
        elif line.startswith("HYDRA_ARG_ITEM="):
            hydra_out.append(line.split("=", 1)[1])
    if completed.returncode != 0:
        raise AssertionError(completed.stderr or completed.stdout)
    return completed.returncode, out, hydra_out


def test_hydra_run_dir_static_expands_case_fields() -> None:
    code, out, hydra = _run_layout(
        [
            "case=flow_around_objects/cylinder",
            "task=train_solver",
            "hydra.run.dir=outputs/${case.group}/${case.id}/${task.name}/static_job",
        ]
    )
    assert code == 0
    assert (
        out["NEURDE_RUN_DIR"]
        == "outputs/flow_around_objects/cylinder/train_solver/static_job"
    )
    assert out["STAMP"] == "static_job"
    hydra_run_dirs = [item for item in hydra if item.startswith("hydra.run.dir=")]
    assert hydra_run_dirs == [
        "hydra.run.dir=outputs/flow_around_objects/cylinder/train_solver/static_job"
    ]


def test_paths_run_dir_injects_hydra_run_dir_extra() -> None:
    code, out, hydra = _run_layout(
        [
            "case=acoustic/mvp",
            "task=train_closure",
            "paths.run_dir=outputs/acoustic/mvp/train_closure/my_run",
        ]
    )
    assert code == 0
    assert out["NEURDE_RUN_DIR"] == "outputs/acoustic/mvp/train_closure/my_run"
    assert any(
        item == "hydra.run.dir=outputs/acoustic/mvp/train_closure/my_run"
        for item in hydra
    )


def test_hydra_run_dir_expands_paths_run_dir_and_nested_stamp() -> None:
    code, out, hydra = _run_layout(
        [
            "case=flow_around_objects/cylinder_synthetic_pretrain",
            "task=train_closure",
            "paths.run_dir=outputs/scaling/cw128/seed",
            "hydra.run.dir=${paths.run_dir}/hydra/job_${oc.env:STAMP,${now:%y%m%d_%H%M%S_%f}}",
        ],
        env={"STAMP": "250710_010203_123456"},
    )
    assert code == 0
    expected = "outputs/scaling/cw128/seed/hydra/job_250710_010203_123456"
    assert out["NEURDE_RUN_DIR"] == expected
    assert out["STAMP"] == "250710_010203_123456"
    hydra_run_dirs = [item for item in hydra if item.startswith("hydra.run.dir=")]
    assert hydra_run_dirs == [f"hydra.run.dir={expected}"]


def test_resume_from_nests_fresh_hydra_job_dir() -> None:
    resume = "/tmp/prior_run"
    code, out, hydra = _run_layout(
        [
            "case=acoustic/mvp",
            "task=train_closure",
            f"paths.resume_from={resume}",
        ],
        env={"STAMP": "250726_120000_1"},
    )
    assert code == 0
    expected_hydra = f"{resume}/hydra/job_250726_120000_1"
    assert out["NEURDE_RUN_DIR"] == expected_hydra
    assert out["NEURDE_RESUME_FROM"] == resume
    assert out["STAMP"] == "250726_120000_1"
    assert any(item == f"hydra.run.dir={expected_hydra}" for item in hydra)
    assert not any(item == f"hydra.run.dir={resume}" for item in hydra)


def test_resume_from_rewrites_colocated_hydra_run_dir() -> None:
    resume = "/tmp/prior_run"
    code, out, hydra = _run_layout(
        [
            "case=acoustic/mvp",
            "task=train_closure",
            f"paths.resume_from={resume}",
            f"hydra.run.dir={resume}",
        ],
        env={"STAMP": "250726_120000_2"},
    )
    assert code == 0
    expected_hydra = f"{resume}/hydra/job_250726_120000_2"
    assert out["NEURDE_RUN_DIR"] == expected_hydra
    assert out["NEURDE_RESUME_FROM"] == resume
    hydra_run_dirs = [item for item in hydra if item.startswith("hydra.run.dir=")]
    assert hydra_run_dirs == [f"hydra.run.dir={expected_hydra}"]


def test_resume_from_keeps_distinct_hydra_run_dir() -> None:
    resume = "/tmp/prior_run"
    code, out, hydra = _run_layout(
        [
            "case=acoustic/mvp",
            "task=train_closure",
            f"paths.resume_from={resume}",
            "hydra.run.dir=outputs/scaling/w64/seed/hydra/job_fresh_stamp",
        ]
    )
    assert code == 0
    expected = "outputs/scaling/w64/seed/hydra/job_fresh_stamp"
    assert out["NEURDE_RUN_DIR"] == expected
    assert out["NEURDE_RESUME_FROM"] == resume
    hydra_run_dirs = [item for item in hydra if item.startswith("hydra.run.dir=")]
    assert hydra_run_dirs == [f"hydra.run.dir={expected}"]


def test_default_timestamp_injects_hydra_run_dir() -> None:
    code, out, hydra = _run_layout(
        [
            "case=acoustic/mvp",
            "task=simulate",
        ],
        env={"STAMP": "250628_120000_1"},
    )
    assert code == 0
    assert out["NEURDE_RUN_DIR"] == "outputs/acoustic/mvp/simulate/job_250628_120000_1"
    assert out["STAMP"] == "250628_120000_1"
    assert any(
        item == "hydra.run.dir=outputs/acoustic/mvp/simulate/job_250628_120000_1"
        for item in hydra
    )
