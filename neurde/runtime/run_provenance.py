# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The append-only run provenance sidecar, ``run_provenance.yaml``.

The file holds one launch record for each start of a run. A record names the host, the
process, the commit, the Slurm job and the overrides of the launch.

``neurde/runtime/launch.py`` imports :func:`record_run_launch`, and
``hydra/optimal_grid.py`` imports :func:`git_sha`. This file holds the format of the
record and the append. The launcher decides when to record.
"""

from __future__ import annotations

import os
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

PROVENANCE_FILENAME = "run_provenance.yaml"


def git_sha() -> str | None:
    """
    Return the commit that ``HEAD`` names in the working directory.

    Returns:
        The commit hash, or ``None`` outside a git checkout or when git fails or takes
        over 5 seconds.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = completed.stdout.strip()
    return sha or None


def _slurm_fields() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, attr in (
        ("SLURM_JOB_ID", "slurm_job_id"),
        ("SLURM_ARRAY_TASK_ID", "slurm_array_task_id"),
        ("SLURM_JOB_NAME", "slurm_job_name"),
        ("SLURM_SUBMIT_DIR", "slurm_submit_dir"),
    ):
        val = os.environ.get(key)
        if val not in (None, ""):
            out[attr] = val
    return out


def _expected_slurm_log_paths(run_dir: Path) -> dict[str, str | None]:
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return {"slurm_stdout": None, "slurm_stderr": None}
    logs = run_dir / "logs"
    job_dir = logs / job_id
    return {
        "slurm_stdout": str(job_dir / "slurm.out"),
        "slurm_stderr": str(job_dir / "slurm.err"),
    }


def build_launch_record(
    *,
    run_dir: str,
    simulation_name: str | None,
    case_id: str,
    task: str,
    stamp: str | None,
    resume_from: str | None,
    hydra_overrides: list[str] | None = None,
) -> dict[str, Any]:
    """
    Build the record of one launch.

    The record holds the start time in UTC, the host and the process. It holds the Slurm
    job fields when the environment has them, and the expected Slurm log paths. It adds
    ``git_sha`` when the working directory is a git checkout. It adds
    ``hydra_overrides`` when there are any.

    Args:
        run_dir: The run directory.
        simulation_name: The case as ``<group>/<case_id>``, or ``None``.
        case_id: The case id.
        task: The task name.
        stamp: The launch stamp that the ``STAMP`` environment variable carries, or
            ``None``.
        resume_from: The run directory that the launch resumes from, or ``None``.
        hydra_overrides: The Hydra overrides of the launch, or ``None``.

    Returns:
        The record as a plain dict.
    """
    record: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "run_dir": run_dir,
        "simulation_name": simulation_name,
        "case_id": case_id,
        "task": task,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "stamp": stamp,
        "resume_from": resume_from,
    }
    sha = git_sha()
    if sha is not None:
        record["git_sha"] = sha
    record.update(_slurm_fields())
    record.update(_expected_slurm_log_paths(Path(run_dir)))
    if hydra_overrides:
        record["hydra_overrides"] = list(hydra_overrides)
    return record


def append_run_provenance(run_dir: str | Path, record: dict[str, Any]) -> Path:
    """
    Append a record to ``run_provenance.yaml`` under a run directory.

    The function creates the directory and the file when they are missing. It replaces a
    ``launches`` entry that is not a list.

    Args:
        run_dir: The run directory.
        record: The launch record.

    Returns:
        The path of the sidecar file.
    """
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / PROVENANCE_FILENAME
    payload: dict[str, Any]
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
    else:
        payload = {}
    launches = payload.get("launches")
    if not isinstance(launches, list):
        launches = []
    launches.append(record)
    payload["launches"] = launches
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return path


def record_run_launch(
    *,
    run_dir: str,
    simulation_name: str | None,
    case_id: str,
    task: str,
    resume_from: str | None = None,
    hydra_overrides: list[str] | None = None,
) -> Path | None:
    """
    Record the start of a run in its provenance sidecar.

    The function reads the launch stamp from the ``STAMP`` environment variable.

    Args:
        run_dir: The run directory. An empty string records nothing.
        simulation_name: The case as ``<group>/<case_id>``, or ``None``.
        case_id: The case id.
        task: The task name.
        resume_from: The run directory that the launch resumes from, or ``None``.
        hydra_overrides: The Hydra overrides of the launch, or ``None``.

    Returns:
        The path of the sidecar file, or ``None`` when ``run_dir`` is empty.
    """
    if not run_dir:
        return None
    stamp = os.environ.get("STAMP")
    record = build_launch_record(
        run_dir=run_dir,
        simulation_name=simulation_name,
        case_id=case_id,
        task=task,
        stamp=stamp,
        resume_from=resume_from,
        hydra_overrides=hydra_overrides,
    )
    return append_run_provenance(run_dir, record)


__all__ = [
    "PROVENANCE_FILENAME",
    "append_run_provenance",
    "build_launch_record",
    "record_run_launch",
]
