# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The real Hydra apps (`python -m neurde.apps.<app>`) run as the subprocesses a user
starts."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def launch_app(
    app: str,
    overrides: Sequence[str],
    root: Path,
    label: str,
    case: str,
    *,
    compile: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, subprocess.CompletedProcess[str]]:
    """
    Run one Hydra app on *case* under *root* and return its run directory and the
    finished process, whatever its exit code (`run_app` fails on a non-zero one).

    The run directory is ``<root>/runs/<label>/run``, named by ``paths.run_dir`` alone: it
    is where the run writes, so a test leaves nothing in the working tree's ``outputs/``.

    The ``<root>/runs/<label>/run`` shape is not arbitrary. Eval finds the weights it
    evaluates by looking for a sibling training run (``run_dir.parent.parent /
    "train_solver"``), so the apps of one pipeline sit beside each other under *root*, as
    they do under ``outputs/``, and share its ``paths.data_root``. The identity key names
    the simulation directory, so every app of a pipeline must be given the same simulation overrides
    overrides.

    ``torch.compile`` is off unless *compile* (Inductor cannot build kernels on every
    machine; compiled runs belong to the ``compile`` marker). The app runs on CPU with
    the tracker off. *overrides* are further Hydra arguments (``task=...``). *env* adds
    environment variables of the app, such as ``SLURM_JOB_END_TIME``.
    """
    app_env = {
        **os.environ,
        "HDF5_USE_FILE_LOCKING": "FALSE",
        "MPI4PY_RC_INITIALIZE": "false",
        "MPI4PY_RC_FINALIZE": "false",
        **(env or {}),
    }
    run_dir = root / "runs" / label / "run"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            f"neurde.apps.{app}",
            (
                f"data=[{case}]"
                if any(
                    o.lstrip("+").startswith(
                        ("task=train", "task=eval", "task=coarse_grain")
                    )
                    for o in overrides
                )
                and not any("synthetic" in o for o in overrides)
                else f"sim={case}"
            ),
            "launch.device=cpu",
            f"launch.compile={str(compile).lower()}",
            "launch.tracker.enabled=false",
            f"++paths.data_root={root}",
            f"++paths.run_dir={run_dir}",
            *overrides,
        ],
        capture_output=True,
        text=True,
        timeout=3600,
        cwd=REPO_ROOT,
        env=app_env,
    )
    return run_dir, completed


def run_app(
    app: str,
    overrides: Sequence[str],
    root: Path,
    label: str,
    case: str,
    *,
    compile: bool = False,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Run one Hydra app on *case* under *root* (`launch_app`), failing with its output,
    not a bare exit code, and return its run directory."""
    run_dir, completed = launch_app(
        app, overrides, root, label, case, compile=compile, env=env
    )
    if completed.returncode != 0:
        pytest.fail(
            f"neurde.apps.{app} exited {completed.returncode}\n"
            f"--- stdout ---\n{completed.stdout[-4000:]}\n"
            f"--- stderr ---\n{completed.stderr[-4000:]}"
        )
    return run_dir
