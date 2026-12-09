# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Integration tests for distributed halo exchange using ``torchrun`` + gloo (CPU).

Requires launching multiple processes. The ``distributed`` marker is skipped off Linux
by `tests/conftest.py` (gloo's hostname resolution hangs on macOS).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SELFTEST = Path(__file__).resolve().parent / "distributed_halo_selftest.py"


def _run_torchrun(nproc: int) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    # Ensure repo root is importable when pytest uses tmp or odd cwd
    py_path = env.get("PYTHONPATH", "")
    sep = os.pathsep
    if str(REPO_ROOT) not in py_path.split(sep):
        env["PYTHONPATH"] = f"{REPO_ROOT}{sep}{py_path}" if py_path else str(REPO_ROOT)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            str(SELFTEST),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.distributed
def test_distributed_halo_selftest_torchrun() -> None:
    """End-to-end gloo P2P halo test (1D four-rank + 2D 2x2 periodic)."""
    result = _run_torchrun(nproc=4)
    if result.returncode != 0:
        pytest.fail(
            "distributed_halo_selftest failed:\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
