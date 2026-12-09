# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The consistent initial populations over two real ranks, launched with ``torchrun`` +
gloo.

Requires launching two processes. The ``distributed`` marker is skipped off Linux by
`tests/conftest.py` (gloo's hostname resolution hangs on macOS).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SELFTEST = Path(__file__).resolve().parent / "consistent_seed_selftest.py"


@pytest.mark.distributed
def test_the_seed_on_two_ranks_is_the_seed_on_the_whole_grid() -> None:
    """Every rank takes the same steps, and the bricks are those of the whole grid."""
    env = os.environ.copy()
    py_path = env.get("PYTHONPATH", "")
    if str(REPO_ROOT) not in py_path.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{REPO_ROOT}{os.pathsep}{py_path}" if py_path else str(REPO_ROOT)
        )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            str(SELFTEST),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        pytest.fail(
            "consistent_seed_selftest failed:\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
