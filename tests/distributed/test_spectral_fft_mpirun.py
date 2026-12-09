# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Launch mpi4py-fft self-tests under mpirun (opt-in: ``-m distributed``, needs
``mpirun``)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REMAP = Path(__file__).resolve().parent / "spectral_fft_remap_selftest.py"
ROGALLO = Path(__file__).resolve().parent / "hit_rogallo_selftest.py"
SEED = Path(__file__).resolve().parent / "hit_seed_selftest.py"
STATE_CHECK = Path(__file__).resolve().parent / "hit_state_check_selftest.py"


def _mpirun(nproc: int, script: Path, *arguments: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    py_path = env.get("PYTHONPATH", "")
    sep = os.pathsep
    if str(REPO_ROOT) not in py_path.split(sep):
        env["PYTHONPATH"] = f"{REPO_ROOT}{sep}{py_path}" if py_path else str(REPO_ROOT)
    return subprocess.run(
        [
            "mpirun",
            "--oversubscribe",
            "-np",
            str(nproc),
            sys.executable,
            str(script),
            *arguments,
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("nproc", "mesh"),
    [(2, ("2", "1", "1")), (4, ("1", "2", "2"))],
    ids=["slab", "pencil"],
)
def test_spectral_fft_remap_mpirun(nproc: int, mesh: tuple[str, ...]):
    """The remap holds where the bricks and the FFT layout differ in two axes."""
    pytest.importorskip("mpi4py_fft")
    result = _mpirun(nproc, REMAP, "--mesh", *mesh)
    if result.returncode != 0:
        pytest.fail(
            "spectral_fft_remap_selftest failed:\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )


@pytest.mark.distributed
def test_hit_rogallo_mpirun():
    pytest.importorskip("mpi4py_fft")
    result = _mpirun(2, ROGALLO)
    if result.returncode != 0:
        pytest.fail(
            "hit_rogallo_selftest failed:\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("nproc", "arguments"),
    [
        (2, ()),
        (2, ("--variant", "SI_scaled")),
        (4, ("--mesh", "2", "2", "1")),
    ],
    ids=["slab", "scaled_units", "pencil"],
)
def test_hit_seed_mpirun(nproc: int, arguments: tuple[str, ...]):
    """The distributed seed holds the Chapman-Enskog stress, in any unit system and
    cut."""
    pytest.importorskip("mpi4py_fft")
    result = _mpirun(nproc, SEED, *arguments)
    if result.returncode != 0:
        pytest.fail(
            "hit_seed_selftest failed:\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )


@pytest.mark.distributed
@pytest.mark.parametrize("nproc", [2, 4])
def test_hit_state_check_mpirun(nproc: int):
    """The distributed state check reduces the numbers of the whole grid."""
    pytest.importorskip("mpi4py_fft")
    result = _mpirun(nproc, STATE_CHECK)
    if result.returncode != 0:
        pytest.fail(
            "hit_state_check_selftest failed:\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
