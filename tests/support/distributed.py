# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run a self-test script or an app on real ranks through ``torchrun`` and gloo (CPU).

A rank that waits on a collective that never pairs hangs, and the launcher starts each
rank in a session of its own. `run_on_ranks` ends the whole tree at the timeout and fails
the test, so that a hang is a failure and not a stuck suite.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import psutil
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_on_ranks(
    target: Path | str,
    *args: str,
    module: bool = False,
    env: Mapping[str, str] | None = None,
    nproc: int = 2,
    timeout: float = 60,
) -> subprocess.CompletedProcess[str]:
    """
    Run *target* on *nproc* ranks and return the result of the launcher.

    The ranks run on the CPU with W&B off, and the repository is on their import path.

    Args:
        target: The self-test script, or the module of an app when *module* is true.
        *args: The arguments of the target.
        module: Whether *target* names a module that the launcher runs with ``-m``.
        env: Further environment variables of the ranks.
        nproc: The number of ranks.
        timeout: Seconds before the ranks count as hung.

    Returns:
        The launcher's exit code and output. The test asserts that the code is 0.
    """
    ranks_env = os.environ.copy()
    ranks_env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), *filter(None, [ranks_env.get("PYTHONPATH")])]
    )
    ranks_env |= {"CUDA_VISIBLE_DEVICES": "", "WANDB_MODE": "disabled", **(env or {})}
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            *(["-m"] if module else []),
            str(target),
            *args,
        ],
        cwd=str(REPO_ROOT),
        env=ranks_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        launcher = psutil.Process(process.pid)
        for proc in [*launcher.children(recursive=True), launcher]:
            proc.kill()
        process.communicate()
        pytest.fail(f"{target}: the ranks hung: their collectives did not pair")
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
