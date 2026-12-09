# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A shutdown request that one rank receives stops every rank at the same step, through
``torchrun`` + gloo (CPU).

The ``distributed`` marker is skipped off Linux by `tests/conftest.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.distributed import run_on_ranks
from tests.support.rollout_files import written_rollout

SELFTEST = Path(__file__).resolve().parent / "shutdown_selftest.py"


@pytest.mark.distributed
def test_a_shutdown_request_on_one_rank_stops_every_rank_at_the_same_step(
    tmp_path: Path,
) -> None:
    written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=40,
        io={"record_equilibria": True},
    )

    result = run_on_ranks(SELFTEST, env={"SHUTDOWN_DIR": str(tmp_path)})

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
