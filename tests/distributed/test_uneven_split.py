# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training and evaluation over a split that does not divide over the ranks, through
``torchrun`` + gloo (CPU).

The ``distributed`` marker is skipped off Linux by `tests/conftest.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.distributed import run_on_ranks
from tests.support.rollout_files import written_rollout

SELFTEST = Path(__file__).resolve().parent / "uneven_split_selftest.py"


@pytest.mark.distributed
def test_ranks_with_unequal_batches_train_and_score_every_sample_once(
    tmp_path: Path,
) -> None:
    written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=20,
        io={"record_equilibria": True},
    )

    result = run_on_ranks(SELFTEST, env={"UNEVEN_SPLIT_DIR": str(tmp_path)})

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
