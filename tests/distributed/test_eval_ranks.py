# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The eval app on two CPU ranks, started as ``torchrun`` starts it (gloo, CPU).

The ``distributed`` marker is skipped off Linux by `tests/conftest.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.common.results import read_run_result
from tests.support.apps import run_app
from tests.support.assertions import present
from tests.support.distributed import run_on_ranks
from tests.support.rollout_files import written_rollout

CASE = "testing/minimal"
SELFTEST = Path(__file__).resolve().parent / "eval_write_selftest.py"
STEPS = "++discretization.temporal.grid=60"


@pytest.mark.distributed
def test_the_eval_app_starts_a_cpu_group_and_finishes_on_two_ranks(
    tmp_path: Path,
) -> None:
    run_app("simulate", [STEPS], tmp_path, "sim", CASE)
    run_dir = tmp_path / "runs" / "eval" / "run"

    result = run_on_ranks(
        "neurde.apps.eval",
        f"data=[{CASE}]",
        "launch.device=cpu",
        "launch.compile=false",
        "launch.tracker.enabled=false",
        "distributed=torchrun",
        f"++paths.data_root={tmp_path}",
        f"++paths.run_dir={run_dir}",
        "task=eval",
        # The global batch splits over the two ranks.
        "task.eval.training_eval.dataset.batch_size=2",
        module=True,
        # HDF5 locks a file that a rank has open for write, so a second writer fails.
        env={"HDF5_USE_FILE_LOCKING": "TRUE"},
        timeout=120,
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert read_run_result(run_dir).status == "completed"
    assert (run_dir / "results" / "training" / "metric_evals_all.h5").is_file()


@pytest.mark.distributed
def test_a_backend_that_the_run_names_reaches_the_group(tmp_path: Path) -> None:
    written_rollout(CASE, tmp_path=tmp_path, steps=2)
    run_dir = tmp_path / "runs" / "eval" / "run"

    result = run_on_ranks(
        "neurde.apps.eval",
        f"data=[{CASE}]",
        "launch.device=cpu",
        "distributed=torchrun",
        "distributed.backend=nccl",
        f"++paths.data_root={tmp_path}",
        f"++paths.run_dir={run_dir}",
        "task=eval",
        module=True,
    )

    # NCCL needs a CUDA device, and the run has none: the group refuses to start.
    assert result.returncode != 0
    assert "nccl" in present(read_run_result(run_dir).error).lower()


@pytest.mark.distributed
def test_only_the_master_rank_writes_what_an_eval_produces(tmp_path: Path) -> None:
    written_rollout(CASE, tmp_path=tmp_path, steps=60)

    result = run_on_ranks(
        SELFTEST,
        env={"EVAL_WRITE_DIR": str(tmp_path), "HDF5_USE_FILE_LOCKING": "TRUE"},
        timeout=180,
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
