# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.common.results`: the run result a sweep optimizer reads back."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.common.results import (
    RunResult,
    read_run_result,
    write_run_result,
)
from pydantic import ValidationError


def test_a_run_result_reads_back_as_written(tmp_path: Path) -> None:
    result = RunResult(
        status="completed",
        objective=0.25,
        metrics={"best_valid_loss": 0.25, "best_epoch": 3},
        run_dir=str(tmp_path),
    )

    loaded = read_run_result(write_run_result(result))

    assert loaded.status == "completed"
    assert loaded.metrics["best_valid_loss"] == 0.25


@pytest.mark.parametrize("status", ["completed", "failed", "timeout"])
def test_a_status_that_a_runner_writes_is_accepted(status: str, tmp_path: Path) -> None:
    assert RunResult.model_validate({"status": status, "run_dir": str(tmp_path)})


def test_a_status_that_no_runner_writes_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="status"):
        RunResult.model_validate({"status": "running", "run_dir": str(tmp_path)})
