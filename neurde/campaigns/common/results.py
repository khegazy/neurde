# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``RunResult``, the JSON file that a run writes for its campaign.

The file ``metrics/run_result.json`` holds the status, the objective, the metrics and
the checkpoint path of the run. This module also holds the functions that write and read
it. The train and simulate apps write the file. The sweep and grid runners read it. The
module is in ``campaigns.common`` because both kinds of caller import it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from neurde.utils.fs import PathLike, as_path, ensure_dir

RUN_RESULT_RELATIVE_PATH = Path("metrics") / "run_result.json"
RESULT_STATUS = Literal["completed", "interrupted", "failed", "timeout"]
RESULT_OBJECTIVE = Literal["minimize", "maximize"]


class RunResult(BaseModel):
    """
    The outcome of one run, as the JSON file it writes.

    The model forbids extra keys. A field written as ``None`` is left out of the file.
    The fields are documented in the comments above them.
    """

    model_config = ConfigDict(extra="forbid")

    # How the run ended. ``interrupted`` is a run that stopped for a shutdown request (a
    # signal or the walltime of its job) with work left: a continuation job or a resume
    # goes on from its checkpoint, so the result is not final. ``timeout`` is set by the
    # runner that stopped waiting for the file, and by a campaign that finds the Slurm
    # job of the run ended at its time limit.
    status: RESULT_STATUS
    # The value of the objective metric. None if the run reports none.
    objective: float | None = None
    # The name of the metric that ``objective`` holds.
    objective_metric: str = "best_valid_loss"
    # Whether a smaller or a larger objective is better.
    objective_goal: RESULT_OBJECTIVE = "minimize"
    # The metrics of the run, by name.
    metrics: dict[str, float | int | str | None] = Field(default_factory=dict)
    # The run directory, as a string.
    run_dir: str
    # The checkpoint of the run, as a string. None if the run has none.
    checkpoint_path: str | None = None
    # The message of a failed run.
    error: str | None = None
    # Further facts about the run, such as the case path and the task name.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_final(self) -> bool:
        """
        Tell whether the run that wrote this result has nothing left to do.

        Returns:
            False for an ``interrupted`` run, which a later job continues. True for every
            other status.
        """
        return self.status != "interrupted"


def run_result_path(run_dir: PathLike) -> Path:
    """
    Return the path of the run result file of a run directory.

    Args:
        run_dir: The run directory.

    Returns:
        The path ``<run_dir>/metrics/run_result.json``.
    """
    return as_path(run_dir) / RUN_RESULT_RELATIVE_PATH


def write_run_result(result: RunResult, path: PathLike | None = None) -> Path:
    """
    Write a run result file.

    The function creates the parent directory. It leaves out every field that is
    ``None``.

    Args:
        result: The run result to write.
        path: The file to write. Default: the result file of ``result.run_dir``.

    Returns:
        The path of the file.
    """
    output = as_path(path) if path is not None else run_result_path(result.run_dir)
    ensure_dir(output.parent)
    output.write_text(json.dumps(result.model_dump(exclude_none=True), indent=2))
    return output


def read_run_result(path_or_run_dir: PathLike) -> RunResult:
    """
    Read a run result file.

    Args:
        path_or_run_dir: The result file, or a run directory that holds one.

    Returns:
        The validated run result.
    """
    path = as_path(path_or_run_dir)
    if path.is_dir():
        path = run_result_path(path)
    return RunResult.model_validate(json.loads(path.read_text()))
