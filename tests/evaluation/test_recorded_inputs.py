# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A stabilizer evaluated on its own refuses a rollout that lacks a field it must
differentiate.

An eval of a stabilizer has no grid, as its training has none, so the vorticity it reads
must be in the rollout. The eval refuses the run when it opens the data, before the
first score.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.evaluation.eval_context import build_eval_context, run_eval
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.rollout_files import written_rollout
from tests.support.training import trainer_for

CASE = "testing/minimal_weakly"
GRID = (
    "case.discretization.spatial.grid=[8,8]",
    "case.discretization.temporal.grid=24",
)
VORTICITY = "case.physics.output_variables=[vorticity]"


def _weights(tmp_path: Path) -> Path:
    """The weights of a ``stabilizer_deq`` that trained on a rollout with vorticity."""
    trainer, model = trainer_for(
        CASE,
        "model=stabilizer_deq",
        VORTICITY,
        task="train_collision",
        tmp_path=tmp_path,
    )
    trainer.train(model=model)
    path = tmp_path / "weights.pt"
    torch.save({"model": model.state_dict()}, path)
    return path


def _eval(tmp_path: Path, weights: Path, *overrides: str) -> None:
    run_cfg = compose_case(
        CASE,
        [
            f"paths.data_root={tmp_path}",
            f"paths.run_dir={tmp_path / 'eval'}",
            "model=stabilizer_deq",
            f"weights.stabilizer={weights}",
            "task.eval.dataset.min_time_index=0",
            "task.eval.evaluate.times=[1]",
            *GRID,
            *overrides,
        ],
        task="eval_collision",
    )
    run_eval(build_eval_context(run_cfg), tracker=RecordingTracker())


def test_a_stabilizer_that_reads_vorticity_is_refused_on_a_rollout_without_it(
    tmp_path: Path,
) -> None:
    weights = _weights(tmp_path)
    written_rollout(CASE, *GRID, tmp_path=tmp_path, steps=24)

    with pytest.raises(
        ValueError,
        match=r"stabilizer model \(entropic, entropy_root_deq\).*reads \['vorticity'\]",
    ):
        _eval(tmp_path, weights)


def test_a_stabilizer_that_reads_vorticity_is_scored_on_a_rollout_that_recorded_it(
    tmp_path: Path,
) -> None:
    weights = _weights(tmp_path)

    _eval(tmp_path, weights, VORTICITY)

    assert (tmp_path / "eval" / "results" / "training").is_dir()
