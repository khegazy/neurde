# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The torchinfo summary a training run prints (`neurde/training/model_summary.py`)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from tests.support.training import TrainTask, trainer_for


@pytest.mark.parametrize(
    ("case", "model", "task"),
    [
        ("testing/minimal", "learned_closure_mlp_f", "train_closure"),
        ("testing/minimal_weakly", "stabilizer_mlp", "train_collision"),
    ],
)
def test_a_closure_or_stabilizer_model_is_summarized_not_skipped(
    case: str,
    model: str,
    task: TrainTask,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Their forward takes a ``Fields`` carrier, which torchinfo's input-memory walk
    cannot sum: the carrier goes in as a keyword, and the summary is written."""
    with caplog.at_level(logging.WARNING):
        trainer_for(case, f"model={model}", task=task, tmp_path=tmp_path)

    assert "Skipping model summary" not in caplog.text
