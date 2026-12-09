# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The validation of a training run: `neurde/training/validation.py`."""

from __future__ import annotations

from pathlib import Path

from tests.support.training import trainer_for


def test_the_loaders_are_rebuilt_at_the_eval_batch_size_and_a_loader_of_that_size_is_kept(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, batch_size=2)
    validation = trainer.validation
    kept = validation.loaders["valid"]
    validation.batch_size = kept.batch_size

    validation.resize(model)

    assert validation.loaders["valid"] is kept

    validation.batch_size = 3
    validation.resize(model)

    assert validation.loaders["valid"] is not kept
    assert validation.loaders["valid"].batch_size == 3


def test_with_no_eval_batch_size_the_loaders_are_left_as_they_are(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, batch_size=2)
    validation = trainer.validation
    kept = dict(validation.loaders)
    validation.batch_size = None

    validation.resize(model)

    assert validation.loaders == kept


def test_a_run_scores_the_valid_loader_and_reports_its_loss_and_time(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, batch_size=2)

    results, loss, wall_time = trainer.validation.run(model, global_step=0)

    assert loss == float(results["valid"]["loss"].item())
    assert wall_time > 0.0


def test_a_run_that_acts_on_the_clock_is_scored_one_sample_at_a_time(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal", task="train_solver", tmp_path=tmp_path, batch_size=4
    )
    validation = trainer.validation
    validation.batch_size = None

    validation.resize(model)

    assert {loader.batch_size for loader in validation.loaders.values()} == {1}
