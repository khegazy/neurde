# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The pre-pass that fits a learned model's front end and chart
(`neurde/training/fitting.py`), on a real trainer over a real tiny rollout."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.training.fitting import fit_learned_models
from neurde.training.train import TrainerClass
from tests.support.training import trainer_for

CASE = "testing/minimal_stabilizer"


def collision_trainer(
    tmp_path: Path, batch_size: int = 1
) -> tuple[TrainerClass, LearnedEntropicBGK[LearnedEntropicBGKCollision]]:
    trainer, model = trainer_for(
        CASE,
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
        batch_size=batch_size,
    )
    assert isinstance(model, LearnedEntropicBGK)
    return trainer, model


def test_a_fresh_model_is_fitted_to_the_train_split_before_its_first_step(
    tmp_path: Path,
) -> None:
    trainer, model = collision_trainer(tmp_path)
    assert model.needs_fit
    assert not model.front_end.is_fitted

    trainer.train(model=model)

    assert model.front_end.is_fitted
    assert bool(model.chart.fitted)
    assert not model.needs_fit


def test_the_fit_is_the_robust_statistics_of_the_features_the_model_sees(
    tmp_path: Path,
) -> None:
    """Each channel's centre is its median and its scale its median absolute deviation
    over the batches the pre-pass read: recomputed here from the same loader."""
    trainer, model = collision_trainer(tmp_path, batch_size=4)
    batches = model.config.front_end.fit_batches
    features = []
    with torch.no_grad():
        for i, batch in enumerate(trainer.train_loader):
            if i >= batches:
                break
            sample = batch.to(trainer.device)
            if trainer.equilibrium_reconstructor is not None:
                sample = trainer.equilibrium_reconstructor.complete(model, sample)
            fields = sample.live_input(model)
            features.append(model.build_features(fields))
    cells = torch.cat(
        [f.movedim(1, 0).reshape(f.shape[1], -1) for f in features], dim=1
    )

    fit_learned_models(
        model,
        trainer.train_loader,
        device=trainer.process_config.device,
        reconstructor=trainer.equilibrium_reconstructor,
        logger=trainer.process_log,
    )

    center = cells.median(dim=1).values
    scale = (cells - center[:, None]).abs().median(dim=1).values
    # Every cell of these tiny grids is kept (64 <= cells_per_batch), so the statistics
    # are those of the whole sample, not an estimate.
    torch.testing.assert_close(model.front_end.center, center, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(model.front_end.scale, scale, rtol=1e-9, atol=1e-12)


def test_the_chart_scale_is_the_typical_departure_of_the_recorded_scale(
    tmp_path: Path,
) -> None:
    trainer, model = collision_trainer(tmp_path, batch_size=4)

    departures = []
    for batch in trainer.train_loader:
        departures.append(
            (batch.target.mesoscopic["entropic_scale"] - 2.0).abs().flatten()
        )
    typical = torch.cat(departures).median()

    fit_learned_models(
        model,
        trainer.train_loader,
        device=trainer.process_config.device,
        reconstructor=trainer.equilibrium_reconstructor,
        logger=trainer.process_log,
    )

    assert float(model.chart.scale) == pytest.approx(float(typical), rel=1e-6)


def test_a_model_that_carries_a_fit_is_not_fitted_again(tmp_path: Path) -> None:
    """A resumed or pretrained model's front end is frozen: what the checkpoint holds is
    what it trains and runs on, whatever the batches it is shown now."""
    trainer, model = collision_trainer(tmp_path)
    trainer.train(model=model)
    center, scale = model.front_end.center.clone(), model.front_end.scale.clone()
    chart_scale = model.chart.scale.clone()

    other, _ = collision_trainer(tmp_path / "other", batch_size=2)
    fit_learned_models(
        model,
        other.train_loader,
        device=other.process_config.device,
        logger=other.process_log,
    )

    torch.testing.assert_close(model.front_end.center, center, rtol=0, atol=0)
    torch.testing.assert_close(model.front_end.scale, scale, rtol=0, atol=0)
    torch.testing.assert_close(model.chart.scale, chart_scale, rtol=0, atol=0)


def test_a_front_end_that_is_fitted_stays_frozen_while_the_chart_is_fitted(
    tmp_path: Path,
) -> None:
    """A model whose checkpoint carried a front end but no chart (one from before the
    chart's scale was recorded, or a head swapped in) has only the chart fitted: the
    features it was trained on keep the scales it was trained with."""
    trainer, model = collision_trainer(tmp_path, batch_size=4)
    model.front_end.center.fill_(0.25)
    model.front_end.scale.fill_(7.0)
    model.front_end.fitted.fill_(True)
    model.front_end.is_fitted = True
    assert model.needs_fit

    fit_learned_models(
        model,
        trainer.train_loader,
        device=trainer.process_config.device,
        reconstructor=trainer.equilibrium_reconstructor,
        logger=trainer.process_log,
    )

    assert bool(model.chart.fitted)
    assert float(model.chart.scale) > 0.0
    assert (model.front_end.scale == 7.0).all()
    assert (model.front_end.center == 0.25).all()


def test_a_learned_collision_inside_a_solver_that_needs_a_fit_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A rollout has no pre-pass: the collision is left as it is, and the log says how
    to pretrain it."""
    trainer, model = trainer_for(
        CASE,
        "model=stabilizer_mlp",
        task="train_solver",
        tmp_path=tmp_path,
        steps=24,
    )

    with caplog.at_level(logging.WARNING):
        fit_learned_models(
            model,
            trainer.train_loader,
            device=trainer.process_config.device,
            logger=NeurdeProcessLog("neurde.tests.fitting"),
        )

    assert any("no pre-pass" in message for message in caplog.messages)
