# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The pre-pass that fits a learned model's feature normalization
(`neurde/training/fitting.py`), on a real trainer over a real tiny rollout."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision
from neurde.logging import NeurdeProcessLog
from neurde.normalization.robust_asinh import RobustAsinh
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.training.fitting import fit_learned_models
from neurde.training.train import TrainerClass
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, learned_entropic_overrides
from tests.support.training import trainer_for

CASE = "testing/minimal_entropic"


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


def robust(model: LearnedEntropicBGK[LearnedEntropicBGKCollision]) -> RobustAsinh:
    assert isinstance(model.feature_norm, RobustAsinh)
    return model.feature_norm


def test_a_fresh_model_is_fitted_to_the_train_split_before_its_first_step(
    tmp_path: Path,
) -> None:
    trainer, model = collision_trainer(tmp_path)
    norm = robust(model)
    assert model.needs_fit
    assert not norm.is_fitted() and not norm.is_fitted(output=True)

    trainer.train(model=model)

    assert norm.is_fitted() and norm.is_fitted(output=True)
    assert not model.needs_fit


def test_the_fit_is_the_robust_statistics_of_the_features_the_model_sees(
    tmp_path: Path,
) -> None:
    """Each channel's centre is its median and its scale its median absolute deviation
    over the batches the pre-pass read: recomputed here from the same loader."""
    trainer, model = collision_trainer(tmp_path, batch_size=4)
    norm = robust(model)
    batches = model.config.fit_batches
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
    torch.testing.assert_close(norm.center, center, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(norm.scale, scale, rtol=1e-9, atol=1e-12)


def test_the_output_scale_is_the_typical_departure_of_the_recorded_scale(
    tmp_path: Path,
) -> None:
    trainer, model = collision_trainer(tmp_path, batch_size=4)
    norm = robust(model)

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

    assert float(norm.output_scale) == pytest.approx(float(typical), rel=1e-6)


def test_a_model_that_carries_a_fit_is_not_fitted_again(tmp_path: Path) -> None:
    """A resumed or pretrained model's statistics are frozen: what the checkpoint holds is
    what it trains and runs on, whatever the batches it is shown now."""
    trainer, model = collision_trainer(tmp_path)
    trainer.train(model=model)
    norm = robust(model)
    center, scale = norm.center.clone(), norm.scale.clone()
    output_scale = norm.output_scale.clone()

    other, _ = collision_trainer(tmp_path / "other", batch_size=2)
    fit_learned_models(
        model,
        other.train_loader,
        device=other.process_config.device,
        logger=other.process_log,
    )

    torch.testing.assert_close(norm.center, center, rtol=0, atol=0)
    torch.testing.assert_close(norm.scale, scale, rtol=0, atol=0)
    torch.testing.assert_close(norm.output_scale, output_scale, rtol=0, atol=0)


def test_a_side_that_is_fitted_stays_frozen_while_the_other_is_fitted(
    tmp_path: Path,
) -> None:
    """A model whose features are fitted and whose output is not, because its data held
    no teacher scale, has only the output side fitted: the
    features it was trained on keep the scales it was trained with."""
    trainer, model = collision_trainer(tmp_path, batch_size=4)
    norm = robust(model)
    norm.load_state_dict(
        {
            **norm.state_dict(),
            "center": torch.full_like(norm.center, 0.25),
            "scale": torch.full_like(norm.scale, 7.0),
            "fitted": torch.tensor(True),
        }
    )
    assert model.needs_fit

    fit_learned_models(
        model,
        trainer.train_loader,
        device=trainer.process_config.device,
        reconstructor=trainer.equilibrium_reconstructor,
        logger=trainer.process_log,
    )

    assert norm.is_fitted(output=True)
    assert float(norm.output_scale) > 0.0
    assert (norm.scale == 7.0).all()
    assert (norm.center == 0.25).all()


def test_a_learned_collision_inside_a_solver_that_needs_a_fit_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A rollout has no pre-pass: the collision is left as it is, and the log says how
    to pretrain it."""
    trainer, model = trainer_for(
        CASE,
        "model=entropic_mlp",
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


def test_the_deq_on_the_scale_itself_is_fitted_on_its_features_alone(
    tmp_path: Path,
) -> None:
    """The dataset holds a teacher scale, which a model without an output side leaves."""
    trainer, model = trainer_for(
        CASE,
        *learned_entropic_overrides("deq", layer_widths=[-1, 8, 1]),
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
    )
    assert isinstance(model, LearnedEntropicBGK)

    fit_learned_models(
        model,
        trainer.train_loader,
        device=trainer.process_config.device,
        reconstructor=trainer.equilibrium_reconstructor,
        logger=trainer.process_log,
    )

    assert robust(model).is_fitted()
    assert not model.needs_fit


def test_a_batch_without_a_teacher_scale_leaves_the_output_unfitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trainer, model = collision_trainer(tmp_path)
    monkeypatch.setattr(type(model), "output_target", lambda self, target: None)

    with caplog.at_level(logging.INFO):
        fit_learned_models(
            model,
            trainer.train_loader,
            device=trainer.process_config.device,
            reconstructor=trainer.equilibrium_reconstructor,
            logger=NeurdeProcessLog("neurde.tests.fitting"),
        )

    norm = robust(model)
    assert norm.is_fitted() and not norm.is_fitted(output=True)
    assert (norm.output_scale == 1.0).all()
    assert any("no target for the output" in message for message in caplog.messages)


def test_a_tau_net_inside_a_solver_needs_no_fit() -> None:
    """It cannot train alone, so its default is a normalization that waits for none."""
    run_cfg = compose_case(
        "testing/minimal_weakly", ["model=tau_net"], task="train_solver"
    )
    solver, _ = build_solver(run_cfg)

    (collision,) = solver.learned_components().values()

    assert not collision.needs_fit
