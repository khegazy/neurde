# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The pre-pass that fits a learned model's feature normalization
(`neurde/training/fitting.py`), on a real trainer over a real tiny rollout."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from neurde.checkpoints.interface import CheckpointInterfaceError
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision
from neurde.data.sample import SupervisedSample
from neurde.logging import NeurdeProcessLog
from neurde.normalization.robust_asinh import RobustAsinh
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.learned.mlp import MLP
from neurde.training.fitting import fit_learned_models
from neurde.training.train import TrainerClass
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, learned_entropic_overrides
from tests.support.training import initialize_trainer, trainer_for
from torch.utils.data import DataLoader, Dataset, Subset

CASE = "testing/minimal_entropic"
SI_CASE = (
    "++units.system=SI",
    "++units.characteristic_scales.density=2.0",
    "discretization.temporal.resolution=0.5",
)
"""A case whose numbers are not those of the lattice."""


def collision_trainer(
    tmp_path: Path, batch_size: int = 1
) -> tuple[TrainerClass, LearnedCollision[LearnedEntropicBGKCollision]]:
    trainer, model = trainer_for(
        CASE,
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
        batch_size=batch_size,
    )
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    return trainer, model


def robust(model: LearnedCollision[LearnedEntropicBGKCollision]) -> RobustAsinh:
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


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        (CASE, []),
        (
            "testing/minimal_weakly",
            [
                "collision=kbc/numeric/closed_form",
                "model=kbc_mlp",
                "model.collision.layer_widths=[-1,8,1]",
            ],
        ),
    ],
    ids=["entropic", "kbc"],
)
def test_the_output_scale_is_the_typical_departure_of_the_recorded_scale(
    tmp_path: Path, case: str, overrides: list[str]
) -> None:
    trainer, model = trainer_for(
        case,
        *overrides,
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
        batch_size=4,
    )
    assert isinstance(model, LearnedCollision)
    norm = narrow(model.feature_norm, RobustAsinh)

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
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)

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
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    trainer, model = collision_trainer(tmp_path)
    collate = trainer.train_loader.collate_fn

    def without_teacher(items: list[SupervisedSample]) -> SupervisedSample:
        batch = collate(items)
        return replace(batch, target=replace(batch.target, mesoscopic={}))

    with caplog.at_level(logging.INFO):
        fit_learned_models(
            model,
            DataLoader(
                narrow(trainer.train_loader.dataset, Dataset),
                collate_fn=without_teacher,
            ),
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


def fit(trainer: TrainerClass, model: LearnedCollision) -> None:
    fit_learned_models(
        model,
        trainer.train_loader,
        device=trainer.process_config.device,
        reconstructor=trainer.equilibrium_reconstructor,
        logger=trainer.process_log,
    )


@pytest.mark.parametrize("units", ["lattice", "SI"])
def test_the_network_reads_what_the_pre_pass_fitted(tmp_path: Path, units: str) -> None:
    """
    The fit opens the same brackets as a training step.

    Without the conversion of the units, the network of an SI case would read features
    far from order one.
    """
    trainer, model = trainer_for(
        CASE,
        *(SI_CASE if units == "SI" else ()),
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            feature_normalization={"type": "mean_center_std"},
        ),
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
        batch_size=2,
    )
    assert isinstance(model, MLP)
    fit(trainer, model)
    read: list[torch.Tensor] = []
    model.mlp_model.register_forward_pre_hook(lambda _, args: read.append(args[0]))

    with torch.no_grad():
        for batch in trainer.train_loader:
            model(batch.to(trainer.device).live_input(model))

    rows = torch.cat(read)
    varies = rows.std(0) > 1e-6
    assert varies.any()
    torch.testing.assert_close(
        rows.mean(0), torch.zeros_like(rows[0]), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        rows[:, varies].std(0), torch.ones_like(rows[0, varies]), atol=1e-2, rtol=0
    )


def test_the_fit_reads_the_batches_and_cells_that_the_config_names(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        CASE,
        *learned_entropic_overrides(
            "mlp", layer_widths=[-1, 8, 1], fit_batches=2, cells_per_batch=5
        ),
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
    )
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    collected: list[torch.Size] = []
    norm = robust(model)
    fit_statistics = norm.fit_statistics

    def recorded(cells: torch.Tensor, *, output: bool):
        collected.append(cells.shape)
        return fit_statistics(cells, output=output)

    norm.fit_statistics = recorded  # type: ignore[method-assign]
    fit(trainer, model)

    assert collected == [(model.input_feature_channels(), 10), (1, 10)]


def test_an_empty_loader_is_reported_and_fits_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    trainer, model = collision_trainer(tmp_path)

    with caplog.at_level(logging.WARNING):
        fit_learned_models(
            model,
            DataLoader(Subset(narrow(trainer.train_loader.dataset, Dataset), [])),
            device=trainer.process_config.device,
            logger=NeurdeProcessLog("neurde.tests.fitting"),
        )

    assert model.needs_fit
    assert any("no batch to fit" in message for message in caplog.messages)


def test_a_resume_under_another_scheme_is_refused(tmp_path: Path) -> None:
    """The flag `fitted` of the old scheme would vouch for statistics never computed."""
    trainer, model = trainer_for(
        CASE,
        *learned_entropic_overrides("mlp", layer_widths=[-1, 16, 1]),
        "runtime_logging.every_n=1",
        "task.train.loop.max_steps=3",
        task="train_collision",
        tmp_path=tmp_path / "a",
        steps=24,
    )
    trainer.train(model=model)
    saved = trainer.checkpoints.store.resume_path()
    assert saved is not None
    other, fresh = trainer_for(
        CASE,
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 16, 1],
            feature_normalization={"type": "mean_center_std"},
        ),
        f"task.train.from_checkpoint={saved}",
        task="train_collision",
        tmp_path=tmp_path / "b",
        steps=24,
        batch_size=1,
    )

    with pytest.raises(CheckpointInterfaceError, match="feature_normalization.type"):
        initialize_trainer(other, fresh)


def test_the_fit_rebuilds_an_equilibrium_that_the_dataset_lacks(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        CASE,
        *learned_entropic_overrides(
            "mlp", layer_widths=[-1, 8, 1], input_dists=["F", "Feq"]
        ),
        task="train_collision",
        tmp_path=tmp_path,
        steps=24,
        record_equilibria=False,
    )
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    assert trainer.equilibrium_reconstructor is not None

    fit(trainer, model)

    assert robust(model).is_fitted()
