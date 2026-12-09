# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A trainer over a rollout written without its equilibria
(``io.record_equilibria=false``): `neurde/training/train.py` rebuilds them from the
observables on the device."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from neurde.evaluation.evaluate import evaluate
from neurde.training.train import TrainerClass
from tests.support.training import trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def _trained(
    tmp_path: Path, *, record_equilibria: bool
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    torch.manual_seed(0)
    trainer, model = trainer_for(
        "testing/minimal",
        # Validate every few steps, so the trainer's own validation pass runs.
        "runtime_logging.every_n=3",
        tmp_path=tmp_path,
        steps=12,
        grid=(4, 4),
        record_equilibria=record_equilibria,
    )
    trainer.train(model=model)
    return trainer, model


def test_a_trainer_without_recorded_equilibria_learns_what_it_would_have_with_them(
    tmp_path: Path,
) -> None:
    """Same run, same seed, one rollout holding ``Feq`` and one rebuilding it: the same
    weights after the epoch and the same validation numbers."""
    kept, kept_model = _trained(tmp_path / "kept", record_equilibria=True)
    omitted, omitted_model = _trained(tmp_path / "omitted", record_equilibria=False)

    assert kept.equilibrium_reconstructor is None
    assert omitted.equilibrium_reconstructor is not None
    # The validation the trainer ran at the end of its epoch scored the same targets.
    assert math.isfinite(kept.train_state.best_valid_loss)
    assert omitted.train_state.best_valid_loss == pytest.approx(
        kept.train_state.best_valid_loss
    )
    for want, got in zip(
        kept_model.parameters(), omitted_model.parameters(), strict=True
    ):
        torch.testing.assert_close(got.detach(), want.detach(), rtol=1e-9, atol=1e-12)

    def validate(
        trainer: TrainerClass, model: DistributedNeurdeModel
    ) -> dict[str, np.ndarray]:
        return evaluate(
            model,
            trainer.validation.loaders["valid"],
            None,
            trainer.process_config,
            loss_fxn=trainer.loss_fxn,
            eval_mask=trainer.validation.mask,
            equilibrium_reconstructor=trainer.equilibrium_reconstructor,
        )

    want, got = validate(kept, kept_model), validate(omitted, omitted_model)
    assert want.keys() == got.keys()
    for key in want:
        torch.testing.assert_close(
            torch.as_tensor(got[key]), torch.as_tensor(want[key])
        )
