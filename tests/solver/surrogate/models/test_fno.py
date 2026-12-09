# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The FNO surrogate against real batches: `neurde/solver/surrogate/models/fno.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import FNOSurrogateModelConfig
from neurde.data.sample import predictions_from_fields
from neurde.simulation.access import solver_of
from neurde.solver.surrogate.models.fno import FNOWrapper
from tests.support.assertions import narrow
from tests.support.cases import compose_case, solver_config_of
from tests.support.training import accumulate_gradients, trainer_for


def test_a_one_step_forward_predicts_one_frame_of_every_field(tmp_path: Path) -> None:
    """The contract between a dataset's shapes and the FNO: a batch of frames in, a one-
    step rollout out, with the batch and time axes the loss reads."""
    trainer, model = trainer_for(
        "testing/minimal", task="train_surrogate", tmp_path=tmp_path
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    model.eval()

    with torch.no_grad():
        fields = sample.live_input(model)
        model(fields, pred_length=1, record_forecast=True)

    density = predictions_from_fields(fields).observables["density"]
    assert density.dim() == 5
    assert density.shape[0] == 1  # batch
    assert density.shape[2] == 1  # time


def test_the_networks_observables_are_the_prediction_and_carry_its_gradient(
    tmp_path: Path,
) -> None:
    """An FNO predicts observables end to end and leaves ``F`` as handed in: the observable
    projection must not overwrite its output with the moments of that stale ``F``."""
    trainer, model = trainer_for(
        "testing/minimal_compressible", task="train_surrogate", tmp_path=tmp_path
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    model.train()

    fields = sample.live_input(model)
    model(fields, pred_length=1, record_forecast=True)

    assert predictions_from_fields(fields).observables["density"].requires_grad

    model.zero_grad()
    accumulate_gradients(trainer, model, sample)
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert any(bool(g.abs().sum() > 0) for g in gradients)


@pytest.mark.parametrize("n_layers", [1, 3])
def test_the_number_of_fourier_layers_is_the_surrogates(
    tmp_path: Path, n_layers: int
) -> None:
    """``surrogate.n_layers`` is what the network is built with, not the library's
    default of four."""
    _, model = trainer_for(
        "testing/minimal",
        f"++surrogate.n_layers={n_layers}",
        task="train_surrogate",
        tmp_path=tmp_path,
    )

    assert narrow(solver_of(model), FNOWrapper).network.n_layers == n_layers


def test_a_window_widens_the_input_of_a_network_sized_from_the_case() -> None:
    """``history`` frames of the output variables of the physics are the input."""
    run_cfg = compose_case(
        "testing/minimal",
        [
            "task=train_surrogate",
            "solver=surrogate",
            "surrogate=fno",
            "++surrogate.history=3",
        ],
    )

    model = narrow(
        solver_config_of(run_cfg, SurrogateSolverConfig).model, FNOSurrogateModelConfig
    )
    assert model.channels == 3 * (1 + 2 + 2 + 1 + 1)
