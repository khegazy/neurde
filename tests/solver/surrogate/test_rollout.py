# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A surrogate's rollout: `neurde/solver/surrogate/rollout.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.simulation.access import solver_of
from neurde.solver.surrogate.solver import SurrogateSolver
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.solvers import solver_unit_moves
from tests.support.training import trainer_for


def test_a_surrogate_rollout_moves_the_context_once(tmp_path: Path) -> None:
    """The rollout opens the context's bracket for the whole loop, so the parameters are
    converted once on entry and back once on exit, not around every step."""
    trainer, model = trainer_for(
        "testing/minimal", task="train_surrogate", tmp_path=tmp_path
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    model.eval()
    fields = sample.live_input(model)

    def rollout() -> None:
        with torch.no_grad():
            model(fields, pred_length=3)

    moves = solver_unit_moves(rollout)

    assert moves == 1
    assert not narrow(solver_of(model), SurrogateSolver).context.in_solver_units


def test_a_surrogate_applies_none_of_the_drivers_its_case_carries(
    tmp_path: Path,
) -> None:
    """A case's sources are driven by tracks, which the run model folds into its runtime
    control; a surrogate has no forcing law for them to drive, so its host applies none
    (and a step of it does not refuse a binding on a law that is not there)."""
    case = "testing/minimal"
    assert present(compose_case(case).runtime_control).bindings

    _, model = trainer_for(case, task="train_surrogate", tmp_path=tmp_path)

    assert model.runtime_control is None


@pytest.mark.gpu
def test_a_surrogate_forecast_not_written_to_disk_stays_on_the_compute_device(
    tmp_path: Path,
) -> None:
    """
    Left unresolved the recorder's own default is the CPU, so on a GPU the forecast
    (clock included) arrived beside targets on another device and the loss refused it.

    The LBM and finite-volume rollouts name the compute device; a surrogate's does the
    same.
    """
    trainer, model = trainer_for(
        "testing/minimal",
        "launch.device=cuda",
        task="train_surrogate",
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    model.eval()
    fields = sample.live_input(model)

    with torch.no_grad():
        model(fields, pred_length=1)

    assert fields.dists["F"].device.type == "cuda"
    assert fields.observables["time_index"].device.type == "cuda"
