# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training on a rollout recorded at a cadence: ``io.save_every_n`` and ``io.save_burst``.

A thinned rollout has its frames ``save_every_n`` steps apart, which the trainer sees in
``time_index`` and meets with a spaced block (`grad_strategies/chunked.py`); a stabilizer
label belongs to the step after its input, so that task trains on the pairs a burst of
consecutive steps records.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.simulation.access import solver_of
from neurde.solver.base.solver import BaseSolver
from neurde.training.grad_strategies.micro_batch import require_forecast_completed
from tests.support.training import accumulate_gradients, trainer_for


def test_a_stabilizer_model_trains_on_the_pairs_a_burst_records(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        "testing/minimal_stabilizer",
        task="train_collision",
        steps=60,
        batch_size=2,
        rollout_io={"save_every_n": 10, "save_burst": 2},
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    loss = accumulate_gradients(trainer, model, sample)

    gap = (
        sample.target.observables["time_index"] - sample.input.observables["time_index"]
    )
    assert gap.flatten().tolist() == [1] * len(gap)
    assert loss > 0
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(g).all()) for g in gradients)


def test_a_solver_trains_on_a_thinned_rollout_by_spaced_targets(tmp_path: Path) -> None:
    """Frames 3 steps apart: the target is rolled to without a graph, then one
    differentiable step reaches it."""
    trainer, model = trainer_for(
        "testing/minimal",
        "optimizer.lr=1e-6",
        task="train_solver",
        steps=60,
        rollout_io={"save_every_n": 3},
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    gap = (
        sample.target.observables["time_index"] - sample.input.observables["time_index"]
    )
    assert gap.flatten().tolist() == [3]

    accumulate_gradients(trainer, model, sample)

    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(g).all()) for g in gradients)


def test_a_forecast_the_solver_guards_cut_short_is_refused(tmp_path: Path) -> None:
    """A diverged forecast stops where it did and has no prediction to score; the
    trainer says so instead of reading the state it left."""
    trainer, model = trainer_for(
        "testing/minimal", task="train_solver", tmp_path=tmp_path
    )
    core = solver_of(model)
    assert isinstance(core, BaseSolver)
    core.rollout_stats.stop_reason = "solver_stopped:u_max"

    with pytest.raises(FloatingPointError, match="u_max"):
        require_forecast_completed(model)


def test_a_component_trained_on_stored_fields_has_no_forecast_to_check(
    tmp_path: Path,
) -> None:
    _, model = trainer_for(
        "testing/minimal_stabilizer", task="train_collision", tmp_path=tmp_path
    )

    assert require_forecast_completed(model) is None
