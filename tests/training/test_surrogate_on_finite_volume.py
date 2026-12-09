# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A macroscopic surrogate trains and evaluates on the rollout of a finite-volume run.

A finite-volume run takes a CFL step, so its rollout has no fixed time step. It records
no population, and its velocity set is a quadrature that streams nothing. The surrogate
reads the observables of the rollout and steps one recorded frame at a time.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.evaluation.evaluate import evaluate
from neurde.simulation.access import solver_of
from neurde.solver.surrogate.network import NetworkSurrogate
from tests.support.assertions import narrow
from tests.support.training import accumulate_gradients, trainer_for

CASE = "isentropic_vortex/default"


def test_a_surrogate_trains_and_evaluates_on_a_cfl_driven_rollout(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        CASE,
        "surrogate=fno",
        "++surrogate.n_modes=4",
        "++surrogate.hidden_channels=4",
        "++surrogate.n_layers=1",
        task="train_surrogate",
        tmp_path=tmp_path,
        steps=30,
        grid=(16, 16),
    )
    dataset = trainer.train_loader.dataset
    assert isinstance(dataset, NeurdeDataset)
    assert not dataset.input_dists
    assert len(set(dataset.file["time/time"][:].round(9))) > 2

    sample = next(iter(trainer.train_loader)).to(trainer.device)
    model.zero_grad()
    loss = accumulate_gradients(trainer, model, sample)
    trainer.train(model=model)
    results = evaluate(
        model,
        trainer.validation.loaders["valid"],
        None,
        trainer.process_config,
        loss_fxn=trainer.loss_fxn,
        eval_mask=trainer.validation.mask,
    )

    assert math.isfinite(loss)
    assert all(math.isfinite(float(v)) for v in results.values())
    assert all(torch.isfinite(p).all() for p in model.parameters())
    solver = narrow(solver_of(model), NetworkSurrogate)
    assert solver.stencil is None


def test_a_step_takes_the_cfl_time_between_its_frames(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        CASE,
        "surrogate=fno",
        "++surrogate.n_modes=4",
        "++surrogate.hidden_channels=4",
        "++surrogate.n_layers=1",
        "++surrogate.time_conditioning=channel",
        "++surrogate.output=tendency",
        task="train_surrogate",
        tmp_path=tmp_path,
        steps=30,
        grid=(16, 16),
        rollout_io={"save_every_n": 2},
        batch_size=4,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    clock = sample.input.observables
    step = clock["horizon_time"].diff(dim=1)[:, 0]
    assert step.unique().numel() > 1  # the CFL step changes from frame to frame

    solver = narrow(solver_of(model), NetworkSurrogate)
    fields = sample.live_input(model)
    courant = solver.courant(fields, batch=4).reshape(-1)
    ratio = courant / step
    assert torch.allclose(ratio, ratio[0].expand_as(ratio))

    model.zero_grad()
    assert math.isfinite(accumulate_gradients(trainer, model, sample))
