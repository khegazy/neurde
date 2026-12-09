# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The consecutive-block gradient strategy: `neurde/training/grad_strategies/consecutive.py`."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from tests.support import strategies as st_k
from tests.support.training import (
    accumulate_gradients,
    plain_rollout_loss,
    trainer_for,
)


def _gradients(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


@pytest.fixture(scope="module")
def solver_batch(tmp_path_factory: pytest.TempPathFactory):
    """A solver trainer over a rollout long enough for a horizon of four steps."""
    trainer, model = trainer_for(
        "testing/minimal",
        task="train_solver",
        pred_length=4,
        steps=40,
        tmp_path=tmp_path_factory.mktemp("consecutive"),
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    return trainer, model, sample


def test_a_dense_horizon_has_the_gradient_of_one_plain_rollout(solver_batch) -> None:
    """A dense horizon is a single consecutive block: the gradient the strategy leaves on
    the model is that of the loss of one four-step rollout."""
    trainer, model, sample = solver_batch
    model.zero_grad()
    loss = accumulate_gradients(trainer, model, sample)
    strategy = _gradients(model)
    model.zero_grad()
    plain_rollout_loss(trainer, model, sample, pred_length=4).backward()
    plain = _gradients(model)

    assert strategy
    assert loss == pytest.approx(
        float(plain_rollout_loss(trainer, model, sample, pred_length=4))
    )
    for name, gradient in plain.items():
        torch.testing.assert_close(strategy[name], gradient)
    assert any(bool(g.abs().sum() > 0) for g in plain.values())


@pytest.mark.property
@settings(max_examples=5)
@given(pred_length=st_k.step_counts(minimum=1, maximum=4))
def test_the_gradient_is_the_plain_rollouts_for_every_horizon(
    pred_length: int, solver_batch
) -> None:
    trainer, model, sample = solver_batch
    trainer.train_loader.dataset.reset_pred_length(pred_length)
    shorter = next(iter(trainer.train_loader)).to(trainer.device)
    model.zero_grad()
    accumulate_gradients(trainer, model, shorter)
    strategy = _gradients(model)
    model.zero_grad()
    plain_rollout_loss(trainer, model, shorter, pred_length=pred_length).backward()

    for name, gradient in _gradients(model).items():
        torch.testing.assert_close(strategy[name], gradient)
