# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A block surrogate trains on a chain of calls: `neurde/training/grad_strategies/block.py`.

A ``block_size=3`` surrogate reads a rollout recorded every 3 steps, so one recorded
frame is one call. A horizon of ``n`` frames with ``n`` targets is a chain of ``n`` calls
that the loss scores at every call. The pushforward trick runs the first calls of the
chain without a graph and scores the calls after them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.data.sample import SupervisedSample
from neurde.training.loss_mask import loss_mask_for_step
from neurde.training.train import TrainerClass
from tests.support.training import (
    accumulate_gradients,
    plain_rollout_loss,
    trainer_for,
)

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def chain_trainer(
    tmp_path: Path,
    calls: int,
    *,
    pushforward: int | None = None,
    targets: int | None = None,
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    """A block surrogate whose horizon holds *calls* calls, with *targets* of them
    scored."""
    loop = (
        [] if pushforward is None else [f"++task.train.loop.pushforward={pushforward}"]
    )
    return trainer_for(
        "testing/minimal",
        "surrogate=block_cnn",
        "++surrogate.dists=[F]",
        "++surrogate.observables=[]",
        "++surrogate.block_size=3",
        "++surrogate.hidden_channels=4",
        "++surrogate.n_layers=1",
        f"++task.train.dataset.n_targets={targets or calls}",
        f"++task.train.dataset.pred_length={calls}",
        *loop,
        task="train_surrogate",
        tmp_path=tmp_path,
        steps=60,
        grid=(4, 4),
        rollout_io={"save_every_n": 3},
    )


def first_batch(trainer: TrainerClass) -> SupervisedSample:
    return next(iter(trainer.train_loader)).to(trainer.device)


def gradient(model: DistributedNeurdeModel) -> torch.Tensor:
    return torch.cat(
        [p.grad.flatten() for p in model.parameters() if p.grad is not None]
    )


def test_a_horizon_of_calls_scores_every_call_through_one_graph(tmp_path: Path) -> None:
    trainer, model = chain_trainer(tmp_path, calls=3)
    sample = first_batch(trainer)

    model.zero_grad(set_to_none=True)
    loss = accumulate_gradients(trainer, model, sample)
    chained = gradient(model)

    assert trainer.accumulation.consecutive_map == [(True, 3)]
    assert loss == pytest.approx(
        float(plain_rollout_loss(trainer, model, sample, pred_length=3))
    )
    model.zero_grad(set_to_none=True)
    plain_rollout_loss(trainer, model, sample, pred_length=3).backward()
    assert torch.allclose(chained, gradient(model))


def test_targets_that_are_not_the_calls_of_the_horizon_are_refused(
    tmp_path: Path,
) -> None:
    trainer, model = chain_trainer(tmp_path, calls=3, targets=2)
    sample = first_batch(trainer)

    with pytest.raises(ValueError, match=r"supervises every call.*n_targets"):
        accumulate_gradients(trainer, model, sample)


def scored_after(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    sample: SupervisedSample,
    *,
    skipped: int,
    scored: int,
) -> torch.Tensor:
    """The loss of one plain rollout of ``skipped + scored`` calls over the targets of
    the calls after the first *skipped*, with one graph through every call."""
    fields = sample.live_input(model)
    model(
        fields,
        pred_length=skipped + scored,
        record_forecast=True,
        record_forecast_steps=list(range(skipped + 1, skipped + scored + 1)),
    )
    target = sample.target.map_tensors(lambda t: t[:, :, skipped : skipped + scored])
    loss, _ = trainer.loss_fxn(
        dataclasses.replace(sample, target=target).with_predictions(fields),
        model=model,
        mask=loss_mask_for_step(model, sample),
        global_step=trainer.train_state.global_step,
        for_training=True,
    )
    return loss


def test_the_pushforward_scores_the_calls_after_the_ones_it_runs_without_a_graph(
    tmp_path: Path,
) -> None:
    """A step that runs ``m`` calls without a graph has the loss of the plain rollout
    scored at the calls after them, and a gradient that does not reach the first
    calls."""
    trainer, model = chain_trainer(tmp_path, calls=3, pushforward=2)
    sample = first_batch(trainer)
    engine = trainer.grad_engine
    seen: dict[int, int] = {}
    for step in range(40):
        trainer.train_state.global_step = step
        seen.setdefault(engine.pushforward_calls(), step)
    assert set(seen) == {0, 1, 2}

    for skipped, step in seen.items():
        trainer.train_state.global_step = step
        model.zero_grad(set_to_none=True)
        loss = accumulate_gradients(trainer, model, sample)
        pushed = gradient(model)
        model.zero_grad(set_to_none=True)
        expected = scored_after(trainer, model, sample, skipped=skipped, scored=1)
        expected.backward()
        assert loss == pytest.approx(float(expected))
        assert torch.isfinite(pushed).all()
        assert torch.allclose(pushed, gradient(model)) == (skipped == 0)


def test_the_pushforward_draw_depends_on_the_step_alone(tmp_path: Path) -> None:
    trainer, _ = chain_trainer(tmp_path, calls=3, pushforward=2)
    engine = trainer.grad_engine

    def draws() -> list[int]:
        out = []
        for step in range(20):
            trainer.train_state.global_step = step
            out.append(engine.pushforward_calls())
        return out

    assert draws() == draws()


def test_a_pushforward_that_leaves_no_call_to_train_is_refused(tmp_path: Path) -> None:
    trainer, model = chain_trainer(tmp_path, calls=2, pushforward=2)
    sample = first_batch(trainer)

    with pytest.raises(ValueError, match=r"leaves no call to train"):
        accumulate_gradients(trainer, model, sample)


def test_a_pushforward_belongs_to_a_block_surrogate(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        "++task.train.loop.pushforward=1",
        tmp_path=tmp_path,
    )
    sample = first_batch(trainer)

    with pytest.raises(ValueError, match=r"belongs to a block surrogate"):
        accumulate_gradients(trainer, model, sample)
