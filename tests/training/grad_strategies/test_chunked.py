# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The chunked strategy for spaced targets: `neurde/training/grad_strategies/chunked.py`."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.config.components.metric_terms import LossEnvelope
from neurde.data.sample import SupervisedSample
from neurde.training.train import TrainerClass
from tests.support.training import (
    accumulate_gradients,
    plain_rollout_loss,
    plan_for_batch,
    trainer_for,
)

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def _spaced_trainer(
    tmp_path: Path, *, n_targets: int = 1, pred_length: int = 3, tvd: bool = False
):
    """A solver trainer whose supervised targets are spaced up to *pred_length* ahead,
    scored with the total-variation term when *tvd* (on a case whose density has a
    profile to take the variation of)."""
    trainer, model = trainer_for(
        "testing/minimal_compressible" if tvd else "testing/minimal",
        f"task.train.dataset.n_targets={n_targets}",
        *(
            [
                "++task.train.loss.total_variation_diminishing.observables=[density]",
                "++task.train.loss.total_variation_diminishing.scale=1.0",
                "++task.train.loss.total_variation_diminishing.when=[]",
            ]
            if tvd
            else []
        ),
        task="train_solver",
        pred_length=pred_length,
        steps=40,
        tmp_path=tmp_path,
    )
    return trainer, model, next(iter(trainer.train_loader)).to(trainer.device)


def test_a_spaced_target_is_scored_like_the_plain_rollout_recorded_there(
    tmp_path: Path,
) -> None:
    """The strategy rolls to the step before the target without a graph, then takes one
    differentiable step: the loss it reports is the loss of the full rollout recorded at
    the target step."""
    trainer, model, sample = _spaced_trainer(tmp_path)

    loss = accumulate_gradients(trainer, model, sample)

    reference = plain_rollout_loss(
        trainer, model, sample, pred_length=3, record_steps=[3]
    )
    assert loss == pytest.approx(float(reference))


def test_several_spaced_targets_are_scored_like_the_plain_rollout_recorded_there(
    tmp_path: Path,
) -> None:
    """Two targets are rolled to together, one differentiable step each: the recorded
    states carry their own clocks and the loss is that of the full rollout."""
    trainer, model, sample = _spaced_trainer(tmp_path, n_targets=2, pred_length=4)
    shifts = (
        sample.target.observables["time_index"][0, 0]
        - sample.input.observables["time_index"][0, 0]
    ).tolist()
    assert len(shifts) == 2

    loss = accumulate_gradients(trainer, model, sample)

    reference = plain_rollout_loss(
        trainer, model, sample, pred_length=4, record_steps=shifts
    )
    assert loss == pytest.approx(float(reference))


def test_a_spaced_target_leaves_finite_gradients_on_the_model(tmp_path: Path) -> None:
    trainer, model, sample = _spaced_trainer(tmp_path)
    model.zero_grad()

    accumulate_gradients(trainer, model, sample)

    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(g).all()) for g in gradients)
    assert any(bool(g.abs().sum() > 0) for g in gradients)


def test_a_spaced_block_whose_first_target_is_the_next_frame_is_refused(
    tmp_path: Path,
) -> None:
    """Spacing starts after the first rollout step; a block that is really consecutive
    is a planning error and says so, rather than a bare assertion."""
    trainer, model = trainer_for(
        "testing/minimal", task="train_solver", tmp_path=tmp_path
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    with pytest.raises(ValueError, match="consecutive"):
        accumulate_gradients(trainer, model, sample, consecutive_map=[(False, 1)])


def test_a_spaced_block_before_a_consecutive_one_scores_each_on_its_own_targets(
    tmp_path: Path,
) -> None:
    """Targets at steps 4, 5, 6, 7 split into a spaced block (4) and a consecutive one
    (5, 6, 7): the spaced block consumes its target, the consecutive block gets the
    other three, and the batch loss is the mean of the two blocks' losses."""
    trainer, model, sample = _spaced_trainer(tmp_path, n_targets=4, pred_length=7)
    plan = plan_for_batch(trainer, model, sample)
    assert plan.consecutive_map == [(False, 1), (True, 3)]

    loss = accumulate_gradients(trainer, model, sample)

    def block_loss(lo: int, hi: int, record: list[int]) -> float:
        block = dataclasses.replace(
            sample,
            target=sample.target.map_tensors(lambda t: t[:, :, lo:hi]),
        )
        return float(
            plain_rollout_loss(
                trainer, model, block, pred_length=7, record_steps=record
            )
        )

    expected = (block_loss(0, 1, [4]) + block_loss(1, 4, [5, 6, 7])) / 2
    assert loss == pytest.approx(expected)


def _batch_whose_total_variation_rises(
    trainer: TrainerClass, model: DistributedNeurdeModel, *, pred_length: int
) -> tuple[SupervisedSample, list[int], float]:
    """A batch whose rollout, recorded at its spaced targets, has a total variation that
    rises between them, with the total-variation term's share of its plain loss."""
    envelope = trainer.loss_fxn.terms["total_variation_diminishing"].envelope
    assert isinstance(envelope, LossEnvelope)
    for batch in trainer.train_loader:
        sample = batch.to(trainer.device)
        shifts = (
            sample.target.observables["time_index"][0, 0]
            - sample.input.observables["time_index"][0, 0]
        ).tolist()
        envelope.enabled = True
        with_term = plain_rollout_loss(
            trainer, model, sample, pred_length=pred_length, record_steps=shifts
        )
        envelope.enabled = False
        without = plain_rollout_loss(
            trainer, model, sample, pred_length=pred_length, record_steps=shifts
        )
        envelope.enabled = True
        if float(with_term - without) > 0:
            return sample, shifts, float(with_term)
    raise AssertionError("no batch of the data has a total variation that rises")


def test_the_total_variation_of_spaced_targets_is_that_of_the_rollout_recorded_there(
    tmp_path: Path,
) -> None:
    """The term compares the recorded states with one another, so a block of spaced
    targets is charged what the plain rollout recorded at them is, and not nothing."""
    trainer, model, _ = _spaced_trainer(tmp_path, n_targets=2, pred_length=6, tvd=True)
    sample, shifts, reference = _batch_whose_total_variation_rises(
        trainer, model, pred_length=6
    )
    assert len(shifts) == 2

    loss = accumulate_gradients(trainer, model, sample)

    assert loss == pytest.approx(reference)


def test_the_total_variation_of_spaced_targets_does_not_depend_on_the_memory_split(
    tmp_path: Path,
) -> None:
    """How many evaluations fit in the device's memory sets the chunks a block is scored
    in; the loss, which counts each pair of states once, must not follow it."""
    trainer, model, _ = _spaced_trainer(tmp_path, n_targets=2, pred_length=6, tvd=True)
    sample, _, reference = _batch_whose_total_variation_rises(
        trainer, model, pred_length=6
    )
    plan_for_batch(trainer, model, sample)
    losses = []
    for max_grad_evals in (2, 1):
        trainer.accumulation.max_grad_evals = max_grad_evals
        losses.append(trainer.grad_engine.accumulate(model, sample))

    assert losses[0] == pytest.approx(reference)
    assert losses[1] == pytest.approx(reference)
