# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
One optimizer batch: micro-batching, rollout, loss, backward: `neurde/training/forward_loss.py`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from neurde.data.sample import collate_supervised_samples
from neurde.data.sampling import TrainSampler
from neurde.training.loss_mask import live_bulk_mask
from tests.support.externals import ddp_wrapped, single_rank_process_group
from tests.support.training import (
    accumulate_gradients,
    batch_gradient,
    plain_rollout_loss,
    plan_for_batch,
    trainer_for,
)

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.sample import SupervisedSample


def test_a_learned_closure_batch_scores_the_plain_forward_over_the_full_target(
    tmp_path: Path,
) -> None:
    """A non-temporal batch has no horizon to cut: its loss is the plain forward's."""
    trainer, model = trainer_for("testing/minimal", batch_size=2, tmp_path=tmp_path)
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    loss = accumulate_gradients(trainer, model, sample)

    assert loss == pytest.approx(
        float(plain_rollout_loss(trainer, model, sample, pred_length=1))
    )


def test_a_solver_batch_scores_its_horizon_like_one_plain_rollout(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal", task="train_solver", pred_length=3, tmp_path=tmp_path
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    loss = accumulate_gradients(trainer, model, sample)

    assert loss == pytest.approx(
        float(plain_rollout_loss(trainer, model, sample, pred_length=3))
    )


# ---- the fluid-cell mask --------------------------------------------------------------


@pytest.mark.parametrize("wrap", [False, True], ids=["single-process", "ddp"])
def test_the_bulk_mask_of_an_obstacle_case_reaches_the_loss_through_any_wrapper(
    tmp_path: Path, wrap: bool
) -> None:
    """A cylinder case's solver has a real ``bulk_mask`` with solid cells in it; the
    batch loss is the plain rollout's over that mask, with or without a
    ``DistributedDataParallel`` around the model (the mask is read through the wrapper's
    ``.module``)."""
    trainer, model = trainer_for(
        "flow_around_objects/cylinder",
        task="train_solver",
        pred_length=3,
        steps=24,
        grid=(32, 16),
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    bulk_mask = live_bulk_mask(model)
    expected = float(plain_rollout_loss(trainer, model, sample, pred_length=3))

    if wrap:
        with single_rank_process_group():
            wrapped = ddp_wrapped(model)
            trainer.process_config = dataclasses.replace(
                trainer.process_config, is_distributed=True
            )
            loss = accumulate_gradients(trainer, wrapped, sample)
    else:
        loss = accumulate_gradients(trainer, model, sample)

    assert bulk_mask is not None
    assert not bool(bulk_mask.all())
    assert loss == pytest.approx(expected)


# ---- gradient sync under DistributedDataParallel -------------------------------------


@pytest.mark.parametrize(
    ("micro_batch", "expected"),
    [
        pytest.param(2, [False, True], id="two-micro-batches"),
        pytest.param(4, [True], id="single-micro-batch"),
    ],
)
def test_gradients_sync_only_on_the_last_micro_batch(
    tmp_path: Path, micro_batch: int, expected: list[bool]
) -> None:
    """Under DDP every micro-batch but the last skips the all-reduce; the last one syncs
    the accumulated gradient."""
    trainer, model = trainer_for(
        "testing/minimal",
        f"launch.train_micro_batch_size={micro_batch}",
        tmp_path=tmp_path,
        batch_size=4,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    syncs: list[bool] = []
    with single_rank_process_group():
        wrapped = ddp_wrapped(model)
        wrapped.register_forward_pre_hook(
            lambda module, args: syncs.append(bool(module.require_backward_grad_sync))
        )
        trainer.process_config = dataclasses.replace(
            trainer.process_config, is_distributed=True
        )
        accumulate_gradients(trainer, wrapped, sample)

    assert syncs == expected


def test_gradients_are_not_gated_outside_ddp(tmp_path: Path) -> None:
    """Without a process group nothing sets ``require_backward_grad_sync``."""
    trainer, model = trainer_for(
        "testing/minimal",
        "launch.train_micro_batch_size=2",
        tmp_path=tmp_path,
        batch_size=4,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    accumulate_gradients(trainer, model, sample)

    assert not hasattr(model, "require_backward_grad_sync")


# ---- the gradient of a batch --------------------------------------------------------

CORBETTA = (
    "model=corbetta",
    "collision@case.collision=bgk/bgk",
)


def test_the_gradient_of_a_batch_is_the_same_however_it_is_split_into_micro_batches(
    tmp_path: Path,
) -> None:
    """Each loss is a mean over its samples: micro-batches are weighted by what they hold
    (a batch of 4 in singles was once 4 times the gradient of the batch whole)."""
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, batch_size=4)
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    whole = batch_gradient(trainer, model, sample, micro_batch_size=4)
    for micro_batch_size in (3, 2, 1):
        split = batch_gradient(
            trainer, model, sample, micro_batch_size=micro_batch_size
        )
        torch.testing.assert_close(
            split, whole, msg=lambda m: f"{micro_batch_size}: {m}"
        )


def test_a_batch_whose_samples_start_at_different_steps_is_one_rollout_of_each(
    tmp_path: Path,
) -> None:
    """The samples of a solver batch are different frames of the data: the rollout of
    the batch carries one clock per sample and scores each as it would alone."""
    trainer, model = trainer_for(
        "testing/minimal_compressible",
        *CORBETTA,
        task="train_solver",
        pred_length=3,
        batch_size=4,
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)
    starts = sample.input.observables["time_index"].flatten().tolist()
    assert len(set(starts)) == 4

    whole = batch_gradient(trainer, model, sample, micro_batch_size=4)
    assert trainer.accumulation.n_accum_steps == 1
    one_by_one = batch_gradient(trainer, model, sample, micro_batch_size=1)

    assert trainer.accumulation.n_accum_steps == 4
    assert whole.abs().sum() > 0
    torch.testing.assert_close(whole, one_by_one)


def test_a_run_that_acts_on_the_clock_takes_the_samples_of_a_batch_one_at_a_time(
    tmp_path: Path,
) -> None:
    """Its runtime-control tracks drive one clock, so the batch is split without a
    ``launch.train_micro_batch_size``."""
    trainer, model = trainer_for(
        "testing/minimal",
        task="train_solver",
        pred_length=3,
        batch_size=4,
        tmp_path=tmp_path,
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    accumulate_gradients(trainer, model, sample)

    assert trainer.accumulation.micro_batch_size is None
    assert trainer.accumulation.accum_batch_size == 1
    assert trainer.accumulation.n_accum_steps == 4


# ---- every sample of a split weighs once --------------------------------------------


def _flat_gradient(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            param.grad.flatten()
            for param in model.parameters()
            if param.requires_grad and param.grad is not None
        ]
    )


@pytest.mark.parametrize("micro_batch_size", [3, 1])
def test_the_gradient_of_an_epoch_weighs_every_sample_once_when_the_batches_do_not_divide(
    tmp_path: Path, micro_batch_size: int
) -> None:
    """
    The sampler fills the last batch of an epoch with samples it drew already.

    The
    gradient of the epoch is still the sum over the samples of the split, each once,
    over the batch size: the filled places weigh 0.
    """
    batch = 3
    trainer, model = trainer_for(
        "testing/minimal", tmp_path=tmp_path, batch_size=batch, steps=22
    )
    model.eval()  # a sample's loss then does not depend on the batch it is in
    loader = trainer.train_loader
    sampler = loader.sampler
    assert isinstance(sampler, TrainSampler)
    dataset = cast("Sequence[SupervisedSample]", loader.dataset)
    assert len(dataset) % batch > 1, "the last batch holds copies of distinct samples"
    trainer.accumulation.micro_batch_size = micro_batch_size

    model.zero_grad(set_to_none=True)
    for step, filled in enumerate(loader):
        sample = filled.to(trainer.device)
        plan_for_batch(trainer, model, sample)
        trainer.grad_engine.accumulate(model, sample, real=sampler.real_samples(step))
    epoch = _flat_gradient(model)

    model.zero_grad(set_to_none=True)
    for index in range(len(dataset)):
        alone = collate_supervised_samples([dataset[index]]).to(trainer.device)
        plan_for_batch(trainer, model, alone)
        trainer.grad_engine.accumulate(model, alone)
    reference = _flat_gradient(model) / batch

    assert reference.abs().sum() > 0
    torch.testing.assert_close(epoch, reference)


def test_the_trainer_tells_the_engine_how_many_samples_of_each_batch_are_real(
    tmp_path: Path,
) -> None:
    """11 samples in batches of 3: the last batch holds 2 real samples and a copy."""
    trainer, model = trainer_for(
        "testing/minimal", tmp_path=tmp_path, batch_size=3, steps=22
    )
    engine = trainer.grad_engine
    real_of_each_batch: list[int | None] = []
    accumulate = engine.accumulate

    def record(
        model: DistributedNeurdeModel, sample: SupervisedSample, real: int | None = None
    ) -> float:
        real_of_each_batch.append(real)
        return accumulate(model, sample, real=real)

    setattr(engine, "accumulate", record)  # noqa: B010

    trainer.train(model=model)

    assert real_of_each_batch == [3, 3, 3, 2]
