#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training and evaluation over a split that does not divide over the ranks (CPU + gloo).

Run from the repo root, after ``tests/distributed/test_uneven_split.py`` wrote the
rollout (``UNEVEN_SPLIT_DIR`` is its directory)::

    torchrun --nproc_per_node=2 tests/distributed/uneven_split_selftest.py

The validation split holds three samples, so rank 0 runs two batches and rank 1 one. A
rollout holds collectives, so rank 1 must run a second batch for them to pair. The mean
of the loss must still be the mean over the three samples, with no sample dropped or
counted twice. The training split holds an odd number of samples too: rank 1 runs a
batch of copies at the end of the epoch. The gradient that DDP averages over an epoch
must be the sum over every sample, each once, over the global batch. Exits 0 on success
and raises on a failed assertion.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import tests.support.training as support
import torch
import torch.distributed as dist
from neurde.data.dataloader import rebuilt_dataloader
from neurde.data.sample import collate_supervised_samples
from neurde.data.sampling import TrainSampler
from neurde.evaluation.evaluate import evaluate
from torch.nn.parallel import DistributedDataParallel

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.sample import SupervisedDataLoader, SupervisedSample
    from neurde.evaluation.metrics import Metrics
    from neurde.training.train import TrainerClass

STEPS = 20
"""Rollout steps that leave three validation samples at a horizon of one step."""


class _Batches:
    """The first batches of a loader: a rank that holds fewer than the others."""

    def __init__(self, loader: SupervisedDataLoader, count: int) -> None:
        self.loader = loader
        self.count = count
        self.sampler = loader.sampler

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[SupervisedSample]:
        for index, batch in enumerate(self.loader):
            if index < self.count:
                yield batch


def _time_index(sample: SupervisedSample) -> torch.Tensor:
    """The squared time index of an input: not linear, so a repeated sample moves a mean.

    Three evenly spaced indices have a middle one equal to their mean, so a linear
    loss could not tell a counted repeat of that sample from the three samples.
    """
    return (sample.input.observables["time_index"].to(torch.float64) ** 2).mean()


def _mean_time_index(
    sample: SupervisedSample, **_: object
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """A loss that tells every sample apart: the time index of its input."""
    return _time_index(sample), {}


def _flat_gradient(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            param.grad.flatten()
            for param in model.parameters()
            if param.requires_grad and param.grad is not None
        ]
    )


def _check_evaluation(
    rank: int,
    world_size: int,
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
) -> None:
    loader = trainer.validation.loaders["valid"]
    batches = [len(loader) if r == rank else 0 for r in range(world_size)]
    gathered: list[list[int]] = [[] for _ in range(world_size)]
    dist.all_gather_object(gathered, batches)
    assert sorted(sum(row) for row in gathered) == [1, 2], gathered
    dataset = cast("Sequence[SupervisedSample]", loader.dataset)
    assert len(dataset) == 3
    expected = torch.stack([_time_index(sample) for sample in dataset]).mean()

    loss = cast("Metrics", _mean_time_index)
    results = evaluate(model, loader, None, trainer.process_config, loss_fxn=loss)

    assert float(results["loss"]) == pytest.approx(float(expected)), (rank, results)

    starved = cast("SupervisedDataLoader", _Batches(loader, 0 if rank == 1 else 1))
    with pytest.raises(ValueError, match="no evaluation batch"):
        evaluate(model, starved, None, trainer.process_config, loss_fxn=loss)


def _check_training(
    world_size: int, trainer: TrainerClass, model: DistributedNeurdeModel
) -> None:
    # two samples a batch on each rank: rank 0 ends its epoch on a batch of one real
    # sample and rank 1 on a batch of copies only
    loader = rebuilt_dataloader(
        trainer.train_loader,
        process_config=trainer.process_config,
        shuffle=True,
        batch_size=2,
    )
    sampler = loader.sampler
    assert isinstance(sampler, TrainSampler)
    dataset = cast("Sequence[SupervisedSample]", loader.dataset)
    assert len(dataset) == 9, len(dataset)
    assert isinstance(model, DistributedDataParallel)
    model.eval()  # a sample's loss then does not depend on the batch it is in
    reals = [sampler.real_samples(step) for step in range(len(loader))]
    counted: list[list[int]] = [[] for _ in range(world_size)]
    dist.all_gather_object(counted, reals)
    assert sum(map(sum, counted)) == len(dataset), counted
    assert any(0 in row for row in counted) and any(row[-1] == 1 for row in counted)

    model.zero_grad(set_to_none=True)
    for step, filled in enumerate(loader):
        sample = filled.to(trainer.device)
        support.plan_for_batch(trainer, model, sample)
        trainer.grad_engine.accumulate(model, sample, real=sampler.real_samples(step))
    epoch = _flat_gradient(model)

    # the reference: every sample alone, on the module, so that no gradient is averaged
    core = cast("DistributedNeurdeModel", model.module)
    model.zero_grad(set_to_none=True)
    for sample in dataset:
        alone = collate_supervised_samples([sample]).to(trainer.device)
        support.plan_for_batch(trainer, core, alone)
        trainer.grad_engine.accumulate(core, alone)
    reference = _flat_gradient(model) / (world_size * loader.batch_size)

    assert reference.abs().sum() > 0
    torch.testing.assert_close(epoch, reference)


def _check(rank: int, world_size: int, directory: Path) -> None:
    # The parent wrote the rollout; the ranks must not write one file at once.
    setattr(support, "written_rollout", lambda *args, **kwargs: directory / "unused")  # noqa: B010
    trainer, model = support.trainer_for(
        "testing/minimal",
        task="train_solver",
        tmp_path=directory,
        steps=STEPS,
        grid=(4, 4),
        batch_size=2,
    )
    _check_evaluation(rank, world_size, trainer, model)
    _check_training(world_size, trainer, model)


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=2 tests/distributed/uneven_split_selftest.py",
            file=sys.stderr,
        )
        raise SystemExit(2)
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        _check(
            int(os.environ["RANK"]),
            int(os.environ["WORLD_SIZE"]),
            Path(os.environ["UNEVEN_SPLIT_DIR"]),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _main()
