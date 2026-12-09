# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/data/sampling.py`: the index samplers a training loop draws from, and resuming
them mid-epoch.

The dataset is a real `NeurdeDataset` over a rollout a simulation wrote (`tiny_dataset`):
samplers only ask it how long it is, so a handful of steps is all it needs.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from hypothesis import given
from neurde.data.dataloader import get_dataloader
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import collate_supervised_samples
from neurde.data.sampling import (
    EvalSampler,
    MixtureEvalSampler,
    MixtureTrainSampler,
    ResumeBatchSampler,
    TrainSampler,
)
from neurde.runtime.distributed.process import ProcessConfig, make_process_config
from tests.support import strategies as st_k
from tests.support.datasets import tiny_dataset

SAMPLES = 7
"""A dataset of 8 steps holds 7 (step, next step) pairs."""


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> NeurdeDataset:
    built = tiny_dataset(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        steps=SAMPLES + 1,
        tmp_path=tmp_path_factory.mktemp("sampler_dataset"),
    )
    assert len(built) == SAMPLES
    return built


def _process(draw: st_k.SamplerDraw, *, distributed: bool) -> ProcessConfig:
    return make_process_config(
        is_distributed=distributed,
        is_master=draw.rank == 0,
        rank=draw.rank,
        world_size=draw.world_size,
        seed_offset=draw.seed,
        device=torch.device("cpu"),
    )


@pytest.mark.property
@given(draw=st_k.sampler_draws(samples=SAMPLES))
def test_a_train_sampler_replays_its_epoch_from_any_offset(
    dataset: NeurdeDataset, draw: st_k.SamplerDraw
) -> None:
    sampler = TrainSampler(dataset, _process(draw, distributed=False), shuffle=True)
    sampler.set_epoch(draw.epoch)
    first = list(sampler)

    sampler.set_epoch(draw.epoch)
    sampler.set_start_offset(draw.offset)
    resumed = list(sampler)

    assert sorted(first) == list(range(SAMPLES))
    assert resumed == first[draw.offset :]


@pytest.mark.property
@given(draw=st_k.sampler_draws(samples=SAMPLES))
def test_a_ranks_train_sampler_replays_its_epoch_from_any_offset(
    dataset: NeurdeDataset, draw: st_k.SamplerDraw
) -> None:
    sampler = TrainSampler(dataset, _process(draw, distributed=True), shuffle=True)
    sampler.set_epoch(draw.epoch)
    first = list(sampler)

    sampler.set_epoch(draw.epoch)
    sampler.set_start_offset(draw.offset)
    resumed = list(sampler)

    assert all(int(index) % draw.world_size == draw.rank for index in first)
    assert resumed == first[draw.offset :]


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 7, 8, 10])
def test_the_ranks_of_an_epoch_run_whole_batches_and_leave_no_sample_out(
    dataset: NeurdeDataset, world_size: int, batch_size: int
) -> None:
    """
    Every rank runs the same whole batches (their collectives pair), a rank that
    holds fewer samples draws some again, and every sample occurs in the epoch.

    With more ranks than samples a rank draws one of the others.
    """

    def process(rank: int) -> ProcessConfig:
        return make_process_config(
            is_distributed=True,
            rank=rank,
            world_size=world_size,
            seed_offset=3,
            device=torch.device("cpu"),
        )

    trained = [
        list(TrainSampler(dataset, process(rank), True, batch_size=batch_size))
        for rank in range(world_size)
    ]

    per_rank = -(-SAMPLES // world_size)
    epoch = -(-per_rank // batch_size) * batch_size
    assert {len(indices) for indices in trained} == {epoch}
    assert {i for indices in trained for i in indices} == set(range(SAMPLES))
    for rank, indices in enumerate(trained):
        own = {i for i in range(SAMPLES) if i % world_size == rank}
        assert set(indices) <= (own or {rank % SAMPLES})
        assert len(indices) - len(set(indices)) <= batch_size
        assert len(trained[rank]) == len(
            TrainSampler(dataset, process(rank), True, batch_size=batch_size)
        )


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 7, 8, 10])
def test_the_real_samples_of_the_ranks_are_the_dataset_once(
    dataset: NeurdeDataset, world_size: int, batch_size: int
) -> None:
    """The places of an epoch that count in the loss hold every sample once: the
    first ``real_samples`` of each batch, over the batches of every rank."""

    def process(rank: int) -> ProcessConfig:
        return make_process_config(
            is_distributed=True,
            rank=rank,
            world_size=world_size,
            seed_offset=3,
            device=torch.device("cpu"),
        )

    counted = []
    for rank in range(world_size):
        sampler = TrainSampler(dataset, process(rank), True, batch_size=batch_size)
        order = list(sampler)
        for start in range(0, len(order), batch_size):
            real = sampler.real_samples(start // batch_size)
            counted += order[start : start + real]

    assert sorted(counted) == list(range(SAMPLES))


@pytest.mark.parametrize("world_size", [1, 2, 3, 4, 7])
def test_the_evaluation_ranks_share_the_dataset_and_score_each_sample_once(
    dataset: NeurdeDataset, world_size: int
) -> None:
    """Evaluation keeps each rank's share, so every sample is scored once; the
    evaluation pass runs a short rank's last batch again so that its collectives
    pair."""

    def process(rank: int) -> ProcessConfig:
        return make_process_config(
            is_distributed=True,
            rank=rank,
            world_size=world_size,
            seed_offset=3,
            device=torch.device("cpu"),
        )

    evaluated = [
        list(EvalSampler(dataset, process(rank), shuffle=True))
        for rank in range(world_size)
    ]

    assert sorted(i for indices in evaluated for i in indices) == list(range(SAMPLES))
    for rank in range(world_size):
        assert all(i % world_size == rank for i in evaluated[rank])
        assert len(evaluated[rank]) == len(EvalSampler(dataset, process(rank), True))


def test_the_resume_batch_sampler_skips_batches_on_the_resume_epoch_only(
    dataset: NeurdeDataset,
) -> None:
    inner = TrainSampler(
        dataset,
        make_process_config(seed_offset=0, device=torch.device("cpu")),
        shuffle=False,
    )
    wrapped = ResumeBatchSampler(
        inner, resume_epoch=5, resume_skip_batches=2, batch_size=2
    )

    wrapped.set_epoch(5)
    assert list(wrapped) == list(range(4, SAMPLES))

    wrapped.set_epoch(6)
    assert len(wrapped) == SAMPLES
    assert list(wrapped) == list(range(SAMPLES))


# A mixture's batches are each cut from one of its rollouts.

TWO_CASES = (
    "testing/minimal_weakly",
    "testing/minimal_weakly_re5000",
)
BATCH = 4


@pytest.fixture(scope="module")
def mixture(tmp_path_factory: pytest.TempPathFactory) -> MixtureDataset:
    """Rollouts of 11 and 19 samples, the second on twice the cells."""
    path = tmp_path_factory.mktemp("mixture_dataset")
    members = [
        tiny_dataset(
            case,
            f"case.discretization.spatial.grid=[{n},{n}]",
            steps=steps,
            tmp_path=path,
        )
        for case, n, steps in zip(TWO_CASES, (4, 8), (12, 20), strict=True)
    ]
    return MixtureDataset(members, ["a", "b"])


def _which(index: int, mixture: MixtureDataset) -> int:
    return next(k for k, stop in enumerate(mixture.stops) if index < stop)


def _process_config() -> ProcessConfig:
    return make_process_config(
        is_distributed=False,
        is_master=True,
        rank=0,
        world_size=1,
        seed_offset=0,
        device=torch.device("cpu"),
    )


def test_a_mixture_trains_in_batches_that_each_come_from_one_rollout(
    mixture: MixtureDataset,
) -> None:
    sampler = MixtureTrainSampler(mixture, _process_config(), BATCH)

    order = list(sampler)

    assert len(order) == len(sampler) == (-(-11 // BATCH) + -(-19 // BATCH)) * BATCH
    assert set(order) == set(range(30))
    for start in range(0, len(order), BATCH):
        batch = order[start : start + BATCH]
        assert len({_which(i, mixture) for i in batch}) == 1


def test_the_training_order_is_reshuffled_each_epoch_and_repeats_for_a_seed(
    mixture: MixtureDataset,
) -> None:
    sampler = MixtureTrainSampler(mixture, _process_config(), BATCH)

    sampler.set_epoch(0)
    first, again = list(sampler), list(sampler)
    sampler.set_epoch(1)
    second = list(sampler)

    assert first == again
    assert first != second
    assert sorted(first) != first


def test_the_batches_of_the_rollouts_are_interleaved_not_taken_in_turn(
    mixture: MixtureDataset,
) -> None:
    sampler = MixtureTrainSampler(mixture, _process_config(), BATCH)
    orders = []
    for epoch in range(8):
        sampler.set_epoch(epoch)
        order = list(sampler)
        orders.append([_which(order[i], mixture) for i in range(0, len(order), BATCH)])

    assert any(order != sorted(order) for order in orders)
    assert all(sorted(order) == [0, 0, 0, 1, 1, 1, 1, 1] for order in orders)


def test_the_real_samples_of_a_mixture_epoch_are_each_sample_once(
    mixture: MixtureDataset,
) -> None:
    """The last batch of a rollout is filled from the next shuffle: those places do not
    count, whichever place the shuffle of the batches gives the batch."""
    sampler = MixtureTrainSampler(mixture, _process_config(), BATCH)

    for epoch in range(4):
        sampler.set_epoch(epoch)
        order = list(sampler)
        counted = []
        for batch in range(len(order) // BATCH):
            real = sampler.real_samples(batch)
            counted += order[batch * BATCH : batch * BATCH + real]

        assert sorted(counted) == list(range(30))


def test_a_mixture_resumes_from_a_whole_number_of_batches(
    mixture: MixtureDataset,
) -> None:
    sampler = MixtureTrainSampler(mixture, _process_config(), BATCH)
    whole = list(sampler)

    sampler.set_start_offset(2 * BATCH)

    assert list(sampler) == whole[2 * BATCH :]


def test_the_weights_set_how_many_batches_each_rollout_contributes(
    mixture: MixtureDataset,
) -> None:
    weighted = MixtureDataset(list(mixture.members), ["a", "b"], weights=[1.0, 1.0])
    sampler = MixtureTrainSampler(weighted, _process_config(), BATCH)

    order = list(sampler)
    from_first = [i for i in order if _which(i, mixture) == 0]

    assert len(order) == 8 * BATCH
    assert len(from_first) == 4 * BATCH
    # 4 batches of 4 from a rollout of 11 samples: it is drawn from again.
    assert len(set(from_first)) < len(from_first)


def test_weights_for_other_than_the_rollouts_are_refused(
    mixture: MixtureDataset,
) -> None:
    weighted = MixtureDataset(list(mixture.members), ["a", "b"], weights=[1.0])

    with pytest.raises(ValueError, match="1 entries for 2 rollouts"):
        MixtureTrainSampler(weighted, _process_config(), BATCH)


def test_a_batch_larger_than_a_rollout_is_refused(mixture: MixtureDataset) -> None:
    with pytest.raises(ValueError, match="a batch of 12 comes from one rollout"):
        MixtureTrainSampler(mixture, _process_config(), 12)


def test_validation_reads_every_sample_and_names_each_batch_s_rollout_and_real_samples(
    mixture: MixtureDataset,
) -> None:
    sampler = MixtureEvalSampler(mixture, BATCH)
    order = list(sampler)

    assert sampler.samples == [11, 19]
    assert sampler.batch_groups == [0, 0, 0, 1, 1, 1, 1, 1]
    assert sampler.batch_samples == [4, 4, 3, 4, 4, 4, 4, 3]
    assert len(order) == len(sampler) == len(sampler.batch_groups) * BATCH
    assert order[:11] == sorted(order[:11]) == list(range(11))
    assert order[11] == order[10]
    assert order[12:31] == list(range(11, 30))
    assert order[31] == order[30]


def test_a_validation_budget_thins_each_rollout_evenly(mixture: MixtureDataset) -> None:
    budgeted = MixtureDataset(list(mixture.members), ["a", "b"], valid_samples=8)

    sampler = MixtureEvalSampler(budgeted, BATCH)

    assert sampler.samples == [8, 8]
    assert sampler.batch_groups == [0, 0, 1, 1]
    from_second = [i - mixture.stops[0] for i in list(sampler)[8:]]
    assert from_second[0] == 0
    assert from_second[-1] == 18
    assert len(set(from_second)) == 8


def test_a_validation_budget_that_leaves_a_short_batch_marks_the_real_samples(
    mixture: MixtureDataset,
) -> None:
    budgeted = MixtureDataset(list(mixture.members), ["a", "b"], valid_samples=6)

    sampler = MixtureEvalSampler(budgeted, BATCH)

    assert sampler.samples == [6, 6]
    assert sampler.batch_groups == [0, 0, 1, 1]
    assert sampler.batch_samples == [4, 2, 4, 2]


def test_a_train_loader_over_a_split_that_batches_unevenly_reads_every_sample(
    dataset: NeurdeDataset,
) -> None:
    """7 samples in batches of 4: two whole batches, the last filled from the epoch's
    first indices, so that no batch is short and no sample is left out."""
    loader = get_dataloader(
        dataset, BATCH, shuffle=True, num_workers=0, process_config=_process_config()
    )

    for epoch in range(3):
        sampler = loader.sampler
        assert isinstance(sampler, TrainSampler)
        sampler.set_epoch(epoch)
        order = list(sampler)
        sizes = [len(batch.input.observables["time"]) for batch in loader]

        assert sizes == [BATCH, BATCH]
        assert set(order) == set(range(SAMPLES))
        assert len(order) - len(set(order)) == 8 - SAMPLES


def test_a_loader_over_rollouts_on_different_grids_batches_each_alone(
    mixture: MixtureDataset,
) -> None:
    loader = get_dataloader(
        mixture, BATCH, shuffle=True, num_workers=0, process_config=_process_config()
    )

    shapes = [batch.input.dists["F"].shape[-2:] for batch in loader]

    assert set(shapes) == {(4, 4), (8, 8)}
    assert len(shapes) == 8


def test_a_batch_of_samples_in_different_units_is_refused(
    mixture: MixtureDataset,
) -> None:
    first, second = mixture[0], mixture[len(mixture) - 1]
    other = replace(second, units={"system": "SI"})

    with pytest.raises(ValueError, match="state different units"):
        collate_supervised_samples([first, other])
