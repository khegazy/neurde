# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw the sample indices of a split over epochs, ranks and mixed rollouts.

The samplers shuffle each epoch over the ranks, resume part-way through an epoch, and
order the whole batches of a mixture of rollouts.
:func:`neurde.data.dataloader.get_dataloader` builds one with :func:`sampler_for`. The
file is separate from ``dataloader.py`` because the samplers know the dataset protocols
and the process config, not the loader or the datasets.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol, override, runtime_checkable

import torch
from torch.utils.data import Sampler

from neurde.data.protocols import MixedDataset, SamplerDataset
from neurde.runtime.distributed.process import ProcessConfig


@runtime_checkable
class EpochSampler(Protocol):
    """A sampler that reshuffles in each epoch."""

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch that seeds the shuffle.

        Args:
            epoch: Epoch number.
        """
        ...


@runtime_checkable
class StatefulSampler(Protocol):
    """A sampler whose position a checkpoint can save and restore."""

    def state_dict(self) -> dict[str, int]:
        """
        Return the position of the sampler.

        Returns:
            The counters that a checkpoint saves, by name.
        """
        ...

    def load_state_dict(self, state: dict[str, int]) -> None:
        """
        Restore the position of the sampler.

        Args:
            state: Counters that :meth:`state_dict` returned.
        """
        ...


@runtime_checkable
class PaddedSampler(Protocol):
    """A sampler whose batches can end in samples that an earlier batch drew."""

    def real_samples(self, batch_index: int) -> int:
        """
        Count the samples of a batch of the epoch that count in the loss.

        Args:
            batch_index: Position of the batch in the epoch.

        Returns:
            The count of leading samples of the batch that are new to the epoch. The
            others repeat a sample that an earlier batch of this rank held.
        """
        ...


@runtime_checkable
class ResumableSampler(EpochSampler, StatefulSampler, Protocol):
    """A training sampler that can start an epoch part-way through."""

    def set_start_offset(self, offset: int) -> None:
        """
        Skip the first indices of the next epoch.

        Args:
            offset: Number of indices to skip.
        """
        ...


class SizedSampler(Sampler[int]):
    """A sampler that knows how many indices it yields."""

    def __len__(self) -> int:
        raise NotImplementedError


def unwrap_resume_batch_sampler(
    sampler: Iterable[int] | None,
) -> Iterable[int] | None:
    """
    Return the innermost sampler, stripping the ``ResumeBatchSampler`` wrappers.

    Args:
        sampler: Sampler that a loader holds, or ``None``.

    Returns:
        The first sampler that is not a ``ResumeBatchSampler``. ``None`` when
        ``sampler`` is ``None``.
    """
    while isinstance(sampler, ResumeBatchSampler):
        sampler = sampler.sampler
    return sampler


class ResumeBatchSampler(SizedSampler):
    """
    Skip the first batches of one epoch of a wrapped training sampler.

    The sampler wraps a per-rank training sampler that yields sample indices. It skips
    ``resume_skip_batches`` batches in ``resume_epoch`` only. The skip is a multiple of
    ``batch_size``, so the checkpoint field ``intra_epoch_step`` (the optimizer steps
    completed in this epoch) maps to batch boundaries.

    Args:
        sampler: Per-rank training sampler.
        resume_epoch: Epoch in which the skip applies.
        resume_skip_batches: Batches to skip.
        batch_size: Samples in a batch. A value below 1 counts as 1.
    """

    def __init__(
        self,
        sampler: SizedSampler,
        *,
        resume_epoch: int,
        resume_skip_batches: int,
        batch_size: int,
    ) -> None:
        self.sampler = sampler
        self.resume_epoch = resume_epoch
        self.resume_skip_batches = resume_skip_batches
        self.batch_size = max(1, batch_size)
        self._did_skip = False
        self._current_epoch: int | None = None

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch of this sampler and of the wrapped sampler.

        Args:
            epoch: Epoch number. The skip applies when it equals ``resume_epoch``.
        """
        self._current_epoch = epoch
        if isinstance(self.sampler, EpochSampler):
            self.sampler.set_epoch(epoch)

    def __iter__(self) -> Iterator[int]:
        indices = list(self.sampler)
        if self._should_skip():
            skip = min(
                self.resume_skip_batches * self.batch_size,
                len(indices),
            )
            indices = indices[skip:]
            self._did_skip = True
        return iter(indices)

    def __len__(self) -> int:
        n = len(self.sampler)
        if self._should_skip():
            skip = min(self.resume_skip_batches * self.batch_size, n)
            return max(0, n - skip)
        return n

    def _should_skip(self) -> bool:
        return (
            not self._did_skip
            and self._current_epoch == self.resume_epoch
            and self.resume_skip_batches > 0
        )

    def state_dict(self) -> dict[str, int]:
        """
        Return the state of the wrapped sampler.

        Returns:
            The state that the wrapped sampler saves. An empty dict when the wrapped
            sampler keeps no state.
        """
        if isinstance(self.sampler, StatefulSampler):
            return self.sampler.state_dict()
        return {}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """
        Restore the state of the wrapped sampler.

        Args:
            state: State from :meth:`state_dict`. The method ignores it when the wrapped
                sampler keeps no state.
        """
        if isinstance(self.sampler, StatefulSampler):
            self.sampler.load_state_dict(state)


class TrainSampler(SizedSampler):
    """
    Order the training samples of a dataset over the ranks of the run.

    Each rank draws the indices ``rank, rank + world_size, ...`` in the shuffle of each
    epoch. The ranks run one collective for each batch, so every rank draws the same
    number of whole batches, ``ceil(ceil(total / world_size) / batch_size)``. A rank
    that holds fewer samples than that fills the end of the epoch by drawing its first
    indices again, at most ``batch_size`` of them. :meth:`real_samples` tells the
    trainer which places of a batch those are, and the loss gives them weight 0, so
    that every sample of the split weighs once in an epoch. One process is one rank of
    a world of one. The epoch and a start offset replay an epoch from any step.
    ``state_dict`` saves where a checkpoint stopped.

    Args:
        dataset: Map-style dataset to sample.
        process_config: Rank, world size and seed offset of this process.
        shuffle: Whether each epoch shuffles the indices.
        seed: Seed that the sampler adds to the seed offset of ``process_config``.
            ``None`` uses the offset alone.
        batch_size: Samples in a batch of this rank.
    """

    def __init__(
        self,
        dataset: SamplerDataset,
        process_config: ProcessConfig,
        shuffle: bool,
        seed: int | None = None,
        batch_size: int = 1,
    ) -> None:
        self.dataset = dataset
        self.total_samples = len(dataset)
        distributed = process_config.is_distributed
        self.rank = process_config.rank if distributed else 0
        self.world_size = process_config.world_size if distributed else 1
        self.shuffle = shuffle
        self.batch_size = batch_size
        base_seed = process_config.seed_offset
        self.seed = base_seed if seed is None else seed + base_seed
        self.epoch = 0
        self.start_offset = 0
        self.g = torch.Generator()

    @property
    def num_samples(self) -> int:
        """The indices this rank draws from: its share, remainder included."""
        return self.total_samples // self.world_size + (
            self.rank < self.total_samples % self.world_size
        )

    @property
    def num_selected_samples(self) -> int:
        """The indices of an epoch: the same on every rank, in whole batches."""
        per_rank = -(-self.total_samples // self.world_size)
        return -(-per_rank // self.batch_size) * self.batch_size

    def __iter__(self) -> Iterator[int]:
        self.g.manual_seed(self.seed + self.epoch)
        indices = self.rank + self.world_size * torch.arange(self.num_samples)
        if not len(indices):
            # fewer samples than ranks: this rank takes part with one of the others
            indices = torch.tensor([self.rank % self.total_samples])
        elif self.shuffle:
            indices = indices[torch.randperm(self.num_samples, generator=self.g)]
        epoch = self.num_selected_samples
        indices = indices.repeat(-(-epoch // len(indices)))[:epoch]
        indices = indices[self.start_offset :]
        self.start_offset = 0
        return iter(indices.tolist())

    def real_samples(self, batch_index: int) -> int:
        """
        Count the samples of a batch of the epoch that this rank has not drawn before.

        The sampler fills the end of the epoch with indices that it drew already, so
        that every rank runs the same whole batches. Those samples must not weigh in the
        loss twice.

        Args:
            batch_index: Position of the batch in the epoch.

        Returns:
            The samples of the batch that count in the loss, from 0 to ``batch_size``.
        """
        return min(
            self.batch_size, max(0, self.num_samples - batch_index * self.batch_size)
        )

    def __len__(self) -> int:
        return max(0, self.num_selected_samples - self.start_offset)

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch that seeds the shuffle.

        Args:
            epoch: Epoch number.
        """
        self.epoch = epoch

    def set_start_offset(self, offset: int) -> None:
        """
        Skip the first indices of the next epoch of this rank.

        The sampler clamps the offset to the length of an epoch and resets it to 0 after
        one pass.

        Args:
            offset: Number of indices to skip.
        """
        self.start_offset = max(0, min(offset, self.num_selected_samples))

    def state_dict(self) -> dict[str, int]:
        """
        Return the epoch and the start offset.

        Returns:
            A dict with the keys ``epoch`` and ``start_offset``.
        """
        return {"epoch": self.epoch, "start_offset": self.start_offset}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """
        Restore the epoch and the start offset.

        Args:
            state: Dict from :meth:`state_dict`. A missing key restores 0.
        """
        self.epoch = state.get("epoch", 0)
        self.start_offset = state.get("start_offset", 0)


class EvalSampler(TrainSampler):
    """
    Order the evaluation samples of a dataset over the ranks of the run.

    Each rank draws its whole share, so every sample is read and the lengths of the
    ranks differ by at most one.
    """

    @property
    @override
    def num_selected_samples(self) -> int:
        return self.num_samples


def _member_ranges(dataset: MixedDataset) -> list[range]:
    starts = [0, *dataset.stops[:-1]]
    return [
        range(start, stop) for start, stop in zip(starts, dataset.stops, strict=True)
    ]


def _whole_batches(dataset: MixedDataset, batch_size: int) -> list[range]:
    """Return the index range of each rollout, refusing one shorter than a batch."""
    ranges = _member_ranges(dataset)
    if short := [k for k, r in enumerate(ranges) if len(r) < batch_size]:
        raise ValueError(
            f"a batch of {batch_size} comes from one rollout, but rollouts {short} of "
            f"the mixture have only {[len(ranges[k]) for k in short]} samples"
        )
    return ranges


class MixtureTrainSampler(TrainSampler):
    """
    Order the training samples of a mixture in whole batches, each from one rollout.

    The sampler shuffles the samples of every rollout and cuts them into batches. A
    rollout whose length is not a whole number of batches fills its last batch from the
    next shuffle. :meth:`real_samples` marks those places, and the loss gives them
    weight 0, so that every sample occurs once in an epoch. The batches are shuffled
    together. A loader that cuts the stream every ``batch_size`` gets batches
    that share one grid, one set of units and one case. The batches come in proportion
    to ``dataset.weights``, or to the length of each rollout when that is ``None``. A
    rollout with fewer samples than a batch raises ``ValueError``.

    Args:
        dataset: Mixture whose rollouts the batches come from.
        process_config: Rank, world size and seed offset of this process.
        batch_size: Samples in a batch.
        shuffle: Whether each epoch shuffles the samples and the batches.
        seed: Seed that the sampler adds to the seed offset of ``process_config``.
            ``None`` uses the offset alone.

    Raises:
        ValueError: If ``dataset.weights`` has a different length from the number of
            rollouts.
    """

    def __init__(
        self,
        dataset: MixedDataset,
        process_config: ProcessConfig,
        batch_size: int,
        shuffle: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__(dataset, process_config, shuffle, seed, batch_size)
        self.ranges = _whole_batches(dataset, batch_size)
        counts = [-(-len(r) // batch_size) for r in self.ranges]
        if dataset.weights is not None:
            if len(dataset.weights) != len(counts):
                raise ValueError(
                    f"mixture_weights has {len(dataset.weights)} entries for "
                    f"{len(counts)} rollouts"
                )
            total = sum(counts)
            shares = [w / sum(dataset.weights) * total for w in dataset.weights]
            counts = [max(1, round(share)) for share in shares]
        self.batches_per_member = counts
        self.weighted = dataset.weights is not None
        self.batch_real: list[int] = []
        self.total_samples = sum(counts) * batch_size

    def real_samples(self, batch_index: int) -> int:
        """
        Count the samples of a batch of the epoch that its rollout has not given before.

        Rollouts that ``dataset.weights`` weights are drawn with replacement on purpose,
        so each of their samples counts. The count of a batch is known once the epoch
        has started.

        Args:
            batch_index: Position of the batch in the epoch.

        Returns:
            The samples of the batch that count in the loss.
        """
        return self.batch_real[batch_index] if self.batch_real else self.batch_size

    def __iter__(self) -> Iterator[int]:
        self.g.manual_seed(self.seed + self.epoch)
        blocks, reals = [], []
        for rollout, n_batches in zip(
            self.ranges, self.batches_per_member, strict=True
        ):
            order: list[torch.Tensor] = []
            while sum(len(p) for p in order) < n_batches * self.batch_size:
                order.append(
                    torch.randperm(len(rollout), generator=self.g)
                    if self.shuffle
                    else torch.arange(len(rollout))
                )
            picked = torch.cat(order)[: n_batches * self.batch_size] + rollout.start
            blocks.append(picked.view(n_batches, self.batch_size))
            # the first permutation of a rollout fills its first batches
            left = len(rollout) - self.batch_size * torch.arange(n_batches)
            reals.append(
                torch.full((n_batches,), self.batch_size)
                if self.weighted
                else left.clamp(max=self.batch_size)
            )
        batches, real = torch.cat(blocks), torch.cat(reals)
        if self.shuffle:
            order_of_batches = torch.randperm(len(batches), generator=self.g)
            batches, real = batches[order_of_batches], real[order_of_batches]
        self.batch_real = real.tolist()
        indices = batches.flatten()
        if self.start_offset > 0:
            indices = indices[self.start_offset :]
        self.start_offset = 0
        return iter(indices.tolist())


class MixtureEvalSampler(SizedSampler):
    """
    Order the evaluation samples of a mixture in whole batches, each from one rollout.

    The sampler reads each rollout in time order. It thins the rollout evenly to
    ``dataset.valid_samples`` (at least one batch) if it has more. A loader that cuts the
    stream every ``batch_size`` must get batches from one rollout, so the sampler fills
    the last batch of a rollout with copies of its last sample. ``batch_samples`` counts
    the samples of each batch that are real, and the evaluation scores only those. A
    rollout with fewer samples than a batch raises ``ValueError``.

    Args:
        dataset: Mixture whose rollouts the batches come from.
        batch_size: Samples in a batch.

    Attributes:
        labels: The case of each rollout.
        indices: Sample indices in loader order, the copies included.
        batch_groups: The rollout that each batch of the loader comes from, in order.
        batch_samples: The real samples in each batch of the loader, in order.
        samples: How many samples each rollout contributes.
    """

    def __init__(self, dataset: MixedDataset, batch_size: int) -> None:
        self.labels = dataset.labels
        self.indices: list[int] = []
        self.batch_groups: list[int] = []
        self.batch_samples: list[int] = []
        self.samples: list[int] = []
        for k, rollout in enumerate(_whole_batches(dataset, batch_size)):
            n = len(rollout)
            if dataset.valid_samples is not None:
                n = max(batch_size, min(n, dataset.valid_samples))
            picked = [
                rollout.start + int(i)
                for i in torch.linspace(0, len(rollout) - 1, n).round().long()
            ]
            batches = -(-n // batch_size)
            self.indices += picked + picked[-1:] * (batches * batch_size - n)
            self.samples.append(n)
            self.batch_groups += [k] * batches
            self.batch_samples += [batch_size] * (batches - 1) + [
                n - (batches - 1) * batch_size
            ]

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def sampler_for(
    dataset: SamplerDataset,
    process_config: ProcessConfig,
    batch_size: int,
    shuffle: bool,
    *,
    resume_skip_batches: int = 0,
    resume_epoch: int | None = None,
) -> SizedSampler | None:
    """
    Build the index sampler of a map-style dataset.

    A mixture draws each batch from one rollout. A decomposed run shards the indices
    over the ranks. A train split shuffles its own indices. The function returns
    ``None`` for a split that the loader shuffles itself, which is an evaluation split
    on one process. A train split that resumes part-way into ``resume_epoch`` skips the
    batches it already read.

    Args:
        dataset: Map-style dataset to sample.
        process_config: Rank, world size and seed offset of this process.
        batch_size: Samples in a batch of this rank.
        shuffle: Whether each epoch shuffles the indices.
        resume_skip_batches: Batches that a resumed train split skips in
            ``resume_epoch``.
        resume_epoch: Epoch in which the skip applies. ``None`` turns the skip off.

    Returns:
        The sampler, or ``None`` when the loader shuffles the split itself.

    Raises:
        NotImplementedError: If the dataset is a mixture and the run is distributed.
    """
    sampler: SizedSampler
    if isinstance(dataset, MixedDataset):
        if process_config.is_distributed:
            raise NotImplementedError(
                "a mixture of datasets is not yet trained across ranks: its "
                "batches are each cut from one dataset"
            )
        sampler = (
            MixtureTrainSampler(dataset, process_config, batch_size, shuffle=shuffle)
            if dataset.is_train
            else MixtureEvalSampler(dataset, batch_size)
        )
    elif process_config.is_distributed:
        sampler = (
            TrainSampler(dataset, process_config, shuffle, batch_size=batch_size)
            if dataset.is_train
            else EvalSampler(dataset, process_config, shuffle, batch_size=batch_size)
        )
    elif dataset.is_train:
        sampler = TrainSampler(dataset, process_config, shuffle, batch_size=batch_size)
    else:
        return None
    if resume_skip_batches > 0 and resume_epoch is not None and dataset.is_train:
        sampler = ResumeBatchSampler(
            sampler,
            resume_epoch=resume_epoch,
            resume_skip_batches=resume_skip_batches,
            batch_size=batch_size,
        )
    return sampler
