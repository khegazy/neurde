# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Stream synthetic equilibrium samples without end for step-budget pretraining.

``SyntheticEquilibriumStreamDataset`` is an iterable dataset. Each rank draws its own
sequence of samples and never reuses one. The trainer stops on ``loop.max_steps``.

It is separate from ``dataset.py`` because it is an ``IterableDataset`` with a start
offset for resume. ``dataset.py`` is a map-style dataset with a fixed length. The stream
wraps a ``SyntheticEquilibriumDataset`` as its engine.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import IterableDataset

from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.data.sample import SupervisedSample
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig

from .dataset import PicklableLogger, SyntheticEquilibriumDataset

_RANK_STRIDE = 1_000_000_000


def _first_sample_index_for_worker(
    start_offset: int, worker_id: int, num_workers: int
) -> int:
    """Return the first sample index of a worker at or after the start offset."""
    if num_workers <= 1:
        return start_offset
    idx = start_offset
    if idx % num_workers != worker_id:
        idx += (worker_id - (idx % num_workers)) % num_workers
    return idx


class SyntheticEquilibriumStreamDataset(
    PicklableLogger, IterableDataset[SupervisedSample]
):
    """
    An on-the-fly synthetic train stream for learned closure pretraining.

    Each rank draws a monotonic sample sequence that the stream never reuses. The
    trainer stops on ``loop.max_steps``. A resume continues from
    ``start_sample_offset``, which a checkpoint stores as
    ``synthetic_stream_sample_offset``. The workers of a DataLoader take the samples in
    turn: worker ``w`` of ``n`` takes the indices that equal ``w`` modulo ``n``.

    Args:
        process_config: The process of the run. Its rank sets the chunk seeds, which
            differ between ranks.
        logger: The logger of the run.
        batch_size: The samples that the rank draws in a batch.
        **dataset_kwargs: The arguments of ``SyntheticEquilibriumDataset``. The stream
            sets ``is_train`` to True. It sets ``dataset_size`` to ``batch_size``,
            ``data_range`` to ``(0.0, 1.0)`` and ``subset`` to ``train`` unless given.

    Attributes:
        data_type: The synthetic equilibrium data type.
        generates_samples: True. The stream draws its samples.
        is_temporal: False.
        start_sample_offset: Index of the first sample of each rank. It is 0 until the
            resume sets it.
    """

    data_type = SYNTHETIC_DATA_TYPE
    generates_samples = True
    is_temporal = False

    # **dataset_kwargs is forwarded whole to SyntheticEquilibriumDataset (28 keywords).
    def __init__(
        self,
        *,
        process_config: ProcessConfig,
        logger: NeurdeProcessLog,
        batch_size: int,
        **dataset_kwargs: Any,  # noqa: ANN401
    ) -> None:
        init_kwargs: dict[str, Any] = {**dataset_kwargs, "batch_size": batch_size}
        init_kwargs.setdefault("dataset_size", batch_size)
        init_kwargs.setdefault("data_range", (0.0, 1.0))
        init_kwargs.setdefault("subset", "train")
        init_kwargs["is_train"] = True
        init_kwargs["logger"] = logger
        self._engine = SyntheticEquilibriumDataset(**init_kwargs)

        self.logger = logger
        self.is_train = True
        self.pred_length = self._engine.pred_length
        self.units = self._engine.units
        self.characteristic_scales = self._engine.characteristic_scales
        self.discretization = self._engine.discretization
        # What TrainerClass, Metrics and TrainingFlopEstimator read off the dataset.
        self.N_spatial_dims = self._engine.N_spatial_dims
        self.spatial_shape = self._engine.spatial_shape
        self.target_dists = self._engine.target_dists
        self.target_observables = self._engine.target_observables
        self.input_dists = self._engine.input_dists
        self.input_observables = self._engine.input_observables

        self._rank = process_config.rank
        self._world_size = max(1, process_config.world_size)
        self.start_sample_offset = 0

    @property
    def device(self) -> torch.device:
        """The device that draws the samples."""
        return self._engine.device

    def set_start_sample_offset(self, offset: int) -> None:
        """
        Set the index of the first sample, to resume a run.

        Args:
            offset: The sample index. It must not be negative.

        Raises:
            ValueError: If ``offset`` is negative.
        """
        if offset < 0:
            raise ValueError(f"start_sample_offset must be >= 0, got {offset!r}.")
        self.start_sample_offset = offset

    def reset_pred_length(self, pred_length: int) -> None:
        """
        Set the horizon of the targets.

        Args:
            pred_length: The horizon of the targets.
        """
        self._engine.reset_pred_length(pred_length)
        self.pred_length = self._engine.pred_length

    def _chunk_id_for_rank_sample(self, sample_index: int) -> tuple[int, int]:
        chunk_size = self._engine.chunk_size
        chunk_seq = sample_index // chunk_size
        within = sample_index % chunk_size
        chunk_id = self._engine.random_seed + self._rank * _RANK_STRIDE + chunk_seq
        return chunk_id, within

    def _sample_at_index(self, sample_index: int) -> SupervisedSample:
        chunk_id, within = self._chunk_id_for_rank_sample(sample_index)
        return self._engine.get_chunk(chunk_id)[within]

    def __iter__(self) -> Iterator[SupervisedSample]:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        sample_index = _first_sample_index_for_worker(
            self.start_sample_offset, worker_id, num_workers
        )
        while True:
            yield self._sample_at_index(sample_index)
            sample_index += num_workers
