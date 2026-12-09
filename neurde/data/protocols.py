# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Describe the datasets that the samplers, the loaders and the training code read.

Each protocol lists the attributes that one reader needs of a dataset. A rollout file, a
mixture and the synthetic stream then pass as the same argument. The file is separate
because ``sample.py`` imports it at run time and ``rollout/dataset.py`` imports
``sample.py``. A home in a dataset module would make an import cycle.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from neurde.config.common.discretization import DiscretizationConfig
    from neurde.data.sample import SupervisedSample


@runtime_checkable
class SamplerDataset(Protocol):
    """
    A map-style dataset that an index sampler and a ``DataLoader`` take together.

    Attributes:
        is_train: Whether the dataset is a train split.
    """

    is_train: bool

    def __len__(self) -> int: ...


@runtime_checkable
class MixedDataset(SamplerDataset, Protocol):
    """
    A dataset of several rollouts whose batches each come from one of them.

    Attributes:
        labels: The case of each rollout.
        stops: Where each rollout ends in the one index space. Its samples are
            ``stops[k-1]:stops[k]``.
        weights: How often a batch is drawn from each rollout. ``None`` draws in
            proportion to the length of each.
        valid_samples: The most samples of each rollout that an evaluation reads, and at
            least one batch.
    """

    labels: tuple[str, ...]
    stops: list[int]
    weights: list[float] | None
    valid_samples: int | None


@runtime_checkable
class SupervisedTrainingDataset(Protocol):
    """
    The dataset behind a supervised loader, as ``TrainerClass`` reads it.

    ``TrainerClass`` and the data handler read it. It is a map-style rollout dataset or
    the infinite synthetic stream.

    Attributes:
        is_train: Whether the dataset is a train split.
        pred_length: Horizon of the targets, in recorded frames after the input frame.
        is_temporal: Whether a sample holds a window of later frames as targets.
            ``False`` means a snapshot.
        N_spatial_dims: Number of spatial dimensions of the samples.
        units: The unit system the samples are in (``system``, ``fundamental``, labels).
        characteristic_scales: Characteristic scales by name. ``None`` when the source
            gives none.
        discretization: The grid the data was written on. ``None`` for samples with no
            grid.
    """

    is_train: bool
    pred_length: int
    is_temporal: bool
    N_spatial_dims: int
    units: dict[str, Any]
    characteristic_scales: dict[str, float] | None
    discretization: DiscretizationConfig | None

    def reset_pred_length(self, pred_length: int) -> None:
        """
        Reset the horizon of the targets.

        Args:
            pred_length: Horizon of the targets, in recorded frames after the input
                frame.
        """
        ...


@runtime_checkable
class SizedTrainingDataset(SupervisedTrainingDataset, Protocol):
    """
    A supervised dataset with a length and samples by index.

    It is the map-style dataset and not the stream.
    """

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> SupervisedSample: ...


@runtime_checkable
class RolloutFileDataset(Protocol):
    """
    A dataset read from a rollout file on disk.

    Attributes:
        file_path: Path of the rollout file or directory.
    """

    file_path: Path


@runtime_checkable
class TrainingDataTypeProbe(Protocol):
    """
    A train dataset that can declare its data type.

    The synthetic equilibrium stream declares one.

    Attributes:
        data_type: Name of the data type. ``None`` when the dataset declares none.
    """

    data_type: str | None


@runtime_checkable
class GeneratedDataset(Protocol):
    """
    A dataset that makes its samples in the process that reads them.

    The synthetic equilibrium does this instead of reading a file. Its samples are on
    ``device``. On a GPU they are not pinned, and its loader workers are spawned.

    Attributes:
        generates_samples: Class constant that marks a dataset of this kind.
        device: Device that holds the generated samples.
    """

    generates_samples: ClassVar[bool]
    device: torch.device


@runtime_checkable
class SyntheticSampleOffsetStream(Protocol):
    """An infinite synthetic stream that a resumed run restarts at a sample offset."""

    def set_start_sample_offset(self, offset: int) -> None:
        """
        Start the stream at a sample offset.

        Args:
            offset: Number of samples already drawn. A resumed run continues after them.
        """
        ...


__all__ = [
    "GeneratedDataset",
    "MixedDataset",
    "RolloutFileDataset",
    "SamplerDataset",
    "SizedTrainingDataset",
    "SupervisedTrainingDataset",
    "SyntheticSampleOffsetStream",
    "TrainingDataTypeProbe",
]
