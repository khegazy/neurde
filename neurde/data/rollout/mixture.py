# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Present several rollout datasets as one dataset.

``neurde.data.loading`` builds a ``MixtureDataset`` when the dataset block lists a
mixture, and the mixture samplers in ``sampling.py`` read its ``stops``, ``labels`` and
``weights``. The file is separate from ``dataset.py`` because it holds several
``NeurdeDataset`` objects and checks that they agree, which no single rollout file does.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate
from typing import Any

from torch.utils.data import Dataset

from neurde.config.common.discretization import resolve_discretization
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.sample import SupervisedSample
from neurde.grid import SpatialGrid, TimeAxis


def _what_a_model_is_built_for(dataset: NeurdeDataset) -> dict[str, Any]:
    """
    Return what a model reads off a dataset to be built.

    The number of cells of a grid and the number of steps that ran are not part of it. A
    model acts on the cells of a sample whatever their number. The cell size, the step
    and the units are part of it.

    Returns:
        The units, the characteristic scales, the cell size and step, and the number of
        spatial dimensions, by name.
    """
    assert dataset.discretization is not None
    resolved = resolve_discretization(dataset.discretization)
    grid, time = SpatialGrid.from_config(resolved), TimeAxis.from_config(resolved)
    return {
        "units": dataset.units,
        "characteristic scales": dataset.characteristic_scales,
        "cell size and step": (grid.dx, time.dt),
        "spatial dimensions": dataset.N_spatial_dims,
    }


def first_case[T](dataset: T) -> T | NeurdeDataset:
    """
    Return the dataset of the first case of a mixture.

    Args:
        dataset: A dataset of a split.

    Returns:
        The first member of a mixture, or ``dataset`` itself.
    """
    return dataset.members[0] if isinstance(dataset, MixtureDataset) else dataset


class MixtureDataset(Dataset[SupervisedSample]):
    """
    The samples of several rollouts, in order, in one index space.

    A batch is cut from one rollout (``MixtureTrainSampler`` or ``MixtureEvalSampler``),
    so its samples share a grid and a case. The rollouts can differ in their number of
    cells and in their physics. They cannot differ in what a model is built for: the
    units, the cell size and the step. A model is built from the first rollout and reads
    every sample as if it were its own. A rollout that differs refuses the mixture, and
    the error names what differs. The first rollout also sets ``is_train``,
    ``pred_length``, ``is_temporal``, ``N_spatial_dims``, ``units``,
    ``characteristic_scales`` and ``discretization``.

    Args:
        members: Datasets of the rollouts. The first is the reference.
        labels: The case of each rollout. It names the rollout in what a run reports.
        weights: How often a training batch is drawn from each rollout. ``None`` draws
            in proportion to the length of each.
        valid_samples: The most samples of each rollout that an evaluation reads, and at
            least one batch. ``None`` reads all.

    Attributes:
        members: The datasets of the rollouts.
        stops: Where each rollout ends in the one index space.

    Raises:
        ValueError: If a member differs from the first in what a model is built for.
    """

    def __init__(
        self,
        members: Sequence[NeurdeDataset],
        labels: Sequence[str],
        *,
        weights: Sequence[float] | None = None,
        valid_samples: int | None = None,
    ) -> None:
        reference = members[0]
        expected = _what_a_model_is_built_for(reference)
        for member in members[1:]:
            for name, ours in _what_a_model_is_built_for(member).items():
                if ours != expected[name]:
                    raise ValueError(
                        f"{member.file_path} cannot be mixed with {reference.file_path}: "
                        f"their {name} differ ({ours!r} against {expected[name]!r})"
                    )
        self.members = tuple(members)
        self.labels = tuple(labels)
        self.weights = None if weights is None else list(weights)
        self.valid_samples = valid_samples
        self.is_train = reference.is_train
        # What the model is built from: the first member's, and every member's the same.
        self.pred_length = reference.pred_length
        self.is_temporal = reference.is_temporal
        self.N_spatial_dims = reference.N_spatial_dims
        self.units = reference.units
        self.characteristic_scales = reference.characteristic_scales
        self.discretization = reference.discretization
        self.stops = list(accumulate(len(member) for member in members))

    def reset_pred_length(self, pred_length: int) -> None:
        """
        Reset the horizon of every rollout and rebuild the index space.

        Args:
            pred_length: Horizon of the targets, in recorded frames after the input
                frame.
        """
        for member in self.members:
            member.reset_pred_length(pred_length)
        self.pred_length = pred_length
        self.stops = list(accumulate(len(member) for member in self.members))

    def __len__(self) -> int:
        return self.stops[-1]

    def __getitem__(self, index: int) -> SupervisedSample:
        k = bisect_right(self.stops, index)
        sample = self.members[k][index - (self.stops[k - 1] if k else 0)]
        return replace(sample, member=k)
