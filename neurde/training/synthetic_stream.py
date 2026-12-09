# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The schedule of a run that streams synthetic equilibria.

``SyntheticStreamSchedule`` holds what the trainer needs when a learned closure pretraining run
has a step budget in place of epochs. It gives the epoch length, the step budget and the
sample offset.

It is a separate file because ``deps.py`` builds one schedule for the run and
``train.py`` reads it through ``TrainerDeps``. The one class knows that a synthetic
dataset is a single epoch.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.data.protocols import (
    SupervisedTrainingDataset,
    SyntheticSampleOffsetStream,
    TrainingDataTypeProbe,
)
from neurde.data.sample import SupervisedDataLoader


@dataclass(frozen=True, slots=True)
class SyntheticStreamSchedule:
    """
    The schedule of a run on a synthetic-equilibrium dataset.

    When the train dataset has ``data_type=synthetic_equilibrium``, training is one
    logical epoch. ``loop.max_steps`` ends it, and the sample offset advances by
    ``global_step * batch_size``.

    Args:
        enabled: True if the train dataset has ``data_type=synthetic_equilibrium``.
        max_steps: The ``loop.max_steps`` budget, or None.
    """

    enabled: bool
    max_steps: int | None

    @classmethod
    def from_dataset(
        cls,
        dataset: TrainingDataTypeProbe | SupervisedTrainingDataset,
        *,
        max_steps: int | None,
    ) -> SyntheticStreamSchedule:
        """
        Build the schedule for a train dataset.

        Args:
            dataset: The train dataset. The schedule is enabled only if it declares
                ``data_type=synthetic_equilibrium``.
            max_steps: The ``loop.max_steps`` budget, or None.

        Returns:
            The schedule.
        """
        enabled = (
            isinstance(dataset, TrainingDataTypeProbe)
            and dataset.data_type == SYNTHETIC_DATA_TYPE
        )
        return cls(enabled=enabled, max_steps=max_steps)

    def require_max_steps(self) -> int:
        """
        Return the step budget of a synthetic run.

        Returns:
            The ``max_steps`` of the schedule.

        Raises:
            ValueError: If the schedule is not enabled, or ``max_steps`` is None.
        """
        if not self.enabled:
            raise ValueError("synthetic stream is not enabled")
        if self.max_steps is None:
            raise ValueError("synthetic_equilibrium pretrain requires loop.max_steps")
        return self.max_steps

    def steps_per_epoch(self, train_loader: SupervisedDataLoader) -> int:
        """
        Return the steps of one epoch.

        Args:
            train_loader: The train loader. Its length counts the steps of a real epoch.

        Returns:
            1 for a synthetic run, else the length of the loader.
        """
        return 1 if self.enabled else len(train_loader)

    def sample_offset(self, *, global_step: int, batch_size: int) -> int:
        """
        Return the number of samples already drawn.

        Args:
            global_step: The optimizer steps taken.
            batch_size: The samples of one batch.

        Returns:
            ``global_step * batch_size``.
        """
        return global_step * batch_size

    def sync_dataset_offset(
        self,
        train_loader: SupervisedDataLoader,
        *,
        global_step: int,
        offset: int | None = None,
    ) -> None:
        """
        Move the synthetic stream of the dataset to a sample offset.

        The method changes nothing when the schedule is off or the dataset has no offset
        stream.

        Args:
            train_loader: The train loader whose dataset streams the samples.
            global_step: The optimizer steps taken. It gives the offset when ``offset``
                is None.
            offset: The number of samples already drawn. None takes
                ``global_step * batch_size``.
        """
        if not self.enabled:
            return
        dataset = train_loader.dataset
        if not isinstance(dataset, SyntheticSampleOffsetStream):
            return
        batch_size = train_loader.batch_size or 0
        if offset is None:
            offset = self.sample_offset(global_step=global_step, batch_size=batch_size)
        dataset.set_start_sample_offset(offset)

    def resolve_target_total_steps(
        self,
        *,
        n_epochs: int,
        train_loader: SupervisedDataLoader,
    ) -> int:
        """
        Return the step budget of the run.

        A synthetic run takes ``max_steps``. Any other run takes the epochs times the
        length of the loader, capped by ``max_steps`` when it is set.

        Args:
            n_epochs: The epoch budget of the run.
            train_loader: The train loader. Its length counts the steps of an epoch.

        Returns:
            The number of optimizer steps.
        """
        if self.enabled:
            return self.require_max_steps()
        total = n_epochs * len(train_loader)
        if self.max_steps is not None:
            return min(total, self.max_steps)
        return total


__all__ = ["SyntheticStreamSchedule"]
