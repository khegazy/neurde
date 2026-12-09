# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The FLOP accounting and the batch-size bookkeeping of a training run.

``TrainingFlops`` is the trainer's ``flops`` member. It sizes the batches, keeps the
FLOP estimate of one step current, and totals the FLOPs of the accepted steps for the
tracker.

It is a separate file from ``flops.py``. That file holds the estimator and the totals
and knows nothing of the run. This file ties them to the run state and the process.
``train.py`` and ``tracker_metrics.py`` import it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.training import FlopEstimateConfig
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig
from neurde.training.flops import (
    FlopAccumulator,
    FlopBreakdown,
    TrainingFlopEstimator,
)
from neurde.training.run_state import TrainRunState

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.protocols import SupervisedTrainingDataset
    from neurde.training.deps import ModelType


class TrainingFlops:
    """
    What an optimizer step costs and what the run has spent so far.

    The member sizes the batches, both configured and per rank. It keeps the analytical
    estimate of one step in step with the curriculum. It accumulates the FLOPs of every
    accepted step for the tracker.

    Args:
        train_state: The counters of the run. The member reads ``pred_length`` from them.
        process_config: The process of the run.
        logger: The logger of the run.
        model_type: The kind of model the run trains.
        equilibrium_closures: The closure configs by population, or None.
        population: The population that a closure task trains. None
            otherwise.
        flop_config: The ``loop.flops`` overrides. None uses the defaults.
        train_batch_size: The configured global batch size (``dataset.batch_size``), or
            None.
        loader_batch_size: The batch size of the train loader on this rank.

    Attributes:
        config: The FLOP estimate config in use.
        estimator: The estimator, or None before :meth:`setup`.
        breakdown: The FLOPs of one step, or None before :meth:`setup`.
        accumulator: The running totals of the accepted steps.
    """

    def __init__(
        self,
        *,
        train_state: TrainRunState,
        process_config: ProcessConfig,
        logger: NeurdeProcessLog | LoggerClass,
        model_type: ModelType,
        equilibrium_closures: Mapping[str, ClosureConfig] | None,
        population: str | None,
        flop_config: FlopEstimateConfig | None,
        train_batch_size: int | None,
        loader_batch_size: int,
    ) -> None:
        self.train_state = train_state
        self.process_config = process_config
        self.logger = logger
        self.model_type = model_type
        self.equilibrium_closures = equilibrium_closures
        self.population = population
        self.config = flop_config or FlopEstimateConfig()
        self.train_batch_size = train_batch_size
        self.loader_batch_size = loader_batch_size
        self.estimator: TrainingFlopEstimator | None = None
        self.breakdown: FlopBreakdown | None = None
        self.accumulator = FlopAccumulator()

    @property
    def world_size(self) -> int:
        """The number of ranks, at least 1."""
        return max(1, self.process_config.world_size)

    def per_rank_batch_size(self) -> int:
        """
        Return the samples per optimizer step on this rank.

        The configured global batch size divided by the world size, at least 1. Without
        a configured size, the batch size of the loader.

        Returns:
            The number of samples.
        """
        if self.train_batch_size is not None:
            return max(1, self.train_batch_size // self.world_size)
        return self.loader_batch_size

    def global_batch_size(self) -> int:
        """
        Return the samples per optimizer step over all ranks.

        This is the configured batch size before the DDP split. Without a configured
        size, it is the per-rank size times the world size.

        Returns:
            The number of samples, at least 1.
        """
        if self.train_batch_size is not None:
            return max(1, self.train_batch_size)
        return max(1, self.per_rank_batch_size() * self.world_size)

    def setup(
        self, model: DistributedNeurdeModel, train_dataset: SupervisedTrainingDataset
    ) -> None:
        """
        Build the estimator for a model on the training data.

        On the master rank the method also sends ``n_parameters`` to the tracker.

        Args:
            model: The model the run trains.
            train_dataset: The train dataset. It supplies the spatial grid.
        """
        self.estimator = TrainingFlopEstimator(
            model,
            self.model_type,
            train_dataset,
            self.per_rank_batch_size(),
            equilibrium_closures=self.equilibrium_closures,
            population=self.population,
            pred_length=self.train_state.pred_length,
            flop_config=self.config,
        )
        self.refresh()
        if self.process_config.is_master and isinstance(self.logger, LoggerClass):
            self.logger.log_tracker_config(
                {"n_parameters": self.estimator.n_parameters}
            )

    def refresh(self) -> None:
        """Re-estimate one step, after the curriculum changes the rollout length."""
        if self.estimator is None:
            self.breakdown = None
            return
        self.estimator.update_pred_length(self.train_state.pred_length)
        self.breakdown = self.estimator.estimate()

    def sync_for_optimizer_step(
        self,
        per_rank_batch_size: int,
        consecutive_map: Sequence[tuple[bool, int]],
    ) -> None:
        """
        Refresh the estimate for this rank's batch and the runs of its targets.

        Args:
            per_rank_batch_size: The samples of the batch on this rank.
            consecutive_map: The runs of the targets, as
                ``(is_consecutive, run_length)`` pairs.
        """
        if self.estimator is None:
            return
        self.estimator.set_batch_size(max(1, per_rank_batch_size))
        self.estimator.set_targets(consecutive_map)
        self.refresh()

    def accumulate_step(self) -> None:
        """
        Add one optimizer step to the totals.

        The estimate is of the whole batch. The count does not depend on how the memory
        plan split the batch into micro-batches or chunks.
        """
        if self.breakdown is not None:
            self.accumulator.add(self.breakdown)
