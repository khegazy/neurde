# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The scalars that a training run sends to its experiment tracker.

``TrackerMetrics`` gathers the loss, the gradient norm, the validation, the FLOP and the
batch-size scalars of a training step and sends them to the tracker.

It is a separate file from ``train.py`` so that the trainer's ``tracker_metrics`` member
owns the metric names, the master-rank gating and the per-dataset console line.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig
from neurde.training.flop_tracking import TrainingFlops
from neurde.training.gradient_clipping import GradientClipping
from neurde.training.per_dataset import PREFIX, loss_line
from neurde.training.run_state import TrainRunState


class TrackerMetrics:
    """
    The metrics of a training step, gathered from the members and logged.

    Args:
        train_state: The counters of the run.
        flops: The FLOP and batch-size member.
        clipping: The gradient clipping member.
        process_config: The process of the run. Only the master rank logs.
        logger: The logger of the run. Only a tracker logger receives metrics.
        log_every_n: The cadence interval in steps. Zero or less turns the first log
            off.

    Attributes:
        train_state: The counters of the run.
        flops: The FLOP and batch-size member.
        clipping: The gradient clipping member.
        process_config: The process of the run.
        logger: The logger of the run.
        log_every_n: The cadence interval in steps.
    """

    def __init__(
        self,
        *,
        train_state: TrainRunState,
        flops: TrainingFlops,
        clipping: GradientClipping,
        process_config: ProcessConfig,
        logger: NeurdeProcessLog | LoggerClass,
        log_every_n: int,
    ) -> None:
        self.train_state = train_state
        self.flops = flops
        self.clipping = clipping
        self.process_config = process_config
        self.logger = logger
        self.log_every_n = log_every_n

    def _common(self) -> dict[str, float]:
        """The horizon, batch-size and sample metrics, with the cumulative FLOPs."""
        global_batch = self.flops.global_batch_size()
        metrics = {
            "train/pred_length": float(self.train_state.pred_length),
            "train/global_batch_size": float(global_batch),
            "train/per_rank_batch_size": float(self.flops.per_rank_batch_size()),
            "train/samples_seen": float(self.train_state.global_step * global_batch),
        }
        if self.flops.accumulator.train_step > 0:
            metrics.update(self.flops.accumulator.as_log_dict())
        return metrics

    def log_initial(self, learning_rate: float) -> None:
        """
        Log a metrics point at step 0, for a fresh run only.

        The method logs on the master rank at global step 0 when ``log_every_n`` is
        positive and the logger is a tracker logger.

        Args:
            learning_rate: The learning rate at the start.
        """
        if (
            not self.process_config.is_master
            or self.train_state.global_step != 0
            or self.log_every_n <= 0
            or not isinstance(self.logger, LoggerClass)
        ):
            return
        metrics = self._common()
        metrics["learning_rate"] = learning_rate
        metrics.update(self.clipping.stats(include_ema=False))
        self.logger.log_training_step(0, metrics)

    def log_step(
        self,
        *,
        loss: float | torch.Tensor,
        grad_norm: float,
        learning_rate: float,
        eval_results: Mapping[str, Mapping[str, Any]],
        perf_metrics: Mapping[str, float],
    ) -> None:
        """
        Log the loss, gradient norm, validation and timings of a cadence step.

        A ``valid/<dataset>`` label holds the results of one case of a mixture. The
        tracker gets those metrics only, and the console gets a one-line summary of
        their loss.

        Args:
            loss: The training loss of the step.
            grad_norm: The gradient norm before clipping. The method leaves it out when
                it is not finite.
            learning_rate: The learning rate of the step.
            eval_results: The validation results by loader label, each a mapping of
                metric name to value.
            perf_metrics: The timing metrics of the interval, by name.
        """
        if not self.process_config.is_master or not isinstance(
            self.logger, LoggerClass
        ):
            return
        metrics = self._common()
        metrics["train/loss"] = float(loss)
        if np.isfinite(grad_norm):
            metrics["train/grad_norm"] = grad_norm
        metrics["learning_rate"] = learning_rate
        metrics.update(self.clipping.stats(include_ema=True))
        by_dataset = {
            f"{data_label}/{label}": float(value)
            for data_label, values in eval_results.items()
            if data_label.startswith(PREFIX)
            for label, value in values.items()
        }
        for data_label, values in eval_results.items():
            if not data_label.startswith(PREFIX):
                for label, value in values.items():
                    metrics[f"{data_label}/{label}"] = float(value)
        metrics.update(perf_metrics)
        self.logger.log_training_step(
            self.train_state.global_step,
            metrics,
            console_note=(
                loss_line(
                    {
                        name.removeprefix(PREFIX): float(values["loss"])
                        for name, values in eval_results.items()
                        if name.startswith(PREFIX)
                    }
                )
                if by_dataset
                else None
            ),
            tracker_only=by_dataset,
        )
        self.clipping.reset_log_interval()
