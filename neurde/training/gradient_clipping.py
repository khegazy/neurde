# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Static and adaptive gradient clipping as the trainer's ``clipping`` member.

``GradientClipping`` clips the gradients once per optimizer step, reports the clip
statistics to the tracker, and saves and restores the clipper state in a checkpoint.

It is a separate file from ``adaptive_gradient_clipper.py``. The clipper there only
scales gradients. This file holds the policy that the trainer calls: when to clip, what
to log, and when to reset or restore.
"""

from __future__ import annotations

from typing import Any

import torch

from neurde.config.components.training import GradientClippingConfig
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig
from neurde.training.adaptive_gradient_clipper import (
    AdaptiveGradientClipper,
    gradient_norm,
)


class GradientClipping:
    """
    The trainer's clipping member, which clips once per optimizer step.

    It reports the clip statistics to the tracker. It holds an
    :class:`~neurde.training.adaptive_gradient_clipper.AdaptiveGradientClipper` when the
    config asks for adaptive clipping or sets ``max_grad_norm``. With neither it only
    measures the norm.

    Args:
        config: The ``task.train.gradient_clipping`` config. None means no clipping.
        process_config: The process of the run. Only the master rank logs.
        logger: The logger of the run.

    Attributes:
        config: The ``task.train.gradient_clipping`` config.
        process_config: The process of the run.
        logger: The logger of the run.
        clipper: The clipper, or None when there is nothing to clip.
    """

    def __init__(
        self,
        config: GradientClippingConfig | None,
        *,
        process_config: ProcessConfig,
        logger: NeurdeProcessLog | LoggerClass,
    ) -> None:
        self.config = config
        self.process_config = process_config
        self.logger = logger
        self.clipper = (
            AdaptiveGradientClipper(config)
            if config is not None
            and (config.enabled or config.max_grad_norm is not None)
            else None
        )

    def clip(self, model: torch.nn.Module) -> float:
        """
        Clip the gradients of a model in place.

        Args:
            model: The module whose gradients the member scales.

        Returns:
            The total gradient norm before clipping.
        """
        if self.clipper is None:
            return gradient_norm(model).item()
        return self.clipper.step(model, logger=self.logger)

    def stats(self, *, include_ema: bool = True) -> dict[str, float | int]:
        """
        Return the tracker metrics of the clipper since the last log interval.

        Args:
            include_ema: If False, the result leaves out the EMA mean and standard
                deviation.

        Returns:
            The metrics by name. The dictionary is empty when there is no clipper.
        """
        if self.clipper is None:
            return {}
        stats = self.clipper.stats_for_logging()
        if include_ema:
            return stats
        return {
            k: v
            for k, v in stats.items()
            if k not in ("gradient_clipping/ema_mean", "gradient_clipping/ema_std")
        }

    def reset_log_interval(self) -> None:
        """Start a new tracker interval, so the clip count begins again."""
        if self.clipper is not None:
            self.clipper.reset_log_interval_stats()

    def state_dict(self) -> dict[str, Any] | None:
        """
        Return the clipper state for a checkpoint.

        Returns:
            The clipper state, or None when there is no clipper.
        """
        return None if self.clipper is None else self.clipper.state_dict()

    def restore(self, checkpoint: dict[str, Any], *, resume: bool) -> None:
        """
        Take the statistics that a checkpoint saved, or start afresh when told to.

        The checkpoint must hold ``gradient_clipper_state``. Without it, or without a
        clipper, the method changes nothing. A strict load of the saved state raises as
        :meth:`~neurde.training.adaptive_gradient_clipper.AdaptiveGradientClipper.load_state_dict`
        does.

        Args:
            checkpoint: The trainer fields of a checkpoint.
            resume: If True, load the saved state. If False, reset the statistics.
        """
        if self.clipper is None or "gradient_clipper_state" not in checkpoint:
            return
        if resume:
            self.clipper.load_state_dict(
                checkpoint["gradient_clipper_state"], strict=True
            )
        else:
            self.logger.info(
                "Skipping adaptive gradient clipper state restore "
                "(resume_gradient_clipper=False)."
            )
            self.clipper.reset_state()

    def warn_if_unusable(self) -> None:
        """Warn at an epoch's end when the adaptive statistics are not usable."""
        if self.clipper is not None:
            self.clipper.stats_for_logging(
                warn=self.process_config.is_master, logger=self.logger
            )

    def reset_for_curriculum(self) -> None:
        """Forget the norm statistics at a curriculum stage change, if configured."""
        if self.clipper is None or self.config is None:
            return
        if not self.config.reset_on_curriculum:
            return
        self.clipper.reset_state()
        if self.process_config.is_master:
            self.logger.info(
                "Reset adaptive gradient clipping statistics after curriculum update."
            )
