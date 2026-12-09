# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The mutable counters of a training run, which the loop and the checkpoints share.

``TrainRunState`` holds the epoch, the steps, the best validation loss, the position that
a resume continues from and the anchor of the performance window.

It is a separate file so that ``flop_tracking.py``, ``tracker_metrics.py``,
``resume.py`` and ``forward_loss.py`` read the counters without importing the trainer,
which imports them all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from neurde.data.sample import SupervisedDataLoader


@dataclass
class TrainRunState:
    """
    The counters of one training run.

    Args:
        epoch: The current epoch.
        global_step: The optimizer steps taken.
        intra_epoch_step: The batches that the current epoch ran.
        best_epoch: The epoch of the best validation loss.
        best_valid_loss: The best validation loss so far. Infinity before the first one.
        train_loss: The smoothed batch loss. It weights the newest batch by 0.3. None
            before the first step.
        patience_count: The validations since the best validation loss.
        pred_length: The rollout horizon in steps.
        target_total_steps: The step budget of the run, or None before it is set.
        resume_epoch: The epoch that a resume continues in.
        resume_intra_epoch_step: The batches that the resumed epoch already ran. The
            loop sets it to 0 when the epoch ends.
        resume_sampler_state: The state of the train sampler that the checkpoint saved,
            or None.
        perf_anchor_t: The ``time.perf_counter()`` reading at the anchor of the
            performance window, in seconds. None before the first anchor.
        perf_anchor_step: The global step at the anchor.
    """

    epoch: int = 0
    global_step: int = 0
    intra_epoch_step: int = 0
    best_epoch: int = 0
    best_valid_loss: float = field(default_factory=lambda: np.inf)
    train_loss: float | None = None
    patience_count: int = 0
    pred_length: int = 1
    target_total_steps: int | None = None
    resume_epoch: int = 0
    resume_intra_epoch_step: int = 0
    resume_sampler_state: dict[str, Any] | None = None
    perf_anchor_t: float | None = None
    perf_anchor_step: int = 0

    def reset_perf_anchor(self, wall_t: float) -> None:
        """
        Start a new wall-time window at the current step.

        Args:
            wall_t: The ``time.perf_counter()`` reading at the anchor, in seconds.
        """
        self.perf_anchor_t = wall_t
        self.perf_anchor_step = self.global_step

    def perf_interval(self, wall_t: float) -> dict[str, float]:
        """
        Read the wall time and the throughput since the anchor.

        Args:
            wall_t: The ``time.perf_counter()`` reading now, in seconds.

        Returns:
            ``perf/train_time_s``, and ``perf/steps_per_s`` when steps ran in a
            positive time. Empty before the first anchor.
        """
        if self.perf_anchor_t is None:
            return {}
        dt = max(0.0, wall_t - self.perf_anchor_t)
        dsteps = max(0, self.global_step - self.perf_anchor_step)
        metrics: dict[str, float] = {"perf/train_time_s": dt}
        if dsteps > 0 and dt > 0.0:
            metrics["perf/steps_per_s"] = float(dsteps) / dt
        return metrics

    def checkpoint_fields(self) -> dict[str, Any]:
        """
        Return the counters that a checkpoint stores.

        Returns:
            The values of ``epoch``, ``best_epoch``, ``best_valid_loss``,
            ``train_loss``, ``patience_count``, ``global_step`` and
            ``intra_epoch_step``, under those keys.
        """
        return {
            "epoch": self.epoch,
            "best_epoch": self.best_epoch,
            "best_valid_loss": self.best_valid_loss,
            "train_loss": self.train_loss,
            "patience_count": self.patience_count,
            "global_step": self.global_step,
            "intra_epoch_step": self.intra_epoch_step,
        }

    def load_checkpoint_fields(
        self,
        chkpt_info: dict[str, Any],
        *,
        train_loader: SupervisedDataLoader,
        max_steps: int | None,
        synthetic: bool,
    ) -> None:
        """
        Restore the counters from the fields of a checkpoint and place the resume.

        The epoch of the checkpoint counts as completed when its in-epoch step reaches the
        steps per epoch. The resume then continues in the next epoch at in-epoch step 0.
        A synthetic run is one epoch that its step budget ends.

        Args:
            chkpt_info: The trainer fields of a checkpoint. ``global_step`` and
                ``intra_epoch_step`` are optional.
            train_loader: The train loader. Its length gives the steps per epoch when
                the checkpoint has none.
            max_steps: The ``loop.max_steps`` budget. It applies to a synthetic run that
                has no ``target_total_steps``.
            synthetic: True for a synthetic-equilibrium run.
        """
        self.epoch = int(chkpt_info["epoch"])
        self.train_loss = chkpt_info["train_loss"]
        self.best_epoch = chkpt_info["best_epoch"]
        self.best_valid_loss = chkpt_info["best_valid_loss"]
        self.patience_count = chkpt_info["patience_count"]
        self.global_step = int(chkpt_info.get("global_step", self.global_step))
        self.intra_epoch_step = int(chkpt_info.get("intra_epoch_step", 0))
        epoch_completed = bool(chkpt_info.get("epoch_completed", False))
        # Synthetic pretrain is a single step-budgeted epoch (N_epochs=1). Checkpoints
        # store steps_per_epoch=1 as a formality, so intra >= 1 must not mark the
        # epoch complete or resume bumps epoch to 1 and skips training.
        if synthetic:
            target = self.target_total_steps
            if target is None:
                target = max_steps
            epoch_completed = target is not None and self.global_step >= target
        else:
            saved_steps = int(chkpt_info.get("steps_per_epoch", 0) or 0)
            steps_per_epoch = saved_steps if saved_steps > 0 else len(train_loader)
            if steps_per_epoch > 0 and self.intra_epoch_step >= steps_per_epoch:
                epoch_completed = True
        if epoch_completed:
            self.epoch += 1
            self.intra_epoch_step = 0
        self.resume_epoch = self.epoch
        self.resume_intra_epoch_step = self.intra_epoch_step


__all__ = ["TrainRunState"]
