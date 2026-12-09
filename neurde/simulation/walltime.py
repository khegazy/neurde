# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The wall-clock budget helpers for SLURM rollouts: preempt before the hard kill.

The lifecycle helpers, the async HDF5 writer and the IO telemetry import this file. It
holds what needs no solver and no recorder: the duration format, the Slurm end time
and the budget test. The caller supplies the drain and step estimates.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.config.components.async_drain import AsyncDrainConfig


def format_wall_duration(seconds: float) -> str:
    """
    Format a wall-clock duration for the rollout logs.

    A duration under 10 s keeps one decimal. A longer span uses minute and hour
    components.

    Args:
        seconds: The duration in seconds. A negative value counts as zero.

    Returns:
        The text, such as ``3.2s``, ``1m 5s`` or ``2h 3m``.
    """
    seconds = max(0.0, seconds)
    if seconds < 10.0:
        return f"{seconds:.1f}s"
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    total_secs = round(seconds)
    if total_secs < 3600:
        minutes, secs = divmod(total_secs, 60)
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    if minutes and secs:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{hours}h {minutes}m"
    if secs:
        return f"{hours}h {secs}s"
    return f"{hours}h"


def remaining_slurm_seconds() -> float | None:
    """
    Return the seconds until the SLURM end time, if ``SLURM_JOB_END_TIME`` is set.

    NERSC and SLURM expose the variable as a Unix timestamp, in seconds since the epoch.

    Returns:
        The seconds left, or ``None`` when the variable is unset or not an integer.
    """
    raw = os.environ.get("SLURM_JOB_END_TIME")
    if raw is None:
        return None
    try:
        end = int(raw)
    except ValueError:
        return None
    return float(end) - time.time()


def walltime_exhausted(
    drain_cfg: AsyncDrainConfig, drain_s: float, step_s: float
) -> bool:
    """
    Tell whether the Slurm budget left is too short to go on.

    The budget is too short when it is under the drain, one step and the margin of
    ``io.async_drain`` (:class:`~neurde.config.components.async_drain.AsyncDrainConfig`).

    Args:
        drain_cfg: The ``io.async_drain`` block. It turns the check off and sets the
            margin.
        drain_s: The estimated time to drain the writer, in seconds.
        step_s: The time of one step, in seconds.

    Returns:
        True when the rollout must stop to drain before the hard kill. False without a
        Slurm end time.
    """
    remaining = remaining_slurm_seconds()
    if remaining is None or not drain_cfg.walltime_preempt:
        return False
    return remaining <= drain_s + step_s + drain_cfg.margin_s
