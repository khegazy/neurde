# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stop rules of the accepted-step loop.

The loop and the progress display import this file.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from neurde.simulation.clock import time_of
from neurde.simulation.rollout_statistics import SUCCESSFUL_ROLLOUT_STOP_REASONS


def should_continue_rollout(
    *,
    observables: MutableMapping[str, Any],
    accepted_step: int,
    pred_length: int | None,
    max_accepted_steps: int | None,
    t_end: float | None,
) -> bool:
    """
    Tell whether the loop takes another step.

    The loop compares the lattice ``time`` of the carrier with the lattice end time. The
    clock lives on the device. The function reads it, which is a host sync, only when
    there is an end time to compare it with. A rollout of a fixed number of steps never
    asks.

    Args:
        observables: The carrier's observables, which hold ``time``.
        accepted_step: The accepted steps taken so far.
        pred_length: The accepted steps of a fixed-step run. ``None`` sets none.
        max_accepted_steps: The cap on accepted steps. ``None`` sets none.
        t_end: The end time in lattice units. ``None`` sets none.

    Returns:
        False when a step count, the cap or the end time is reached.
    """
    if pred_length is not None and accepted_step >= pred_length:
        return False
    if max_accepted_steps is not None and accepted_step >= max_accepted_steps:
        return False
    return t_end is None or time_of(observables) < t_end


def finalize_stop_reason(
    *,
    observables: MutableMapping[str, Any],
    accepted_step: int,
    stop_reason: str,
    pred_length: int | None,
    max_accepted_steps: int | None,
    t_end: float | None,
) -> str:
    """
    Return the final stop reason of a rollout from the one the loop ended on.

    For a run with an end time, the result is ``max_steps`` when the cap came first. It
    is ``target_reached`` when the loop ended on ``completed`` or ``target_reached``.
    For a fixed-step run that took all its steps, a successful reason becomes
    ``completed``. In any other case the reason stays as it is.

    Args:
        observables: The carrier's observables, which hold ``time``.
        accepted_step: The accepted steps taken.
        stop_reason: The reason that the loop ended on.
        pred_length: The accepted steps of a fixed-step run. ``None`` sets none.
        max_accepted_steps: The cap on accepted steps. ``None`` sets none.
        t_end: The end time in lattice units. ``None`` sets none.

    Returns:
        The final stop reason.
    """
    if t_end is not None:
        if (
            max_accepted_steps is not None
            and accepted_step >= max_accepted_steps
            and time_of(observables) < t_end
        ):
            return "max_steps"
        if stop_reason in {"completed", "target_reached"}:
            return "target_reached"
        return stop_reason
    if pred_length is not None and accepted_step >= pred_length:
        if stop_reason in SUCCESSFUL_ROLLOUT_STOP_REASONS:
            return "completed"
        return stop_reason
    return stop_reason


def rollout_progress_spec(
    *,
    pred_length: int | None,
    t_end: float | None,
    max_accepted_steps: int | None,
) -> tuple[int | None, float | None]:
    """
    Return the targets that the heartbeat displays.

    A fixed-step run reports ``accepted/N``. An adaptive run with ``t_end`` reports
    progress in simulation time. For it, ``max_accepted_steps`` is only a preempt cap.

    Args:
        pred_length: The accepted steps of a fixed-step run. ``None`` sets none.
        t_end: The end time in the case's units. ``None`` sets none.
        max_accepted_steps: The cap on accepted steps. ``None`` sets none.

    Returns:
        The step target and the end-time target. At most one is set, and with no bound
        the step target is 1.
    """
    if pred_length is not None:
        return pred_length, None
    if t_end is not None:
        return None, t_end
    if max_accepted_steps is not None:
        return max_accepted_steps, None
    return 1, None
