# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Counters and stop reason of one rollout.

``RolloutStatistics`` is the bookkeeping of the run and not physics. It holds counts, a
reason string and step indices. So it has no unit, declares no variable, and lives on
``solver.rollout_stats`` and not in a field partition.

The solver, the loop, the telemetry and the evaluation all read one count. A checkpoint
does not store it. A resumed rollout starts it over, and a resume needs the clock and
the states of the components.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.simulation.exceptions import RolloutAbortedError

SUCCESSFUL_ROLLOUT_STOP_REASONS = frozenset(
    {"completed", "target_reached", "max_steps", "shutdown"}
)
"""The stop reasons of a nominal end: completion, a preempt or a graceful interrupt."""


@dataclass(slots=True)
class RolloutStatistics:
    """
    The counters and the stop reason of one invocation of the rollout loop.

    The solver counts each step it takes (:meth:`note_step`). The loop and the telemetry
    of the solver read the counts, so there is one count of each. A resumed rollout
    counts the steps after its checkpoint, from zero.

    Args:
        accepted_steps: The number of accepted steps.
        reject_count: The number of trials that the step control refused.
        trial_attempts: The number of trials, refused and accepted.
        stop_reason: Why the loop stopped. ``None`` while it runs.
        recorded_forecast_steps: The steps that the forecast recorded. ``None`` until
            the rollout ends.
        interrupted_at_step: The accepted-step count at an interruption. ``None`` when
            the rollout was not interrupted.
        stop_requested: Whether runtime control ended the rollout with a ``stop``
            action. The run asked for that end, so it is not an abort.
        mass_rel_drift: The relative drift of the mass over the rollout. ``None`` when
            the rollout did not monitor conservation.
    """

    accepted_steps: int = 0
    reject_count: int = 0
    trial_attempts: int = 0
    stop_reason: str | None = None
    recorded_forecast_steps: list[int] | None = None
    interrupted_at_step: int | None = None
    stop_requested: bool = False
    mass_rel_drift: float | None = None

    def note_step(self, *, accepted: bool, rejects: int) -> None:
        """
        Count one step: the trials it refused, and whether its last trial was accepted.

        A step that is given up has no accepted trial.

        Args:
            accepted: Whether the last trial of the step became an accepted step.
            rejects: The number of trials that the step control refused in the step.
        """
        self.reject_count += rejects
        self.trial_attempts += rejects + int(accepted)
        self.accepted_steps += int(accepted)

    def require_successful_stop(self) -> None:
        """
        Raise unless the rollout ended on a successful stop reason.

        An abort such as ``solver_stopped:cfl_min`` is a run whose trials keep being
        refused. It must fail the simulate process with a non-zero exit and must not
        look like a green run. A stop that runtime control asked for (a ``stop`` action,
        whose reason is the case's own text) is the end that the case chose, so it is
        not an abort. A rollout that only needs the frames it reached, such as a
        forecast, does not call this.

        Raises:
            RolloutAbortedError: If ``stop_reason`` is not in
                ``SUCCESSFUL_ROLLOUT_STOP_REASONS`` and runtime control did not ask for
                the stop. A reason of ``None`` counts as ``unknown``.
        """
        if self.stop_requested or self.stop_reason in SUCCESSFUL_ROLLOUT_STOP_REASONS:
            return
        reason = "unknown" if self.stop_reason is None else self.stop_reason
        raise RolloutAbortedError(
            f"rollout aborted: stop_reason={reason!r}; "
            f"accepted_steps={self.accepted_steps}; rejects={self.reject_count}",
            stop_reason=reason,
            accepted_steps=self.accepted_steps,
            total_rejects=self.reject_count,
        )

    def reset(self) -> None:
        """Clear every counter and the stop reason before a rollout starts."""
        self.accepted_steps = 0
        self.reject_count = 0
        self.trial_attempts = 0
        self.stop_reason = None
        self.recorded_forecast_steps = None
        self.interrupted_at_step = None
        self.stop_requested = False
        self.mass_rel_drift = None


__all__ = ["SUCCESSFUL_ROLLOUT_STOP_REASONS", "RolloutStatistics"]
