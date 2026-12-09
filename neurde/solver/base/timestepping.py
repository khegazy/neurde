# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The time-stepping policy of a solver whose every trial is an accepted step.

``BaseSolver`` states this policy by default. A family that never refuses a trial, such
as the lattice Boltzmann solver or a learned surrogate, names no policy of its own. The
file is separate from ``protocols.py`` because it is code, and that file holds only
contracts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.fields import Fields


class FixedStep:
    """
    The policy of a family that never refuses a trial.

    Every trial is an accepted step. The five hooks accept every trial and never stop
    the run. The trial loop then has one shape, with no ``if`` at each of the five call
    sites. A family that rejects trials is not a special case inside the loop.
    """

    def begin_step(self, *, time_left: float | None) -> None:
        """
        Do nothing before an accepted step's trials.

        Args:
            time_left: The time to the run's end time, or ``None`` when a step count
                bounds the run. The policy ignores it.
        """
        del time_left

    def begin_trial(self, fields: Fields) -> None:
        """
        Do nothing before a trial.

        Args:
            fields: The carrier of the trial. The policy ignores it.
        """
        del fields

    def judge(self, backup: object, fields: Fields) -> tuple[bool, Fields]:
        """
        Accept the candidate of a trial.

        Args:
            backup: The value that ``begin_trial`` returned. The policy ignores it.
            fields: The candidate carrier of the trial.

        Returns:
            ``True`` and *fields*, unchanged.
        """
        del backup
        return True, fields

    def on_reject(self, *, consecutive_fails: int) -> tuple[bool, str | None]:
        """
        Report that the run continues after a refused trial.

        Args:
            consecutive_fails: The number of refused trials in a row. The policy ignores
                it.

        Returns:
            ``False`` and ``None``: the run does not stop and gives no reason.
        """
        del consecutive_fails
        return False, None

    def log_reject(self, *, t: float, accepted_steps: int, fail_index: int) -> None:
        """
        Do nothing after a refused trial.

        Args:
            t: The time of the run, in the units of the case. The policy ignores it.
            accepted_steps: The number of steps accepted so far. The policy ignores it.
            fail_index: The number of refusals so far, with those of the step in
                progress. The policy ignores it.
        """
        del t, accepted_steps, fail_index


__all__ = ["FixedStep"]
