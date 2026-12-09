# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The exceptions of a rollout that stops early.

The file defines ``RolloutWalltimeExhaustedError``, raised when a rollout must stop and
drain, and ``RolloutAbortedError``, raised when it ends on a non-success stop reason.
The file is separate and sits in a low layer. The IO writers, the loop and the app
import the exceptions without importing the solver.
"""


class RolloutWalltimeExhaustedError(Exception):
    """
    The signal that a rollout must stop and drain its writer.

    The async writer raises it when the job time left is too short for a safe next step
    or enqueue. It also raises it when a shutdown was requested while the writer waited
    on the async IO queue. The accepted-step loop catches it.

    Args:
        msg: The message of the exception. The default names the IO time budget and the
            shutdown.
        sim_step: The simulation step at which the writer raised it. ``None`` when
            unknown.
        reason: Why the rollout must stop: ``"slurm"`` for the job time, ``"signal"``
            for a shutdown request.
    """

    def __init__(
        self,
        msg: str = "Rollout I/O time budget or shutdown during async queue wait",
        *,
        sim_step: int | None = None,
        reason: str = "slurm",
    ) -> None:
        super().__init__(msg)
        self.sim_step: int | None = sim_step
        self.reason: str = reason


class RolloutAbortedError(RuntimeError):
    """
    The error for a rollout that ended on a non-success stop reason.

    An example of such a reason is ``solver_stopped``.
    ``RolloutStatistics.require_successful_stop`` raises it, and the simulate app catches it.

    Args:
        msg: The message of the exception.
        stop_reason: The stop reason that the rollout ended on.
        accepted_steps: The accepted steps taken before the stop. ``None`` when unknown.
        total_rejects: The rejected trials before the stop. ``None`` when unknown.
    """

    def __init__(
        self,
        msg: str,
        *,
        stop_reason: str,
        accepted_steps: int | None = None,
        total_rejects: int | None = None,
    ) -> None:
        super().__init__(msg)
        self.stop_reason = stop_reason
        self.accepted_steps = accepted_steps
        self.total_rejects = total_rejects
