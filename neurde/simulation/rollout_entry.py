# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What happens around one rollout, for one solver family.

The accepted-step loop is shared, and ``BaseSolver.forward`` runs it. What is around the loop is the entry of the solver. The
kinetic families run one (:class:`~neurde.solver.base.rollout.KineticRollout`). A
finite-volume run bounds it by an end time and a reserved time axis. A learned surrogate
has its own.

An entry is a plain object that takes the solver it drives. So a new solver family
can bring its own without subclassing anything. It is a context manager around the loop.
The loop belongs to ``BaseSolver``, which the families extend, so an entry reaches it
through the solver that it drives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from neurde.fields import Fields
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.simulation.rollout_state import RolloutState
    from neurde.solver.base import BaseSolver


class RolloutEntry(Protocol):
    """One solver family's rollout orchestration."""

    def session(
        self, solver: BaseSolver, fields: Fields, control: RolloutControl
    ) -> AbstractContextManager[tuple[RolloutState, Fields]]:
        """
        Open the rollout, for the caller to run its loop inside.

        Entering the block sets the rollout up. It prepares the solver's units, the
        seeded carrier, the recorder and the output. It sets the limits and cadence of
        the loop on the session. Leaving the block without an error merges the output
        and reports. It also checkpoints an interrupted run. Leaving it with an error
        aborts the recording and re-raises. A rollout that records its forecast in
        memory has installed it on the carrier.

        Args:
            solver: The solver that owns the run.
            fields: The carrier to start from.
            control: What the invocation is asked to do.

        Returns:
            A context manager. It yields the open session and the seeded carrier that
            the loop runs on.
        """
        ...


__all__ = ["RolloutEntry"]
