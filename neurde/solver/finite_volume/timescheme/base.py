# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``TimeScheme`` protocol of a finite-volume step: pairing collision with transport.

A finite-volume step integrates a collision and a transport over one time step. The collision relaxes
each cell toward its equilibrium. The transport
(:class:`~neurde.solver.finite_volume.transport.base.Transport`) moves the populations between cells.
The time scheme is the rule that pairs them. The trapezoid scheme collides at the half step
and then moves the result once
(:class:`~neurde.solver.finite_volume.timescheme.trapezoid.TrapezoidScheme`). A scheme that integrates
the collision along the characteristic with a Runge-Kutta tableau pairs them in another way.

The two hooks are the contract of :class:`~neurde.solver.base.kinetic_solver.KineticSolver`,
whose ``collide`` and ``advect`` every kinetic family implements. The base class calls them in
order and puts the unit bracket and the profiling ranges around them. The scheme implements
both for the finite-volume solver. The step after them reads what they stage on the work of the solver:
the advected populations and the frame that the cells held when the step started
(:class:`~neurde.solver.finite_volume.step.step_scratch.StepScratch`). A scheme that has no work for the
first hook does all of its work in the second. The split is the trapezoid's. A scheme that
solves the collision and the shifts together has no use for it.

The protocol is a separate file because the solver and every scheme import it. Neither can own
it. The solver builds the scheme once and keeps it as a member.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


class TimeScheme(Protocol):
    """
    The part of a finite-volume step that pairs the collision with the transport.

    A scheme holds no reference to the solver. The solver passes itself to each call, and the
    scheme reads the members that it needs: the work, the kinetics, the collision and the
    transport.
    """

    def collide(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """
        Run the first hook of the step, at the start of the trial.

        The hook stashes the frame that the cells hold at ``t^n`` on the work of the solver.
        It stages whatever the second hook reads.

        Args:
            solver: The solver that runs the step.
            fields: The carrier at the start of the step.

        Returns:
            The same carrier.
        """
        ...

    def advect(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """
        Run the second hook of the step, which moves the populations.

        The hook stages the advected populations on the work of the solver, in the frame that
        :meth:`collide` stashed. The observables finalize puts them in the frame that the cells end
        in.

        Args:
            solver: The solver that runs the step.
            fields: The carrier of the step.

        Returns:
            The same carrier.
        """
        ...
