# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The trapezoid time scheme of a finite-volume step: collide at the half step, then move.

The step follows [@Kallikounis2022, Sec. III B 4]. The collision is the trapezoid rule of the
BGK relaxation on the populations of the cell. The transport then moves the collided
populations from ``t^n`` to ``t^{n+1}``. The scheme is the default of the solver, and the
semi-Lagrangian and the finite-volume transports both use it.

The class is a separate file because it is one scheme among the ones that the protocol in
:mod:`neurde.solver.finite_volume.timescheme.base` admits. The solver imports it, and a scheme of
another family does not share its two phases.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.solver.finite_volume.step.step_scratch import StepScratch
from neurde.utils.compile import compiled_method

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


class TrapezoidScheme:
    """
    The trapezoid scheme.

    It holds no state. The solver passes itself to each phase.
    """

    def collide(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """
        Collide the populations of the step.

        The method stashes the old frame, which is the observables that ``fields.dists`` is
        expressed in. It then stages the collided populations
        ([@Kallikounis2022, Eqs. 42-43] without the flux term) and what the transport builds
        from them, which for DUGKS are the bar-plus populations [@Kallikounis2022, Eq. 46].
        It writes ``scratch.collided`` and ``scratch.prepared`` on the work of the solver. The
        ``fields.dists`` remain the tilde populations of the accepted ``t^n``.

        Args:
            solver: The solver that runs the step.
            fields: The carrier at the start of the step.

        Returns:
            The same carrier.
        """
        scratch = solver.work.require_scratch()
        scratch.old_velocity = fields.observables["velocity"].clone()
        scratch.old_temperature = fields.observables["temperature"].clone()

        added, scratch.grid_added_time = scratch.grid_added_time, None
        dt = solver.work.require_dt()
        previous = solver.force_applicator.offset_dt
        offset = (
            None
            if previous is None or previous == float(dt)
            else solver.numeric.tensor(previous)
        )
        scratch.collided, scratch.prepared = compiled_method(solver.staged_collide)(
            fields,
            solver.kinetics.cell_equilibria_for_collide(fields),
            dt,
            scratch.grid_sf,
            scratch.grid_sg,
            scratch.grid_zeroth,
            added,
            offset,
        )
        if solver.observer is not None:
            solver.observer.after_collide(fields, scratch)
        return fields

    def advect(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """
        Advect the populations of the step by the transport.

        The step follows [@Kallikounis2022, Sec. III B 4]. The method consumes the collided
        and bar-plus scratch ([@Kallikounis2022, Eqs. 42-43] without the flux term). It
        stages the advected populations, still in the old frame.
        :meth:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver.finalize_step_observables` finalizes the
        conserved observables.

        Args:
            solver: The solver that runs the step.
            fields: The cell carrier.

        Returns:
            The same carrier.

        Raises:
            KeyError: If the solver's work holds no ``StepScratch``.
        """
        scratch = solver.work.require_scratch()
        if not isinstance(scratch, StepScratch):
            raise KeyError("advect requires StepScratch on the solver's work")
        collided, prepared = scratch.require_collide()
        advected = solver.transport.advect(
            fields, collided, prepared, solver.step_context()
        )
        scratch.clear_collide()
        scratch.advected = advected
        return fields
