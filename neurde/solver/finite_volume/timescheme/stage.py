# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stage time scheme of a finite-volume step.

The scheme applies a Runge-Kutta tableau to the collision along the characteristic.

The trapezoid scheme collides at the half step and then moves the result once. Its step
matrix has an eigenvalue above 1 for the non-equilibrium modes that the shift rotates, and
the eigenvalue grows with the CFL number. The stage scheme avoids it. It solves for the
stages of a fully implicit tableau, each stage shifting the populations by a part of the step
and relaxing them (:mod:`neurde.solver.finite_volume.timescheme.solve`). The last stage is written as
one flux, which the realizability limiter of the physics limits once per axis
(:mod:`neurde.solver.finite_volume.timescheme.flux_form`).

The scheme does all its work in the second hook. The first hook only stashes the frame of the
cells, which the observables finalize needs. A trial that the stage solve cannot finish, or whose
stages the nodes cannot represent, asks the time-stepping policy to refuse it
(:meth:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping.refuse_trial`). The CFL number
then halves as it does for any refusal.

The class is a separate file because it is one scheme among the ones that the protocol in
:mod:`neurde.solver.finite_volume.timescheme.base` admits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.timescheme.flux_form import limited_step
from neurde.solver.finite_volume.timescheme.operators import StageOperators
from neurde.solver.finite_volume.timescheme.solve import StageSolution, StageSolve
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)
from neurde.utils.ode import resolve_tableau

if TYPE_CHECKING:
    from neurde.config.finite_volume_policy_models import StageSchemeConfig
    from neurde.fields import Fields
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver

Tensor = torch.Tensor


class StageScheme:
    """
    The stage scheme of a tableau.

    Args:
        config: The tableau and the tolerances of the stage solve.
        solver: The solver that runs the steps. Its transport must be semi-Lagrangian.

    Raises:
        ValueError: If the tableau is explicit or unknown, or the run is one that the scheme
            does not support: another transport, walls, forcing, or a physics that is not a gas
            with its energy.
    """

    def __init__(self, config: StageSchemeConfig, solver: FiniteVolumeSolver) -> None:
        self.config = config
        self.tableau = resolve_tableau(config.tableau)
        if self.tableau.explicit:
            raise ValueError(
                f"a stage scheme solves for its stages: the tableau {config.tableau!r} is "
                "explicit, so name an implicit one such as lobatto_iiic_2 or radau_iia_2"
            )
        transport = solver.transport
        if not isinstance(transport, SemiLagrangianTransport):
            raise ValueError(
                "a stage scheme moves the populations by the shifts of the semi-Lagrangian "
                "transport: set solver.transport.type to semi_lagrangian"
            )
        if transport.walls is not None:
            raise ValueError("a stage scheme has no walls: the shifts cross a wall")
        if solver.forcing_term is not None:
            raise ValueError(
                "a stage scheme has no forcing: it integrates the collision alone"
            )
        if not solver.kinetics.populations.has_gas_energy:
            raise ValueError(
                "a stage scheme is made for a gas with its energy: its conserved moments "
                "are the density, the momentum and the energy"
            )
        self.read = transport.flux_read

    def collide(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """
        Stash the frame of the cells.

        The scheme collides in :meth:`advect`, together with the shifts. This hook refuses a
        step that carries something the scheme does not integrate.

        Args:
            solver: The solver that runs the step.
            fields: The carrier at the start of the step.

        Returns:
            The same carrier.

        Raises:
            ValueError: If a source is staged or a refined patch is attached.
        """
        scratch = solver.work.require_scratch()
        if solver.refinement is not None:
            raise ValueError("a stage scheme has no refined patches")
        if (
            scratch.grid_sf is not None
            or scratch.grid_sg is not None
            or scratch.grid_zeroth
        ):
            raise ValueError("a stage scheme has no sources: the physics staged one")
        scratch.old_velocity = fields.observables["velocity"].clone()
        scratch.old_temperature = fields.observables["temperature"].clone()
        return fields

    def advect(self, solver: FiniteVolumeSolver, fields: Fields) -> Fields:
        """
        Solve for the stages, and stage the populations of ``t^{n+1}``.

        The populations are in the frame that each cell held at the start of the step. A
        trial that cannot finish stages the populations it started from and asks the policy
        to refuse it.

        Args:
            solver: The solver that runs the step.
            fields: The carrier at the start of the step.

        Returns:
            The same carrier.
        """
        scratch = solver.work.require_scratch()
        added, scratch.grid_added_time = scratch.grid_added_time, None
        dt = solver.step_policy.trial_dt
        operators = StageOperators(solver, self.read, fields)
        start = operators.join(
            {label: fields.dists[label] for label in operators.labels}
        )
        solve = StageSolve(
            operators,
            self.tableau,
            self.config,
            start,
            operators.relaxation(solver.work.require_dt(), added),
            dt,
            operators.moment_matrix(),
        )
        solution = solve.solve()
        failure = self.failure(solve, solution)
        limiter = self.read.limiter
        if failure is not None and limiter is not None and self.config.limit_stages:
            solve.limit_stages()
            solution = solve.solve()
            failure = self.failure(solve, solution)
        if failure is not None:
            solver.step_policy.refuse_trial(failure)
            if limiter is not None:
                limiter.blended.begin()
            result = start
        elif limiter is not None:
            result = limited_step(operators, solve, self.tableau, solution, limiter, dt)
        else:
            result = self.unlimited_step(operators, solve, solution, dt)
        scratch.advected = {
            label: population.clone()
            for label, population in operators.split(result).items()
        }
        return fields

    def failure(self, solve: StageSolve, solution: StageSolution) -> str | None:
        """
        Say why a trial cannot use the stages of a solve.

        Args:
            solve: The solve that gave *solution*.
            solution: The stages of the trial.

        Returns:
            The reason that the trial is refused, or ``None`` if the stages hold.
        """
        if not solution.residual < self.config.accept_tol:
            return (
                "the representable states end before the root of the stage solve"
                if solution.blocked
                else f"the stage solve ended at a residual of {solution.residual:.2e}"
            )
        if not all(solve.representable(stage) for stage in solution.stages):
            return "a stage is outside the states that the nodes represent"
        return None

    def unlimited_step(
        self,
        operators: StageOperators,
        solve: StageSolve,
        solution: StageSolution,
        dt: float,
    ) -> Tensor:
        """
        Give the populations at the end of the step when the physics has no limiter.

        Args:
            operators: The operators of the step.
            solve: The solve that holds the start state.
            solution: The stages of the step.
            dt: The step, in the solver's time.

        Returns:
            The populations at ``t^{n+1}``, stacked.
        """
        tableau = self.tableau
        if tableau.stiffly_accurate:
            return solution.stages[-1]
        total = operators.shift(solve.start, dt)
        for weight, position, stage in zip(
            tableau.b, tableau.c, solution.stages, strict=True
        ):
            total = total + dt * weight * operators.shift(
                solve.rate(stage), (1 - position) * dt
            )
        return total
