# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stage solve of a stage scheme: a Newton-Krylov solve of the equations of a tableau.

A stage ``i`` of a tableau with the matrix ``A`` and the positions ``c`` holds the
populations ``F_i`` with::

    F_i = S(c_i dt) X0 + dt sum_j a_ij S((c_i - c_j) dt) N(F_j)

``X0`` is the state at the start of the step, ``S(d)`` is the shift of the transport by
``d`` and ``N(F) = -(F - eq(F)) / tau`` is the collision rate. The stages couple through the
shift, so the equation is one nonlinear system for all of them.

The solve is a Newton iteration. Each linear system is solved by GMRES
(:func:`~neurde.utils.krylov.gmres`) and never built: a product with the Jacobian is a
difference of two residuals. The Jacobian is therefore the one of the residual, for any
reconstruction of the transport. The preconditioner is the inverse of the collision part of
the Jacobian in each cell, which is a small dense matrix.

A trial whose plain system has no root in the states that the gas can take can be solved in a
second form (:meth:`StageSolve.limit_stages`). It writes every stage but the last as one flux
that the realizability limiter limits, as the last stage is written in
:mod:`neurde.solver.finite_volume.timescheme.flux_form`. The residual of that form is not smooth where
the limiter acts.

The file is separate from the scheme because it is the one part that has a convergence
state, and a test of the solve needs no step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.timescheme.flux_form import limited_stage
from neurde.utils.krylov import gmres

if TYPE_CHECKING:
    from neurde.config.finite_volume_policy_models import StageSchemeConfig
    from neurde.solver.finite_volume.timescheme.operators import (
        Relaxation,
        StageOperators,
    )
    from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter
    from neurde.utils.ode import ButcherTableau

Tensor = torch.Tensor

FORCING_TERM = 0.1
"""
The relative residual that a GMRES solve reaches in each Newton iteration.

A Newton iteration needs a loose solve of its linear system until it is close to the
root. This is the standard inexact-Newton choice of a tenth.
"""

JACOBIAN_STEP = 1e-6
"""The step of the central difference that builds the Jacobian of the equilibrium."""

LINEAR_RESTART = 50
"""The Krylov vectors in one GMRES cycle."""

LINEAR_CYCLES = 4
"""The GMRES cycles of one linear solve."""

STALL_WINDOW = 5
"""The Newton iterations over which a residual that does not fall counts as a stall."""

STALL_FACTOR = 0.9
"""A residual above this fraction of its value ``STALL_WINDOW - 1`` iterations ago has stalled."""

STALL_RESIDUAL = 1e-6
"""
A stall only ends the iteration below this residual.

Above it the iteration goes on.
"""

DAMPING_FLOOR = 1e-3
"""The smallest fraction of a Newton update that the line search takes."""

RESIDUAL_GROWTH = 10.0
"""The most that one Newton update may raise the residual."""

CRAWL_FRACTION = 0.05
"""A Newton update that the line search shortens below this fraction crawls."""

CRAWL_ITERATIONS = 3
"""
The Newton updates in a row that crawl before the solve gives up.

The root of the stage equations can lie outside the states that the nodes represent, as
it does beside a cell that is close to a vacuum. The line search then keeps the iterate
representable and gains a few per cent of the update, and the residual falls by a hair
each iteration. Three crawls in a row show that the iteration does not reach the root.
"""


@dataclass(frozen=True)
class StageSolution:
    """
    The result of a stage solve.

    Args:
        stages: The populations of each stage, stacked.
        residual: The largest residual of the stage equations, at the last iterate.
        iterations: The Newton iterations that the solve took.
        products: The Jacobian products of all the linear solves.
        stalled: Whether the iteration stopped because the residual no longer fell.
        blocked: Whether the iteration stopped because the representable states end before
            the root, so that the line search crawled.
    """

    stages: list[Tensor]
    residual: float
    iterations: int
    products: int
    stalled: bool
    blocked: bool = False


class StageSolve:
    """
    The solve of the stage equations of one step.

    Args:
        operators: The operators of the step.
        tableau: The tableau.
        config: The tolerances of the solve.
        start: The stacked populations at the start of the step.
        relaxation: The relaxation times of the start state, and the extra rate of the heat
            flux (``StageOperators.relaxation``). The first guess and the preconditioner take
            them. The rate of a stage takes the times of the stage
            (``StageOperators.stage_relaxation``).
        dt: The step, in the solver's time.
        moments: The moment matrix of the cells (``StageOperators.moment_matrix``).
    """

    def __init__(
        self,
        operators: StageOperators,
        tableau: ButcherTableau,
        config: StageSchemeConfig,
        start: Tensor,
        relaxation: Relaxation,
        dt: float,
        moments: Tensor,
    ) -> None:
        self.ops = operators
        self.tableau = tableau
        self.config = config
        self.start = start
        self.tau = relaxation.times
        self.heat_rate = relaxation.heat_rate
        self.dt = dt
        self.moments = moments
        self.eye = torch.eye(start.shape[1]).to(start)
        self.limiter: RealizabilityLimiter | None = None
        """The limiter of the stages but the last, once :meth:`limit_stages` set it."""
        self.entering = [
            operators.shift(start, c * dt, operators.production) for c in tableau.c
        ]
        """
        The start state moved to each stage, through the read of the transport with its
        limiter.

        A stage is not a state of the gas, and the equilibrium of a stage that holds a
        negative mass has no value. The move of the start state forward by a part of the
        step is a step of the transport, and the realizability limiter keeps it
        positive. An unlimited K3 parabola undershoots by more than the mass of a dilute
        cell at a density jump of two orders of magnitude, and the solve then returns
        NaN.
        """

    def limit_stages(self) -> None:
        """
        Write every stage but the last as one limited flux.

        The residual of a stage is then the stage less its limited form
        (:func:`~neurde.solver.finite_volume.timescheme.flux_form.limited_stage`). The form has a root
        where the plain system has none in the states that the gas can take, and it
        conserves. The residual is not smooth where the limiter acts, so the Newton
        iteration may not converge on it. The method begins the limiter on the start state.

        Raises:
            ValueError: If the physics has no realizability limiter.
        """
        limiter = self.ops.production.limiter
        if limiter is None:
            raise ValueError(
                "the physics has no realizability limiter to limit a stage"
            )
        limiter.begin(
            self.ops.hold(self.start),
            edges=self.ops.edges(self.ops.read, self.dt),
        )
        self.limiter = limiter

    def rate(self, populations: Tensor) -> Tensor:
        """
        Give the collision rate of populations, with its conserved moments removed.

        Args:
            populations: The populations, stacked.

        Returns:
            ``N(F)`` with no density, momentum or energy.
        """
        ops = self.ops
        observables = ops.observables_of(populations)
        return ops.project(
            self.moments,
            self.relax(
                populations - ops.equilibrium(populations),
                observables["velocity"],
                ops.stage_relaxation(populations, observables),
            ),
        )

    def relax(self, deviation: Tensor, fluid: Tensor, relaxation: Relaxation) -> Tensor:
        """
        Give the rate at which a deviation from equilibrium relaxes.

        The heat-flux part of the deviation relaxes at ``tau_2`` and the rest at ``tau_1``.
        The rate is linear in the deviation for given times and a given *fluid*.

        Args:
            deviation: The populations less their equilibrium, stacked.
            fluid: The mean velocity of the stage that the deviation belongs to.
            relaxation: The times of the stage that the deviation belongs to.

        Returns:
            The rate ``-deviation / tau_1`` less the extra rate of the heat flux times its
            part of the deviation.
        """
        rate = -deviation / relaxation.times
        if relaxation.heat_rate is not None:
            rate = rate - relaxation.heat_rate * self.ops.heat_part(deviation, fluid)
        return rate

    def residual(self, stages: list[Tensor]) -> list[Tensor]:
        """
        Give the residual of the stage equations.

        Args:
            stages: The populations of each stage.

        Returns:
            The residual of each stage.
        """
        a, c, dt = self.tableau.A, self.tableau.c, self.dt
        rates = [self.rate(stage) for stage in stages]
        out = []
        for i, stage in enumerate(stages):
            if self.limiter is not None and i < len(stages) - 1:
                out.append(
                    stage - limited_stage(self.ops, self, rates, i, self.limiter)
                )
                continue
            acc = stage - self.entering[i]
            for j, rate in enumerate(rates):
                if a[i][j] != 0.0:
                    acc = acc - dt * a[i][j] * self.ops.shift(rate, (c[i] - c[j]) * dt)
            out.append(acc)
        return out

    @staticmethod
    def size(residuals: list[Tensor]) -> float:
        """
        Give the largest entry of the residuals of the stages.

        Args:
            residuals: The residual of each stage.

        Returns:
            The largest absolute entry.
        """
        return max(float(r.abs().max()) for r in residuals)

    def equilibrium_jacobian(self, populations: Tensor) -> Tensor:
        """
        Give the Jacobian of the equilibrium in each cell.

        Args:
            populations: The populations, stacked.

        Returns:
            A tensor of shape ``(*cells, n, n)``.
        """
        ops = self.ops
        n = populations.shape[1]
        jacobian = torch.empty(n, n, *populations.shape[2:]).to(populations)
        for node in range(n):
            plus = populations.clone()
            plus[:, node] += JACOBIAN_STEP
            minus = populations.clone()
            minus[:, node] -= JACOBIAN_STEP
            jacobian[:, node] = (
                (ops.equilibrium(plus) - ops.equilibrium(minus)) / (2 * JACOBIAN_STEP)
            )[0]
        return jacobian.movedim((0, 1), (-2, -1))

    @staticmethod
    def apply(matrix: Tensor, vector: Tensor) -> Tensor:
        """
        Multiply the populations of each cell by a matrix of that cell.

        Args:
            matrix: A tensor of shape ``(*cells, n, n)``.
            vector: The populations, stacked.

        Returns:
            The product, stacked.
        """
        column = vector.movedim(1, -1)[..., None]
        return torch.matmul(matrix, column)[..., 0].movedim(-1, 1)

    def representable(self, populations: Tensor) -> bool:
        """
        Tell whether the nodes can hold the equilibrium of the populations.

        The populations are representable when their density and temperature are finite
        and positive, and the equilibrium of their observables has the conserved moments of the
        populations. A stage that fails the second test gains or loses energy in the
        step, because the projection of the collision rate cannot restore it.

        Args:
            populations: The populations, stacked.

        Returns:
            Whether the state is representable.
        """
        observables = self.ops.observables_of(populations)
        density = observables[self.ops.kinetics.populations.mass_observable]
        temperature = observables["temperature"]
        if not bool(torch.isfinite(density).all()):
            return False
        if not (float(density.min()) > 0.0 and float(temperature.min()) > 0.0):
            return False
        gap = (self.ops.equilibrium(populations) - populations).movedim(1, -1)[
            ..., None
        ]
        moments = torch.matmul(self.moments, gap)[..., 0]
        return float(moments.abs().max()) < self.config.moment_tol

    def solve(self) -> StageSolution:
        """
        Solve the stage equations by Newton's method.

        The first guess relaxes each stage in its cell alone. The iteration ends when the
        residual is under ``newton_tol``, when it stalls under ``STALL_RESIDUAL``, when it is
        not finite, when the line search crawls or after ``max_newton`` iterations.

        Returns:
            The solution. Its ``residual`` is the largest one of the stages that it holds.
        """
        tableau, dt, tau = self.tableau, self.dt, self.tau
        a, ns = tableau.A, tableau.stages
        shape = self.start.shape
        stages = []
        for i in range(ns):
            weight = dt * a[i][i] / tau
            stages.append(
                (self.entering[i] + weight * self.ops.equilibrium(self.entering[i]))
                / (1 + weight)
            )
        history: list[float] = []
        products = 0
        stalled = False
        blocked = False
        crawls = 0
        residuals = self.residual(stages)
        for iteration in range(self.config.max_newton + 1):
            size = self.size(residuals)
            history.append(size)
            if not math.isfinite(size) or size < self.config.newton_tol:
                break
            if (
                len(history) >= STALL_WINDOW
                and size < STALL_RESIDUAL
                and size >= STALL_FACTOR * history[-STALL_WINDOW + 1]
            ):
                stalled = True
                break
            if iteration == self.config.max_newton:
                break
            update, used = self.newton_update(stages, residuals, shape)
            products += used
            stages, residuals, fraction = self.line_search(stages, update, size)
            crawls = crawls + 1 if fraction < CRAWL_FRACTION else 0
            if crawls == CRAWL_ITERATIONS:
                blocked = True
                history.append(self.size(residuals))
                break
        return StageSolution(
            stages, history[-1], len(history) - 1, products, stalled, blocked
        )

    def newton_update(
        self, stages: list[Tensor], residuals: list[Tensor], shape: torch.Size
    ) -> tuple[Tensor, int]:
        """
        Solve the linear system of one Newton iteration.

        A product with the Jacobian is the difference of the residual at the iterate and at
        the iterate moved by a small step along the vector, divided by the step. The step is
        ``sqrt(eps)`` of the precision, scaled to the size of the iterate. The residual
        reads the transport's own reconstruction and the heat flux about the stage velocity,
        so the product is their derivative, whatever they are. A transport that is not
        smooth, as ``mp5`` is where its limiter switches, gives the one-sided derivative.

        Args:
            stages: The current iterate.
            residuals: The residual of the iterate.
            shape: The shape of the populations of one stage.

        Returns:
            The update of every stage, stacked along a new first axis, and the number of
            Jacobian products that the solve took.
        """
        tableau, dt, tau = self.tableau, self.dt, self.tau
        a, ns = tableau.A, tableau.stages
        jacobians = [self.equilibrium_jacobian(stage) for stage in stages]
        inverses = []
        for i in range(ns):
            weight = (dt * a[i][i] / tau).movedim(1, -1)[0]
            inverses.append(
                torch.linalg.inv(
                    (1 + weight)[..., :, None] * self.eye
                    - weight[..., :, None] * jacobians[i]
                )
            )

        def precondition(vector: Tensor) -> Tensor:
            return torch.stack([self.apply(inverses[i], vector[i]) for i in range(ns)])

        scale = max(1.0, max(float(stage.abs().max()) for stage in stages))
        root_eps = math.sqrt(self.ops.numeric.eps)

        def product(vector: Tensor) -> Tensor:
            size = float(vector.abs().max())
            if size == 0.0:
                return torch.zeros_like(vector)
            step = root_eps * scale / size
            moved = self.residual([stages[i] + step * vector[i] for i in range(ns)])
            return torch.stack([(moved[i] - residuals[i]) / step for i in range(ns)])

        solved = gmres(
            product,
            -torch.stack(residuals),
            preconditioner=precondition,
            rtol=FORCING_TERM,
            restart=LINEAR_RESTART,
            max_restarts=LINEAR_CYCLES,
        )
        return solved.solution.reshape(ns, *shape), solved.products

    def line_search(
        self, stages: list[Tensor], update: Tensor, size: float
    ) -> tuple[list[Tensor], list[Tensor], float]:
        """
        Take the Newton update, shortened until the iterate is representable.

        The update is halved while the trial iterate is not representable or its residual
        rises by more than ``RESIDUAL_GROWTH``. It is taken at ``DAMPING_FLOOR`` of its length
        at the least.

        Args:
            stages: The current iterate.
            update: The Newton update, one entry for each stage.
            size: The largest residual of the current iterate.

        Returns:
            The new iterate, its residual and the fraction of the update that it took.
        """
        ns = self.tableau.stages
        fraction = 1.0
        while True:
            trial = [stages[i] + fraction * update[i] for i in range(ns)]
            if all(self.representable(stage) for stage in trial):
                residuals = self.residual(trial)
                trial_size = self.size(residuals)
                if math.isfinite(trial_size) and trial_size < RESIDUAL_GROWTH * size:
                    return trial, residuals, fraction
            fraction *= 0.5
            if fraction < DAMPING_FLOOR:
                return trial, self.residual(trial), fraction
