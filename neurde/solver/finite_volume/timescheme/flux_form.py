# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A stage of a stage scheme as one flux, limited once.

The stages of a stage scheme are shifts of different parts of the step, some of them signed.
The realizability limiter of the transport is made for one flux from a state that is positive.
It cannot limit a sum of signed shifted terms one by one, and a limit of each term would break
the conservation, because the limited faces would no longer be shared.

A stage is therefore written as ``X_i = X0 - dt div Phi``. The flux ``Phi`` is the shifted flux
of the start state plus the shifted fluxes of the collision rates, weighted by the tableau.
The limiter sees ``Phi`` once per axis, and the populations change by the difference between
the limited and the unlimited divergence. The difference is a divergence of fluxes that two
cells share, so it conserves, and it is zero wherever the limiter does not act. The production
step sweeps the axes one after the other, and so does this form. The correction of an axis
goes on as one more term to the axes after it, as the limited state does in the production
step.

The last stage is the end of the step, and :func:`limited_step` gives it. The other stages
use the same form in :func:`limited_stage`, for a trial whose plain stage system has no root
in the states that the gas can take. The rate has no density, momentum or energy in any cell,
so a stage that holds it as a flux conserves too.

The file is separate from the scheme because it is the one part that calls the limiter, and
the scheme has no limiter when the physics has none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    face_pair_divergence,
)

if TYPE_CHECKING:
    from neurde.solver.finite_volume.timescheme.operators import StageOperators
    from neurde.solver.finite_volume.timescheme.solve import StageSolution, StageSolve
    from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter
    from neurde.utils.ode import ButcherTableau

Tensor = torch.Tensor

LOCAL_SHIFT = 1e-14
"""A shift under this fraction of the step is no shift: the term stays in its cell."""


def limited_sum(
    operators: StageOperators,
    start: Tensor,
    terms: list[tuple[float, Tensor, float]],
    local: Tensor,
    base: Tensor | None,
    limiter: RealizabilityLimiter,
    dt: float,
) -> Tensor:
    """
    Give a sum of shifted terms with the flux of each axis limited.

    A term is a weight, a stacked tensor and a shift. The function sweeps every term by its
    shift along one axis, adds the shifted fluxes into one composite flux, and passes that to
    the limiter against the state before the axis. The limiter must have begun the step.

    Args:
        operators: The operators of the step.
        start: The stacked populations at the start of the step. The limiter reads its state
            from them.
        terms: The shifted terms ``(weight, tensor, shift)``. The first is the start state.
        local: The terms that do not move, added as they are.
        base: A tensor that is added as it is, or ``None``.
        limiter: The realizability limiter of the physics, with its step begun.
        dt: The step, in the solver's time.

    Returns:
        The sum, stacked.
    """
    if not terms:
        return local if base is None else local + base
    state = start
    correction = torch.zeros_like(start)
    grid = operators.grid
    labels = operators.labels
    moved = [term[1] for term in terms]
    for axis in range(grid.D):
        normal_dim = axis - grid.D
        spacing = grid.spacings[axis]
        weighted: list[tuple[float, dict[str, tuple[Tensor, Tensor]]]] = []
        for k, (weight, _, delta) in enumerate(terms):
            moved[k], fluxes = operators.sweep_axis(moved[k], delta, axis)
            weighted.append((weight * delta / dt, fluxes))
        if axis > 0:
            correction, fluxes = operators.sweep_axis(correction, dt, axis)
            weighted.append((1.0, fluxes))
        composite = {
            label: (
                torch.stack([w * fluxes[label][0] for w, fluxes in weighted]).sum(0),
                torch.stack([w * fluxes[label][1] for w, fluxes in weighted]).sum(0),
            )
            for label in labels
        }
        limited = limiter.limit(
            operators.split(state),
            composite,
            axis=axis,
            normal_dim=normal_dim,
            spacing=spacing,
            dt=dt,
        )
        limited_div = operators.join(
            {
                label: face_pair_divergence(
                    *limited[label], normal_dim=normal_dim, spacing=spacing
                )
                for label in labels
            }
        )
        unlimited_div = operators.join(
            {
                label: face_pair_divergence(
                    *composite[label], normal_dim=normal_dim, spacing=spacing
                )
                for label in labels
            }
        )
        state = state - dt * limited_div
        correction = correction - dt * (limited_div - unlimited_div)
    total = local + correction
    if base is not None:
        total = total + base
    for (weight, _, _), term in zip(terms, moved, strict=True):
        total = total + weight * term
    return total


def limited_step(
    operators: StageOperators,
    solve: StageSolve,
    tableau: ButcherTableau,
    solution: StageSolution,
    limiter: RealizabilityLimiter,
    dt: float,
) -> Tensor:
    """
    Give the populations at the end of the step, with the flux of each axis limited.

    The limiter acts on the composite flux of the step. After the call the limiter holds the
    cells that it changed, and the observables finalize of the transport reads them.

    Args:
        operators: The operators of the step.
        solve: The solve that holds the start state and the collision rate.
        tableau: The tableau.
        solution: The stages of the step.
        limiter: The realizability limiter of the physics.
        dt: The step, in the solver's time.

    Returns:
        The populations at ``t^{n+1}``, stacked.
    """
    last = tableau.stages - 1
    stiff = tableau.stiffly_accurate
    start = solve.start
    terms: list[tuple[float, Tensor, float]] = [(1.0, start, dt)]
    local = torch.zeros_like(start)
    for j in range(tableau.stages):
        weight = tableau.A[last][j] if stiff else tableau.b[j]
        delta = (
            (tableau.c[last] - tableau.c[j]) * dt if stiff else (1 - tableau.c[j]) * dt
        )
        if weight == 0.0:
            continue
        rate = solve.rate(solution.stages[j])
        if abs(delta) < LOCAL_SHIFT * dt:
            local = local + dt * weight * rate
        else:
            terms.append((dt * weight, rate, delta))

    limiter.begin(operators.hold(start), edges=operators.edges(operators.read, dt))
    return limited_sum(operators, start, terms, local, None, limiter, dt)


def limited_stage(
    operators: StageOperators,
    solve: StageSolve,
    rates: list[Tensor],
    index: int,
    limiter: RealizabilityLimiter,
) -> Tensor:
    """
    Give the populations of one stage, with the flux of each axis limited.

    The stage is the start state moved by ``c_i dt`` plus the rates of its row of the
    tableau, each moved by its own part of the step. For the last stage of a stiffly accurate
    tableau the result is the one of :func:`limited_step`. The limiter must have begun the
    step (:meth:`~neurde.solver.finite_volume.timescheme.solve.StageSolve.limit_stages`), and the call
    leaves in it the cells that it changed. The caller that goes on to
    :func:`limited_step` begins the limiter again.

    Args:
        operators: The operators of the step.
        solve: The solve that holds the tableau, the start state and the step.
        rates: The collision rate of each stage, at the stages of the iterate.
        index: The stage to give.
        limiter: The realizability limiter of the physics, with its step begun.

    Returns:
        The populations of stage *index*, stacked.
    """
    tableau, dt, start = solve.tableau, solve.dt, solve.start
    terms: list[tuple[float, Tensor, float]] = []
    base: Tensor | None = None
    local = torch.zeros_like(start)
    entry = tableau.c[index] * dt
    if abs(entry) < LOCAL_SHIFT * dt:
        base = start
    else:
        terms.append((1.0, start, entry))
    for j, weight in enumerate(tableau.A[index]):
        if weight == 0.0:
            continue
        delta = (tableau.c[index] - tableau.c[j]) * dt
        if abs(delta) < LOCAL_SHIFT * dt:
            local = local + dt * weight * rates[j]
        else:
            terms.append((dt * weight, rates[j], delta))
    return limited_sum(operators, start, terms, local, base, limiter, dt)
