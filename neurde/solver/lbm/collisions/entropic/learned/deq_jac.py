# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the Hutchinson probe of the Jacobian of a DEQ collision, and declare its report.

A model that solves a fixed point ``y = f(y)`` leaves a *probe* of the map ``f`` at the
solution, beside its scale. The probe is a function. When called, it returns one
Hutchinson draw of ``||J||_F^2 / d``. Here ``J = df/dy`` at ``y⋆``, and ``d`` is the number
of cells. The probe does nothing until then. The file attaches the probe to the
``deq_info`` report of the model.

The four DEQ realizations and the collision metric share the file, so it stays out of any
one realization. The four declare the report and the pre-collision H through
:func:`deq_variables`. The ``jac_reg`` term calls the probe on the steps that its cadence selects. So a
forward pass that the term does not score pays for no Jacobian.

The draw is ``||J v||^2 / d`` with ``v ~ N(0, I)``. Its expectation is ``||J||_F^2 / d``
([@Hutchinson1990]). The product ``J v`` is the forward-mode product
(:func:`torch.func.jvp`). It is exact, with no step size. A backward pass through it is an
ordinary one. So the penalty reaches the weights without a second backward pass through
the solve.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from neurde.fields.variables.spec import VariableSpec, mesoscopic

type JacobianProbe = Callable[[], Tensor]

JACOBIAN_KEY = "jacobian"
"""The key of the probe in the ``deq_info`` report that a DEQ model writes."""


def attach_jacobian_probe(
    info: dict[str, Any] | None,
    held_map: Callable[[], Callable[[Tensor], Tensor]],
    solution: Tensor,
) -> dict[str, Any]:
    """
    Add a Jacobian probe of the map at *solution* to the report of the solver.

    The method adds to *info* in place, because the backward pass adds to it too. When the
    solve left no report, the method makes one.

    The map has the physics hints held at the solution. The implicit gradient treats the
    hints as constants. So the Jacobian that it uses, and the one worth penalising, is
    that of the network alone. The map is the network ``f``. It is not the damped step
    ``(1 - λ) y + λ f(y)`` that the solver iterates. The Jacobian of the damped step
    carries a constant ``(1 - λ)^2`` and a trace term. Both say nothing about ``f``.

    Args:
        info: The report of the fixed-point solver, or ``None`` when the solve left none.
        held_map: A function that returns the map whose Jacobian is penalised. The probe
            calls it when the probe is called, not before.
        solution: The solution ``y⋆`` of the fixed point. The probe detaches it.

    Returns:
        The report, with the probe under :data:`JACOBIAN_KEY`.
    """
    z = solution.detach()

    def probe() -> Tensor:
        jv = torch.func.jvp(held_map(), (z,), (torch.randn_like(z),))[1]
        return jv.square().mean()

    report: dict[str, Any] = {} if info is None else info
    report[JACOBIAN_KEY] = probe
    return report


def deq_variables(owner: str) -> tuple[VariableSpec, ...]:
    """
    Return the pre-collision H and the fixed-point report that a DEQ realization writes.

    Solving for the scale produces them. So they belong to the realizations that solve,
    and not to the solver whose step they describe. The run records neither.

    Args:
        owner: The name of the class that declares them.

    Returns:
        The specs of ``h_pre`` and ``deq_info``.
    """
    return (mesoscopic("h_pre", owner=owner), mesoscopic("deq_info", owner=owner))
