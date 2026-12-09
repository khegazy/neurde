# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The isentropic vortex, painted for a finite-volume solver.

The state is the exact solution at ``t = 0``
(:func:`~neurde.reference.vortex.isentropic_vortex`), sampled at the cell centres.

It is separate because `simulations/isentropic_vortex/initialize.py` and projects import
it, and `neurde.public` lists `paint_vortex`. It follows the one-file-per-initializer
layout of `riemann.py` and `shear_layer.py`. The exact solution stays in
`neurde.reference.vortex`, and this file only paints it.
"""

from __future__ import annotations

import torch

from neurde.config.components.vortex import IsentropicVortexIC
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.initialization.primitives import paint_observables
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.reference.vortex import isentropic_vortex
from neurde.solver.base import KineticSolver
from neurde.solver.finite_volume.solver import FiniteVolumeSolver


def paint_vortex(
    solver: KineticSolver, ctx: InitializeContext, ic: IsentropicVortexIC
) -> Fields:
    """
    Paint the vortex of an initial-conditions block on the grid of a solver.

    Args:
        solver: A `FiniteVolumeSolver`.
        ctx: The initialize context of the case.
        ic: The isentropic vortex.

    Returns:
        The fields of the initial state.

    Raises:
        TypeError: If *solver* is not a `FiniteVolumeSolver`.
    """
    if not isinstance(solver, FiniteVolumeSolver):
        raise TypeError(f"no isentropic vortex for {type(solver).__name__}")
    gamma = float(
        solver.context.physics_parameters_as(
            CompressibleFluidsPhysicsParameters, reader="an isentropic vortex"
        ).specific_heat_ratio
    )
    dimension = solver.context.grid.physical_dimension
    lengths = solver.context.grid.lengths[:dimension]

    def observables(*coordinates: torch.Tensor) -> dict[str, torch.Tensor]:
        state = isentropic_vortex(
            ic,
            gamma=gamma,
            coordinates=coordinates,
            lo=[0.0] * len(lengths),
            length=list(lengths),
            t=0.0,
        )
        return {
            "density": state["density"],
            "velocity": state["velocity"][..., :dimension],
            "pressure": state["pressure"],
        }

    return paint_observables(solver, ctx, observables)


__all__ = ["paint_vortex"]
