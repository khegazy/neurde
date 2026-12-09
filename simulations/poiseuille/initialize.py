# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the Poiseuille cases: a gas at rest between plates or walls.

The gas has the reference density and the temperature of the lattice. The body force
then drives it. The cases are ``plates`` and ``channel``.

The loader reads the initializers of the ``poiseuille`` cases from this file. Both cases
share one state, so one initializer serves them.
"""

from __future__ import annotations

from neurde.api.core import Fields
from neurde.api.initialization import (
    InitializeContext,
    ambient_observables,
    initializer,
    paint_observables,
)
from neurde.api.physics import lattice_variance
from neurde.api.solvers import KineticSolver


@initializer("plates", "channel")
def init_plates(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a gas at rest at the reference density.

    The temperature is the lattice variance of the physics.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(
        solver,
        ctx,
        ambient_observables(solver, ctx, temperature=lattice_variance(solver.physics)),
    )
