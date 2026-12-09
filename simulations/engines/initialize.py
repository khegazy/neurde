# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the initial state of the ``engines`` cases.

The loader imports this file for the group ``engines``, whose one case is ``scramjet``.
It is a separate file because every group registers its own initializers in
``simulations/<group>/initialize.py``.
"""

from __future__ import annotations

from neurde.api.core import Fields
from neurde.api.initialization import (
    InitializeContext,
    ambient_observables,
    initializer,
    paint_observables,
)
from neurde.api.solvers import KineticSolver


@initializer("scramjet")
def init_scramjet(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a uniform freestream with zero velocity inside the mesh solids.

    The velocity is the freestream speed along each axis that has an inlet face. Cells
    of the link-wall mask start at rest. Density and temperature are the reference
    values of the physics.

    Args:
        solver: The solver of the run. Its obstacles give the link-wall mask.
        ctx: The initialize context of the case. Its boundary conditions name the inlet
            axes.

    Returns:
        The painted observables of the initial state.
    """
    return paint_observables(
        solver,
        ctx,
        ambient_observables(
            solver,
            ctx,
            streaming_axes=ctx.boundary_conditions.inlet_axes(),
            solid=solver.obstacles.case.link_wall_mask,
        ),
    )


# The freestream closure and its min-transverse Re length (``freestream_length``
# in ``scramjet.yaml``) run when the context is built.
