# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the double Mach reflection.

The state is a planar shock at 60 degrees to the x axis. It serves the finite-volume case
``default``. A uniform undisturbed gas lies ahead of the shock and a uniform post-shock
gas lies behind it. The shock crosses ``y = 0`` at ``x = 1/6``. A tanh profile two cells
wide joins the two states.

The loader reads the initializers of the ``double_mach_reflection`` cases from this
file. The group has one case, so the state is local to the group.
"""

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import InitializeContext, initializer, paint_observables
from neurde.api.solvers import KineticSolver

# Each state is ``(density, ux, uy, pressure)``.
# The gas ahead of the shock.
_UNDISTURBED = (1.4, 0.0, 0.0, 1.0)
# The gas behind the shock.
_POST_SHOCK = (8.0, 4.125 * math.sqrt(3.0), -4.125, 116.5)
# The angle of the shock to the x axis, in degrees.
_SHOCK_ANGLE_DEG = 60.0
# The x position where the shock crosses ``y = _Y_MIN``.
_BOTTOM_INTERSECTION_X = 1.0 / 6.0
# The width of the tanh transition between the two states, in cells.
_SHOCK_TRANSITION_CELLS = 2.0
_Y_MIN = 0.0


def primitives(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Return the primitives of the double Mach reflection on a grid.

    The post-shock state lies at ``x`` below the shock line
    ``x = 1/6 + y / tan(60 deg)``. The weight between the two states is
    ``(1 + tanh((x_shock - x) / w)) / 2``. The width ``w`` is two cell sizes along x.

    Args:
        x: The cell centres along x, shaped ``(Nx,)``, in the case's length units.
        y: The cell centres along y, shaped ``(Ny,)``, in the case's length units.

    Returns:
        A mapping with ``density`` and ``pressure`` shaped ``(Nx, Ny)`` and ``velocity``
        shaped ``(Nx, Ny, 2)``.
    """
    xx, yy = torch.meshgrid(x, y, indexing="ij")

    rho, ux, uy, p = (torch.full_like(xx, value) for value in _UNDISTURBED)
    rho_s, ux_s, uy_s, p_s = (torch.full_like(xx, value) for value in _POST_SHOCK)

    theta = math.radians(_SHOCK_ANGLE_DEG)
    shock_x = _BOTTOM_INTERSECTION_X + (yy - _Y_MIN) / math.tan(theta)

    dx = float(xx[1, 0] - xx[0, 0]) if xx.shape[0] > 1 else 1.0
    width = max(_SHOCK_TRANSITION_CELLS * abs(dx), 1.0e-30)
    weight = 0.5 * (1.0 + torch.tanh((shock_x - xx) / width))
    rho = weight * rho_s + (1.0 - weight) * rho
    ux = weight * ux_s + (1.0 - weight) * ux
    uy = weight * uy_s + (1.0 - weight) * uy
    p = weight * p_s + (1.0 - weight) * p

    return {"density": rho, "velocity": torch.stack((ux, uy), dim=-1), "pressure": p}


@initializer("default")
def init_default(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the double Mach reflection.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(solver, ctx, primitives)
