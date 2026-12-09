# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of a heavy-to-light Richtmyer-Meshkov instability.

The state serves the finite-volume case ``default``. The shocked gas lies at ``x`` below 1/12.
The heavy gas lies between the shock and the interface, and the light gas lies beyond
it. The interface is at ``x = 0.1 + 0.008 cos(2 pi y / 0.1)``.

The loader reads the initializers of the ``rmi_heavy_to_light`` cases from this file.
The group has one case, so the state is local to the group.
"""

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import InitializeContext, initializer, paint_observables
from neurde.api.solvers import KineticSolver

# Each state is ``(density, ux, uy, pressure)``.
# The shocked gas, at ``x < _SHOCK_X``.
_LEFT_STATE = (3.33333, 2.07063, 0.0, 7.125)
# The heavy gas, between the shock and the interface.
_MIDDLE_STATE = (1.0, 0.0, 0.0, 1.0)
# The light gas, beyond the interface.
_RIGHT_STATE = (0.138, 0.0, 0.0, 1.0)
# The x position of the shock.
_SHOCK_X = 1.0 / 12.0
# The mean x position of the interface.
_INTERFACE_BASE_X = 0.1
# The amplitude, the mode number and the phase of the interface perturbation.
_AMPLITUDE = 0.008
_PERT_MODE = 1
_PERT_PHASE = 0.0
# The y extent of the domain. The perturbation has one wavelength across it.
_Y_MIN = 0.0
_Y_MAX = 0.1


def _perturbed_interface_x(yy: torch.Tensor) -> torch.Tensor:
    """Return the x position of the interface at each ``y``."""
    wavelength = float(_Y_MAX - _Y_MIN)
    argument = 2.0 * math.pi * _PERT_MODE * (yy - _Y_MIN) / wavelength + _PERT_PHASE
    return _INTERFACE_BASE_X + _AMPLITUDE * torch.cos(argument)


def primitives(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Return the primitives of the heavy-to-light shock and interface on a grid.

    The three states are uniform, and the interface between the heavy and the light gas
    has a single cosine mode along y. The jumps are sharp.

    Args:
        x: The cell centres along x, shaped ``(Nx,)``, in the case's length units.
        y: The cell centres along y, shaped ``(Ny,)``, in the case's length units.

    Returns:
        A mapping with ``density`` and ``pressure`` shaped ``(Nx, Ny)`` and ``velocity``
        shaped ``(Nx, Ny, 2)``.
    """
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    rho, ux, uy, p = (torch.full_like(xx, value) for value in _RIGHT_STATE)

    interface_x = _perturbed_interface_x(yy)
    middle_mask = (xx >= _SHOCK_X) & (xx < interface_x)
    left_mask = xx < _SHOCK_X

    rho_m, ux_m, uy_m, p_m = (torch.full_like(xx, value) for value in _MIDDLE_STATE)
    rho_l, ux_l, uy_l, p_l = (torch.full_like(xx, value) for value in _LEFT_STATE)

    rho = torch.where(middle_mask, rho_m, rho)
    ux = torch.where(middle_mask, ux_m, ux)
    uy = torch.where(middle_mask, uy_m, uy)
    p = torch.where(middle_mask, p_m, p)

    rho = torch.where(left_mask, rho_l, rho)
    ux = torch.where(left_mask, ux_l, ux)
    uy = torch.where(left_mask, uy_l, uy)
    p = torch.where(left_mask, p_l, p)

    return {"density": rho, "velocity": torch.stack((ux, uy), dim=-1), "pressure": p}


@initializer("default")
def init_default(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the shock and the perturbed interface.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(solver, ctx, primitives)
