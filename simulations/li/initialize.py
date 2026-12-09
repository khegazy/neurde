# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the Robin and Neumann thermal-wall demos after [@Li2026].

The paper gives the demos. The file adapts them to the D2Q9 ``F`` and ``G`` path of
Neurde, and not to the pure convection-diffusion scalar on D2Q5 of the paper. The
concentration ``C`` maps to the temperature ``T``. The Damköhler number uses the thermal
diffusivity ``alpha = nu / Pr``, an approximation. It also uses the height ``W`` of the
fluid cavity between the top and the bottom ``Box`` slabs.

The loader reads the initializers of the ``li`` cases from this file.
"""

from __future__ import annotations

from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    initializer,
    paint_observables,
)
from neurde.api.solvers import KineticSolver


class CavityIC(InitialConditions):
    """
    The bulk state of the cavity.

    The temperatures of the walls are the obstacles' own.
    """

    density: float
    """The uniform density of the rest state."""
    temperature: float
    """The uniform temperature of the rest state, the bulk temperature."""


@initializer("adiabatic_cavity", "robin_da4p8", initial_conditions=CavityIC)
def init_cavity(solver: KineticSolver, ctx: InitializeContext, ic: CavityIC) -> Fields:
    """
    Paint a uniform rest state at the bulk density and temperature.

    The walls are obstacles of the case and not part of this state. The case
    ``adiabatic_cavity`` has a hotter isothermal wall on the left and adiabatic ``Box``
    walls elsewhere. The case ``robin_da4p8`` swaps the top wall for a Robin wall at
    ``Da`` of about 4.8.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The bulk density and temperature.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(
        solver,
        ctx,
        lambda *_: {
            "density": ic.density,
            "velocity": 0.0,
            "temperature": ic.temperature,
        },
    )
