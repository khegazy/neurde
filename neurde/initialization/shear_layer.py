# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The doubly periodic double shear layer, painted for a weakly compressible physics.

It is separate from `primitives.py` because it holds the model of the two knobs and the
painter for the shear-layer cases only. It follows the one-file-per-initializer layout
of `riemann.py` and `vortex.py`.

The state has two opposite streams on the unit square:
``u_x = U tanh(lambda (y - 1/4))`` below ``y = 1/2`` and ``U tanh(lambda (3/4 - y))``
above it. A vertical perturbation ``u_y = epsilon U sin(2 pi (x + 1/4))`` triggers the
Kelvin-Helmholtz instability. The profile is that of [@BrownMinion1995]. ``U`` is the
freestream speed. The density is the reference density of the physics, and the
temperature is the one that the physics pins.
"""

from __future__ import annotations

import math

import torch
from pydantic import Field

from neurde.config.components.initial_conditions import InitialConditions
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.initialization.primitives import box_fractions, paint_observables
from neurde.initialization.reference import reference_state
from neurde.physics_schemes.base.freestream import freestream_speed
from neurde.physics_schemes.common.isothermal import constant_temperature
from neurde.solver.base import KineticSolver

STABILITY_SCALE = 2.0
"""The stability scale painted beside the observables, where a learned model starts from."""


class DoubleShearLayerIC(InitialConditions):
    """The two knobs of the shear layer."""

    # ``lambda``: how sharp each layer is, in units of the domain.
    steepness: float = Field(alias="lambda", gt=0.0)
    # The vertical perturbation, as a fraction of the freestream speed.
    epsilon: float = Field(ge=0.0)


def paint_double_shear_layer(
    solver: KineticSolver, ctx: InitializeContext, ic: DoubleShearLayerIC
) -> Fields:
    """
    Paint the observables of the double shear layer on the 2D grid of a solver.

    The result holds the observables only. The solver seeds the populations.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.
        ic: The steepness and the perturbation of the layer.

    Returns:
        The fields of the initial state.
    """
    speed = freestream_speed(solver.physics)
    density = reference_state(solver, ctx, "density")
    steepness, epsilon = ic.steepness, ic.epsilon

    def observables(
        cells_x: torch.Tensor, cells_y: torch.Tensor
    ) -> dict[str, torch.Tensor | float]:
        # The cell centres of the periodic unit square are ``(i + 1/2) / N``. The box
        # is N cells wide. An endpoint-inclusive ``i / (N - 1)`` would put the first
        # and the last cell at the same place on a periodic box.
        x, y = box_fractions(solver, cells_x, cells_y)
        ux = speed * torch.where(
            y < 0.5,
            torch.tanh(steepness * (y - 0.25)),
            torch.tanh(steepness * (0.75 - y)),
        )
        uy = epsilon * speed * torch.sin(2 * math.pi * (x + 0.25))
        return {
            "density": density,
            "velocity": torch.stack([ux, uy], dim=-1),
            "temperature": constant_temperature(
                solver.physics, torch.full_like(x, density)[None, None]
            ).item(),
        }

    return paint_observables(
        solver, ctx, observables, mesoscopic={"stability_scale": STABILITY_SCALE}
    )
