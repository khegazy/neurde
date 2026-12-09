# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the MHD cases: a coalescence instability and two vortices.

The cases are ``coalescence_instability``, ``orszag_tang_vortex`` (and its test twin)
and ``vortex_3d``. The decorator of each initializer names the cases that it paints.

The loader reads the initializers of the ``mhd`` cases from this file.
``simulations/testing/initialize.py`` imports it so that the ``minimal_mhd`` case starts
from the Orszag-Tang state.
"""

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    box_fractions,
    initializer,
    paint_observables,
)
from neurde.api.physics import freestream_speed
from neurde.api.solvers import KineticSolver


class MhdIC(InitialConditions):
    """The amplitudes of the velocity and the field, when the case states them."""

    magnetic_field: float | None = None
    """
    The amplitude ``B0`` of the magnetic field.

    The value is the velocity amplitude when unset.
    """


def _amplitudes(solver: KineticSolver, ic: MhdIC) -> tuple[float, float, float]:
    """
    Return the density and the amplitudes of the velocity and the magnetic field.

    The density is the one of ``ic``, else the reference density of the physics. ``V0``
    is the velocity of ``ic``, else the reference velocity of the physics, else the
    freestream speed ``Ma c_s``. ``B0`` is the magnetic field of ``ic``, else ``V0``.
    All are in the case's units.

    Args:
        solver: The solver of the case.
        ic: The block that may state them.

    Returns:
        A tuple of the density, ``V0`` and ``B0``.
    """
    reference = solver.physics.physics_parameters.reference.as_mapping()
    density = ic.density if ic.density is not None else reference["density"]
    V0 = (
        ic.velocity
        if ic.velocity is not None
        else reference.get("velocity", freestream_speed(solver.physics))
    )
    B0 = ic.magnetic_field if ic.magnetic_field is not None else V0
    return density, V0, B0


# ---- coalescence_instability ----
@initializer("coalescence_instability", initial_conditions=MhdIC)
def init_coalescence_instability(
    solver: KineticSolver, ctx: InitializeContext, ic: MhdIC
) -> Fields:
    """
    Paint two current sheets' worth of islands in the periodic box ``[-1, 1]^2``.

    With ``X`` and ``Y`` the box coordinates, the velocity is
    ``V0 / 5 exp(-10 (X^2 + Y^2))`` times ``(Y, -X)``. The magnetic field is
    ``pi B0 (sin 2 pi Y, sin 2 pi X)``.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The density and the amplitudes of the velocity and the field.

    Returns:
        The fields of the initial state.
    """
    density, V0, B0 = _amplitudes(solver, ic)

    def observables(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        sx, sy = box_fractions(solver, x, y)
        X, Y = 2.0 * sx - 1.0, 2.0 * sy - 1.0
        exp_term = torch.exp(-10.0 * (X**2 + Y**2))
        return {
            "density": torch.full_like(X, density),
            "velocity": torch.stack(
                [exp_term * Y * V0 / 5.0, -exp_term * X * V0 / 5.0], dim=-1
            ),
            "magnetic_field": torch.stack(
                [
                    math.pi * torch.sin(2.0 * math.pi * Y) * B0,
                    math.pi * torch.sin(2.0 * math.pi * X) * B0,
                ],
                dim=-1,
            ),
        }

    return paint_observables(solver, ctx, observables)


# ---- orszag_tang_vortex ----
@initializer("orszag_tang_vortex", "orszag_tang_vortex_test", initial_conditions=MhdIC)
def init_orszag_tang_vortex(
    solver: KineticSolver, ctx: InitializeContext, ic: MhdIC
) -> Fields:
    """
    Paint the Orszag-Tang vortex on the periodic unit square.

    With ``x`` and ``y`` the box fractions, the velocity is
    ``V0 (-sin 2 pi y, sin 2 pi x)`` and the magnetic field is
    ``B0 (-sin 2 pi y, sin 4 pi x)``.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The density and the amplitudes of the velocity and the field.

    Returns:
        The fields of the initial state.
    """
    density, V0, B0 = _amplitudes(solver, ic)

    def observables(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        X, Y = box_fractions(solver, x, y)
        return {
            "density": torch.full_like(X, density),
            "velocity": torch.stack(
                [-torch.sin(2.0 * math.pi * Y) * V0, torch.sin(2.0 * math.pi * X) * V0],
                dim=-1,
            ),
            "magnetic_field": torch.stack(
                [
                    -torch.sin(2.0 * math.pi * Y) * B0,
                    torch.sin(4.0 * math.pi * X) * B0,
                ],
                dim=-1,
            ),
        }

    return paint_observables(solver, ctx, observables)


# ---- vortex_3d ----
@initializer("vortex_3d", initial_conditions=MhdIC)
def init_vortex_3d(solver: KineticSolver, ctx: InitializeContext, ic: MhdIC) -> Fields:
    """
    Paint the three-dimensional MHD vortex on a periodic box of side 2 pi.

    The vortex is the one of [@Mininni2006], as [@DeRosis2021b] use it::

        u = V0 [2 sin y, 2 sin x, 0], B = 0.8 B0 [-2 sin 2y + sin z, 2 sin x + sin z,
        sin x + sin y],

    Both fields are free of divergence. The magnetic field has the topology of a thin
    current sheet.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The density and the amplitudes of the velocity and the field.

    Returns:
        The fields of the initial state.
    """
    density, V0, B0 = _amplitudes(solver, ic)

    def observables(*axes: torch.Tensor) -> dict[str, torch.Tensor]:
        X, Y, Z = (2.0 * math.pi * s for s in box_fractions(solver, *axes))
        return {
            "density": torch.full_like(X, density),
            "velocity": V0
            * torch.stack([2.0 * torch.sin(Y), 2.0 * torch.sin(X), 0.0 * X], dim=-1),
            "magnetic_field": (0.8 * B0)
            * torch.stack(
                [
                    -2.0 * torch.sin(2.0 * Y) + torch.sin(Z),
                    2.0 * torch.sin(X) + torch.sin(Z),
                    torch.sin(X) + torch.sin(Y),
                ],
                dim=-1,
            ),
        }

    return paint_observables(solver, ctx, observables)
