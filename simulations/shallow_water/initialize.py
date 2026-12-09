# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the shallow-water cases: bumps, a dam and periodic waves.

Shallow water paints ``height`` and not ``density``. The decorator of each initializer
names the cases that it paints.

The loader reads the initializers of the ``shallow_water`` cases from this file. The
lattice cases and the finite-volume cases share the states in it.
"""

import math
from typing import Literal

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    box_fractions,
    cells_from_middle,
    initializer,
    paint_observables,
    reference_state,
)
from neurde.api.physics import ShallowWater
from neurde.api.solvers import KineticSolver


class DamBreakIC(InitialConditions):
    """A square bump on the still surface, set by its height and half-width in cells."""

    perturbation_amplitude: float
    """The height of the bump above the still surface, a physical height."""
    perturbation_radius: int = 5
    """The half-width of the bump, in cells."""


# ---- test_run ----
@initializer("test_run", initial_conditions=DamBreakIC)
def init_test_run(
    solver: KineticSolver, ctx: InitializeContext, ic: DamBreakIC
) -> Fields:
    """
    Paint the still surface with a square dam-break bump at the middle of the box.

    The surface is at ``reference.height``. The amplitude of the bump, a physical
    height, and its half-width, in cells, come from the initial conditions. The primary
    field of shallow water is the water height, a length. The function paints it as
    ``height`` and not as the mass density, so it normalizes with the length scale. The
    function leaves out the temperature, because the equilibrium uses the lattice
    reference temperature.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The amplitude and the half-width of the bump.

    Returns:
        The fields of the initial state.
    """
    surface = solver.physics.physics_parameters.reference.as_mapping()["height"]
    nx, ny = solver.context.grid.counts
    radius = ic.perturbation_radius

    def observables(*_: torch.Tensor) -> dict[str, torch.Tensor | float]:
        height = solver.numeric.full((nx, ny), surface)
        height[
            nx // 2 - radius : nx // 2 + radius, ny // 2 - radius : ny // 2 + radius
        ] += ic.perturbation_amplitude
        return {"height": height, "velocity": 0.0}

    return paint_observables(solver, ctx, observables)


class BumpIC(InitialConditions):
    """A Gaussian bed bump and an optional Gaussian surface hump on it."""

    bed_amplitude: float
    """The peak height of the bed bump."""
    bed_sigma: float
    """The standard deviation of the Gaussian bed bump, in cells."""
    surface_amplitude: float
    """
    The peak height of the surface hump above the still surface.

    The value 0 gives no hump.
    """


# ---- bump, finite_volume_bump ----
@initializer("bump", "finite_volume_bump", initial_conditions=BumpIC)
def init_bump(solver: KineticSolver, ctx: InitializeContext, ic: BumpIC) -> Fields:
    """
    Paint still water over a Gaussian bed bump that is centred on the box.

    The surface is the reference depth everywhere, and ``height`` is the surface minus
    the bed. An optional Gaussian surface hump sits on the bump. The fields carry the
    bed as ``bed_height``.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The amplitude and width of the bed bump and the amplitude of the surface
            hump.

    Returns:
        The fields of the initial state.
    """
    surface = reference_state(solver, ctx, "height", default=1.0)

    def observables(*cell_centres: torch.Tensor) -> dict[str, torch.Tensor | float]:
        radius_sq = torch.stack(
            [offset**2 for offset in cells_from_middle(solver, *cell_centres)]
        ).sum(dim=0)
        gaussian = torch.exp(-radius_sq / (2.0 * ic.bed_sigma**2))
        bed = ic.bed_amplitude * gaussian
        return {
            "height": surface - bed + ic.surface_amplitude * gaussian,
            "velocity": 0.0,
            "bed_height": bed,
        }

    return paint_observables(solver, ctx, observables)


class WaveIC(InitialConditions):
    """
    A wave, a dam or a current on the still surface of a periodic strip.

    The ``kind`` selects the state:

    - ``sound``: a sine of depth ``amplitude`` along x.
    - ``dam``: a band ``amplitude`` higher over the middle half of the box.
    - ``inertial``: a uniform current ``amplitude`` along x. It turns at the inertial
      frequency.
    - ``jet``: the geostrophic jet ``h = h0 + A sin(k y)``,
      ``u = -(g / f) A k cos(k y)``. It is an exact steady state of a rotating plane.

    ``u_bg`` is a uniform current along x under any of them.
    """

    kind: Literal["sound", "dam", "inertial", "jet"]
    """The state: ``sound``, ``dam``, ``inertial`` or ``jet``."""
    amplitude: float
    """
    The amplitude ``A`` of the state.

    It is a depth for ``sound``, ``dam`` and ``jet``, and a speed for ``inertial``.
    """
    u_bg: float = 0.0
    """
    A uniform velocity along x.

    The wave is then carried at this Froude number.
    """


@initializer(
    "lbm_inertial",
    "lbm_jet",
    "finite_volume_wave",
    "finite_volume_dam",
    "finite_volume_inertial",
    "finite_volume_jet",
    initial_conditions=WaveIC,
)
def init_wave(solver: KineticSolver, ctx: InitializeContext, ic: WaveIC) -> Fields:
    """
    Paint the depth and the velocity of the wave state, for either solver.

    The values are in the case's units.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid, the length of the domain and
            ``N_simulations``.
        ic: The kind and the amplitude of the state, and the background current.

    Returns:
        The fields of the initial state.

    Raises:
        ValueError: If ``kind`` is ``jet`` and the plane does not rotate or has not two
            axes.
    """
    physics = solver.physics
    assert isinstance(physics, ShallowWater)
    reference = reference_state(solver, ctx, "height", stated=None, default=1.0)
    rotation = physics.physics_parameters.coriolis
    if ic.kind == "jet" and (rotation is None or solver.context.grid.D != 2):
        raise ValueError("a geostrophic jet needs a rotating plane of two axes")

    def observables(*cell_centres: torch.Tensor) -> dict[str, torch.Tensor | float]:
        fractions = box_fractions(solver, *cell_centres)
        along_x = fractions[0]
        height = solver.numeric.full(along_x.shape, reference)
        velocity = solver.numeric.zeros((*along_x.shape, len(fractions)))
        match ic.kind:
            case "sound":
                height = height + ic.amplitude * torch.sin(2.0 * math.pi * along_x)
            case "dam":
                band = (along_x >= 0.25) & (along_x < 0.75)
                height = height + ic.amplitude * band.to(height.dtype)
            case "inertial":
                velocity[..., 0] += ic.amplitude
            case "jet":
                length = ctx.discretization.spatial.length
                assert length is not None and rotation is not None
                wavenumber = 2.0 * math.pi / length[1]
                phase = wavenumber * length[1] * fractions[1]
                height = height + ic.amplitude * torch.sin(phase)
                velocity[..., 0] = (
                    -(physics.physics_parameters.gravity / rotation)
                    * ic.amplitude
                    * wavenumber
                    * torch.cos(phase)
                )
        velocity[..., 0] += ic.u_bg
        return {"height": height, "velocity": velocity}

    return paint_observables(solver, ctx, observables)
