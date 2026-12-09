# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the acoustic cases: a fluid at rest at the ambient density.

Every acoustic case starts the same way. The sources that drive it live in the case's
``physics.forcing_term`` and ``runtime_control``, and not in the initial state.

The loader reads the initializers of the ``acoustic`` cases from this file.
``simulations/testing/initialize.py`` imports it so that the ``control_source_drive``
case starts from the same state.
"""

import torch
from neurde.api.core import Fields, conversion_factor
from neurde.api.initialization import (
    InitializeContext,
    initializer,
    paint_observables,
    reference_state,
)
from neurde.api.physics import Acoustic, lattice_variance
from neurde.api.solvers import KineticSolver


@initializer(
    "at_quadrupole",
    "chirp_dipole",
    "dipole",
    "double_slit",
    "flow_cylinder",
    "line_source",
    "long_quadrupole",
    "monopole",
    "moving_quadrupole",
    "mvp",
    "mvp-absorbing",
    "mvp-source",
    "mvp-source-absorbing",
    "random_mix_discontinuous",
    "random_mix_smooth",
    "rotating_dipole",
    "supercardioid",
    "two_monopoles",
    "xia-homogeneous",
    "xia-layered",
    "xia-marmousi",
)
def init_quiet_fluid(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a fluid at rest at the ambient density.

    In a layered medium, each cell has its own rest density. A case whose layers differ
    in density therefore starts at rest, and not with the ambient density in every
    layer. The lattice carries the background stream in ``lattice.shifts``. The function
    does not copy it into the macroscopic velocity, because the equilibria expand about
    ``u - U_shift``. The temperature is constant for acoustic waves.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. The ambient density comes from its reference state.

    Returns:
        The fields with the rest density, a zero velocity and the lattice temperature.
    """
    physics = solver.physics
    density: torch.Tensor | float
    if isinstance(physics, Acoustic) and physics.medium is not None:
        density = physics.medium.density.reshape(
            solver.context.grid.counts
        ) * conversion_factor(solver.context.units, "density")
    else:
        density = reference_state(solver, ctx, "density")
    temperature = lattice_variance(physics)

    return paint_observables(
        solver,
        ctx,
        lambda *_: {"density": density, "velocity": 0.0, "temperature": temperature},
    )
