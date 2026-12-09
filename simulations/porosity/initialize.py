# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Start a packed-channel run from one recorded trajectory frame.

The group has one case. The geometry (``obstacles: kind: Mask``) and the frame come from
the same trajectory file. The loader reads the initializers of the ``porosity`` cases
from this file.

The file converts the frame to the lattice. The trajectories come from the chombo-crunch
output. They hold the velocity of an incompressible flow, in cm/s. They also hold the
kinematic gauge pressure ``p / rho_0``, in cm^2/s^2, with the outlet at 0. The lattice
carries a weakly compressible fluid. The file therefore scales the frame by the ratio
``r = u_lattice / U`` of the freestream speed of the lattice to the physical inflow. The
velocity becomes ``r u``. The pressure fluctuation becomes ``r^2 p``, because it takes
the same ratio squared. The density is the one with that fluctuation,
``rho = rho_0 + p' / c_s^2``.
"""

from __future__ import annotations

from pathlib import Path

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    initializer,
    paint_observables,
)
from neurde.api.physics import (
    StatedByPressure,
    freestream_speed,
    lattice_variance,
)
from neurde.api.runtime import GroupedRolloutReader
from neurde.api.solvers import KineticSolver
from pydantic import Field


class PackedChannelIC(InitialConditions):
    """The frame of a trajectory file that starts the run."""

    path: Path
    """The trajectory, a rollout file of either backend."""
    step: int = Field(ge=1)
    """
    The recorded step to start from.

    Step ``s`` is time slot ``s - 1``. Step 0 is the initial state of the solver, whose
    pressure is not consistent with its velocity. The first recorded step is 10. A
    weakly compressible fluid follows the early frames only at a Mach number low enough
    that a sound wave crosses the channel faster than the incompressible pressure
    changes (see the case).
    """
    inflow_velocity: float = Field(gt=0.0)
    """
    The physical inflow speed that scales the velocity of the file.

    It is in the units of the file.
    """


@initializer("packed_channel", initial_conditions=PackedChannelIC)
def init_packed_channel(
    solver: KineticSolver, ctx: InitializeContext, ic: PackedChannelIC
) -> Fields:
    """
    Paint the recorded frame in the speed and the density of the lattice.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The trajectory file, the step and the physical inflow speed.

    Returns:
        The fields of the initial state.

    Raises:
        NotImplementedError: If the physics has no density-from-pressure relation.
    """
    grid = solver.context.grid
    ratio = freestream_speed(solver.physics) / ic.inflow_velocity
    with GroupedRolloutReader.open(ic.path) as reader:
        velocity = torch.stack(
            [
                torch.as_tensor(reader.read_slab("velocity", ic.step - 1, channel=axis))
                for axis in range(grid.D)
            ]
        )
        pressure = torch.as_tensor(reader.read_slab("pressure", ic.step - 1))
    numeric = solver.numeric
    velocity = numeric.tensor(velocity * ratio).movedim(0, -1)
    pressure = numeric.tensor(pressure * ratio**2).reshape(1, 1, *grid.counts)
    temperature = lattice_variance(solver.physics)
    physics = solver.physics
    medium = solver.context.grid.porous_medium
    if not isinstance(physics, StatedByPressure):
        raise NotImplementedError(
            f"{type(physics).__name__} has no density-from-pressure relation"
        )
    density = physics.get_density(pressure, numeric.tensor(temperature))
    if solver.porous is not None and medium is not None:
        # a medium states the superficial density of the fluid's pressure
        density, _ = solver.porous.superficial_variables(
            medium.porosity * density, torch.zeros_like(density), medium.porosity
        )
    density = density.reshape(grid.counts)
    return paint_observables(
        solver,
        ctx,
        lambda *_: {
            "density": density,
            "velocity": velocity,
            "temperature": temperature,
        },
    )
