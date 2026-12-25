# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A finite-volume solver Sod tube written in Python alone: a case with no group, as a library user would."""

from __future__ import annotations

import torch
from neurde.config.common.boundary_conditions import (
    AxisFaces,
    BoundaryConditions,
    NeumanFace,
)
from neurde.config.common.discretization import (
    DiscretizationConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.config.physics.compressible_fluids import (
    CompressibleFluidsParameters,
    CompressibleFluidsPhysicsConfig,
)
from neurde.config.run_models import SolverRunConfig
from neurde.config.simulation_models import SimulationConfig

CELLS = 16
STEPS = 4


def typed_sod_run() -> SolverRunConfig:
    """A finite-volume solver Sod tube written in Python: a case with no group."""
    case = SimulationConfig(
        id="library_sod",
        group=None,
        units="lattice",
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(grid=[CELLS], length=[1.0], unit="-"),
            temporal=TemporalDiscretizationConfig(
                type="adaptive", grid=200, length=0.2, unit="-"
            ),
        ),
        physics=CompressibleFluidsPhysicsConfig(
            parameters=CompressibleFluidsParameters(
                dimension=1,
                specific_heat_ratio=1.4,
                dynamic_viscosity=1e-5,
            ),
        ),
        lattice=LatticeConfig(type="D2Q16", shifts=[0.0, 0.0], use_static_weights=True),
        solver=FiniteVolumeSolverConfig(cfl=0.2),
        boundary_conditions=BoundaryConditions(
            x=AxisFaces(low=NeumanFace(), high=NeumanFace())
        ),
    )
    return SolverRunConfig(simulation=case)


def sod_tube(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The Sod initial state as ``(density, velocity, pressure)`` on the cells *x*."""
    left = x < 0.5
    density = torch.where(left, torch.ones_like(x), torch.full_like(x, 0.125))
    pressure = torch.where(left, torch.ones_like(x), torch.full_like(x, 0.1))
    return density, torch.zeros_like(x), pressure


def sod_observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """The Sod initial state as the observables of a gas: density, velocity and pressure."""
    density, velocity, pressure = sod_tube(x)
    return {"density": density, "velocity": velocity, "pressure": pressure}
