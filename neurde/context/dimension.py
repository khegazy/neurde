# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The physics dimension of a case, and the rules that keep it inside the grid.

`physics_dimension` and `physics_dimension_from_case` are pure functions of the case
config and the velocity set. So are `resolve_dimension`,
`spatial_grid_dimension_from_config` and `require_dimension_within_reach`.
`neurde.context.identity` and a physics need them without the assembler, which is
`neurde.context.build`. That file sits above the physics registry. This file imports the config, the grid and the velocity
set, and nothing above them.

The dimension is authored under ``physics.parameters.dimension`` or it is the rank of the
mesh. It never comes from ``lattice.D``. A run states it once, on its grid
(`SpatialGrid.physical_dimension`), and the grid derives the number of components of a
vector from it (`SpatialGrid.components`).
"""

from __future__ import annotations

from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import NetworkSurrogateModelConfig
from neurde.config.physics.base import BaseParameters
from neurde.config.simulation_models import SimulationConfig
from neurde.grid import SpatialGrid
from neurde.lattice.velocity_set import velocity_set

MAX_PHYSICS_DIMENSION = 3
"""
The largest physics dimension, and the largest number of components of a vector.

Registration checks the observables of a physics in this dimension, where every variable
that the physics can declare exists.
"""

FINITE_VOLUME_SOLVERS = ("finite_volume",)
"""Solvers whose velocity set is a quadrature rather than a streaming stencil."""


def spatial_grid_dimension_from_config(
    config: DiscretizationConfig | None,
) -> int | None:
    """
    Return the spatial rank of a case discretization block.

    The rank is ``len(spatial.grid)``.

    Args:
        config: The case's discretization block. None for a case with no block.

    Returns:
        The number of spatial axes. None if *config* is None, or if it has an
        ``optimal`` block and no grid, because the preprocessing app has not derived the
        grid yet.
    """
    if config is None:
        return None
    grid = config.spatial.grid
    if isinstance(grid, list) and grid:
        return len(grid)
    if config.optimal is not None:
        return None
    return len(resolve_discretization(config).spatial.require_grid())


def resolve_dimension(authored: BaseParameters | None, grid_D: int | None) -> int:
    """
    Return the physics dimension: the authored one, else the rank of the mesh.

    Args:
        authored: The physics' parameters as the case states them. None when the case
            states none.
        grid_D: The rank of the mesh. None when no mesh is known yet.

    Returns:
        The authored ``dimension``, or *grid_D* when the case states none.

    Raises:
        ValueError: If the case states no dimension and no mesh gives one.
    """
    if authored is not None and authored.dimension is not None:
        return authored.dimension
    if grid_D is None:
        raise ValueError(
            "Cannot resolve physics dimension: set physics.parameters.dimension or "
            "provide a discretization / spatial_grid_dimension from the case mesh."
        )
    return grid_D


def physics_dimension(
    physics: SimulationConfig,
    grid: SpatialGrid | None = None,
    *,
    spatial_grid_dimension: int | None = None,
) -> int:
    """
    Return the physics dimension: authored under ``physics.parameters``, else the mesh.

    When no dimension is authored, the dimension defaults to the spatial grid rank and
    not to ``lattice.D``. So pseudo-1D physics on a 2-D strip stays 1-D. From config
    alone, pass ``spatial_grid_dimension`` from ``discretization``. Given a built
    :class:`~neurde.grid.SpatialGrid`, the default is ``grid.D``.

    The function also checks the lattice against the grid. A streaming lattice must
    match the mesh. A finite-volume velocity set only has to cover it. So does the velocity
    set of a macroscopic surrogate, which predicts no population and streams nothing. The
    physics dimension must lie in ``[1, grid_D]``.

    Args:
        physics: The case, with its physics, lattice and solver type.
        grid: The built grid. None when only the config exists, which skips the checks.
        spatial_grid_dimension: The rank of the case's mesh, used when no dimension is
            authored and *grid* is None.

    Returns:
        The physics dimension, from 1 to the rank of the grid.

    Raises:
        ValueError: If no dimension is authored and neither *grid* nor
            *spatial_grid_dimension* gives one. Also if the lattice does not fit the
            grid, or the dimension lies outside ``[1, grid_D]``.
    """
    lattice_set = velocity_set(
        physics.lattice.type, physics.lattice.reference_temperature
    )
    authored = physics.physics.parameters
    dimension = resolve_dimension(
        authored, spatial_grid_dimension if grid is None else grid.D
    )
    if grid is None:
        return dimension
    grid_D = grid.D
    solver = physics.solver
    finite_volume = solver.type in FINITE_VOLUME_SOLVERS or (
        isinstance(solver, SurrogateSolverConfig)
        and isinstance(solver.model, NetworkSurrogateModelConfig)
        and not solver.model.dists
    )
    numbers = (
        f"physics dimension {dimension}, the lattice {lattice_set.name} has "
        f"dimension {lattice_set.D}, the grid has dimension {grid_D}"
    )
    if (grid_D > lattice_set.D) if finite_volume else (grid_D != lattice_set.D):
        rule = (
            "a finite-volume velocity set must cover the mesh"
            if finite_volume
            else "a streaming lattice must match the grid"
        )
        raise ValueError(f"{rule}: {numbers}")
    require_dimension_within_reach(
        dimension,
        grid_D,
        out_of_plane=authored is not None and authored.out_of_plane,
        detail=numbers,
    )
    return dimension


def require_dimension_within_reach(
    dimension: int, grid_D: int, *, out_of_plane: bool, detail: str
) -> None:
    """
    Check that the physics dimension is one that the grid and the physics allow.

    The dimension lies between 1 and the rank of the grid. A physics that carries
    out-of-plane components may exceed that rank, up to 3. The rule holds for any grid and
    any run.

    Args:
        dimension: The physics dimension.
        grid_D: The spatial rank of the grid.
        out_of_plane: Whether the physics carries components beyond the axes of the grid
            (``BaseParameters.out_of_plane``).
        detail: The numbers of the check, appended to the error message.

    Raises:
        ValueError: If *dimension* is below 1, or above *grid_D* for a physics with no
            out-of-plane components.
    """
    if not 1 <= dimension <= (MAX_PHYSICS_DIMENSION if out_of_plane else grid_D):
        raise ValueError(
            f"the physics dimension must lie between 1 and the grid's: {detail}"
        )


def physics_dimension_from_case(case: SimulationConfig) -> int:
    """
    Return the physics dimension of a case, from its config alone.

    The mesh rank is that of `discretization`. An optimal case whose grid the
    preprocessing app has not yet derived falls back to the rank of the velocity set. A
    case with no dimension anywhere raises the `ValueError` of `physics_dimension`.

    Args:
        case: The composed case.

    Returns:
        The physics dimension.
    """
    grid_d = spatial_grid_dimension_from_config(case.discretization)
    if grid_d is None:
        params = case.physics.parameters
        if params is None or params.dimension is None:
            grid_d = velocity_set(
                case.lattice.type, case.lattice.reference_temperature
            ).D
    return physics_dimension(case, spatial_grid_dimension=grid_d)
