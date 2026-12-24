# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states given as macroscopic fields on the mesh, for any solver family.

Many group ``initialize.py`` files, the painters of this package and `state.py` import
these functions. They work for any solver family, so they sit here and not under a
solver package.

An initial state is a function of the cell centres that returns the observables of the
physics (see :func:`paint_observables`). The functions here promote the result to the live
layout ``(B, C, *spatial)`` and hand the fields to the solver. The solver seeds its
populations when the rollout starts. They do not stage the domain boundary. The loader
and :func:`~neurde.initialization.state.initial_state` do.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.utils.tensor import default_dtype, dtype_tiny

if TYPE_CHECKING:
    from neurde.solver.base import KineticSolver


def field_axes(
    observables: Mapping[str, torch.Tensor],
    *,
    spatial_ndim: int,
    velocity_components: int,
    batch: int = 1,
) -> dict[str, torch.Tensor]:
    """
    Promote mesh-native observables to the live layout ``(B, C, *spatial)``.

    Each value has shape ``(*spatial)`` for one channel or ``(*spatial, k)`` for ``k``
    channels. The ``velocity`` can have fewer components than the lattice has, with
    ``1 <= k <= velocity_components``. The missing components are zero. A 1D case on
    D2Q16 pads its transverse velocity in this way. Every other field keeps its
    channels. All fields share one spatial shape. The result repeats them *batch* times.

    Args:
        observables: The fields by name, each ``(*spatial)`` or ``(*spatial, k)``.
        spatial_ndim: The number of spatial axes. At least 1.
        velocity_components: The number of velocity components of the lattice. At least
            1.
        batch: The number of simulations to repeat the fields for.

    Returns:
        The fields by name, each with shape ``(batch, C, *spatial)``.

    Raises:
        ValueError: If ``spatial_ndim`` or ``velocity_components`` is below 1, a field
            has the wrong rank, the spatial shapes differ, or ``velocity`` has more
            components than the lattice.
    """
    if spatial_ndim < 1:
        raise ValueError(f"spatial_ndim must be >= 1; got {spatial_ndim}")
    if velocity_components < 1:
        raise ValueError(f"velocity_components must be >= 1; got {velocity_components}")
    promoted: dict[str, torch.Tensor] = {}
    spatial: tuple[int, ...] | None = None
    for name, value in observables.items():
        if value.ndim == spatial_ndim:
            channels = value.unsqueeze(0)
        elif value.ndim == spatial_ndim + 1:
            channels = value.movedim(-1, 0)
        else:
            raise ValueError(
                f"{name} must be rank {spatial_ndim} (*spatial) or {spatial_ndim + 1} "
                f"(*spatial, C); got rank {value.ndim} shape {tuple(value.shape)}"
            )
        if spatial is None:
            spatial = tuple(channels.shape[1:])
        elif tuple(channels.shape[1:]) != spatial:
            raise ValueError(
                f"{name} has spatial shape {tuple(channels.shape[1:])}, "
                f"but the other fields have {spatial}"
            )
        if name == "velocity":
            if channels.shape[0] > velocity_components:
                raise ValueError(
                    f"velocity has {channels.shape[0]} components; the lattice has "
                    f"{velocity_components}"
                )
            pad = velocity_components - channels.shape[0]
            if pad:
                channels = torch.cat(
                    [channels, channels.new_zeros((pad, *channels.shape[1:]))]
                )
        promoted[name] = channels.unsqueeze(0).repeat(batch, *([1] * channels.ndim))
    return promoted


def box_fractions(
    solver: KineticSolver, *cell_centres: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """
    Return the cell centres as a fraction of the box along each axis.

    Each tensor has the shape of the grid. Use it for a state defined on a box of its
    own size, such as a vortex on ``[0, 2 pi)^2`` or a benchmark on the unit square. The
    result does not depend on the cell count or the length unit of the case. Cell ``i``
    of ``N`` is at ``(i + 1/2) / N``. Pass the centres that :func:`paint_observables` hands
    to ``observables``.

    Args:
        solver: The solver of the run. Its grid gives the box lengths.
        *cell_centres: The cell centres of each axis, one 1D tensor per axis.

    Returns:
        One tensor per axis, shaped like the grid, with values between 0 and 1.
    """
    lengths = solver.context.grid.lengths
    return torch.meshgrid(
        *(centres / length for centres, length in zip(cell_centres, lengths)),
        indexing="ij",
    )


def cells_from_middle(
    solver: KineticSolver, *cell_centres: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """
    Return the signed distance of each cell centre from the box middle, in cells.

    Each tensor has the shape of the grid and holds the distance along one axis. Use it
    for a state that is a function of the distance from the middle, such as a Gaussian
    bump with a width in cells. Pass the centres that :func:`paint_observables` hands to
    ``observables``.

    Args:
        solver: The solver of the run. Its grid gives the box lengths and the cell size.
        *cell_centres: The cell centres of each axis, one 1D tensor per axis.

    Returns:
        One tensor per axis, shaped like the grid, in cells.
    """
    grid = solver.context.grid
    return torch.meshgrid(
        *(
            (centres - 0.5 * length) / grid.dx
            for centres, length in zip(cell_centres, grid.lengths)
        ),
        indexing="ij",
    )


def paint_observables(
    solver: KineticSolver,
    ctx: InitializeContext,
    observables: Callable[..., Mapping[str, torch.Tensor | float]],
    *,
    mesoscopic: Mapping[str, float] | None = None,
) -> Fields:
    """
    Paint the initial state of a run from a function that describes its observables.

    ``observables(*cell_centres)`` receives the cell centre of each axis in the precision of
    the solver, as one 1D tensor per axis and not as a grid (see
    :func:`~neurde.initialization.state.initial_state`). The torch default dtype is the one of the solver while the function
    runs, so the tensors it makes have it too. The function returns the observables of the
    physics by name. These are the mass (``density`` of a gas, ``height`` of shallow
    water), ``velocity`` and ``temperature``, and any other field that the physics
    declares. A field has shape ``(*grid)``, or is a plain number where it is the same
    everywhere. For example, ``"velocity": 0.0`` is a fluid at rest. The ``velocity``
    can also have shape ``(*grid, k)``. A gas can state ``pressure`` instead of
    ``temperature``, with ``p = R rho T``. *mesoscopic* gives a uniform value to each
    mesoscopic field that a model starts from, such as ``{"entropic_scale": 2.0}``. A name
    that the run does not declare is skipped: the scale of an entropic collision is
    painted only in a run whose collision declares it.

    The result holds the observables only. The solver seeds the populations when the rollout
    starts, in its own units. This function does not stage the domain boundary. The
    loader stages it after every group initializer, and
    :func:`~neurde.initialization.state.initial_state` does so for a run written in
    Python.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case. It gives the batch size.
        observables: The function of the cell centres that returns the observables by name.
        mesoscopic: A uniform value for each mesoscopic field, by name. A name that the
            run does not declare is skipped. `None` means none.

    Returns:
        The fields of the initial state, with the observables only.

    Raises:
        ValueError: If *observables* states both ``temperature`` and ``pressure``, if a field
            has the wrong rank or a spatial shape that differs from the others (checked
            before a pressure is turned into a temperature), or if a pressure comes
            without the mass.
    """
    grid = solver.context.grid
    device, dtype = solver.numeric.device, solver.numeric.dtype
    with default_dtype(dtype):
        painted = {
            name: torch.full(grid.counts, float(value), device=device)
            if isinstance(value, float | int)
            else value
            for name, value in observables(
                *(
                    grid.cell_centers(axis, device=device, dtype=dtype)
                    for axis in range(grid.D)
                )
            ).items()
        }
    if "pressure" in painted and "temperature" in painted:
        raise ValueError("state the temperature or the pressure, not both")
    # The shapes are checked before the pressure is divided by the density, so that a
    # field of the wrong shape is refused by name and not by a broadcast error.
    painted_observables = field_axes(
        painted,
        spatial_ndim=grid.D,
        velocity_components=max(int(solver.lattice.D), solver.context.grid.components),
        batch=ctx.N_simulations,
    )
    if "pressure" in painted_observables:
        pressure = painted_observables.pop("pressure")
        mass = solver.physics.populations.mass_observable
        if mass not in painted_observables:
            raise ValueError(
                f"a state given as a pressure also gives the {mass}, which the "
                "temperature is made from"
            )
        gas = solver.context.physics_parameters_as(
            CompressibleFluidsPhysicsParameters,
            reader="an initial state given as a pressure",
        )
        density = painted_observables[mass]
        painted_observables["temperature"] = pressure / (
            gas.R_specific * torch.clamp(density, min=dtype_tiny(density))
        )
    shape = (ctx.N_simulations, 1, *grid.counts)
    catalog = solver.context.variables.catalog
    return solver.initialize_from_primitives(
        painted_observables,
        {
            name: solver.numeric.full(shape, value)
            for name, value in (mesoscopic or {}).items()
            if catalog.get(name, "mesoscopic") is not None
        },
    )


__all__ = [
    "box_fractions",
    "cells_from_middle",
    "field_axes",
    "paint_observables",
]
