# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ambient gas that an initial state starts from before a case adds to it.

The cases that start from it differ in what they add. Examples are a body in a
freestream and a quiet fluid between walls. This file holds the part they shared by
copying, so each case imports one copy.

The gas is uniform at the reference density and temperature. It is at rest or streams at
the freestream speed along the axes that the caller names. It is at rest inside solids.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

import torch

from neurde.initialization.context import InitializeContext
from neurde.initialization.reference import reference_state
from neurde.physics_schemes.base.freestream import freestream_speed
from neurde.solver.base import KineticSolver


def ambient_observables(
    solver: KineticSolver,
    ctx: InitializeContext,
    *,
    density: float | None = None,
    temperature: float | None = None,
    default: float | None = None,
    streaming_axes: Collection[int] = (),
    solid: torch.Tensor | None = None,
) -> Callable[..., dict[str, torch.Tensor]]:
    """
    Build the observables of the ambient gas for `paint_observables`.

    *density* and *temperature* are the ambient values. A quantity that the caller does
    not state is the reference of the physics (see
    :func:`~neurde.initialization.reference.reference_state`). The velocity is the
    freestream speed along each of *streaming_axes* and zero along the other axes. It is
    zero in the cells of *solid*.

    Args:
        solver: The solver of the run. Its physics gives the reference values and the
            freestream speed.
        ctx: The initialize context of the case.
        density: The ambient density. `None` takes the reference density of the physics.
        temperature: The ambient temperature. `None` takes the reference temperature of
            the physics.
        default: The value of a reference quantity that neither the caller nor the case
            states. `None` makes such a quantity an error.
        streaming_axes: The axes along which the velocity is the freestream speed.
        solid: A boolean mask shaped like the grid, such as an obstacle's. `None` means
            no solid cells.

    Returns:
        A function of the cell centres, one tensor per axis, that returns a dict with
        the ``density``, ``velocity`` and ``temperature`` fields. `paint_observables` accepts
        it.
    """
    rho = reference_state(solver, ctx, "density", stated=density, default=default)
    temp = reference_state(
        solver, ctx, "temperature", stated=temperature, default=default
    )
    speed = freestream_speed(solver.physics) if streaming_axes else 0.0

    def observables(*cell_centres: torch.Tensor) -> dict[str, torch.Tensor]:
        shape = tuple(c.numel() for c in cell_centres)
        like = cell_centres[0]
        velocity = torch.zeros(
            (*shape, len(shape)), dtype=like.dtype, device=like.device
        )
        for axis in streaming_axes:
            velocity[..., axis] = speed
        if solid is not None:
            velocity[solid] = 0.0
        return {
            "density": torch.full(shape, rho, dtype=like.dtype, device=like.device),
            "velocity": velocity,
            "temperature": torch.full(
                shape, temp, dtype=like.dtype, device=like.device
            ),
        }

    return observables


__all__ = ["ambient_observables"]
