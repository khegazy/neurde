# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flags of the cells that hold a discontinuity along an axis, for the THINC step.

The flags come once per cell from its observables. They drive the tanh step of
:class:`~neurde.solver.finite_volume.reconstruction.schemes.ThincReconstruction`. A population is no
characteristic variable, and the criterion costs ten TENO selections for each cell and quantity.
So the criterion runs on the density and the pressure. A cell is flagged if it holds a
discontinuity of either. The transport hands the flag to the reconstruction of every population
of the cell. [@Takagi2023] applies the criterion to the
characteristic variables of the Euler equations.

The velocity is left out. With the velocity, the error of the Lax tube is 45 % larger than without
a step. In the semi-Lagrangian read with the density alone, it is 54 % larger. With the density
and the pressure, it is the same as without a step, and the Sod tube gains as much. The cost is
that a jump of the velocity alone, a vortex sheet, gets no step.

The file is separate because the DUGKS face pass and the semi-Lagrangian flux reader both import
it. A merge into either one would make the other depend on that one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from neurde.utils.layout import spatial_axis
from neurde.utils.tensor import read_offset

if TYPE_CHECKING:
    from neurde.solver.finite_volume.reconstruction.schemes import ThincReconstruction

Tensor = torch.Tensor


def discontinuity_flags(
    reconstruction: ThincReconstruction,
    observables: Mapping[str, Tensor],
    axis: int,
    *,
    mass_observable: str,
    periodic: bool,
    solid: Tensor | None = None,
) -> Tensor:
    """
    Flag the cells that hold a discontinuity of the mass or the pressure along *axis*.

    The pressure is the product of the *mass_observable* and the temperature.
    The ends of the axis continue by the other end if *periodic* is true. Otherwise they
    continue by the end cell. A cell whose criterion reads a solid cell is not flagged, because
    the observables of a solid cell are no state of the gas. That cell takes the polynomial.

    Args:
        reconstruction: The THINC scheme that holds the criterion and its detection radius.
        observables: The observables by name, each of shape ``(B, components, *spatial)``. It must
            hold *mass_observable* and ``"temperature"``. The criterion reads component 0 of both.
        axis: The spatial axis, ``0`` for x.
        mass_observable: The name of the density observable in *observables*.
        periodic: Whether the ends of the axis continue by the other end.
        solid: The solid cells, shape ``(*spatial)``. ``None`` means no solid cell.

    Returns:
        The boolean flags, shape ``(B, 1, *spatial)``. A cell that holds a discontinuity is true.
    """
    density = observables[mass_observable][:, 0]
    values = torch.stack([density, density * observables["temperature"][:, 0]])
    held = reconstruction.discontinuities(
        values,
        spatial_axis(axis),
        periodic=periodic,
        range_dims=tuple(range(2, values.ndim)),
    ).any(dim=0)
    if solid is not None:
        offset = [0] * solid.ndim
        near = solid
        for k in range(1, reconstruction.detection_radius + 1):
            for sign in (-k, k):
                offset[axis] = sign
                near = near | read_offset(solid, offset, False)
        held = held & ~near
    return held.unsqueeze(1)


def along_populations(flag: Tensor, populations: Tensor) -> Tensor:
    """
    Shape a flag to broadcast against a population tensor.

    The population has axes between its node axis and its space, the components of a vector
    population. The result holds them as ones.

    Args:
        flag: The flags, shape ``(B, 1, *spatial)``.
        populations: A population tensor, shape ``(B, nodes, *components, *spatial)``.

    Returns:
        The flag, shape ``(B, 1, *ones, *spatial)``, with one ``1`` for each component axis.
    """
    return flag.reshape(
        flag.shape[0], 1, *(1,) * (populations.ndim - flag.ndim), *flag.shape[2:]
    )
