# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The exact solution of Shu's isentropic vortex carried by a uniform flow.

The initial condition of the vortex (`neurde.initialization.vortex`) and the reference
overlay (`neurde.reference.group`) both import this module, so the two share one formula.

Let ``theta = 1 - (gamma - 1) beta^2 / (8 gamma pi^2) e^(1 - r^2)``, with ``r`` the
distance from the vortex center in cores. In the frame of the flow, the vortex is the
steady, smooth solution of the Euler equations::

    rho = rho_inf theta^(1 / (gamma - 1)),  p = p_inf theta^(gamma / (gamma - 1)),
    u = boost + (beta a / 2 pi) e^((1 - r^2) / 2) (-dy, dx) / radius,
    a^2 = p_inf / rho_inf.

In the lab frame, the field is that solution carried at ``boost``. It comes back to
itself after a period of the box. The domain is periodic, and a displacement is wrapped
to its nearest image. The Gaussian tail is 1e-11 at five cores.

References:
- [@Hu1999, Example 3.3]: the isentropic vortex.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from neurde.config.components.vortex import IsentropicVortexIC


def isentropic_vortex(
    ic: IsentropicVortexIC,
    *,
    gamma: float,
    coordinates: Sequence[Tensor],
    lo: Sequence[float],
    length: Sequence[float],
    t: float,
) -> dict[str, Tensor]:
    """
    Evaluate the isentropic vortex on a mesh at time *t*.

    The mesh is the product of the 1-D *coordinates*, with at least two axes. *lo* and
    *length* place the center and wrap the displacement. ``ic.density`` and
    ``ic.pressure`` must be set.

    Args:
        ic: The vortex parameters. The center is a fraction of the box. The others are
            the core radius, the strength ``beta``, the boost velocity, and the density
            and pressure at infinity.
        gamma: The ratio of specific heats.
        coordinates: The cell-center coordinates along each axis, one 1-D tensor per
            axis.
        lo: The lower corner of the domain, one value per axis.
        length: The extent of the domain along each axis.
        t: The time, in the units of the coordinates and the boost.

    Returns:
        A dict with ``density`` and ``pressure``, shape ``(*spatial)``, and
        ``velocity``, shape ``(*spatial, dim)``.
    """
    assert ic.density is not None and ic.pressure is not None
    dim = len(coordinates)
    boost = ic.boost + (0.0,) * (dim - len(ic.boost))
    mesh = torch.meshgrid(*coordinates, indexing="ij")

    def displacement(axis: int) -> Tensor:
        """From the vortex's centre (carried by the flow) to the cell, nearest image."""
        centre = lo[axis] + ic.center[axis] * length[axis] + boost[axis] * t
        offset = mesh[axis] - centre
        return offset - length[axis] * torch.round(offset / length[axis])

    dx, dy = displacement(0), displacement(1)
    r2 = (dx * dx + dy * dy) / (ic.radius * ic.radius)
    decay = torch.exp(0.5 * (1.0 - r2))
    sound = math.sqrt(ic.pressure / ic.density)
    swirl = ic.strength * sound / (2.0 * math.pi) * decay / ic.radius
    theta = 1.0 - (gamma - 1.0) * ic.strength**2 / (8.0 * gamma * math.pi**2) * decay**2
    velocity = [boost[0] - swirl * dy, boost[1] + swirl * dx]
    velocity += [torch.full_like(dx, boost[a]) for a in range(2, dim)]
    return {
        "density": ic.density * theta ** (1.0 / (gamma - 1.0)),
        "velocity": torch.stack(velocity, dim=-1),
        "pressure": ic.pressure * theta ** (gamma / (gamma - 1.0)),
    }
