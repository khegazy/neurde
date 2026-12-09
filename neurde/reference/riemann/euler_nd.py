# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The exact solution of a Riemann problem that is oblique to the mesh and moving.

`neurde.reference.group` imports this module. It is separate from `euler_1d` because it
reads the `RiemannIC` config and the geometry of the mesh, and `euler_1d` evaluates a
line.

The Euler equations are rotation and Galilean invariant. A problem whose two states are
uniform on either side of a plane is uniform along it. So its solution is the 1D one
(:func:`~neurde.reference.riemann.euler_1d.exact_riemann`) along the normal ``n`` of the
plane. The 1D solution is evaluated at ``xi = n . (x - x0) - (boost . n) t``, and the
velocity is ``u_n n + boost``. The solve is one `exact_riemann` call over every cell,
vectorised: a million points take about 40 ms.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from neurde.config.components.riemann import RiemannIC
from neurde.reference.riemann.euler_1d import exact_riemann


def exact_riemann_field(
    ic: RiemannIC,
    *,
    gamma: float,
    gas_constant: float,
    coordinates: Sequence[Tensor],
    lo: Sequence[float],
    length: Sequence[float],
    t: float,
) -> dict[str, Tensor]:
    """
    Evaluate the exact Riemann field of *ic* on a mesh at time *t*.

    The field is at the cell centres of the mesh that the 1-D *coordinates* span. *lo*
    and *length* are the lower corner and the extents of the domain. They place the
    plane: it passes through ``lo + interface * length`` along every axis. ``t`` must be
    positive.

    Args:
        ic: The Riemann problem: its two states, the direction of its plane, its
            interface and its boost.
        gamma: The ratio of specific heats.
        gas_constant: The specific gas constant. It converts a stated temperature to a
            pressure and gives the output temperature.
        coordinates: The cell-center coordinates along each axis, one 1-D tensor per
            axis.
        lo: The lower corner of the domain, one value per axis.
        length: The extent of the domain along each axis.
        t: The time. Must be positive.

    Returns:
        A dict with ``density``, ``pressure`` and ``temperature``, shape ``(*spatial)``,
        and ``velocity``, shape ``(*spatial, dim)``.
    """
    dim = len(coordinates)
    normal = ic.direction(dim)
    boost = ic.boost_velocity(dim)
    mesh = torch.meshgrid(*coordinates, indexing="ij")
    distance = torch.zeros_like(mesh[0])
    for a in range(dim):
        distance = distance + normal[a] * (mesh[a] - lo[a] - ic.interface * length[a])
    xi = distance - t * sum(boost[a] * normal[a] for a in range(dim))
    exact = exact_riemann(**ic.problem(gas_constant, x0=0.0), gamma=gamma, x=xi, t=t)
    assert exact is not None, "an exact Riemann field needs t > 0"
    density, normal_speed, pressure = (
        exact[name] for name in ("density", "velocity", "pressure")
    )
    velocity = torch.stack(
        [normal_speed * normal[a] + boost[a] for a in range(dim)], dim=-1
    )
    return {
        "density": density,
        "velocity": velocity,
        "pressure": pressure,
        "temperature": pressure / (density * gas_constant),
    }
