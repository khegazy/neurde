# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute the kernels of the shifted-equilibrium shallow-water model.

The module holds the product-form equilibrium, the reference pressure, the stability limits
of the pressure splits and the ghost degree of its derivative at an open face. The kernels
follow [@Hosseini2025].

The kernels are a separate file, so that the physics, the grid optimizer and the
equilibrium closures import them without importing each other. The optimizer reads
``max_stable_celerity`` without the physics.

References:
    - [@Hosseini2025]: ``Psi`` is Eq. 16, the product form is Eqs. 22 and 27, the
      derivative is Eqs. 51 and 53, and the reference pressure is Eqs. 28 and 29.
"""

from __future__ import annotations

import torch
from torch import Tensor

OPEN_FACE_GHOST_DEGREE = 2
"""
The degree of the ghost that the five-point derivative reads past an open face.

The degree 2 is the lowest that keeps the derivative at the face cell second order, as
it is in the bulk. The repeated face cell, degree 0, leaves an error of order one there.
The linear ghost, degree 1, leaves an error of first order.
"""


def reference_bulk_viscosity_ratio(split: str, dim: int) -> float:
    """
    Return the ratio ``eta_0 / nu`` of a pressure *split* in *dim* dimensions.

    The formula is [@Hosseini2025, Eq. 36], ``(D + 2) / D - d ln P0 / d ln h``. The derivative
    ``d ln P0 / d ln h`` is 1 for ``P0 = theta_0 h`` (``lattice``) and 2 for ``P0 = P``
    (``hydrostatic``). The ratio is ``2 / D`` for ``lattice`` and ``(2 - D) / D`` for
    ``hydrostatic``. In two dimensions these are 1 and 0.

    Args:
        split: The pressure split, ``lattice`` or ``hydrostatic``.
        dim: The number of spatial dimensions.

    Returns:
        The ratio ``eta_0 / nu``.
    """
    return (dim + 2) / dim - {"lattice": 1.0, "hydrostatic": 2.0}[split]


_HYDROSTATIC_CELERITY_BY_TAU = (
    (0.52, 0.55),
    (0.55, 0.7),
    (0.6, 0.75),
    (0.7, 0.8),
    (0.8, 0.9),
    (0.95, 1.0),
)
"""
The pairs ``(tau_min, celerity)`` for the ``hydrostatic`` split.

The celerity ``sqrt(g h)`` is the value below which ``hydrostatic`` was linearly stable
from ``tau_min`` up. It is one notch under the last stable value found at each ``tau``.
"""


def max_stable_celerity(split: str, tau: float, speed: float = 0.0) -> float:
    """
    Return the gravity-wave celerity below which *split* is linearly stable.

    The celerity is ``sqrt(g h)``, in cells per step. The limit holds at relaxation time *tau* in
    a flow of speed *speed*.

    For ``lattice`` the limit is 1.0 at every ``tau`` and speed. The exact boundary is 1.1 to 1.2
    at ``tau`` of 0.505, 0.52, 0.6 and 0.95. The value ``c = 1.0`` held ``u = 0.3``.

    ``hydrostatic`` depends strongly on ``tau``. It loses the flow speed one for one, so the limit
    is ``c + |u|`` below the table. At rest the boundary is 0.45 to 0.5 at ``tau = 0.505`` and
    0.51, 0.62 to 0.65 at 0.52, 0.75 to 0.8 at 0.55, 0.82 to 0.85 at 0.6, 0.85 to 0.9 at 0.7,
    0.95 to 1.0 at 0.8 and 1.0 to 1.05 at 0.95. Below 0.52 the limit is 0.4. In a flow the
    cases ``(tau, c, u)`` of (0.6, 0.75, 0.1) and (0.95, 0.8, 0.1) held. The cases (0.6, 0.8, 0.1),
    (0.95, 0.9, 0.1) and (0.95, 0.8, 0.2) grew. The sum is a conservative rule and not the
    boundary. The table sits one notch under the last stable value.

    The values come from two sources. One is the largest ``|lambda|`` of the exact linearized
    step over every mode of a 24 x 24 box, which reproduces the nonlinear thresholds. The other
    is 400-step noise runs on 32 x 32 (``docs/kinetic-theory/shallow.qmd``, "The stability
    envelope"). The limit is a scan at the tested values and not a proof for others.

    Args:
        split: The pressure split, ``lattice`` or ``hydrostatic``.
        tau: The relaxation time.
        speed: The flow speed, in cells per step.

    Returns:
        The celerity limit, in cells per step.
    """
    if split == "lattice":
        return 1.0
    limit = 0.4
    for tau_min, celerity in _HYDROSTATIC_CELERITY_BY_TAU:
        if tau >= tau_min:
            limit = celerity
    return limit - abs(speed)


def max_stable_speed(split: str, celerity: float, tau: float) -> float:
    """
    Return the flow speed below which *split* is linearly stable.

    The speed is in cells per step. The limit holds at wave speed *celerity* and relaxation time
    *tau*.

    For ``lattice`` the limit is 0.2. The exact boundary is 0.25 to 0.3, because ``u = 0.3`` grows
    by 2e-3 to 9e-3 per step. This holds whatever ``c`` (0.2, 0.6) and ``tau`` (0.505 to 0.95).

    For ``hydrostatic`` the limit is ``min(g h / 2, tau - 1/2, 0.1)``. Two limits were measured
    separately, and the third value is a cap:

    - ``|u| > g h / 2``: the equilibrium temperature ``P0 / h = g h / 2`` sits far below
      ``theta_0``. Then ``Psi(-1) = (zeta - xi) / 2`` with ``zeta = g h / 2 + u²`` goes negative.
      The values 0.03 were stable and 0.05 unstable at ``c = 0.2``. The values 0.12 and 0.15 were
      the pair at ``c = 0.4``.
    - ``|u| > tau - 1/2``: ``Phi`` cancels against a viscosity ``nu`` that is small beside
      ``theta_0``. At ``tau = 0.505`` the case is unstable at 0.01. At 0.52 it is stable to 0.02
      and unstable at 0.03. At 0.55 it is stable to 0.05 and unstable at 0.1. At 0.6 it is stable
      to 0.1.
    - 0.1 is the largest speed tried at ``tau`` of 0.6 and 0.95. At ``tau = 0.95`` the speed 0.2
      held at ``c = 0.4`` and failed at ``c = 0.8``.

    Args:
        split: The pressure split, ``lattice`` or ``hydrostatic``.
        celerity: The wave speed ``sqrt(g h)``, in cells per step.
        tau: The relaxation time.

    Returns:
        The speed limit, in cells per step.
    """
    if split == "lattice":
        return 0.2
    return max(min(0.5 * celerity**2, tau - 0.5, 0.1), 0.0)


def reference_pressure_over_height(
    split: str, height: Tensor, gravity: Tensor | float, theta0: float
) -> Tensor:
    """
    Return ``P0 / h`` for *split*, which is ``theta_0`` or ``g h / 2``.

    Args:
        split: The pressure split, ``lattice`` or ``hydrostatic``.
        height: The depth ``h``.
        gravity: The gravitational acceleration ``g``.
        theta0: The lattice variance ``theta_0``.

    Returns:
        ``P0 / h``, shaped like ``height``.

    Raises:
        ValueError: If ``split`` is neither ``lattice`` nor ``hydrostatic``.
    """
    if split == "lattice":
        return torch.full_like(height, theta0)
    if split == "hydrostatic":
        return 0.5 * gravity * height
    raise ValueError(
        f"pressure_split must be 'lattice' or 'hydrostatic'; got {split!r}"
    )


def product_form(height: Tensor, xi: Tensor, zeta: Tensor, links: Tensor) -> Tensor:
    """
    Return the equilibrium of every D2Q9 link.

    The equilibrium is ``h Psi(c_x, xi_x, zeta_x) Psi(c_y, xi_y, zeta_y)``. The factor is
    ``Psi(c, xi, zeta) = 1 - c² + ½ [(3c² - 2) zeta + c xi]``. It has these moments:
    ``sum f = h``, ``sum c f = h xi`` and ``sum c_a² f = h zeta_a``. Also
    ``sum c_a c_b f = h xi_a xi_b`` for ``a ≠ b``.

    Args:
        height: The depth ``h``, shape ``(B, 1, *s)``.
        xi: The velocity moment ``xi``, shape ``(B, D, *s)``.
        zeta: The second moment ``zeta``, shape ``(B, D, *s)``.
        links: The unshifted integer links, shape ``(Q, D)``.

    Returns:
        The population, shape ``(B, Q, *s)``.
    """
    q, dim = links.shape
    c = links.to(xi).view(1, q, dim, *([1] * (xi.ndim - 2)))
    c2 = c * c
    psi = 1 - c2 + 0.5 * ((3 * c2 - 2) * zeta.unsqueeze(1) + c * xi.unsqueeze(1))
    return height * psi.prod(dim=2)
