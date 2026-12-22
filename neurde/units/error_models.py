# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Error and stability models of the lattice Boltzmann method, in lattice units.

The models are separate from the grid derivation and the checks because both read them.
``optimal.py`` inverts a model to bound a lattice parameter, and ``validation.py``
evaluates it to check a run. A change to a model moves both.

Each function is one model with its source and its range of validity. A tolerance on the
quantity that a model predicts turns into a bound on a lattice parameter when the model
is inverted. Nothing here is a tuned constant. A number that is a choice, such as a
tolerance, is an argument.

The reference temperature ``theta`` gives the lattice quantities. It is ``c_s^2``, the
squared lattice sound speed, which is 1/3 for D2Q9. A model that needs the velocity set
takes its integer links and its weights.

References:
    - [@Krueger2017, Secs. 4.5.3, 4.5.4, 5.4.1, 7.2, Eq. 5.67]: the compressibility
      error (Secs. 4.5.3, 4.5.4), the bounce-back slip (Sec. 5.4.1, Eq. 5.67) and the
      parameter selection (Sec. 7.2).
    - [@Dellar2003, Sec. 2]: the compressibility error of the isothermal equilibrium
      is O(Ma^2).
    - [@Wissocq2020]: the critical Mach number sqrt(3) - 1 of a second-order
      equilibrium.
    - [@Sterling1996]: linear stability of BGK about a uniform flow.
    - [@Peng2010]: the resolution ``dx / eta_0 <= 1`` of the LBE against
      pseudo-spectral decaying turbulence.
    - [@Wang2016]: the same comparison for the DUGKS.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache

import torch

STABLE_MACH = math.sqrt(3.0) - 1.0
"""
The critical Mach number of a second-order equilibrium, ``sqrt(3) - 1``.

It holds for a lattice Boltzmann model in the low-Knudsen limit [@Wissocq2020]. Above
it the viscous stress of the model has a negative Galilean-error coefficient, and the
flow is unstable whatever the collision.
"""

_STABILITY_RTOL = 1e-9
"""
The excess of the spectral radius over 1 above which a mode counts as growing.

The conserved modes sit at 1 to rounding.
"""

_SPEED_BISECTION = 14
_TAU_BISECTION = 14
_TAU_CEILING = 2.0
"""
The time scale above which the stable speed has saturated.

The largest speed that is stable at it is the one that is stable at any larger time
scale [@Sterling1996, Sec. 3].
"""


# -- weak compressibility -------------------------------------------------------------


def lattice_mach(speed: float, theta: float) -> float:
    """
    Compute the lattice Mach number ``u / c_s`` of a speed.

    Args:
        speed: Speed, in cells per step.
        theta: Lattice reference temperature ``c_s^2``.

    Returns:
        The Mach number, dimensionless.
    """
    return speed / math.sqrt(theta)


def compressibility_error(speed: float, theta: float) -> float:
    """
    Compute the relative density variation that a flow drives through its pressure.

    For a flow at *speed* the variation is ``Ma^2 / 2``. Steady isothermal flow obeys
    Bernoulli's relation: ``p + rho u^2 / 2`` is constant with ``p = rho c_s^2``. So
    ``delta rho / rho = u^2 / (2 c_s^2)``. The error of the incompressible model is of
    this order: O(Ma^2) and independent of the grid [@Krueger2017, Sec. 4.5.4;
    @Dellar2003, Sec. 2]. The coefficient of the error of a given observable depends on
    the flow. The density variation is the part that does not.

    Args:
        speed: Speed of the flow, in cells per step.
        theta: Lattice reference temperature ``c_s^2``.

    Returns:
        The relative density variation ``delta rho / rho``, dimensionless.
    """
    return 0.5 * speed**2 / theta


def speed_for_compressibility(tolerance: float, theta: float) -> float:
    """
    Invert :func:`compressibility_error` for the speed.

    Args:
        tolerance: Accepted relative density variation of the flow, dimensionless.
        theta: Lattice reference temperature ``c_s^2``.

    Returns:
        The speed at which the compressibility error equals *tolerance*, in cells per
        step.
    """
    return math.sqrt(2.0 * tolerance * theta)


# -- stability ------------------------------------------------------------------------


def stable_speed(theta: float) -> float:
    """
    Compute the speed above which a second-order equilibrium is unstable.

    The speed is ``(sqrt(3) - 1) c_s`` [@Wissocq2020]. It is 0.4226 cells per step on
    D2Q9. Below it the stability of a collision model depends on its relaxation time,
    and :func:`bgk_stable_speed` computes that for BGK. A third-order equilibrium is not
    bounded by it.

    Args:
        theta: Lattice reference temperature ``c_s^2``.

    Returns:
        The speed, in cells per step.
    """
    return STABLE_MACH * math.sqrt(theta)


def _jacobian_of_equilibrium(
    links: torch.Tensor, weights: torch.Tensor, theta: float, velocity: torch.Tensor
) -> torch.Tensor:
    """The Jacobian ``d feq_i / d f_j`` of the second-order equilibrium."""
    # The equilibrium is about the uniform state rho = 1 with velocity *velocity*. With
    # u = j / rho it is w_i [phi_i + ((1 + a_i) c_i - u) . (c_j - u) / theta], where
    # a_i = c_i . u / theta.
    a = links @ velocity / theta
    phi = 1.0 + a + 0.5 * a**2 - 0.5 * (velocity @ velocity) / theta
    left = (1.0 + a)[:, None] * links - velocity
    right = links - velocity
    return weights[:, None] * (phi[:, None] + left @ right.T / theta)


def _mode_grid(dim: int, count: int) -> torch.Tensor:
    """The wavenumbers ``(n, dim)`` of the first Brillouin zone, up to ``k -> -k``."""
    # The conjugate symmetry k -> -k leaves the moduli of the eigenvalues alone. The first
    # axis runs over [0, pi] and the others over [-pi, pi].
    axes = [torch.linspace(0.0, math.pi, count, dtype=torch.float64)]
    axes += [torch.linspace(-math.pi, math.pi, 2 * count - 1, dtype=torch.float64)] * (
        dim - 1
    )
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([m.reshape(-1) for m in mesh], dim=1)


def _default_mode_count(dim: int) -> int:
    """The wavenumber samples per axis for a lattice of dimension *dim*."""
    # The peaks of the growth rate are sharp near tau = 1/2 [@Sterling1996, Fig. 1]. So a
    # plane is sampled finely and a volume as finely as its cost allows.
    return {1: 256, 2: 64}.get(dim, 12)


@cache
def _links_and_weights(
    links: tuple[tuple[int, ...], ...], weights: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(links, dtype=torch.float64),
        torch.tensor(weights, dtype=torch.float64),
    )


def bgk_is_stable(
    links: Sequence[Sequence[int]],
    weights: Sequence[float],
    theta: float,
    tau: float,
    velocity: Sequence[float],
    *,
    modes: int | None = None,
) -> bool:
    """
    Tell whether BGK is linearly stable about a uniform flow.

    The collision is BGK on the velocity set (*links*, *weights*) with a second-order
    equilibrium. Each Fourier mode ``k`` advances by ``S(k) [(1 - 1/tau) I + J / tau]``.
    ``S`` is the matrix of the streaming phases and ``J`` is the Jacobian of the
    equilibrium. The flow is stable when no eigenvalue of any mode has modulus above 1
    [@Sterling1996]. The condition is necessary. Boundaries and nonlinear growth
    destabilize a flow that it admits.

    Args:
        links: Integer link vectors of the velocity set, one row of ``dim`` entries for
            each population.
        weights: Quadrature weight of each population.
        theta: Lattice reference temperature ``c_s^2``.
        tau: Relaxation time, in lattice units.
        velocity: Velocity of the uniform flow, ``dim`` entries, in cells per step.
        modes: Wavenumber samples per axis. None takes 256 in 1D, 64 in 2D and 12 in 3D.

    Returns:
        True when no sampled mode has an eigenvalue of modulus above ``1 + 1e-9``.
    """
    stencil, weight = _links_and_weights(
        tuple(tuple(int(c) for c in link) for link in links),
        tuple(float(w) for w in weights),
    )
    u = torch.tensor(velocity, dtype=torch.float64)
    jacobian = _jacobian_of_equilibrium(stencil, weight, theta, u)
    step = (1.0 - 1.0 / tau) * torch.eye(len(weight), dtype=torch.float64) + (
        jacobian / tau
    )
    k = _mode_grid(stencil.shape[1], modes or _default_mode_count(stencil.shape[1]))
    phase = torch.exp(-1j * (k @ stencil.T))
    matrices = phase[:, :, None] * step.to(torch.complex128)[None]
    radius = torch.linalg.eigvals(matrices).abs().amax()
    return bool(radius <= 1.0 + _STABILITY_RTOL)


def _directions(dim: int) -> list[list[float]]:
    """The unit directions of a uniform flow that are the extremes."""
    # Along an axis, and along the diagonals of every sub-cube. The symmetry of a cubic
    # lattice makes these the extremes.
    return [
        [1.0 / math.sqrt(count) if axis < count else 0.0 for axis in range(dim)]
        for count in range(1, dim + 1)
    ]


@cache
def _bgk_stable_along_extremes(
    links: tuple[tuple[int, ...], ...],
    weights: tuple[float, ...],
    theta: float,
    tau: float,
    speed: float,
    modes: int | None,
) -> bool:
    """Evaluate :func:`bgk_stable_at` on hashable arguments, so a repeat is free."""
    return all(
        bgk_is_stable(
            links,
            weights,
            theta,
            tau,
            [speed * component for component in direction],
            modes=modes,
        )
        for direction in _directions(len(links[0]))
    )


def bgk_stable_at(
    links: Sequence[Sequence[int]],
    weights: Sequence[float],
    theta: float,
    tau: float,
    speed: float,
    *,
    modes: int | None = None,
) -> bool:
    """
    Tell whether BGK is stable at a time scale for a flow of a given speed.

    The flow has *speed*, in cells per step, along each axis and each diagonal of the
    sub-cubes. They are the extreme directions of a cubic lattice. Each direction is
    one call of :func:`bgk_is_stable`, so a check of one time scale costs a few
    thousand small eigenvalue problems, and the search of
    :func:`bgk_min_time_scale` costs 15 times that. A call with the same arguments
    returns a stored result.

    Args:
        links: Integer link vectors of the velocity set, one row of ``dim`` entries for
            each population.
        weights: Quadrature weight of each population.
        theta: Lattice reference temperature ``c_s^2``.
        tau: Relaxation time, in lattice units.
        speed: Speed of the flow, in cells per step.
        modes: Wavenumber samples per axis, as in :func:`bgk_is_stable`.

    Returns:
        True when :func:`bgk_is_stable` holds in every extreme direction.
    """
    return _bgk_stable_along_extremes(
        tuple(tuple(int(c) for c in link) for link in links),
        tuple(float(w) for w in weights),
        theta,
        tau,
        speed,
        modes,
    )


def bgk_stable_speed(
    links: Sequence[Sequence[int]],
    weights: Sequence[float],
    theta: float,
    tau: float,
    *,
    modes: int | None = None,
) -> float:
    """
    Compute the largest speed at which BGK is stable in every flow direction.

    The speed is the largest one, in cells per step, at which :func:`bgk_is_stable`
    holds in every direction of the flow at relaxation time *tau*. The directions are
    the axes and the diagonals of every sub-cube. The speed rises from zero at
    ``tau = 1/2`` to :func:`stable_speed` and stays there ([@Sterling1996, Fig. 3], 0.42
    on D2Q9). A bisection of 14 steps over ``[0, 1.5 * stable_speed]`` finds it. The
    function returns the upper end when the flow is stable there.

    Args:
        links: Integer link vectors of the velocity set, one row of ``dim`` entries for
            each population.
        weights: Quadrature weight of each population.
        theta: Lattice reference temperature ``c_s^2``.
        tau: Relaxation time, in lattice units.
        modes: Wavenumber samples per axis, as in :func:`bgk_is_stable`.

    Returns:
        The stable speed, in cells per step.
    """
    directions = _directions(len(links[0]))

    def stable(speed: float) -> bool:
        return all(
            bgk_is_stable(
                links,
                weights,
                theta,
                tau,
                [speed * component for component in direction],
                modes=modes,
            )
            for direction in directions
        )

    low, high = 0.0, stable_speed(theta) * 1.5
    if stable(high):
        return high
    for _ in range(_SPEED_BISECTION):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if stable(middle) else (low, middle)
    return low


def bgk_min_time_scale(
    links: Sequence[Sequence[int]],
    weights: Sequence[float],
    theta: float,
    speed: float,
    *,
    modes: int | None = None,
) -> float:
    """
    Compute the least time scale at which BGK is stable at a speed.

    The flow has *speed*, in cells per step, in every direction. The function is the
    inverse of :func:`bgk_stable_speed`, and its result is above ``1/2``. A bisection of
    14 steps over ``[1/2, 2]`` finds it. A speed above :func:`stable_speed` is not
    stable at ``tau = 2``, and no time scale stabilizes it.

    Args:
        links: Integer link vectors of the velocity set, one row of ``dim`` entries for
            each population.
        weights: Quadrature weight of each population.
        theta: Lattice reference temperature ``c_s^2``.
        speed: Speed of the flow, in cells per step.
        modes: Wavenumber samples per axis, as in :func:`bgk_is_stable`.

    Returns:
        The least stable time scale, in lattice units.

    Raises:
        ValueError: If the flow is not stable at ``tau = 2``, the ceiling of the search.
    """

    def stable(tau: float) -> bool:
        return bgk_stable_at(links, weights, theta, tau, speed, modes=modes)

    if not stable(_TAU_CEILING):
        raise ValueError(
            f"a speed of {speed:.4g} cells per step is above the stable speed "
            f"{stable_speed(theta):.4g} of a second-order equilibrium: no time "
            "scale stabilizes it. Lower the Mach number, or use a collision whose "
            "equilibrium is of higher order."
        )
    low, high = 0.5, _TAU_CEILING
    for _ in range(_TAU_BISECTION):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if stable(middle) else (middle, high)
    return high


# -- walls ----------------------------------------------------------------------------


def bounce_back_slip(tau: float, width: float) -> float:
    """
    Compute the no-slip error of halfway bounce-back with BGK.

    The error is the slip velocity over the centreline velocity of a plane channel
    *width* cells wide. The closure of the rule reads
    ``u_w = u + dx/2 u' + (2/3 (tau - 1/2)^2 - 1/8) dx^2 u''`` against the Taylor
    expansion to the wall, ``dx^2/8 u''`` [@Krueger2017, Eq. 5.67]. A parabolic profile
    has ``u'' = -8 U_c / L^2``. So ``u_slip / U_c = (16 Lambda / 3 - 1) / N^2`` with
    ``Lambda = (tau - 1/2)^2``. It vanishes at ``tau = 1/2 + sqrt(3/16)`` and is second
    order in the grid otherwise. It is valid for a wall aligned with the lattice, at the
    midpoint of its links. A D2Q9 BGK Poiseuille run checks it.

    Args:
        tau: Relaxation time, in lattice units.
        width: Width of the channel, in cells.

    Returns:
        The slip velocity over the centreline velocity, dimensionless.
    """
    return (16.0 * (tau - 0.5) ** 2 / 3.0 - 1.0) / width**2


# -- turbulence -----------------------------------------------------------------------


def kolmogorov_points(reynolds: float, spacing: float) -> float:
    """
    Compute the cells across the integral length that resolve the Kolmogorov length.

    The grid spacing is *spacing* times the Kolmogorov length, so the result is
    ``Re^(3/4) / spacing``. For ``spacing = 1``
    (:data:`~neurde.constants.KOLMOGOROV_SPACING`) the lattice Boltzmann equation
    reproduces the low-order statistics of decaying isotropic turbulence of a
    pseudo-spectral reference to within 5 %. A pseudo-spectral method needs ``2.1``
    [@Peng2010, Eqs. 28-29] and the DUGKS needs ``0.7``. For the DUGKS,
    ``k_max eta > 3`` is ``dx / eta < 2 pi / 9`` for ``k_max = N / 3`` on a box of side
    ``2 pi`` [@Wang2016]. The criterion is a measured one, for the MRT collision on
    D3Q19.

    Args:
        reynolds: Reynolds number of the flow, on its integral length.
        spacing: Grid spacing over the Kolmogorov length, ``dx / eta``.

    Returns:
        The number of cells across the integral length.
    """
    return 1.0 / (spacing * kolmogorov_ratio(reynolds))


def kolmogorov_ratio(reynolds: float) -> float:
    """
    Compute the Kolmogorov length over the integral length of a turbulent flow.

    The ratio is ``eta / L = Re^(-3/4)``. It follows from
    ``eta = (nu^3 / epsilon)^(1/4)`` with the dissipation rate of order
    ``epsilon = U^3 / L``. The coefficient of a given flow is of order one.

    Args:
        reynolds: Reynolds number of the flow, on its integral length.

    Returns:
        The ratio ``eta / L``, dimensionless.
    """
    return reynolds**-0.75
