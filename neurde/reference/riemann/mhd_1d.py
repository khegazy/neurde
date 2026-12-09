# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Exact 1D Riemann solution of ideal MHD with a normal field, for an ideal gas.

The module is the exact reference of the shock tubes of ideal MHD. It is a file of its own
because the solution has up to seven waves, and the Euler solution of `euler_1d` has
three. The solution is the regular one of [@Torrilhon2002]: fast and slow shocks, fast and
slow rarefaction fans, two rotational discontinuities and the contact. A shock is regular
when its characteristics run into it as in a Lax shock. The fields are in the units of the
case: the permeability is absorbed into the field, so the magnetic pressure is ``B**2 / 2``
and the Alfvén speed is ``B / sqrt(rho)``.

**Unknowns.** Each side of the contact has a path variable for its fast wave and one for
its slow wave. The two sides share the angle of the transverse field after the rotation of
the Alfvén waves. The problem has five unknowns. A fast wave is a shock for a positive
strength and a fan for a negative one, and so is a slow wave. A shock leaves the
transverse field on its line, and so does a fan. The pressure, the normal velocity, the
size and the direction of the transverse field and the transverse velocity are continuous
at the contact. Five of those conditions are independent, and Newton's method solves them
from a few starts. A continuation from the trivial problem, in which the right state is the
left state, covers the problems that those starts miss.

**Waves.** A shock obeys the Rankine-Hugoniot conditions in the frame of the shock. The
fast shock is a root of a cubic in the field behind it, and the slow shock is a root of a
quadratic in its compression [@Torrilhon2002, Sec. 4 and Appendices A and B]. A fan is
the integral curve of an eigenvector of the primitive system with ``rho = rho_0 e**-s``
and ``p = p_0 e**(-gamma s)``. Its ordinary differential equations are solved to
``ODE_TOLERANCE`` [@Torrilhon2002, Sec. 5].

**What the solver does not do.** It does not compute an intermediate shock, a switch-on or
switch-off wave, a compound wave or a state with no normal field. It raises
`MhdRiemannError` for a problem that needs one, and for a problem on which Newton's method
does not converge. A coplanar problem, whose transverse fields point in opposite
directions, can have more than one solution, and the others have non-regular waves
[@Torrilhon2003]. The Brio-Wu problem is coplanar. Its regular solution has an Alfvén
wave on the left that turns the transverse field by half a turn. A non-regular solution
is the one that numerical schemes show for that problem [@Takahashi2013].

References:
- [@Torrilhon2002]: the path variables, the fast cubic, the slow quadratic and the fans
- [@Torrilhon2003]: the non-uniqueness of the Riemann problem in the coplanar case
- [@Takahashi2013]: the non-regular solutions of the Brio-Wu problem
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import torch
from scipy.integrate import OdeSolution, solve_ivp
from scipy.optimize import brentq, root
from torch import Tensor

ODE_TOLERANCE = 1e-12
"""The relative and absolute tolerance of the fan equations."""

RESIDUAL_TOLERANCE = 1e-11
"""The largest residual of the five continuity conditions in the scaled problem."""

FIELD_FLOOR = 1e-6
"""
The smallest transverse field, as a fraction of the square root of the pressure.

Below it the direction of the transverse field is not defined well enough to rotate it.
"""

SAFETY_MARGIN = 1e-6
"""The relative distance that a slow shock keeps from the end of its regular branch."""

type WaveKind = Literal[
    "fast_shock", "fast_fan", "rotation", "slow_shock", "slow_fan", "contact"
]


class MhdRiemannError(RuntimeError):
    """
    The problem is outside the solver, or Newton's method did not converge.

    The module doc lists what the solver refuses.
    """


class MhdState(NamedTuple):
    """
    One side of an MHD Riemann problem.

    Attributes:
        density: The density. Must be positive.
        velocity: The velocity ``(u, v, w)``, with ``u`` along the normal.
        transverse_field: The transverse field ``(By, Bz)`` in the units of the case.
        pressure: The gas pressure. Must be positive.
    """

    density: float
    velocity: tuple[float, float, float]
    transverse_field: tuple[float, float]
    pressure: float


@dataclass(frozen=True)
class _Half:
    """One state of a half solution: the transverse field is its size and its angle."""

    rho: float
    u: float
    p: float
    b: float
    phi: float
    vt: tuple[float, float]

    def direction(self) -> tuple[float, float]:
        return math.cos(self.phi), math.sin(self.phi)


@dataclass(frozen=True)
class _Fan:
    """The dense solution of a fan and what turns it into states."""

    family: Literal["fast", "slow"]
    sigma: int
    up: _Half
    parameter: float
    solution: OdeSolution


@dataclass(frozen=True)
class _Wave:
    """A wave in the order of the speeds: its speed range and the states beside it."""

    kind: WaveKind
    speed_low: float
    speed_high: float
    left: _Half
    right: _Half
    fan: _Fan | None = None


class _BranchError(Exception):
    """A path variable left the regular branch of its wave."""


def _speeds[T: (float, np.ndarray)](
    rho: T, p: T, b: T, bn: float, gamma: float
) -> tuple[T, T, T]:
    """
    Return the fast, Alfvén and slow speeds.

    The slow speed is ``a c_A / c_f``, which avoids the cancellation.

    Args:
        rho: The density.
        p: The gas pressure.
        b: The size of the transverse field.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The fast, Alfvén and slow speeds, shaped like *rho*.
    """
    a2 = gamma * p / rho
    ca2 = bn * bn / rho
    total = ca2 + b * b / rho
    cf2 = 0.5 * (
        a2 + total + np.sqrt(np.maximum((a2 + total) ** 2 - 4.0 * a2 * ca2, 0.0))
    )
    return np.sqrt(cf2), np.sqrt(ca2) + 0.0 * rho, np.sqrt(a2 * ca2 / cf2)


def _fast_cubic_root(a: float, bsq: float, x: float, d: float, gamma: float) -> float:
    """
    Return the transverse field behind a fast shock of ``x = gamma M**2``.

    The field is dimensionless: the transverse field over the root of the pressure ahead of
    the shock. The Hugoniot conditions give a cubic in it, after the factor ``y - a`` that
    the trivial solution contributes. The fast shock is the largest root with a pressure
    that is not negative.

    Args:
        a: The transverse field ahead of the shock.
        bsq: The square of the normal field.
        x: ``gamma M**2``, with ``M`` the Mach number of the flow into the shock.
        d: ``x - bsq``.
        gamma: The ratio of specific heats.

    Returns:
        The field behind the shock.

    Raises:
        _BranchError: If the cubic has no root with a pressure that is not negative.
    """
    coefficients = (
        2.0 * a * d * d * (gamma + 1.0),
        -2.0 * d * (a * a * gamma + d * gamma + d - 2.0 * x + 2.0 * gamma),
        2.0 * a * (d * (gamma - 1.0) - x),
        -2.0 * bsq,
    )

    def cubic(y: float) -> float:
        return float(np.polynomial.polynomial.polyval(y, coefficients))

    high = math.sqrt(a * a + 2.0 * (1.0 + x)) * (1.0 + 1e-12)
    c0, c1, c2, c3 = coefficients
    discriminant = c2 * c2 - 3.0 * c3 * c1
    edges = [1e-300, high]
    if discriminant > 0.0 and c3 != 0.0:
        edges += [
            point
            for point in (
                (-c2 - math.sqrt(discriminant)) / (3.0 * c3),
                (-c2 + math.sqrt(discriminant)) / (3.0 * c3),
            )
            if edges[0] < point < high
        ]
    edges.sort()
    for low, up in zip(reversed(edges[:-1]), reversed(edges[1:]), strict=True):
        if cubic(up) == 0.0:
            return up
        if cubic(low) * cubic(up) < 0.0:
            return brentq(cubic, low, up, xtol=1e-300, rtol=4 * np.finfo(float).eps)
    raise _BranchError("the fast shock has no root of the Hugoniot cubic")


def _fast_shock(
    up: _Half, strength: float, sigma: int, bn: float, gamma: float
) -> tuple[_Half, float]:
    """
    Return the state behind a fast shock and the speed of the shock.

    The strength is ``sqrt(D) - sqrt(D_f)`` with ``D = gamma (M**2 - c_A**2 / a**2)``, the
    Mach number ``M`` of the flow into the shock and ``D_f`` its value at the fast speed.
    The strength is zero at the fast speed and grows with the speed.

    Args:
        up: The state in front of the shock.
        strength: The strength, not negative.
        sigma: ``-1`` for a shock that moves to the left, ``+1`` to the right.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The state behind the shock and the speed of the shock.
    """
    root_p = math.sqrt(up.p)
    a, bsq = up.b / root_p, (bn / root_p) ** 2
    a0 = math.sqrt(gamma * up.p / up.rho)
    cf, ca, cs = _speeds(up.rho, up.p, up.b, bn, gamma)
    if ca > a0:
        spread = ca * ca * up.b * up.b / (up.rho * (ca * ca - cs * cs))
    else:
        spread = cf * cf - ca * ca
    d = (math.sqrt(gamma * spread / (a0 * a0)) + strength) ** 2
    x = bsq + d
    mach = math.sqrt(x / gamma)
    y = _fast_cubic_root(a, bsq, x, d, gamma)
    compression = d * (y - a) / (x * y)
    pressure_ratio = 1.0 + x * compression - 0.5 * (y * y - a * a)
    b1 = y * root_p
    coupling = -sigma * bn / (up.rho * a0 * mach)
    ex, ey = up.direction()
    down = _Half(
        up.rho / (1.0 - compression),
        up.u + sigma * a0 * mach * compression,
        up.p * pressure_ratio,
        b1,
        up.phi,
        (
            up.vt[0] + coupling * (b1 - up.b) * ex,
            up.vt[1] + coupling * (b1 - up.b) * ey,
        ),
    )
    return down, up.u + sigma * a0 * mach


def _slow_compression(
    drop: float, a: float, bsq: float, gamma: float
) -> tuple[float, float]:
    """
    Return ``(v, x)`` behind a slow shock that lowers the field by *drop*.

    ``v`` is the volume behind the shock over the volume ahead, and ``x = gamma M**2``.
    The Hugoniot conditions give a quadratic in the compression ``(1 - v) / drop``, and the
    compressive root is the positive one.

    Args:
        drop: The fall of the dimensionless transverse field, positive.
        a: The dimensionless transverse field ahead of the shock.
        bsq: The square of the dimensionless normal field.
        gamma: The ratio of specific heats.

    Returns:
        The volume ratio and ``gamma M**2``.

    Raises:
        _BranchError: If the drop is beyond the end of the regular slow branch.
    """
    g = gamma
    quadratic = (
        a * a * drop * (g + 1.0)
        - a * drop**2 * (g + 2.0)
        + 2.0 * a * g
        + bsq * drop * (g + 1.0)
        + drop**3
        - 2.0 * drop * g,
        -(2.0 * a * a - a * drop * (g + 4.0) + 2.0 * bsq + 2.0 * drop**2 - 2.0 * g),
        -(2.0 * a - drop),
    )
    lead, middle, last = quadratic
    if not (lead > 0.0 and last < 0.0):
        raise _BranchError("the slow shock is beyond the regular branch")
    spread = math.sqrt(middle * middle - 4.0 * lead * last)
    z = (
        (-middle + spread) / (2.0 * lead)
        if middle <= 0.0
        else 2.0 * -last / (middle + spread)
    )
    return 1.0 - drop * z, bsq / (1.0 + (a - drop) * z)


def _slow_shock(
    up: _Half, drop: float, sigma: int, bn: float, gamma: float
) -> tuple[_Half, float, float, float]:
    """
    Return the state behind a slow shock, with its speed and strength.

    Args:
        up: The state in front of the shock.
        drop: The fall of the transverse field over the root of the pressure ahead.
        sigma: ``-1`` for a shock that moves to the left, ``+1`` to the right.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The state behind the shock, the speed of the shock, the Mach number of the flow
        into it, and the volume behind it over the volume ahead.
    """
    root_p = math.sqrt(up.p)
    a, bsq = up.b / root_p, (bn / root_p) ** 2
    a0 = math.sqrt(gamma * up.p / up.rho)
    v, x = _slow_compression(drop, a, bsq, gamma)
    mach = math.sqrt(x / gamma)
    field = a - drop
    pressure_ratio = 1.0 - x * (v - 1.0) - 0.5 * (field * field - a * a)
    b1 = field * root_p
    coupling = -sigma * bn / (up.rho * a0 * mach)
    ex, ey = up.direction()
    down = _Half(
        up.rho / v,
        up.u + sigma * a0 * mach * (1.0 - v),
        up.p * pressure_ratio,
        b1,
        up.phi,
        (
            up.vt[0] + coupling * (b1 - up.b) * ex,
            up.vt[1] + coupling * (b1 - up.b) * ey,
        ),
    )
    return down, up.u + sigma * a0 * mach, mach, v


def _slow_defect(up: _Half, drop: float, bn: float, gamma: float) -> float:
    """
    Return the flow behind a slow shock minus its slow speed, squared and scaled.

    It is negative for a regular slow shock and zero at the largest speed that a slow shock
    can have, where the slow characteristic behind it is parallel to the shock.

    Args:
        up: The state in front of the shock.
        drop: The fall of the transverse field over the root of the pressure ahead.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The squared difference, over the squared sound speed ahead of the shock.
    """
    down, _, mach, v = _slow_shock(up, drop, 1, bn, gamma)
    a2 = gamma * up.p / up.rho
    flow = math.sqrt(a2) * mach * v
    return (flow * flow - _speeds(down.rho, down.p, down.b, bn, gamma)[2] ** 2) / a2


def _slow_limit(up: _Half, bn: float, gamma: float) -> float:
    """
    Return the largest drop of the field in a regular slow shock.

    The drop is dimensionless. A slow shock is regular, a Lax shock, while the flow behind
    it is slower than the slow speed there. The drop ends at the shock of the largest speed
    that a slow shock can have, or where the transverse field vanishes, whichever comes
    first.

    Args:
        up: The state in front of the shock.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The largest drop of the transverse field over the root of the pressure ahead.
    """
    a = up.b / math.sqrt(up.p)
    cells = 64
    previous = 1e-4 * a
    if _slow_defect(up, previous, bn, gamma) >= 0.0:
        return previous
    for i in range(1, cells + 1):
        drop = a * (1.0 - 1e-9) if i == cells else a * i / cells
        try:
            value = _slow_defect(up, drop, bn, gamma)
        except _BranchError:
            return previous
        if value >= 0.0:
            return brentq(
                lambda s: _slow_defect(up, s, bn, gamma),
                previous,
                drop,
                xtol=1e-300,
                rtol=4 * np.finfo(float).eps,
            )
        previous = drop
    return a


def _rotation(
    up: _Half, angle: float, sigma: int, bn: float, gamma: float
) -> tuple[_Half, float]:
    """
    Return the state behind the rotation that turns the field to *angle*.

    The wave keeps the density, the pressure, the normal velocity and the size of the field.
    It moves with the Alfvén speed relative to the flow.

    Args:
        up: The state in front of the wave.
        angle: The angle of the transverse field behind the wave, in radians.
        sigma: ``-1`` for a wave that moves to the left, ``+1`` to the right.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The state behind the wave and the speed of the wave.
    """
    ex, ey = up.direction()
    fx, fy = math.cos(angle), math.sin(angle)
    scale = -sigma * up.b / math.sqrt(up.rho)
    down = _Half(
        up.rho,
        up.u,
        up.p,
        up.b,
        angle,
        (up.vt[0] + scale * (fx - ex), up.vt[1] + scale * (fy - ey)),
    )
    return down, up.u + sigma * _speeds(up.rho, up.p, up.b, bn, gamma)[1]


def _integrate(
    rhs: Callable[[float, np.ndarray], np.ndarray], start: np.ndarray, dense: bool
) -> tuple[np.ndarray, OdeSolution | None]:
    """
    Integrate a fan from the parameter 0 to 1.

    Args:
        rhs: The derivative of the fan variables with respect to the parameter.
        start: The variables at the parameter 0.
        dense: Whether to return the dense solution that samples the fan.

    Returns:
        The variables at the parameter 1 and the dense solution, which is ``None`` when
        *dense* is false.

    Raises:
        _BranchError: If the integration fails.
    """
    result = solve_ivp(
        rhs,
        (0.0, 1.0),
        start,
        method="DOP853",
        rtol=ODE_TOLERANCE,
        atol=ODE_TOLERANCE,
        dense_output=dense,
    )
    if not result.success:
        raise _BranchError("the fan equations did not integrate")
    return result.y[:, -1], result.sol


def _fast_fan(
    up: _Half, strength: float, sigma: int, bn: float, gamma: float, dense: bool
) -> tuple[_Half, _Fan | None]:
    """
    Return the state behind a fast fan and the data to sample the fan.

    The fan is parametrised by ``log(b / b_0) = strength * tau`` for ``tau`` from 0 to 1,
    which is smooth for every negative strength, because the field vanishes only for a
    strength of minus infinity.

    Args:
        up: The state in front of the fan.
        strength: The strength of the fan, not positive.
        sigma: ``-1`` for a fan that moves to the left, ``+1`` to the right.
        bn: The normal field.
        gamma: The ratio of specific heats.
        dense: Whether to keep the dense solution that samples the fan.

    Returns:
        The state behind the fan and the fan, which is ``None`` when *dense* is false.
    """

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        s, _, _ = y
        rho, p, b = (
            up.rho * math.exp(-s),
            up.p * math.exp(-gamma * s),
            up.b * math.exp(strength * tau),
        )
        cf, ca, _ = _speeds(rho, p, b, bn, gamma)
        dslope = ca * ca / (cf * cf) - 1.0
        return strength * np.array(
            [dslope, -sigma * cf * dslope, -sigma * b * bn / (rho * cf)]
        )

    (s, u, w), dense_solution = _integrate(rhs, np.array([0.0, up.u, 0.0]), dense)
    ex, ey = up.direction()
    down = _Half(
        up.rho * math.exp(-s),
        u,
        up.p * math.exp(-gamma * s),
        up.b * math.exp(strength),
        up.phi,
        (up.vt[0] + w * ex, up.vt[1] + w * ey),
    )
    fan = (
        None
        if dense_solution is None
        else _Fan("fast", sigma, up, strength, dense_solution)
    )
    return down, fan


def _slow_fan(
    up: _Half, length: float, sigma: int, bn: float, gamma: float, dense: bool
) -> tuple[_Half, _Fan | None]:
    """
    Return the state behind a slow fan and the data to sample the fan.

    The fan is parametrised by the arc length of the curve of ``(s, b / sqrt(p_0))``, the
    parameter of the density through ``rho = rho_0 e**-s``. It equals ``s`` for an ordinary
    fan and the field for a fan that starts from a vanishing field, where the field grows
    with the square root of ``s``. The right-hand sides stay bounded for both.

    Args:
        up: The state in front of the fan.
        length: The arc length of the fan, not negative.
        sigma: ``-1`` for a fan that moves to the left, ``+1`` to the right.
        bn: The normal field.
        gamma: The ratio of specific heats.
        dense: Whether to keep the dense solution that samples the fan.

    Returns:
        The state behind the fan and the fan, which is ``None`` when *dense* is false.
    """

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        s, _, b, _ = y
        rho, p = up.rho * math.exp(-s), up.p * math.exp(-gamma * s)
        cf, ca, cs = _speeds(rho, p, b, bn, gamma)
        if ca * ca < gamma * p / rho:
            g = rho * (cf * cf - ca * ca)
            db = cs * cs * g / (ca * ca * b)
            dw = -sigma * cs * g / (bn * b)
        else:
            gap = ca * ca - cs * cs
            db = b * cs * cs / gap
            dw = -sigma * cs * b * ca * ca / (bn * gap)
        norm = math.sqrt(1.0 + (db / math.sqrt(up.p)) ** 2)
        return length * np.array([1.0, -sigma * cs, db, dw]) / norm

    (s, u, b, w), dense_solution = _integrate(
        rhs, np.array([0.0, up.u, up.b, 0.0]), dense
    )
    ex, ey = up.direction()
    down = _Half(
        up.rho * math.exp(-s),
        u,
        up.p * math.exp(-gamma * s),
        b,
        up.phi,
        (up.vt[0] + w * ex, up.vt[1] + w * ey),
    )
    fan = (
        None
        if dense_solution is None
        else _Fan("slow", sigma, up, length, dense_solution)
    )
    return down, fan


CONTINUATION_STEPS = 400
"""The steps that the continuation from the trivial problem may take."""

SLOW_FAN_LIMIT = math.log(1e8)
"""The largest ``log(rho_0 / rho)`` that a slow fan reaches, which keeps its map
bounded."""

SLOW_STRENGTH_FLOOR = 1e-9
"""A slow strength at or below this is a fan, as a strength that small is no shock."""


def _build_side(
    outer: _Half,
    strength_fast: float,
    strength_slow: float,
    angle: float,
    sigma: int,
    bn: float,
    gamma: float,
    record: bool,
) -> tuple[_Half, list[_Wave]]:
    """
    Apply the fast wave, the rotation and the slow wave to the state outside of a side.

    A positive slow strength is the fall of the transverse field in a slow shock. A
    strength above the fall of the regular branch is out of the branch.

    Args:
        outer: The state of the side, at the end of the side farthest from the contact.
        strength_fast: The strength of the fast wave: a shock above zero, a fan below.
        strength_slow: The strength of the slow wave, as above.
        angle: The angle of the transverse field after the rotation, in radians.
        sigma: ``-1`` for the left side, ``+1`` for the right side.
        bn: The normal field.
        gamma: The ratio of specific heats.
        record: Whether to return the waves, with the dense solution of the fans.

    Returns:
        The state of the side at the contact and the waves, in the order from the outer
        state to the contact when *record* is true, else an empty list.

    Raises:
        _BranchError: If a path variable leaves the regular branch of its wave.
    """
    waves: list[_Wave] = []

    def add(
        kind: WaveKind,
        first: float,
        last: float,
        up: _Half,
        down: _Half,
        fan: _Fan | None = None,
    ) -> None:
        low, high = min(first, last), max(first, last)
        left, right = (up, down) if sigma < 0 else (down, up)
        waves.append(_Wave(kind, low, high, left, right, fan))

    if strength_fast > 0.0:
        fast, speed = _fast_shock(outer, strength_fast, sigma, bn, gamma)
        add("fast_shock", speed, speed, outer, fast)
    else:
        fast, fan = _fast_fan(outer, strength_fast, sigma, bn, gamma, record)
        add(
            "fast_fan",
            outer.u + sigma * _speeds(outer.rho, outer.p, outer.b, bn, gamma)[0],
            fast.u + sigma * _speeds(fast.rho, fast.p, fast.b, bn, gamma)[0],
            outer,
            fast,
            fan,
        )
    turned, speed = _rotation(fast, angle, sigma, bn, gamma)
    add("rotation", speed, speed, fast, turned)
    if strength_slow > SLOW_STRENGTH_FLOOR:
        if strength_slow > _slow_limit(turned, bn, gamma) * (1.0 - SAFETY_MARGIN):
            raise _BranchError("the slow shock is beyond its regular branch")
        slow, speed, _, _ = _slow_shock(turned, strength_slow, sigma, bn, gamma)
        add("slow_shock", speed, speed, turned, slow)
    else:
        length = SLOW_FAN_LIMIT * math.tanh(-strength_slow / SLOW_FAN_LIMIT)
        slow, fan = _slow_fan(turned, length, sigma, bn, gamma, record)
        add(
            "slow_fan",
            turned.u + sigma * _speeds(turned.rho, turned.p, turned.b, bn, gamma)[2],
            slow.u + sigma * _speeds(slow.rho, slow.p, slow.b, bn, gamma)[2],
            turned,
            slow,
            fan,
        )
    return slow, waves


def _fan_state(
    fan: _Fan, tau: np.ndarray, bn: float, gamma: float
) -> dict[str, np.ndarray]:
    """
    Return the state in a fan at the parameter *tau*, with its characteristic speed.

    Args:
        fan: The fan, with its dense solution.
        tau: The parameters in ``[0, 1]``.
        bn: The normal field.
        gamma: The ratio of specific heats.

    Returns:
        The state at each parameter: ``rho``, ``u``, ``p``, ``b``, the transverse
        velocity ``vx`` and ``vy``, and the ``speed`` of the characteristic.
    """
    up = fan.up
    y = fan.solution(tau)
    ex, ey = up.direction()
    if fan.family == "fast":
        s, u, w = y
        b = up.b * np.exp(fan.parameter * tau)
    else:
        s, u, b, w = y
    rho, p = up.rho * np.exp(-s), up.p * np.exp(-gamma * s)
    cf, _, cs = _speeds(rho, p, b, bn, gamma)
    return {
        "rho": rho,
        "u": u,
        "p": p,
        "b": b,
        "vx": up.vt[0] + w * ex,
        "vy": up.vt[1] + w * ey,
        "speed": u + fan.sigma * (cf if fan.family == "fast" else cs),
    }


@dataclass(frozen=True)
class MhdRiemannSolution:
    """
    The solution of an MHD Riemann problem: its waves from left to right.

    The fields are in the units of the problem. ``sample`` evaluates the solution on the
    rays ``x / t``, and ``contact_states`` gives the two states beside the contact.

    Attributes:
        waves: The waves in the scaled units of the solver, from the leftmost to the
            rightmost, with the contact in the middle.
        bx: The normal field.
        gamma: The ratio of specific heats.
        left: The state to the left of the leftmost wave.
        scales: The density, the velocity and the field that the solver scaled with.
        orientation: ``-1`` when the solver flipped the sign of the field, else ``+1``.
    """

    waves: tuple[_Wave, ...]
    bx: float
    gamma: float
    left: _Half
    scales: tuple[float, float, float]
    orientation: int

    @property
    def kinds(self) -> tuple[WaveKind, ...]:
        """The kinds of the waves, from left to right."""
        return tuple(wave.kind for wave in self.waves)

    def _state(self, half: _Half) -> MhdState:
        rho_s, speed_s, field_s = self.scales
        ex, ey = half.direction()
        sign = self.orientation
        return MhdState(
            half.rho * rho_s,
            (half.u * speed_s, half.vt[0] * speed_s, half.vt[1] * speed_s),
            (sign * half.b * field_s * ex, sign * half.b * field_s * ey),
            half.p * rho_s * speed_s**2,
        )

    def contact_states(self) -> tuple[MhdState, MhdState]:
        """
        Return the states to the left and to the right of the contact.

        Returns:
            The two states. The density is the only field that jumps across the contact.
        """
        contact = next(wave for wave in self.waves if wave.kind == "contact")
        return self._state(contact.left), self._state(contact.right)

    def sample(self, xi: Tensor) -> dict[str, Tensor]:
        """
        Evaluate the solution on rays.

        Args:
            xi: The rays ``(x - x0) / t``, in the units of the problem.

        Returns:
            ``density`` and ``pressure``, shaped like *xi*, and ``velocity`` and
            ``magnetic_field`` with a last axis of three components ``(x, y, z)``. They
            have the device and the dtype of *xi*.
        """
        speed_s = self.scales[1]
        ray = xi.detach().cpu().to(torch.float64).numpy() / speed_s
        fields = {
            name: np.full_like(ray, getattr(self.left, name))
            for name in ("rho", "u", "p", "b")
        }
        fields["vx"] = np.full_like(ray, self.left.vt[0])
        fields["vy"] = np.full_like(ray, self.left.vt[1])
        fields["phi"] = np.full_like(ray, self.left.phi)
        for wave in self.waves:
            inside = (ray > wave.speed_low) & (ray <= wave.speed_high)
            beyond = ray > wave.speed_high
            if wave.fan is not None and inside.any():
                tau = self._fan_parameter(wave, ray[inside])
                state = _fan_state(
                    wave.fan,
                    tau,
                    abs(self.bx) / self.scales[2],
                    self.gamma,
                )
                values = {**state, "phi": np.full_like(tau, wave.fan.up.phi)}
                for name in fields:
                    fields[name][inside] = values[name]
            right = wave.right
            for name, value in (
                ("rho", right.rho),
                ("u", right.u),
                ("p", right.p),
                ("b", right.b),
                ("vx", right.vt[0]),
                ("vy", right.vt[1]),
                ("phi", right.phi),
            ):
                fields[name][beyond] = value
        rho_s, _, field_s = self.scales
        shape = (*ray.shape, 3)
        velocity = (
            np.stack([fields["u"], fields["vx"], fields["vy"]], axis=-1) * speed_s
        )
        field = np.empty(shape)
        field[..., 0] = self.bx
        field[..., 1] = self.orientation * fields["b"] * np.cos(fields["phi"]) * field_s
        field[..., 2] = self.orientation * fields["b"] * np.sin(fields["phi"]) * field_s
        make = lambda a: torch.as_tensor(a, dtype=xi.dtype, device=xi.device)  # noqa: E731
        return {
            "density": make(fields["rho"] * rho_s),
            "pressure": make(fields["p"] * rho_s * speed_s**2),
            "velocity": make(velocity),
            "magnetic_field": make(field),
        }

    def _fan_parameter(self, wave: _Wave, ray: np.ndarray) -> np.ndarray:
        """
        Return the parameter of the fan at which its speed is each ray.

        Args:
            wave: The fan.
            ray: The rays ``x / t``, in the scaled units.

        Returns:
            The parameter of the fan for each ray, found by bisection.
        """
        assert wave.fan is not None
        bn = abs(self.bx) / self.scales[2]
        low = np.zeros_like(ray)
        high = np.ones_like(ray)
        first = _fan_state(wave.fan, np.zeros(1), bn, self.gamma)["speed"][0]
        increasing = (
            _fan_state(wave.fan, np.ones(1), bn, self.gamma)["speed"][0] > first
        )
        for _ in range(64):
            mid = 0.5 * (low + high)
            above = _fan_state(wave.fan, mid, bn, self.gamma)["speed"] > ray
            move_high = above if increasing else ~above
            high = np.where(move_high, mid, high)
            low = np.where(move_high, low, mid)
        return 0.5 * (low + high)


def _scaled_halves(
    left: MhdState, right: MhdState, bx: float
) -> tuple[_Half, _Half, tuple[float, float, float], int]:
    """
    Return the two states in the units of the left state, with a positive ``Bx``.

    Args:
        left: The left state.
        right: The right state.
        bx: The normal field.

    Returns:
        The two states, the density, the velocity and the field of the scaling, and
        ``-1`` when the field changed its sign.
    """
    rho_s = left.density
    speed_s = math.sqrt(left.pressure / left.density)
    field_s = math.sqrt(left.pressure)
    sign = 1 if bx >= 0.0 else -1

    def half(state: MhdState) -> _Half:
        by, bz = state.transverse_field
        return _Half(
            state.density / rho_s,
            state.velocity[0] / speed_s,
            state.pressure / left.pressure,
            math.hypot(by, bz) / field_s,
            math.atan2(sign * bz, sign * by),
            (state.velocity[1] / speed_s, state.velocity[2] / speed_s),
        )

    return half(left), half(right), (rho_s, speed_s, field_s), sign


def _starts(
    twist: float, mean: float
) -> list[tuple[float, float, float, float, float]]:
    """
    Return the starting guesses of the path variables.

    Args:
        twist: The angle from the field on the left to the field on the right.
        mean: The angle halfway between them.

    Returns:
        The guesses, each as the fast and slow strengths of the left side, the angle of
        the field after the rotation, and the slow and fast strengths of the right side.
    """
    small = 0.01
    guesses = [(small, small, mean, small, small)]
    if abs(twist) > math.pi - 1e-6:
        guesses += [
            (small, small, mean - math.pi / 2, small, small),
            (small, small, mean + math.pi / 2, small, small),
        ]
    guesses.append((small, small, mean + math.pi, small, small))
    guesses += [
        (small, -small, mean, -small, small),
        (small, small, mean, -small, small),
    ]
    return guesses


def _continue_from_trivial(
    newton: Callable[[Sequence[float] | np.ndarray, _Half], tuple[np.ndarray, float]],
    left: _Half,
    right: _Half,
    twist: float,
) -> tuple[np.ndarray, float]:
    """
    Solve the problem by continuation from the trivial one.

    In the trivial problem the right state is the left state.

    The right state moves to its value in steps that grow after a success and halve after a
    failure. Each solve starts from a linear prediction of the path variables.

    Args:
        newton: Solves the five equations for a right state from a starting guess, and
            returns the path variables and the largest residual.
        left: The state on the left.
        right: The state on the right.
        twist: The angle from the field on the left to the field on the right.

    Returns:
        The path variables and the residual at the end of the continuation, which is
        infinite when the continuation stalls.
    """

    def blend(t: float) -> _Half:
        return _Half(
            math.exp((1.0 - t) * math.log(left.rho) + t * math.log(right.rho)),
            (1.0 - t) * left.u + t * right.u,
            math.exp((1.0 - t) * math.log(left.p) + t * math.log(right.p)),
            (1.0 - t) * left.b + t * right.b,
            left.phi + t * twist,
            (
                (1.0 - t) * left.vt[0] + t * right.vt[0],
                (1.0 - t) * left.vt[1] + t * right.vt[1],
            ),
        )

    t, step = 0.0, 0.05
    psi, previous, t_previous = np.zeros(5), np.zeros(5), 0.0
    psi[2] = left.phi
    previous[2] = left.phi
    for _ in range(CONTINUATION_STEPS):
        t_next = min(t + step, 1.0)
        if t > 0.0:
            guess = psi + (psi - previous) * ((t_next - t) / (t - t_previous))
        else:
            guess = psi + np.array([1e-4, 1e-4, 0.0, 1e-4, 1e-4])
        candidate, size = newton(guess, blend(t_next))
        if size <= RESIDUAL_TOLERANCE:
            previous, t_previous, psi, t = psi, t, candidate, t_next
            if t >= 1.0:
                return psi, size
            step = min(2.0 * step, 0.25)
        else:
            step *= 0.5
            if step < 1e-4:
                break
    return psi, np.inf


def solve_mhd_riemann(
    left: MhdState, right: MhdState, bx: float, gamma: float
) -> MhdRiemannSolution:
    """
    Solve the Riemann problem of ideal MHD with the normal field *bx*.

    Args:
        left: The state to the left of the interface.
        right: The state to the right of the interface.
        bx: The normal field, equal on both sides. It must not be zero.
        gamma: The ratio of specific heats, above 1.

    Returns:
        The solution, which holds the waves and samples the fields on rays.

    Raises:
        ValueError: If a density or a pressure is not positive, the normal field is zero,
            a transverse field is below ``FIELD_FLOOR`` of the pressure scale, or the
            ratio of specific heats is not above 1.
        MhdRiemannError: If the solver does not converge from any of its starts, or the
            solution needs a vacuum, a vanishing transverse field or an intermediate
            shock.
    """
    if gamma <= 1.0:
        raise ValueError(f"the ratio of specific heats must exceed 1, got {gamma}")
    if bx == 0.0:
        raise ValueError("the normal field is zero: the solver needs a nonzero bx")
    for name, state in (("left", left), ("right", right)):
        if state.density <= 0.0 or state.pressure <= 0.0:
            raise ValueError(f"the {name} state needs a positive density and pressure")
        if math.hypot(*state.transverse_field) < FIELD_FLOOR * math.sqrt(
            state.pressure
        ):
            raise ValueError(
                f"the {name} state has a transverse field below {FIELD_FLOOR} of sqrt(p)"
            )
    outer_left, outer_right, scales, orientation = _scaled_halves(left, right, bx)
    bn = abs(bx) / scales[2]
    total = [h.p + 0.5 * (bn * bn + h.b * h.b) for h in (outer_left, outer_right)]
    fast = [_speeds(h.rho, h.p, h.b, bn, gamma)[0] for h in (outer_left, outer_right)]
    norm = (max(total), max(fast), math.hypot(bn, max(outer_left.b, outer_right.b)))

    def sides(
        psi: Sequence[float] | np.ndarray, record: bool, right: _Half = outer_right
    ) -> tuple[_Half, _Half, list[_Wave], list[_Wave]]:
        inner_left, waves_left = _build_side(
            outer_left, psi[0], psi[1], psi[2], -1, bn, gamma, record
        )
        inner_right, waves_right = _build_side(
            right, psi[4], psi[3], psi[2], 1, bn, gamma, record
        )
        return inner_left, inner_right, waves_left, waves_right

    def residual(psi: np.ndarray, right: _Half = outer_right) -> np.ndarray:
        try:
            a, b, _, _ = sides(psi, False, right)
        except (_BranchError, ValueError, ZeroDivisionError, OverflowError):
            return np.full(5, 1e6)
        values = np.array(
            [
                (a.p - b.p) / norm[0],
                (a.u - b.u) / norm[1],
                (a.b - b.b) / norm[2],
                (a.vt[0] - b.vt[0]) / norm[1],
                (a.vt[1] - b.vt[1]) / norm[1],
            ]
        )
        return values if np.all(np.isfinite(values)) else np.full(5, 1e6)

    def newton(
        guess: Sequence[float] | np.ndarray, right: _Half = outer_right
    ) -> tuple[np.ndarray, float]:
        result = root(
            residual, np.array(guess), args=(right,), method="hybr", tol=1e-14
        )
        return result.x, float(np.max(np.abs(residual(result.x, right))))

    twist = math.remainder(outer_right.phi - outer_left.phi, 2.0 * math.pi)
    solution: np.ndarray | None = None
    best = np.inf
    for guess in _starts(twist, outer_left.phi + 0.5 * twist):
        candidate, size = newton(guess)
        best = min(best, size)
        if size <= RESIDUAL_TOLERANCE:
            solution = candidate
            break
    if solution is None:
        solution, size = _continue_from_trivial(newton, outer_left, outer_right, twist)
        if size > RESIDUAL_TOLERANCE:
            raise MhdRiemannError(
                f"the solver did not converge from any start: best residual {best:.3e}"
            )
    inner_left, inner_right, waves_left, waves_right = sides(solution, True)
    for wave in (*waves_left, *waves_right):
        for half in (wave.left, wave.right):
            if half.rho < 1e-8 or half.p < 1e-8 or half.b < FIELD_FLOOR * 1e-2:
                raise MhdRiemannError(
                    "the solution needs a vacuum or a vanishing field"
                )
    contact = 0.5 * (inner_left.u + inner_right.u)
    waves = (
        *waves_left,
        _Wave("contact", contact, contact, inner_left, inner_right),
        *reversed(waves_right),
    )
    return MhdRiemannSolution(waves, bx, gamma, outer_left, scales, orientation)


def exact_mhd_riemann(
    left: MhdState,
    right: MhdState,
    bx: float,
    gamma: float,
    x: Tensor,
    x0: float,
    t: float,
) -> dict[str, Tensor] | None:
    """
    Solve the exact Riemann problem of ideal MHD on a mesh.

    The outputs share the device and the dtype of *x*. The solution is the regular one
    that `solve_mhd_riemann` returns. That function raises ``ValueError`` for a state outside
    what it takes and `MhdRiemannError` for a problem that it does not solve.

    Args:
        left: The state to the left of the interface.
        right: The state to the right of the interface.
        bx: The normal field, equal on both sides and not zero.
        gamma: The ratio of specific heats, above 1.
        x: The positions to evaluate at.
        x0: The position of the interface at ``t = 0``.
        t: The time. A value of zero or less gives ``None``.

    Returns:
        A dict with ``x``, ``density`` and ``pressure``, and ``velocity`` and
        ``magnetic_field`` with a last axis of the components ``(x, y, z)``, at time
        *t*, or ``None`` when ``t <= 0``.
    """
    if t <= 0:
        return None
    solution = solve_mhd_riemann(left, right, bx, gamma)
    return {"x": x, **solution.sample((x - x0) / t)}
