# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Exact 1D Euler Riemann solution of an ideal gas, for a batch of problems.

The config of a Riemann problem, the oblique solution in `euler_nd`, the group
references and the tests import this module. It is the one Riemann solver of the
package. It only evaluates primitives on a mesh. The states of a case live in
:class:`~neurde.config.components.riemann.RiemannIC`.

Every state, the ratio of specific heats and the positions broadcast against one another.
So one call solves one problem on a mesh, or a batch of problems that each have their own
states and position. The solve is in torch and runs where its inputs live.

The pressure of the star region solves ``f_L(p) + f_R(p) + (u_R - u_L) = 0``
[@Toro2009, Ch. 4]. ``f`` increases with ``p``, so a Newton step kept inside a bracket converges to
roundoff. The solution is then sampled on the ray ``(x - x0) / t``. The closed forms of
the shocks and rarefaction fans give the solution [@Toro2009, Sec. 4.5]. So a cell's value
does not depend on which other cells were asked for.

When ``2 (c_L + c_R) / (gamma - 1) <= u_R - u_L``, the two rarefactions leave a vacuum
between them. Its density and pressure are zero.

References:
- [@Toro2009]
"""

from __future__ import annotations

from typing import TypedDict

import torch
from torch import Tensor

from neurde.utils.tensor import dtype_eps, dtype_tiny

STAR_PRESSURE_ITERATIONS = 200
"""
The bracketed Newton steps allowed for the star pressure.

Bisection alone needs about 60.
"""


type Number = float | Tensor

STAR_PRESSURE_ITERATIONS = 200
"""
The bracketed Newton steps allowed for the star pressure.

Bisection alone needs about 60.
"""

STAR_PRESSURE_EXPANSIONS = 64
"""
The doublings of the upper bound that the star-pressure bracket may take.

A problem whose rarefactions leave a vacuum never turns the residual positive. It uses
all of them, and the solve raises.
"""


class RiemannProblem(TypedDict):
    """
    The two constant states of a Riemann problem and where they meet.

    Attributes:
        rhoL: The density of the left state.
        uL: The velocity of the left state.
        pL: The pressure of the left state.
        rhoR: The density of the right state.
        uR: The velocity of the right state.
        pR: The pressure of the right state.
        x0: The position of the interface, in the units of the mesh.
    """

    rhoL: float
    uL: float
    pL: float
    rhoR: float
    uR: float
    pR: float
    x0: float


class IdealGasState:
    """
    One side of the problem: its primitives and the pressure function ``f_K``.

    Each argument is a number or a tensor, and the arguments broadcast. A batch of
    problems gives each argument a batch dimension.

    Args:
        rho: The density. Must be positive.
        u: The velocity.
        p: The pressure. Must be positive.
        gamma: The ratio of specific heats.
        dtype: The floating-point type of the state.
        device: The device of the state. None takes the CPU.

    Raises:
        ValueError: If a density or a pressure is not positive.

    Attributes:
        sound: The speed of sound, ``sqrt(gamma p / rho)``.
    """

    def __init__(
        self,
        rho: Number,
        u: Number,
        p: Number,
        gamma: Number,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> None:
        self.rho, self.u, self.p, self.gamma = (
            torch.as_tensor(value, dtype=dtype, device=device)
            for value in (rho, u, p, gamma)
        )
        if (self.rho <= 0.0).any() or (self.p <= 0.0).any():
            raise ValueError(
                "an exact Riemann solution needs a positive density and pressure on "
                f"each side, got rho={self.rho.min():.6g}, p={self.p.min():.6g}"
            )
        self.sound = torch.sqrt(self.gamma * self.p / self.rho)

    def pressure_function(self, p: Tensor) -> tuple[Tensor, Tensor]:
        """
        Evaluate ``f_K(p)`` and its derivative.

        ``f_K`` is the velocity change across the wave from the state to the pressure
        *p*. The wave is a shock for *p* above the pressure of the state and a
        rarefaction below it.

        Args:
            p: The pressure behind the wave.

        Returns:
            The value ``f_K(p)`` and its derivative with respect to ``p``.
        """
        gamma = self.gamma
        shock_b = (gamma - 1.0) / (gamma + 1.0) * self.p
        root = torch.sqrt(2.0 / ((gamma + 1.0) * self.rho) / (p + shock_b))
        ratio = p / self.p
        shock = p > self.p
        return (
            torch.where(
                shock,
                (p - self.p) * root,
                2.0
                * self.sound
                / (gamma - 1.0)
                * (ratio ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0),
            ),
            torch.where(
                shock,
                root * (1.0 - (p - self.p) / (2.0 * (p + shock_b))),
                ratio ** (-(gamma + 1.0) / (2.0 * gamma)) / (self.rho * self.sound),
            ),
        )


def star_pressure(left: IdealGasState, right: IdealGasState) -> Tensor:
    """
    Find the pressure between the waves.

    The sum ``f_L + f_R + (u_R - u_L)`` is negative at zero exactly when there is no
    vacuum. So ``[0, hi]``, with ``hi`` where the sum turns positive, brackets the root.
    The solve brackets every problem of a batch and iterates until all of them have
    converged.

    Args:
        left: The state on the left.
        right: The state on the right.

    Returns:
        The pressure of the star region, with the broadcast shape of the two states.

    Raises:
        RuntimeError: If a problem does not converge in `STAR_PRESSURE_ITERATIONS`
            steps. Two states whose rarefactions leave a vacuum between them have no
            star pressure, so the iteration cannot converge for them.
    """

    def residual(p: Tensor) -> tuple[Tensor, Tensor]:
        (fl, dfl), (fr, dfr) = left.pressure_function(p), right.pressure_function(p)
        return fl + fr + (right.u - left.u), dfl + dfr

    shape = torch.broadcast_shapes(
        *(
            value.shape
            for state in (left, right)
            for value in (state.rho, state.u, state.p, state.gamma)
        )
    )
    hi = torch.maximum(left.p, right.p).expand(shape).clone()
    lo = torch.zeros_like(hi)
    for _ in range(STAR_PRESSURE_EXPANSIONS):
        below = residual(hi)[0] < 0.0
        if not below.any():
            break
        lo = torch.where(below, hi, lo)
        hi = torch.where(below, 2.0 * hi, hi)
    else:
        raise RuntimeError("the star pressure did not converge")
    eps = dtype_eps(hi.dtype)
    p = 0.5 * (lo + hi)
    result = p.clone()
    done = torch.zeros_like(p, dtype=torch.bool)
    for _ in range(STAR_PRESSURE_ITERATIONS):
        value, slope = residual(p)
        negative = value < 0.0
        lo = torch.where(negative, p, lo)
        hi = torch.where(negative, hi, p)
        step = p - value / slope
        step = torch.where((lo < step) & (step < hi), step, 0.5 * (lo + hi))
        converged = (step - p).abs() <= eps * step
        result = torch.where(~done & converged, step, result)
        done = done | converged
        if done.all():
            return result
        p = torch.where(done, p, step)
    raise RuntimeError("the star pressure did not converge")


def exact_riemann(
    rhoL: Number,
    uL: Number,
    pL: Number,
    rhoR: Number,
    uR: Number,
    pR: Number,
    gamma: Number,
    x: Tensor,
    x0: float,
    t: float,
    gas_constant: Number = 1.0,
) -> dict[str, Tensor] | None:
    """
    Solve the exact Riemann problem of the 1D Euler equations on a mesh.

    The states and the ratio of specific heats are numbers or tensors, and they broadcast
    against *x*. A tensor of problems with one position for each solves the batch in one
    call. The outputs share the device and the dtype of *x*, and the broadcast shape. In
    a vacuum, the density and pressure are zero and the velocity is the mean of the two
    fan tails. The temperature is ``p / (R rho)`` for the gas constant ``R``.

    Args:
        rhoL: The density of the left state. Must be positive.
        uL: The velocity of the left state.
        pL: The pressure of the left state. Must be positive.
        rhoR: The density of the right state. Must be positive.
        uR: The velocity of the right state.
        pR: The pressure of the right state. Must be positive.
        gamma: The ratio of specific heats.
        x: The positions to evaluate at.
        x0: The position of the interface at ``t = 0``.
        t: The time. A value of zero or less gives ``None``.
        gas_constant: The specific gas constant ``R`` that turns the pressure into a
            temperature. The default is a unit gas constant.

    Returns:
        A dict with ``x``, ``density``, ``velocity``, ``pressure`` and ``temperature``
        at time *t*, or ``None`` when ``t <= 0``.
    """
    if t <= 0:
        return None

    placement = {"dtype": x.dtype, "device": x.device}
    g = torch.as_tensor(gamma, **placement)
    left = IdealGasState(rhoL, uL, pL, g, **placement)
    right = IdealGasState(rhoR, uR, pR, g, **placement)
    shape = torch.broadcast_shapes(
        x.shape,
        *(
            value.shape
            for state in (left, right)
            for value in (state.rho, state.u, state.p, state.gamma)
        ),
    )
    ray = torch.broadcast_to((x - x0) / t, shape)

    def painted(
        segments: list[tuple[Tensor, tuple[Tensor, Tensor, Tensor]]],
    ) -> list[Tensor]:
        """Paint the left state, then each segment right of its start ray."""
        fields = [torch.broadcast_to(v, shape) for v in (left.rho, left.u, left.p)]
        for start, values in segments:
            beyond = ray > start
            fields = [torch.where(beyond, v, f) for v, f in zip(values, fields)]
        return fields

    def fan(state: IdealGasState, side: float) -> tuple[Tensor, Tensor, Tensor]:
        """The state in the fan along the ray, for *side* -1 (left) or +1 (right)."""
        c = (2.0 / (g + 1.0)) * (state.sound - side * (g - 1.0) / 2.0 * (state.u - ray))
        ratio = c.clamp_min(0.0) / state.sound
        return (
            state.rho * ratio ** (2.0 / (g - 1.0)),
            (2.0 / (g + 1.0)) * (-side * state.sound + (g - 1.0) / 2.0 * state.u + ray),
            state.p * ratio ** (2.0 * g / (g - 1.0)),
        )

    def constant(state: IdealGasState) -> tuple[Tensor, Tensor, Tensor]:
        return state.rho, state.u, state.p

    # Two rarefactions that leave a vacuum between them have no star region.
    vacuum = 2.0 * (left.sound + right.sound) / (g - 1.0) <= right.u - left.u
    head_l, head_r = left.u - left.sound, right.u + right.sound
    tail_l = left.u + 2.0 * left.sound / (g - 1.0)
    tail_r = right.u - 2.0 * right.sound / (g - 1.0)
    zero = torch.zeros_like(tail_l)
    in_vacuum = painted(
        [
            (head_l, fan(left, -1.0)),
            (tail_l, (zero, 0.5 * (tail_l + tail_r), zero)),
            (tail_r, fan(right, 1.0)),
            (head_r, constant(right)),
        ]
    )

    # A vacuum problem is solved here as one without waves, and its values are not used.
    waved = IdealGasState(
        right.rho, torch.where(vacuum, left.u, right.u), right.p, g, **placement
    )
    p_star = star_pressure(left, waved)
    u_star = 0.5 * (left.u + waved.u) + 0.5 * (
        waved.pressure_function(p_star)[0] - left.pressure_function(p_star)[0]
    )
    edges, star_densities, tails = [], [], []
    for state, side in ((left, -1.0), (right, 1.0)):
        ratio = p_star / state.p
        shock = p_star > state.p
        shock_edge = state.u + side * state.sound * torch.sqrt(
            (g + 1.0) / (2.0 * g) * ratio + (g - 1.0) / (2.0 * g)
        )
        edges.append(torch.where(shock, shock_edge, state.u + side * state.sound))
        star_densities.append(
            torch.where(
                shock,
                state.rho
                * (ratio + (g - 1.0) / (g + 1.0))
                / ((g - 1.0) / (g + 1.0) * ratio + 1.0),
                state.rho * ratio ** (1.0 / g),
            )
        )
        tails.append(
            torch.where(
                shock,
                shock_edge,
                u_star + side * state.sound * ratio ** ((g - 1.0) / (2.0 * g)),
            )
        )
    with_waves = painted(
        [
            (edges[0], fan(left, -1.0)),
            (tails[0], (star_densities[0], u_star, p_star)),
            (u_star, (star_densities[1], u_star, p_star)),
            (tails[1], fan(right, 1.0)),
            (edges[1], constant(right)),
        ]
    )

    rho, u, p = (torch.where(vacuum, a, b) for a, b in zip(in_vacuum, with_waves))
    return {
        "x": x,
        "density": rho,
        "velocity": u,
        "pressure": p,
        "temperature": p / (gas_constant * rho.clamp_min(dtype_tiny(rho))),
    }
