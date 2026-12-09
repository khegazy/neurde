# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The half step of the sources that an LBM step carries in its populations.

A half-force LBM [@Guo2002a; @Xiao2025; @Hosseini2025] stores populations that are short of the state by
half of the source of the step. The state that a step reports is therefore the moments of
the populations plus that half. This is the trapezoid rule on the source. A physics states
its sources as a :class:`MomentSource`, and
:meth:`~neurde.physics_schemes.base.physics.BasePhysics.half_step_moments` applies it.
This module holds that read, once.

It is separate from ``BasePhysics`` because the forcing laws, the LBM forcing and the
finite-volume solver import ``MomentSource`` and the half step without a physics.

A source acts on two moments. The mass source ``q`` and the momentum source ``F`` give

``rho = m + q / 2``, ``rho u = m_j + (F_0 + q u + rho K u) / 2``,

with ``m = sum f`` and ``m_j = sum f c``. The momentum source ``F`` can follow the velocity
through an acceleration response ``K = d(F / rho) / du``. A rotation of a plane and a drag
are examples. The velocity is the solution of that linear system,
``u = (I - r K / 2)^-1 (m_j + F_0 / 2) / m`` with ``r = rho / m``. A response therefore
costs one small solve per cell and no iteration. The trapezoid rule of a rotation does not
change the speed of the flow. The explicit rule grows it by ``(f dt)^2 / 2`` a step.
[@Xiao2025, Eqs. 16-18] are the case of no response. [@Guo2002a] is the case of a
momentum source alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric

type Tensor = torch.Tensor
type SourceAt = Callable[[dict[str, Tensor]], MomentSource]
"""
A source that is read at the moments it is applied to.

A forcing law is evaluated at the velocity that the populations hold, before the half
step.
"""

HALF = 0.5
"""The share of the source of a step that the populations are short of."""

ENERGY_MOMENT = "energy_density"
"""
The moment that an energy source acts on, ``rho E``.

A physics with an energy population declares the moment under this name.
"""


@dataclass(frozen=True)
class MomentSource:
    """
    What the sources of a physics add to the mass and the momentum in one step.

    Every entry is a rate per unit time. Any field can be ``None`` or empty. A source with
    no entry is the zero of ``+``: ``MomentSource()`` is what a physics that has no source
    returns, and ``a + b`` adds two sources.

    Args:
        mass: The source of the mass moment, of shape ``(B, 1, *spatial)``.
        force: The part of the momentum source that does not follow the velocity, of
            shape ``(B, D, *spatial)``.
        response: The response ``K = d(F / rho) / du``, an acceleration per unit
            velocity. It is a ``(B, D, D, *spatial)`` field or any shape that broadcasts
            to it. A constant rotation is ``(1, D, D, 1, 1)``.
        energy: The source of the total energy density ``rho E``
            (:data:`ENERGY_MOMENT`), of shape ``(B, 1, *spatial)``. It includes the work of
            the force, which the physics or the obstacle states.
        zeroth: The sources of the moments that are the plain sum of a population, by the
            name of the moment. Examples are the magnetic field, the momentum of a vector
            lattice and the cleaning scalar. A source puts them there by the weights of
            the nodes, ``w_i S``.
        implicit: Whether the source is a nonlinear function of the state it is read at.
            If true, ``response`` is the slope of the source at that state and not at the
            state that the half step lands on. :func:`settle_half_step` then reads the
            source again at the state it has found, until the two agree. This is Newton's
            method on the half step, so the trapezoid rule is solved and not lagged. A
            source whose response does not move with the velocity needs one solve and
            leaves this false. A rotation and a linear drag are such sources.
    """

    mass: Tensor | None = None
    force: Tensor | None = None
    response: Tensor | None = None
    energy: Tensor | None = None
    zeroth: Mapping[str, Tensor] = field(default_factory=dict)
    implicit: bool = False

    def at_state(self, density: Tensor, velocity: Tensor) -> MomentSource:
        """
        Return the source at a state, with the response taken into the force.

        The force is ``F = F_0 + rho K u``. A collision delivers and a seed writes the
        force that the flow has, and the half step solves for it. The returned source has
        no ``response``. If the source has no response, the function returns the source
        itself.

        Args:
            density: The density, of shape ``(B, 1, *spatial)``.
            velocity: The velocity, of shape ``(B, D, *spatial)``.

        Returns:
            The source with ``force = F_0 + rho K u``.
        """
        if self.response is None:
            return self
        follow = density * (self.response * velocity.unsqueeze(1)).sum(dim=2)
        force = follow if self.force is None else self.force + follow
        return MomentSource(
            mass=self.mass,
            force=force,
            energy=self.energy,
            zeroth=self.zeroth,
            implicit=self.implicit,
        )

    @property
    def empty(self) -> bool:
        """
        Tell whether the source adds nothing to any moment.

        Returns:
            ``True`` when no rate is set. The ``implicit`` flag does not count.
        """
        return (
            self.mass is None
            and self.force is None
            and self.response is None
            and self.energy is None
            and not self.zeroth
        )

    def __add__(self, other: MomentSource) -> MomentSource:
        """
        Add the rates of two sources, entry by entry.

        An entry that only one source has is that entry. The sum is implicit if either
        source is.

        Args:
            other: The source to add.

        Returns:
            The sum.
        """
        return MomentSource(
            mass=_sum(self.mass, other.mass),
            force=_sum(self.force, other.force),
            response=_sum(self.response, other.response),
            energy=_sum(self.energy, other.energy),
            zeroth=_merged(self.zeroth, other.zeroth),
            implicit=self.implicit or other.implicit,
        )


def _merged(a: Mapping[str, Tensor], b: Mapping[str, Tensor]) -> dict[str, Tensor]:
    merged = dict(a)
    for name, rate in b.items():
        merged[name] = merged[name] + rate if name in merged else rate
    return merged


def _sum(a: Tensor | None, b: Tensor | None) -> Tensor | None:
    if a is None or b is None:
        return b if a is None else a
    return a + b


def inverse(matrix: Tensor) -> Tensor:
    """
    Invert a field of ``D x D`` matrices by cofactors.

    The inversion is elementwise, so it fuses into the step that calls it. On a GPU, it
    does not wait on a host solver call, as ``torch.linalg.inv`` does for a matrix that
    is two numbers wide.

    Args:
        matrix: The matrices, of shape ``(B, D, D, *spatial)``. ``D`` is at most three.

    Returns:
        The inverses, of the same shape.

    Raises:
        ValueError: If ``D`` is greater than three.
    """
    dim = matrix.shape[1]
    entry = [[matrix[:, i, j] for j in range(dim)] for i in range(dim)]
    if dim == 1:
        return 1.0 / matrix
    if dim == 2:
        (a, b), (c, d) = entry
        det = a * d - b * c
        rows = ((d, -b), (-c, a))
    elif dim == 3:
        (a, b, c), (d, e, f), (g, h, i) = entry
        cofactors = (
            (e * i - f * h, f * g - d * i, d * h - e * g),
            (c * h - b * i, a * i - c * g, b * g - a * h),
            (b * f - c * e, c * d - a * f, a * e - b * d),
        )
        det = a * cofactors[0][0] + b * cofactors[0][1] + c * cofactors[0][2]
        rows = tuple(tuple(cofactors[j][r] for j in range(3)) for r in range(3))
    else:
        raise ValueError(
            f"a field of {dim} x {dim} matrices has no closed-form inverse"
        )
    return torch.stack(
        [torch.stack([x / det for x in row], dim=1) for row in rows], dim=1
    )


def solve_response(
    vector: Tensor,
    increment: Tensor | None,
    response: Tensor,
    *,
    part: float | Tensor,
) -> Tensor:
    """
    Solve ``x = state + part (increment + K x)`` for the vector ``x``.

    ``K`` is a field of ``D x D`` matrices, the ``response``. It is the acceleration that
    the value of the vector brings. The solution is
    ``x = (I - part K)^-1 (state + part increment)``.

    This is the trapezoid rule for a source that follows the state it is read at. The
    function solves it where it stands and does not iterate. Two steps are this solve. One
    is the half step of a rotation in the LBM, with ``vector`` the momentum and ``part``
    equal to ``1/2``. The other is the recovery of the velocity at the half step of the
    finite-volume step, with ``vector`` the velocity of the transformed populations and
    ``part`` equal to ``dt/2``. The ``(I - part K)^-1`` of a rotation keeps the speed of
    the flow. An explicit step does not. A fixed-point iteration leaves what its last pass
    leaves.

    Args:
        vector: The vector before the step, of shape ``(B, D, *spatial)``.
        increment: The part of the step that does not follow ``x``, of the same shape.
            ``None`` means zero.
        response: The matrices ``K``, of shape ``(B, D, D, *spatial)``.
        part: The share of the step taken, as a scalar or a tensor that broadcasts.

    Returns:
        The vector ``x``, of shape ``(B, D, *spatial)``.
    """
    if increment is not None:
        vector = vector + part * increment
    dim = response.shape[1]
    identity = torch.eye(dim, dtype=response.dtype, device=response.device)
    matrix = (
        identity.reshape(1, dim, dim, *(1,) * (response.ndim - 3)) - part * response
    )
    return (inverse(matrix) * vector.unsqueeze(1)).sum(2)


MAX_HALF_STEP_PASSES = 64
"""
The bound on the passes of :func:`settle_half_step`.

It is a guard and not a tolerance. A pass is a Newton step on the equation of the half
step, so a handful of passes reach roundoff. A source that takes dozens of passes is not
converging. Its response is then not its slope.
"""


@torch.compiler.disable
def settle_half_step(
    moments: dict[str, Tensor],
    stepped: dict[str, Tensor],
    physics_source: MomentSource,
    source_at: SourceAt,
    *,
    mass_observable: str,
    numeric: Numeric,
) -> dict[str, Tensor]:
    """
    Solve the half step of a source that is nonlinear in the state it is read at.

    Such a source has :attr:`MomentSource.implicit` set. ``stepped`` is the half step with
    the source read at ``moments``, the own state of the populations. The function reads
    the source again at the state that this gave, and steps ``moments`` by that. It
    repeats until it finds the fixed point ``x = m + half * F(x)``. This is the trapezoid
    rule on the source, whatever its form.

    A source states its force at the state it is read at, and its response as the slope
    there, ``K = d(F / rho) / du``. The fixed point therefore satisfies the rule for any
    response. Each pass is a Newton step on it and converges quadratically. The loop
    stops when a pass moves the state by less than the square root of the roundoff of the
    run, relative to the size of the moments. A Newton step from within that distance
    lands at roundoff, so the state returned is already there. A response that is not the
    slope converges linearly and stays that far short.

    The function runs eagerly, because the number of passes that a step takes depends on
    the data.

    Args:
        moments: The moments of the populations, by name.
        stepped: The half step with the source read at ``moments``, by name.
        physics_source: The own source of the physics, read once at ``moments``. It is the
            part of the half step that the physics owns.
        source_at: The reader of the other sources. It returns the source at a given
            state.
        mass_observable: The name of the mass moment.
        numeric: The numeric of the run. Its ``eps`` sets the tolerance.

    Returns:
        The settled moments, by name.

    Raises:
        RuntimeError: If the loop does not settle in ``MAX_HALF_STEP_PASSES`` passes. The
            response of the source is then not the slope of its force.
    """
    for _ in range(MAX_HALF_STEP_PASSES):
        source = physics_source + source_at(stepped)
        again = half_step(
            moments, source, mass_observable=mass_observable, numeric=numeric
        )
        moved = {
            name: float((again[name] - stepped[name]).abs().max()) for name in again
        }
        stepped = again
        if all(
            math.isfinite(moved[name])
            and moved[name] <= numeric.eps**0.5 * float(moments[name].abs().max())
            for name in moved
        ):
            return stepped
    raise RuntimeError(
        f"the half step of a nonlinear source did not settle in {MAX_HALF_STEP_PASSES} "
        "passes: its response is not the slope of its force at the state it is read at"
    )


def half_step(
    moments: dict[str, Tensor],
    source: MomentSource,
    *,
    mass_observable: str,
    numeric: Numeric,
) -> dict[str, Tensor]:
    """
    Advance the moments by the half step of a source.

    The function floors the densities where they divide. A population sum that has gone
    negative then gives a finite velocity. The step survives such a state and does not
    turn it into an overflow.

    Args:
        moments: The moments of the populations, by name. The momentum is under
            ``momentum_density``. An energy source needs ``energy_density``.
        source: The source of the step.
        mass_observable: The name of the mass moment.
        numeric: The numeric of the run. It supplies the density floor.

    Returns:
        The moments after the half step, by name.
    """
    density, momentum = moments[mass_observable], moments["momentum_density"]
    if source.force is not None:
        momentum = momentum + HALF * source.force
    stepped = density
    scale = None
    if source.mass is not None:
        stepped = density + HALF * source.mass
        scale = numeric.clamp_floor(stepped) / numeric.clamp_floor(density)
    if source.response is not None:
        response = source.response
        if scale is not None:
            response = response * scale.unsqueeze(1)
        momentum = solve_response(momentum, None, response, part=HALF)
    if scale is not None:
        momentum = momentum * scale
    stepped_moments = {
        **moments,
        mass_observable: stepped,
        "momentum_density": momentum,
    }
    if source.energy is not None:
        stepped_moments[ENERGY_MOMENT] = moments[ENERGY_MOMENT] + HALF * source.energy
    for name, rate in source.zeroth.items():
        stepped_moments[name] = moments[name] + HALF * rate
    return stepped_moments
