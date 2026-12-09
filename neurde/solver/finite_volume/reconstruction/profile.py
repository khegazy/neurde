# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The profile of a cell: the polynomial that a reconstruction gives over the cell width.

The files ``schemes.py``, ``teno.py``, ``monotone.py`` and ``thinc.py`` import it, and
the finite-volume transports read it from the reconstructions. It sits apart from ``schemes.py``,
which builds profiles.

A finite-volume method holds the average of a quantity over each cell. A transport needs
more. The DUGKS face step needs the value at the departure point of a characteristic. The
flux form of the semi-Lagrangian step needs the integral over the interval that a
characteristic sweeps in a step. Both read one object. It is a polynomial over the cell
that has the average of the cell and comes from the averages around it
(:class:`~neurde.solver.finite_volume.reconstruction.schemes.Reconstruction`). So a reconstruction
is written once and both transports take it.

The position ``x`` is in cell widths from the centre of the cell. It is ``-1/2`` at the low
face and ``+1/2`` at the high face, whatever the spacing and the axis. The profile has no
length in it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Tensor = torch.Tensor

CELL_VARIANCE = 1.0 / 12.0
"""
``int_{-1/2}^{1/2} x^2 dx``, the variance of ``x`` over the cell.

The curvature term of the profile is ``x^2`` less this value. It then adds nothing to the
average of the cell.
"""


def cell_moment(power: int) -> float:
    """
    Compute the moment ``int_{-1/2}^{1/2} x^n dx`` of the cell.

    The moment is zero for an odd power. It is ``1 / ((n + 1) 2^n)`` for an even one.

    Args:
        power: The power ``n``, a non-negative integer.

    Returns:
        The moment of the cell.
    """
    return 0.0 if power % 2 else 1.0 / ((power + 1) * 2**power)


def log_cosh(z: Tensor) -> Tensor:
    """
    Compute ``log(cosh(z))`` so that it does not overflow for a large ``|z|``.

    Args:
        z: The argument, a tensor.

    Returns:
        A tensor of the shape of ``z``.
    """
    magnitude = z.abs()
    return magnitude + torch.log1p(torch.exp(-2.0 * magnitude)) - math.log(2.0)


@dataclass(frozen=True)
class Step:
    """
    A hyperbolic-tangent profile over the cells where *where* holds.

    The profile is THINC [@Xiao2005].
    It is ``centre + jump tanh(steepness (X - position))`` with ``X = x + 1/2`` in ``[0, 1]``.
    The choice of *position* gives it the average of the cell
    (:func:`~neurde.solver.finite_volume.reconstruction.thinc.thinc_step`). It is monotone. It takes no
    value outside the range of the two neighbours that it is built from.

    Args:
        where: The cells that hold the step, a boolean mask.
        centre: The mean of the two neighbours, ``f_a`` in the THINC paper.
        jump: Half the difference of the two neighbours, ``f_d`` in the THINC paper.
        position: The position ``d`` of the jump in ``X``, in cell widths.
        steepness: The steepness ``beta`` of the step. A larger value is a sharper step.
    """

    where: Tensor
    centre: Tensor
    jump: Tensor
    position: Tensor
    steepness: float

    def at(self, x: Tensor | float) -> Tensor:
        """
        Evaluate the step at a position.

        Args:
            x: The position, in cell widths from the centre of the cell.

        Returns:
            The value of the step at *x*.
        """
        return self.centre + self.jump * torch.tanh(
            self.steepness * (x + 0.5 - self.position)
        )

    def integral(self, lo: Tensor | float, hi: Tensor | float) -> Tensor:
        """
        Integrate the step over an interval of the cell.

        Args:
            lo: The start of the interval, in cell widths from the centre of the cell.
            hi: The end of the interval, in cell widths from the centre of the cell.

        Returns:
            The integral from *lo* to *hi*.
        """
        return self.centre * (hi - lo) + self.jump / self.steepness * (
            log_cosh(self.steepness * (hi + 0.5 - self.position))
            - log_cosh(self.steepness * (lo + 0.5 - self.position))
        )

    def mirrored(self) -> Step:
        """
        Return the step of the cell read from the other side.

        Returns:
            The step whose value at ``x`` is the value of this step at ``-x``.
        """
        return Step(
            self.where, self.centre, -self.jump, 1.0 - self.position, self.steepness
        )


@dataclass(frozen=True)
class Profile:
    """
    The polynomial profile of a cell, over the position ``x`` in ``[-1/2, 1/2]``.

    The profile is ``mean + slope x + curvature (x^2 - 1/12) + sum_n higher[n - 3] (x^n - m_n)``.
    The moment ``m_n`` of the cell is
    ``int x^n dx`` (:func:`cell_moment`).

    Every term but *mean* has no average over the cell. So the average of the profile is
    *mean* for any *slope*, *curvature* and *higher*. A cell updated with the integral of its
    profile over what leaves it keeps the books.

    Args:
        mean: The average of the cell.
        slope: The coefficient of ``x``.
        curvature: The coefficient of ``x^2 - 1/12``. A piecewise-linear reconstruction has
            none (``None``).
        higher: The coefficients of the terms from ``x^3`` up. A parabola has none. A
            polynomial of degree ``d`` has ``d - 2`` of them, the cubic term first.
        step: A :class:`Step`. Where ``step.where`` holds, the profile is the step, whatever
            the terms above say there. They are zero there, which is flat.
    """

    mean: Tensor
    slope: Tensor
    curvature: Tensor | None = None
    higher: tuple[Tensor, ...] = ()
    step: Step | None = None

    def at(self, x: Tensor | float) -> Tensor:
        """
        Evaluate the profile at a position.

        Args:
            x: The position, in cell widths from the centre of the cell.

        Returns:
            The value of the profile at *x*.
        """
        value = self.mean + self.slope * x
        if self.curvature is not None:
            value = value + self.curvature * (x * x - CELL_VARIANCE)
            for n, term in enumerate(self.higher, start=3):
                value = value + term * (x**n - cell_moment(n))
        if self.step is not None:
            value = torch.where(self.step.where, self.step.at(x), value)
        return value

    def integral(self, lo: Tensor | float, hi: Tensor | float) -> Tensor:
        """
        Integrate the profile over an interval inside the cell.

        Args:
            lo: The start of the interval, in cell widths from the centre of the cell.
            hi: The end of the interval, in cell widths from the centre of the cell.

        Returns:
            The integral from *lo* to *hi*, in units of the profile times a cell width.
        """
        width = hi - lo
        value = self.mean * width + self.slope * 0.5 * (hi * hi - lo * lo)
        if self.curvature is not None:
            cubes = (hi * hi * hi - lo * lo * lo) / 3.0
            value = value + self.curvature * (cubes - CELL_VARIANCE * width)
            for n, term in enumerate(self.higher, start=3):
                value = value + term * (
                    (hi ** (n + 1) - lo ** (n + 1)) / (n + 1) - cell_moment(n) * width
                )
        if self.step is not None:
            value = torch.where(self.step.where, self.step.integral(lo, hi), value)
        return value

    def scaled(self, factor: Tensor | float) -> Profile:
        """
        Scale the deviation of the profile from the average of the cell.

        The result has the average of the cell, so it keeps the books. It says less of where in
        the cell the profile lies. A profile with a tanh step has no deviation to scale, and the
        call asserts that it has none.

        Args:
            factor: The multiplier of the slope, the curvature and the higher terms.

        Returns:
            The scaled profile.
        """
        assert self.step is None, "a tanh step has no deviation to scale"
        return Profile(
            self.mean,
            factor * self.slope,
            None if self.curvature is None else factor * self.curvature,
            tuple(factor * term for term in self.higher),
        )

    def mirrored(self) -> Profile:
        """
        Return the profile of the cell read from the other side.

        Returns:
            The profile whose value at ``x`` is the value of this profile at ``-x``.
        """
        return Profile(
            self.mean,
            -self.slope,
            self.curvature,
            tuple(
                -term if n % 2 else term for n, term in enumerate(self.higher, start=3)
            ),
            None if self.step is None else self.step.mirrored(),
        )

    def averaged_with(self, other: Profile) -> Profile:
        """
        Average two profiles of the same cell.

        The mean of the two has the average of the cell too. Both profiles must have a
        curvature and no step, and the call asserts that they do.

        Args:
            other: The other profile of the same cell.

        Returns:
            The profile whose terms are the means of the terms of the two profiles.
        """
        assert self.curvature is not None and other.curvature is not None
        assert self.step is None and other.step is None
        zero = torch.zeros_like(self.mean)
        size = max(len(self.higher), len(other.higher))
        terms = tuple(
            0.5
            * (
                (self.higher[n] if n < len(self.higher) else zero)
                + (other.higher[n] if n < len(other.higher) else zero)
            )
            for n in range(size)
        )
        return Profile(
            self.mean,
            0.5 * (self.slope + other.slope),
            0.5 * (self.curvature + other.curvature),
            terms,
        )
