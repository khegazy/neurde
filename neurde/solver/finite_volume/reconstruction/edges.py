# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The monotonicity-preserving (MP) constraint on the face values of a reconstruction.

The constraint is that of [@Suresh1997]. The file also
holds the median that the constraint uses, built with the minmod of
:mod:`neurde.utils.limiters`. :mod:`neurde.solver.finite_volume.reconstruction.monotone` imports it
and applies it to a profile. It is a separate file because its functions take tensors and
know no profile.

:func:`mp_limit` takes the values at the two faces ``j + 1/2`` and ``j - 1/2`` of a cell.
It also takes the five cells ``(f_{j-2}, f_{j-1}, f_j, f_{j+1}, f_{j+2})`` around the cell.
All are tensors of one shape, so the cells of any number of faces go in at once, along
any axis. The face ``j - 1/2`` from the right is the same function of the cells in reverse
order.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from neurde.utils.limiters import minmod

Tensor = torch.Tensor

MP_ALPHA = 4.0
"""
``alpha`` of [@Suresh1997]: the reach of the upper limit ``f_j + alpha (f_j - f_{j-1})``.

The paper takes ``beta`` of the curvature bound ``f_LC`` equal to it. The value 4 keeps
the scheme monotone for a Courant number up to ``1 / (1 + alpha)``. It does not clip a
smooth extremum.
"""


def minmod4(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """
    Return the smallest of four values in magnitude where all agree in sign, else zero.

    Args:
        a: The first value, a tensor. All four values have one shape.
        b: The second value.
        c: The third value.
        d: The fourth value.

    Returns:
        A tensor of the shape of ``a``.
    """
    sign = 0.25 * (torch.sign(a) + torch.sign(b) + torch.sign(c) + torch.sign(d))
    smallest = torch.minimum(
        torch.minimum(a.abs(), b.abs()), torch.minimum(c.abs(), d.abs())
    )
    return torch.where(sign.abs() == 1.0, sign * smallest, torch.zeros_like(a))


def median(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """
    Return the middle of three values: *a* limited to the interval between *b* and *c*.

    Args:
        a: The value to limit, a tensor.
        b: One end of the interval. It has the shape of ``a``.
        c: The other end of the interval. It has the shape of ``a``.

    Returns:
        A tensor of the shape of ``a``.
    """
    return a + minmod(b - a, c - a)


def mp_bounds(
    face: Tensor,
    behind: Tensor,
    donor: Tensor,
    ahead: Tensor,
    curvature_high: Tensor,
    curvature_low: Tensor,
    alpha: float,
) -> Tensor:
    """
    Bring a face value into the interval of the MP constraint.

    The function takes the cells *behind*, *donor* and *ahead* of the face, with the
    curvature bounds given. It is the part of :func:`mp_limit` that the two faces of a cell
    do not share.

    Args:
        face: The value at the face of the donor cell, a tensor.
        behind: The cell on the side of the donor away from the face.
        donor: The cell that holds the face.
        ahead: The cell on the other side of the face.
        curvature_high: The curvature bound toward the face, from :func:`curvature_bounds`.
        curvature_low: The curvature bound toward the other face of the donor, from
            :func:`curvature_bounds`.
        alpha: The reach of the upper limit, see :data:`MP_ALPHA`.

    Returns:
        The face value, kept where it is within the interval and brought to the nearest bound
        where it is not.
    """
    monotone = donor + minmod(ahead - donor, alpha * (donor - behind))
    upper = donor + alpha * (donor - behind)
    middle = 0.5 * (donor + ahead) - 0.5 * curvature_high
    large_curvature = donor + 0.5 * (donor - behind) + (alpha / 3.0) * curvature_low
    lowest = torch.maximum(
        torch.minimum(torch.minimum(donor, ahead), middle),
        torch.minimum(torch.minimum(donor, upper), large_curvature),
    )
    highest = torch.minimum(
        torch.maximum(torch.maximum(donor, ahead), middle),
        torch.maximum(torch.maximum(donor, upper), large_curvature),
    )
    return torch.where(
        (face - donor) * (face - monotone) <= 0.0, face, median(face, lowest, highest)
    )


def curvature_bounds(
    second_behind: Tensor, second_donor: Tensor, second_ahead: Tensor
) -> tuple[Tensor, Tensor]:
    """
    Compute the curvature bounds of the two faces of the donor cell.

    Each bound is a four-way minmod of second differences. The first is for the second
    differences at the donor and at the cell ahead of it. The second is for the cell behind
    the donor and the donor. Each face uses the bound of the other face as well.

    Args:
        second_behind: The second difference at the cell behind the donor.
        second_donor: The second difference at the donor.
        second_ahead: The second difference at the cell ahead of the donor.

    Returns:
        The bound toward the high face and the bound toward the low face.
    """
    return (
        minmod4(
            4.0 * second_donor - second_ahead,
            4.0 * second_ahead - second_donor,
            second_donor,
            second_ahead,
        ),
        minmod4(
            4.0 * second_behind - second_donor,
            4.0 * second_donor - second_behind,
            second_behind,
            second_donor,
        ),
    )


def second_differences(cells: Sequence[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """
    Compute the second differences at the three middle cells of five cells.

    Args:
        cells: The five cell values ``(f_{j-2}, f_{j-1}, f_j, f_{j+1}, f_{j+2})``.

    Returns:
        The second differences at ``j - 1``, ``j`` and ``j + 1``.
    """
    f_m2, f_m1, f_0, f_p1, f_p2 = cells
    return (
        f_m2 - 2.0 * f_m1 + f_0,
        f_m1 - 2.0 * f_0 + f_p1,
        f_0 - 2.0 * f_p1 + f_p2,
    )


def mp_limit(
    high: Tensor, low: Tensor, cells: Sequence[Tensor], alpha: float = MP_ALPHA
) -> tuple[Tensor, Tensor]:
    """
    Apply the MP constraint to the face values of the middle of five cells.

    The constraint is that of [@Suresh1997]. It acts on
    the values *high* and *low* at the faces ahead of and behind the middle cell. These values
    can be of any order, from those cells or from more cells. The function keeps each value
    where it is within the range that the neighbours allow. It brings the value to the nearest
    bound where it is not.

    The interval is wider than the monotone bounds. The upper limit
    ``f_UL = f_j + alpha (f_j - f_{j-1})`` widens it. The curvature of the neighbours widens
    it too (``f_MD`` and ``f_LC``, with the four-way minmod of the second differences). Then
    the interval holds the value of a smooth extremum, whose face value lies outside the
    range of the two cells around it. The bounds read the five cells whatever the order of
    the values. The face behind is the same constraint on the reversed cells, so the two
    faces share the curvature bounds.

    Args:
        high: The value at the face ahead of the middle cell.
        low: The value at the face behind the middle cell.
        cells: The five cell values ``(f_{j-2}, f_{j-1}, f_j, f_{j+1}, f_{j+2})``.
        alpha: The reach of the upper limit, default :data:`MP_ALPHA`.

    Returns:
        The limited ``high`` and the limited ``low``.
    """
    toward_high, toward_low = curvature_bounds(*second_differences(cells))
    return (
        mp_bounds(high, cells[1], cells[2], cells[3], toward_high, toward_low, alpha),
        mp_bounds(low, cells[3], cells[2], cells[1], toward_low, toward_high, alpha),
    )
